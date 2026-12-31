"""One CPU and under 256 MiB per xdist worker. No network or GPU."""

import asyncio
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from threading import get_ident
import tomllib

import pytest

from prismaquant import dag_federated_protocol as wire
from prismaquant.dag_federated_r2_meter import (
    DurableObjectMeterSimulator, R2MeterError, R2MeteredTokenMint, R2SpendCeilingConfig, R2StagingReaper,
)
from prismaquant.dag_federated_relay import (
    CONTROLLER_CONTRACT_TYPE, ControllerContract, KeylessRelayV2, MAX_RELAY_METADATA_BYTES,
    OfferCancellation, RELAY_LEASE_TYPE, RELAY_POLL_TYPE,
)
from prismaquant.federated_relay_transport import RelayClient, RelayPermanentError


ROOT = Path(__file__).parents[1]
CONTROLLER = bytes(range(32))
WORKER = bytes(range(32, 64))
TOKEN_ID = "a" * 32
RATE = "URTQ1_KA2_MAAAA"
SHA_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
KEY = f"candidate/campaign/cell/{TOKEN_ID}/{RATE}"
NOW = 1800000000


def test_r2_worker_accepts_exact_v11_rate_names():
    from prismaquant.dag_federated_contracts import _FED_RATE_NAMES

    worker = (ROOT / "deploy/cloudflare/r2_upload_meter_worker.js").read_text()
    pattern, = re.findall(r"^const RATE = /(.+)/;$", worker, re.MULTILINE)
    rate = re.compile(pattern)
    names = set(_FED_RATE_NAMES.values())
    assert len(names) == 18 and all(rate.fullmatch(name) for name in names)
    candidates = (f"URTQ1_KA{k}_M{mask:04X}" for k in range(10) for mask in range(65536))
    assert set(filter(rate.fullmatch, candidates)) == names


@pytest.fixture
def golden():
    return wire.loads((ROOT / "tests/dag_fixtures/dag_federated_v2_golden.json").read_bytes())


@pytest.fixture
def clock():
    return [NOW]


@pytest.fixture
def meters(clock):
    with ExitStack() as stack:
        def create(*, path=":memory:", bucket=None, **caps):
            meter = DurableObjectMeterSimulator(R2SpendCeilingConfig(**caps), wire.ed25519_public_key(CONTROLLER),
                                                clock=lambda: clock[0], db_path=path, bucket=bucket)
            return stack.enter_context(closing(meter))
        yield create


def token(**changes):
    fields = dict(upload_token_id=TOKEN_ID, rate_label=RATE, campaign_id="campaign", cell_id="cell",
                  expected_byte_size=3, expires_utc_s=NOW + 3 * 86400)
    return R2MeteredTokenMint(CONTROLLER).mint(**(fields | changes))


def put(meter, capability=None, data=b"abc", length=3):
    return meter.put(capability or token(), data, content_length=length, wire_sha256=SHA_ABC)


def denied(status, operation, *args, **kwargs):
    with pytest.raises(R2MeterError) as error:
        operation(*args, **kwargs)
    assert error.value.status_code == status


def test_atomic_consumption_before_stream_and_after_restart(meters, tmp_path):
    path, bucket = tmp_path / "meter.db", {}
    first, peer = (meters(path=path, bucket=bucket) for _ in range(2))

    def chunks():
        yield b"a"
        denied(409, put, peer)
        denied(409, put, peer, token(cell_id="other"))
        assert not bucket
        yield b"bc"

    receipt = put(first, data=chunks())
    assert receipt == dict(object_key=KEY, byte_size=3, wire_sha256=SHA_ABC,
                           meter_receipt=dict(utc_day=NOW // 86400, class_a_ops=1))
    assert peer.get(KEY) == b"abc"
    assert put(first) == receipt
    restarted = meters(path=path, bucket=bucket)
    assert put(restarted) == receipt
    assert first.r2_put_calls == 1 and peer.r2_put_calls == restarted.r2_put_calls == 0
    other = put(restarted, token(rate_label="URTQ1_KA1_M0000"))
    assert other["object_key"] != KEY and len(bucket) == 2


def test_lease_capability_exact_size_signature_and_expiry(meters, golden):
    meter = meters()
    mint = R2MeteredTokenMint(CONTROLLER)
    lease = wire.ControllerSignedLeaseGrant.parse(golden["lease_grant"])
    denied(400, put, meter, mint.for_lease(lease, RATE))
    for length in (2, 4, None, True, 3.0):
        denied(400, put, meter, length=length)
    denied(410, put, meter, token(expires_utc_s=NOW))
    denied(403, put, meter, token().split(".")[0] + "." + "0" * 128)
    denied(403, put, meter, "invalid")
    denied(413, put, meter, token(expected_byte_size=104857601), length=104857601)
    assert not meter.r2_calls
    assert put(meter)["object_key"] == KEY


@pytest.mark.parametrize("body", [[b"a", b"b"], [b"a", b"bcd"], [b"abd"]])
def test_bad_stream_keeps_the_charge_and_token(meters, clock, body):
    bucket = {}
    meter = meters(bucket=bucket, staging_ttl_s=10, max_unreaped_staged_bytes=3)
    denied(400, put, meter, data=body)
    denied(409, R2StagingReaper(meter).ack, KEY)
    denied(429, put, meter, token(upload_token_id="b" * 32))
    assert bucket == {} and meter.r2_put_calls == 1
    clock[0] += 10
    assert R2StagingReaper(meter).reap() == [KEY]
    denied(409, put, meter)
    assert put(meter, token(upload_token_id="b" * 32))["meter_receipt"]["class_a_ops"] == 2


def test_retry_interrupted_put_and_replay_receipt(meters):
    meter = meters(max_unreaped_staged_bytes=3, max_daily_upload_bytes=9, max_daily_class_a_ops=3)
    for _ in range(2):
        denied(400, put, meter, data=[b"a"])
    denied(409, meter.put, token(), b"abc", content_length=3, wire_sha256="0" * 64)
    denied(409, put, meter, length=2)
    denied(409, put, meter, token(expected_byte_size=4), length=4)
    receipt = put(meter)
    assert receipt["meter_receipt"]["class_a_ops"] == 3
    assert meter.get(KEY) == b"abc"
    assert put(meter, data=None) == receipt
    reaper = R2StagingReaper(meter)
    reaper.ack(KEY)
    reaper.ack(KEY)
    assert put(meter, data=None) == receipt
    denied(409, meter.put, token(), b"abc", content_length=3, wire_sha256="0" * 64)
    assert meter.r2_put_calls == 3
    assert meter.db.execute("SELECT uploaded,a,staged FROM meter").fetchone() == (9, 3, 3)


def test_reaper_skips_active_retry(meters, clock):
    meter = meters(staging_ttl_s=1, max_upload_attempts=2)
    denied(400, put, meter, data=b"a")
    reaper = R2StagingReaper(meter)

    def chunks():
        clock[0] += 1
        assert reaper.reap() == []
        denied(409, put, meter)
        yield b"abc"

    put(meter, data=chunks())
    assert meter.get(KEY) == b"abc"
    assert reaper.reap() == [KEY]


def test_retry_limit_and_daily_budget(meters, clock):
    meter = meters(max_daily_upload_bytes=6)
    for _ in range(2):
        denied(400, put, meter, data=b"")
    denied(429, put, meter)
    clock[0] += 86400
    denied(400, put, meter, data=b"")
    denied(409, put, meter)
    assert meter.r2_put_calls == 3
    assert R2StagingReaper(meter).reap() == [KEY]


def test_per_object_reads_share_one_limit(meters, clock):
    meter = meters(max_reads_per_object=2, max_daily_class_b_ops=3)
    put(meter)
    sidecar = put(meter, token(kind="sidecar", upload_token_id="b" * 32))["object_key"]
    cap = R2MeteredTokenMint(CONTROLLER).authorize("GET", NOW + 60, sidecar)
    denied(404, meter.get, "missing")
    assert meter.access("GET", cap) == b"abc" and meter.head(sidecar) == 3
    denied(429, meter.access, "GET", cap)
    denied(429, meter.head, sidecar)
    assert meter.get(KEY) == b"abc"
    denied(429, meter.head, KEY)
    assert meter.r2_calls == {"PUT": 2, "GET": 2, "HEAD": 1}
    clock[0] += 86400
    denied(429, meter.get, sidecar)
    assert meter.head(KEY) == 3


@pytest.mark.parametrize("caps", [
    dict(max_daily_upload_bytes=3), dict(max_daily_class_a_ops=1), dict(max_daily_spend_usd="0.000005"),
])
def test_daily_ceilings_and_utc_rollover(meters, clock, caps):
    meter = meters(**caps)
    clock[0] = (NOW // 86400 + 1) * 86400 - 1
    second = token(cell_id="other", upload_token_id="c" * 32)
    receipt = put(meter)
    denied(429, put, meter, second)
    assert meter.r2_put_calls == 1
    clock[0] += 1
    assert put(meter) == receipt
    assert put(meter, second)["meter_receipt"] == dict(utc_day=NOW // 86400 + 1, class_a_ops=1)


def test_free_reap_at_daily_operation_limits(meters):
    bucket = {}
    meter = meters(bucket=bucket, max_daily_class_a_ops=2, max_daily_class_b_ops=2)
    put(meter)
    assert meter.list() == [KEY] and meter.head(KEY) == 3 and meter.get(KEY) == b"abc"
    reaper = R2StagingReaper(meter)
    reaper.ack(KEY)
    for operation, args in ((meter.get, (KEY,)), (meter.head, (KEY,)), (meter.list, ())):
        denied(429, operation, *args)
    assert reaper.reap() == [KEY] and reaper.reap() == [] and bucket == {}
    denied(404, meter.get, KEY)
    denied(409, reaper.ack, KEY)
    assert meter.r2_calls == {"GET": 1, "HEAD": 1, "PUT": 1, "LIST": 1, "DELETE": 1}
    assert meter.db.execute("SELECT a,b,staged FROM meter").fetchone() == (2, 2, 0)


def test_reap_after_lowering_spend_and_staging_caps(meters, tmp_path):
    path, bucket = tmp_path / "meter.db", {}
    first = meters(path=path, bucket=bucket)
    put(first)
    R2StagingReaper(first).ack(KEY)
    meter = meters(path=path, bucket=bucket, max_unreaped_staged_bytes=0,
                   max_daily_spend_usd="0", max_daily_class_a_ops=1)
    denied(429, meter.list)
    assert R2StagingReaper(meter).reap() == [KEY] and bucket == {}
    assert meter.db.execute("SELECT a,staged,peak FROM meter").fetchone() == (1, 0, 3)


def test_dollar_cap_includes_every_call_and_daily_peak(meters, clock):
    # One PUT and one GET cost $0.00000486 before storage.
    meter = meters(max_daily_spend_usd="0.00000486")
    put(meter)
    reaper = R2StagingReaper(meter)
    reaper.ack(KEY)
    for op, args in ((meter.get, (KEY,)), (meter.head, (KEY,)), (meter.list, ())):
        denied(429, op, *args)
    assert reaper.reap() == [KEY]
    denied(404, meter.head, KEY)
    assert meter.r2_calls == {"PUT": 1, "DELETE": 1}
    clock[0] += 86400
    assert meter.list() == []


def test_signed_access_and_interrupted_delete(meters, clock):
    class Bucket(dict):
        fail = True

        def pop(self, key, default):
            if self.fail:
                raise TimeoutError
            clock[0] += 86400
            return super().pop(key, default)

    mint = R2MeteredTokenMint(CONTROLLER)
    bucket = Bucket()
    meter = meters(bucket=bucket, max_unreaped_staged_bytes=3, max_daily_spend_usd="0.00000936")
    put(meter)
    expires = NOW + 3 * 86400
    denied(403, meter.access, "GET", mint.authorize("HEAD", expires, KEY))
    denied(410, meter.access, "LIST", mint.authorize("LIST", NOW))
    assert meter.r2_calls == {"PUT": 1}
    meter.access("ACK", mint.authorize("ACK", expires, KEY))
    with pytest.raises(TimeoutError):
        meter.access("REAP", mint.authorize("REAP", expires))
    assert bucket == {KEY: b"abc"} and meter.r2_calls == {"PUT": 1, "DELETE": 1}
    assert meter.db.execute("SELECT a,staged FROM meter").fetchone() == (1, 3)
    clock[0] += 86400
    denied(429, put, meter, token(upload_token_id="f" * 32))
    assert meter.access("GET", mint.authorize("GET", expires, KEY)) == b"abc"
    bucket.fail = False
    assert meter.access("REAP", mint.authorize("REAP", expires)) == [KEY]
    assert meter.list() == meter.list() == []
    denied(404, meter.head, KEY)
    assert meter.db.execute("SELECT a,staged,peak FROM meter").fetchone() == (2, 0, 3)


def test_staged_cap_across_days_and_indexed_reap(meters, clock):
    meter = meters(max_unreaped_staged_bytes=6, staging_ttl_s=90000)
    reaper = R2StagingReaper(meter)
    put(meter)
    sidecar = put(meter, token(kind="sidecar", upload_token_id="b" * 32))["object_key"]
    assert sidecar.startswith("sidecar/") and meter.get(sidecar) == b"abc"
    clock[0] += 86400
    new = token(upload_token_id="c" * 32)
    denied(429, put, meter, new)
    assert reaper.reap() == []
    reaper.ack(KEY)
    assert reaper.reap() == [KEY]
    denied(409, put, meter)
    live = put(meter, new)["object_key"]
    clock[0] += 3600
    assert reaper.reap() == [sidecar]
    assert meter.r2_calls["LIST"] == 0 and meter.r2_calls["DELETE"] == 2
    assert meter.list() == [live] and meter.get(live) == b"abc"


@pytest.fixture
def relay(clock, golden, tmp_path):
    keys = golden["public_keys"]
    with closing(KeylessRelayV2(bytes.fromhex(keys["controller"]),
                                 {golden["worker_claim"]["worker_key_id"]: bytes.fromhex(keys["worker"])},
                                 clock=lambda: clock[0], db_path=tmp_path / "relay.db")) as app:
        yield app


def signed(nonce, *, seed=CONTROLLER, domain=RELAY_POLL_TYPE, **fields):
    doc = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=NOW, nonce=f"{nonce:032x}", **fields)
    return dict(doc, signature=wire.sign_dsse_ed25519(domain, wire.codec.encoded(doc), seed))


@pytest.mark.parametrize("config", [
    dict(private_key=CONTROLLER), dict(controller_private_key=CONTROLLER), dict(hf_token="secret"),
    dict(db_path="/storage_pool/relay"), dict(blob_root="/storage_pool/weights"), dict(db_path="../storage_pool/x"),
])
def test_refuse_private_config(config):
    with pytest.raises(ValueError):
        KeylessRelayV2(wire.ed25519_public_key(CONTROLLER), {}, **config)


def test_published_signatures_freshness_and_revalidation(relay, golden, clock):
    clock[0] = golden["status"]["as_of_utc_s"]
    for kind, name in (("manifest", "manifest"), ("offer", "boinc_offer"), ("lease", "lease_grant"), ("status", "status")):
        doc = golden[name]
        with pytest.raises(wire.WorkerRefused):
            relay.push(kind, dict(doc, signature="0" * 128))
        ref = relay.push(kind, doc)
        assert wire.loads(relay.read(kind, ref).canonical_bytes()) == doc
    assert relay.dispatch("GET", f"/v2/status/{ref}") == golden["status"]
    clock[0] += golden["status"]["freshness_sla_s"]
    with pytest.raises(ValueError, match="stale"):
        relay.read("status", ref)
    with relay.db:
        relay.db.execute("UPDATE published SET doc=? WHERE kind='status'",
                         (wire.codec.text(dict(golden["status"], signature="0" * 128)),))
    with pytest.raises(wire.WorkerRefused):
        relay.read("status", ref)


def test_verified_cache_and_forward_skew(relay, golden, clock, monkeypatch):
    clock[0] = golden["status"]["as_of_utc_s"] - 61
    with pytest.raises(ValueError, match="future"):
        relay.push("status", golden["status"])
    clock[0] += 1
    ref = relay.push("status", golden["status"])
    with pytest.raises(TypeError, match="immutable"):
        relay.read("status", ref).active_hardware_class_counts.clear()

    def unexpected_verify(*args):
        pytest.fail("unexpected signature verification")

    monkeypatch.setattr(wire, "verify_dsse_ed25519", unexpected_verify)
    assert relay.dispatch("GET", f"/v2/status/{ref}") == golden["status"]
    for path, name in (("start", "supervisor_start"), ("controller/grant", "lease_grant")):
        with pytest.raises(wire.WorkerRefused):
            relay.dispatch("POST", f"/v2/{path}", dict(golden[name], worker_key_id="wk-unknown"))


def test_poll_reserves_enrollment_capacity_under_start_load(relay, golden):
    worker = golden["supervisor_start"]["worker_key_id"]
    starts = [relay._queue("start", dict(golden["supervisor_start"], nonce=f"{i:032x}"), worker) for i in range(64)]
    updates = [relay._queue("capability_update", dict(updated_utc_s=i), worker) for i in range(20)]
    page = relay.poll(signed(20, ack=[]))
    assert [m["id"] for m in page] == starts[:48] + updates[:16]
    assert [m["id"] for m in relay.poll(signed(21, ack=updates))] == starts


def test_start_age_checked_before_enqueue(relay, golden):
    start = wire.SupervisorStartRequest.parse(golden["supervisor_start"])
    for stamp in (NOW - 61, NOW + 1):
        with pytest.raises(ValueError, match="stale or future start"):
            relay.submit("start", asdict(replace(start, requested_utc_s=stamp).signed(WORKER)))
    assert relay.poll(signed(1, ack=[])) == []
    valid = replace(start, requested_utc_s=NOW - 60).signed(WORKER)
    relay.submit("start", asdict(valid))
    assert [row["id"] for row in relay.poll(signed(2, ack=[]))] == [valid.sha256]


def test_outbound_poll_ack_grant_and_cancel(relay, golden):
    request, grant = golden["supervisor_start"], golden["lease_grant"]
    assert relay.push("offer", dict(offer=golden["boinc_offer"], manifest=golden["manifest"])) == request["offer_id"]
    result = relay.dispatch("POST", "/v2/start", request)
    assert result == {"id": wire.codec.sha256(request)}
    poll = signed(1, ack=[])
    with pytest.raises(wire.WorkerRefused):
        relay.poll(signed(1, seed=WORKER, ack=[result["id"]]))
    assert relay.poll(poll) == [dict(id=result["id"], kind="start", record=request)]
    with pytest.raises(wire.WorkerRefused):
        relay.poll(poll)
    assert relay.poll(signed(2, ack=[]))[0]["record"] == request
    relay.push("grant", grant)
    assert relay.poll(signed(3, ack=[result["id"]])) == []
    assert relay.dispatch("POST", "/v2/start", request)["lease"] == grant
    assert relay.poll(signed(4, ack=[])) == []
    previous = wire.ControllerSignedLeaseGrant.parse(grant)
    cancel = wire.LeaseTransitionRecord(**(grant | dict(transition="REVOKE", transition_seq=1,
                                                        prev_lease_sha256_or_none=previous.sha256))).signed(CONTROLLER)
    relay.push("cancel", asdict(cancel))
    with pytest.raises(ValueError, match="stale"):
        relay.push("grant", grant)
    lookup = signed(5, seed=WORKER, domain=RELAY_LEASE_TYPE, worker_key_id=previous.worker_key_id,
                    attempt_id=previous.attempt_id)
    assert relay.dispatch("POST", "/v2/lease", lookup) == asdict(cancel)
    with pytest.raises(KeyError):
        relay.dispatch("GET", "/v2/lease/" + previous.attempt_id)


def test_worker_signatures_metadata_and_anonymous_proposals(relay, golden):
    report = golden["yield_report"]
    failure = wire.LeaseFailureReportV2(report["worker_key_id"], report["lease_sha256"], report["attempt_id"],
                                        "IO_ERROR", 1, 10).signed(WORKER)
    for kind, doc in (("start", golden["supervisor_start"]), ("claim", golden["worker_claim"]),
                      ("yield", report), ("fail", asdict(failure))):
        with pytest.raises(wire.WorkerRefused):
            relay.submit(kind, dict(doc, signature="0" * 128))
        with pytest.raises(wire.WorkerRefused):
            relay.submit(kind, dict(doc, worker_key_id="wk-unknown"))
        with pytest.raises(ValueError):
            relay.submit(kind, dict(doc, output_b64="YWJj"))
        relay.submit(kind, doc)
    with pytest.raises(wire.WorkerRefused):
        relay.submit("yield", dict(report, reason="TAMPERED"))
    with pytest.raises(wire.WorkerRefused):
        claim = golden["worker_claim"]
        relay.submit("claim", dict(claim, upload=dict(claim["upload"], wire_sha256="0" * 64)))
    proposal = dict(repo_id="example/model", source_commit_sha="1" * 40)
    for extra in (dict(repo_id="/storage_pool/path"), dict(status="APPROVED"), dict(output_b64="YWJj"),
                  dict(repo_id="user/../repo"), dict(source_commit_sha="main")):
        with pytest.raises(ValueError):
            relay.propose(proposal | extra)
    assert relay.propose(proposal) == relay.propose(proposal)
    messages = relay.poll(signed(10, ack=[]))
    assert [m["kind"] for m in messages] == ["start", "claim", "yield", "fail", "proposal"]
    assert messages[-1]["record"] == dict(proposal, status="PENDING_APPROVAL")


async def post(relay, body, mime=b"application/json", scheme="https", path="/v2/start", receive=None):
    response = []
    events = iter([dict(type="http.request", body=body[:5], more_body=True),
                   dict(type="http.request", body=body[5:])])

    async def read():
        return next(events)

    async def send(event):
        response.append(event)

    await relay(dict(type="http", method="POST", path=path, scheme=scheme,
                     headers=[(b"content-type", mime), (b"content-length", str(len(body)).encode())]),
                receive or read, send)
    return response[0]["status"]


def test_queue_priority_caps_and_retention(relay, golden, clock):
    proposal = dict(repo_id="example/model", source_commit_sha="1" * 40)
    with closing(KeylessRelayV2(relay.controller_public_key, relay.worker_public_keys, clock=relay.clock,
                                max_pending_proposals=1, max_pending_per_worker=1, tombstone_ttl_s=10)) as app:
        anonymous = app.propose(proposal)
        other = wire.codec.encoded(dict(proposal, repo_id="other/model"))
        assert asyncio.run(post(app, other, path="/v2/proposal")) == 429
        start = app.submit("start", golden["supervisor_start"])["id"]
        assert asyncio.run(post(app, wire.codec.encoded(golden["worker_claim"]), path="/v2/claim")) == 429
        assert [m["id"] for m in app.poll(signed(30, ack=[]))] == [start, anonymous]
        assert app.poll(signed(31, ack=[anonymous, start])) == []
        assert app.db.execute("SELECT id,doc,acked_at FROM inbox").fetchall() == [(start, None, NOW)]
        assert app.propose(proposal) == anonymous
        app.submit("start", golden["supervisor_start"])
        assert [m["id"] for m in app.poll(signed(32, ack=[]))] == [anonymous]
        clock[0] += 10
        app.submit("start", golden["supervisor_start"])
        assert [m["id"] for m in app.poll(signed(33, ack=[]))] == [start, anonymous]


def test_asgi_timeout_dispatch_and_total_cap(relay, golden, monkeypatch):
    main_thread = get_ident()
    with closing(KeylessRelayV2(relay.controller_public_key, relay.worker_public_keys, max_pending_total=1,
                                body_timeout_s=0.3, max_concurrency=1, clock=relay.clock)) as app:
        dispatch = app.dispatch

        def in_thread(*args):
            assert get_ident() != main_thread
            return dispatch(*args)

        monkeypatch.setattr(app, "dispatch", in_thread)
        raw = wire.codec.encoded(golden["supervisor_start"])

        async def stalled_does_not_block_valid():
            entered = asyncio.Event()

            async def slow_receive():
                entered.set()
                await asyncio.Event().wait()

            slow_task = asyncio.create_task(post(app, raw, receive=slow_receive))
            await entered.wait()
            valid_status = await post(app, raw)
            assert valid_status == 200 and not slow_task.done()
            assert await slow_task == 408

        assert asyncio.run(stalled_does_not_block_valid()) is None
        assert asyncio.run(post(app, raw)) == 200
        proposal = wire.codec.encoded(dict(repo_id="example/model", source_commit_sha="1" * 40))
        assert asyncio.run(post(app, proposal, path="/v2/proposal")) == 429


def test_asgi_metadata_only_and_https(relay, golden):
    for body in (b'{}', b'{"worker_key_id":""}'):
        assert asyncio.run(post(relay, body, path="/v2/lease")) == 400
    raw = wire.codec.encoded(golden["supervisor_start"])
    assert asyncio.run(post(relay, raw, scheme="http")) == 403
    assert asyncio.run(post(relay, b"\x00\xff", b"application/octet-stream")) == 400
    assert asyncio.run(post(relay, b"x" * 16385)) == 400
    assert asyncio.run(post(relay, b'{"output_b64":"YWJj"}')) == 400
    assert relay.poll(signed(20, ack=[])) == []
    assert asyncio.run(post(relay, raw)) == 200
    assert relay.poll(signed(21, ack=[]))[0]["record"] == golden["supervisor_start"]
    assert MAX_RELAY_METADATA_BYTES == 65536
    assert asyncio.run(post(relay, raw.ljust(65536))) == 200
    assert asyncio.run(post(relay, raw.ljust(65537))) == 400


def test_offer_pages_obey_worker_byte_limit(relay, golden, clock):
    clock[0] = 1800000000
    original = wire.BoincWorkOfferRef.parse(golden["boinc_offer"])
    for number in (1, 2):
        name = f"{number:032x}"
        offer = replace(original, offer_id=name, boinc_wu_name="pq_" + name, boinc_result_name="pq_" + name + "_0",
                        boinc_project_url="https://example.org/" + "a" * 32768).signed(CONTROLLER)
        relay.push("offer", dict(offer=asdict(offer), manifest=golden["manifest"]))
    first = relay.offers(original.campaign_id, b"")
    last = relay.offers(original.campaign_id, f"cursor={first['next_cursor']}".encode())
    assert len(first["offers"]) == len(last["offers"]) == 1 and last["next_cursor"] is None
    assert all(len(wire.codec.encoded(page)) <= MAX_RELAY_METADATA_BYTES for page in (first, last))


def test_numeric_contract_signature_digest_and_canonical_size(relay):
    sent = []

    def transport(method, url, headers, body):
        sent.append(url)
        assert url == "https://relay.example.org/v2/controller/contract"
        doc = wire.loads(body)
        assert doc["payload_type"] == CONTROLLER_CONTRACT_TYPE
        assert ControllerContract.parse(doc).authentic(relay.controller_public_key)
        response = BytesIO(wire.codec.encoded(relay.dispatch(method, "/v2/controller/contract", doc)))
        response.status = 200
        return response

    client = RelayClient("https://relay.example.org", CONTROLLER, transport=transport)
    raw = wire.codec.encoded({"n": "0" * ((1 << 20) - 8)})
    digest = sha256(raw).hexdigest()
    path = "/v2/contracts/" + digest
    assert len(raw) == 1 << 20 and relay.dispatch("GET", path) is None
    for bad in (b'{"x": 1}', b'{"x":1,"x":1}', b"[]", raw + b" "):
        with pytest.raises(ValueError):
            client.publish_contract(bad)
    assert not sent
    forged = ControllerContract({"n": 0}).signed(WORKER)
    assert asyncio.run(post(relay, forged.canonical_bytes(), path="/v2/controller/contract")) == 403
    assert client.publish_contract(raw) and client.publish_contract(raw)
    assert relay.dispatch("GET", path) == raw
    assert relay.db.execute("SELECT ref,typeof(doc) FROM published WHERE kind='contract'").fetchall() == [(digest, "text")]
    with relay.db:
        relay.db.execute("UPDATE published SET doc='{}' WHERE kind='contract'")
    with pytest.raises(ValueError, match="digest"):
        relay.dispatch("GET", path)


@pytest.mark.parametrize("status", [400, 403, 404, 409, 410, 408, 429, 500, 503])
def test_relay_http_failure_classification(status):
    def transport(*args):
        response = BytesIO()
        response.status, response.headers = status, {"Retry-After": "19"}
        return response

    client = RelayClient("https://relay.example.org", CONTROLLER, transport=transport)
    if status in (400, 403, 404, 409):
        with pytest.raises(RelayPermanentError, match=str(status)) as error:
            client.poll()
        assert error.value.status_code == status
    elif status == 410:
        denied(410, client.send, client.queue, 1, "grant", {})
    else:
        with pytest.raises(ConnectionError) as refused:
            client.poll()
        assert refused.value.retry_after_s == 19


def test_signed_cancellation_survives_republish_and_blocks_start(relay, golden, clock):
    clock[0] = 1800000000
    offer = golden["boinc_offer"]
    args = dict(offer=offer, manifest=golden["manifest"])
    relay.push("offer", args)
    path = "/v2/offers/" + offer["campaign_id"]
    assert relay.dispatch("GET", path)["offers"]
    record = OfferCancellation("offer_cancel", offer["offer_id"], offer["boinc_wu_name"])
    with pytest.raises(wire.WorkerRefused):
        relay.push("offer_cancel", asdict(record.signed(WORKER)))
    with pytest.raises(ValueError):
        relay.push("offer_cancel", record.payload())
    assert relay.push("offer_cancel", asdict(record.signed(CONTROLLER))) == offer["offer_id"]
    relay.push("offer", args)
    assert relay.dispatch("GET", path)["offers"] == []
    with pytest.raises(wire.WorkerRefused, match="cancelled"):
        relay.submit("start", golden["supervisor_start"])
    assert not relay.db.execute("SELECT * FROM inbox").fetchall()


def test_rejection_is_bound_to_start_and_active_lease_wins(relay, golden):
    request = wire.SupervisorStartRequest.parse(golden["supervisor_start"])
    response = dict(id=request.sha256)
    rejection = wire.StartRejection(request.offer_id, request.manifest_sha256, request.worker_key_id,
                                    "START_REFUSED", NOW)
    with pytest.raises(wire.WorkerRefused):
        relay.push("start_reject", asdict(rejection.signed(WORKER)))
    relay.push("start_reject", asdict(replace(rejection, manifest_sha256="0" * 64).signed(CONTROLLER)))
    assert relay.submit("start", asdict(request)) == response
    rejection = rejection.signed(CONTROLLER)
    relay.push("start_reject", asdict(rejection))
    assert relay.submit("start", asdict(request)) == response | dict(rejected=asdict(rejection))
    relay.push("grant", golden["lease_grant"])
    assert relay.submit("start", asdict(request)) == response | dict(lease=golden["lease_grant"])


def test_public_status_rejects_unsafe_javascript_integers(golden):
    limit = 9007199254740991
    status = wire.PublicCampaignStatusSnapshot.parse(golden["status"])
    safe = replace(status, **{k: limit for k, v in asdict(status).items() if type(v) is int},
                   active_hardware_class_counts={"sm_120": limit})
    assert wire.PublicCampaignStatusSnapshot.parse(asdict(safe.signed(CONTROLLER))).authentic(
        wire.ed25519_public_key(CONTROLLER))
    for key, value in asdict(safe).items():
        if type(value) is int:
            with pytest.raises(ValueError, match=key):
                replace(safe, **{key: limit + 1})
    with pytest.raises(ValueError, match="hardware count"):
        replace(safe, active_hardware_class_counts={"sm_120": limit + 1})


def test_worker_single_authority_and_preflight_for_each_binding_call():
    source = (ROOT / "deploy/cloudflare/r2_upload_meter_worker.js").read_text()
    config = tomllib.loads((ROOT / "deploy/cloudflare/wrangler.toml").read_text())
    assert config["r2_buckets"][0]["binding"] == "R2_STAGING"
    assert config["durable_objects"]["bindings"] == [dict(name="R2_SPEND_METER", class_name="R2SpendMeterDO")]
    assert config["migrations"][0]["new_sqlite_classes"] == ["R2SpendMeterDO"]
    defaults = R2SpendCeilingConfig()
    for name in vars(defaults):
        assert config["vars"][name.upper()] == str(getattr(defaults, name))
    assert 'idFromName("global")' in source and 'crypto.subtle.verify("Ed25519"' in source
    reserve = source[source.index("  reserve(op, doc, digest, length)"):source.index("  async upload(")]
    assert "transactionSync(" in reserve and "PRIMARY KEY(token,rate)" in source
    assert reserve.index("SELECT * FROM uploads") < reserve.index("UPDATE meter") < reserve.index("INSERT INTO uploads")
    for cap in ("dailyBytes", "dailyA", "dailyB", "dailySpend", "staging"):
        assert reserve.index("this." + cap) < reserve.index("UPDATE meter")
    assert reserve.index("row.reads < this.maxReads") < reserve.index("UPDATE meter")
    assert reserve.index("prior.attempts < this.maxAttempts") < reserve.index("UPDATE meter")
    assert source.index('get("Content-Length")') < source.index('this.reserve("PUT", doc, digest, length)')
    assert "request.body, { sha256: digest" in source and ".arrayBuffer()" not in source
    assert 'reserve("DELETE")' not in source and source.count("R2_STAGING.delete(") == 1
    assert source.index("R2_STAGING.delete(") < source.index("removed.rowsWritten > 0") < source.index("staged=staged-?")
    for method, admission in (("put", '"PUT", doc, digest, length'), ("list", '"LIST"'),
                              ("get", "op, { object_key: key }"), ("head", "op, { object_key: key }")):
        call = "R2_STAGING." + method + "("
        assert source.count(call) == 1 and source.index("this.reserve(" + admission + ")") < source.index(call)
