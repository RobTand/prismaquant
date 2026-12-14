"""The Rust allocator must return an answer that Python can verify."""
import dataclasses
import hashlib
import json
import os
import shutil
import struct
import sys

import pytest

from prismaquant import tessera_allocator as ta

FAMILY = "TESSERA_E4M3_K1"
_ENGINE = ta._engine
REFUSAL = json.dumps({"schema": "prismaquant.tessera_allocator_rs.error.v1", "kind": "domain", "error": "x"})


@pytest.fixture(autouse=True)
def engine_env(monkeypatch):
    monkeypatch.delenv(ta.TESSERA_ALLOCATOR_RS_ENV, raising=False)
    monkeypatch.delenv("PQ_TESSERA_ALLOCATOR_RS_SHA256", raising=False)


@pytest.fixture(scope="module")
def menu():
    return [ta.build_tessera_allocator_candidate(
        "u", (256, 256), family=FAMILY, body_rate_q256=q, layout="tight", schedule=None,
        alphabets=None, predicted_dloss=loss, target_profile="research",
    ) for q, loss in ((256, 9.0), (512, 5.0), (1024, 3.0), (1536, 2.0), (2048, 1.5))]


def outcomes(menu, points=3):
    return (ta.tessera_pareto_frontier(menu).as_dict(), ta.tessera_rate_distortion_hull(menu).as_dict(),
            ta.adaptive_trellis_rate_surface(FAMILY, menu, max_new_points=points).as_dict())


def script(tmp_path, body, executable=True):
    path = tmp_path.resolve() / "engine"
    path.write_text(f"#!{sys.executable}\nimport json, sys\nrequest = json.load(sys.stdin)\n{body}\n")
    path.chmod(0o755 if executable else 0o644)
    return str(path)


def engine(monkeypatch, path):
    monkeypatch.setenv(ta.TESSERA_ALLOCATOR_RS_ENV, str(path))


@pytest.mark.parametrize("body", [
    "sys.exit(17)", "sys.exit(1)", "sys.exit(2)", "print('not json')", "print(json.dumps({'schema': 'other'}))",
    "print(json.dumps({'schema': 'prismaquant.tessera_allocator_rs.response.v1'}))",
    "sys.stderr.write('{}'); sys.exit(2)",
])
def test_a_configured_engine_fault_raises(tmp_path, monkeypatch, menu, body):
    engine(monkeypatch, script(tmp_path, body))
    with pytest.raises(RuntimeError):
        ta.tessera_pareto_frontier(menu)


def test_an_explicit_domain_refusal_fails_closed(tmp_path, monkeypatch, menu):
    engine(monkeypatch, script(tmp_path, f"sys.stderr.write({REFUSAL!r}); sys.exit(2)"))
    with pytest.raises(ta.TesseraEngineError, match="exited 2"):
        ta.tessera_pareto_frontier(menu)


def test_a_pinned_engine_runs_one_snapshot_per_public_call(tmp_path, monkeypatch, menu):
    expected = ta.adaptive_trellis_rate_surface(FAMILY, menu, max_new_points=3).as_dict()
    path = tmp_path / "allocator"
    shutil.copy(_ENGINE()[0], path)
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(ta, "locate_engine", lambda crate: (str(path), pin))
    ran, real = [], ta.subprocess.run

    def replace_after_first_op(argv, **kw):
        ran.append(argv[0])
        if len(ran) == 1:
            path.write_bytes(b"changed")
        return real(argv, **kw)

    monkeypatch.setattr(ta.subprocess, "run", replace_after_first_op)
    assert ta.adaptive_trellis_rate_surface(FAMILY, menu, max_new_points=3).as_dict() == expected
    assert len(ran) == 3 and all(name.startswith("/proc/self/fd/") for name in ran)
    with pytest.raises(ta.TesseraEngineError, match="does not hash to its pin"):
        ta.tessera_pareto_frontier(menu)


@pytest.mark.parametrize("points", [10**30, 10**4300], ids=["beyond-u64", "beyond-decimal-limit"])
def test_an_integer_outside_the_wire_subset_declines_before_the_engine(tmp_path, monkeypatch, menu, points):
    with pytest.raises(ta.TesseraEngineError, match="64-bit"):
        ta.adaptive_trellis_rate_surface(FAMILY, menu, max_new_points=points)


def test_requests_carry_binary64_bit_patterns_and_exact_fields(monkeypatch, menu):
    sent, real = [], ta.subprocess.run

    def record(argv, **kwargs):
        sent.append(json.loads(kwargs["input"]))
        return real(argv, **kwargs)

    monkeypatch.setattr(ta.subprocess, "run", record)
    outcomes(menu)
    assert [request["op"] for request in sent] == ["frontier", "frontier", "hull", "frontier", "hull", "refine"]
    first = sent[0]["candidates"][0]
    assert first["objective"] == struct.unpack("<Q", struct.pack("<d", 9.0))[0] == first["mean"]
    assert first["bytes"] == menu[0].memory_bytes and first["key"] == menu[0].allocator_key
    refine = sent[-1]
    assert refine["alpha"] is None and refine["observed"] == [256, 512, 1024, 1536, 2048]
    assert all(type(segment["width"]) is int for segment in refine["segments"])


def decimals(segments):
    return [[str(x) for m in (s.objective_marginal_loss_per_byte_exact, s.mean_marginal_loss_per_byte_exact)
             for x in (m.numerator, m.denominator)] for s in segments]


def reply(op, menu):
    """The reference's own answer, spelled as the engine would send it."""
    frontier = ta.tessera_pareto_frontier(menu)
    where = {id(record): position for position, record in enumerate(menu)}
    if op == "frontier":
        return {"schema": ta._RS_RESPONSE, "indices": [where[id(c)] for c in frontier.candidates],
                "marginals": decimals(frontier.segments)}
    if op == "hull":
        hull = ta.tessera_rate_distortion_hull(menu)
        inside = {id(c): i for i, c in enumerate(frontier.candidates)}
        return {"schema": ta._RS_RESPONSE, "indices": [inside[id(c)] for c in hull.candidates],
                "marginals": decimals(hull.segments)}
    hull = ta.tessera_rate_distortion_hull(menu)
    index = {s.cheaper_identity_sha256: i for i, s in enumerate(hull.segments)}
    rows = [([index[b["cheaper_identity_sha256"]], *b["q256_interval"], b["subdivision_depth"]],
             b["selected_for_refinement"]) for b in ta.adaptive_trellis_rate_surface(
                 FAMILY, menu, max_new_points=3).ranked_brackets]
    return {"schema": ta._RS_RESPONSE, "selected": [r for r, chosen in rows if chosen],
            "pending": [r for r, chosen in rows if not chosen]}


def drop_vertex(answer, menu):
    chain = ta.tessera_pareto_frontier(menu).candidates
    answer["indices"].pop(2)
    kept = [chain[i] for i in answer["indices"]]
    exact = [ta._exact_marginal_loss_per_byte(a.predicted_dloss_mean, b.predicted_dloss_mean,
                                              b.memory_bytes - a.memory_bytes, field="t")
             for a, b in zip(kept, kept[1:])]
    answer["marginals"] = [[str(x) for m in (e, e) for x in (m.numerator, m.denominator)] for e in exact]


def serve(monkeypatch, tmp_path, op, answer):
    real = ta._rust
    monkeypatch.setattr(ta, "_rust", lambda asked, engine, **body:
                        answer if asked == op else real(asked, engine, **body))


def test_candidate_digest_belongs_to_the_frozen_snapshot(menu, monkeypatch):
    candidate = menu[0]
    changed = dataclasses.replace(candidate, predicted_dloss_mean=8.0)
    assert changed.identity_sha256 != candidate.identity_sha256
    body = changed.as_dict()
    assert body.pop("identity_sha256") == ta._canonical_sha256(body)
    monkeypatch.setattr(ta.TesseraAllocatorCandidate, "_identity_body", lambda self: pytest.fail("rebuilt"))
    assert changed.identity_sha256 == ta._canonical_sha256(body)


@pytest.mark.parametrize("op,lie", [
    ("frontier", lambda r, m: r["indices"].pop()),
    ("frontier", lambda r, m: r["marginals"][0].__setitem__(0, str(int(r["marginals"][0][0]) + 1))),
    ("frontier", lambda r, m: r["marginals"][0].__setitem__(1, "1_0")),
    ("frontier", lambda r, m: r["indices"].reverse()),
    ("hull", lambda r, m: drop_vertex(r, m)),  # a supported vertex, with exact marginals for the new chord
    ("hull", lambda r, m: r["marginals"].reverse()),
    ("refine", lambda r, m: (r["selected"].clear(), r["pending"].clear())),
    ("refine", lambda r, m: r["selected"].reverse()),
    ("refine", lambda r, m: r["pending"].pop()),
    ("refine", lambda r, m: r["pending"].append(r["selected"].pop())),
])
def test_a_wrong_engine_answer_raises(tmp_path, monkeypatch, menu, op, lie):
    answer = reply(op, menu)
    lie(answer, menu)
    serve(monkeypatch, tmp_path, op, answer)
    with pytest.raises(RuntimeError):
        outcomes(menu)


def test_engine_path_is_validated_before_wire_eligibility(tmp_path, monkeypatch, menu):
    real = script(tmp_path, "pass")
    root = tmp_path.resolve()
    (root / "link").symlink_to(real)
    (root / "dir").symlink_to(root)
    os.mkfifo(root / "fifo")
    (root / "garbage").write_bytes(b"\x00\x01 not an executable")
    (root / "garbage").chmod(0o755)
    huge = ta.build_tessera_allocator_candidate(
        "u", (256, 256), family=FAMILY, body_rate_q256=256, layout="tight", schedule=None,
        alphabets=None, predicted_dloss=1.0, target_profile="research", sidecar_header_bytes=1 << 64)
    with pytest.raises(ta.TesseraEngineError, match="64-bit byte counts"):
        ta.tessera_pareto_frontier([huge])
    for bad in ("", "  ", "engine", "./engine", str(root / "link"), str(root / "dir" / "engine"),
                str(root / "fifo"), str(root), str(root / "missing"), script(tmp_path, "pass", executable=False)):
        monkeypatch.setenv(ta.TESSERA_ALLOCATOR_RS_ENV, bad)
        for records in (menu, [huge]):
            with pytest.raises(ta.TesseraEngineError):
                ta.tessera_pareto_frontier(records)
    engine(monkeypatch, root / "garbage")  # a valid path, but the kernel cannot run it
    with pytest.raises(ta.TesseraEngineError):
        ta.tessera_pareto_frontier(menu)


REPLY = ta._RS_RESPONSE
DECLINE = "prismaquant.tessera_allocator_rs.error.v1"


def one(monkeypatch, tmp_path, stdout=None, stderr=None):
    body = (f"sys.stdout.buffer.write({stdout!r})" if stdout is not None else "pass") + "\n"
    if stderr is not None:
        body += f"sys.stderr.buffer.write({stderr!r}); sys.exit(2)"
    engine(monkeypatch, script(tmp_path, body))
    return ta.tessera_pareto_frontier


@pytest.mark.parametrize("stdout", [
    b'{"schema":"%s","indices":[0],"marginals":[],"indices":[0]}' % REPLY.encode(),
    b'{"schema":"%s","indices":[0],"marginals":[],"extra":NaN}' % REPLY.encode(),
    b'{"schema":"%s","indices":[0],"marginals":[],"extra":1}' % REPLY.encode(),
    b'{"schema":"%s","indices":[0],"marginals":{}}' % REPLY.encode(),
    b'{"schema":"%s","indices":[0],"marginals":""}' % REPLY.encode(),
    b'{"schema":"%s","indices":{},"marginals":[]}' % REPLY.encode(),
    b'{"schema":"%s","indices":[0],"marginals":[]}\xff' % REPLY.encode(),
])
def test_a_reply_must_be_strict_json_with_exact_keys_and_list_types(tmp_path, monkeypatch, menu, stdout):
    with pytest.raises(ta.TesseraEngineError):
        one(monkeypatch, tmp_path, stdout=stdout)([menu[0]])


def test_a_strict_reply_is_accepted(tmp_path, monkeypatch, menu):
    reply = json.dumps({"schema": REPLY, "indices": [0], "marginals": []}).encode()
    assert one(monkeypatch, tmp_path, stdout=reply)([menu[0]]).candidates == (menu[0],)


@pytest.mark.parametrize("stderr", [
    b'{"schema":"%s","kind":"domain"}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"domain","kind":"domain","error":"x"}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"domain","error":NaN}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"domain","error":""}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"domain","error":"x","extra":1}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"protocol","error":"x"}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"domain","error":"\xff"}' % DECLINE.encode(),
    b'{"schema":"%s","kind":"domain","error":"\\ud800"}' % DECLINE.encode(),
])
def test_an_exit_two_decline_must_be_exact(tmp_path, monkeypatch, menu, stderr):
    with pytest.raises(ta.TesseraEngineError):
        one(monkeypatch, tmp_path, stderr=stderr)([menu[0]])


def test_an_execute_only_binary_is_accepted_by_the_path_check(tmp_path, monkeypatch, menu):
    path = tmp_path.resolve() / "engine"
    shutil.copy(shutil.which("false"), path)
    path.chmod(0o100)
    engine(monkeypatch, path)
    with pytest.raises(ta.TesseraEngineError, match="exited 1"):
        ta.tessera_pareto_frontier(menu)


def test_a_denied_record_with_nan_metadata_still_fails_the_identity_digest(menu, monkeypatch):
    monkeypatch.setattr(ta, "validate_tessera_tensor_payload_breakdown",
                        lambda footprint: {**footprint, "note": float("nan")})
    with pytest.raises(ValueError):
        dataclasses.replace(menu[0], servability=dataclasses.replace(menu[0].servability, capability_legal=False))
