"""On-policy calibration / held-out evaluation traces (#6196): banks, packing, disjointness, stage wiring."""
import copy
import json
import os
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace
import urllib.error

import pytest
import torch
from safetensors.torch import load, save

from prismaquant import on_policy_prompts, on_policy_traces as traces
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.on_policy_prompts import DOMAINS, NGRAM_N, prompt_bank, prompt_ngrams, prompt_pack_sha256, prompt_text
from prismaquant.on_policy_sampling import ChatSampler, CompletionsSampler, Request, Sampling
from prismaquant.on_policy_traces import (
    TraceConfig, TraceDisjointnessError, bind_ids, generate_pair, generate_trace, verify_disjoint)
from prismaquant.on_policy_verify import completion_scope
from prismaquant.tensor_digests import token_ids_int32_sha256
from prismaquant.tokenizer_identity import build_tokenizer_identity

IMAGE = "registry.example/vllm@sha256:" + "a" * 64


def _model_dir(tmp_path, name="model"):
    root = tmp_path / name
    root.mkdir(exist_ok=True)
    (root / "config.json").write_bytes(b'{"architectures": ["Fake"]}')
    (root / "tokenizer.json").write_bytes(b'{"model": {}}')
    (root / "model.safetensors").write_bytes(b"weights")
    return root


def _checkpoint_oracle(directory):
    """An independent spelling of the checkpoint identity: config, index and every weight shard by SHA-256."""
    names = ["config.json", *(["model.safetensors.index.json"] if (directory / "model.safetensors.index.json").exists() else []),
             *sorted(p.name for p in directory.glob("*.safetensors"))]
    files = {name: bytes_sha256hex((directory / name).read_bytes()) for name in names}
    return dict(files=files, sha256=codec.sha256(files))


class FakeModel:
    def __init__(self, directory):
        self.model_id = directory.name
        self.tokenizer_sha256 = build_tokenizer_identity(directory)["content_sha256"]
        self.checkpoint = _checkpoint_oracle(directory)

    def render(self, messages, tools, template_kwargs):
        text = " ".join(m["content"] for m in messages) + "".join(t["function"]["name"] for t in tools)
        return [1] + [ord(c) % 251 + 2 for c in text] + [2]

    def decode(self, ids):
        return " ".join(map(str, ids))


class FakeSampler:
    serving = {"backend": "hf", "device": "cpu"}

    def complete(self, request, sampling, seed):
        return [(seed * 31 + k * 17 + sum(request.prompt_ids)) % 500 + 3 for k in range(30)] + [2]


CONFIG = TraceConfig(seq_len=64, target_tokens=640, sampling=Sampling(0.7, 0.95, 32, 5))


def _trace(tmp_path, split="calibration", model=None):
    model = model or FakeModel(_model_dir(tmp_path))
    return generate_trace(model, FakeSampler(), split, CONFIG, backend="hf")


def _pair(tmp_path):
    out = tmp_path / "pair"
    pins = generate_pair(FakeModel(_model_dir(tmp_path)), FakeSampler(), CONFIG, out, backend="hf",
                         eval_target_tokens=256)
    return out, pins


def _manifests(tmp_path):
    out, _ = _pair(tmp_path)
    (cal, cal_ids), (held, held_ids) = (traces.load_trace(out / s) for s in ("calibration", "held_out_eval"))
    return cal, held, cal_ids, held_ids


def test_banks_cover_five_domains_and_share_nothing():
    cal, held = prompt_bank("calibration"), prompt_bank("held_out_eval")
    assert {p["domain"] for p in cal} == {p["domain"] for p in held} == set(DOMAINS)
    assert len({p["prompt_id"] for p in cal} | {p["prompt_id"] for p in held}) == len(cal) + len(held)
    assert {prompt_text(p) for p in cal}.isdisjoint({prompt_text(p) for p in held})
    cal_grams = set().union(*(prompt_ngrams(prompt_text(p)) for p in cal))
    assert all(cal_grams.isdisjoint(prompt_ngrams(prompt_text(p))) for p in held)
    tool_names = lambda bank: {t["function"]["name"] for p in bank for t in p["tools"]}
    assert tool_names(cal) and tool_names(cal).isdisjoint(tool_names(held))
    assert prompt_pack_sha256(prompt_bank("calibration")) == prompt_pack_sha256(cal) != prompt_pack_sha256(held)
    assert {p["domain"]: p["template_kwargs"] for p in cal}["reasoning"] == {"enable_thinking": True}


def test_trace_packs_full_rows_with_pact_identity(tmp_path):
    model = FakeModel(_model_dir(tmp_path))
    trace = generate_trace(model, FakeSampler(), "calibration", CONFIG, backend="hf")
    m = trace.manifest
    assert list(trace.ids.shape) == [10, 64] and trace.ids.dtype == torch.int64
    assert sum(m["domain_tokens"].values()) == 640 and set(m["domain_tokens"]) == set(DOMAINS)
    assert m["packed_ids_sha256"] == token_ids_int32_sha256(trace.ids) == trace.calibration["fit_ids_sha256"]
    assert trace.calibration["fit_tokens"] == 640 and len(m["row_sha256"]) == 10 and m["dropped_tokens"] >= 0
    assert m["split_role"] == "calibration" and m["sampling"]["seed"] == 5
    assert m["tokenizer_sha256"] == model.tokenizer_sha256 and m["checkpoint"] == model.checkpoint
    assert m["serving"] == {"backend": "hf", "device": "cpu"} and m["prompt_pack"]["ngram_n"] == NGRAM_N
    assert m["prompt_pack"]["sha256"] == prompt_pack_sha256(m["prompt_pack"]["prompts"])
    again = generate_trace(model, FakeSampler(), "calibration", CONFIG, backend="hf")
    assert again.manifest == m and torch.equal(again.ids, trace.ids)
    other = generate_trace(model, FakeSampler(), "calibration",
                           TraceConfig(64, 640, Sampling(0.7, 0.95, 32, 6)), backend="hf")
    assert other.manifest["packed_ids_sha256"] != m["packed_ids_sha256"]


@pytest.mark.parametrize("backend,server", [("completions", CompletionsSampler), ("chat", ChatSampler)])
@pytest.mark.parametrize("kept,sequences,dropped", [(24, 8, 0), (16, 6, 2)])
def test_concurrent_http_publishes_the_serial_bytes(tmp_path, backend, server, kept, sequences, dropped):
    owner = threading.current_thread()
    rendered, decoded = [], []

    class Tokenizer(FakeModel):
        def render(self, messages, tools, template_kwargs):
            assert threading.current_thread() is owner
            assert len(rendered) // width * width == len(decoded)
            rendered.append(messages)
            return [7]

        def decode(self, ids):
            assert threading.current_thread() is owner
            decoded.append(ids[1])
            return super().decode(ids)

    model = Tokenizer(_model_dir(tmp_path))
    sampling = Sampling(seed=50)
    outputs = []
    for width in (1, 4):
        barrier = threading.Barrier(width, timeout=15)
        finished = [threading.Event() for _ in range(8)]
        responses, threads = [], []
        rendered.clear()
        decoded.clear()

        def post(path, payload):
            seed = payload["seed"]
            index = seed - sampling.seed
            assert 0 <= index < 8
            if width == 1:
                assert threading.current_thread() is owner
            else:
                assert threading.current_thread() is not owner
                barrier.wait()
                if index % width < width - 1:
                    assert finished[index + 1].wait(15)
            responses.append(index)
            threads.append(threading.current_thread())
            finished[index].set()
            return dict(model="m", prompt_token_ids=[7], choices=[{"token_ids": [seed, 9]}],
                        usage={"completion_tokens": 2})

        sampler = server(post, "m", IMAGE)
        trace = generate_trace(model, sampler, "calibration", TraceConfig(4, kept, sampling, concurrency=width),
                               backend=backend)
        assert responses == (list(range(sequences)) if width == 1 else [3, 2, 1, 0, 7, 6, 5, 4])
        if width > 1:
            assert all(not thread.is_alive() for thread in threads)
        assert decoded == list(range(50, 50 + sequences))
        assert trace.ids.flatten().tolist() == [t for seed in decoded for t in (7, seed, 9)][:kept]
        assert trace.manifest["sequences"] == sequences and trace.manifest["dropped_tokens"] == dropped
        assert sampler.seen_models == {"m"}
        root = tmp_path / str(width)
        traces.write_trace(trace, root)
        outputs.append({p.name: p.read_bytes() for p in root.iterdir()})
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("kept,failed_index", [(1, None), (512, 1)])
def test_concurrent_errors_follow_the_consumed_prefix(tmp_path, kept, failed_index):
    model = FakeModel(_model_dir(tmp_path))
    later = threading.Event()
    errors = [RuntimeError(f"request {i}") for i in range(3)]

    def post(path, payload):
        i = payload["seed"]
        if i == 2:
            later.set()
            raise errors[2]
        assert later.wait(15)
        if i == 1:
            raise errors[1]
        return dict(model="m", choices=[{"token_ids": [11]}], usage={"completion_tokens": 1})

    sampler = CompletionsSampler(post, "m", IMAGE)
    config = TraceConfig(1, kept, concurrency=3)
    if failed_index is None:
        trace = generate_trace(model, sampler, "calibration", config, backend="completions")
        assert trace.manifest["sequences"] == 1 and trace.ids.tolist() == [[1]]
    else:
        with pytest.raises(RuntimeError) as raised:
            generate_trace(model, sampler, "calibration", config, backend="completions")
        assert raised.value is errors[failed_index]


def test_failed_first_request_does_not_record_a_later_model(tmp_path):
    second = threading.Event()

    def post(path, payload):
        if payload["seed"] == 0:
            assert second.wait(15)
            raise OSError("first request failed")
        second.set()
        return dict(model="m", choices=[{"token_ids": [11]}], usage={"completion_tokens": 1})

    sampler = CompletionsSampler(post, "m", IMAGE)
    with pytest.raises(OSError, match="first request failed"):
        generate_trace(FakeModel(_model_dir(tmp_path)), sampler, "calibration",
                       TraceConfig(1, 1, concurrency=2), backend="completions")
    assert sampler.seen_models == set()


@pytest.mark.parametrize("kept", [1, 512])
def test_render_failure_obeys_the_same_stop_index(tmp_path, kept):
    error = ValueError("cannot render second prompt")
    calls = []

    class Tokenizer(FakeModel):
        def render(self, messages, tools, template_kwargs):
            calls.append(messages)
            if len(calls) == 2:
                raise error
            return [7]

    def post(path, payload):
        return dict(model="m", choices=[{"token_ids": [11]}], usage={"completion_tokens": 1})

    model = Tokenizer(_model_dir(tmp_path))
    sampler = CompletionsSampler(post, "m", IMAGE)
    config = TraceConfig(1, kept, concurrency=4)
    if kept == 1:
        trace = generate_trace(model, sampler, "calibration", config, backend="completions")
        assert trace.ids.tolist() == [[7]]
    else:
        with pytest.raises(ValueError) as raised:
            generate_trace(model, sampler, "calibration", config, backend="completions")
        assert raised.value is error


@pytest.mark.parametrize("width", [0, -1, True, False, 1.0, "2", None, sys.maxsize + 1])
def test_trace_refuses_invalid_concurrency(width):
    with pytest.raises(ValueError, match="concurrency"):
        TraceConfig(concurrency=width)


def test_concurrency_refuses_unsupported_samplers_before_submission(tmp_path):
    called = []

    class CustomSampler(FakeSampler):
        def complete(self, request, sampling, seed):
            called.append(seed)
            return super().complete(request, sampling, seed)

    model = FakeModel(_model_dir(tmp_path))
    with pytest.raises(ValueError, match="CompletionsSampler or ChatSampler"):
        generate_trace(model, CustomSampler(), "calibration", TraceConfig(1, 1, concurrency=2), backend="completions")
    assert called == []


@pytest.mark.parametrize("mode", ["early_stop", "earliest_error"])
def test_discarded_in_flight_request_is_cancelled_before_join(tmp_path, mode):
    started = threading.Event()
    aborted = threading.Event()
    boom = LookupError("first request failed")

    class CancellablePost:
        def __call__(self, path, payload):
            raise AssertionError("concurrent server sampler must use post_cancellable")

        def post_cancellable(self, path, payload, cancel):
            if payload["seed"] == 0:
                assert started.wait(15)
                if mode == "earliest_error":
                    raise boom
                return dict(model="m", choices=[{"token_ids": [11]}], usage={"completion_tokens": 1})
            cancel.register(aborted.set)
            started.set()
            assert aborted.wait(15)
            raise RuntimeError("cancelled worker exited")

    sampler = CompletionsSampler(CancellablePost(), "m", IMAGE)
    model = FakeModel(_model_dir(tmp_path))
    config = TraceConfig(1, 1, concurrency=2)
    if mode == "early_stop":
        trace = generate_trace(model, sampler, "calibration", config, backend="completions")
        assert trace.manifest["sequences"] == 1
        assert sampler.seen_models == {"m"}
    else:
        with pytest.raises(LookupError) as raised:
            generate_trace(model, sampler, "calibration", config, backend="completions")
        assert raised.value is boom
        assert sampler.seen_models == set()
    assert aborted.is_set()


@pytest.mark.parametrize("mode,stall_after_headers", [
    ("early_stop", False),
    ("early_stop", True),
    ("http_error", True),
])
def test_http_post_aborts_stalled_discarded_socket_request(tmp_path, mode, stall_after_headers):
    stalled_ready = threading.Event()
    stalled_closed = threading.Event()
    stalled_timed_out = threading.Event()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(4)
    server.settimeout(15)
    stop_server = threading.Event()
    handlers = []

    def _read_request(conn):
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                break
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        length = 0
        for line in head.decode("latin1").splitlines()[1:]:
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
        while len(rest) < length:
            chunk = conn.recv(4096)
            if not chunk:
                break
            rest += chunk
        return json.loads(rest[:length])

    def _handle(conn):
        conn.settimeout(15)
        try:
            payload = _read_request(conn)
            if payload["seed"] == 0:
                assert stalled_ready.wait(15)
                if mode == "http_error":
                    body = b'{"error": "boom"}'
                    conn.sendall(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: "
                                 + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
                else:
                    body = json.dumps(dict(model="m", choices=[{"token_ids": [11]}],
                                           usage={"completion_tokens": 1})).encode()
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                                 + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)
                return
            if stall_after_headers:
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             b"Content-Length: 4096\r\nConnection: close\r\n\r\n{\"partial\":")
            stalled_ready.set()
            while not stop_server.is_set():
                try:
                    data = conn.recv(1)
                except TimeoutError:
                    stalled_timed_out.set()
                    return
                except OSError:
                    stalled_closed.set()
                    return
                if not data:
                    stalled_closed.set()
                    return
        finally:
            conn.close()

    def _accept_loop():
        for _ in range(2):
            try:
                conn, _ = server.accept()
            except OSError:
                break
            t = threading.Thread(target=_handle, args=(conn,), daemon=True)
            t.start()
            handlers.append(t)

    acceptor = threading.Thread(target=_accept_loop, daemon=True)
    acceptor.start()
    try:
        sampler = CompletionsSampler(traces._http_post(f"http://127.0.0.1:{port}"), "m", IMAGE)
        model = FakeModel(_model_dir(tmp_path))
        config = TraceConfig(1, 1, concurrency=2)
        if mode == "early_stop":
            trace = generate_trace(model, sampler, "calibration", config, backend="completions")
            assert trace.manifest["sequences"] == 1
        else:
            with pytest.raises(urllib.error.HTTPError) as raised:
                generate_trace(model, sampler, "calibration", config, backend="completions")
            assert raised.value.code == 500
        assert stalled_closed.wait(15)
        assert not stalled_timed_out.is_set()
    finally:
        stop_server.set()
        server.close()
        acceptor.join(timeout=5)
        for t in handlers:
            t.join(timeout=5)


@pytest.mark.parametrize("phase", ["connect", "handshake"])
def test_https_cancel_during_setup(monkeypatch, phase):
    import ssl
    from prismaquant.on_policy_sampling import RequestCancellation

    cancel = RequestCancellation()
    post = traces._http_post("https://example.invalid")
    client, server = socket.socketpair()
    started = threading.Event()
    recv = socket.socket.recv
    def connect(sock, address):
        if phase == "connect":
            started.set()
            recv(sock, 1)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ())])
    monkeypatch.setattr(socket, "socket", lambda *args: client)
    monkeypatch.setattr(ssl.SSLSocket, "connect", connect)
    errors = []
    def send():
        try:
            post.post_cancellable("/completions", {}, cancel)
        except OSError as exc:
            errors.append(exc)

    with server, client:
        server.settimeout(15)
        worker = threading.Thread(target=send)
        worker.start()
        try:
            if phase == "connect":
                assert started.wait(15)
            else:
                assert server.recv(8192).startswith(b"\x16\x03")  # TLS ClientHello, no server reply.
            cancel.cancel()
            assert server.recv(1) == b""
        finally:
            server.close()
            worker.join(15)
        assert not worker.is_alive() and len(errors) == 1
        assert not isinstance(errors[0], TimeoutError)


def test_generate_pair_concurrent_matches_serial_every_published_file(tmp_path):
    published = ("calibration/ids.safetensors", "calibration/calibration.json", "calibration/manifest.json",
                 "held_out_eval/ids.safetensors", "held_out_eval/calibration.json", "held_out_eval/manifest.json",
                 "source_token_spans.json", "pins.json")
    model = FakeModel(_model_dir(tmp_path))
    outputs = []
    for width in (1, 4):
        def post(path, payload):
            seed = payload["seed"]
            return dict(model="m", choices=[{"token_ids": [seed + 10, seed + 20]}],
                        usage={"completion_tokens": 2})

        sampler = CompletionsSampler(post, "m", IMAGE)
        out = tmp_path / f"pair_{width}"
        # 128 tokens reach past each split's first prompt, so the pair has completion targets to publish.
        generate_pair(model, sampler, TraceConfig(16, 128, Sampling(0.7, 0.95, 16, 7), concurrency=width),
                      out, backend="completions", eval_target_tokens=128)
        outputs.append({rel: (out / rel).read_bytes() for rel in published})
    assert outputs[0] == outputs[1]


def test_hf_refuses_concurrency_before_loading_or_sampling(tmp_path):
    with pytest.raises(ValueError, match="hf"):
        generate_trace(None, None, "calibration", TraceConfig(concurrency=2), backend="hf")
    with pytest.raises(ValueError, match="hf"):
        traces.main(["generate", "--model", str(tmp_path), "--out", str(tmp_path), "--backend", "hf",
                     "--concurrency", "2"])


def test_cli_concurrency_applies_to_both_splits(monkeypatch, tmp_path):
    from prismaquant import on_policy_sampling

    owner = threading.current_thread()
    barrier = threading.Barrier(4, timeout=15)

    def post(path, payload):
        assert threading.current_thread() is not owner
        barrier.wait()
        return dict(model="m", choices=[{"token_ids": [payload["seed"] + 3] * 40}], usage={"completion_tokens": 40})

    monkeypatch.setattr(on_policy_sampling, "HfTokenizer", FakeModel)
    monkeypatch.setattr(traces, "_http_post", lambda base_url: post)
    out = tmp_path / "output"
    args = ["generate", "--model", str(_model_dir(tmp_path)), "--out", str(out), "--backend", "completions",
            "--served-model-name", "m", "--serving-image", IMAGE, "--seq-len", "64",
            "--target-tokens", "128", "--eval-target-tokens", "128", "--concurrency"]
    with pytest.raises(ValueError, match="concurrency"):
        traces.main([*args, "0"])
    assert traces.main([*args, "4"]) == 0
    fit, gate = traces.verify_published_traces(out)
    assert (fit["rows"], gate["rows"]) == (2, 2)


def test_pair_files_are_exactly_pact_inputs(tmp_path):
    out, pins = _pair(tmp_path)
    for split in ("calibration", "held_out_eval"):
        raw = (out / split / "ids.safetensors").read_bytes()
        assert bytes_sha256hex(raw) == pins[split]["ids"]["sha256"]
        assert set(load(raw)) == {"input_ids", "completion_mask"}
    contract = json.loads((out / "source_token_spans.json").read_bytes())
    assert contract.keys() == {"fit", "gate"}
    assert contract["fit"]["ids_sha256"] == pins["calibration"]["ids"]["sha256"]
    manifest, ids = traces.load_trace(out / "calibration")
    assert manifest["ids_file_sha256"] == pins["calibration"]["ids"]["sha256"] and ids.shape[0] == manifest["rows"]
    assert json.loads((out / "calibration" / "calibration.json").read_bytes())["fit_ids_sha256"] == manifest["packed_ids_sha256"]
    assert traces.main(["verify", str(out)]) == 0


def test_pair_publication_recovers_from_interrupted_write(tmp_path, monkeypatch):
    publish = traces._publish
    def interrupt(root, name, raw):
        publish(root, name, raw)
        assert name == "ids.safetensors" and not (tmp_path / "pair").exists()
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(traces, "_publish", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            _pair(tmp_path)
    assert list(tmp_path.iterdir()) == [tmp_path / "model"]
    out, pins = _pair(tmp_path)
    monkeypatch.setattr(traces, "generate_trace", lambda *a, **kw: pytest.fail("sampled again"))
    with pytest.raises(FileExistsError):
        _pair(tmp_path)
    assert json.loads((out / "pins.json").read_bytes()) == pins
    traces.verify_published_traces(out)


def test_pair_spans_satisfy_the_pact_span_check(tmp_path):
    from prismaquant.pact_campaign_receipt import check_source_spans

    out, _ = _pair(tmp_path)
    contract = json.loads((out / "source_token_spans.json").read_bytes())
    populations = {k: load((out / s / "ids.safetensors").read_bytes())["input_ids"]
                   for k, s in (("fit", "calibration"), ("gate", "held_out_eval"))}
    check_source_spans(populations, {k: v["rows"] for k, v in contract.items()})


def test_generation_refuses_colliding_banks(monkeypatch, tmp_path):
    monkeypatch.setattr(on_policy_prompts, "prompt_bank", lambda split: prompt_bank("calibration"))
    with pytest.raises(TraceDisjointnessError) as raised:
        generate_pair(FakeModel(_model_dir(tmp_path)), FakeSampler(), CONFIG, tmp_path / "bad", backend="hf")
    assert raised.value.field == "prompt_pack"
    assert not (tmp_path / "bad").exists()


def _retag(manifest, **fields):
    manifest = copy.deepcopy(manifest)
    manifest.update(fields)
    return manifest


def test_disjoint_pair_passes(tmp_path):
    cal, held, cal_ids, held_ids = _manifests(tmp_path)
    verify_disjoint(cal, held, calibration_ids=cal_ids, held_out_ids=held_ids)


@pytest.mark.parametrize("case", [
    "split_missing", "split_swapped", "split_identical", "model_id", "tokenizer_sha256", "checkpoint", "serving",
    "pack_sha_tampered", "pack_shared", "row_overlap", "ids_not_manifest"])
def test_every_overlap_refuses_naming_its_field(tmp_path, case):
    cal, held, cal_ids, held_ids = _manifests(tmp_path)
    ids = {}
    if case == "split_missing":
        held = {k: v for k, v in held.items() if k != "split_role"}
        field = "held_out.split_role"
    elif case == "split_swapped":
        cal, held = held, cal
        field = "calibration.split_role"
    elif case == "split_identical":
        held = _retag(held, split_role="calibration")
        field = "held_out.split_role"
    elif case in ("model_id", "serving"):
        held = _retag(held, **{case: "other" if case == "model_id" else {"backend": "hf", "device": "cuda"}})
        field = case
    elif case == "tokenizer_sha256":
        held = _retag(held, tokenizer_sha256="2" * 64)
        field = case
    elif case == "checkpoint":
        files = dict(held["checkpoint"]["files"], **{"model.safetensors": "3" * 64})
        held = _retag(held, checkpoint=dict(files=files, sha256=codec.sha256(files)))
        field = case
    elif case == "pack_sha_tampered":
        held = _retag(held, prompt_pack=dict(held["prompt_pack"], sha256="3" * 64))
        field = "held_out.prompt_pack.sha256"
    elif case == "pack_shared":
        held = _retag(held, prompt_pack=copy.deepcopy(cal["prompt_pack"]))
        field = "held_out.prompt_pack.id"
    elif case == "row_overlap":
        held = _retag(held, row_sha256=[cal["row_sha256"][0]] + held["row_sha256"][1:])
        field = "row_sha256"
    else:
        ids = dict(calibration_ids=cal_ids, held_out_ids=held_ids.flip(0))
        field = "row_sha256"
    with pytest.raises(TraceDisjointnessError) as raised:
        verify_disjoint(cal, held, **ids)
    assert raised.value.field == field and field in str(raised.value)


def _collide(monkeypatch, tmp_path, edit):
    """Manifests whose held-out bank was edited and is self-consistent, so only the overlap checks can refuse."""
    model = FakeModel(_model_dir(tmp_path))
    real = on_policy_prompts.prompt_bank

    def bank(split):
        prompts = copy.deepcopy(real(split))
        if split == "held_out_eval":
            edit(prompts, real("calibration"))
        return prompts

    monkeypatch.setattr(on_policy_prompts, "prompt_bank", bank)
    return [generate_trace(model, FakeSampler(), s, CONFIG, backend="hf").manifest for s in ("calibration", "held_out_eval")]


@pytest.mark.parametrize("field, edit", [
    ("prompt_id", lambda held, cal: held[0].update(prompt_id=cal[0]["prompt_id"])),
    ("prompt_text", lambda held, cal: held[0].update(
        messages=[{"role": "user", "content": cal[0]["messages"][0]["content"].upper() + "  "}], tools=[])),
    ("prompt_ngram", lambda held, cal: held[0].update(messages=[{"role": "user", "content": "Unrelated opening. " + " ".join(
        cal[0]["messages"][0]["content"].split()[:NGRAM_N]) + " and an unrelated ending."}], tools=[])),
])
def test_prompt_overlaps_refuse_in_the_verifier(monkeypatch, tmp_path, field, edit):
    cal, held = _collide(monkeypatch, tmp_path, edit)
    with pytest.raises(TraceDisjointnessError) as raised:
        verify_disjoint(cal, held)
    assert raised.value.field == field


# -- P1-2: token digests ----------------------------------------------------------------------------------------------


def test_bind_ids_checks_dtype_range_and_the_packed_digest(tmp_path):
    cal, _, cal_ids, _ = _manifests(tmp_path)
    bind_ids(cal, cal_ids)
    bind_ids(cal, cal_ids.to(torch.int32))
    with pytest.raises(TraceDisjointnessError) as raised:
        bind_ids(dict(cal, packed_ids_sha256="0" * 64), cal_ids)
    assert raised.value.field == "packed_ids_sha256"
    for bad in (cal_ids.float(), cal_ids.bool(), cal_ids.to(torch.int16)):
        with pytest.raises(TraceDisjointnessError) as raised:
            bind_ids(cal, bad)
        assert raised.value.field == "dtype"
    wide = cal_ids.clone()
    wide[0, 0] = 2 ** 32 + int(cal_ids[0, 0])  # wraps to the same int32 after the cast
    with pytest.raises(TraceDisjointnessError) as raised:
        bind_ids(cal, wide)
    assert raised.value.field == "token_range"


def test_stage4_style_binding_refuses_a_stale_packed_digest(tmp_path):
    cal, held, cal_ids, held_ids = _manifests(tmp_path)
    with pytest.raises(TraceDisjointnessError) as raised:
        verify_disjoint(cal, dict(held, packed_ids_sha256="0" * 64), calibration_ids=cal_ids, held_out_ids=held_ids)
    assert raised.value.field == "packed_ids_sha256"


def test_published_verify_checks_pins_and_calibration_records(tmp_path):
    out, _ = _pair(tmp_path)
    traces.verify_published_traces(out)
    record = out / "calibration" / "calibration.json"
    good = record.read_bytes()
    record.write_bytes(good.replace(b'"fit_tokens":640', b'"fit_tokens":639'))
    assert record.read_bytes() != good
    with pytest.raises(TraceDisjointnessError) as raised:
        traces.verify_published_traces(out)
    assert raised.value.field == "pins.calibration.calibration"
    with pytest.raises(TraceDisjointnessError) as raised:
        traces.load_trace(out / "calibration")
    assert raised.value.field == "calibration.json"
    record.write_bytes(good)
    traces.verify_published_traces(out)
    (out / "source_token_spans.json").write_bytes(b"{}")
    with pytest.raises(TraceDisjointnessError):
        traces.verify_published_traces(out)


def _repin(out, edit):
    pins = json.loads((out / "pins.json").read_bytes())
    edit(pins)
    (out / "pins.json").write_bytes(codec.encoded(pins))


@pytest.mark.parametrize("case", ["ids_pin_names_the_other_split", "missing_manifest_pin", "spans_byte_count", "extra_pin",
                                  "pin_path_traversal"])
def test_published_verify_binds_each_pin_to_the_exact_file_it_loads(tmp_path, case):
    out, _ = _pair(tmp_path)
    if case == "ids_pin_names_the_other_split":
        def edit(pins):
            pins["calibration"]["ids"] = dict(pins["held_out_eval"]["ids"], path="../held_out_eval/ids.safetensors")
    elif case == "missing_manifest_pin":
        def edit(pins):
            del pins["calibration"]["manifest"]
    elif case == "spans_byte_count":
        def edit(pins):
            pins["source_token_spans"]["byte_count"] += 1
    elif case == "extra_pin":
        def edit(pins):
            pins["held_out_eval"]["extra"] = pins["held_out_eval"]["ids"]
    else:
        def edit(pins):
            pins["held_out_eval"]["manifest"]["path"] = "../calibration/manifest.json"
    _repin(out, edit)
    with pytest.raises(TraceDisjointnessError) as raised:
        traces.verify_published_traces(out)
    assert raised.value.field.startswith("pins")


# -- P1-3: a manifest cannot weaken its own overlap check ---------------------------------------------------------------


def _with_pack(manifest, **pack):
    pack = dict(manifest["prompt_pack"], **pack)
    if "prompts" in pack:
        pack["sha256"] = prompt_pack_sha256(pack["prompts"])
    return _retag(manifest, prompt_pack=pack)


@pytest.mark.parametrize("case", ["empty_bank", "trimmed_bank", "huge_ngram", "foreign_prompt_id", "no_used_prompts"])
def test_manifest_cannot_weaken_its_overlap_check(tmp_path, case):
    cal, held, _, _ = _manifests(tmp_path)
    if case == "empty_bank":
        held = _with_pack(held, prompts=[])
        field = "held_out.prompt_pack.prompts"
    elif case == "trimmed_bank":
        held = _with_pack(held, prompts=held["prompt_pack"]["prompts"][:3])
        field = "held_out.prompt_pack.prompts"
    elif case == "huge_ngram":
        cal, held = (_with_pack(m, ngram_n=10_000) for m in (cal, held))
        field = "calibration.prompt_pack.ngram_n"
    elif case == "foreign_prompt_id":
        held = _retag(held, used_prompt_ids=["held_out_eval/chat/9999"])
        field = "held_out.used_prompt_ids"
    else:
        held = _retag(held, used_prompt_ids=[])
        field = "held_out.used_prompt_ids"
    with pytest.raises(TraceDisjointnessError) as raised:
        verify_disjoint(cal, held)
    assert raised.value.field == field


def _served(**over):
    return dict(backend="/v1/completions", served_model_name="m", image=IMAGE, response_models=["m"]) | over


def test_server_serving_provenance_is_enforced_on_the_manifest(tmp_path):
    cal, held, _, _ = _manifests(tmp_path)
    cal = _retag(cal, serving=_served(), backend="completions")
    verify_disjoint(cal, _retag(held, serving=_served(), backend="completions"))
    for bad in (_served(image="registry.example/vllm:latest"), _served(image=None), _served(response_models=["m", "other"]),
                _served(response_models=[]), _served(served_model_name=""), _served(backend="/v1/other")):
        with pytest.raises(TraceDisjointnessError) as raised:
            verify_disjoint(cal, _retag(held, serving=bad, backend="completions"))
        assert raised.value.field == "held_out.serving", bad


@pytest.mark.parametrize(("backend", "sampler", "other"), [
    ("completions", CompletionsSampler, "chat"), ("chat", ChatSampler, "completions")])
def test_manifest_backend_and_serving_backend_are_one_pair(tmp_path, backend, sampler, other):
    """#6199: the server image and model rules follow ``serving.backend``, so a second name cannot select other rules."""
    cal, held, _, _ = _manifests(tmp_path)
    local, served = held["serving"], _served(backend=sampler.path)
    verify_disjoint(_retag(cal, serving=served, backend=backend), _retag(held, serving=served, backend=backend))
    for forged in (dict(backend=backend, serving=local),  # names a server and records the local backend: no image rule
                   dict(backend="hf", serving=served), dict(backend=other, serving=served),
                   dict(backend=sampler.path, serving=served), dict(backend="fake"), dict(backend=None), dict(backend=["hf"])):
        with pytest.raises(TraceDisjointnessError) as raised:
            verify_disjoint(cal, _retag(held, **forged))
        assert raised.value.field == "held_out.serving", forged
    with pytest.raises(TraceDisjointnessError) as raised:
        verify_disjoint(cal, {k: v for k, v in held.items() if k != "backend"})
    assert raised.value.field == "held_out.schema" and "backend" in str(raised.value)


# -- samplers: P1-4 identity, P1-5 prompt echo ------------------------------------------------------------------------


class _Server:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, path, payload):
        self.calls.append((path, payload))
        return self.answer


REQUEST = Request((5, 6, 7), ({"role": "user", "content": "hi"},), (), {"enable_thinking": True})
GOOD = {"model": "m", "choices": [{"token_ids": [11, 12, 2], "text": "x", "prompt_token_ids": [5, 6, 7]}],
        "usage": {"completion_tokens": 3}}


def _with_choice(**choice):
    return dict(GOOD, choices=[dict(GOOD["choices"][0], **choice)])


def test_completions_sampler_sends_prompt_ids_and_returns_sampled_ids():
    server = _Server(GOOD)
    sampler = CompletionsSampler(server, "m", IMAGE)
    assert sampler.complete(REQUEST, Sampling(0.5, 0.9, 16, 1), 9) == [11, 12, 2]
    (path, payload), = server.calls
    assert path == "/v1/completions" and payload["prompt"] == [5, 6, 7] and payload["seed"] == 9
    assert payload["return_token_ids"] is True and payload["skip_special_tokens"] is False
    assert sampler.serving == dict(backend="/v1/completions", served_model_name="m", image=IMAGE, response_models=["m"])


def test_local_prompt_ids_reach_completions_and_never_chat(tmp_path, monkeypatch):
    from prismaquant import on_policy_sampling

    root = _model_dir(tmp_path)
    model = FakeModel(root)
    model.require_completions_backend = True
    server = _Server(dict(GOOD, choices=[{"token_ids": [11, 12, 2]}]))
    completions = CompletionsSampler(server, "m", IMAGE)
    for backend, sampler in (("chat", completions), ("completions", ChatSampler(server, "m", IMAGE))):
        with pytest.raises(ValueError, match="--backend completions"):
            generate_trace(model, sampler, "calibration", CONFIG, backend=backend)
    monkeypatch.setattr(on_policy_sampling, "HfTokenizer", lambda directory: model)
    with pytest.raises(ValueError, match="--backend completions"):
        traces.main(["generate", "--backend", "chat", "--model", str(root), "--out", str(tmp_path / "out")])
    assert not server.calls
    first = prompt_bank("calibration")[0]
    ids = model.render(first["messages"], first["tools"], first["template_kwargs"])
    width = len(ids) + 3
    trace = generate_trace(model, completions, "calibration", TraceConfig(width, width), backend="completions")
    (path, payload), = server.calls
    assert path == "/v1/completions" and "messages" not in payload
    assert payload["prompt"] == ids and trace.ids[0].tolist() == [*ids, 11, 12, 2]


@pytest.mark.parametrize("answer", [
    {"model": "m", "choices": [{"text": "only text"}], "usage": {"completion_tokens": 3}},
    {"model": "m", "choices": [{"token_ids": [11, 12, 2]}], "usage": {"completion_tokens": 4}},
    {"model": "m", "choices": [{"token_ids": [11, 12, 2], "prompt_token_ids": [5, 6, 8]}], "usage": {"completion_tokens": 3}}])
def test_completions_sampler_refuses_unfaithful_answers(answer):
    with pytest.raises(ValueError, match="on-policy sampling"):
        CompletionsSampler(_Server(answer), "m", IMAGE).complete(REQUEST, Sampling(), 0)


def test_chat_sampler_needs_the_servers_rendering_to_equal_ours():
    server = _Server(GOOD)
    assert ChatSampler(server, "m", IMAGE).complete(REQUEST, Sampling(), 0) == [11, 12, 2]
    assert server.calls[0][0] == "/v1/chat/completions" and server.calls[0][1]["chat_template_kwargs"] == {"enable_thinking": True}
    for answer in (_with_choice(prompt_token_ids=[5, 6, 9]), _with_choice(prompt_token_ids=None)):
        with pytest.raises(ValueError, match="on-policy sampling"):
            ChatSampler(_Server(answer), "m", IMAGE).complete(REQUEST, Sampling(), 0)


@pytest.mark.parametrize("answer", [
    dict(_with_choice(prompt_token_ids=None), prompt_token_ids=[5, 6, 9]),   # top-level wrong, choice-level null
    dict(_with_choice(prompt_token_ids=[5, 6, 8]), prompt_token_ids=[5, 6, 7]),  # the two echoes disagree
    dict(_with_choice(prompt_token_ids=None), prompt_token_ids=None)])        # no echo at all
def test_chat_sampler_resolves_the_prompt_echo_once(answer):
    with pytest.raises(ValueError, match="on-policy sampling"):
        ChatSampler(_Server(answer), "m", IMAGE).complete(REQUEST, Sampling(), 0)
    top_only = dict(_with_choice(prompt_token_ids=None), prompt_token_ids=[5, 6, 7])
    assert ChatSampler(_Server(top_only), "m", IMAGE).complete(REQUEST, Sampling(), 0) == [11, 12, 2]


def test_server_samplers_are_bound_to_one_served_model_and_image():
    with pytest.raises(ValueError, match="on-policy sampling"):
        CompletionsSampler(_Server(dict(GOOD, model="other")), "m", IMAGE).complete(REQUEST, Sampling(), 0)
    for image in ("", "vllm:latest", "vllm@sha256:abc"):
        with pytest.raises(ValueError, match="serving image"):
            CompletionsSampler(_Server(GOOD), "m", image)


def test_tokenizer_identity_covers_every_tokenizer_file_and_the_checkpoint(tmp_path, monkeypatch):
    import sys

    from prismaquant import on_policy_sampling

    loaded_from = []
    def _load_tok(d, *, trust_remote_code=True):
        assert trust_remote_code is False
        loaded_from.append(Path(d))
        return object()

    stub = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=_load_tok))
    monkeypatch.setitem(sys.modules, "transformers", stub)
    base = _model_dir(tmp_path, "a")
    plain = on_policy_sampling.HfTokenizer(base)
    assert loaded_from == [base]
    for name, other in (("tokenizer.model", b"sentencepiece"), ("added_tokens.json", b'{"<x>": 9}'),
                        ("chat_templates/tool.jinja", b"{{ tool }}"),
                        ("tokenizer-compat/chat_template.jinja", b"{{ messages }}")):
        changed = _model_dir(tmp_path, "b-" + name.replace("/", "-"))
        (changed / name).parent.mkdir(exist_ok=True)
        (changed / name).write_bytes(other)
        loaded_from.clear()
        tok = on_policy_sampling.HfTokenizer(changed)
        assert tok.tokenizer_sha256 != plain.tokenizer_sha256, name
        expected_dir = changed / "tokenizer-compat" if name.startswith("tokenizer-compat/") else changed
        assert loaded_from == [expected_dir]
        assert tok.checkpoint == _checkpoint_oracle(changed)
    assert plain.tokenizer_sha256 == build_tokenizer_identity(base)["content_sha256"]
    assert plain.checkpoint == _checkpoint_oracle(base) and "model.safetensors" in plain.checkpoint["files"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="checkpoint directory"):
        on_policy_sampling.on_policy_checkpoint_identity(tmp_path / "empty")


def test_sampling_refuses_greedy_and_bad_seed():
    for args in ((0.0,), (0.7, 0.0), (0.7, 0.9, 0), (0.7, 0.9, 8, 1.5)):
        with pytest.raises(ValueError):
            Sampling(*args)


def test_tokenizer_side_loads_no_weights_and_records_the_generation_config(tmp_path, monkeypatch):
    import sys

    from prismaquant import on_policy_sampling

    model_dir = _model_dir(tmp_path)
    config = json.dumps({"top_k": 20, "top_p": 0.95, "temperature": 0.6}).encode()
    (model_dir / "generation_config.json").write_bytes(config)

    class Boom:
        @staticmethod
        def from_pretrained(*a, **k):
            raise AssertionError("weights were loaded")

    def _tok(d, *, trust_remote_code=True):
        assert trust_remote_code is False
        return object()

    stub = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=_tok), AutoModelForCausalLM=Boom)
    monkeypatch.setitem(sys.modules, "transformers", stub)
    side = on_policy_sampling.HfTokenizer(model_dir)
    assert side.generation_config == {"sha256": bytes_sha256hex(config), "extras": {"top_k": 20}}
    assert side.model_id == "model" and len(side.tokenizer_sha256) == 64
    with pytest.raises(AssertionError, match="weights were loaded"):
        on_policy_sampling.HfModel(model_dir)


def test_manifest_records_the_generation_config(tmp_path):
    class Configured(FakeModel):
        generation_config = {"sha256": "5" * 64, "extras": {"top_k": 20}}

    model = Configured(_model_dir(tmp_path))
    manifest = generate_trace(model, FakeSampler(), "calibration", CONFIG, backend="hf").manifest
    assert manifest["sampling"]["generation_config"] == {"sha256": "5" * 64, "extras": {"top_k": 20}}
    assert _trace(tmp_path).manifest["sampling"]["generation_config"] is None


# -- stage wiring -----------------------------------------------------------------------------------------------------


def _plan(tmp_path):
    root = tmp_path / "model"
    return dict(config_sha256=bytes_sha256hex((root / "config.json").read_bytes()), index_sha256=None, stacks={},
                model=str(root))


def _spec_for(out, pins, plan_model):
    """A PACT spec fragment pinning the pair under ``out`` (``out.parent`` is the pin base)."""
    def pin(record, split):
        return {"path": f"pair/{split}/{record['path']}", "sha256": record["sha256"]}
    files = {k: v for k, v in _checkpoint_oracle(plan_model)["files"].items() if k.endswith(".safetensors")}  # shards only
    raw = codec.encoded(files)
    (out / "source_files.json").write_bytes(raw)
    return dict(
        fit_ids=pin(pins["calibration"]["ids"], "calibration"), gate_ids=pin(pins["held_out_eval"]["ids"], "held_out_eval"),
        calibration=pin(pins["calibration"]["calibration"], "calibration"),
        fit_trace=pin(pins["calibration"]["manifest"], "calibration"),
        gate_trace=pin(pins["held_out_eval"]["manifest"], "held_out_eval"),
        source_files={"path": "pair/source_files.json", "sha256": bytes_sha256hex(raw)})


def _stage_fixture(tmp_path):
    out, pins = _pair(tmp_path)
    return out, pins, _spec_for(out, pins, tmp_path / "model"), _plan(tmp_path)


def test_spec_without_traces_is_untouched(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    assert require_trace_pair({"fit_ids": {}, "gate_ids": {}}, tmp_path) is None


def test_one_trace_without_the_other_refuses(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair({"fit_trace": {}}, tmp_path)
    assert raised.value.field == "spec"


def test_require_trace_pair_binds_files_calibration_and_overlap(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    out, pins, spec, plan = _stage_fixture(tmp_path)
    fit = load((out / "calibration" / "ids.safetensors").read_bytes())["input_ids"]
    gate = load((out / "held_out_eval" / "ids.safetensors").read_bytes())["input_ids"]
    calibration = json.loads((out / "calibration" / "calibration.json").read_bytes())
    fit_m, gate_m = require_trace_pair(spec, tmp_path, plan=plan, fit=fit, gate=gate, calibration=calibration)
    assert (fit_m["split_role"], gate_m["split_role"]) == ("calibration", "held_out_eval")
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(dict(spec, gate_ids=spec["fit_ids"]), tmp_path, gate=gate)
    assert raised.value.field == "gate_ids"
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(dict(spec, fit_ids=spec["gate_ids"]), tmp_path, fit=fit)
    assert raised.value.field == "fit_ids"
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, calibration=dict(calibration, text_sha256="4" * 64))
    assert raised.value.field == "calibration"
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, fit=fit.flip(0))
    assert raised.value.field == "row_sha256"
    swapped = dict(spec, fit_trace=spec["gate_trace"], gate_trace=spec["fit_trace"])
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(swapped, tmp_path)
    assert raised.value.field == "calibration.split_role"


def test_traces_must_come_from_the_campaigns_own_checkpoint_and_tokenizer(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    out, pins, spec, plan = _stage_fixture(tmp_path)
    require_trace_pair(spec, tmp_path, plan=plan)
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, plan=dict(plan, config_sha256="9" * 64))
    assert raised.value.field == "checkpoint"
    foreign = _model_dir(tmp_path, "foreign")
    (foreign / "model.safetensors").write_bytes(b"other weights")
    forged = tmp_path / "pair" / "foreign_files.json"
    forged.write_bytes(codec.encoded({k: v for k, v in _checkpoint_oracle(foreign)["files"].items() if k.endswith(".safetensors")}))
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(dict(spec, source_files={"path": "pair/foreign_files.json", "sha256": bytes_sha256hex(forged.read_bytes())}),
                           tmp_path, plan=plan)
    assert raised.value.field == "checkpoint"
    (foreign / "tokenizer.json").write_bytes(b'{"model": {"other": 1}}')
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, plan=dict(plan, model=str(foreign)))
    assert raised.value.field == "tokenizer_sha256"


def test_plan_tokenizer_pin_stands_in_for_an_unmounted_model_directory(tmp_path):
    """#6199: a plan can carry the tokenizer identity. A stage without the model mount then verifies against the pin."""
    from prismaquant.pact_campaign_io import require_trace_pair

    out, pins, spec, plan = _stage_fixture(tmp_path)
    identity = build_tokenizer_identity(tmp_path / "model")["content_sha256"]
    unmounted = dict(plan, model=str(tmp_path / "not-mounted"))
    fit_m, gate_m = require_trace_pair(spec, tmp_path, plan=dict(unmounted, tokenizer_sha256=identity))
    assert fit_m["tokenizer_sha256"] == gate_m["tokenizer_sha256"] == identity
    assert require_trace_pair(spec, tmp_path, plan=dict(plan, tokenizer_sha256=identity)) == (fit_m, gate_m)
    foreign, empty = _model_dir(tmp_path, "foreign"), tmp_path / "empty"
    (foreign / "tokenizer.json").write_bytes(b'{"model": {"other": 1}}')
    empty.mkdir()
    other = build_tokenizer_identity(foreign)["content_sha256"]
    for refused in (unmounted,  # no pin: the directory is the one source, as before
                    dict(unmounted, tokenizer_sha256=None), dict(unmounted, tokenizer_sha256=other),
                    dict(unmounted, tokenizer_sha256=identity.upper()), dict(unmounted, tokenizer_sha256=""),
                    dict(plan, tokenizer_sha256=None),  # an explicit null pin is not an absent key
                    dict(plan, tokenizer_sha256=other),  # mounted: the pin must be the directory's identity
                    dict(plan, model=str(foreign), tokenizer_sha256=identity),
                    dict(plan, model=str(foreign), tokenizer_sha256=other),  # consistent, but not the traces' tokenizer
                    dict(plan, model=str(empty), tokenizer_sha256=identity)):  # a mounted directory without a tokenizer
        with pytest.raises(TraceDisjointnessError) as raised:
            require_trace_pair(spec, tmp_path, plan=refused)
        assert raised.value.field == "tokenizer_sha256", refused
    with pytest.raises(TraceDisjointnessError) as raised:  # Stage 4 reads the same rule through the Stage 2 receipt
        _gold_call(tmp_path, spec, dict(unmounted, tokenizer_sha256=other), evidence_fit="calibration")
    assert raised.value.field == "tokenizer_sha256"


def test_plan_tokenizer_pin_never_covers_a_failed_read_of_a_mounted_directory(tmp_path, monkeypatch):
    """#6343 R1: a dangling model link, or a tokenizer file that vanishes during hashing, refuses despite a valid pin."""
    from prismaquant import tokenizer_files
    from prismaquant.pact_campaign_io import require_trace_pair

    out, pins, spec, plan = _stage_fixture(tmp_path)
    pinned = dict(plan, tokenizer_sha256=build_tokenizer_identity(tmp_path / "model")["content_sha256"])
    (tmp_path / "dangling").symlink_to(tmp_path / "not-mounted")
    for refused, sha in ((dict(pinned, model=str(tmp_path / "dangling")), tokenizer_files.file_sha256hex),
                         (pinned, lambda path: (_ for _ in ()).throw(FileNotFoundError(path)))):
        monkeypatch.setattr(tokenizer_files, "file_sha256hex", sha)
        with pytest.raises(TraceDisjointnessError) as raised:
            require_trace_pair(spec, tmp_path, plan=refused)
        assert raised.value.field == "tokenizer_sha256" and isinstance(raised.value.__cause__, FileNotFoundError)


def test_plan_tokenizer_pin_never_covers_an_unsearchable_model_path(tmp_path, monkeypatch):
    """#6199: ``os.path.lexists`` reads a ``PermissionError`` as absent; only ``FileNotFoundError`` takes the pin."""
    from prismaquant.pact_campaign_io import require_trace_pair

    out, pins, spec, plan = _stage_fixture(tmp_path)
    locked = str(tmp_path / "locked" / "model")
    pinned = dict(plan, model=locked, tokenizer_sha256=build_tokenizer_identity(tmp_path / "model")["content_sha256"])
    lstat = os.lstat
    monkeypatch.setattr(os, "lstat", lambda path, *a, **k: (_ for _ in ()).throw(PermissionError(path))
                        if os.fspath(path) == locked else lstat(path, *a, **k))
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, plan=pinned)
    assert raised.value.field == "tokenizer_sha256" and isinstance(raised.value.__cause__, PermissionError)


def _text_gate_spec(out, pins, spec):
    """The dual-eval Stage 0/1 spec: on-policy ``fit_ids``, a standard-text ``gate_ids``, both traces named."""
    raw = save({"input_ids": torch.arange(2 * 64, dtype=torch.int64).reshape(2, 64) % 97 + 400})
    (out / "text_gate.safetensors").write_bytes(raw)
    return dict(spec, gate_ids={"path": "pair/text_gate.safetensors", "sha256": bytes_sha256hex(raw)})


def test_dual_eval_spec_keeps_a_text_gate_at_stage_0_and_1(tmp_path):
    from prismaquant.pact_campaign_io import campaign_fit_draw
    from prismaquant.pact_campaign_probe import stage1_fit_draw

    out, pins, spec, plan = _stage_fixture(tmp_path)
    spec = _text_gate_spec(out, pins, spec)
    assert campaign_fit_draw(plan, spec, tmp_path)[0].shape == (10, 64)
    assert stage1_fit_draw(spec, tmp_path, "cpu", plan)[0].shape == (10, 64)


def test_stage0_fit_draw_verifies_traces(tmp_path):
    from prismaquant.pact_campaign_io import campaign_fit_draw

    out, pins, spec, plan = _stage_fixture(tmp_path)
    fit, calibration = campaign_fit_draw(plan, spec, tmp_path)
    assert fit.shape == (10, 64) and calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit)
    assert calibration["fit_trace_sha256"] == spec["fit_trace"]["sha256"]
    assert calibration["gate_trace_sha256"] == spec["gate_trace"]["sha256"]
    # The same spec without trace keys is the unchanged v87 path.
    plain = {k: v for k, v in spec.items() if k not in ("fit_trace", "gate_trace")}
    assert torch.equal(campaign_fit_draw(plan, plain, tmp_path)[0], fit)
    # A calibration trace that is also the gate refuses at Stage 0.
    with pytest.raises(TraceDisjointnessError):
        campaign_fit_draw(plan, dict(spec, gate_trace=spec["fit_trace"]), tmp_path)


def test_stage0_reserved_trace_digests_and_route_gate_population(tmp_path):
    from prismaquant.pact_campaign_io import campaign_fit_draw, captured_trace, read_pin, read_tensors, verify_route_populations, write

    out, pins, spec, plan = _stage_fixture(tmp_path)
    binding = {k + "_sha256": spec[k]["sha256"] for k in ("fit_trace", "gate_trace")}
    with pytest.raises(TraceDisjointnessError, match="manifest path and SHA-256"):
        campaign_fit_draw(plan, spec | {"gate_trace": dict(spec["gate_trace"], sha256=None)}, tmp_path)
    cal = read_pin(tmp_path, spec["calibration"])
    sealed = dict(spec, calibration=write(tmp_path, "sealed.json", codec.encoded(cal | binding)))
    assert binding.items() <= campaign_fit_draw(plan, sealed, tmp_path)[1].items()
    plain = {k: v for k, v in sealed.items() if k not in ("fit_trace", "gate_trace")}
    with pytest.raises(TraceDisjointnessError, match="trace digests"):
        campaign_fit_draw(plan, plain, tmp_path)
    splits = {k: read_tensors(tmp_path, spec[k + "_ids"])["input_ids"] for k in ("fit", "gate")}
    assert verify_route_populations(spec, tmp_path, plan, splits)["route_gate_population"] == "on_policy"
    from safetensors.torch import save as save_safetensors
    reencoded = write(tmp_path, "reencoded-gate.safetensors", save_safetensors({"input_ids": splits["gate"]}))
    assert reencoded["sha256"] != spec["gate_ids"]["sha256"]
    with pytest.raises(ValueError, match="standard_text gate names on-policy IDs"):
        verify_route_populations(dict(spec, gate_ids=reencoded, route_gate_population="standard_text"), tmp_path, plan, splits)
    text = _text_gate_spec(out, pins, spec)
    splits["gate"] = read_tensors(tmp_path, text["gate_ids"])["input_ids"]
    with pytest.raises(TraceDisjointnessError, match="gate_ids"):
        verify_route_populations(text, tmp_path, plan, splits)
    text = dict(text, route_gate_population="standard_text")
    assert verify_route_populations(text, tmp_path, plan, splits)["route_gate_population"] == "standard_text"
    image = "fixture@sha256:" + "a" * 64
    inputs = dict(text, topology=spec["fit_ids"], plan_inputs=spec["calibration"], image=image)
    trace = write(tmp_path, "routes.data", b"routes")
    joined = dict(inputs, routing_traces=trace, capture_image=image,
                  route_capture=write(tmp_path, "routes.json", codec.encoded(dict(inputs=inputs, routing_traces=trace))))
    assert captured_trace(plan, joined, tmp_path) == trace
    for remove in (("route_gate_population",), ("fit_trace", "gate_trace")):
        with pytest.raises(ValueError, match="different on-policy"):
            captured_trace(plan, {k: v for k, v in joined.items() if k not in remove}, tmp_path)
    unmarked = {k: v for k, v in inputs.items() if k != "route_gate_population"}
    old = write(tmp_path, "unmarked.json", codec.encoded(dict(inputs=unmarked, routing_traces=trace)))
    with pytest.raises(ValueError, match="unmarked route capture"):
        captured_trace(plan, joined | {"route_capture": old, "route_gate_population": "on_policy"}, tmp_path)


def test_stage1_fit_draw_verifies_traces(tmp_path):
    from prismaquant.pact_campaign_probe import stage1_fit_draw

    out, pins, spec, plan = _stage_fixture(tmp_path)
    fit, mask = stage1_fit_draw(spec, tmp_path, "cpu", plan)
    assert fit.dtype == torch.int64 and fit.shape == (10, 64)
    assert torch.equal(mask, load((out / "calibration" / "ids.safetensors").read_bytes())["completion_mask"])
    with pytest.raises(TraceDisjointnessError):
        stage1_fit_draw(dict(spec, gate_trace=spec["fit_trace"]), tmp_path, "cpu", plan)


@pytest.mark.parametrize("case", ["stale", "stripped", "undeclared"])
def test_every_stage_entry_binds_the_mask_of_the_ids_file_it_read(tmp_path, case):
    """#6450: an ids file and manifest repinned together still refuse a mask that is not the manifest's: a stale
    one, one stripped from the file, or one the manifest does not declare. No stage entry reads ids without it."""
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.on_policy_verify import COMPLETION_FIELDS
    from prismaquant.pact_campaign_io import campaign_fit_draw, read_tensors, require_trace_pair
    from prismaquant.pact_campaign_probe import stage1_fit_draw

    out, pins, spec, plan = _stage_fixture(tmp_path)
    for split, ids, trace in (("calibration", "fit_ids", "fit_trace"), ("held_out_eval", "gate_ids", "gate_trace")):
        tensors = load((out / split / "ids.safetensors").read_bytes())
        manifest = json.loads((out / split / "manifest.json").read_bytes())
        if case == "stale":
            tensors["completion_mask"][0, -1] ^= True
        elif case == "stripped":
            del tensors["completion_mask"]
        else:
            manifest = {k: v for k, v in manifest.items() if k not in COMPLETION_FIELDS}
        raw = save(tensors)
        encoded = codec.encoded(manifest | {"ids_file_sha256": bytes_sha256hex(raw)})
        for name, data in ((f"{split}-ids", raw), (f"{split}-manifest", encoded)):
            (out / name).write_bytes(data)
        spec = spec | {ids: {"path": f"pair/{split}-ids", "sha256": bytes_sha256hex(raw)},
                       trace: {"path": f"pair/{split}-manifest", "sha256": bytes_sha256hex(encoded)}}
    fit, gate = (read_tensors(tmp_path, spec[k])["input_ids"] for k in ("fit_ids", "gate_ids"))
    entries = {"unread masks": lambda: require_trace_pair(spec, tmp_path, plan=plan, fit=fit, gate=gate),
               "Stage 0": lambda: campaign_fit_draw(plan, spec, tmp_path),
               "Stage 1": lambda: stage1_fit_draw(spec, tmp_path, "cpu", plan),
               "Stage 4 gate": lambda: require_trace_pair(spec, tmp_path, plan=plan, gate=gate),
               "Stage 4 teacher": lambda: gold._stage4_gate(dict(spec, kind="teacher"), tmp_path, plan)}
    for entry, call in entries.items():
        with pytest.raises(TraceDisjointnessError) as raised:
            call()
        assert raised.value.field == ("completion_mask_sha256" if case == "stale" else "completion_mask"), entry


def test_stage1_verifies_the_stored_dtype_before_casting(tmp_path):
    from prismaquant.pact_campaign_probe import stage1_fit_draw

    out, pins, spec, plan = _stage_fixture(tmp_path)
    ids = load((out / "calibration" / "ids.safetensors").read_bytes())["input_ids"]
    raw = save({"input_ids": ids.float()})  # integral values: its int32 digest and every row digest are unchanged
    (out / "float_fit.safetensors").write_bytes(raw)
    manifest = json.loads((out / "calibration" / "manifest.json").read_bytes()) | {"ids_file_sha256": bytes_sha256hex(raw)}
    encoded = codec.encoded(manifest)
    (out / "float_manifest.json").write_bytes(encoded)
    floated = dict(spec, fit_ids={"path": "pair/float_fit.safetensors", "sha256": bytes_sha256hex(raw)},
                   fit_trace={"path": "pair/float_manifest.json", "sha256": bytes_sha256hex(encoded)})
    with pytest.raises(TraceDisjointnessError) as raised:
        stage1_fit_draw(floated, tmp_path, "cpu", plan)
    assert raised.value.field == "dtype"


def test_stage4_refuses_a_tokenizer_mutated_in_both_manifests(tmp_path):
    out, pins, spec, plan = _stage_fixture(tmp_path)
    mutated = {}
    for split, key in (("calibration", "fit_trace"), ("held_out_eval", "gate_trace")):
        manifest = json.loads((out / split / "manifest.json").read_bytes()) | {"tokenizer_sha256": "2" * 64}
        encoded = codec.encoded(manifest)
        (out / f"{split}_mutated.json").write_bytes(encoded)
        mutated[key] = {"path": f"pair/{split}_mutated.json", "sha256": bytes_sha256hex(encoded)}
    with pytest.raises(TraceDisjointnessError) as raised:
        _gold_call(tmp_path, dict(spec, **mutated), plan, evidence_fit="calibration")
    assert raised.value.field == "tokenizer_sha256"


def _gold_call(tmp_path, spec, plan, evidence_fit, *, receipt_traces=True):
    """``served_arm`` against a Stage 2 receipt whose ``fit_ids`` evidence is ``evidence_fit`` (a split directory, or
    ``None`` for a receipt without it)."""
    from prismaquant.pact_campaign_gold import served_arm

    receipt = tmp_path / "receipt"
    receipt.mkdir(exist_ok=True)
    sources = {"gate_ids": tmp_path / "pair" / "held_out_eval" / "ids.safetensors"}
    if evidence_fit:
        sources["fit_ids"] = tmp_path / "pair" / evidence_fit / "ids.safetensors"
    if receipt_traces:
        sources.update({k: tmp_path / spec[k]["path"] for k in ("fit_trace", "gate_trace")})
    pins = {}
    for key, source in sources.items():
        raw = source.read_bytes()
        (receipt / f"{key}.data").write_bytes(raw)
        pins[key] = {"path": f"{key}.data", "sha256": bytes_sha256hex(raw), "byte_count": len(raw)}
    stage2 = codec.encoded({"evidence": pins})
    (receipt / "stage2.json").write_bytes(stage2)
    spec = dict(spec, kind="teacher", receipt={"path": "receipt/stage2.json", "sha256": bytes_sha256hex(stage2)})
    del spec["fit_ids"]  # a gold spec pins only its gate tokens; the fit tokens come from the Stage 2 receipt
    scope = SimpleNamespace(serve_mode="resident", tensor_parallel=1, rank_ownership=("rank0",), runtime_flags={},
                            contract_sha256="c",
                            runtime_image_digest="i", serving_source_sha256="s",
                            execution_mode="eager", graph_mode="none", forward_compiled=False)
    from prismaquant.pqx_runtime import PIN
    runtime = dict(contract_sha256="c", tp=1, image_digest="i", pqx_commit=PIN["commit"], serving_source_sha256="s",
                   execution_mode="eager", graph_mode="none", forward_compiled=False, serve_mode="resident", flags={})
    call = lambda *a, **k: pytest.fail("scoring must not start")
    return served_arm(spec, tmp_path, tmp_path / "o", plan=dict(plan, tensor_parallel=1), modules={}, assignment={},
                      runtime=runtime, call=call, forward=call, labels=[], manifest_ref=None, scope=scope, scales=None,
                      contract_raw=b"")


def test_stage4_gold_binds_both_manifests_to_the_stage2_receipt(tmp_path):
    out, pins, spec, plan = _stage_fixture(tmp_path)
    with pytest.raises(ValueError, match="differs from Stage 2 evidence"):
        _gold_call(tmp_path, spec, plan, evidence_fit="calibration", receipt_traces=False)
    # The receipt's fit population is the gate itself, while the spec names the genuine calibration manifest.
    with pytest.raises(TraceDisjointnessError) as raised:
        _gold_call(tmp_path, spec, plan, evidence_fit="held_out_eval")
    assert raised.value.field == "fit_ids"
    # A swapped manifest pair is refused even when the receipt is genuine.
    with pytest.raises(TraceDisjointnessError) as raised:
        _gold_call(tmp_path, dict(spec, fit_trace=spec["gate_trace"]), plan, evidence_fit="calibration")
    assert raised.value.field == "fit_ids"
    # A Stage 4 text-gate pass carries no trace keys; one that names them must gate on the on-policy file.
    text_gate = _text_gate_spec(out, pins, spec)
    with pytest.raises(ValueError, match="same gate_ids"):
        _gold_call(tmp_path, text_gate, plan, evidence_fit="calibration")
    # A receipt without fit evidence cannot show what the calibration population was.
    with pytest.raises(ValueError, match="Stage 2 receipt's own fit_ids"):
        _gold_call(tmp_path, spec, plan, evidence_fit=None)


# -- P1-6: the dual report -----------------------------------------------------------------------------------------------

TEXT_GATE = "1" * 64


MODEL = None  # the pair's source checkpoint digest, set by _gates


def _teacher(gate, logits, windows, model=None):
    model = model or MODEL
    return dict(kind="teacher", verdict="pass", model_sha256=model,
                metrics=dict(gate_ids_sha256=gate, teacher_logits_sha256=logits, eval_window_count=windows))


def _arm(name, kl, gate, logits, *, model=None, weights="d" * 64, assignment="a" * 64, **over):
    model = model or MODEL
    arm = dict(arm_name=name, kind="uniform", verdict="pass", model_sha256=model, native_dispatches=7,
               fallback_dispatches=0, teacher_logits=dict(sha256=logits),
               artifact=dict(weight_content_sha256=weights, assignment_sha256=assignment),
               metrics=dict(gate_ids_sha256=gate, teacher_logits_sha256=logits, eval_window_count=len(kl), kl_per_sample=kl))
    return arm | over


def _gates(tmp_path):
    global MODEL
    out, _ = _pair(tmp_path)
    held = json.loads((out / "held_out_eval" / "manifest.json").read_bytes())
    MODEL = traces.source_checkpoint_sha256(held["checkpoint"])
    policy_gate, n = held["ids_file_sha256"], held["rows"]
    gate = load((out / "held_out_eval" / "ids.safetensors").read_bytes())
    scope = completion_scope(gate["input_ids"], gate["completion_mask"])  # The on-policy gate scores completions only.

    def scoped(record):
        record["metrics"].update(scope, eval_window_count=n)
        return record

    text = dict(teacher=_teacher(TEXT_GATE, "2" * 64, 2),
                arms={"a": _arm("a", [0.1, 0.3], TEXT_GATE, "2" * 64), "b": _arm("b", [0.2, 0.2], TEXT_GATE, "2" * 64)})
    windows = scope["scored_window_count"]
    policy = dict(teacher=scoped(_teacher(policy_gate, "4" * 64, n)),
                  arms={"a": scoped(_arm("a", [0.3] * windows, policy_gate, "4" * 64)),
                        "b": scoped(_arm("b", [0.1] * windows, policy_gate, "4" * 64))})
    return out, text, policy, policy_gate, n


def test_dual_report_joins_two_gates_per_arm(tmp_path):
    out, text, policy, policy_gate, n = _gates(tmp_path)
    report = traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=TEXT_GATE)
    assert report["schema"] == traces.DUAL_SCHEMA
    assert report["gates"]["text"]["gate_ids_sha256"] == TEXT_GATE and report["gates"]["on_policy"]["gate_ids_sha256"] == policy_gate
    assert report["arms"]["a"]["text"]["kl_mean"] == pytest.approx(0.2)
    assert report["arms"]["a"]["on_policy"]["windows"] == len(policy["arms"]["a"]["metrics"]["kl_per_sample"])
    assert report["arms"]["a"]["on_policy_minus_text_kl_mean"] == pytest.approx(0.1)
    assert report["arms"]["b"]["on_policy_minus_text_kl_mean"] == pytest.approx(-0.1)
    assert {"kl_p95", "kl_p99", "kl_max", "windows"} <= report["arms"]["a"]["on_policy"].keys()


def _arm_edit(gate, name, **fields):
    def apply(text, policy, gate_sha):
        (text if gate == "text" else policy)["arms"][name].update(fields)
    return apply


def _metrics(gate, logits, kl):
    return dict(gate_ids_sha256=gate, teacher_logits_sha256=logits, eval_window_count=len(kl), kl_per_sample=kl)


@pytest.mark.parametrize("edit", [
    _arm_edit("on_policy", "a", artifact=dict(weight_content_sha256="b" * 64, assignment_sha256="a" * 64)),  # other weights
    _arm_edit("on_policy", "a", artifact=dict(weight_content_sha256="d" * 64, assignment_sha256="b" * 64)),  # other assignment
    _arm_edit("on_policy", "a", kind="pact"),
    _arm_edit("on_policy", "a", verdict="fail"),
    _arm_edit("on_policy", "a", fallback_dispatches=3),
    _arm_edit("on_policy", "a", native_dispatches=0),
    _arm_edit("on_policy", "a", arm_name="b"),
    _arm_edit("on_policy", "a", model_sha256="c" * 64),
    _arm_edit("text", "a", metrics=_metrics(TEXT_GATE, "2" * 64, [0.1, float("nan")])),
    _arm_edit("text", "a", metrics=dict(_metrics(TEXT_GATE, "2" * 64, [0.1]), eval_window_count=2)),
    _arm_edit("text", "a", teacher_logits=dict(sha256="9" * 64)),
    _arm_edit("on_policy", "a", artifact=dict(weight_content_sha256=None, assignment_sha256="a" * 64)),
    _arm_edit("text", "a", artifact=dict(weight_content_sha256=None, assignment_sha256="a" * 64)),
    _arm_edit("on_policy", "a", artifact=dict(weight_content_sha256="", assignment_sha256="a" * 64)),
    _arm_edit("on_policy", "a", artifact=dict(weight_content_sha256="not-hex", assignment_sha256="a" * 64)),
    _arm_edit("text", "a", artifact=dict(weight_content_sha256="d" * 64, assignment_sha256=None)),
])
def test_dual_report_refuses_arms_that_are_not_one_checkpoint_on_two_gates(tmp_path, edit):
    out, text, policy, policy_gate, n = _gates(tmp_path)
    edit(text, policy, policy_gate)
    with pytest.raises(ValueError, match="dual eval"):
        traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=TEXT_GATE)


def test_dual_report_refuses_null_digests_on_both_gates(tmp_path):
    out, text, policy, policy_gate, n = _gates(tmp_path)
    for gate in (text, policy):
        gate["arms"]["a"]["artifact"]["weight_content_sha256"] = None
    with pytest.raises(ValueError, match="dual eval"):
        traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=TEXT_GATE)


@pytest.mark.parametrize("shards", [
    {}, {"model.safetensors": None}, {"model.safetensors": ""}, {"model.safetensors": "not-hex"},
    {"model.safetensors": "A" * 64}, {"model.safetensors": "a" * 63},
    {"model-00001.safetensors": "a" * 64, "model-00002.safetensors": None},
    {"model-00001.safetensors": "a" * 64, "model-00002.safetensors": "B" * 64},
])
def test_source_checkpoint_needs_a_hex_digest_for_every_weight_shard(shards):
    with pytest.raises(TraceDisjointnessError) as raised:
        traces.source_checkpoint_sha256(dict(files={"config.json": "c" * 64, **shards}))
    assert raised.value.field == "checkpoint"


def test_source_checkpoint_is_the_one_shard_or_the_digest_of_the_shard_map():
    one, two = {"model.safetensors": "a" * 64}, {"model-00001.safetensors": "a" * 64, "model-00002.safetensors": "b" * 64}
    index = {"config.json": "c" * 64, "model.safetensors.index.json": "d" * 64}
    assert traces.source_checkpoint_sha256(dict(files=index | one)) == "a" * 64
    assert traces.source_checkpoint_sha256(dict(files=index | two)) == codec.sha256(two)


@pytest.mark.parametrize(("shards", "claimed"), [
    ({"model.safetensors": None}, None),  # one null shard with a null model identity on every record
    ({}, codec.sha256({})),  # no shard: the digest of an empty map has the form of an identity
    ({"model-00001.safetensors": "a" * 64, "model-00002.safetensors": None},
     codec.sha256({"model-00001.safetensors": "a" * 64, "model-00002.safetensors": None})),
])
def test_dual_report_refuses_a_forged_pair_without_valid_shard_digests(tmp_path, shards, claimed):
    """#6199: the forged pair is consistent (files digest, pins), so only the shard digests can refuse it."""
    out, text, policy, policy_gate, n = _gates(tmp_path)

    def forge(pins):
        for split in ("calibration", "held_out_eval"):
            path = out / split / "manifest.json"
            manifest = json.loads(path.read_bytes())
            files = {"config.json": manifest["checkpoint"]["files"]["config.json"], **shards}
            raw = codec.encoded(manifest | {"checkpoint": dict(files=files, sha256=codec.sha256(files))})
            path.write_bytes(raw)
            pins[split]["manifest"].update(sha256=bytes_sha256hex(raw), byte_count=len(raw))

    _repin(out, forge)
    traces.verify_published_traces(out)
    for gate in (text, policy):
        for record in (gate["teacher"], *gate["arms"].values()):
            record["model_sha256"] = claimed
    with pytest.raises(TraceDisjointnessError) as raised:
        traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=TEXT_GATE)
    assert raised.value.field == "checkpoint"


def test_dual_report_binds_both_gates_to_the_pairs_source_checkpoint(tmp_path):
    out, text, policy, policy_gate, n = _gates(tmp_path)
    foreign = "c" * 64
    for gate in (text, policy):
        gate["teacher"]["model_sha256"] = foreign
        for arm in gate["arms"].values():
            arm["model_sha256"] = foreign
    with pytest.raises(ValueError, match="source checkpoint"):
        traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=TEXT_GATE)


def test_dual_report_binds_each_gate_to_its_population_and_teacher(tmp_path):
    out, text, policy, policy_gate, n = _gates(tmp_path)
    kw = dict(pair=out, text_gate_ids_sha256=TEXT_GATE)
    assert traces.dual_kl_report(text, policy, **kw)["arms"]["a"]
    wrong_gate = {**policy, "arms": {"a": _arm("a", [0.2, 0.4] * (n // 2), TEXT_GATE, "4" * 64)}}
    short = {**policy, "arms": {"a": _arm("a", [0.2], policy_gate, "4" * 64)}}
    for bad_text, bad_policy, bad_kw in (
            (text, policy, dict(text_gate_ids_sha256=policy_gate)),                        # both gates the on-policy file
            (text, wrong_gate, {}),                                                         # on-policy arm scored on the text gate
            (text, short, {}),                                                              # window count differs from the trace's rows
            (text, dict(policy, teacher=_teacher(TEXT_GATE, "4" * 64, n)), {}),             # teacher of another gate
            (text, dict(policy, teacher=dict(_teacher(policy_gate, "4" * 64, n), verdict="fail")), {}),
            (text, dict(teacher=policy["teacher"], arms={"b": policy["arms"]["b"]}), {}),   # different arm names
            (text, dict(teacher=policy["teacher"], arms={}), {})):
        with pytest.raises(ValueError, match="dual eval"):
            traces.dual_kl_report(bad_text, bad_policy, **(kw | bad_kw))
    (out / "held_out_eval" / "ids.safetensors").write_bytes(b"tampered")  # an unpublished/forged pair is refused
    with pytest.raises(TraceDisjointnessError):
        traces.dual_kl_report(text, policy, **kw)


def test_checkpoint_binds_profile_reference_code_and_teacher_rechecks_it(tmp_path):
    from prismaquant.on_policy_sampling import on_policy_checkpoint_identity
    from prismaquant.pact_campaign_io import require_trace_pair

    root = _model_dir(tmp_path)
    assert on_policy_checkpoint_identity(root) == _checkpoint_oracle(root)
    (root / "config.json").write_text('{"model_type":"deepseek_v41"}')
    (root / "encoding").mkdir()
    (root / "encoding/encoding.py").write_text("raise AssertionError")
    (root / "inference").mkdir()
    scripts = ["model", "kernel", "convert", "engram", "generate"]
    expected = _checkpoint_oracle(root)["files"]
    for name in scripts:
        path = f"inference/{name}.py"
        (root / path).write_text(name)
        expected[path] = bytes_sha256hex(name.encode())
    model = FakeModel(root)
    model.checkpoint = on_policy_checkpoint_identity(root)
    assert model.checkpoint == dict(files=expected, sha256=codec.sha256(expected))
    assert traces.source_checkpoint_sha256(model.checkpoint) == expected["model.safetensors"]
    out = tmp_path / "pair"
    pins = generate_pair(model, FakeSampler(), CONFIG, out, backend="hf", eval_target_tokens=256)
    spec, plan = _spec_for(out, pins, root), _plan(tmp_path)
    require_trace_pair(spec, tmp_path, plan=plan)
    source = root / "inference/model.py"
    source.write_text("changed")
    assert on_policy_checkpoint_identity(root)["sha256"] != model.checkpoint["sha256"]
    with pytest.raises(TraceDisjointnessError, match="reference implementation"):
        require_trace_pair(spec, tmp_path, plan=plan)
    source.unlink()
    with pytest.raises(FileNotFoundError):
        on_policy_checkpoint_identity(root)
    outside = tmp_path / "outside.py"
    outside.write_text("model")
    source.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        on_policy_checkpoint_identity(root)
