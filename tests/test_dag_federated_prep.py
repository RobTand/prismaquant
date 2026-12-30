"""One CPU, two bounded I/O threads and under 256 MiB per worker. No GPU or network."""
from dataclasses import asdict, replace
import errno
import hashlib
import os
from pathlib import Path
import signal
import struct

import numpy as np
import pytest

from prismaquant import dag_federated_compute_entry as child
from prismaquant import dag_federated_prep as prep
from prismaquant import dag_federated_protocol as wire
from prismaquant.dag_federated_contracts import Dsv41CellPlane, compute_dsv41_cell_wire_sha256
from prismaquant.dag_federated_protocol import GramPacking, InputRole
from prismaquant.urtq_names import RATES_V11, format_urtq_name

K, N = 32, 16
ONE, NEGATIVE_ONE = b"\x80\x3f", b"\x80\xbf"
WEIGHTS = (ONE * 512, (ONE + NEGATIVE_ONE) * 256, b"\x00\xc0" * 512)
LEAVES = {role: f"layers.1.ffn.experts.3.{role}" for role in ("w1", "w3", "w2")}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_exact_upper_triangle(dtype):
    matrix = np.array([[1, -2, 3], [-2, 4, 5], [3, 5, 6]], dtype=dtype)
    raw = prep.pack_gram(matrix)
    assert raw == struct.pack("<6f", 1, -2, 3, 4, 5, 6)
    restored = prep.unpack_gram(raw, 3)
    assert restored.dtype == np.float32
    np.testing.assert_array_equal(restored, matrix)
    np.testing.assert_array_equal(restored, restored.T)


def test_gram_refuses_loss_of_symmetry_bad_dtype_or_nonfinite_values():
    for matrix in (np.ones(4), np.zeros((0, 0)), np.ones((3, 2)), np.eye(3, dtype=np.float16),
                   np.eye(3, dtype=int), np.array([[1, 1], [1 + 1e-12, 1]]), np.array([[1e100]]),
                   np.array([[np.inf]]), np.array([[np.nan]])):
        with pytest.raises(ValueError):
            prep.pack_gram(matrix)
    for raw in (bytes(11), bytes(13), struct.pack("<3f", 1, np.nan, 1), struct.pack("<3f", np.inf, 0, 1)):
        with pytest.raises(ValueError):
            prep.unpack_gram(raw, 2)
    for dim in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            prep.packed_gram_bytes(dim)


@pytest.mark.parametrize("k,n,packed,full_mib,packed_mib,six_rates", [
    (2048, 512, 8_918_016, 17, 8.50, 5_400_648),
    (5120, 2304, 63_060_480, 120.25, 60.14, 959_792_256 // 16),
])
def test_rfc_production_sizing_without_allocations(k, n, packed, full_mib, packed_mib, six_rates):
    assert prep.packed_gram_bytes(k) + prep.packed_gram_bytes(n) == packed
    assert round(packed / 2**20, 2) == packed_mib
    assert 4 * (k**2 + n**2) == full_mib * 2**20
    assert sum(wire.expert_rate_bytes(k, n, (1, 1.5, 2, 2.5, 3, 3.5)).values()) == six_rates


def test_window_waits_for_seal_and_recovers_object_counts(tmp_path):
    window = prep.RollingGramWindow(tmp_path)
    h = np.eye(3, dtype=np.float32)
    first = window.stage_gram(4, InputRole.GRAM_H13, h)
    assert window.stage_gram(4, InputRole.GRAM_H13, h) == first
    other = window.stage_gram(5, InputRole.GRAM_H2, h)
    assert window.staged_layers == (4, 5) and window.staged_bytes == 48
    window = prep.RollingGramWindow(tmp_path)
    with pytest.raises(ValueError, match="seal"):
        window.stage_gram(6, InputRole.GRAM_H13, h)
    assert window.staged_bytes == 48
    window.seal_layer(4)
    window.seal_layer(4)
    assert not (tmp_path / first.source_uri_or_relpath).exists()
    assert (tmp_path / other.source_uri_or_relpath).read_bytes() == struct.pack("<6f", 1, 0, 0, 1, 0, 1)
    assert window.staged_bytes == 24
    window.stage_gram(6, InputRole.GRAM_H13, np.eye(2))
    assert window.staged_layers == (5, 6) and window.staged_bytes == 36
    with pytest.raises(ValueError):
        prep.RollingGramWindow(tmp_path, max_staged_layers=0)


def test_restart_removes_partial_grams_and_empty_layers(tmp_path):
    window = prep.RollingGramWindow(tmp_path, max_staged_layers=1)
    entry = window.stage_gram(1, InputRole.GRAM_H13, np.eye(2))
    gram = tmp_path / entry.source_uri_or_relpath
    partial = gram.parent / ".stage-abcd"
    partial.hardlink_to(gram)
    empty = tmp_path / "grams" / "2"
    empty.mkdir()
    (empty / ".stage-0123").write_bytes(b"partial")
    (tmp_path / "grams" / "3").mkdir()

    reopened = prep.RollingGramWindow(tmp_path, max_staged_layers=1)
    assert reopened.staged_layers == (1,) and reopened.staged_bytes == 12
    assert gram.read_bytes() == struct.pack("<3f", 1, 0, 1)
    assert not partial.exists() and not empty.exists() and not (tmp_path / "grams" / "3").exists()


@pytest.mark.parametrize("published", [False, True])
def test_enospc_does_not_leak_layer_slots(tmp_path, monkeypatch, published):
    window = prep.RollingGramWindow(tmp_path, max_staged_layers=1)
    publish = prep.publish_atomic

    def no_space(directory, raw):
        if published:
            publish(directory, raw)
        raise OSError(errno.ENOSPC, "no space")

    with monkeypatch.context() as patch:
        patch.setattr(prep, "publish_atomic", no_space)
        with pytest.raises(OSError) as error:
            window.stage_gram(1, InputRole.GRAM_H13, np.eye(2))
    assert error.value.errno == errno.ENOSPC
    assert window.staged_layers == ((1,) if published else ())
    assert window.staged_bytes == (12 if published else 0)
    window.seal_layer(1)
    assert not (tmp_path / "grams" / "1").exists()
    window.stage_gram(2, InputRole.GRAM_H2, np.eye(2))
    assert prep.RollingGramWindow(tmp_path, max_staged_layers=1).staged_layers == (2,)


@pytest.fixture
def expert(tmp_path):
    header = wire.codec.encoded(dict(
        gate_up=dict(dtype="BF16", shape=[1, 32, 32], data_offsets=[0, 2048]),
        down=dict(dtype="BF16", shape=[1, 32, 16], data_offsets=[2048, 3072]),
    ))
    header += b" " * (-len(header) % 8)
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(struct.pack("<Q", len(header)) + header + b"".join(WEIGHTS))
    weights = tuple(prep.safetensors_weight_slice(shard, tensor, role, k=K, n=N, matrix_index=index)
                    for role, tensor, index in ((InputRole.WEIGHT_W1, "gate_up", 0),
                                                (InputRole.WEIGHT_W3, "gate_up", 1),
                                                (InputRole.WEIGHT_W2, "down", 0)))
    return dict(window=prep.RollingGramWindow(tmp_path), layer=1, cell_id="layer-1-expert-3",
                source_weight_digest="a" * 64, weights=weights, gram_h13=np.eye(K), gram_h2=np.eye(N))


@pytest.mark.parametrize("bits", [0x7FC0, 0x7F80, 0xFF80])
def test_nonfinite_bf16_weight_rejected_in_selected_slice(tmp_path, expert, bits):
    shard = tmp_path / "model.safetensors"
    first, second, _ = expert["weights"]
    with shard.open("r+b") as stream:
        stream.seek(second.byte_start)
        stream.write(struct.pack("<H", bits))
    assert prep.safetensors_weight_slice(shard, "gate_up", first.role, k=K, n=N) == first
    with pytest.raises(ValueError, match="nonfinite BF16 weight"):
        prep.safetensors_weight_slice(shard, "gate_up", second.role, k=K, n=N, matrix_index=1)


def test_digest_only_manifests_match_staged_bytes_without_using_slots(tmp_path, expert):
    window = prep.RollingGramWindow(tmp_path / "stage")
    expert.update(window=window, prior_h13=2 * np.eye(K), prior_h2=2 * np.eye(N))
    layers = [dict(expert, layer=i) for i in range(3)]
    planned = [prep.build_expert_input_manifest(**layer, stage=False) for layer in layers]
    assert window.staged_layers == () and window.staged_bytes == 0
    assert not window.root.exists()
    for layer, expected in zip(layers, planned, strict=True):
        if layer["layer"] == 2:
            assert prep.build_expert_input_manifest(**layer, stage=False) == expected
            window.seal_layer(0)
        staged = prep.build_expert_input_manifest(**layer)
        assert staged.canonical_bytes() == expected.canonical_bytes()
        assert staged.sha256 == expected.sha256


@pytest.mark.parametrize("samples,roles", [(32, ()), (16, ("PRIOR_H13",)), (0, ("PRIOR_H13", "PRIOR_H2"))])
def test_expert_manifest_pins_ranges_sidecars_and_cold_priors(tmp_path, expert, samples, roles):
    priors = {r.lower(): 2 * expert[r.lower().replace("prior", "gram")] for r in roles}
    if samples == 0:
        expert.update(gram_h13=np.zeros((K, K)), gram_h2=np.zeros((N, N)))
    manifest = prep.build_expert_input_manifest(**expert, **priors)
    shard = tmp_path / "model.safetensors"
    base = shard.stat().st_size - 3072
    for index, (entry, payload) in enumerate(zip(expert["weights"], WEIGHTS, strict=True)):
        assert (entry.byte_start, entry.byte_end) == (base + index * 1024, base + index * 1024 + 1023)
        assert entry.sha256 == digest(payload) and entry.source_uri_or_relpath == shard.name
    with pytest.raises(ValueError, match="outside"):
        prep.safetensors_weight_slice(shard, "gate_up", InputRole.WEIGHT_W1, k=K, n=N, matrix_index=2)
    sidecars = [e for e in manifest.entries if e.gram_packing != GramPacking.NONE]
    assert {e.role for e in sidecars} == {"GRAM_H13", "GRAM_H2", *roles}
    for e in sidecars:
        raw = (tmp_path / e.source_uri_or_relpath).read_bytes()
        assert e.gram_packing == GramPacking.FP32_UPPER_TRI_PACKED and digest(raw) == e.sha256
        assert (e.byte_start, e.byte_end) == (0, len(raw) - 1)
    # 32 and 16 columns need 2,112 and 544 bytes. Both priors double the transfer.
    assert sum(e.byte_size for e in sidecars) == expert["window"].staged_bytes == {32: 2656, 16: 4768, 0: 5312}[samples]
    path = tmp_path / "manifests" / f"{manifest.sha256}.json"
    expert["window"].seal_layer(1)
    assert expert["window"].staged_bytes == 0 and digest(path.read_bytes()) == manifest.sha256
    assert wire.ComputeInputManifestV2.parse(wire.loads(path.read_bytes())) == manifest


def _roles(rate):
    return tuple(prep.ExpertRoleWire(role, LEAVES[role], role == "w3", {
        "ext.trellis": bytes([index]) * int(rate * 64), "urtq1": b"UTQ1", "su": ONE * k, "sv": NEGATIVE_ONE * n,
    }) for index, role, k, n in ((1, "w1", 32, 16), (3, "w3", 32, 16), (2, "w2", 16, 32)))


@pytest.mark.parametrize("rate", RATES_V11)
def test_wire_roles_and_four_plane_digest(rate):
    roles = _roles(rate)
    raw, upload = prep.serialize_expert_rate_wire(roles, K, N, rate)
    size = 100 + int(rate * 64)
    label = format_urtq_name(rate, allow_v11=True)
    assert len(raw) == 3 * size == wire.expert_rate_bytes(K, N, (rate,))[label]
    assert upload.wire_sha256 == digest(raw)
    assert tuple(e.role for e in upload.roles) == ("w1", "w3", "w2")
    for i, entry in enumerate(upload.roles):
        assert entry.wire_sha256 == digest(raw[i * size:(i + 1) * size])
    assert raw[-size:] == b"\x02" * (size - 100) + b"UTQ1" + ONE * 16 + NEGATIVE_ONE * 32
    assert prep.parse_expert_rate_wire(raw, K, N, upload) == roles
    prefix = f"layers.1.ffn.experts.3.w2|{label}."
    expected = [
        Dsv41CellPlane(prefix + "ext.trellis", "I16", (1, 2, int(16 * rate)), b"\x02" * (size - 100)),
        Dsv41CellPlane(prefix + "urtq1", "I32", (), b"UTQ1"),
        Dsv41CellPlane(prefix + "su", "BF16", (16,), ONE * 16),
        Dsv41CellPlane(prefix + "sv", "BF16", (32,), NEGATIVE_ONE * 32),
    ]
    assert roles[2].dsv41_wire_sha256(K, N, rate) == compute_dsv41_cell_wire_sha256(expected)


def test_wire_rejects_wrong_order_nonfinite_scales_and_tampering():
    a, b, c = _roles(2)
    raw, upload = prep.serialize_expert_rate_wire((a, b, c), K, N, 2)
    for planes in (dict(reversed(list(a.planes.items()))), dict(a.planes, urtq1=b"BAD!"),
                   dict(a.planes, su=b"\x80\x7f" * 32), dict(a.planes, sv=ONE * 15)):
        with pytest.raises(ValueError):
            prep.serialize_expert_rate_wire((replace(a, planes=planes), b, c), K, N, 2)
    with pytest.raises(ValueError, match="role order"):
        prep.serialize_expert_rate_wire((a, c, b), K, N, 2)
    changed = b"\0" + raw[1:]
    for bad in (changed, raw[1:], raw + b"\0"):
        with pytest.raises(ValueError):
            prep.parse_expert_rate_wire(bad, K, N, upload)
    with pytest.raises(ValueError, match="role wire"):
        prep.parse_expert_rate_wire(changed, K, N, replace(upload, wire_sha256=digest(changed)))


@pytest.fixture
def sandbox(tmp_path, expert, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    manifest = prep.build_expert_input_manifest(**expert, prior_h13=2 * np.eye(K), prior_h2=2 * np.eye(N))
    files = []
    for entry in manifest.entries:
        path = tmp_path / entry.role.value
        source = (tmp_path / entry.source_uri_or_relpath).read_bytes()
        path.write_bytes(source[entry.byte_start:entry.byte_end + 1])
        files.append(wire.SandboxInputFile(str(path), entry.sha256, entry.role, entry.gram_packing))
    backend = child.ReferenceCpuWireBackend()
    request = wire.SandboxChildRequest("routed_moe_encode", tuple(files), str(tmp_path / "out"), 0, 20.0,
                                       K, N, (1, 2.5, 4), backend.numeric_contract_sha256,
                                       backend.encoder_contract_version, wire.ChildCancellationPolicy())
    path = tmp_path / "request.json"
    path.write_bytes(request.canonical_bytes())
    return request, path, tmp_path / "out" / "results.json", backend, manifest


def test_direct_child_enforces_offline_mode_before_work(sandbox):
    request, path, result, backend, _ = sandbox

    def deadline():
        assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
        return request.deadline_monotonic_s

    assert child.run_compute_child(path, result, backend=backend, monotonic=deadline) == 75


def test_multi_rate_guard_rejection_keeps_bytes(sandbox):
    request, path, result, backend, _ = sandbox

    def run():
        assert child.run_compute_child(path, result, backend=backend, monotonic=lambda: 1.0) == 0
        results = [wire.SandboxChildResult.parse(doc) for doc in wire.loads(result.read_bytes())]
        assert [r.upload.rate_label for r in results] == ["URTQ1_KA1_M0000", "URTQ1_KA2_MAAAA", "URTQ1_KA4_M0000"]
        outputs = {}
        for rate, item in zip(request.rate_menu, results, strict=True):
            raw = Path(item.output_path(request)).read_bytes()
            roles = prep.parse_expert_rate_wire(raw, K, N, item.upload)
            assert [r.guard_rejected for r in item.upload.roles] == [False, True, False]
            assert roles[1].role == "w3" and roles[1].planes["ext.trellis"] == bytes(int(rate * 64))
            assert roles[1].planes["su"] == ONE * K and any(roles[1].planes["sv"])
            assert item.upload.roles[1].byte_size == 100 + int(rate * 64)
            outputs[rate] = raw
        return outputs

    first = run()
    assert run() == first
    assert not list(result.parent.glob(".tmp-*"))


@pytest.mark.parametrize("role", list(InputRole))
def test_refuses_modified_input_before_encode(sandbox, role):
    request, path, result, backend, _ = sandbox
    source = Path(next(f.local_path for f in request.input_files if f.role == role))
    raw = source.read_bytes()
    source.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        child.run_compute_child(path, result, backend=backend, monotonic=lambda: 1.0)
    assert not list(result.parent.glob("*.bin"))


@pytest.mark.parametrize("change", [dict(numeric_contract_sha256="f" * 64), dict(encoder_contract_version="unknown"),
                                    dict(operation="other"), dict(gpu_device_num=-1), dict(cancellation={}),
                                    dict(input_files=[]), dict(extra=True)])
def test_child_refuses_wrong_pins_or_invalid_request(sandbox, change):
    request, path, result, backend, _ = sandbox
    path.write_bytes(wire.codec.encoded(asdict(request) | change))
    with pytest.raises(ValueError):
        child.run_compute_child(path, result, backend=backend, monotonic=lambda: 1.0)
    assert not result.exists()


def test_wider_h2_needs_no_prior_at_k_samples(sandbox):
    request, _, _, _, manifest = sandbox
    priors = {InputRole.PRIOR_H13, InputRole.PRIOR_H2}
    files = tuple(f for f in request.input_files if f.role not in priors)
    manifest = replace(manifest, entries=tuple(e for e in manifest.entries if e.role not in priors))
    backend = child.UrtqGpuBackend(prep.expert_numeric_contract([(manifest, N, LEAVES)]))
    assert backend._facts(replace(request, k=N, n=K, input_files=files)) == (N, LEAVES)


def test_gram_signal_can_come_from_observations_or_prior():
    h, zero = np.eye(2), np.zeros((2, 2))
    child._check_gram_signal(1, h, zero)
    child._check_gram_signal(1, zero, h)
    child._check_gram_signal(0, zero, h)
    with pytest.raises(ValueError, match="missing Gram signal"):
        child._check_gram_signal(1, zero, zero)
    with pytest.raises(ValueError, match="zero visits"):
        child._check_gram_signal(0, h, h)


def test_production_requires_authenticated_sample_counts_and_leaf_names(sandbox):
    request, path, result, _, manifest = sandbox
    raw = prep.expert_numeric_contract([(manifest, 12, LEAVES)])
    request = replace(request, numeric_contract_sha256=digest(raw), encoder_contract_version=prep.ENCODER_CONTRACT_VERSION)
    path.write_bytes(request.canonical_bytes())
    assert child.UrtqGpuBackend(raw)._facts(request) == (12, LEAVES)
    path.with_name("numeric_contract.json").write_bytes(prep.expert_numeric_contract([(manifest, 13, LEAVES)]))
    with pytest.raises(ValueError, match="contract mismatch"):
        child.main(["--request", str(path), "--result", str(result)])
    wrong = prep.expert_numeric_contract([(manifest, 32, LEAVES)])
    path.with_name("numeric_contract.json").write_bytes(wrong)
    path.write_bytes(replace(request, numeric_contract_sha256=digest(wrong)).canonical_bytes())
    with pytest.raises(ValueError, match="prior roster"):
        child.run_compute_child(path, result, monotonic=lambda: 1.0)


def test_child_refuses_input_symlink_and_result_alias(sandbox):
    request, path, result, backend, _ = sandbox
    source = Path(request.input_files[0].local_path)
    with pytest.raises(ValueError, match="conflicting"):
        child.run_compute_child(path, source, backend=backend, monotonic=lambda: 1.0)
    target = source.rename(source.with_suffix(".data"))
    source.symlink_to(target)
    with pytest.raises(OSError):
        child.run_compute_child(path, result, backend=backend, monotonic=lambda: 1.0)
    assert not list(result.parent.glob("*.bin"))


@pytest.mark.parametrize("interrupt_rate,exit_code", [(1, 75), (4, 0)])
def test_sigterm_yields_only_if_rates_remain(sandbox, interrupt_rate, exit_code):
    request, path, result, _, _ = sandbox

    class Interrupt(child.ReferenceCpuWireBackend):
        def prepare(self, request, inputs):
            encode = super().prepare(request, inputs)

            def stop_during_rate(rate):
                if rate == interrupt_rate:
                    signal.raise_signal(signal.SIGTERM)
                return encode(rate)

            return stop_during_rate

    previous = signal.getsignal(signal.SIGTERM)
    assert child.run_compute_child(path, result, backend=Interrupt(), monotonic=lambda: 1.0) == exit_code
    assert signal.getsignal(signal.SIGTERM) == previous
    items = [wire.SandboxChildResult.parse(doc) for doc in wire.loads(result.read_bytes())]
    rates = request.rate_menu[:request.rate_menu.index(interrupt_rate) + 1]
    assert [item.upload.rate_label for item in items] == [format_urtq_name(rate) for rate in rates]
    assert set(result.parent.glob("*.bin")) == {Path(item.output_path(request)) for item in items}
    for item in items:
        assert digest(Path(item.output_path(request)).read_bytes()) == item.upload.wire_sha256


def test_expired_deadline_yields_without_work(sandbox):
    request, path, result, backend, _ = sandbox
    assert child.run_compute_child(path, result, backend=backend, monotonic=lambda: request.deadline_monotonic_s) == 75
    assert wire.loads(result.read_bytes()) == [] and not list(result.parent.glob("*.bin"))


def test_supervisor_renewal_extends_child_deadline(sandbox):
    request, path, result, backend, _ = sandbox
    child.replace_private_file(path.parent / "lease/deadline", b"40")
    assert child.run_compute_child(path, result, backend=backend, monotonic=lambda: 25.) == 0
    assert len(wire.loads(result.read_bytes())) == len(request.rate_menu)
