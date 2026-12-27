"""Observe source payload/hash access and candidate installation on tiny CPU tensors."""
import json
import struct

import pytest
import torch
from safetensors.torch import save_file

import g3_lib as library
import g3_offline_decoded_kl as evaluator
import g3_source_reads as readset
import g3_residency as residency

QNAME = "model.language_model.layers.0.mlp.experts.0.gate_proj"
SOURCE_NAME = f"{QNAME}.weight"
SOURCE_VALUES = ((0, 1, 2, 3), (4, 5, 6, 7))


@pytest.fixture(scope="module")
def source_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("g3-source")
    tensors = {SOURCE_NAME: torch.tensor(SOURCE_VALUES, dtype=torch.bfloat16),
               "model.language_model.layers.0.self_attn.q_proj.weight":
                   torch.ones(4, 4, dtype=torch.bfloat16)}
    save_file(tensors, str(root / "model.safetensors"))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(tensors, "model.safetensors")}))
    (root / "candidate").write_bytes(b"abcA8!!T8R!")
    return root, library.tensor_sha256(tensors[SOURCE_NAME])


@pytest.fixture
def source_case(source_checkpoint):
    root, digest = source_checkpoint
    return root, torch.tensor(SOURCE_VALUES, dtype=torch.bfloat16), {
        "qname": QNAME, "kind": "routed", "role": "gate_proj", "expert": 0,
        "source_sha256": digest, "a8_rendered_shape": [2, 4],
        "a8_rendered_sha256": "a" * 64,
        "a8_format": "EXL3",
        "a8_wire": {"root": "exl3", "ranges": [["candidate", 3, 4]],
                    "member_bytes": 4, "wire_sha256": evaluator.sha_bytes(b"A8!!")},
    }


@pytest.mark.parametrize("arms", [
    ["a8_w"], ["a8_w", "a8_wa"], ["a8_w", "t8r_w"], ["a8_routed_only_w"],
])
def test_overwritten_source_is_neither_read_nor_hashed_before_candidate_forwards(
    monkeypatch, arms, source_case,
):
    root, expected, row = source_case
    replacements = {
        b"A8!!": expected.flip(0).contiguous(),
        b"T8R!": expected.add(10),
    }
    row.update(
        a8_rendered_sha256=library.tensor_sha256(replacements[b"A8!!"]),
        t8r_rendered_shape=[2, 4],
        t8r_rendered_sha256=library.tensor_sha256(replacements[b"T8R!"]),
        t8r_format="EXL3", t8r_wire={"root": "exl3", "ranges": [["candidate", 7, 4]],
                                     "member_bytes": 4, "wire_sha256": evaluator.sha_bytes(b"T8R!")},
    )
    rows = {0: [row]}
    reads = readset.SourceReads(root, arms, rows)
    assert reads.omitted == {SOURCE_NAME}
    plan, _ = evaluator.plan_arms(arms, rows)

    def decode(blob, cols, rows, *, device):
        assert (cols, rows) == (4, 2)
        return replacements[blob].to(device)

    monkeypatch.setattr(evaluator.g3_exl3, "decode_wire", decode)
    installer = evaluator.MultiInstaller(
        None, arms, rows, plan, {"exl3": str(root)}, 1,
    )

    def forbidden_access(*args, **kwargs):
        pytest.fail("overwritten source payload or source hash accessed")

    try:
        with monkeypatch.context() as guard:
            guard.setattr(readset, "safe_open", forbidden_access)
            guard.setattr(residency, "staged_range", forbidden_access)
            guard.setattr(evaluator, "bytes_sha256hex", forbidden_access)
            with reads.open(str(root / "model.safetensors"), framework="pt") as handle:
                source = handle.get_tensor(SOURCE_NAME)
            source.fill_(123)
            assert installer.source_gate(0, [source])["source_hashes"] == 0
            assert installer.hash.submitted == 0
        inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        for position, arm in enumerate(arms):
            installer.install(0, position, [source])
            replacement = replacements[b"T8R!" if evaluator.ARMS[arm][0] == "t8r" else b"A8!!"]
            assert torch.equal(source, replacement)
            assert torch.equal(inputs @ source.float().T, inputs @ replacement.float().T)
        assert installer.hash.submitted == sum(len(step["decode"]) for step in plan[0])
        assert installer.hash.all_matched
        assert reads.stats["source_bytes"] == 0
        assert reads.stats["omitted_bytes"] == expected.numel() * 2
    finally:
        for reader in installer.readers.values():
            reader.close()
        installer.hash.close()


@pytest.mark.parametrize("mode", ["null", "SOURCE", "shared", "dense"])
@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("backend", ["staged", "safetensors"])
def test_consumed_original_retains_payload_read_and_own_digest_check(
    source_case, monkeypatch, mode, corrupt, backend,
):
    root, expected, row = source_case
    arms = ["null", "a8_w"] if mode == "null" else ["a8_w"]
    if mode == "SOURCE":
        row["a8_format"] = "SOURCE"
    if mode in {"shared", "dense"}:
        row["kind"] = mode
        arms = ["a8_routed_only_w", "a8_w"]
    rows = {0: [row]}
    reads = readset.SourceReads(root, arms, rows)
    assert not reads.omitted
    payload_reads, hashes = [], []
    original_open = readset.safe_open
    original_hash = evaluator.bytes_sha256hex

    def staged_payload(path, offset, size):
        if backend != "staged":
            return None
        payload_reads.append((path, offset, size))
        with open(path, "rb") as handle:
            handle.seek(offset)
            return bytearray(handle.read(size))

    def observed_open(path, **kwargs):
        assert backend == "safetensors"
        payload_reads.append(path)
        return original_open(path, **kwargs)

    def observed_hash(raw):
        hashes.append(len(raw))
        return original_hash(raw)

    monkeypatch.setattr(residency, "staged_range", staged_payload)
    monkeypatch.setattr(readset, "safe_open", observed_open)
    monkeypatch.setattr(evaluator, "bytes_sha256hex", observed_hash)
    with reads.open(str(root / "model.safetensors"), framework="pt") as handle:
        source = handle.get_tensor(SOURCE_NAME)
    assert torch.equal(source, expected)
    assert len(payload_reads) == 1
    assert reads.stats["source_bytes"] == expected.numel() * 2
    if corrupt:
        source = source.add(1)
    plan, _ = evaluator.plan_arms(arms, rows)
    installer = evaluator.MultiInstaller(None, arms, rows, plan, {"exl3": "/"}, 1)
    try:
        if corrupt:
            with pytest.raises(library.HashGateError):
                installer.source_gate(0, [source])
        else:
            assert installer.source_gate(0, [source])["source_hashes"] == 1
        assert hashes == [expected.numel() * 2]
        assert installer.hash.submitted == 1
    finally:
        installer.hash.close()


def test_g3_header_refuses_tensor_extent_that_disagrees_with_shape(tmp_path):
    header = json.dumps({"weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}).encode()
    original = struct.pack("<Q", len(header)) + header + bytes(8)
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(original)
    with pytest.raises(ValueError) as caught:
        readset.shard_header(shard)
    assert str(caught.value) == f"{shard}: corrupt tensor extent weight"
    assert list(tmp_path.iterdir()) == [shard]
    assert shard.read_bytes() == original
