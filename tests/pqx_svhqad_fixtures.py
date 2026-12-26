"""Shared CPU checkpoint and calibration fixtures for Stage 4 SVH-QAD v2 tests."""
import hashlib
import json
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from prismaquant import pqx_a8_fake_quant as a8, pqx_qad, pqx_spec, pqx_svhqad_v2 as stage, urtq_spec

SMALL = dict(min_fit_rows=1, min_eval_rows=1)
A16_LEAVES = [f"model.layers.0.attn.wo_a.g{i}" for i in range(8)] + ["lm_head", "model.layers.0.mlp.experts.0.w1"]


def _checkpoint(root, *, form="tensor_storage", stem="quantization_config", suffix="", extra=(), bf16=()):
    root.mkdir()
    leaves = ("q_proj", "lm_head", *extra)
    storage = {key: urtq_spec.leaf_descriptor(2, "bf16" if key in bf16 else "fp16") for key in leaves}
    storage["input_norm"] = dict(quant_format="fp16")
    storage["q_proj"].update(activation_bits=8, activation_format="int8")
    summary = dict(urtq_spec.PQX_SUMMARY, codebook=urtq_spec.CODEBOOK,
                   must_understand=["urtq1", "custom_rotation", "per_leaf_activation_precision"])
    if bf16:
        summary["must_understand"].append("bf16_scales")
    side = summary | (pqx_spec.compact_leaf_storage(storage) if form == "compact" else {form: storage})
    raw = json.dumps(side).encode()
    name = stem + ".json" + suffix
    (root / name).write_bytes(pqx_spec.compress_pqx_sidecar(raw, {"": "none", ".gz": "gzip", ".zst": "zstd"}[suffix]))
    (root / "config.json").write_text(json.dumps(dict(quantization_config=summary)))
    gen = torch.Generator().manual_seed(15)
    tensors = {"input_norm.weight": torch.ones(16).half()}
    for leaf in leaves:
        tensors[leaf + ".ext.trellis"] = torch.randint(-32768, 32768, (1, 1, 32), generator=gen, dtype=torch.int16)
        tensors[leaf + ".urtq1"] = torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32)
        dtype = torch.bfloat16 if leaf in bf16 else torch.float16
        tensors[leaf + ".su"] = torch.linspace(.125, .5, 16).to(dtype)
        tensors[leaf + ".sv"] = torch.linspace(.25, 1., 16).to(dtype)
    save_file(tensors, root / "model.safetensors")
    (root / "tokenizer.json").write_text("{}")
    _sign_fixture(root)
    return name


def _sign_fixture(root):
    files = (p for p in sorted(root.rglob("*")) if p.is_file() and p.name != "SHA256SUMS")
    (root / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in files))


def _check_hashes(root):
    remaining = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p != root / "SHA256SUMS"}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        remaining.remove(name)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    assert not remaining


def _nested_assets(src):
    (src / "engram").mkdir()
    (src / "encoding").mkdir()
    (src / "encoding/encoding.py").write_text("version = 1")
    (src / "encoding/encoding.py").chmod(0o600)
    (src / "model.safetensors.index.json").write_text("{}")
    for i in (1, 14):
        save_file({"block": torch.tensor([i])}, src / f"engram/L{i}.safetensors")
    _sign_fixture(src)


def _calibration(path):
    x = torch.eye(16)
    batch = dict(inputs=x, teacher_logits=2 * x, eval_inputs=-x, eval_teacher_logits=-2 * x)
    save_file(batch, path)
    return batch


def _cli_without_scipy(spec, dst, *options):
    path = dst.parent / "spec.json"
    path.write_text(json.dumps(spec))
    code = """
import sys
sys.modules["scipy"] = None
from prismaquant import pqx_a8_fake_quant, pqx_crossterm_damping, pqx_svhqad_v2
result = pqx_svhqad_v2.main()
assert not any(n.startswith("scipy.") for n in sys.modules)
raise SystemExit(result)
"""
    subprocess.run([sys.executable, "-c", code, "--spec", str(path), "--output-dir", str(dst), *options], check=True)
    return json.loads((dst / "svhqad_v2_receipt.json").read_bytes())


def check_production_stage_and_cli(src, dense, norm):
    """Run the same checks on the independent wire fixture and the compiler's release."""
    tmp_path = src.parent
    api, cli = tmp_path / "api", tmp_path / "cli"
    q, k, v_leaf = dense
    _check_hashes(src)
    shard = src / "model.safetensors"
    original = load_file(shard)
    width = len(original[norm])
    ids = torch.arange(2048).reshape(8, 256)
    inputs = torch.randn(2048, width, generator=torch.Generator().manual_seed(6531))
    x, held = inputs.chunk(2)
    z = nn.functional.rms_norm(inputs, (width,), eps=1e-6)
    calibration = {}
    for name in dense:
        c = urtq_spec.urtq_decode(original[name + ".ext.trellis"], 2)
        u, v = original[name + ".su"], original[name + ".sv"]
        fit, target = a8.a8_urtq_linear(z, c, u, v, fp16_ste=False).chunk(2)
        path = tmp_path / f"{name}.safetensors"
        save_file(dict(inputs=x, teacher_logits=1.25 * fit, eval_inputs=held, token_ids=ids[:4], eval_token_ids=ids[4:],
                       eval_teacher_logits=target if name == v_leaf else 1.25 * target), path)
        calibration[name] = dict(path=str(path), norm_key=norm, eps=1e-6)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), calibration=calibration, config=dict(steps=4, warmup_steps=1, lr=.05))
    report = stage.run_svhqad_v2_stage(spec, api)
    assert report == json.loads((api / "svhqad_v2_receipt.json").read_bytes()) == _cli_without_scipy(spec, cli)
    assert report["production"] is True and report["config"]["norm_mode"] == "freeze"
    assert report["activation_format_counts"] == {"fp8_e4m3": 3, "a16": 10}
    exact = dict(max_abs_diff=0., mse=0., kl=0.)
    assert report["fresh_reload"] == {q: exact, k: exact}
    for name, fit in report["fits"].items():
        assert fit["production"] is True and fit["fit_rows"] == fit["eval_rows"] == 1024
        assert fit["loss_mode"] == "rel_mse"
        if name == v_leaf:
            assert fit["kept_source"] and fit["best_step"] == 0 and fit["initial_eval_loss"] == 0
        else:
            assert fit["best_step"] > 0 and fit["best_eval_loss"] < fit["initial_eval_loss"]

    kept = tmp_path / "kept"
    zero = stage.run_svhqad_v2_stage(spec | dict(calibration={v_leaf: calibration[v_leaf]}), kept)
    assert zero["fits"][v_leaf]["best_step"] == 0 and shard.name not in zero["changed_sha256"]
    for out in (api, cli, kept):
        dst = out / "checkpoint"
        assert (dst / shard.name).samefile(shard) == (out == kept)
        assert stage.verify_zero_resident_delta(src, dst)["resident_delta_bytes"] == 0
        assert not any(p.is_symlink() for p in dst.rglob("*"))
        for rel in ("engram/L1.safetensors", "engram/L14.safetensors", "encoding/encoding.py"):
            assert (dst / rel).parent.is_dir() and (dst / rel).is_file()
            assert (dst / rel).read_bytes() == (src / rel).read_bytes()
        side = pqx_spec.read_pqx_metadata(dst / "quantization_config.json.zst")
        storage = pqx_spec.expand_leaf_storage(side["leaf_defaults"], side["leaf_overrides"],
                                               [*dense, *A16_LEAVES, norm.removesuffix(".weight")])
        assert all("activation_format" not in storage[name] for name in A16_LEAVES)
        assert all(storage[name]["activation_format"] == "fp8_e4m3" for name in dense)
        written = load_file(dst / shard.name)
        assert written.keys() == original.keys()
        changed = {k for k in written if not torch.equal(written[k].reshape(-1).view(torch.uint8),
                                                        original[k].reshape(-1).view(torch.uint8))}
        expected = {name + suffix for name in dense[:2] for suffix in (".su", ".sv")}
        assert changed == (set() if out == kept else expected)
        _check_hashes(dst)

    published = api / "checkpoint" / shard.name
    header = pqx_qad.read_safetensors_header(published)
    offset = len(header.prefix) + header.tensors[q + ".ext.trellis"]["data_offsets"][0]
    raw = bytearray(published.read_bytes())
    raw[offset] ^= 1
    published.write_bytes(raw)
    with pytest.raises(ValueError, match="SHA256SUMS mismatch"):
        pqx_qad.fit_output_scales(published, tmp_path / "bad", {q: torch.ones(16)}, {q: (width, 16)})
    assert not (tmp_path / "bad").exists()
    _check_hashes(src)
