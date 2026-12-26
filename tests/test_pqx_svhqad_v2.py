"""CPU oracles for Stage 4. One worker and one child share four cores and 8 GiB."""
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from prismaquant import pqx_a8_fake_quant as a8, pqx_checkpoint_stage, pqx_qad, pqx_spec, pqx_svhqad_v2 as stage, urtq_spec
from prismaquant.pact_activation_modes import A16, write_checkpoint


def _e4m3(x):
    # A three-bit fraction and a minimum normal exponent of -6.
    step = 2. ** max(-9, math.frexp(abs(x))[1] - 4) if abs(x) >= 2. ** -6 else 2. ** -9
    return math.copysign(min(448., round(abs(x) / step) * step), x)


def _reference(row, fp8):
    hi = max(abs(x) for x in row)
    if not hi:
        return row.tolist()
    e = math.ceil(math.log2(float(hi)))
    if fp8:
        return [math.ldexp(_e4m3(math.ldexp(float(x), 8 - e)), e - 8) for x in row]
    peak = np.float32(math.ldexp(float(hi), -e))
    inv, scale = np.float32(127) / peak, peak / np.float32(127)
    codes = [np.rint(np.float32(math.ldexp(float(x), -e)) * inv) for x in row]
    return [math.ldexp(float(value * scale), e) for value in codes]


@pytest.mark.parametrize("fp8", [True, False])
def test_extreme_rows_match_scalar_rounding_bit_for_bit(fp8):
    tiny = 2. ** -149
    rows = [[tiny, -tiny, 0., 0.], [tiny, 5 * tiny, 99 * tiny, 0.], [0.] * 4,
            [2. ** -126, -tiny, 2. ** -127, 0.], [1., 1.5 / 127, .11, -.09],
            [1e38, -1e37, 0., 1e-37], [2. ** 127, .23, 0., -2. ** 125],
            [.5, .25, 0., -.75], [1.0000001192092896, 1., -.5, 2. ** -17]]
    x = torch.tensor(rows, requires_grad=True)
    quantize = a8.quantize_activation_fp8 if fp8 else a8.quantize_activation_int8
    result = quantize(x)
    expected = torch.tensor([_reference(row, fp8) for row in x.detach().numpy()], dtype=torch.float32)
    assert torch.isfinite(result).all()
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
    result.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_padding_bad_rows_and_group_isolation():
    q = torch.ones(2, 3, 131)
    q[..., 128:] = torch.tensor([2. ** -149, 0., 2. ** -148])
    q[0, 1, 0], q[1, 0, 0] = torch.inf, torch.nan
    fp8, i8 = a8.quantize_activation_fp8(q), a8.quantize_activation_int8(q)
    for i, j in [(0, 1), (1, 0)]:
        assert fp8[i, j].isnan().all() and i8[i, j, :128].isnan().all()
    assert torch.equal(i8[..., 128:], q[..., 128:])
    assert torch.equal(fp8[0, 0, :128], q[0, 0, :128])


def test_codeword_rounding_saturates_and_ties_to_even():
    c = torch.tensor([-8., -1.0625, .015625, 1.1875, 10.], requires_grad=True)
    fp = a8.quantize_codeword_fp8(c)
    assert torch.equal(fp, torch.tensor([-7., -1., .015625, 1.25, 7.]))
    d = 1.5068359375 / 127
    x = torch.tensor([-.5, 1.5, 2.5, 999., -999.]) * d
    assert torch.equal(a8.quantize_codeword_int8(x), torch.tensor([0., 2., 2., 127., -127.]) * d)
    fp.sum().backward()
    assert torch.equal(c.grad, torch.ones_like(c))


def test_joint_ste_matches_writeback_and_analytical_derivatives():
    generator = torch.Generator().manual_seed(413)
    for u, v in (([0., -.125, 1.], [.5, 1.]), ([2. ** -14, 32., 0.], [-.25, .5]), ([0.] * 3, [0., 1.])):
        su, sv = torch.tensor(u).half(), torch.tensor(v).half()
        layer = a8.A8UrtqLinear(torch.ones(3, 2), su, sv)
        with torch.no_grad():
            for p in layer.parameters():
                p.uniform_(-.15, .15, generator=generator)
        expected = pqx_qad.materialize_scales(su, sv, layer.log_u.exp(), layer.log_v.exp())
        for actual, ref in zip(layer.effective_scales(), expected[:2]):
            assert actual.dtype == torch.float16 and torch.equal(actual.view(torch.int16), ref.view(torch.int16))
            assert not actual[actual == 0].signbit().any()
    u = torch.tensor([.5, .25], requires_grad=True)
    v = torch.tensor([2., 1.], requires_grad=True)
    x = torch.tensor([[1., 2.]])
    c = torch.tensor([[1., 3.], [2., -1.]])
    a8.a8_urtq_linear(x, c, u, v, "a16").sum().backward()
    assert torch.equal(u.grad, torch.tensor([5., 6.]))
    assert torch.equal(v.grad, torch.tensor([1.5, 1.]))
    out = a8.A8UrtqLinear(c, None, v.half())
    out.log_v.data.copy_(torch.tensor([.123, -.154]))
    assert out.effective_scales()[0] is None
    assert torch.equal(out.effective_scales()[1], pqx_qad.materialize_output_scales(v.half(), out.log_v.exp()))
    with pytest.raises(ValueError, match="FP16"):
        a8.balance_and_fp16_ste(torch.tensor([1e-20, 1e20]), v)
    with pytest.raises(ValueError, match="FP16"):
        a8.fp16_ste(torch.tensor([1e-20]))
    with pytest.raises(ValueError, match="unknown"):
        a8.a8_urtq_linear(x, c, u, v, "typo")


@pytest.mark.parametrize("mode", ["fp8_e4m3", "int8"])
def test_module_uses_both_quantized_operands(mode):
    x = torch.tensor([[.137, -.51]])
    c = torch.tensor([[.3, -.45], [.732, 1.1]])
    layer = a8.A8UrtqLinear(c, torch.ones(2), torch.ones(2), mode, torch.ones(2))
    fp = mode == "fp8_e4m3"
    q = torch.tensor(_reference(x[0].numpy(), fp), dtype=torch.float32)
    if fp:
        w = torch.tensor([[_e4m3(64 * y) / 64 for y in row] for row in c.tolist()])
    else:
        w = torch.tensor([[25., -38.], [62., 93.]]) * (1.5068359375 / 127)
    torch.testing.assert_close(layer(x), (q @ w + 1).unsqueeze(0), rtol=0, atol=0)


def _student(name="linear"):
    return a8.A8UrtqLinear(torch.eye(2), torch.ones(2).half(), torch.ones(2).half(), leaf_name=name)


SMALL = dict(min_fit_rows=1, min_eval_rows=1)


@pytest.mark.parametrize("case", ["copy", "permuted", "reshape", "partial", "signed zero", "offset", "tokens",
                                  "bf16", "fp16-fp32", "bf16-fp16", "bf16-fp32"])
def test_fit_refuses_even_one_shared_row_before_forward(case):
    x = torch.arange(32.).reshape(16, 2)
    held = x.clone()
    if case == "permuted":
        held = x.flip(0)
    elif case == "reshape":
        x, held = x[:8].reshape(2, 4, 2), held[:8]
    elif case == "partial":
        held = torch.arange(100., 164.).reshape(32, 2)
        held[27] = x[3]
    elif case == "signed zero":
        x[0, 0], held = -0., held[:1]
    elif case == "offset":
        x = torch.arange(65.)[1:].reshape(16, 4)[:, ::2]
        held = x[-1:].clone()
    elif case == "tokens":
        x = torch.arange(32).reshape(4, 8)
        held = x[[3, 1]].int()
    elif case == "bf16":
        x, held = x.bfloat16(), held.bfloat16()
    elif "-" in case:
        dtypes = dict(fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32)
        x, held = (x.to(dtypes[d]) for d in case.split("-"))

    def logits(t):
        return torch.zeros((*t.shape, 2)) if case == "tokens" else t

    model = _student()
    model.register_forward_pre_hook(lambda *_: pytest.fail("fit started with overlapping inputs"))
    with pytest.raises(ValueError, match="overlap encoder rows" if case == "tokens" else "distinct held-out.*overlapping rows"):
        stage.optimize_svhqad_v2(model, x, logits(x), eval_inputs=held, eval_teacher_logits=logits(held),
                                 config=stage.SvhQadV2Config(**SMALL), production=False)
    if case == "signed zero":
        assert x[0, 0].signbit()


def test_production_limits_cannot_be_disabled_by_recipe_or_non_boolean_flag(tmp_path, monkeypatch):
    config = stage.SvhQadV2Config()
    assert config.min_fit_rows == config.min_eval_rows == 1024
    spec = dict(schema=stage.SCHEMA, src_dir=str(tmp_path / "unused"))
    monkeypatch.setattr(stage, "_Checkpoint", lambda *_: pytest.fail("preflight started"))
    out = tmp_path / "out"
    for patch, message in [({"production": False}, "invalid stage spec"),
                           ({"config": {"production": False}}, "unknown configuration field")]:
        with pytest.raises(ValueError, match=message):
            stage.run_svhqad_v2_stage(spec | patch, out)
    for settings, flags in [({"min_fit_rows": 1023}, {}), ({"min_eval_rows": 1023}, {}), ({}, {"production": 0})]:
        with pytest.raises(ValueError, match="production"):
            stage.run_svhqad_v2_stage(spec | dict(config=settings), out, **flags)
        with pytest.raises(ValueError, match="production"):
            stage.optimize_svhqad_v2(None, None, None, eval_inputs=None, eval_teacher_logits=None,
                                     config=stage.SvhQadV2Config(**settings), **flags)
    assert not out.exists()


@pytest.mark.parametrize("split", ["", "eval_"])
@pytest.mark.parametrize("masked", [False, True])
def test_production_counts_completion_rows_before_fitting_any_leaf(tmp_path, monkeypatch, split, masked):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    x = torch.arange(1025 * 16.).reshape(1025, 16)
    ids = torch.arange(1025).unsqueeze(0)
    batch = dict(inputs=x, eval_inputs=-x, teacher_logits=2 * x, eval_teacher_logits=-2 * x,
                 token_ids=ids, eval_token_ids=ids + 1025)
    save_file(batch, tmp_path / "first")
    if masked:
        batch[split + "prompt_mask"] = torch.arange(len(x)) < 2
    else:
        for suffix in ("inputs", "teacher_logits"):
            batch[split + suffix] = batch[split + suffix][:1023]
        batch[split + "token_ids"] = batch[split + "token_ids"][:, :1023]
    save_file(batch, tmp_path / "last")
    data = {"lm_head": dict(path=str(tmp_path / "first")), "q_proj": dict(path=str(tmp_path / "last"))}
    monkeypatch.setattr(stage, "_fit_leaf", lambda *_: pytest.fail("fit started before row checks"))
    with pytest.raises(ValueError, match="(prompt mask|row count).*q_proj"):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data), out)
    with pytest.raises(ValueError, match="too few " + ("eval" if split else "fit")):
        stage.optimize_svhqad_v2(_student(), **batch)
    assert not out.exists()


@pytest.mark.parametrize("mode", ["slow", "freeze"])
def test_norm_policy_and_calibrated_step(mode):
    config = stage.SvhQadV2Config(**SMALL, steps=1, warmup_steps=0, norm_mode=mode, fp16_ste=False)
    assert config.lr == config.weight_decay == 1e-3 and config.lr_norms == 2e-4
    assert config.a8_aware and config.a8_mode == "fp8_e4m3" and config.grad_clip == 1.
    model = nn.Sequential(nn.RMSNorm(2), _student("lm_head"))
    x = torch.tensor([[1., -1.]])
    report = stage.optimize_svhqad_v2(model, x, x * 2, eval_inputs=-x, eval_teacher_logits=-x * 2,
                                      config=config, production=False)
    assert model[1].act_mode == "a16" and report["best_fit_loss"] < report["initial_loss"]
    assert report["loss_mode"] == "kl" and report["best_eval_loss"] < report["initial_eval_loss"]
    norm = model[0].weight
    assert norm.requires_grad == (mode == "slow")
    expected = 1.0002 if mode == "slow" else 1.
    torch.testing.assert_close(norm, torch.full_like(norm, expected), atol=1e-7, rtol=0)


@pytest.mark.parametrize("kwargs", [dict(lr=float("nan")), dict(a8_aware=1), dict(a8_mode="fp8"),
                                    dict(norm_mode="fast"), dict(steps=-1), dict(divergence_patience=0),
                                    dict(min_fit_rows=0), dict(min_eval_rows=True), dict(min_eval_rel_improvement=1),
                                    dict(loss_mode="mse"), dict(preserve_existing_modes=1)])
def test_config_fails_closed(kwargs):
    with pytest.raises(ValueError):
        stage.SvhQadV2Config(**kwargs)


@pytest.mark.parametrize("split", ["", "eval_"])
def test_prompt_mask_stops_an_update_that_improves_completion_kl(split):
    model = _student()
    x = torch.tensor([[1., -1.], [1., -1.]])
    cfg = stage.SvhQadV2Config(**SMALL, steps=1, lr=.1, max_prompt_kl_drift=.001, warmup_steps=0)
    guard = {split + "prompt_logits": -x if split else x, split + "prompt_mask": torch.tensor([True, False])}
    r = stage.optimize_svhqad_v2(model, x, x * 3, config=cfg, eval_inputs=-x, eval_teacher_logits=-3 * x,
                                 production=False, **guard)
    assert r["guardrail_status"] == "prompt_kl_drift" and r["rolled_back"] and r["best_step"] == 0
    assert r["loss_mode"] == "kl" and r["kept_source"]
    assert r["last_" + split + "prompt_kl"] > .001 and torch.equal(model(x), x)
    with pytest.raises(ValueError, match="require KL"):
        stage.optimize_svhqad_v2(model, x, x, eval_inputs=-x, eval_teacher_logits=-x,
                                 config=stage.SvhQadV2Config(**SMALL, loss_mode="rel_mse"), production=False, **guard)


@pytest.mark.parametrize("failure", ["nonfinite_loss", "nonfinite_gradient", "loss_explosion"])
def test_rollback_restores_best_verified_weights(failure):
    model = _student()
    x = torch.tensor([[1., -1.]])
    cfg = stage.SvhQadV2Config(**SMALL, steps=5, warmup_steps=0, lr=.05, divergence_patience=2)
    if failure == "nonfinite_gradient":
        model.log_v.register_hook(lambda g: g * torch.inf)
    else:
        def inject(layer, inputs, y):
            if (layer.log_v > .075).any():
                return y * (float("nan") if failure == "nonfinite_loss" else -10.)
            return y

        model.register_forward_hook(inject)
    r = stage.optimize_svhqad_v2(model, x, 3 * x, eval_inputs=-x, eval_teacher_logits=-3 * x, config=cfg, production=False)
    assert r["guardrail_status"] == failure and r["rolled_back"]
    if failure == "nonfinite_gradient":
        assert r["best_step"] == 0 and torch.equal(model(x), x)
    else:
        assert r["best_step"] == 1
        assert r["steps"] == (2 if failure == "nonfinite_loss" else 3)
        torch.testing.assert_close(model.log_v, torch.full_like(model.log_v, .05))


def test_hidden_output_keeps_the_constant_shift_that_kl_discards():
    x = torch.tensor([[1., -1.]])
    assert stage._kl(x, x + 2) == 0
    report = stage.optimize_svhqad_v2(_student(), x, x + 2, eval_inputs=-x, eval_teacher_logits=-x + 2,
                                      config=stage.SvhQadV2Config(**SMALL, steps=1), production=False)
    assert report["loss_mode"] == "rel_mse" and report["initial_loss"] == pytest.approx(.8)
    assert report["initial_eval_loss"] == pytest.approx(.8)
    model = nn.Sequential(_student("first"), _student("second"))
    multi = stage.optimize_svhqad_v2(model, x, x + 2, eval_inputs=-x, eval_teacher_logits=-x + 2,
                                     config=stage.SvhQadV2Config(**SMALL, steps=1), production=False)
    assert multi["loss_mode"] == "kl" and multi["initial_loss"] == 0


def test_selects_earlier_heldout_minimum_even_as_training_loss_decreases():
    x = torch.eye(2)
    model = _student()
    observations = []
    model.register_forward_hook(lambda m, args, y: observations.append((torch.is_grad_enabled(), y.detach())))
    cfg = stage.SvhQadV2Config(**SMALL, steps=4, warmup_steps=1, lr=.05, a8_aware=False, fp16_ste=False)
    fit = stage.optimize_svhqad_v2(model, x, x * 3, eval_inputs=-x, eval_teacher_logits=-1.1 * x,
                                   config=cfg, production=False)
    assert [grad for grad, _ in observations] == [True, False] * 5
    assert fit["guardrail_status"] == "ok" and fit["best_step"] == 1 and fit["rolled_back"]
    assert observations[-2][1][0, 0] > observations[2][1][0, 0]
    assert fit["best_eval_loss"] < fit["initial_eval_loss"] and fit["rows_per_param"] == .5
    torch.testing.assert_close(model(-x), observations[3][1], atol=0, rtol=0)


def test_cosine_after_warmup_and_small_improvement_rejected():
    cfg = stage.SvhQadV2Config(**SMALL, steps=6, warmup_steps=2, min_eval_rel_improvement=.9, a8_aware=False)
    factors = [stage._lr_factor(i, cfg) for i in range(1, 7)]
    assert factors == pytest.approx([.5, 1., .860875721, .525, .189124279, .05])
    x = torch.eye(2)
    model = _student()
    fit = stage.optimize_svhqad_v2(model, x, 2 * x, eval_inputs=-x, eval_teacher_logits=-2 * x, config=cfg, production=False)
    assert fit["best_fit_loss"] < fit["initial_loss"]
    assert fit["guardrail_status"] == "no_heldout_improvement" and fit["kept_source"]
    assert fit["best_eval_loss"] == fit["initial_eval_loss"] and torch.equal(model(x), x)


def test_both_splits_require_distinct_finite_inputs_valid_shapes_and_enough_scored_rows():
    x = torch.eye(2)
    batch = dict(inputs=x, teacher_logits=x, eval_inputs=-x, eval_teacher_logits=-x)
    small = dict(config=stage.SvhQadV2Config(**SMALL), production=False)
    for key in batch:
        for bad in (None, x * torch.nan, torch.ones(2, 3), torch.ones(3, 2)):
            with pytest.raises(ValueError):
                stage.optimize_svhqad_v2(_student(), **small, **(batch | {key: bad}))
    with pytest.raises(ValueError, match="distinct"):
        stage.optimize_svhqad_v2(_student(), **small, **(batch | dict(eval_inputs=x.clone())))
    for split in ("fit", "eval"):
        config = stage.SvhQadV2Config(**(SMALL | {f"min_{split}_rows": 2}))
        key = "prompt_mask" if split == "fit" else "eval_prompt_mask"
        with pytest.raises(ValueError, match=f"too few {split}"):
            stage.optimize_svhqad_v2(_student(), config=config, production=False, **batch,
                                     **{key: torch.tensor([True, False])})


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


@pytest.mark.parametrize("form,stem", [("compact", "quantization_config"), ("leaves", "quantization_manifest"),
                                      ("tensor_storage", "quantization_config")])
@pytest.mark.parametrize("suffix", ["", ".gz", ".zst"])
def test_overlay_keeps_sidecar_layout_and_shares_only_shards(tmp_path, form, stem, suffix):
    src, dst = tmp_path / "src", tmp_path / "dst"
    name = _checkpoint(src, form=form, stem=stem, suffix=suffix)
    r = stage.emit_a8_overlay_checkpoint(src, dst)
    assert r["resident_delta_bytes"] == r["symlink_count"] == 0 and r["tensor_count"] == 9
    assert r["activation_format_counts"] == {"fp8_e4m3": 1, "a16": 1}
    side = pqx_spec.read_pqx_metadata(dst / name)
    assert side["must_understand"] == ["custom_rotation", "per_leaf_activation_precision_v2", "urtq1"]
    assert json.loads((dst / "config.json").read_bytes())["quantization_config"]["must_understand"] == side["must_understand"]
    storage = (pqx_spec.expand_leaf_storage(side["leaf_defaults"], side["leaf_overrides"], ["q_proj", "lm_head", "input_norm"])
               if form == "compact" else side[form])
    assert storage["lm_head"] == urtq_spec.leaf_descriptor(2)
    assert storage["q_proj"] == dict(urtq_spec.leaf_descriptor(2), activation_format="fp8_e4m3")
    assert storage["input_norm"] == dict(quant_format="fp16")
    for file in src.iterdir():
        assert (dst / file.name).samefile(file) == (file.suffix == ".safetensors")
    _check_hashes(src)
    _check_hashes(dst)


def test_reject_invalid_overrides_before_mutation():
    expert = "model.layers.0.mlp.experts.3.down_proj"
    storage = {name: urtq_spec.leaf_descriptor(2) for name in ("dense", "lm_head", expert)}
    modes = dict.fromkeys(storage, "a16")
    for name, mode in (("lm_head", "int8"), (expert, "fp8_e4m3"), ("dense", "bf16"), ("ghost", "a16")):
        with pytest.raises(ValueError):
            stage.declare_a8_activation_modes(storage, [], modes | {"dense": "int8", name: mode})
        assert all(d == urtq_spec.leaf_descriptor(2) for d in storage.values())
    assert stage.declare_a8_activation_modes(storage, ["per_leaf_activation_precision_v2"], modes) == []


def test_all_grouped_projections_stay_a16_on_disk_and_in_training(tmp_path):
    groups = [f"model.layers.0.attn.wo_a.g{i}" for i in range(8)]
    dense = ["wo_a", "wo_a.g01", "wo_a.gate_proj", groups[0] + "1"]
    src, dst = tmp_path / "src", tmp_path / "dst"
    name = _checkpoint(src, extra=groups + dense)
    r = stage.emit_a8_overlay_checkpoint(src, dst)
    assert r["activation_format_counts"] == {"a16": 9, "fp8_e4m3": 5}
    storage = json.loads((dst / name).read_bytes())["tensor_storage"]
    for leaf in groups:
        assert _student(leaf).act_mode == "a16" and storage[leaf] == urtq_spec.leaf_descriptor(2)
        for mode in ("fp8_e4m3", "int8", "nvfp4", "iu4"):
            with pytest.raises(ValueError, match="requires A16"):
                stage.declare_a8_activation_modes({leaf: storage[leaf]}, [], {leaf: mode})
    for leaf in dense:
        assert not a8.is_a16_only_leaf(leaf)
        assert _student(leaf).act_mode == storage[leaf]["activation_format"] == "fp8_e4m3"
    x = torch.eye(2)
    held = dict(eval_inputs=-x, eval_teacher_logits=-x, production=False, config=stage.SvhQadV2Config(**SMALL))
    with pytest.raises(ValueError, match="requires A16"):
        stage.optimize_svhqad_v2(_student(groups[0]), x, x, modes={groups[0]: "int8"}, **held)
    model = nn.Sequential(nn.Sequential())
    model[0].add_module("g1", _student())
    with pytest.raises(ValueError, match="misnamed"):
        stage.optimize_svhqad_v2(model, x, x, **held)
    with pytest.raises(ValueError, match="requires A16"):
        stage.emit_a8_overlay_checkpoint(src, tmp_path / "bad", {groups[7]: "nvfp4"}, preserve_existing_modes=True)


def test_preserve_wire_formats_and_only_train_supported_modes(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    name = _checkpoint(src, extra=("k_proj", "v_proj", "o_proj"))
    side = json.loads((src / name).read_bytes())
    for leaf, fmt in (("k_proj", "nvfp4"), ("v_proj", "bf16"), ("o_proj", "fp16")):
        side["tensor_storage"][leaf]["activation_format"] = fmt
    (src / name).write_text(json.dumps(side))
    _sign_fixture(src)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), config=dict(preserve_existing_modes=True))
    receipt = stage.run_svhqad_v2_stage(spec, out)
    assert receipt["activation_format_counts"] == {"int8": 1, "nvfp4": 1, "a16": 3}
    dst = tmp_path / "override"
    stage.emit_a8_overlay_checkpoint(src, dst, {"q_proj": "iu4"}, preserve_existing_modes=True)
    storage = json.loads((dst / name).read_bytes())["tensor_storage"]
    assert storage["q_proj"]["activation_format"] == "iu4" and "activation_bits" not in storage["q_proj"]
    assert storage["k_proj"]["activation_format"] == "nvfp4"
    assert "activation_format" not in storage["v_proj"] and "activation_format" not in storage["o_proj"]
    with pytest.raises(ValueError, match="training activation"):
        stage.run_svhqad_v2_stage(spec | dict(calibration={"k_proj": dict(path="unused")}), tmp_path / "bad")
    for fmt in ("nvfp4", "iu4"):
        with pytest.raises(ValueError, match="unknown"):
            a8.A8UrtqLinear(torch.eye(2), None, torch.ones(2), fmt)


def _nested_assets(src):
    (src / "engram").mkdir()
    (src / "encoding").mkdir()
    (src / "encoding/encoding.py").write_text("version = 1")
    (src / "encoding/encoding.py").chmod(0o600)
    (src / "model.safetensors.index.json").write_text("{}")
    for i in (1, 14):
        save_file({"block": torch.tensor([i])}, src / f"engram/L{i}.safetensors")
    _sign_fixture(src)


def test_nested_checkpoint_links_shards_and_copies_metadata_with_readable_modes(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _checkpoint(src, form="compact", suffix=".zst")
    _nested_assets(src)
    receipt = stage.write_svhqad_checkpoint_atomic(src, dst, {"q_proj": (None, torch.full((16,), 1.125))})
    assert receipt["resident_delta_bytes"] == receipt["symlink_count"] == 0 and receipt["tensor_count"] == 9
    assert dst.stat().st_mode & 0o777 == 0o755
    for path in src.rglob("*"):
        published = dst / path.relative_to(src)
        assert not published.is_symlink()
        if path.is_dir():
            assert published.stat().st_mode & 0o777 == 0o755
        elif path.parent == src / "engram":
            assert path.samefile(published)
        else:
            assert not path.samefile(published) and published.stat().st_mode & 0o777 == 0o644
    _check_hashes(src)
    _check_hashes(dst)
    assert "  engram/L14.safetensors\n" in (dst / "SHA256SUMS").read_text()
    nested = dst / "engram/L1.safetensors"
    nested.unlink()
    with pytest.raises(ValueError, match="nested"):
        stage.verify_zero_resident_delta(src, dst)
    nested.write_bytes(b"x")
    with pytest.raises(ValueError, match="nested"):
        stage.verify_zero_resident_delta(src, dst)
    (dst / "encoding/link").symlink_to(src)
    with pytest.raises(ValueError, match="symlink"):
        stage.verify_zero_resident_delta(src, dst)


@pytest.mark.parametrize("fault", ["destination", "symlink", "special", "filesystem", "BF16"])
def test_publication_refuses_invalid_tree_or_late_leaf_before_first_fit(tmp_path, monkeypatch, fault):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src, bf16=("q_proj",) if fault == "BF16" else ())
    (src / "engram").mkdir()
    path = src / "engram/L1.safetensors"
    if fault == "destination":
        (out / "checkpoint").mkdir(parents=True)
    elif fault == "symlink":
        path.symlink_to(src / "model.safetensors")
    elif fault == "special":
        os.mkfifo(path)
    elif fault == "filesystem":
        original = Path.stat

        def different_device(p, **kwargs):
            info = original(p, **kwargs)
            return os.stat_result((*info[:2], info.st_dev + 1, *info[3:])) if p == tmp_path else info

        monkeypatch.setattr(Path, "stat", different_device)
    else:
        tensors = load_file(src / "model.safetensors")
        with pytest.raises(ValueError, match="F16"):
            stage.write_svhqad_checkpoint_atomic(src, out, {"q_proj": (torch.ones(16), torch.ones(16))})
        dst = tmp_path / "sv_only"
        stage.write_svhqad_checkpoint_atomic(src, dst, {"q_proj": (None, torch.full((16,), 1.125))})
        result = load_file(dst / "model.safetensors")
        assert torch.equal(result["q_proj.su"], tensors["q_proj.su"])
        assert torch.equal(result["q_proj.sv"], tensors["q_proj.sv"] * 1.125)
    monkeypatch.setattr(stage, "_fit_leaf", lambda *args: pytest.fail("fit started before preflight"))
    data = {name: dict(path="unused") for name in ("lm_head", "q_proj")}
    with pytest.raises(ValueError, match=fault):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data), out)
    if fault == "filesystem":
        # The writer must link a nested shard even when it rewrites every model shard.
        save_file({"block": torch.ones(1)}, path)
        with pytest.raises(ValueError, match="same filesystem"):
            stage.write_svhqad_checkpoint_atomic(src, out, {"q_proj": (None, torch.ones(16))})


def test_preflight_overlay_keeps_the_original_modes_and_tokens(tmp_path):
    src = tmp_path / "src"
    sidecar = src / _checkpoint(src)
    source = stage._Checkpoint(src)
    side, config = source.overlay({"q_proj": "fp8_e4m3", "lm_head": "a16"})
    assert side["tensor_storage"]["q_proj"]["activation_format"] == "fp8_e4m3"
    assert urtq_spec.URTQ1_ACTIVATION_TOKEN in config["quantization_config"]["must_understand"]
    assert source.mode("q_proj") == "int8"
    assert source.side == json.loads(sidecar.read_text())
    assert source.config == json.loads((src / "config.json").read_text())


def _calibration(path):
    x = torch.eye(16)
    batch = dict(inputs=x, teacher_logits=2 * x, eval_inputs=-x, eval_teacher_logits=-2 * x)
    save_file(batch, path)
    return batch


def _causal_batch(*, masked=False):
    gen = torch.Generator().manual_seed(6531)
    ids = torch.randint(1, 32, (8, 256 + masked), generator=gen)
    ids[:, 0] = 0
    ids[4:, ::2] = ids[:4, ::2]
    table = nn.functional.rms_norm(torch.randn(32, 16, generator=gen), (16,))
    x, held = table[ids].chunk(2)
    batch = dict(inputs=x, teacher_logits=2 * x, eval_inputs=held, eval_teacher_logits=2 * held,
                 token_ids=ids[:4].clone(), eval_token_ids=ids[4:].clone())
    if masked:
        batch.update(prompt_mask=ids[:4] == 0, eval_prompt_mask=ids[4:] == 0)
    return batch


def test_production_accepts_shared_bos_and_layer_zero_token_embeddings(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    leaf = "layers.0.attn.wq_a"
    _checkpoint(src, extra=(leaf,))
    batch = _causal_batch()
    shared = (batch["inputs"] == batch["eval_inputs"]).all(-1)
    assert shared[:, 0].all() and shared.sum() > shared.numel() // 4
    model = stage._Checkpoint(src).layer(leaf, mode="fp8_e4m3")
    direct = stage.optimize_svhqad_v2(model, **batch, config=stage.SvhQadV2Config(steps=1))
    path = tmp_path / "fit"
    save_file(batch, path)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), calibration={leaf: dict(path=str(path))}, config=dict(steps=1))
    fit = stage.run_svhqad_v2_stage(spec, out)["fits"][leaf]
    assert fit == direct | dict(calibration_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert fit["production"] and fit["fit_rows"] == fit["eval_rows"] == 1024
    _check_hashes(out / "checkpoint")


@pytest.mark.parametrize("fault,match", [
    ("span", "overlap encoder"), ("permuted sequences", "overlap encoder"), ("missing", "token_ids"),
    ("unpaired", "token_ids"), ("negative", "invalid token_ids"), ("dtype", "invalid token_ids"),
    ("rank", "invalid token_ids"), ("shape", "activation shape"), ("duplicate", "duplicate token"),
    ("constant", "collapsed"), ("two rows", "collapsed"), ("alias", "distinct held-out"),
    ("permuted", "distinct held-out"), ("scored alias", "distinct held-out"),
    ("inputs", "non-finite"), ("eval_inputs", "non-finite"), ("teacher_logits", "non-finite"),
    ("eval_teacher_logits", "non-finite"), ("prompt_logits", "non-finite"), ("eval_prompt_logits", "non-finite"),
    ("float only", "overlapping rows"),
])
def test_bad_last_split_stops_every_fit(tmp_path, monkeypatch, fault, match):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    first, last = tmp_path / "first", tmp_path / "last"
    batch = _causal_batch(masked=fault == "scored alias" or "prompt" in fault)
    save_file(batch, first)
    x, ids = batch["inputs"], batch["token_ids"]
    if fault == "span":
        batch["eval_token_ids"][2, 80:144] = ids[0, 1:65]
    elif fault == "permuted sequences":
        batch["eval_token_ids"] = ids.flip(0)
    elif fault in ("missing", "unpaired"):
        del batch["token_ids"]
        if fault == "missing":
            del batch["eval_token_ids"]
    elif fault == "negative":
        ids[1, 2] = -1
    elif fault in ("dtype", "rank", "shape"):
        batch["token_ids"] = {"dtype": ids.float(), "rank": ids.flatten(), "shape": ids.reshape(2, 512)}[fault]
    elif fault == "duplicate":
        batch["token_ids"] = ids[0, :64].repeat(16, 1)
        for key in ("inputs", "teacher_logits"):
            batch[key] = batch[key].reshape(16, 64, 16)
    elif fault in ("constant", "two rows"):
        n = 1 if fault == "constant" else 2
        batch["inputs"] = x[0, :n].repeat(4, 256 // n, 1)
    elif fault in ("alias", "permuted"):
        batch["eval_inputs"] = x.clone() if fault == "alias" else x.flip(1)
    elif fault == "float only":
        batch = _calibration(first)
        batch["eval_inputs"][3] = batch["inputs"][1]
    elif fault == "scored alias":
        batch["eval_inputs"][:, 1:] = x[:, 1:].flip(1)
        batch["eval_inputs"][:, 0] += 1
    elif "prompt" in fault:
        batch[fault] = torch.full_like(x, torch.nan)
    else:
        batch[fault][0, 0, 0] = torch.nan
    save_file(batch, last)
    data = {"lm_head": dict(path=str(first)), "q_proj": dict(path=str(last))}
    production = fault != "float only"
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data, config={} if production else SMALL)
    optimize = Mock(side_effect=AssertionError("fit started"))
    monkeypatch.setattr(stage, "optimize_svhqad_v2", optimize)
    with pytest.raises(ValueError, match=match):
        stage.run_svhqad_v2_stage(spec, out, production=production)
    optimize.assert_not_called()
    assert not out.exists()


def test_integer_inputs_use_sequences_and_scored_tokens():
    model = nn.Sequential(nn.Embedding.from_pretrained(torch.eye(8, 2)), _student())
    target = torch.ones(4, 2)
    cfg = stage.SvhQadV2Config(min_fit_rows=2, min_eval_rows=2, steps=1)

    def fit(ids, held, **kw):
        return stage.optimize_svhqad_v2(model, ids, target, eval_inputs=held, eval_teacher_logits=target[:len(held)],
                                       config=cfg, production=False, **kw)

    x, held = torch.arange(4), torch.tensor([0, 2, 1, 3], dtype=torch.int32)
    assert fit(x, held)["fit_rows"] == 4
    with pytest.raises(ValueError, match="overlap encoder"):
        fit(x, x[1:3])
    with pytest.raises(ValueError, match="invalid token_ids"):
        fit(-x, held)
    with pytest.raises(ValueError, match="already supply"):
        fit(x, held, token_ids=x[None], eval_token_ids=held[None])
    with pytest.raises(ValueError, match="collapsed scored tokens"):
        fit(torch.tensor([1, 2, 3, 3]), held, prompt_mask=torch.arange(4) < 2)


def test_direct_optimizer_binds_tokens_to_scored_rows_before_forward():
    batch = _causal_batch(masked=True)
    for key, value in batch.items():
        if not key.endswith("token_ids"):
            batch[key] = value.unflatten(0, (2, 2))
    model = a8.A8UrtqLinear(torch.eye(16), torch.ones(16).half(), torch.ones(16).half(), leaf_name="q_proj")
    report = stage.optimize_svhqad_v2(model, **batch, config=stage.SvhQadV2Config(steps=1))
    assert report["fit_rows"] == report["eval_rows"] == 1024
    model.register_forward_pre_hook(lambda *_: pytest.fail("invalid split reached the model"))
    for fault, match in [
        (dict(token_ids=None, eval_token_ids=None), "production requires token_ids"),
        (dict(token_ids=batch["token_ids"][:, :-1]), "activation shape"),
        (dict(eval_token_ids=batch["token_ids"]), "overlap encoder"),
        (dict(eval_inputs=batch["inputs"].flip(0)), "distinct held-out"),
        (dict(eval_inputs=torch.zeros_like(batch["eval_inputs"])), "collapsed scored"),
    ]:
        with pytest.raises(ValueError, match=match):
            stage.optimize_svhqad_v2(model, **(batch | fault))


@pytest.mark.parametrize("fault,match", [
    ("wire", "rotation"), ("missing", "calibration file"), ("directory", "regular calibration file"),
    ("digest", "digest"), ("eval_inputs", "held-out"), ("extra", "held-out"), ("header", "header"),
    ("norm_key", "missing norm"), ("eps", "RMSNorm"), ("shape", "norm weight"), ("dtype", "input_norm plain dtype"),
    ("no profile", "summary"), ("extended", "summary"), ("pqx-1.1", "summary"),
    ("readonly", "writable"), ("unreadable", "readable"), ("bind", "hardlink"),
])
def test_preflight_checks_every_leaf_and_mount_before_fitting(tmp_path, monkeypatch, fault, match):
    src, parent = tmp_path / "src", tmp_path / "parent"
    parent.mkdir()
    out = parent / "missing" / "out"
    sidecar = src / _checkpoint(src)
    _nested_assets(src)
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    batch = _calibration(first)
    entry = dict(path=str(second), norm_key="input_norm.weight", eps=1e-6)
    data = {"lm_head": dict(path=str(first), sha256=hashlib.sha256(first.read_bytes()).hexdigest()), "q_proj": entry}
    if fault == "eval_inputs":
        del batch["eval_inputs"]
    elif fault == "extra":
        batch["unexpected"] = batch["inputs"].clone()
    if fault == "directory":
        second.mkdir()
    elif fault == "header":
        second.write_bytes(b"invalid")
    elif fault != "missing":
        save_file(batch, second)
        if fault == "digest":
            entry["sha256"] = "0" * 64
    if fault == "wire":
        side = json.loads(sidecar.read_text())
        side["tensor_storage"]["q_proj"]["rotation"]["kind"] = "invalid"
        sidecar.write_text(json.dumps(side))
    elif fault in ("no profile", "extended", "pqx-1.1"):
        for path in (sidecar, src / "config.json"):
            doc = json.loads(path.read_text())
            summary = doc.get("quantization_config", doc)
            if fault == "no profile":
                del summary["compat_profile"]
            else:
                summary["compat_profile"] = fault
            path.write_text(json.dumps(doc))
    elif fault == "norm_key":
        entry["norm_key"] = "missing_norm.weight"
    elif fault == "eps":
        entry["eps"] = 0
    elif fault in ("shape", "dtype"):
        shard = src / "model.safetensors"
        tensors = {k: v.clone() for k, v in load_file(shard).items()}
        tensors["input_norm.weight"] = torch.ones(15).half() if fault == "shape" else torch.ones(16).int()
        save_file(tensors, shard)
        if fault == "dtype":
            with pytest.raises(ValueError, match="invalid norm weight"):
                stage._Checkpoint(src).check_norm("q_proj", entry["norm_key"], entry["eps"])
    elif fault in ("readonly", "unreadable"):
        parent.chmod(0o555 if fault == "readonly" else 0o333)
    elif fault == "bind":
        link, probed = os.link, set()
        nested = {src / "engram/L1.safetensors", src / "engram/L14.safetensors"}

        def cross_mount(path, target):
            assert path.stat().st_dev == parent.stat().st_dev
            assert target.parent.parent == parent and target.parent.name.startswith(".checkpoint.preflight.")
            probed.add(path)
            if nested <= probed:
                raise OSError(errno.EXDEV, "cross-device link")
            link(path, target)

        monkeypatch.setattr(os, "link", cross_mount)
    if fault in ("wire", "no profile", "extended", "pqx-1.1", "shape", "dtype"):
        _sign_fixture(src)
    fit = Mock(side_effect=AssertionError("fit started before preflight"))
    monkeypatch.setattr(stage, "_fit_leaf", fit)
    try:
        with pytest.raises(ValueError, match=match):
            stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data, config=SMALL),
                                       out, production=False)
        if fault == "bind":
            assert probed == nested | {src / "model.safetensors"}
            probed.clear()
        if fault in ("wire", "readonly", "unreadable", "bind"):
            with pytest.raises(ValueError, match=match):
                stage.write_svhqad_checkpoint_atomic(src, out / "checkpoint")
    finally:
        parent.chmod(0o755)
    fit.assert_not_called()
    assert not out.exists() and not list(parent.iterdir())
    if fault == "bind":
        assert probed == nested | {src / "model.safetensors"}


@pytest.mark.parametrize("split", ["", "eval_"])
@pytest.mark.parametrize("fault", [
    "input width", "teacher width", "rows", "rank", "integer input", "integer teacher", "too few",
    "no mask", "mask dtype", "mask shape", "prompt dtype", "prompt shape", "rel_mse", "no spare row",
])
def test_last_calibration_header_stops_all_fits(tmp_path, monkeypatch, split, fault):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    first, last = tmp_path / "first", tmp_path / "last"
    batch = _calibration(first)
    x = batch["inputs"]
    config = SMALL | {"min_eval_rows" if split else "min_fit_rows": 16 if fault == "no spare row" else 8}
    mask = torch.arange(16) == 0
    changes = {
        "input width": dict(inputs=x[:, :15].contiguous()), "teacher width": dict(teacher_logits=torch.ones(16, 17)),
        "rows": dict(teacher_logits=x[:15].clone()), "rank": dict(teacher_logits=torch.ones(16)),
        "integer input": dict(inputs=x.int()), "integer teacher": dict(teacher_logits=x.int()),
        "too few": dict(inputs=x[:7].clone(), teacher_logits=2 * x[:7]),
        "no mask": dict(prompt_logits=3 * x), "mask dtype": dict(prompt_mask=mask.int()),
        "mask shape": dict(prompt_mask=mask[:15]), "prompt dtype": dict(prompt_mask=mask, prompt_logits=x.int()),
        "prompt shape": dict(prompt_mask=mask, prompt_logits=torch.ones(16, 15)),
        "rel_mse": dict(prompt_mask=mask), "no spare row": dict(prompt_mask=mask),
    }
    if fault == "rel_mse":
        config["loss_mode"] = "rel_mse"
    batch.update({split + key: value for key, value in changes[fault].items()})
    save_file(batch, last)
    data = {"lm_head": dict(path=str(first)), "q_proj": dict(path=str(last))}
    monkeypatch.setattr(stage, "_fit_leaf", lambda *args: pytest.fail("fit started before preflight"))
    with pytest.raises(ValueError, match="(calibration shape|prompt mask).*q_proj"):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), config=config, calibration=data),
                                   out, production=False)
    assert not out.exists()


@pytest.mark.parametrize("symlink", [False, True])
def test_unsafe_receipt_stops_fitting_and_publication(tmp_path, monkeypatch, symlink):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    out.mkdir()
    receipt = out / "svhqad_v2_receipt.json"
    if symlink:
        receipt.symlink_to(tmp_path / "missing")
    else:
        receipt.mkdir()
    _calibration(tmp_path / "fit")
    data = {"q_proj": dict(path=str(tmp_path / "fit"))}
    monkeypatch.setattr(stage, "_fit_leaf", lambda *args: pytest.fail("fit started before preflight"))
    with pytest.raises(ValueError, match="receipt"):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data, config=SMALL),
                                   out, production=False)
    assert list(out.iterdir()) == [receipt]


@pytest.mark.parametrize("mutation", ["dtype", "shape", "keys", "symlink"])
def test_header_delta_rejects_equal_size_changes(tmp_path, mutation):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    save_file({"v": torch.ones(4)}, src / "model.safetensors")
    data = {"dtype": dict(v=torch.ones(4, dtype=torch.int32)), "shape": dict(v=torch.ones(2, 2)),
            "keys": dict(w=torch.ones(4)), "symlink": dict(v=torch.ones(4))}
    save_file(data[mutation], dst / "model.safetensors")
    if mutation == "symlink":
        (dst / "linked").symlink_to(src / "model.safetensors")
    with pytest.raises(ValueError, match=mutation):
        stage.verify_zero_resident_delta(src, dst)


def test_atomic_writeback_and_reload_reject_wrong_forward(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _checkpoint(src)
    base = load_file(src / "model.safetensors")
    ru, rv = torch.linspace(.97, 1.02, 16), torch.linspace(1.01, 1.03, 16)
    updated = {"q_proj": (ru, rv), "lm_head": (None, rv)}
    norm = {"input_norm.weight": torch.full((16,), .625)}
    probe = torch.eye(16)
    wrong = dict(inputs=probe, expected=torch.zeros_like(probe))
    with pytest.raises(ValueError, match="fresh reload mismatch"):
        stage.write_svhqad_checkpoint_atomic(src, dst, updated, norm_updates=norm, probes={"q_proj": wrong})
    assert list(tmp_path.iterdir()) == [src]
    r = stage.write_svhqad_checkpoint_atomic(src, dst, updated, norm_updates=norm)
    assert r["resident_delta_bytes"] == 0
    stored = load_file(dst / "model.safetensors")
    expected = dict(base)
    expected["q_proj.su"], expected["q_proj.sv"], _ = pqx_qad.materialize_scales(base["q_proj.su"], base["q_proj.sv"], ru, rv)
    expected["lm_head.sv"] = pqx_qad.materialize_output_scales(base["lm_head.sv"], rv)
    expected["input_norm.weight"] = norm["input_norm.weight"].half()
    assert all(torch.equal(stored[key], value) for key, value in expected.items())
    _check_hashes(src)
    _check_hashes(dst)
    with pytest.raises(ValueError, match="destination"):
        stage.emit_a8_overlay_checkpoint(src, dst)
    with pytest.raises(ValueError, match="destination"):
        stage.emit_a8_overlay_checkpoint(src, src / "child")


@pytest.mark.parametrize("name", ["config.json", "quantization_config.json", "model.safetensors", "SHA256SUMS"])
def test_writer_keeps_preflight_digests_through_publication(tmp_path, monkeypatch, name):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _checkpoint(src)
    path = src / name
    metadata = stage._Checkpoint.metadata

    def change_after_preflight(source, modes):
        result = metadata(source, modes)
        if name == "model.safetensors":
            header = pqx_qad.read_safetensors_header(path)
            raw = bytearray(path.read_bytes())
            raw[len(header.prefix) + header.tensors["q_proj.ext.trellis"]["data_offsets"][0]] ^= 1
            path.write_bytes(raw)
        elif name == "SHA256SUMS":
            path.write_text("".join(line for line in path.read_text().splitlines(True) if "model.safetensors" not in line))
        else:
            path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(stage._Checkpoint, "metadata", change_after_preflight)
    with pytest.raises(ValueError, match="SHA256SUMS"):
        stage.write_svhqad_checkpoint_atomic(src, dst, {"q_proj": (None, torch.ones(16))})
    assert list(tmp_path.iterdir()) == [src]


def test_overlay_refuses_symlink_and_failed_link(tmp_path, monkeypatch):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _checkpoint(src)
    with monkeypatch.context() as m:
        m.setattr(os, "link", os.symlink)
        with pytest.raises(ValueError, match="hardlink"):
            stage.emit_a8_overlay_checkpoint(src, dst)
    assert not dst.exists()
    (src / "link").symlink_to(src / "tokenizer.json")
    with pytest.raises(ValueError, match="symlink"):
        stage.emit_a8_overlay_checkpoint(src, dst)


def test_stage_fits_scales_and_norm_and_reloads_from_disk(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src, form="compact", suffix=".zst")
    calibration = tmp_path / "fit.safetensors"
    x = torch.eye(16)
    save_file(dict(inputs=x, teacher_logits=x * 4, eval_inputs=-x, eval_teacher_logits=-x * 4), calibration)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), modes={"q_proj": "int8"},
                config=dict(**SMALL, steps=8, warmup_steps=1, norm_mode="slow"),
                calibration={"q_proj": dict(path=str(calibration), norm_key="input_norm.weight", eps=1e-6)})
    receipt = stage.run_svhqad_v2_stage(spec, out, production=False)
    assert receipt == json.loads((out / "svhqad_v2_receipt.json").read_bytes())
    assert receipt["schema"] == "prismaquant.pqx_svhqad_v2_receipt.v1" and receipt["guardrail_status"] == "ok"
    fit = receipt["fits"]["q_proj"]
    assert fit["best_fit_loss"] < fit["initial_loss"] and fit["best_step"] > 0
    assert fit["best_eval_loss"] < fit["initial_eval_loss"] and fit["loss_mode"] == "rel_mse"
    assert not fit["kept_source"] and fit["norm_parameters"] == 16
    assert receipt["fresh_reload"]["q_proj"] == dict(max_abs_diff=0., mse=0., kl=0.)
    data = load_file(out / "checkpoint/model.safetensors")
    assert not torch.equal(data["input_norm.weight"], torch.ones(16).half())
    assert receipt["activation_format_counts"] == {"int8": 1, "a16": 1}
    assert receipt["resident_delta_bytes"] == 0
    _check_hashes(out / "checkpoint")
    _check_hashes(src)


@pytest.mark.parametrize("guard", [False, True])
def test_low_row_overfit_keeps_source_shard_and_norm_even_on_prompt_rollback(tmp_path, guard):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    shard = src / "model.safetensors"
    original = shard.read_bytes()
    base = load_file(shard)
    x = torch.eye(16)[:1]
    held = torch.cat((-x, -2 * x))
    c = urtq_spec.urtq_decode(base["q_proj.ext.trellis"], 2).float()

    def teacher(inputs):
        z = nn.functional.rms_norm(inputs, (16,), eps=1e-6)
        return ((z * base["q_proj.su"]) @ c) * base["q_proj.sv"]

    batch = dict(inputs=x, teacher_logits=teacher(x) * 2, eval_inputs=held, eval_teacher_logits=teacher(held) * .5)
    if guard:
        batch.update(eval_prompt_mask=torch.tensor([True, False]), eval_prompt_logits=teacher(held))
    calibration = tmp_path / "fit.safetensors"
    save_file(batch, calibration)
    config = dict(**SMALL, steps=4, warmup_steps=1, lr=.05, norm_mode="slow", max_prompt_kl_drift=0.)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), modes={"q_proj": "a16"}, config=config,
                calibration={"q_proj": dict(path=str(calibration), norm_key="input_norm.weight", eps=1e-6)})
    receipt = stage.run_svhqad_v2_stage(spec, out, production=False)
    fit = receipt["fits"]["q_proj"]
    assert fit["kept_source"] and fit["rolled_back"] and fit["best_step"] == 0
    assert fit["best_eval_loss"] == fit["initial_eval_loss"] and fit["fit_rows"] == 1
    if guard:
        assert fit["guardrail_status"] == "prompt_kl_drift" and receipt["guardrail_status"] == "rollback"
        assert fit["last_eval_prompt_kl"] > fit["initial_eval_prompt_kl"]
    else:
        assert fit["guardrail_status"] == receipt["guardrail_status"] == "no_heldout_improvement"
        assert fit["eval_rows"] == 2 and fit["rows_per_param"] == 1 / 48
        assert fit["best_fit_loss"] < fit["initial_loss"] and fit["initial_eval_loss"] == pytest.approx(1.)
    dst = out / "checkpoint/model.safetensors"
    assert not receipt["fresh_reload"] and shard.name not in receipt["changed_sha256"]
    assert dst.samefile(shard) and dst.read_bytes() == original
    _check_hashes(out / "checkpoint")


@pytest.mark.parametrize("missing", ["eval_inputs", "eval_teacher_logits", "duplicate"])
def test_calibration_file_needs_heldout_rows(tmp_path, missing):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    x = torch.eye(16)
    calibration = tmp_path / "fit.safetensors"
    batch = dict(inputs=x, teacher_logits=x * 2, eval_inputs=x.clone(), eval_teacher_logits=-x)
    batch.pop(missing, None)
    save_file(batch, calibration)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), config=SMALL, calibration={"q_proj": dict(path=str(calibration))})
    with pytest.raises(ValueError, match="held-out"):
        stage.run_svhqad_v2_stage(spec, out, production=False)
    assert not out.exists()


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


def test_clean_interpreter_runs_cli_and_overlay_without_optional_dependency(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    record = _cli_without_scipy(dict(schema=stage.SCHEMA, src_dir=str(src)), dst,
                                "--a8-aware", "--fp16-ste", "--a8-mode", "int8")
    assert record["production"] is True
    assert record["fits"] == {} and record["activation_format_counts"] == {"a16": 1, "int8": 1}


def test_cli_requires_explicit_opt_out_for_small_calibration(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    path, spec = tmp_path / "fit", tmp_path / "spec.json"
    _calibration(path)
    spec.write_text(json.dumps(dict(schema=stage.SCHEMA, src_dir=str(src), config=dict(**SMALL, steps=1),
                                    calibration={"q_proj": dict(path=str(path))})))
    args = ["--spec", str(spec), "--output-dir", str(out)]
    with pytest.raises(ValueError, match="production"):
        stage.main(args)
    assert not out.exists()
    assert stage.main([*args, "--allow-small-calibration"]) == 0
    receipt = json.loads((out / "svhqad_v2_receipt.json").read_bytes())
    assert receipt["production"] is receipt["fits"]["q_proj"]["production"] is False
    assert "allow_small_calibration" not in receipt["config"]


A16_LEAVES = [f"model.layers.0.attn.wo_a.g{i}" for i in range(8)] + ["lm_head", "model.layers.0.mlp.experts.0.w1"]


def test_production_stage_and_cli(tmp_path):
    src = tmp_path / "source"
    dense = ("q_proj", "k_proj", "v_proj")
    _checkpoint(src, form="compact", suffix=".zst", extra=(*dense[1:], *(n for n in A16_LEAVES if n != "lm_head")))
    _nested_assets(src)
    check_production_stage_and_cli(src, dense, "input_norm.weight")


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


def test_production_keeps_distinct_native_rows_that_round_to_the_same_float32():
    x = torch.arange(1, 2049, dtype=torch.float64).reshape(1024, 2)
    held = torch.nextafter(x, x + 1)
    assert torch.equal(x.float(), held.float())
    ids = torch.arange(1024).reshape(4, 256)
    report = stage.optimize_svhqad_v2(_student(), x, x, eval_inputs=held, eval_teacher_logits=held,
                                      token_ids=ids, eval_token_ids=ids + 1024, config=stage.SvhQadV2Config(steps=1))
    assert report["production"] is True and report["fit_rows"] == report["eval_rows"] == 1024


def test_stage_rejects_ambiguous_or_unknown_input(tmp_path):
    src = tmp_path / "src"
    _checkpoint(src)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src))
    for patch in [dict(schema="v0"), dict(config={"extra": 1}), dict(modes={"lm_head": "int8"}),
                  dict(device="auto"), dict(modes={"q_proj": "wrong"}), dict(calibration={"unknown": {}})]:
        with pytest.raises(ValueError):
            stage.run_svhqad_v2_stage(spec | patch, tmp_path / "out")
    (src / "quantization_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="ambiguous"):
        stage.run_svhqad_v2_stage(spec, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_fresh_reload_detects_a_same_size_change(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    _checkpoint(src)
    stage.write_svhqad_checkpoint_atomic(src, dst, {"q_proj": (None, torch.ones(16))}, default_mode="a16")
    path = dst / "model.safetensors"
    data = load_file(path)
    c = urtq_spec.urtq_decode(data["q_proj.ext.trellis"], 2)
    x = torch.eye(16)
    expected = (data["q_proj.su"].float()[:, None] * c.float()) * data["q_proj.sv"].float()
    assert stage.verify_fresh_reload_parity(dst, "q_proj", x, expected, atol=0, rtol=0)["max_abs_diff"] == 0
    changed = {k: v.clone() for k, v in data.items()}
    changed["q_proj.sv"].neg_()
    save_file(changed, path)
    assert stage.verify_zero_resident_delta(src, dst)["resident_delta_bytes"] == 0
    with pytest.raises(ValueError, match="fresh reload mismatch"):
        stage.verify_fresh_reload_parity(dst, "q_proj", x, expected)


def test_disabled_a8_and_duplicate_or_misnamed_leaves_fail_closed():
    x = torch.eye(2)
    held = dict(eval_inputs=-x, eval_teacher_logits=-2 * x, production=False)
    cfg = stage.SvhQadV2Config(**SMALL, a8_aware=False, steps=1)
    model = _student()
    stage.optimize_svhqad_v2(model, x, 2 * x, config=cfg, **held)
    assert model.act_mode == "a16"
    with pytest.raises(ValueError, match="disabled"):
        stage.optimize_svhqad_v2(model, x, 2 * x, config=cfg, modes={"linear": "int8"}, **held)
    with pytest.raises(ValueError, match="duplicate"):
        stage.optimize_svhqad_v2(nn.Sequential(_student(), _student()), x, x, config=cfg, **held)
    alias = nn.Sequential()
    alias.add_module("lm_head", _student())
    with pytest.raises(ValueError, match="misnamed"):
        stage.optimize_svhqad_v2(alias, x, x, config=cfg, **held)


def test_malformed_prompt_and_calibration_pin_refuse_publication(tmp_path):
    x = torch.eye(2)
    for mask in (None, torch.ones(2).bool(), torch.zeros(2).bool(), torch.tensor([1, 0])):
        with pytest.raises(ValueError, match="mask"):
            stage.optimize_svhqad_v2(_student(), x, x, eval_inputs=-x, eval_teacher_logits=-x,
                                     prompt_logits=x, prompt_mask=mask, config=stage.SvhQadV2Config(**SMALL), production=False)
    src = tmp_path / "src"
    _checkpoint(src)
    path = tmp_path / "calibration"
    save_file(_causal_batch(), path)
    pin = dict(path=str(path), sha256="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration={"q_proj": pin}), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.fixture
def compiled_release(tmp_path, monkeypatch):
    from prismaquant.pqx_compile import Plane, compile_pqx_release
    from tests import pqx_release_fixtures as release

    src = tmp_path / "source"
    dense = (release.Q, release.K, release.V)
    norm = "model.layers.0.input_layernorm.weight"
    monkeypatch.setattr(release, "GEN", torch.Generator().manual_seed(6531))
    leaves = {name: release.urtq(2) for name in (*dense, *A16_LEAVES)}
    asset, data = tmp_path / "encoding.py", tmp_path / "blocks"
    asset.write_text("version = 1\n")
    data.write_bytes(bytes(range(32)))
    files = {f"engram/L{i}.safetensors": {f"block{i}": Plane("U8", (16,), str(data), start, start + 16)}
             for i, start in ((1, 0), (14, 16))}
    compile_pqx_release(src, leaves, config=release.CONFIG, private=release.PRIVATE, sidecar_compression="zstd",
                        files=files, assets={"encoding/encoding.py": asset}, workers=2,
                        passthrough={norm: torch.ones(32, dtype=torch.bfloat16)})
    return src, dense, norm


def test_compiled_release_through_production_stage_and_cli(compiled_release):
    check_production_stage_and_cli(*compiled_release)


@pytest.mark.parametrize("fault", ["trellis", "config.json", "sidecar", "unlisted", "missing"])
def test_stage_refuses_changed_compiler_output_before_fit(tmp_path, monkeypatch, compiled_release, fault):
    src, (leaf, *_), _ = compiled_release
    shard, sums = src / "model.safetensors", src / "SHA256SUMS"
    tokens = torch.arange(2048).reshape(8, 256)
    x = torch.randn(2048, 32, generator=torch.Generator().manual_seed(6531))
    calibration = tmp_path / "calibration"
    save_file(dict(inputs=x[:1024], eval_inputs=x[1024:], teacher_logits=x[:1024, :16].contiguous(),
                   eval_teacher_logits=x[1024:, :16].contiguous(), token_ids=tokens[:4], eval_token_ids=tokens[4:]), calibration)

    def substitute(path, raw):
        replacement = tmp_path / "changed"
        replacement.write_bytes(raw)
        replacement.replace(path)

    if fault == "trellis":
        header = pqx_qad.read_safetensors_header(shard)
        raw = bytearray(shard.read_bytes())
        raw[len(header.prefix) + header.tensors[leaf + ".ext.trellis"]["data_offsets"][0]] ^= 1
        substitute(shard, raw)
    elif fault == "unlisted":
        substitute(sums, b"".join(line for line in sums.read_bytes().splitlines(True) if not line.endswith(b"  model.safetensors\n")))
    elif fault == "missing":
        sums.unlink()
    else:
        path = src / ("quantization_config.json.zst" if fault == "sidecar" else fault)
        if fault == "sidecar":
            side = pqx_spec.read_pqx_metadata(path)
            substitute(path, pqx_spec.compress_pqx_sidecar(json.dumps(side, indent=2).encode() + b" ", "zstd"))
        else:
            substitute(path, path.read_bytes() + b" ")
    optimize = Mock(side_effect=AssertionError("fit started"))
    monkeypatch.setattr(stage, "optimize_svhqad_v2", optimize)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), calibration={leaf: dict(path=str(calibration))})
    out = tmp_path / "out"
    match = {"missing": "requires source SHA256SUMS", "unlisted": "missing SHA256SUMS entry"}.get(fault, "SHA256SUMS mismatch")
    with pytest.raises(ValueError, match=match):
        stage.run_svhqad_v2_stage(spec, out)
    optimize.assert_not_called()
    if fault != "missing":
        with pytest.raises(ValueError, match=match):
            stage.write_svhqad_checkpoint_atomic(src, out, {leaf: (None, torch.ones(16))})
    assert not out.exists()


@pytest.mark.parametrize("copy", [False, True])
def test_nested_deepseek_checkpoint_feeds_stage_four(tmp_path, monkeypatch, copy):
    base, pact, out = tmp_path / "base", tmp_path / "pact", tmp_path / "out"
    groups = [f"layers.0.attn.wo_a.g{i}" for i in range(8)]
    expert = [f"layers.0.ffn.experts.0.w{i}" for i in (1, 2, 3)]
    sidecar = _checkpoint(base, form="compact", suffix=".zst", extra=groups + expert)
    _nested_assets(base)
    modes = dict.fromkeys([*groups, *expert, "lm_head"], A16) | {"q_proj": "int8"}
    for fmt in ("int8", "fp8_e4m3", "nvfp4", "iu4"):
        with pytest.raises(ValueError, match="A16 activations"):
            write_checkpoint(base, pact, modes | {groups[0]: fmt}, verify_runtime=False)
        assert not pact.exists()
    fsync, synced = os.fsync, []

    def record_sync(fd):
        fsync(fd)
        synced.append(os.fstat(fd).st_ino)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", record_sync)
        if copy:
            patch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross-device link")))
        write_checkpoint(base, pact, modes, verify_runtime=False)
    assert synced[-2:] == [pact.stat().st_ino, tmp_path.stat().st_ino]
    for path in base.rglob("*"):
        target = pact / path.relative_to(base)
        assert not target.is_symlink()
        if not path.samefile(target):
            assert synced.index(target.stat().st_ino) < synced.index(target.parent.stat().st_ino)
        if path.is_dir():
            assert target.is_dir() and target.stat().st_mode & 0o777 == 0o755
        elif path.name not in {sidecar, "config.json", "SHA256SUMS"}:
            assert target.samefile(path) == (not copy)
            assert target.read_bytes() == path.read_bytes()
            if copy:
                assert target.stat().st_mode & 0o777 == 0o644
    tensors = load_file(base / "model.safetensors")
    calibration = {}
    x = torch.eye(16)
    for leaf in (groups[0], expert[1], "q_proj", "lm_head"):
        c = urtq_spec.urtq_decode(tensors[leaf + ".ext.trellis"], 2).float()
        y = 1.25 * tensors[leaf + ".su"].float()[:, None] * c * tensors[leaf + ".sv"]
        path = tmp_path / f"{leaf}.safetensors"
        save_file(dict(inputs=x, teacher_logits=y, eval_inputs=-x, eval_teacher_logits=-y), path)
        calibration[leaf] = dict(path=str(path))
    spec = dict(schema=stage.SCHEMA, src_dir=str(pact), calibration=calibration,
                config=dict(**SMALL, preserve_existing_modes=True, steps=3, warmup_steps=1))
    receipt = stage.run_svhqad_v2_stage(spec, out, production=False)
    assert receipt["activation_format_counts"] == {"a16": 12, "int8": 1}
    assert receipt["resident_delta_bytes"] == receipt["symlink_count"] == 0
    assert receipt["fresh_reload"] == dict.fromkeys(calibration, dict(max_abs_diff=0., mse=0., kl=0.))
    for root in (base, pact, out / "checkpoint"):
        _check_hashes(root)
        assert not any(path.is_symlink() for path in root.rglob("*"))
        if root != base:
            side = pqx_spec.read_pqx_sidecar(root)
            storage = pqx_spec.expand_leaf_storage(side["leaf_defaults"], side["leaf_overrides"], [*modes, "input_norm"])
            assert {name: storage[name].get("activation_format", A16) for name in modes} == modes


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP])
def test_checkpoint_writers_publish_without_rename_flags(tmp_path, monkeypatch, code):
    base, pact, out = tmp_path / "base", tmp_path / "pact", tmp_path / "out"
    _checkpoint(base)
    _nested_assets(base)
    monkeypatch.setattr(pqx_checkpoint_stage, "rename_new_at", Mock(side_effect=OSError(code, os.strerror(code))))
    write_checkpoint(base, pact, {"q_proj": A16, "lm_head": A16})
    assert stage.write_svhqad_checkpoint_atomic(pact, out)["resident_delta_bytes"] == 0
    for root in (pact, out):
        _check_hashes(root)
        assert not any(p.is_symlink() for p in root.rglob("*"))
        assert (root / "engram/L14.safetensors").samefile(base / "engram/L14.safetensors")
    assert set(tmp_path.iterdir()) == {base, pact, out}


@pytest.mark.parametrize("code", [errno.EINVAL, errno.EACCES, errno.EEXIST, errno.EXDEV])
def test_failed_rename_preserves_destination_and_cleans_stage(tmp_path, monkeypatch, code):
    dst = tmp_path / "dst"
    error = OSError(code, os.strerror(code))
    monkeypatch.setattr(pqx_checkpoint_stage, "rename_new_at", Mock(side_effect=error))
    with pytest.raises(OSError) as caught:
        with pqx_checkpoint_stage.staged_checkpoint(dst) as stage_dir:
            (stage_dir / "new").touch()
            if code == errno.EINVAL:
                dst.mkdir()
                (dst / "winner").write_bytes(b"original")
    if code == errno.EINVAL:
        assert isinstance(caught.value, FileExistsError) and caught.value.__cause__ is error
        assert (dst / "winner").read_bytes() == b"original" and list(tmp_path.iterdir()) == [dst]
    else:
        assert caught.value is error and not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", ["binary", "comment", "duplicate", "separator"])
def test_bad_sums_stop_pact_before_staging_and_stage_four_before_fitting(tmp_path, monkeypatch, fault):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    sums = src / "SHA256SUMS"
    text = sums.read_text()
    line = text.splitlines()[0]
    bad = {"binary": line.replace("  ", " *"), "comment": "#  files", "duplicate": line, "separator": line.replace("  ", "\t")}
    sums.write_text(text + bad[fault] + "\n")
    _calibration(tmp_path / "fit")
    data = {"q_proj": dict(path=str(tmp_path / "fit"))}
    monkeypatch.setattr("prismaquant.pact_activation_modes.staged_checkpoint", lambda *args: pytest.fail("staging started"))
    monkeypatch.setattr(stage, "_fit_leaf", lambda *args: pytest.fail("fit started"))
    with pytest.raises(ValueError, match="SHA256SUMS"):
        write_checkpoint(src, out, {"q_proj": A16, "lm_head": A16})
    with pytest.raises(ValueError, match="SHA256SUMS"):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data, config=SMALL),
                                   out, production=False)
    assert set(tmp_path.iterdir()) == {src, tmp_path / "fit"}


@pytest.mark.parametrize("fault", ["file link", "dir link", "fifo", "existing", "dangling", "copy error"])
def test_checkpoint_failures_leave_no_partial_output(tmp_path, monkeypatch, fault):
    base, out = tmp_path / "base", tmp_path / "out"
    _checkpoint(base)
    _nested_assets(base)
    path = base / "encoding/bad"
    error = ValueError
    if fault == "fifo":
        os.mkfifo(path)
    elif fault.endswith("link"):
        path.symlink_to(base / ("engram" if fault == "dir link" else "config.json"))
    elif fault == "existing":
        out.mkdir()
        error = FileExistsError
    elif fault == "dangling":
        out.symlink_to(tmp_path / "missing")
        error = FileExistsError
    else:
        monkeypatch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross-device link")))
        monkeypatch.setattr("shutil.copyfile", Mock(side_effect=OSError(errno.ENOSPC, "no space")))
        error = OSError
    before = set(tmp_path.rglob("*"))
    with pytest.raises(error):
        write_checkpoint(base, out, {"q_proj": A16, "lm_head": A16})
    assert set(tmp_path.rglob("*")) == before
