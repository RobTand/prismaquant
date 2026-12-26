"""Extracted fixtures from tests/test_pact_campaign_hessian.py (auto-split to avoid test-to-test imports)."""

from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
import errno
import fcntl
import os
from safetensors import safe_open
import pytest
import torch
from safetensors.torch import save
from tessera.errors import GrammarError
from prismaquant import memory_management, pact_campaign, pact_campaign_hessian as stage
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from prismaquant.tensor_digests import token_ids_int32_sha256


class TinyPackedStack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        packed = torch.cat([torch.eye(2), 2 * torch.eye(2)])
        self.gate_up_proj = torch.nn.Parameter(packed.repeat(2, 1, 1))
        self.down_proj = torch.nn.Parameter(torch.eye(2).repeat(2, 1, 1))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        result = torch.zeros_like(hidden_states)
        for expert in (0, 1):
            mask = top_k_index[:, 0] == expert
            if mask.any():
                gate, up = torch.nn.functional.linear(hidden_states[mask], self.gate_up_proj[expert]).chunk(2, -1)
                result[mask] = torch.nn.functional.linear(2 * gate + up / 2, self.down_proj[expert]) * top_k_weights[mask]
        return result


class TinyFitTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.model = torch.nn.Module()
        body = self.model.language_model = torch.nn.Module()
        body.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for layer in body.layers:
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = TinyPackedStack()
        self.lm_head = torch.nn.Linear(2, 2, bias=False, device="meta")
        self.lm_head.weight = torch.nn.Parameter(torch.eye(2))
        body.dense = torch.nn.Linear(2, 2, bias=False, device="meta")
        body.dense.weight = torch.nn.Parameter(torch.eye(2))
        self._prismaquant_resident_source_initialization = dict(schema="prismaquant.pretrained_initialization.v1",
            scope="checkpoint_missing_state", status="completed", transformers_version=version("transformers"))

    def forward(self, input_ids, use_cache):
        assert not torch.is_grad_enabled() and not use_cache
        self.calls += 1
        ids = input_ids.flatten()
        routes = (ids % 2).unsqueeze(-1)
        body = self.model.language_model
        x = body.dense(torch.stack([ids, torch.ones_like(ids)], dim=-1).float())
        for layer in body.layers:
            x = layer.mlp.experts(x, routes, torch.ones_like(routes).float())
        return self.lm_head(x)


def fit_fixture(tmp_path, monkeypatch, case, width):
    teacher = TinyFitTeacher()
    source = tmp_path / "model"
    config = write(source, "config.json", codec.encoded(dict(model_type="qwen3_5_moe",
                                                             architectures=["Qwen3_5MoeForConditionalGeneration"])))
    weights = write(source, "model.safetensors", save(teacher.state_dict()))
    from tests.native_source_contract_fixtures import producer_cpu_guard
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    teacher.reservations = {"before fit Hessian pass": [], "before fit Hessian writes": []}
    check = guard._check
    def admit(label, **kwargs):
        if label in teacher.reservations:
            teacher.reservations[label].append(kwargs["reserve_bytes"])
        return check(label, **kwargs)
    monkeypatch.setattr(guard, "_check", admit)
    monkeypatch.setattr(memory_management, "CaptureMemoryGuard", lambda _: guard)
    monkeypatch.setattr(stage, "require_spark_host", lambda: None)
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    def mounted(paths):
        assert all(p.is_file() for p in paths)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", mounted)
    def load_teacher(path, *, source_authentication, **kwargs):
        with source_authentication.safe_open(safe_open, source / weights["path"], framework="pt") as reader:
            teacher.load_state_dict({key: reader.get_tensor(key) for key in reader.keys()})
        return teacher
    monkeypatch.setattr("prismaquant.streaming_model.load_resident_source_model", load_teacher)
    monkeypatch.setattr(stage, "capture_hessians", partial(stage.capture_hessians, device="cpu"))

    fit = torch.tensor([[0, 2, 1], [3, 0, 1]])
    fit *= 2 if case == "zero" else 1
    def put(name, data):
        return write(tmp_path, name, codec.encoded(data))
    ids = write(tmp_path, "fit.safetensors", save(dict(input_ids=fit)))
    calibration = dict(text_sha256="1"*64, fit_tokens=fit.numel(), fit_ids_sha256=token_ids_int32_sha256(fit))
    if case == "missing":
        del calibration["fit_ids_sha256"]
    if case == "mismatch":
        calibration["fit_ids_sha256"] = "0"*64
    blocks = [dict(module="model.dense", layer_index=0, members=["model.dense"])]
    keys = {"model.dense": "model.language_model.dense.weight", "lm_head": "lm_head.weight"}
    routes, units, stacks = {}, {}, {}
    for layer in range(2):
        stack = f"model.layers.{layer}.mlp.experts"
        members = []
        for expert in range(2):
            for role in ("gate_proj", "up_proj", "down_proj"):
                member = f"{stack}.{expert}.{role}"
                members.append(member)
                units[member] = dict(tensor=member.replace("model.", "model.language_model.") + ".weight",
                                     rows=2, cols=2, expert=expert)
        blocks.append(dict(module=stack, layer_index=layer, members=members))
        stacks[stack] = dict(layer=layer)
        prefix = f"fit.layers.{layer}."
        routes[prefix + "topk_ids"] = (fit % 2).unsqueeze(-1)
        routes[prefix + "topk_weights"] = torch.ones_like(fit).unsqueeze(-1).float()
    if case in ("routes", "weights"):
        routes["fit.layers.1.topk_" + ("ids" if case == "routes" else "weights")][1, 0] += 1
    topology = put("topology.json", dict(blocks=blocks, fixed_wire_manifest={"lm_head": "BF16"}))
    plan = dict(topology_sha256=topology["sha256"], model=str(source), config_sha256=config["sha256"],
                index_sha256=None, stacks=stacks, expert_units=units, source_keys=keys, shared_files={},
                fixed_members={"lm_head":["lm_head"]})
    image = "fixture@sha256:" + "e"*64
    inputs = dict(plan_inputs=put("plan.json", plan), topology=topology, fit_ids=ids, gate_ids=ids,
                  source_files=put("source.json", {weights["path"]:weights["sha256"]}), image=image)
    traces = write(tmp_path, "traces.safetensors", save(routes))
    receipt = put("routes.json", dict(inputs=inputs, routing_traces=traces))
    spec = dict(**inputs, capture_image=image, source_digest_cache=str(tmp_path / "cache"), routing_traces=traces,
                route_capture=receipt, calibration=put("calibration.json", calibration), layers_per_pass=width,
                max_act_rows=2)
    put("spec.json", spec)
    return teacher, fit, calibration


@pytest.fixture
def clone_files(monkeypatch):
    ioctl = fcntl.ioctl
    calls = []
    def clone(dst, op, src, *args):
        if op != 0x40049409:
            return ioctl(dst, op, src, *args)
        try:
            ioctl(dst, op, src)
            calls.append("native")
        except OSError as error:
            if error.errno not in (errno.EOPNOTSUPP, errno.ENOTTY, errno.EINVAL):
                raise
            size = os.fstat(src).st_size
            assert os.pwrite(dst, os.pread(src, size, 0), 0) == size
            calls.append("emulated")
        return 0
    monkeypatch.setattr(fcntl, "ioctl", clone)
    return calls


class _TinyMtpExperts(torch.nn.Module):
    def __init__(self, d=64):
        from transformers.integrations import moe
        super().__init__()
        self.config = SimpleNamespace(_experts_implementation="eager")
        self.num_experts, self.act_fn = 2, torch.nn.SiLU()
        self.has_gate, self.has_bias, self.is_transposed, self.is_concatenated = True, False, False, True
        type(self)._apply_gate = moe._default_apply_gate
        self.gate_up_proj = torch.nn.Parameter(torch.cat([torch.eye(d), 2 * torch.eye(d)]).repeat(2, 1, 1).bfloat16())
        self.down_proj = torch.nn.Parameter(torch.eye(d).repeat(2, 1, 1).bfloat16())

    def forward(self, hidden_states, top_k_index, top_k_weights):
        raise AssertionError("patched during MTP Hessian capture")


class _TinyMtpModule(torch.nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.rotary_emb = torch.nn.Module()
        self.rotary_emb.register_buffer("inv_freq", torch.linspace(0.1234567, 0.9876543, d // 2, dtype=torch.float32), persistent=False)
        layer = torch.nn.Module(); layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
        layer.self_attn.o_proj = torch.nn.Linear(d, d, bias=False)
        layer.self_attn.o_proj.weight = torch.nn.Parameter(torch.eye(d, dtype=torch.bfloat16))
        layer.mlp.experts = _TinyMtpExperts(d)
        self.layers, self.seen_inv_freq = torch.nn.ModuleList([layer]), None

    def forward(self, inputs_embeds, body_hidden_states, position_ids):
        self.seen_inv_freq = self.rotary_emb.inv_freq.clone()
        flat = self.layers[0].self_attn.o_proj(inputs_embeds + body_hidden_states).reshape(-1, inputs_embeds.shape[-1])
        idx = (position_ids.reshape(-1) % 2).unsqueeze(-1)
        return self.layers[0].mlp.experts(flat, idx, torch.ones_like(idx, dtype=flat.dtype))


def run_capture_mtp_hessians_collection_wire_mtp_and_export_arm(tmp_path, monkeypatch, clone_files):
    from tessera.export import ActivationSource
    from prismaquant import grouped_experts, pact_campaign_offload as offload, pact_campaign_wire as wire_mod
    from prismaquant.model_profiles.qwen4_exp import Qwen4ExpProfile
    from prismaquant.tessera_calibration_cache import open_hessian_reference
    from prismaquant.tessera_reuse_authority import CANONICAL_CAPTURE
    from tests.native_source_contract_fixtures import producer_cpu_guard

    d, body = 64, torch.nn.Module()
    body.embed_tokens = torch.nn.Embedding(8, d)
    body.embed_tokens.weight = torch.nn.Parameter(torch.arange(8 * d, dtype=torch.float32).sin().reshape(8, d).bfloat16())
    body.layers = torch.nn.ModuleList([torch.nn.Linear(d, d, bias=False)])
    body.layers[0].weight = torch.nn.Parameter(torch.eye(d, dtype=torch.bfloat16))

    class _Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="synthetic", text_config=SimpleNamespace(model_type="synthetic"))
            self.model, self.lm_head = torch.nn.Module(), torch.nn.Linear(d, d, bias=False)
            self.model.language_model, self.lm_head.weight = body, torch.nn.Parameter(torch.eye(d, dtype=torch.bfloat16))
            self._prismaquant_resident_source_initialization = dict(
                schema="prismaquant.pretrained_initialization.v1", scope="checkpoint_missing_state",
                status="completed", transformers_version=version("transformers"))
        def forward(self, input_ids, use_cache=False):
            return self.lm_head(self.model.language_model.layers[0](self.model.language_model.embed_tokens(input_ids)))

    teacher, mtp_src, source = _Teacher(), _TinyMtpModule(d), tmp_path / "model"
    expected_inv_freq = mtp_src.rotary_emb.inv_freq.clone()
    config = write(source, "config.json", codec.encoded(dict(model_type="qwen4_moe", architectures=["Qwen4MoeForConditionalGeneration"])))
    weights = write(source, "model.safetensors", save({**teacher.state_dict(), **{f"mtp.{k}": v for k, v in mtp_src.state_dict().items()}}))
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    monkeypatch.setattr(memory_management, "CaptureMemoryGuard", lambda _: guard)
    for mod in (stage, pact_campaign, wire_mod): monkeypatch.setattr(mod, "require_spark_host", lambda: None)
    for t in ("prismaquant.pact_campaign_io.readonly_files", "prismaquant.pact_campaign_io.qualified_image",
              "prismaquant.tessera_serving_runtime_pin.require_pinned_tessera_runtime"): monkeypatch.setattr(t, lambda *a, **k: None)
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    def _fake_load(p, *, source_authentication, **kw):
        with source_authentication.safe_open(safe_open, source / weights["path"], framework="pt") as h: list(h.keys())
        return teacher
    monkeypatch.setattr("prismaquant.streaming_model.load_resident_source_model", _fake_load)
    for target, fn in ((stage, "capture_hessians"), (stage, "capture_mtp_hessians"), (wire_mod, "wire_mtp")):
        monkeypatch.setattr(target, fn, partial(getattr(target, fn), device="cpu"))
    monkeypatch.setattr(wire_mod, "qualified_image", lambda *a, **k: None)
    monkeypatch.setattr(wire_mod, "_dense_partitions", lambda cfg, owner, rt, rows, *, head_tensor: [
        SimpleNamespace(tensor=k, role="o_proj", row_offset=0, source_rows=r, padding_rows=0) for k, r in rows.items()])
    built_mtp, grouped_calls, orig_grouped = [], [], grouped_experts.experts
    monkeypatch.setattr(grouped_experts, "experts", lambda mod, *a, **k: (grouped_calls.append(mod), orig_grouped(mod, *a, **k))[1])

    class _Profile(Qwen4ExpProfile):
        name = "synthetic_qwen4"
        def live_to_recipe_name(self, k): return k.replace("model.language_model.", "model.")
        def body_layer_prefix(self): return "model.language_model.layers"
        def has_mtp(self): return True
        def build_mtp_module(self, _cfg):
            m = _TinyMtpModule(d); built_mtp.append(m); return m
        def read_mtp_source_state_dict(self, _src): return {k: v.clone() for k, v in mtp_src.state_dict().items()}
        def map_mtp_state_dict(self, raw): return raw

    monkeypatch.setattr("prismaquant.model_profiles.detect_profile", lambda *a, **k: _Profile())
    monkeypatch.setattr("prismaquant.model_profiles.base.load_complete_mtp_state_dict", lambda p, m, r, **kw: m.load_state_dict(r))

    fit = torch.tensor([[0, 2, 1], [3, 0, 1]])
    ids = write(tmp_path, "fit.safetensors", save(dict(input_ids=fit)))
    cal = write(tmp_path, "cal.json", codec.encoded(dict(text_sha256="1" * 64, fit_tokens=fit.numel(), fit_ids_sha256=token_ids_int32_sha256(fit))))
    exp_units = {
        f"mtp.layers.0.mlp.experts.{e}.{p}": dict(
            tensor=f"mtp.layers.0.mlp.experts.{e}.{p}.weight", rows=d, cols=d, expert=e, projection=p,
            source_tensor=f"mtp.layers.0.mlp.experts.{'down_proj' if p == 'down_proj' else 'gate_up_proj'}",
            source_layout="out_first_chunked", group="w2" if p == "down_proj" else "w13",
            source_slice=dict(expert=e, selector={"gate_proj": "first_half", "up_proj": "second_half", "down_proj": "whole"}[p], transpose=False))
        for e in (0, 1) for p in ("gate_proj", "up_proj", "down_proj")}
    mtp_plan = dict(
        formats={"mtp.layers.0.self_attn.o_proj": "TESSERA_BF16_K1_R1024", "mtp.layers.0.mlp.experts": "TESSERA_BF16_K1_R768"},
        members={"mtp.layers.0.self_attn.o_proj": ["mtp.layers.0.self_attn.o_proj"], "mtp.layers.0.mlp.experts": list(exp_units)},
        stacks={"mtp.layers.0.mlp.experts": dict(source="mtp.layers.0.mlp.experts", source_layout="out_first_chunked", layer=0, experts=2)},
        source_keys={"mtp.layers.0.self_attn.o_proj": "mtp.layers.0.self_attn.o_proj.weight"}, expert_units=exp_units,
        runtime_modules={"mtp.layers.0.self_attn.o_proj": "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.mlp.experts": "mtp.layers.0.mlp.experts"})
    topo = write(tmp_path, "topology.json", codec.encoded(dict(blocks=[dict(module="model.layers.0", layer_index=0, members=["model.layers.0"])], fixed_wire_manifest={})))
    plan = dict(topology_sha256=topo["sha256"], model=str(source), config_sha256=config["sha256"], index_sha256=None,
                stacks={}, expert_units={}, source_keys={"model.layers.0": "model.language_model.layers.0.weight"},
                shared_files={}, fixed_members={}, mtp_plan=mtp_plan, fixed_source_bytes={}, tensor_parallel=1,
                experts=dict(implementation="prismaquant_grouped", sequence_batch=2))
    img = "fixture@sha256:" + "e" * 64
    base_inputs = dict(plan_inputs=write(tmp_path, "plan.json", codec.encoded(plan)), topology=topo,
                       source_files=write(tmp_path, "source.json", codec.encoded({weights["path"]: weights["sha256"]})),
                       fit_ids=ids, gate_ids=ids, calibration=cal, image=img, source_digest_cache=str(tmp_path / "cache"))
    cap_spec = write(tmp_path, "cap.json", codec.encoded(base_inputs | dict(max_act_rows=2)))
    body_out, mtp_out = tmp_path / "body-h", tmp_path / "mtp-h"
    pact_campaign.main(["capture-hessians", str(tmp_path / cap_spec["path"]), str(body_out)])
    pact_campaign.main(["capture-mtp-hessians", str(tmp_path / cap_spec["path"]), str(mtp_out)])

    assert len(grouped_calls) == 1 and grouped_calls[0] is built_mtp[0].layers[0].mlp.experts
    assert built_mtp[0].seen_inv_freq.dtype == torch.float32 and torch.equal(built_mtp[0].seen_inv_freq, expected_inv_freq)
    mtp_ref_path, body_ref_path = mtp_out / "hessian_capture.references.json", body_out / "hessian_capture.references.json"
    draft = campaign_json((mtp_out / "hessians.json").read_bytes())
    layer = dict(visited_experts=2, total_experts=2, zero_visit_experts=0, min=2, p5=2., median=2., p95=2., max=2)
    assert draft["routed_expert_coverage"] == dict(layers={"mtp.layers.0.mlp.experts": layer}, total=layer)
    assert draft["resolved_moe_hessian_eps"] is None
    assert "routed_expert_coverage" not in campaign_json((body_out / "hessians.json").read_bytes())
    with open_hessian_reference(mtp_ref_path) as owner:
        assert owner.counts["mtp.layers.0.self_attn.o_proj"] == 4 and owner.provenance["experts_implementation"] == "prismaquant_grouped"
        expected_x = (body.embed_tokens(fit[:, 1:]) + body.embed_tokens(fit[:, :-1])).reshape(-1, d).float()
        torch.testing.assert_close(owner["mtp.layers.0.self_attn.o_proj"], expected_x.T @ expected_x, rtol=1e-5, atol=1e-6)
        assert sum(owner.counts[f"mtp.layers.0.mlp.experts.{e}.gate_proj"] for e in (0, 1)) == 4
        assert len(clone_files) == 2
        for e in (0, 1):
            expert = f"mtp.layers.0.mlp.experts.{e}."
            gate = owner[expert + "gate_proj"]
            assert torch.equal(gate.view(torch.int32), owner[expert + "up_proj"].view(torch.int32))
            assert not torch.equal(gate, owner[expert + "down_proj"])

    # The same draft graph supplies output Fisher weights at its four shifted positions.
    weighted = tmp_path / "mtp-fisher"
    weighted.mkdir()
    stage.capture_mtp_hessians(base_inputs | {"capture_hout_diag": True}, tmp_path, weighted, final_output=weighted)
    from prismaquant.pact_campaign_io import read_tensors
    weighted_receipt = campaign_json((weighted / "hessians.json").read_bytes())
    values = read_tensors(weighted, weighted_receipt["hout_diags"])
    assert values.keys() == {"mtp.layers.0.self_attn.o_proj", *exp_units}
    assert all(v.shape == (d,) and bool((v > 0).all()) for v in values.values())

    # Fallback body replay enforces pinned route traces (fails closed on mismatch).
    routed = torch.nn.Module(); routed.forward = lambda h, idx, w: h
    teacher.model.language_model.layers[0] = torch.nn.Module()
    teacher.model.language_model.layers[0].forward = lambda x: routed(x, torch.zeros(x.shape[0] * x.shape[1], 1, dtype=torch.long), torch.ones(x.shape[0] * x.shape[1], 1))
    assert len(stage._collect_mtp_body_hidden(teacher, _Profile(), fit, {routed: (torch.zeros(2, 3, 1, dtype=torch.long), torch.ones(2, 3, 1))}, guard, [range(0, 2)])[1]) == 1
    with pytest.raises(ValueError):
        stage._collect_mtp_body_hidden(teacher, _Profile(), fit, {routed: (torch.ones(2, 3, 1, dtype=torch.long), torch.ones(2, 3, 1))}, guard, [range(0, 2)])

    coll = offload._write_hessian_collection(tmp_path, [(body_ref_path, file_sha256hex(body_ref_path)), (mtp_ref_path, file_sha256hex(mtp_ref_path))])
    assert coll.name.endswith(".collection.references.json")
    with open_hessian_reference(coll) as combined:
        assert {"model.language_model.layers.0", "mtp.layers.0.self_attn.o_proj", "mtp.layers.0.mlp.experts.0.gate_proj"} <= set(combined)
    with ActivationSource.from_capture(coll, canonical_capture=CANONICAL_CAPTURE).hessians as owner:
        assert "mtp.layers.0.self_attn.o_proj" in owner and "model.language_model.layers.0" in owner

    wire_spec = write(tmp_path, "wire_mtp.json", codec.encoded(base_inputs | dict(mtp_hessian_reference=dict(path=str(mtp_ref_path), sha256=file_sha256hex(mtp_ref_path)))))
    wire_out = tmp_path / "wire-mtp"
    pact_campaign.main(["wire-mtp", str(tmp_path / wire_spec["path"]), str(wire_out)])
    shard = read_pin(wire_out, campaign_json((wire_out / "wire-shard.pin.json").read_bytes()))
    assert set(shard["catalog"]["TESSERA_BF16_K1_R1024"]) == {"mtp.layers.0.self_attn.o_proj"} and set(shard["catalog"]["TESSERA_BF16_K1_R768"]) == set(exp_units)
    assert all(rec["source_wire_sha256"] == rec["blob_sha256"] and rec["rel_path"] == rec["weight_wire_key"] + ".tessera"
               and file_sha256hex(wire_out / rec["rel_path"]) == rec["blob_sha256"] for g in shard["catalog"].values() for rec in g.values())

    body_h_pin, mtp_h_pin = dict(path=str(body_ref_path), sha256=file_sha256hex(body_ref_path)), dict(path=str(mtp_ref_path), sha256=file_sha256hex(mtp_ref_path))
    mtp_wire_pin = dict(path=str(wire_out / "wire-shard.json"), sha256=file_sha256hex(wire_out / "wire-shard.json"))
    body_cat = write(tmp_path, "cat.json", codec.encoded(dict(plan_inputs=base_inputs["plan_inputs"], source_files=base_inputs["source_files"], hessian_reference=body_h_pin, catalog={}, input_scales=None)))
    exp_base = dict(plan_inputs=base_inputs["plan_inputs"], topology=topo, source_files=base_inputs["source_files"], catalog=body_cat,
                    assignment=write(tmp_path, "assign.json", codec.encoded({})), image=img, source_digest_cache=str(tmp_path / "cache"), hessian_reference=body_h_pin)
    with pytest.raises(ValueError, match="requires pinned mtp_wires and mtp_hessian_reference"):
        offload.export_arm(exp_base, tmp_path, tmp_path / "exp-missing")
    weighted_ref = weighted_receipt["hessian_reference"]
    weighted_pin = dict(weighted_ref, path=str(weighted / weighted_ref["path"]))
    legacy = dict(shard, inputs=shard["inputs"] | {"mtp_hessian_reference": weighted_pin})
    legacy_pin = write(tmp_path, "unweighted-mtp.json", codec.encoded(legacy))
    with pytest.raises(ValueError, match="mtp_hout_diags presence differs"):
        offload.export_arm(exp_base | dict(mtp_wires=legacy_pin, mtp_hessian_reference=weighted_pin), tmp_path, tmp_path)
    disguised = weighted / "mtp.pt"
    disguised.write_bytes((weighted / weighted_ref["path"]).read_bytes())
    disguised_pin = dict(path=str(disguised), sha256=weighted_ref["sha256"])
    disguised_shard = write(tmp_path, "unweighted-mtp-pt.json",
                            codec.encoded(dict(shard, inputs=shard["inputs"] | {"mtp_hessian_reference": disguised_pin})))
    with pytest.raises(ValueError, match="canonical .references.json"):
        offload.export_arm(exp_base | dict(mtp_wires=disguised_shard, mtp_hessian_reference=disguised_pin), tmp_path, tmp_path)
    bad_plan = write(tmp_path, "plan_nomtp.json", codec.encoded({k: v for k, v in plan.items() if k != "mtp_plan"}))
    bad_cat = write(tmp_path, "cat_nomtp.json", codec.encoded(dict(plan_inputs=bad_plan, source_files=base_inputs["source_files"], hessian_reference=body_h_pin, catalog={}, input_scales=None)))
    with pytest.raises(ValueError, match="unexpected mtp_wires"):
        offload.export_arm(exp_base | dict(plan_inputs=bad_plan, catalog=bad_cat, mtp_wires=mtp_wire_pin), tmp_path, tmp_path / "exp-extra")
    seen = {}
    def _fake_export(cmd, **kw):
        seen["hessian"] = cmd[cmd.index("--hessian") + 1]
        seen["device"] = cmd[cmd.index("--device") + 1]
        man_path = Path(cmd[cmd.index("--cached-units") + 1])
        seen["manifest"] = campaign_json(man_path.read_bytes())
        seen["files"] = all((man_path.parent / v["file"]).is_file() for v in seen["manifest"]["units"].values())
        with open_hessian_reference(seen["hessian"]) as c_owner: seen["coll_units"] = set(c_owner)
        raise RuntimeError("stop-after-export-cmd")
    monkeypatch.setattr("subprocess.run", _fake_export)
    monkeypatch.setattr("prismaquant.pact_campaign_io.require_spark_host", lambda: None)  # a cuda export runs on a Spark
    exp_ok = tmp_path / "exp-ok"; exp_ok.mkdir()
    with pytest.raises(RuntimeError, match="stop-after-export-cmd"):
        offload.export_arm(exp_base | dict(mtp_wires=mtp_wire_pin, mtp_hessian_reference=mtp_h_pin, device="cuda"), tmp_path, exp_ok)
    assert seen["device"] == "cuda" and seen["hessian"].endswith(".collection.references.json") and seen["files"] and set(seen["manifest"]["units"]) == {"mtp.layers.0.self_attn.o_proj", *exp_units}
    assert {"model.language_model.layers.0", "mtp.layers.0.self_attn.o_proj"} <= seen["coll_units"]
    entries = campaign_json((mtp_out / "capture_manifest.json").read_bytes())["entries"]
    for role in ("gate_proj", "up_proj"):
        key = "mtp.layers.0.mlp.experts.0." + role
        path = mtp_out / entries[key]["path"]
        raw = bytearray(path.read_bytes())
        raw[torch._C.PyTorchFileReader(str(path)).get_record_offset("data/0") + 8192] ^= 1
        path.write_bytes(raw)
        with open_hessian_reference(mtp_ref_path) as owner, pytest.raises(GrammarError, match="differs from its commitment"):
            owner[key]


def grad_forward(model, monkeypatch):
    """The fit fixture's teacher, made differentiable token by token for the output Fisher."""
    native = model.forward
    def forward(input_ids, use_cache):
        if not torch.is_grad_enabled():
            return native(input_ids, use_cache)
        ids = input_ids.flatten()
        body = model.model.language_model
        x = body.dense(torch.stack([ids, torch.ones_like(ids)], dim=-1).float())
        index = (ids % 2).unsqueeze(-1)
        for layer in body.layers:
            x = layer.mlp.experts(x, index, torch.ones_like(index).float())
        return SimpleNamespace(logits=model.lm_head(x) / 9)
    monkeypatch.setattr(model, "forward", forward)
