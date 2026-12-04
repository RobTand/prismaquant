"""The campaign's published fit reference is an input to both Tessera consumers."""
from functools import partial
from importlib.metadata import version
import os

import pytest
import torch
from safetensors.torch import save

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
                result[mask] = torch.nn.functional.linear(gate + up, self.down_proj[expert]) * top_k_weights[mask]
        return result


class TinyFitTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.model = torch.nn.Module()
        body = self.model.language_model = torch.nn.Module()
        body.layers = torch.nn.ModuleList([TinyPackedStack(), TinyPackedStack()])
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
        for stack in body.layers:
            x = stack(x, routes, torch.ones_like(routes).float())
        return self.lm_head(x)


def fit_fixture(tmp_path, monkeypatch, case, width):
    teacher = TinyFitTeacher()
    source = tmp_path / "model"
    config = write(source, "config.json", codec.encoded(dict(model_type="qwen3_5_moe",
                                                             architectures=["Qwen3_5MoeForConditionalGeneration"])))
    weights = write(source, "model.safetensors", save(teacher.state_dict()))
    cg = tmp_path / "cgroup"
    job = cg / "job"
    job.mkdir(parents=True)
    (job / "memory.max").write_text(str(64 << 30))
    (job / "memory.current").write_text("65536")
    (job / "memory.stat").write_text("anon 65536\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n")
    membership = tmp_path / "proc-cgroup"
    membership.write_text("0::/job\n")
    monkeypatch.setattr(memory_management, "CaptureMemoryGuard",
                        partial(memory_management.CaptureMemoryGuard, cgroup_root=cg, membership=membership))
    monkeypatch.setattr(memory_management, "_host_memory_info", lambda: (64 << 30, 64 << 30))
    monkeypatch.setattr(pact_campaign, "require_spark_host", lambda: None)
    monkeypatch.setattr("prismaquant.pact_campaign_probe.require_spark_host", lambda: None)
    def mounted(paths):
        assert all(p.is_file() for p in paths)
    monkeypatch.setattr("prismaquant.pact_campaign_io.readonly_files", mounted)
    monkeypatch.setattr("prismaquant.streaming_model.load_resident_source_model", lambda *a, **kw: teacher)
    monkeypatch.setattr(stage, "capture_hessians", partial(stage.capture_hessians, device="cpu"))

    fit = torch.tensor([[0, 2, 1], [3, 0, 1]])
    if case == "zero":
        fit *= 2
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
        stack = f"model.layers.{layer}"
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


@pytest.mark.parametrize("width", [1, 2])
def test_published_fit_reference(tmp_path, monkeypatch, width):
    from tessera.export import ActivationSource
    from tessera.export_serving import PricedInputsSnapshot
    from prismaquant.tessera_calibration_cache import open_hessian_reference, hessian_reference_binding
    from prismaquant.tessera_export_lane import hessian_capture_sha256
    from prismaquant.tessera_reuse_authority import CANONICAL_CAPTURE

    teacher, fit, calibration = fit_fixture(tmp_path, monkeypatch, "", width)
    out = tmp_path / "out"
    pact_campaign.main(["capture-hessians", str(tmp_path / "spec.json"), str(out)])
    assert teacher.calls == len(fit) * (3 if width == 1 else 2)
    receipt = campaign_json((out / "hessians.json").read_bytes())
    pin = campaign_json((out / "hessian_capture.pin.json").read_bytes())
    assert pin == receipt["hessian_reference"]
    ref = out / pin["path"]
    assert file_sha256hex(ref) == pin["sha256"] and ref.stat().st_size == pin["byte_count"]
    x = torch.stack([fit.flatten(), torch.ones(fit.numel())], dim=-1)
    rows = {"model.language_model.dense": x, "lm_head": 9*x}
    for layer in range(2):
        for expert in range(2):
            selected = 3**layer * x[fit.flatten() % 2 == expert]
            for role, factor in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 3)):
                rows[f"model.language_model.layers.{layer}.{expert}.{role}"] = selected * factor
    expected = {k: sum(torch.outer(row, row) for row in data) for k, data in rows.items()}
    # Use the authenticated open file directly on fleet hosts. Tessera normally reopens it through procfs for mmap.
    load = torch.load
    def load_held(path, **kwargs):
        with os.fdopen(os.dup(int(path.removeprefix("/proc/self/fd/"))), "rb") as handle:
            return load(handle, **dict(kwargs, mmap=False))
    monkeypatch.setattr(torch, "load", load_held)
    with open_hessian_reference(ref) as owner:
        assert set(owner) == rows.keys()
        for name, gram in expected.items():
            assert torch.equal(owner[name], gram)
        assert set(owner.receipt()["verified_units"]) == rows.keys()
    manifest = read_pin(out, receipt["capture_manifest"])
    census = read_pin(out, receipt["census"])
    activation = ActivationSource.from_capture(ref, canonical_capture=CANONICAL_CAPTURE, refit_objective="hessian",
                                               ldlq_sigma=None, ldlq_block=2)
    try:
        assert all(activation.provenance[k] == v for k, v in calibration.items())
        for name, gram in expected.items():
            assert torch.equal(activation.for_unit(name + ".weight", 2, "cpu")["refit_metric"], gram)
            assert census["counts"][name] == len(rows[name])
            entry = load(out / manifest["entries"][name]["path"], weights_only=True)
            assert torch.equal(entry["inputs"], rows[name][:2]) and entry["max_abs"] == rows[name].abs().max()
        priced = dict(schema="tessera.priced_export_inputs.v2", input_global_scales={},
                      hessian_capture_sha256=hessian_capture_sha256(expected, dict(calibration, hessian_role="fit")),
                      hessian_reference_binding=hessian_reference_binding(receipt["capture_manifest"]["sha256"],
                                                                          receipt["census"]["sha256"]))
        build = write(tmp_path, "build.json", codec.encoded(dict(priced_inputs=priced)))
        PricedInputsSnapshot(tmp_path / build["path"], build["sha256"]).require(activation, {})
    finally:
        activation.hessians.close()


@pytest.mark.parametrize("case,reason", [("missing", "missing Hessian"), ("mismatch", "differs from fit"),
    ("zero", "no fit rows"), ("routes", "routes differ"), ("weights", "weights differ"), ("source", "source changed"),
    ("publish", "publish fault")])
def test_refused_fit_leaves_no_output(tmp_path, monkeypatch, capsys, case, reason):
    teacher, _, _ = fit_fixture(tmp_path, monkeypatch, case, 1)
    if case == "source":
        teacher.register_forward_hook(lambda *_: (tmp_path / "model/config.json").write_bytes(b"{}"))
    if case == "publish":
        def fail_publish(path, descriptor):
            assert path.parent == tmp_path / "out"
            raise ValueError("publish fault")
        monkeypatch.setattr(stage.cache, "write_hessian_reference", fail_publish)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(["capture-hessians", str(tmp_path / "spec.json"), str(tmp_path / "out")])
    assert err.value.code == 2 and reason in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
