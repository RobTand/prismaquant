"""The campaign's published fit reference is an input to both Tessera consumers."""
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
import os

from safetensors import safe_open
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
    monkeypatch.setattr("prismaquant.pact_campaign_probe.require_spark_host", lambda: None)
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
    assert teacher.reservations["before fit Hessian pass"] == ([240, 208, 112] if width == 1 else [368, 112])
    assert teacher.reservations["before fit Hessian writes"] == [1_048_608] * 10 and teacher.calls == len(fit) * (3 if width == 1 else 2)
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
                      hessian_capture_sha256=hessian_capture_sha256(expected, dict(calibration, hessian_role="fit", seqlen=3)),
                      hessian_reference_binding=hessian_reference_binding(receipt["capture_manifest"]["sha256"],
                                                                          receipt["census"]["sha256"]))
        build = write(tmp_path, "build.json", codec.encoded(dict(priced_inputs=priced)))
        PricedInputsSnapshot(tmp_path / build["path"], build["sha256"]).require(activation, {})
    finally:
        activation.hessians.close()

    from prismaquant import pact_campaign_wire as wire
    monkeypatch.setattr(wire, "require_spark_host", lambda: None)
    spec = receipt["inputs"] | dict(block="lm_head", start=0, end=1, hessian_reference=dict(pin, path=str(ref)))
    altered = write(tmp_path, "reshaped", save(dict(input_ids=fit.reshape(3, 2))))
    foreign = write(tmp_path, "foreign", codec.encoded({"model.safetensors": "9"*64}))
    for change, message in ((dict(fit_ids=altered), "calibration"), (dict(source_files=foreign), "checkpoint"),
                            (dict(routing_traces=dict(spec["routing_traces"], sha256="0"*64)), "calibration")):
        with pytest.raises(ValueError, match=message):
            wire.wire_shard(spec | change, tmp_path, tmp_path, device="cpu")


@pytest.mark.parametrize("case,reason", [("missing", "missing Hessian"), ("mismatch", "differs from fit"),
    ("zero", "no fit rows"), ("routes", "routes differ"), ("weights", "weights differ"), ("source", "source changed"),
    ("disk", "insufficient disk"), ("corrupt", "differs from census producer"), ("publish", "publish fault")])
def test_refused_fit_leaves_no_output(tmp_path, monkeypatch, capsys, case, reason):
    teacher, _, _ = fit_fixture(tmp_path, monkeypatch, case, 1)
    if case == "source":
        teacher.register_forward_hook(lambda *_: (tmp_path / "model/config.json").write_bytes(b"{}"))
    out = tmp_path / "out"
    if case == "disk":
        monkeypatch.setattr(stage, "disk_usage", lambda _: SimpleNamespace(free=0))
    if case == "corrupt":
        (tmp_path / "model/model.safetensors").write_bytes(save({k: v+1 for k, v in teacher.state_dict().items()}))
    if case == "publish":
        rename, opened = Path.rename, stage.cache.open_hessian_reference
        def before_rename(src, dst):
            if dst == out:
                for name in ("inputs", "census.json", "capture_manifest.json", "hessians.json",
                             "hessian_capture.references.json", "hessian_capture.pin.json"):
                    assert (src / name).exists()
            return rename(src, dst)
        def post_publish(path):
            if path.parent == out:
                raise ValueError("publish fault")
            return opened(path)
        monkeypatch.setattr(Path, "rename", before_rename)
        monkeypatch.setattr(stage.cache, "open_hessian_reference", post_publish)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(["capture-hessians", str(tmp_path / "spec.json"), str(out)])
    assert err.value.code == 2 and reason in capsys.readouterr().err
    assert not out.exists()
    if case in ("corrupt", "disk"):
        assert teacher.calls == 0


def test_fit_chunk_reserves_row_embedding_cpu_lookup_workspace(tmp_path, monkeypatch):
    import sys
    from prismaquant import row_embedding
    from prismaquant.row_embedding import RowEmbedding

    shard = tmp_path / "ngram.safetensors"
    table = torch.arange(2048 * 128, dtype=torch.bfloat16).reshape(2048, 128)
    shard.write_bytes(save({"ngram.shard_0.weight": table}))

    cfg = SimpleNamespace(
        text_config=SimpleNamespace(
            vocab_size=32,
            hidden_size=2048,
            ple_embed_dim=2048,
            heads_per_ngram=8,
            ngram_size=3,
        )
    )

    class _BaselineHeadTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = cfg
            self.lm_head = torch.nn.Linear(2048, 32, bias=False)

        def forward(self, input_ids, use_cache=False):
            rows = torch.zeros((input_ids.shape[0], input_ids.shape[1], 2048), dtype=torch.float32)
            return SimpleNamespace(logits=self.lm_head(rows))

    class _Qwen4HeadTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = cfg
            self.ngram = RowEmbedding((2048, 128), [(shard, "ngram.shard_0.weight")],
                                      device="cpu", dtype=torch.bfloat16)
            self.lm_head = torch.nn.Linear(2048, 32, bias=False)
            self.calls = 0

        def forward(self, input_ids, use_cache=False):
            self.calls += 1
            # Spaced even row IDs (0, 2, ..., 2046) force 1,024 separate scattered pread spans.
            base = input_ids.reshape(-1, 1) * 16
            ids = ((base + torch.arange(16, dtype=torch.long)) * 2).reshape(
                input_ids.shape[0], input_ids.shape[1], 16
            )
            rows = self.ngram(ids).reshape(input_ids.shape[0], input_ids.shape[1], 2048).float()
            return SimpleNamespace(logits=self.lm_head(rows))

    class _SimulatedCudaFit:
        def __init__(self, tensor):
            self._t = tensor
            self.shape = tensor.shape
            self.is_cuda = True

        def __iter__(self):
            return iter(self._t)

    def run_recording(model, fit_obj):
        recorded = []
        def check(label, *, reserve_bytes=0, reserve_device_bytes=0):
            recorded.append((label, reserve_bytes, reserve_device_bytes))
        check.separates_cpu_and_device_reservations = True
        grams = stage._fit_chunk(model, fit_obj, [[({"lm_head": model.lm_head}, None)]], {}, 1,
                                 SimpleNamespace(check=check))
        return grams, recorded

    pread_calls = []
    real_pread = row_embedding._pread_into

    def counting_pread(fd, buf, offset):
        pread_calls.append((len(buf), offset))
        return real_pread(fd, buf, offset)

    monkeypatch.setattr(row_embedding, "_pread_into", counting_pread)

    fit = _SimulatedCudaFit(torch.arange(64, dtype=torch.long).reshape(1, 64))
    _, base_recorded = run_recording(_BaselineHeadTeacher(), fit)
    assert len(base_recorded) == 1
    _, base_cpu, base_device = base_recorded[0]
    assert base_cpu == 4 * 2048 * 1

    teacher = _Qwen4HeadTeacher()
    grams, row_recorded = run_recording(teacher, fit)
    assert ("lm_head",) in grams and grams[("lm_head",)].count == 64
    assert teacher.calls == 1
    assert len(pread_calls) == 1024
    assert len(row_recorded) == 1
    label, row_cpu, row_device = row_recorded[0]
    assert label == "before fit Hessian pass"

    # Measure live scattered span + tolist footprint for the worst-case unique row count.
    lookups = 3 * 8
    ids_count = 64 * lookups
    unique_rows = min(2048, ids_count)
    scattered = [(i, i + 1, i * 512) for i in range(unique_rows)]
    unique_list = list(range(unique_rows))
    measured_span_bytes = (
        sys.getsizeof(scattered) + sum(sys.getsizeof(t) + sum(sys.getsizeof(v) for v in t) for t in scattered)
        + sys.getsizeof(unique_list) + sum(sys.getsizeof(v) for v in unique_list)
    )
    expected_cpu_tensors = unique_rows * 128 * 2 + (2 * ids_count + unique_rows) * 8
    expected_device_extra = (unique_rows + ids_count) * 128 * 2 + ids_count * 8
    assert row_cpu - base_cpu >= expected_cpu_tensors + measured_span_bytes
    assert row_device - base_device >= expected_device_extra

    # Repeated-row table (num_embeddings=2): isolates torch.unique sort + host unique-index peak.
    small_shard = tmp_path / "ngram_small.safetensors"
    small_shard.write_bytes(save({"ngram.shard_0.weight": table[:2].contiguous()}))
    small_teacher = _Qwen4HeadTeacher()
    small_teacher.ngram = RowEmbedding((2, 128), [(small_shard, "ngram.shard_0.weight")],
                                       device="cpu", dtype=torch.bfloat16)
    small_teacher.forward = lambda input_ids, use_cache=False: SimpleNamespace(
        logits=small_teacher.lm_head(
            small_teacher.ngram((input_ids.reshape(-1, 1) % 2).expand(-1, 16).reshape(
                input_ids.shape[0], input_ids.shape[1], 16
            )).reshape(input_ids.shape[0], input_ids.shape[1], 2048).float()
        )
    )
    _, small_recorded = run_recording(small_teacher, fit)
    _, small_cpu, small_device = small_recorded[0]
    assert small_cpu - base_cpu >= 5 * ids_count * 8 + 2 * 8
    assert small_device - base_device >= (2 + ids_count) * 128 * 2 + ids_count * 8

    def refuse_tight_cpu(label, *, reserve_bytes=0, reserve_device_bytes=0):
        if reserve_bytes >= base_cpu + expected_cpu_tensors + measured_span_bytes:
            raise RuntimeError("capture CPU memory refusal")

    refuse_tight_cpu.separates_cpu_and_device_reservations = True
    teacher.calls = 0
    with pytest.raises(RuntimeError, match="capture CPU memory refusal"):
        stage._fit_chunk(teacher, fit, [[({"lm_head": teacher.lm_head}, None)]], {}, 1,
                         SimpleNamespace(check=refuse_tight_cpu))
    assert teacher.calls == 0
