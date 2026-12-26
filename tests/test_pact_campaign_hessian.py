"""The campaign's published fit reference is an input to both Tessera consumers."""
from concurrent.futures import Future
from contextlib import nullcontext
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
from tessera.errors import GrammarError  # The capture module imports Tessera names lazily (R1 P1-02).
from tessera.tensor_digest import tensor_identity

from prismaquant import memory_management, pact_campaign, pact_campaign_hessian as stage
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import campaign_json, read_pin, resource_refusal, write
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


def load_hessian_descriptors(monkeypatch):
    load = torch.load
    def load_held(path, **kwargs):
        with os.fdopen(os.dup(int(path.removeprefix("/proc/self/fd/"))), "rb") as handle:
            return load(handle, **dict(kwargs, mmap=False))
    monkeypatch.setattr(torch, "load", load_held)
    return load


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
    passes = [240, 208, 112] if width == 1 else [368, 112]
    assert teacher.reservations["before fit Hessian pass"] == passes
    assert len(teacher.reservations["before fit Hessian writes"]) == len(passes)
    assert min(teacher.reservations["before fit Hessian writes"]) >= stage.FINITE_SCRATCH_BYTES
    assert teacher.calls == len(fit) * len(passes)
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
                rows[f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}"] = selected * factor
    expected = {k: sum(torch.outer(row, row) for row in data) for k, data in rows.items()}
    load = load_hessian_descriptors(monkeypatch)
    with open_hessian_reference(ref) as owner:
        assert set(owner) == rows.keys()
        for name, gram in expected.items():
            assert torch.equal(owner[name], gram)
        assert set(owner.receipt()["verified_units"]) == rows.keys()
    manifest = read_pin(out, receipt["capture_manifest"])
    census = read_pin(out, receipt["census"])
    activation = ActivationSource.from_capture(ref, canonical_capture=CANONICAL_CAPTURE, refit_objective="hessian",
                                               ldlq_sigma=None, ldlq_block=2)
    with activation.hessians:
        assert all(activation.provenance[k] == v for k, v in calibration.items())
        for name, gram in expected.items():
            metric = gram + torch.eye(2) * (gram.trace() / 2)
            assert torch.equal(activation.for_unit(name + ".weight", 2, "cpu")["refit_metric"], metric)
            assert census["counts"][name] == len(rows[name])
            entry = load(out / manifest["entries"][name]["path"], weights_only=True)
            assert torch.equal(entry["inputs"], rows[name][:2]) and entry["max_abs"] == rows[name].abs().max()
        priced = dict(schema="tessera.priced_export_inputs.v2", input_global_scales={},
                      hessian_capture_sha256=hessian_capture_sha256(expected, dict(calibration, hessian_role="fit", seqlen=3)),
                      hessian_reference_binding=hessian_reference_binding(receipt["capture_manifest"]["sha256"],
                                                                          receipt["census"]["sha256"]))
        build = write(tmp_path, "build.json", codec.encoded(dict(priced_inputs=priced)))
        PricedInputsSnapshot(tmp_path / build["path"], build["sha256"]).require(activation, {})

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
    ("dense_zero", "no fit rows"), ("routes", "routes differ"), ("weights", "weights differ"), ("source", "source changed"),
    ("disk", "insufficient disk"), ("corrupt", "differs from census producer"), ("publish", "publish fault")])
def test_refused_fit_leaves_no_output(tmp_path, monkeypatch, capsys, case, reason):
    teacher, _, _ = fit_fixture(tmp_path, monkeypatch, case, 1)
    if case == "dense_zero":
        # Keep the route receipt checks active with a teacher that skips its dense projection.
        def bypass_dense(input_ids, use_cache):
            routes = (input_ids.flatten() % 2).unsqueeze(-1)
            x = torch.ones((input_ids.numel(), 2))
            for layer in teacher.model.language_model.layers:
                x = layer.mlp.experts(x, routes, torch.ones_like(routes).float())
            return teacher.lm_head(x)
        monkeypatch.setattr(teacher, "forward", bypass_dense)
    if case == "source":
        teacher.register_forward_hook(lambda *_: (tmp_path / "model/config.json").write_bytes(b"{}"))
    out = tmp_path / "out"
    if case == "disk":
        monkeypatch.setattr(stage, "disk_usage", lambda _: SimpleNamespace(free=0))
    if case == "corrupt":
        (tmp_path / "model/model.safetensors").write_bytes(save({k: v+1 for k, v in teacher.state_dict().items()}))
    trace = []
    if case == "publish":
        rename, fsync, opened = Path.rename, os.fsync, stage.cache.open_hessian_reference
        def before_rename(src, dst):
            if dst == out:
                for name in ("inputs", "census.json", "capture_manifest.json", "hessians.json",
                             "hessian_capture.references.json", "hessian_capture.pin.json"):
                    assert (src / name).exists()
            moved = rename(src, dst)
            if dst == out:
                trace.append("publish")
            if src == out:
                trace.append("rollback")
            return moved
        def sync(fd):
            fsync(fd)
            if os.path.samestat(os.fstat(fd), tmp_path.stat()):
                trace.append("parent fsync")
        def post_publish(path):
            if path.parent == out:
                raise ValueError("publish fault")
            return opened(path)
        monkeypatch.setattr(Path, "rename", before_rename)
        monkeypatch.setattr(os, "fsync", sync)
        monkeypatch.setattr(stage.cache, "open_hessian_reference", post_publish)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(["capture-hessians", str(tmp_path / "spec.json"), str(out)])
    assert err.value.code == 2 and reason in capsys.readouterr().err
    assert not out.exists()
    if case == "publish":
        assert trace == ["publish", "parent fsync", "rollback", "parent fsync"]
    if case in ("corrupt", "disk"):
        assert teacher.calls == 0


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("case,reason", [
    ("disk", "insufficient disk"), ("wide", "1849688064"), ("queue", "hessian_write_budget_bytes"),
])
def test_fit_admission_precedes_teacher(tmp_path, monkeypatch, mtp, case, reason):
    fit_fixture(tmp_path, monkeypatch, "", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes())
    plan = read_pin(tmp_path, spec["plan_inputs"])
    for name, unit in plan["expert_units"].items():
        if not name.endswith("down_proj"):
            unit["cols"] = 7168
    if mtp:
        plan["mtp_plan"] = dict(expert_units=plan["expert_units"], stacks=plan["stacks"],
                                members={b["module"]: b["members"] for b in read_pin(tmp_path, spec["topology"])["blocks"]},
                                source_keys=plan["source_keys"])
    spec["plan_inputs"] = write(tmp_path, "wide.json", codec.encoded(plan))
    if case == "wide":
        spec.update(moe_hessian_eps=0.25, moe_hessian_budget_bytes=1 << 30)
    if case == "queue":
        spec["hessian_write_budget_bytes"] = 1 << 20
    monkeypatch.setattr(stage, "disk_usage", lambda _: SimpleNamespace(free=0 if case == "disk" else 1 << 40))
    monkeypatch.setattr(stage, "native_teacher", lambda *a, **kw: pytest.fail("loaded the teacher before admission"))
    capture = stage.capture_mtp_hessians if mtp else stage.capture_hessians
    with pytest.raises(ValueError, match=reason):
        capture(spec, tmp_path, tmp_path, final_output=tmp_path, device="cpu")


@pytest.mark.parametrize("budget", [None, False, True, 0, -1, 1.5, "1024", 1])
def test_invalid_fisher_budget_precedes_fit(tmp_path, monkeypatch, budget):
    fit_fixture(tmp_path, monkeypatch, "", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes())
    spec.update(capture_hout_diag=True, fisher_sweep_budget_bytes=budget)
    if type(budget) is int and budget > 0:
        from tests.deepseek_v41_fixtures import boundary_draw
        model, *_ = boundary_draw()
        monkeypatch.setattr(stage, "capture_teacher", lambda *a, **kw: nullcontext((model, None, None)))
    monkeypatch.setattr(stage, "_fit_layers", lambda *a, **kw: pytest.fail("started the fit"))
    with pytest.raises(ValueError, match="fisher_sweep_budget_bytes"):
        stage.capture_hessians(spec, tmp_path, tmp_path, final_output=tmp_path)


@pytest.mark.parametrize("slots", [1, 2])
def test_fit_writer_limits_bytes_before_host_staging(tmp_path, monkeypatch, slots):
    fit_fixture(tmp_path, monkeypatch, "", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes())
    spec["hessian_write_budget_bytes"] = slots * ((1 << 20) + (32 << 10))
    held = []
    peak = 0
    host = stage._FitGram.host_tensors

    def stage_one(gram):
        nonlocal peak
        held.append(gram.cols)
        peak = max(peak, len(held))
        return host(gram)

    class Deferred(Future):
        def result(self):
            if not self.done():
                self.set_result(self.finish())
                held.pop()
            return super().result()

    def submit(fn, *args):
        job = Deferred()
        job.finish = partial(fn, *args)
        return job

    monkeypatch.setattr(stage._FitGram, "host_tensors", stage_one)
    monkeypatch.setattr(stage, "ENGINE", SimpleNamespace(width=5, submit=submit))
    out = tmp_path / "out"
    out.mkdir()
    stage.capture_hessians(spec, tmp_path, out, final_output=out)
    assert not held and peak == slots
    with stage.cache.open_hessian_reference(out / "hessian_capture.references.json") as owner:
        assert torch.equal(owner["lm_head"], torch.tensor([[1215., 567.], [567., 486.]]))


@pytest.mark.parametrize("pair", [("gate_proj", "up_proj"), ("w1", "w3")])
@pytest.mark.parametrize("change", ["none", "mutate", "replace", "alias"])
def test_dense_fit_shares_only_the_same_stream(change, pair):
    names = (*pair, "q_proj", "k_proj", "v_proj", "down_proj")
    with torch.random.fork_rng():
        torch.manual_seed(6258)
        dense = {n: torch.nn.Linear(2, 2) for n in names}

    model = torch.nn.ModuleDict(dense)
    def forward(input_ids, use_cache):
        x = input_ids.float()
        for n in names:
            if n == pair[1] and input_ids[0, 0] == 3:
                if change == "mutate":
                    x.neg_()
                if change == "replace":
                    x = -x
                if change == "alias":
                    x.data.neg_()  # The version and all three capture statistics still match.
            model[n](x)

    model.forward = forward
    # Opposite signs give the same Gram. The common prefix also agrees.
    fit = torch.tensor([[1, 2], [3, 4]])
    grams = stage._fit_chunk(model, fit, [[(dense, None)]], {}, 1, SimpleNamespace(check=lambda *a, **kw: None))
    assert ("q_proj", "k_proj", "v_proj") in grams and ("down_proj",) in grams
    assert (pair in grams) == (change == "none")
    assert {name for group in grams for name in group} == set(names)
    assert all(torch.equal(g.hessian, torch.tensor([[10., 14.], [14., 20.]])) for g in grams.values())


@pytest.mark.parametrize("budget", [127, 128])
def test_unpacked_siblings_share_storage_until_inputs_differ(budget):
    """One CPU, under 1 MiB. Verify the actual storage before the next visit."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6380)
        dense = {f"expert.0.{role}": torch.nn.Linear(2, 1) for role in ("w1", "w3")}
    model = torch.nn.Module()
    fit = torch.tensor([[1., 2.], [3., 4.]])
    *_, streams, charge = stage._fit_plan(model, fit, [[(dense, None)]], {}, 1, [range(1)], None, False)
    # One resident 16-byte Gram, two scratch Grams, rows, forward output and input snapshot.
    assert charge == dict(cpu_bytes=16, device_bytes=96)
    guard = SimpleNamespace(check=lambda *a, **kw: None,
                            reservation_probe=lambda: lambda _, reserve_bytes: reserve_bytes <= budget)
    streams.reserve(guard, "fit", charge)
    grams = {(n,): stage._FitGram(2) for n in dense}
    a, b = dense
    first = fit[:1]
    for n in dense:
        streams.observe(n, first, grams, 1)
    assert grams[(a,)].hessian is grams[(b,)].hessian
    streams.observe(a, fit[1:], grams, 1)
    other = torch.tensor([[0., 5.]])
    if budget == 127:
        with pytest.raises(memory_management.ResourceRefusal, match="insufficient memory for separate sibling Grams") as exc_info:
            streams.observe(b, other, grams, 1)
        assert resource_refusal(exc_info.value)
        return
    streams.observe(b, other, grams, 1)
    separate = streams.combine(grams)
    assert torch.equal(separate[(a,)].hessian, torch.tensor([[10., 14.], [14., 20.]]))
    assert torch.equal(separate[(b,)].hessian, torch.tensor([[1., 2.], [2., 29.]]))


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


def unsupported_clone(*args):
    raise OSError(errno.EOPNOTSUPP, "unsupported")


@pytest.mark.parametrize("roles", [("w1", "w3"), ("gate_proj", "up_proj")])
def test_unpacked_disk_credit_requires_matching_siblings_and_clone(tmp_path, monkeypatch, clone_files, roles):
    """One CPU, under 1 MiB. A 64 MiB Gram has two 1 MiB end blocks."""
    a, b = (f"expert.0.{r}" for r in roles)
    keys = {n: f"key.{n}" for n in (a, b)}
    units = {n: dict(cols=4096, expert=0, source_tensor=n + ".weight") for n in keys}
    space = SimpleNamespace(free=66 << 20)
    monkeypatch.setattr(stage, "disk_usage", lambda _: space)
    monkeypatch.setattr(stage.os, "statvfs", lambda _: SimpleNamespace(f_bsize=4096))
    admit = partial(stage._fit_disk, tmp_path, 128 << 20)
    assert admit(keys, units) == {keys[b]}
    assert len(clone_files) == 1
    assert admit(keys, {}, {key: [1, 4096] for key in keys.values()}) == {keys[b]}
    with pytest.raises(ValueError, match="required shared Hessian inputs differ"):
        stage._write_fit_groups(tmp_path, [((b,), 1, (torch.eye(64), torch.ones(1, 64), 1.))], True)
    space.free -= 1
    with pytest.raises(ValueError, match="insufficient disk"):
        admit(keys, units)
    space.free += 1
    other = "expert.1." + roles[1]
    with pytest.raises(ValueError, match="insufficient disk"):
        admit({a: a, other: other}, {a: units[a], other: units[b]})
    with pytest.raises(ValueError, match="insufficient disk"):
        admit(keys, units | {b: dict(units[b], cols=2048)})
    monkeypatch.setattr(fcntl, "ioctl", unsupported_clone)
    with pytest.raises(ValueError, match="insufficient disk"):
        admit(keys, units)


@pytest.mark.parametrize("process_global", [True, False], ids=["global", "native"])
@pytest.mark.parametrize("queued", [True, False], ids=["queue", "direct"])
def test_overlapping_fit_writes_keep_alignment(tmp_path, monkeypatch, clone_files, process_global, queued):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event
    from unittest.mock import patch
    from torch.utils import serialization

    # Torch 2.11 uses a shared setting. Newer Torch builds use context-local overrides.
    if process_global:
        save = SimpleNamespace(storage_alignment=64, compute_crc32=True)
        monkeypatch.setattr(serialization, "config", SimpleNamespace(
            save=save, load=serialization.config.load,
            patch=lambda key, value: patch.object(save, key.removeprefix("save."), value)))
    save = serialization.config.save
    first_gate, first_done, gates = Event(), Event(), Barrier(4, timeout=60)
    original = stage.write_activation_cache_entry
    shared = {}

    def write_pair(directory, name, *args, **kwargs):
        path = original(directory, name, *args, **kwargs)
        if name.endswith(".gate_proj"):
            if name == "0.gate_proj":
                first_gate.set()
            gates.wait()
            if name != "0.gate_proj":
                assert first_done.wait(60)
        else:
            shared[name] = kwargs["serialized_digest"].shared_bytes
        return path

    def submit(fn, *args):
        job = pool.submit(fn, *args)
        if not jobs:
            job.add_done_callback(lambda _: first_done.set())
            assert first_gate.wait(60)
        jobs.append(job)
        return job

    # Four writers, below 8 MiB in total. Worker zero exits between the other gate and up writes.
    jobs, grams, keys = [], {}, {}
    for i in range(4):
        pair = (f"{i}.gate_proj", f"{i}.up_proj")
        keys.update(zip(pair, pair))
        grams[pair] = stage._FitGram(64)
        grams[pair].accumulate(torch.full((1, 64), float(i + 1)), 1)
    monkeypatch.setattr(stage, "write_activation_cache_entry", write_pair)
    with ThreadPoolExecutor(max_workers=4) as pool:
        monkeypatch.setattr(stage, "ENGINE", SimpleNamespace(width=5, submit=submit))
        if queued:
            writes = stage._FitWrites(tmp_path, keys, SimpleNamespace(check=lambda *a, **k: None), 8 << 20, keys)
            entries, *_ = writes.write_layers((g for g in [grams]), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
        else:
            for pair, gram in grams.items():
                submit(stage._write_fit_groups, tmp_path, [(pair, 1, gram.host_tensors())], True)
            entries = {name: entry for job in jobs for name, entry, *_ in job.result()}
    assert save.storage_alignment == 64
    assert entries.keys() == keys.keys()
    assert shared.keys() == {f"{i}.up_proj" for i in range(4)}
    assert all(size >= 64 * 64 * 4 for size in shared.values())
    for name, entry in entries.items():
        path = tmp_path / entry["path"]
        assert file_sha256hex(path) == entry["sha256"]
        payload = torch.load(path, weights_only=True, mmap=True)
        assert payload["name"] == name and torch.all(payload["hessian"] == (int(name[0]) + 1)**2)


@pytest.fixture
def fit_preflight(tmp_path, monkeypatch):
    header = {}
    monkeypatch.setattr(stage, "read_artifact_header", lambda _: header)
    monkeypatch.setattr(stage, "disk_usage", lambda _: SimpleNamespace(free=1 << 40))

    def admit(shape, grid, rows, cols, *, transpose=False, dtype="I8", block=32, dense_grid=None, **spec):
        config = dict(expert_dtype="mxfp4", weight_block_size=[block, block])
        (tmp_path / "config.json").write_bytes(codec.encoded(dict(text_config=dict(quantization_config=config))))
        name = "experts.0.w1"
        tensor = name + ".weight"
        header[tensor] = dict(dtype=dtype, shape=shape)
        if grid is not None:
            header[name + ".scale"] = dict(dtype="F8_E8M0", shape=grid)
        unit = dict(tensor=tensor, source_tensor=tensor, source_slice=dict(transpose=transpose),
                    rows=rows, cols=cols, group="w13")
        header["dense.weight"] = dict(dtype="F8_E4M3", shape=[256, 384])
        header["dense.scale"] = dict(dtype="F8_E8M0", shape=dense_grid or [256 // block, 384 // block])
        plan = dict(expert_units={name: unit}, source_keys={"dense": "dense.weight"})
        return stage._fit_preflight(tmp_path, plan, [[name, "dense"]], spec, tmp_path)[1]
    return admit


@pytest.mark.parametrize("shape,grid,rows,cols,transpose,dtype,block", [
    ([2304, 2560], [2304, 160], 2304, 5120, False, "I8", 32),
    ([5120, 1152], [5120, 72], 5120, 2304, False, "I8", 128),
    ([2560, 2304], [2560, 144], 4608, 2560, True, "I8", 32),
    ([5120, 1152], [5120, 72], 2304, 5120, True, "U8", 32),
])
def test_fit_preflight_logical_shapes(fit_preflight, shape, grid, rows, cols, transpose, dtype, block):
    shapes = fit_preflight(shape, grid, rows, cols, transpose=transpose, dtype=dtype, block=block)
    assert shapes == {"experts.0.w1": [rows, cols], "dense": [256, 384]}


@pytest.mark.parametrize("width,grid,cols,error", [
    (2560, [2304, 80], 5120, "1x32"),
    (2561, [2304, 160], 5122, "1x32"),
    (2560, None, 2560, "missing checkpoint tensor"),
    (2560, [2304, 160], 2560, "source input width differs"),
])
def test_fit_preflight_invalid_source(fit_preflight, width, grid, cols, error):
    with pytest.raises(ValueError, match=error):
        fit_preflight([2304, width], grid, 2304, cols)


def test_fit_preflight_checks_both_scale_grids(fit_preflight):
    admit = partial(fit_preflight, [5120, 1152], [5120, 72], 2304, 5120, transpose=True)
    with pytest.raises(ValueError, match="transposed scale grid"):
        admit(dense_grid=[12, 8])
    with pytest.raises(ValueError, match="packed I8/U8"):
        admit(dtype="F8_E4M3")


def test_fit_preflight_budget(fit_preflight):
    admit = partial(fit_preflight, [32, 4096], [32, 256], 32, 8192, moe_hessian_eps=0.5)
    assert admit()["experts.0.w1"] == [32, 8192]
    for invalid in (True, None, 0, 36 * 8192**2 - 1):
        with pytest.raises(ValueError, match="moe_hessian_budget_bytes"):
            admit(moe_hessian_budget_bytes=invalid)


@pytest.mark.parametrize("policy", [dict(moe_hessian_eps="default"), dict(moe_hessian_mode="routing_weighted_gate_up")])
def test_fit_preflight_budget_follows_the_default_blend(fit_preflight, policy):
    admit = partial(fit_preflight, [32, 4096], [32, 256], 32, 8192, **policy)
    assert admit()["experts.0.w1"] == [32, 8192]
    with pytest.raises(ValueError, match="moe_hessian_budget_bytes"):
        admit(moe_hessian_budget_bytes=36 * 8192**2 - 1)


def test_fit_preflight_config_must_be_an_object(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "read_artifact_header", lambda _: {})
    (tmp_path / "config.json").write_bytes(b"[]")
    plan = dict(expert_units={}, source_keys={"dense": "dense.weight"})
    with pytest.raises(ValueError, match="invalid checkpoint config.json"):
        stage._fit_preflight(tmp_path, plan, [["dense"]], {}, tmp_path)


def test_fit_disk_admission_requires_clone_support_for_shared_space(tmp_path, monkeypatch, clone_files):
    # Two 64 MiB Grams. Space covers one Gram, the largest temporary file and metadata.
    units = {f"expert.0.{role}_proj": dict(tensor=f"expert.0.{role}_proj.weight", rows=1, cols=4096,
             source_tensor="expert.gate_up_proj", source_slice=dict(transpose=False), expert=0, group="w13")
             for role in ("gate", "up")}
    write(tmp_path, "config.json", b"{}")
    monkeypatch.setattr(stage, "read_artifact_header", lambda _: {"expert.gate_up_proj": dict(dtype="BF16", shape=[1, 2, 4096])})
    monkeypatch.setattr(stage, "disk_usage", lambda _: SimpleNamespace(free=200 << 20))
    admit = partial(stage._fit_preflight, tmp_path, dict(expert_units=units), [list(units)], {}, tmp_path)
    keys, _, _, required = admit()
    assert clone_files
    monkeypatch.setattr(fcntl, "ioctl", unsupported_clone)
    with pytest.raises(ValueError, match="insufficient disk"):
        admit()
    writes = stage._FitWrites(tmp_path, keys, SimpleNamespace(check=lambda *a, **k: None),
                              2 << 20, required)
    gram = stage._FitGram(64)
    gram.accumulate(torch.ones(1, 64), 1)
    with pytest.raises(ValueError, match="required Hessian clone unavailable"):
        writes.write_layers((layer for layer in [{tuple(units): gram}]),
                            SimpleNamespace(require_unchanged=lambda: None), cuda=False)
    assert not (tmp_path / "inputs" / stage.activation_cache_filename("expert.0.up_proj")).exists()


@pytest.mark.parametrize("can_clone", [True, False])
def test_shared_fit_payload_writes_one_gram(tmp_path, monkeypatch, clone_files, can_clone):
    # One CPU worker, less than 32 MiB. Use the 7168:2048 width ratio at one eighth scale.
    gate, up, down = ("expert.0." + role + "_proj" for role in ("gate", "up", "down"))
    x, z = torch.arange(896.).reshape(1, -1), torch.arange(256.).reshape(1, -1)
    groups = [((gate, up), 1, (x.T @ x, x, 895.)), ((down,), 1, (z.T @ z, z, 255.))]
    opened = Path.open
    written = 0

    def meter(path, *args, **kwargs):
        handle = opened(path, *args, **kwargs)
        if path.name.endswith(".pt.tmp"):
            write_bytes = handle.write
            def counted(data):
                nonlocal written
                written += len(data)
                return write_bytes(data)
            handle.write = counted
        return handle

    def io_bytes():
        return next(int(line.split()[1]) for line in Path("/proc/self/io").read_text().splitlines()
                    if line.startswith("write_bytes:"))

    monkeypatch.setattr(Path, "open", meter)
    if not can_clone:
        monkeypatch.setattr(fcntl, "ioctl", unsupported_clone)
    before = io_bytes()
    entries = {k: entry for k, entry, *_ in stage._write_fit_groups(tmp_path, groups)}
    process_writes = io_bytes() - before
    assert len({e["sha256"] for e in entries.values()}) == 3
    for key, rows in ((gate, x), (up, x), (down, z)):
        path = tmp_path / entries[key]["path"]
        assert file_sha256hex(path) == entries[key]["sha256"]
        payload = torch.load(path, weights_only=True)
        assert payload["name"] == key and torch.equal(payload["hessian"], rows.T @ rows)
    logical = sum((tmp_path / entry["path"]).stat().st_size for entry in entries.values())
    print(f"Hessian serializer wrote {written} of {logical} bytes with {clone_files} FICLONE. "
          f"The process wrote {process_writes} bytes.")
    if can_clone:
        assert len(clone_files) == 1
        assert 0.51 < written / logical < 0.53
    else:
        assert written == logical


@pytest.fixture
def zero_route_capture(tmp_path, monkeypatch):
    fit_fixture(tmp_path, monkeypatch, "zero", 2)
    out = tmp_path / "out"
    pact_campaign.main(["capture-hessians", str(tmp_path / "spec.json"), str(out)])
    return out / "hessian_capture.references.json"


def test_zero_routes_at_tessera_publication(zero_route_capture):
    from tessera.compensate import regularize_hessian
    from tessera.errors import GrammarError
    from tessera.export import ActivationSource
    from prismaquant.tessera_reuse_authority import CANONICAL_CAPTURE

    ref = zero_route_capture
    descriptor = campaign_json(ref.read_bytes())
    census = read_pin(ref.parent, descriptor["census"])
    manifest = read_pin(ref.parent, descriptor["canonical_capture"])
    zeros = {f"model.language_model.layers.{layer}.mlp.experts.1.{role}" for layer in range(2)
             for role in ("gate_proj", "up_proj", "down_proj")}
    assert {name for name, count in census["counts"].items() if count == 0} == zeros
    assert manifest["identity"]["unrouted_experts"] == sorted(zeros)
    with stage.cache.open_hessian_reference(ref) as owner:
        assert owner.counts == census["counts"]
        assert set(owner.committed_units()) == set(census["counts"])
        for name in zeros:
            payload = torch.load(ref.parent / manifest["entries"][name]["path"], weights_only=True)
            x, h = stage.cache._validate_tensors(name, payload, census, 2)
            assert x.shape == (0, 2) and x.dtype == torch.float32
            assert not h.view(torch.int32).any() and payload["max_abs"] == 0.0
            assert owner.commitment(name) == descriptor["hessians"][name]
            gram = owner[name]
            assert torch.equal(gram, h)
            assert torch.equal(regularize_hessian(gram, count=owner.counts[name]), 1.025 * torch.eye(2))
        resident = {name: owner[name] for name in owner}

    zero = min(zeros)
    for gram, valid in ((torch.zeros(2, 2), True), (torch.eye(2), False), (-torch.zeros(2, 2), False)):
        activation = ActivationSource.from_capture(ref, canonical_capture=CANONICAL_CAPTURE,
            refit_objective="hessian", ldlq_sigma=None, ldlq_block=2,
            resident_hessians=resident | {zero: gram})
        with activation.hessians:
            if valid:
                assert torch.equal(activation.for_unit(zero + ".weight", 2, "cpu")["refit_metric"], 2 * torch.eye(2))
            else:
                with pytest.raises(GrammarError, match="resident Hessian must contain only"):
                    activation.for_unit(zero + ".weight", 2, "cpu")
    for mapping in (None, resident):
        activation = ActivationSource.from_capture(ref, canonical_capture=CANONICAL_CAPTURE,
            refit_objective="h^1.0", ldlq_sigma=None, ldlq_block=2, resident_hessians=mapping)
        with activation.hessians:
            assert torch.equal(activation.for_unit(zero + ".weight", 2, "cpu")["refit_metric"], torch.ones(2))


def test_subset_reference_keeps_the_full_census(zero_route_capture):
    from tessera.errors import GrammarError
    from tessera.hessian_capture import capture_sha256_from_units

    ref = zero_route_capture
    descriptor = campaign_json(ref.read_bytes())
    counts = descriptor["counts"]
    commitments = {name: item for name, item in descriptor["hessians"].items() if counts[name] > 0}
    digest = capture_sha256_from_units(descriptor["provenance"],
                                       {name: item["sha256"] for name, item in commitments.items()})
    subset = descriptor | dict(hessians=commitments, capture_sha256=digest,
                               rows=[dict(units=sorted(commitments), capture_sha256=digest)])
    path = ref.with_name("subset.references.json")
    assert stage.cache.write_hessian_reference(path, subset) == digest
    with stage.cache.open_hessian_reference(path) as owner:
        assert set(owner) == set(commitments) < set(counts)
        assert owner.counts == counts
    with pytest.raises(GrammarError, match="counts/roster differ"):
        stage.cache.write_hessian_reference(path, subset | dict(counts={k: counts[k] for k in commitments}))


def test_zero_route_count_requires_an_integer(zero_route_capture):
    from tessera.errors import GrammarError

    ref = zero_route_capture
    out = ref.parent
    descriptor = campaign_json(ref.read_bytes())
    census = read_pin(out, descriptor["census"])
    manifest = read_pin(out, descriptor["canonical_capture"])
    zero = manifest["identity"]["unrouted_experts"][0]
    for value in (False, 0.0, -1):
        counts = census["counts"] | {zero: value}
        suffix = type(value).__name__
        bad_census = write(out, "c-" + suffix, codec.encoded(census | dict(counts=counts)))
        identity = manifest["identity"] | dict(census_sha256=bad_census["sha256"])
        bad_manifest = write(out, "m-" + suffix, codec.encoded(manifest | dict(identity=identity)))
        with pytest.raises(GrammarError, match="counts/roster differ"):
            stage.cache.write_hessian_reference(out / "invalid-reference.json", descriptor | dict(
                counts=counts, census=dict(path=str(out / bad_census["path"]), sha256=bad_census["sha256"]),
                canonical_capture=dict(path=str(out / bad_manifest["path"]), sha256=bad_manifest["sha256"])))


@pytest.mark.parametrize("value", [1.0, -0.0], ids=["nonzero", "negative-zero"])
def test_zero_route_refuses_malformed_statistics(tmp_path, monkeypatch, capsys, value):
    from tessera.errors import GrammarError

    fit_fixture(tmp_path, monkeypatch, "zero", 2)
    native = stage._FitGram.host_tensors
    maximum = 0.0

    def malformed(gram):
        h, x, max_abs = native(gram)
        if gram.count == 0:
            h[0, 0] = value
            return h, x, maximum
        return h, x, max_abs

    monkeypatch.setattr(stage._FitGram, "host_tensors", malformed)
    bad = tmp_path / "bad"
    argv = ["capture-hessians", str(tmp_path / "spec.json"), str(bad)]
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(argv)
    assert err.value.code == 2 and "nonzero statistics" in capsys.readouterr().err and not bad.exists()

    # Feed malformed census and tensor values to the independent Tessera checks.
    maximum = 7.0
    monkeypatch.setattr(stage.cache, "require_zero_capture_statistics", lambda *_: None)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(argv)
    assert err.value.code == 2 and "census max_abs must be zero" in capsys.readouterr().err and not bad.exists()
    maximum = 0.0
    pact_campaign.main(argv)
    with stage.cache.open_hessian_reference(bad / "hessian_capture.references.json") as owner:
        zero = next(name for name, count in owner.counts.items() if count == 0)
        with pytest.raises(GrammarError, match="zero-count Hessian commitment"):
            owner.commitment(zero)
        with pytest.raises(GrammarError, match="zero-count Hessian commitment"):
            owner.committed_units()
        with pytest.raises(GrammarError, match="consumed Hessian must contain only"):
            owner[zero]


@pytest.mark.parametrize("model_type, case", [
    ("llama", "stock"), ("qwen3", "stock"), ("lfm2", "stock"),
    ("qwen4_exp", "stock"), ("qwen4_exp", "row_embedding"),
    ("llama", "first_pre"), ("llama", "last_post"), ("llama", "between_layers"),
    ("llama", "class_override"), ("llama", "class_call"), ("llama", "descendant_hook"),
])
def test_native_layer_replay_matches_full_forward(model_type, case, tmp_path, monkeypatch):
    from contextlib import ExitStack
    from functools import wraps
    from inspect import unwrap
    import sys
    from unittest.mock import patch
    from transformers import AutoConfig, AutoModelForCausalLM
    from prismaquant.model_runtime import genuine_weight_initialization

    options = (dict(layer_types=["conv", "full_attention"], block_ff_dim=32)
               if model_type == "lfm2" else dict(intermediate_size=32, head_dim=8))
    options.update(vocab_size=32, hidden_size=16, num_attention_heads=2,
                   num_key_value_heads=1, num_hidden_layers=2)
    fit = torch.tensor([[0, 2, 1], [3, 0, 1]])
    with torch.random.fork_rng(), genuine_weight_initialization():
        torch.manual_seed(123 if model_type == "qwen4_exp" else 164)
        if model_type == "qwen3":
            from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
            from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

            model = Qwen3ForCausalLM(Qwen3Config(**options)).eval()
        elif model_type == "qwen4_exp":
            from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

            del options["intermediate_size"]
            options["vocab_size"] = 64
            config = Qwen4ExpTextConfig(**options, hc_count=4, hc_lowrank=4,
                moe_intermediate_size=12, shared_expert_intermediate_size=20, num_experts=8,
                num_experts_per_tok=2, layer_types=["linear_attention", "full_attention"],
                linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
                linear_num_key_heads=2, linear_num_value_heads=2, indexer_n_heads=2,
                indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
                ple_layer_ids=[1], ngram_size=2, heads_per_ngram=2, ngram_vocab_size_base=29,
                make_ngram_vocab_size_divisible_by=2, eos_token_id=2, rope_parameters=dict(
                    rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
                attn_implementation="eager", experts_implementation="eager")
            model = Qwen4ExpForCausalLM(config).eval().to(torch.bfloat16)
            model.requires_grad_(False)
            fit = torch.randint(0, 64, (4, 11))
            if case == "row_embedding":
                from prismaquant.row_embedding import RowEmbedding

                ple = model.model.layers[0].ple.ple_embedding
                weight = ple.ngram_embedding.weight.detach()
                path = tmp_path / "table.safetensors"
                path.write_bytes(save({"embedding": weight}))
                ple.ngram_embedding = RowEmbedding(weight.shape, [(path, "embedding")],
                                                     device="cpu", dtype=weight.dtype)
        else:
            model = AutoModelForCausalLM.from_config(AutoConfig.for_model(model_type, **options)).eval()
    config = model.config
    roster = {i: [({f"projection{i}": layer.mlp.shared_expert.gate_proj if model_type == "qwen4_exp"
                    else layer.self_attn.q_proj if hasattr(layer, "self_attn")
                    else layer.conv.in_proj}, None)] for i, layer in enumerate(model.model.layers)}
    shift = torch.linspace(-0.1, 0.1, config.hidden_size)
    state = []
    if case == "first_pre":
        model.model.layers[0].register_forward_pre_hook(lambda _, args: (args[0] + shift, *args[1:]))
    if case == "last_post":
        model.model.layers[-1].register_forward_hook(lambda _, args, output: output + shift)
    if case in ("class_override", "class_call"):
        body = type(model.model)
        method = "forward" if case == "class_override" else "__call__"
        native = getattr(body, method)

        @wraps(native)
        def shifted_forward(self, *args, **kwargs):
            with self.layers[1].register_forward_pre_hook(lambda _, inputs: (inputs[0] + shift, *inputs[1:])):
                return native(self, *args, **kwargs)

        monkeypatch.setattr(body, method, shifted_forward)
    if case == "descendant_hook":
        def scale_rows(_, args):
            state.append(len(state) + 1)
            return (args[0] * (1 + state[-1] / 4),)

        for layer in model.model.layers:
            layer.mlp.down_proj.register_forward_pre_hook(scale_rows)
    if case == "between_layers":
        class Wrapper(torch.nn.Module):
            def forward(self, input_ids, use_cache):
                x = self.model.embed_tokens(input_ids)
                x = self.model.layers[0](x)
                return self.lm_head(self.model.layers[1](x + shift))

        with torch.random.fork_rng():
            torch.manual_seed(165)
            wrapper = Wrapper()
            wrapper.config = config
            wrapper.lm_head = model.lm_head
            wrapper.model = torch.nn.Module()
            wrapper.model.embed_tokens = model.model.embed_tokens
            wrapper.model.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(2)])
        model, roster = wrapper.eval(), {}
    roster["lm_head"] = [({"lm_head": model.lm_head}, None)]
    guard = SimpleNamespace(check=lambda *_, **__: None)
    projections = {key: module for blocks in roster.values() for group, _ in blocks for key, module in group.items()}
    rows = {key: [] for key in projections}
    with torch.no_grad(), ExitStack() as stack:
        for key, module in projections.items():
            stack.enter_context(module.register_forward_pre_hook(
                lambda _, args, key=key: rows[key].append(args[0].reshape(-1, args[0].shape[-1]).float().clone())))
        for ids in fit:
            model(input_ids=ids[None], use_cache=False)
    state.clear()
    stock = case in ("stock", "row_embedding")
    head = model.lm_head
    head_forward = unwrap(type(head).forward).__code__
    codes = {id(layer): unwrap(type(layer).forward).__code__ for layer in model.model.layers}
    calls = dict.fromkeys(codes, 0)

    def count_calls(frame, event, _):
        if event == "call":
            module = frame.f_locals.get("self")
            assert module is not head or frame.f_code is not head_forward, "decoder replay called lm_head"
            if frame.f_code is codes.get(layer := id(module)):
                calls[layer] += 1

    with patch.object(stage, "_fit_chunk", wraps=stage._fit_chunk) as chunks:
        previous = sys.getprofile()
        try:
            sys.setprofile(count_calls if stock else previous)
            # The stateful hook needs all observations from the same forward.
            layers = stage._fit_layers(model, None, fit, roster, {}, 2, guard, len(roster))
            capture = {key: gram for layer in layers for key, gram in layer.items()}
        finally:
            sys.setprofile(previous)
    assert bool(chunks.call_args_list) and all(
        (call.kwargs.get("forwards") is not None) == stock for call in chunks.call_args_list)
    if stock:
        assert list(calls.values()) == [len(fit)] * len(codes)
    if case == "descendant_hook":
        assert state == [1, 2, 3, 4]
    assert capture.keys() == {(key,) for key in projections}
    for (key,), gram in capture.items():
        assert gram.count == fit.numel()
        h, x, maximum = gram.host_tensors()
        expected = torch.cat(rows[key])
        assert torch.equal(x, expected[:2]) and maximum == float(expected.abs().max())
        assert torch.equal(h.view(torch.int32), sum(row.T @ row for row in rows[key]).view(torch.int32))


def test_qwen4_packed_gram_matches_projection_tap():
    from prismaquant.pact_campaign_probe import _packed_forward_tap

    class Experts(TinyPackedStack):
        num_experts = 2
        act_fn = staticmethod(torch.nn.functional.silu)

        def forward(self, hidden, ids, weights):
            output = torch.zeros_like(hidden)
            for expert in range(self.num_experts):
                position, token = torch.where(ids.T == expert)
                gate, up = torch.nn.functional.linear(hidden[token], self.gate_up_proj[expert]).chunk(2, dim=-1)
                out = torch.nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert])
                output.index_add_(0, token, out * weights[token, position, None])
            return output

    with torch.random.fork_rng():
        torch.manual_seed(123)
        stack = Experts().to(torch.bfloat16)
        stack.gate_up_proj = torch.nn.Parameter(torch.randn(2, 32, 16, dtype=torch.bfloat16))
        stack.down_proj = torch.nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16))
        rows = torch.randn(4, 11, 16, dtype=torch.bfloat16)
    ids = torch.tensor([0, 1]).repeat(4, 11, 1)
    weights = torch.tensor([0.375, 0.625], dtype=torch.bfloat16).expand(11, 2)
    groups = {parent: {i: tuple(f"{i}.{name}" for name in names) for i in range(2)}
              for parent, names in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",)))}
    actual = {names: stage._FitGram(16) for experts in groups.values() for names in experts.values()}
    reference = {}
    def observe(names, x, _weights, _out):
        reference.setdefault(names, stage._FitGram()).accumulate(x, 2)
    with torch.no_grad():
        windows = []
        for x, route_ids in zip(rows, ids, strict=True):
            routes = partial(lambda ids: (ids, weights), route_ids)
            with _packed_forward_tap(stack, groups, observe, routes):
                expected = stack(x, route_ids, weights)
            windows.append((routes, x, route_ids, expected))
        direct = stage._PackedFitRows(stack, groups, ids, actual, 2)
        from unittest.mock import patch
        with patch.object(stage, "patch", side_effect=AssertionError("patched F.linear")):
            for routes, x, route_ids, expected in windows:
                assert torch.equal(direct(routes, x, route_ids, weights), expected)
    assert actual.keys() == reference.keys()
    for key, gram in actual.items():
        assert gram.count == reference[key].count == 44
        h, x, maximum = gram.host_tensors()
        old_h, old_x, old_maximum = reference[key].host_tensors()
        assert torch.equal(x, old_x) and maximum == old_maximum
        assert torch.equal(h.view(torch.int32), old_h.view(torch.int32))


@pytest.mark.parametrize("case", ["bypass", "repeat", "width", "cpu", "split", "denied", "wrapper"])
def test_fit_head_handoff_and_admission(monkeypatch, case):
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng():
        torch.manual_seed(4)
        model = LlamaForCausalLM(LlamaConfig(hidden_size=128, intermediate_size=192, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, vocab_size=16)).eval()
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    width = 128
    if case in {"bypass", "repeat"}:
        def forward(input_ids, use_cache):
            x = model.model(input_ids=input_ids, use_cache=use_cache).last_hidden_state
            return x if case == "bypass" else model.lm_head(x) + model.lm_head(x)
        monkeypatch.setattr(model, "forward", forward)
    if case == "width":
        monkeypatch.setattr(model, "lm_head", torch.nn.Linear(width + 1, 16, bias=False))
    if case == "wrapper":
        wrapper = torch.nn.Module()
        wrapper.config, wrapper.lm_head, wrapper.forward = model.config, model.lm_head, model.forward
    else:
        wrapper = model
    roster = {"lm_head": [({"lm_head": model.lm_head}, None)]}
    admitted = []
    fallback = case in {"bypass", "repeat", "wrapper"}
    assert (stage._replay_layers(wrapper) is None) == fallback
    reservation = "before fit Hessian pass" if fallback else "before fit head Hessian"
    def check(label, *, reserve_bytes=0, reserve_device_bytes=0):
        if label == reservation:
            if case == "denied":
                raise ValueError("head admission denied")
            admitted.append((reserve_bytes, reserve_device_bytes))
    check.separates_cpu_and_device_reservations = case == "split"
    capture_head = stage._FitGram.capture_head
    def observe_head(gram, *args, **kwargs):
        assert admitted
        return capture_head(gram, *args, **kwargs)
    monkeypatch.setattr(stage._FitGram, "capture_head", observe_head)
    result = stage._fit_layers(wrapper, None, ids, roster, {}, 2, SimpleNamespace(check=check), 1)
    if case in {"bypass", "repeat", "width", "denied"}:
        reason = {"bypass": "visit lm_head once", "repeat": "visit lm_head once",
                  "width": "input width differs", "denied": "head admission denied"}[case]
        with pytest.raises(ValueError, match=reason):
            list(result)
    else:
        *_, head = list(result)
        gram = head[("lm_head",)]
        assert gram.count == ids.numel() and gram.hessian.nbytes == width**2 * 4
        if case == "split":
            assert admitted[0][0] >= 4 * 2 * width and admitted[0][1] >= 4 * (2 * width**2 + width * 3)
        else:
            assert admitted[0][0] >= 4 * (2 * width**2 + width * 5) and admitted[0][1] == 0


@pytest.mark.parametrize("fail", [False, True])
def test_fit_writer_checks_completed_future_before_next_layer(tmp_path, monkeypatch, fail):
    written, visited = [], []
    def submit(fn, *args):
        result = Future()
        if fail:
            result.set_exception(OSError("writer stopped"))
        else:
            result.set_result(fn(*args))
        return result

    def release(path, *, expected_stat, durable):
        assert path.stat() == expected_stat and not durable
        written.append(path.name)

    def layers():
        for key in ("a", "b"):
            visited.append(key)
            gram = stage._FitGram(512)
            for _ in range(2):
                gram.accumulate(torch.ones(256, 512), 512)
            yield {(key,): gram}

    def check(label, reserve_bytes=0):
        if label == "before fit Hessian writes":
            assert reserve_bytes >= 2 * 512**2 * 4 + stage.FINITE_SCRATCH_BYTES

    monkeypatch.setattr(stage, "ENGINE", SimpleNamespace(width=2, submit=submit))
    monkeypatch.setattr(stage, "release_activation_cache_file_pages", release)
    writes = stage._FitWrites(tmp_path, dict(a="a", b="b"), SimpleNamespace(check=check), (5 << 20) + 16384)
    run = partial(writes.write_layers, layers(), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
    if fail:
        with pytest.raises(OSError, match="writer stopped"):
            run()
        assert visited == ["a"] and not written
    else:
        entries, counts, _, _, _ = run()
        assert visited == ["a", "b"] and written == ["a.pt", "b.pt"]
        assert entries.keys() == counts.keys() == {"a", "b"} and set(counts.values()) == {512}


def test_fit_publish_syncs_destination_parent(tmp_path, monkeypatch):
    fit_fixture(tmp_path, monkeypatch, "", 1)
    out = tmp_path / "out"
    trace = []
    sync_capture, rename, fsync = stage._sync_capture, Path.rename, os.fsync
    def sync_stage(path):
        sync_capture(path)
        trace.append("staged")
    def publish(path, target):
        result = rename(path, target)
        if target == out:
            trace.append("renamed")
        return result
    def sync(fd):
        fsync(fd)
        if os.path.samestat(os.fstat(fd), tmp_path.stat()):
            trace.append("parent synced")
    monkeypatch.setattr(stage, "_sync_capture", sync_stage)
    monkeypatch.setattr(Path, "rename", publish)
    monkeypatch.setattr(os, "fsync", sync)
    pact_campaign.main(["capture-hessians", str(tmp_path / "spec.json"), str(out)])
    assert trace == ["staged", "renamed", "parent synced"]


def test_row_lookup_workspace_sums_table_payloads_and_paired_scales():
    """One CPU, under 1 MiB. The tables have metadata only."""
    from prismaquant.row_embedding import RowEmbedding

    class Table(RowEmbedding):
        def __init__(self, source):
            torch.nn.Module.__init__(self)
            self.num_embeddings, self.embedding_dim = 384_000_000, 256
            self.parts = [None]
            self.source_dtype = source
            self.weight = torch.empty(0, dtype=torch.bfloat16)

    plain = Table(torch.bfloat16)
    plain.heads_per_ngram, plain.ngram_size = 2, 3
    scaled = Table(torch.float8_e4m3fn)
    scaled.scale_cols, scaled.scale_dtype = 8, torch.float8_e8m0fnu
    config = SimpleNamespace(engram_n_heads=4, engram_max_ngram_size=2, engram_head_dim=256)
    size = partial(stage._row_lookup_workspace_bytes, text_config=config, seq_len=2)
    # Twelve BF16 rows. The scaled table reads sixteen 264-byte rows with eight scales each.
    assert size(plain) == (9760, 12384)
    assert size(scaled) == (8960, 16640)
    tables = torch.nn.ModuleList([plain, scaled])
    assert size(tables) == (18720, 29024)
    scaled.lookup_fanout = 3
    assert size(tables) == (13280, 18624)


def test_fit_chunk_reserves_row_embedding_cpu_lookup_workspace(tmp_path, monkeypatch):
    import sys
    from prismaquant import row_embedding
    from prismaquant.row_embedding import RowEmbedding

    shard = tmp_path / "ngram.safetensors"
    table = torch.arange(2048 * 128, dtype=torch.bfloat16).reshape(2048, 128)
    shard.write_bytes(save({"ngram.shard_0.weight": table}))
    cfg = SimpleNamespace(text_config=SimpleNamespace(
        vocab_size=32, hidden_size=2048, ple_embed_dim=2048, heads_per_ngram=8, ngram_size=3,
    ))

    class _BaselineHeadTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config, self.lm_head = cfg, torch.nn.Linear(2048, 32, bias=False)

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.lm_head(torch.zeros((*input_ids.shape, 2048))))

    class _Qwen4HeadTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config, self.calls = cfg, 0
            self.ngram = RowEmbedding((2048, 128), [(shard, "ngram.shard_0.weight")], device="cpu", dtype=torch.bfloat16)
            self.lm_head = torch.nn.Linear(2048, 32, bias=False)

        def forward(self, input_ids, use_cache=False):
            self.calls += 1
            # Spaced even row IDs (0, 2, ..., 2046) force 1,024 separate scattered pread spans.
            ids = ((input_ids.reshape(-1, 1) * 16 + torch.arange(16, dtype=torch.long)) * 2).reshape(*input_ids.shape, 16)
            return SimpleNamespace(logits=self.lm_head(self.ngram(ids).reshape(*input_ids.shape, 2048).float()))

    class _SimulatedCudaFit:
        is_cuda = True
        def __init__(self, tensor):
            self._t, self.shape = tensor, tensor.shape
        def __iter__(self):
            return iter(self._t)
        def __getitem__(self, rows):
            return self._t[rows]

    def run_recording(model, fit_obj):
        recorded = []
        def check(label, *, reserve_bytes=0, reserve_device_bytes=0):
            recorded.append((label, reserve_bytes, reserve_device_bytes))
        check.separates_cpu_and_device_reservations = True
        return stage._fit_chunk(model, fit_obj, [[({"lm_head": model.lm_head}, None)]], {}, 1, SimpleNamespace(check=check)), recorded

    pread_calls, real_pread = [], row_embedding._pread_into
    monkeypatch.setattr(row_embedding, "_pread_into",
                        lambda fd, buf, off: (pread_calls.append((len(buf), off)), real_pread(fd, buf, off))[1])

    fit = _SimulatedCudaFit(torch.arange(64, dtype=torch.long).reshape(1, 64))
    _, base_recorded = run_recording(_BaselineHeadTeacher(), fit)
    assert len(base_recorded) == 1
    _, base_cpu, base_device = base_recorded[0]
    assert base_cpu == 4 * 2048 * 1

    teacher = _Qwen4HeadTeacher()
    grams, row_recorded = run_recording(teacher, fit)
    assert ("lm_head",) in grams and grams[("lm_head",)].count == 64 and teacher.calls == 1
    assert len(pread_calls) == 1024 and len(row_recorded) == 1
    label, row_cpu, row_device = row_recorded[0]
    assert label == "before fit Hessian pass"

    ids_count = 64 * 3 * 8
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

    # Repeated-row table (num_embeddings=2): exact torch.unique sort + host unique-index peak.
    small_shard = tmp_path / "ngram_small.safetensors"
    small_shard.write_bytes(save({"ngram.shard_0.weight": table[:2].contiguous()}))
    small_teacher = _Qwen4HeadTeacher()
    small_teacher.ngram = RowEmbedding((2, 128), [(small_shard, "ngram.shard_0.weight")], device="cpu", dtype=torch.bfloat16)
    small_teacher.forward = lambda input_ids, use_cache=False: SimpleNamespace(logits=small_teacher.lm_head(
        small_teacher.ngram((input_ids.reshape(-1, 1) % 2).expand(-1, 16).reshape(*input_ids.shape, 16)
                            ).reshape(*input_ids.shape, 2048).float()
    ))
    _, small_recorded = run_recording(small_teacher, fit)
    _, small_cpu, small_device = small_recorded[0]
    assert small_cpu - base_cpu == 5 * ids_count * 8 + 2 * 8
    assert small_device - base_device == (2 + ids_count) * 128 * 2 + ids_count * 8

    def refuse_tight_cpu(label, *, reserve_bytes=0, reserve_device_bytes=0):
        if reserve_bytes >= base_cpu + expected_cpu_tensors + measured_span_bytes:
            raise RuntimeError("capture CPU memory refusal")

    refuse_tight_cpu.separates_cpu_and_device_reservations = True
    teacher.calls = 0
    with pytest.raises(RuntimeError, match="capture CPU memory refusal"):
        stage._fit_chunk(teacher, fit, [[({"lm_head": teacher.lm_head}, None)]], {}, 1, SimpleNamespace(check=refuse_tight_cpu))
    assert teacher.calls == 0


@pytest.mark.parametrize("mode", [
    "stock", "stock_grouped", "reordered", "named_batched", "named_grouped",
    "eager_registry", "custom_batched_registry", "direct_bypass",
])
def test_batched_packed_fallback_tracks_matrix_row_order_and_fails_closed(mode):
    from contextlib import ExitStack
    from unittest.mock import patch
    from transformers.integrations import moe
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.model_runtime import genuine_weight_initialization

    backend = (
        "grouped_mm" if mode in {"named_grouped", "stock_grouped"}
        else ("eager" if mode == "eager_registry" else "batched_mm")
    )
    cfg = Qwen4ExpTextConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=2, hc_count=4, hc_lowrank=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=20, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, num_experts=8,
        num_experts_per_tok=4, layer_types=["linear_attention", "full_attention"],
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
        indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2, heads_per_ngram=2,
        ngram_vocab_size_base=29, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
        attn_implementation="eager", experts_implementation=backend,
    )
    with torch.random.fork_rng(), genuine_weight_initialization():
        torch.manual_seed(123)
        model = Qwen4ExpForCausalLM(cfg).eval().to(torch.bfloat16).requires_grad_(False)
        fit = torch.randint(0, 64, (4, 11))
    stacks = {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}
    last = stacks[1]
    native = last.forward

    def reordered(x, ids, weights):
        return native(x.flip([0]), ids.flip([0]), weights.flip([0])).flip([0])

    def named(x, ids, weights):
        return native(hidden_states=x, top_k_index=ids, top_k_weights=weights)

    def direct_bypass(x, ids, weights):
        flat = ids.reshape(-1)
        x_rep = x.repeat_interleave(ids.size(-1), dim=0)
        gu = moe._batched_linear(x_rep, last.gate_up_proj[flat])
        gate, up = gu.chunk(2, dim=-1)
        out = moe._batched_linear(last.act_fn(gate) * up, last.down_proj[flat])
        return (out.view(*ids.shape, -1) * weights.unsqueeze(-1)).sum(dim=1).to(x.dtype)

    override = {"reordered": reordered, "named_batched": named, "named_grouped": named,
                "direct_bypass": direct_bypass}.get(mode)
    guard = SimpleNamespace(check=lambda *_, **__: None)
    roster = {1: [({}, (last, {"down_proj": {e: (str(e),) for e in range(8)}}))],
              "head": [({"lm_head": model.lm_head}, None)]}
    with ExitStack() as scope:
        if override is not None:
            scope.enter_context(patch.object(last, "forward", override))
        if mode == "eager_registry":
            moe.ALL_EXPERTS_FUNCTIONS["eager"] = moe.batched_mm_experts_forward
            scope.callback(moe.ALL_EXPERTS_FUNCTIONS.__delitem__, "eager")
        if mode == "custom_batched_registry":
            orig_batched = moe.ALL_EXPERTS_FUNCTIONS["batched_mm"]
            def custom_reordered(self, hidden_states, top_k_index, top_k_weights):
                return orig_batched(self, hidden_states.flip([0]), top_k_index.flip([0]), top_k_weights.flip([0])).flip([0])
            moe.ALL_EXPERTS_FUNCTIONS["batched_mm"] = custom_reordered
            scope.callback(moe.ALL_EXPERTS_FUNCTIONS.__setitem__, "batched_mm", orig_batched)
        routes = probe.capture_routes(model, stacks, {"fit": fit})
        traces = {s: tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights"))
                  for i, s in stacks.items()}
        if mode == "direct_bypass":
            with pytest.raises(ValueError, match="cannot establish batched_mm expert row ownership"):
                list(stage._fit_layers(model, None, fit, roster, traces, 2, guard, 2))
            return
        if mode == "custom_batched_registry":
            assert stage._replay_layers(model) is None
            with pytest.raises(ValueError, match="unsupported experts implementation"):
                list(stage._fit_layers(model, None, fit, roster, traces, 2, guard, 2))
            return
        replay_expected = mode in {"stock", "stock_grouped", "eager_registry"}
        assert (stage._replay_layers(model) is not None) == replay_expected
        rows = [[] for _ in range(8)]
        head_rows = []
        if mode in {"named_grouped", "stock_grouped"}:
            linear = moe._grouped_linear

            def observe(x, weight, ends, **kw):
                if weight is last.down_proj:
                    bounds = [0, *ends.tolist()]
                    for e in range(8):
                        rows[e].append(x[bounds[e]:bounds[e + 1]].detach().float().clone())
                return linear(x, weight, ends, **kw)
            op = "_grouped_linear"
        else:
            linear = moe._batched_linear

            def observe(x, weight, **kw):
                if weight.shape[1:] == last.down_proj.shape[1:]:
                    match = (weight[:, None, :, :] == last.down_proj[None, :, :, :]).flatten(2).all(-1)
                    if match.any():
                        assert match.sum(1).eq(1).all()
                        for e in range(8):
                            rows[e].append(x[match[:, e]].detach().float().clone())
                return linear(x, weight, **kw)
            op = "_batched_linear"

        with (torch.no_grad(), patch.object(moe, op, observe),
              model.lm_head.register_forward_pre_hook(
                  lambda _, args: head_rows.append(args[0].reshape(-1, args[0].shape[-1]).float().clone()))):
            for seq in fit:
                model(input_ids=seq[None], use_cache=False)
        with patch.object(stage, "_fit_chunk", wraps=stage._fit_chunk) as chunks:
            actual = {key: v for batch in stage._fit_layers(model, None, fit, roster, traces, 2, guard, 2)
                      for key, v in batch.items()}
        assert bool(chunks.call_args_list) and all(
            (call.kwargs.get("forwards") is not None) == replay_expected for call in chunks.call_args_list)
        expected_head = sum(r.T @ r for r in head_rows)
        assert torch.equal(actual[("lm_head",)].hessian.view(torch.int32), expected_head.view(torch.int32))
        for e in range(8):
            expected = sum((x.T @ x for x in rows[e]), torch.zeros(32, 32))
            assert actual[(str(e),)].count == sum(len(x) for x in rows[e])
            assert torch.equal(actual[(str(e),)].hessian.view(torch.int32), expected.view(torch.int32))


def test_stock_replay_accepts_installed_kernels_decorator_and_rejects_untrusted(tmp_path, monkeypatch):
    from contextlib import ExitStack
    import importlib.util
    import sys
    from types import ModuleType
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = LlamaForCausalLM(LlamaConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
        )).eval()
    fit = torch.tensor([[1, 2, 3], [4, 5, 6]])
    guard = SimpleNamespace(check=lambda *_, **__: None)
    roster = {i: [({f"q{i}": layer.self_attn.q_proj}, None)] for i, layer in enumerate(model.model.layers)}
    roster["lm_head"] = [({"lm_head": model.lm_head}, None)]
    layer_cls = type(model.model.layers[0])
    orig_forward = layer_cls.forward

    def load_decorator(pkg_dir, mod_name):
        pkg_dir.mkdir(parents=True, exist_ok=True)
        src = pkg_dir / "layer.py"
        src.write_text(
            "from functools import wraps\n"
            "def decorate(fn):\n"
            "    @wraps(fn)\n"
            "    def new_forward(self, *args, **kwargs):\n"
            "        return fn(self, *args, **kwargs)\n"
            "    return new_forward\n"
        )
        spec = importlib.util.spec_from_file_location(mod_name, src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return src, mod.decorate

    kernels_dir = tmp_path / "fake_kernels"
    kernels_src, kernels_decorate = load_decorator(kernels_dir, "_fake_kernels_layer")
    untrusted_dir = tmp_path / "untrusted"
    _, untrusted_decorate = load_decorator(untrusted_dir, "_untrusted_layer")

    fake_pkg = ModuleType("kernels")
    fake_pkg.__path__ = [str(kernels_dir)]

    # Untrusted decorator outside kernels.__path__ fails closed.
    monkeypatch.setattr(layer_cls, "forward", untrusted_decorate(orig_forward))
    monkeypatch.setitem(sys.modules, "kernels", fake_pkg)
    assert stage._replay_layers(model) is None

    # Installed kernels decorator wrapping stock transformers forward is accepted and bit-exact.
    monkeypatch.setattr(layer_cls, "forward", kernels_decorate(orig_forward))
    assert stage._replay_layers(model) is not None
    expected_rows = {f"q{i}": [] for i in range(2)}
    expected_rows["lm_head"] = []
    with torch.no_grad(), ExitStack() as scope:
        for i, layer in enumerate(model.model.layers):
            scope.enter_context(layer.self_attn.q_proj.register_forward_pre_hook(
                lambda _, args, k=f"q{i}": expected_rows[k].append(args[0].reshape(-1, args[0].shape[-1]).float().clone())))
        scope.enter_context(model.lm_head.register_forward_pre_hook(
            lambda _, args: expected_rows["lm_head"].append(args[0].reshape(-1, args[0].shape[-1]).float().clone())))
        for seq in fit:
            model(input_ids=seq[None], use_cache=False)
    actual = {k: v for batch in stage._fit_layers(model, None, fit, roster, {}, 2, guard, 2) for k, v in batch.items()}
    for key, rows in expected_rows.items():
        expected_h = sum(r.T @ r for r in rows)
        assert torch.equal(actual[(key,)].hessian.view(torch.int32), expected_h.view(torch.int32))

    # Removing kernels from sys.modules fails closed.
    monkeypatch.delitem(sys.modules, "kernels")
    assert stage._replay_layers(model) is None

    # Modifying kernels source on disk after decoration fails closed.
    monkeypatch.setitem(sys.modules, "kernels", fake_pkg)
    kernels_src.write_text("# modified after import\n")
    assert stage._replay_layers(model) is None

    # Monkeypatching moe.grouped_mm_experts_forward itself (non-stock code) fails closed.
    from transformers.integrations import moe
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    q4_cfg = Qwen4ExpTextConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=1, hc_count=4, hc_lowrank=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=20, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, num_experts=4,
        num_experts_per_tok=2, layer_types=["full_attention"],
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
        indexer_compress_ratio=2, ple_layer_ids=[], ngram_size=2, heads_per_ngram=2,
        ngram_vocab_size_base=29, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
        attn_implementation="eager", experts_implementation="grouped_mm",
    )
    q4 = Qwen4ExpForCausalLM(q4_cfg).eval()
    assert stage._replay_layers(q4) is not None
    orig_grouped = moe.grouped_mm_experts_forward
    def patched_grouped(*args, **kwargs):
        return orig_grouped(*args, **kwargs)
    monkeypatch.setattr(moe, "grouped_mm_experts_forward", patched_grouped)
    monkeypatch.setitem(moe.ALL_EXPERTS_FUNCTIONS, "grouped_mm", patched_grouped)
    assert stage._replay_layers(q4) is None

    # GradientCheckpointingLayer inheriting torch.nn.Module.__call__ (transformers >=5.26) is accepted,
    # while a monkeypatched __call__ fails closed.
    from transformers.modeling_layers import GradientCheckpointingLayer
    monkeypatch.undo()
    monkeypatch.setattr(GradientCheckpointingLayer, "__call__", torch.nn.Module.__call__)
    assert stage._replay_layers(model) is not None
    def custom_gcl_call(self, *args, **kwargs):
        return torch.nn.Module.__call__(self, *args, **kwargs)
    monkeypatch.setattr(GradientCheckpointingLayer, "__call__", custom_gcl_call)
    assert stage._replay_layers(model) is None


@pytest.fixture
def grouped_qwen4_draw():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    from prismaquant import grouped_experts
    from prismaquant.model_runtime import genuine_weight_initialization

    cfg = Qwen4ExpTextConfig(
        vocab_size=64, hidden_size=16, num_hidden_layers=2, hc_count=4, hc_lowrank=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=20, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, num_experts=8,
        num_experts_per_tok=4, layer_types=["linear_attention", "full_attention"],
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
        indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2, heads_per_ngram=2,
        ngram_vocab_size_base=29, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
        attn_implementation="eager", experts_implementation="eager")
    with torch.random.fork_rng(), genuine_weight_initialization():
        torch.manual_seed(123)
        model = grouped_experts.use(Qwen4ExpForCausalLM(cfg).eval().requires_grad_(False))
        fit = torch.randint(0, 64, (5, 11))
    return model, fit


def test_batched_fit_hessians_with_grouped_experts_match_one_sequence_per_forward(grouped_qwen4_draw):
    from prismaquant import grouped_experts
    from prismaquant.pact_campaign_probe import capture_routes

    model, fit = grouped_qwen4_draw
    stacks = {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}
    assert stage._replay_layers(model) is not None, "the registered grouped block replays layer by layer"
    from transformers.integrations import moe
    moe.ALL_EXPERTS_FUNCTIONS[grouped_experts.IMPLEMENTATION] = moe.grouped_mm_experts_forward
    try:  # a grouped stack replays only through the registered block, never a stock callable under its name
        assert stage._replay_layers(model) is None
    finally:
        moe.ALL_EXPERTS_FUNCTIONS[grouped_experts.IMPLEMENTATION] = grouped_experts._experts_forward
    charged = {}

    def grams(batch, *, width=2, routed=None, corrupt=None):
        def check(label, reserve_bytes=0, **_):
            charged[batch, label] = max(charged.get((batch, label), 0), reserve_bytes)
        guard = SimpleNamespace(check=check)
        routes = capture_routes(model, stacks, {"fit": fit}, batch=batch)
        traces = {s: tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights")) for i, s in stacks.items()}
        roster = {i: [({f"shared{i}": layer.mlp.shared_expert.gate_proj},
                       (layer.mlp.experts, {"down_proj": {e: (f"{i}.{e}",) for e in range(8)}}))]
                  for i, layer in enumerate(model.model.layers)}
        roster["head"] = [({"lm_head": model.lm_head}, None)]
        if corrupt is not None:
            traces[stacks[1]][corrupt][0, 0, 0] += 1
        return {k: v for chunk in stage._fit_layers(model, None, fit, roster, traces, 2, guard, width, batch=batch, routed=routed)
                for k, v in chunk.items()}

    one = grams(1)
    for batch in (2, 5):  # 5 sequences at batch 2 visit the head 3 times
        got = grams(batch)
        assert got.keys() == one.keys()
        for key, gram in one.items():
            assert got[key].count == gram.count
            torch.testing.assert_close(got[key].host_tensors()[0], gram.host_tensors()[0], rtol=1e-5, atol=1e-6)
    # A forward's token workspaces grow with its batch.
    for label in ("before fit Hessian pass", "before fit head Hessian"):
        assert charged[1, label] < charged[2, label] < charged[5, label], label
    with model.register_forward_hook(lambda *_: None):
        assert stage._replay_layers(model) is None
        fallback = grams(1, routed=SimpleNamespace())
        assert fallback.keys() == one.keys()
        for key, gram in one.items():
            assert torch.equal(fallback[key].host_tensors()[0], gram.host_tensors()[0])
        for index, reason in enumerate(("routes differ", "weights differ")):
            with pytest.raises(ValueError, match=reason):
                grams(1, width=1, corrupt=index)


def test_mtp_jobs_require_mtp_plan_and_emit_container_rows(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_jobs
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    model = tmp_path / "model"; model.mkdir()
    topo = write(tmp_path, "topology.json", codec.encoded(dict(blocks=[], fixed_wire_manifest={})))
    img = "192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:" + "a" * 64
    base_plan = dict(topology_sha256=topo["sha256"], model=str(model), tensor_parallel=1,
                     shared_files={}, stacks={}, environment=dict(capture=dict(image=img), serving=dict(image=img)))
    pin_doc = load_tessera_serving_runtime_pin()
    fake_mount = dict(source=str(tmp_path / "tessera"), target="/tessera-producer", readonly=True)
    monkeypatch.setattr(pact_campaign_jobs, "pact_tessera_mount", lambda *a, **k: fake_mount)
    monkeypatch.setattr(pact_campaign_jobs, "require_plan_serving_image", lambda *a, **k: None)
    monkeypatch.setattr("prismaquant.flux_jobs._source_identity", lambda r: dict(checkout=str(r), commit="b" * 40, tree="c" * 40))
    monkeypatch.setattr("prismaquant.tessera_serving_runtime_pin.require_exact_tessera_runtime_pin", lambda *a, **k: pin_doc)
    plan_no_mtp = write(tmp_path, "plan_no_mtp.json", codec.encoded(base_plan))
    plan_with_mtp = write(tmp_path, "plan_mtp.json", codec.encoded(
        base_plan | dict(mtp_plan=dict(formats={"mtp.layers.0.self_attn.o_proj": "TESSERA_BF16_K1_R1024"}))))
    for st in ("capture-mtp-hessians", "wire-mtp"):
        with pytest.raises(ValueError, match="requires mtp_plan"):
            pact_campaign_jobs.jobs(dict(stage=st, work_dir=str(tmp_path / "work"), plan_inputs=plan_no_mtp,
                                         topology=topo, measurement={}), tmp_path, tmp_path / f"b-{st}", tmp_path / f"b-{st}")
        out = tmp_path / f"jobs-{st}"; out.mkdir()
        pact_campaign_jobs.jobs(dict(stage=st, work_dir=str(tmp_path / "work"),
                                     plan_inputs=plan_with_mtp, topology=topo, measurement={}), tmp_path, out, out)
        rows = campaign_json((out / "jobs.json").read_bytes())
        assert len(rows) == 1 and rows[0]["name"] == st
        launch = campaign_json(rows[0]["argv"][rows[0]["argv"].index("--spec") + 1].encode())
        assert launch["pact_stage"] == st and ("FLA_CACHE_MODE" in launch["env"]) is (st == "capture-mtp-hessians")
        assert any(m["target"] == "/tessera-producer" for m in launch["container"]["mounts"]) and any(
            m["source"] == str(model.resolve()) and m["readonly"] for m in launch["container"]["mounts"])


def test_dense_partitions_and_qwen4_mtp_mask_contract(monkeypatch):
    import sys, types
    from prismaquant.model_profiles.qwen4_exp import Qwen4MoeMtp
    from prismaquant.pact_campaign_wire import _dense_partitions

    cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"]}
    for owner, rows in [
        ("mtp.layers.0.self_attn.qkv_proj", {"mtp.layers.0.self_attn.q_proj.weight": 8192,
         "mtp.layers.0.self_attn.k_proj.weight": 512, "mtp.layers.0.self_attn.v_proj.weight": 512}),
        ("mtp.layers.0.self_attn.o_proj", {"mtp.layers.0.self_attn.o_proj.weight": 2048}),
        ("mtp.layers.0.mlp.shared_expert.gate_up_proj", {"mtp.layers.0.mlp.shared_expert.gate_proj.weight": 512,
         "mtp.layers.0.mlp.shared_expert.up_proj.weight": 512}),
        ("mtp.layers.0.mlp.shared_expert.down_proj", {"mtp.layers.0.mlp.shared_expert.down_proj.weight": 2048}),
    ]:
        parts = _dense_partitions(cfg, owner, owner, rows, head_tensor="lm_head.weight")
        assert [(p.tensor, p.row_offset, p.source_rows, p.padding_rows) for p in parts] == [(t, 0, r, 0) for t, r in rows.items()]

    # Verify Qwen4MoeMtp.forward works without create_compression_mask and passes allow_is_causal_skip=False.
    mask_calls, fake_masking = [], types.ModuleType("transformers.masking_utils")
    def _fake_causal_mask(*, config, inputs_embeds, attention_mask, cache=None, position_ids=None, allow_is_causal_skip=True):
        mask_calls.append((config, attention_mask, cache, position_ids, allow_is_causal_skip))
        return torch.zeros(1, 1, inputs_embeds.shape[1], inputs_embeds.shape[1])
    fake_masking.create_causal_mask = _fake_causal_mask
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", fake_masking)
    mtp = object.__new__(Qwen4MoeMtp); torch.nn.Module.__init__(mtp)
    mtp.config = SimpleNamespace(hc_count=2)
    mtp.pre_fc_norm_embedding = mtp.pre_fc_norm_hidden = mtp.fc_embedding = mtp.fc_hidden = mtp.hyper_connection_mixer = lambda x: x
    mtp.rotary_emb, mtp.layers = (lambda e, p: (e, p)), [lambda h, position_embeddings, attention_mask: h]
    pos = torch.arange(3).unsqueeze(0)
    assert mtp(torch.ones(1, 3, 4), torch.ones(1, 3, 8), pos).shape == (1, 3, 8)
    assert len(mask_calls) == 1 and mask_calls[0][4] is False and torch.equal(mask_calls[0][3], pos)


def test_mtp_fit_limits_layers_and_samples_fisher_once(monkeypatch):
    wrapper = torch.nn.Module()
    draft = wrapper.mtp = torch.nn.Module()
    with torch.random.fork_rng():
        torch.manual_seed(6258)
        draft.layers = torch.nn.ModuleList([torch.nn.Linear(1, 1, bias=False) for _ in range(3)])
        model = SimpleNamespace(lm_head=torch.nn.Linear(1, 2))
    for layer in draft.layers:
        layer.weight = torch.nn.Parameter(torch.tensor([[2.]]), requires_grad=False)
    def forward(x, h, pos):
        for layer in draft.layers:
            x = layer(x)
        return x
    draft.forward = forward
    body = SimpleNamespace(embed_tokens=lambda ids: ids.float().unsqueeze(-1))
    monkeypatch.setattr(stage, "_collect_mtp_body_hidden", lambda *args: (body, [torch.zeros(1, 3, 1)], None))
    profile = SimpleNamespace(mtp_body_hidden=lambda h, head: h)
    dense = {f"mtp.layers.{i}.proj": layer for i, layer in enumerate(draft.layers)}
    fisher = stage.OutputFisher()
    passes = list(stage._fit_mtp_layer(model, profile, wrapper, torch.tensor([[0, 1, 2]]),
                                      dense, {}, {}, 1, SimpleNamespace(check=lambda *a, **k: None), fisher=fisher))
    assert [len(p) for p in passes] == [2, 1]
    assert [gram.hessian.item() for p in passes for gram in p.values()] == [5., 20., 80.]
    assert fisher.tokens == 2 and fisher.sums.keys() == dense.keys()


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


def test_capture_mtp_hessians_collection_wire_mtp_and_export_arm(tmp_path, monkeypatch, clone_files):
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


@pytest.fixture
def routed_budget_writes(tmp_path, monkeypatch):
    from tests.native_source_contract_fixtures import producer_cpu_guard

    producer_cpu_guard(tmp_path, monkeypatch, capacity=64 << 30)
    monkeypatch.setattr(stage, "capability", lambda _: memory_management.Capability("cuda", True, 120 << 30))

    def make(capacity, available=120):
        monkeypatch.setattr(memory_management, "_host_memory_info", lambda: (available << 30, 128 << 30))
        guard = memory_management.CaptureMemoryGuard("cuda", cgroup_root=tmp_path / "cgroup",
            membership=tmp_path / "membership", device_bytes=capacity)
        return stage._FitWrites(tmp_path, {}, guard, 1 << 30)
    return make


def _routed_budget_case(writes, *, experts=384, pin=None, inflight=None):
    modules = {torch.nn.Module(): name for name in ("first", "second")}
    for module in modules:
        module.gate_up_proj = torch.empty(experts, 4608, 5120, device="meta")
    spec = dict(moe_hessian_eps=0.5) if pin is None else dict(moe_hessian_eps=0.5, moe_hessian_budget_bytes=pin)
    routed = stage._RoutedFit(spec, writes, modules, inflight=inflight)
    budgets, stream_layer = [], routed.stream
    def stream(batches, *, width, experts, budget_bytes, eps, **kwargs):
        # Scale K and the square planes together. Tessera can run all 384 experts on CPU.
        assert width == 5120
        budgets.append(budget_bytes)
        return stream_layer(lambda: ((x[:, :20], p) for x, p in batches()), width=20, experts=experts,
                            eps=eps, budget_bytes=budget_bytes // 256**2, sink=lambda *_: None)
    routed.stream = stream
    rows = [(torch.ones(1, 5120), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1))]
    return routed, budgets, rows


@pytest.mark.parametrize("capacity,available,experts,pin,expected", [
    (120 << 30, 120, 384, None, (16 << 30, 78, 5)),
    (120 << 30, 32, 384, None, (8 << 30, 37, 11)),
    (2 << 30, 120, 384, None, (1 << 30, 1, 384)),
    (120 << 30, 120, 8, None, (2411724800, 8, 1)),
    (120 << 30, 120, 384, 900 << 20, (900 << 20, 1, 384)),
    (2 << 30, 120, 384, 3 << 30, None), (899 << 20, 120, 384, None, None),
])
def test_routed_budget_admission(routed_budget_writes, capacity, available, experts, pin, expected):
    writes = routed_budget_writes(capacity, available)
    routed, budgets, rows = _routed_budget_case(writes, experts=experts, pin=pin)
    capture = partial(routed.write_layer, next(iter(routed.names)), dict.fromkeys(range(experts)), rows, 1)
    if expected is None:
        with pytest.raises(stage.ResourceRefusal):
            capture()
        assert not budgets
    else:
        capture()
        receipt = routed.receipts["first"]
        budget, = budgets
        assert (budget, receipt["chunk"], receipt["passes"]) == expected
        assert writes.guard.last["future_device_allocation_bytes"] > budget
        assert writes.guard.last["future_allocation_bytes"] >= writes.limit > 0


@pytest.mark.parametrize("capacity,available,pending", [
    (40 << 30, 120, (26 << 30, 0)), (120 << 30, 54, (0, 26 << 30)),
])
def test_routed_budget_recovers_after_prefetch(routed_budget_writes, capacity, available, pending):
    writes = routed_budget_writes(capacity, available)
    routed, budgets, rows = _routed_budget_case(writes, inflight=lambda: pending)
    first, second = routed.names
    groups = dict.fromkeys(range(384))
    routed.write_layer(first, groups, rows, 1)
    pending = (0, 0)
    routed.write_layer(second, groups, rows, 1)
    assert budgets == [8 << 30, 16 << 30]


@pytest.mark.parametrize("fail", [False, True])
def test_routed_budget_releases_cuda_cache(routed_budget_writes, monkeypatch, fail):
    writes = routed_budget_writes(17 << 30)
    routed, budgets, rows = _routed_budget_case(writes)
    cached = 16 << 30
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda x: x is rows[0][0]))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: cached)
    def empty_cache():
        nonlocal cached
        cached = 0
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    stream_layer = routed.stream
    def stream(*args, **kwargs):
        nonlocal cached
        receipt = stream_layer(*args, **kwargs)
        cached = kwargs["budget_bytes"]
        if fail and len(budgets) == 2:
            raise RuntimeError("replay failed")
        return receipt
    routed.stream = stream
    first, second = routed.names
    groups = dict.fromkeys(range(384))
    routed.write_layer(first, groups, rows, 1)
    assert cached == 0
    if fail:
        with pytest.raises(RuntimeError, match="replay failed"):
            routed.write_layer(second, groups, rows, 1)
    else:
        routed.write_layer(second, groups, rows, 1)
    assert cached == 0
    assert budgets == [16 << 30, 16 << 30]
    assert writes.reserve([1 << 20], budgets=(2 << 30,)) == 2 << 30


@pytest.mark.parametrize("policy,eps", [({}, None), (dict(moe_hessian_eps="default"), 0.1),
                                         (dict(moe_hessian_mode="routing_weighted_gate_up"), 0.1),
                                         (dict(moe_hessian_eps=0), 0)])
def test_fit_receipt_counts_routes_including_the_unvisited_expert(tmp_path, monkeypatch, policy, eps):
    fit_fixture(tmp_path, monkeypatch, "zero", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes()) | policy
    out = tmp_path / "capture"
    out.mkdir()
    with pytest.warns(UserWarning, match="moe_hessian_eps.*default") if eps is None else nullcontext():
        stage.capture_hessians(spec, tmp_path, out, final_output=out)
    receipt = campaign_json((out / "hessians.json").read_bytes())
    assert receipt["resolved_moe_hessian_eps"] == eps
    counts = read_pin(out, receipt["census"])["counts"]
    cold = "model.language_model.layers.0.mlp.experts.1."
    assert counts[cold + "down_proj"] == 0 and counts[cold + "gate_proj"] == (0 if eps is None else 6)
    layer = dict(visited_experts=1, total_experts=2, zero_visit_experts=1, min=0, p5=pytest.approx(0.3),
                 median=3., p95=pytest.approx(5.7), max=6)
    assert receipt["routed_expert_coverage"] == dict(
        layers={f"model.layers.{i}.mlp.experts": layer for i in (0, 1)},
        total=dict(visited_experts=2, total_experts=4, zero_visit_experts=2, min=0, p5=0., median=3., p95=6., max=6))
    identity = read_pin(out, receipt["capture_manifest"])["identity"]
    assert {"routed_expert_coverage", "resolved_moe_hessian_eps"}.isdisjoint(identity)
    assert ("moe_hessian_eps" in identity["calibration"]) == bool(policy)


def test_routed_input_hessians_replay_and_publish(tmp_path, monkeypatch):
    from prismaquant.pact_campaign_io import require_fit_calibration

    teacher, fit, _ = fit_fixture(tmp_path, monkeypatch, "", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes())
    spec.update(moe_hessian_eps=0.5, moe_hessian_budget_bytes=144)
    out = tmp_path / "out"
    out.mkdir()
    stage.capture_hessians(spec, tmp_path, out, final_output=out)
    census = campaign_json((out / "census.json").read_bytes())
    first = "model.layers.0.mlp.experts"
    assert census["moe_hessian_layers"][first]["routed_tokens"] == [3, 3]
    assert census["moe_hessian_layers"][first]["passes"] == 2
    manifest = campaign_json((out / "capture_manifest.json").read_bytes())
    key = "model.language_model.layers.0.mlp.experts.0.gate_proj"
    entry = torch.load(out / manifest["entries"][key]["path"], weights_only=True)
    # Even expert sees (0,1), (2,1), (0,1). All tokens have sum(ids)=7, sum(ids^2)=15.
    torch.testing.assert_close(entry["hessian"], torch.tensor([[23/12, 11/12], [11/12, 1.]]))
    calibration = manifest["identity"]["calibration"]
    assert calibration["moe_hessian_eps"] == 0.5
    with pytest.raises(ValueError, match="routed Hessian"):
        require_fit_calibration({}, calibration, calibration | {"moe_hessian_eps": 1})
    assert teacher.calls == 2 * len(fit)  # The two layers fit one pass. The head needs a second pass.
    multi = tmp_path / "multi"
    multi.mkdir()
    del spec["moe_hessian_budget_bytes"]
    stage.capture_hessians(spec, tmp_path, multi, final_output=multi)
    layers = campaign_json((multi / "census.json").read_bytes())["moe_hessian_layers"]
    for name, single in census["moe_hessian_layers"].items():
        assert (single["chunk"], single["passes"], layers[name]["chunk"], layers[name]["passes"]) == (1, 2, 2, 1)
        assert single["calibration_sha256"] == layers[name]["calibration_sha256"]
    entries = campaign_json((multi / "capture_manifest.json").read_bytes())["entries"]
    for name, record in manifest["entries"].items():
        before = torch.load(out / record["path"], weights_only=True)["hessian"]
        after = torch.load(multi / entries[name]["path"], weights_only=True)["hessian"]
        assert torch.equal(before.view(torch.int32), after.view(torch.int32))


def test_default_routed_blend_captures_the_explicit_tenth(tmp_path, monkeypatch):
    fit_fixture(tmp_path, monkeypatch, "", 2)
    spec = campaign_json((tmp_path / "spec.json").read_bytes())
    manifests = {}
    for label, policy in (("explicit", dict(moe_hessian_eps=0.1)), ("default", dict(moe_hessian_eps="default")),
                          ("mode", dict(moe_hessian_mode="routing_weighted_gate_up"))):
        out = tmp_path / label
        out.mkdir()
        stage.capture_hessians(spec | policy | dict(moe_hessian_budget_bytes=144), tmp_path, out, final_output=out)
        census = campaign_json((out / "census.json").read_bytes())
        assert (census["moe_hessian_mode"], census["moe_hessian_eps"]) == ("routing_weighted_gate_up", 0.1)
        manifests[label] = out, campaign_json((out / "capture_manifest.json").read_bytes())
    explicit_root, explicit = manifests.pop("explicit")
    for root, manifest in manifests.values():
        assert manifest["identity"]["calibration"] == explicit["identity"]["calibration"]
        for name, record in explicit["entries"].items():
            before = torch.load(explicit_root / record["path"], weights_only=True)["hessian"]
            after = torch.load(root / manifest["entries"][name]["path"], weights_only=True)["hessian"]
            assert torch.equal(before.view(torch.int32), after.view(torch.int32))
    assert stage._RoutedFit(dict(moe_hessian_eps="default"), None, {}).eps == 0.1


def test_requested_routed_hessians_require_streaming_producer(monkeypatch, tmp_path):
    import sys
    monkeypatch.setitem(sys.modules, "tessera.moe_hessian_streaming", None)
    with pytest.raises(ValueError, match="requires Tessera moe_hessian_streaming"):
        stage._RoutedFit({"moe_hessian_eps": 0}, None, {})


def test_output_fisher_matches_sampled_softmax_and_sums_shared_tap_rows():
    from prismaquant.pact_campaign_fisher import OutputFisher
    fisher = OutputFisher()
    # The tap has two experts' rows and two projections per row.
    output = torch.zeros(2, 4, dtype=torch.float32)
    fisher.tap(("gate0", "up0"), output, (0, 1))
    fisher.tap(("gate1", "up1"), output, (1, 2))
    logits = output[:, :2] + output[:, 2:] * torch.tensor([[2., 3.], [4., 5.]])
    fisher.backward(logits, 1)
    keys = {k: k for k in ("gate0", "up0", "gate1", "up1")}
    weights = fisher.finish(keys, dict.fromkeys(keys, (2, 4)), 2)
    # At equal logits the sampled label gives squared gradient 1/4 on either class.
    assert torch.equal(weights["gate0"], torch.tensor([.125, .125]))
    assert torch.equal(weights["up0"], torch.tensor([.5, 1.125]))
    assert torch.equal(weights["up1"], torch.tensor([2., 3.125]))


def test_layer_fisher_matches_full_cross_entropy_on_each_projection(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    from prismaquant.model_runtime import genuine_weight_initialization
    from prismaquant import pact_campaign_fisher
    from tests.native_source_contract_fixtures import producer_cpu_guard

    with torch.random.fork_rng(), genuine_weight_initialization():
        torch.manual_seed(761)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_hidden_layers=3,
            attn_implementation="eager")).eval().requires_grad_(False)
    ids = torch.tensor([[1, 4, 2, 7, 9, 3, 8], [6, 0, 9, 2, 1, 5, 4]])
    blocks = [{f"{i}.{n}": m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
              for i, layer in enumerate(model.model.layers)] + [{"lm_head": model.lm_head}]
    expected = {}
    def observe(name, module, args, out):
        def received(g):
            expected[name] = g.detach().reshape(-1, g.shape[-1]).float().square().sum(0)
        out.requires_grad_(True).register_hook(received)
    with ExitStack() as scope:
        for block in blocks:
            for name, module in block.items():
                scope.enter_context(module.register_forward_hook(partial(observe, name)))
        logits = model(input_ids=ids, use_cache=False).logits.float()
        rng = torch.Generator().manual_seed(1)
        labels = torch.cat([torch.multinomial(row.detach().softmax(-1), 1, generator=rng) for row in logits])
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").backward()
    assert stage._replay_layers(model) is not None
    monkeypatch.setattr(pact_campaign_fisher, "HEAD_CHUNK", 3)
    # Observe the real head input sizes and decoder recomputation order.
    visited, chunks = [], []
    native = stage._replay_layers(model)
    monkeypatch.setattr(stage, "_replay_layers", lambda _: native)
    with ExitStack() as scope:
        scope.enter_context(model.lm_head.register_forward_hook(
            lambda m, a, out: chunks.append(out.shape[-2]) if out.shape[-1] == 32 else None))
        for i, layer in enumerate(model.model.layers):
            scope.enter_context(layer.mlp.gate_proj.register_forward_pre_hook(
                lambda m, a, index=i: visited.append((index, torch.is_grad_enabled()))))
        fisher = stage._fit_fisher(model, ids, {i: [(b, None)] for i, b in enumerate(blocks)}, {}, 2,
                                   producer_cpu_guard(tmp_path, monkeypatch))
    assert visited == [(0, False), (1, False), (2, False), (2, True), (1, True), (0, True)]
    assert chunks == [3, 3, 1, 3, 3, 1] and fisher.tokens == ids.numel()
    assert fisher.sums.keys() == expected.keys() == set().union(*blocks)
    for name, target in expected.items():
        torch.testing.assert_close(fisher.sums[name] / ids.numel(), target / ids.numel(), rtol=1e-5, atol=1e-6)


def test_grouped_qwen4_fisher_replays_native_routes_and_expert_gradients(grouped_qwen4_draw, tmp_path, monkeypatch):
    from prismaquant import grouped_experts
    from prismaquant.pact_campaign_probe import capture_routes
    from tests.native_source_contract_fixtures import producer_cpu_guard

    model, fit = grouped_qwen4_draw
    stacks = {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}
    routes = capture_routes(model, stacks, {"fit": fit}, batch=len(fit))
    traces = {m: tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights")) for i, m in stacks.items()}
    native = grouped_experts.experts
    records = {}
    def observe(module, hidden, ids, weights):
        records[module] = {}
        return native(module, hidden, ids, weights, records[module])

    with monkeypatch.context() as scope:
        scope.setattr(grouped_experts, "experts", observe)
        logits = model(input_ids=fit, use_cache=False).logits.float()
        rng = torch.Generator().manual_seed(1)
        labels = torch.cat([torch.multinomial(row.detach().softmax(-1), 1, generator=rng) for row in logits])
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").backward()
    roster, expected = {}, {}
    for i, module in stacks.items():
        record = records[module]
        groups = {}
        for parent, roles, leaf in zip(("gate_up_proj", "down_proj"), (("gate", "up"), ("down",)), record["taps"], strict=True):
            groups[parent] = {}
            start = 0
            for expert, end in enumerate(record["ends"].tolist()):
                names = groups[parent][expert] = tuple(f"{i}.{expert}.{role}" for role in roles)
                if end > start:
                    expected.update(zip(names, leaf.grad[start:end].float().square().sum(0).chunk(len(roles)), strict=True))
                start = end
        roster[i] = [({}, (module, groups))]
    fisher = stage._fit_fisher(model, fit, roster, traces, len(fit), producer_cpu_guard(tmp_path, monkeypatch))
    assert fisher.sums.keys() == expected.keys() and any(v.any() for v in expected.values())
    for name, vector in expected.items():
        torch.testing.assert_close(fisher.sums[name] / fit.numel(), vector / fit.numel(), rtol=1e-5, atol=1e-6)


def test_output_fisher_uses_routed_population_and_preserves_active_rows():
    from prismaquant.pact_campaign_fisher import OutputFisher

    fisher = OutputFisher()
    groups = {"gate_up_proj": {0: ("gate0", "up0"), 1: ("gate1", "up1")}}
    fisher.record_routes(groups, torch.tensor([[1], [1]]), 2)
    out = torch.zeros(2, 6, requires_grad=True)
    fisher.tap(("gate1", "up1"), out)
    out.backward(torch.tensor([[0., 2., 4., 0., 0., 0.]]).expand(2, -1))
    fisher.tokens = 2
    keys = {k: k for k in ("gate0", "up0", "gate1", "up1")}
    result = fisher.finish(keys, dict.fromkeys(keys, (3, 2)), 2)
    assert all(torch.equal(result[k], torch.ones(3)) for k in ("gate0", "up0", "up1"))
    torch.testing.assert_close(result["gate1"], torch.tensor([1.6e-11, 4., 16.]), rtol=1e-7, atol=0)
    assert fisher.provenance == dict(normalization="per_token", route_weight_included=True,
                                     unrouted_fallback_units=["gate0", "up0"], zero_grad_fallback_units=["up1"],
                                     floored_zero_rows={"gate1": 1})
    broken = OutputFisher()
    broken.tokens = 2
    broken.record_routes(groups, torch.tensor([[0], [1]]), 2)
    with pytest.raises(ValueError, match="missing units"):
        broken.finish(keys, dict.fromkeys(keys, (3, 2)), 2)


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


def test_completion_mask_zeroes_and_skips_prompt_positions():
    from prismaquant.pact_campaign_fisher import OutputFisher

    logits = torch.randn(2, 4, 5, generator=torch.Generator().manual_seed(3))
    mask = torch.tensor([[False, True, True, False], [False] * 4])
    p = logits[mask].softmax(-1)
    label = torch.multinomial(p, 1, generator=torch.Generator().manual_seed(1))[:, 0]
    expected = torch.zeros_like(logits)
    expected[mask] = p - torch.nn.functional.one_hot(label, 5)
    fisher = OutputFisher()
    assert torch.equal(fisher.cotangent(logits, logit_mask=mask), expected) and fisher.tokens == 2
    leaf = logits.clone().requires_grad_(True)
    rows = OutputFisher()
    rows.backward(leaf, 2, logit_mask=mask)  # Its second row is a prompt and draws nothing.
    assert torch.equal(leaf.grad, expected) and rows.tokens == 2
    head, empty = torch.nn.Linear(3, 5), torch.zeros_like(mask)
    for call in (lambda f: f.cotangent(logits, logit_mask=empty),
                 lambda f: f.backward(logits.clone().requires_grad_(True), 2, logit_mask=empty),
                 lambda f: f.pull_head(torch.zeros(2, 4, 3), head, logit_mask=empty),
                 lambda f: f.pull_head_chunks(torch.zeros(2, 4, 3), head, logit_mask=empty),
                 lambda f: f.cotangent(logits, logit_mask=mask.int()),
                 lambda f: f.cotangent(logits, logit_mask=mask[:, :3])):
        with pytest.raises(ValueError, match="logit_mask"):
            call(OutputFisher())
    for tokens in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="positive token count"):
            OutputFisher().finish({}, {}, tokens)


def test_completion_layer_fisher_matches_masked_cross_entropy(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    from prismaquant.model_runtime import genuine_weight_initialization
    from prismaquant import pact_campaign_fisher
    from tests.native_source_contract_fixtures import producer_cpu_guard

    with torch.random.fork_rng(), genuine_weight_initialization():
        torch.manual_seed(761)
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, num_hidden_layers=2,
            attn_implementation="eager")).eval().requires_grad_(False)
    ids = torch.tensor([[1, 4, 2, 7, 9, 3, 8], [6, 0, 9, 2, 1, 5, 4]])
    # The first sequence is all prompt: with one sequence per group, its whole group pulls a zero cotangent.
    mask = torch.tensor([[False] * 7, [False, False, True, True, False, True, False]])
    blocks = [{f"{i}.{n}": m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
              for i, layer in enumerate(model.model.layers)] + [{"lm_head": model.lm_head}]
    expected = {}
    def observe(name, module, args, out):
        def received(g):
            expected[name] = g.detach().reshape(-1, g.shape[-1]).float().square().sum(0)
        out.requires_grad_(True).register_hook(received)
    with ExitStack() as scope:
        for block in blocks:
            for name, module in block.items():
                scope.enter_context(module.register_forward_hook(partial(observe, name)))
        active = model(input_ids=ids, use_cache=False).logits.float()[mask]
        labels = torch.multinomial(active.detach().softmax(-1), 1, generator=torch.Generator().manual_seed(1))
        torch.nn.functional.cross_entropy(active, labels.flatten(), reduction="sum").backward()
    monkeypatch.setattr(pact_campaign_fisher, "HEAD_CHUNK", 3)  # One head chunk of the second row is prompt only.
    native, guard = stage._replay_layers(model), producer_cpu_guard(tmp_path, monkeypatch)
    monkeypatch.setattr(stage, "_replay_layers", lambda _: native)
    fisher = stage._fit_fisher(model, ids, {i: [(b, None)] for i, b in enumerate(blocks)}, {}, 1, guard, logit_mask=mask)
    assert fisher.tokens == int(mask.sum()) == 3 and fisher.provenance["token_scope"] == "completion"
    assert fisher.sums.keys() == expected.keys() and all(v.any() for v in expected.values())
    for name, target in expected.items():
        torch.testing.assert_close(fisher.sums[name] / 3, target / 3, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="logit_mask"):
        stage._fit_fisher(model, ids, {i: [(b, None)] for i, b in enumerate(blocks)}, {}, 1, guard,
                          logit_mask=torch.zeros_like(mask))


def test_capture_hout_diags_prices_only_completion_targets(tmp_path, monkeypatch):
    model, fit, _ = fit_fixture(tmp_path, monkeypatch, "", 1)
    grad_forward(model, monkeypatch)
    spec = campaign_json((tmp_path / "spec.json").read_bytes()) | {"capture_hout_diag": True}
    # Logit t predicts token t + 1: the completion targets are positions 0 and 1 of the first row.
    mask = torch.tensor([[False, True, True], [False, False, False]])
    ids = write(tmp_path, "fit-masked.safetensors", save(dict(input_ids=fit, completion_mask=mask)))
    routes = read_pin(tmp_path, spec["route_capture"])  # The route capture binds the fit file too.
    routes["inputs"]["fit_ids"] = ids
    masked = spec | {"fit_ids": ids, "route_capture": write(tmp_path, "routes-masked.json", codec.encoded(routes))}
    published, publish = [], stage._publish_fisher
    monkeypatch.setattr(stage, "_publish_fisher",
                        lambda fisher, *args: published.append((fisher.tokens, args[-1])) or publish(fisher, *args))

    def capture(name, inputs):
        out = tmp_path / name
        out.mkdir()
        stage.capture_hessians(inputs, tmp_path, out, final_output=out)
        receipt = campaign_json((out / "hessians.json").read_bytes())
        return receipt["hout_diags"]["sha256"], read_pin(out, receipt["capture_manifest"])["identity"]["hout_diag_provenance"]

    plain = capture("plain", spec)
    assert capture("all", masked | {"token_scope": "all"}) == plain and "token_scope" not in plain[1]
    digest, provenance = capture("completion", masked)
    assert digest != plain[0] and provenance["token_scope"] == "completion"
    assert published == [(6, 6), (6, 6), (2, 2)]
    # Both completion targets route to expert 0, so every expert 1 projection sees a zero cotangent.
    silent = {f"model.language_model.layers.{i}.mlp.experts.1.{role}" for i in (0, 1)
              for role in ("gate_proj", "up_proj", "down_proj")}
    assert silent <= set(provenance["zero_grad_fallback_units"]) and not silent & set(plain[1]["zero_grad_fallback_units"])
    with pytest.raises(ValueError, match="token_scope"):
        capture("unmasked", spec | {"token_scope": "completion"})
    from prismaquant import pact_campaign_probe as probe
    comp_out = tmp_path / "completion"
    comp_rcpt = campaign_json((comp_out / "hessians.json").read_bytes())
    probe_spec = masked | {"hout_diags": dict(comp_rcpt["hout_diags"], path=str(comp_out / comp_rcpt["hout_diags"]["path"])),
                           "hessian_reference": dict(comp_rcpt["hessian_reference"],
                                                     path=str(comp_out / comp_rcpt["hessian_reference"]["path"]))}
    probe._check_hout_token_scope(probe_spec, tmp_path, "completion")
    with pytest.raises(ValueError, match="hout_diags token_scope"):
        probe._check_hout_token_scope(probe_spec, tmp_path, "all")


def test_capture_hout_diags_and_open_exact_wire_source(tmp_path, monkeypatch):
    from tessera import export
    from prismaquant.pact_campaign_io import read_tensors
    from prismaquant.pact_campaign_wire import _wire_activation
    from prismaquant.pact_frontier_acquisition import propose

    model, fit, _ = fit_fixture(tmp_path, monkeypatch, "", 1)
    grad_forward(model, monkeypatch)
    spec = campaign_json((tmp_path / "spec.json").read_bytes()) | {"capture_hout_diag": True}
    out = tmp_path / "out"
    out.mkdir()
    stage.capture_hessians(spec, tmp_path, out, final_output=out)
    receipt = campaign_json((out / "hessians.json").read_bytes())
    diag = receipt["hout_diags"]
    capture = read_pin(out, receipt["capture_manifest"])["identity"]
    assert capture["hout_diag_sha256"] == file_sha256hex(out / diag["path"])
    weights = read_tensors(out, diag)
    assert weights.keys() == capture["units"].keys()
    assert all(v.shape == (2,) and (v > 0).all() for v in weights.values())
    expert = "model.language_model.layers.0.mlp.experts.0."
    assert torch.equal(weights[expert + "gate_proj"], 16 * weights[expert + "up_proj"])
    spec.update({k: dict(receipt[k], path=str(out / receipt[k]["path"])) for k in ("hout_diags", "hessian_reference")})
    plan = read_pin(tmp_path, spec["plan_inputs"])
    name = "model.layers.0.mlp.experts.0.gate_proj"
    mass = weights[expert + "gate_proj"].sum().item()
    feature = dict(capture_identity=receipt["capture_manifest"]["sha256"], normalization="per_token",
                   route_second_moment=.25, output_fisher_mass=mass, route_count=3)
    block = dict(layer=0, structure="routed_moe", choices=[dict(assignment={name: "TESSERA_BF16_K1_R512"})])
    def acquire(**claims):
        return propose({}, {"model.layers.0.mlp.experts": block}, [dict(resident_bytes=1)], set(),
                       scope="draw", features={name: feature | claims}, fit_capture=(plan, spec, tmp_path))
    result = acquire()
    assert result["features"][name]["route_weight_included"] is True
    assert result["next_batches"][0]["expected_benefit"] == 2 * mass > 0
    with pytest.raises(ValueError, match="fit capture"):
        acquire(route_weight_included=False)
    with pytest.raises(ValueError, match="fit capture"):
        acquire(fallback_diagonal=True)
    with pytest.raises(ValueError, match="fit population"):
        with monkeypatch.context() as change:
            change.setitem(spec["fit_ids"], "sha256", "0"*64)
            acquire()
    producer = export.ActivationSource
    if not hasattr(producer, "hout_identity"):
        with pytest.raises(ValueError, match="Tessera ActivationSource"):
            with _wire_activation(plan, spec, tmp_path):
                pass
        # T#2909 passes **settings to the ActivationSource constructor.
        class Producer:
            def hout_identity(self, name):
                return tensor_identity(self.hout_diags[name])

            @classmethod
            def from_capture(cls, path, *, canonical_capture, hout_diags=None):
                source = cls()
                activation = producer.from_capture(path, canonical_capture=canonical_capture)
                source.hessians, source.provenance = activation.hessians, activation.provenance
                source.hout_diags = hout_diags
                return source
        monkeypatch.setattr(export, "ActivationSource", Producer)
    with _wire_activation(plan, spec, tmp_path) as source:
        assert source.hout_identity("lm_head") == tensor_identity(weights["lm_head"])
    for wrong in ({"hout_diags": dict(spec["hout_diags"], sha256="0"*64)},
                  {"hout_diags": write(tmp_path, "wrong.safetensors", save({"lm_head": weights["lm_head"]}))}):
        with pytest.raises(ValueError, match="SHA-256|differ from the Hessian"):
            with _wire_activation(plan, spec | wrong, tmp_path):
                pass
    del spec["hout_diags"]
    with pytest.raises(ValueError, match="differ from the Hessian"):
        with _wire_activation(plan, spec, tmp_path):
            pass


def test_weighted_slice_requires_producer_to_attest_the_selected_rows():
    from prismaquant.pact_campaign_wire import _weighted_slice

    parent = torch.arange(1, 9, dtype=torch.float32)
    class Producer:
        hout_diags = {"layer.qkv": parent}

        @staticmethod
        def unit_name(name):
            return name.removesuffix(".weight")

        def hout_identity(self, key, *, row_slice=None, parent_rows=None):
            assert parent_rows == len(parent) and key == "layer.qkv"
            off, n = row_slice
            return tensor_identity(parent[off:off+n])

        for_unit = hout_identity

    part = SimpleNamespace(row_offset=2, source_rows=4)
    producer = Producer()
    assert _weighted_slice(producer, "layer.qkv.weight", part, 8, producer.for_unit) == {
        "row_slice": (2, 4), "parent_rows": 8}
    with pytest.raises(ValueError, match="Tessera row_slice support"):
        _weighted_slice(producer, "layer.qkv.weight", part, 8, lambda weight, tensor: None)


@pytest.mark.parametrize("has_option", [False, True])
def test_weighted_export_requires_cli_option(tmp_path, has_option):
    import sys
    from prismaquant.pact_campaign_offload import _require_exporter_flags

    cli = tmp_path / "producer.py"
    cli.write_text("import argparse\np = argparse.ArgumentParser()\n" +
                   ("p.add_argument('--hout-diags')\n" if has_option else "") + "p.parse_args()\n")
    cmd = [sys.executable, "-B", str(cli)]
    required = [("--hout-diags", "weighted export requires Tessera export_serving --hout-diags")]
    if has_option:
        _require_exporter_flags(cmd, dict(os.environ), required)
    else:
        with pytest.raises(ValueError, match="requires Tessera export_serving --hout-diags"):
            _require_exporter_flags(cmd, dict(os.environ), required)


def test_wire_chunks_limit_routed_units_before_loading_hessians():
    """One CPU, under 1 MiB of metadata. Retain the byte and unit bounds."""
    from prismaquant.pact_campaign_wire import _wire_chunks

    units = [(i, "packed", dict(rows=2048, cols=512)) for i in range(17)]
    chunks = list(_wire_chunks(units, {}, 1, batch_cap=8))
    assert chunks == [units[:8], units[8:16], units[16:]]
    assert list(_wire_chunks(units, {}, 1, batch_cap=64)) == [units[:16], units[16:]]
    wide = [(i, "packed", dict(rows=2304, cols=5120)) for i in range(2)]
    assert list(_wire_chunks(wide, {}, 1, batch_cap=8)) == [[wide[0]], [wide[1]]]
    with pytest.raises(ValueError, match="batch cap"):
        list(_wire_chunks(units, {}, 1, batch_cap=0))


def test_stage1_wires_verify_output_weight_of_each_dense_slice(tmp_path):
    from prismaquant.pact_campaign_wire import stage1_wire_catalog

    parent = torch.tensor([1., 2., 3., 4.])
    weights = write(tmp_path, "hout.safetensors", save({"layer.qkv": parent}))
    plan = dict(stacks={}, source_keys={"qkv": "layer.qkv.weight"}, expert_units={})
    spec = {"hout_diags": weights}
    def shard(label, second):
        roles = [dict(blob_bytes=1, blob_sha256="a"*64, source_wire_sha256="a"*64,
                      identity=dict(dense_slice=dict(row_offset=i, source_rows=2),
                                    calibration=dict(hout_diag=tensor_identity(vector))))
                 for i, vector in ((0, parent[:2]), (2, second))]
        return write(tmp_path, label, codec.encoded(dict(inputs=spec, catalog={"fmt": {"qkv": roles}})))
    good = dict(spec, wire_shard=shard("good", parent[2:]))
    _, catalog = stage1_wire_catalog(good, tmp_path, plan)
    assert catalog["fmt"]["qkv"][1]["identity"]["calibration"]["hout_diag"]["shape"] == [2]
    with pytest.raises(ValueError, match="wire output Fisher identity"):
        stage1_wire_catalog(dict(spec, wire_shard=shard("wrong", parent[:2])), tmp_path, plan)


def test_writer_releases_the_previous_generation_before_uma_replay(tmp_path, monkeypatch):
    """One compute thread and one writer. Each pass needs less than 2 MiB."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from weakref import ref

    def run(unified, room):
        root = tmp_path / f"{unified}-{room}"
        root.mkdir()
        started, release = Event(), Event()
        tensors = []
        guard = SimpleNamespace(check=lambda *_a, **_kw: None,
            reservation_probe=lambda: lambda label, reserve_bytes: reserve_bytes <= room)
        monkeypatch.setattr(stage, "capability", lambda device: SimpleNamespace(unified=unified))
        writer = stage._FitWrites(root, dict(a="a", b="b"), guard, 4 << 20)
        collect = writer.collect
        def join(job):
            assert started.wait(30)
            release.set()
            collect(job)
        writer.collect = join

        def submit(fn, output, groups, required):
            tensors.append(ref(groups[0][2][0]))
            def write():
                started.set()
                assert release.wait(30)
                return fn(output, groups, required)
            return pool.submit(write)

        def layers():
            for i, key in enumerate(("a", "b")):
                if i:
                    assert started.wait(30)
                    drained = unified or room < writer.budget
                    assert release.is_set() == drained and (tensors[0]() is None) == drained
                gram = stage._FitGram()
                gram.accumulate(torch.arange(32.).reshape(4, 8) + i, 1)
                yield {(key,): gram}
                del gram

        with ThreadPoolExecutor(max_workers=1) as pool:
            monkeypatch.setattr(stage, "ENGINE", SimpleNamespace(width=3, submit=submit))
            entries, *_ = writer.write_layers(layers(), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
        assert not writer.pending and all(t() is None for t in tensors)
        assert all(file_sha256hex(root / e["path"]) == e["sha256"] for e in entries.values())
        return entries, [(root / entries[k]["path"]).read_bytes() for k in ("a", "b")]

    assert run(True, 8 << 20) == run(False, 8 << 20) == run(False, 2 << 20)


@pytest.mark.parametrize("model_type", ["deepseek_v3", "kimi_k2"])
def test_mla_fit_passes_match_native_grams_and_files(model_type, tmp_path):
    """Use a single CPU and less than 8 MiB for two stock decoder layers."""
    from contextlib import contextmanager, nullcontext
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    from prismaquant.model_runtime import genuine_weight_initialization
    from prismaquant.pact_campaign_probe import capture_routes

    with genuine_weight_initialization(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(6353)
        config = DeepseekV3Config(vocab_size=32, hidden_size=16, num_hidden_layers=2, intermediate_size=32,
            moe_intermediate_size=8, n_routed_experts=4, num_experts_per_tok=2, n_group=1, topk_group=1,
            first_k_dense_replace=0, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=8, kv_lora_rank=8,
            qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, attn_implementation="eager", experts_implementation="eager")
        model = DeepseekV3ForCausalLM(config).eval().requires_grad_(False)
        model.config.model_type = model_type
    fit = torch.tensor([[0, 1, 2], [4, 7, 9]])
    stacks, roster = {}, {}
    for i, layer in enumerate(model.model.layers):
        stacks[i] = layer.mlp.experts
        dense = {f"{i}.mla": layer.self_attn.q_a_proj, f"{i}.shared": layer.mlp.shared_experts.down_proj}
        packed = {p: {e: tuple(f"{i}.{e}.{n}" for n in roles) for e in range(4)}
                  for p, roles in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",)))}
        roster[i] = [(dense, (stacks[i], packed))]
    roster["head"] = [({"head": model.lm_head}, None)]
    routes = capture_routes(model, stacks, dict(fit=fit))
    traces = {m: tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights")) for i, m in stacks.items()}
    @contextmanager
    def stream(i, ahead=None, workspace=None):
        yield
    streamed = capture_routes(model, stacks, dict(fit=fit), stream=stream)
    assert routes.keys() == streamed.keys() and all(torch.equal(t, streamed[k]) for k, t in routes.items())
    assert stage._replay_layers(model) is not None

    def run(label, width, expected, capacity=1 << 20, native=False):
        guard = SimpleNamespace(check=lambda *a, **kw: None,
            reservation_probe=lambda: lambda label, reserve_bytes: reserve_bytes <= capacity)
        with model.register_forward_hook(lambda *_: None) if native else nullcontext():
            passes = list(stage._fit_layers(model, None, fit, roster, traces, 2, guard, width,
                                            stream=stream if label == "stream" else None))
        assert [sorted({names[0].split(".")[0] for names in group}) for group in passes] == expected
        groups = {k: v for group in passes for k, v in group.items()}
        root = tmp_path / label
        root.mkdir()
        keys = {n: n for k in groups for n in k}
        grams = {k: v.host_tensors()[0] for k, v in groups.items()}
        writer = stage._FitWrites(root, keys, guard, 4 << 20)
        records = writer.write_layers(iter_groups(passes), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
        return grams, codec.encoded(records), {n: (root / e["path"]).read_bytes() for n, e in records[0].items()}

    def iter_groups(passes):
        yield from passes

    one, two = [["0"], ["1"], ["head"]], [["0", "1"], ["head"]]
    grams, manifest, files = run("full", 3, [["0", "1", "head"]], native=True)
    split = [["0"], ["0"], ["1"], ["1"], ["head"]]
    for case in (("one", 1, one), ("two", 2, two), ("stream", 2, one), ("limited", 2, one, 12000), ("split", 2, split, 8000)):
        actual, records, entries = run(*case)
        assert actual.keys() == grams.keys() and all(torch.equal(actual[k], g) for k, g in grams.items())
        assert records == manifest and entries == files


def test_verified_vendored_replay_refuses_unregistered_and_changed_code(monkeypatch):
    from transformers import AutoConfig, AutoModelForCausalLM

    stage.profile_from_config({"model_type": "deepseek_v41_text"})
    cfg = AutoConfig.for_model("deepseek_v41_text", vocab_size=16, hidden_size=8, num_hidden_layers=1,
                               head_dim=32, q_lora_rank=8, o_lora_rank=8, qk_rope_head_dim=8, num_attention_heads=1,
                               o_groups=1, n_routed_experts=2, num_experts_per_tok=1, moe_intermediate_size=4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6379)
        model = AutoModelForCausalLM.from_config(cfg).eval().requires_grad_(False)
    assert stage._stock_replay_forwards(model)
    stage.grouped_experts.use(model)
    assert stage._replay_layers(model) is not None
    with monkeypatch.context() as patch:
        patch.delitem(AutoModelForCausalLM._model_mapping._extra_content, type(cfg))
        assert not stage._stock_replay_forwards(model)
    layer = model.model.layers[0]
    monkeypatch.setattr(type(layer), "forward", lambda self, x: x)
    assert not stage._stock_replay_forwards(model)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 2])
def test_streamed_bundle_grams_and_output_fisher_match_native_model(tmp_path, monkeypatch, dtype, batch, request):
    """One CPU worker, five eight-token windows, under 64 MiB of weights and replay tensors."""
    from contextlib import ExitStack, contextmanager
    import json
    from prismaquant.pact_campaign_probe import capture_routes, projection_taps
    from prismaquant import pact_campaign_fisher
    from prismaquant.layer_major import reverse_fisher_batch
    from prismaquant.row_embedding import RowEmbedding
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, dense, stacks = boundary_draw(dtype)
    engram = model.model.layers[1].engram
    if batch == 2:
        fit = torch.cat((fit, fit[:1].flip(1)))
        monkeypatch.setattr(pact_campaign_fisher, "HEAD_CHUNK", 4)
        original = model(fit[:2]).logits
        path = tmp_path / "engram.safetensors"
        path.write_bytes(save({"embed": engram.embed.weight}))
        engram.embed = RowEmbedding((60, 32), [(path, "embed")], device="cpu", dtype=dtype)
        request.addfinalizer(engram.embed.close)
        assert engram.embed.weight.nbytes == 0 and torch.equal(model(fit[:2]).logits, original)
    assert stage._replay_layers(model) is not None
    visited = []

    @contextmanager
    def stream(i, ahead, workspace):
        assert model.lm_head._cached_fp32_weight is None
        assert workspace["device_bytes"] > 0
        if batch == 2:
            assert workspace["cpu_bytes"] > 0
        visited.append((i, ahead))
        yield

    roster = {i: [({n: m for n, m in dense.items() if n.startswith(f"model.layers.{i}.")}, stack)]
              for i, stack in stacks.items()}
    roster[None] = [({"lm_head": model.lm_head}, None)]

    def traces(batch):
        routes = capture_routes(model, {i: m for i, (m, _) in stacks.items()}, {"fit": fit}, batch=batch)
        return {m: tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights"))
                for i, (m, _) in stacks.items()}

    guard = SimpleNamespace(check=lambda *a, **kw: None)
    routes = traces(2)

    def grams(stream):
        return {k: (g.count, *g.host_tensors()) for chunk in stage._fit_layers(
            model, None, fit, roster, routes, 3, guard, 2, batch=2, stream=stream) for k, g in chunk.items()}

    with model.register_forward_hook(lambda *_: None):
        assert stage._replay_layers(model) is None
        expected = grams(None)
    actual = grams(stream)
    forward = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, None)]
    reverse = [(5, 4), (4, 3), (3, 2), (2, 1), (1, 0), (0, None)]
    assert visited == forward and expected.keys() == actual.keys()
    names = {n for units in actual for n in units}
    assert actual["lm_head",][0] == fit.numel() and dense.keys() <= names and len(names) == len(dense) + 6 * 12
    for k, (count, gram, prefix, peak) in expected.items():
        c, g, p, a = actual[k]
        assert (c, a) == (count, peak) and torch.equal(g, gram) and torch.equal(p, prefix), k

    routes = traces(batch)
    batches = fit.split(batch)
    shapes = {n: m.weight.shape for n, m in dense.items()}
    oracle, single = stage.OutputFisher(), stage.OutputFisher()
    for module, groups in stacks.values():
        for fisher in (oracle, single):
            fisher.record_routes(groups, routes[module][0], 4)
        for parent, experts in groups.items():
            for e, names in experts.items():
                parts = getattr(module, parent)[e].chunk(len(names), 0)
                shapes.update((n, part.shape) for n, part in zip(names, parts, strict=True))

    # Record signed gradients as well as sums at both KV owners, their consumers and the Engram projection.
    values, tap = {}, stage.OutputFisher.tap
    def record(self, names, out, *args, **kwargs):
        tap(self, names, out, *args, **kwargs)
        name = names[0]
        if name.endswith(("compressor.wkv", "engram.wkv", "attn.wo_b")):
            pair = [out.detach().clone()]
            values.setdefault(self, {}).setdefault(name, []).append(pair)
            out.register_hook(lambda grad: pair.append(grad.clone()))
    monkeypatch.setattr(stage.OutputFisher, "tap", record)

    def observe(names, x, w, out, rows=None, **_):
        if names == ("lm_head",) and batch == 2:
            # Native backward produces the whole gradient. Sum its rows in the head's four-token chunks.
            def reduce_head(grad):
                for chunk in grad.reshape(-1, 4, 32):
                    oracle.sums.setdefault("lm_head", torch.zeros(32)).add_(chunk.square().sum(0))
            out.register_hook(reduce_head)
        elif not names[0].endswith(".wo_a"):
            oracle.tap(names, out, rows)

    def stack_at(i, start, end):
        m, groups = stacks[i]
        return m, groups, lambda: tuple(t[start:end].reshape(-1, 2) for t in routes[m])

    with ExitStack() as hooks:
        for i, layer in enumerate(model.model.layers):
            hooks.enter_context(layer.attn.wo_b.register_forward_pre_hook(
                lambda _, args, i=i: oracle.tap((f"model.layers.{i}.attn.wo_a",), args[0])))
        for j, ids in enumerate(batches):
            packed = [stack_at(i, j * batch, (j + 1) * batch) for i in stacks]
            with projection_taps(dense, packed, observe):
                oracle.backward(model(ids).logits, len(ids))

    def observe_single(names, x, w, out, rows=None, **_):
        single.tap(names, out, rows, groups=getattr(dense.get(names[0]), "n_groups", None))

    @contextmanager
    def one_arg(i):
        assert model.lm_head._cached_fp32_weight is None
        visited.append(i)
        yield

    visited.clear()
    for j, ids in enumerate(batches):
        def taps(i):
            packed = [stack_at(i, j * batch, (j + 1) * batch)] if i is not None else []
            return projection_taps(roster[i][0][0], packed, observe_single)
        reverse_fisher_batch(model, ids, model.model.layers, taps, lambda *_: {}, single.pull_head, stream=one_arg)
    assert visited == [*range(6), *reversed(range(6))] * len(batches)

    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path))]))
    def fits(label, reserve_bytes, reserve_device_bytes):
        return not reserve_device_bytes or label == "Fisher head cast"
    setattr(fits, memory_management.SEPARATE_RESERVATIONS, True)
    guard.reservation_probe = lambda: fits
    weight = model.lm_head.weight
    cast, casts = weight.float, []
    def count_cast():
        casts.append(len(visited))
        return cast()
    monkeypatch.setattr(weight, "float", count_cast)
    results = {"batch": single}
    # The producer layout fits two full batches here. A third batch must start a new sweep.
    for tag, budget, sweeps in (("all", None, 1), ("split", (20 << 10) * batch * dtype.itemsize, 2)):
        visited.clear()
        casts.clear()
        results[tag] = stage._fit_fisher(model, fit, roster, routes, batch, guard, stream, sweep_budget_bytes=budget)
        assert visited == (forward + reverse) * sweeps
        assert casts == ([6] if sweeps == 1 else [6, 18])

    assert dense.keys() <= oracle.sums.keys()
    assert all(oracle.sums[f"model.layers.{i}.attn.compressor.wkv"].any() for i in (1, 3))
    assert len(values[oracle]) == 9
    for tag, fisher in results.items():
        assert fisher.tokens == oracle.tokens == fit.numel()
        assert torch.equal(fisher.generator.get_state(), oracle.generator.get_state())
        assert fisher.routed_counts == oracle.routed_counts
        assert fisher.sums.keys() == oracle.sums.keys()
        for k, v in oracle.sums.items():
            torch.testing.assert_close(fisher.sums[k], v, rtol=0, atol=0, msg=f"{tag} {k}")
        for name, pairs in values[oracle].items():
            assert len(pairs) == len(batches)
            for (x, g), (y, h) in zip(pairs, values[fisher][name], strict=True):
                assert torch.equal(x, y) and torch.equal(g, h), (tag, name)
    keys = {n: n for n in shapes}
    reference = stage._publish_fisher(oracle, tmp_path / "native", keys, shapes, fit.numel())
    for tag, fisher in results.items():
        result = stage._publish_fisher(fisher, tmp_path / tag, keys, shapes, fit.numel())
        assert result == reference and file_sha256hex(tmp_path / tag / "hout_diags.safetensors") == reference["sha256"]
    print(f"A6 {dtype} batch={batch} exact_grams={len(actual)} exact_fisher_diags={len(shapes)} sha256={reference['sha256']}")


@pytest.mark.parametrize("variant", ["shared", "bf16", "overwritten", "no_keys"])
def test_fisher_layout_matches_allocated_slabs(variant):
    """One CPU worker. Count actual slab storage on the seeded draw, under 64 MiB."""
    from prismaquant.hardware_tiers import Tier, planes
    from prismaquant.layer_major import reverse_fisher_sweep
    from prismaquant.model_runtime import genuine_weight_initialization
    from tests.deepseek_v41_fixtures import boundary_draw, tiny_model

    model, fit, *_ = boundary_draw(torch.bfloat16 if variant == "bf16" else torch.float32)
    if variant in ("overwritten", "no_keys"):
        sources = list(range(5)) if variant == "overwritten" else []
        with genuine_weight_initialization():
            model = tiny_model(compress_ratios=[3, 2, 2, 1, 1] if sources else [0] * 5,
                               kv_source_layer_ids=sources, index_source_layer_ids=sources, candidate_source_layer_id=-1)
    c = model.config.text_config
    layout = stage._fisher_plane_bytes(c, fit.shape[1], c.hc_mult, model.model.embed_tokens.weight.element_size())
    actual = []
    with stage.ExitStack() as scope:
        allocate = planes([Tier("device", 1, lambda _: True)], scope, "cpu")

        def place(*args):
            slab = allocate(*args)
            actual.append(next(iter(slab.slots.values())).untyped_storage().nbytes())
            return slab

        reverse_fisher_sweep(model, fit, model.model.layers, lambda *_: nullcontext(),
                             stage._fisher_planes(place, sum(layout) * len(fit)),
                             stage.OutputFisher().pull_head_chunks, batch=2)
    assert sorted(actual) == sorted(n * len(fit) for n in layout)


@pytest.mark.parametrize("tokens,rows", [(4096, 6), (8192, 3)])
def test_fisher_producer_budget_admits_one_group_at_64_gib(tokens, rows):
    from prismaquant.hardware_tiers import Tier

    kv = [2, 8, 14, 20, 26, 30]
    config = SimpleNamespace(num_hidden_layers=61, hidden_size=5120, hc_mult=4, head_dim=512,
                             index_head_dim=128, index_topk=2048, compress_ratios=[0] * 2 + [2] * 28 + [1] * 31,
                             kv_source_layer_ids=kv, index_source_layer_ids=[*kv, 34, 38, 42, 46, 50, 54, 58],
                             candidate_source_layer_id=30)
    layout = stage._fisher_plane_bytes(config, tokens, 4, 2)
    diff, selection = stage.auxiliary_bytes(config, tokens, 4, 2)
    old = 64 * (tokens * 5120 * 4 * 2 + diff) + 62 * selection
    assert 0.23 < 1 - sum(layout) / old < 0.36
    assert 63 << 30 < rows * sum(layout) <= 64 << 30 < rows * old
    tier = Tier("device", 1, lambda _: True)
    assert list(stage._fisher_slices([range(rows)], [tier], layout, 64 << 30)) == [(0, slice(0, rows))]
    with pytest.raises(ValueError, match="one Fisher group"):
        list(stage._fisher_slices([range(rows)], [tier], old, 64 << 30))


def test_fisher_tensor_decoder_and_selective_key_producers():
    c = SimpleNamespace(num_hidden_layers=4, hidden_size=16)
    assert stage._fisher_plane_bytes(c, 8, 1, 2) == (1024, 256, 256, 256)
    # Two compressed keys (four and eight rows), one reused cotangent and no index state.
    c.hc_mult, c.head_dim, c.compress_ratios = 4, 32, [2, 2, 1, 1]
    c.kv_source_layer_ids, c.index_source_layer_ids = [0, 2], []
    base = sum(stage._fisher_plane_bytes(c, 8, 4, 2))
    assert base == 5 * 1024 + 2 * 256 + 4 * 128 + 256 + 512 + 512
    c.index_source_layer_ids, c.index_head_dim, c.index_topk = [0, 1, 3], 16, 3
    # The second indexer reuses index_k. The final block emits no state.
    assert sum(stage._fisher_plane_bytes(c, 8, 4, 2)) == base + 128 + 2 * 192
    c.candidate_source_layer_id = 1
    assert sum(stage._fisher_plane_bytes(c, 8, 4, 2)) == base + 128 + 2 * 192 + 32


def test_fisher_slices_charge_pinned_allocations_only():
    from prismaquant.hardware_tiers import Tier

    batches = [range(i, i + 1) for i in range(3)]
    for name in ("device", "directory", "pinned"):
        tier = Tier(name, 1, lambda n: n <= 129)
        slices = list(stage._fisher_slices(batches, [tier], 43, 129))
        assert slices == ([(0, slice(0, 2)), (2, slice(2, 3))] if name == "pinned" else [(0, slice(0, 3))])
    # Two rows need 16 + 8 pinned bytes for two slabs even though their data totals 16 bytes.
    pinned = Tier("pinned", 1, lambda n: n <= 16)
    assert list(stage._fisher_slices(batches[:2], [pinned], (5, 3), 16)) == [(0, slice(0, 1)), (1, slice(1, 2))]


@pytest.mark.parametrize("unified", [False, True])
def test_fisher_tiers_reserve_the_stream_window_and_bind_only_available_hcas(tmp_path, monkeypatch, unified):
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.hardware_tiers import Capability
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, *_ = boundary_draw()
    tiers, bound = [], []
    monkeypatch.setattr(stage, "capability", lambda _: Capability("cuda", unified, 1024))
    monkeypatch.setattr(probe, "_stage1_layer_bytes", lambda *a: 128)
    monkeypatch.setattr(stage, "_fisher_slices", lambda _, ts, *a: tiers.extend(ts) or ())

    def fits(label, reserve_bytes, reserve_device_bytes):
        return reserve_device_bytes <= 1024 and reserve_bytes <= 256

    def binder(hca):
        if hca == "missing":
            raise LookupError(hca)
        return lambda address, size: bound.append((hca, address, size))

    setattr(fits, memory_management.SEPARATE_RESERVATIONS, True)
    monkeypatch.setattr(stage, "hca_binder", binder)
    scratch = [dict(path=str(tmp_path / hca), bytes_per_second=rate, rdma=True, max_bytes=1 << 20, hca=hca)
               for hca, rate in (("missing", 3), ("mlx5_0", 2))]
    scratch.append(dict(path=str(tmp_path), bytes_per_second=1))
    guard = SimpleNamespace(reservation_probe=lambda: fits)
    stream = partial(nullcontext)
    stream.window = SimpleNamespace(sizes=[768, 512], cpu=192, device=64)
    replica = stage.Replica(model, fit, {}, {}, guard, stream)
    stage._sweep_fisher(replica, 1, stage.OutputFisher(), scratch=scratch)
    device, *host, rdma, disk = tiers
    assert device.admits(128) and not device.admits(129)
    assert device.max_bytes == (256 << 20 if unified else float("inf"))
    assert [t.name for t in host] == ([] if unified else ["pinned"])
    assert disk.name == str(tmp_path) and disk.host_fits(64) and not disk.host_fits(65)
    assert rdma.name == str(tmp_path / "mlx5_0") and disk.numa_bind is None
    rdma.numa_bind(4096, 8192)
    assert bound == [("mlx5_0", 4096, 8192)]


def test_fisher_window_uses_the_admitted_teacher_decode_and_plain_layer_sizes(monkeypatch):
    from prismaquant import pact_campaign_probe as probe

    layers = [torch.nn.Linear(n, 1, bias=False, device="meta", dtype=torch.float32) for n in (2, 7, 3)]
    layers[0].register_buffer("extra", torch.empty(24, dtype=torch.uint8, device="meta"))
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    guard = SimpleNamespace(device=torch.device("cpu"), check=None, reservation_probe=None)
    replica = stage.Replica(model, None, {}, {}, guard)
    assert stage._fisher_window(replica) == (0, 0, 0)
    assert stage._fisher_window(replica._replace(stream=nullcontext)) == (32, 0, 0)
    layers.clear()
    assert stage._fisher_window(replica._replace(stream=nullcontext)) == (0, 0, 0)
    monkeypatch.setattr(probe, "streamed_teacher", lambda *a, **kw: (
        model, None, None, None, None, dict, (200, 80), lambda: (0, 0)))
    with probe.capture_teacher({}, {}, None, None, guard, force_streamed=True) as (_, _, stream):
        assert stage._fisher_window(replica._replace(stream=stream)) == (200, 0, 80)


def test_fisher_replicas_charge_only_pending_work_in_each_pool():
    layer = torch.nn.Linear(2, 1, bias=False, dtype=torch.float32, device="meta")
    first = SimpleNamespace(window=SimpleNamespace(sizes=[8, 8], device=6, cpu=3), inflight=lambda: (14, 3))
    second = SimpleNamespace(window=(12, 4), inflight=None)
    a, b = (stage.Replica(object(), None, {}, {}, None, source) for source in (first, second))
    window = stage._FisherSources([a, b])
    # Five bytes of replay per replica. Only the first decoder needs more space than replay.
    assert window.charge(a.model, 5, cpu=True) == (0, 38)
    with window.installed(a, layer), window.installed(b, layer):
        # Both layers hold eight bytes. The second can still grow by four.
        assert window.charge(a.model, 5, cpu=False) == (19, 7)
        assert window.charge(b.model, 5, cpu=False) == (9, 7)
        assert window.charge(b.model, 5, cpu=True) == (0, 35)
    assert window.charge(a.model, 5, cpu=True) == (0, 38)


@pytest.mark.parametrize("kind,share,owner", [("cuda", 1, 0), ("cuda", 2, 0), ("cpu", 2, 1), ("cuda", 2, 1)])
def test_fisher_waits_for_a_partly_loaded_expert_stack(monkeypatch, capsys, kind, share, owner):
    """Two CPU sweeps and one loader, under 128 MiB. The guard models GiB of FP8 source data."""
    from concurrent.futures import ThreadPoolExecutor, wait
    from contextlib import contextmanager
    from copy import deepcopy
    from threading import Event, Lock
    from prismaquant import pact_campaign_probe as probe
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, *_ = boundary_draw()
    gib = 1 << 30
    ahead_of, context = [1], SimpleNamespace(_inflight={}, _inflight_lock=Lock())
    ready, waiting, released = Event(), Event(), Event()

    def inflight():
        with context._inflight_lock:
            read = context._inflight.get(ahead_of[0])
        return (10 * gib, gib) if read and not read.done() else (0, 0)

    def fits(label, reserve_bytes, reserve_device_bytes):
        # Chunk one holds almost all of the next 8 GiB layer. The last chunk releases host staging.
        pending = any(inflight())
        stack = 8 * gib - (gib // 8 if pending else 0)
        if kind == "cpu":
            held = 16 * gib + stack if context._inflight else 0
            return held + reserve_bytes + reserve_device_bytes <= 39 * gib
        held = 8 * gib + (0 if owner else stack) if context._inflight else 0
        host = gib if owner and pending else 0
        return host + reserve_bytes <= share * gib + gib // 2 and held + reserve_device_bytes <= 24 * gib

    setattr(fits, memory_management.SEPARATE_RESERVATIONS, True)
    guard = SimpleNamespace(check=lambda *a, **k: None, reservation_probe=lambda: fits)

    def replica(m, index):
        source = partial(nullcontext)
        source.window = SimpleNamespace(sizes=[8 * gib] * 2, cpu=gib, device=2 * gib)
        source.inflight = inflight if index == owner else None
        roster = {0: [({"attn.wo_b": m.model.layers[0].attn.wo_b}, None)], None: [({"lm_head": m.lm_head}, None)]}
        return stage.Replica(m, fit, roster, {}, guard, source)

    home = replica(model, 0)
    expected = stage._fit_fisher(*home[:4], 1, guard)
    capsys.readouterr()
    peers = [replica(deepcopy(model), 1)] if share == 2 else []
    installed = stage._FisherSources.installed

    @contextmanager
    def first_layer(window, replica, layer):
        with installed(window, replica, layer):
            if layer is not replica.model.model.layers[0] or released.is_set():
                yield
            elif replica.model is not model:
                ready.set()
                assert released.wait(30)
                yield
            else:
                assert not peers or ready.wait(30)
                target = [home, *peers][owner].model.model.layers[1]

                def finish():
                    assert waiting.wait(30)
                    with window.lock, context._inflight_lock:
                        return target

                context._inflight[1] = pool.submit(finish)
                try:
                    yield
                    assert waiting.is_set() and context._inflight[1].done()
                    assert context._inflight[1].result(timeout=30) is target
                finally:
                    waiting.set()
                    context._inflight.clear()
                    released.set()

    def wait_for_read(futures):
        assert futures == [context._inflight[1]] and not futures[0].done()
        waiting.set()
        assert not wait(futures, timeout=30).not_done

    monkeypatch.setattr(stage, "wait", wait_for_read)
    monkeypatch.setattr(stage._FisherSources, "installed", first_layer)
    monkeypatch.setattr(stage, "capability", lambda _: memory_management.Capability(kind, kind == "cpu", 24 * gib))
    monkeypatch.setattr(stage, "_layer_bytes", lambda _: 8 * gib)
    monkeypatch.setattr(probe, "_stage1_layer_bytes", lambda *a: 5 * gib)
    with ThreadPoolExecutor(max_workers=1) as pool:
        actual = stage._fit_fisher(*home[:4], 1, guard, home.stream, peers=peers)
    assert f"boundary.pre_mix plane: {512 // share} bytes on tier device" in capsys.readouterr().out
    assert actual.tokens == fit.numel() and actual.sums.keys() == expected.sums.keys() == {"attn.wo_b", "lm_head"}
    for name, value in expected.sums.items():
        assert value.any() and torch.equal(actual.sums[name], value)


def test_fisher_lazy_plane_leaves_room_for_pending_decode(monkeypatch):
    """One CPU worker, under 64 MiB. Only the placement requests use GiB."""
    from prismaquant import hardware_tiers, layer_major, pact_campaign_probe as probe
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, *_ = boundary_draw()
    gib = 1 << 30
    monkeypatch.setattr(stage, "capability", lambda _: hardware_tiers.Capability("cuda", False, 24 * gib))
    monkeypatch.setattr(stage, "_layer_bytes", lambda _: 8 * gib)
    monkeypatch.setattr(probe, "_stage1_layer_bytes", lambda *a: 5 * gib)
    monkeypatch.setattr(hardware_tiers, "_Slab", lambda *args: "pinned" if args[-1] else "device")
    held, pending = 0, (0, 0)

    def fits(label, reserve_bytes, reserve_device_bytes):
        return reserve_bytes <= 3 * gib and held + reserve_device_bytes <= 24 * gib

    setattr(fits, memory_management.SEPARATE_RESERVATIONS, True)
    guard = SimpleNamespace(reservation_probe=lambda: fits)
    source = partial(nullcontext)
    source.window = SimpleNamespace(sizes=[8 * gib] * 2, cpu=gib, device=2 * gib)
    source.inflight = lambda: pending
    source.inflight.wait = lambda: pytest.fail("a pinned plane must not wait for the prefetch")

    def sweep(model, ids, layers, taps, place, pull, *, stream, **kwargs):
        nonlocal held, pending

        def finish():
            nonlocal held, pending
            held, pending = 17 * gib, (0, 0)

        with stream(0, 1):
            held, pending = 8 * gib, (10 * gib, gib)
            # 8 GiB installed, 8 + 2 GiB pending and 5 GiB for replay leave 1 GiB.
            assert place("boundary.pre_mix", (2 * gib,), torch.uint8, [(0, 0)]) == "pinned"
            assert place("boundary.key", (gib,), torch.uint8, [(0, 0)]) == "device"
            del source.inflight.wait
            held = 15 * gib
            with pytest.raises(RuntimeError, match="no scratch tier admits the blocked plane"):
                place("blocked", (512,), torch.uint8, [(0, 0)])
            source.inflight.wait = finish
            assert place("cotangent.pre_mix", (2 * gib,), torch.uint8, [(0, 0)]) == "device"

    monkeypatch.setattr(layer_major, "reverse_fisher_sweep", sweep)
    stage._fit_fisher(model, fit, {}, {}, 1, guard, source)


def test_fisher_scratch_refuses_a_partial_group_and_incomplete_routes(tmp_path, monkeypatch):
    from prismaquant.hardware_tiers import Tier
    from tests.deepseek_v41_fixtures import boundary_draw
    from tests.native_source_contract_fixtures import producer_cpu_guard

    batches = [range(2), range(2, 4), range(4, 5)]
    tiers = [Tier("device", 1, lambda size: size <= 300)]
    assert list(stage._fisher_slices(batches, tiers, 100, 500)) == [(0, slice(0, 2)), (1, slice(2, 5))]
    stripe = [Tier(path, 2, lambda size: size <= 300) for path in ("first", "second")]
    assert list(stage._fisher_slices(batches, stripe, 100, 500)) == [(0, slice(0, 5))]
    place = stage._fisher_planes(lambda *_: {}, 16)
    place("hidden", (1, 4), torch.bfloat16, [(0, 0), (0, 1)])
    with pytest.raises(ValueError, match="tail exceeds"):
        place("tail", (1, 1), torch.float32, [(0, 0)])
    for size in (0, -1, True, 199):
        with pytest.raises(ValueError, match="sweep budget|one Fisher group"):
            list(stage._fisher_slices(batches, tiers, 100, size))
    with pytest.raises(ValueError, match="one Fisher group"):
        list(stage._fisher_slices(batches, [], 100, 500))

    model, fit, _, stacks = boundary_draw()
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    roster = {1: [({}, stacks[1])]}
    with pytest.raises(ValueError, match="trace for each routed stack"):
        stage._fit_fisher(model, fit, roster, {}, 2, guard)
    # Suppress the route tap even though the stack is present and has a trace.
    module, _ = stacks[1]
    trace = {module: (torch.zeros(4, 8, 2, dtype=torch.long), torch.ones(4, 8, 2))}
    monkeypatch.setattr(stage, "projection_taps", lambda *_: stage.nullcontext())
    with pytest.raises(ValueError, match="missed a routed stack"):
        stage._fit_fisher(model, fit, roster, trace, 2, guard)


def test_head_sweep_owns_one_cast_and_preserves_chunk_hooks(monkeypatch):
    from weakref import ref
    from tests.deepseek_v41_fixtures import boundary_draw
    from prismaquant import pact_campaign_fisher as fisher

    model, _, _, _ = boundary_draw(torch.bfloat16)
    head = model.lm_head
    monkeypatch.setattr(fisher, "HEAD_CHUNK", 3)
    inputs = torch.randn(3, 8, 32, generator=torch.Generator().manual_seed(6403)).bfloat16()
    casts, charges = [], []
    cast = head.weight.float
    def counted():
        casts.append(1)
        return cast()
    monkeypatch.setattr(head.weight, "float", counted)

    def collect(admit):
        casts.clear()
        capture, chunks = fisher.OutputFisher(), []
        def hook(module, args, out):
            chunks.append(out.detach())
            capture.tap(("head",), out)

        with head.register_forward_hook(hook), head.fp32_weight_cache(reserve=lambda size: charges.append(size) or admit):
            gradients = [capture.pull_head(x, head) for x in inputs.split(2)]
            if admit:
                held = ref(head._cached_fp32_weight)
                assert held().dtype == torch.float32 and held().nbytes == 4096
        assert head._cached_fp32_weight is None
        if admit:
            assert held() is None
        assert len(casts) == (1 if admit else 9)
        assert [x.shape[1] for x in chunks] == [3, 3, 2] * 3
        return torch.cat(chunks, 1), torch.cat(gradients), capture.sums["head"], capture.generator.get_state()

    for cached, uncached in zip(collect(True), collect(False), strict=True):
        torch.testing.assert_close(cached, uncached, atol=0, rtol=0)
    assert charges == [4096, 4096]
    casts.clear()
    fisher.OutputFisher().pull_head(inputs, head)
    assert len(casts) == 1 and head._cached_fp32_weight is None
    with pytest.raises(RuntimeError, match="abort"):
        with head.fp32_weight_cache():
            assert head._cached_fp32_weight is not None
            raise RuntimeError("abort")
    assert head._cached_fp32_weight is None and list(head.state_dict()) == ["weight"]


def test_stage1b_encoder_metric_reads_a_real_capture_by_projection_name(tmp_path, monkeypatch):
    """R1 P1-05: EncoderMetric reads H (the capture's Gram over its count) and h of a real capture, dense and expert."""
    from prismaquant.pact_campaign_io import read_tensors
    from prismaquant.pact_campaign_wire import _hout_unit
    from prismaquant.pact_stage1b import EncoderMetric
    from prismaquant.tessera_calibration_cache import open_hessian_reference

    model, fit, _ = fit_fixture(tmp_path, monkeypatch, "", 1)
    grad_forward(model, monkeypatch)
    spec = campaign_json((tmp_path / "spec.json").read_bytes()) | {"capture_hout_diag": True}
    out = tmp_path / "out"
    out.mkdir()
    stage.capture_hessians(spec, tmp_path, out, final_output=out)
    plan = read_pin(tmp_path, spec["plan_inputs"])
    encoder = read_tensors(tmp_path, spec["fit_ids"])["input_ids"]
    b2 = write(tmp_path, "b2_ids.safetensors", save({"input_ids": encoder + int(encoder.max()) + 1}))
    receipt = dict(path="out/hessians.json", sha256=file_sha256hex(out / "hessians.json"))
    unit_of = partial(_hout_unit, plan)
    draws = dict(encoder_capture=receipt, encoder_ids=spec["fit_ids"], fit_ids=b2)
    metric = EncoderMetric(tmp_path, draws, unit_of, read_tensors(tmp_path, b2)["input_ids"], "all")
    with pytest.raises(ValueError, match="not of the B2 scope 'completion'"):  # R2 #5: an all-token Fisher.
        EncoderMetric(tmp_path, draws, unit_of, read_tensors(tmp_path, b2)["input_ids"], "completion")
    captured = campaign_json((out / "hessians.json").read_bytes())
    counts = read_pin(out, captured["census"])["counts"]
    fisher = read_tensors(out, captured["hout_diags"])
    names = [next(n for n in plan["source_keys"] if n not in plan["expert_units"]), next(iter(plan["expert_units"]))]
    with open_hessian_reference(out / "hessian_capture.references.json") as owner:
        for name in names:
            hess, h = metric(name)
            unit = unit_of(name)
            reference = owner[unit].double()  # Tessera's reader of the same commitment.
            assert torch.allclose(hess * max(counts[unit], 1), reference, rtol=1e-12, atol=0)
            assert torch.equal(h, fisher[unit].double())
    from prismaquant.trace_disjointness import TraceDisjointnessError
    with pytest.raises(TraceDisjointnessError, match="encoder rows"):  # The capture's own draw cannot be the B2 draw.
        EncoderMetric(tmp_path, draws, unit_of, encoder, "all")


def test_token_weighted_and_damped_gradient_gram_contracts():
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(2, 5, 8, generator=gen)
    w = torch.tensor([[0.0, 0.5, 2.0, 1.5, 0.0], [3.0, 0.0, 0.25, 0.0, 1.0]])
    h_grad = stage.token_weighted_gram(x, w)
    expected = torch.einsum("bti,btj,bt->ij", x.double(), x.double(), w.double())
    assert torch.allclose(h_grad.double(), expected, rtol=0, atol=2 ** -20 * float(expected.abs().max()))
    assert torch.equal(h_grad, h_grad.T)

    h_all = stage.token_weighted_gram(x, torch.ones(2, 5))
    # Exact boundary identities: blend=0 returns uniform_gram; blend=0.5 preserves trace(uniform_gram).
    assert torch.allclose(stage.damped_gradient_gram(h_all, h_grad, blend=0.0), h_all, atol=1e-6)
    assert torch.allclose(stage.damped_gradient_gram(h_all, torch.zeros_like(h_all), blend=0.5), h_all, atol=1e-6)
    damped = stage.damped_gradient_gram(h_all, h_grad, blend=0.5)
    scale = float(h_all.double().diagonal().sum() / h_grad.double().diagonal().sum())
    expected_damped = (0.5 * h_all.double() + 0.5 * h_grad.double() * scale).float()
    assert torch.allclose(damped, expected_damped, rtol=1e-6, atol=1e-6)
    assert float(damped.diagonal().sum()) == pytest.approx(float(h_all.diagonal().sum()), rel=1e-5)
    assert torch.equal(damped, damped.T)

    with pytest.raises(ValueError, match="nonnegative weights"):
        stage.token_weighted_gram(x, -torch.ones(2, 5))
    with pytest.raises(ValueError, match="nonnegative weights"):
        stage.token_weighted_gram(x, torch.ones(2, 5, dtype=torch.bool))
    with pytest.raises(ValueError, match="positive uniform_gram trace"):
        stage.damped_gradient_gram(torch.zeros_like(h_all), h_grad, blend=0.5)
    for bad_blend in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError, match="blend"):
            stage.damped_gradient_gram(h_all, h_grad, blend=bad_blend)


def test_completion_scope_masks_terminal_input_grams_without_masking_inner_layers(tmp_path, monkeypatch):
    """A/B #4: completion-scoped capture masks exact zero-gradient terminal inputs (lm_head) while keeping
    inner-layer KV-carrying input Grams unmasked."""
    from prismaquant.tessera_calibration_cache import open_hessian_reference

    model, fit, _ = fit_fixture(tmp_path, monkeypatch, "", 1)
    grad_forward(model, monkeypatch)
    spec = campaign_json((tmp_path / "spec.json").read_bytes()) | {"capture_hout_diag": True}

    # Logit t predicts token t + 1: completion logit positions are (0, 0) and (0, 1) -> count == 2 (not 6).
    mask = torch.tensor([[False, True, True], [False, False, False]])
    ids = write(tmp_path, "fit-masked-gram.safetensors", save(dict(input_ids=fit, completion_mask=mask)))
    routes = read_pin(tmp_path, spec["route_capture"])
    routes["inputs"]["fit_ids"] = ids
    masked = spec | {
        "fit_ids": ids,
        "route_capture": write(tmp_path, "routes-masked-gram.json", codec.encoded(routes)),
    }

    out_all = tmp_path / "all_scope"
    out_all.mkdir()
    stage.capture_hessians(masked | {"token_scope": "all"}, tmp_path, out_all, final_output=out_all)
    census_all = read_pin(out_all, campaign_json((out_all / "hessians.json").read_bytes())["census"])

    out_comp = tmp_path / "comp_scope"
    out_comp.mkdir()
    stage.capture_hessians(masked, tmp_path, out_comp, final_output=out_comp)
    census_comp = read_pin(out_comp, campaign_json((out_comp / "hessians.json").read_bytes())["census"])

    assert "terminal_input_gram_token_scope" not in census_all
    assert "terminal_input_gram_units" not in census_all
    assert census_comp["terminal_input_gram_token_scope"] == "completion"
    assert census_comp["terminal_input_gram_units"] == ["lm_head"]
    assert census_all["counts"]["model.language_model.dense"] == fit.numel() == 6
    assert census_comp["counts"]["model.language_model.dense"] == fit.numel() == 6
    assert census_all["counts"]["lm_head"] == fit.numel() == 6
    assert census_comp["counts"]["lm_head"] == 2

    # Independently capture the exact lm_head input rows for sequence 0 positions [0, 1] and verify the Gram.
    seen_head_inputs = []
    hook = model.lm_head.register_forward_pre_hook(lambda _m, args: seen_head_inputs.append(args[0].detach().clone()))
    with torch.no_grad():
        model(input_ids=fit[0:1], use_cache=False)
    hook.remove()
    expected_head_gram = seen_head_inputs[0].reshape(-1, 2)[:2].float().T @ seen_head_inputs[0].reshape(-1, 2)[:2].float()
    with open_hessian_reference(out_comp / "hessian_capture.references.json") as owner_comp, \
         open_hessian_reference(out_all / "hessian_capture.references.json") as owner_all:
        assert torch.allclose(owner_comp["lm_head"], expected_head_gram, rtol=1e-5, atol=1e-6)
        assert not torch.allclose(owner_comp["lm_head"], owner_all["lm_head"])
        assert torch.allclose(owner_comp["model.language_model.dense"], owner_all["model.language_model.dense"])

    # Direct _FitGram check when the first batch has zero active positions and the second has active positions.
    g = stage._FitGram(4)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    lmask = torch.tensor([[False, False, False], [True, False, True]])
    g.accumulate(x[0:1], 4, row_mask=lmask[0:1])
    g.accumulate(x[1:2], 4, row_mask=lmask[1:2])
    assert g.visits == 2 and g.count == 2
    expected_g = x[1, [0, 2]].T @ x[1, [0, 2]]
    assert torch.allclose(g.hessian, expected_g, atol=1e-6)

    # Terminal MLP matcher includes dense & shared-expert FFN projections and excludes routed experts, routers & attn.
    for positive in (
        "model.layers.35.mlp.gate_proj",
        "model.layers.35.mlp.up_proj",
        "model.layers.35.mlp.down_proj.weight",
        "model.layers.39.mlp.shared_expert.gate_proj",
        "model.layers.39.feed_forward.w2",
    ):
        assert stage._is_final_mlp_projection(positive), positive
    for negative in (
        "model.layers.39.mlp.experts.0.gate_proj",
        "model.layers.39.feed_forward.experts.3.w2",
        "model.layers.39.mlp.gate",
        "model.layers.35.self_attn.q_proj",
        "model.layers.35.self_attn.o_proj",
    ):
        assert not stage._is_final_mlp_projection(negative), negative
