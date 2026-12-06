"""The campaign's published fit reference is an input to both Tessera consumers."""
from concurrent.futures import Future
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
    assert teacher.reservations["before fit Hessian pass"] == [400]
    assert len(teacher.reservations["before fit Hessian writes"]) == 1
    assert min(teacher.reservations["before fit Hessian writes"]) >= stage.FINITE_SCRATCH_BYTES
    assert teacher.calls == len(fit)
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
    # Use the authenticated open file directly on fleet hosts. Tessera normally reopens it through procfs for mmap.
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


def test_zero_routes_at_tessera_publication(tmp_path, monkeypatch, capsys):
    from tessera import hessian_capture
    from tessera.errors import GrammarError
    from tessera.compensate import regularize_hessian
    from tessera.export import ActivationSource
    from prismaquant.tessera_reuse_authority import CANONICAL_CAPTURE

    fit_fixture(tmp_path, monkeypatch, "zero", 2)
    out = tmp_path / "out"
    argv = ["capture-hessians", str(tmp_path / "spec.json"), str(out)]
    write_reference = stage.cache.write_hessian_reference
    def check_omission(path, descriptor):
        commitments = {name: identity for name, identity in descriptor["hessians"].items()
                       if descriptor["counts"][name] > 0}
        digest = hessian_capture.capture_sha256_from_units(descriptor["provenance"],
            {name: identity["sha256"] for name, identity in commitments.items()})
        subset = descriptor | dict(hessians=commitments, capture_sha256=digest,
                                   rows=[dict(units=sorted(commitments), capture_sha256=digest)])
        with pytest.raises(GrammarError, match="counts/roster differ"):
            write_reference(path, subset)
        write_reference(path, descriptor)
    monkeypatch.setattr(stage.cache, "write_hessian_reference", check_omission)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(argv)
    assert err.value.code == 2 and "counts/roster differ" in capsys.readouterr().err
    assert not out.exists()

    # Exercise the proposed census and payload rules in Tessera's reader.
    monkeypatch.setattr(stage.cache, "write_hessian_reference", write_reference)
    import inspect
    import textwrap
    def patch_reader(*patches):
        from contextlib import closing
        from itertools import chain, repeat
        import struct
        import torch
        from tessera.export import ActivationSource
        from prismaquant.digests import DIRECT_ASCII_SPACED_STRICT, chunks_sha256hex

        def zero_max_abs(value):
            if type(value) is int:
                return value == 0
            return (type(value) is float and
                    struct.unpack(">Q", struct.pack(">d", value))[0] & 0x7FFFFFFFFFFFFFFF == 0)

        class RoundedZero(float):
            pass

        def census_float(token):
            value = float(token)
            if zero_max_abs(value) and any(d in "123456789" for d in token.lower().partition("e")[0]):
                return RoundedZero(value)
            return value

        def require_zero_gram(gram, message):
            if bool(torch.any(gram.resolve_neg().view(torch.int32))):
                raise hessian_capture.GrammarError(message)

        def checked_commitment(reader, name):
            item = reader._document['hessians'][name]
            if reader._document['counts'][name] == 0:
                columns = reader._canonical['identity']['units'][name][1]
                header = DIRECT_ASCII_SPACED_STRICT.encoded(dict(dtype='torch.float32', shape=[columns]*2))
                blocks, rest = divmod(4*columns**2, 65536)
                digest = chunks_sha256hex(chain((header, b'\0'), repeat(bytes(65536), blocks), (bytes(rest),)))
                if item['sha256'] != digest:
                    raise hessian_capture.GrammarError(f'{name}: zero-count Hessian commitment requires +0.0')
            return item

        def refit_diagonal(H, captured):
            h = H.diagonal()
            dtype = {torch.float32: torch.int32, torch.float64: torch.int64,
                     torch.float16: torch.int16, torch.bfloat16: torch.int16}.get(captured.dtype)
            bits = (H if dtype is None else captured).contiguous().view(dtype or torch.int32)
            return h / h.mean() if (bits & torch.iinfo(bits.dtype).max).any() else torch.ones_like(h)

        helpers = dict(zero_max_abs=zero_max_abs, census_float=census_float, closing=closing,
                       require_zero_gram=require_zero_gram, checked_commitment=checked_commitment,
                       refit_diagonal=refit_diagonal)
        for method, *changes in patches:
            owner = ActivationSource if method == "for_unit" else hessian_capture.ReferenceHessians
            original = getattr(owner, method)
            source = textwrap.dedent(inspect.getsource(original))
            for old, new in changes:
                assert source.count(old) == 1
                source = source.replace(old, new)
            namespace = {}
            exec(source, original.__globals__ | helpers, namespace)
            monkeypatch.setattr(owner, method, namespace[method])

    patch_reader(
        ("__init__", ("p['census']['sha256'])", "p['census']['sha256'], parse_float=census_float)")),
        ("_metadata", ("cap, expected=None):", "cap, expected=None, *, parse_float=None):"),
         ("object_pairs_hook=_pairs)", "object_pairs_hook=_pairs, parse_float=parse_float)")),
        ("_validate",
        ("p['counts'] != census.get('counts') or",
         "not isinstance(census.get('counts'), dict) or\n"
         "            not all(type(n) is int and n >= 0\n"
         "                    for counts in (p['counts'], census['counts']) for n in counts.values()) or\n"
         "            p['counts'] != census['counts'] or"),
        ("            not all(_positive(n) for n in p['counts'].values()) or\n", ""),
        ("    provenance = p['provenance']", "    for name, count in p['counts'].items():\n"
         "        if count == 0 and not zero_max_abs(census['max_abs'][name]):\n"
         "            raise GrammarError('nonzero census maximum at zero count')\n    provenance = p['provenance']"),
        ("        paths.add(path)", "        paths.add(path)\n"
         "        if p['counts'][name] == 0:\n"
         "            with closing(_HeldFile(path, cap=self._policy['max_file_bytes'])) as held:\n"
         "                if 4*shape[1]**2 > held.stat.st_size:\n"
         "                    raise GrammarError(f'{name}: zero-count Hessian width exceeds its canonical file size')")),
        ("committed_units", ("{name:item['sha256'] for name,item in self._document['hessians'].items()}",
         "{name: checked_commitment(self, name)['sha256'] for name in self._document['hessians']}")),
        ("commitment", ("item = self._document['hessians'][name]", "item = checked_commitment(self, name)")))
    patch_reader(
        ("_read_and_verify", ("        if self._resident is not None:",
         "        resident = self._resident is not None\n"
         "        count = self._document['counts'][name]\n"
         "        if resident and (count > 0 or name in self._verified):"),
         ("payload['max_abs'] != self._census['max_abs'][name] or\n"
          "                    not math.isfinite(float(payload['max_abs']))",
          "(not zero_max_abs(payload['max_abs']) if count == 0 else\n"
          "                     payload['max_abs'] != self._census['max_abs'][name] or\n"
          "                     not math.isfinite(float(payload['max_abs'])))"),
         ("            # Detach the returned H",
          "            if count == 0:\n"
          "                require_zero_gram(H, 'nonzero capture statistics at zero count')\n"
          "            # Detach the returned H"),
         ("            return result, expected['sha256']",
          "            if resident:\n"
          "                return self._resident_unit(name, expected), None\n"
          "            return result, expected['sha256']")),
        ("_resident_unit", ("    if name not in self._resident_finite:",
         "    if self._document['counts'][name] == 0:\n"
         "        require_zero_gram(H, 'resident Hessian must contain only +0.0 at zero count')\n"
         "    elif name not in self._resident_finite:")),
        ("for_unit", ("    H = H.to(device=device, dtype=torch.float32)",
         "    captured = H\n    H = H.to(device=device, dtype=torch.float32)"),
         ('        h = H.diagonal()\n        kwargs["refit_metric"] = (h / h.mean()).pow(alpha)',
          '        kwargs["refit_metric"] = refit_diagonal(H, captured).pow(alpha)'),
         ('        h = H.diagonal()\n        kwargs["refit_metric_trailing"] = (h / h.mean()).pow(alpha)',
          '        kwargs["refit_metric_trailing"] = refit_diagonal(H, captured).pow(alpha)')))
    pact_campaign.main(argv)
    census = campaign_json((out / "census.json").read_bytes())
    manifest = campaign_json((out / "capture_manifest.json").read_bytes())
    zeros = {f"model.language_model.layers.{layer}.mlp.experts.1.{role}" for layer in range(2)
             for role in ("gate_proj", "up_proj", "down_proj")}
    assert {name for name, count in census["counts"].items() if count == 0} == zeros
    assert manifest["identity"]["unrouted_experts"] == sorted(zeros)
    zero = min(zeros)
    ref = out / "hessian_capture.references.json"
    descriptor = campaign_json(ref.read_bytes())
    for value in (False, 0.0):
        counts = census["counts"] | {zero: value}
        suffix = type(value).__name__ + ".json"
        bad_census = write(out, "invalid-census-" + suffix, codec.encoded(census | dict(counts=counts)))
        identity = manifest["identity"] | dict(census_sha256=bad_census["sha256"])
        bad_manifest = write(out, "invalid-manifest-" + suffix, codec.encoded(manifest | dict(identity=identity)))
        with pytest.raises(GrammarError, match="counts/roster differ"):
            write_reference(out / "invalid-reference.json", descriptor | dict(
                census=dict(path=str(out / bad_census["path"]), sha256=bad_census["sha256"]),
                canonical_capture=dict(path=str(out / bad_manifest["path"]), sha256=bad_manifest["sha256"])))
    load = load_hessian_descriptors(monkeypatch)
    with stage.cache.open_hessian_reference(ref) as owner:
        for name in zeros:
            path = out / manifest["entries"][name]["path"]
            payload = load(path, weights_only=True)
            x, h = stage.cache._validate_tensors(name, payload, census, 2)
            assert x.shape == (0, 2) and x.dtype == torch.float32
            assert torch.equal(h, torch.zeros(2, 2)) and payload["max_abs"] == 0.0
            assert torch.equal(owner[name], h)
            assert torch.equal(regularize_hessian(h, count=owner.counts[name]), 1.025 * torch.eye(2))
        resident = {name: owner[name] for name in owner}
    for gram, valid in ((torch.zeros(2, 2), True), (torch.eye(2), False), (-torch.zeros(2, 2), False)):
        activation = ActivationSource.from_capture(ref, canonical_capture=CANONICAL_CAPTURE,
            refit_objective="hessian", ldlq_sigma=None, ldlq_block=2,
            resident_hessians=resident | {zero: gram})
        with activation.hessians:
            if valid:
                assert torch.equal(activation.for_unit(zero + ".weight", 2, "cpu")["refit_metric"], gram)
            else:
                with pytest.raises(GrammarError, match="resident Hessian must contain only"):
                    activation.for_unit(zero + ".weight", 2, "cpu")
    for mapping in (None, resident):
        activation = ActivationSource.from_capture(ref, canonical_capture=CANONICAL_CAPTURE,
            refit_objective="h^1.0", ldlq_sigma=None, ldlq_block=2, resident_hessians=mapping)
        with activation.hessians:
            assert torch.equal(activation.for_unit(zero + ".weight", 2, "cpu")["refit_metric"], torch.ones(2))

    native = stage._FitGram.host_tensors
    maximum = 7.0
    def malformed(gram):
        h, x, max_abs = native(gram)
        return (torch.eye(gram.cols), x, maximum) if gram.count == 0 else (h, x, max_abs)
    monkeypatch.setattr(stage._FitGram, "host_tensors", malformed)
    bad = tmp_path / "bad"
    argv[-1] = str(bad)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(argv)
    assert err.value.code == 2 and "nonzero statistics" in capsys.readouterr().err and not bad.exists()

    monkeypatch.setattr(stage.cache, "require_zero_capture_statistics", lambda *_: None)
    with pytest.raises(SystemExit) as err:
        pact_campaign.main(argv)
    assert err.value.code == 2 and "nonzero census maximum" in capsys.readouterr().err and not bad.exists()
    maximum = 0.0
    pact_campaign.main(argv)
    with stage.cache.open_hessian_reference(bad / "hessian_capture.references.json") as owner:
        with pytest.raises(GrammarError, match="commitment"):
            owner.commitment(zero)
        with pytest.raises(GrammarError, match="commitment"):
            owner.committed_units()
        with pytest.raises(GrammarError, match="nonzero capture statistics"):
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
            layers = stage._fit_layers(model, None, fit, roster, {}, 2, guard, 2)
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
    run = partial(stage._write_fit_layers, tmp_path, layers(), dict(a="a", b="b"),
                  SimpleNamespace(check=check), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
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


@pytest.mark.parametrize("mode", ["stock", "reordered", "named_batched", "named_grouped", "eager_registry", "custom_batched_registry", "direct_bypass"])
def test_batched_packed_fallback_tracks_matrix_row_order_and_fails_closed(mode):
    from contextlib import ExitStack
    from unittest.mock import patch
    from transformers.integrations import moe
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.model_runtime import genuine_weight_initialization

    backend = "grouped_mm" if mode == "named_grouped" else ("eager" if mode == "eager_registry" else "batched_mm")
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
            with pytest.raises(ValueError, match="unsupported experts implementation"):
                list(stage._fit_layers(model, None, fit, roster, traces, 2, guard, 2))
            return
        rows = [[] for _ in range(8)]
        head_rows = []
        if mode == "named_grouped":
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
        actual = {key: v for batch in stage._fit_layers(model, None, fit, roster, traces, 2, guard, 2)
                  for key, v in batch.items()}
        expected_head = sum(r.T @ r for r in head_rows)
        assert torch.equal(actual[("lm_head",)].hessian.view(torch.int32), expected_head.view(torch.int32))
        for e in range(8):
            expected = sum((x.T @ x for x in rows[e]), torch.zeros(32, 32))
            assert actual[(str(e),)].count == sum(len(x) for x in rows[e])
            assert torch.equal(actual[(str(e),)].hessian.view(torch.int32), expected.view(torch.int32))
