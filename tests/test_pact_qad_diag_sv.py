"""One CPU, two teacher readers and 2 GiB per worker. No network or GPU."""
from dataclasses import replace
from hashlib import sha256
import sys

import numpy as np
import pytest
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from tessera.alphabet import E2M1_GRID, E4M3_GRID
from tessera.container import parse, parse_head, plane_ranges, serialize
from tessera.encode import encode_unit
from tessera.expert_classes import build_expert_metadata
from tessera.fused_frame import pack_fused, parse_fused
from tessera.manifest import BodyKind, ScalePlaneKind as Plane
from tessera.planes import PlaneKind
from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar, hydrate_shared_alphabet, strip_shared_alphabet
from tessera.unit_artifact import build_unit_artifact, parse_unit_artifact, read_unit_artifact, reconstruct_unit
from tessera.unit_codec import parse_unit_metadata, window_table_bytes

from prismaquant import pact_qad as qad, pact_qad_diag_sv as diag, shipcard
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from prismaquant.pact_checkpoint_files import authenticated_tables, loader_json
from prismaquant.pact_qad import CONFIG, MANIFEST, WEIGHT_CONTENT, WEIGHT_INDEX
from tests.pact_v2_fixtures import mcw1_unit

D = 64
FIT = qad.QadConfig(steps=12, grad_accum_steps=2, learning_rate=.015, diag_sv_lr=.03, tune_diag_sv=True)
FUSED = "gate_up_proj.wire_bytes"
LEAVES = ("gate_proj", "up_proj", "down_proj")


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(241)
            yield
    finally:
        torch.set_num_threads(threads)


def _unit(kind, *, shape=(D, D), fitted=False, release=0):
    grid = E4M3_GRID if kind in (Plane.CHANNEL, Plane.MX) and not release else E2M1_GRID
    rate = 4 if grid is E4M3_GRID else 2
    weights = torch.randn(shape, generator=torch.Generator().manual_seed(67)) / shape[1]**.5
    unit = encode_unit(weights, grid, (rate,) * shape[1], None, body=BodyKind.WINDOW, window_bits=8,
                       scale_plane=kind, with_diagonals=fitted, released_positions=release, scale_refit=0, completion=0)
    return build_unit_artifact(unit, "w", grid, rate * 256, None, fixture_id=None)[2]


def _read(blob):
    art = parse(blob)
    for p, start, size, _ in plane_ranges(art.manifest, art.terminal):
        if p.kind is PlaneKind.DIAG_SV and size:
            return torch.frombuffer(bytearray(art.plane_region[start:start+size]), dtype=torch.float16)


def _rewrite(blob, sv):
    """Use the pinned container writer and its digest checks for the test codec."""
    art = parse(blob)
    assert sv.device.type == "cpu" and sv.dtype == torch.float16 and sv.shape == (art.manifest.geometry.rows,)
    assert torch.isfinite(sv).all() and (sv > 0).all()
    region, planes = bytearray(art.plane_region), []
    for p, start, size, _ in plane_ranges(art.manifest, art.terminal):
        if p.kind is PlaneKind.DIAG_SV:
            data = sv.numpy().tobytes()
            assert len(data) == size
            region[start:start+size] = data
            p = replace(p, content_digest=sha256(data).digest())
        planes.append(p)
    terms = tuple(replace(t, payload_digest=sha256(region[:t.exact_bytes]).digest()) for t in art.manifest.terminals)
    return serialize(replace(art.manifest, planes=tuple(planes), terminals=terms,
                             payload_digest=sha256(region).digest()), bytes(region))


CODEC = _read, _rewrite


def _frame(*members):
    return torch.frombuffer(bytearray(pack_fused(members)), dtype=torch.uint8)


class Student(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(16, D)
        self.norm = nn.RMSNorm(D)
        self.gate_up_proj = nn.Linear(D, 2*D-1, bias=False)
        self.transposed = cfg["transposed"]
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.zeros(1, D, 2*D) if self.transposed else torch.zeros(1, 2*D, D))
        self.experts.down_proj = nn.Parameter(torch.zeros(1, D, D))
        self.fixed = nn.Linear(256, 32, bias=False)
        self.bfloat16()

    def block(self, x):
        gate, up = self.gate_up_proj(x).split([D, D-1], -1)
        w, down = self.experts.gate_up_proj[0], self.experts.down_proj[0]
        if self.transposed:
            a, b, down = w.T[::2], w.T[1::2], down.T
        else:
            a, b = w.chunk(2)
        return (gate + .5 * nn.functional.pad(up, (0, 1)) + nn.functional.linear(x, a + .75*b + .5*down)).float() / 3

    def forward(self, ids):
        x = self.norm(self.embed(ids))
        return checkpoint(self.block, x, use_reentrant=False) if self.training else self.block(x)


def _traces(tmp_path, teacher):
    paths = []
    for label, ids in (("train", torch.arange(16)), ("held", torch.arange(15, -1, -1))):
        path = tmp_path / label
        path.mkdir()
        paths.append(path)
        ids = torch.stack([torch.cat((row, row[:1])) for row in (ids, ids.roll(3))])
        save_file({"input_ids": ids}, path / "ids.safetensors")
        doc = dict(schema=qad.gold.LOGIT_SCHEMA, stored_dtype="float32", vocab_size=D, shape=[2, 16, D],
                   gate_ids_sha256=file_sha256hex(path / "ids.safetensors"), model_sha256="a"*64, windows=[])
        for i, row in enumerate(ids):
            file = path / f"{i}.npy"
            np.save(file, teacher(row[None, :-1]).detach().numpy()[0])
            doc["windows"].append(dict(path=file.name, dtype="float32", shape=[16, D], sha256=file_sha256hex(file),
                                       byte_count=file.stat().st_size))
        (path / "teacher_logits.json").write_bytes(codec.encoded(doc))
    return paths


@pytest.fixture(scope="module")
def units():
    return _unit(Plane.CHANNEL), _unit(Plane.LUT, shape=(32, 256))


@pytest.fixture
def exported(tmp_path, units, request):
    root = tmp_path / "source"
    root.mkdir()
    channel, lut = units
    transpose = getattr(request, "param", False)
    teacher = Student(dict(transposed=transpose)).eval()
    state = teacher.state_dict()
    base = read_unit_artifact(channel).bfloat16()
    state.pop("gate_up_proj.weight").copy_(torch.cat((base, base[:-1])))
    state.pop("experts.gate_up_proj")[0].copy_(base.T.repeat_interleave(2, 1) if transpose else base.repeat(2, 1))
    state.pop("experts.down_proj")[0].copy_(base.T if transpose else base)
    state.pop("fixed.weight").copy_(read_unit_artifact(lut))
    state["norm.weight"] = state["norm.weight"] * 1.125
    damaged = _rewrite(channel, (_read(channel).float() * torch.linspace(.65, 1.45, D)).half())
    stripped, digest, table = strip_shared_alphabet(damaged)
    sidecar, record = checkpoint_sidecar({digest: table})
    (root / SIDECAR_NAME).write_bytes(sidecar)
    wires = {FUSED: _frame(*[(name, D, stripped) for name in LEAVES[:2]]),
             "fixed.wire_bytes": _frame(("fixed", 32, lut)), "fixed.trellis_input_global_scale": torch.tensor([.5])}
    groups, modules = {}, {}

    def add(owner, roles, count, scheme, **info):
        modules[owner] = dict(roles=roles, container_bytes=count, wire_bytes=sum(r["wire_bytes"] for r in roles), **info)
        groups[owner] = dict(format="TESSERA", targets=[owner], scheme=dict(body="WINDOW", **info, **scheme))

    fixed = dict(role="fixed", tensor="fixed.weight", rows=32, cols=256, q256=512, blob_bytes=len(lut), wire_bytes=len(lut))
    count = wires["fixed.wire_bytes"].numel()
    add("fixed", [fixed], count, dict(rows=32, columns=256, roles=[["fixed", 32]], plane="LUT", wire_bytes=count),
        family="TESSERA_NVFP4", grid="E2M1x2", structure="dense", q256=512, input_global_scale=.5)
    common = dict(rows=D, cols=D, q256=1024, wire_bytes=len(damaged), cached_blob_sha256=bytes_sha256hex(damaged))
    roles = [dict(common, role=leaf, row_offset=i*D, padding_rows=i, source_rows=2*D-1,
                  tensor="gate_up_proj.weight", blob_bytes=len(stripped))
             for i, leaf in enumerate(LEAVES[:2])]
    count = wires[FUSED].numel()
    add("gate_up_proj", roles, count, dict(plane="CHANNEL", rows=2*D, columns=D, wire_bytes=count,
                                          roles=[[n, D] for n in LEAVES[:2]]),
        family="TESSERA_FP8", structure="dense", grid="E4M3", q256=1024)
    roles, geometry = [], {}
    for i, leaf in enumerate(LEAVES):
        wire = f"experts.0.{leaf}.wire"
        wires[wire] = _frame((leaf, D, damaged))
        selector = (("even", "odd") if transpose else ("first_half", "second_half")) + ("whole",)
        roles.append(dict(common, role=leaf, tensor=f"experts.0.{leaf}.weight", expert=0, storage_expert=0,
                          source_tensor="experts." + ("gate_up_proj" if i < 2 else "down_proj"),
                          source_slice=dict(expert=0, selector=selector[i], transpose=transpose),
                          wire=wire, group="w13" if i < 2 else "w2", blob_bytes=wires[wire].numel()))
    for group, leaves in (("w13", LEAVES[:2]), ("w2", LEAVES[2:])):
        geometry[group] = dict(rows=len(leaves)*D, columns=D, q256=1024, wire_stride=wires[wire].numel(),
                               roles=[[leaf, D] for leaf in leaves])
    meta = build_expert_metadata({"w13": [[1024, 1024]], "w2": [[1024]]})
    add("experts", roles, sum(r["blob_bytes"] for r in roles), dict(groups=geometry, plane="CHANNEL"),
        family="TESSERA_FP8", grid="E4M3", structure="routed_moe", experts=1, **meta,
        source_layout="in_first_interleaved" if transpose else "out_first_chunked")
    shard = "model.safetensors"
    save_file(state | wires, root / shard)
    pins = dict(output_sha256={shard: file_sha256hex(root / shard)})
    manifest = dict(modules=modules, release=pins, export_partition=pins, shared_alphabets=record,
                    totals=dict(shared_alphabet_bytes=len(sidecar)))
    cfg = dict(transposed=transpose, quantization_config=dict(quant_method="tessera", config_groups=groups))
    for name, data in ((CONFIG, cfg), (MANIFEST, manifest), (WEIGHT_INDEX, dict(weight_map=dict.fromkeys(state | wires, shard)))):
        (root / name).write_bytes(codec.encoded(data))
    content = shipcard.build_weight_content_manifest(root)
    (root / WEIGHT_CONTENT).write_bytes(codec.encoded(content))
    (root / "quant_config.json").write_bytes(codec.encoded(dict(provenance=dict(weight_content_manifest=content))))
    return root, teacher, wires


def _reload(root):
    """Rebuild the model directly from the written members, independent of the QAD slice code."""
    model = Student(loader_json((root / CONFIG).read_bytes())).eval()
    data = load_file(root / "model.safetensors")
    tables = authenticated_tables(root)

    def decoded(wire):
        return [read_unit_artifact(m.blob, shared_tables=tables).bfloat16() for m in parse_fused(data[wire].numpy().tobytes())]

    gate, up = decoded(FUSED)
    a, b, down = [decoded(f"experts.0.{leaf}.wire")[0] for leaf in LEAVES]
    params = model.state_dict()
    for key in ("embed.weight", "norm.weight"):
        params[key].copy_(data[key])
    params["fixed.weight"].copy_(decoded("fixed.wire_bytes")[0])
    params["gate_up_proj.weight"].copy_(torch.cat((gate, up[:-1])))
    packed = torch.stack((a.T, b.T), -1).flatten(1) if model.transposed else torch.cat((a, b))
    params["experts.gate_up_proj"][0].copy_(packed)
    params["experts.down_proj"][0].copy_(down.T if model.transposed else down)
    return model


@pytest.mark.parametrize("exported", [True, False], indirect=True)
def test_joint_qad_and_scale_only(tmp_path, exported):
    root, teacher, wires = exported
    paths = _traces(tmp_path, teacher)
    out = tmp_path / "new"
    joint = teacher.transposed
    receipt = qad.distill_checkpoint(root, out, *paths, FIT, model_factory=Student, diag_sv_codec=CODEC,
                                     trainable_filter=lambda name, module: joint and isinstance(module, nn.RMSNorm))
    assert receipt == loader_json((out / qad.RECEIPT).read_bytes())
    assert receipt["diag_sv_tuned"] == receipt["diag_sv_changed"] == 5
    assert receipt["diag_sv_skipped_unsupported"] == 1
    assert set(receipt["updated_tensor_digests"]) == ({"norm.weight"} if joint else set())
    assert receipt["frozen_wires_identical"] and receipt["frozen_wire_count"] == 2
    assert receipt["eval_kl_after"] < receipt["eval_kl_before"]
    for path, field in ((root, "eval_kl_before"), (out, "eval_kl_after")):
        loaded = _reload(path)
        losses = [float(qad.forward_kl_loss(loaded(s.input_ids).detach(), s.teacher())) for s in qad._teacher_split(paths[1])[0]]
        assert receipt[field] == sum(losses) / len(losses)
    for name in (CONFIG, WEIGHT_INDEX, SIDECAR_NAME):
        assert (root / name).read_bytes() == (out / name).read_bytes()
    doc = loader_json((out / MANIFEST).read_bytes())
    assert "wire_digests" not in doc and doc["shared_alphabets"] == loader_json((root / MANIFEST).read_bytes())["shared_alphabets"]
    tables = authenticated_tables(out)
    shard = "model.safetensors"
    assert (out / shard).stat().st_size == (root / shard).stat().st_size
    for section in ("release", "export_partition"):
        assert doc[section]["output_sha256"][shard] == file_sha256hex(out / shard) != file_sha256hex(root / shard)
    content = shipcard.build_weight_content_manifest(out)
    assert shipcard.read_weight_content_manifest(out) == content
    assert loader_json((out / "quant_config.json").read_bytes())["provenance"]["weight_content_manifest"] == content
    data = load_file(out / shard)
    changed = {}
    for key, tensor in wires.items():
        if key.startswith("fixed."):
            assert torch.equal(tensor, data[key])
            continue
        raw = data[key].numpy().tobytes()
        changed[key] = bytes_sha256hex(raw)
        assert len(raw) == tensor.nbytes and not torch.equal(tensor, data[key])
        for old, new in zip(parse_fused(tensor.numpy().tobytes()), parse_fused(raw), strict=True):
            owner = key.split(".")[0]
            role, = [r for r in doc["modules"][owner]["roles"] if r["role"] == new.name]
            hydrated = hydrate_shared_alphabet(new.blob, tables, window_table_bytes)
            assert role["cached_blob_sha256"] == bytes_sha256hex(hydrated)
            assert parse_head(new.blob).schema_minor == (9 if key == FUSED else 7)
            assert len(old.blob) == len(new.blob) and not torch.equal(_read(old.blob), _read(new.blob))
            if role.get("padding_rows"):
                assert _read(old.blob)[-1] == _read(new.blob)[-1]
            before = parse_unit_artifact(old.blob, shared_tables=tables)
            before.unit.scale_rows.copy_(_read(new.blob))
            expected = reconstruct_unit(before.unit, before.forests, before.code)
            assert torch.equal(read_unit_artifact(new.blob, shared_tables=tables), expected)
    assert changed == receipt["diag_sv_updated_wire_digests"]


def test_default_and_missing_codec(tmp_path, exported, monkeypatch):
    root, teacher, wires = exported
    paths = _traces(tmp_path, teacher)
    out = tmp_path / "default"
    monkeypatch.setitem(sys.modules, "tessera.diag_sv_wire", None)
    with pytest.raises(ValueError, match=r"QAD refused: .*tessera.diag_sv_wire .*3193"):
        qad.distill_checkpoint(root, tmp_path / "missing" / "out", *paths, FIT)
    assert not (tmp_path / "missing").exists()
    receipt = qad.distill_checkpoint(root, out, *paths, qad.QadConfig(steps=4, learning_rate=.02), model_factory=Student)
    assert receipt["diag_sv_tuned"] == receipt["diag_sv_changed"] == receipt["diag_sv_skipped_unsupported"] == 0
    assert (out / MANIFEST).read_bytes() == (root / MANIFEST).read_bytes()
    data = load_file(out / "model.safetensors")
    assert all(torch.equal(data[k], v) for k, v in wires.items())


def test_unsupported_only_needs_retained_parameters(tmp_path, exported):
    source, teacher, wires = exported
    root, out = tmp_path / "lut", tmp_path / "new"
    root.mkdir()
    cfg = loader_json((source / CONFIG).read_bytes())
    groups = cfg["quantization_config"]["config_groups"]
    cfg["quantization_config"]["config_groups"] = {"fixed": groups["fixed"]}
    fixed = loader_json((source / MANIFEST).read_bytes())["modules"]["fixed"]
    (root / CONFIG).write_bytes(codec.encoded(cfg))
    (root / MANIFEST).write_bytes(codec.encoded(dict(modules={"fixed": fixed})))
    state = teacher.state_dict()
    del state["fixed.weight"]
    state["norm.weight"] = state["norm.weight"] * 1.125
    save_file(state | {k: v for k, v in wires.items() if k.startswith("fixed.")}, root / "model.safetensors")
    paths = _traces(tmp_path, teacher)
    with pytest.raises(ValueError, match="no trainable"):
        qad.distill_checkpoint(root, out, *paths, FIT, model_factory=Student, diag_sv_codec=CODEC, parameter_prefixes=("mtp.",))
    receipt = qad.distill_checkpoint(root, out, *paths, FIT, model_factory=Student, diag_sv_codec=CODEC,
                                     parameter_prefixes=("norm.",))
    assert receipt["diag_sv_tuned"] == receipt["diag_sv_changed"] == 0 and receipt["diag_sv_skipped_unsupported"] == 1
    assert receipt["updated_tensor_digests"].keys() == {"norm.weight"} and not receipt["diag_sv_updated_wire_digests"]
    assert (out / MANIFEST).read_bytes() == (root / MANIFEST).read_bytes()


def test_mixed_wires_skip_before_training(tmp_path, units):
    channel, lut = units
    released = _unit(Plane.CHANNEL, release=1)
    assert parse_unit_metadata(released).n_released == 1
    blobs = dict(scale=channel, release=released, mx=_unit(Plane.MX), lut=lut, lookup=mcw1_unit(D, D, 0, 3))
    tensors, modules = {}, {}
    for owner, blob in blobs.items():
        rows = 32 if owner == "lut" else D
        tensors[owner + ".wire_bytes"] = _frame((owner, rows, blob))
        modules[owner] = dict(roles=[dict(role=owner, rows=rows, tensor=owner + ".weight")])
    path = tmp_path / "mixed.safetensors"
    save_file(tensors, path)
    mapping = dict.fromkeys(tensors, path.name)
    digests = {key: bytes_sha256hex(t.numpy().tobytes()) for key, t in tensors.items()}

    def read(blob):
        assert blob != released and not blob.startswith(b"MCW1")
        return _read(blob)

    slots, skipped = diag.collect_diag_sv_slots(tmp_path, modules, mapping, codec_fns=(read, _rewrite))
    assert skipped == 4 and [slot.owner for slot in slots] == ["scale"]
    manifest = dict(modules=modules)
    original = path.read_bytes()

    def apply(words, *, doc=manifest, codec_fns=CODEC):
        return diag.rewrite_diag_sv_wires(tmp_path, doc, mapping, digests, {}, slots, [words], codec_fns=codec_fns)

    assert apply(slots[0].old_sv) == ({}, 0, False)
    model = nn.Sequential()
    model.add_module("scale", nn.Linear(D, D, bias=False))
    base = read_unit_artifact(channel)
    model.scale.weight.detach().copy_(base)
    controller = diag.DiagSvController(slots)
    sample = qad.QadSample("train", torch.eye(D), .5 * base.T)
    result = qad.run_qad(model, [sample], [replace(sample, sample_id="held")], FIT, diag_sv_controller=controller)
    assert result.diag_sv_tuned == result.diag_sv_changed == 1 and torch.equal(model.scale.weight, base)
    words = controller.new_sv(slots[0])
    with pytest.raises(ValueError, match="vocab_swap"):
        apply(words, doc=dict(manifest, vocab_swap=dict(body_tensors=digests)))
    with pytest.raises(ValueError, match="invalid DIAG_SV rewrite"):
        apply(words, codec_fns=(read, lambda blob, sv: _rewrite(blob, sv) + b"x"))
    assert path.read_bytes() == original
    updates, changed, dirty = apply(words)
    assert updates.keys() == {"scale.wire_bytes"} and changed == 1 and not dirty
    after = load_file(path)
    assert all(torch.equal(t, after[k]) for k, t in tensors.items() if k not in updates)
    member, = parse_fused(after["scale.wire_bytes"].numpy().tobytes())
    expected = (controller.masters[0].detach() * _read(channel).float()).half()
    assert torch.equal(_read(member.blob), expected)
    original_unit = parse_unit_artifact(channel)
    original_unit.unit.scale_rows.copy_(expected)
    assert torch.equal(read_unit_artifact(member.blob),
                       reconstruct_unit(original_unit.unit, original_unit.forests, original_unit.code))


@pytest.mark.parametrize("plane", [Plane.LUT, Plane.S6B])
def test_fitted_diagonals_and_clamp(tmp_path, plane):
    blob = _unit(plane, fitted=True)
    key = "proj.wire_bytes"
    save_file({key: _frame(("proj", D, blob))}, tmp_path / "w.safetensors")
    modules = dict(proj=dict(roles=[dict(role="proj", rows=D, padding_rows=1, tensor="proj.weight")]))
    (slot,), skipped = diag.collect_diag_sv_slots(tmp_path, modules, {key: "w.safetensors"}, codec_fns=CODEC)
    assert skipped == 0
    controller = diag.DiagSvController([slot])
    with torch.no_grad():
        controller.masters[0].fill_(1.0345)
        controller.masters[0][:2] = torch.tensor([-1., 1.e20])
    controller.sync_from_masters()
    words = controller.new_sv(slot)
    assert words[:2].tolist() == [2**-14, 65504.]
    assert words[-1] == slot.old_sv[-1]
    assert torch.equal(words[2:-1], (slot.old_sv[2:-1].float() * 1.0345).half())
    assert torch.equal(controller.active[0], words[:-1].float() / slot.old_sv[:-1].float())
    assert torch.equal(read_unit_artifact(_rewrite(blob, slot.old_sv * 2)), read_unit_artifact(blob) * 2)


def test_prefix_and_frozen_base():
    model = nn.Sequential()
    model.add_module("body", nn.Linear(3, 3))
    model.add_module("mtp", nn.Sequential(nn.RMSNorm(3), nn.Linear(3, 3)))
    selected = qad.select_trainable_parameters(model, parameter_prefixes=("mtp.",),
                                                trainable_filter=lambda n, m: isinstance(m, nn.RMSNorm))
    assert list(selected) == ["mtp.0.weight"]
    with pytest.raises(ValueError, match="no trainable"):
        qad.select_trainable_parameters(model, parameter_prefixes=("missing.",))
    slot = diag.DiagSvSlot("body", 0, "body.wire_bytes", 0, "body", 3, "body.weight", 3, 0, None,
                           torch.ones(3, dtype=torch.float16))
    controller = diag.DiagSvController([slot])
    base = model.body.weight.detach().clone()
    inputs = torch.eye(3)
    target = model(inputs).detach() + torch.tensor([.4, -.5, .3])
    sample = qad.QadSample("fit", inputs, target)
    result = qad.run_qad(model, [sample], [replace(sample, sample_id="eval")], replace(FIT, steps=2),
                         diag_sv_controller=controller, retained=set())
    assert not result.trainable_tensor_names and result.diag_sv_changed == 1
    assert torch.equal(model.body.weight, base) and "body.weight" in model.state_dict()


def test_completion_mask(tmp_path):
    path, _ = _traces(tmp_path, Student(dict(transposed=True)).eval())
    file = path / "ids.safetensors"
    ids = load_file(file)["input_ids"]
    index = path / "teacher_logits.json"
    doc = loader_json(index.read_bytes())

    def rows(**masks):
        save_file(dict(input_ids=ids, **masks), file)
        doc["gate_ids_sha256"] = file_sha256hex(file)
        index.write_bytes(codec.encoded(doc))
        return qad._teacher_split(path)[0]

    complete = torch.zeros_like(ids, dtype=torch.bool)
    complete[:, [0, 2, 4, 16]] = True
    valid = torch.ones_like(complete[:, :-1])
    valid[0, 3] = False
    assert rows(completion_mask=complete)[0].mask.nonzero()[:, 1].tolist() == [1, 3, 15]
    a, b = rows(completion_mask=complete, valid_mask=valid)
    assert a.mask.nonzero()[:, 1].tolist() == [1, 15] and b.mask.nonzero()[:, 1].tolist() == [1, 3, 15]
    for invalid in (dict(completion_mask=valid), dict(valid_mask=complete), dict(completion_mask=ids.clone()), dict(valid_mask=valid.int())):
        with pytest.raises(ValueError, match="mask"):
            rows(**invalid)


def test_cli_and_config(monkeypatch):
    configs = []
    monkeypatch.setattr(qad, "distill_checkpoint", lambda **kwargs: configs.append(kwargs["config"]))
    for flag in ("--tune-diag-sv", "--no-tune-diag-sv"):
        qad.main(["src", "out", "--train", "a", "--held-out", "b", flag, "--diag-sv-lr", ".025"])
    assert configs == [qad.QadConfig(tune_diag_sv=value, diag_sv_lr=.025) for value in (True, False)]
    for key in ("seed", "steps", "grad_accum_steps", "learning_rate", "temperature", "diag_sv_lr"):
        with pytest.raises(ValueError, match=key):
            qad.QadConfig(**{key: True})
    for value in (0., -1., torch.inf, torch.nan):
        with pytest.raises(ValueError, match="diag_sv_lr"):
            qad.QadConfig(diag_sv_lr=value)
    with pytest.raises(ValueError, match="tune_diag_sv"):
        qad.QadConfig(tune_diag_sv=1)


def test_rollback(tmp_path, exported):
    root, teacher, _ = exported
    snapshots = {p.name: p.read_bytes() for p in root.iterdir()}
    train, _ = _traces(tmp_path, teacher)
    other = tmp_path / "exact"
    other.mkdir()
    _, held = _traces(other, _reload(root))
    with pytest.raises(ValueError, match="held-out KL did not improve"):
        qad.distill_checkpoint(root, tmp_path / "bad", train, held, FIT, model_factory=Student, diag_sv_codec=CODEC)
    assert not (tmp_path / "bad").exists() and not list(tmp_path.glob(".qad-*"))
    assert snapshots == {p.name: p.read_bytes() for p in root.iterdir()}


def test_packed_experts_cached_once_per_forward(monkeypatch):
    from torch.nn.utils import parametrize

    num_experts, inter, hidden = 8, 4, 6
    seen_ptrs = []

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden))
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter))

        def forward(self, x, *, fail=False):
            seen_ptrs.clear()
            out = torch.zeros_like(x)
            for i in range(num_experts):
                if fail and i == 3:
                    raise RuntimeError("boom")
                gu = self.gate_up_proj[i]
                dn = self.down_proj[i]
                seen_ptrs.append((gu.untyped_storage().data_ptr(), dn.untyped_storage().data_ptr()))
                gate, up = nn.functional.linear(x, gu).chunk(2, dim=-1)
                out = out + nn.functional.linear(gate * up, dn)
            return out

    model = nn.Module()
    model.experts = Experts()
    base_gu = model.experts.gate_up_proj.detach().clone()
    base_dn = model.experts.down_proj.detach().clone()

    def mk_slot(expert, attr, selector, rows, offset=0):
        return diag.DiagSvSlot("experts", 0, f"e{expert}.wire", 0, selector, rows, f"experts.{attr}", rows, offset,
                               dict(expert=expert, selector=selector, transpose=False), torch.ones(rows, dtype=torch.float16))

    # Mix tuned experts (0, 2, 5, 7) with skipped experts (1, 3, 4, 6) and include 3-D row_offset > 0.
    slots = [
        mk_slot(0, "gate_up_proj", "first_half", inter),
        mk_slot(2, "gate_up_proj", "first_half", 2, offset=0),
        mk_slot(2, "gate_up_proj", "first_half", 2, offset=2),
        mk_slot(5, "gate_up_proj", "second_half", inter),
        mk_slot(7, "down_proj", "whole", hidden),
    ]
    controller = diag.DiagSvController(slots)
    scales = [
        torch.tensor([1.2, 0.8, 1.5, 0.7]),
        torch.tensor([1.1, 0.9]),
        torch.tensor([1.4, 0.6]),
        torch.tensor([0.5, 1.3, 0.9, 1.6]),
        torch.tensor([1.2, 0.7, 1.1, 0.8, 1.3, 0.9]),
    ]
    with torch.no_grad():
        for active, vals in zip(controller.active, scales, strict=True):
            active.copy_(vals)

    calls = {}
    orig_forward = diag._RowScaleParam.forward

    def counted(self, weight):
        calls[tuple(weight.shape)] = calls.get(tuple(weight.shape), 0) + 1
        return orig_forward(self, weight)

    monkeypatch.setattr(diag._RowScaleParam, "forward", counted)
    x = torch.randn(3, hidden, requires_grad=True)
    with controller.attached(model):
        calls.clear()
        y = model.experts(x)
        assert calls == {(num_experts, 2 * inter, hidden): 1, (num_experts, hidden, inter): 1}
        assert len(seen_ptrs) == num_experts and len(set(seen_ptrs)) == 1
        y.sum().backward()
        ref_grads = [p.grad.clone() for p in controller.active]
        assert all(g.abs().sum() > 0 for g in ref_grads)

        # Verify numerical output matches independent row-scaled reference (skipped experts stay unscaled).
        ref_gu, ref_dn = base_gu.clone(), base_dn.clone()
        ref_gu[0, :inter] *= scales[0][:, None]
        ref_gu[2, :2] *= scales[1][:, None]
        ref_gu[2, 2:inter] *= scales[2][:, None]
        ref_gu[5, inter:] *= scales[3][:, None]
        ref_dn[7] *= scales[4][:, None]
        expected = sum(
            nn.functional.linear(torch.prod(torch.stack(nn.functional.linear(x.detach(), ref_gu[i]).chunk(2, -1)), 0), ref_dn[i])
            for i in range(num_experts)
        )
        assert torch.allclose(y.detach(), expected, atol=1e-5, rtol=1e-5)

        # Verify cache is cleared between calls and recomputes once under non-reentrant checkpointing.
        for p in controller.active:
            p.grad = None
        calls.clear()
        y_ckpt = checkpoint(model.experts, x.detach().requires_grad_(True), use_reentrant=False)
        assert calls == {(num_experts, 2 * inter, hidden): 1, (num_experts, hidden, inter): 1}
        y_ckpt.sum().backward()
        assert calls == {(num_experts, 2 * inter, hidden): 2, (num_experts, hidden, inter): 2}
        assert all(torch.allclose(p.grad, g, atol=1e-5, rtol=1e-5) for p, g in zip(controller.active, ref_grads, strict=True))

        # Verify updated active factors take effect on the next forward call.
        with torch.no_grad():
            controller.active[0].mul_(2.0)
        assert not torch.allclose(model.experts(x.detach()), y.detach())

        # Verify an exception inside forward still exits parametrize.cached() cleanly.
        with pytest.raises(RuntimeError, match="boom"):
            model.experts(x.detach(), fail=True)
        assert parametrize._cache_enabled == 0 and not parametrize._cache
        calls.clear()
        model.experts(x.detach())
        assert calls == {(num_experts, 2 * inter, hidden): 1, (num_experts, hidden, inter): 1}

    assert "forward" not in model.experts.__dict__

    # Verify a pre-existing instance-level forward override is preserved after detach.
    def custom(inp):
        return Experts.forward(model.experts, inp)

    model.experts.forward = custom
    with controller.attached(model):
        model.experts(x.detach())
    assert model.experts.__dict__["forward"] is custom
