"""One CPU, two bounded reader threads, 2 GiB including the CLI child. No network or GPU."""
from copy import deepcopy
from dataclasses import asdict, replace
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file
from tessera.expert_classes import build_expert_metadata
from tessera.fused_frame import pack_fused
from tessera.serving.scheme import MOE_SOURCE_UNPACKED

from prismaquant import pact_campaign_gold as gold, pact_qad as qad, shipcard
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from prismaquant.pact_campaign_io import loader_inventory
from prismaquant.pact_checkpoint_catalog import CONFIG, MANIFEST, WEIGHT_CONTENT, WEIGHT_INDEX
from prismaquant.pact_checkpoint_files import loader_json
from prismaquant.tensor_digests import tensor_sha256

D = 256
LEAVES = ("gate_proj", "up_proj", "down_proj")
FIT = qad.QadConfig(steps=32, learning_rate=0.012, seed=714, grad_accum_steps=2)


class Student(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Embedding(8, D)
        self.norm = nn.RMSNorm(D)
        self.o_proj = nn.Linear(D, D, bias=False)
        self.router = nn.Linear(D, 2)
        self.experts = nn.ModuleList(nn.ModuleDict({k: nn.Linear(D, D, bias=False) for k in LEAVES}) for _ in range(2))
        self.readout = nn.Linear(D, 8)
        self.bfloat16()
        self.checkpointing = False
        self.replays = 0

    def gradient_checkpointing_enable(self):
        self.checkpointing = True

    def block(self, x):
        self.replays += 1
        x = self.norm(x + self.o_proj(x))
        probs = self.router(x).float().softmax(-1).to(x.dtype)
        outputs = [e.down_proj(nn.functional.silu(e.gate_proj(x)) * e.up_proj(x)) for e in self.experts]
        return x + (torch.stack(outputs, -1) * probs.unsqueeze(-2)).sum(-1)

    def forward(self, ids):
        x = self.embed(ids)
        # Different token orders must produce different contexts.
        x = x + x.cumsum(1) * 0.05
        if self.training and self.checkpointing:
            x = checkpoint(self.block, x, use_reentrant=False)
        else:
            x = self.block(x)
        return self.readout(x).float()


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def frames():
    """Encode only the new test fixture. Both QAD runs start at the finished export."""
    from tessera.export import encode_linear
    from tessera.export_serving import grid_for
    from tessera.wire_recipes import served_recipe
    from tessera import encoder_identity

    rng = torch.Generator().manual_seed(672)
    grid = grid_for("E2M1x2")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(encoder_identity, "_MEMO", [bytes.fromhex("a7" * 32)])
        return [encode_linear(torch.randn(D, D, generator=rng).bfloat16() / D**0.5, grid=grid, q256=1024,
                              name="proj", verify=False, **asdict(served_recipe(grid, 1024))).blob for _ in range(2)]


@pytest.fixture
def exported(tmp_path, frames, request):
    from tessera.shared_alphabet import SIDECAR_NAME, checkpoint_sidecar, strip_shared_alphabet
    tables = {}
    from tessera.unit_artifact import read_unit_artifact
    root = tmp_path / "base"
    root.mkdir()
    teacher = Student({})
    retained = teacher.state_dict()
    wires, modules, groups = {}, {}, {}
    for name in ("o_proj", "experts"):
        routed = name == "experts"
        roles = []
        size = 0
        for i, blob in enumerate(frames if routed else frames[:1]):
            for leaf in LEAVES if routed else (name,):
                unit = f"experts.{i}.{leaf}" if routed else name
                key = unit + ".weight"
                wire = unit + (".wire" if routed else ".wire_bytes")
                stored = blob
                if getattr(request, "param", False):
                    stored, digest, tables_value = strip_shared_alphabet(blob)
                    tables[digest] = tables_value
                frame = pack_fused([(leaf, D, stored)])
                wires[wire] = torch.frombuffer(bytearray(frame), dtype=torch.uint8)
                wires[unit + (".input_global_scale" if routed else ".trellis_input_global_scale")] = torch.tensor([0.5])
                size += len(frame)
                retained.pop(key).copy_(read_unit_artifact(blob))
                row = dict(role=leaf, tensor=key, rows=D, cols=D, q256=1024, wire_bytes=len(blob),
                           cached_blob_sha256=bytes_sha256hex(blob), blob_bytes=len(frame if routed else stored))
                if routed:
                    row.update(expert=i, storage_expert=i, wire=wire, group="w2" if leaf == "down_proj" else "w13",
                               input_global_scale=0.5, source_tensor=key)
                roles.append(row)
        base = dict(family="TESSERA_NVFP4", grid="E2M1x2", structure="routed_moe" if routed else "dense")
        scheme = dict(**base, body="WINDOW", plane="LUT")
        module = dict(**base, roles=roles, container_bytes=size, wire_bytes=sum(r["wire_bytes"] for r in roles))
        if routed:
            meta = build_expert_metadata({"w13": [[1024, 1024]] * 2, "w2": [[1024]] * 2}, target=name)
            meta.update(experts=2, source_layout=MOE_SOURCE_UNPACKED)
            module.update(meta)
            scheme.update(meta, groups={})
            for group, members in (("w13", LEAVES[:2]), ("w2", LEAVES[2:])):
                scheme["groups"][group] = dict(q256=1024, rows=D * len(members), columns=D, roles=[[k, D] for k in members],
                                               wire_stride=max(wires[r["wire"]].numel() for r in roles if r["group"] == group))
        else:
            module.update(q256=1024, input_global_scale=0.5)
            scheme.update(q256=1024, rows=D, columns=D, roles=[[name, D]], wire_bytes=size)
        modules[name] = module
        groups[name] = dict(format="TESSERA", targets=[name], scheme=scheme)
    # A retained projection error with a known correction. The teacher uses the exact same frozen wires.
    retained["readout.bias"] = retained["readout.bias"] + torch.linspace(-1.6, 1.6, 8).bfloat16()
    mapping = {}
    for file, state in (("fixed.safetensors", retained), ("wires.safetensors", wires)):
        save_file(state, root / file)
        mapping.update(dict.fromkeys(state, file))
    payload = sum(t.nbytes for t in (retained | wires).values())
    (root / WEIGHT_INDEX).write_bytes(codec.encoded(dict(metadata=dict(total_size=payload), weight_map=mapping)))
    data, record = checkpoint_sidecar(tables)
    doc = dict(modules=modules)
    if data:
        (root / SIDECAR_NAME).write_bytes(data)
        doc.update(shared_alphabets=record, totals=dict(shared_alphabet_bytes=len(data)))
    (root / MANIFEST).write_bytes(codec.encoded(doc))
    (root / CONFIG).write_bytes(codec.encoded(dict(quantization_config=dict(quant_method="tessera", config_groups=groups))))
    (root / WEIGHT_CONTENT).write_bytes(codec.encoded(shipcard.build_weight_content_manifest(root)))
    return root, teacher.eval(), wires


@torch.no_grad()
def traces(tmp_path, teacher, mode="full", *, regress=False):
    paths = []
    for split, order in (("train", torch.arange(8)), ("eval", torch.arange(7, -1, -1))):
        root = tmp_path / split
        root.mkdir()
        paths.append(root)
        ids = torch.stack([torch.cat((order.roll(i), order[:1])) for i in (0, 3)])
        save_file({"input_ids": ids}, root / "ids.safetensors")
        doc = dict(gate_ids_sha256=file_sha256hex(root / "ids.safetensors"), windows=[],
                   model_sha256="1" * 64, scope_digest="2" * 64, vocab_size=8, shape=[2, 8, 8])
        for i, row in enumerate(ids):
            logits = teacher(row[None, :-1])
            if regress and split == "eval":
                logits = logits + 2 * torch.linspace(-1.6, 1.6, 8)
            if mode == "full":
                doc.update(schema=gold.LOGIT_SCHEMA, stored_dtype="float32")
                path = root / f"window-{i}.npy"
                np.save(path, logits[0].numpy())
                info = dict(dtype="float32", shape=[8, 8])
            else:
                doc.update(schema=qad.TOPK_SCHEMA, temperature=1.)
                path = root / f"window-{i}.safetensors"
                logp, idx = logits.log_softmax(-1).topk(4)
                save_file(dict(indices=idx, log_probs=logp, tail_mass=1-logp.exp().sum(-1)), path)
                info = {}
            doc["windows"].append(dict(path=path.name, sha256=file_sha256hex(path), byte_count=path.stat().st_size, **info))
        (root / "teacher_logits.json").write_bytes(codec.encoded(doc))
    return paths


def assert_export(base, out, wires, mode):
    receipt = loader_json((out / qad.RECEIPT).read_bytes())
    assert receipt["schema"] == "prismaquant.pact_qad.receipt.v1" and receipt["kl_mode"] == mode
    assert receipt["eval_kl_after"] < receipt["eval_kl_before"] * 0.12
    assert receipt["train_kl_after"] < receipt["train_kl_before"] * 0.12
    assert receipt["frozen_wires_identical"] is True and receipt["frozen_wire_count"] == len(wires) == 14
    assert receipt["frozen_wire_bytes"] == sum(t.nbytes for t in wires.values())
    expected = {key: tensor_sha256(t) for key, t in wires.items()}
    assert receipt["frozen_wire_digest_sha256"] == codec.sha256(expected)
    assert receipt["base_checkpoint_sha256"] != receipt["output_checkpoint_sha256"]
    assert all((base / name).read_bytes() == (out / name).read_bytes() for name in (CONFIG, MANIFEST, WEIGHT_INDEX))
    assert loader_inventory(base) == loader_inventory(out)
    assert file_sha256hex(base / "wires.safetensors") == file_sha256hex(out / "wires.safetensors")
    before, after = [load_file(path / "fixed.safetensors") for path in (base, out)]
    assert before.keys() == after.keys()
    changed = {k: tensor_sha256(t) for k, t in after.items() if not torch.equal(t, before[k])}
    assert changed == receipt["updated_tensor_digests"]
    assert {"norm.weight", "router.weight", "readout.weight", "readout.bias"} <= changed.keys()
    assert set(receipt["trainable_tensor_names"]) == before.keys() - {"embed.weight"}
    assert all(t.shape == before[k].shape and t.dtype == before[k].dtype for k, t in after.items())
    manifest = shipcard.read_weight_content_manifest(out)
    assert manifest == shipcard.build_weight_content_manifest(out)
    shipcard.snapshot_checkpoint_identity(out, require_serving_manifest=True)
    from tessera.shared_alphabet import SIDECAR_NAME
    tables = loader_json((base / MANIFEST).read_bytes()).get("shared_alphabets", {}).get("tables", {})
    shipcard.verify_safetensors_content_once(out, expected_weight_manifest=manifest,
        expected_tensor_to_file=loader_inventory(base) | dict.fromkeys(tables, SIDECAR_NAME),
        expected_tensor_sha256=expected | {k: tensor_sha256(t) for k, t in after.items()} | {k: k for k in tables})
    print("QAD evidence", codec.text(receipt))
    return receipt


@pytest.mark.parametrize("mode", ["full", "topk_tail"])
def test_export_and_repeat(tmp_path, exported, mode):
    base, teacher, wires = exported
    paths = traces(tmp_path, teacher, mode)
    out = tmp_path / "first"
    result = qad.distill_checkpoint(base, out, *paths, FIT, model_factory=Student)
    assert assert_export(base, out, wires, mode) == result
    again = tmp_path / "again"
    assert qad.distill_checkpoint(base, again, *paths, FIT, model_factory=Student) == result
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {p.name: p.read_bytes() for p in again.iterdir()}


@pytest.mark.parametrize("exported", [True], indirect=True)
def test_qad_preserves_shared_tables(tmp_path, exported):
    from tessera.shared_alphabet import SIDECAR_NAME

    base, teacher, wires = exported
    out = tmp_path / "shared"
    result = qad.distill_checkpoint(base, out, *traces(tmp_path, teacher), FIT, model_factory=Student)
    assert assert_export(base, out, wires, "full") == result
    assert (out / SIDECAR_NAME).read_bytes() == (base / SIDECAR_NAME).read_bytes()
    assert SIDECAR_NAME not in loader_inventory(out).values()


def test_bad_eval_discards_stage(tmp_path, exported):
    base, teacher, _ = exported
    paths = traces(tmp_path, teacher, regress=True)
    files = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="held-out KL did not improve"):
        qad.distill_checkpoint(base, tmp_path / "refused", *paths, FIT, model_factory=Student)
    assert set(tmp_path.iterdir()) == files


def test_cli(tmp_path, exported):
    base, teacher, wires = exported
    train, held = traces(tmp_path, teacher)
    out = tmp_path / "cli"
    cli = [sys.executable, "-m", "prismaquant.pact_qad"]
    assert "--held-out" in subprocess.check_output([*cli, "--help"], text=True)
    subprocess.run([*cli, base, out, "--train", train, "--held-out", held, "--steps", "32",
                    "--learning-rate", "0.012", "--model-factory", "tests.test_pact_qad:Student"], check=True)
    assert_export(base, out, wires, "full")


@pytest.mark.parametrize("k", [2, 5])
def test_kl_matches_independent_float64_grouped_softmax(k):
    student = torch.randn(3, 5, requires_grad=True)
    teacher = torch.randn(3, 5)
    mask = torch.tensor([True, False, True])
    teacher[1] = torch.nan
    p, q = [(x[mask].double() / 2).softmax(-1) for x in (teacher, student)]
    _, indices = p.topk(k)
    if k < 5:
        a, b = [x.gather(-1, indices) for x in (p, q)]
        p, q = [torch.cat([x, 1 - x.sum(-1, keepdim=True)], -1) for x in (a, b)]
    ref = 4 * (p * (p / q).log()).sum(-1).mean()
    top, idx = (teacher / 2).log_softmax(-1).topk(k)
    tail = 1 - top.exp().sum(-1) if k < 5 else torch.zeros(3)
    value = qad.forward_kl_loss(student, qad.TopKTail(idx, top, tail, 2), temperature=2, mask=mask)
    torch.testing.assert_close(value, ref.float(), rtol=1e-5, atol=3e-7)
    if k == 5:
        for scores in (teacher, teacher.log_softmax(-1)):
            full = qad.forward_kl_loss(student, scores, temperature=2, mask=mask)
            torch.testing.assert_close(value, full, atol=3e-7, rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(value, student)[0], torch.autograd.grad(ref, student)[0])


def test_subnormal_tail_and_zero_tail():
    student = torch.tensor([[500., 0., 0.]], requires_grad=True)
    teacher = qad.TopKTail(torch.tensor([[0]]), torch.tensor([[0.75]]).log(), torch.tensor([0.25]))
    loss = qad.forward_kl_loss(student, teacher)
    assert loss.item() == pytest.approx(.75*np.log(.75) + .25*(np.log(.25) + 500 - np.log(2)))
    torch.testing.assert_close(torch.autograd.grad(loss, student)[0], torch.tensor([[.25, -.125, -.125]]))
    one = replace(teacher, log_probs=torch.zeros(1, 1), tail_mass=torch.zeros(1))
    assert qad.forward_kl_loss(student, one) == 0
    with pytest.raises(ValueError, match="QAD refused: empty student logits"):
        qad.forward_kl_loss(torch.empty(0, 2), qad.TopKTail(torch.empty(0, 1, dtype=torch.long),
                                                            torch.empty(0, 1), torch.empty(0)))


@pytest.mark.parametrize("values", [[0., 0.], [1., 1., 1.], [0., -18.], [0., -100.]])
def test_stable_log_softmax_and_topk_kl_gradients_on_ties(values):
    z32 = torch.tensor([values], dtype=torch.float32, requires_grad=True)
    z64 = torch.tensor([values], dtype=torch.float64, requires_grad=True)
    out32 = qad.stable_log_softmax(z32, dim=-1)
    out64 = torch.nn.functional.log_softmax(z64, dim=-1)
    weights = torch.linspace(-0.7, 0.9, len(values), dtype=torch.float64).unsqueeze(0)
    g32 = torch.autograd.grad((out32 * weights.float()).sum(), z32)[0]
    g64 = torch.autograd.grad((out64 * weights).sum(), z64)[0]
    assert torch.isfinite(g32).all()
    torch.testing.assert_close(g32, g64.float(), rtol=1e-6, atol=1e-6)
    # Match forward_kl_loss TopKTail gradients, including zero gradient at the exact [0.5, 0.5] minimum on [0, 0].
    s = torch.tensor([values], dtype=torch.float32, requires_grad=True)
    p = torch.nn.functional.log_softmax(torch.tensor([values], dtype=torch.float64), dim=-1)
    top, idx = p.topk(1, dim=-1)
    tail = p.scatter(-1, idx, -torch.inf).logsumexp(-1).exp()
    loss = qad.forward_kl_loss(s, qad.TopKTail(idx, top, tail, 1.), temperature=1.)
    gs = torch.autograd.grad(loss, s)[0]
    assert torch.isfinite(gs).all()
    torch.testing.assert_close(gs, torch.zeros_like(gs), rtol=0, atol=1e-7)
    if values == [0., 0.]:
        skew = qad.forward_kl_loss(
            s, qad.TopKTail(torch.tensor([[0]]), torch.tensor([[0.25]], dtype=torch.float64).log(),
                            torch.tensor([0.75], dtype=torch.float64), 1.), temperature=1.)
        torch.testing.assert_close(torch.autograd.grad(skew, s)[0], torch.tensor([[0.25, -0.25]]), rtol=0, atol=1e-7)


def test_checkpoint_and_accumulation_match_combined_batch():
    model = Student({}).float()
    other = deepcopy(model)
    other.gradient_checkpointing_enable = None
    ids = torch.arange(8)[:, None]
    target = model(ids).detach() + torch.linspace(-1., 1., 8)
    whole = qad.QadSample("train", ids, target)
    parts = [qad.QadSample(str(i), ids[s], target[s]) for i, s in enumerate((slice(3), slice(3, 8)))]
    test_ids = ids.T.flip(-1)
    held = [qad.QadSample("held", test_ids, model(test_ids).detach() + torch.linspace(-1., 1., 8))]
    frozen = {k for k in model.state_dict() if k.startswith(("experts.", "o_proj."))}
    config = qad.QadConfig(steps=4, learning_rate=.001)
    qad.run_qad(model, parts, held, replace(config, grad_accum_steps=2), frozen=frozen)
    qad.run_qad(other, [whole], held, config, frozen=frozen)
    assert model.checkpointing and model.replays > other.replays + 2 * config.steps
    for key, t in model.state_dict().items():
        torch.testing.assert_close(t, other.state_dict()[key], rtol=1e-5, atol=2e-6)
    assert not any(model.get_parameter(key).requires_grad for key in frozen)


def test_refuse_invalid_training():
    model = nn.Linear(2, 2)
    sample = qad.QadSample("train", torch.eye(2), torch.ones(2, 2))
    held = [replace(sample, sample_id="eval")]
    with pytest.raises(ValueError, match="overlapping"):
        qad.run_qad(model, [sample], [sample])
    with pytest.raises(ValueError, match="no trainable"):
        qad.select_trainable_parameters(nn.Embedding(4, 4))
    with pytest.raises(ValueError, match="non-finite KL"):
        qad.run_qad(model, [replace(sample, teacher=torch.full((2, 2), torch.nan))], held)
    model.weight.register_hook(lambda grad: grad * torch.nan)
    with pytest.raises(RuntimeError, match="non-finite"):
        qad.run_qad(model, [sample], held)


def test_mutated_wire_refuses(tmp_path, exported):
    base, teacher, wires = exported
    before = {k: tensor_sha256(t) for k, t in wires.items()}
    file = base / "wires.safetensors"
    data = bytearray(file.read_bytes())
    data[-1] ^= 1
    file.write_bytes(data)
    with pytest.raises(ValueError, match="frozen wire"):
        qad.verify_frozen_wires(before, {k: tensor_sha256(t) for k, t in load_file(file).items()})
    with pytest.raises(ValueError, match="file identity differs"):
        qad.distill_checkpoint(base, tmp_path / "bad", *traces(tmp_path, teacher), FIT, model_factory=Student)
    assert not (tmp_path / "bad").exists() and not list(tmp_path.glob(".qad-*"))


def test_stock_causal_model_without_cached_role_hashes(tmp_path, exported, frames):
    from transformers import LlamaConfig, LlamaForCausalLM
    from tessera.unit_artifact import read_unit_artifact

    base, _, wires = exported
    root = tmp_path / "direct"
    root.mkdir()
    owner = "model.layers.0.self_attn.o_proj"
    cfg = LlamaConfig(vocab_size=8, hidden_size=D, intermediate_size=D, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=4, use_cache=False)
    reference = LlamaForCausalLM(cfg).eval()
    # Only the serialized tensors use BF16. Transformers creates the rotary frequencies in FP32.
    reference.load_state_dict({k: t.bfloat16() for k, t in reference.state_dict().items()}, assign=True)
    state = reference.state_dict()
    state.pop(owner + ".weight").copy_(read_unit_artifact(frames[0]))
    for key in ("wire_bytes", "trellis_input_global_scale"):
        state[owner + "." + key] = wires["o_proj." + key]
    save_file(state, root / "model.safetensors")
    group = loader_json((base / CONFIG).read_bytes())["quantization_config"]["config_groups"]["o_proj"]
    group["targets"] = [owner]
    config = cfg.to_dict() | dict(quantization_config=dict(quant_method="tessera", config_groups={"g": group}))
    module = loader_json((base / MANIFEST).read_bytes())["modules"]["o_proj"]
    role, = module["roles"]
    role.pop("cached_blob_sha256")
    role.update(tensor=owner + ".weight", blob_bytes=len(frames[0]))
    modules = {owner: module}
    (root / CONFIG).write_bytes(codec.encoded(config))
    (root / MANIFEST).write_bytes(codec.encoded(dict(modules=modules)))
    mapping = loader_inventory(root)
    digests = {key: tensor_sha256(t) for key, t in state.items()}
    parts = qad._wire_parts(root, mapping, config, modules, digests)
    student = qad._student_model(root, config, modules, mapping, parts, None, "cpu").eval()
    ids = torch.arange(8)[None]
    torch.testing.assert_close(dict(student.named_buffers()), dict(reference.named_buffers()), rtol=0, atol=0)
    torch.testing.assert_close(student.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(student(ids).logits, reference(ids).logits, rtol=0, atol=0)
    assert owner + ".weight" not in qad.select_trainable_parameters(student, retained=mapping.keys() - parts.keys())


def test_refuse_changed_scale_and_teacher_window(tmp_path, exported):
    base, teacher, wires = exported
    paths = traces(tmp_path, teacher)
    out = tmp_path / "invalid"
    window = paths[1] / "window-0.npy"
    data = window.read_bytes()
    window.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="teacher window digest"):
        qad.distill_checkpoint(base, out, *paths, FIT, model_factory=Student)
    window.write_bytes(data)
    wires["experts.0.down_proj.input_global_scale"].mul_(2)
    save_file(wires, base / "wires.safetensors")
    (base / WEIGHT_CONTENT).write_bytes(codec.encoded(shipcard.build_weight_content_manifest(base)))
    with pytest.raises(ValueError, match="differs from the manifest input_global_scale"):
        qad.distill_checkpoint(base, out, *paths, FIT, model_factory=Student)
    assert not out.exists() and not list(tmp_path.glob(".qad-*"))
