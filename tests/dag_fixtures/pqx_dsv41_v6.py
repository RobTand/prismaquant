"""A probe-first DSV4.1 campaign (#6661) with real tensors on virtual Flux: a prior pool with its B2, a unit of another campaign, and a recipe."""
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import pqx_dsv41_dag as D, pqx_dsv41_probe_select as S, pqx_runtime
from prismaquant.pqx_b2_pool import pool_leaves
from prismaquant.pqx_dsv41_contract import ROUTED_ENCODER
from prismaquant.urtq_names import MXL1_TOKEN
from prismaquant.urtq_spec import URTQ1_QUARTER_RATES_TOKEN
from tests import pqx_dsv41_fixtures as F
from tests.dag_fixtures import pqx_dsv41_dag as lab
from tests.dag_fixtures.pqx_dsv41_dag import FIT, SPARKS, bounds, campaign, make_broker, make_world, pin, put, seal_earlier_pool, write_capture

RATES, LAYERS, EXPERTS = [0.5, 1, 1.5, 2.5, 3.5], 2, 4
FAMILY = {"128": "URTQ1", "256": "URTQ1", "384": "URTQ1", "640": "MXL1", "896": "MXL1"}
MENUS = dict(attn=[3, 3.5, 4], shared=[3, 3.5, 4], head=[6], routed=RATES)
WAVE_B, PACKER = "e" * 64, dict(max_unit_seconds=420, setup_seconds=30, seconds_per_expert=1.2, seconds_per_expert_rung=dict(URTQ1=3.5, MXL1=3.0), max_experts_per_unit=3)
PROBE = dict(urtq1=dict(blocks=4, batch=dict(spark=24, celestia=12)), mxl1=dict(blocks=8, batch=dict(spark=24), group=6))
leaf = "layers.{}.ffn.experts.{}.{}".format
urtq = lambda rate: D.routed_format({}, rate, allow_v11=True)
mixed = lambda rate: D.routed_format(dict(codec_family=FAMILY), rate, allow_v11=True)


slot = lambda size: -(-size // 256) * 256  # Each plane of a routed expert starts at a multiple of 256 bytes in the slab of its layer.


@pytest.fixture
def reader(monkeypatch):
    """The pinned reader if the environment has it, or an independent CPU stand-in with the byte formulas of its contract."""
    try:
        return pqx_runtime.contract_mxl1()
    except (ImportError, ValueError):
        pass

    def lattice(k, n, rate, *, span, exceptions, routed, wire=False):
        trellis = k * n * int(4 * rate) // 32
        return 16 + 4 * span + 72 * -(-k * n // 16384) + 16 * exceptions + (trellis if wire else slot(trellis))

    def table(urtq, mx, total, *, mxl1=0):
        assert mx == 0 and urtq + mxl1 == total
        return (148 * urtq + 8 * total if urtq else 0) + (192 * mxl1 + 8 * total if mxl1 else 0)
    stand_in = SimpleNamespace(
        mxl1_leaf_bytes=lattice, dsv41_moe_table_bytes=table, urtq1_moe_slab_bytes=lambda sizes: sum(map(slot, sizes)), aligned_slab_slot=slot,
        urtq1_leaf_bytes_k4=lambda k, n, k4, *, bias_itemsize=0, wire=False: k * n * k4 // 32 + 2 * (k + n) + bias_itemsize * n + 4 * wire,
        urtq1_moe_table_bytes=lambda e, roles, total: 48 * e * roles + 4 * e + 8 * total if e else 0)
    monkeypatch.setattr(pqx_runtime, "contract_mxl1", lambda: stand_in)
    return stand_in


def renderer():
    rng = torch.Generator().manual_seed(11)
    return SimpleNamespace(planes=lambda k, n, rate: F.urtq1(rng, k, n, rate), write_shard=F.write_shard, tensors_sha256=F.tensors_sha256)


def write_fishers(root, shapes, visits):
    """Give the capture a routed output Fisher, and pin it again. Returns the digest of its manifest."""
    manifest, rng = D.read(root / "CAPTURE_MANIFEST.json"), torch.Generator().manual_seed(7)
    for part in (p for p in manifest["parts"] if p.startswith("fisher_")):
        done = D.read(root / part / "COMPLETE.json")
        for l in range(*done["layers"]):
            facts = {leaf(l, e, r): dict(visits=visits[l][e]) for e in range(EXPERTS) for r in S.ROLES}
            tensors = {f"{x}.p_out": F.raw(torch.rand(shapes[x][0], generator=rng)) for x, v in facts.items() if v["visits"]}
            size = F.write_shard(root / part / f"fisher_{l:02d}.safetensors", tensors, sorted(tensors))
            done["files"][f"fisher_{l:02d}.safetensors"] = dict(bytes=size, tensors_sha256=F.tensors_sha256(tensors))
            done["markers"][f"fisher_{l:02d}.json"] = put(root / part / f"fisher_{l:02d}.json", dict(leaves=facts))["sha256"]
        manifest["parts"][part] = put(root / part / "COMPLETE.json", done)["sha256"]
    return put(root / "CAPTURE_MANIFEST.json", manifest)["sha256"]


def cap_of(release, share):
    """Bytes of a rank between the smallest and the largest formats."""
    units, degree = release["units"].items(), release["tensor_parallel"]
    size = lambda routed, dense: sum(u["in_features"] * u["out_features"] * (routed if ".experts." in n else 6 if n == "lm_head" else dense) / 8 / degree for n, u in units)
    return max(release["fixed_resident"]) + int(size(.5, 3) * (1 - share) + size(3.5, 4) * share) + sum(2 * (u["in_features"] + u["out_features"]) for _, u in units)


LOST = ("layers.1.attn.wq_b", 3)  # The guard of the prior pool refused this dense cell, and one expert at 1 bpw.
REFUSED = {LOST, *((leaf(1, 1, role), 1) for role in S.ROLES)}
WEIGHT = [[1000., 30., 3., 1.], [60., 8., .5, 2.]]  # The loss of each expert. The first one always gets the highest rate.
VISITS, SAMPLES = [[50, 30, 5, 0], [40, 9, 20, 3]], [[500, 260, 40, 0], [300, 90, 210, 25]]


@pytest.fixture
def v6(tmp_path, monkeypatch, reader):
    """Two layers of four experts with real tensors: a prior pool with its B2, a unit of another campaign, and a probe recipe for TP1 and TP2."""
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    world, broker, root, text = make_world(tmp_path), make_broker(tmp_path, monkeypatch), tmp_path, F.text_config()
    broker.run_stage, checkpoint, plans = F.pact_campaign.main, F.source_tensors(text), {}
    F.write_source(root / "source", text, checkpoint)
    for topology in ("tp1", "tp2"):
        F.make_plan(root, topology, text, must_understand=["per_expert_mixed_k", MXL1_TOKEN, URTQ1_QUARTER_RATES_TOKEN],
                    candidate_formats=dict(dense=[urtq(r) for r in MENUS["attn"]], routed_moe=[mixed(r) for r in RATES], lm_head=[F.HEAD]))
        shutil.move(root / "plan", root / topology)
        plans[topology] = {k: pin(root / topology / f"{k}.json") for k in ("plan_inputs", "topology")}
    release = {t: D.read(p["plan_inputs"]["path"]) for t, p in plans.items()}
    shapes = {x: (release["tp1"]["units"][u]["out_features"], release["tp1"]["units"][u]["in_features"]) for x, u in pool_leaves(release["tp1"]).items()}

    source = root / "source"
    sums = {str(p.relative_to(source)): D.file_sha(p) for p in (*source.glob("*.safetensors"), source / "tokenizer.json", source / "encoding/encoding.py")}
    sources = put(root / "source_sha256.json", sums)
    tensors = put(root / "source_tensors.json", dict(tensors={k: F.sha(t[2]) for k, t in checkpoint.items()}, shards={k: v for k, v in sums.items() if k.endswith(".safetensors")}))
    draw, mask = Path(world.runtime["draws"]) / FIT, torch.ones((8, 16), dtype=torch.bool)
    save_file(dict(completion_mask=mask, input_ids=torch.arange(mask.numel()).reshape(mask.shape)), str(draw))
    pins = world.pins
    pins.update(source=D.checkpoint(release["tp1"]), source_tensors_sha256=tensors["sha256"],
                draws={FIT: dict(sha256=D.file_sha(draw), mask_sha256=F.sha(mask.numpy().tobytes()), rows=8, active_targets=120)})
    pins["method"]["seq_len"] = 16
    pins["capture"].update(layers=LAYERS, fishers=[dict(rows=[0, 2], parts=[[0, LAYERS]])])
    world.runtime.update(model=str(source), source_tensors=tensors["path"])
    world.root = root / "capture"
    world.gen, _ = write_capture(world.root, pins)
    world.sha = write_fishers(world.root, shapes, VISITS)
    world.tuning.update(draw=FIT, active={"0:4": 60, "4:8": 60}, cuts=["1:2", "0:1"], roster_sha256=release["tp1"]["roster_sha256"])
    capture = dict(root=str(world.root), sha256=world.sha, generation_id=world.gen["generation_id"])

    # The prior pool has 2.5 bpw as URTQ1, and the B2 scores it. One refused cell stays out of the menu.
    del world.encode["paired_l2"]
    world.encode.update(experts=EXPERTS, experts_per_unit=2, o_groups=8, depth_layers=[0, 1], allow_v11=True, menus=dict(MENUS, routed=[0.5, 1, 1.5, 2.5]))
    real = lab.fake_encode
    with monkeypatch.context() as patch:
        patch.setattr(lab, "fake_encode", lambda *a, **k: real(*a, refuse=REFUSED, **k))
        seal_earlier_pool(world, shapes=shapes, approval="a" * 64, renderer=renderer)
    evidence, receipts = D.read(root / "decision.json")["evidence"], {}
    size = lambda x: WEIGHT[int(x.split(".")[1])][int(x.split(".")[4])] if ".experts." in x else 200.
    renders = {f"{n}/{f}": v["tensors_sha256"] for n in D.read(root / "pool/POOL_MANIFEST.json")["units"] for f, v in D.read(root / "pool" / n / "COMPLETE.json")["files"].items()}
    for j, rows in enumerate(([0, 4], [4, 8])):
        seen = {x: 3 if ".experts." not in x else VISITS[int(x.split(".")[1])][int(x.split(".")[4])] for x in shapes}
        b2 = {x: {urtq(r): size(x) * 4. ** -r * (1 + j) if seen[x] else 0. for r in D.menu_of(x, world.encode["menus"])} for x in shapes}
        for x, r in REFUSED:
            del b2[x][urtq(r)]
        receipts[f"b2_{rows[0]:03d}_{rows[1]:03d}"] = put(root / f"prior/receipts/b2_{rows[0]:03d}_{rows[1]:03d}.json", dict(
            schema="prismaquant.pqx_b2_pool.v2", evidence=evidence, rows=rows, active_targets=60, renders=renders, contributing=seen, b2=b2))["sha256"]
    wave1 = put(root / "prior/B2_MANIFEST.json", dict(schema="dsv41.b2_manifest.v2", decision_sha256="a" * 64, active_targets=120, receipts=receipts))

    # Another campaign encoded two experts at 2.5 bpw URTQ1 and at 3.5 bpw MXL1.
    other = dict(schema="dsv41.dag.v6", allow_v11=True, menus=MENUS, groups=8, codec_family=dict(FAMILY, **{"640": "URTQ1"}), numeric_contract=ROUTED_ENCODER)
    unit = dict(id="L00-w0-r640_896-b000", kind="experts", layer=0, expert_ids=[0, 1], rates=[2.5, 3.5], source_tensors_sha256=tensors["sha256"])
    lab.fake_encode(dict(unit=unit, plan_doc=other, digests=pins["source"], capture=dict(root=capture["root"], sha256=capture["sha256"]), code_sha256=WAVE_B), root / "waveb",
                    dict(WSC_HOST="sparky", WSC_JOB="old"), shapes=shapes, renderer=renderer)
    codes = {WAVE_B, D.read(root / "encoded/L00-dense/unit.json")["code_sha256"]}
    seed = dict(schema=S.PRIOR_SEED, capture_manifest_sha256=world.sha, dense_head_pool=pin(root / "pool/POOL_MANIFEST.json"), routed_units=[pin(root / "waveb/unit.json")], code_sha256=sorted(codes))

    memory = dict(mem_available_bytes=F.IDLE, admission_limit_bytes=108 << 30, context_tokens=8192, sequences=1, kv_cache_bytes=F.KV, workers=1, runtime="vllm-pqx")
    policy = dict(schema=S.POLICY, skip_refine_b2=True, wave1_b2=wave1, prior_seed=put(root / "seed.json", seed), source_sha256=sources, packer=PACKER,
                  probe=PROBE,
                  targets=dict(one=dict(cap_bytes=cap_of(release["tp1"], .45), **plans["tp1"], solve=memory),
                               two=dict(cap_bytes=cap_of(release["tp2"], .6), **plans["tp2"], solve=dict(memory, reserve_bytes=18 << 30))))
    world.execution["memory_bounds"].update(probe_urtq1={h: bounds(9, 17) for h in SPARKS} | dict(celestia=bounds(16, 12)), probe_mxl1={h: bounds(9, 19) for h in SPARKS})
    encode = dict(menus=MENUS, experts=EXPERTS, o_groups=8, allow_v11=True, codec_family=FAMILY, depth_layers=[0, 1])
    refused, real, extra = set(), (lab.fake_probe, lab.fake_encode), {}  # ``extra`` multiplies the loss of an MXL1 cell.
    loss = lambda l, e, role, q, codec: WEIGHT[l][e] * 4. ** (-q / 256) * (.8 * extra.get((l, e, q), extra.get("mxl1", 1.)) if codec == "mxl1" else 1.) * (1 + S.ROLES.index(role))
    monkeypatch.setattr(lab, "fake_probe", lambda *a: real[0](*a, shapes=shapes, loss=loss, samples=lambda l, e: SAMPLES[l][e]))
    monkeypatch.setattr(lab, "fake_encode", lambda *a: real[1](*a, refuse=refused, shapes=shapes, renderer=renderer))

    def recipe(b2=None, **changes):
        path = Path(world.recipe(b2, encode=encode, probe=policy | changes))
        put(path, dict(D.read(path), capture=capture))
        return path

    def run(until="dsv41_solve", out="out", **changes):
        return campaign(world, broker, until, recipe=recipe(**changes), out=out)

    def output(status, node, role):
        return D.load_dsv41_json(**D.read(status["attempts"][node]["pin"]["path"])["outputs"][role])[0]

    def wave1(ref=wave1, menu=RATES):
        plan = dict(layers=LAYERS, experts=EXPERTS, allow_v11=True, menus=dict(routed=menu), codec_family=FAMILY)
        return S.read_wave1(ref, plan, seed["dense_head_pool"], pin(draw))
    return SimpleNamespace(world=world, broker=broker, extra=extra, wave1=wave1, run=run, recipe=recipe, output=output, policy=policy, capture=capture, release=release, refused=refused, root=root, shapes=shapes, loss=loss)
