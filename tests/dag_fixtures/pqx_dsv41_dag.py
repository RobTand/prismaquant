"""Shared virtual-Flux DAG harness for DeepSeek-V4.1 controller and B2 pool bridge tests."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

from prismaquant import dag_flux_backend as adapter, dag_reconciler, dag_telemetry as tel, dag_worker_telemetry as wtel, flux_jobs as flux
from prismaquant import pact_campaign_reconcile as controller, pqx_dsv41_dag as D, pqx_dsv41_workers as K
from prismaquant.dag_protocol import HostYield
from prismaquant.urtq_names import format_urtq_name
from prismaquant.urtq_spec import urtq_linear_bytes

NUMERICS = "688e008ef1c18b60ea0b4d35d0e2bb4e0e0956eea316e3305e952d3a49e4bcda"
A, SPARKS = "a" * 64, ("sparky", "sparklina")
MENUS = dict(routed=[1, 1.5], shared=[3], attn=[3], head=[5, 6])
GUARD = dict(version="dsv41-campaign-2", max_row_rel_frob=2.0, base=dict(rel_frob=0.5, row_rel_frob=2.0, row_min_rel_frob=0.35))
LIMITS = dict(rel_m1=2 ** -8, rel_m32=2 ** -8, rel_post_down=2 ** -8, rel_teacher_pre_down=2 ** -7)
GIB = 1 << 30
LAYERS = 3
SHARED = "model.layers.2.ffn.shared_experts.w1"
ATTENTION = "model.layers.2.self_attn.wq_b"
FIT = "b2_fit_128x2048.safetensors"


def bounds(h, u):
    return dict(host_limit_bytes=h * GIB, vram_limit_bytes=u * GIB)


def sample(booked, unified=True, gpu=4):
    return dict(cgroup_peak_bytes=5 * GIB, cgroup_file_bytes=3 * GIB, rss_bytes=GIB, gpu_envelope_bytes=gpu * GIB,
                combined_bytes=(5 + gpu * unified) * GIB, booked_gib=booked)


def put(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(doc if isinstance(doc, bytes) else D.encode_dsv41_json(doc))
    return dict(path=str(path), sha256=D.file_sha(path))


def tensor_file(path, tensors):
    """A safetensors file of zeros from ``{name: (dtype, shape, bytes)}``. Returns its payload size."""
    head, at = {}, 0
    for k, (dtype, shape, size) in sorted(tensors.items()):
        head[k], at = dict(dtype=dtype, shape=list(shape), data_offsets=[at, at + size]), at + size
    raw = json.dumps(head).encode()
    put(path, len(raw).to_bytes(8, "little") + raw + bytes(at))
    return at


def paired_rows(menus, grams=A):
    for leaf, key in ((SHARED, "shared"), (ATTENTION, "attn")):
        for a, b in ((20, 28), (28, 36)):
            for rate in menus[key]:
                arm = dict(rows=[a, b], tensors_sha256="b" * 64, grams_sha256=grams, probe_seeds=[20270101, 20270102], admitted=True, token_loss=2.)
                file = 1 if leaf == SHARED else 0
                sha = hashlib.sha256(json.dumps(["L02-dense", file]).encode()).hexdigest()
                yield dict(leaf=leaf, rate=rate, fisher=dict(deepcopy(arm), tensors_sha256=sha), unit=arm)


def write_capture(root, pins):
    plan = pins["capture"]
    identity = D.dsv41_capture_identity(pins, NUMERICS)
    gen = dict(schema="dsv41.generation.v1", generation_id="b" * 32, identity=identity, identity_sha256=D.digest(identity), plan=plan)
    manifest = dict(schema="dsv41.capture_manifest.v1", generation_id="b" * 32, identity_sha256=gen["identity_sha256"], generation_sha256=put(root / "GENERATION.json", gen)["sha256"], parts={})
    for name, part in D.parts(plan).items():
        files, markers = D.expected_files(part, plan["layers"])
        doc = dict(schema="dsv41.complete.v2", part=name, **part, generation_id="b" * 32, identity_sha256=gen["identity_sha256"], jobs=dict(sweep=dict(exit=0, free="status=FREE x", host="sparky"), verify=dict(exit=0)),
                   files={f: dict(bytes=tensor_file(root / name / f, {"v": ("F32", [2], 8)}), tensors_sha256=A) for f in files}, markers={m: put(root / name / m, dict(m=m))["sha256"] for m in markers},
                   active_targets=plan["active"]["{}:{}".format(*part["rows"])], observed_active_targets=plan["active"]["{}:{}".format(*part["rows"])], peak_bytes=1, wall_s=1.0)
        put(root / name / "sweep_x.json", {})
        manifest["parts"][name] = put(root / name / "COMPLETE.json", doc)["sha256"]
    sha = put(root / "CAPTURE_MANIFEST.json", manifest)["sha256"]
    return gen, sha


def make_world(tmp_path):
    """Pins, a finished capture of 3 layers and a recipe with trixie as an added host."""
    data = tmp_path / "data"
    mask = [[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1], [1, 1, 1, 1]]
    raw = json.dumps(dict(completion_mask=dict(dtype="BOOL", shape=[4, 4], data_offsets=[0, 16]))).encode()
    draw = put(data / "draws/b2_fit.safetensors", len(raw).to_bytes(8, "little") + raw + bytes(sum(mask, [])))
    put(data / "engram/b2_fit_L01.safetensors", b"fit")
    sources, wheel = put(data / "sources.json", dict(tensors={})), {k: put(data / f"{k}.whl", k.encode()) for k in D.KINDS}
    plan = dict(layers=LAYERS, blocks=[[0, 2], [2, 4]], fishers=[dict(rows=[0, 2], parts=[[1, 3], [0, 1]])], active={"0:2": 5, "2:4": 4})
    fleet = {h: dict(kind="spark", model=m, stages=["capture", "encode", "parity"]) for h, m in zip(SPARKS, ("staged", "shared"))}
    fleet |= dict(celestia=dict(kind="celestia", model="shared", stages=["encode", "parity"]), trixie=dict(kind="trixie", model="shared", stages=["encode"], kinds=["experts"], max_experts=16, nap_s=120))
    pins = dict(source=dict(config_sha256="1" * 64, index_sha256="2" * 64), draws={"b2_fit.safetensors": dict(sha256=draw["sha256"], mask_sha256=hashlib.sha256(bytes(sum(mask, []))).hexdigest(), rows=4, active_targets=9)},
                engram={}, harness=dict(src_tree_sha256="3" * 64), method=dict(seed=17, probes=1, seq_len=4), hosts={k: dict(image_id=k * 3, wheel_sha256=wheel[k]["sha256"], pq_io_rs_sha256="4" * 64) for k in D.KINDS}, capture=plan, guard=GUARD,
                continuation=dict(parts={}), source_tensors_sha256=sources["sha256"], shared_source=dict(path="/m", shards={}), fleet=fleet, parity=dict(LIMITS, families=["celestia", "spark"], source="text"))
    pins["numerics_sha256"] = NUMERICS
    root = data / "capture"
    gen, sha = write_capture(root, pins)

    image = {k: f"reg/{k}@sha256:" + "a" * 64 for k in D.KINDS}
    card = dict(host="trixie", platform="x86_64-cuda", device="sm_86", gpus=1, shares_per_gpu=1, uma=False, device_bytes=9 << 30, host_bytes=10 << 30)
    claim = dict(numeric_class="sm_86", rate=1.05, image=image["trixie"], kernel=wheel["trixie"]["sha256"])
    proof = put(data / "trixie-evidence.json", dict(card, schema="prismaquant.host_evidence.v1", role="encode", **claim))
    admitted = put(data / "eligibility.json", dict(schema="prismaquant.host_eligibility.v1", generation=2, hosts=[dict(card, cores=4, memory_gib=10, scratch=["/var/tmp", "ext4"], qualifications=dict(encode=dict(claim, evidence=dict(proof, path="trixie-evidence.json"))))]))
    runtime = dict(numerics="/n", numerics_sha256=NUMERICS, src="/s", model="/m", staged_model="/sm", harness="/h", sizing="/z", source_tensors=sources["path"], io_rs_root="/r", io_rs={}, draws=str(data / "draws"), engram=str(data / "engram/b2_fit"), images=image, wheels={k: v["path"] for k, v in wheel.items()})
    encode = dict(menus=MENUS, experts=32, experts_per_unit=16, o_groups=2, depth_layers=[0, 2])
    encode["paired_l2"] = put(data / "paired.json", dict(schema="dsv41.paired_l2.v1", draw_role="encode", capture_manifest_sha256=sha,
        guard=GUARD, code_sha256=D.digest([D.tree_sha(Path(K.__file__).parent, ("pqx_dsv41_workers.py", "pqx_dsv41_contract.py")), NUMERICS, pins["harness"]]),
        plan_sha256=hashlib.sha256(D.encode_dsv41_json(D.make_plan(plan, encode))).hexdigest(),
        pairs=list(paired_rows(MENUS, D.digest({"rows_000_002": A, "rows_002_004": A})))))
    memory = {shape: {h: bounds(host, gpu) for h in SPARKS} for shape, host, gpu in (
        ("encode", 16, 20), ("head", 20, 15), ("parity", 12, 16), ("b2_forward", 75, 17), ("b2_reverse", 30, 20))}
    memory["encode"].update(celestia=bounds(24, 12), trixie=bounds(10, 9))
    memory["parity"]["celestia"] = bounds(18, 12)
    execution = dict(python="/usr/bin/python3", resources=dict(output_bytes=1 << 20, filesystem=str(tmp_path)), host_eligibility=admitted, max_retries=0, memory_bounds=memory)
    execution.update(io_gate_path="gate", admission_path="admit", gate_max_age_s=7200)
    (tmp_path / "gate").write_text("GO 1000000")
    row = dict(ok=True, admit_exclusive=True, admit_shared=False, gate_state="BACKOFF", external_gpu_count=0, throttled=False)
    put(tmp_path / "admit", dict(epoch=1000000, io_gate=dict(ok=True, fresh=True, verdict="GO"), per_spark=dict.fromkeys(SPARKS, row)))

    def recipe(b2=None, **changes):
        docs = dict(pins={k: v for k, v in pins.items() if k != "numerics_sha256"}, runtime=runtime, encode=encode, execution=execution) | changes | ({"b2": b2} if b2 else {})
        doc = dict(schema=D.SCHEMA, capture=dict(root=str(root), sha256=sha, generation_id="b" * 32))
        return put(tmp_path / "recipe.json", doc | {k: put(tmp_path / f"{k}.json", v) for k, v in docs.items()})["path"]

    tuning = dict(hosts=dict(sparky="staged", sparklina="shared"), draw="b2_fit.safetensors", draw_role="b2_fit", probe_distribution="rademacher", temperature=1.0, roster_sha256=None, active={"0:2": 5, "2:4": 4}, cuts=["2:3", "0:2"], experts_per_token=2)
    return SimpleNamespace(root=root, sha=sha, pins=pins, gen=gen, recipe=recipe, tuning=tuning, runtime=runtime, encode=encode, execution=execution, tmp=tmp_path)


def split_parity(world):
    """Pin another Spark wheel and image for parity only. The other kinds keep the producer pins."""
    wheel = put(world.tmp / "data/parity_spark.whl", b"parity-spark")
    hosts = D.producer_host_pins(world.pins)
    world.pins["parity_hosts"] = dict(hosts, spark=dict(hosts["spark"], wheel_sha256=wheel["sha256"], image_id="parity-image"))
    world.runtime["parity_wheels"] = dict(D.producer_wheels(world.runtime), spark=wheel["path"])
    world.runtime["parity_images"] = dict(D.producer_images(world.runtime), spark="reg/parity@sha256:" + "c" * 64)


def single(n=16, k=32):
    import struct
    # Every low and high E2M1 nibble is 0xf (-6). All of them have exponent 127.
    return struct.pack("<4s4BIIf", b"MXL1", 127, 1, 127, 127, n, k, 6.6 / 0.293886130554747) + bytes(72)


def shape_of(leaf):
    return [16, 32] if leaf.endswith("w2") else [32, 16]


def unit_files(output, unit, plan, digests, bind, refuse=(), shapes=None, renderer=None, *, allow_v11=False, price_sha256=A):
    """Use small headers for controller tests and optional real planes for release tests."""
    render = renderer() if shapes and renderer else None
    v11 = bool(allow_v11 or D.plan_allows_v11(plan))
    v11_kw = dict(allow_v11=True) if v11 else {}
    groups = {}
    sparse = "expert_ids" in unit
    for x in D.leaves_of(unit, plan):
        if sparse:
            for r in D.unit_rates(x, unit, plan["menus"]):
                groups.setdefault((int(x.split(".")[4]), r), []).append(x)
        else:
            groups.setdefault((x.endswith("w2"), ".shared_experts." in x), []).append(x)
    for i, ((expert, rung), leaves) in enumerate(groups.items()):
        rows, tensors = [], {}
        for x in leaves:
            for rate in ([rung] if sparse else D.unit_rates(x, unit, plan["menus"])):
                n, k = shapes[x] if shapes else shape_of(x)
                name = D.routed_format(plan if ".experts." in x else {}, rate, **v11_kw)
                lattice = name.startswith("MXL1_")
                if lattice:
                    from prismaquant import mxl1
                    plane = single(n, k)
                    lay = mxl1.linear_bytes(k, n, rate, span=1, exceptions=0)
                    tensors[f"{x}|{name}.mxl1_plane"] = ("I16", [46], plane)
                    tensors[f"{x}|{name}.mxl1_trellis"] = ("I16", list(lay.trellis_shape), bytes(lay.trellis_bytes))
                elif render:
                    lay = urtq_linear_bytes(k, n, rate, **v11_kw)
                    tensors |= {f"{x}|{name}.{p}": t for p, t in render.planes(k, n, rate).items()}
                else:
                    lay = urtq_linear_bytes(k, n, rate, **v11_kw)
                    tensors |= {f"{x}|{name}.ext.trellis": ("I16", lay.trellis_shape, 2 * math.prod(lay.trellis_shape)), f"{x}|{name}.urtq1": ("I32", [], 4), f"{x}|{name}.su": ("F16", [k], 2 * k), f"{x}|{name}.sv": ("F16", [n], 2 * n)}
                bad = (x, rate) in refuse
                guard = dict(rel_frob=0.3, max_row_rel_frob=2.4 if bad else 1.0, reasons=[])
                why = D.rejections(0.5, guard, 2.0)
                routed = ".ffn.experts." in x
                price = "unit (routed policy)" if routed else "exact completion diagonal" if x == "head" else "completion-masked Rademacher estimate"
                rows.append(dict(leaf=x, format=name, rate=rate, shape=[n, k], scale_dtype="fp16", guard=guard, guard_version=GUARD["version"], admitted=not why, rejected=why, proxy_error=0.5, unit_price=routed, price=price, wire_bytes=lay.disk_bytes, resident_bytes=lay.resident_bytes))
                if routed and "numeric_contract" in plan:
                    down = x.endswith(".w2")
                    active = sparse and "codec_family" in plan and expert < 2
                    rows[-1].update(numeric_contract=plan["numeric_contract"], samples=(k if down else n) if active else 0, beta=0.5 if down else 1.,
                                    sigma_reg=1.025 - .5 * active if down else .3, near_miss_prior=down and not active, floored_rows=0)
                    if active and not down:
                        rows[-1].update(price="swiglu_vjp_w2_norm2", price_sha256=price_sha256, unit_price=False)
                if lattice:
                    rows[-1].update(mxl1=mxl1.plane_info(plane, k, n), scale_dtype="e8m0")
        file = f"e{expert:03d}-R{int(rung * 256)}.safetensors" if sparse else f"part{i}.safetensors"
        size = (render.write_shard if render else tensor_file)(output / file, tensors)
        sha = render.tensors_sha256(tensors) if render else hashlib.sha256(json.dumps([bind["unit"], i]).encode()).hexdigest()
        put((output / file).with_suffix(".json"), dict(rows=rows, digests=digests, inputs=[], guard=GUARD, bind=bind, files={file: dict(bytes=size, tensors_sha256=sha)}))


def fake_encode(spec, output, env, refuse=(), shapes=None, renderer=None):
    unit, plan = spec["unit"], spec["plan_doc"]
    allow_v11 = D.spec_allows_v11(spec)
    bind = dict(unit=unit["id"], claim=f"{output.parent.parent.name}.{output.parent.name}")
    host = env["WSC_HOST"]  # The prices of celestia differ from those of a Spark in their last bits.
    unit_files(output, unit, plan, spec["digests"], bind, refuse, shapes, renderer, allow_v11=allow_v11, price_sha256=A if host in SPARKS else "b" * 64)
    got = D.check_unit_files(output, unit, plan, GUARD, spec["digests"], bind, allow_v11=allow_v11)
    budget = spec.get("budget", D.booking(True, **bounds(16, 20)))
    put(output / "unit.json", dict(got, budget=budget, **sample(budget["booked_gib"], host in SPARKS), schema="dsv41.encode_unit.v1", unit=unit, bind=bind, host=host, job=dict(exit=0, job=env["WSC_JOB"]), read_back=len(got["files"]), capture=spec["capture"], env=env, code_sha256=spec.get("code_sha256", A), peak_bytes=(5 if host in SPARKS else 1) << 30, wall_s=100.0,
                                   timings=dict(setup_s=20.0, io_read_s=15.0, io_wait_s=2.0, compute_s=70.0, write_s=5.0, cells=len(got["cells"]), units=1, peak_vram_bytes=4 << 30)))


def fake_probe(spec, output, env, shapes=None, loss=lambda layer, e, role, q, family: 4.0 ** (-q / 256), samples=lambda layer, e: 100 * (e < 2)):
    """A complete probe of one layer and codec, with synthetic losses of one visit."""
    from prismaquant import mxl1, pqx_dsv41_probe as P

    unit, layer, experts = spec["unit"], spec["unit"]["layer"], {}
    own = {r: list((shapes or {}).get(f"layers.{layer}.ffn.experts.0.{r}", shape_of(r))) for r in P.ROLES}
    for e in unit["expert_ids"]:
        row = experts[str(e)] = dict(samples=samples(layer, e), losses=[[loss(layer, e, r, int(256 * q), spec["codec"]) for q in unit["rates"]] for r in P.ROLES])
        if spec["codec"] == "mxl1":
            row["mxl1_planes"] = [dict(mxl1.plane_info(single(n, k), k, n), plane_bytes=92) for n, k in own.values()]
    budget, spark = spec["budget"], env["WSC_HOST"] in SPARKS
    put(output / "probe.json", dict(budget=budget, **sample(budget["booked_gib"], spark), schema=P.SCHEMA, layer=layer, codec=spec["codec"], rates=unit["rates"], blocks_per_proj=spec["settings"]["blocks"],
                                    capture_manifest_sha256=spec["capture"]["sha256"], code_sha256=spec["code_sha256"], x2=3.0, shapes=own, experts=experts, capture=spec["capture"], host=env["WSC_HOST"],
                                    job=dict(exit=0, job=env["WSC_JOB"]), env=env, peak_bytes=(5 if spark else 1) << 30, wall_s=200.0,
                                    timings=dict(setup_s=20.0, compute_s=180.0, cells=3 * len(experts) * len(unit["rates"]), units=1, peak_vram_bytes=4 << 30)))


def live_result(cell_list, **policy):
    rates, _ = D.picked(cell_list, **policy)
    routed = [x for x in rates if ".experts." in x]
    moe = dict(experts=len({x.rpartition(".")[0] for x in routed}), rates=sorted({rates[x] for x in routed}), resident_delta=0, **{m: dict(rel_post_down=0.002, rel_teacher_pre_down=0.003) for m in ("m6", "m64")}) if routed else None
    return rates, dict(linear={x: dict(rate=r, resident_delta=0, rel_m1=0.001, rel_m32=0.0015) for x, r in rates.items() if ".experts." not in x}, moe=moe)


def fake_parity(spec, output, env):
    units = D._units(spec["units"])
    listed = sorted(c for u in units.values() for c in u["cells"])
    families = spec.get("plan_doc", {}).get("codec_family")
    rates, live = live_result(listed, sparse=any("expert_ids" in u["unit"] for u in units.values()), families=families, rates=spec.get("rates"))
    proof = {}
    if families:
        proof.update(codec_family=families, accounting_scope="standalone_moe_plan_unpadded_trellis_plane_table_v2")
        if moe := live["moe"]:
            proof["mxl1_b2_rates"] = [2.5, 3, 3.25, 3.5, 3.75]
            moe["completed"] = [[m, b, r, p] for m in (6, 64) for b in ("complete_bf16", "partial_fp32")
                                for r in moe["rates"] for p in ("w1", "w2", "w3")]
    spark = env["WSC_HOST"] in SPARKS
    budget = spec.get("budget", D.booking(spark, **(bounds(12, 16) if spark else bounds(18, 12))))
    put(output / "parity.json", dict(**proof, budget=budget, **sample(budget["booked_gib"], spark), schema="dsv41.parity.v6", layer=spec["layer"], guard=spec["guard"], units={n: D.digest(u) for n, u in units.items()}, cell_list=listed, stored_guard_checked=sum(ok for *_, ok in listed), native_fallback=[], rates=rates, live=live, env=env,
                                     resident_delta_bytes=[0] * (len(live["linear"]) + bool(live["moe"])), timings=dict(setup_s=20.0, compute_s=60.0, cells=len(listed), units=1)))


def fake_b2(spec, output, env, *, mxl1_loss=0.0625):
    part, e, files = spec["part"], spec["evidence_doc"], {}
    expected = D.read(spec["expected"]["path"])
    tokens = (part["rows"][1] - part["rows"][0]) * e["b2"]["seq_len"]
    use_pilot = bool(part.get("pilot_check"))
    for l in range(*part["layers"] or (0, 0)):
        layers = ([-1] if l == spec["layers"] - 1 else []) + [l]
        menu, renders = {}, {}
        for x in layers:
            entry = expected[str(x)]
            mk, rk = ("pilot_menu", "pilot_renders") if (use_pilot and "pilot_menu" in entry) else ("menu", "renders")
            menu, renders = menu | entry[mk], renders | entry[rk]
        # Each token goes to two experts of the 32: the first two.
        visits = {x: tokens if ".experts." not in x or int(x.split(".")[4]) < 2 else 0 for x in menu}
        loss = lambda f: mxl1_loss if f.startswith("MXL1_") else 0.25
        doc = dict(layers=layers, b2={x: {f: loss(f) if visits[x] else 0.0 for f in fs} for x, fs in menu.items()}, contributing=visits, visits=visits, renders=renders)
        put(output / f"b2_{l:02d}.json", dict(rows=part["rows"], probes=1, contract=D.CONTRACT, b2=doc | dict(sha256=D.digest(doc))))
    if part["layers"] is None:
        put(output / "head.safetensors", b"x"), put(output / "head.meta.json", {})
    last = part["layers"] is not None and part["layers"][0] == 0
    state = D.state_dir(Path(spec["forward"]) if spec["forward"] else output)
    sha = None if last else hashlib.sha256(part["name"].encode()).hexdigest()
    args = dict(state=state, handoff_sha256=spec["state"] and spec["state"]["sha256"])
    provenance = D.b2_draw_disjoint_provenance(spec["capture"]["sha256"], spec["generation_id"])
    put(output / "sweep_x.json", dict(env=env, args=args, handoff=dict(sha256=sha), identity=dict(generation_id=spec["generation_id"], identity_sha256=e["identity_sha256"], draw=dict(sha256=e["b2"]["draw_sha256"], rows=part["rows"], role="b2_fit", disjoint=None, disjoint_provenance=provenance)), rows=part["rows"], **spec["pins"]["method"],
                                      digests=spec["pins"]["source"], active_targets=spec["b2"]["active"]["{}:{}".format(*part["rows"])], peaks=dict(conservative_uma=5 << 30, cuda_reserved=4 << 30, maxrss=GIB), wall_s=400.0))
    files = {p.name: D.file_sha(p) for p in output.iterdir()}
    put(output / "part.json", dict(budget=spec["budget"], **sample(spec["budget"]["booked_gib"]), schema="dsv41.b2_part.v2", part=part, draw_disjoint_provenance=provenance, files=files, sweep="sweep_x.json", env=env, state=dict(sha256=sha, dir=state), timings=dict(setup_s=20.0, compute_s=300.0, tokens=tokens, units=1)))


class Broker:
    """Flux on virtual time. A job computes its output at its submission and ends ``seconds`` later. Its host can yield."""

    def __init__(self, tmp, monkeypatch):
        self.now, self.jobs, self.yields, self.tmp = 1_000_000.0, {}, {"trixie": 1}, tmp
        self.lock = threading.RLock()
        self.source = dict(checkout=str(Path(controller.__file__).resolve().parents[1]), commit="c" * 40, tree="d" * 40)
        self.patch = monkeypatch
        clock = lambda: self.now
        for module in (dag_reconciler, controller):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, time=clock, sleep=self.sleep))
        real = tel.DagTelemetryCollector.__init__
        monkeypatch.setattr(tel.DagTelemetryCollector, "__init__", lambda s, *a, **k: real(s, *a, **k | dict(clock=clock, mono=clock)))
        monkeypatch.setattr(controller, "WorkerTelemetry", lambda directory: self.worker(directory))
        monkeypatch.setattr(flux, "_SHARED_ROOT", tmp)
        monkeypatch.setattr(flux, "_source_identity", lambda _root: self.source)
        monkeypatch.setattr(flux, "_source_git", lambda *_: self.source["commit"])
        monkeypatch.setattr(flux, "_profile_identity", lambda _resources=None: dict(profile=flux._PROFILE, uri="local:///t", broker_starttime="42"))
        monkeypatch.setattr(flux, "_instance_uri", lambda: "local:///t")
        monkeypatch.setattr(flux, "_flux_run", self.run)
        monkeypatch.setattr(flux, "wait_any", self.wait)
        monkeypatch.setattr(K, "launch_dsv41", self.launch)
        monkeypatch.setattr(K, "cgroup_dir", lambda: tmp)
        (tmp / "memory.peak").write_text(str(2 * GIB))
        (tmp / "memory.stat").write_text("file 1\n")
        self.drains = {}
        monkeypatch.setattr(adapter, "_fv1e", self.fv1e)
        monkeypatch.setattr(dag_reconciler, "available", lambda *_: 1 << 50)

    peak = gpu_peak = 1 << 30
    run_stage = None  # The campaign CLI, for a test that solves a release.

    def fv1e(self, host, *args):
        if args[0] == "jobs":
            return ""
        if args[1] == "undrain":
            self.drains.pop(host)
        elif args[2] == "0":
            self.drains[host] = args[-1]
        return self.drains.get(host, "")

    def sleep(self, seconds):
        self.now += seconds

    def worker(self, directory):
        t = wtel.WorkerTelemetry(directory, clock=lambda: self.at, mono=lambda: self.at)
        sampler = SimpleNamespace(samples=[330.0 if self.host == "trixie" else 65.0], envelope_w=370.0 if self.host == "trixie" else 140.0, error=None, start=lambda: None, stop=lambda: None)
        real = t.hardware
        t.hardware = lambda **k: real(sampler=sampler, **k)
        return t

    def launch(self, spec, output, telemetry):
        host = self.host
        if self.yields.get(host):
            self.yields[host] -= 1
            self.at += 2
            raise HostYield(f"{host} has other work")
        output.mkdir(parents=True)
        env = dict(WSC_HOST=host, WSC_JOB=self.id, WSC_IMAGE_ID=spec["host"]["pins"]["image_id"], WSC_WHEEL_SHA=spec["host"]["pins"]["wheel_sha256"])
        assert spec["host"]["name"] == host
        telemetry.event("container_ready")
        with telemetry.span("io_read", tier="shared_fs", bytes=6 << 30):
            self.at += 20
        with telemetry.span("compute"):
            self.at += {"sparky": 100, "sparklina": 110, "celestia": 80, "trixie": 95}[host]
            if spec["op"] == "b2":
                fake_b2(spec, output, env)
            else:
                dict(probe=fake_probe, encode=fake_encode, parity=fake_parity)[spec["op"]](spec, output, env)
        doc = D.read(output / dict(probe="probe.json", encode="unit.json", parity="parity.json", b2="part.json")[spec["op"]])
        telemetry.work(**doc["timings"], **{k: doc[k] for k in D.MEMORY_FIELDS}, host_budget_bytes=spec["budget"]["host_limit_bytes"])
        return {k: doc[k] for k in D.MEMORY_FIELDS}

    def run(self, args, **_kwargs):
        with self.lock:  # The preflight of several hosts overlaps.
            return self.reply(args)

    def reply(self, args):
        done = lambda text="", rc=0: subprocess.CompletedProcess(args, rc, text, "")
        if args[0] == "submit":
            return done(self.submit(args))
        if args[:2] == ["getattr", "broker.starttime"]:
            return done("42")
        if args[0] == "jobs":
            return done("".join(f"{i} {'RUN' if self.jobs[int(i)]['end'] > self.now else 'INACTIVE'}\n" for i in args[3:]))
        if args[:2] == ["kvs", "get"]:
            hosts = ["dl380g10", *SPARKS, "celestia", "trixie"]
            return done(json.dumps(dict(version=1, execution=dict(nodelist=[",".join(hosts)], R_lite=[dict(rank=str(i), children=dict(core="0-9", **({"gpu": "0-3" if h in SPARKS else "0"} if i else {}))) for i, h in enumerate(hosts)]))))
        if args[0] == "hostlist":
            return done(args[-1].replace(",", " "))
        job = self.jobs[int(args[2] if args[1] in ("info", "wait-event") else args[-1])]
        if args[1] == "wait-event":
            self.now = max(self.now, job["end"])
            return done()
        events = [e for e in job["events"] if e["timestamp"] <= self.now]
        if args[1] == "eventlog":
            return done("\n".join(map(json.dumps, events)))
        if args[1] == "info":
            return done(json.dumps(dict(version=1, execution=dict(R_lite=[dict(rank="1")]))))
        if args[1] == "status":
            code = job["code"]
            return done(json.dumps(dict(id=job["id"], exception_occurred=False, result=2 if code else 1, waitstatus=code << 8)), code)
        raise AssertionError(args)

    def submit(self, args):
        env = dict(a[6:].split("=", 1) for a in args if a.startswith("--env=") and "=" in a[6:])
        need = next(a for a in args if a.startswith("--requires="))
        self.host = need.partition("host:")[2].split(",")[0].split(" ")[0]
        number = 100 + len(self.jobs)
        self.id, gpu = str(number), "gpu=" in next(a for a in args if "shape" in a)
        start = self.now + 1
        self.at = start
        record = Path(env["OUT"])
        if "--check-worker" in args:
            (record / "stdout").write_text(f"{self.host} /usr/bin/python3")
            code = 0
        else:
            at = args.index("--worker")
            with self.patch.context() as m:
                for k, v in dict(env, FLUX_JOB_ID=self.id, CUDA_VISIBLE_DEVICES="0" if gpu else "-1").items():
                    m.setenv(k, v)
                m.setattr(D, "STATE", self.tmp / "state" / self.host)
                code = controller.run_worker(self.run_stage, *args[at + 1:])
            self.at += 3
        for name, doc in (("scratch", dict(host=self.host, job_id=self.id, path="/s", memory_peak_bytes=self.gpu_peak if gpu else self.peak)), ("cleanup", dict(job_id=self.id, path="/s", removed=True, process_group_empty=True))):
            (record / f"{name}.json").write_text(json.dumps(doc))
        ends = dict(submit=self.now, alloc=start, start=start, finish=self.at, clean=self.at)
        self.jobs[number] = dict(id=number, end=self.at, code=code, host=self.host, gpu=gpu, start=start, args=args, events=[dict(name=n, timestamp=t, **({"context": dict(status=code << 8)} if n == "finish" else {})) for n, t in ends.items()])
        return self.id

    def wait(self, submissions, timeout):
        ends = [self.jobs[int(s.job_id)]["end"] for s in submissions]
        self.now = min((e for e in ends if e > self.now), default=self.now)
        return True


def make_broker(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "require_share", lambda _p: None)
    return Broker(tmp_path, monkeypatch)


def campaign(world, broker, until, b2=None, *, recipe=None, out="out"):
    recipe = recipe or world.recipe(b2)
    fleet = controller._fleet(D.recipe(recipe, until)[1])
    backend = adapter.FluxBackend(Path(broker.source["checkout"]), world.tmp / "records", fleet=fleet, clock=lambda: broker.now)
    return controller.run_campaign(recipe, world.tmp / out, until=until, backend=backend, ledger=world.tmp / "ledger.db", records=world.tmp / "records",
                                   run_stage=broker.run_stage)


def pin(path):
    return dict(path=str(path), sha256=D.file_sha(path))


def seal_earlier_pool(world, *, shapes=None, approval=A, renderer=None):
    """Seal units from another worker. The current writer signs only the B2 facts."""
    root, pins = world.tmp, world.pins
    plan = D.make_plan(pins["capture"], world.encode)
    capture = dict(root=str(world.root), sha256=world.sha, generation_id=world.gen["generation_id"])
    previous = D.digest([D.digest("a66ed5a7e"), NUMERICS, pins["harness"]])
    digests, units = D.checkpoint(pins["source"]), {}
    for unit in plan["units"]:
        output = root / "encoded" / unit["id"]
        fake_encode(dict(unit=unit, plan_doc=plan, digests=digests, capture=capture, code_sha256=previous),
                    output, dict(WSC_HOST="sparky", WSC_JOB="old"), shapes=shapes, renderer=renderer)
        units[unit["id"]] = pin(output / "unit.json")
    ref = put(root / "encoded/plan.json", plan)
    D.seal_pool(dict(plan=ref, units=units, depth=dict(sha256=A), capture=capture, generation_id=capture["generation_id"]), root)
    manifest = pin(root / "pool/POOL_MANIFEST.json")
    pool = D.Pool(root / "pool", manifest["sha256"], plan, GUARD, digests)
    assert pool.bound["manifest_sha256"] == previous
    roster = D.dsv41_roster_sha256([pool.layer(l)[0] for l in range(-1, plan["layers"])], pins["source"], allow_v11=D.plan_allows_v11(plan))
    tuning = dict(world.tuning, roster_sha256=roster)
    facts = D.b2_facts(dict(b2=tuning, pins=pins, runtime=world.runtime), plan, pool, world.gen["identity_sha256"], roster)
    tuning["decision"] = put(root / "decision.json", dict(schema="prismaquant.pqx_release_decision.v1", plans=dict(tp1=approval), evidence=facts))
    recipe = Path(world.recipe(tuning, pool=dict(schema="dsv41.pool_input.v1", plan=ref, pool=manifest)))
    put(recipe, dict(D.read(recipe), capture=capture))
    return recipe


def fake_triton(monkeypatch):
    """The render kernel on the CPU. NumPy runs the body of the kernel for many tiles at once, and an offset outside a plane fails."""
    import numpy as np
    import torch

    class V(np.ndarray):
        def to(self, dtype, bitcast=False):
            return self.view(dtype) if bitcast else self.astype(dtype)

    class Pointer:
        def __init__(self, plane, at=0):
            self.plane, self.at = plane, at

        def __add__(self, offset):
            assert np.asarray(offset).min() >= 0
            return Pointer(self.plane, self.at + offset)

    def store(pointer, value):
        pointer.plane[pointer.at] = value

    class Launch:
        def __init__(self, body):
            self.body = body

        def __getitem__(self, grid):
            def launch(*args, num_warps, **constants):
                assert all(x.is_contiguous() for x in args if isinstance(x, torch.Tensor))
                for lo in range(0, *grid, 8192):
                    tl.program_id = lambda axis: np.arange(lo, min(lo + 8192, *grid))[:, None].view(V)
                    self.body(*(Pointer(x.reshape(-1).numpy()) if isinstance(x, torch.Tensor) else np.full((1, 1), x, np.int32).view(V) for x in args), **constants)
            return launch

    asm = {"mul.rn.f32 $0, $1, $2;": np.multiply, "sub.rn.f32 $0, $1, $2;": np.subtract}
    tl = SimpleNamespace(constexpr=int, arange=lambda a, b: np.arange(a, b, dtype=np.int32).view(V), full=lambda shape, x, dtype: np.full(shape, x, dtype), store=store,
                         load=lambda p: p.plane[p.at].view(V), where=lambda c, a, b: np.where(c, a, b).view(V),
                         inline_asm_elementwise=lambda text, constraints, args, **_: asm[text](*args),
                         **{k: getattr(np, k) for k in ("int32", "int64", "uint32", "uint64", "float32")})
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(jit=Launch, language=tl))
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    monkeypatch.setattr(K, "_TRITON_RENDER_SUB_KERNEL", None)
    monkeypatch.setattr(K, "_TRITON_URTQ_BOOKS", {})
    monkeypatch.setattr(K, "_TRITON_URTQ_SCHEDULES", {})
    return K._triton_render_sub_kernel()
