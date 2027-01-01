"""CPU inputs and pool writer for sparse routed expert jobs."""
from contextlib import nullcontext

from safetensors.torch import save_file

from prismaquant import pact_sparse_select as select, pqx_dsv41_dag as dag
from tests import pqx_dsv41_fixtures as tensors
from tests.dag_fixtures.pqx_dsv41_dag import A, put

DIGESTS = dict(config_sha256="b" * 64, index_sha256="c" * 64)
CAPTURE = dict(sha256="d" * 64)
BUDGET = dag.booking(True, 8 << 30, 4 << 30)


def shape_of(leaf):
    return [32, 64] if leaf.endswith("w2") else [64, 32]


def plan_for(*, limit=16, fill=True, second=True, native=True, source=A, mode=select.PRICE_MODE_POST_THETA, random=(3,)):
    rungs = (256, 384, 512, 640) + (1088,) * native
    panel = select.Wave0Panel((0,), {0: tuple(range(6))}, {0: (0,)}, {0: random}, rungs, (256,) + (1088,) * native, 42)
    families = {q: "MXFP4_NATIVE" if q == 1088 else "URTQ1" for q in rungs}
    requests = [panel.cell_kind_map(0)]
    if second:
        requests.append({(1, 384): "winner", (2, 512): "guard_fallback"})
    packer = select.PackerConfig(max_experts_per_unit=limit, seconds_per_expert_rung=30.0, allow_fill=fill)
    waves = [select.build_selective_encode_manifest(wave=w, panel=panel, requested_cells_by_layer={0: req},
                                                    packer=packer, codec_family=families, price_mode=mode) for w, req in enumerate(requests)]
    encode = dict(experts=6, o_groups=1, depth_layers=[0], menus=dict(attn=[3], shared=[3], head=[5], routed=[1, 1.5, 2, 2.5]))
    return dag.make_sparse_plan(dict(layers=1), encode, waves, source_tensors_sha256=source)


def work_spec(root, plan, unit):
    if dag.is_probe_plan(plan):
        return dict(plan_doc=dag._plan_doc(plan), unit=unit, allow_v11=True, mxl1=True, source_tensors_sha256=plan["source_tensors_sha256"],
                    selective_manifest=put(root / "wave.json", plan["probe_wave"]))
    wave = next(w for w in plan["waves"] if any(u["unit_id"] == unit["id"] for u in w["units"]))
    return dict(plan_doc={k: plan[k] for k in ("schema", "menus", "groups")}, unit=unit,
                source_tensors_sha256=plan["source_tensors_sha256"], selective_manifest=put(root / "wave.json", wave))


class Store:
    """Synchronous CPU fixture for the pinned writer. Hash tensor names, shapes, types and bytes independently."""
    def __init__(self, root, **_):
        self.root, self.files = root, {}
        root.mkdir(parents=True)

    def put(self, file, data):
        assert file not in self.files
        save_file(data, self.root / file)
        raw = {k: tensors.raw(v) for k, v in data.items()}
        self.files[file] = dict(bytes=sum(len(v[2]) for v in raw.values()), tensors_sha256=tensors.tensors_sha256(raw))

    def mark(self, name, doc, files):
        put(self.root / name, dict(doc, files={f: self.files[f] for f in files}))

    def read_back(self):
        for file, meta in self.files.items():
            dag.dsv41_header(self.root / file, meta["tensors_sha256"])
        return len(self.files)

    def close(self):
        pass

    def stats(self):
        return dict(wait_s=0)


class SimplePhases:
    def __init__(self):
        self.s = {}

    def __call__(self, _):
        return nullcontext()
