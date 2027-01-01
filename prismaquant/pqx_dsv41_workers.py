"""The GPU workers of the DeepSeek-V4.1 stages: URTQ1 encode, live parity and B2 scores.

``launch`` runs on the host, in the admitted Flux job. It starts one container and runs this file in it. ``main`` runs there.

**No numerical drift.** Three pinned sets of bytes from outside this checkout make most of the numbers:

* ``runtime.numerics``: ``dsv41_common.py``, ``dsv41_engram.py`` and ``dsv41_sweep.py``. Their digest is a part of the identity of the
  finished capture. They also hold their own thread pools, which PQ #1294 does not admit into this package.
* ``runtime.src``: the ``prismaquant`` package of the capture, with the encoder and the wire format (``harness.src_tree_sha256``).
* ``runtime.harness``: the sealed capture harness.

The encoder plan identifies the routed numerical recipe. The capture, dense and head prices and B2 sums retain the pinned sweep rules.

A job checks each digest before it computes. So the container imports ``prismaquant`` from ``runtime.src``, and only the modules in
``CHECKOUT_MODULES`` from this checkout. The sweep imports two modules by name, ``dsv41_gate`` and ``dsv41_b2``. ``_attach`` gives it
:class:`SweepGate`, and :class:`PoolDeltas` with :class:`RenderB2`.
"""
from contextlib import closing, contextmanager
import errno
import json
import math
import mmap
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import zipfile

CHECKOUT_MODULES = ("dag_graph", "dag_identity", "dag_protocol", "dag_telemetry", "dag_worker_telemetry", "io_engine", "pqx_dsv41_contract", "pqx_dsv41_dag", "pqx_dsv41_workers",
                    "pqx_dsv41_pool", "pqx_dsv41_probe", "pqx_dsv41_sparse", "pact_selective_manifest")
V11_B2_MODULES = ("pqx_rates", "pqx_spec", "urtq_names", "urtq_spec")
V11_CODEC_MODULES = (*V11_B2_MODULES, "urtq_encode_fast")


def _checkout_modules():
    extra = os.environ.get("PQ_DSV41_CHECKOUT_EXTRA", "")
    if not extra:
        return CHECKOUT_MODULES
    wanted = tuple(m for m in extra.split(",") if m)
    if wanted not in (V11_B2_MODULES, V11_CODEC_MODULES, ("mxl1", *V11_B2_MODULES), ("mxl1", *V11_CODEC_MODULES)):
        raise ValueError(f"unsupported PQ_DSV41_CHECKOUT_EXTRA: {extra!r}")
    return (*CHECKOUT_MODULES, *wanted)


class _Checkout:
    """Import ``CHECKOUT_MODULES`` (plus pinned v1.1 modules when requested) from the directory of this file, leaving every other module to the pinned package."""

    @staticmethod
    def find_spec(name, _path=None, _target=None):
        from importlib.util import spec_from_file_location
        package, _, module = name.rpartition(".")
        if package == "prismaquant" and module in _checkout_modules():
            return spec_from_file_location(name, Path(__file__).with_name(module + ".py"))


if __name__ == "__main__":  # In the container. The name of this module is then not in a package yet.
    sys.meta_path.insert(0, _Checkout)
    from prismaquant.pqx_dsv41_workers import main as _main
    sys.exit(_main(sys.argv[1:]))

from . import pqx_dsv41_dag as D  # noqa: E402
from .pqx_dsv41_contract import POOL_ROWS, PRICE_ROLES, ROUTED_ENCODER, SWIGLU_PRICE, factor_dsv41_gram  # noqa: E402
from .dag_protocol import HostYield  # noqa: E402
from .dag_worker_telemetry import WorkerTelemetry, cgroup_dir  # noqa: E402
from .digests import IncrementalSha256, bytes_sha256hex  # noqa: E402

need = D.need


# ---- the host side -------------------------------------------------------------------------------------------------------


def memory_sample(budget, rss, gpu, cgroup_root=None):
    """Read the job cgroup. Its peak already includes the file cache, even after the writer exits."""
    root = cgroup_dir() if cgroup_root is None else Path(cgroup_root)
    try:
        file, = [int(line.split()[1]) for line in (root / "memory.stat").read_text().splitlines() if line.startswith("file ")]
        peak = int((root / "memory.peak").read_text())
    except (OSError, ValueError, IndexError) as exc:
        raise ValueError(f"missing or invalid cgroup memory evidence at {root}") from exc
    return dict(cgroup_peak_bytes=peak, cgroup_file_bytes=file, rss_bytes=rss, gpu_envelope_bytes=gpu,
                combined_bytes=peak + (gpu if budget["unified"] else 0), booked_gib=budget["booked_gib"])


def gpu_memory(spec, common, reserved=0, sampled_rss=0):
    _, gpu, rss, hwm = common.C.live_memory()
    budget = spec["budget"]
    sample = memory_sample(budget, max(rss, hwm, sampled_rss), max(gpu, reserved))
    return dict(D.check_memory(sample, budget), budget=budget)


def process_guard(common, budget):
    """``check(label)`` keeps the process limits and returns the largest GPU reservation across CUDA peak resets. The final sample also checks the cgroup."""
    peak = 0

    def check(label):
        nonlocal peak
        _, reserved, _, rss = common.C.live_memory()
        peak = max(peak, reserved)
        need(rss <= budget["host_limit_bytes"] and peak <= budget["vram_limit_bytes"], f"memory budget exceeded ({label}): RSS {rss}, GPU {peak}")
        return peak
    return check


def execute_dsv41(spec, output, telemetry, run_stage=None):
    """Run a CPU stage here or start the admitted GPU container. ``run_stage`` is the campaign CLI, for the release solve."""
    if spec["op"] in D.CPU:
        output.mkdir(parents=True)
        with telemetry.span("compute"):
            D.CPU[spec["op"]](spec, output, *([run_stage] if spec["op"] == "probe_solve" else []))
        budget = spec["budget"]
        sample = memory_sample(budget, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 0)
        telemetry.event("hardware", **sample, peak_rss_bytes=sample["rss_bytes"])
        return D.check_memory(sample, budget)
    return launch_dsv41(spec, output, telemetry)


def lab_work(memory_gib, run=subprocess.run, meminfo=Path("/proc/meminfo")):
    """What outside the fleet holds this host, or ``None``: a GPU process, a container or too little free memory."""
    for what, command in (("a GPU process", ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]), ("a container", ["podman", "ps", "-q"])):
        found = run(command, capture_output=True, text=True, timeout=20)
        if found.returncode or found.stdout.strip():
            return f"{what}: {found.stdout.strip() or found.stderr.strip()}"
    free = next(int(line.split()[1]) for line in meminfo.read_text().splitlines() if line.startswith("MemAvailable"))
    if free < memory_gib << 20:
        return f"only {free >> 20} GiB of memory are available"


def _model(spec):
    """The model directory that the policy gives to this host. A job never takes the other one."""
    where = spec["host"]["model"]
    need(where in ("staged", "shared"), f"{spec['host']['name']} has no model source for this stage")
    return Path(spec["runtime"]["staged_model" if where == "staged" else "model"])


def _b2_mounts(spec):
    name, files = D.check_b2_inputs(spec)
    runtime = spec["runtime"]
    draw = Path(runtime["draws"]) / name
    need(not draw.is_symlink() and draw.is_file(), f"B2 draw {draw} must be a regular file")
    if "engram" in runtime and not files:
        prefix = Path(runtime["engram"])
        need(prefix.parent.is_dir() and not prefix.parent.is_symlink(), f"B2 Engram directory missing for {prefix}")
        names = {p.name: None for p in prefix.parent.iterdir()}
        need(names and not any("heldout" in n.lower() for n in names), f"B2 Engram needs pins for {prefix}")
        files = D.check_b2_engram(prefix, names)
    for path in files:
        need(not path.is_symlink() and path.is_file(), f"B2 Engram {path} must be a regular file")
    return {draw, *files}


def _container(spec, output, scratch, name, image, state):
    """The ``podman run`` command of a job. Every input is read-only, except the output, the scratch and the local NVMe directories."""
    fit_mounts = _b2_mounts(spec) if spec["op"] == "b2" else set()
    host, runtime = spec["host"], spec["runtime"]
    checkout, native, model = Path(__file__).resolve().parents[1], Path(os.environ["OUT"]), _model(spec)
    cpus = next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("Cpus_allowed_list"))
    gpu = dict(spark=["--device", "nvidia.com/gpu=all", "--userns=keep-id", "--user=1000:1000"], trixie=["--device", "nvidia.com/gpu=all"],
               celestia=["--device=/dev/kfd", "--device=/dev/dri", "--group-add=keep-groups", "--security-opt=seccomp=unconfined"])[host["kind"]]
    other_ro = {checkout, *(Path(runtime[k]) for k in D.RUNTIME_MOUNTS), model, Path(spec["capture"]["root"])}
    if spec["op"] == "encode" and "selective_manifest" in spec:
        other_ro.add(Path(spec["selective_manifest"]["path"]))
    if spec["op"] == "encode" and "plan_doc" not in spec and "plan" in spec:
        other_ro.add(Path(spec["plan"]["path"]))
    if spec["op"] == "parity":
        other_ro |= {Path(ref["path"]).parent for ref in spec["units"].values()}
    if spec["op"] == "b2":
        other_ro |= {Path(spec["pool"]["path"]).parent, *(Path(spec[k]["path"]) for k in ("plan", "decision", "expected", "evidence"))}
    writable = [(output, output), (native, native), (scratch, "/scratch")]
    if state is not None:
        writable.append((D.STATE, "/nvme"))
    if host["bank_cache"]:
        writable.append((D.STATE / "bank", "/bank"))
    if spec["op"] == "b2":
        need(all(":" not in str(p) for p in fit_mounts), "unsafe B2 fit mount")
        D.check_b2_mounts(runtime, [*other_ro, *(p for p, _ in writable)])
    read_only = fit_mounts | other_ro
    mounts = [f"{p}:{p}:ro" for p in sorted(read_only)] + [f"{p}:{dest}" for p, dest in writable]
    env = dict(HOME="/scratch/home", TMPDIR="/scratch/tmp", OUT="/scratch/out", PYTHONPATH=f"/scratch/site:{runtime['src']}:{runtime['numerics']}", PYTHONDONTWRITEBYTECODE=1, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
               OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, PYTORCH_ALLOC_CONF=f"expandable_segments:{host['kind'] != 'celestia'}", WSC_BASE=runtime["harness"], WSC_MODEL_DIR=model,
               WSC_KIND=host["kind"], WSC_HOST=host["name"], WSC_JOB=os.environ["FLUX_JOB_ID"], WSC_IMAGE_ID=image, WSC_WHEEL_SHA=D.file_sha(host["wheel"]), PQ_TELEMETRY_DIR=native)
    if D.spec_allows_v11(spec) or spec.get("mxl1"):
        modules = V11_B2_MODULES if spec["op"] == "b2" else V11_CODEC_MODULES
        env["PQ_DSV41_CHECKOUT_EXTRA"] = ",".join(("mxl1", *modules) if spec.get("mxl1") else modules)
    library = Path(runtime["io_rs_root"]) / runtime["io_rs"][host["kind"]]
    env |= dict(PQ_IO_RS=library, PQ_IO_RS_SHA256=D.file_sha(library))
    return ["podman", "run", "--rm", "--name", name, "--pull=never", "--network=none", "--cgroups=disabled", f"--cpuset-cpus={cpus}", *gpu, "--shm-size=2g", "--entrypoint=", "--workdir=/scratch",
            *(x for m in mounts for x in ("-v", m)), *(x for k, v in env.items() for x in ("-e", f"{k}={v}")), image, "python3", "-P", "-B", "-u", str(Path(__file__).resolve()), "/scratch/request.json", str(output)]


def _qm_container(spec, output, scratch, name):
    """Build one gpu-eval invocation inside the host and CPU set selected by Flux."""
    cfg, case = spec["qm"], spec["case"]
    runner = Path(cfg["runner_root"])
    need(D.tree_sha(runner, ("pq-flux-run", "lib/podman-nvidia.sh")) == cfg["runner_sha256"], "QM runner changed")
    mounts = {"/code": Path(__file__).resolve().parents[1], "/quantmark": cfg["quantmark"],
              "/pack/full_standard": cfg["pack"], "/pins.json": spec["pins_file"], spec["model"]: spec["model"],
              "/ref": Path(cfg["deps"]) / "ref", "/pq_io_rs.so": cfg["io_rs"]}
    env = dict(HOME="/scratch", TMPDIR="/scratch", XDG_CACHE_HOME="/scratch/cache", HF_HOME="/scratch/hf",
               TRITON_CACHE_DIR="/scratch/triton", PYTHONPATH="/code:/quantmark:/ref:/live", HF_HUB_OFFLINE=1,
               PYTHONDONTWRITEBYTECODE=1, TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1)
    args = ["--scope", cfg["scope"], "--model", spec["model"], "--prismaquant-commit", spec["commit"],
            "--image-digest", cfg["image_digest"], "--out", "/results/measurement.json"]
    arm = case["arm"]
    if arm == "ablation":
        module = "prismaquant.dsv41_route_ablation"
        pool, _ = D.load_dsv41_json(cfg["pool_input"], D.QM_POOL)
        plan, root = pool["plan"]["path"], str(Path(pool["pool"]["path"]).parent)
        mounts.update({"/pool.json": cfg["pool_input"], plan: plan, root: root})
        args.extend(["--layer", str(case["layer"]), "--rate", str(case["rate"])])
    else:
        module = "prismaquant.dsv41_qm_suite"
        args.extend(["--arm", arm])
        if arm == "A":
            args.extend(["--product-precision", case["product_precision"], "--kv", case["kv"]])
        else:
            mounts["/export"] = cfg["export"]
            args.extend(["--export-sha", cfg["export_sha"], "--repo", cfg["repo"], "--revision", cfg["revision"]])
            if arm == "B":
                args.extend(["--kv", case["kv"]])
            else:
                mounts.update({"/live": Path(cfg["deps"]) / "live", "/pqx_ext.whl": cfg["wheel"]})
                env["VLLM_PLUGINS"] = "pqx"
                args.extend(["--max-rank-bytes", str(spec["budget"]["vram_limit_bytes"])])
        for i, ref in enumerate(spec["against"]):
            path = f"/arm-{i}.json"
            need(D.file_sha(ref["path"]) == ref["sha256"], "changed QM parent")
            mounts[path] = ref["path"]
            args.extend(["--against", path])
    return [str(runner / "pq-flux-run"), "--profile", "gpu-eval", "--name", name, "--image", cfg["image"],
            "--digest", cfg["image_digest"], "--entrypoint", "", "--workdir", "/scratch",
            *(arg for dst, src in mounts.items() for arg in ("--ro-mount", f"{src}:{dst}")),
            "--rw-mount", f"{scratch / 'tmp'}:/scratch", "--rw-mount", f"{output}:/results",
            *(arg for k, v in env.items() for arg in ("--env", f"{k}={v}")),
            "--", "python3", "-B", "-u", "-m", module, *args]


def launch_dsv41(spec, output, telemetry, run=subprocess.run, start=subprocess.Popen):
    """Run one GPU job in its pinned container. Work of the lab on the host gives :class:`HostYield`: nothing failed, so no retry is used."""
    if spec["op"] == "b2":
        D.check_b2_inputs(spec)
    host, scratch = spec["host"], Path(os.environ["TMPDIR"])
    if spec["op"] in ("encode", "probe"):
        D.admits(spec["policy"], host["name"], "encode", spec["unit"]["kind"], D.admission_span(spec["unit"]))
    if host.get("lab") and (why := lab_work(spec["budget"]["booked_gib"], run)):
        raise HostYield(f"{host['name']} has other work: {why}")
    qm = spec["op"] == D.QM
    timeout = spec["qm"]["walltime_s"] - 45 if qm else D.SOFT_S
    if qm:
        image = spec["qm"]["image_digest"]  # pq-flux-run verifies the cached image before launch.
    else:
        need(D.file_sha(host["wheel"]) == host["pins"]["wheel_sha256"], f"{host['wheel']}: not the pinned wheel")
        image = run(["podman", "image", "inspect", "--format", "{{.Id}}", host["image"]], capture_output=True, text=True, check=True).stdout.strip()
        need(image == host["pins"]["image_id"], f"{host['image']} is {image}, not the pinned image")
    for d in (("tmp",) if qm else ("site", "home", "tmp", "out/results")):
        (scratch / d).mkdir(parents=True)
    if not qm:
        with zipfile.ZipFile(host["wheel"]) as wheel:
            wheel.extractall(scratch / "site")
    output.mkdir(parents=True)
    forward = spec["op"] == "b2" and spec["part"]["layers"] is None
    state = None
    if spec["op"] == "b2":
        state = D.state_dir(output if forward else Path(spec["forward"]))
        need(forward or state == spec["state"]["dir"], "foreign B2 input state")
    if forward:  # An earlier attempt that died without its cleanup left up to 87 GB here.
        D.drop_attempts(output)
        (D.STATE / Path(state).name).mkdir(parents=True)
    if host["bank_cache"]:
        (D.STATE / "bank").mkdir(parents=True, exist_ok=True)
    (scratch / "request.json").write_bytes(D.encode_dsv41_json(spec | dict(state_dir=state)))
    name, record = f"pq-{os.environ['FLUX_JOB_ID']}", Path(os.environ["OUT"], "container.json")
    held = dict(schema="prismaquant.dsv41_container.v1", job_id=os.environ["FLUX_JOB_ID"], name=name, image=image)
    D.write_dsv41_json(record, held | dict(removed=False))  # The Flux wrapper keeps the scratch until this says True.
    handlers = {s: signal.signal(s, lambda number, _frame: sys.exit(128 + number)) for s in (signal.SIGTERM, signal.SIGINT)}
    code = None
    try:
        if qm:
            with telemetry.span("compute"):
                code = start(_qm_container(spec, output, scratch, name)).wait(timeout=timeout)
        else:
            code = start(_container(spec, output, scratch, name, image, state)).wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{name} ran longer than {timeout} s") from None
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
        if code is None:
            run(["podman", "kill", "-s", "KILL", name], capture_output=True, timeout=5)  # "rm" alone waits 10 s for TERM.
        gone = run(["podman", "rm", "-f", "--ignore", name], capture_output=True, timeout=20).returncode == 0
        D.write_dsv41_json(record, held | dict(removed=gone, exit=code))
        if forward and code != 0:
            D.drop_attempts(output)
    if code and host.get("lab") and (why := lab_work(spec["budget"]["booked_gib"], run)):
        raise HostYield(f"{host['name']}: the container ended with {code} beside other work: {why}")
    if code:
        raise subprocess.CalledProcessError(code, name)
    if qm:
        need(gone, "QM container still present")
        memory = D.read(output / "measurement.memory.json")
        sample = memory_sample(spec["budget"], memory["rss_bytes"], memory["gpu_envelope_bytes"])
        telemetry.work(**sample, tokens=71874 if spec["qm"]["scope"] == "fc70" else 208815)
        return D.check_memory(sample, spec["budget"])
    path = output / dict(probe="probe.json", encode="unit.json", parity="parity.json", b2="part.json")[spec["op"]]
    doc, budget = D.read(path), spec["budget"]
    D.check_memory(doc, budget)
    sample = memory_sample(budget, doc["rss_bytes"], doc["gpu_envelope_bytes"])
    telemetry.work(**doc["timings"], **sample, host_budget_bytes=budget["host_limit_bytes"], vram_budget_bytes=budget["vram_limit_bytes"])
    D.check_memory(sample, budget)
    need(sample["cgroup_peak_bytes"] >= doc["cgroup_peak_bytes"], "cgroup peak decreased after the container")
    D.write_dsv41_json(path, doc | sample)
    return sample


# ---- the container side: what the pinned sweep imports -------------------------------------------------------------------


class SweepGate:
    """The part of ``dsv41_gate`` that the pinned numerics call, on the pins of this request and not on a file beside the code."""

    BUDGET, write_json, read, digest, file_sha, parts = D.BUDGET, staticmethod(D.write_dsv41_json), staticmethod(D.read), staticmethod(D.digest), staticmethod(D.file_sha), staticmethod(D.parts)

    def __init__(self, spec):
        self.spec, self.pins = spec, spec.get("pins")

    def generation(self, path, production=False, sha256=None):
        return D.generation(path, self.pins if production else None, sha256)

    @staticmethod
    def verify_libraries(pinned, host, package, harness, sizing, env=os.environ):
        """The mounted trees, the image and the wheels of this job against the pins."""
        need(D.tree_sha(package) == pinned["src_tree_sha256"], "the prismaquant tree of the capture changed")
        need(D.file_sha(harness) == pinned["capture_harness_sha256"] and D.file_sha(sizing) == pinned["sizing_sha256"], "the sealed harness changed")
        for k, v in dict(WSC_IMAGE_ID="image_id", WSC_WHEEL_SHA="wheel_sha256", PQ_IO_RS_SHA256="pq_io_rs_sha256").items():
            need(env.get(k) == host[v], f"{k} is {env.get(k)}, not {host[v]}")

    def verify_staged(self, identity, model, draws):
        """Check the sweep code, source and active fit draw against the generation."""
        D.check_b2_inputs(self.spec)
        active = D.check_b2_draw(self.spec["b2"], identity["draws"])
        _verify_draw(Path(draws) / active, identity["draws"][active])
        src, model, where = identity["source"], Path(model), self.spec["host"]["model"]
        need(D.tree_sha(self.spec["runtime"]["numerics"], D.NUMERICS) == identity["numerics_sha256"], "the sweep code is not that of the generation")
        for name, want in ((("staged.json", "staged_manifest_sha256"),) if where == "staged" else ()) + (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256"), ("tokenizer.json", "tokenizer_sha256")):
            need((model / name).exists() and D.file_sha(model / name) == src[want], f"{where} {name} changed")
        if where == "staged":
            staged = D.read(model / "staged.json")
            need(sorted(h for v in staged.values() for h in v["holes"]) == src["holes"] and all((model / n).stat().st_size == v["bytes"] and not (model / n).stat().st_mode & 0o222 for n, v in staged.items()), "a staged shard has another size or is not read-only")
        else:
            D.check_shared(self.pins["shared_source"], model)
        for name, want in src["retained_spans"].items():
            with open(model / name, "rb") as f:
                f.seek(want["offset"])
                need(bytes_sha256hex(f.read(want["bytes"])) == want["sha256"], f"{name}: the retained projections changed")


def _verify_draw(path, pin):
    need(not path.is_symlink(), f"B2 draw {path} is a symlink")
    sha = D.file_sha(path)
    need(sha == pin["sha256"], f"draw {path.name} changed")
    return sha


def _b2_draw_identity(spec):
    """The pinned helper scans sibling draws. B2 can identify only its mounted file."""
    name, _ = D.check_b2_inputs(spec)
    target = Path(spec["runtime"]["draws"]) / name
    expected = target.parent.resolve() / name

    def identity(path, rows):
        path = Path(path)
        need(path == target and not path.is_symlink() and path.resolve() == expected, f"unexpected B2 draw {path}")
        sha = _verify_draw(target, spec["pins"]["draws"][name])
        return dict(role=spec["b2"]["draw_role"], sha256=sha, rows=list(rows), disjoint=None,
                    disjoint_provenance=D.b2_draw_disjoint_provenance(spec["capture"]["sha256"], spec["generation_id"]))

    return identity


def _attach(spec):
    """Load the pinned numerics: ``(dsv41_common, dsv41_sweep)``. They must be the exact bytes of the capture."""
    root = Path(spec["runtime"]["numerics"])
    want = spec["pins"]["numerics_sha256"] if "pins" in spec else spec["numerics_sha256"]
    need(D.tree_sha(root, D.NUMERICS) == want, f"{root}: not the pinned sweep numerics")
    sys.modules["dsv41_gate"], sys.modules["dsv41_b2"] = SweepGate(spec), SimpleNamespace(PoolDeltas=PoolDeltas, RenderB2=RenderB2)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import dsv41_common
    import dsv41_sweep
    return dsv41_common, dsv41_sweep


def _dsv41_environment():
    return {k: os.environ.get(k) for k in ("WSC_HOST", "WSC_JOB", "WSC_IMAGE_ID", "WSC_WHEEL_SHA")}


def _source_reader(common, model, rows, spec):
    """The pinned ``Reader`` with the bytes of each source tensor compared in memory with the digest list of the authenticated shards.
    Only a synthetic checkpoint works without that list."""
    want = spec["pins"]["source_tensors_sha256"] if "pins" in spec else spec["source_tensors_sha256"]
    digests = D.load_dsv41_json(spec["runtime"]["source_tensors"], want)[0]["tensors"] if model == common.MODEL else None

    class SourceReader(common.Reader):
        listed = frozenset(digests or ())

        def check(self, key, buf):
            need(digests is None or bytes_sha256hex(memoryview(buf.numpy())) == digests.get(key), f"{key}: not the bytes of the pinned source")
            return super().check(key, buf)
    return SourceReader(model, rows)


def _open_source(spec, common, layer):
    """``(text config, checked reader, checkpoint digests, production)`` after the runtime of this job agrees with its pins. ``launch`` always
    makes the pinned model the campaign model, so only a test can open another one."""
    model = _model(spec)
    production = model == common.MODEL
    cfg, rows, digests = common.open_checkpoint(model, lambda t: [max(layer, 0)])
    need(digests == spec["digests"], "another checkpoint")
    if production:
        SweepGate.verify_libraries(spec["harness"], spec["host"]["pins"], Path(spec["runtime"]["src"]) / "prismaquant", common.C.__file__, common.C.SIZING_PIN)
        if spec["host"]["model"] == "shared":
            D.check_shared(spec["shared_source"], model)
    return cfg["text_config"], _source_reader(common, model, rows, spec), digests, production


# ---- encode --------------------------------------------------------------------------------------------------------------


def pooled_rows(total):
    """Take the midpoint of each equal interval of the layer bank in capture order."""
    import torch
    need(total > 0, "empty layer bank")
    count = min(total, POOL_ROWS)
    return (2 * torch.arange(count) + 1) * total // (2 * count)


class ExpertBank:
    """The FFN rows of one layer. Keep the rows on the device with unified memory and on the host otherwise."""

    def __init__(self, common, sweep, banks, limit, experts, device, on_device=True, *, contract=None):
        import torch
        self.common, self.sweep, self.dev, self.limit, place = common, sweep, device, limit, device if on_device else "cpu"
        starts = [0, *torch.tensor([len(b["x"]) for b in banks]).cumsum(0).tolist()]
        self.x = torch.empty((starts[-1], banks[0]["x"].shape[1]), dtype=banks[0]["x"].dtype, device=place)
        for lo, b in zip(starts, banks):
            x = b.pop("x")  # Free each block after its copy.
            self.x[lo:lo + len(x)] = x
        self._index(torch, banks, starts, experts, contract)

    def _index(self, torch, banks, starts, experts, contract):
        self.pool_rows = pooled_rows(starts[-1]) if contract == ROUTED_ENCODER else None
        self.pool = None
        self.w = torch.cat([b["w"].to(self.dev) for b in banks])
        self.token, self.slot, self.off = self.sweep.route_index(torch.cat([b["ids"].to(self.dev) for b in banks]), experts)
        self.near = [(lo, b["prior_off"].tolist(), *(b[k].to(self.dev) for k in ("prior_rows", "prior_w", "prior_rank"))) for lo, b in zip(starts, banks)]

    def near_miss(self, e):
        """Rows and weights of the best near-miss tokens over all blocks, in stable rank order."""
        import torch
        parts = [(rows[off[e]:off[e + 1]].long() + lo, w[off[e]:off[e + 1]], rank[off[e]:off[e + 1]]) for lo, off, rows, w, rank in self.near]
        rows, w, rank = (torch.cat(v) for v in zip(*parts))
        best = torch.argsort(-rank, stable=True)[:self.common.Q.NEARMISS_TOP_M]
        return rows[best], w[best]

    def stats(self, e, w1, w3, w2):
        """Accumulate the two input Grams and both output prices in one pass over the routed rows."""
        import torch
        from torch.nn import functional as F
        H, I, gu, tile = w1.shape[1], w1.shape[0], torch.cat((w1, w3)).bfloat16(), self.sweep.TILE

        def grams(tok, w, want, prices=None):
            h13, h2 = (torch.zeros((k, k), dtype=torch.float64, device=self.dev) if k else None for k in want)
            for lo in range(0, len(tok), tile):
                x = self.x[tok[lo:lo + tile].to(self.x.device)].to(self.dev)
                a = w[lo:lo + tile, None] if w is not None else None
                if h13 is not None:
                    self.sweep.gram64(h13, x.double() if a is None else a.double() * x.double())
                if h2 is not None:
                    g, u = F.linear(x, gu.to(x.dtype)).chunk(2, -1)
                    c, d, hidden = self.sweep.swiglu(g, u, self.limit)
                    self.sweep.gram64(h2, (a * hidden).to(x.dtype).double())
                    if prices is not None:
                        for total, grad in zip(prices.values(), self.sweep.swiglu_vjp(g, u, c, d, a, self.limit), strict=True):
                            total.add_(grad.double().square().sum(0))
            return [None if h is None else self.common.mirror(h.float()) for h in (h13, h2)]

        at = slice(self.off[e], self.off[e + 1])
        tok, w = self.token[at], self.w[self.token[at], self.slot[at]]
        n, prices = len(tok), {}
        if self.pool_rows is not None:
            if self.pool is None:
                self.pool = grams(self.pool_rows, None, (H, 0))[0]
            if n:
                prices = {k: torch.zeros(I, dtype=torch.float64, device=self.dev) for k in PRICE_ROLES}
        h13, h2 = grams(tok, w, (H, I), prices or None)
        if prices:
            norm2 = w2.double().square().sum(0)
            prices = {k: (v / n * norm2).float() for k, v in prices.items()}
        p13, p2 = self.pool, None
        if n == 0 or (self.pool is None and n < H):
            rows, near_w = self.near_miss(e)
            near13, p2 = grams(rows, near_w, (H if self.pool is None else 0, I if n < I else 0))
            if self.pool is None:
                p13 = near13
        return {"w1": (h13, n, p13), "w2": (h2, n, p2)}, prices


PAGE, STEP = 4096, 64 << 20


def direct(path, spans):
    """Yield ``(buffer, skip, bytes)`` for each ``(lo, hi)`` of ``spans`` through O_DIRECT, read ahead by one. A buffer is valid until the next step."""
    from .io_engine import ordered_thread_map

    fd, bufs = os.open(path, os.O_RDONLY | os.O_DIRECT), [mmap.mmap(-1, STEP + 4 * PAGE) for _ in range(3)]

    def read(i):
        lo, hi = spans[i]
        at, got, buf = lo // PAGE * PAGE, 0, bufs[i % 3]
        while at + got < hi:
            n = os.preadv(fd, [memoryview(buf)[got:-(-(hi - at) // PAGE) * PAGE]], at + got)
            need(n > 0 and (n % PAGE == 0 or at + got + n >= hi), f"short direct read {path}")
            got += n
        return buf, lo - at, hi - lo
    try:
        with closing(ordered_thread_map(read, range(len(spans)), max_workers=2, max_in_flight=2)) as reads:
            yield from reads
    finally:
        os.close(fd)


def stage(src, cache, sha):
    """The local copy of ``src``, named by its tensor digest. ``(path, bytes)``; 0 bytes if it was there."""
    dst, size = Path(cache) / f"{sha}.safetensors", os.path.getsize(src)
    if dst.exists() and dst.stat().st_size == size:
        return dst, 0
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
    try:
        for buf, _, n in direct(src, [(a, min(size, a + STEP)) for a in range(0, size, STEP)]):
            view, done, full = memoryview(buf), 0, -(-n // PAGE) * PAGE
            while done < full:
                done += os.write(fd, view[done:full])
        os.ftruncate(fd, size), os.replace(tmp, dst)
    finally:
        os.close(fd), tmp.unlink(missing_ok=True)
    return dst, size


class _Rows:
    """``x[rows]`` with row numbers of the whole bank, from the kept rows on the host."""

    def __init__(self, kept, where):
        self.kept, self.where, self.device, self.dtype = kept, where, kept.device, kept.dtype

    def __getitem__(self, rows):
        at = self.where[rows]
        need(bool((at >= 0).all()), "a row that this job did not keep")
        return self.kept[at]


class StreamBank(ExpertBank):
    """The bank of a host with little memory. One pass hashes every byte and keeps only the rows of this job."""

    def __init__(self, common, sweep, files, limit, total, device, experts, *, contract=None):
        """``files`` = ``[(path, tensor digest)]`` in row order; ``experts`` are those of this job, ``total`` those of the layer."""
        import torch
        kinds = {v: k for k, v in common._NAMES.items()}
        self.common, self.sweep, self.dev, self.limit, heads = common, sweep, device, limit, []
        for path, _ in files:
            with open(path, "rb", buffering=0) as f:
                n = int.from_bytes(f.read(8), "little")
                spec = {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}
                raw, got = bytearray(spec["x"]["data_offsets"][0]), 0
                while got < len(raw):
                    step = f.readinto(memoryview(raw)[got:])
                    need(step, f"short read {path}")
                    got += step
            need(max(spec) == "x", "x is not the last tensor of the bank")
            small = {k: torch.frombuffer(raw, dtype=torch.uint8, count=v["data_offsets"][1] - v["data_offsets"][0], offset=v["data_offsets"][0]).clone().view(kinds[v["dtype"]]).reshape(v["shape"]) for k, v in spec.items() if k != "x"}
            heads.append((small, spec["x"], 8 + n))
        starts = [0, *torch.tensor([h[1]["shape"][0] for h in heads]).cumsum(0).tolist()]
        self._index(torch, [s for s, *_ in heads], starts, total, contract)
        width, kind, keep = heads[0][1]["shape"][1], kinds[heads[0][1]["dtype"]], torch.zeros(starts[-1], dtype=torch.bool)
        if self.pool_rows is not None:
            keep[self.pool_rows] = True
        for e in experts:
            keep[self.token[self.off[e]:self.off[e + 1]].cpu()] = True
            if self.off[e + 1] - self.off[e] < (width if self.pool_rows is None else 1):
                keep[self.near_miss(e)[0].cpu()] = True
        where = torch.where(keep, keep.cumsum(0) - 1, -1)
        kept = torch.empty((int(keep.sum()), width), dtype=kind)
        for (path, sha), (small, x, base), lo in zip(files, heads, starts):
            h, rows, row = IncrementalSha256(), x["shape"][0], kept.element_size() * width
            for k in sorted(small):
                h.update(f"{k}|{small[k].dtype}|{tuple(small[k].shape)}|".encode()), h.update(small[k].contiguous().reshape(-1).view(torch.uint8).numpy())
            h.update(f"x|{kind}|{tuple(x['shape'])}|".encode())
            at, step = base + x["data_offsets"][0], STEP // row
            spans = [(at + a * row, at + min(rows, a + step) * row) for a in range(0, rows, step)]
            for i, (buf, skip, n) in enumerate(direct(path, spans)):
                h.update(memoryview(buf)[skip:skip + n])
                a = lo + i * step
                pick = keep[a:a + n // row].nonzero().flatten()
                if len(pick):
                    part = torch.frombuffer(buf, dtype=torch.uint8, count=n, offset=skip).view(-1, row)
                    to = where[a + pick]
                    kept.view(torch.uint8)[int(to[0]):int(to[-1]) + 1] = part[pick]
            need(h.hexdigest() == sha, f"{path}: the bytes differ from their recorded digest")
        self.x = _Rows(kept, where)


class Inputs:
    """Weights, Grams, sample counts and output Fishers of one layer, from the approved capture only."""
    #: Release the pages of each file after its read. An encode host reads the same layer again in its next job, and a probe host does not.
    read_once = False

    def __init__(self, spec, plan, common, sweep, t, reader, digests, production, device, telemetry):
        self.spec, self.common, self.sweep, self.t, self.reader, self.dev, self.telemetry, self.checked = spec, common, sweep, t, reader, device, telemetry, []
        unit = spec["unit"]
        self.lattice = D.uses_mxl1(plan, unit)
        self.contract = plan.get("numeric_contract") if unit["kind"] == "experts" else None
        if unit["kind"] == "experts":
            expected = ROUTED_ENCODER if (spec.get("allow_v11") or D.plan_allows_v11(plan)) and not unit.get("delta") else None
            need(self.contract == expected, "wrong routed encoder contract")
        self.unit, self.layer, self.digests, self.production = unit, unit["layer"], digests, production
        stem, self.kind = ("head", "head") if unit["kind"] == "head" else (f"layer_{self.layer:02d}", "bank" if unit["kind"] == "experts" else "dense")
        root = Path(spec["capture"]["root"])
        self.gen, done = D.open_capture(root, spec["capture"]["sha256"], kept=spec["capture"]["kept"])
        need(self.gen["generation_id"] == spec["generation_id"], "a capture of another generation")
        self.name = "head.safetensors" if self.kind == "head" else common.tagged(self.layer, self.kind)
        part, at = D.parts(self.gen["plan"]), self.layer if self.layer >= 0 else self.gen["plan"]["layers"] - 1
        pick = lambda kind: sorted((n for n, p in part.items() if p["kind"] == kind and p["layers"][0] <= at < p["layers"][1]), key=lambda n: part[n]["rows"])
        self.blocks = [(root / n, done[n]) for n in pick("block")]
        self.meta = [self.marker(p, f"{stem}.meta.json", d) for p, d in self.blocks]
        if self.kind != "bank":
            self.tensors = [self.verified(p, self.name, m, d) for (p, d), m in zip(self.blocks, self.meta)]
        self.fishers, name, method = [], "fisher_head" if self.kind == "head" else f"fisher_{self.layer:02d}", self.gen["identity"]["method"]
        for n in pick("fisher"):
            m = self.marker(root / n, f"{name}.json", done[n])
            need((m["probes"], m["seed"]) == (method["probes"], method["seed"]) if "probes" in m else self.kind == "head", f"{name}: another probe")
            self.fishers.append((self.verified(root / n, f"{name}.safetensors", m, done[n]), m["leaves"], m["active_targets"]))
        self.check_fishers()

    def marker(self, root, name, done):
        """One capture marker. Its bytes are those of the committed part, and it names this checkpoint, generation, layer and draw."""
        m, _ = D.load_dsv41_json(root / name, done["markers"][name])
        g, d = self.gen, m["draw"]
        need(m["digests"] == self.digests and m["layer"] == self.layer, f"{name}: another checkpoint or layer")
        need(m["generation_id"] == g["generation_id"] and m["identity_sha256"] == g["identity_sha256"] and m["part"] == root.name and d["rows"] == done["rows"], f"{name}: another generation")
        if done["kind"] == "fisher":
            need(type(m.get("active_targets")) is int and m["active_targets"] == done["active_targets"],
                 f"{name}: Fisher population differs from the committed part")
        need(not self.production or (d["role"] == "encode" and d["disjoint"] and len(set(d["disjoint"].values())) == 3), f"{name}: the draw is not a disjoint encode draw")
        return m

    def verified(self, root, name, marker, done):
        """The tensors of one capture file. The bytes in memory have the digest of the marker and of the committed part."""
        want = self.committed(root, name, marker, done)
        with self.telemetry.span("io_read", tier="shared_fs", bytes=done["files"][name]["bytes"], file=f"{root.name}/{name}"):
            tensors = self.common.read_tensors(root / name, want)
        if self.read_once:
            _drop_page_cache(root / name)
        return tensors

    def committed(self, root, name, marker, done):
        want = done["files"][name]["tensors_sha256"]
        need(marker["files"][name]["tensors_sha256"] == want, f"{name}: the marker and the committed part differ")
        self.checked.append(dict(part=root.name, file=name, tensors_sha256=want, rows=done["rows"]))
        return want

    def check_fishers(self):
        """Each leaf has counts. A visited leaf has a finite, nonnegative vector of its shape. An unvisited leaf has none."""
        t = self.t
        spec = {"head": ("head", 0, (t["vocab_size"], t["hidden_size"]), "head")} if self.kind == "head" else self.common.leaves(t, self.layer)
        need(self.fishers, "no Fisher population")
        spans = sorted(f["rows"] for f in self.gen["plan"]["fishers"])
        for (tensors, facts, active), (lo, hi) in zip(self.fishers, spans, strict=True):
            need(type(active) is int and active > 0, "invalid Fisher population")
            need(set(facts) == set(spec), f"the Fisher counts do not cover the leaves: {sorted(set(facts) ^ set(spec))[:4]}")
            for k, f in facts.items():
                need(all(type(f.get(field)) is int and f[field] >= 0 for field in ("visits", "positive", "contributing"))
                     and f["contributing"] <= f["visits"] * self.gen["identity"]["method"]["probes"], f"{k}: invalid Fisher counts {f}")
            need(set(tensors) == {f"{k}.p_out" for k, f in facts.items() if f["visits"]}, "a Fisher vector is missing, or a leaf without a visit has one")
            for k, f in facts.items():
                v = tensors.get(f"{k}.p_out")
                need(f["contributing"] == f["positive"] == 0 if v is None else list(v.shape) == [spec[k][2][0]] and bool((v.isfinite() & (v >= 0)).all()) and int((v > 0).sum()) == f["positive"]
                     and (f["positive"] > 0) == (f["contributing"] > 0), f"{k}: the Fisher vector does not agree with its counts {f}")
                need(".ffn.experts." in k or f["positive"] > 0, f"{k}: a dense leaf or the head without a price")
                if k == "head":
                    need(f["visits"] == f["contributing"] == active, "head Fisher counts differ from active targets")
                elif ".ffn.experts." not in k:
                    need(f["visits"] == (hi - lo) * self.gen["identity"]["method"]["seq_len"], f"{k}: invalid dense visits")
        if self.kind == "bank":  # The reverse sweep must see the routes that the forward sweep stored for the same rows.
            hits = [0] * t["n_routed_experts"]
            for m in self.meta:
                if any(a <= m["draw"]["rows"][0] < b for a, b in spans):
                    hits = [x + y for x, y in zip(hits, m["hits"])]
            for k in spec:
                if ".experts." in k:
                    n = sum(f[k]["visits"] for _, f, _ in self.fishers)
                    need(n == hits[int(k.split(".")[4])], f"{k}: {n} Fisher visits, but the forward sweep routed {hits[int(k.split('.')[4])]} tokens")

    def gram(self, owner):
        """``(H, samples)`` of one dense owner: the sum of its blocks."""
        h = sum(t[owner + ".H"].to(self.dev).double() for t in self.tensors)
        return self.common.unpack_gram(h.float()), sum(m["samples"] if self.kind == "head" else m["dense"][owner] for m in self.meta)

    def price(self, leaf):
        """Use the committed Fisher for dense leaves and the head. Record why a routed leaf has a unit price."""
        facts = [f[leaf] for _, f, _ in self.fishers]
        if not any(f["contributing"] for f in facts):
            return None, f"unit (verified: {sum(f['visits'] for f in facts)} visits, 0 completion cotangents)"
        if ".ffn.experts." in leaf:
            return None, "unit (routed policy)"
        # A population is a mean over its own active targets. A leaf that a population did not visit has a verified zero there.
        total = sum(n for *_, n in self.fishers)
        p = sum(t[f"{leaf}.p_out"].to(self.dev).double() * n for t, _, n in self.fishers if f"{leaf}.p_out" in t) / total
        return p.float(), D.fisher_label(leaf)

    def bank(self, host):
        """The bank in memory, or from the local NVMe copy with every byte hashed in this job."""
        for (p, _), m in zip(self.blocks, self.meta):
            need(m["nearmiss_rule"] == self.sweep.NEARMISS_RULE, f"{p.name}: another near-miss rule")
        limit, total = self.t["swiglu_limit"], self.t["n_routed_experts"]
        if not host["bank_cache"]:
            banks = [self.verified(p, self.name, m, d) for (p, d), m in zip(self.blocks, self.meta)]
            return ExpertBank(self.common, self.sweep, banks, limit, total, self.dev, host["unified"], contract=self.contract)
        cache = Path(os.environ.get("PQ_BANK_CACHE", "/bank"))
        want = {self.committed(p, self.name, m, d): p / self.name for (p, d), m in zip(self.blocks, self.meta)}
        # This job has the whole GPU, so no other job writes here. Files of other layers and the rest of a killed copy leave first.
        [f.unlink() for f in cache.iterdir() if f.name not in {f"{sha}.safetensors" for sha in want}]
        with self.telemetry.span("io_read", tier="shared_fs", file=self.name) as facts:
            files = [(*stage(p, cache, sha), sha) for sha, p in want.items()]
            facts["bytes"] = sum(n for _, n, _ in files)
        try:
            with self.telemetry.span("io_read", tier="nvme", file=self.name, bytes=sum(f.stat().st_size for f, *_ in files)):
                return StreamBank(self.common, self.sweep, [(f, sha) for f, _, sha in files], limit, total, self.dev,
                                  D.expert_ids(self.unit), contract=self.contract)
        except ValueError:  # A bad copy must leave too, or the next attempt would find it.
            [f.unlink() for f, *_ in files]
            raise

    def batch(self, group):
        """``group`` = ``{leaf: spec}``. Returns the FP32 weights, the output prices and ``{owner: (H, samples, prior)}``."""
        import torch
        out = dict(w={}, price={}, gram={}, provenance={}, mxl1={})
        for leaf, spec in group.items():
            if self.lattice:
                stem, first, (n, k), _ = spec
                w, s = (self.reader.raw(stem + suffix)[first:first+n] for suffix in (".weight", ".scale"))
                need(w.shape == (n, k // 2), f"{leaf}: MXL1 source shape")
                out["mxl1"][leaf] = self.common.Q.prepare_mxl1(s, w, self.dev)
                out["w"][leaf] = self.common.fp32_weight(w.to(self.dev), s.to(self.dev), stem)
            else:
                out["w"][leaf] = self.reader.fp32(spec, self.dev)
        for leaf, (_, _, _, owner) in group.items():
            if owner in out["gram"]:
                continue
            if ".experts." in leaf:
                stem, e = leaf.rsplit(".", 1)[0], int(leaf.split(".")[4])
                grams, prices = self.experts.stats(e, *(out["w"][f"{stem}.{k}"] for k in ("w1", "w3", "w2")))
                out["gram"].update({f"{stem}.{k}": v for k, v in grams.items()})
                if self.contract:
                    for role in ("w1", "w3", "w2"):
                        name, p = f"{stem}.{role}", prices.get(role)
                        out["price"][name] = (None, "unit (routed policy)")
                        out["provenance"][name] = dict(numeric_contract=self.contract)
                        if p is not None:
                            out["price"][name] = self.common.Q.shrink_routed_price(p, grams["w1"][1]), SWIGLU_PRICE
                            out["provenance"][name]["price_sha256"] = bytes_sha256hex(p.cpu().numpy().astype("<f4", copy=False).tobytes())
            else:
                out["gram"][owner] = *self.gram(owner), None
        out["price"].update({k: self.price(k) for k in group if k not in out["price"]})
        for owner, (h, n, prior) in out["gram"].items():
            energy = [float(x.diagonal().sum(dtype=torch.float64)) for x in (h, prior) if x is not None]
            need(all(math.isfinite(x) and x >= 0 for x in energy) and energy[-1] > 0 and (n > 0 or prior is not None), f"{owner}: no Gram signal, {n} rows, energy {energy}")
        return out

    def factor(self, owner, gram):
        Q = self.common.Q
        if self.contract == ROUTED_ENCODER:
            return factor_dsv41_gram(Q, *gram, owner.rsplit(".", 1)[1])
        h, n, prior = gram
        return Q.factor_gram(h, n, is_moe_expert=self.kind == "bank", prior=prior, max_beta=Q.HEAD_MAX_BETA if self.kind == "head" else 1.0)


def shapes(group):
    """Split the leaves of one step into lockstep batches of one shape."""
    out = {}
    for leaf, spec in group.items():
        out.setdefault((".shared_experts." in leaf, spec[2]), {})[leaf] = spec
    return list(out.values())


def _steps(common, unit, t, batch):
    """``[{leaf: spec}]``: the leaves that one read-ahead step loads."""
    if unit["kind"] == "head":
        return [{"head": ("head", 0, (t["vocab_size"], t["hidden_size"]), "head")}]
    if unit["kind"] == "dense":
        return shapes(common.leaves(t, unit["layer"], []))
    ids = D.expert_ids(unit)
    return [{k: v for k, v in common.leaves(t, unit["layer"], ids[i:i + batch]).items() if ".experts." in k}
            for i in range(0, len(ids), batch)]


def probe(spec, output, telemetry, device="cuda:0"):
    """Price each rate of one codec on a few blocks of each projection of one layer (#6661). ``probe.json`` is the only output."""
    from itertools import groupby
    import torch
    from . import pqx_dsv41_probe as P

    start, plan, unit, settings, budget = time.perf_counter(), spec["plan_doc"], spec["unit"], spec["settings"], spec["budget"]
    common, sweep = _attach(spec)
    D.admits(spec["policy"], os.environ["WSC_HOST"], "encode", unit["kind"], D.admission_span(unit))
    memory, lattice = process_guard(common, budget), lambda rate: D.routed_format(plan, rate, allow_v11=True).startswith("MXL1_")
    # Two threads allocate, so the cache of the allocator varies. With this limit, it gives its free blocks back first.
    torch.cuda.set_per_process_memory_fraction(budget["vram_limit_bytes"] / torch.cuda.mem_get_info(device)[1], device)
    with common.C.strict_ieee_fp32_matmul():
        t, reader, digests, production = _open_source(spec, common, unit["layer"])
        inputs = Inputs(spec, plan, common, sweep, t, reader, digests, production, device, telemetry)
        inputs.read_once, reader.raw = True, reader.direct  # The job reads 18 GB. Its memory limit counts each cached page.
        inputs.experts = inputs.bank(spec["host"])
        ctx = common.Q.DeviceEncoderContext(device, max_tiles=spec["host"]["max_tiles"], allow_v11=True)
        setup_s = time.perf_counter() - start
        with telemetry.span("compute"):
            x2, shapes, rows, waited = P.probe_layer(inputs, ctx, unit["layer"], unit["expert_ids"], [(k, list(rates), settings["blocks"]) for k, rates in groupby(unit["rates"], lattice)],
                                             batch=settings["batch"][spec["host"]["kind"]], group=settings.get("group", 1), check_memory=memory)
        compute_s = time.perf_counter() - start - setup_s
    sample = gpu_memory(spec, common, memory("the end"))
    output.mkdir(parents=True, exist_ok=True)
    doc = dict(schema=P.SCHEMA, layer=unit["layer"], codec=spec["codec"], rates=unit["rates"], blocks_per_proj=settings["blocks"], capture_manifest_sha256=spec["capture"]["sha256"],
               code_sha256=D.probe_code_sha256(spec["numerics_sha256"], spec["harness"], plan), x2=x2, shapes=shapes, experts=rows, inputs=inputs.checked, capture=spec["capture"],
               host=os.environ["WSC_HOST"], job=dict(exit=0, job=os.environ["WSC_JOB"]), env=_dsv41_environment(), peak_bytes=sample["rss_bytes"] + (sample["gpu_envelope_bytes"] if budget["unified"] else 0),
               wall_s=time.perf_counter() - start, timings=dict(setup_s=setup_s, compute_s=compute_s - waited, io_wait_s=waited, io_read_s=reader_seconds(telemetry), cells=3 * len(rows) * len(unit["rates"]), units=1,
                                                                peak_vram_bytes=sample["gpu_envelope_bytes"]), **sample)
    D.check_probe(doc, spec)
    D.write_dsv41_json(output / "probe.json", doc)


def encode(spec, output, telemetry, device="cuda:0"):
    """Encode each leaf of one unit at each of its rates. One factor serves all rates, and ``w1`` and ``w3`` of an expert share it.

    A cell is admitted only with a finite, nonnegative priced loss and a clean row-collapse guard of the stored bytes. One thread reads the
    next step and builds its Grams while the GPU encodes."""
    import torch
    from .io_engine import ordered_thread_map
    from .urtq_names import format_urtq_name
    from .urtq_spec import urtq_linear_bytes

    plan = D.encode_plan(spec)
    t_start = time.perf_counter()
    common, sweep = _attach(spec)
    C, Q, unit, host, guard = common.C, common.Q, spec["unit"], spec["host"], spec["guard"]
    allow_v11 = D.spec_allows_v11(spec)
    need([guard["base"][k] for k in ("rel_frob", "row_rel_frob", "row_min_rel_frob")] == [Q.COLLAPSE_REL_FROB, Q.COLLAPSE_ROW_REL_FROB, Q.COLLAPSE_ROW_MIN_REL_FROB], "the encoder has another base guard")
    D.admits(spec["policy"], os.environ["WSC_HOST"], "encode", unit["kind"], D.admission_span(unit))
    budget = spec["budget"]
    memory = process_guard(common, budget)

    with C.strict_ieee_fp32_matmul():  # The read-ahead thread builds Grams, so the precision is fixed for the whole process.
        t, reader, digests, production = _open_source(spec, common, unit["layer"])
        ph, store = common.Phases(device), common.Store(output, workers=2, limit=2 << 30)
        ctx_kwargs = dict(allow_v11=True) if allow_v11 else {}
        ctx, inputs = Q.DeviceEncoderContext(device, max_tiles=host["max_tiles"], **ctx_kwargs), Inputs(spec, plan, common, sweep, t, reader, digests, production, device, telemetry)
        work, bind = _steps(common, unit, t, host["batch"]), dict(unit=unit["id"], claim=f"{output.parent.parent.name}.{output.parent.name}")
        records, cells, waited, col_chunk, turn = [], 0, 0.0, 8192 if unit["kind"] == "experts" else 32768, threading.Lock()
        sparse = "expert_ids" in unit
        if sparse:
            from .pqx_dsv41_sparse import expert_file

        def publish(file, rows, tensors):
            store.put(file, tensors)
            store.mark(file.replace(".safetensors", ".json"), dict(rows=rows, digests=digests, inputs=inputs.checked, guard=guard, bind=bind), [file])
            memory(file)

        if unit["kind"] == "experts":
            inputs.experts = inputs.bank(host)
        setup_s = time.perf_counter() - t_start

        def ahead(step):
            with turn:  # One batch at a time, as one reader thread.
                return inputs.batch(step)

        with telemetry.span("compute"), closing(ordered_thread_map(ahead, work, max_workers=2, max_in_flight=2)) as batches:
            loop = time.perf_counter()
            for step in work:
                t0 = time.perf_counter()
                b = next(batches)
                waited += time.perf_counter() - t0
                pending = {}
                for group in shapes(step):
                    memory("before a batch")  # The next line clears the CUDA peak, which includes the load of the bank.
                    torch.cuda.reset_peak_memory_stats()
                    names, shape, tensors, rates = list(group), list(group.values())[0][2], {}, {}
                    for leaf in names:
                        for rate in D.unit_rates(leaf, unit, plan["menus"]):
                            rates.setdefault(rate, []).append(leaf)
                    with ph("factor"):
                        factor = {o: inputs.factor(o, b["gram"][o]) for o in {s[3]: 0 for s in group.values()}}
                    v11_kw = dict(allow_v11=True) if allow_v11 else {}
                    for rate, leaves in rates.items():
                        name = D.routed_format(plan, rate, **v11_kw) if unit["kind"] == "experts" else format_urtq_name(rate, **v11_kw)
                        lattice = name.startswith("MXL1_")
                        with ph("encode"):
                            if lattice:
                                from .mxl1 import layout_for
                                enc = [Q.encode_mxl1_linear(ctx, b["mxl1"][k], b["w"][k], factor[group[k][3]], rate,
                                                            p_out=b["price"][k][0]) for k in leaves]
                            else:
                                enc = Q.encode_urtq_batch(ctx, [b["w"][k] for k in leaves], [factor[group[k][3]] for k in leaves], rate, p_outs=[b["price"][k][0] for k in leaves],
                                                      col_chunk=col_chunk, out_device="cpu" if unit["kind"] == "head" else None, **v11_kw)
                        cells += len(enc)
                        for leaf, r in zip(leaves, enc, strict=True):
                            (_, n, prior), g = b["gram"][group[leaf][3]], r.guard.record()
                            info = b["mxl1"][leaf].info if lattice else None
                            layout = layout_for(shape[1], shape[0], rate, info) if lattice else urtq_linear_bytes(shape[1], shape[0], rate, **v11_kw)
                            held = sum(v.numel() * v.element_size() for v in r.tensors.values())
                            need(held == layout.disk_bytes, f"wire bytes {leaf} {name}: {held} != {layout.disk_bytes}")
                            why = D.rejections(r.proxy_error, g, guard["max_row_rel_frob"])
                            records.append(dict(leaf=leaf, format=name, rate=rate, shape=shape, scale_dtype=r.scale_dtype, guard=g, guard_version=guard["version"], admitted=not why, rejected=why,
                                                proxy_error=r.proxy_error if math.isfinite(r.proxy_error) else None, beta=r.beta, sigma_reg=r.sigma_reg, floored_rows=r.floored_rows,
                                                price=b["price"][leaf][1], unit_price=b["price"][leaf][0] is None, samples=n,
                                                near_miss_prior=prior is not None and (not inputs.contract or leaf.endswith(".w2")),
                                                wire_bytes=layout.disk_bytes, resident_bytes=layout.resident_bytes, **b["provenance"].get(leaf, {})))
                            if lattice:
                                records[-1]["mxl1"] = info
                            if sparse:
                                file = expert_file(leaf, rate)
                                rows, tensors = pending.setdefault(file, ([], {}))
                                rows.append(records[-1])
                            tensors |= {f"{leaf}|{name}.{k}": v for k, v in r.tensors.items()}
                            if sparse and len(rows) == 3:
                                publish(file, *pending.pop(file))
                        del enc
                    if not sparse:
                        file = "head.safetensors" if unit["kind"] == "head" else common.tagged(unit["layer"], names[0].split(".", 2)[2].replace(".", "_") + f"_x{len(names)}")
                        publish(file, records[-len(names) * len(rates):], tensors)
                    del factor, tensors
                need(not pending, "incomplete sparse expert")
                del b
            loop = time.perf_counter() - loop
        with telemetry.span("io_write", tier="shared_fs") as facts:
            t0 = time.perf_counter()
            store.close()
            facts["bytes"] = sum(v["bytes"] for v in store.files.values())
            tail_s = time.perf_counter() - t0
    with telemetry.span("verify"):
        read_back = store.read_back()
        groups = {}
        got = D.check_unit_files(output, unit, plan, guard, digests, bind, rows=groups, allow_v11=allow_v11)
    rows = [r for group in groups.values() for r in group]
    key = lambda r: (r["leaf"], r["rate"])
    need(sorted(rows, key=key) == json.loads(json.dumps(sorted(records, key=key))), "the markers on disk are not the records of this job")
    sample = gpu_memory(spec, common, memory("the end"))
    process = sample["rss_bytes"] + (sample["gpu_envelope_bytes"] if budget["unified"] else 0)
    stats = store.stats()
    timings = dict(setup_s=setup_s, io_read_s=reader_seconds(telemetry), io_wait_s=waited, compute_s=loop - waited, write_s=tail_s + stats["wait_s"], cells=cells, units=1,
                   peak_vram_bytes=sample["gpu_envelope_bytes"])
    D.write_dsv41_json(output / "unit.json", dict(got, schema="dsv41.encode_unit.v1", unit=unit, bind=bind, host=os.environ["WSC_HOST"], job=dict(exit=0, job=os.environ["WSC_JOB"]), read_back=read_back, capture=spec["capture"], env=_dsv41_environment(),
                                            code_sha256=D.encode_code_sha256(spec["numerics_sha256"], spec["harness"], allow_v11=allow_v11, plan=plan), peak_bytes=process, wall_s=time.perf_counter() - t_start,
                                            phases_s=ph.s, store=stats, timings=timings, **sample))


def reader_seconds(telemetry):
    """The seconds of all read phases that this container reported."""
    from .dag_telemetry import read_events
    return sum(e.get("seconds", 0.0) for e in read_events(telemetry.path)[0] if e["event"] == "io_read_end")


# ---- live parity ---------------------------------------------------------------------------------------------------------


def bundle(common, picks, out, *, allow_v11=False):
    """``picks`` = ``{leaf: (rate, tensors, scale_dtype)}``. Write them as a strict ``pqx-1.0`` (or ``pqx-1.1`` when a quarter-rate leaf is present) release, and read it again."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from . import urtq_spec as U

    v11_kw = dict(allow_v11=True) if allow_v11 else {}
    out.mkdir(parents=True, exist_ok=True)
    tensors, override, want, payload, params = {}, {}, 0, 0, 0
    for leaf, (rate, v, scale) in picks.items():
        leaf = common.artifact_name(leaf)
        tensors |= {f"{leaf}.{key}": x.contiguous().cpu() for key, x in v.items()}
        if "mxl1_plane" in v:
            from . import mxl1
            plane = mxl1.inspect_plane(v["mxl1_plane"].cpu().numpy().tobytes())
            n, k = plane.shape
            override[leaf] = mxl1.descriptor(rate)
            layout = mxl1.layout_for(k, n, rate, plane.info)
        else:
            k, n = len(v["su"]), len(v["sv"])
            override[leaf] = U.leaf_descriptor(rate, scale, **v11_kw) | dict(logical_shape=[k, n], tile_words=v["ext.trellis"].shape[2])
            layout = U.urtq_linear_bytes(k, n, rate, **v11_kw)
        want += layout.disk_bytes
        payload += layout.resident_bytes
        params += k * n
    need(sum(x.numel() * x.element_size() for x in tensors.values()) == want, "bundle bytes differ from the wire formula")
    save_file(tensors, out / "model.safetensors")
    head = D.dsv41_header(out / "model.safetensors")
    with safe_open(out / "model.safetensors", "pt") as f:
        markers = {k: f.get_tensor(k).view(1).view(torch.uint8).numpy().tobytes() for k in head if k.endswith(".urtq1")}
        markers.update({k: f.get_tensor(k).numpy().tobytes() for k in head if k.endswith(".mxl1_plane")})
    shards = {"model.safetensors": dict(tensors=head)}
    tokens, codecs = U.derive_pqx_tokens(dict(tensor_storage=override), shards, markers, **v11_kw)
    v11 = allow_v11 and U.URTQ1_QUARTER_RATES_TOKEN in tokens
    base_summary = U.PQX_V11_SUMMARY | dict(bits=8 * payload / params) if v11 else U.PQX_SUMMARY
    if any(k.endswith(".mxl1_plane") for k in markers):
        tokens = sorted([*tokens, "moe_reference_boundaries"])
        base_summary = base_summary | dict(bits=8 * payload / params)
    summary = base_summary | dict(codebook=U.summary_codebook(codecs), must_understand=tokens)
    D.write_dsv41_json(out / "config.json", dict(quantization_config=summary)), D.write_dsv41_json(out / "quantization_config.json", summary | dict(tensor_storage=override))
    validate = U.validate_pqx_1_1 if v11 else U.validate_pqx_1_0
    return dict(must_understand=validate(D.read(out / "config.json"), D.read(out / "quantization_config.json"), shards, markers), leaves=len(override), wire_bytes=want)


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def _unique_bytes(tensors):
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())


PARITY_N_TILE_CHUNK = 256  # 256 N-tiles = 4,096 output rows (~0.47 GiB decode / ~0.64 GiB FP64 chunk peak on lm_head).


def _render_urtq1_chunked(trellis, su, sv, rate, dev, tile_chunk=PARITY_N_TILE_CHUNK):
    """Bit-identical to ``U.render_urtq1`` on ``dev``, decoded in N-tile chunks to bound peak VRAM. The strides are also ``(1, N)``: a matrix product
    with another layout adds in another order, so its last bits differ."""
    import torch
    from . import urtq_spec as U

    need(tile_chunk > 0, "tile_chunk must be positive")
    k_tiles, n_tiles, _ = trellis.shape
    k, n = k_tiles * U.TILE, n_tiles * U.TILE
    need(su.shape == (k,) and sv.shape == (n,), "scale tensors")
    with torch.no_grad():
        if n_tiles <= tile_chunk:
            return U.render_urtq1(trellis.to(dev), su.to(dev), sv.to(dev), rate)
        su_dev = su.to(dev)
        out = torch.empty((k, n), dtype=torch.float32, device=dev).T
        for c0 in range(0, n_tiles, tile_chunk):
            c1 = min(c0 + tile_chunk, n_tiles)
            r0, r1 = c0 * U.TILE, c1 * U.TILE
            chunk = U.render_urtq1(trellis[:, c0:c1, :].to(dev), su_dev, sv[r0:r1].to(dev), rate)
            out[r0:r1].copy_(chunk)
            del chunk
        return out


_TRITON_RENDER_SUB_KERNEL = None
_TRITON_URTQ_BOOKS = {}
_TRITON_URTQ_SCHEDULES = {}


def _triton_rate_schedule(rate, dev, *, allow_v11=False, lattice=False):
    """The ring offsets and repeat flags of one device, rate and codec."""
    key = (dev, rate, lattice)
    if key in _TRITON_URTQ_SCHEDULES:
        return _TRITON_URTQ_SCHEDULES[key]
    import torch
    from . import urtq_spec as U

    v11_kw = dict(allow_v11=True) if allow_v11 else {}
    tile = U.mxl1_tile(rate) if lattice else U.urtq_rate(rate, **v11_kw)
    p = torch.arange(256, dtype=torch.int64)
    if lattice or allow_v11 and U.is_v11_quarter_rate(rate):
        end_p = (tile.ka + ((tile.mask >> (p % 4)) & 1)).cumsum(0)
    else:
        end_p = (p + 1) * U.k2_of(rate) // 2
    if rate == 0.5:
        rep_p = (p % 2) == 1
    elif rate == 0.75:
        rep_p = (p % 4) == 3
    else:
        rep_p = torch.zeros(256, dtype=torch.bool)
    slots = U.ring_slots().reshape(256).to(dtype=torch.int64)
    sched = end_p[slots].to(device=dev, dtype=torch.int32), rep_p[slots].to(device=dev, dtype=torch.int32)
    _TRITON_URTQ_SCHEDULES[key] = sched
    return sched


def _triton_render_sub_kernel():
    global _TRITON_RENDER_SUB_KERNEL
    if _TRITON_RENDER_SUB_KERNEL is not None:
        return _TRITON_RENDER_SUB_KERNEL or None
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _TRITON_RENDER_SUB_KERNEL = False
        return None

    @triton.jit
    def _urtq1_render_sub_kernel(
        words_ptr,
        su_ptr,
        sv_ptr,
        src_ptr,
        out_ptr,
        book_ptr,
        end_ptr,
        rep_ptr,
        M,
        N,
        W32: tl.constexpr,
        HAS_REPEAT: tl.constexpr,
        LATTICE: tl.constexpr,
        HASH_MULT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        n64, m64 = N.to(tl.int64), M.to(tl.int64)
        m, n = pid // n64, pid % n64
        offs = tl.arange(0, 256)
        r, c = (offs >> 4).to(tl.int64), (offs & 15).to(tl.int64)
        end = tl.load(end_ptr + offs).to(tl.int64)
        w_idx = (end - 1) // 32
        prev_idx = (w_idx + W32 - 1) % W32
        shift = (32 - (end & 31)) & 31
        base = pid * W32
        w_cur = tl.load(words_ptr + base + w_idx).to(tl.uint32, bitcast=True).to(tl.uint64)
        w_prev = tl.load(words_ptr + base + prev_idx).to(tl.uint32, bitcast=True).to(tl.uint64)
        pair = ((w_prev & tl.full([], 0xFFFF, tl.uint64)) << tl.full([], 32, tl.uint64)) | w_cur
        state = (pair >> shift.to(tl.uint64)) & tl.full([], 0xFFFF, tl.uint64)
        if HAS_REPEAT:
            rep = tl.load(rep_ptr + offs) != 0
            rot = (((state << tl.full([], 5, tl.uint64)) | (state >> tl.full([], 11, tl.uint64))) & tl.full([], 0xFFFF, tl.uint64)) ^ tl.full([], 0xA5C3, tl.uint64)
            state = tl.where(rep, rot, state)
        h = (state * tl.full([], HASH_MULT, tl.uint64)) & tl.full([], 0xFFFFFFFF, tl.uint64)
        z = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24)
        code = tl.load(book_ptr + z.to(tl.int32)).to(tl.float32)
        k_idx, n_idx = m * 16 + r, n * 16 + c
        if LATTICE:
            # The two inputs are the E8M0 grid [K/32,N] and the stretch table indexed by raw exponent.
            e = tl.load(su_ptr + (m // 2) * (n64 * 16) + n_idx).to(tl.int32)
            unit = (e << 23).to(tl.float32, bitcast=True)
            stretch = tl.load(sv_ptr + e)
            x = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [code, stretch], dtype=tl.float32, is_pure=True, pack=1)
            v = tl.where(x < 0, -x, x)
            # Compare to the scaled midpoints. Ties select the even E2M1 code. Zero is positive.
            mag = (tl.where(v > 0.25*unit, 0.5, 0.) + tl.where(v >= 0.75*unit, 0.5, 0.)
                   + tl.where(v > 1.25*unit, 0.5, 0.) + tl.where(v >= 1.75*unit, 0.5, 0.)
                   + tl.where(v > 2.5*unit, 1., 0.) + tl.where(v >= 3.5*unit, 1., 0.) + tl.where(v > 5.*unit, 2., 0.))
            val = tl.where((x < 0) & (mag != 0), -mag, mag).to(tl.float32) * unit
        else:
            su = tl.load(su_ptr + k_idx).to(tl.float32)
            sv = tl.load(sv_ptr + n_idx).to(tl.float32)
            p1 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [code, su], dtype=tl.float32, is_pure=True, pack=1)
            val = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [p1, sv], dtype=tl.float32, is_pure=True, pack=1)
        src = tl.load(src_ptr + n_idx * (m64 * 16) + k_idx)  # The source is [N, K] in row order, and the result is [K, N] in row order.
        diff = tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [val, src], dtype=tl.float32, is_pure=True, pack=1)
        tl.store(out_ptr + k_idx * (n64 * 16) + n_idx, diff)

    _TRITON_RENDER_SUB_KERNEL = _urtq1_render_sub_kernel
    return _urtq1_render_sub_kernel


def _render_urtq1_delta(trellis, su, sv, rate, source, dev, *, allow_v11=False):
    """Bit-identical ``U.render_urtq1(trellis, su, sv, rate) - source`` on ``dev`` with zero large intermediates, and with its strides ``(1, N)``."""
    import torch
    from . import urtq_spec as U

    dev = torch.device(dev)
    k_tiles, n_tiles, w16 = trellis.shape
    k, n = k_tiles * U.TILE, n_tiles * U.TILE
    v11_kw = dict(allow_v11=True) if allow_v11 else {}
    tile = U.urtq_rate(rate, **v11_kw)
    need(trellis.dtype == torch.int16 and trellis.ndim == 3 and w16 == tile.words and w16 % 2 == 0, "trellis tensor")
    need(su.shape == (k,) and sv.shape == (n,) and su.dtype == sv.dtype and su.dtype in (torch.float16, torch.bfloat16), "scale tensors")
    need(tuple(source.shape) == (n, k), "render_urtq1_delta shape mismatch")
    fused = dev.type == "cuda" and torch.cuda.is_available() and getattr(torch.version, "hip", None) is None and source.dtype == torch.float32
    kernel = _triton_render_sub_kernel() if fused else None
    if kernel is None:
        return _render_urtq1_chunked(trellis, su, sv, rate, dev).sub_(source)
    return _fused_delta(kernel, trellis, su, sv, rate, source, dev, **v11_kw)


def _fused_delta(kernel, trellis, su, sv, rate, source, dev, *, allow_v11=False, lattice=False):
    """One launch of ``kernel`` for each tile. It writes the ``[K, N]`` matrix, and the result is its transpose."""
    import torch
    from . import urtq_spec as U

    v11_kw = dict(allow_v11=True) if allow_v11 else {}
    k_tiles, n_tiles, w16 = trellis.shape
    with torch.no_grad():
        if dev not in _TRITON_URTQ_BOOKS:
            _TRITON_URTQ_BOOKS[dev] = torch.from_numpy(U.codeword_table()).to(dev)
        end_tbl, rep_tbl = _triton_rate_schedule(rate, dev, lattice=lattice, **v11_kw)
        planes = trellis.to(dev).contiguous().view(torch.int32), su.to(dev).contiguous(), sv.to(dev).contiguous(), source.to(dev).contiguous()
        out = torch.empty((k_tiles * U.TILE, n_tiles * U.TILE), dtype=torch.float32, device=dev)
        kernel[(k_tiles * n_tiles,)](*planes, out, _TRITON_URTQ_BOOKS[dev], end_tbl, rep_tbl, k_tiles, n_tiles,
                                     W32=w16 // 2, HAS_REPEAT=bool(rate < 1), LATTICE=lattice, HASH_MULT=U.HASH_MULTIPLIER, num_warps=4)
        return out.T


def _drop_page_cache(path):
    """Best-effort release of read-once pool file pages so cgroup file cache stays bounded across layers."""
    if hasattr(os, "posix_fadvise"):
        try:
            with open(path, "rb") as fd:
                os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _guard_render_chunked(common, ref, trellis, su, sv, rate, dev, tile_chunk=PARITY_N_TILE_CHUNK):
    """Bit-identical to ``common.Q.guard_render(ref, U.render_urtq1(...), rate)``, streamed in N-tile chunks."""
    import torch
    from . import urtq_spec as U

    need(tile_chunk > 0, "tile_chunk must be positive")
    k_tiles, n_tiles, _ = trellis.shape
    k, n = k_tiles * U.TILE, n_tiles * U.TILE
    need(su.shape == (k,) and sv.shape == (n,) and tuple(ref.shape) == (n, k), "guard_render_chunked shape mismatch")
    with torch.no_grad():
        if n_tiles <= tile_chunk:
            w_hat = U.render_urtq1(trellis.to(dev), su.to(dev), sv.to(dev), rate)
            return common.Q.guard_render(ref.to(dev), w_hat, rate)
        su_dev = su.to(dev)
        row_ref_sq = torch.empty(n, dtype=torch.float64, device=dev)
        row_err_sq = torch.empty(n, dtype=torch.float64, device=dev)
        for c0 in range(0, n_tiles, tile_chunk):
            c1 = min(c0 + tile_chunk, n_tiles)
            r0, r1 = c0 * U.TILE, c1 * U.TILE
            w_chunk = U.render_urtq1(trellis[:, c0:c1, :].to(dev), su_dev, sv[r0:r1].to(dev), rate)
            r_chunk = ref[r0:r1].to(dev, dtype=torch.float64)
            row_ref_sq[r0:r1] = r_chunk.square().sum(1)
            row_err_sq[r0:r1] = (w_chunk.double() - r_chunk).square().sum(1)
            del w_chunk, r_chunk
        return common.Q.row_collapse_guard(row_ref_sq, row_err_sq, rate)


def _live_linear_chunked(trellis, su, sv, rate, ref, xs_ys, dev, tile_chunk=PARITY_N_TILE_CHUNK):
    """Compute ``rel_m{m}`` and ``source_rel`` for a dense leaf without materializing full ``[N, K]`` ``w`` or ``ref`` on GPU."""
    import torch
    from torch.nn import functional as F
    from . import urtq_spec as U

    need(tile_chunk > 0, "tile_chunk must be positive")
    k_tiles, n_tiles, _ = trellis.shape
    k, n = k_tiles * U.TILE, n_tiles * U.TILE
    need(su.shape == (k,) and sv.shape == (n,) and tuple(ref.shape) == (n, k), "live_linear_chunked shape mismatch")
    with torch.no_grad():
        row = {}
        if n_tiles <= tile_chunk:
            w = U.render_urtq1(trellis.to(dev), su.to(dev), sv.to(dev), rate)
            for m, x, y in xs_ys:
                row[f"rel_m{m}"] = _rel(y, F.linear(x.float(), w))
            row["source_rel"] = _rel(w, ref.to(dev))
            del w
            return row
        su_dev = su.to(dev)
        y_refs = {m: torch.empty(m, n, dtype=torch.float32, device=dev) for m, _, _ in xs_ys}
        err_sq = torch.zeros((), dtype=torch.float64, device=dev)
        ref_sq = torch.zeros((), dtype=torch.float64, device=dev)
        for c0 in range(0, n_tiles, tile_chunk):
            c1 = min(c0 + tile_chunk, n_tiles)
            r0, r1 = c0 * U.TILE, c1 * U.TILE
            w_chunk = U.render_urtq1(trellis[:, c0:c1, :].to(dev), su_dev, sv[r0:r1].to(dev), rate)
            for m, x, _ in xs_ys:
                y_refs[m][:, r0:r1] = F.linear(x.float(), w_chunk)
            r_chunk = ref[r0:r1].to(dev, dtype=torch.float64)
            err_sq += (w_chunk.double() - r_chunk).square().sum()
            ref_sq += r_chunk.square().sum()
            del w_chunk, r_chunk
        for m, _, y in xs_ys:
            row[f"rel_m{m}"] = _rel(y, y_refs[m])
        row["source_rel"] = float(err_sq.sqrt() / ref_sq.sqrt().clamp_min(1e-300))
        del y_refs, su_dev
        return row


def _expand_mxl1(trellis, plane, verifier):
    import torch
    raw = plane.numpy().tobytes()
    grid, table, facts = verifier.verify(raw, trellis.size(0)*16, trellis.size(1)*16)
    stretch = torch.zeros(256, dtype=torch.float32)
    stretch[raw[4]:raw[4]+len(table)] = torch.from_numpy(table.copy())
    return torch.from_numpy(grid.T), stretch, facts


def _verify_mxl1_b2(picks, source, dev):
    """Exercise all five specializations on the pilot planes, even for a subset menu."""
    import torch
    from . import mxl1, urtq_spec
    from .urtq_names import MXL1_RATES

    kernel, verifier, samples = _triton_render_sub_kernel(), mxl1.PlaneVerifier(), {}
    for name, (rate, planes, _) in sorted(picks.items()):
        if "mxl1_plane" in planes:
            samples.setdefault(rate, (name, planes))
    need(kernel is not None and samples, "missing MXL1 B2 kernel or pilot")
    completed = []
    for rate in MXL1_RATES:
        name, planes = samples.get(rate, next(iter(samples.values())))
        tr, cpu = planes["mxl1_trellis"], planes["mxl1_plane"]
        if rate not in samples:
            shape = (*tr.shape[:2], int(16 * rate))
            tr = torch.arange(math.prod(shape), dtype=torch.int32, device=dev).to(torch.int16).view(shape)
        grid, table, _ = _expand_mxl1(tr, cpu, verifier)
        original = source(name)
        actual = _fused_delta(kernel, tr, grid, table, rate, original, dev, lattice=True)
        expected = urtq_spec.render_mxl1(tr.to(dev), cpu, rate) - original
        need(torch.equal(actual.view(torch.int32), expected.view(torch.int32)), f"MXL1 B2 bit mismatch at {rate} bpw")
        completed.append(rate)
    return completed


def _live_mxl1(ext, picks, trellises, g2l, h, i, topk, limit, round_expert):
    """Bind the MXL1 experts of the pilot in one plan, as ``ops.Mxl1Handle`` of vllm-pqx does. Return the plan and its resident delta.

    The plan keeps the trellises, the only device copy of each plane, its table and its own map of the global expert IDs."""
    import torch
    from . import mxl1

    planes, expected = [picks[name][1]["mxl1_plane"] for name in trellises], mxl1.mxl1_moe_table_bytes(len(trellises) // 3, len(g2l))
    with torch.inference_mode(False):
        plan = ext.Mxfp4MoePlan(list(trellises.values()), planes, g2l, h, i, topk, limit=limit, round_expert_bf16=round_expert)
    for name, cpu in zip(trellises, planes):
        plane = mxl1.inspect_plane(cpu.numpy().tobytes())
        expected += mxl1.layout_for(*reversed(plane.shape), picks[name][0], plane.info).resident_bytes
    return plan, _unique_bytes(plan.resident_tensors()) - expected


def _pilot_routes(rates, m, topk, dev):
    """Cycle through one expert per rate first. Each token has distinct experts."""
    import torch

    first = list(dict.fromkeys(rates))
    order = [rates.index(r) for r in first]
    order += sorted(set(range(len(rates))) - set(order))
    slots = m * topk
    for start in range(0, len(first), slots):
        yield torch.tensor([order[(start+i) % len(order)] for i in range(slots)], device=dev).view(m, topk)


def _mixed_terms(x, ids, weights, plan, lattice, packed, workspace):
    """Match ``ops._mx_moe_pass`` of vllm-pqx. The pilot roster is in ascending global expert ID order.

    The URTQ1 plan writes every slot, and zero for its peers. The MXL1 plan then writes the slots of the ``packed`` experts.
    No slot keeps the NaN of the check, so each routed expert ran."""
    import torch

    ids, order = ids.sort(dim=1)
    weights = weights.gather(1, order)
    rows, topk = ids.shape
    terms = x.new_full((ids.numel(), x.shape[1]), math.nan, dtype=torch.float32)
    if plan is not None:
        plan.run_into(x.repeat_interleave(topk, 0), ids.int().reshape(-1, 1), weights.reshape(-1, 1),
                      terms, workspace(plan.workspace_bytes(ids.numel())))
        terms[packed[ids].reshape(-1)] = math.nan
    lattice.run_into(x, ids, weights, terms, workspace(lattice.workspace_bytes(rows)))
    need(bool(terms.isfinite().all()), "a routed slot has no finite term")
    total, *rest = terms.view(rows, topk, -1).unbind(1)
    for term in rest:
        total = total + term
    return total.contiguous()


def _moe_errors(sweep, names, w, x, ids, wr, y, limit):
    import torch
    from torch.nn import functional as F

    post, pre, hit = torch.zeros_like(y), torch.zeros_like(y), 0
    for e in range(len(names)//3):
        tok, sl = (ids == e).nonzero(as_tuple=True)
        gate, up, down = names[3*e:3*e+3]
        g, u = (F.linear(x[tok].float(), w[r]) for r in (gate, up))
        s, a = sweep.swiglu(g, u, limit)[2], wr[tok, sl, None]
        hit += int((g > limit).sum() + (u.abs() > limit).sum())
        post.index_add_(0, tok, a * F.linear(s, w[down]))
        pre.index_add_(0, tok, F.linear((a * s).bfloat16().float(), w[down]))
    return dict(rel_post_down=_rel(y, post), rel_teacher_pre_down=_rel(y, pre), pre_vs_post=_rel(pre, post), clamped=hit)


def live(sweep, picks, source, dev, limit, topk, ext=None, *, allow_v11=False):
    """Each dense leaf through ``Urtq1LinearPlan`` (or ``Urtq1LinearPlanV2`` for v1.1) and the experts through ``Urtq1MoePlan`` (or ``Urtq1MoePlanV2``):
    the error against the FP32 render, and the resident delta. ``pqx_dsv41_dag.check_live`` judges the result."""
    import torch
    from . import urtq_spec as U
    if ext is None:
        import pqx_ext as ext

    v11_kw = dict(allow_v11=True) if allow_v11 else {}
    with torch.no_grad():
        gen, out = torch.Generator(dev).manual_seed(20261225), dict(linear={}, moe=None)
        render = lambda leaf: _render_urtq1_chunked(*(picks[leaf][1][k] for k in ("ext.trellis", "su", "sv")), picks[leaf][0], dev)
        workspace = lambda size: torch.empty(max(256, size), dtype=torch.uint8, device=dev)
        experts = sorted({int(x.split(".")[4]) for x in picks if ".experts." in x})
        for leaf in [x for x in picks if ".experts." not in x]:
            rate, v, _ = picks[leaf]
            planes = [v[k].to(dev).contiguous() for k in ("ext.trellis", "su", "sv")]
            use_v2 = allow_v11
            if use_v2:
                plan = ext.Urtq1LinearPlanV2(*([p] for p in planes), k4=[U.k4_of(rate)])
            else:
                plan = ext.Urtq1LinearPlan(*([p] for p in planes), [U.k2_of(rate)])
            k, n = len(planes[1]), len(planes[2])
            row = dict(rate=rate, resident_delta=_unique_bytes(plan.resident_tensors()) - U.urtq_linear_bytes(k, n, rate, **v11_kw).resident_bytes)
            xs_ys = []
            for m in (1, 32):
                x, y = torch.randn(m, k, device=dev, generator=gen).bfloat16(), torch.empty(m, n, dtype=torch.bfloat16, device=dev)
                plan.run_into(x, y, workspace(plan.workspace_bytes(m, -1)))
                xs_ys.append((m, x, y))
            del plan, planes
            if str(dev).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            ref = source(leaf)
            row.update(_live_linear_chunked(*(v[k] for k in ("ext.trellis", "su", "sv")), rate, ref, xs_ys, dev))
            del ref, xs_ys
            out["linear"][leaf] = row
        if experts:
            p = next(x for x in picks if ".experts." in x).split(".experts.")[0] + ".experts."
            names = [f"{p}{e}.{r}" for e in experts for r in ("w1", "w3", "w2")]
            mx = [n for n in names if "mxl1_plane" in picks[n][1]]
            standard = [n for n in names if "su" in picks[n][1]]
            need(len(mx) + len(standard) == len(names) and all(len({n in mx for n in names[j:j+3]}) == 1
                 for j in range(0, len(names), 3)), "mixed family within one expert")
            E, local = len(experts), len(standard) // 3
            trellises = {n: picks[n][1]["mxl1_trellis"].to(dev).contiguous() for n in mx}
            w = {n: render(n) for n in standard} | {n: U.render_mxl1(t, picks[n][1]["mxl1_plane"], picks[n][0]) for n, t in trellises.items()}
            I, H = w[names[0]].shape
            # Each plan maps the global expert IDs to its own local experts.
            g2l, g2l_mx = (torch.tensor([held.index(n) // 3 if n in held else -1 for n in names[::3]], device=dev) for held in (standard, mx))
            if standard:
                planes = [[picks[n][1][k].to(dev).contiguous() for n in standard] for k in ("ext.trellis", "su", "sv")]
            moe = out["moe"] = dict(experts=E, limit=limit, resident_delta=0)
            completed = set()
            for boundary in D.MIXED_BOUNDARIES if mx else (None,):
                plan = lattice = None
                if mx:
                    lattice, diff = _live_mxl1(ext, picks, trellises, g2l_mx, H, I, topk, limit, boundary == "complete_bf16")
                    moe["resident_delta"] = moe["resident_delta"] or diff
                if standard:
                    args = (*planes, [1] * len(standard))
                    tail = ([0] * len(standard), g2l, H, I, 1 if mx else topk, "silu", limit)
                    kw = dict(reference=True, round_expert_bf16=boundary == "complete_bf16") if mx else {}
                    if allow_v11:
                        plan = ext.Urtq1MoePlanV2(*args, *tail, k4=[U.k4_of(picks[n][0]) for n in standard], **kw)
                    else:
                        plan = ext.Urtq1MoePlan(*args, [U.k2_of(picks[n][0]) for n in standard], *tail, **kw)
                    leaf_bytes = sum(U.urtq_linear_bytes(len(s), len(v), picks[n][0], **v11_kw).resident_bytes for n, s, v in zip(standard, *planes[1:]))
                    diff = _unique_bytes(plan.resident_tensors()) - leaf_bytes - U.moe_plan_table_bytes(local, 3, E)
                    moe["resident_delta"] = moe["resident_delta"] or diff
                for m in (6, 64):
                    routes = _pilot_routes([picks[n][0] for n in names[::3]], m, topk, dev) if mx else (None,)
                    for ids in routes:
                        x = (torch.randn(m, H, device=dev, generator=gen) * 3).bfloat16()
                        if ids is None:
                            ids = torch.rand(m, E, device=dev, generator=gen).topk(topk).indices
                        wr = torch.rand(m, topk, device=dev, generator=gen)
                        if mx:
                            wr.add_(0.125)
                        wr = 1.5 * wr / wr.sum(1, keepdim=True)
                        if mx:
                            y = _mixed_terms(x, ids, wr, plan, lattice, g2l_mx >= 0, workspace)
                            completed.update((m, boundary, picks[n][0], n.rsplit(".", 1)[1]) for e in ids.unique().tolist() for n in names[3*e:3*e+3])
                        else:
                            y = torch.zeros_like(x)
                            plan.run_into(x, ids.int().contiguous(), wr.contiguous(), y, workspace(plan.workspace_bytes(m)))
                        worst = moe.setdefault(f"m{m}", {})
                        for key, value in _moe_errors(sweep, names, w, x, ids, wr, y.float(), limit).items():
                            worst[key] = max(worst.get(key, 0), value) if math.isfinite(value) else math.inf
            if mx:
                moe.update(completed=sorted(map(list, completed)), rates=sorted({r for _, _, r, _ in completed}))
            else:
                moe["rates"] = sorted({picks[n][0] for n in names})
    return out


def parity(spec, output, telemetry, device="cuda:0", ext=None):
    """Judge the stored bytes of the units of one layer: guard each admitted cell again, bundle one rate for each leaf, and run the live plans."""
    import torch

    start = time.perf_counter()
    common, sweep = _attach(spec)
    t, reader, *_ = _open_source(spec, common, spec["layer"])
    leaves = {"head": ("head", 0, (t["vocab_size"], t["hidden_size"]), "head")} if spec["layer"] < 0 else common.leaves(t, spec["layer"])
    # Keep the 2.47 GiB FP32 lm_head source on CPU and transfer N-tile chunks on demand so 12 GiB discrete GPUs stay well below cap.
    source_device = "cpu" if spec["layer"] < 0 else device
    source = lambda leaf: reader.fp32(leaves[leaf], source_device)
    units = D._units(spec["units"])
    listed = sorted(c for u in units.values() for c in u["cells"])
    sparse = any("expert_ids" in u["unit"] for u in units.values())
    families = spec.get("plan_doc", {}).get("codec_family")
    (rates, lost), picks, judged = D.picked(listed, sparse=sparse, families=families, rates=spec.get("rates")), {}, 0
    need(not lost, f"leaves without an admitted rate: {lost[:4]}")
    setup_s = time.perf_counter() - start
    with telemetry.span("compute"):
        for name, unit in units.items():
            here = Path(spec["units"][name]["path"]).parent
            for marker, sha in unit["markers"].items():
                (m, _), file = D.load_dsv41_json(here / marker, sha), marker.removesuffix(".json") + ".safetensors"
                tensors = common.read_tensors(here / file, unit["files"][file]["tensors_sha256"])
                refs = {}
                for r in m["rows"]:
                    if r["admitted"]:  # Every admitted cell, not only the one of the bundle.
                        planes = {k: tensors[f"{r['leaf']}|{r['format']}.{k}"] for k in D.cell_planes(r["format"])}
                        if r["leaf"] not in refs:
                            refs.clear()
                            refs[r["leaf"]] = source(r["leaf"])
                        if "mxl1_plane" in planes:
                            from . import mxl1, urtq_spec
                            cpu = planes["mxl1_plane"]
                            need(mxl1.inspect_plane(cpu.numpy().tobytes()).info == r["mxl1"], "MXL1 parity plane")
                            w = urtq_spec.render_mxl1(planes["mxl1_trellis"].to(device), cpu, r["rate"])
                            g = common.Q.guard_render(refs[r["leaf"]], w, r["rate"]).record()
                            del w
                        else:
                            g = _guard_render_chunked(common, refs[r["leaf"]], planes["ext.trellis"], planes["su"], planes["sv"], r["rate"], device).record()
                        why, where = D.rejections(r["proxy_error"], g, spec["guard"]["max_row_rel_frob"]), f"stored render {r['leaf']} {r['rate']}"
                        need(not why and all(abs(g[k] - r["guard"][k]) <= 1e-3 * max(1.0, r["guard"][k]) for k in ("rel_frob", "max_row_rel_frob")), f"{where}: {why} {g} against the record {r['guard']}")
                        judged += 1
                        if r["rate"] == rates.get(r["leaf"]):
                            picks[r["leaf"]] = r["rate"], {k: v.clone() for k, v in planes.items()}, r["scale_dtype"]
                refs.clear()
                del tensors
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        experts = {x.split(".")[4] for x in picks if ".experts." in x}
        allow_v11 = bool(spec.get("allow_v11"))
        v11_kw = dict(allow_v11=True) if allow_v11 else {}
        if families and spec["layer"] >= 0:
            b2_rates = _verify_mxl1_b2(picks, source, device)
        result = live(sweep, picks, source, device, t["swiglu_limit"], min(t["num_experts_per_tok"], len(experts) or 1), ext, **v11_kw)
    doc = dict(schema="dsv41.parity.v6", layer=spec["layer"], guard=spec["guard"], units={n: D.digest(u) for n, u in units.items()}, cell_list=listed, stored_guard_checked=judged, native_fallback=[], rates={k: v[0] for k, v in picks.items()},
               bundle=bundle(common, picks, Path(os.environ["TMPDIR"]) / "bundle", **v11_kw), live=result, env=_dsv41_environment(), timings=dict(setup_s=setup_s, compute_s=time.perf_counter() - start - setup_s, cells=judged, units=1))
    if families:
        doc["codec_family"] = families
        doc["accounting_scope"] = D.PILOT_SCOPE
        if spec["layer"] >= 0:
            doc["mxl1_b2_rates"] = b2_rates
    doc["resident_delta_bytes"] = [v["resident_delta"] for v in (*result["linear"].values(), *filter(None, [result["moe"]]))]
    doc.update(gpu_memory(spec, common))
    doc["timings"]["peak_vram_bytes"] = doc["gpu_envelope_bytes"]
    D.write_dsv41_json(output / "parity.json", doc)
    D.check_parity(f"layer {spec['layer']}", D.read(output / "parity.json"), spec, units)


# ---- B2 ------------------------------------------------------------------------------------------------------------------

BLOCK = 16384  # Outputs of one product. Only the head has more, and its product over all 131,072 outputs would take 2.1 GB.
SLAB = 16 << 20  # Pinned bytes of one reader thread. At most 2 x READERS threads run, so the pinned memory is at most 0.25 GiB.
READERS = 8  # Threads that read the pool files of one layer.


def _b2_store_budgets(spec):
    """``(ram, ahead, pending)`` in GiB for the stores of the sweep.

    ``ram`` and ``pending`` keep tensors on the device until their use or their write, and ``ahead`` keeps the stored experts in host memory.
    With ``(4, 2)`` the live reverse part used up to 20.16 of its 26 GiB. So a device limit of 28 GiB or less gets no larger stores before a GPU
    run proves the room."""
    host, device = (spec["budget"][k] // D.GIB for k in ("host_limit_bytes", "vram_limit_bytes"))
    ram, pending = (4, 2) if device <= 28 else (16, 8)
    return min(ram, device // 4), min(8, max(host // 32, min(1, host // 8))), min(pending, device // 8)


def _b2_upload_bytes(spec):
    """The bytes of pool files that all layers together may have on the device or on the way to it: 1.6 GiB of the 26 GiB of a Spark. The host holds
    a file while it loads, so the smaller limit counts."""
    return min(spec["budget"][k] for k in ("host_limit_bytes", "vram_limit_bytes")) // 16


def _upload(tensors, device, copies):
    """The CPU tensors of one file on ``device``. The reader thread copies them on the stream ``copies`` and waits for the last byte, so the
    kernels of the sweep never wait for a copy. Without a stream, the tensors stay where they are."""
    if copies is None or not tensors:
        return tensors
    import torch
    spans, size = {}, 0
    for k, v in tensors.items():
        spans[k] = size, v.reshape(-1).view(torch.uint8)
        size += -(-len(spans[k][1]) // 256) * 256  # Each dtype can view an offset of 256 bytes.
    slab, done = torch.empty(min(SLAB, size), dtype=torch.uint8, pin_memory=True), torch.cuda.Event(blocking=True)
    with torch.cuda.stream(copies):
        out = torch.empty(size, dtype=torch.uint8, device=device)
        out.record_stream(torch.cuda.default_stream(device))  # The next file must not take this memory while a kernel of the sweep reads it.
        for lo in range(0, size, len(slab)):
            hi = min(lo + len(slab), size)
            for at, raw in spans.values():
                a, b = max(lo, at), min(hi, at + len(raw))
                if a < b:
                    slab[a - lo:b - lo].copy_(raw[a - at:b - at])
            out[lo:hi].copy_(slab[:hi - lo], non_blocking=True)
            done.record(copies)
            done.synchronize()  # Only then is the slab free again.
    return {k: out[at:at + len(raw)].view(tensors[k].dtype).reshape(tensors[k].shape) for k, (at, raw) in spans.items()}


def _fp32_source(common, raw, source, device):
    """The decode of ``common.fp32_weight`` without its device sync. ``PoolDeltas.cells`` refuses a nonfinite element of the layer."""
    import torch
    w = raw[source + ".weight"].to(device)
    if w.dtype == torch.bfloat16:
        return w.float()
    s = raw[source + ".scale"].to(device)
    if w.dtype in (torch.int8, torch.uint8):
        return common.dequantize_mxfp4_source(w, s)
    need(w.dtype == torch.float8_e4m3fn and list(s.shape) == [-(-n // 32) for n in w.shape], f"FP8 grid {source}")
    return w.float() * common._decode_e8m0(s).repeat_interleave(32, 0)[:w.shape[0]].repeat_interleave(32, 1)[:, :w.shape[1]]


class _LayerFiles:
    """The files of one layer. Nothing changes the index of a layer later, so a late read cannot meet the names of another layer.

    The reads start now: first the expert files in the order of the experts, then the dense files. An expert file stays until a later expert or a
    dense leaf comes. A dense file stays until its last leaf took it. So no file is read two times, in any order of the dense leaves.

    ``window`` bounds the bytes that are read ahead. ``PoolDeltas.open`` keeps room for the files that the leaves use now."""

    def __init__(self, index, read, window):
        from .io_engine import ordered_thread_map

        self.rows, self.file, self.sha, self.size = index
        self.waiting, self.held, self.verified = {}, {}, {}
        for (leaf, _), f in self.file.items():
            self.waiting.setdefault(f, set()).add(leaf)
        expert = lambda x: int(x.split(".")[4]) if ".experts." in x else None
        self.last = {f: max((expert(x) for x in names), default=None) if all(expert(x) is not None for x in names) else None for f, names in self.waiting.items()}
        routed = sorted((f for f, e in self.last.items() if e is not None), key=lambda f: (min(expert(x) for x in self.waiting[f]), any(x.endswith("w2") for x in self.waiting[f]), f))
        order = [*routed, *sorted(set(self.sha) - set(routed))]
        if not order:
            self.reads = iter(())
        else:
            load = lambda f: f and (f, read(f, self.sha[f], sorted(self.waiting[f])))
            self.reads = ordered_thread_map(load, [None, *order], max_workers=READERS, max_in_flight_bytes=window, size_fn=lambda f: self.size[f] if f else 0)
            next(self.reads)  # A map starts at its first ``next``. The empty item starts the reads of the window and waits for none.

    def take(self, file, leaf):
        """The tensors of ``file`` for ``leaf``."""
        now = int(leaf.split(".")[4]) if ".experts." in leaf else math.inf  # The dense leaves come after all experts.
        past = lambda f: self.last[f] is not None and self.last[f] < now
        for f in filter(past, tuple(self.held)):
            del self.held[f]
        while file not in self.held:
            need(file not in self.verified, f"{file}: asked for after its last use")
            name, got = next(self.reads)
            self.verified[name] = self.sha[name]
            if not past(name):
                self.held[name] = got
            del got
        return self.held[file]

    def finished(self, file, leaf):
        """``leaf`` has its deltas on the device. The last leaf of a dense file frees it."""
        if self.last[file] is None:
            self.waiting[file].discard(leaf)
            if not self.waiting[file]:
                self.held.pop(file, None)

    def left(self):
        """The bytes of the files that are not read yet or that a leaf still needs."""
        return sum(n for f, n in self.size.items() if f not in self.verified or f in self.held)

    def drain(self):
        """Read and hash each file that no token needed, and end the readers. Raise the failure of any read."""
        self.held.clear()
        for name, _ in self.reads:
            self.verified[name] = self.sha[name]

    def close(self):
        """End the readers without the files that are left."""
        self.held.clear()
        if hasattr(self.reads, "close"):
            self.reads.close()


class PoolDeltas:
    """``{format: render_FP32 - source_FP32}`` of the admitted cells of one leaf. The dense deltas of a layer stay on the device, because each
    microbatch asks for them again.

    ``span`` names the layers that the job scores, from the last one down. ``experts`` holds the decoded matrices of the expert that the sweep
    scores now (:func:`_b2_sweep`). Without it, this class also reads and decodes the source of each expert. Only the thread of the sweep uses it.
    It is a context manager: its end joins each reader."""

    def __init__(self, request, reader, t, device, span, experts=None):
        import torch
        from .io_engine import ordered_thread_map

        spec = D.read(request)
        self.common, self.t, self.device, self.span, self.experts, self.upload = sys.modules["dsv41_common"], t, device, span, experts, _b2_upload_bytes(spec)
        self.plan, self.pool = D.open_pool(spec)
        if self.plan and "codec_family" in self.plan:
            from .mxl1 import PlaneVerifier
            self.verifier = PlaneVerifier()
        self.allow_v11 = bool(self.plan and self.plan.get("allow_v11")) or bool(getattr(self.pool, "allow_v11", False))
        b2_cfg = spec.get("b2", {})
        self.refinement = D.refinement_units(self.plan) if "refinement" in spec else None
        routed_filter = b2_cfg.get("routed_formats_filter")
        if routed_filter is not None:
            allowed = set(routed_filter)
            if spec.get("part", {}).get("pilot_check") and b2_cfg.get("pilot_check_formats"):
                allowed |= set(b2_cfg["pilot_check_formats"])
            self.routed_formats_filter = frozenset(allowed)
        else:
            self.routed_formats_filter = None
        self.source = _source_reader(self.common, reader.model, reader.rows, spec)
        self.copies = torch.cuda.Stream(device=device) if torch.device(device).type == "cuda" else None
        self.indexes, self.known = ordered_thread_map(lambda l: (l, self.sized(*self.pool.layer(l))), span, max_workers=2, max_in_flight=2), {}
        self.layers, self.kept, self.finite, self.now, self.files = {}, {}, {}, None, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _keep_cell(self, leaf, fmt):
        if self.routed_formats_filter is None:
            return True
        return ".experts." in leaf and fmt in self.routed_formats_filter

    def sized(self, rows, at, sha):
        """The index of one layer with the bytes that each file takes on the device: its pool tensors and its source tensors."""
        if self.routed_formats_filter is not None or self.refinement is not None:
            at = {cell: f for cell, f in at.items() if self._keep_cell(*cell)
                  and (self.refinement is None or f.partition("/")[0] in self.refinement)}
            rows = {leaf: {fmt: row for fmt, row in by.items() if (leaf, fmt) in at} for leaf, by in rows.items()}
            used = set(at.values())
            sha = {f: d for f, d in sha.items() if f in used}
        names, extra = {}, {}
        for (leaf, fmt), f in at.items():
            names.setdefault(f, set()).add(leaf)
            if fmt.startswith("MXL1_"):
                n, k = rows[leaf][fmt]["shape"]
                # Reserve the expanded grid and FP32 table as well as the file during read-ahead.
                extra[f] = extra.get(f, 0) + n*k//32 + 1024
        return rows, at, sha, {f: (self.pool.root / f).stat().st_size + extra.get(f, 0) +
                              sum(b - a for a, b in (self.source.rows[k]["data_offsets"] for k in self.sources(x))) for f, x in names.items()}

    def index(self, layer):
        """The checked cells of one layer. The next layer is read ahead."""
        while layer not in self.known:
            name, got = next(self.indexes)
            self.known[name] = got
        return self.known[layer]

    def leaf_spec(self, leaf):
        t = self.t
        return ("head", 0, (t["vocab_size"], t["hidden_size"]), "head") if leaf == "head" else self.common.leaves(t, int(leaf.split(".")[1]), [int(leaf.split(".")[4])] if ".experts." in leaf else [])[leaf]

    def sources(self, names):
        """The source tensors that the leaves of one file need. The sweep has the source of its experts."""
        return sorted(k for k in {f"{self.leaf_spec(x)[0]}{s}" for x in names if self.experts is None or ".experts." not in x for s in (".weight", ".scale")} if k in self.source.rows)

    def stored(self, key):
        """The checked bytes of one source tensor, around the page cache. Only a file system without O_DIRECT gets a normal read."""
        try:
            return self.source.direct(key)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                raise
        out = self.source.raw(key)
        _drop_page_cache(Path(self.source.model) / self.source.rows[key]["file"])
        return out

    def read(self, file, sha, names):
        """Verify each file and expand its exponent grids before the existing asynchronous upload."""
        path = self.pool.root / file
        got = self.common.read_tensors(path, sha)
        _drop_page_cache(path)
        facts = {}
        verifier = getattr(self, "verifier", None)
        for key in tuple(got):
            if key.endswith(".mxl1_plane"):
                from .mxl1 import PlaneVerifier
                verifier = verifier or PlaneVerifier()
                tr = got[key.removesuffix("plane") + "trellis"]
                got[key], got[key + ".stretch"], facts[key] = _expand_mxl1(tr, got[key], verifier)
        got = _upload(got, self.device, self.copies)
        for key, info in facts.items():
            got[key] = got[key], got.pop(key + ".stretch"), info
        return got, _upload({k: self.stored(k) for k in self.sources(names)}, self.device, self.copies)

    def open(self, layer):
        """The files of one layer. The first call starts their reads.

        The files of all layers stay within ``upload`` bytes together. The window of the new layer leaves room for what the present layer still
        needs, and later for the one expert file in use that the window does not count. A file above the budget, as that of the head, is alone."""
        if layer not in self.layers:
            index = self.index(layer)
            largest = max(index[3].values(), default=0)
            self.layers[layer] = _LayerFiles(index, self.read, max(largest, self.upload - max(largest, sum(x.left() for x in self.layers.values()))))
        return self.layers[layer]

    def enter(self, layer):
        if self.now != layer:
            if self.files is not None:
                self.files.drain()
            self.kept.clear()
            self.files, self.now = self.open(layer), layer

    def original(self, leaf, raw):
        """The FP32 source ``[N, K]`` of ``leaf``. Its shape is checked now, and ``cells`` checks its values with one sync for the layer."""
        import torch
        source, first, (n, k), _ = self.leaf_spec(leaf)
        if self.experts is not None and ".experts." in leaf:
            need(leaf in self.experts, f"{leaf}: the sweep does not hold this expert now")
            out = self.experts[leaf].float()  # Exact: BF16 holds each product of an E2M1 code and a power of two.
        else:
            out = _fp32_source(self.common, raw, source, self.device)
        self.finite.setdefault(self.now, {})[leaf] = torch.isfinite(out).all()
        out = out[first:first + n]
        need(tuple(out.shape) == (n, k), f"source shape {source}")
        return out

    def render(self, leaf):
        """The deltas of one leaf. The end of this frame frees its FP32 source and the tensors of its files, before the next layer starts."""
        out = {}
        v11_kw = dict(allow_v11=True) if getattr(self, "allow_v11", False) else {}
        for name, row in self.files.rows[leaf].items():
            if row["admitted"]:
                got, raw = self.files.take(self.files.file[leaf, name], leaf)
                if not out:
                    source = self.original(leaf, raw)
                if name.startswith("MXL1_"):
                    grid, stretch, info = got[f"{leaf}|{name}.mxl1_plane"]
                    tr = got[f"{leaf}|{name}.mxl1_trellis"]
                    kernel = _triton_render_sub_kernel()
                    need(kernel and info == row["mxl1"] and source.shape == (16*tr.size(1), 16*tr.size(0)),
                         f"{leaf}: MXL1 B2 plane, shape or kernel")
                    out[name] = _fused_delta(kernel, tr, grid, stretch, row["rate"], source, self.device, lattice=True)
                    continue
                out[name] = _render_urtq1_delta(*(got[f"{leaf}|{name}.{k}"] for k in ("ext.trellis", "su", "sv")), row["rate"], source, self.device, **v11_kw)
        return out

    def __call__(self, leaf):
        self.enter(-1 if leaf == "head" else int(leaf.split(".")[1]))
        if leaf in self.kept:
            return self.kept[leaf]
        out = self.render(leaf)
        if ".experts." not in leaf:
            self.kept[leaf] = out
            [self.files.finished(f, leaf) for f in {self.files.file[leaf, name] for name in out}]
            for layer in self.span[self.span.index(self.now) + 1:][:1]:  # The experts of this layer are finished. Use the time of its attention.
                if 2 * self.files.left() <= self.upload:
                    self.open(layer)
        return out

    def cells(self, layer):
        """``({leaf: its admitted formats}, {file with such a cell: digest})``. Each file was read and hashed in this job, also one that no token
        needed. Each source that a delta used was finite. The layer is finished, so its dense deltas leave the device now."""
        import torch
        flags = self.finite.get(layer, {})
        bad = [x for x, ok in zip(flags, torch.stack([*flags.values()]).tolist()) if not ok] if flags else []
        need(not bad, f"nonfinite FP32 source of {len(bad)} leaves: {bad[:4]}")
        self.finite.pop(layer, None)  # Only now: a second call after a failure must fail again.
        if layer == self.now:
            self.kept.clear()
        rows, at, *_ = self.index(layer)
        menu = {x: [f for f, r in v.items() if r["admitted"]] for x, v in rows.items()}
        self.open(layer).drain()
        return menu, {f: self.layers[layer].verified[f] for f in {at[x, f] for x, v in menu.items() for f in v}}

    def close(self):
        """End each reader, free the tensors of the files, and then close the source files that the readers used."""
        self.kept.clear(), self.indexes.close(), [files.close() for files in self.layers.values()]
        self.source.close()


class RenderB2:
    """B2 of each stored render: ``z = sum_t <dy_t, dW x_t>`` of one row and probe in FP32 products, then ``sum z^2 / (2 P)``.

    ``visits`` counts the rows that reached a leaf. ``contributing`` counts the pairs of row and probe with a nonzero cotangent.
    ``made`` keeps the digest of each record, so ``b2`` can prove that the file on disk is the record of this process."""

    made = {}

    def __init__(self, deltas, rows, probes):
        self.deltas, self.rows, self.probes, self.z, self.visits, self.hits = deltas, rows, probes, {}, {}, {}

    def __call__(self, leaf, probe, x, dy, seq):
        import torch
        self.visits[leaf] = self.visits.get(leaf, 0) + (len(dy) if probe == 0 else 0)
        self.hits[leaf] = self.hits.get(leaf, 0) + (dy.float().square().sum(1) > 0).sum()
        x = x.float()
        for name, dw in self.deltas(leaf).items():
            per_row = sum((dy[:, c:c + BLOCK].float() * (x @ dw[c:c + BLOCK].T)).sum(-1, dtype=torch.float64) for c in range(0, len(dw), BLOCK))
            z = self.z.setdefault((leaf, name), torch.zeros((self.probes, self.rows), dtype=torch.float64, device=dy.device))
            z[probe].index_add_(0, seq, per_row)

    def take(self):
        """The record of the layer that the sweep finished. The scores of the head come with the last layer, because the sweep starts there."""
        import torch
        layers = {int(x.split(".")[1]) for x in self.visits if x != "head"}
        need(len(layers) == 1, f"one layer at a time: {layers}")
        layers = ([-1] if "head" in self.visits else []) + sorted(layers)
        got = dict(zip(self.z, torch.stack([z.square().sum() for z in self.z.values()]).tolist())) if self.z else {}
        hits = dict(zip(self.hits, torch.stack(list(self.hits.values())).tolist()))
        doc = dict(layers=layers, b2={}, contributing={}, visits={}, renders={})
        for menu, files in map(self.deltas.cells, layers):
            doc["renders"] |= files
            for leaf, formats in menu.items():
                n, c = self.visits.pop(leaf, 0), hits.get(leaf, 0)
                doc["visits"][leaf] = n
                need(n > 0 or ".experts." in leaf, f"{leaf}: a dense leaf or the head without a visit")
                mine = {f: got.pop((leaf, f)) for f in formats if (leaf, f) in got}
                # Only an expert that no token visited has a zero that nobody computed. A visited leaf has a sum for each cell, also if it is zero.
                need(set(mine) == set(formats) if n or c else not mine, f"{leaf}: {n} visits and {c} contributions, but sums of only {sorted(mine)}")
                doc["contributing"][leaf], doc["b2"][leaf] = c, {f: mine.get(f, 0.0) / (2 * self.probes) for f in formats}
                need(c > 0 or not any(mine.values()), f"{leaf}: a score without a contribution")
        need(not self.visits and not got, f"scores of leaves that the pool does not have: {[*self.visits, *got][:4]}")
        self.z, self.hits = {}, {}
        self.made[layers[-1]] = D.digest(doc)
        return doc | dict(sha256=self.made[layers[-1]])


def _b2_sweep(common, base, spec, experts):
    """The pinned sweep ``base`` for each part of B2. It compares each tensor of the digest list with its digest when the teacher reads it: the
    routed experts, the dense weights and scales, and the head. ``experts`` then holds the decoded matrices of the expert that it scores now. So
    the reverse reads, hashes, copies and decodes no expert two times."""
    class B2Sweep(base):
        def __init__(self, a, cfg, rows, digests, device, tokenizer=None):
            import torch
            super().__init__(a, cfg, rows, digests, device, tokenizer=tokenizer)
            need(self.dtype in (torch.bfloat16, torch.float32), f"{self.dtype} does not hold a BF16 expert")
            # The list has the source of each URTQ1 leaf, but not the gates, the norms and the indexer that the teacher also reads.
            plain, source = self.reader.check, _source_reader(common, a.model_dir, rows, spec)
            self.reader.check = lambda key, buf: (source.check if key in source.listed or ".ffn.experts." in key else plain)(key, buf)

        def head(self, observe, grams=None):
            super().head(observe, grams)
            observe.deltas.kept.clear()  # The 4.9 GiB of the head must not wait for the first expert of the last layer.

        def expert_stream(self, l, wanted):
            try:
                for e, gate_up, down in super().expert_stream(l, wanted):
                    experts.update(zip((f"layers.{l}.ffn.experts.{e}.{w}" for w in ("w1", "w3", "w2")), (*gate_up.chunk(2), down)))
                    yield e, gate_up, down
                    experts.clear()
            finally:
                experts.clear()
    return B2Sweep


@contextmanager
def _swapped(*changes):
    """Set each ``(object, name, value)``, and set the old values again at the end."""
    old = [(o, name, getattr(o, name)) for o, name, _ in changes]
    try:
        for change in changes:
            setattr(*change)
        yield
    finally:
        for change in old:
            setattr(*change)


def b2(spec, output, telemetry, device="cuda:0", request=Path("/scratch/request.json"), extra=()):
    """One part of a B2 shard: the pinned sweep, forward or one reverse cut, with the scores of this file."""
    start = time.perf_counter()
    D.check_b2_inputs(spec)
    D.sweep_method(spec["pins"], spec["b2"])
    common, sweep = _attach(spec)
    part, runtime, method, model = spec["part"], spec["runtime"], spec["pins"]["method"], _model(spec)
    # The facts of the release decision, from the bytes that this job opens, before any forward work.
    decision = D.read_dsv41_decision(**spec["decision"], wave="wave_inputs" in spec)
    plan, pool = D.open_pool(spec)
    facts = D.b2_facts(spec, plan, pool, D.generation(Path(spec["capture"]["root"]) / "GENERATION.json")["identity_sha256"], spec["b2"]["roster_sha256"])
    D.decided(decision["evidence"], facts)
    need([D.file_sha(model / n) for n in ("config.json", "model.safetensors.index.json")] == [facts[k] for k in ("config_sha256", "index_sha256")], "the model is not that of the decision")
    ram, ahead, pending = _b2_store_budgets(spec)
    argv = ["--model-dir", model, "--generation", Path(spec["capture"]["root"]) / "GENERATION.json", "--draw", Path(runtime["draws"]) / spec["b2"]["draw"], "--rows", "{}:{}".format(*part["rows"]), "--pool", request, "--out", output,
            "--device", device, "--seed", method["seed"], "--probes", method["probes"], "--ram-gib", ram, "--ahead-gib", ahead, "--pending-gib", pending, "--state", spec["state_dir"], *(("--engram", runtime["engram"]) if "engram" in runtime else ()), *extra]
    identity, experts, made = _b2_draw_identity(spec), {}, []
    changes = [(common, "draw_identity", identity), (sweep, "draw_identity", identity), (sweep, "Sweep", _b2_sweep(common, sweep.Sweep, spec, experts))]
    if part["layers"] is None:
        argv += ["--forward", f"0:{spec['layers']}", "--reverse-rows", part["rows"][1] - part["rows"][0]]
    else:
        lo, hi = part["layers"]
        argv += ["--handoff-sha256", spec["state"]["sha256"], "--reverse-layers", f"{lo}:{hi}"]
        span = [*([-1] if hi == spec["layers"] else []), *range(hi - 1, lo - 1, -1)]
        changes.append((sys.modules["dsv41_b2"], "PoolDeltas", lambda *args: made.append(PoolDeltas(*args, span, experts)) or made[-1]))
    RenderB2.made.clear()
    setup_s = time.perf_counter() - start
    try:
        with telemetry.span("compute"), _swapped(*changes):
            sweep.main(list(map(str, argv)))
    finally:
        experts.clear(), [deltas.close() for deltas in made]
    files = {}
    with telemetry.span("verify"):
        for path in sorted(output.iterdir()):
            raw = path.read_bytes()
            files[path.name] = bytes_sha256hex(raw)
            if path.name.startswith("b2_"):
                doc = D.parse_dsv41_json(raw, path.name)
                need((doc["rows"], doc["probes"], doc["contract"]) == (part["rows"], method["probes"], D.CONTRACT) and doc["b2"].pop("sha256") == D.digest(doc["b2"]) == RenderB2.made.get(int(path.stem[3:])), f"{path.name}: not the record that this job computed")
    name, = [f for f in files if f.startswith("sweep_")]
    doc, last = D.read(output / name), part["layers"] is not None and part["layers"][0] == 0
    need(last or doc.get("handoff"), "no state for the next part")
    if spec["host"]["model"] == "shared":
        D.check_shared(spec["pins"]["shared_source"], model)  # No shard was written while the job read it.
    sample = gpu_memory(spec, common, doc["peaks"]["cuda_reserved"], doc["peaks"]["rss"])
    D.write_dsv41_json(output / "part.json", dict(schema="dsv41.b2_part.v2", part=part, files=files, sweep=name, env=_dsv41_environment(), state=dict(sha256=None if last else doc["handoff"]["sha256"], dir=spec["state_dir"]),
                                            draw_disjoint_provenance=doc["identity"]["draw"]["disjoint_provenance"],
                                            timings=dict(setup_s=setup_s, compute_s=doc["loop_s"], tokens=doc["tokens"], peak_vram_bytes=sample["gpu_envelope_bytes"], units=1), **sample))


def main(argv):
    """In the container: run the operation of one request."""
    request, output = map(Path, argv)
    spec = D.read(request)
    telemetry = WorkerTelemetry(os.environ["PQ_TELEMETRY_DIR"])
    telemetry.host = os.environ["WSC_HOST"]
    telemetry.event("container_ready")
    try:
        dict(probe=probe, encode=encode, parity=parity, b2=b2)[spec["op"]](spec, output, telemetry)
    except BaseException:  # A failure ends the process at once: background readers and writers must not hold the GPU.
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    return 0
