"""Read pinned campaign inputs and write staged outputs."""
from contextlib import contextmanager
from pathlib import Path
import os
import re
import socket

from .contract_checks import strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_exact_v2 import Limits
from .pact_v2_binder import PinnedFile, WorkloadCaps, WorkloadSpec


# The Rust solver and residency mapping can open process descriptors (#5489).
SPARK_STAGES = {"solve", "replay", "capture-routes", "capture-hessians", "stage1", "wire-shard", "export-arm", "stage2", "stage4"}
SPARK_PLACEMENT = dict(placement="aarch64", flux_submit_args=["--requires=aarch64"],
                       allowed_hosts=["sparky", "sparklina"],
                       placement_reason="PrismaQuant #5489: the solver and residency mapping require a Spark.")


SPARK_HOST_FILE = Path("/run/prismaquant/flux-hostname")


def require_spark_host():
    host = socket.gethostname().partition(".")[0]
    if SPARK_HOST_FILE.exists():
        readonly_files([SPARK_HOST_FILE])
        physical = SPARK_HOST_FILE.read_text().strip().partition(".")[0]
    else:
        require(not any(p.exists() for p in (Path("/run/.containerenv"), Path("/.dockerenv"))),
                SPARK_PLACEMENT["placement_reason"] + " Mount the host hostname file read-only.")
        physical = host
    require(host != "dl380g10" and physical in SPARK_PLACEMENT["allowed_hosts"],
            SPARK_PLACEMENT["placement_reason"])


def campaign_json(raw):
    return strict_json_loads(raw, duplicate=lambda k: ValueError(f"duplicate field {k}"),
                             constant=lambda k: ValueError(f"invalid number {k}"))


def recorded_wave2c(recipe):
    # This digest covers every original input and both expected output digests.
    return recipe is not None and codec.sha256(recipe) == "49ea32527ed6e5430e93580fee481424d5167f516aecb3c0cc6cd2554427c545"


def recorded_wave2c_runtime(recipe):
    ref = recipe["price"]["runtime_contract"]
    return Path(ref["path"]).parents[3].name, ref["sha256"]


def pin(root, record):
    return PinnedFile(root / record["path"], record["sha256"])


def pinned_bytes(root, record):
    source = pin(root, record)
    raw = source.path.read_bytes()
    if bytes_sha256hex(raw) != source.sha256:
        raise ValueError(f"SHA-256 mismatch for {source.path}")
    return raw


def read_tensors(base, ref):
    from safetensors.torch import load

    return load(pinned_bytes(base, ref))


def read_pin(root, record):
    return campaign_json(pinned_bytes(root, record))


def campaign_case_inputs(spec, case, *, receipt, schedule, scope):
    return dict(receipt=receipt, expected_scope=scope, schedule=schedule, mode=scope["execution_mode"],
                goal=spec["goal"], limits=Limits(**spec["limits"]), backend=spec.get("backend", "python"),
                workload=WorkloadSpec(**case["workload"]), caps=WorkloadCaps(**case["caps"]),
                objective=case["objective"], max_loss_rel=case.get("max_loss_rel"))


def source_model_accounting(plan):
    fixed = plan.get("fixed_source_bytes")
    return dict(total_unique_params=plan.get("total_unique_params"),
                unquantizable_unique_params=plan.get("unquantizable_unique_params"),
                fixed_source_bytes_total=sum(fixed.values()) if isinstance(fixed, dict) and all(
                    type(n) is int and n >= 0 for n in fixed.values()) else None)


def write(root, name, raw):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as dest:
        dest.write(raw)
    return {"path": str(name), "sha256": bytes_sha256hex(raw), "byte_count": len(raw)}


def captured_trace(plan, spec, base):
    """Authenticate the capture inputs before a consumer opens the route tensor."""
    require("route_capture" in spec and "routing_traces" in spec, "missing route capture receipt or trace")
    capture = read_pin(base, spec["route_capture"])
    inputs = capture["inputs"]
    for key in ("topology", "plan_inputs", "source_files", "fit_ids", "gate_ids"):
        require(inputs[key]["sha256"] == spec[key]["sha256"], f"route capture has different {key}")
    planned = (plan.get("environment") or {}).get("capture", {}).get("image")
    environment = spec.get("environment", {}).get("capture", {}).get("image")
    image = spec.get("capture_image", environment or planned)
    require(isinstance(image, str) and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image)
            and planned in (None, image) and environment in (None, image) and inputs["image"] == image,
            "route capture has different capture image")
    trace = spec["routing_traces"]
    require(capture["routing_traces"]["sha256"] == trace["sha256"], "route capture has different trace")
    return trace


def campaign_fit_draw(plan, spec, base):
    """Bind both the token population and its window boundaries to the producing checkpoint."""
    import torch
    from tessera.export import HESSIAN_IDENTITY
    from .digests import is_sha256hex
    from .tensor_digests import token_ids_int32_sha256

    calibration = read_pin(base, spec["calibration"])
    require(set(HESSIAN_IDENTITY) <= calibration.keys() and calibration.pop("hessian_role", "fit") == "fit",
            "missing Hessian calibration identity or conflicting hessian_role")
    fit = read_tensors(base, spec["fit_ids"])["input_ids"]
    require(fit.ndim == 2 and fit.numel() and fit.dtype in (torch.int32, torch.int64)
            and is_sha256hex(calibration["text_sha256"]) and type(calibration["fit_tokens"]) is int
            and calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit)
            and calibration["fit_tokens"] == fit.numel(), "Hessian calibration differs from fit IDs")
    bindings = dict(seqlen=fit.shape[1], fit_shape=list(fit.shape), fit_ids_file_sha256=spec["fit_ids"]["sha256"],
                    source_files_sha256=spec["source_files"]["sha256"], config_sha256=plan["config_sha256"],
                    index_sha256=plan["index_sha256"])
    if plan["stacks"]:
        bindings.update(route_capture_sha256=spec["route_capture"]["sha256"],
                        routing_traces_sha256=spec["routing_traces"]["sha256"])
    require(all(k not in calibration or calibration[k] == v for k, v in bindings.items()),
            "Hessian calibration conflicts with campaign bindings")
    return fit, calibration | bindings


def require_hessian_source(plan, expected, actual):
    require(expected.items() <= actual.items() and actual.get("config.json") == plan["config_sha256"]
            and actual.get(INDEX) == plan["index_sha256"]
            and {k for k in actual if k.endswith(".safetensors")} == set(expected),
            "Hessian checkpoint differs from pinned source files")


def _placement_layout(distinct, adjacent_repeat):
    if distinct == 1:
        return "uniform"
    return "blocked" if adjacent_repeat else "alternating"


def placement_layout(families):
    return _placement_layout(len(set(families)), any(a == b for a, b in zip(families, families[1:])))


def fit_placements(layouts, held_counts=None, *, counts=lambda case: case):
    return [case for layout in ("blocked", "uniform") for case in layouts[layout]
            if held_counts is None or counts(case) in held_counts]


def placement_feasible(menus, *, counts=None):
    families = sorted(set().union(*menus))
    if len(families) <= 1:
        return bool(menus)

    # Before the trace, count families across every block without assuming adjacency.
    target = tuple(counts.get(family, 0) for family in families) if counts is not None else None
    states = {((0,) * len(families), -1, False)}
    for menu in menus:
        indices = [families.index(fmt) for fmt in menu]
        states = {(used[:i] + (used[i] + 1,) + used[i + 1:],
                   i if target else -1, bool(target) and (repeat or last == i))
                  for used, last, repeat in states for i in indices if target is None or used[i] < target[i]}
    if target is None:
        return any(1 < max(used) <= (len(menus) + 1) // 2 for used, _, _ in states)
    return {repeat for used, _, repeat in states if used == target} == {False, True}


def campaign_label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"invalid campaign label {value!r}")
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def measured_environment(plan, spec, lane, *, capture_only=False):
    """Check the launcher image and installed packages before loading the model."""
    import os
    from importlib.metadata import version

    if plan.get("environment") is None:
        return
    pins = spec["environment"]
    for key in (("capture",) if capture_only else plan["environment"]):
        expected = plan["environment"][key]
        require(expected.get("image") in (None, pins[key]["image"])
                and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pins[key]["image"] or "")
                and expected.get("packages", {}) == pins[key].get("packages", {}), f"unbound {key} environment")
    active = pins[lane]
    require(spec["image"] == active["image"] and spec["image"].endswith("@" + os.environ.get("PACT_IMAGE_DIGEST", "")),
            "launcher image differs from campaign")
    for package, wanted in active.get("packages", {}).items():
        require(version(package) == wanted, f"different {package} in {lane} image")


def pinned_campaign_contract(raw):
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin

    require_exact_tessera_runtime_pin(load_tessera_serving_runtime_pin(), installed_contract_sha256=bytes_sha256hex(raw))
    return campaign_json(raw)


def evidence_admitted_cells(contract, *, table=None):
    from .tessera_runtime_contract import RuntimeContractSnapshot, cell_evidence_admits

    if table is None:
        table = RuntimeContractSnapshot.from_bytes(codec.encoded(dict(contract)), "PACT runtime contract").eligibility
    admitted = {cell.id for cell in table.cells if cell.qualification == "device_qualified"
                and cell.requires_plugin == "tessera" and cell_evidence_admits(cell)[0]}
    return [cell for cell in contract.get("lane_eligibility", {}).get("cells", []) if cell["id"] in admitted]


def serving_cell_code(cells):
    from .lane_eligibility import parse_runtime_code

    codes = {parse_runtime_code(cell["runtime"], cell["id"]) for cell in cells}
    require(len(codes) == 1, "qualified cells disagree on Tessera serving code")
    for cell in cells:
        for flag in cell["requires_serve_flags"]:
            name, _, modes = flag.partition("=")
            require(name == "TESSERA_SERVE_MODE" and "resident" in modes.split("|"),
                    "qualified cell requires different serving flags")
    return codes.pop()


def require_campaign_runtime(commit, digest, source, image_digest, *, image=None, contract_raw=None,
                             recorded_runtime=None, require_installed=False):
    from .tessera_runtime_contract import RuntimeContractSnapshot, installed_runtime_snapshot
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    snapshot = (installed_runtime_snapshot() if contract_raw is None
                else RuntimeContractSnapshot.from_bytes(contract_raw, "PACT runtime contract"))
    if recorded_runtime is None:
        if require_installed:
            require_pinned_tessera_runtime()
        pinned_commit = snapshot.require_exact_pin().commit
    else:
        pinned_commit, pinned_digest = recorded_runtime
        require(snapshot.sha256 == pinned_digest, "different recorded runtime contract")
        if require_installed:
            require(installed_runtime_snapshot().sha256 == pinned_digest, "installed runtime contract differs")
    require(digest == snapshot.sha256, "measured runtime contract differs from the pinned contract")
    table = snapshot.eligibility
    contract = campaign_json(snapshot.raw)
    cells = evidence_admitted_cells(contract, table=table)
    if image is None:
        images = {c["runtime"]["image"] for c in cells if c["runtime"]["image"].endswith("@" + image_digest)}
        require(len(images) == 1, "measured image does not identify one qualified Tessera image")
        image = images.pop()
    require(image.endswith("@" + image_digest), "measured runtime image differs from the priced image")
    matched = [c for c in cells if c["runtime"]["image"] == image]
    require(matched, "serving image has no qualified Tessera cell")
    cell_commit, cell_source = serving_cell_code(matched)
    require((commit, source or "") == (cell_commit or pinned_commit, cell_source),
            "measured Tessera serving code differs from the qualified cells")
    return table, cells, contract, image


def require_plan_serving_image(plan, image, *, contract=None):
    architectures = plan.get("architectures")
    require(isinstance(architectures, list) and architectures
            and all(isinstance(name, str) and name.strip() for name in architectures),
            "campaign plan requires a non-empty architectures list")
    pinned = ((plan.get("environment") or {}).get("serving") or {}).get("image")
    require(pinned in (None, image), "serving image differs from the campaign plan")
    qualified_image(plan, image, contract=contract)


def qualified_image(plan, image, *, contract=None):
    from tessera.export_serving import construction_entry
    from .tessera_runtime_contract import contract_path

    if contract is None:
        contract = pinned_campaign_contract(contract_path().read_bytes())
    entries = [entry for arch in plan["architectures"] if (entry := construction_entry([arch], contract))]
    mismatch = "serving image differs from the construction census"
    require(entries, mismatch)
    census, *aliases = entries
    require(all(entry == census | {"architecture": entry["architecture"]} for entry in aliases), mismatch)
    admitted = evidence_admitted_cells(contract)
    cells = [cell for cell in admitted if cell["runtime"]["image"] == image]
    require(cells, "serving image has no qualified Tessera cell")
    source = census["runtime"]
    image_id = source.get("image_id")
    if source["image"] == image or (image_id and image.endswith("@" + image_id)):
        return cells
    vllm, build = source.get("vllm"), source.get("kernel_build")
    matching = [cell for cell in admitted if vllm and cell["runtime"].get("vllm") == vllm
                and (build is None or cell["runtime"].get("kernel_build") == build)]
    declared = cells[0]["runtime"].get("kernel_build")
    require(len(matching) == len(cells) and all(c["runtime"]["image"] == image for c in matching)
            and isinstance(declared, str) and declared.strip()
            and all(c["runtime"].get("kernel_build") == declared for c in matching), mismatch)
    return cells


def wire_roles(record):
    """A checkpoint tensor has one wire record or an ordered list of sliced records."""
    return record if isinstance(record, list) else [record]


def role_digest(digests):
    return digests[0] if len(digests) == 1 else codec.sha256(digests)


def catalog_record(catalog, fmt, unit):
    from .activation_operators import weight_format

    # Recorded Wave 2C units share weight wires across activation contracts.
    return catalog[fmt if fmt in catalog else weight_format(fmt)][unit]


@contextmanager
def pinned_snapshot(source, sha256, label, directory):
    """Copy into private scratch so a pathname reader consumes exactly the verified bytes."""
    from shutil import copyfileobj
    from tempfile import TemporaryDirectory
    from .digests import file_sha256hex

    with TemporaryDirectory(prefix="pact-read-", dir=directory) as private:
        path = Path(private) / "snapshot"
        with open(source, "rb") as src, path.open("xb") as dst:
            copyfileobj(src, dst, length=1 << 20)
        require(file_sha256hex(path) == sha256, f"{label} digest differs for {source}")
        yield path


INDEX = "model.safetensors.index.json"


def readonly_files(paths):
    for path in paths:
        require(path.is_file() and not path.is_symlink() and os.statvfs(path).f_flag & os.ST_RDONLY,
                f"loader requires a regular read-only mount: {path}")


def loader_inventory(checkpoint, *, snapshot=None, readonly=False):
    from tessera.checkpoint_identity import source_inventory
    shards = {p.name for p in checkpoint.glob("*.safetensors")}
    if readonly:
        readonly_files(checkpoint/n for n in shards | {"config.json"})
        if (checkpoint/INDEX).exists():
            readonly_files([checkpoint/INDEX])
            declared = campaign_json((checkpoint/INDEX).read_bytes())["weight_map"]
            require(set(declared.values()) == shards, "read-only shard inventory differs from the checkpoint index")
    mapping = source_inventory(checkpoint, snapshot=snapshot)
    require(set(mapping.values()) == shards, "safetensors loader inventory differs from the checkpoint index")
    return mapping


def bind_source(plan, source, expected_files):
    require(source["files"] == expected_files and source["config_sha256"] == plan["config_sha256"]
            and source["auxiliary_sha256"].get("model.safetensors.index.json") == plan["index_sha256"], "original body source identity differs")


def runtime_reply(request, execute):
    digest = codec.sha256(request)
    return dict(request_sha256=digest, result=execute())


def runtime_result(request_sha256, reply):
    require(isinstance(reply, dict) and reply.keys() == {"request_sha256", "result"}
            and reply["request_sha256"] == request_sha256, "reply belongs to a different runtime request")
    return reply["result"]


def runtime_command(argv, inputs):
    """Bind the reply on the adapter's stdout to the exact command and inputs."""
    import subprocess
    import sys

    raw = codec.encoded(dict(argv=argv, inputs=inputs))
    result = subprocess.run([sys.executable, *argv], input=raw, stdout=subprocess.PIPE)
    require(result.returncode == 0, f"{' '.join(argv)} exited {result.returncode}")
    return runtime_result(bytes_sha256hex(raw), campaign_json(result.stdout))


def serve_runtime_request(handler):
    import sys

    request = campaign_json(sys.stdin.buffer.read())
    require(request["argv"] == ["-m", sys.modules["__main__"].__spec__.name, *sys.argv[1:]], "wrong runtime command")
    # Preserve stdout for the reply. Model and native-library logs go to stderr.
    with os.fdopen(os.dup(1), "wb") as reply:
        os.dup2(2, 1)
        reply.write(codec.encoded(runtime_reply(request, lambda: handler(request["inputs"]))))
