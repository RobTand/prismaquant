"""Read pinned campaign inputs and write staged outputs."""
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import errno
from math import isfinite
import os
import re
import socket
import stat
import sys

from .wire_producer_contract import WIRE_GPU_ARCH, require_wire_serving_image, wire_producer_images
from .commingling_receipt import exact_receipt_json
from .contract_checks import exact_json_equals, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_digest_sha256hex, is_sha256hex, IncrementalSha256
from .on_policy_prompts import SPLITS
from .on_policy_verify import SPEC_KEYS, UNREAD, TraceDisjointnessError, verify_disjoint
from .tokenizer_files import build_tokenizer_identity
from .pact_embedding import embedding_entries, recipe_states_format
from .pact_wire_catalog import Wave2CRecords, catalog_record, catalog_roles, role_digest, wire_roles
from .pact_exact_v2 import Limits
from .fleet_defaults import BUILTIN_FLEET
from .pact_v2_binder import BalancedSelectionPolicy, PinnedFile, WorkloadCaps, WorkloadSpec
from .tessera_runtime_contract import evidence_admitted_cells, qualified_image


RESOURCE_EXIT = 3


def resource_refusal(error):
    return isinstance(error, MemoryError) or getattr(error, "errno", None) in (errno.ENOMEM, errno.ENOSPC, errno.EDQUOT)


# Residency mapping and GPU/serving stages require a Spark (#5489); CPU-only solve and export-arm run on x86_64 too.
SPARK_STAGES = {"replay", "capture-routes", "capture-hessians", "capture-mtp-hessians", "stage1", "wire-mtp", "stage2", "stage4"}
SPARK_PLACEMENT = dict(placement="aarch64", flux_submit_args=["--requires=aarch64"],
                       allowed_hosts=list(BUILTIN_FLEET.names("serving")),
                       placement_reason="PrismaQuant #5489: the solver and residency mapping require a Spark.")
X86_PLACEMENT = dict(placement="x86_64", flux_submit_args=["--requires=x86_64"],
                     placement_reason="PrismaQuant #5774: the CPU exporter reads the body on the storage host's local pool.")


WIRE_PLACEMENT = {"aarch64-cuda": SPARK_PLACEMENT,
                  "x86_64-rocm": dict(placement="host:celestia", flux_submit_args=["--requires=host:celestia"],
                                      allowed_hosts=list(BUILTIN_FLEET.names("encode", platform="x86_64-rocm")),
                                      placement_reason="wire-shard requires the gfx1201 producer")}


#: The one measured role of each GPU stage, by its DAG name and by its worker operation.
HOST_ROLE = {"capture-routes": "capture", "capture": "capture", "capture-hessians": "capture", "capture-mtp": "capture",
             "capture-mtp-hessians": "capture", "stage1": "probe", "wire": "encode", "wire-shard": "encode",
             "wire-mtp": "encode", "wire-embedding": "encode", "export-arm": "encode", "export-stage4": "encode",
             "measure": "timing", "stage2": "timing", "stage4": "serving"}


def host_fleet(base, refs, *, documents=None):
    """The built-in hosts, plus the measured hosts of one or more pinned documents whose evidence is present.

    Each document is one generation. Append a document to add a host: an attempt pins only the document of its own
    host, so earlier attempts stay valid. ``documents`` receives the pin of each added host.
    """
    fleet = BUILTIN_FLEET
    for ref in [] if refs is None else refs if isinstance(refs, list) else [refs]:
        known, fleet = fleet, fleet.extended(read_pin(base, ref))
        for host in fleet.hosts[len(known.hosts):]:
            root = pin(base, ref).path.parent.resolve()
            for role, held in host.qualifications.items():
                require((root / held.evidence["path"]).resolve().is_relative_to(root),
                        f"{host.host} {role}: the evidence is outside the directory of its document")
                host.attest(role, read_pin(root, held.evidence))
            if documents is not None:
                documents[host.host] = ref
    return fleet


def effective_image(plan, spec, operation, platform=None, *, base=Path("/")):
    """The one container image of an operation, after every job override. Its launch and its host check both use this.

    Only ``wire-shard`` runs a producer image. ``wire-mtp`` and the other encoders run the serving image, and an audited
    environment override (#6184) replaces that image. A plan without an environment leaves the image to the job.
    """
    if plan.get("environment") is None:
        return spec.get("image")
    pins = read_pin(base, spec["environment"]) if "environment" in spec else plan["environment"]
    if platform and operation in ("wire", "wire-shard") and pins.get("producers"):
        return pins["producers"].get(platform)
    return (pins.get("capture" if HOST_ROLE[operation] in ("capture", "probe") else "serving") or {}).get("image")


def host_needs(plan, spec, operation, platform="aarch64-cuda", *, base=Path("/")):
    """The image and kernel that an operation runs. A new host must be measured with exactly these."""
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    return dict(image=effective_image(plan, spec, operation, platform, base=base), kernel=campaign_experts(plan)[0]
                if HOST_ROLE[operation] in ("capture", "probe") else load_tessera_serving_runtime_pin().contract_sha256)


def admitted_host(plan, spec, operation, *, base=Path("/"), platform=None):
    """The added host of this attempt, checked with the final image of its operation. None for a built-in host.

    ``qualified_host`` names it. A standalone job file can omit that name if its document holds one host.
    """
    if "host_eligibility" not in spec:
        return None
    added = [h for h in host_fleet(base, spec["host_eligibility"]).hosts if h.host not in BUILTIN_FLEET]
    name = spec.get("qualified_host", added[0].host if len(added) == 1 else None)
    host, = [h for h in added if h.host == name] or [None]
    role = HOST_ROLE[operation]
    require(host is not None, f"{name} is not qualified for {role}: its document does not hold it")
    # Only a wire shard has a producer image for each platform. Every other encoder runs the AArch64 serving image.
    platform = platform or ("aarch64-cuda" if role == "encode" and operation not in ("wire", "wire-shard") else host.platform)
    reason = f"its platform is {host.platform}" if host.platform != platform else host.refusal(
        role, **host_needs(plan, spec, operation, platform, base=base))
    require(reason is None, f"{name} is not qualified for {role} on {platform}: {reason}")
    return host


SPARK_HOST_FILE = Path("/run/prismaquant/flux-hostname")


def host_eligibility_file(role, sha256):
    """The container path of the eligibility document. The launcher's mount states the admitted role and the digest."""
    return SPARK_HOST_FILE.with_name(f"eligible-{role}-{sha256}.json")


def container_operation():
    """The operation of this container, from the command that ``pact_container_stage`` checked. Other processes have none.

    The launcher adds ``-B`` to some stages. Three stages start one more process for the serving runtime.
    """
    argv = sys.orig_argv[1:]
    argv = argv[1:] if argv[:1] == ["-B"] else argv
    if len(argv) == 5 and argv[0] == "-m" and argv[1] == "prismaquant.pact_campaign":
        return argv[2]
    if len(argv) == 3 and argv[2] in ("capture-routes", "stage2", "stage4"):
        from importlib import import_module
        if argv[:2] == import_module(".pact_campaign", __package__).MEASURE_COMMAND:
            return argv[2]
    return None


CONTAINER_MARKERS = (Path("/run/.containerenv"), Path("/.dockerenv"))


def in_container():
    return any(p.exists() for p in CONTAINER_MARKERS)


def container_stage():
    """A marker or a launcher image digest makes a container stage; either alone then fails a container check."""
    return in_container() or "PACT_IMAGE_DIGEST" in os.environ


def require_body_view(fields, base):
    """A host body view holds exactly the pinned mounts: regular files, no symlinks, the same inodes."""
    mounts = pin(base, fields["checkpoint_mounts"])
    table = read_pin(base, fields["checkpoint_mounts"])
    view = Path(fields["body_source"])
    require(view.is_absolute() and view.resolve() == view and stat.S_ISDIR(view.lstat().st_mode)
            and {p.name for p in view.iterdir()} == table.keys(), "body_source is not the body-view of checkpoint_mounts")
    for name, entry in table.items():
        held, source = (view / name).lstat(), (mounts.path.parent / entry["source"]).resolve(strict=True).stat()
        require(Path(name).name == name and stat.S_ISREG(held.st_mode)
                and (held.st_dev, held.st_ino) == (source.st_dev, source.st_ino),
                f"body_source is not the body-view of checkpoint_mounts at {name}")


def require_spark_host(operation=None):
    require_worker_host(SPARK_PLACEMENT, operation=operation)


def require_wire_host(platform, operation="wire-shard"):
    """Admit a wire producer by its platform. An added platform has no built-in host."""
    require_worker_host(WIRE_PLACEMENT.get(platform, dict(
        allowed_hosts=[], placement_reason=f"wire-shard requires a qualified {platform} producer")),
        operation=operation, platform=platform)


def _mounted_qualification(host, operation, platforms):
    """Whether the one mounted document admits an added host to exactly the role of the running operation."""
    operation = operation or container_operation()
    found = list(SPARK_HOST_FILE.parent.glob("eligible-*.json"))
    if operation not in HOST_ROLE or len(found) != 1:
        return False
    role, (path,) = HOST_ROLE[operation], found
    raw = path.read_bytes()
    if path != host_eligibility_file(role, bytes_sha256hex(raw)):  # Another role, or another document.
        return False
    readonly_files([path])
    known = {h.host: h for h in BUILTIN_FLEET.extended(campaign_json(raw)).hosts}.get(host)
    held = known and known.qualifications.get(role)
    image = os.environ.get("PACT_IMAGE_DIGEST")  # The launcher states the image that runs.
    return bool(held) and (role != "encode" or known.platform in platforms) and (
        image is None or held.image.rpartition("@")[2] == image)


def require_worker_host(placement, *, operation=None, platform=None):
    """Admit a built-in host by its placement, and an added host only by the role document that its launcher mounted."""
    host = socket.gethostname().partition(".")[0]
    if SPARK_HOST_FILE.exists():
        readonly_files([SPARK_HOST_FILE])
        physical = SPARK_HOST_FILE.read_text().strip().partition(".")[0]
    else:
        require(not in_container(), placement["placement_reason"] + " Mount the host hostname file read-only.")
        physical = host
    allowed = placement["allowed_hosts"]
    platforms = {platform} if platform else {h.platform for h in BUILTIN_FLEET.hosts if h.host in allowed}
    require(host != "dl380g10" and (physical in allowed or physical not in BUILTIN_FLEET and SPARK_HOST_FILE.exists()
                                    and _mounted_qualification(physical, operation, platforms)), placement["placement_reason"])


def campaign_json(raw):
    return strict_json_loads(raw, duplicate=lambda k: ValueError(f"duplicate field {k}"),
                             constant=lambda k: ValueError(f"invalid number {k}"))


def campaign_solve_json(raw, *, stage="solve"):
    """Retain decimal tokens only in the balanced policy of each solve case."""
    doc = campaign_json(raw)
    require(isinstance(doc, dict), "campaign spec must be a JSON object")
    if stage == "jobs" and doc["stage"] != "solve":
        return doc
    section = {"jobs": "measurement", "replay": "solve", "solved": "inputs", "solve": None}[stage]

    def cases(document):
        container = document[section] if section else document
        require(isinstance(container, dict) and isinstance(container.get("cases", {}), dict),
                f"{section or 'solve spec'} must be an object whose cases are an object")
        return container.get("cases", {})

    rows = cases(doc)
    fields = [(name, key) for name, case in rows.items()
              if isinstance(case, dict) and isinstance(policy := case.get("balanced_selection"), dict)
              for key, value in policy.items() if isinstance(value, float)]
    if fields:
        exact = cases(exact_receipt_json(raw))
        for name, key in fields:
            rows[name]["balanced_selection"][key] = str(exact[name]["balanced_selection"][key])
    return doc


def recorded_wave2c(recipe):
    # This digest covers every original input and both expected output digests.
    return recipe is not None and codec.sha256(recipe) == "49ea32527ed6e5430e93580fee481424d5167f516aecb3c0cc6cd2554427c545"


def recorded_wave2c_runtime(recipe):
    ref = recipe["price"]["runtime_contract"]
    return Path(ref["path"]).parents[3].name, ref["sha256"]


def pin(root, record):
    return PinnedFile(root / record["path"], record["sha256"])


# Stage 4 teacher reference modes. A plan, a Stage 4 measurement or an arm may name one; resident_vllm is the default.
TEACHER_REFERENCE_MODES = ("resident_vllm", "streamed_native")


# An internal pin names no digest: a regular file, or one of the recorded size. Release readers never take one.
INTERNAL_PIN_KEYS = ({"path"}, {"path", "size"})


@contextmanager
def _internal_pin(root, record, *, link_source=None):
    """Hold one regular file generation through the caller's read.

    A relative path stays below ``root``; a controller writes absolute paths. No component below ``root``, and no
    component of an absolute path, is ``..`` or a symlink. The file must be regular and of the recorded size.
    """
    name = record.get("path") if isinstance(record, Mapping) else None
    require(isinstance(name, str) and record.keys() in INTERNAL_PIN_KEYS and type(record.get("size", 0)) is int
            and "\0" not in name and os.path.normpath(name) == name, f"invalid internal pin {record!r}")
    relative = not os.path.isabs(name)
    parts = Path(name).parts[0 if relative else 1:]
    require(parts and ".." not in parts, f"invalid internal pin {record!r}")
    path = Path(root) / name
    directory = os.open(root if relative else "/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            directory, parent = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory), directory
            os.close(parent)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise
        raise ValueError(f"internal pin must be a regular file without a symlink component: {path}") from exc
    finally:
        os.close(directory)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or record.get("size", info.st_size) != info.st_size:
        os.close(fd)
        raise ValueError(f"internal pin must be a regular file of its recorded size: {path}")
    with os.fdopen(fd, "rb") as stream:
        yield path, stream, info.st_size
        # Two publishers can link the same digest-checked wire. Creating an alias changes only ctime.
        for current in (os.fstat(fd), path.lstat()):
            require(os.path.samestat(info, current) and current.st_size == info.st_size
                    and current.st_mtime_ns == info.st_mtime_ns and (current.st_ctime_ns == info.st_ctime_ns
                    or link_source is not None and os.path.samestat(info, link_source.lstat())),
                    f"file changed during read at {path}")


def verify_pin(root, record):
    """Return the path of an internal pin after its path, type and size checks."""
    with _internal_pin(root, record) as (path, _, _):
        return path


def pinned_bytes(root, record, *, allow_size_only=False):
    """Read the bytes of a digest pin and hash them.

    Only an internal stage that names the field passes ``allow_size_only``; it then also reads an internal pin.
    """
    if not isinstance(record, Mapping) or "sha256" not in record:
        require(allow_size_only, f"pin names no SHA-256 digest: {record!r}")
        with _internal_pin(root, record) as (path, stream, size):
            raw = stream.read(size + 1)
            require(len(raw) == size, f"file changed during read at {path}")
            return raw
    source = pin(root, record)
    raw = source.path.read_bytes()
    if bytes_sha256hex(raw) != source.sha256:
        raise ValueError(f"SHA-256 mismatch for {source.path}")
    return raw


def read_tensors(base, ref, *, allow_size_only=False):
    from safetensors.torch import load

    return load(pinned_bytes(base, ref, allow_size_only=allow_size_only))


def stage2_split(layout):
    return "gate" if layout == "alternating" else "fit"


class Stage2TokenWindows:
    """Check full token rows and measured phase windows across Stage 2 splits."""

    @classmethod
    def from_pins(cls, base, refs):
        from .tensor_digests import token_ids_int32_sha256

        return cls({split: read_tensors(base, ref).get("input_ids") for split, ref in refs.items()},
                   token_ids_int32_sha256)

    def __init__(self, populations, token_digest):
        self.token_digest = token_digest
        self.populations = {}
        self.coordinates, self.shapes, self.windows = {}, {}, {}
        for split, ids in populations.items():
            require(ids is not None and ids.ndim == 2 and ids.numel()
                    and not ids.is_floating_point() and not ids.is_complex(), f"invalid token window in {split}")
            ids = ids.long()
            require(ids.min().item() >= 0 and ids.max().item() < 2**31, f"invalid token window in {split}")
            self.populations[split] = ids
            self.windows[split] = {
                token_digest([row]): f"full row window {i}, context_length={ids.shape[1]}"
                for i, row in enumerate(ids)
            }
        require(self.windows["fit"].keys().isdisjoint(self.windows["gate"]), "fit and gate token windows overlap")

    def add(self, split, phases):
        if split in self.coordinates:
            require(exact_json_equals(self.coordinates[split], phases), "ordered phase coordinates differ")
            return self.shapes[split]
        ids = self.populations[split]
        opposite = "gate" if split == "fit" else "fit"
        shapes, measured = {}, {}
        require(isinstance(phases, Mapping) and phases, f"invalid phase coordinates in {split}")
        for phase, coords in phases.items():
            where = f"{split} phase {phase!r}"
            require(isinstance(coords, Mapping) and {"windows", "context_length"} <= coords.keys(),
                    f"invalid phase coordinates in {where}")
            windows, length = coords["windows"], coords["context_length"]
            require(isinstance(windows, (list, tuple)) and windows
                    and all(type(i) is int and 0 <= i < len(ids) for i in windows)
                    and type(length) is int and 0 < length <= ids.shape[1], f"invalid phase coordinates in {where}")
            shapes[phase] = dict(M=len(windows) * length, batch_size=len(windows), context_length=length)
            for i in windows:
                digest = self.token_digest([ids[i, :length]])
                location = f"phase {phase!r}, window {i}, context_length={length}"
                if digest in self.windows[opposite]:
                    raise ValueError(f"fit and gate measured token windows overlap: {split} {location} matches "
                                     f"{opposite} {self.windows[opposite][digest]}")
                measured[digest] = location
        require(self.shapes.get(opposite, shapes) == shapes, "phase coordinates differ")
        self.coordinates[split], self.shapes[split] = phases, shapes
        self.windows[split].update(measured)
        return shapes


def read_pin(root, record, *, allow_size_only=False):
    return campaign_json(pinned_bytes(root, record, allow_size_only=allow_size_only))


def source_model_config(plan, *, source=None):
    config = read_pin(Path(plan["model"]) if source is None else source, dict(path="config.json", sha256=plan["config_sha256"]))
    config.pop("quantization_config", None)
    return config


def campaign_case_inputs(spec, case, *, receipt, schedule, scope, replay_cache=None):
    from .pact_campaign_roles import format_lane

    policy = case.get("balanced_selection")
    require(policy is None or isinstance(policy, Mapping), "balanced_selection must be a mapping")
    if policy is not None:
        policy = BalancedSelectionPolicy(**{k: str(v) if isinstance(v, float) else v for k, v in policy.items()})
    mode = (scope["execution_mode"] if replay_cache is None else
            replay_cache.verify(receipt, schedule, scope).scope.execution_mode)
    return dict(receipt=receipt, expected_scope=scope, schedule=schedule, mode=mode,
                **({"replay_cache": replay_cache} if replay_cache is not None else {}),
                goal=spec["goal"], limits=Limits(**spec["limits"]),
                **({"backend": spec["backend"]} if "backend" in spec else {}),
                workload=WorkloadSpec(**case["workload"]), caps=WorkloadCaps(**case["caps"]),
                objective=case["objective"], max_loss_rel=case.get("max_loss_rel"), format_check=format_lane,
                **({"balanced_selection": policy} if policy is not None else {}))


def checkpoint_reference_paths(model, config):
    """The checkpoint-relative reference implementation and prompt-encoder files that the profile names."""
    from .prompt_encoder import checkpoint_reference_impl_files, resolve_tokenizer_extra_paths

    return (*checkpoint_reference_impl_files(model, config), *resolve_tokenizer_extra_paths(model))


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


def require_wire_image(plan, spec, wired, label="MTP"):
    """Sidecar wires use the plan image even when export uses an audited upgrade."""
    image = plan_serving_image(plan) or plan_serving_image(spec) or spec.get("image")
    require(wired.get("environment") == at_plan_serving_image(plan, spec.get("environment"))
            and isinstance(image, str) and image and wired.get("image") == image,
            f"{label} wires and export-arm differ on environment")


def read_wire_receipt(plan, spec, base, key, label, *extra):
    ref = spec[key]
    shard = read_pin(base, ref)
    wired = shard["inputs"]
    for field in ("plan_inputs", "topology", "source_files", *extra):
        expected = spec[field].get("sha256") if isinstance(spec.get(field), dict) else None
        actual = wired[field].get("sha256") if isinstance(wired.get(field), dict) else None
        require(expected and expected == actual, f"{label} wires and export-arm differ on {field}")
    if key == "mtp_wires" or plan.get("environment") or any({"image", "environment"} & doc.keys() for doc in (spec, wired)):
        require_wire_image(plan, spec, wired, label)
    return pin(base, ref).path.resolve().parent, shard


def owns_lookup(topology, shard):
    return shard["block"] == topology["blocks"][0]["module"] and shard["start"] == 0


def embedding_catalog(plan, spec, base):
    emb = plan.get("embedding")
    require(emb, "unexpected embedding_wire without a planned embedding")
    root, shard = read_wire_receipt(plan, spec, base, "embedding_wire", "embedding")
    owner, entries, catalog = emb["owner"], embedding_entries(emb), shard["catalog"]
    require(catalog.keys() == entries.keys() and all(group.keys() == {owner} for group in catalog.values()),
            "embedding wire differs from planned owner or format")
    for fmt, entry in entries.items():
        row = catalog[fmt][owner]
        require(isinstance(row, dict) and row["identity"]["unit"] == owner and row["identity"]["calibration"] is None
                and row["identity"]["source"]["shape"] == emb["shape"]
                and recipe_states_format(row["identity"]["recipe"], entry, fmt), "embedding wire identity differs from plan")
        name = row["rel_path"]
        require(Path(name).name == name == row["file"] and stat.S_ISREG((root / name).lstat().st_mode),
                "embedding wire must be a regular file in its shard directory")
    return root, catalog


def _capture_identity(plan):
    """Inputs to the BF16 teacher, independent of the formats and serving runtime."""
    fields = ("model", "config_sha256", "index_sha256", "profile", "architectures", "model_type",
              "shared_files", "total_unique_params", "stacks")
    require(isinstance(plan, dict) and isinstance(plan.get("stacks"), dict) and plan["stacks"],
            "missing routed stacks")
    env = plan.get("environment")
    require(env is None or isinstance(env, dict), "invalid environment")
    capture = env.get("capture") if env is not None else None
    return dict({key: plan[key] for key in fields}, experts=campaign_experts(plan), capture=capture)


def _routed_blocks(base, ref, stacks):
    topology = read_pin(base, ref)
    require(isinstance(topology, dict) and isinstance(topology.get("blocks"), list), "missing blocks")
    routed = {}
    for block in topology["blocks"]:
        if isinstance(block, dict) and (module := block.get("module")) in stacks:
            require(module not in routed, "duplicate routed block")
            routed[module] = block.get("layer_index"), block["members"]
    require(routed.keys() == stacks.keys(), "incomplete routed blocks")
    return routed


def _route_plan_dirs(plan, spec, base, inputs):
    for key in ("plan_inputs", "topology"):
        require(isinstance(inputs.get(key), dict) and is_sha256hex(inputs[key].get("sha256")),
                f"route capture has different {key}")
    if inputs["plan_inputs"]["sha256"] == spec["plan_inputs"]["sha256"]:
        require(inputs["topology"]["sha256"] == spec["topology"]["sha256"], "route capture has different topology")
        return set()

    root = pin(base, spec["route_capture"]).path.parent
    try:
        previous = read_pin(root, inputs["plan_inputs"])
        identity = _capture_identity(plan)
        require(exact_json_equals(_capture_identity(previous), identity), "different teacher")
        environment = inputs.get("environment")
        if identity["capture"] is not None or environment is not None:
            require(isinstance(environment, dict) and "capture" in environment
                    and exact_json_equals(environment["capture"], identity["capture"]),
                    "different capture environment")
        tokens = [p["tokenizer_sha256"] for p in (previous, plan) if "tokenizer_sha256" in p]
        require(all(map(is_sha256hex, tokens)) and len(set(tokens)) <= 1, "different tokenizer")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError("route capture has different plan_inputs") from error
    try:
        require(previous["topology_sha256"] == inputs["topology"]["sha256"]
                and plan["topology_sha256"] == spec["topology"]["sha256"], "different topology binding")
        prior = _routed_blocks(root, inputs["topology"], plan["stacks"])
        require(exact_json_equals(prior, _routed_blocks(base, spec["topology"], plan["stacks"])),
                "different routed blocks")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError("route capture has different topology") from error
    return {pin(root, inputs[key]).path.resolve().parent for key in ("plan_inputs", "topology")}


def route_capture_input_dirs(plan, spec, base, *, verified=None):
    """Authenticate the receipt and return the prior plan directories for read-only mounts."""
    require("route_capture" in spec and "routing_traces" in spec, "missing route capture receipt or trace")
    # All rows in one jobs() call share a plan. Check the large plan files once per pinned receipt.
    ref = pin(base, spec["route_capture"])
    if verified is None:
        verified = {}
    if ref not in verified:
        capture = read_pin(base, spec["route_capture"])
        require(isinstance(capture, dict) and isinstance(capture.get("inputs"), dict), "missing route capture inputs")
        verified[ref] = capture, _route_plan_dirs(plan, spec, base, capture["inputs"])
    capture, directories = verified[ref]
    inputs = capture["inputs"]
    for key in ("source_files", "fit_ids", "gate_ids"):
        require(key in spec and inputs[key]["sha256"] == spec[key]["sha256"], f"route capture has different {key}")
    binding = trace_digests(spec)
    mode = route_gate_population(spec)
    require(binding == trace_digests(inputs) and mode == route_gate_population(inputs),
            "route capture has different on-policy traces or gate population")
    if binding and "route_gate_population" not in inputs:
        # Older traced receipts did not record which gate they checked.
        gate = read_pin(base, spec["gate_trace"])
        require(gate["ids_file_sha256"] == inputs["gate_ids"]["sha256"] and mode == "on_policy",
                "unmarked route capture differs from its on-policy gate")
    planned = (plan.get("environment") or {}).get("capture", {}).get("image")
    environment = spec.get("environment", {}).get("capture", {}).get("image")
    image = spec.get("capture_image", environment or planned)
    require(isinstance(image, str) and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image)
            and planned in (None, image) and environment in (None, image) and inputs["image"] == image,
            "route capture has different capture image")
    trace = spec["routing_traces"]
    require(capture["routing_traces"]["sha256"] == trace["sha256"], "route capture has different trace")
    return directories


def captured_trace(plan, spec, base):
    """Authenticate the capture inputs before a consumer opens the route tensor."""
    route_capture_input_dirs(plan, spec, base)
    return spec["routing_traces"]


#: New campaigns run grouped expert blocks, eight sequences per layer call (GB10 f6zXcxRvgRm: 4.06x the eager
#: loop on a Qwen4 MoE block, closer to FP32). A plan pinned before this field existed ran eager, one at a time.
NEW_CAMPAIGN_EXPERTS = dict(implementation="prismaquant_grouped", sequence_batch=8)
PINNED_PLAN_EXPERTS = dict(implementation="eager", sequence_batch=1)


def campaign_experts(plan):
    """The campaign's (expert backend, sequences per forward). Routes, Hessians and Stage 1 all use them,
    because each backend and each batch rounds differently."""
    experts = plan.get("experts", PINNED_PLAN_EXPERTS)
    require(experts.keys() == PINNED_PLAN_EXPERTS.keys()
            and experts["implementation"] in ("eager", "prismaquant_grouped")
            and type(experts["sequence_batch"]) is int and experts["sequence_batch"] >= 1
            and (experts["implementation"] == "prismaquant_grouped" or experts["sequence_batch"] == 1),
            f"invalid campaign experts {experts}: a batch above one needs grouped expert taps")
    return experts["implementation"], experts["sequence_batch"]


def stage1_sequence_batch(plan, spec):
    """The effective Stage 1 sequence batch: an optional override in ``1..campaign_experts(plan)[1]``."""
    limit = campaign_experts(plan)[1]
    if "sequence_batch" not in spec:
        return limit
    value = spec["sequence_batch"]
    require(type(value) is int and 1 <= value <= limit,
            f"invalid Stage 1 sequence_batch {value!r}: expected int in 1..{limit}")
    return value


#: A fit Hessian captured before its expert backend was bound ran eager, one sequence per forward.
LEGACY_HESSIAN_EXPERTS = dict(experts_implementation="eager", sequence_batch=1)


def hessian_experts(plan):
    """The expert backend and sequence batch a plan's fit Hessians are captured with: both change the rounding."""
    return dict(zip(LEGACY_HESSIAN_EXPERTS, campaign_experts(plan)))


#: The routed gate/up Hessian blend toward the shared layer Gram (measured: 0.01 overfits bursty experts).
DEFAULT_MOE_HESSIAN_EPS = 0.10
MOE_HESSIAN_MODE = "routing_weighted_gate_up"


def routed_hessian_policy(spec):
    """A spec without either key keeps the shared Gram. ``"default"`` or a bare mode selects DEFAULT_MOE_HESSIAN_EPS."""
    if not {"moe_hessian_eps", "moe_hessian_mode"} & spec.keys():
        require("moe_hessian_budget_bytes" not in spec, "moe_hessian_budget_bytes requires moe_hessian_eps")
        return {}
    require(spec.get("moe_hessian_mode", MOE_HESSIAN_MODE) == MOE_HESSIAN_MODE, f"moe_hessian_mode must be {MOE_HESSIAN_MODE}")
    eps = spec.get("moe_hessian_eps", "default")
    if eps == "default":
        eps = DEFAULT_MOE_HESSIAN_EPS
    require(type(eps) in (float, int) and isfinite(eps) and 0 <= eps <= 1, "moe_hessian_eps must be a blend fraction in [0, 1]")
    return dict(moe_hessian_mode=MOE_HESSIAN_MODE, moe_hessian_eps=eps)


def campaign_fit_draw(plan, spec, base, *, include_mask=False):
    """Bind both the token population and its window boundaries to the producing checkpoint.

    ``include_mask`` also returns the file's ``completion_mask`` (None when it holds none) from the same read."""
    import torch
    from tessera.export import HESSIAN_IDENTITY
    from .digests import is_sha256hex
    from .tensor_digests import token_ids_int32_sha256

    calibration = read_pin(base, spec["calibration"])
    require(set(HESSIAN_IDENTITY) <= calibration.keys() and calibration.pop("hessian_role", "fit") == "fit",
            "missing Hessian calibration identity or conflicting hessian_role")
    tensors = read_tensors(base, spec["fit_ids"])
    fit = tensors["input_ids"]
    require(fit.ndim == 2 and fit.numel() and fit.dtype in (torch.int32, torch.int64)
            and is_sha256hex(calibration["text_sha256"]) and type(calibration["fit_tokens"]) is int
            and calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit)
            and calibration["fit_tokens"] == fit.numel(), "Hessian calibration differs from fit IDs")
    require_trace_pair(spec, base, plan=plan, fit=fit, fit_mask=tensors.get("completion_mask"), calibration=calibration)
    bindings = dict(seqlen=fit.shape[1], fit_shape=list(fit.shape), fit_ids_file_sha256=spec["fit_ids"]["sha256"],
                    source_files_sha256=spec["source_files"]["sha256"], config_sha256=plan["config_sha256"],
                    index_sha256=plan["index_sha256"])
    policy = routed_hessian_policy(spec)
    require(not policy or plan["stacks"] or plan.get("mtp_plan", {}).get("stacks"), "moe_hessian_eps requires routed stacks")
    require(not ({"moe_hessian_mode", "moe_hessian_eps"} & (calibration.keys() - policy.keys())),
            "unexpected routed Hessian calibration")
    bindings.update(policy, **trace_digests(spec))
    if (experts := hessian_experts(plan)) != LEGACY_HESSIAN_EXPERTS:  # a pinned eager B1 identity stays unchanged
        bindings.update(experts)
    if plan["stacks"]:
        bindings.update(route_capture_sha256=spec["route_capture"]["sha256"],
                        routing_traces_sha256=spec["routing_traces"]["sha256"])
    require(all(k not in calibration or calibration[k] == v for k, v in (experts | bindings).items()),
            "Hessian calibration conflicts with campaign bindings")
    if include_mask:
        return fit, calibration | bindings, tensors.get("completion_mask")
    return fit, calibration | bindings


def trace_pins(spec):
    named = {key: spec[key] for key in SPEC_KEYS.values() if key in spec}
    if named and len(named) != len(SPEC_KEYS):
        raise TraceDisjointnessError("spec", f"names {sorted(named)} without {sorted(set(SPEC_KEYS.values()) - named.keys())}")
    for key, ref in named.items():
        if not (isinstance(ref, dict) and isinstance(ref.get("path"), str) and ref["path"] and is_sha256hex(ref.get("sha256"))):
            raise TraceDisjointnessError(key, "requires a manifest path and SHA-256")
    return named


def trace_digests(spec):
    return {key + "_sha256": pin["sha256"] for key, pin in trace_pins(spec).items()}


def recorded_trace_digests(record):
    return {field: record[field] for key in SPEC_KEYS.values() if (field := key + "_sha256") in record}


def route_gate_population(spec):
    traces = trace_pins(spec)
    mode = spec.get("route_gate_population", "on_policy" if traces else "standard_text")
    require(mode == "standard_text" or (mode == "on_policy" and traces), "invalid route_gate_population")
    return mode


def verify_route_populations(spec, base, plan, splits):
    from .tensor_digests import token_ids_int32_sha256

    mode = route_gate_population(spec)
    policy_gate = mode == "on_policy"
    pair = require_trace_pair(spec, base, plan=plan, fit=splits["fit"], gate=splits["gate"] if policy_gate else None)
    if pair and not policy_gate:
        require(spec["gate_ids"]["sha256"] != pair[1]["ids_file_sha256"]
                and token_ids_int32_sha256(splits["gate"]) != pair[1]["packed_ids_sha256"],
                "standard_text gate names on-policy IDs")
    return spec | {"route_gate_population": mode} if pair else spec


def receipt_trace_digests(spec, base, evidence, receipt_root, plan, *, gate=None, gate_mask=UNREAD):
    """Verify the manifests and token files that Stage 2 actually published. ``gate``/``gate_mask`` are the gate
    tensors the caller read from ``spec["gate_ids"]``."""
    binding = trace_digests(evidence)
    requested = trace_digests(spec)
    require((not requested and gate is None) or requested == binding, "trace pair differs from Stage 2 evidence")
    if binding:
        require("fit_ids" in evidence and "gate_ids" in evidence
                and (gate is None or evidence["gate_ids"]["sha256"] == spec["gate_ids"]["sha256"]),
                "on-policy traces need the Stage 2 receipt's own fit_ids and the same gate_ids")
        verified = dict(evidence)
        if "source_files" in spec:
            verified["source_files"] = dict(spec["source_files"], path=str(pin(base, spec["source_files"]).path.resolve()))
        fit = read_tensors(receipt_root, evidence["fit_ids"])
        if gate is None:
            held_out = read_tensors(receipt_root, evidence["gate_ids"])
            gate, gate_mask = held_out["input_ids"], held_out.get("completion_mask")
        require_trace_pair(verified, receipt_root, plan=plan, fit=fit["input_ids"], fit_mask=fit.get("completion_mask"),
                           gate=gate, gate_mask=gate_mask)
    return binding


def require_trace_pair(spec, base, *, plan=None, fit=None, gate=None, fit_mask=UNREAD, gate_mask=UNREAD,
                       calibration=None, fit_pin=None):
    """Verify a PACT spec's on-policy traces at a stage entry; return their manifests, or ``None`` for a spec without them.

    ``fit``/``gate`` are the token tensors the stage has read (``fit_pin`` is the authenticated pin the fit
    tensor came from when it is not ``spec["fit_ids"]``, as at Stage 4, where it is the Stage 2 receipt's),
    ``fit_mask``/``gate_mask`` the ``completion_mask`` of the same file read (None when it holds none; ``UNREAD``
    reads it here, so no stage binds ids without their mask),
    ``calibration`` its identity record, ``plan`` the campaign plan. Each tensor is bound to its manifest and
    pinned file, and the pair must be disjoint. With a plan, the traces must also have been sampled from this
    campaign's own checkpoint (config, index and every pinned source shard) and tokenizer, read from the plan's
    model directory, so a stage given traces must mount it. A plan can carry ``tokenizer_sha256``, the identity
    that ``build_tokenizer_identity`` gave for that directory: a stage that does not mount the directory then
    uses the pin, and a stage that mounts it requires the pin to equal the directory's identity. A stage binds
    only what it read: Stage 0/1 read ``fit_ids`` and may hold a standard-text ``gate_ids``. One trace without
    the other refuses: a calibration draw is only measured against held-out tokens it is known not to share.
    """
    binding = trace_digests(spec)
    if calibration is not None and (declared := recorded_trace_digests(calibration)) and declared != binding:
        raise TraceDisjointnessError("calibration", "trace digests differ from the supplied manifest pair")
    if not binding:
        return None
    fit_m, gate_m = (read_pin(base, spec[SPEC_KEYS[s]]) for s in SPLITS)
    pins = {"fit_ids": fit_pin or spec.get("fit_ids"), "gate_ids": spec.get("gate_ids")}
    masks = {"fit_ids": fit_mask, "gate_ids": gate_mask}
    for manifest, key, tensor in ((fit_m, "fit_ids", fit), (gate_m, "gate_ids", gate)):
        if tensor is not None and (pins[key] is None or manifest.get("ids_file_sha256") != pins[key]["sha256"]):
            raise TraceDisjointnessError(key, "pinned file is not the one the trace manifest names")
        if tensor is not None and masks[key] is UNREAD:
            masks[key] = read_tensors(base, pins[key]).get("completion_mask")
    if calibration is not None and (calibration.get("text_sha256") != fit_m.get("text_sha256")
                                    or calibration.get("fit_ids_sha256") != fit_m.get("packed_ids_sha256")):
        raise TraceDisjointnessError("calibration", "identity differs from the calibration trace manifest")
    verify_disjoint(fit_m, gate_m, calibration_ids=fit, held_out_ids=gate, calibration_mask=masks["fit_ids"],
                    held_out_mask=masks["gate_ids"])
    if plan is not None:
        files = fit_m["checkpoint"]["files"]
        if plan.get("config_sha256") != files["config.json"] or plan.get("index_sha256") != files.get(INDEX):
            raise TraceDisjointnessError("checkpoint", "config or index differs from the campaign plan's source")
        if "source_files" in spec:  # weight shards only, as ``require_hessian_source`` reads it
            pinned = read_pin(base, spec["source_files"])
            weights = lambda table: {name: sha for name, sha in table.items() if name.endswith(".safetensors")}
            if weights(files) != weights(pinned) or not pinned.items() <= files.items():
                raise TraceDisjointnessError("checkpoint", "sampled from different source files than the campaign pins")
        pinned = plan.get("tokenizer_sha256")
        if "tokenizer_sha256" in plan and not is_sha256hex(pinned):
            raise TraceDisjointnessError("tokenizer_sha256", "plan pin must be 64 lowercase hex digits")
        try:  # only an absent model path (not a dangling link or an unsearchable one) takes the pin
            try:  # ``os.path.lexists`` would read a ``PermissionError`` as absent
                unmounted = pinned is not None and not os.lstat(plan["model"])
            except FileNotFoundError:
                unmounted = True
            identity = pinned if unmounted else build_tokenizer_identity(plan["model"])["content_sha256"]
        except (KeyError, OSError, ValueError) as error:
            raise TraceDisjointnessError("tokenizer_sha256", f"campaign tokenizer unreadable: {error}") from error
        if pinned not in (None, identity):
            raise TraceDisjointnessError("tokenizer_sha256", "plan pin differs from the campaign model's tokenizer identity")
        if identity != fit_m["tokenizer_sha256"]:
            raise TraceDisjointnessError("tokenizer_sha256", "differs from the campaign model's tokenizer identity")
        if not unmounted:
            from .prompt_encoder import checkpoint_reference_impl_files
            try:
                references = checkpoint_reference_impl_files(plan["model"])
            except (OSError, ValueError) as error:
                raise TraceDisjointnessError("checkpoint", f"cannot read reference implementation: {error}") from error
            extras = {k: v for k, v in files.items() if k not in ("config.json", INDEX) and not k.endswith(".safetensors")}
            if references != extras:
                raise TraceDisjointnessError("checkpoint", "reference implementation differs from sampled checkpoint")
    return fit_m, gate_m


def require_fit_calibration(plan, provenance, calibration):
    """A fit Hessian serves a plan only if it was captured on its calibration, expert backend and batch."""
    require(provenance.get("moe_hessian_mode") == calibration.get("moe_hessian_mode")
            and provenance.get("moe_hessian_eps") == calibration.get("moe_hessian_eps"),
            "wire capture and routed Hessian calibration differ")
    require(all(provenance.get(k + "_sha256") == calibration.get(k + "_sha256") for k in SPEC_KEYS.values()),
            "wire capture and on-policy calibration differ")
    provenance = LEGACY_HESSIAN_EXPERTS | provenance
    require(all(k in provenance and provenance[k] == v for k, v in (calibration | hessian_experts(plan)).items()),
            "wire capture and native calibration differ")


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


GATE_ESTIMATOR = "swiglu_finite_delta_v1"


def wire_health(row):
    if "wire_health" in row:
        msg = row["wire_health"]
        require(isinstance(msg, str) and msg.strip(), "invalid wire_health")
        return msg


def sensitivity_shards_digest(refs):
    """Identify the joined Stage 1 shard contents across bundle layouts."""
    return codec.sha256(sorted(ref["sha256"] for ref in refs))


def shard_suffix(shard):
    return f"{campaign_label(shard['block'])}-{shard['start']}-{shard['end']}"


def require(condition, message):
    if not condition:
        raise ValueError(message)


_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


def immutable_serving_runtime(runtime):
    """True iff every immutable serving identity field is cryptographically pinned."""
    if not isinstance(runtime, dict):
        return False
    packages = runtime.get("packages")
    flags = runtime.get("flags")
    return (
        isinstance(runtime.get("image_digest"), str) and bool(_IMAGE_DIGEST.fullmatch(runtime["image_digest"]))
        and isinstance(runtime.get("tessera_commit"), str) and bool(_HEX40.fullmatch(runtime["tessera_commit"]))
        and isinstance(runtime.get("contract_sha256"), str) and bool(_HEX64.fullmatch(runtime["contract_sha256"]))
        and isinstance(runtime.get("serving_source_sha256"), str)
        and bool(_HEX64.fullmatch(runtime["serving_source_sha256"]))
        and isinstance(packages, dict) and bool(packages)
        and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in packages.items())
        and isinstance(flags, dict)
    )


def validate_native_extensions(extensions, where="mapped native extensions"):
    """Validate one rank's filename -> sha256 map of loaded native extensions."""
    require(isinstance(extensions, dict) and bool(extensions), f"empty or invalid {where}")
    validated = {}
    for filename, digest in extensions.items():
        require(
            isinstance(filename, str) and bool(filename) and Path(filename).name == filename
            and isinstance(digest, str) and bool(_HEX64.fullmatch(digest)),
            f"invalid {where}",
        )
        validated[filename] = digest
    return validated


def require_contract_native_extensions(binaries, contract):
    """Require every extension filename in multi-digest mode to match the pinned contract."""
    from fnmatch import fnmatchcase

    if not any(isinstance(val, list) for by_file in binaries.values() for val in by_file.values()):
        return
    patterns = [row["filename_glob"] for row in contract["native_extensions"]]
    for by_file in binaries.values():
        for filename in by_file:
            require(any(fnmatchcase(filename, pattern) for pattern in patterns),
                    f"unlisted mapped native extension: {filename}")


def normalize_stage2_native_extensions(observed, runtime):
    """Normalize per-rank filename -> observed digest sets for Stage 2 protocol.json (#5973).

    Single-build campaigns (e.g. a shared pre-built LOAD_BUILT_ENV bank) keep filename -> str
    so Stage 4 enforces exact ELF byte equality. Ephemeral per-job nvcc JIT campaigns under
    one bit-identical immutable runtime record filename -> sorted unique list[str] across all
    ranks, failing closed whenever runtime identity is not fully pinned.
    """
    bank_sha = runtime.get("built_extensions_sha256")
    if bank_sha is not None:
        require(isinstance(bank_sha, str) and bool(_HEX64.fullmatch(bank_sha)), "invalid built_extensions_sha256")
    multi = any(len(digests) > 1 for by_file in observed.values() for digests in by_file.values())
    if not multi:
        return {
            rank: {filename: next(iter(digests)) for filename, digests in sorted(by_file.items())}
            for rank, by_file in sorted(observed.items())
        }
    require(bank_sha is None, "built extension bank must produce one exact digest per extension")
    require(immutable_serving_runtime(runtime), "different mapped kernel build")
    return {
        rank: {filename: sorted(digests) for filename, digests in sorted(by_file.items())}
        for rank, by_file in sorted(observed.items())
    }


def verify_served_native_extensions(loaded_by_rank, binaries, runtime, scope, *, contract, expected_bank_sha256=None):
    """Verify Stage 4 loaded native extensions against Stage 2's recorded protocol (#5973)."""
    require(
        isinstance(binaries, dict) and set(binaries) == {str(r) for r in range(len(loaded_by_rank))},
        "served kernel differs from Stage 2",
    )
    require(
        all(isinstance(by_file, dict) and bool(by_file) for by_file in binaries.values()),
        "served kernel differs from Stage 2",
    )
    values = [val for by_file in binaries.values() for val in by_file.values()]
    if expected_bank_sha256 is not None:
        require(isinstance(expected_bank_sha256, str) and bool(_HEX64.fullmatch(expected_bank_sha256)),
                "invalid Stage 2 built_extensions_sha256")
        require(runtime.get("built_extensions_sha256") == expected_bank_sha256,
                "served built extension bank differs from Stage 2")
        require(all(isinstance(val, str) for val in values),
                "built extension bank requires single-digest extension bindings")
    if all(isinstance(val, str) for val in values):
        for rank, loaded in enumerate(loaded_by_rank):
            expected = validate_native_extensions(binaries[str(rank)], "Stage 2 native extensions")
            observed = validate_native_extensions(loaded, "served native extensions")
            require(observed.items() <= expected.items(), "served kernel differs from Stage 2")
        return
    require(
        all(isinstance(val, list) for val in values)
        and immutable_serving_runtime(runtime)
        and scope.serving_source_sha256 == runtime["serving_source_sha256"],
        "served kernel differs from Stage 2",
    )
    has_multi = False
    for rank, loaded in enumerate(loaded_by_rank):
        by_file = binaries[str(rank)]
        for filename, digests in by_file.items():
            require(
                isinstance(filename, str) and bool(filename) and Path(filename).name == filename
                and isinstance(digests, list) and bool(digests)
                and all(isinstance(d, str) and bool(_HEX64.fullmatch(d)) for d in digests)
                and digests == sorted(set(digests)),
                "served kernel differs from Stage 2",
            )
            if len(digests) > 1:
                has_multi = True
        observed = validate_native_extensions(loaded, "served native extensions")
        require(observed.keys() <= by_file.keys(), "served kernel differs from Stage 2")
    require(has_multi, "served kernel differs from Stage 2")
    require_contract_native_extensions(binaries, contract)


def lane_bound(plan, pins, lane, *, upgrade=False, contract=None):
    """Whether a job's pins for one lane are the plan's: the image, the packages and the built extensions.

    Only the serving image of an ``upgrade`` stage can differ. Each other field of that lane is then the plan's, and
    ``require_plan_serving_image`` audits the image against ``contract``.
    """
    expected, actual = plan["environment"][lane], pins[lane]
    if expected.get("image") in (None, actual["image"]):
        return (expected.get("packages", {}) == actual.get("packages", {})
                and (expected.get("built_extensions") is None or expected["built_extensions"] == actual.get("built_extensions")))
    return (upgrade and lane == "serving" and expected | {"image": actual["image"]} == actual
            and bool(require_plan_serving_image(plan, actual["image"], contract=contract)))


def expected_wire_producer(plan, spec):
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

    environment = spec.get("environment") or {}
    images = wire_producer_images(plan.get("environment"), environment)
    platform = spec.get("producer_platform", "aarch64-cuda")
    if images:
        require(platform in images and "producer_platform" in spec and spec["image"] == images[platform],
                "wire producer image differs from the platform pin")
    else:
        require("producer_platform" not in spec and (not environment or spec["image"] == environment["serving"]["image"]),
                "wire producer differs from the single campaign image")
    pin = load_tessera_serving_runtime_pin()
    return dict(platform=platform, image=spec["image"], gpu_arch=WIRE_GPU_ARCH[platform],
                tessera_commit=pin.producer_commit, contract_sha256=pin.contract_sha256)


def require_wire_producer_receipt(plan, shard):
    inputs = shard["inputs"]
    if wire_producer_images(plan.get("environment"), inputs.get("environment")) or "producer" in shard or "producer_platform" in inputs:
        require(shard.get("producer") == expected_wire_producer(plan, inputs), "wire producer receipt differs")


def measured_environment(plan, spec, lane, *, capture_only=False, launcher=True, upgrade=False, contract=None):
    """Bind the job's image pins to the plan; a launcher image must also be the running one.

    ``upgrade`` is for export-arm, Stage 2 and Stage 4, with the pinned ``contract`` that audits the image.
    """
    import os
    from importlib.metadata import version

    images = wire_producer_images(plan.get("environment"), spec.get("environment"))
    if plan.get("environment") is None:
        return
    pins = spec["environment"]
    for key in (("capture",) if capture_only else plan["environment"]):
        if key == "producers":
            continue
        require(re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pins[key]["image"] or "")
                and lane_bound(plan, pins, key, upgrade=upgrade, contract=contract), f"unbound {key} environment")
    if lane == "producer":
        platform = spec.get("producer_platform")
        require(platform in images, "missing campaign producer image for this platform")
        active = {"image": images[platform]}
    else:
        active = pins[lane]
    require(spec["image"] == active["image"]
            and (not launcher or spec["image"].endswith("@" + os.environ.get("PACT_IMAGE_DIGEST", ""))),
            "launcher image differs from campaign")
    for package, wanted in active.get("packages", {}).items() if launcher else ():
        require(version(package) == wanted, f"different {package} in {lane} image")


def pinned_campaign_contract(raw):
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin

    require_exact_tessera_runtime_pin(load_tessera_serving_runtime_pin(), installed_contract_sha256=bytes_sha256hex(raw))
    return campaign_json(raw)


def cell_attests_launch(table, scope, op, pair, platform, m, image, *, rung=None):
    from .lane_eligibility import (
        ServingContext, cell_evidence_admits, cell_matches_serving_context, cell_rung_launches,
    )

    regime = "decode" if m == 1 else "batch"
    if rung is None:
        rung, = set(op.reference_rungs)
    context = ServingContext(platform=platform, structure=op.structure, residency=scope.tessera_serve_mode,
                             runtime_image=image, execution_mode=scope.execution_mode,
                             activation_contract=op.activation_contract,
                             graph_mode=getattr(scope, "graph_mode", "none"))
    symbol, decoder = pair
    # The modular MoE census appends one backend suffix to the published symbol.
    base, _, suffix = symbol.partition(":")
    alias = (base, decoder) if (op.structure == "routed_moe" and base == "vllm.fused_moe.modular_kernel"
                                and ":" not in suffix) else pair
    for cell in table.cells:
        if (cell.qualification != "device_qualified" or cell.requires_plugin != "tessera"
                or cell.family != op.family or cell.regime != regime or cell.predicates
                or not cell.covers_rate(rung)):
            continue
        if (not cell_matches_serving_context(cell, context,
                                            serving_source_sha256=scope.serving_source_sha256)
                or not cell_evidence_admits(cell)[0]):
            continue
        admits, _, launches = cell_rung_launches(cell, rung, table.lanes)
        if admits and (pair in launches or alias in launches):
            return True
    return False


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


def plan_serving_image(plan):
    return ((plan.get("environment") or {}).get("serving") or {}).get("image")


def require_export_image(binding, plan, image, manifest):
    """An export serves on the image of its export-arm (#6184).

    The binding names that image. An older binding names none, and the plan's serving image then stands for it.
    The Tessera manifest of an export with an output head names the image also. Each name must be ``image``.
    """
    pinned, recorded = plan_serving_image(plan), manifest.get("export_identity", {}).get("runtime_image")
    names = [binding["image"]] if "image" in binding else [] if pinned is None else [pinned]
    require(isinstance(image, str) and image and all(name == image for name in names + ([] if recorded is None else [recorded])),
            "export-arm used a different serving image")


def priced_serving_image(priced):
    """The serving image of the prices. Prices that name none used the one qualified image of the Stage 2 digest."""
    inputs, root = priced["inputs"], Path(priced["input_directory"])
    if inputs.get("image") is not None:
        return inputs["image"]
    digest = read_pin(root, inputs["scope"])["runtime_image_digest"]
    cells = evidence_admitted_cells(campaign_json(pinned_bytes(root, inputs["runtime_contract"])))
    images = {cell["runtime"]["image"] for cell in cells if cell["runtime"]["image"].endswith("@" + digest)}
    require(len(images) == 1, "measured image does not identify one qualified Tessera image")
    return images.pop()


def at_plan_serving_image(plan, environment):
    """A job's environment pins with the serving image that the plan names. The artifacts of earlier stages record it."""
    pinned = plan_serving_image(plan)
    return environment | {"serving": environment["serving"] | {"image": pinned}} if pinned and environment else environment


def require_plan_serving_image(plan, image, *, contract=None):
    """The qualified cells of a serving image that is the plan's, or the plan's runtime with other Tessera code."""
    require_wire_serving_image(plan.get("environment"), image)
    return qualified_image(plan, image, contract=contract, pinned=plan_serving_image(plan))


def publish_wire(target, size, digest, populate, *, source=None, verify_digests=True):
    """Check a private wire before publication. Reuse an existing wire only after a digest check."""
    def matches(path, *, sync=False):
        link = source if sync and verify_digests else None
        with _internal_pin("/", dict(path=str(path.absolute())), link_source=link) as (_, stream, actual):
            if sync:
                os.fsync(stream.fileno())
            return actual == size and (not verify_digests or file_digest_sha256hex(stream) == digest)

    require(type(size) is int and size > 0 and type(verify_digests) is bool, "invalid wire size or digest mode")
    if os.path.lexists(target) and matches(target) and verify_digests:
        if source is not None and not source.samefile(target):
            require(matches(source), f"{source}: physical wire size or digest differs from catalog")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / target.name
        populate(pending)
        require(matches(pending, sync=True), f"{target}: physical wire size or digest differs from catalog")
        pending.replace(target)
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


@contextmanager
def pinned_snapshot(source, sha256, label, directory):
    """Hash the pinned stream as it enters private scratch."""
    with TemporaryDirectory(prefix="pact-read-", dir=directory) as private:
        path = Path(private) / "snapshot"
        digest = IncrementalSha256()
        with _internal_pin("/", dict(path=str(Path(source).absolute()))) as (_, src, size), path.open("xb") as dst:
            while chunk := src.read(1 << 20):
                digest.update(chunk)
                require(dst.write(chunk) == len(chunk), f"short {label} snapshot write")
            require(dst.tell() == size and digest.hexdigest() == sha256, f"{label} digest differs for {source}")
        yield path


INDEX = "model.safetensors.index.json"


def regular_shards(checkpoint):
    """Reject links and nonregular shards before a pathname reader opens a header."""
    return {verify_pin("/", dict(path=str(p.absolute()))).name for p in checkpoint.glob("*.safetensors")}


def readonly_files(paths):
    for path in paths:
        require(path.is_file() and not path.is_symlink() and os.statvfs(path).f_flag & os.ST_RDONLY,
                f"loader requires a regular read-only mount: {path}")


def loader_inventory(checkpoint, *, snapshot=None, readonly=False):
    from tessera.checkpoint_identity import source_inventory
    from tessera.shared_alphabet import SIDECAR_NAME
    shards = regular_shards(checkpoint)
    if SIDECAR_NAME in shards:
        shards.remove(SIDECAR_NAME)
        if snapshot is not None:
            snapshot.watch(checkpoint / SIDECAR_NAME)
        if readonly:
            readonly_files([checkpoint / SIDECAR_NAME])
    if readonly:
        readonly_files(checkpoint/n for n in shards | {"config.json"})
        if (checkpoint/INDEX).exists():
            readonly_files([checkpoint/INDEX])
            declared = campaign_json((checkpoint/INDEX).read_bytes())["weight_map"]
            require(set(declared.values()) == shards, "read-only shard inventory differs from the checkpoint index")
    mapping = source_inventory(checkpoint, snapshot=snapshot)
    if not (checkpoint / INDEX).exists():
        mapping = {k: v for k, v in mapping.items() if v != SIDECAR_NAME}
    require(set(mapping.values()) == shards, "safetensors loader inventory differs from the checkpoint index")
    return mapping


def bind_source(plan, source, expected_files):
    require(source["files"] == expected_files and source["config_sha256"] == plan["config_sha256"]
            and source["auxiliary_sha256"].get("model.safetensors.index.json") == plan["index_sha256"], "original body source identity differs")


def export_environment(plan, spec, *, upgrade=False):
    """Check the launcher image even for a campaign without an environment pin."""
    container = container_stage()
    digest = os.environ.get("PACT_IMAGE_DIGEST")
    require(not container or digest and spec["image"].endswith("@" + digest), "launcher image differs from campaign")
    measured_environment(plan, spec, "serving", launcher=container, upgrade=upgrade)
    return container


def require_shard_digests(files):
    require(isinstance(files, dict) and files and all(map(is_sha256hex, files.values())),
            "source identity requires SHA-256 shard digests")


def carry_shard_digests(identity, files, sizes=None):
    """Keep the producer's digests for Tessera. Never put unchecked values into its digest cache."""
    require_shard_digests(files)
    actual = identity["files"]
    require(actual.keys() == files.keys() and (sizes is None or actual == sizes),
            "checkpoint shard inventory or size differs")
    del identity["file_digest"]
    identity["files"] = files
    return actual


def bind_body(spec, plan, source_id, proof):
    """Check the mounted checkpoint against the pinned body proof."""
    require(proof["plan_inputs_sha256"] == spec["plan_inputs"]["sha256"]
            and proof["source_files"] == spec["source_files"]["sha256"]
            and source_id["config_sha256"] == plan["config_sha256"]
            and source_id["auxiliary_sha256"][INDEX] == proof["body_index_sha256"]
            and (source_id["tensors"], source_id["files"]) == (proof["tensors"], proof["files"]),
            "export body differs from authenticated source")


def export_source(plan, spec, base, *, body, container, verify_digests=True):
    """Stage 1 verifies the source. The export carries its pins under a snapshot until Tessera verifies them."""
    from tessera.checkpoint_identity import SourceSnapshot, source_identity
    from tessera.source_digest_cache import SourceDigestCache

    source = Path(spec["body_source"] if body else plan["model"])
    view = body and plan["shared_files"]
    if view and not container:
        require_body_view(spec, base)  # Reject links and FIFOs before the first read.
    config = source_model_config(plan, source=source)
    cache = None
    if "source_digest_cache" in spec:
        path = Path(spec["source_digest_cache"])
        path.mkdir(exist_ok=True, parents=True)
        cache = SourceDigestCache(path, source=source)
    snapshot = SourceSnapshot(source, SourceDigestCache.fingerprint)
    loader_inventory(source, snapshot=snapshot, readonly=container)
    proof = read_pin(base, spec["shared_proof"]) if view else None
    expected = proof["files"] if view else read_pin(base, spec["source_files"])
    identity = source_identity(source, digest_cache=cache, snapshot=snapshot, verify_digests=verify_digests)
    if not verify_digests:
        carry_shard_digests(identity, expected, proof["file_sizes"] if view else None)
    if view and not container:
        require_body_view(spec, base)  # Check the inodes that the snapshot now watches.
    if view:
        bind_body(spec, plan, identity, proof)
    else:
        bind_source(plan, identity, expected)
    return source, config, identity, snapshot, cache, proof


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
