"""Read pinned campaign inputs and write staged outputs."""
from contextlib import contextmanager
from pathlib import Path
import os
import re
import socket

from .contract_checks import strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_v2_binder import PinnedFile


# The Rust solver and residency mapping can open process descriptors (#5489).
SPARK_STAGES = {"solve", "replay", "capture-routes", "stage1", "wire-shard", "export-arm", "stage2", "stage4"}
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


def pin(root, record):
    return PinnedFile(root / record["path"], record["sha256"])


def pinned_bytes(root, record):
    source = pin(root, record)
    raw = source.path.read_bytes()
    if bytes_sha256hex(raw) != source.sha256:
        raise ValueError(f"SHA-256 mismatch for {source.path}")
    return raw


def read_pin(root, record):
    return campaign_json(pinned_bytes(root, record))


def write(root, name, raw):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as dest:
        dest.write(raw)
    return {"path": str(name), "sha256": bytes_sha256hex(raw), "byte_count": len(raw)}


def placement_layout(families):
    if len(set(families)) == 1:
        return "uniform"
    return "alternating" if all(a != b for a,b in zip(families, families[1:])) else "blocked"


def campaign_label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"invalid campaign label {value!r}")
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def measured_environment(plan, spec, lane):
    """Check the launcher image and installed packages before loading the model."""
    import os
    from importlib.metadata import version

    if plan.get("environment") is None:
        return
    pins = spec["environment"]
    for key, expected in plan["environment"].items():
        require(expected.get("image") in (None, pins[key]["image"])
                and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pins[key]["image"] or "")
                and expected.get("packages", {}) == pins[key].get("packages", {}), f"unbound {key} environment")
    active = pins[lane]
    require(spec["image"] == active["image"] and spec["image"].endswith("@" + os.environ["PACT_IMAGE_DIGEST"]),
            "launcher image differs from campaign")
    for package, wanted in active.get("packages", {}).items():
        require(version(package) == wanted, f"different {package} in {lane} image")


def qualified_image(plan, image):
    from tessera.export_serving import construction_entry
    from .tessera_runtime_contract import packaged_contract_payload
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    require_pinned_tessera_runtime()
    contract = packaged_contract_payload()
    census = construction_entry(plan["architectures"], contract)
    require(census and census["runtime"]["image"] == image, "serving image differs from the construction census")
    require(any(c["qualification"] == "device_qualified" and c["requires_plugin"] == "tessera"
                and c["runtime"]["image"] == image for c in contract["lane_eligibility"]["cells"]),
            "serving image has no qualified Tessera cell")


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


def runtime_command(argv, request, *, read_result=False):
    """Send a campaign request to the measurement tool in the mounted checkout."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, *argv], input=codec.encoded(request),
                            stdout=subprocess.PIPE if read_result else None)
    require(result.returncode == 0, f"{' '.join(argv)} exited {result.returncode}")
    if read_result:
        return campaign_json(result.stdout)
