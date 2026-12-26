"""Quality measurements and explicit criteria share one receipt contract."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from functools import cache
import os
import platform
from pathlib import Path
import sys
from .quality_replay import finite_number, verify_g3_result, verify_task_result
from .schemas import strict_json_loads
from .digests import DIRECT_ASCII_STRICT, DIRECT_UTF8_INDENT2_STRICT, bytes_sha256hex, is_sha256hex


SCHEMA = "prismaquant.quality_stage/1"
STAGES = {"g3_v2": ("prismaquant.g3_v2/1", "offline_decoded_kl"),
          "task_suite": ("prismaquant.task_suite/1", "task_metrics")}


SHARD_SCHEMA = "prismaquant.validation_shard/1"


def shard_ids(population, count, *, group=1):
    """Split ordered unit IDs into ``count`` contiguous shards. A shard never splits a group of ``group`` units."""
    ids = list(population)
    if any(type(n) is not int or n < 1 for n in (count, group)):
        raise ValueError("shard count and group must be positive integers")
    size, extra = divmod(-(-len(ids) // group), count)
    ends = [group * (size * k + min(k, extra)) for k in range(count + 1)]
    return [ids[a:b] for a, b in zip(ends, ends[1:])]


def take_shard(population, shard, *, group=1):
    """Return the units of part ``shard = (index, count)``, or all units without a shard."""
    if shard is None:
        return list(population)
    index, count = checked_shard(shard)
    if not (ids := shard_ids(population, count, group=group)[index]):
        raise ValueError(f"validation shard {index}/{count} has no units")
    return ids


def checked_shard(shard):
    """Return ``(index, count)``. A negative or a Boolean index would silently select another part."""
    if (not isinstance(shard, (tuple, list)) or len(shard) != 2 or any(type(n) is not int for n in shard)
            or not 0 <= shard[0] < shard[1]):
        raise ValueError(f"invalid shard {shard!r}; give INDEX/COUNT with 0 <= INDEX < COUNT")
    return tuple(shard)


def parse_shard(value):
    """Read ``INDEX/COUNT`` from a command line."""
    return checked_shard(tuple(map(int, value.split("/"))))


@cache
def _package_sha256():
    from .aura_provenance import producer_package_sha256
    return producer_package_sha256()


def installed_version(name):
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def runtime_identity(device="cpu", *, commit=None):
    """Name the code, the libraries, the image and the device type that compute the rows of a shard.

    The shards of one measurement must agree on it. It names no host, process or device index, because these can differ.
    The package digest also separates two uncommitted trees, and a tree without Git metadata.
    """
    import torch
    from .aura_provenance import producer_git_commit

    device = torch.device(device)
    cuda = device.type == "cuda" and torch.cuda.is_available()
    return {"git_commit": commit or producer_git_commit(), "package_sha256": _package_sha256(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "device": device.type,
            "cpu_arch": platform.machine(), "transformers": installed_version("transformers"),
            "tessera": installed_version("tessera-quant"), "compressed_tensors": installed_version("compressed-tensors"),
            "device_name": torch.cuda.get_device_name(device) if cuda else None,
            "image": os.environ.get("PACT_IMAGE_DIGEST") or os.environ.get("PQ_SERVE_IMAGE")}


def replica(name=None, *, world_size=1, ranks=(0,), **evidence):
    """Name one complete replica. The caller of a multi-rank engine gives every rank that answered.

    Without ``name`` the replica is this process, and a rank of a larger process group is refused: it
    computes one part of one model, so it is not an independent replica.
    """
    if world_size == 1:
        from torch import distributed
        world = distributed.get_world_size() if distributed.is_available() and distributed.is_initialized() else 1
        if max(world, int(os.environ.get("WORLD_SIZE") or 1)) != 1:
            raise ValueError("a rank of a collective is not an independent replica")
    if name is None:
        started = Path("/proc/self/stat").read_text().rpartition(")")[2].split()[19]
        name = f"{os.uname().nodename}:{os.getpid()}:{started}"
    return _complete_replica({"id": name, "world_size": world_size, "ranks": list(ranks), **evidence})


def _complete_replica(row):
    if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
            or type(row.get("world_size")) is not int or row["world_size"] < 1
            or row.get("ranks") != list(range(row["world_size"])) or any(type(r) is not int for r in row["ranks"])):
        raise ValueError("a shard needs one complete replica with all of its ranks")
    return row


def shard_record(binding, owner, units):
    """Hold the per-unit rows of one replica. ``units`` has ``(id, value)`` pairs, never partial sums."""
    body = {"binding": binding, "replica": _complete_replica(owner), "units": [[key, value] for key, value in units]}
    return {"schema": SHARD_SCHEMA, "sha256": DIRECT_ASCII_STRICT.sha256(body), **body}


def publish_new(path, raw, what="validation output"):
    """Publish complete bytes at a new name. Follow no symlink, so an output cannot replace a shard or another file."""
    from .cost_stage_checkpoint import publish_new_bytes
    if not publish_new_bytes(Path(os.path.abspath(path)), raw, nofollow=True):
        raise ValueError(f"{what} already exists: {path}")


def write_shard(path, record):
    """Publish one complete shard file. Never replace one. Return its pin."""
    raw = DIRECT_ASCII_STRICT.encoded(record)
    read_shard(raw)  # A value that JSON cannot carry unchanged is a refusal here, not at the join.
    publish_new(path, raw, "validation shard")
    return {"path": str(path), "sha256": bytes_sha256hex(raw)}


def read_shard(raw):
    """Parse the bytes of a shard file and check its schema and its own digest."""
    return _authentic(strict_json_loads(raw, duplicate=lambda key: ValueError("duplicate shard key: "+key),
                                        constant=lambda value: ValueError("nonfinite shard value: "+value)))


def split_pin(value):
    """Split ``PATH@SHA256``. Without a pin the digest is None."""
    path, _, digest = str(value).rpartition("@")
    return (Path(path), digest) if path and is_sha256hex(digest) else (Path(value), None)


class _PinnedShard(dict):
    """Keep the verified input pin outside the producer's signed fields."""


def load_shard(value):
    """Read the shard file ``PATH`` or ``PATH@SHA256``. The digest inside a file is not a pin: its editor can renew it."""
    path, digest = split_pin(value)
    raw = path.read_bytes()
    if digest not in (None, bytes_sha256hex(raw)):
        raise ValueError(f"validation shard differs from its external pin: {path}")
    record = read_shard(raw)
    if digest:
        record = _PinnedShard(record)
        record.pinned_sha256, record.external_pin = record["sha256"], digest
    return record


def shard_provenance(records):
    """Pair each record digest with its verified external pin, in stable order."""
    return [{"record_sha256": r["sha256"], "external_pin": getattr(r, "external_pin", None)}
            for r in sorted(records, key=lambda r: r["sha256"])]


def _authentic(record):
    """Refuse a record whose body changed after ``shard_record`` made it, in a file or in memory."""
    if not isinstance(record, dict) or record.keys() != {"schema", "sha256", "binding", "replica", "units"}:
        raise ValueError("invalid validation shard")
    _complete_replica(record["replica"])
    body = {key: record[key] for key in ("binding", "replica", "units")}
    if record["schema"] != SHARD_SCHEMA or record["sha256"] != DIRECT_ASCII_STRICT.sha256(body):
        raise ValueError("validation shard schema or digest differs")
    if isinstance(record, _PinnedShard) and record["sha256"] != record.pinned_sha256:
        raise ValueError("validation shard differs from its external pin")
    return record


def join_shards(population, binding, shards):
    """Return one value per unit in population order. Refuse a gap, a duplicate, a stale or a partial shard.

    The caller reduces these rows with its serial reducer. Thus each mean, percentile and maximum reads the
    complete population, and the completion order of the shards has no effect.
    """
    population, replicas, units = list(population), {}, {}
    # Compare JSON text. In Python, False == 0 and True == 1 == 1.0.
    expected, bound = set(population), DIRECT_ASCII_STRICT.encoded(binding)
    if len(expected) != len(population):
        raise ValueError("duplicate unit in the validation population")
    for shard in shards:
        if DIRECT_ASCII_STRICT.encoded(_authentic(shard)["binding"]) != bound:
            raise ValueError("validation shard belongs to a different measurement")
        owner = DIRECT_ASCII_STRICT.encoded(shard["replica"])
        if replicas.setdefault(name := shard["replica"]["id"], owner) != owner:
            raise ValueError(f"replica {name} has two different records")
        for key, value in shard["units"]:
            if type(key) not in (int, str) or key not in expected:
                raise ValueError(f"validation shard has an unknown unit: {key!r}")
            if key in units:
                raise ValueError(f"two validation shards hold unit {key!r}")
            units[key] = value
    if missing := [key for key in population if key not in units]:
        raise ValueError(f"validation shards omit {len(missing)} units: {missing[:8]}")
    return [units[key] for key in population]


def ordered_shards(population, shards):
    """Return joined shards in the order of their first unit, so that completion order has no effect on replica evidence."""
    position = {key: i for i, key in enumerate(population)}
    if not shards or not all(shard["units"] for shard in shards):
        raise ValueError("a validation shard has no units")
    return sorted(shards, key=lambda shard: min(position[key] for key, _ in shard["units"]))


def map_replicas(population, binding, replicas, score, *, group=1, map_fn=map):
    """Score disjoint units on independent replicas, then join the complete population.

    ``replicas`` has ``(record, handle)`` pairs. ``score(handle, ids)`` returns one value per ID. ``map_fn`` can run
    the replicas concurrently and can return them in any order.
    """
    def run(job):
        (owner, handle), ids = job
        return shard_record(binding, owner, zip(ids, score(handle, ids), strict=True))

    if len({owner["id"] for owner, _ in replicas}) != len(replicas):
        raise ValueError("each replica needs its own identity")
    population = list(population)
    return join_shards(population, binding, map_fn(run, list(zip(
        replicas, shard_ids(population, len(replicas), group=group), strict=True))))


def concurrent_map(fn, jobs):
    """A ``map_fn`` for handles that wait on another process, such as HTTP endpoints. The IO engine owns the threads."""
    from .io_engine import ordered_io_windows
    jobs = list(jobs)
    return (value for _, value in ordered_io_windows(jobs, lambda pool, job: pool.submit(fn, job).result, len(jobs) or 1))


@contextmanager
def io_pool(workers):
    """Yield the ``submit`` of an IO engine pool for one block. A fork does not copy the threads of the shared pool."""
    from .io_engine import ordered_io_windows
    with closing(ordered_io_windows([None], lambda pool, _: lambda: pool, workers)) as owner:
        yield next(owner)[1].submit


def evaluate_criteria(metrics, criteria):
    """Missing criteria permit measurement, but never give a gate pass."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    for name, value in metrics.items():
        finite_number(value, name)
    if criteria is None or criteria == []:
        return {"status": "not_evaluated", "criteria": [], "failures": []}
    if not isinstance(criteria, list):
        raise ValueError("criteria must be an array")
    failures, seen = [], set()
    for row in criteria:
        if not isinstance(row, dict) or set(row) != {"metric", "op", "threshold"}:
            raise ValueError("each criterion requires metric, op and threshold")
        name, op = row["metric"], row["op"]
        if not isinstance(name, str) or not name or op not in ("le", "ge"):
            raise ValueError("criterion metric or operator is invalid")
        if (name, op) in seen:
            raise ValueError("duplicate criterion")
        seen.add((name, op))
        threshold = finite_number(row["threshold"], "criterion threshold")
        if name not in metrics:
            raise ValueError(f"criterion metric is missing: {name}")
        value = finite_number(metrics[name], name)
        if not (value <= threshold if op == "le" else value >= threshold):
            failures.append({"metric": name, "value": value, "op": op, "threshold": threshold})
    return {"status": "failed" if failures else "passed", "criteria": criteria, "failures": failures}


def verify_result(result, config, *, config_sha256):
    """Replay the decision. Never trust a producer's pass flag alone."""
    from .dev_mode import NOT_COMPUTED, dev_mode_enabled, dev_stamp, seal_check
    if not isinstance(result, dict) or result.get("schema") != SCHEMA:
        raise ValueError("unsupported quality result schema")
    stage = result.get("stage")
    if stage not in STAGES:
        raise ValueError("unknown quality stage")
    schema, kind = STAGES[stage]
    binding = result.get("configuration", {})
    if config.get("schema") != schema or binding.get("schema") != schema:
        raise ValueError("quality configuration schema differs")
    seal_check("quality configuration provenance", binding.get("sha256"), config_sha256,
        where="quality replay", refusal=lambda: ValueError("quality configuration provenance differs"))
    measurement = result.get("measurement", {})
    if measurement.get("metric_kind") != kind:
        raise ValueError("quality metric kind differs")
    status = measurement.get("status")
    if status not in ("succeeded", "failed", "preflight"):
        raise ValueError("unknown measurement status")
    if status == "succeeded":
        if measurement.get("error") is not None or not measurement.get("metrics"):
            raise ValueError("successful measurement has an error or no metrics")
        expected = evaluate_criteria(measurement["metrics"], config.get("criteria"))
    else:
        expected = {"status": "not_evaluated", "criteria": [], "failures": []}
    if result.get("gate") != expected:
        raise ValueError("quality gate does not match the configured decision")
    for field, cls in (("identity", dict), ("population", dict), ("artifacts", list), ("limitations", list)):
        if not isinstance(result.get(field), cls):
            raise ValueError(f"quality result lacks {field}")
    if status == "succeeded":
        if stage == "g3_v2":
            current = NOT_COMPUTED if dev_mode_enabled() else g3_candidate_binding(config)
            seal_check("G3 candidate provenance", result["identity"].get("candidate_inputs"), current,
                where="quality replay", refusal=lambda: ValueError("G3 candidate provenance differs"))
            verify_g3_result(result, config)
        elif stage == "task_suite":
            verify_task_result(result, config)
    if dev_mode_enabled():
        result.update(dev_stamp(timestamped=False))
    return expected


def g3_candidate_binding(config):
    """Name current offline inputs. Do not call them a served artifact."""
    from .cost_stage_checkpoint import canonical_json_sha256
    candidate = config["candidate"]
    if candidate["backend"] == "retained_logits":
        return {"backend": "retained_logits", "receipt": candidate["receipt"]}
    if candidate["backend"] != "streamed":
        raise ValueError("unsupported G3 candidate backend")
    return {"backend": "streamed", "model": str(Path(candidate["model"]).resolve()),
            "production_cache": candidate.get("production_cache"),
            "assignments_sha256": canonical_json_sha256(candidate["assignments"], where="G3 current assignments"),
            "rendered_wires": [row["render"]["wire"] for row in candidate["assignments"] if row.get("render")]}

def artifact(path):
    from .digests import file_sha256hex
    return {"path": str(Path(path).resolve()), "sha256": file_sha256hex(path)}


def write_result(path, result):
    from .cost_stage_checkpoint import publish_new_bytes
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not publish_new_bytes(path, DIRECT_UTF8_INDENT2_STRICT.encoded(result) + b"\n"):
        raise ValueError(f"quality output already exists: {path}")


def cli(stage, measure, preflight, argv=None, *, join=None):
    """Run one stage. With ``join``, ``--shard`` measures one part and ``--join`` applies the gate to all parts."""
    parser = argparse.ArgumentParser(description=f"Run the {stage} quality stage.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    if join is not None:
        mode.add_argument("--shard", type=parse_shard, help="Measure windows of part INDEX/COUNT. Write no verdict.")
        mode.add_argument("--join", nargs="+", metavar="PATH[@SHA256]",
                          help="Join all shard files, then apply the gate. A pin authenticates a file against its producer's output.")
    args = parser.parse_args(argv)
    shard, parts = getattr(args, "shard", None), getattr(args, "join", None)
    schema, kind = STAGES[stage]
    result = {"schema": SCHEMA, "stage": stage,
        "configuration": {"schema": schema, "path": str(args.config.resolve()), "sha256": None},
        "measurement": {"status": "failed", "metric_kind": kind, "metrics": {}, "error": None},
        "gate": {"status": "not_evaluated", "criteria": [], "failures": []},
        "identity": {}, "population": {}, "artifacts": [], "limitations": []}
    try:
        raw = args.config.read_bytes()
        result["configuration"]["sha256"] = bytes_sha256hex(raw)
        config = strict_json_loads(raw, duplicate=lambda key: ValueError("duplicate configuration key: "+key),
                                  constant=lambda value: ValueError("nonfinite configuration value: "+value))
        if not isinstance(config, dict) or config.get("schema") != schema:
            raise ValueError(f"configuration requires schema {schema}")
        if shard is not None:
            print(write_shard(args.output, measure(config, args.output, shard=shard)))
            return 0
        records = [load_shard(path) for path in parts or ()]
        facts = (preflight(config) if args.preflight else measure(config, args.output) if parts is None
                 else join(config, args.output, records))
        result.update(facts)
        if parts is not None:
            result["identity"]["shards"] = shard_provenance(records)
        result["measurement"] = {"status": "preflight" if args.preflight else "succeeded",
                                 "metric_kind": kind, "metrics": facts.get("metrics", {}), "error": None}
        result.pop("metrics", None)
        if not args.preflight:
            result["gate"] = evaluate_criteria(result["measurement"]["metrics"], config.get("criteria"))
        verify_result(result, config, config_sha256=result["configuration"]["sha256"])
    except Exception as error:
        if shard is not None:  # A verdict at the shard path would block the retry.
            print(f"[{stage}] shard failed: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
        result["measurement"] = {"status": "failed", "metric_kind": kind, "metrics": {},
                                 "error": f"{type(error).__name__}: {error}"}
        result["gate"] = {"status": "not_evaluated", "criteria": [], "failures": []}
    write_result(args.output, result)
    print(DIRECT_UTF8_INDENT2_STRICT.text(result))
    return int(result["measurement"]["status"] == "failed" or result["gate"]["status"] == "failed")
