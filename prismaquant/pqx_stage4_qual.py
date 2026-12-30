"""Verify a DSV4.1 PQX Stage 4 serving run. This does not qualify model quality."""
import argparse
import csv
from functools import partial
from io import StringIO
import math
from pathlib import Path

from . import pqx_runtime
from .contract_checks import Contract, exact_json_equals
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .model_profiles.registry import resolve_profile
from .pqx_export import SCHEMA, serve_modes
from .pqx_tiered_solve import deployment, rank_budget
from .spark_mem_probe import GRAPH
from .spark_mem_profile import HEADER, PHASES, PYNCCL, profile_json

check = Contract(prefix="PQX Stage 4: ")
_positive = partial(check.integer, where="count", minimum=1)
PINS = dict(image_digest="sha256:a6b4a510100b2bfbfabce652cafa56e5c6eeeb0f1849510a253cd942db27e44d",
            wheel_sha256="2b001aeec9057aff8044c3f1ae5506f87d1777861f1fdd59e35a91dbc3612779",
            vllm_version="0.36.0rc1.dev564+gfc6955592")


def _equal(got, expected, where):
    check.require(exact_json_equals(got, expected), f"{where} differs")


def _number(value):
    check.require(type(value) in (int, float) and math.isfinite(value), "expected a finite number")
    return value


def _contract(export):
    raw = (export / "export.json").read_bytes()
    spec = profile_json(raw)
    _equal(spec["schema"], SCHEMA, "export schema")
    _equal(spec["runtime"], pqx_runtime.PIN_V2, "runtime pin")
    topology, cond, weights = spec["topology"], spec["conditions"], spec["resident_by_rank"]
    check.require(topology in ("tp1", "tp2") and len(weights) == int(topology[-1]), "wrong world")
    _equal(spec["delta_bytes"], [0] * (len(weights) + 1), "export bytes")
    memory = resolve_profile("deepseek_v41", ["DeepseekV41ForCausalLM"]).release().memory
    tp1 = topology == "tp1"
    budget = cond | dict(runtime=True, mem_available_bytes=max(cond["required_mem_available_bytes"]))
    if cond["free_floor_bytes"] != memory["free_floor_bytes"]:
        _equal(spec["use"], "experiment", "lower floor arm use")
        budget["target_resident_bytes"] = [int(spec["arm"].removeprefix("pact-"))]
        check.require(spec["arm"].startswith("pact-") and weights[0] <= budget["target_resident_bytes"][0], "wrong experiment")
    _, outside, _ = rank_budget(budget, {"release_topology": topology}, memory)
    required = [_positive(w) + extra + cond["free_floor_bytes"] for w, extra in zip(weights, outside, strict=True)]
    _equal(cond["required_mem_available_bytes"], required, "rank budget")
    tables = [dict(tensor=k, tier=v) for k, v in spec["tables"].items()]
    modes = serve_modes(tables, "embed.weight")
    _equal(cond["embed_mode"], modes["PQX_EMBED_MODE"], "export embed_mode")
    sums = (export / "release" / "SHA256SUMS").read_bytes()
    check.require(sums.strip(), "empty SHA256SUMS")
    release = bytes_sha256hex(sums)
    start = deployment(cond, topology, memory)
    env = start["env"] | modes | dict(PQX_RELEASE_SHA256=release)
    _equal(spec["serve"], dict(env=env, args=["--load-format", "pqx", "--language-model-only", *start["args"]]), "serve contract")
    live = PINS | dict(release_sha256=release, max_model_len=cond.get("max_model_len", cond["context_tokens"]),
                       sequences=cond["sequences"], tp=len(weights), expert_parallel=False, prefix_caching=False,
                       kv_cache_bytes=cond["kv_cache_bytes"], num_blocks=cond["kv_cache_bytes"] // memory["v1_pages"]["block_bytes"],
                       free_floor_bytes=cond["free_floor_bytes"], embed_mode=cond["embed_mode"], engram_mode=modes["PQX_ENGRAM_MODE"],
                       **memory["engine"])
    buffers = (memory["envelopes"]["tp1"] if tp1 else memory["tp2_projection"])["runtime_buffer_bytes"]
    return spec, bytes_sha256hex(raw), live, buffers


def _memory(raw, floor, required):
    rows = csv.reader(StringIO(raw.decode()), strict=True)
    check.require(next(rows, []) == HEADER, "missing memory CSV header")
    count = peak = peak_anon = 0
    for row in rows:
        check.require(len(row) == len(HEADER) and all(v.isdecimal() for v in row[1:]), "malformed memory sample")
        stamp, (avail, _, _, anon, _, swap) = float(row[0]), [int(v) * 1024 for v in row[1:]]
        check.require(math.isfinite(stamp) and stamp > 0, "invalid sample time")
        if not count:
            start, baseline, minimum, anon0, swap0 = stamp, avail, avail, anon, swap
            check.require(baseline >= required, "insufficient startup memory")
        else:
            check.require(0 < stamp - end <= 1, "memory trace gap or time reversal")
        end, count = stamp, count + 1
        peak = max(peak, baseline - avail + max(0, swap0 - swap))
        peak_anon, minimum = max(peak_anon, anon - anon0), min(minimum, avail)
    check.require(count >= 2, "empty or incomplete memory trace")
    check.require(minimum >= floor, "free floor breached")
    return dict(start=start, end=end, min_mem_available_bytes=minimum, peak_uma_used_bytes=peak, peak_anon_bytes=peak_anon)


def _series(series, start, end, power):
    labels, step, samples = series["labels"], _number(series["update_every"]), series["data"]
    check.require(step > 0 and len(labels) >= 2 and labels[0] == "time" and samples, "empty Netdata series")
    if power:
        check.require(series["chart"].startswith("nvidia_smi.") and series["chart"].endswith("_power_draw")
                      and labels == ["time", "power_draw"] and series["units"] in ("W", "mW"), "invalid power chart")
    else:
        check.require(series["chart"] == "system.ram" and "free" in labels and series["units"] in ("MiB", "MB"), "invalid memory chart")
    last = None
    for row in samples:
        stamp = _number(row[0])
        check.require(len(row) == len(labels) and all(_number(v) >= 0 for v in row[1:])
                      and (last is None or stamp == last + step), "Netdata gap or invalid value")
        last = stamp
    check.require(samples[0][0] <= start and last >= end, "Netdata outside profile")


def _power(boards, windows):
    check.require(windows["prefill"]["t_end"] <= windows["decode"]["t_start"], "overlapping power windows")
    report = {}
    for phase in ("prefill", "decode"):
        win = windows[phase]
        a, b, tokens = _number(win["t_start"]), _number(win["t_end"]), _positive(win["tokens"])
        check.require(b - a >= 45, "short power window")
        energy = [0., 0.]
        for board, trace in boards:
            check.require(trace["start"] <= a < b <= trace["end"], "power window outside run")
            step, data = board["update_every"], board["data"]
            check.require(data[0][0] <= a and b <= data[-1][0], "power does not bracket window")
            # Bound either convention for the timestamp of each bucket.
            for edge in (0, 1):
                energy[edge] += math.fsum(w * max(0, min(t + step, b) - max(t, a))
                                          for t, w in ((s - edge * step, v) for s, v in data)) / (1000 if board["units"] == "mW" else 1)
        check.require(min(energy) > 0 and math.isfinite(max(energy)), "invalid power integral")
        report[phase] = dict(tokens=tokens, tok_per_joule=tokens / max(energy), energy_j_range=sorted(energy),
                             envelope_fraction=max(energy) / ((b - a) * 140 * len(boards)))
    return report


def _inspect(doc, worker, expected, routes):
    _equal([doc["accounting_scope"], doc["cross_process_pointer_join"], doc["unexplained_storage_bytes"]],
           ["vllm_resident_tensors_cuda_unique_v1", False, 0], "resident scope")
    unique, ends = {}, {}
    for tensor in doc["resident_tensors"]:
        _equal([tensor["pid"], tensor["process_lifetime"]], worker, "inspection lifetime")
        dev, ptr, size = tensor["device"], _positive(tensor["storage_ptr"]), _positive(tensor["storage_bytes"])
        check.require(dev.startswith("cuda:") and unique.setdefault((dev, ptr), size) == size, "ambiguous CUDA storage")
    for (dev, ptr), size in sorted(unique.items()):
        check.require(ptr >= ends.get(dev, 0), "overlapping CUDA storage")
        ends[dev] = ptr + size
    _equal([sum(unique.values()), doc["resident_bytes"], doc["engram_resident_bytes"]], [expected, expected, 0], "resident bytes")
    _equal(doc["routes_all"], routes, "inspector route census")
    _equal(doc["urtq1_routes"], routes["urtq1"], "URTQ1 census")


def _communicators(phases):
    """Signed deltas across each synchronized communicator warmup. Host and CUDA scopes can overlap."""
    result = {}
    for role in ("tp", "ep"):
        first, last = (phases[f"{role}_pynccl_{suffix}"] for suffix in ("start", "warmup"))
        check.require(first["group"].startswith(role + ":") and _positive(first["world_size"]) == 2, "wrong PyNCCL group")
        _equal([first["group"], first["nccl_version"], first["world_size"]],
               [last["group"], last["nccl_version"], last["world_size"]], "PyNCCL identity")
        before, after = first["cuda"], last["cuda"]
        result[role] = dict(group=first["group"], nccl_version=first["nccl_version"],
                            available_drop=_positive(first["available"]) - _positive(last["available"]),
                            cuda_free_drop=_positive(before["free"]) - _positive(after["free"]),
                            allocated_delta=after["allocated"] - before["allocated"],
                            reserved_delta=after["reserved"] - before["reserved"])
    return result


def _qualify_rank(root, rank, eager, spec, digest, live, buffers):
    def read(kind):
        return profile_json((root / f"{kind}_rank{rank}.json").read_bytes())

    receipt = read("trace")
    memory, profile = ((root / f"{k}_rank{rank}.{ext}").read_bytes() for k, ext in (("memory", "csv"), ("profile", "jsonl")))
    trace = _memory(memory, live["free_floor_bytes"], spec["conditions"]["required_mem_available_bytes"][rank])
    host, job = (check.string(receipt[k], where=k) for k in ("host_id", "job_id"))
    identity = dict(host_id=host, job_id=job, rank=rank, export_sha256=digest, release_sha256=live["release_sha256"])
    _equal(receipt, identity | dict(exit_code=0, memory_sha256=bytes_sha256hex(memory), profile_sha256=bytes_sha256hex(profile)), "trace receipt")
    rows = [profile_json(line) for line in profile.splitlines()]
    sequence = PHASES[:1] + (PYNCCL if live["tp"] == 2 else ()) + PHASES[1:]
    _equal([r["phase"] for r in rows], [p for p in sequence if not eager or p != "graph_capture"], "profile phases")
    phases = {r["phase"]: r for r in rows}
    expected = spec["resident_by_rank"][rank] + buffers
    worker, last = None, trace["start"]
    for row in rows:
        _equal({k: row[k] for k in identity}, identity, "profile identity")
        trace["min_mem_available_bytes"] = min(trace["min_mem_available_bytes"], _positive(row["available"]))
        check.require(trace["min_mem_available_bytes"] >= live["free_floor_bytes"], "phase crossed free floor")
        check.require(last <= _number(row["start"]) <= _number(row["end"]) <= trace["end"], "phase outside memory trace")
        last = row["end"]
        owner, = [p for p in row["processes"] if p["pid"] == row["pid"]]
        current = [_positive(row["pid"]), check.string(owner["process_lifetime"], where="process lifetime")]
        worker = worker or current
        _equal(current, worker, "worker lifetime")
        for proc in row["processes"]:
            for n in (proc["RssAnon"], proc["RssShmem"], proc["smaps_rollup"]["Pss"]):
                check.integer(n, where="process bytes", minimum=0)
        cuda = row["cuda"]
        model = 0 if row["phase"] in ("startup", *PYNCCL, "nccl_init") else expected
        cache = live["kv_cache_bytes"] if model and row["phase"] != "weight_load" else 0
        _equal([cuda["model_bytes"], cuda["kv_bytes"], cuda["unique_bytes"]], [model, cache, model + cache], "unique CUDA bytes")
        limit = spec["conditions"]["required_mem_available_bytes"][rank] - live["free_floor_bytes"]
        pqx_runtime.require_reserved_delta(cuda["reserved"], cuda["allocated"], resident_bytes=model + cache,
                                           max_reserved_delta_bytes=limit - cuda["allocated"])
    load = phases["weight_load"]
    _equal(load["runtime"], spec["runtime"], "runtime identity")
    wkv = load["engram_wkv_bytes"]
    check.require(set(wkv) == {"layers.1.engram.wkv", "layers.14.engram.wkv"} and all(_positive(n) for n in wkv.values()),
                  "missing Engram WKV census")
    routes = load["routes"]
    for counts in routes.values():
        _equal([counts["fallback"], counts["plain"]], [0, 0], "non-native routes")
        _positive(counts["native"])
    check.require(load["activations"] and all(type(a) is str and a and a == b and _positive(n) for a, b, n in load["activations"]),
                  "activation census mismatch")
    pqx_runtime.require_census(load["cuda"]["model_bytes"], routes, expected, urtq_selected=True)
    _equal(phases["kv_init"]["live"], live | dict(eager=eager), "live serve contract")
    prefill = phases["prefill"]
    proof = profile_json((root / "memory_proof.json").read_bytes())
    prompt = _positive(proof["memory_prompt_tokens"])
    check.require(spec["conditions"]["context_tokens"] <= prompt < live["max_model_len"], "prompt does not prove the declared context")
    _equal(prefill["memory_prompt_tokens"], prompt, "worker prompt count")
    if rank == 0:
        _equal(proof, identity | dict(pid=worker[0], memory_prompt_tokens=prompt, end=prefill["end"]), "proof identity")
    h16 = None
    if eager:
        doc = read("inspect")
        _equal([doc["rank"], doc["host_id"]], [rank, host], "inspection identity")
        _inspect(doc, worker, expected, routes)
        if rank == 0:
            h16 = doc["h16"]
            total, matched = _positive(h16["total"]), _positive(h16["matched"])
            check.require(total >= 193 and matched <= total and matched * 193 >= 192 * total
                          and _number(h16["fp32_small_m_bit_equal_pct"]) == 100 and 0 <= _number(h16["h16_rel_l2_error"]) <= 0.005, "H16 parity")
    else:
        _equal(phases["graph_capture"]["graph"], GRAPH, "graph configuration")
        graph = read("graph_replays")
        _equal([graph["pid"], graph["rank"]], [worker[0], rank], "graph worker")
        _positive(graph["replays"])
        check.require(phases["graph_capture"]["end"] <= _number(graph["first_replay_ts"])
                      <= _number(graph["last_replay_ts"]) <= trace["end"], "replay outside graph run")
    board = read("netdata")
    _equal([board["host_id"], board["job_id"], board["rank"]], [host, job, rank], "Netdata identity")
    for key in ("memory", "power"):
        _series(board[key], trace["start"], trace["end"], key == "power")
    comms = _communicators(phases) if live["tp"] == 2 else {}
    summary = receipt | trace | dict(resident_bytes=expected, routes=routes, memory_prompt_tokens=prompt, pynccl=comms, engram_wkv_bytes=wkv)
    return summary, h16, board["power"]


def _probe_parity(eager, graph):
    tokens = eager["tokens"]
    _equal(tokens, graph["tokens"], "graph tokens")
    check.require(len(tokens) == 64 and all(type(t) is int and t >= 0 for t in tokens), "expected 4 x 16 tokens")
    a, b = eager["logprobs"], graph["logprobs"]
    check.require(len(a) == len(b) == len(tokens), "incomplete logprobs")
    error = max(abs(_number(x) - _number(y)) for x, y in zip(a, b))
    check.require(error <= 0.02, "graph logprob difference")
    return dict(tokens=len(tokens), max_logprob_abs_diff=error)


def qualify(export, results):
    spec, digest, live, buffers = _contract(export)
    runs = {}
    for mode in ("eager", "graph"):
        root = results / mode
        ranks, h16, boards = zip(*(_qualify_rank(root, r, mode == "eager", spec, digest, live, buffers) for r in range(live["tp"])))
        check.require(len({row["host_id"] for row in ranks}) == len(ranks) and len({row["job_id"] for row in ranks}) == 1, "rank hosts or jobs differ")
        probe = profile_json((root / "probe.json").read_bytes())
        _equal([probe["job_id"], probe["mode"], probe["export_sha256"]], [ranks[0]["job_id"], mode, digest], "probe identity")
        runs[mode] = dict(ranks=list(ranks))
        if mode == "eager":
            runs[mode]["h16"] = h16[0]
            eager_probe = probe
        else:
            _equal([r["host_id"] for r in ranks], [r["host_id"] for r in runs["eager"]["ranks"]], "host placement")
            runs[mode].update(parity=_probe_parity(eager_probe, probe), power=_power(list(zip(boards, ranks)), probe["windows"]))
    return dict(schema="prismaquant.pqx_stage4_serve.v1", status="PASS", use=spec["use"], export_sha256=digest,
                context_tokens=spec["conditions"]["context_tokens"], runtime=spec["runtime"], serve=live, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(codec.text(qualify(args.export_dir, args.results)))
    except (KeyError, IndexError, TypeError, OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
