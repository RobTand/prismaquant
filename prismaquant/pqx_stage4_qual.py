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
from .model_profiles.structure import load_structure_spec
from .pqx_export import SCHEMA, serve_modes
from .pqx_tiered_solve import deployment, engine_settings, rank_budget
from .pqx_topology import native_wkv
from .spark_mem_probe import GRAPH, PARITY_PROMPTS, WINDOWS
from .spark_mem_profile import H16_REL_L2, H16_ROWS, HEADER, PHASES, PYNCCL, REPLAY_COUNTERS, profile_json
from .urtq_names import MXL1_TOKEN
from .urtq_spec import MOE_BOUNDARY_TOKENS, PQX_TOKENS, PQX_V11_TOKENS, URTQ1_QUARTER_RATES_TOKEN

check = Contract(prefix="PQX Stage 4: ")
_positive = partial(check.integer, where="count", minimum=1)
_V11_ALLOWED = PQX_V11_TOKENS - {"rtq1", "extended_half_rates", "period16_mask", "arbitrary_period16_mask"}
PINS = dict(image_digest="sha256:a6b4a510100b2bfbfabce652cafa56e5c6eeeb0f1849510a253cd942db27e44d",
            wheel_sha256=pqx_runtime.V2_WHEEL_SHA256, vllm_version="0.36.0rc1.dev564+gfc6955592")


def _equal(got, expected, where):
    check.require(exact_json_equals(got, expected), f"{where} differs")


def _number(value):
    check.require(type(value) in (int, float) and math.isfinite(value), "expected a finite number")
    return value


def _contract(export):
    raw = (export / "export.json").read_bytes()
    spec = profile_json(raw)
    _equal(spec["schema"], SCHEMA, "export schema")
    topology, cond, weights = spec["topology"], spec["conditions"], spec["resident_by_rank"]
    check.require(topology in ("tp1", "tp2") and len(weights) == int(topology[-1]), "wrong world")
    _equal(spec["delta_bytes"], [0] * (len(weights) + 1), "export bytes")
    release_spec = load_structure_spec("deepseek_v41").release
    memory = release_spec.memory
    tp1 = topology == "tp1"
    budget = cond | dict(runtime=True, mem_available_bytes=max(cond["required_mem_available_bytes"]))
    if cond["free_floor_bytes"] != memory["free_floor_bytes"]:
        _equal(spec["use"], "experiment", "lower floor arm use")
        budget["target_resident_bytes"] = [int(spec["arm"].removeprefix("pact-"))]
        check.require(spec["arm"].startswith("pact-") and weights[0] <= budget["target_resident_bytes"][0], "wrong experiment")
    caps, outside, _ = rank_budget(budget, {"release_topology": topology}, memory)
    required = [_positive(w) + extra + cond["free_floor_bytes"] for w, extra in zip(weights, outside, strict=True)]
    _equal(cond["required_mem_available_bytes"], required, "rank budget")
    check.require(all(w <= cap for w, cap in zip(weights, caps, strict=True)), "rank exceeds admission_limit_bytes")
    check.require(cond["context_tokens"] < cond["max_model_len"] and all(sum(w) <= cond["max_model_len"] for w in WINDOWS.values()),
                  "engine cannot hold the probe workload")
    tokens = spec["must_understand"]
    check.require(isinstance(tokens, list) and all(type(t) is str for t in tokens) and len(set(tokens)) == len(tokens)
                  and "urtq1" in tokens and set(tokens) & MOE_BOUNDARY_TOKENS == {dict(release_spec.moe_boundaries)[topology]},
                  "unsupported PQX 1.1 must_understand")
    if exact_json_equals(spec["runtime"], pqx_runtime.PIN_MXL1):
        allowed = _V11_ALLOWED if URTQ1_QUARTER_RATES_TOKEN in tokens else PQX_TOKENS
        check.require(set(tokens) <= allowed, "unsupported PQX must_understand")
        if MXL1_TOKEN in tokens:
            _equal(spec["use"], "experiment", "routed MXL1 arm use")
        pins = PINS | dict(wheel_sha256=pqx_runtime.MXL1_WHEEL_SHA256)
    else:
        check.require(MXL1_TOKEN not in tokens, "MXL1 must_understand requires PIN_MXL1")
        check.require(URTQ1_QUARTER_RATES_TOKEN in tokens and set(tokens) <= _V11_ALLOWED, "unsupported PQX 1.1 must_understand")
        _equal(spec["runtime"], pqx_runtime.PIN_V2, "runtime pin")
        pins = PINS
    wkv = (157_440_000 if native_wkv(tokens) else 314_572_800) // len(weights)
    tables = [dict(tensor=k, tier=v) for k, v in spec["tables"].items()]
    modes = serve_modes(tables, "embed.weight")
    _equal(cond["embed_mode"], modes["PQX_EMBED_MODE"], "export embed_mode")
    sums = (export / "release" / "SHA256SUMS").read_bytes()
    check.require(sums.strip(), "empty SHA256SUMS")
    release = bytes_sha256hex(sums)
    start = deployment(cond, topology, memory)
    env = start["env"] | modes | dict(PQX_RELEASE_SHA256=release)
    _equal(spec["serve"], dict(env=env, args=["--load-format", "pqx", "--language-model-only", *start["args"]]), "serve contract")
    live = pins | dict(release_sha256=release, max_model_len=cond["max_model_len"], admission_limit_bytes=cond["admission_limit_bytes"],
                       sequences=cond["sequences"], tp=len(weights), expert_parallel=False, prefix_caching=False,
                       kv_cache_bytes=cond["kv_cache_bytes"], num_blocks=cond["kv_cache_bytes"] // memory["v1_pages"]["block_bytes"],
                       free_floor_bytes=cond["free_floor_bytes"], embed_mode=cond["embed_mode"], engram_mode=modes["PQX_ENGRAM_MODE"],
                       **engine_settings(topology, memory))
    buffers = (memory["envelopes"]["tp1"] if tp1 else memory["tp2_projection"])["runtime_buffer_bytes"]
    return spec, bytes_sha256hex(raw), live, buffers, wkv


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
    check.require(peak <= required - floor, "peak UMA exceeds rank budget")
    return dict(start=start, end=end, baseline_bytes=baseline, swap_free_start=swap0, min_mem_available_bytes=minimum,
                peak_uma_used_bytes=peak, peak_anon_bytes=peak_anon)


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


def _workload(work, requests, prompt, completion):
    _equal([work["requests"], work["prompt_tokens"], work["completion_tokens"]], [requests, prompt, completion], "observed workload")
    start, end = _number(work["t_start"]), _number(work["t_end"])
    check.require(start < end, "invalid workload interval")
    return start, end


def _power(boards, windows):
    check.require(windows["prefill"]["t_end"] <= windows["decode"]["t_start"], "overlapping power windows")
    report = {}
    for phase, (size, generated) in WINDOWS.items():
        win = windows[phase]
        requests = _positive(win["requests"])
        a, b = _workload(win, requests, size * requests, generated * requests)
        tokens = win["prompt_tokens" if phase == "prefill" else "completion_tokens"]
        _equal(win["tokens"], tokens, "window tokens")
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
        report[phase] = win | dict(tok_per_joule=tokens / max(energy), energy_j_range=sorted(energy),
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


def _h16(cases, tokens):
    """Each kind of routed layer keeps its bits up to the H16 row count. There URTQ1 must change to H16, within the limit.
    MXL1 has no H16 mode, so a layer without URTQ1 must keep its bits there too."""
    kinds = [set(case["codecs"]) for case in cases]
    check.require(cases and all(kind and kind <= {"urtq1", "mxl1"} for kind in kinds)
                  and any("mxl1" in kind for kind in kinds) == (MXL1_TOKEN in tokens), "H16 probe does not cover the routed codecs")
    for case, kind in zip(cases, kinds):
        matched, error = _positive(case["matched"]), _number(case["h16_rel_l2_error"])
        check.require(case["total"] == H16_ROWS and H16_ROWS - 1 <= matched <= H16_ROWS and _number(case["fp32_small_m_bit_equal_pct"]) == 100
                      and (0 < error <= H16_REL_L2 if "urtq1" in kind else error == 0), f"H16 parity of {case['layer']}")
    return cases


def _pynccl_phases(groups, tp):
    if tp == 1:
        _equal(groups, None, "TP1 PyNCCL")
        return ()
    owners = groups["owners"]
    if groups["disabled"] is True:
        _equal(owners, {"tp": None, "ep": None}, "disabled PyNCCL")
        return ()
    check.require(groups["disabled"] is False and owners["tp"] == "tp" and owners["ep"] in ("tp", "ep", None),
                  "invalid PyNCCL owners")
    return PYNCCL if owners["ep"] == "ep" else PYNCCL[:2]


def _communicators(phases):
    """Signed deltas across each synchronized communicator warmup. Host and CUDA scopes can overlap."""
    result = {}
    for role in ("tp", "ep"):
        if f"{role}_pynccl_start" not in phases:
            continue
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


def _qualify_rank(root, rank, eager, spec, digest, live, buffers, wkv, probe, proof):
    def read(kind):
        return profile_json((root / f"{kind}_rank{rank}.json").read_bytes())

    receipt = read("trace")
    memory, profile = ((root / f"{k}_rank{rank}.{ext}").read_bytes() for k, ext in (("memory", "csv"), ("profile", "jsonl")))
    required = spec["conditions"]["required_mem_available_bytes"][rank]
    limit = required - live["free_floor_bytes"]
    trace = _memory(memory, live["free_floor_bytes"], required)
    host, job = (check.string(receipt[k], where=k) for k in ("host_id", "job_id"))
    identity = dict(host_id=host, job_id=job, rank=rank, export_sha256=digest, release_sha256=live["release_sha256"])
    _equal(receipt, identity | dict(exit_code=0, memory_sha256=bytes_sha256hex(memory), profile_sha256=bytes_sha256hex(profile)), "trace receipt")
    rows = [profile_json(line) for line in profile.splitlines()]
    phases = {r["phase"]: r for r in rows}
    groups = phases["nccl_init"]["pynccl"]
    sequence = PHASES[:1] + _pynccl_phases(groups, live["tp"]) + PHASES[1:]
    _equal([r["phase"] for r in rows], [p for p in sequence if not eager or p != "graph_capture"], "profile phases")
    expected = spec["resident_by_rank"][rank] + buffers
    worker, last = None, trace["start"]
    for row in rows:
        _equal({k: row[k] for k in identity}, identity, "profile identity")
        trace["min_mem_available_bytes"] = min(trace["min_mem_available_bytes"], _positive(row["available"]))
        check.require(trace["min_mem_available_bytes"] >= live["free_floor_bytes"], "phase crossed free floor")
        swap = check.integer(row["swap_free"], where="phase free swap", minimum=0)
        used = trace["baseline_bytes"] - row["available"] + max(0, trace["swap_free_start"] - swap)
        trace["peak_uma_used_bytes"] = max(trace["peak_uma_used_bytes"], used)
        check.require(used <= limit, "phase peak UMA exceeds rank budget")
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
        check.integer(cuda["workspace_bytes"], where="workspace bytes", minimum=0, maximum=cuda["allocated"])
        pqx_runtime.require_reserved_delta(cuda["reserved"], cuda["allocated"], resident_bytes=model + cache,
                                           max_reserved_delta_bytes=limit - cuda["allocated"])
    load = phases["weight_load"]
    _equal(load["runtime"], spec["runtime"], "runtime identity")
    _equal(load["engram_wkv_bytes"], {f"layers.{i}.engram.wkv": wkv for i in (1, 14)}, "Engram WKV census")
    routes = load["routes"]
    for codec_name, counts in routes.items():
        if codec_name == "bf16":
            _equal([counts["fallback"], counts["native"]], [0, 0], "invalid BF16 routes")
            _positive(counts["plain"])
        else:
            _equal([counts["fallback"], counts["plain"]], [0, 0], "non-native routes")
            _positive(counts["native"])
    check.require(("mxl1" in routes) == (MXL1_TOKEN in spec["must_understand"]),
                  "MXL1 route census differs from must_understand")
    check.require(load["activations"] and all(type(a) is str and a and a == b and _positive(n) for a, b, n in load["activations"]),
                  "activation census mismatch")
    pqx_runtime.require_census(load["cuda"]["model_bytes"], routes, expected, urtq_selected=True)
    _equal(phases["kv_init"]["live"], live | dict(eager=eager), "live serve contract")
    prefill, decode = phases["prefill"], phases["decode"]
    prompt = _positive(proof["memory_prompt_tokens"])
    check.require(spec["conditions"]["context_tokens"] <= prompt < live["max_model_len"], "prompt does not prove the declared context")
    _equal(prefill["memory_prompt_tokens"], prompt, "worker prompt count")
    sequences = live["sequences"]
    _equal([proof["requests"], prefill["requests"]], [sequences, sequences], "concurrent requests")
    start, end = _workload(probe["memory"], sequences, sequences * prompt, sequences)
    a, b = _workload(probe["parity"], len(PARITY_PROMPTS), sum(PARITY_PROMPTS), 16 * len(PARITY_PROMPTS))
    check.require(trace["start"] <= start <= prefill["start"] <= prefill["end"] <= end <= a
                  <= _number(decode["t_start"]) < _number(decode["t_end"]) <= decode["start"] <= decode["end"] <= b <= trace["end"],
                  "worker outside request interval")
    if rank == 0:
        _equal(proof, identity | dict(pid=worker[0], memory_prompt_tokens=prompt, requests=sequences, end=prefill["end"]), "proof identity")
    if eager:
        doc = read("inspect")
        _equal([doc["rank"], doc["host_id"]], [rank, host], "inspection identity")
        _inspect(doc, worker, expected, routes)
        trace.update(h16=_h16(phases["warmup"].get("h16") or [], spec["must_understand"]))
    else:
        _equal(phases["graph_capture"]["graph"], GRAPH, "graph configuration")
        before = check.integer(decode["replays_before"], where="replays before", minimum=0)
        after = check.integer(decode["replays_after"], where="replays after", minimum=0)
        check.require(after > before, "no graph replay during real decode")
        graphs_before = check.integer(decode.get("graphs_before"), where="measured graphs before", minimum=before)
        graphs_after = check.integer(decode.get("graphs_after"), where="measured graphs after", minimum=graphs_before + (after - before))
        _equal(decode.get("unmeasured_replays"), 0, "unmeasured graph replays")
        allocated = decode.get("replay_allocations")
        _equal(allocated, dict.fromkeys(REPLAY_COUNTERS, 0), "allocations in graph replays")
        check.require(b <= _number(probe["windows"]["prefill"]["t_start"]), "power window overlaps parity")
        trace.update(replays_before=before, replays_after=after, replay_delta=after - before,
                     graphs_before=graphs_before, graphs_after=graphs_after,
                     graph_replay_delta=graphs_after - graphs_before, unmeasured_replays=0, replay_allocations=allocated)
    board = read("netdata")
    _equal([board["host_id"], board["job_id"], board["rank"]], [host, job, rank], "Netdata identity")
    for key in ("memory", "power"):
        _series(board[key], trace["start"], trace["end"], key == "power")
    summary = receipt | trace | dict(resident_bytes=expected, routes=routes, memory_prompt_tokens=prompt, requests=sequences,
                                     pynccl_groups=groups, pynccl=_communicators(phases), engram_wkv_bytes=load["engram_wkv_bytes"])
    return summary, board["power"]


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
    spec, digest, live, buffers, wkv = _contract(export)
    runs = {}
    for mode in ("eager", "graph"):
        root = results / mode
        probe = profile_json((root / "probe.json").read_bytes())
        proof = profile_json((root / "memory_proof.json").read_bytes())
        ranks, boards = zip(*(_qualify_rank(root, r, mode == "eager", spec, digest, live, buffers, wkv, probe, proof)
                              for r in range(live["tp"])))
        check.require(len({row["host_id"] for row in ranks}) == len(ranks) and len({row["job_id"] for row in ranks}) == 1, "rank hosts or jobs differ")
        _equal(ranks[-1]["pynccl_groups"], ranks[0]["pynccl_groups"], "rank PyNCCL owners")
        _equal([probe["job_id"], probe["mode"], probe["export_sha256"]], [ranks[0]["job_id"], mode, digest], "probe identity")
        runs[mode] = dict(ranks=list(ranks), memory=probe["memory"], parity_work=probe["parity"])
        if mode == "eager":
            eager_probe = probe
        else:
            _equal([r["host_id"] for r in ranks], [r["host_id"] for r in runs["eager"]["ranks"]], "host placement")
            _equal(ranks[0]["pynccl_groups"], runs["eager"]["ranks"][0]["pynccl_groups"], "mode PyNCCL owners")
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
