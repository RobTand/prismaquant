import json
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path


HERE = Path(__file__).resolve().parent
UNIT = "pq_stage_b_render_unit"
GPU = {"kernel", "gpu_memcpy", "gpu_memset"}
COPIES = {"aten::copy_", "aten::_to_copy"}


def sync_gaps(events):
    units = []
    devices = defaultdict(list)
    ops = defaultdict(list)
    syncs = []
    for event in events:
        if event.get("ph") != "X" or event["dur"] <= 0:
            continue
        start = event["ts"]
        end = start + event["dur"]
        pid, tid = event["pid"], event["tid"]
        name, cat = event.get("name"), event.get("cat")
        if name == UNIT and cat == "user_annotation":
            units.append((start, end, pid, tid))
        elif cat in GPU:
            devices[pid].append((start, end))
        elif cat == "cpu_op" and (name == "aten::item" or name in COPIES):
            ops[pid, tid, "item" if name == "aten::item" else "copy"].append((start, end))
        elif cat == "cuda_runtime" and name == "cudaStreamSynchronize":
            syncs.append((start, end, pid, tid))

    if len(units) != 1 or len(devices) != 1:
        raise ValueError("Use a trace with one render unit and one GPU.")
    lo, hi, pid, tid = units[0]
    busy = []
    for start, end in sorted(next(iter(devices.values()))):
        if start >= hi or end <= lo:
            continue
        start, end = max(start, lo), min(end, hi)
        if busy and start <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], end)
        else:
            busy.append([start, end])
    if not busy:
        raise ValueError("The trace has no GPU activity in the render unit.")
    starts = [start for start, _ in busy]
    parents = {}
    for label in ("item", "copy"):
        spans = sorted(ops[pid, tid, label])
        parents[label] = [start for start, _ in spans], list(accumulate(
            (end for _, end in spans), max))

    host_us = Counter()
    calls = Counter()
    gaps = defaultdict(set)
    for start, end, process, thread in syncs:
        if (process, thread) != (pid, tid) or start < lo or end > hi:
            continue
        for label, (op_starts, op_ends) in parents.items():
            index = bisect_right(op_starts, start) - 1
            if index >= 0 and end <= op_ends[index]:
                break
        else:
            label = "other"
        host_us[label] += end - start
        calls[label] += 1
        # test_shared_gap checks both boundaries and the single shared gap.
        after = bisect_right(starts, end)
        if 0 < after < len(busy) and busy[after - 1][1] <= end:
            gaps[busy[after - 1][1], starts[after]].add(label)

    idle_us = Counter()
    for (start, end), labels in gaps.items():
        idle_us["+".join(sorted(labels))] += end - start
    return {
        "render_us": hi - lo,
        "host_us": dict(host_us), "calls": dict(calls),
        "gaps": [[start, end, sorted(labels)] for (start, end), labels in sorted(gaps.items())],
        "idle_us": dict(idle_us),
    }


def test_shared_gap():
    events = json.loads((HERE / "fixtures/stage_b_sync_gaps_export_stall.json").read_text())["traceEvents"]
    result = sync_gaps(events)
    # Two calls share one idle interval.
    assert result["calls"] == {"item": 1, "copy": 1}
    assert result["gaps"] == [[10, 30, ["copy", "item"]]]
    assert result["idle_us"] == {"copy+item": 20}
    assert result["host_us"] == {"item": 10, "copy": 6}
    # Remove the export stall after the render unit. The totals must not change.
    assert sync_gaps(e for e in events if e["ts"] < 100) == result


def test_overlap():
    events = json.loads((HERE / "fixtures/stage_b_sync_gaps_item_copy_overlap.json").read_text())["traceEvents"]
    result = sync_gaps(events)
    # The nested copy does not take the item call.
    assert result["calls"] == {"item": 2, "copy": 1}
    assert result["gaps"] == [[30, 50, ["item"]], [55, 60, ["copy"]]]
    assert result["idle_us"] == {"item": 20, "copy": 5}
    assert result["host_us"] == {"item": 20, "copy": 3}


def test_gap_return_boundaries():
    events = json.loads((HERE / "fixtures/stage_b_sync_gaps_export_stall.json").read_text())["traceEvents"]
    sync = next(e for e in events if e.get("name") == "cudaStreamSynchronize")
    sync["ts"], sync["dur"] = 5, 5
    assert sync_gaps(events)["gaps"] == [[10, 30, ["copy", "item"]]]
    sync["dur"] = 4
    assert sync_gaps(events)["gaps"] == [[10, 30, ["copy"]]]
    sync["ts"], sync["dur"] = 29, 1
    assert sync_gaps(events)["gaps"] == [[10, 30, ["copy"]]]


def test_cli_uses_configured_paths(tmp_path):
    import hashlib
    import subprocess
    import sys

    reader = tmp_path / "reader.py"
    reader.write_text(
        "import hashlib, json, pathlib, sys\n"
        "trace = pathlib.Path(sys.argv[1]).read_bytes()\n"
        "assert hashlib.sha256(trace).hexdigest() == sys.argv[2]\n"
        "for event in json.loads(trace)['traceEvents']:\n"
        "    json.JSONDecoder().raw_decode(json.dumps(event))\n"
        "pathlib.Path(sys.argv[3]).write_text('{}')\n"
    )
    for name, expected in (("stage_b_sync_gaps_export_stall.json", [[10, 30, ["copy", "item"]]]),
                           ("stage_b_sync_gaps_item_copy_overlap.json", [[30, 50, ["item"]], [55, 60, ["copy"]]])):
        trace = tmp_path / name
        trace.write_bytes((HERE / "fixtures" / name).read_bytes())
        output = tmp_path / (name + ".result")
        digest = hashlib.sha256(trace.read_bytes()).hexdigest()
        subprocess.run([sys.executable, __file__, str(reader), str(trace), digest, str(output)], check=True)
        result = json.loads(output.read_text())
        assert result["trace_sha256"] == digest
        assert result["gaps"] == expected


def test_record_separates_host_time_from_idle():
    record = (HERE.parent / "docs/measurements/pq1368-stage-b-scalar-sync-gaps.md").read_text()
    assert "| Host waits, item / copy (ms) | GPU gaps, item / copy (ms) |" in record
    assert "| prof-3 | 11.725 | 3,346.510 | 736.454 | 736.415 / 0 | 214.390 / 0 | 825 | Not estimated |" in record


if __name__ == "__main__":
    import argparse
    import gzip
    import runpy
    import sys
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    parser = argparse.ArgumentParser(description="Measure render sync gaps in microseconds.")
    parser.add_argument("reader", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.reader.is_file():
        parser.error("The bounded Chrome trace reader is not available.")

    events = []
    decode = json.JSONDecoder.raw_decode
    path_open = Path.open

    def capture(decoder, *pos, **kw):
        event, end = decode(decoder, *pos, **kw)
        if isinstance(event, dict) and event.get("ph") == "X":
            if event.get("cat") in GPU or event.get("name") in COPIES | {
                UNIT, "aten::item", "cudaStreamSynchronize",
            }:
                events.append({k: event[k] for k in ("ph", "cat", "ts", "dur", "pid", "tid", "name") if k in event})
        return event, end

    def open_trace(path, mode="r", *pos, **kw):
        # Keep the reader's hash on the compressed file.
        if path == args.trace and path.suffix == ".gz" and mode == "r":
            return gzip.open(path, "rt", encoding="utf-8")
        return path_open(path, mode, *pos, **kw)

    with TemporaryDirectory() as temporary:
        argv = [str(args.reader), str(args.trace), args.sha256, str(Path(temporary) / "summary.json")]
        with (
            patch.object(sys, "argv", argv),
            patch.object(Path, "open", open_trace),
            patch.object(json.JSONDecoder, "raw_decode", capture),
        ):
            runpy.run_path(str(args.reader), run_name="__main__")
    args.output.write_text(json.dumps({"trace_sha256": args.sha256, **sync_gaps(events)}))
