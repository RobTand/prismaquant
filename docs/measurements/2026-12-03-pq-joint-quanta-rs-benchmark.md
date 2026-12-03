# pq-joint-quanta-rs: campaign-table kernel before and after

Refs #5661. These numbers compare the Python reference on `origin/main` with the optional
`rust/crates/pq-joint-quanta-rs` engine. All arms ran in one Flux job on dl380g10
(Xeon Gold 6230), Python 3.12.12 (the gate's test venv), 2 cores (`1-2,41-42`) and 16 GiB.
The host was shared with other work; its load is recorded below and no timing is corrected
for it.

| Item | Value |
|---|---|
| Base (before) | `b63c2554fd5cb67259b37e829bdfacceb51610f3` (`origin/main`) |
| Head (after) | `42526cf31b61f4e78a8e4aa26c4d63acfc3dc61c` for the process-level table, profile and Netdata windows (review round 2 changed the bridge and library afterwards; its paired A/B is below) |
| Flux jobs | benchmark `f65DHUNx3No` (`/mnt/shared/flux-jobs/pq-5661/job-bench-jTYuyO/`); paired draw A/B `f65JS3Nj8YX` (`job-micro-rXGGmg/`); paired validate A/B `f654Dh1kykj` (`job-micro-ylA5kn/`, at `31407052edb0`) |
| Library SHA-256 | `48a2ba338a1c5b0f92a60297e146c7a794be18b90024f699dde3d45e06d3fb52`, the same as the check job |
| Command | `bench.py WORKLOAD REPEAT --no-profile` (`bench/profile_baseline.py.txt`) under `/usr/bin/time`; arms interleaved per repetition |

## What was measured, and why one kernel moved

The profile came first (`bench/profile_baseline.py.txt`, whole-call `cProfile`, then unprofiled
timing, because cProfile penalises call-heavy Python and never an FFI call). Real inputs where
they exist: the sealed 234,590-entry GLM parent manifest for `layer_quanta` and `phase_ranges`;
a 78-layer, 32-unit, 2-format campaign for `join_joint_quanta` (4,992 rows). Per-call figures
below come from the benchmark job's Python arm.

| Path | Unprofiled time | Where it goes | Decision |
|---|---|---|---|
| `draw_stack_sample` (E=256, n=32) | 1.2 ms/call | SHA-256 counter stream, Fisher-Yates, `sum` in Python | **Rust** |
| `validate_stack_sample` (E=256) | 35 us/call | `any(...)` over 256 weights, `fsum` | Python: the engine path was built and removed, see below |
| `_horvitz_thompson_stack` | 24 us/call (floor to marshal its inputs: 6.6 us) | `fsum`, a generator per stratum | Python: see below |
| `seal_manifest_bytes` + `canonical_sha256` (32k-entry manifest) | 0.47 s per pair | `json` encoder and `zlib.compress`, both C | Python |
| `phase_ranges` (234,590 entries) | 0.10 s/call | one `entries[i]["bytes"]` loop | Python |
| `layer_quanta` + coverage + seal (real GLM plan) | 5.8 s per run | aarch64 profile: `seal_manifest_bytes` 0.8 of 1.7 s, `phase_ranges` 0.4 s, `json` 0.23 s | Python |
| `join_joint_quanta` (4,992 rows) | 1.1 s per join | `joint_aura_rows.validate_joint_aura_entry` 68%: pickled objects, a third module | Python |
| `merge_payloads` (400 rows) | 0.19 s per merge | `require_equal` canonical-JSON digests: `json` encoder in C | Python |

Marshalling floors (`floors` rows, same job): `json.dumps` of the 234,590-entry manifest takes
0.51 s, five times the whole of `phase_ranges` (0.10 s), so a JSON bridge cannot win there;
extracting only the `bytes` column to a typed array costs 12 ms of the 100 ms, which a plain
`itertools.accumulate` rewrite in Python would match without a library. The seal path spends
its time in `json` and `zlib`; a Rust encoder must also reproduce CPython's `zlib` bytes
exactly, because the sealed `.json.gz` digests are identities. `_horvitz_thompson_stack` costs
24 us and its input floor is 6.6 us, so about 3x is possible at about 3 ms per 156-stack
campaign. It is not ported: `x ** 2` must match glibc `pow` bit for bit and the saving is small
against the campaign.

### The validation kernel was built, hardened and removed

`validate_stack_sample` first ran through the engine (1.46x in an earlier process-level run).
Review required exact-type inputs, one snapshot of the probability mapping and strict replies.
With those in place a paired, interleaved A/B in one process (alternating blocks of 500 calls,
40 rounds per arm; `job-micro-ylA5kn`, commit `31407052edb0`) measured:

| | reference | engine |
|---|---|---|
| minimum block, us/call | 35.9 | 36.2 |
| median block, us/call | 60.4 | 51.9 |

The minimum shows no gain and the median differs by an amount the spread of the blocks (the
median is 1.7x the minimum) does not support. The path was removed from the library, the
bridge and the tests (ABI 2). The state measured is commit `31407052edb0` of this
work, superseded and kept on no branch. The Python `validate_stack_sample` is unchanged.

## Result

Median of 5 runs (join and layerq: 3). `output sha256` is the digest of the call results; it is
identical across all arms of one API, so the engine changes no output bit.

| API | arm | wall s median (min-max) | cpu s median | peak RSS MiB | reps | output sha256 |
|---|---|---|---|---|---|---|
| draw | base | 3.4135 (3.0772-4.7411) | 3.3934 | 206 | 5 | `6934c86e4418` |
| draw | python | 3.8377 (3.1771-4.0414) | 3.8206 | 206 | 5 | `6934c86e4418` |
| draw | rust | 1.9945 (1.8418-2.3972) | 1.9940 | 208 | 5 | `6934c86e4418` |
| ht | base | 1.0641 (0.9338-1.1290) | 1.0638 | 36 | 5 | `a6f319dd24e2` |
| ht | python | 0.9747 (0.9318-1.3378) | 0.9747 | 37 | 5 | `a6f319dd24e2` |
| join | base | 3.2800 (2.8828-3.4842) | 3.2533 | 259 | 3 | `74234e98afe7` |
| join | python | 3.3394 (3.3176-3.3618) | 3.2996 | 259 | 3 | `74234e98afe7` |
| layerq | base | 6.1662 (5.9887-6.7530) | 6.1633 | 386 | 3 | `74234e98afe7` |
| layerq | python | 5.8102 (5.7647-6.4559) | 5.8058 | 386 | 3 | `74234e98afe7` |
| merge | base | 0.9498 (0.8183-1.2974) | 0.9496 | 61 | 5 | `74234e98afe7` |
| merge | python | 0.9703 (0.9171-1.4443) | 0.9700 | 62 | 5 | `74234e98afe7` |
| phase | base | 0.5114 (0.4792-0.6880) | 0.5113 | 213 | 5 | `604b8321fd65` |
| phase | python | 0.5145 (0.4779-0.7152) | 0.5144 | 213 | 5 | `604b8321fd65` |
| seal | base | 2.3848 (2.1870-2.6821) | 2.3844 | 63 | 5 | `74234e98afe7` |
| seal | python | 2.3331 (2.2180-3.0366) | 2.3325 | 63 | 5 | `74234e98afe7` |
| validate | base | 1.4001 (1.3733-1.4975) | 1.3997 | 30 | 5 | `451043175305` |
| validate | python | 1.3862 (1.3619-1.7398) | 1.3857 | 30 | 5 | `451043175305` |

| Call | Base (before) | Engine off | Engine on | Engine on vs base |
|---|---|---|---|---|
| `draw_stack_sample`, 3,120 stacks | 3.41 s (1.09 ms/call) | 3.84 s | 1.99 s (0.64 ms/call) | 1.7x |

Paired draw A/B in one process (`job-micro-rXGGmg`, alternating blocks of 50 calls, 80 rounds
per arm): reference 957 us minimum and 1,140 us median per call, engine 559 us minimum and
658 us median, so 1.71x and 1.73x. The process-level rows carry the process's whole noise;
the base and engine-off arms run the same code and differ by up to 12% in this run, so read
the draw row as a ratio of about 1.7x to 1.9x. Peak RSS is unchanged to the MiB (206 vs 208 MiB).
Per campaign (156 stacks) the engine saves about 0.09 s of `draw_stack_sample`. This is a small
win on a small path; it is not a campaign speedup.

The process-level table and the first paired A/B were taken at `42526cf3`. Review then added
a pass that checks the caller's own weights, ids, count, seed and stack name for exact types
before any conversion, interrupt-safe descriptor handling and write-only output buffers. The
paired draw A/B repeated at the final code (`f65VoGPkrcw`, `job-micro-CU7gS3`, same method)
gave reference 942 us minimum and 1,090 us median per call, engine 598 us minimum and 690 us
median: 1.58x on both. The exact-type pass costs about 40 us per call, which is the difference
from 1.71x.

### Whole-call cProfile, before and after

`cProfile` over 3,120 draws (profile time is inflated by call counts, so read the ratio and the
call counts, not the seconds):

| Workload | Python | Engine | Function calls |
|---|---|---|---|
| `draw` | 7.09 s | 3.21 s | 11,472,242 -> 5,850,002 |

Before, `draw_stack_sample` spent 2.38 s in `_permute`, 1.49 s in `_keystream` and 0.96 s in the
`size_sha256` string join. After, `joint_quanta_rs.draw` takes 1.22 s of the 3.19 s (building the
input array, the reply invariants and the single FFI call); the rest is the reference's own
size validation, the digest and building the result dictionary.

### Netdata host telemetry

Three disjoint windows with absolute Unix timestamps, queried inside the job with
`curl -s "http://localhost:19999/api/v1/data?chart=system.cpu&after=<A>&before=<B>&points=<B-A>&group=average&format=json&options=jsonwrap"`.
The aggregation interval Netdata reports is `view_update_every` = 1 s for every window (one
point per second, tier 0). The post window was queried after a 125 s wait so it closes before
the query. Mean busy CPU is the sum of every `system.cpu` dimension except `iowait`.

| Window | after | before | Points | Mean busy CPU | Min-max |
|---|---|---|---|---|---|
| pre | 1796270452 | 1796270571 | 120 | 74.5% | 59.7-87.8% |
| during (the timed run) | 1796270573 | 1796271037 | 465 | 64.4% | 31.7-88.2% |
| post | 1796271038 | 1796271157 | 120 | 63.9% | 41.9-83.2% |

The job used 4 of the host's 80 logical CPUs. The host CPU series records the load present
during the run; it does not isolate how that load affected any one arm. The untruncated
responses are `netdata-pre.json`, `netdata-during.json` and `netdata-post.json` in the job
directory, with the requested windows in `netdata-windows.txt`.

## Parity

`tests/test_joint_quanta_rs.py` with the engine on, `PQ_JOINT_QUANTA_RS_CASES=3000`, fixed seed,
also under `python -O` (the differential checks raise `AssertionError` through a helper, not
`assert`):

| Kernel | Cases | Engine answered | Reference refused | Census (engine not asked) | Ineligible seed type |
|---|---|---|---|---|---|
| `draw_stack_sample` | 3,000 | 1,068 of 1,068 eligible successes | 850 | 560 | 522 (`bool`, `float`: Python ran) |

Every case compares the exception type and message or the full return value with the Python
reference. Inputs cover 2-300 experts, equal, tied, zero-heavy, `1e+-300`-wide and denormal
weights, non-ASCII names, `bool`, float and `2**70` seeds, and NaN, infinite and negative weights.
Separate cases cover an int-subclass seed that changes every time it is read, an `int` stack name
and a lone-surrogate stack name: each runs the reference in `auto` and raises in `rust`.
