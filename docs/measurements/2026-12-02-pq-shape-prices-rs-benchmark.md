# Native shape-price core: parity and benchmark (PQ #5645)

**Result: the native path is correct and slower. Leave it off.** `pq-shape-prices-rs`
matches the Python reference on every differential case, and it is slower end to end in six of seven
cases (1.2x to 22x) and level on the largest operator batch (1.05x faster, inside run-to-run noise). On validation and operator derivation the Rust core
itself is faster than the Python reference. The JSON that crosses the process boundary costs more than the Rust core saves.
Default behaviour is unchanged: the bridge is opt-in and off.

## What was measured

Code: `01da2c25baf47af9552c68b21f0b0dd66e7a3cae`, pushed on branch `prismaquant-5645-pq-shape-prices-rs`.
Flux job `f63F29cWQbR` (`/mnt/shared/flux-jobs/pq-5645-bench5`) on dl380g10, 2 cores, 8 GiB,
x86_64, CPython 3.12.12 (the gate's test venv), Rust 1.99.1, release profile with LTO.
Binary SHA-256 `6481a22fa22bee9b3a21a618a9dda392070ce1cc469495cd7d61f1c1398b62f6`.
Each case ran in a fresh process; the table gives the median of five repeats. "Before" is the
Python reference with the native core off. "After" selects the binary through
`PQ_SHAPE_PRICES_RS` and includes the whole bridge: type check, JSON encode, process spawn,
binary run and decode. CPU time counts the process and its children. RSS is the Python process's
peak (`ru_maxrss`); the binary's own peak is in the second table. The box is shared: an earlier
run of the same crate (`pq-5645-bench4`) moved single cells by up to 1.5x. The ranking did not change.

| Case | Before wall (s) | After wall (s) | Change | Before CPU (s) | After CPU (s) | Before RSS (MiB) | After RSS (MiB) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Validate a table (`_parse_shape_table`), rows: 100 | 0.0017 | 0.0042 | 2.46x slower | 0.00 | 0.00 | 29 | 30 |
| Validate a table (`_parse_shape_table`), rows: 5,000 | 0.0795 | 0.1588 | 2.00x slower | 0.08 | 0.15 | 34 | 38 |
| Validate a table (`_parse_shape_table`), rows: 50,000 | 1.1327 | 1.7597 | 1.55x slower | 1.12 | 1.79 | 104 | 124 |
| Price keys (`lookup_many`) on a 5,000-row table, keys: 2,000 | 0.0073 | 0.1599 | 21.83x slower | 0.01 | 0.17 | 33 | 40 |
| Price keys (`lookup_many`) on a 5,000-row table, keys: 20,000 | 0.0798 | 0.3346 | 4.19x slower | 0.08 | 0.35 | 41 | 53 |
| Derive unit operators (`served_operator`), units: 500 | 0.0581 | 0.0708 | 1.22x slower | 0.06 | 0.07 | 30 | 33 |
| Derive unit operators (`served_operator`), units: 5,000 | 0.6396 | 0.6073 | 1.05x faster | 0.64 | 0.63 | 50 | 95 |

## Where the time goes

One native call, split with the same bridge steps (`benchmark.py`, `breakdown`). "Type check"
is the exact-type walk that refuses tuples and number subclasses. "Binary" is the whole child
process: spawn, read, parse, validate, write. Binary RSS is GNU time's `%M`.

| Request | Request (MiB) | Encode (s) | Type check (s) | Binary (s) | Decode (s) | Binary RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| parse 50000 rows | 22.0 | 0.559 | 0.294 | 0.392 | 0.006 | 173 |
| lookup 20000 keys on 5000 rows | 2.8 | 0.060 | 0.071 | 0.119 | 0.025 | 43 |
| operators 5000 units | 10.9 | 0.118 | 0.146 | 0.247 | 0.001 | 69 |

On 50,000 rows the binary needs 0.39 s for work the reference does in 1.13 s. Encoding the
22 MiB request and checking its types add 0.85 s before the binary starts. A key lookup in
Python is a dict hit, so the lookup case spends its time shipping the 5,000-row table to the binary on
every call. The 2,000-key case shows this most: 0.0073 s in Python against 0.16 s.

What would change the result: an in-process binding (no JSON, no spawn), or moving the bootstrap
(`measured_runtime_prices.bootstrap_sum`, 10,000 draws per call, not part of this issue) into the
crate. The shape-price code itself is not CPU-bound enough to pay for a process boundary.

## Parity

`tests/test_shape_prices_rs.py` runs the reference and the binary on the same inputs:

- Tables: random valid tables (dense and routed shapes, two families, one to three regimes, optional
  pool), then one to three random mutations (bool, float, NaN, 2**70, empty, whitespace including
  U+001C and U+3000, wrong shape, deleted or extra field, duplicate row). The reference outcome decides:
  a refusal needs a native decline, and an accept needs an identical table and an identical
  identity SHA-256.
- Lookups: 12 random keys per table (row hit, pool hit, miss), compared as whole `PricedTime` values.
- Operators: 8 random units per case (single, fused, expert stacks, broken stacks, junk dims),
  tensor-parallel 1, 2 or 4. The accept or refuse decision and the shape string must match.

Two properties hold by construction. The binary may decline what the reference accepts (big
integers, lone surrogates); the caller then runs the reference. It may not accept what the reference
refuses; every parity case checks that. A binary that exits nonzero, or that does not match its
SHA-256 pin, is an error and never a silent fallback.

The Flux run counts are recorded in the pull request thread: crate lint/build/test, the parity suite
at 20,000 cases per test, and every consumer of `shape_runtime_prices` with the native core on and off.
