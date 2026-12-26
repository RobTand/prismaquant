# Digest Consolidation Final Closure Audit (`#1301` / `#2544`)

- **Audited final `main` commit:** `fe10ddd128fed31f35771e8d87721d09ee64565b`
- **Audit date:** 2026-12-09
- **Machine-checked ledger:** `docs/audits/digest_closure_audit_2544.json`
This extract counts 30 retained scopes, 32 calls and 14 files.
The original audit and baseline hash describe the earlier checkout.
The [ledger](digest_closure_audit_2544.json) separates the historical totals from the retained inventory.
A removed scope does not prove a digest migration.

## Completed Consolidation Wave PRs

| Slice | PR | Merge Commit | Issues | Migrated Scope | Parity Test |
|---|---|---|---|---|---|
| Slice 2 | `#6131` | `eaac754d99aa` | `#2541`, `#1301` | 14 `tools/` files (23 sorted-JSON calls) | `tests/test_digest_slice2_tool_json_1301.py` |
| Slice 1 | `#6136` | `196edf4deb60` | `#2646` (closed), `#2541`, `#1301` | 9 `prismaquant/` files (14 calls) + `reconciliation_2646_closure` | `tests/test_digest_slice1_value_json_1301.py` |
| Slice 3 | `#6141` | `935977377ba8` | `#2542`, `#1301` | 5 `prismaquant/` files (12 raw `hashlib` calls) | `tests/test_digest_slice3_pkg_hash_2542.py` |
| Slice 4 | `#6144` | `4059e8fbf9bf` | `#2542`, `#1301` | 14 `tools/` files (42 calls) | `tests/test_digest_slice4_tool_hash_2542.py`, `tests/test_digest_slice4_tool_consumers_2542.py` |
| Slice 5 | `#6145` | `fd21ce7a2d55` | `#2542`, `#1301` | 9 `tools/` bench/replay files (24 calls) | `tests/test_digest_slice5_tool_bench_2542.py` |
| Slice 6 | `#6153` | `514d3abf0d42` | `#2543`, `#1301` | 6 standalone/gold `tools/` files (18 calls) | `tests/test_digest_slice6_standalone_gold_2543.py` |
| Slice 7A | `#6159` | `fe10ddd128fe` | `#2541`, `#1301` | Final 2 `JsonProfile`s + `blake2b_16_hex` + 4 `prismaquant/` files (8 calls) + 3 `digests.py` pins | `tests/test_digest_slice7a_final_profiles_2541.py` |

## Retained scopes

| Category | Files | Scopes | Calls |
|---|---:|---:|---:|
| Standalone programs and kernels | 10 | 23 | 24 |
| Guarded reads and tensor streams | 2 | 5 | 5 |
| Deprecated GGUF | 1 | 1 | 2 |
| Import constraints | 1 | 1 | 1 |
