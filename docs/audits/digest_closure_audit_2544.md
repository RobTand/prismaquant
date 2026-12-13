# Digest Consolidation Final Closure Audit (`#1301` / `#2544`)

- **Audited final `main` commit:** `fe10ddd128fed31f35771e8d87721d09ee64565b`
- **Audit date:** 2026-12-09
- **Machine-checked ledger:** `docs/audits/digest_closure_audit_2544.json`
- **Ratcheted baseline:** `tests/fixtures/duplication_baseline.json` (canonical SHA-256 `0f6e80ca666c729419b699d799cd191c83346cbfb13ebf39c38d2caf901fe40a`); #3061 (2026-12-13) shrinks same_name_helpers to 89, see `pq3061-residual-duplication-census-20261213.md`
- **Digest owners (`DIGEST_OWNERS`):** `prismaquant/digests.py` (stdlib-only, 25 unique `JsonProfile`s + byte/file/framing/BLAKE2b helpers) and `prismaquant/tensor_digests.py`.

## Executive Verdict

`RobTand/prismaquant#1301` and all five child epics (`#2646`, `#2541`, `#2542`, `#2543`, `#2544`) are **complete**:

1. **Ratchet result:** `primitive_digest_sites` outside `DIGEST_OWNERS` dropped from the historical ceiling of **`199` scopes** (originally `485` at `#1301` kickoff) to **`38` explicitly justified retained scopes** (`42` AST calls across `18` files; `-161` scopes removed). `same_name_helpers` dropped from **`105` -> `90`** (`222` definitions) and `near_duplicates` stays at **`0`**.
2. **Supplemental scan:** Live AST scan across all tracked `prismaquant/` and `tools/` modules found **`0`** `json.dump(..., sort_keys=True)` calls outside `DIGEST_OWNERS`.
3. **Zero unresolved eligible sites:** Every single one of the `38` remaining scopes is explicitly dispositioned in `docs/audits/digest_closure_audit_2544.json` and enforced by `tests/test_duplication_baseline.py` and `tests/test_tensor_digest_owner_recipes_2638.py`.
4. **Byte-exact preservation:** Zero load-bearing digest bytes changed across the wave; every slice shipped dedicated parity and refusal tests against the exact pre-migration recipe and passed independent VP Neon R1 review + BuildBuddy Cloud uncached tests + Flux `prequeue.py`.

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

## Complete Disposition of All 38 Retained Scopes (`42` Calls / `18` Files)

| Category | Files | Scopes | Calls | Files & Governing Contracts |
|---|---:|---:|---:|---|
| Standalone / isolated / kernel / microbench (`#2543`) | 11 | 28 | 29 | `prismaquant/container_runtime_identity.py` (6/6), `prismaquant/io_spans.py` (2/2, `test_profile_observer_bootstrap_1942.py`), `prismaquant/kernels/joint_projection_reduce.py` (1/1), `prismaquant/kernels/kda_chunk.py` (3/3), `tools/bench_fence_rehash.py` (2/2), `tools/build_diverse_calibration.py` (3/3, `reconciliation_2646_closure`), `tools/duplication_inventory.py` (2/3, scanner itself), `tools/measure_wire_rehash_readers.py` (1/1), `tools/prismaquant_runtime_snapshot.py` (1/1, `reconciliation_2628`), `tools/serve_fingerprint.py` (2/2, `reconciliation_2627`), `tools/tessera_fleet/model_worker.py` (5/5, staged alone as `worker.py`) |
| Guarded-read / tensor-stream / AST-pinned (`#2542`) | 5 | 8 | 10 | `prismaquant/perturbed_x_cache.py` (3/3, `#2637`), `prismaquant/production_weight_cache.py` (2/2, `#2638`), `prismaquant/shipcard.py` (1/2, `#2635`), `prismaquant/tessera_calibration_cache.py` (1/1, `#1512`), `prismaquant/tessera_export_lane.py` (1/2, `#2638`) |
| Deprecated GGUF (`#2541`) | 1 | 1 | 2 | `prismaquant/export_gguf.py` (`gguf_assignment_retention_2541`) |
| Graph-impact blocked (`edge_tolerance=0`) | 1 | 1 | 1 | `prismaquant/stage_b_pass_profile.py::PassProfileSession.__exit__` (dev-only `torch.profiler` timing log; `test_stage_b_pass_profile.py` does not reach `prismaquant/digests.py`) |
| **Total** | **18** | **38** | **42** | **0 unresolved eligible scopes; 0 supplemental `json.dump(sort_keys=True)` calls** |
