# TR3 runtime fixtures

These fixtures use observations from two EXL3 vLLM starts on the same two GB10 hosts.
Both runs used the same source, candidate, teacher and configuration.
The fixtures use a PQX alias for the runtime pin path.
The source list and runtime binding have new hashes.
Neither observation contains a KL score.

| Fixture | Attempt | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| qualified-runtime.json | 07 | 97,871 | `e868f0d60d0fccc07d4f1b14450410798a80404ec348cf9481875a96c35bc738` |
| restarted-runtime.json | 08 | 97,871 | `0703934bf66c47efbefbfb5d32b142d41f56af8081793b5d62b1efcf00a217e5` |

Attempt 07 used the runtime binding that later passed the one-window qualification.
Attempt 08 exited with code 1 before scoring because the old comparison rejected the change in cache capacity.

The two runtime bindings differ only in dimension 0 of 66 allocated KV cache shapes.
Each change occurs 22 times, from 12441 to 12532, 957 to 964, or 49764 to 50128.
All three native backends put `num_blocks` first in `get_kv_cache_shape`.
The check still compares all other dimensions, source hashes, data types, devices and module identities.

The fixtures use `/mnt/shared/pq-measurements/glm-canonical-census-20260908/` as the path alias for the original observations.

- `tr3-exl3-hook-02` had SHA-256 `1bdb1b41125ce6ef373a4c87200ff6cbf2a440c1e5c5e8d04eac841228ece605`.
- `tr3-exl3-full-01` had SHA-256 `54f3c5a3e3b98d8af8e54a1fc7e2499ce8e5dd74beeeb9dc49f267b5f69e55e6`.
