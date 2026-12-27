# Graph-impact replay

Shared core: `75aff74ae1351a279eff79dd45947623d956faa4`.
The old rules use core `72af52b554ae61a6c5947759cf19a999de528883`.

| Repository | Old failures | Reach-mode failures |
|---|---:|---:|
| PrismaQuant | 16/30 | 8/30 |

Each policy uses the same frozen base/head graph for each merged PR.
Reach mode uses that range's base package maxima and test-edge count, with
at most five added test edges. Changed test bodies use content hashes.
Gain recording excludes baseline-maintenance noise. The prior strict revised
rules failed 13/30 in PrismaQuant; reach mode permits inherited sibling reach.

Reach-mode failures:

- PrismaQuant: #2504, #2610, #2689, #2696, #3199, #3198, #3192, #3130.

PrismaQuant uses generator evidence and the hosted gate population; revisions
before that selector use all test files. The replay parses historical code without running it.
TL3's replay belongs to the coordinator and was not duplicated.

Full per-PR reasons, added edges, base/head SHAs, cached graphs, drivers and
hash manifest are retained outside the repository under
`/home/rob/tmp/bazel-wave2/pq/notes/graphimpact/replay/`:
`reach-report.md`, `*-reach-results.json`, `*-reach-failure.json`,
`*-ranges.json`, `*-snapshots/`, `replay_reach.py`, `report_reach.py`,
and `reach-manifest.json`.
The previous strict proof tarball is retained in the parent notes directory,
`graph-impact-replay-fb655551.tar.gz`; no binary proof bundle lives in docs.
