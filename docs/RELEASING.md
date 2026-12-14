# Releasing prismaquant

The pipeline is `.github/workflows/release.yml`. It fires on `v*` tag pushes
only, so merging it — or any later commit to `main` — can never trigger an
upload. A release is:

```bash
# 1. bump the version in pyproject.toml and CHANGELOG.md, merge it to main
# 2. tag and push the tag
git tag -a v0.7.0 -m "prismaquant 0.7.0"
git push origin v0.7.0
```

The workflow then builds, gates, publishes to PyPI via OIDC, and creates the
GitHub Release with the sdist and the two platform wheels attached. A
pre-release version (`v0.2.0rc1`) routes to TestPyPI instead.

## Platform wheels and the Rust engines

As of 2026-12-13 (PQ #5976), a release publishes three files: one sdist and one
platform wheel each for Linux x86_64 and Linux aarch64. The pure
`py3-none-any` wheel is not published, because it has no engine.

- **Contents.** A platform wheel is the pure wheel that the sdist builds, plus
  the directory `prismaquant/_rust_engines/`. That directory holds one file for
  each of the 14 crates in `rust/crates/` (the 13 engines that a Python bridge
  runs, and `pq-graph-rs`) and `engines.json`, which gives the SHA-256 of each
  file. `prismaquant.rust_engines.locate_engine` finds an engine there after
  the crate's own variables and a checkout build, and before the fleet build.
  It checks the architecture, opens the file without following a link, and
  compares the SHA-256. A bad bundle is an error; the resolver does not try
  the next source.
- **How it is built.** The `wheel` job runs on a runner of each architecture
  (`ubuntu-24.04` and `ubuntu-24.04-arm`). `python tools/build_rust_engines.py
  --all` builds each crate with `cargo build --release --locked` and writes
  `rust/target/engines.json`. `python tools/build_platform_wheel.py <pure
  wheel> rust/target/engines.json <out dir>` adds the engines to the pure
  wheel. `pyproject.toml` has no build step for the engines, so the source
  tree and the sdist get no binary.
- **Tag.** The tag is `py3-none-manylinux_<glibc>_<arch>`, where `<glibc>` is
  the glibc of the build host (`manylinux_2_39` on the `ubuntu-24.04`
  runners). An engine built on a host needs no newer glibc than that host has.
  PyPI refuses the plain `linux_x86_64` and `linux_aarch64` tags. `pip` uses
  the wheel only on a host with that glibc or a newer one (for example Ubuntu
  24.04 or Debian 13). To support an older glibc, build the `wheel` job in an
  older image; the tool then writes the lower tag.
- **Host libraries (PEP 600).** A `manylinux` tag promises that the wheel
  needs only the libraries of the manylinux policy from its host. Each engine
  needs only glibc libraries, `libgcc_s.so.1` and the loader (an engine that
  Bazel builds also needs `libstdc++.so.6`, which the policy lists).
  `pq-io-rs` calculates SHA-256 with `ring`, which is compiled into the
  library, so no engine needs a `libcrypto.so.*` (a host with OpenSSL 4 has no
  `libcrypto.so.3`). `tools/build_platform_wheel.py` and `check_dist.py` read
  the `DT_NEEDED` entries of each engine and refuse a name outside the list
  `ALLOWED_NEEDED` of `check_dist.py`. A library file beside an engine is not
  a solution: `ctypes` loads an engine from a sealed copy in memory, where
  `$ORIGIN` is not the package directory. `auditwheel repair` must not run on
  these wheels, because it changes the engine bytes after their pins are
  written.
- **Hosts without a platform wheel.** macOS, Windows, musl Linux, other CPU
  architectures and an older glibc get the sdist. That install has no engine.
  The three bridges that have a Python implementation (`allocator_core_rs`,
  `catalog_rs` and `io_rs.library`) then use it. Each other bridge needs its
  engine and refuses with the name of its variable. These hosts are not
  supported.
- **Size.** The 14 x86_64 engines of the fleet build (`31e4e516b`, and
  `pq-io-rs-5490b42a9ae0` for `pq-io-rs`) are 15.3 MB before compression,
  which is far below the PyPI file limit.

`release.yml` starts only on a `v*` tag, so the pull request for #5976 did not
run it. The first release with platform wheels must be a pre-release tag
(`rc`), which goes to TestPyPI.

## One-time PyPI setup — read the trap first

**The trap, which cost a release on the sibling `gridbook` project: a PyPI
*pending* publisher only becomes a real publisher when the project is created
*through that publisher*.** On gridbook, a pending publisher was configured and
then an API-token upload was used as a dry run. That token upload created the
project, orphaning the pending publisher, and the tagged pipeline run died with
`invalid-publisher: valid token, but no corresponding publisher` — despite
perfectly correct OIDC claims. Build and verify had both passed; only the
irreversible step failed.

So: **if trusted publishing is intended, the first upload must come from the
workflow. Never token-upload a rehearsal first.**

As of 2026-08-02, the `prismaquant` project exists and releases 0.2.0 through
0.6.0 were published successfully by this workflow through trusted OIDC. The
active configuration is therefore **case 2** below. Case 1 is retained only for
maintainers creating a new sibling project.

1. **If the `prismaquant` project does NOT yet exist on PyPI** — use the
   *account-level* "pending publisher" form
   (<https://pypi.org/manage/account/publishing/>) and let the first tagged
   workflow run create the project:

   | field | value |
   |---|---|
   | PyPI project name | `prismaquant` |
   | Owner | `RobTand` |
   | Repository name | `prismaquant` |
   | Workflow name | `release.yml` |
   | Environment name | `pypi` |

2. **For PrismaQuant today: the project already exists.** If the publisher must
   be recreated,
   the account-level pending form will NOT work. Use the *project-scoped*
   publisher form at `https://pypi.org/manage/project/prismaquant/settings/publishing/`
   with the same four values. That is the form that works once a project exists;
   on gridbook the first re-check failed because the account-level pending form
   had been used again.

3. **Create the GitHub environments** `pypi` and `testpypi`
   (Settings → Environments). Adding a required reviewer to `pypi` puts a human
   approval gate in front of the only irreversible step.

4. **Optional, for rehearsals:** repeat step 1 on TestPyPI
   (<https://test.pypi.org/manage/account/publishing/>) with environment
   `testpypi`.

No API token and no repository secret is ever needed. If a token was used at any
point, treat it as compromised if it was ever pasted into a chat, and revoke it —
nothing in this pipeline needs one.

## What the pipeline gates before it publishes

- `twine check --strict` on the sdist and the pure wheel, then on the release
  set (the sdist and the two platform wheels).
- **Every tracked package file is packaged** (`.github/scripts/check_dist.py`).
  The expected set is each file that Git tracks below `prismaquant/`, minus the
  script's named `NOT_SHIPPED` list. A package-data regression still imports
  cleanly and only fails on a user's first real run, so each wheel and the sdist
  must carry the full set. `[tool.setuptools.package-data]` in
  `pyproject.toml` is the one declaration; there is no `MANIFEST.in`.
- **The release set is exactly one sdist and two platform wheels, each with
  its engines** (`check_dist.py dist . x86_64 aarch64`). Each wheel name must
  have a `py3-none-manylinux_<glibc>_<arch>` tag that its `WHEEL` metadata
  repeats. Each platform wheel must carry one engine for each crate that Git
  tracks below `rust/crates/`. Each engine must be an ELF file for the
  architecture of the tag, must have an execute bit, must hash to its pin
  in `engines.json`, and must need no library outside `ALLOWED_NEEDED`
  (PEP 600). A file in `prismaquant/_rust_engines/` without a pin is
  refused. The sdist and the pure wheel must carry no engine.
- **The tag matches the built version.** A mismatch means the wrong artifact is
  about to be published under the wrong name.
- **Each platform wheel works non-editably**
  (`.github/scripts/check_installed.py`), on a runner of its architecture: run
  from a temp directory with no `PYTHONPATH`, so `import prismaquant` cannot
  fall back to the checkout. The script checks these items in the install:
  - `prismaquant` resolves from site-packages or dist-packages;
  - four serving profiles load out of the installed JSON: `vllm_packed_moe`,
    `vllm_qwen3_5_packed_moe`, `gguf` and `research`;
  - the model-structure spec directory inside the package holds at least one
    JSON spec;
  - at least three lane specs resolve;
  - `run-pipeline.sh` is there;
  - the IQ tables load with exactly the canonical key set;
  - the shipcard and allocator CLIs run with `--help`;
  - no engine variable is set, and `locate_engine` finds each of the 14 engines
    below the installed package, with its pin and its execute bit;
  - the five `ctypes` libraries load, `pq-io-rs` gives the SHA-256 of its own
    file, and the `pq-graph-rs` binary runs with `--help`.

  The script loads no CB table. That check went with the retired codebook lane
  (archived 2026-09-25, #1304). The packaged-Gridbook-helper check was removed
  2026-09-02 with the Gridbook lane (`archive/gridbook_lane_2026-09-02/`).
- **The tag commit is on `main`.** The workflow fetches full history and refuses
  a tag cut from an unmerged release branch.

The release job deliberately does **not** re-run the whole test suite against
the install. A substantial part of the suite asserts *repository* invariants
rather than package behaviour — the pinned recipe defaults in
`run-pipeline.sh`, doc staleness, paper claims, calibration-anchor source docs
— and several tests read prismaquant's own `.py` files as source text from a
repo-relative path. Those cannot pass from outside a checkout by construction,
and making them pass would mean weakening them. Main and manual CI runs cover
the full checkout suite. PR pushes run selected tests through `pr-gate`; Mergify
batch drafts run the full `gate`. The release job proves the *artifact* is complete
and usable.
(Three tests that drive repo-root `tools/` scripts now skip cleanly
outside a checkout instead of failing collection.)

## After a publish

The index lags for roughly 30 seconds after an upload, so a plain
`pip install prismaquant` immediately afterwards can still resolve the previous
version. Re-check with `--no-cache-dir` before concluding anything about
resolution.

## Scope note

The GPU work — kernel numerics, real-checkpoint streaming, anything touching a
served artifact — is a manual gate on the reference box and is not covered by
either workflow. CI and this pipeline cover the allocator / solver / footprint /
profile logic, which is where a silent regression is hardest to notice.
