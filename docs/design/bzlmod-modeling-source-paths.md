# Bazel canonical repository paths in modeling-source bindings (#3281)

Status: decided. The shared path check accepts `+` since 1f555559d (2026-11-10). This record gives the
security reason and names the tests.

## Decision

A modeling-source binding (`original_runtime.modeling_source.path`) accepts a normalized absolute path
whose components contain `+`. Bazel's Bzlmod canonical repository names use it, for example
`rules_python++pip+pq_pip_312_transformers/site-packages/transformers/models/llama/modeling_llama.py`.

The check is `Contract.absolute_posix_path` in `prismaquant/contract_checks.py` (it replaced the
`schemas.py:592` check that this issue names). Every caller shares it. Each path component must match
`[A-Za-z0-9._+-]+`. The check refuses:

- a relative path, an empty path and the root path `/`;
- the components `.` and `..`;
- an empty component (`//`, a trailing `/`);
- padding, whitespace and ASCII control characters;
- every other character, including the shell characters `$`, `;`, `|`, `*`, `~`, the backtick and
  the backslash.

## Why `+` is safe

- `+` has no meaning in a POSIX path. The kernel resolves it as a plain byte. It cannot name a parent,
  a root, a home directory, a variable or a glob.
- The policy reads the path as a string only. It resolves nothing and gives no authority.
- A normalized pathname is not proof of the source. The source authority stays in
  `prismaquant/source_generation.py`:
  - the model class must be a module under `transformers.models.`;
  - the binding's path must equal the file that `importlib.metadata.distribution('transformers')`
    locates for that module, after `resolve(strict=True)`;
  - the SHA-256 of that file must equal the binding's `sha256`.

  So a path with `+` cannot admit a different installed modeling source. The path must be the
  installed file, and the bytes must hash to the pin.

## Tests

`tests/test_modeling_source_paths_bzlmod.py` uses synthetic strings and resolves no host path:

- a Bzlmod wheel path and an ordinary `site-packages` path are accepted;
- each refusal class above is refused with its message;
- a `+` path does not relax the SHA-256 check.

`tests/test_contract_checks_1300.py` holds the older refusal messages and stays unchanged.

## Hosted exceptions

`tools/bazel/nonhermetic.bzl` keeps `//tests:test_original_diagnostic_context_2149` and
`//tests:test_original_source_admission` on the hosted lane. Their reason text gives the old
refusal, which no longer applies. A separate reviewed change can remove those two entries once both
tests pass on remote Bazel for amd64 and arm64.
