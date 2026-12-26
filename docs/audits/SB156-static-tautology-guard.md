# SB156: reject mechanical tautologies in PrismaGraph's test suite

Contract revision 1. Work ID PG-UPLIFT-001-SB156. Parent PG-UPLIFT-001. Author: Opus 5.5 lead, drafted by factory F0.

Source: Rob, 2026-10-12, D-32, `../decision-tickets.md:32`: "Tautological tests should be removed and are forbidden going forward."

Source inspection at PG `7dfe5c7d98e8e89e06a41aace2a4279d27ffaca8`:

- The supplied detector's assertion rules are in `prototype_tautology.py:21`, `:28`, and `:50`. Its handler rule starts at `:77`. File selection, parsing, and deduplication are at `:95` and `:109`.
- `prismagraph/affected_tests.py:11` discovers affected tests, excludes owned tests at `:27`, and returns sorted paths at `:49`. Running it on this prototype's three owned paths returned `[]`, recorded in `evidence/SB156-affected-tests.json`.
- `tools/m1_composed_verify.py:50` discovers the suite under `tests/prismagraph`. A discoverable guard therefore needs no adapter change.

Kind: feature

## Required behavior

1. Add one self-contained, standard-library-only file, `prismagraph/tautology.py`. It defines frozen dataclass `Finding(path: str, line: int, test: str, rule: str)` and `scan(root: str | pathlib.Path) -> list[Finding]`. `path` is POSIX, relative to root. `line` is one-based. `test` is the enclosing scanned function's name. `rule` is exactly `self_compare`, `constant`, or `swallowed`. No package imports, allowlist, configuration, execution of scanned source, or dependency changes.

2. Preserve the prototype's scan scope. Recursively select `*.py` files whose basename starts `test_` or ends `_test.py`. Skip a path having any component `.git`, `node_modules`, `.venv`, `venv`, or `__pycache__`. Read UTF-8 and parse with `ast.parse`. Skip `SyntaxError`, `UnicodeDecodeError`, and `ValueError` from reading/parsing. Other read errors propagate. Walk each `FunctionDef` or `AsyncFunctionDef` whose name starts `test`, including methods. Walk its entire subtree, including nested helpers, as the prototype does. Per scanned function, emit each `(line, rule)` once. Return findings sorted by `(path, line, test, rule)`.

3. `self_compare` uses equality of `ast.dump(operand, annotate_fields=False)` with no location attributes. Neither operand may contain `ast.Call`. Recognize a plain `assert` comparison only when it has exactly one operator, `==`, `is`, `>=`, or `<=`. Recognize calls named `assertEqual`, `assertEquals`, `assertIs`, `assertCountEqual`, `assertDictEqual`, `assertListEqual`, `assertSetEqual`, `assertTupleEqual`, `assertSequenceEqual`, `assertMultiLineEqual`, `assertGreaterEqual`, or `assertLessEqual`, comparing their first two positional arguments. Calls need at least two arguments. Resolve a call's name by `Name.id` or `Attribute.attr`, without resolving the receiver. Record the assertion/call line.

4. `constant` uses `ast.literal_eval`, treating `ValueError`, `TypeError`, `SyntaxError`, `MemoryError`, or `RecursionError` as nonliteral. A plain `assert` first reports `constant` when its whole condition evaluates to a truthy literal, otherwise applies requirement 3. For the named calls in requirement 3, first apply `self_compare`; otherwise report `constant` only for `assertEqual` or `assertEquals` with two successfully evaluated, equal literal operands. For other calls with a positional argument, report `constant` for `assertTrue(truthy literal)`, `assertFalse(falsy literal)`, `assertIsNone(None)`, or `assertIsNotNone(non-None literal)`. Inspect only positional arguments. Identical literal operands report only `self_compare`. Record the assertion/call line.

5. `swallowed` recognizes `ast.Try` whose body subtree contains `ast.Assert` or a call whose name, resolved as above, starts `assert`. Examine each handler separately. Bare handlers qualify. Typed handlers qualify when their single type or any direct tuple element has `Name.id` or `Attribute.attr` equal to `Exception`, `BaseException`, or `AssertionError`. Every top-level handler-body statement must be `Pass`, `Continue`, `Return`, or `Expr(Constant)` for a finding. As in the prototype, any `Return` qualifies regardless of its value. Record the handler line. A raise, assignment, recording call, or `os._exit(10)` expression makes the handler non-inert. Assertions exclusively in `else`, `finally`, or handlers do not qualify the try. Other forms, including `TryStar`, are out of scope. Apply only these mechanical rules. Do not infer fixture readbacks, duplicated implementation logic, or determinism.

6. Expose `main(argv: list[str] | None = None) -> int`. `python -m prismagraph.tautology <root>` calls it with a required positional root. Print one JSON object per finding to stdout, with exactly `path`, `line`, `test`, and `rule`. Print one `{"total": N}` JSON line to stderr. Return/exit 1 when findings exist, otherwise 0. The file's main guard also supports direct script execution after vendoring, with no installed PrismaGraph package.

7. Add `tests/prismagraph/test_no_tautological_tests.py`, class `NoTautologicalTests(unittest.TestCase)`, method `test_suite_has_no_tautologies`. Call `scan(Path(__file__).resolve().parent)`. Assert the resulting list equals `[]`. Its failure message is `"Tautological tests (D-32):\n"` followed by every finding, joined with newlines, formatted `"{path}:{line}: {test}: {rule}"`. There is no allowlist and no filter of findings. The detector's own tests remain included in this scan.

## Boundaries

Owned paths, all new:

- `prismagraph/tautology.py`
- `tests/prismagraph/test_tautology.py`
- `tests/prismagraph/test_no_tautological_tests.py`

Affected tests outside owned paths: none, `affected_tests(...) == ()`. All existing files and tests stay unchanged. If a historical test is flagged, report its finding for a separately scoped repair unit. Do not weaken the detector or add a suppression.

`test_tautology.py` uses temporary directories containing literal source snippets. It calls the real `scan`; snippets are never imported or executed. Cover every listed method/operator, unary assertion form, and handler body/type, with positive and negative examples. Check exact `Finding` fields, classification precedence, positional-only inspection, call exclusions, fallible constants, unsupported comparisons, narrow handlers, meaningful handlers, and assertions outside a try's body. Include the two required negative shapes: a nested thread helper catching an exception into a list, and a forked child catching failure with `os._exit(10)`. They must yield no findings.

Also cover async tests, methods, filename/function scope, ignored directories, invalid syntax/encoding, embedded fixture strings, ordering, and same-line deduplication. Exercise CLI output and both exit statuses with subprocesses. Copy the detector alone and run it using isolated Python to prove vendoring. Exercise the real suite guard against a temporary directory holding two violations by patching only its module `__file__`; its exception must list both. Import guard support as a module so discovery does not collect its class twice. Use no sleeps, timing assertions, or thread/fork execution.

## Prototype evidence

Prototype `proto/SB156`, from PG 7dfe5c7: full suite `Ran 3149 tests`, `OK (skipped=10)`, run by the lead with `[host path removed] -B -m unittest discover -s tests/prismagraph -p 'test_*.py'`. The guard finds no tautology in the current suite.

## Verification

Read the three edits back and check that the rules, scope, and diagnostics match this contract. Acceptance requires the owned tests and full suite to pass through PrismaBuild. No writer-sandbox network access, fleet submission, or live-host evidence is required.

## Operations follow-up

Vendoring the detector into PrismaBuild, PrismaQuant and producer belongs to their own units.
