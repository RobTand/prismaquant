#!/usr/bin/env bash
# Run inside verify.sh. Use its pinned Python checkout and release binary.
set -euo pipefail
rust=$1
receipt=$2
fixture=$3
python=(python3 -B tools/bazel/build_files.py --root "$fixture")
mkdir -p "$receipt"
python3 -B - "$fixture" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])
files = {
    "tools/ci/gate_durations.json": '{"files":{"tests/test_root.py":121}}',
    "prismaquant/__init__.py": """from importlib import import_module
EXPORTS = {"late": ".plugin"}
def __getattr__(name):
    return import_module(EXPORTS[name], __name__)
""",
    "prismaquant/plugin.py": "def hook(): pass\n",
    "prismaquant/foo.py": "# snippet import\n",
    "prismaquant/runtime_shape_validators.py": "pass\n",
    "prismaquant/serving_profiles.py": Path("prismaquant/serving_profiles.py").read_text(),
    "prismaquant/serving_profile_specs/fixture.json": (
        '{"display": "prismaquant.driver", "export_lane": '
        '{"codec_formats_from": ["prismaquant.foo:formats"]}}'
    ),
    "prismaquant/driver.py": "# module launch\n",
    "prismaquant/guard_live.py": """import prismaquant.guard_private
if (
    enabled  # __main__
):
    register_plugin()
""",
    "prismaquant/guard_private.py": """import prismaquant.guard_bytes
if __name__ == "__ma" "in__":
    register_private()
""",
    "prismaquant/guard_bytes.py": """import prismaquant.guard_live
if __name__ == b"__ma" b"in__":
    register_bytes()
""",
    "tools/runner.py": """import runpy
from pathlib import Path
from importlib.util import spec_from_file_location as load
GLOBAL = Path(__file__).parents[1] / "input"
def scope(box):
    files = [candidate for line in box if (candidate := line)]
    global GLOBAL
    GLOBAL = Path(__file__).parents[1] / "alternate"
    def inner():
        nonlocal files
        runpy.run_path(GLOBAL / "inside.py")
        return files
    return inner
spec = load("tool", Path(__file__).with_name("target.py"))
""",
    "tools/target.py": "import prismaquant.plugin\n",
    "tools/ci/imports.py": """from importlib.util import spec_from_file_location
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
spec_from_file_location("generator", ROOT / "tools/bazel/generator.py")
""",
    "tools/bazel/generator.py": """from importlib.util import spec_from_file_location
from pathlib import Path
import prismaquant.foo
ROOT = Path(__file__).resolve().parents[2]
spec_from_file_location("selector", ROOT / "tools/ci/selector.py")
""",
    "tools/ci/selector.py": "import json\n",
    "tools/extensionless": "#!/usr/bin/env python3\nimport prismaquant.plugin\n",
    "tools/paths.py": "import sys\ntarget = 'prismaquant'; base = target; sys.path.append(base)\n",
    "tools/wide.py": f"data = [{'{}, ' * 1024}]\nimport prismaquant.foo\n",
    "alternate/inside.py": "pass\n",
    "input/invalid.py": "improper syntax here\n",
    "input/nul.py": "# hidden \0\n",
    "input/bom.py": "\uFEFFimport sys\n",
    "numerator/config.json": "{}\n",
    "nested/config.json": "{}\n",
    "data/config.json": "{}\n",
    "data/literal.toml": "value = 1\n",
    "tests/plugin.py": "def plugin(): pass\n",
    "tests/test_root.py": """import tools.runner
import runpy
from prismaquant import late
from tests.plugin import *
pytest_plugins = ("tests.plugin",)
script = "tools/extensionless"
runpy.run_module("prismaquant.plugin")
""",
    "tests/test_import.py": 'import subprocess\nsubprocess.run(["python", "-c", f"import " "prismaquant.foo"])\n',
    "tests/test_launch.py": 'import subprocess\nsubprocess.run(f"python -m " "prismaquant.driver")\n',
    "tests/test_debug.py": 'result = f"{numerator/denominator=}"\n',
    "tests/test_debug_spec.py": 'result = f"{value:{nested/denominator=}}"\n',
    "tests/test_template.py": 'result = t"data/config.json"\n',
    "tests/test_template_concat.py": 'result = t"data/" t"config.json"\n',
    "tests/test_format_literal.py": 'result = f"{value:data/literal.toml{nested/denominator=}}"\n',
}
for name, source in files.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
PY
git -C "$fixture" init -q
git -C "$fixture" add .
"${python[@]}" --uncertain --graph-json "$receipt/python.graph.json" > "$receipt/python.uncertain"
"$rust" --root "$fixture" --uncertain --graph-json "$receipt/rust.graph.json" > "$receipt/rust.uncertain"
cmp "$receipt/python.graph.json" "$receipt/rust.graph.json"
cmp "$receipt/python.uncertain" "$receipt/rust.uncertain"
cat > "$receipt/expected-cycle.stderr" <<'CYCLE'
Cannot generate BUILD files: import cycle: prismaquant/guard_bytes.py -> prismaquant/guard_live.py -> prismaquant/guard_private.py -> prismaquant/guard_bytes.py
members: prismaquant/guard_bytes.py, prismaquant/guard_live.py, prismaquant/guard_private.py
CYCLE
for engine in python rust; do
    command=("${python[@]}")
    if [[ $engine == rust ]]; then
        command=("$rust" --root "$fixture")
    fi
    for mode in generate check; do
        args=()
        if [[ $mode == check ]]; then
            args=(--check)
        fi
        rc=0
        "${command[@]}" "${args[@]}" > "$receipt/$engine.$mode.stdout" \
            2> "$receipt/$engine.$mode.stderr" || rc=$?
        test "$rc" = 1
        cmp "$receipt/expected-cycle.stderr" "$receipt/$engine.$mode.stderr"
        test ! -s "$receipt/$engine.$mode.stdout"
        test ! -e "$fixture/BUILD.bazel"
    done
done
sed -i '/^import prismaquant.guard_live$/d' "$fixture/prismaquant/guard_bytes.py"
"${python[@]}"
outputs=(BUILD.bazel tests/BUILD.bazel)
(
    cd "$fixture"
    sha256sum "${outputs[@]}" > "$receipt/python.sha256"
    rm -- BUILD.bazel tests/BUILD.bazel
)
"$rust" --root "$fixture"
(
    cd "$fixture"
    sha256sum -c "$receipt/python.sha256"
    git add -- "${outputs[@]}"
)
"${python[@]}" --check
"$rust" --root "$fixture" --check
python3 -B - "$receipt" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
graph = json.loads((root / "python.graph.json").read_text())
assert "prismaquant/foo.py" in graph["edges"]["tools/wide.py"]
# A handwritten tools/bazel file loaded by path brings what it imports and loads (#5669).
assert {"prismaquant/foo.py", "tools/ci/selector.py"} <= set(graph["edges"]["tools/ci/imports.py"])
assert "prismaquant/foo.py" in graph["edges"]["tests/test_import.py"]
assert "prismaquant/driver.py" in graph["edges"]["tests/test_launch.py"]
assert "numerator/config.json" in graph["data"]["tests/test_debug.py"]
assert "nested/config.json" in graph["data"]["tests/test_debug_spec.py"]
assert "data/config.json" in graph["data"]["tests/test_template.py"]
assert "data/config.json" in graph["data"]["tests/test_template_concat.py"]
assert "data/literal.toml" not in graph["data"].get("tests/test_format_literal.py", [])
assert graph["sys_path_roots"] == []
assert graph["uncertain"]["tools/paths.py"] == ["sys.path entry not followed"]
assert "tools/extensionless" in graph["tests"]["tests/test_root.py"]["programs"]
for invalid in ("invalid", "nul", "bom"):
    assert graph["uncertain"][f"input/{invalid}.py"] == ["not parseable as Python"]
profiles = graph["edges"]["prismaquant/serving_profiles.py"]
assert "prismaquant/foo.py" in profiles
assert "prismaquant/runtime_shape_validators.py" in profiles
assert "prismaquant/driver.py" not in profiles
print("Edge, string, path, and cycle fixture parity passed")
PY

cat >> "$fixture/prismaquant/serving_profiles.py" <<'SOURCE'

def additional_import(name):
    return import_module(name)
SOURCE
"${python[@]}" --graph-json "$receipt/python.profile-fallback.json"
"$rust" --root "$fixture" --graph-json "$receipt/rust.profile-fallback.json"
cmp "$receipt/python.profile-fallback.json" "$receipt/rust.profile-fallback.json"
python3 -B - "$receipt/rust.profile-fallback.json" <<'PY'
import json
from pathlib import Path
import sys

graph = json.loads(Path(sys.argv[1]).read_text())
assert "prismaquant/driver.py" in graph["edges"]["prismaquant/serving_profiles.py"]
print("Changed profile loader retains all data-derived imports")
PY

# Run the serving-profile proof corpus of tests/test_bazel_build_files.py, and
# edits of the live source, through both generators.
python3 -B - "$rust" "$receipt/profiles" "$fixture-profiles" <<'PY'
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("corpus", "tests/test_bazel_build_files.py")
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)
rust, receipt, root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
receipt.mkdir(parents=True)
live = Path("prismaquant/serving_profiles.py").read_text()
table, field = "_LEGACY_RUNTIME_VALIDATORS = {\n", '"codec_formats_from"'
path_assign = "    path = callable_path or _LEGACY_RUNTIME_VALIDATORS.get(validator_id)\n"
load_validator = "    validator = _load_runtime_validator(path)\n"
assert live.count(table) == 1 and live.count(field) == 1 and live.count(path_assign) == 1 and live.count(load_validator) == 1
live_spec = json.dumps({"display": "pkg.display", "export_lane": {"codec_formats_from": ["pkg.codec:F"]},
                        "shape_rules": [{"formats_from": ["pkg.shape:F"]}]})
proved = {"prismaquant/runtime_shape_validators.py", "pkg/codec.py", "pkg/shape.py"}
unproved = {"pkg/codec.py", "pkg/shape.py", "pkg/display.py"}
live_cases = {
    "live": (live, proved),
    "comment": (live + "# A comment changes no proof.\n", proved),
    "new legacy module": (live.replace(table, table + '    "new": "pkg.legacy:check",\n'), proved | {"pkg/legacy.py"}),
    # An unproved source imports every dotted spec value and no table module.
    "renamed field": (live.replace(field, '"codec_formats_source"'), unproved),
    "rebound validator path": (live.replace(load_validator, '    path: str = "pkg.other:f"\n' + load_validator), unproved),
    "nested validator path": ('path = "pkg.other:f"\n' + live.replace(path_assign, '    def _g():\n    ' + path_assign), unproved),
    "rebound callable_path": (live.replace(path_assign, '    callable_path = "pkg.other:f"\n' + path_assign), unproved),
    "rebound legacy table": (live + "\nfrom .other import TABLE as _LEGACY_RUNTIME_VALIDATORS\n", unproved),
    "legacy table get.__self__": (live + '\n_LEGACY_RUNTIME_VALIDATORS.get.__self__["old"] = "pkg.other:f"\n', unproved),
    # Python imports a proved table module without the test-side filter; compare the bytes only.
    "test-side legacy module": (live.replace(table, table + '    "test": "tests.helper:check",\n'), None),
}
cases = [
    *((f"proved {i}", source, corpus.PROFILE_SPEC) for i, source in enumerate(corpus.PROVED_PROFILE_LOADERS)),
    *((f"unproven {i}", source, corpus.PROFILE_SPEC) for i, source in enumerate(corpus.UNPROVEN_PROFILE_LOADERS)),
    *((f"malformed {i}", corpus.PROFILE_LOADER, spec) for i, spec in enumerate(corpus.MALFORMED_PROFILE_SPECS)),
    *((name, source, live_spec) for name, (source, _) in live_cases.items()),
]
names = f"{corpus.PROFILE_MODULES} {corpus.PROFILE_DECOYS}".split()
for number, (label, source, spec) in enumerate(cases):
    case = root / str(number)
    files = {"tools/ci/gate_durations.json": '{"files":{}}', "prismaquant/runtime_shape_validators.py": "",
             "tests/helper.py": "",
             "prismaquant/serving_profiles.py": source, "prismaquant/serving_profile_specs/test.json": spec,
             **{f"pkg/{name}.py": "" for name in names}}
    for path, text in files.items():
        (case / path).parent.mkdir(parents=True, exist_ok=True)
        (case / path).write_text(text)
    subprocess.run(["git", "-C", str(case), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(case), "add", "."], check=True)
    results = []
    for engine, command in (("python", ["python3", "-B", "tools/bazel/build_files.py"]), ("rust", [rust])):
        graph = receipt / f"{number}.{engine}.json"
        run = subprocess.run([*command, "--root", str(case), "--graph-json", str(graph)], capture_output=True)
        results.append((run.returncode, run.stdout, run.stderr, graph.read_bytes()))
    assert results[0] == results[1], f"{label}: Python and Rust differ"
    edges = set(json.loads(results[0][3])["edges"].get("prismaquant/serving_profiles.py", ()))
    if live_cases.get(label, (None, None))[1] is not None:
        assert edges == live_cases[label][1], (label, sorted(edges))
    print(f"{label}\t{' '.join(sorted(edges))}")
print(f"Serving-profile proof parity passed for {len(cases)} cases")
PY
