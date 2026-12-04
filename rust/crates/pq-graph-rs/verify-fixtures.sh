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
outputs=(BUILD.bazel tests/BUILD.bazel tools/ci/cycle_members.json)
(
    cd "$fixture"
    sha256sum "${outputs[@]}" > "$receipt/python.sha256"
    rm -- BUILD.bazel tests/BUILD.bazel
)
"$rust" --root "$fixture"
(
    cd "$fixture"
    sha256sum -c "$receipt/python.sha256"
    cp tools/ci/cycle_members.json "$receipt/cycle_members.json"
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
cycles = json.loads((root / "cycle_members.json").read_text())["members"]
assert "prismaquant/foo.py" in graph["edges"]["tools/wide.py"]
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
assert cycles == {}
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
