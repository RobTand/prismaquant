import json
from pathlib import Path


def test_runtime_price_modules_are_singleton_components():
    cycle_file = Path(__file__).resolve().parents[1] / "tools/ci/cycle_members.json"
    members = json.loads(cycle_file.read_text())["members"]
    paths = ("prismaquant/full_engine_resource_report.py", "prismaquant/native_runtime_cohort.py",
             "prismaquant/runtime_price_primitives.py", "prismaquant/runtime_provenance.py",
             "prismaquant/serve_dispatch_table.py", "prismaquant/transient_charge_boundary.py")
    in_cycles = [Path(path).stem for path in paths if path in members]
    assert not in_cycles, f"Runtime price modules in import cycles: {', '.join(in_cycles)}"
