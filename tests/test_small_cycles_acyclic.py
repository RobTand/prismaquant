"""Each module from issue 5600 must own a single-source Bazel library."""
import ast
from pathlib import Path


def test_small_cycle_modules_have_singleton_components():
    root = Path(__file__).resolve().parents[1]
    expected = {
        root / "experiments/diagnose_exl3_grouped_down_replay.py",
        root / "experiments/exl3_replay_cli.py",
        root / "prismaquant/g3_v2.py",
        root / "prismaquant/task_suite.py",
        root / "prismaquant/quality_stage.py",
        root / "prismaquant/artifact_collection.py",
        root / "prismaquant/artifact_collection_legacy.py",
        root / "prismaquant/glm_mtp_capture.py",
        root / "prismaquant/tessera_campaign.py",
        root / "prismaquant/tessera_export_lane.py",
        root / "prismaquant/tessera_plan_writer.py",
        root / "prismaquant/vendored/transformers_deepseek_v4/__init__.py",
        root / "prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4.py",
        root / "tools/g3job/g3_offline_decoded_kl.py",
        root / "tools/g3job/g3_readset.py",
        root / "tests/test_glm_mtp_selection.py",
        root / "tests/test_rung_allowability.py",
    }
    missing_sources = sorted(path.relative_to(root).as_posix() for path in expected if not path.is_file())
    assert not missing_sources, "Missing source files: " + ", ".join(missing_sources)

    singleton_rules = {}
    for build in (root / "BUILD.bazel", root / "tests/BUILD.bazel"):
        for rule in ast.parse(build.read_text()).body:
            match rule:
                case ast.Expr(value=ast.Call(func=ast.Name(id="pq_py_library"), keywords=args)):
                    fields = {arg.arg: arg.value for arg in args}
                    srcs = ast.literal_eval(fields["srcs"])
                    if len(srcs) == 1:
                        singleton_rules[build.parent / srcs[0]] = fields
    missing = sorted(path.relative_to(root).as_posix() for path in expected - singleton_rules.keys())
    assert not missing, "Missing singleton components: " + ", ".join(missing)

    registration = singleton_rules[root / "prismaquant/vendored/registration.py"]
    assert ":prismaquant/vendored/transformers_deepseek_v4/modeling_deepseek_v4" in ast.literal_eval(registration["deps"])
