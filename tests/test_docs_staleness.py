import importlib.util
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_runtime_flags_doc_owns_policy_without_mirroring_plugin_flags():
    """Renamed from `..._without_mirroring_gridbook_flags` on 2026-09-02.

    The rule is not about Gridbook: a serving runtime's own selector names and
    defaults are documented by that runtime and pinned by its immutable pin,
    and PrismaQuant's flag doc must point at the pin rather than mirror the
    flags (AGENTS.md principle 5). The Gridbook pin retired with its lane
    (archive/gridbook_lane_2026-09-02/); the Tessera pin now carries the same
    duty, so the assertion moves rather than disappearing. The
    `PRISMAQUANT_CB_*` runtime selectors below stay in the forbidden list for
    the same reason they always were: they belong to a plugin, not to us.
    """
    doc = _read("docs/design/runtime_flags.md")
    assert "There is deliberately no hand-maintained exhaustive flag list" in doc
    assert "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json" in doc
    assert "rg -o 'PRISMAQUANT_[A-Z0-9_]+' prismaquant scripts tools" in doc
    for external_runtime_flag in (
        "PRISMAQUANT_CB_DECODE",
        "PRISMAQUANT_CB_DISPATCH",
        "PRISMAQUANT_CB_EXPAND",
        "PRISMAQUANT_CB_PREFILL",
        "PRISMAQUANT_PRELOAD_FUSED",
    ):
        assert external_runtime_flag not in doc
    assert "`joint_mse` is the production JSO scale rule" in doc
    assert "H_DETAIL_DIR" not in doc


def test_package_readme_entrypoints_resolve_to_live_modules():
    text = _read("prismaquant/README.md")
    start = text.index("## CLI entrypoints")
    end = text.index("## Archive")
    modules = [
        f"prismaquant.{name}"
        for name in re.findall(r"`([a-z][a-z0-9_]+)`", text[start:end])
    ]
    assert modules
    assert "prismaquant.polish_from_assignment" not in modules
    missing = [module for module in modules if importlib.util.find_spec(module) is None]
    assert not missing
    assert "dated `archive/` walls" in text


def test_root_readme_architecture_status_matches_in_tree_profiles():
    text = _read("README.md")
    assert "DeepSeek-V4-Flash" in text and "vendored transformer" in text
    assert "**Gemma4**" in text
    assert "**LFM2.5**" in text
    assert "GLM-4" not in text
    assert "waiting on `transformers` class" not in text
    assert "blocked on transformers" not in text


def test_audit_notes_are_not_root_level_and_scratch_is_local_only():
    assert not (ROOT / "audit_findings.md").exists()
    assert not (ROOT / "audit_questions.md").exists()
    assert (ROOT / "docs/audits/audit_findings_2026-05-22.md").exists()
    assert (ROOT / "docs/audits/audit_questions_2026-05-22.md").exists()
    assert not (ROOT / "scratch/smoke_graph_memory.py").exists()
    assert (ROOT / "tools/smoke_graph_memory.py").exists()


def test_claude_does_not_overstate_pipeline_enforcement():
    text = _read("CLAUDE.md")

    assert "structurally enforced\n   (`pipeline.py` `APPROVED_RESOURCE_OWNERS`)" not in text
    assert "declarative spec + owner validation, not executor" in text
    assert "runtime enforcement lives in the stage code" in text


def test_current_execution_defers_temporary_limits_to_fleet_caps():
    current = _read("docs/ARCHITECTURE.md").split("<!-- flux-current-start -->", 1)[1].split(
        "<!-- flux-current-end -->", 1)[0]
    assert "/mnt/shared/flux-migration/CAPS.md" in current
    assert "verification window permits" not in current


def test_current_execution_provenance_uses_date_and_sources_without_a_landing_sha():
    current = _read("docs/ARCHITECTURE.md").split("<!-- flux-current-start -->", 1)[1].split(
        "<!-- flux-current-end -->", 1)[0]
    stamp = next(line for line in current.splitlines() if line.startswith("As of:"))
    assert re.search(r"As of: \d{4}-\d{2}-\d{2}", stamp)
    assert not re.search(r"\b[0-9a-f]{7,40}\b", stamp)
    assert "Source: `prismaquant/flux_jobs.py`" in current


# --- moved from test_docs_entrypoints.py ----------------------------------------------

def test_deleted_prismascout_l3_entrypoint_is_not_live_documented():
    live_paths = [
        ROOT / "docs" / "archive" / "propagated_cost.md",
        ROOT / "examples" / "launchers" / "run-perturbed-x-smoke.sh",
        ROOT
        / "examples"
        / "launchers"
        / "launch-qwen3p6-35b-a3b-prismascout-knee.sh",
        ROOT / "examples" / "launchers" / "bench-l3-speed-kit.sh",
    ]

    for path in live_paths:
        text = path.read_text()
        assert "prismaquant.iterate_perturbed_allocation" not in text
        assert "from prismaquant.iterate_perturbed_allocation" not in text


def test_readme_shipping_menu_matches_pipeline_default():
    readme = (ROOT / "README.md").read_text()
    script = (ROOT / "prismaquant" / "run-pipeline.sh").read_text()

    assert 'FORMATS:=NVFP4,FP8_DYNAMIC,BF16' in script
    assert "export FORMATS=NVFP4,FP8_DYNAMIC,BF16" in readme
    assert "MXFP8_E4M3,BF16" not in readme


# --- moved from test_domain_numerics_remaining_sites_1303.py --------------------------

def test_census_link_and_family_dispositions():
    architecture = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    census = ROOT / "docs/design/domain_numerics_remaining_sites_1303.md"
    assert "(design/domain_numerics_remaining_sites_1303.md)" in architecture
    assert census.is_file()
    text = census.read_text(encoding="utf-8")
    families = [
        "Safetensors headers and index/shard enumeration",
        "QName and layer grammar",
        "Forward KL",
        "E2M1",
        "FP8 and adjacent MX scales",
        "RMSNorm and related second moments",
    ]
    for family in families:
        section = text.split(f"## {family}\n", 1)
        assert len(section) == 2, family
        table = section[1].split("\n## ", 1)[0]
        assert "| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |" in table
        assert any(f"| {value} |" in table for value in ("Owner", "Retain", "Candidate")), family
