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


def test_runtime_price_exports_share_one_definition():
    from prismaquant import full_engine_resource_report as report
    from prismaquant import measured_runtime_prices as prices
    from prismaquant import native_runtime_cohort as cohort
    from prismaquant import runtime_price_primitives as shared
    from prismaquant import runtime_provenance as provenance
    from prismaquant import serve_dispatch_table as dispatch
    from prismaquant import transient_charge_boundary as boundary

    fields = ("RuntimePriceError", "_integer", "_object", "_sha", "_string")
    ranks = ("OFF_STEP_FIELD", "RankResources", "RuntimeRankResources", "identity_sha256")
    exports = {
        prices: fields + ranks + ("DispatchTableError", "_number", "RANK_FIELDS", "RANK_VECTOR_FIELDS",
                                  "RANK_RESOURCES_SCHEMA", "RANK_TIMING_RULE", "RANK_ADDITIVE_TERMS", "RANK_PEAK_TERMS"),
        provenance: fields + ranks + ("ArtifactReader", "RankFixedCharge", "FIXED_TERM_FIELDS",
                                      "UNOBSERVED_FIXED_FIELDS", "_equal", "_mapping", "_strict_json"),
        report: fields + ("ArtifactReader", "_equal", "_strict_json"),
        cohort: ("RuntimePriceError", "identity_sha256"),
        dispatch: ("DispatchTableError",),
        boundary: ("RuntimePriceError",),
    }
    for module, names in exports.items():
        for name in names:
            assert getattr(module, name) is getattr(shared, name), (module.__name__, name)
    assert issubclass(prices.RuntimePriceError, dispatch.DispatchTableError)
    for owner, classes in ((dispatch, (dispatch.DispatchTableError,)),
                           (prices, (prices.RuntimePriceError, prices.RankResources, prices.RuntimeRankResources)),
                           (provenance, (provenance.ArtifactReader, provenance.RankFixedCharge))):
        for cls in classes:
            assert cls.__module__ == owner.__name__
