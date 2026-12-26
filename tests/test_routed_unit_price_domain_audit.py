"""Price-domain intake, with synthetic eligibility and no served claim."""
from __future__ import annotations

import pytest

BASE_FMT = "PQ_FP8_R1024"


def test_actual_allocator_cost_schema_already_refuses_nonfinite_loss():
    from prismaquant.schemas import SchemaValidationError, validate_cost_payload

    payload = {"costs": {"unit": {BASE_FMT: {
        "output_mse": 1.0, "predicted_dloss": float("nan"), "wire_bytes": 1}}}}
    with pytest.raises(SchemaValidationError, match="finite"):
        validate_cost_payload(payload)


# --- moved from test_runtime_pricing_acyclic.py ------------------------------------

def test_runtime_price_exports_share_one_definition():
    from prismaquant import full_engine_resource_report as report
    from prismaquant import measured_runtime_prices as prices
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
        report: ("RuntimePriceError", "_integer", "ArtifactReader", "_equal", "_strict_json"),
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
