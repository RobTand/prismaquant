"""Check native reference provenance with synthetic CPU inputs and receipts."""
import json
from pathlib import Path

import torch


RECORDS = b'''[{"activation":{"static_contract":{"measured_as_served":true}},"data":{},"name":"missing","probe":null},{"activation":{"static_contract":{"measured_as_served":true}},"data":{"reference_served_quantizer":[]},"name":"malformed","probe":null},{"activation":{"static_contract":{"measured_as_served":true}},"data":{"reference_served_quantizer":{"backend":"model"}},"name":"wrong-backend","probe":null},{"activation":{"static_contract":{"measured_as_served":true}},"data":{"reference_served_quantizer":{"backend":"registered_scaled_fp4_quant","dequant_kernel":null,"image_content_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","op":"scaled_fp4_quant","platform":"fixture","schema":"prismaquant.served_quantizer_identity.v1","torch":"fixture","torch_git":"fixture","vllm":"fixture"}},"name":"other-build","probe":{"arithmetic":{"served_quantizer":{"backend":"registered_scaled_fp4_quant","dequant_kernel":null,"image_content_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","op":"scaled_fp4_quant","platform":"fixture","schema":"prismaquant.served_quantizer_identity.v1","torch":"fixture","torch_git":"fixture","vllm":"fixture"}}}},{"activation":{"static_contract":{"measured_as_served":true}},"data":{"reference_served_quantizer":{"backend":"registered_scaled_fp4_quant","dequant_kernel":null,"image_content_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","op":"scaled_fp4_quant","platform":"fixture","schema":"prismaquant.served_quantizer_identity.v1","torch":"fixture","torch_git":"fixture","vllm":"fixture"}},"name":"matching","probe":{"arithmetic":{"served_quantizer":{"backend":"registered_scaled_fp4_quant","dequant_kernel":null,"image_content_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","op":"scaled_fp4_quant","platform":"fixture","schema":"prismaquant.served_quantizer_identity.v1","torch":"fixture","torch_git":"fixture","vllm":"fixture"}}}},{"activation":{"quantizes_input":false},"data":{"reference_served_quantizer":[]},"name":"legacy","probe":null}]
'''
STAMP = "reference_served_quantizer"
CASES = {case["name"]: case for case in json.loads(RECORDS)}
REFERENCE = CASES["matching"]["data"][STAMP]
MISSING = "static native references require their registered served quantizer identity"
DIFFERS = "native reference quantizer differs from actual joint quality arithmetic"


def test_design_note_and_architecture_describe_the_shipped_stamp():
    docs = Path(__file__).resolve().parents[1] / "docs"
    note = (docs / "design/native_panel_served_quantizer_identity_2026-09-19.md").read_text(encoding="utf-8")
    assert "**Status: shipped.**" in note, "The design note must identify the stamp as shipped."
    assert f"`{STAMP}`" in note
    architecture = (docs / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for label, terms in (
        ("Preparation", (STAMP, "only for a measured-as-served static", "effective_served_quantizer_identity",
                         "contract binding takes priority over the process binding")),
        ("Ordinary freeze", ("must match the validated joint AURA probe arithmetic", "carries the stamp")),
        ("Execution-first freeze", ("registered_scaled_fp4_quant", "no joint quality row",
                                    "does not compare arithmetic", "carries the stamp")),
        ("Receipt admission", ("Direct admission checks", "Late-bound admission resolves the binding first",
                               "final joint arithmetic", "makes the same comparison", "refuse an unstamped")),
    ):
        _, found, text = architecture.partition(f"- **{label}.**")
        assert found, label
        paragraph = " ".join(text.split("\n\n", 1)[0].split())
        for term in terms:
            assert term in paragraph, f"{label}: Include {term}."


def test_docs_describe_reference_quantizer_stamp_validation():
    docs = Path(__file__).resolve().parents[1] / "docs"
    for path, start, end in (
        ("design/native_panel_served_quantizer_identity_2026-09-19.md", "## Freeze", "The exact QDQ gate"),
        ("ARCHITECTURE.md", "- **Ordinary freeze.**", "- **One Triton trap"),
    ):
        text = (docs / path).read_text(encoding="utf-8").partition(start)[2].partition(end)[0]
        for field in ("prismaquant.served_quantizer_identity.v1", "scaled_fp4_quant", "platform", "torch",
                      "torch_git", "vllm", "image_content_sha256"):
            assert f"`{field}`" in text, f"{path}: Include `{field}`."
