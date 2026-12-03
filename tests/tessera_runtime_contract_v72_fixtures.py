from pathlib import Path

# Tessera 9b8e08867 runtime_contract.json with the changelog removed.
# The measured GB10 vectors include the padded rows.
FIXTURE = Path(__file__).parent / "fixtures" / "tessera_runtime_contract_v72.json"
TESSERA_REF = "9b8e08867"
PLATFORM = "sm_121"
NVFP4 = "e2m1_group16_ue4m3_dynamic_t2"
FP8 = "e4m3_per_row_unfloored_t2"
STATIC = "e2m1_group16_ue4m3_static"
FP8_DEFAULT = "fp8_per_token_dynamic"
FAMILY = "TESSERA_E4M3_K1"
IMAGE = "localhost/prismaquant/spark-vllm-nccl230@sha256:" + (
    "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
BUILDS = {
    NVFP4: "sha256:490b68417fc46c654f9fd935022270a386196b770aa31d94fc8057edfefac4cc",
    FP8: "sha256:a0ae998f172aac3ca2d55e977886376bdfebc56149ce90aae2f26409dd36e326",
}
