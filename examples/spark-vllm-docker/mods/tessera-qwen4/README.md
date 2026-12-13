# Tessera Qwen4 mod

This mod prepares the `vllm-node` image for a Tessera Qwen4 checkpoint. Apply it after `mods/qwen4`.

`run.sh` does two steps. You can run it again on the same container.

1. `patch_vllm.py` edits two files of the installed vLLM. They are the edits that Tessera makes in
   its own Qwen4 image (`images/serving/patches/qwen4_gdn.py`).
   - `model_executor/models/qwen3_5.py`: four mapper rules get a `.` at the end of each name.
     Without the edit, the rule `.in_proj_qkv` changes the fused wire name
     `.in_proj_qkvz.wire_bytes` to `.in_proj_qkvzz.wire_bytes`, and the load stops (Tessera #2425).
     On the vLLM source of the reviewed image, the result has SHA-256 `26bc836a…`, as `AGENTS.md` records.
   - `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`: one output buffer starts at zero.
     Without the edit, the startup profile reads memory that has no value (Tessera #2503).
2. It installs `tessera-quant` at commit `8c6fa26cd7fe84701ea90897f3bf75d143217799` with
   `uv pip install --no-deps --no-build-isolation`. It reads the installed commit before and after.

`run.sh` itself has not run in a container. The script stops with a non-zero status when a source line is not the expected line, or when the
installed Tessera is not the pinned commit. It writes no file before all lines agree.

The image must have `git`, `uv` and `setuptools` 77 or later. Tessera compiles its CUDA sources
at the first use, for which it needs `nvcc` and `ninja`. Without them, Tessera refuses the routed kernels.
