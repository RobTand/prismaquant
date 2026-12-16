# Tessera Qwen4 mod

This mod prepares the `vllm-node` image for a Tessera Qwen4 checkpoint. The vLLM of the image must have
native Qwen4 support. Do not apply `mods/qwen4` before it.

`run.sh` does two steps. You can run it again on the same container.

1. `patch_vllm.py` checks that vLLM registers `Qwen4MoeForConditionalGeneration` and
   `Qwen4ExpForConditionalGeneration` and has `config/engram.py`. Then it edits two files of the installed vLLM. They are the edits that Tessera makes in
   its own Qwen4 image (`images/serving/patches/qwen4_gdn.py`).
   - `model_executor/models/qwen3_5.py`: four mapper rules get a `.` at the end of each name.
     The script compares each complete rule, with its shard ID.
     Without the edit, the rule `.in_proj_qkv` changes the fused wire name
     `.in_proj_qkvz.wire_bytes` to `.in_proj_qkvzz.wire_bytes`, and the load stops (Tessera #2425).
     For each source that the script accepts, the result is the same as the result of the Tessera patch.
     On the vLLM source of the reviewed image, that result has SHA-256 `26bc836a…`, as `AGENTS.md` records.
   - `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`: one output buffer starts at zero.
     Without the edit, the startup profile reads memory that has no value (Tessera #2503).
2. It installs `tessera-quant` at commit `fd7b0af2d198846d243c71414a763b6dd2ebd17e` with
   `uv pip install --no-deps --no-build-isolation`. It reads the installed commit before and after.
   It builds no `tessera-wire-rs` engine, which this commit requires for CPU wire work (Tessera #3135).

`run.sh` itself has not run in a container. The script stops with a non-zero status when vLLM has no native Qwen4 support, when a source line is not the expected line, or when the
installed Tessera is not the pinned commit. It writes no file before all lines agree.

The image must have `git`, `uv` and `setuptools` 77 or later. Tessera compiles its CUDA sources
at the first use, for which it needs `nvcc` and `ninja`. Without them, Tessera refuses the routed kernels.
