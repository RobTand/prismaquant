"""Apply the Tessera Qwen4 source edits to the vLLM package at the given path."""
import sys
from pathlib import Path

GDN_OUTPUT = (
    "        # Uninitialized like the other attention backends: _forward_core\n"
    "        # writes every row up to num_actual_tokens. Padding rows behind it\n"
    "        # are only read by row-wise ops and never reach sampled outputs.\n"
    "        core_attn_out = torch.{}("
)
EDITS = {
    # A fused wire name such as `.in_proj_qkvz.wire_bytes` must not match `.in_proj_qkv`.
    "model_executor/models/qwen3_5.py": [
        (f'".in_proj_{member}": (".in_proj_{owner}",', f'".in_proj_{member}.": (".in_proj_{owner}.",')
        for member, owner in (("qkv", "qkvz"), ("z", "qkvz"), ("b", "ba"), ("a", "ba"))
    ],
    # The startup profile reads this buffer before the attention core writes it.
    "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py": [
        (GDN_OUTPUT.format("empty"), GDN_OUTPUT.format("zeros")),
    ],
}


def edited(name, text):
    for old, new in EDITS[name]:
        found = text.count(old), text.count(new)
        if found == (1, 0):
            text = text.replace(old, new)
        elif found != (0, 1):
            raise SystemExit(f"[tessera-qwen4] {name} has neither exactly one {old!r} nor exactly one {new!r}.")
    return text


def main(vllm):
    # Check every file before the first write.
    texts = {name: edited(name, Path(vllm, name).read_text()) for name in EDITS}
    for name, text in texts.items():
        Path(vllm, name).write_text(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
