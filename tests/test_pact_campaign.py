from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import read_json, write
from prismaquant.pact_campaign_offload import arm_view, body_source, shared_files
from prismaquant.pact_campaign_probe import measure_b2


def test_frozen_independent_projection_b2_and_missing_cotangent():
    from prismaquant.kl_fisher import fisher_probe_scalar

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.eye(3))
            self.ple = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.ple.weight.copy_(torch.eye(3))
            self.ple.requires_grad_(False)

        def forward(self, input_ids, use_cache):
            rows = self.emb(input_ids)
            ple = self.ple(rows)
            return SimpleNamespace(logits=rows + (ple.detach() if disconnect else ple))

    model = Teacher()
    fmt = "TESSERA_BF16_K1_R1024"
    fit = torch.tensor([[0, 1], [1, 2]])
    renders = {("ple", fmt): torch.zeros(3, 3)}
    disconnect = False
    values, seen = measure_b2(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)
    expected = 0.
    for i, ids in enumerate(fit):
        rows = model.emb(ids).unsqueeze(0)
        output = rows.clone().requires_grad_()
        for seed in (5774, 5775):
            scalar = fisher_probe_scalar(rows + output, seed=seed, token_scope="all", distribution="rademacher",
                                        global_row_offset=i, token_count_override=fit.numel())
            g, = torch.autograd.grad(scalar, output)
            expected += float((g * rows).sum().square()) / 4
    assert expected > 0 and values["ple", fmt] == pytest.approx(expected)
    assert seen == {"ple": 2}
    disconnect = True
    with pytest.raises(ValueError, match="no gradient"):
        measure_b2(model, fit, {"ple": model.ple}, None, None, renders, (fmt,), {}, 2, 5774)


def test_offload_split_source_and_arm_view(tmp_path):
    src, shared, body, view = [tmp_path / k for k in ("src", "shared", "body", "view")]
    for d in (src, shared, body, view):
        d.mkdir()
    ngram = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    x = torch.tensor([17., 19.], dtype=torch.bfloat16)
    save_file(dict(ngram=ngram, weight=x), src / "mixed.safetensors")
    write(src, "model.safetensors.index.json", codec.encoded(dict(weight_map=dict.fromkeys(("ngram", "weight"), "mixed.safetensors"))))
    shard = shared / "rows.safetensors"
    save_file(dict(ngram=ngram), shard)
    index = write(shared, "ngram.index.json", codec.encoded(dict(weight_map=dict(ngram=shard.name))))
    sums = write(shared, "sums.json", codec.encoded({shard.name: file_sha256hex(shard)}))
    mapping, files = shared_files(dict(index=index, sha256sums=sums), shared, dict(ngram=dict(shape=[3, 4])))
    plan = dict(model=str(src), shared_files=dict(files=files, weight_map=mapping, payload_bytes=24))
    spec = dict(plan_inputs=write(tmp_path, "plan.json", codec.encoded(plan)))
    body_source(spec, tmp_path, body)
    idx = "model.safetensors.index.json"
    body_index = read_json((body / idx).read_bytes())
    assert body_index == dict(metadata=dict(total_size=4), weight_map=dict(weight="mixed.safetensors"))
    arm_view(dict(**spec, body=str(body), body_index=dict(path=idx, sha256=file_sha256hex(body / idx))), tmp_path, view)
    assert read_json((view / idx).read_bytes()) == dict(metadata=dict(total_size=28),
        weight_map=dict(weight="mixed.safetensors",ngram="rows.safetensors"))
    assert Path(read_json((view / "mounts.json").read_bytes())[shard.name]).samefile(shard)
    save_file(dict(ngram=ngram+1, weight=x), src / "mixed.safetensors")
    with pytest.raises(ValueError, match="shared BF16 values differ"):
        body_source(spec, tmp_path, body)
