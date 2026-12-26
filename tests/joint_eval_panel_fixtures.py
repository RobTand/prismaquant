import json

import torch
from safetensors.torch import save_file

from prismaquant.digests import bytes_sha256hex, file_sha256hex
from prismaquant.joint_eval_panel import DRAW_SCHEMA, STATUS


def _calibration_artifact(tmp_path, name, *, rows, seqlen, seed, first_token=0,
                          provenance_overrides=None):
    """One genuine safetensors draw with the production provenance roster."""
    ids = (torch.arange(rows * seqlen, dtype=torch.int64)
           + first_token).reshape(rows, seqlen)
    provenance = {'source': 'wikitext-2-raw-v1/train', 'split_role': 'calibration',
                  'model': '/models/tiny', 'seed': seed,
                  'text_sha256': bytes_sha256hex(b'fixture-corpus'),
                  'nsamples': rows, 'seqlen': seqlen, 'fit_tokens': rows * seqlen,
                  'fit_ids_sha256': bytes_sha256hex(ids.to(torch.int32).numpy().tobytes())}
    provenance.update(provenance_overrides or {})
    path = tmp_path / name
    save_file({'calibration_ids': ids}, str(path),
              metadata={'calibration_provenance': json.dumps(provenance)})
    return path, file_sha256hex(path), ids, provenance


def _encoding_calibration(tmp_path):
    from prismaquant.calibration_data import load_calibration_input
    path, sha, ids, _ = _calibration_artifact(tmp_path, 'encoding.safetensors',
                                              rows=4, seqlen=8, seed=3)
    _, calibration = load_calibration_input(path, expected_sha256=sha,
                                            n_samples=4, seqlen=8)
    return calibration, ids


def _fresh_draw(tmp_path, encoding, *, provenance_overrides=None):
    """A genuine fresh draw with the delivered 2048-token context (2x2048)."""
    path, sha, ids, _ = _calibration_artifact(
        tmp_path, 'fisher-draw.safetensors', rows=2, seqlen=2048, seed=5,
        first_token=4096, provenance_overrides=provenance_overrides)
    draw = {'schema': DRAW_SCHEMA, 'status': STATUS,
            'encoding_calibration_input_sha256': encoding['artifact_sha256'],
            'calibration_input': {'path': str(path), 'sha256': sha},
            'shape': list(ids.shape),
            'calibration_sha256': bytes_sha256hex(ids.numpy().tobytes())}
    return draw, ids


def _plan_config(tmp_path, encoding):
    return {'schema': 'prismaquant.joint_aura.plan.v1',
            'calibration_input': {'path': str(tmp_path / 'encoding.safetensors'),
                                  'sha256': encoding['artifact_sha256']},
            "execution": {"n_calib_samples": 4, "calib_seqlen": 8,
                          "n_probes": 5, "seed_base": 17000, "probe_microbatch": 1,
                          "token_scope": "all", "temperature": 1.0,
                          "boundary_storage": {"directory": "/boundaries"}}}


def fixture(names=None):
    """Build joint cost rows for the allocator currency check."""
    from joint_aura_diagnostics_fixtures import _rebuild, _row

    names = names or ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"]

    def probe_context(probe):
        probe.update(calibration_shape=[2, 4], calibration_dtype="torch.int64")
        probe["source_model"]["source"] = "/fixture/model"

    costs = {}
    for name in names:
        fp8 = _row(name, [1., -2., 3., -4.])
        bf16 = _row(name, [0.] * 4, fmt="BF16")
        costs[name] = {
            "FP8_E4M3": _rebuild(fp8, probe_change=probe_context),
            "BF16": _rebuild(bf16, probe_change=probe_context,
                             operator_change=lambda op: op.update(rendered_weight=op["source_weight"])),
        }
    return {
        "schema": "prismaquant.aura_cost.v1", "formats": ["FP8_E4M3", "BF16"],
        "stats": {name: dict(h_trace=1., n_params=4, in_features=2, out_features=2)
                  for name in names},
        "costs": costs,
        "provenance": dict(cost_mode="aura", joint_activation=True,
                           cost_currency="joint_aura_predicted_dloss"),
    }
