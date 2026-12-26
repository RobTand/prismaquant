"""Extracted fixtures from tests/test_glm_mtp_capture.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import importlib.metadata
import json
import re
from types import SimpleNamespace
import pytest
from safetensors.torch import save_file
from prismaquant import genuine_weight_initialization
from prismaquant import glm_mtp
from prismaquant import tessera_hessian as th
from prismaquant.model_profiles.glm5_next import Glm5NextProfile
from tests.dag_fixtures.glm5_next_streamed_forward_parity import _build_tiny_model, _torch_only_causal_conv1d
from tests.dag_fixtures.glm_mtp_layer import BACKBONE, _randomize, _text_config
from tests.dag_fixtures.glm_campaign_streaming import write_original_layout_checkpoint


torch = pytest.importorskip("torch")


PROFILE = Glm5NextProfile()


PREFIX = f"model.language_model.layers.{BACKBONE}."


@pytest.fixture(scope="module")
def layer():
    with genuine_weight_initialization():
        built = glm_mtp.Glm5NextMtpLayer(_text_config())
    _randomize(built, 20260926)
    with torch.no_grad():
        # A random correction bias of the router's own scale starves some of
        # six experts on a few dozen rows, and the collector rightly refuses
        # an expert no row reached. Keep it, but small beside the scores.
        built.mlp.gate.e_score_correction_bias.mul_(0.05)
    built = built.to(torch.float32).eval()
    for parameter in built.parameters():
        parameter.requires_grad_(False)
    return built


def _per_expert_checkpoint(layer):
    """The layer as the checkpoint stores it: one tensor per expert and
    projection. Gate rows come first in the packed tensor because
    Transformers' `_apply_gate` chunks `gate, up`; that is written out here by
    hand rather than read from the profile under test."""
    state = {PREFIX + name: tensor.detach().clone()
             for name, tensor in layer.state_dict().items()
             if not name.startswith("mlp.experts.")}
    inter = layer.config.moe_intermediate_size
    gate_up = layer.mlp.experts.gate_up_proj.detach()
    down = layer.mlp.experts.down_proj.detach()
    for expert in range(gate_up.shape[0]):
        state[f"{PREFIX}mlp.experts.{expert}.gate_proj.weight"] = gate_up[expert, :inter].clone()
        state[f"{PREFIX}mlp.experts.{expert}.up_proj.weight"] = gate_up[expert, inter:].clone()
        state[f"{PREFIX}mlp.experts.{expert}.down_proj.weight"] = down[expert].clone()
    return state


N_SEQUENCES, SEQ_LEN, MAX_ROWS = 4, 13, 4


CALIBRATION_TEXT = "the tiny MTP checkpoint's calibration corpus"


def _calibration_rows(ids):
    """The draw as ``tessera_campaign._calibration_tokens`` returns it."""
    return [ids[index:index + 1] for index in range(ids.shape[0])]


LAST = BACKBONE - 1


DENSE_UNIT = "model.language_model.layers.0.mlp.down_proj"


def _runtime():
    return dict(torch=torch.__version__, cuda=torch.version.cuda,
                transformers=importlib.metadata.version("transformers"))


BODY_REQUEST = {"grid": "E4M3", "q256": 256, "source_layout": "unpacked_per_expert"}


def _producer(monkeypatch):
    """The explicitly declared public producer, not the serving interpreter."""
    from projection_producer_fixture import require_projection_producer
    return require_projection_producer(monkeypatch)


def _build_wide_model():
    """The tiny model at the widths ``test_glm_campaign_streaming`` prices."""
    from tests.dag_fixtures.glm5_next_streamed_forward_parity import _build_model, _tiny_config

    config = _tiny_config()
    config.text_config.hidden_size = 256
    config.text_config.intermediate_size = 512
    config.text_config.moe_intermediate_size = 256
    config.vision_config.out_hidden_size = 256
    torch.manual_seed(20260826)
    return _build_model(type(config).from_dict(config.to_dict()))


@pytest.fixture
def mtp_source(request, tmp_path, monkeypatch):
    """A two-layer GLM checkpoint plus its MTP layer (index 2), a body census
    and a complete canonical capture over one body unit.

    The MTP layer is stored in float32 unless the test asks for another dtype
    (``indirect`` parametrization). A ``{"dtype": ..., "wide": True}``
    parameter widens the model to 256-column Linears, a complete Tessera
    superblock width; CHANNEL-plane encodes also admit narrower units."""
    param = getattr(request, "param", torch.float32)
    mtp_dtype, wide = ((param["dtype"], param.get("wide", False))
                       if isinstance(param, dict) else (param, False))
    import prismaquant.model_profiles.glm5_next as glm5_profile
    from safetensors import safe_open
    from transformers import AutoConfig

    from prismaquant import tessera_calibration_cache as cc
    from prismaquant.tessera_campaign import calibration_census

    monkeypatch.setenv("PRISMAQUANT_TMPDIR", str(tmp_path / "staging"))
    _producer(monkeypatch)
    serving_parts = pytest.importorskip("tessera.serving_parts")
    # The profile names GLM-5.3-Flash's MTP layer by its index, 45, and the
    # streamed loader drops it by that name. Here the MTP layer is 2.
    monkeypatch.setattr(glm5_profile, "_MTP_LAYER_RE",
                        re.compile(r"^model\.language_model\.layers\.2\."))
    source = tmp_path / "source"
    write_original_layout_checkpoint(_build_wide_model() if wide else _build_tiny_model(), source)
    config = json.loads((source / "config.json").read_text())
    # One MTP layer, and an indexer that keeps every key of a 12-row draft.
    config["text_config"].update(num_nextn_predict_layers=1, index_topk=16,
                                 index_kpool_always_select_tail=True)
    (source / "config.json").write_text(json.dumps(config))
    text_config = AutoConfig.from_pretrained(source).text_config
    text_config._attn_implementation = "eager"
    dense_shape = [int(text_config.hidden_size), int(text_config.intermediate_size)]
    with genuine_weight_initialization():
        mtp = glm_mtp.Glm5NextMtpLayer(text_config)
    _randomize(mtp, 20260927)
    with torch.no_grad():
        mtp.mlp.gate.e_score_correction_bias.mul_(0.05)
    mtp = mtp.to(mtp_dtype).eval()
    mtp_state = _per_expert_checkpoint(mtp)
    save_file({key: value.contiguous() for key, value in mtp_state.items()},
              str(source / "model-mtp.safetensors"))
    with safe_open(str(source / "model.safetensors"), framework="pt") as handle:
        weight_map = dict.fromkeys(handle.keys(), "model.safetensors")
    weight_map.update(dict.fromkeys(mtp_state, "model-mtp.safetensors"))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}))

    version = importlib.metadata.version("transformers")
    contract = dict(schema="prismaquant.streaming_initialization.v1",
        scope="streamed_text_source_forward", status="completed",
        transformers_version=version, model_class="SyntheticSource",
        dtype="torch.float32", layers_prefix="model.language_model.layers.",
        num_layers=BACKBONE, persistent_tensors=2, derived_buffers=0,
        state_sha256="a" * 64, source_map_sha256="b" * 64)
    # The draw a campaign row recomputes from its own tokens
    # (``tessera_campaign._calibration_tokens``, which a campaign test replaces
    # with CALIBRATION_TEXT and these ids): the body census's rows give the
    # (max, min) pair, as the real body census's do.
    ids = torch.randint(2, 128, (N_SEQUENCES, SEQ_LEN), generator=torch.Generator().manual_seed(31))
    calibration = th.calibration_identity(
        CALIBRATION_TEXT, _calibration_rows(ids), fit_tokens=4,
        source="wikitext-2-raw-v1/train", split_role="calibration", model=str(source),
        seed=0, nsamples=N_SEQUENCES, seqlen=SEQ_LEN, fit_tokens_min=4)
    # The body census's producer block: the producer's own seal of this
    # checkpoint, and the nominal question the body asked for each stack.
    producer = {"schema": "tessera.expert_projection.v1",
                "source": serving_parts.source_identity(source), "stacks": {}}
    census = calibration_census(
        {DENSE_UNIT: 4}, {DENSE_UNIT: 3.0},
        args=SimpleNamespace(model=str(source), nsamples=N_SEQUENCES, seqlen=SEQ_LEN,
                             seed=0, layer_stride=1),
        groups={"u:" + DENSE_UNIT: [DENSE_UNIT]}, dense_targets=[DENSE_UNIT],
        expert_targets=[], shapes={DENSE_UNIT: dense_shape},
        identity={key: calibration[key] for key in ("text_sha256", "fit_ids_sha256")},
        expert_projection={"producer": producer, "request": {
            "model.language_model.layers.1.mlp.experts": dict(BODY_REQUEST)}},
        model_load_contract=contract,
        attention_implementation="eager", capture_runtime=_runtime())
    census_path = tmp_path / "census.json"
    census_path.write_text(json.dumps(census))
    canonical = cc.capture_identity(census_path, calibration=calibration, max_act_rows=MAX_ROWS,
        model_load_contract=contract, attention_implementation="eager")
    rows = torch.randn(4, dense_shape[1])
    capture = cc.publish_capture(tmp_path / "canonical", census_path=census_path,
        identity=canonical, acts={DENSE_UNIT: rows}, hessians={DENSE_UNIT: rows.T @ rows},
        counts=census["counts"], maxima=census["max_abs"])
    return SimpleNamespace(source=source, text_config=text_config, mtp=mtp, census=census,
                           census_path=census_path, canonical=canonical, capture=capture,
                           ids=ids, root=tmp_path)


def _runner(env, *, source_authentication=None, name="offload"):
    from prismaquant.cost_streaming import build_streamed_causal_lm

    return build_streamed_causal_lm(
        str(env.source), device=torch.device("cpu"), dtype=torch.float32,
        offload_folder=str(env.root / name), profile=PROFILE, max_cache_slots=2,
        prefetch_workers=1, prefetch_min_available_gb=0, cache_headroom_gb=0,
        prefetch_lookahead=1, require_prefetched_residency=True,
        attn_implementation="eager",
        **({"source_authentication": source_authentication}
           if source_authentication is not None else {}))


def _write_boundaries(env, activations):
    """Stage A's layer-input entries, as the shared boundary manifest lists them."""
    from prismaquant.joint_adjoint_checkpoints import exact_entry_record
    from prismaquant.perturbed_x_cache import write_exact_activation_cache_entry

    session = {"generation": "stage-a", "run_identity_sha256": "f" * 64}
    records = []
    for index in range(N_SEQUENCES):
        value = activations[index:index + 1].contiguous()
        nbytes = value.numel() * value.element_size()
        reference = write_exact_activation_cache_entry(
            env.root / "boundaries", f"boundary-{index}-{LAST}-at-{LAST}", value,
            identity={"coordinates": {"batch": index, "boundary": LAST, "probe": None},
                      "kind": "boundary", "session": session, "slot": f"boundary-{index}-{LAST}"},
            max_tensor_bytes=nbytes, max_file_bytes=nbytes + (1 << 16))
        records.append(exact_entry_record(reference))
    return {"session": session, "records": records}
