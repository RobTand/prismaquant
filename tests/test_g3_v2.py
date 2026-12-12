"""CPU contract tests use real tensors and ordered array files."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from prismaquant.g3_v2 import measure_g3, preflight_g3
from prismaquant.g3_numerics import token_kl, fp8_per_token_dynamic


def bind(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def put(path, value):
    path.write_text(json.dumps(value))
    return bind(path)


def make_retained_configuration(tmp_path):
    tokenizer_object = Tokenizer(WordLevel({"token0": 0, "token1": 1, "[prefix]": 2, "token3": 3,
                                          "token4": 4, "token5": 5, "token6": 6}, unk_token="token0"))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text(tokenizer_object.to_str())
    tokenizer = bind(tokenizer_path)
    protocol = put(tmp_path/"protocol.json", {"schema": "prismaquant.g3_protocol/2", "name": "cpu-contract",
        "context_length": 5, "window_count": 2, "vocab_size": 7, "prefix_tokens": ["[prefix]"],
        "prefix_ids": [2], "tensor_parallel_size": 1, "tile_rows": 2})
    windows, teachers, candidates = [], [], []
    for i in range(2):
        tokens = tmp_path/f"tokens-{i}.npy"
        np.save(tokens, np.arange(5, dtype=np.int32))
        windows.append({"window_id": f"w{i}", "tokens_path": str(tokens), "tokens_sha256": bind(tokens)["sha256"]})
        logits = np.arange(28, dtype=np.float32).reshape(4, 7)/10+i
        teacher = tmp_path/f"teacher-{i}.npy"
        candidate = tmp_path/f"candidate-{i}.npy"
        np.save(teacher, logits)
        np.save(candidate, logits+np.arange(7, dtype=np.float32)/100)
        teachers.append({"window_id": f"w{i}", "path": str(teacher), "file_sha256": bind(teacher)["sha256"],
                         "array_sha256": hashlib.sha256(logits.tobytes()).hexdigest()})
        candidates.append({"window_id": f"w{i}", "path": str(candidate), "file_sha256": bind(candidate)["sha256"]})
    panel = put(tmp_path/"panel.json", {"schema": "prismaquant.g3_panel/1", "windows": windows})
    teacher = put(tmp_path/"teacher.json", {"windows": ["w0", "w1"], "prefix": {"ids": [2]},
        "arrays": teachers, "panel": panel, "tokenizer": tokenizer, "source_model_identity": {"model": "cpu-contract"}})
    for row in candidates:
        row["input_tokens_sha256"] = hashlib.sha256(np.array([2, 0, 1, 2, 3, 4], dtype=np.int64)).hexdigest()
    candidate = put(tmp_path/"candidate.json", {"windows": ["w0", "w1"], "arrays": candidates,
        "prefix": {"ids": [2]}, "panel": panel, "tokenizer": tokenizer, "scored_slice": [1, 5]})
    return {"schema": "prismaquant.g3_v2/1", "protocol": protocol, "tokenizer": tokenizer,
        "panel": panel, "teacher": teacher, "candidate": {"backend": "retained_logits", "receipt": candidate},
        "device": "cpu", "criteria": []}


@pytest.fixture
def configuration(tmp_path):
    return make_retained_configuration(tmp_path)


def test_retained_arrays_preserve_order_and_full_precision(configuration, tmp_path):
    facts = measure_g3(configuration, tmp_path/"result.json")
    assert facts["population"]["window_ids"] == ["w0", "w1"]
    array = np.load(facts["artifacts"][0]["path"])
    assert array.dtype == np.float64 and array.shape == (2, 4)
    assert facts["metrics"]["mean_kl"] == float(array.reshape(-1).mean())


def test_preflight_has_no_quality_metrics(configuration):
    assert "metrics" not in preflight_g3(configuration)


def test_teacher_pair_order_is_a_correctness_refusal(configuration, tmp_path):
    path = Path(configuration["teacher"]["path"])
    receipt = json.loads(path.read_text())
    receipt["arrays"].reverse()
    configuration["teacher"] = put(path, receipt)
    with pytest.raises(ValueError, match="order"):
        measure_g3(configuration, tmp_path/"bad.json")


def test_prefix_ids_come_from_the_actual_tokenizer(configuration):
    path = Path(configuration["tokenizer"]["path"])
    tokenizer = Tokenizer(WordLevel({"token0": 0, "token1": 1, "token2": 2, "[prefix]": 3,
                                   "token4": 4, "token5": 5, "token6": 6}, unk_token="token0"))
    path.write_text(tokenizer.to_str())
    configuration["tokenizer"] = bind(path)
    with pytest.raises(ValueError, match="prefix"):
        preflight_g3(configuration)


def test_teacher_integrity_cannot_be_a_dev_stamp(configuration, tmp_path):
    path = Path(json.loads(Path(configuration["teacher"]["path"]).read_text())["arrays"][0]["path"])
    np.save(path, np.ones((4, 7), dtype=np.float32))
    with pytest.raises(ValueError, match="checksum"):
        measure_g3(configuration, tmp_path/"bad.json")


def test_kl_matches_accepted_fp64_operation_order():
    teacher = torch.arange(77, dtype=torch.float32).reshape(11, 7)/10
    candidate = teacher+torch.arange(7)/100
    t, c = torch.log_softmax(teacher.double(), -1), torch.log_softmax(candidate.double(), -1)
    expected = (t.exp()*(t-c)).sum(-1, dtype=torch.float64)
    assert torch.equal(token_kl(teacher, candidate, tile_rows=3, require_cuda=False), expected)


def test_fp8_signed_zero_and_tp_slices():
    x = torch.tensor([[0., -0., 1., -1., 448., -448., 0.00001, -0.00001]])
    codes, scales = fp8_per_token_dynamic(x)
    assert torch.signbit(codes.float())[0, 1]
    assert scales.dtype == torch.float32 and codes.dtype == torch.float8_e4m3fn


def test_changed_input_tokens_do_not_pair_with_the_old_teacher(configuration):
    panel_path = Path(configuration["panel"]["path"])
    panel = json.loads(panel_path.read_text())
    window = panel["windows"][0]
    tokens_path = Path(window["tokens_path"])
    tokens = np.load(tokens_path, allow_pickle=False)
    tokens[0] = 1
    np.save(tokens_path, tokens, allow_pickle=False)
    window["tokens_sha256"] = bind(tokens_path)["sha256"]
    configuration["panel"] = put(panel_path, panel)
    with pytest.raises(ValueError, match="panel.*pairing"):
        preflight_g3(configuration)


def test_tessera_geometry_and_decode_use_only_the_declared_reader(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from prismaquant.g3_v2 import decode_render

    path = tmp_path / "wire"
    path.write_bytes(bytes([1, 2, 7, 8]))
    row = {"render": {"kind": "tessera", "wire": bind(path)}}
    namespace = "isolated_g3_reader"
    def parse(raw):
        geometry = SimpleNamespace(rows=raw[0], columns=raw[1])
        return SimpleNamespace(manifest=SimpleNamespace(geometry=geometry))

    monkeypatch.setitem(sys.modules, "tessera.unit_artifact", None)
    monkeypatch.setitem(sys.modules, namespace + ".unit_artifact", SimpleNamespace(parse_unit_metadata=parse))
    reader = SimpleNamespace(identity={"namespace": namespace},
        read_unit_artifact=lambda raw, device: torch.tensor(list(raw[2:]), device=device).reshape(*raw[:2]))
    with pytest.raises(ValueError, match="geometry"):
        decode_render(row, device="cpu", reader=reader, shape=(2, 1))
    actual = decode_render(row, device="cpu", reader=reader, shape=(1, 2))
    assert actual.dtype == torch.bfloat16 and actual.tolist() == [[7., 8.]]


def test_g3_exl3_render_decodes_bound_wire_to_bfloat16(tmp_path):
    from prismaquant.g3_v2 import _install_weights, _production_cache, decode_render

    path = tmp_path / "wire.bin"
    scales = np.ones(128, dtype=np.float16).tobytes()
    path.write_bytes(scales + scales + bytes(8192) + (0xCBAC1FED).to_bytes(4, "little"))
    row = {"render": {"kind": "exl3", "wire": bind(path), "in_features": 128, "out_features": 128}}
    expected = torch.zeros((128, 128), dtype=torch.bfloat16)
    expected[0, 0] = 236
    actual = decode_render(row, device="cpu")
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
    views = {name: torch.zeros_like(expected) for name in ("a", "b")}
    rows = [dict(row, qname=name, format="EXL3", source_sha256=hashlib.sha256(bytes(expected.nbytes)).hexdigest(),
                 rendered_sha256=hashlib.sha256(expected.view(torch.uint8).numpy()).hexdigest()) for name in views]
    cache = _production_cache({})
    _install_weights({"max_resident_bytes": 1536 * 1024}, cache, rows, views)
    assert not cache.weights and all(torch.equal(view, expected) for view in views.values())
    row["render"]["kind"] = "unsupported"
    with pytest.raises(ValueError, match="unsupported G3 rendered wire kind"):
        decode_render(row, device="cpu")


@pytest.mark.parametrize("field", ["panel", "tokenizer", "prefix", "scored_slice", "input_tokens_sha256", "legacy"])
def test_refuse_unpaired_candidate(configuration, field):
    path = Path(configuration["candidate"]["receipt"]["path"])
    receipt = json.loads(path.read_text())
    if field == "legacy":
        receipt = {k: receipt[k] for k in ("arrays", "windows")}
    elif field == "input_tokens_sha256":
        receipt["arrays"][0][field] = "0" * 64
    else:
        receipt[field] = {"prefix": {"ids": [0]}, "scored_slice": [0, 4]}.get(field, {"sha256": "0" * 64})
    configuration["candidate"]["receipt"] = put(path, receipt)
    with pytest.raises(ValueError, match="candidate"):
        preflight_g3(configuration)


def test_activation_plan_uses_exact_layer_and_named_scale_group(tmp_path):
    from types import SimpleNamespace
    from prismaquant.g3_v2 import _activation_plan

    names = [f"model.layers.1.experts.{i}.gate_proj" for i in range(4)]
    header = json.dumps({n + ".input_global_scale": {
        "dtype": "F32", "shape": [], "data_offsets": [4*i, 4*i+4]} for i, n in enumerate(names)}).encode()
    path = tmp_path / "scales"
    path.write_bytes(len(header).to_bytes(8, "little") + header + np.array([8, 2, 4, 1], "<f").tobytes())
    receipt = put(tmp_path / "scales.json", {"schema": "prismaquant.selected_priced_scales.v1",
        "input_scales": bind(path), "activation_scale_grouping_declaration": {"groups": {
            "a": {"members": names[:2]}, "b": {"members": names[2:]}}}})
    runner = SimpleNamespace(layer_index_for_qname=lambda name: int(name.split(".")[2]))
    projected = {n: SimpleNamespace(expert_id=i, projection_name="gate_proj") for i, n in enumerate(names)}
    specs = [dict(qname=n, kind="routed", role="gate_proj", expert=i, family="T4",
                  contract="e2m1_group16_ue4m3_static", scale=dict(
                      source=n+".input_global_scale", group="a", members=names[:2]))
             for i, n in enumerate(names[:2])]

    def plan(items):
        return _activation_plan(dict(static_scales=receipt, activation_specs=items), runner, projected)

    assert [(s.scale.raw, s.scale.effective) for s in plan(specs)[1]] == [(8, 2), (2, 2)]
    for layer in ("1", True, 1.0, 2):
        with pytest.raises(ValueError, match="layer"):
            plan([dict(specs[0], layer=layer)])
    for change in (dict(group="b"), dict(members=names[2:]), dict(group="b", members=names[2:]),
                   dict(source=specs[1]["scale"]["source"])):
        with pytest.raises(ValueError, match="scale"):
            plan([dict(specs[0], scale=dict(specs[0]["scale"], **change))])


def test_wire_budget_precedes_first_decode_and_counts_existing_storage():
    from prismaquant.g3_v2 import _install_weights, _production_cache

    cache = _production_cache({})
    storage = torch.zeros(256 * 1024)
    cache.weights["other", "BF16"] = storage[:1]
    views = {"a": torch.zeros(128, 128, dtype=torch.bfloat16), "b": torch.zeros(256, 128, dtype=torch.bfloat16)}
    rows = [dict(qname=n, format="EXL3", source_sha256=hashlib.sha256(bytes(v.nbytes)).hexdigest(),
                 render=dict(kind="exl3", in_features=128, out_features=v.size(0))) for n, v in views.items()]
    with pytest.raises(ValueError, match="b: .*budget"):
        _install_weights({"max_resident_bytes": 3 * 1024**2}, cache, rows, views)
