"""Real CPU audit parity for metadata-only merging, without any forward."""

import copy
import itertools
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from prismaquant.digests import DIRECT_ASCII_STRICT
from prismaquant.streaming_model import _StreamingInitializationAudit
from prismaquant.streaming_initialization import validate_streaming_selected_initialization_witness


class TinyState(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.register_buffer("phase", torch.arange(2, dtype=torch.float32), persistent=False)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = TinyState()
        self.norm = TinyState()
        self.lm_head = TinyState()
        self.layers = nn.ModuleList([TinyState() for _ in range(4)])


def audit_fixture():
    model = TinyModel()
    checkpoint = {name: name for name, _ in model.named_parameters()}
    context = SimpleNamespace(
        model=model, layers_prefix="layers.", num_layers=4, dtype=torch.float32,
        weight_ckpt=checkpoint, weight_shard={name: "toy.safetensors" for name in checkpoint},
        install_resolvers=[{f"layers.{i}.weight": None} for i in range(4)],
    )

    def observed(layers):
        audit = _StreamingInitializationAudit(context)
        for layer in layers:
            audit.observe_layer(layer, context.install_resolvers[layer])
        return audit

    expected = observed(range(4)).complete()
    witnesses = [observed(layers).complete_selected(layers) for layers in ([0], [1, 2], [3])]
    return expected, witnesses, observed


def merge(witnesses, expected):
    # Kept inside the call so RED proves the genuinely missing helper, not
    # an unrelated fixture or dependency collection failure.
    from prismaquant.streaming_initialization import merge_streaming_selected_initialization_witnesses

    return merge_streaming_selected_initialization_witnesses(witnesses, expected_contract=expected)


def reseal(witness):
    state = witness["state"]
    witness["persistent_tensors"] = sum(r["kind"] == "checkpoint" for r in state.values())
    witness["derived_buffers"] = sum(r["kind"] == "derived_buffer" for r in state.values())
    witness["state_sha256"] = DIRECT_ASCII_STRICT.sha256(state)


def test_merge_equals_real_audit_complete_for_every_input_order():
    expected, witnesses, _ = audit_fixture()
    before = copy.deepcopy(witnesses)
    for order in itertools.permutations(witnesses):
        assert merge(order, expected) == expected
    assert witnesses == before


def test_merge_single_complete_selection_and_generator():
    expected, _, observed = audit_fixture()
    witness = observed(range(4)).complete_selected(range(4))
    assert merge(iter([witness]), expected) == expected


@pytest.mark.parametrize("case", ["empty", "gap", "overlap", "noncontiguous", "incomplete"])
def test_merge_refuses_bad_coverage(case):
    expected, witnesses, observed = audit_fixture()
    if case == "empty":
        witnesses = []
    elif case == "gap":
        witnesses.pop(1)
    elif case == "overlap":
        witnesses.append(observed([2, 3]).complete_selected([2, 3]))
    elif case == "noncontiguous":
        witnesses = [observed([0, 2]).complete_selected([0, 2]),
                     observed([1, 3]).complete_selected([1, 3])]
    else:
        witnesses[1]["status"] = "pending"
    with pytest.raises(ValueError):
        merge(witnesses, expected)


@pytest.mark.parametrize("field", ["transformers_version", "model_class", "dtype",
                                   "layers_prefix", "source_map_sha256", "total_model_layers"])
def test_merge_refuses_identity_difference(field):
    expected, witnesses, _ = audit_fixture()
    if field == "total_model_layers":
        witnesses[1][field] += 1
    elif field == "source_map_sha256":
        witnesses[1][field] = "f" * 64
    elif field == "layers_prefix":
        old = witnesses[1][field]
        witnesses[1][field] = "other.layers."
        witnesses[1]["state"] = {
            name.replace(old, "other.layers.") if name.startswith(old) else name: record
            for name, record in witnesses[1]["state"].items()
        }
        reseal(witnesses[1])
    else:
        witnesses[1][field] += "-other"
    with pytest.raises(ValueError):
        merge(witnesses, expected)


@pytest.mark.parametrize("case", ["roster", "shape", "dtype", "kind", "derived_digest"])
def test_merge_refuses_every_head_record_difference(case):
    expected, witnesses, _ = audit_fixture()
    witness = witnesses[1]
    # Change a head other than the first to check the entire roster/record set.
    name = "norm.weight"
    record = witness["state"][name]
    if case == "roster":
        witness["head_state_names"].remove(name)
        del witness["state"][name]
    elif case == "shape":
        record["shape"] = [4]
    elif case == "dtype":
        record["dtype"] = "torch.bfloat16"
    elif case == "kind":
        record.update(kind="derived_buffer", sha256="f" * 64)
    else:
        witness["state"]["norm.phase"]["sha256"] = "f" * 64
    reseal(witness)
    with pytest.raises(ValueError):
        merge(witnesses, expected)


@pytest.mark.parametrize("case", ["missing_body", "state_digest", "body_record", "count_type"])
def test_merge_refuses_state_or_census_difference(case):
    expected, witnesses, _ = audit_fixture()
    witness = witnesses[1]
    if case == "missing_body":
        for name in [name for name in witness["state"] if name.startswith("layers.1.")]:
            del witness["state"][name]
        reseal(witness)
    elif case == "state_digest":
        witness["state_sha256"] = "f" * 64
    elif case == "body_record":
        witness["state"]["layers.1.phase"]["sha256"] = "f" * 64
        reseal(witness)
    else:
        witness["persistent_tensors"] = float(witness["persistent_tensors"])
    with pytest.raises(ValueError):
        merge(witnesses, expected)


@pytest.mark.parametrize("field", ["state_sha256", "persistent_tensors", "derived_buffers",
                                   "source_map_sha256", "num_layers", "status", "schema"])
def test_merge_requires_exact_validated_expected_census(field):
    expected, witnesses, _ = audit_fixture()
    if field in {"persistent_tensors", "derived_buffers", "num_layers"}:
        expected[field] += 1
    elif field in {"state_sha256", "source_map_sha256"}:
        expected[field] = "f" * 64
    else:
        expected[field] = "wrong"
    with pytest.raises(ValueError):
        merge(witnesses, expected)


def test_merge_has_no_unchecked_completion_path():
    from prismaquant.streaming_initialization import merge_streaming_selected_initialization_witnesses

    _, witnesses, _ = audit_fixture()
    with pytest.raises(TypeError):
        merge_streaming_selected_initialization_witnesses(witnesses)
    for expected in (None, [], {}, True):
        with pytest.raises(ValueError):
            merge(witnesses, expected)


# Moved from test_streaming_initialization (PQ #6031).
# CPU metadata contracts; no model forward or source-byte authentication.
def selected_fixture(*, derived=False):
    state = {
        "embed_tokens.weight": {"shape": [2, 2], "dtype": "torch.float32", "kind": "checkpoint"},
        "layers.0.weight": {"shape": [2, 2], "dtype": "torch.float32", "kind": "checkpoint"},
    }
    if derived:
        state["layers.0.weight"] = {"shape": [2], "dtype": "torch.float32",
                                    "kind": "derived_buffer", "sha256": "a" * 64}
    return {
        "schema": "prismaquant.streaming_selected_initialization.v1",
        "scope": "streamed_text_source_selected", "status": "completed",
        "transformers_version": "fixture", "model_class": "fixture.Model",
        "dtype": "torch.float32", "layers_prefix": "layers.", "total_model_layers": 2,
        "observed_layers": [0], "head_state_names": ["embed_tokens.weight"], "state": state,
        "persistent_tensors": 1 if derived else 2, "derived_buffers": 1 if derived else 0,
        "state_sha256": DIRECT_ASCII_STRICT.sha256(state), "source_map_sha256": "b" * 64,
    }


def _streaming_contracts(*, derived=False):
    selected = selected_fixture(derived=derived)
    prefix = {**selected, "schema": "prismaquant.streaming_prefix_initialization.v1",
              "scope": "streamed_text_source_prefix"}
    full = {key: selected[key] for key in (
        "status", "transformers_version", "model_class", "dtype", "layers_prefix",
        "persistent_tensors", "derived_buffers", "state_sha256", "source_map_sha256")}
    full.update(schema="prismaquant.streaming_initialization.v1",
                scope="streamed_text_source_forward", num_layers=2)
    return full, prefix, selected


@pytest.mark.parametrize("field,bad,derived", [
    ("persistent_tensors", True, True),
    ("persistent_tensors", 1.0, True),
    ("persistent_tensors", 2.0, False),
    ("derived_buffers", False, False),
    ("derived_buffers", 0.0, False),
    ("derived_buffers", True, True),
    ("derived_buffers", 1.0, True),
    ("persistent_tensors", "2", False),
    ("persistent_tensors", None, False),
    ("persistent_tensors", -1, False),
    ("derived_buffers", "0", False),
    ("derived_buffers", None, False),
    ("derived_buffers", -1, False),
])
def test_selected_counts_require_exact_integers(field, bad, derived):
    witness = selected_fixture(derived=derived)
    witness[field] = bad
    with pytest.raises(ValueError, match="digest/counts differ"):
        validate_streaming_selected_initialization_witness(witness)


@pytest.mark.parametrize("derived", [False, True])
def test_selected_integer_counts_preserve_existing_output(derived):
    witness = selected_fixture(derived=derived)
    before = copy.deepcopy(witness)
    assert validate_streaming_selected_initialization_witness(witness) == before
    assert witness == before


def test_selected_witness_refuses_body_tensor_as_head_coverage():
    witness = selected_fixture()
    del witness["state"]["embed_tokens.weight"]
    witness["head_state_names"] = ["layers.0.weight"]
    witness["persistent_tensors"] = 1
    witness["state_sha256"] = DIRECT_ASCII_STRICT.sha256(witness["state"])
    before = copy.deepcopy(witness)
    with pytest.raises(ValueError, match=r"^Body state cannot stand in for head coverage$"):
        validate_streaming_selected_initialization_witness(witness)
    assert witness == before


def test_existing_full_prefix_selected_imports_and_outputs():
    from prismaquant import streaming_initialization as policy
    from prismaquant import streaming_model as runtime

    assert runtime._initialization_digest is policy._initialization_digest
    assert runtime.DIRECT_ASCII_STRICT is DIRECT_ASCII_STRICT
    full, prefix, selected = _streaming_contracts()
    for name, fixture in (
        ("validate_streaming_initialization_contract", full),
        ("validate_streaming_prefix_initialization_contract", prefix),
        ("validate_streaming_selected_initialization_witness", selected),
    ):
        old_import, shared = getattr(runtime, name), getattr(policy, name)
        assert old_import is shared
        before = copy.deepcopy(fixture)
        assert shared(fixture) == before
        assert fixture == before
        pending = {**fixture, "status": "pending"}
        with pytest.raises(ValueError):
            shared(pending)
        with pytest.raises(ValueError):
            shared({**fixture, "extra": "not in the existing schema"})


def test_initialization_contracts_use_shared_sha256_grammar(monkeypatch):
    import json
    import sys

    policy = sys.modules["prismaquant.streaming_initialization"]
    owner = sys.modules["prismaquant.digests"]
    real = owner.is_sha256hex
    calls = []

    def record(value):
        calls.append(value)
        return real(value)

    monkeypatch.setattr(owner, "is_sha256hex", record, raising=False)
    monkeypatch.setattr(policy, "is_sha256hex", record, raising=False)

    class DigestText(str):
        pass

    full, prefix, selected = _streaming_contracts(derived=True)
    state = {"mtp.weight": {"shape": [1], "dtype": "torch.float32", "sha256": "a" * 64}}
    mtp = {
        "schema": "prismaquant.mtp_layer_initialization.v1",
        "scope": "mtp_layer_checkpoint_load", "status": "completed",
        "transformers_version": "fixture", "model_class": "fixture.Model",
        "dtype": "torch.float32", "layer_prefix": "mtp.", "experts_implementation": "fixture",
        "checkpoint_tensors": 1, "state": state,
        "state_sha256": DIRECT_ASCII_STRICT.sha256(state), "source_map_sha256": "b" * 64,
        "input": {"schema": "fixture", "path": "fixture.json", "sha256": "c" * 64},
    }
    incomplete = "Missing or incomplete streaming initialization contract"
    derived = "Invalid derived-buffer digest"
    cases = (
        (policy.validate_streaming_initialization_contract, full, (
            (("source_map_sha256",), incomplete, False),
            (("state_sha256",), incomplete, False))),
        (policy.validate_streaming_prefix_initialization_contract, prefix, (
            (("source_map_sha256",), "Streaming prefix state digest/counts differ", True),
            (("state", "layers.0.weight", "sha256"), derived, True),
            (("state_sha256",), "Streaming prefix state digest/counts differ", False))),
        (policy.validate_streaming_selected_initialization_witness, selected, (
            (("source_map_sha256",), "Streaming selected-layer state digest/counts differ", True),
            (("state", "layers.0.weight", "sha256"), derived, True),
            (("state_sha256",), "Streaming selected-layer state digest/counts differ", False))),
        (policy.validate_mtp_layer_initialization_contract, mtp, (
            (("source_map_sha256",), "Missing or incomplete MTP layer initialization contract", False),
            (("state", "mtp.weight", "sha256"), "Invalid MTP layer tensor witness", False),
            (("state_sha256",), "MTP layer state digest differs from its tensor witnesses", False),
            (("input", "sha256"), "MTP layer initialization contract has no hash-bound input", False))),
    )
    wide_int = int("1" * 64)
    values = (None, 17, 1.5, b"a" * 64, "a" * 63, "a" * 65,
              "A" * 64, "g" * 64, "a" * 64 + "\n", DigestText("a" * 64),
              wide_int, "a" * 64)
    routed = []
    for validate, fixture, sites in cases:
        start = len(calls)
        before = copy.deepcopy(fixture)
        result = validate(fixture)
        assert result == before
        assert result is not fixture
        assert fixture == before
        if validate is policy.validate_mtp_layer_initialization_contract:
            assert result["state"] is not fixture["state"]
        elif "state" in fixture:
            assert result["state"] is fixture["state"]
        pristine = json.dumps(fixture)
        for path, message, coerces in sites:
            for value in values:
                candidate = json.loads(pristine)
                target = candidate
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                accepts = isinstance(value, str) and value == "a" * 64
                accepts |= coerces and type(value) is int and value == wide_int
                if path[0] == "state" and accepts:
                    candidate["state_sha256"] = DIRECT_ASCII_STRICT.sha256(candidate["state"])
                if path == ("state_sha256",) and validate is not policy.validate_streaming_initialization_contract:
                    accepts = False
                before = copy.deepcopy(candidate)
                if accepts:
                    expected = json.loads(json.dumps(before)) if fixture is mtp else before
                    assert validate(candidate) == expected
                else:
                    with pytest.raises(ValueError) as caught:
                        validate(candidate)
                    assert type(caught.value) is ValueError
                    assert str(caught.value) == message
                assert candidate == before
        routed.append((validate.__name__, len(calls) - start))
    for name, count in routed:
        assert count > 0, f"The shared SHA-256 predicate received no calls from {name}."
