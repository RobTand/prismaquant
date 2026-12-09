"""PQ #1301: every digest site moved onto ``prismaquant.digests`` keeps its bytes.

A digest in this tree is an identity: another run, host or tool must reproduce
it byte for byte. The migrating PR ran each replaced function's pre-move code
(``git show c89726e4834:<file>``) next to the migrated site on the inputs below
and required the same outcome: the same return value, or the same exception
type, ``str()`` and chained cause. Those outcomes are frozen in
``fixtures/digest_profiles_1301.json`` (PQ #1330), and each site is checked
against them.
"""
from __future__ import annotations
import ast
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prismaquant import joint_aura_rows
from prismaquant import aura_checkpoint_journal
from prismaquant import cost_stage_checkpoint, digests
from prismaquant import cost_stage_checkpoint as journal
from prismaquant.digests import (
    DIRECT_ASCII_LAX,
    DIRECT_ASCII_LAX_DEFAULT_STR,
    DIRECT_ASCII_SPACED_STRICT,
    DIRECT_ASCII_STRICT,
    DIRECT_UTF8_STRICT,
    JsonProfile,
)
from tests.golden_table import GoldenTable, outcome


GOLDEN = GoldenTable("digest_profiles_1301", every_row_used=True)


_CYCLE_LIST: list = []
_CYCLE_LIST.append(_CYCLE_LIST)
_CYCLE_DICT: dict = {}
_CYCLE_DICT["self"] = _CYCLE_DICT

#: Inputs that separate the encodings: integer and mixed keys, non-ASCII and
#: a lone surrogate, the non-finite floats, float spelling, big integers,
#: tuples, objects JSON cannot encode, and cycles.
GENERIC_INPUTS = (
    {"b": 1, "a": [1, 2.5, None, True, False]},
    {10: "x", 9: "y"},
    {True: 1, 2: "b"},
    {1.5: "f", "z": 0},
    {"a": 1, True: 2},
    {None: 1},
    {"é": 1, " ": 2, "emoji": "\U0001f600"},
    {"k": "café"},
    "\ud800",
    {"k": "\ud800"},
    float("nan"),
    {"x": float("inf")},
    {"x": float("-inf")},
    {"x": -0.0, "y": 1e-7, "z": 1.0, "w": 2 ** 70},
    -0.0,
    2 ** 70,
    (1, 2),
    {"t": (1, "a")},
    {(1, 2): 3},
    {"p": PurePosixPath("/x")},
    {"b": b"raw"},
    {"s": {1, 2}},
    _CYCLE_LIST,
    _CYCLE_DICT,
    {"nested": {"z": {"y": [1, {"x": 2, "a": [None]}]}}},
    [],
    {},
    "",
    None,
)

_ROUTE = {"symbol": "torch._scaled_mm", "activation": "FP8", "operands": ["a", "b"]}

#: Inputs shaped like each site's real argument, added to the generic ones.
SITE_INPUTS = {
    ("prismaquant.native_operator_panel", "operator_route_identity"): (
        _ROUTE,
        {**_ROUTE, "note": "café"},
        {**_ROUTE, "scale": float("nan")},
        {"symbol": "   "},
        {"symbol": 3},
        {"activation": "FP8"},
    ),
    ("prismaquant.tessera_sampled_stack_proposal", "selected_assignment_sha256"): (
        {"model.layers.0.self_attn.q_proj": "NVFP4", "model.layers.0.mlp.up_proj": "FP8"},
        {"café": "NVFP4"},
        {"q": 1},
        {1: "NVFP4"},
    ),
    ("prismaquant.production_recache", "assignment_digest"): (
        {"b": "NVFP4", "a": "FP8_DYNAMIC"},
        {2: 1, 10: 3},
        {1: "a", "b": "c"},
        {"café": "ü"},
    ),
    ("prismaquant.runtime_provenance", "_source_tree_identity"): (
        {"src/a.py": b"x", "pyproject.toml": b"", "src/café.py": b"\xff"},
        {"a": "text"},
    ),
    ("prismaquant.tessera_footprint", "_recipe_identity"): (
        {"a": 1, "pre_render_recipe_identity_sha256": "x", "p": PurePosixPath("/x")},
        {"n": float("nan"), "s": {3}},
    ),

    ("prismaquant.artifact_registry", "canonical_layer_config_json"): (
        {"model.layers.0.self_attn.q_proj": {"format": "NVFP4"}},
    ),
    ("prismaquant.artifact_registry", "layer_config_sha256"): (
        {"model.layers.0.self_attn.q_proj": {"format": "NVFP4"}},
    ),
    ("prismaquant.model_walk", "_canonical"): (
        {"path": PurePosixPath("/models/x"), "n": float("nan")},
    ),
}

_WHERE = {"where": "digest fixture"}

#: Every replaced function: (module, name, keyword arguments).
SITES = (
    ("prismaquant.aura_checkpoint_journal", "_canonical_json", _WHERE),
    ("prismaquant.aura_checkpoint_journal", "_checkpoint_json_sha256", _WHERE),
    ("prismaquant.artifact_collection", "_canonical_bytes", _WHERE),
    ("prismaquant.glm_capture_compatibility", "_digest", {}),
    ("prismaquant.boundary_control", "digest", {}),

    ("prismaquant.joint_aura_rows", "joint_identity_sha256", {}),
    ("prismaquant.measured_runtime_prices", "identity_sha256", {}),
    ("prismaquant.glm_mtp_capture", "_json_sha256", {}),
    ("prismaquant.streaming_model", "_initialization_digest", {}),
    ("prismaquant.tessera_allocator", "_canonical_sha256", {}),
    ("prismaquant.perturbed_x_cache", "_exact_activation_json", {}),
    ("prismaquant.native_operator_panel", "operator_route_identity", {}),
    ("prismaquant.artifact_registry", "canonical_layer_config_json", {}),
    ("prismaquant.artifact_registry", "layer_config_sha256", {}),
    ('prismaquant.streamed_model_identity', "canonical_fingerprint_key", {}),
    ("prismaquant.production_recache", "assignment_digest", {}),
    ("prismaquant.tessera_sampled_stack_proposal", "selected_assignment_sha256", {}),
    ("prismaquant.runtime_provenance", "_source_tree_identity", {}),
    ("prismaquant.tessera_footprint", "_recipe_identity", {}),
    ("prismaquant.model_walk", "_canonical", {}),
)


def _inputs(module_name: str, name: str) -> tuple:
    return GENERIC_INPUTS + SITE_INPUTS.get((module_name, name), ())


ROUND_TRIP_NAMES = (
    "canonical_json",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "canonical_json_sha256_normalized",
)


def _check_inputs(function, inputs, kwargs) -> set:
    """Check each input's outcome against its frozen row; return the kinds seen."""
    return {next(iter(GOLDEN.call(lambda value=value: function(value, **kwargs))))
            for value in inputs}


@pytest.mark.parametrize(("module_name", "name", "kwargs"), SITES,
                         # Oracle keys retain the pre-migration measured site names.
                         ids=[f"{module.replace('aura_checkpoint_journal', 'aura_cost').replace('joint_aura_rows', 'joint_aura')}.{name.replace('_checkpoint_json_sha256', '_canonical_json_sha256').replace('joint_identity_sha256', 'identity_sha256')}"
                              for module, name, _ in SITES])
def test_site_keeps_its_bytes_and_refusals(module_name, name, kwargs):
    new = getattr(importlib.import_module(module_name), name)
    kinds = _check_inputs(new, _inputs(module_name, name), kwargs)
    # The inputs must reach both outcomes, or the comparison proves little.
    assert kinds == {"returned", "raised"}


def test_joint_aura_keeps_the_validated_identity_short_circuit():
    identity = object.__new__(joint_aura_rows._ValidatedProbeIdentity)
    object.__setattr__(identity, "_fields", ())
    object.__setattr__(identity, "_sha256", "f" * 64)
    assert joint_aura_rows.joint_identity_sha256(identity) == "f" * 64


@pytest.mark.parametrize("name", ROUND_TRIP_NAMES)
def test_round_trip_keeps_its_bytes(name):
    """The byte owner keeps its actual value and malformed-input behavior.

    ``cost_stage_checkpoint`` still re-exports these names for its many import
    sites; that path must hand out the owner's function, not a second copy.
    """
    assert getattr(cost_stage_checkpoint, name) is getattr(digests, name)
    inputs = GENERIC_INPUTS + ({"k": "v", "n": [1, 2.5, None]},)
    _check_inputs(getattr(digests, name), inputs, _WHERE)


#: Sites that became a binding to a profile method: (module, name, profile, method).
PROFILE_BINDINGS = (
    ("prismaquant.glm_capture_compatibility", "_digest", DIRECT_UTF8_STRICT, "sha256"),
    ("prismaquant.boundary_control", "digest", DIRECT_UTF8_STRICT, "sha256"),
    ("prismaquant.measured_runtime_prices", "identity_sha256", DIRECT_ASCII_STRICT, "sha256"),
    ("prismaquant.glm_mtp_capture", "_json_sha256", DIRECT_ASCII_STRICT, "sha256"),
    ("prismaquant.streaming_model", "_initialization_digest", DIRECT_ASCII_STRICT, "sha256"),
    ("prismaquant.tessera_allocator", "_canonical_sha256", DIRECT_ASCII_STRICT, "sha256"),
    ("prismaquant.perturbed_x_cache", "_exact_activation_json", DIRECT_ASCII_STRICT, "text"),
    ("prismaquant.artifact_registry", "canonical_layer_config_json", DIRECT_ASCII_LAX, "text"),
    ("prismaquant.artifact_registry", "layer_config_sha256", DIRECT_ASCII_LAX, "sha256"),
    ('prismaquant.streamed_model_identity', "canonical_fingerprint_key", DIRECT_ASCII_LAX, "text"),
    ("prismaquant.model_walk", "_canonical", DIRECT_ASCII_LAX_DEFAULT_STR, "text"),
)


@pytest.mark.parametrize(("module_name", "name", "profile", "method"), PROFILE_BINDINGS,
                         ids=[f"{module}.{name}" for module, name, _, _ in PROFILE_BINDINGS])
def test_binding_is_the_profile_method(module_name, name, profile, method):
    bound = getattr(importlib.import_module(module_name), name)
    assert bound.__self__ is profile
    assert bound.__func__ is getattr(JsonProfile, method)


def test_aura_round_trip_binding_is_the_owner():
    assert aura_checkpoint_journal._canonical_json is digests.canonical_json


# ---------------------------------------------------------------------------
# The profiles themselves.
# ---------------------------------------------------------------------------

_SAMPLE = {"b": [1.0, -0.0, 1e-07, 2 ** 70, True, None], "a": "é "}
_SAMPLE_ASCII = '{"a":"\\u00e9\\u2028","b":[1.0,-0.0,1e-07,1180591620717411303424,true,null]}'
_SAMPLE_UTF8 = '{"a":"é ","b":[1.0,-0.0,1e-07,1180591620717411303424,true,null]}'


@pytest.mark.parametrize(("profile", "text", "sha256"), (
    (DIRECT_UTF8_STRICT, _SAMPLE_UTF8,
     "8dbe545b94a2a86b8de7bfb0dfa7bfbe26a293a727598447a4b290b3dec925a5"),
    (DIRECT_ASCII_STRICT, _SAMPLE_ASCII,
     "5926fa56b9a582b1d82bb5ba2ea1ad0aa7c90adb031623a7402e8144a44e5d8a"),
    (DIRECT_ASCII_LAX, _SAMPLE_ASCII,
     "5926fa56b9a582b1d82bb5ba2ea1ad0aa7c90adb031623a7402e8144a44e5d8a"),
    (DIRECT_ASCII_LAX_DEFAULT_STR, _SAMPLE_ASCII,
     "5926fa56b9a582b1d82bb5ba2ea1ad0aa7c90adb031623a7402e8144a44e5d8a"),
), ids=lambda item: item.name if isinstance(item, JsonProfile) else None)
def test_profile_bytes_are_pinned(profile, text, sha256):
    assert profile.text(_SAMPLE) == text
    assert profile.encoded(_SAMPLE) == text.encode("utf-8")
    assert profile.sha256(_SAMPLE) == sha256
    assert digests.canonical_json_sha256(_SAMPLE, where="sample") == (
        "8dbe545b94a2a86b8de7bfb0dfa7bfbe26a293a727598447a4b290b3dec925a5")


@pytest.mark.parametrize("value", GENERIC_INPUTS)
def test_original_spaced_strict_profile_keeps_direct_bytes_and_errors(value):
    """Original snapshots/writers keep ASCII spaces, not canonical normalization."""
    previous = lambda: json.dumps(value, sort_keys=True, allow_nan=False)
    assert outcome(lambda: DIRECT_ASCII_SPACED_STRICT.text(value)) == outcome(previous)
    assert outcome(lambda: DIRECT_ASCII_SPACED_STRICT.encoded(value)) == outcome(
        lambda: previous().encode("utf-8"))
    assert outcome(lambda: DIRECT_ASCII_SPACED_STRICT.sha256(value)) == outcome(
        lambda: hashlib.sha256(previous().encode("utf-8")).hexdigest())
    assert outcome(lambda: json.loads(DIRECT_ASCII_SPACED_STRICT.text(value))) == outcome(
        lambda: json.loads(previous()))


def test_original_spaced_strict_profile_pins_unicode_and_surrogate_bytes():
    value = {"z": "\ud800", "a": ["café", -0.0, 1.0, None, True]}
    expected = b'{"a": ["caf\\u00e9", -0.0, 1.0, null, true], "z": "\\ud800"}'
    assert DIRECT_ASCII_SPACED_STRICT.encoded(value) == expected


#: One input per pair of neighbouring profiles on which their bytes differ, so
#: no two profiles can be merged without changing a stored digest.
@pytest.mark.parametrize(("left", "right", "value"), (
    (lambda value: digests.canonical_json_bytes(value, where="w"),
     DIRECT_UTF8_STRICT.encoded, {10: "x", 9: "y"}),
    (DIRECT_UTF8_STRICT.encoded, DIRECT_ASCII_STRICT.encoded, {"é": 1}),
    (DIRECT_ASCII_STRICT.encoded, DIRECT_ASCII_LAX.encoded, {"x": float("nan")}),
    (DIRECT_ASCII_LAX.encoded, DIRECT_ASCII_LAX_DEFAULT_STR.encoded,
     {"p": PurePosixPath("/x")}),
    (DIRECT_ASCII_SPACED_STRICT.encoded, DIRECT_ASCII_STRICT.encoded, {"k": 1}),
    (DIRECT_ASCII_SPACED_STRICT.encoded, digests.DIRECT_ASCII_SPACED_LAX.encoded,
     {"x": float("nan")}),
), ids=("round-trip-vs-direct", "utf8-vs-ascii", "strict-vs-lax", "lax-vs-default-str",
        "spaced-vs-compact", "spaced-strict-vs-lax"))
def test_profiles_are_not_interchangeable(left, right, value):
    assert outcome(lambda: left(value)) != outcome(lambda: right(value))


def test_round_trip_and_direct_order_integer_keys_differently():
    value = {10: "x", 9: "y"}
    assert digests.canonical_json_bytes(value, where="w") == b'{"10":"x","9":"y"}'
    assert DIRECT_UTF8_STRICT.encoded(value) == b'{"9":"y","10":"x"}'


def test_profile_names_are_unique():
    profiles = [value for value in vars(digests).values() if isinstance(value, JsonProfile)]
    # A digest profile is a byte identity: adding one updates this count.
    assert len(profiles) == 23
    assert len({profile.name for profile in profiles}) == len(profiles)


def test_digests_imports_only_the_standard_library(monkeypatch):
    """A light tool can import ``digests`` without the package or torch."""
    path = Path(digests.__file__)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "digests must not import from the package"
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.partition(".")[0]
            assert top == "__future__" or top in sys.stdlib_module_names, name
    spec = importlib.util.spec_from_file_location("_digests_standalone", path)
    standalone = importlib.util.module_from_spec(spec)
    # ``dataclass`` resolves string annotations through ``sys.modules``.
    monkeypatch.setitem(sys.modules, "_digests_standalone", standalone)
    spec.loader.exec_module(standalone)
    assert standalone.DIRECT_ASCII_STRICT.sha256(_SAMPLE) == DIRECT_ASCII_STRICT.sha256(_SAMPLE)
    assert standalone.canonical_json_sha256(_SAMPLE, where="w") == (
        digests.canonical_json_sha256(_SAMPLE, where="w"))


# PQ #1403: the pickle profile. A pickle writes a shared object once and refers
# back to it, so plain ``pickle.dumps`` bytes depend on which equal objects the
# builder happened to share; a resumed campaign row is exactly such an equal
# but distinct object.

def _distinct(text):
    """An equal ``str`` that is not the same object."""
    copy = "".join([text[:1], text[1:]])
    assert copy == text and copy is not text
    return copy


def test_canonical_pickle_bytes_do_not_depend_on_string_sharing():
    import pickle
    shared = "fp8_e4m3"
    one, two = {"x": shared, "y": shared}, {"x": shared, "y": _distinct(shared)}
    assert pickle.dumps(one) != pickle.dumps(two)
    assert digests.canonical_pickle_bytes(one) == digests.canonical_pickle_bytes(two)


def test_canonical_pickle_bytes_do_not_depend_on_container_sharing():
    import pickle
    inner = [1, ("x", 2.5)]
    one, two = {"a": inner, "b": inner}, {"a": [1, ("x", 2.5)], "b": [1, ("x", 2.5)]}
    assert pickle.dumps(one) != pickle.dumps(two)
    assert digests.canonical_pickle_bytes(one) == digests.canonical_pickle_bytes(two)


def test_canonical_pickle_bytes_keep_the_value_order_and_types():
    import pickle
    value = {"b": [1, (2, "z")], "a": {"k": b"\x00"}}
    assert pickle.loads(digests.canonical_pickle_bytes(value)) == value
    loaded = pickle.loads(digests.canonical_pickle_bytes(value))
    assert list(loaded) == ["b", "a"] and type(loaded["b"][1]) is tuple
    assert digests.canonical_pickle_bytes(value) != digests.canonical_pickle_bytes(
        {"a": value["a"], "b": value["b"]})


def test_canonical_pickle_bytes_are_pinned():
    value = {"units": {"a": ["fp8_e4m3", ("x", 1.5)], "b": ["fp8_e4m3", ("x", 1.5)]},
             "blob": b"\x00\x01"}
    assert hashlib.sha256(digests.canonical_pickle_bytes(value)).hexdigest() == (
        "9a756781f28fff2028046167fcd6fb9ded1068c0323b996903ff192abeb2dbe7")


def test_canonical_pickle_bytes_pass_protocol_four_explicitly(monkeypatch):
    import pickle
    original = pickle.dumps
    calls = []

    def record(value, *args, **kwargs):
        calls.append((args, kwargs))
        return original(value, *args, **kwargs)

    monkeypatch.setattr(pickle, "dumps", record)
    value = {"é": [1.5, ("x", b"\x00")]}
    encoded = digests.canonical_pickle_bytes(value)
    # Checking only the wire prefix would miss an omitted protocol on Python
    # 3.12, whose default is already 4. Pin the call and the wire independently.
    assert calls == [((), {"protocol": 4})]
    assert encoded[:2] == b"\x80\x04"
    assert pickle.loads(encoded) == value


def test_canonical_pickle_bytes_refuse_a_container_that_contains_itself():
    loop = []
    loop.append(loop)
    with pytest.raises(ValueError, match="contains itself"):
        digests.canonical_pickle_bytes({"loop": loop})


@pytest.mark.parametrize("raw, expected", [
    (b"", "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"),
    (b"hello\n", "ce013625030ba8dba906f756967f9e9ca394464a"),
])
def test_native_git_blob_profile_uses_git_type_length_and_payload(raw, expected):
    from prismaquant.digests import git_blob_sha1hex

    assert git_blob_sha1hex(raw) == expected
    assert git_blob_sha1hex(bytearray(raw)) == expected
    assert git_blob_sha1hex(memoryview(raw)) == expected


# --- moved from test_digest_profiles_1301_files.py ------------------------------------
# PQ #1361 (#1301 part 2): file, bytes and text digest sites keep their bytes.
#
# Each site below hashed a file, a byte string or a text with its own copy of
# one recipe. Each now binds or calls its owner in ``prismaquant.digests``. The
# outcomes of the pre-move code on every input here (the returned digest, or the
# exception type, ``str()`` and chained cause) are frozen in
# ``fixtures/digest_profiles_1301_files.json`` (``tests/golden_table.py``). Each
# call goes through the site's live name: ``streamed_model_identity._file_sha256``
# is ``cost_streaming._file_sha256`` after its move, and two retired aliases of
# the owner are called as ``digests.file_sha256hex`` with the arguments each one
# bound: ``lane_eligibility._sha256`` with the default block size, and
# ``sample_parallel_probe._sha256_file`` with 1 MiB.
#
# File inputs straddle each block size a site reads with (1, 4, 8 and 16 MiB,
# and ``hashlib.file_digest``'s 256 KiB buffer). ``str`` paths are checked only
# for sites whose old signature took them.
#
# The pytest dispatch surface is grouped per input (PQ #2349): one node per
# input iterates the original ordered site lists and makes every original call
# -- same Path or ``str`` argument, same extra keywords, same call order -- so
# each frozen outcome keeps its own fixture row under the node's own call
# ordinal. Fewer dispatch nodes, not fewer asserted outcomes.

GOLDEN_FILES = GoldenTable("digest_profiles_1301_files")

_KIB = 1024
_MIB = 1024 * 1024
_SIZES = sorted({0, 1, *(edge + delta for edge in (256 * _KIB, _MIB, 4 * _MIB, 8 * _MIB, 16 * _MIB)
                          for delta in (-1, 0, 1))})


def _site(ref):
    module, _, name = ref.rpartition(".")
    return getattr(importlib.import_module(module), name)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("digest_files")
    pattern = bytes(range(256))
    for size in _SIZES:
        (root / f"b{size}").write_bytes((pattern * (size // 256 + 1))[:size])
    (root / "directory").mkdir()
    os.symlink(root / f"b{_MIB}", root / "link")
    return root


#: ``(site, takes_str, extra keyword arguments)``.
FILE_SITES = [
    ("prismaquant.anchored_cost._sha256_file", False, {}),
    ('prismaquant.streamed_model_identity._file_sha256', False, {}),
    ("prismaquant.joint_adjoint_band._sha256_file", True, {}),
    ("prismaquant.joint_projection_backend._sha", True, {}),
    ("prismaquant.joint_quanta_join._sha_file", False, {"where": "w"}),
    ("prismaquant.digests.file_sha256hex", False, {}),
    ("prismaquant.native_receipt_table.file_sha256", True, {}),
    ("prismaquant.production_cache_stripes._sha256", False, {}),
    ("prismaquant.digests.file_sha256hex", True, {"block_size": 1024 * 1024}),
    ("prismaquant.stage_a_chain_split._file_sha256", True, {}),
    ("prismaquant.tessera_joint_aura._sha", True, {}),
    ("prismaquant.tessera_legal_domain._file_digest", True, {}),
    ("prismaquant.tessera_materialization._sha", True, {}),
    ("prismaquant.union_production_cache._file_sha256", False, {}),
    ("tools.measure_vllm_full_kl._file_sha256", True, {}),
    # #2635's private helper was removed by 60060a69c0; its callers use this binding.
    ("prismaquant.shipcard.file_sha256hex", True, {}),
]
_FILE_INPUTS = [f"b{size}" for size in _SIZES] + ["missing", "directory", "link"]


@pytest.mark.parametrize("name", _FILE_INPUTS)
def test_file_digest_site(files, name):
    path = files / name
    for ref, takes_str, kwargs in FILE_SITES:  # original site order
        site = _site(ref)
        GOLDEN_FILES.call(lambda: site(path, **kwargs), tmp=files)
        if takes_str:
            GOLDEN_FILES.call(lambda: site(str(path), **kwargs), tmp=files)


def _original_shipcard_file_sha256(path):
    # refresh_2540 shipcard blob acf1b46ab0802eada0512a22b78828bd9420bd8a.
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.mark.parametrize("name", _FILE_INPUTS)
def test_shipcard_successors_match_the_original_file_recipe(files, name):
    from prismaquant import shipcard

    file_path = files / name
    original = outcome(lambda: _original_shipcard_file_sha256(file_path), tmp=files)
    wrapped = original if "returned" in original else {"returned": "None"}
    for path in (file_path, str(file_path)):
        assert outcome(lambda: shipcard.file_sha256hex(path), tmp=files) == original
        assert outcome(lambda: shipcard.file_sha256(path), tmp=files) == wrapped


BYTES_SITES = [
    "prismaquant.emu_forward_kl._sha256",
    "tools.assemble_t4_overlay.sha",
    "tools.build_t4_overlay_catalog.sha",
    "tools.extract_layer8_native_metadata.sha",
]
_BYTES_INPUTS = {
    "empty": b"",
    "ascii": b"abc",
    "high": bytes(range(256)),
    "bytearray": bytearray(b"\x00\xff"),
    "memoryview": memoryview(b"view"),
    "text": "not bytes",
    "none": None,
}


@pytest.mark.parametrize("name", list(_BYTES_INPUTS))
def test_bytes_digest_site(name):
    for ref in BYTES_SITES:  # original site order
        site = _site(ref)
        GOLDEN_FILES.call(lambda: site(_BYTES_INPUTS[name]))


_TEXT_INPUTS = {
    "empty": "",
    "ascii": "abc",
    "non_ascii": "café \U0001f600",
    "surrogate": "a\ud800",
    "number": 12,
    "none": None,
}


@pytest.mark.parametrize("name", list(_TEXT_INPUTS))
def test_text_digest_site(name):
    site = _site("prismaquant.tessera_hessian.text_sha256")
    GOLDEN_FILES.call(lambda: site(_TEXT_INPUTS[name]))


@pytest.mark.parametrize("name", list(_TEXT_INPUTS))
def test_unit_path_site(name):
    site = _site("prismaquant.cost_stage_checkpoint.unit_path")
    GOLDEN_FILES.call(lambda: site(Path("/root"), _TEXT_INPUTS[name]))


# --- the owners ---------------------------------------------------------------

_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_each_profile_pins_its_digest(tmp_path):
    assert digests.bytes_sha256hex(b"") == _EMPTY
    assert digests.bytes_sha256hex(memoryview(b"abc")) == _ABC
    assert digests.text_sha256hex("abc") == _ABC
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    for block_size in (1, 2, 3, digests.FILE_BLOCK_BYTES):
        assert digests.file_sha256hex(path, block_size=block_size) == _ABC
        assert digests.file_sha256hex(str(path), block_size=block_size) == _ABC


def test_transition_package_rows_match_the_shared_owner(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/digest_profiles_1301_files.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    packages = [cases for site, cases in rows.items() if site.endswith("::_package_digest@40:13")]
    assert len(packages) == 1 and packages[0], "The table must have one set of package digest rows."

    def digest(entries):
        profile = digests.LengthFramedSourceSha256()
        for name, payload in sorted(entries, key=lambda entry: Path(entry[0])):
            profile.update(name, bytes(payload) if isinstance(payload, list) else payload)
        return profile.hexdigest()

    for case, row in packages[0].items():
        recording = Mock(wraps=hashlib.sha256())
        with monkeypatch.context() as patch:
            patch.setattr(hashlib, "sha256", lambda: recording)
            actual = outcome(lambda: digest(row["entries"]))
        assert actual == row["outcome"], case
        if "frame_hex" in row:
            frame = b"".join(call.args[0] for call in recording.update.call_args_list)
            assert frame.hex() == row["frame_hex"], case


class _IndexZero:
    """An integer-index-like zero, the spelling ``read`` itself coerces."""

    def __index__(self) -> int:
        return 0


def test_file_sha256hex_refuses_zero_read_count(tmp_path):
    # A zero read count never advances, so the unguarded owner returned the
    # empty-input digest for any file (PQ #2344). The refusal is
    # content-independent -- an empty file must refuse too, not pass by
    # coincidence -- and covers every zero spelling ``read`` coerces.
    for name, payload in (("empty", b""), ("abc", b"abc")):
        path = tmp_path / name
        path.write_bytes(payload)
        for size in (0, False, _IndexZero()):
            with pytest.raises(ValueError, match="block_size"):
                digests.file_sha256hex(path, block_size=size)
            with pytest.raises(ValueError, match="block_size"):
                digests.file_sha256hex(str(path), block_size=size)


def test_file_sha256hex_keeps_read_all_and_type_refusals(tmp_path):
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    assert digests.file_sha256hex(path, block_size=-1) == _ABC
    assert digests.file_sha256hex(path, block_size=None) == _ABC
    with pytest.raises(TypeError):
        digests.file_sha256hex(path, block_size=0.0)


# --- moved from test_digest_prepare_io_1301.py ----------------------------------------
# Exact old outcomes and owner routing for preparation JSON/SHA sites.

@pytest.fixture(scope="module")
def golden():
    return GoldenTable("digest_prepare_io_1301")


@pytest.mark.parametrize("pins", [
    {"é": [1, -0.0, True, None]}, {10: "ten", 9: "nine"},
    {"value": float("nan")}, {"value": "\ud800"},
    {1: "int", "1": "str"}, {"bad": {1, 2}},
])
def test_migration_pin_dedup_old_outcomes(pins, golden):
    first = {"proof_bundle_sha256": "a" * 64, "old_pins": pins,
             "new_pins": {"z": 1, "a": 2}, "run_id": "a", "keep": "first"}
    second = dict(first, run_id="b", keep="second")
    golden.call(lambda: journal.merge_identity_migrations({"b": [second], "a": [first]}))


@pytest.mark.parametrize("identity", [
    {"é": [1, -0.0, True, None], "emoji": "😀"},
    {10: "ten", 9: "nine"}, {"nonfinite": float("nan")},
    {"surrogate": "\ud800"},
])
def test_journal_manifest_old_bytes_and_refusals(tmp_path, identity, golden):
    def write():
        root, seal, states = journal.prepare_journal(tmp_path / "journal",
            stage="prépare", resume=False, identity=identity, qnames=["unit-é", "unit.z"])
        return seal, (root / "manifest.json").read_bytes(), states
    golden.call(write, tmp=tmp_path)


def test_journal_manifest_routes_utf8_without_trailing_lf(tmp_path, monkeypatch):
    profile = digests.DIRECT_UTF8_INDENT2_STRICT
    calls = []
    monkeypatch.setattr(journal, "DIRECT_UTF8_INDENT2_STRICT", SimpleNamespace(encoded=
        lambda value: calls.append(value) or profile.encoded(value)))
    root, _, _ = journal.prepare_journal(tmp_path / "journal", stage="é", resume=False,
                                        identity={"label": "é"}, qnames=["unit-é"])
    assert len(calls) == 1
    raw = (root / "manifest.json").read_bytes()
    assert "é".encode() in raw and not raw.endswith(b"\n")


def test_migration_pin_keys_route_spaced_lax_profile(monkeypatch):
    calls = []
    monkeypatch.setattr(journal, "DIRECT_ASCII_SPACED_LAX", SimpleNamespace(text=
        lambda value: calls.append(value) or digests.DIRECT_ASCII_SPACED_LAX.text(value)))
    row = {"proof_bundle_sha256": "a" * 64, "old_pins": {"é": 1}, "new_pins": None}
    assert journal.merge_identity_migrations({"row": [row]}) == [row]
    assert calls == [row["old_pins"], None]


def test_prepare_journal_refuses_a_boolean_worker_count(tmp_path):
    root = tmp_path / "journal"
    with pytest.raises(ValueError) as exc:
        journal.prepare_journal(
            root, stage="fixture", resume=False, identity={"source": "fixture"},
            qnames=["unit"], unit_workers=True,
        )
    assert str(exc.value) == "journal unit_workers must be a positive integer"
    assert not root.exists()
