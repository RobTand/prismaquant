"""§7.4: a Tessera serve must not fingerprint as "no lane extension resident".

KL is bit-identical *within* one docker session and drifts 4-8x *across* them,
keyed purely on whether a lane's CUDA `.so` was loaded into the serving process
(loading a CUDA extension shifts allocator addresses, activations get different
pointer alignments, and alignment-sensitive heuristics pick different kernels).
``tools/serve_fingerprint.py`` makes that stack an object so an A/B can be
refused when its arms differ.

Until 2026-09-02 the alternation named Gridbook's `.so` and, after the
Gridbook lane retired, named no Tessera one at all -- so a serve running
Tessera's OWN native span-2 decode produced the same fingerprint as a stock
serve, and the one lane whose entire point is a custom decoder was the one
lane §7.4 could not see.

**Three links, and this file refuses all three.**  What the fingerprint has to
know -- which library, under which filename pattern, matched by which rule --
is a claim about the TESSERA runtime, so principle 14 says it is read from
that runtime's own table or refused.  Since Tessera contract v7 the table
exists (``native_extensions``), and the chain is:

1. contract -> pin: ``tessera_runtime_contract`` refuses a serving pin whose
   ``serving_native_extensions`` is not the pinned contract's table.  Until
   this file's 2026-09-03 revision the pin was a HAND-WRITTEN claim about
   another runtime with nothing here to refuse it -- and it was already wrong
   by one character (``"tessera_nvfp4"`` where the load path's constant is
   ``"tessera_nvfp4_"``).
2. pin -> tool: the stdlib-only tool reads the pin JSON transported beside
   its source in the serving container. These tests compare those rows.
3. the tool's PREDICATE -> the contract's ``match`` rule: the old pattern was
   a bare substring search over the whole mapped path, and the contract says
   the runtime is matched by ``basename_fnmatch`` against
   ``tessera_nvfp4_*.so``.  Those are different predicates and only one of
   them is the runtime's.

The contract is read by ``json`` through ``tessera_runtime_contract`` -- located
through ``importlib.resources.files("tessera").joinpath("serving")``. That lookup
imports only the Tessera package root, and never imports
``tessera.serving.contract``, whose validator imports the plugin's dispatch
tables -- and never by vendoring a copy.
"""
from __future__ import annotations

import base64
import copy
import dataclasses
import fnmatch
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from prismaquant import tessera_runtime_contract as trc
from prismaquant.tessera_serving_runtime_pin import (
    MATCH_BASENAME_FNMATCH,
    TesseraServingRuntimePinError,
    load_tessera_serving_runtime_pin,
    parse_tessera_serving_runtime_pin,
    tessera_serving_runtime_pin_path,
)

#: Tessera 8c6fa26c (contract v88) ``native_libraries[tessera-wire-rs.so].sha256``, typed here from the contract.
WIRE_RS_SHA256 = {"aarch64": "03aa49847d8a7eec56695204d9516e6ef5c8a2792698ee4c0e30396fae8eb870",
                  "x86_64": "02d61b7a2d4083b98b0ca71bf293ecb516f13735ffda3e869c94b473781d2325"}


def _serve_fingerprint():
    """Load the stdlib-only tool by path, as the container bootstrap does."""
    path = (Path(__file__).resolve().parents[1]
            / "tools" / "serve_fingerprint.py")
    spec = importlib.util.spec_from_file_location("serve_fingerprint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_five_fingerprint_sites_use_the_public_digest_owner(tmp_path, monkeypatch):
    tool = _serve_fingerprint()
    owner_loader = getattr(tool, "_digest_owner", None)
    assert callable(owner_loader)
    owner = owner_loader()
    real = owner["bytes_sha256hex"]
    seen = []

    def record(raw):
        seen.append(raw)
        return real(raw)

    monkeypatch.setitem(owner, "bytes_sha256hex", record)

    def original(value, **options):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), **options).encode("utf-8")

    payload = {"z": "café\0雪", "a": 3}
    canonical = original(payload, allow_nan=False)
    assert tool._canonical_sha256(payload) == hashlib.sha256(canonical).hexdigest()
    with pytest.raises(ValueError, match="Out of range float values"):
        tool._canonical_sha256({"bad": float("nan")})
    assert tool.fingerprint(payload) == hashlib.sha256(original(payload)).hexdigest()

    with monkeypatch.context() as host:
        host.setattr(Path, "read_text", lambda *_: " AABB\n")
        host.setattr(tool, "_readlink", lambda _: "pid:[42]")
        assert tool.host_identity()["machine_id_sha256"] == hashlib.sha256(b"aabb").hexdigest()

    inventory = {
        "schema": "prismaquant.cb_export_artifact_inventory.v1",
        "scope": "all_regular_files_recursive",
        "file_bytes": {"quant_config.json": 512},
        "export_directory_bytes": 512,
    }
    quant = json.dumps({"provenance": {"artifact_inventory": inventory}}).encode()
    path = tmp_path / "quant_config.json"
    path.write_bytes(quant.ljust(512))
    binding = tool.artifact_binding(tmp_path)
    inventory_raw = original(inventory, allow_nan=False)
    assert binding["artifact_inventory_sha256"] == hashlib.sha256(inventory_raw).hexdigest()

    raw = json.dumps({"object": "list", "data": [
        {"object": "model", "id": "test", "created": 1, "root": "/r", "owned_by": "café\0"}
    ]}).encode("utf-8")
    response = tool.models_endpoint_binding_from_bytes(
        raw, request_url="http://x/v1", expected_served_model="test")
    assert response["response_sha256"] == hashlib.sha256(raw).hexdigest()
    identity = {key: response[key] for key in ("response_object", "model_count", "model")}
    assert seen == [canonical, original(payload), b"aabb", inventory_raw, raw,
                    original(identity, allow_nan=False)]

    file_digest = hashlib.sha256(path.read_bytes())
    assert tool._file_identity(path) == {"bytes": 512, "sha256": file_digest.hexdigest()}
    with pytest.raises(FileNotFoundError):
        tool._file_identity(tmp_path / "missing")
    encoded = base64.urlsafe_b64encode(file_digest.digest()).rstrip(b"=").decode("ascii")
    assert tool._decode_record_sha256("sha256=" + encoded, path="entry",
                                      distribution_name="vllm") == file_digest.hexdigest()
    with pytest.raises(ValueError, match="invalid sha256 for entry"):
        tool._decode_record_sha256("sha256=YQ", path="entry", distribution_name="vllm")
    assert len(seen) == 6
    manifest = {"schema": "m", "n": 1.5, "t": "café\0", "serve_fingerprint": "x"}
    assert tool.fingerprint(manifest) == hashlib.sha256(
        original(tool.fingerprint_payload(manifest), default=str)).hexdigest()


def _packaged_contract() -> dict:
    """The installed plugin's contract payload, as JSON.

    ``trc.contract_path()`` locates the table through
    ``importlib.resources.files("tessera").joinpath("serving")``: that imports only the
    Tessera package root, never ``tessera.serving.contract`` (whose
    validator imports the plugin's dispatch tables) and never vLLM.
    """
    return json.loads(trc.contract_path().read_text(encoding="utf-8"))


def _published_rows() -> list[dict]:
    return list(_packaged_contract()["native_extensions"])


# --- link 1: the pin is the contract's table ---------------------------------

def test_the_pin_transcribes_the_contracts_native_extensions_table():
    """Principle 14, at the link that had no refusal.

    The pin's rows must be the contract's rows, field for field, on the three
    fields a residency predicate is made of.  A prefix rename in the plugin
    used to make a Tessera serve fingerprint as "nothing resident" with
    nothing on this side able to notice.
    """
    pin = load_tessera_serving_runtime_pin()
    published = [
        {key: row[key] for key in
         ("module_name_prefix", "filename_glob", "match")}
        | {"when_unavailable": {
            mode: {"status": behaviour["status"],
                   "decoder": behaviour["decoder"]}
            for mode, behaviour in sorted(
                row["when_unavailable"].items())}}
        for row in _published_rows()
    ]
    assert pin.native_extension_rows() == published
    assert published, "the contract must publish at least one loadable library"


def test_the_contracts_own_rows_are_what_the_refusal_compares():
    """The refusal function passes on the tracked pin and the real contract."""
    contract = trc._parse(
        _packaged_contract(),
        commit="test", sha="test", path=str(trc.contract_path()))
    trc.require_pin_native_extensions_match_contract(contract)


@pytest.mark.parametrize("mutate,expected", [
    # The rename that started this: the diff is keyed by prefix, so it reads
    # as one library gone and one nobody transcribed -- which is what a rename
    # of a JIT module IS, and both halves are named.
    (lambda rows: rows.__setitem__(
        0, dict(rows[0], module_name_prefix="tessera_renamed_",
                filename_glob="tessera_renamed_*.so")),
     "publishes no such extension"),
    # A glob that still matches a library the load path can produce -- so the
    # parser accepts it -- and is a DIFFERENT predicate than the pinned one.
    # (Spelled off the surviving window-GEMV row since the v32 withdrawals;
    # it was the retired nvfp4 row's own glob before them, on that prefix.)
    (lambda rows: rows.__setitem__(
        0, dict(rows[0], filename_glob="tessera_window_*.so")),
     "filename_glob"),
    (lambda rows: rows.append(
        dict(rows[0], module_name_prefix="tessera_second_",
             filename_glob="tessera_second_*.so")),
     "the contract publishes it and the pin omits it"),
])
def test_a_contract_the_pin_does_not_transcribe_is_refused(mutate, expected):
    """Both directions: a moved field, and a library the pin never heard of.

    The second is the failure mode Tessera's own import-walk test guards from
    the other side: a table that goes quietly short reports a serve that maps
    a decoder as a serve that maps nothing.
    """
    payload = _packaged_contract()
    rows = list(payload["native_extensions"])
    mutate(rows)
    payload["native_extensions"] = rows
    contract = trc._parse(payload, commit="t", sha="t", path="<mutated>")
    with pytest.raises(TesseraServingRuntimePinError) as exc:
        trc.require_pin_native_extensions_match_contract(contract)
    assert expected in str(exc.value)


def test_a_contract_publishing_no_table_is_refused_not_read_as_empty():
    """"Does not say what it loads" is not "loads nothing"."""
    payload = _packaged_contract()
    del payload["native_extensions"]
    with pytest.raises(trc.TesseraContractError,
                       match="publishes no 'native_extensions'"):
        trc._parse(payload, commit="t", sha="t", path="<no-table>")

    payload = _packaged_contract()
    payload["native_extensions"] = []
    with pytest.raises(trc.TesseraContractError, match="is empty"):
        trc._parse(payload, commit="t", sha="t", path="<empty-table>")


def test_a_match_rule_the_reader_cannot_apply_is_refused():
    """A rule is a value because the predicate is not guessable from the glob."""
    payload = _packaged_contract()
    payload["native_extensions"] = [
        dict(payload["native_extensions"][0], match="whole_path_substring")
    ]
    with pytest.raises(trc.TesseraContractError, match="will not apply"):
        trc._parse(payload, commit="t", sha="t", path="<unknown-rule>")


def test_the_extension_table_is_part_of_the_reviewed_answer():
    """A moved extension table must re-stale the dev pin, with a named field.

    It is a value a GATE reads -- the §7.4 fingerprint's -- so it belongs in
    ``contract_answer`` beside the admission fields, and a Tessera commit that
    renames the library is a review event rather than a silent widening.
    """
    contract = trc._parse(
        _packaged_contract(), commit="t", sha="t",
        path=str(trc.contract_path()))
    answer = trc.contract_answer(contract)
    # DERIVED, not typed. ``TESSERA_DEV_PIN_ANSWER`` is already the literal and
    # ``test_the_reviewed_answer_is_the_installed_one`` already pins it to the
    # installed table; a second literal here would report a CORRECT second
    # extension as a defect, which is the one thing an anti-staleness test must
    # never do. What is pinned is the RULE: every published row appears, keyed
    # and ordered the way ``contract_answer`` canonicalises it, carrying every
    # field a gate reads and no field it does not.
    assert answer["native_extensions"] == [
        {"module_name_prefix": row["module_name_prefix"],
         "filename_glob": row["filename_glob"],
         "match": row["match"],
         "routes": sorted(row["routes"]),
         "when_unavailable": {
             mode: {"status": behaviour["status"],
                    "decoder": behaviour["decoder"]}
             for mode, behaviour in sorted(row["when_unavailable"].items())},
         # Contract v20: the lane's decoder binds a cell's launch to the row,
         # and its predicate is what the lane gate decides a plan against --
         # a row that publishes none reads ``requires: None``.
         "lane": {"decoder": row["lane"]["decoder"],
                  "requires": row["lane"].get("requires")}}
        for row in sorted(_published_rows(),
                          key=lambda r: r["module_name_prefix"])
    ]
    assert all(row["match"] == MATCH_BASENAME_FNMATCH
               for row in _published_rows())
    # ``source``/``loaded_by`` name files in the runtime's own tree and move
    # nothing on this side, so they are identity and stay out of the answer --
    # and travel into provenance instead.
    flat = repr(answer)
    for row in _published_rows():
        assert row["source"] not in flat
        assert row["loaded_by"] not in flat
    assert [row["source"] for row in contract.identity()["native_extensions"]] \
        == [row["source"] for row in _published_rows()]

    moved = _packaged_contract()
    # Move ONE field of one row and keep the rest of the table: since contract
    # v20 the lane table's cells launch through these rows, and a table that
    # drops the window-GEMV row is refused at parse (a launch through an
    # undeclared extension) before any drift can be read off it.  The glob
    # stays one the load path can produce (a stem-widened spelling of the
    # same prefix) so the parse accepts it and the DRIFT is what refuses:
    # until the v32 withdrawals the substituted spelling was the retired
    # nvfp4 row's own glob, which parsed for the same reason on that prefix.
    first, *rest = moved["native_extensions"]
    moved["native_extensions"] = [
        dict(first, filename_glob="tessera_window_*.so"), *rest]
    drift = trc._answer_drift(
        trc.TESSERA_DEV_PIN_ANSWER,
        trc.contract_answer(
            trc._parse(moved, commit="t", sha="t", path="<moved>")))
    assert any("native_extensions[tessera_window_gemv].filename_glob" in line
               for line in drift), drift


# --- link 2: the tool's table is the pin's -----------------------------------

def test_the_tools_rows_are_the_pins_and_not_this_files_opinion():
    """Principle 14's shape, as far as this seam can carry it.

    ``serve_fingerprint`` runs inside the serving container from a
    bootstrapped snapshot with no installed package, so it can read neither
    the contract nor the pin's reader module -- but the pin is JSON, so the
    tool reads the transported pin file beside itself and refuses a missing
    or malformed one. This test pins that wiring to the tracked pin: a pin
    edit propagates into the tool with no mirror edit here, and a tool that
    stopped reading the pin fails here.
    """
    module = _serve_fingerprint()
    pin = load_tessera_serving_runtime_pin()
    assert (list(module.TESSERA_NATIVE_EXTENSIONS)
            == pin.native_extension_rows())
    assert module.MATCH_BASENAME_FNMATCH == MATCH_BASENAME_FNMATCH


def test_the_pin_json_is_bound_into_the_gold_producer_closure():
    """The container-side copy is refused in the repository, not the container.

    A serving container running a snapshot of ``serve_fingerprint.py`` from an
    older commit, beside a newer Tessera whose extension has been renamed,
    fingerprints as "no lane extension resident" and nothing in that container
    refuses it. Binding the pin JSON into ``gold_producer_identity``'s source
    closure means the transported snapshot is digest-covered like the tool
    files, and the tool reads that file rather than a constant.
    """
    import subprocess

    import tools.serve_fingerprint as serve_fingerprint

    pin_relative = "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json"
    assert pin_relative in serve_fingerprint._GOLD_PRODUCER_COMMON_FILES
    root = Path(__file__).resolve().parents[1]
    assert (root / pin_relative).is_file()
    # The transported root is a `git archive` snapshot: only tracked files
    # travel, so an untracked pin would be absent beside the tool.
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", pin_relative],
        cwd=root, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def test_the_tool_loads_its_rows_from_the_pin_file(tmp_path):
    """A rename in the pin propagates through the tool's own loader.

    A constant cannot propagate a rename; this loader must, because the
    container-side tool reads the transported pin rather than carrying rows.
    """
    import tools.serve_fingerprint as serve_fingerprint

    payload = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    payload["serving_native_extensions"] = [
        {"module_name_prefix": "tessera_renamed_",
         "filename_glob": "tessera_renamed_*.so",
         "match": MATCH_BASENAME_FNMATCH,
         # Renamed but well-formed: the loader propagates the row, and the
         # when_unavailable block rides with it (derived from the installed
         # contract, not typed -- the rename is what this test proves).
         "when_unavailable": {
             mode: dict(behaviour)
             for mode, behaviour in sorted(
                 _published_rows()[0]["when_unavailable"].items())}},
    ]
    renamed = tmp_path / "tessera_serving_runtime_pin.json"
    renamed.write_text(json.dumps(payload), encoding="utf-8")
    assert (list(serve_fingerprint._load_tessera_native_extensions_from_pin(
        renamed)) == payload["serving_native_extensions"])
    # And the import-time rows are that same function's output on the tracked
    # file, which is the pin's table.
    module = _serve_fingerprint()
    assert (list(module.TESSERA_NATIVE_EXTENSIONS)
            == list(serve_fingerprint._load_tessera_native_extensions_from_pin(
                tessera_serving_runtime_pin_path())))
    assert (list(module.TESSERA_NATIVE_EXTENSIONS)
            == load_tessera_serving_runtime_pin().native_extension_rows())


def test_the_tool_refuses_an_unreadable_pin_instead_of_a_constant(tmp_path):
    """A fallback would restore the silent hole with a field to point at."""
    import tools.serve_fingerprint as serve_fingerprint

    load = serve_fingerprint._load_tessera_native_extensions_from_pin
    with pytest.raises(ValueError, match="serving pin"):
        load(tmp_path / "absent.json")
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="serving pin"):
        load(malformed)
    empty = tmp_path / "empty.json"
    payload = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    payload["serving_native_extensions"] = []
    empty.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        load(empty)


# --- the residency mode the fingerprint was blind to -------------------------

def test_the_tool_records_the_pins_residency_env_name():
    """`TESSERA_SERVE_MODE` is the plugin's one operator knob, so the name in
    the allowlist is the pin's, not this file's opinion -- the same
    principle-14 shape as the extension rows, through the same pin read."""
    import tools.serve_fingerprint as serve_fingerprint

    from prismaquant.tessera_serving_runtime_pin import (
        TESSERA_SERVING_RESIDENCY_ENV,
    )

    pin = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    assert pin["serving_residency_env"] == TESSERA_SERVING_RESIDENCY_ENV
    # The pin's knob keeps its position; the three NCCL fabric selectors were
    # appended when the gold runners learned multi-node topology (see
    # `tests/test_serve_fingerprint_descendants.py` for why). What this test
    # owns is unchanged: the residency name is the PIN's, not this file's.
    assert (serve_fingerprint.SERVER_ENV_ALLOWLIST[:3]
            == ("PYTHONPATH", "PYTHONSAFEPATH", pin["serving_residency_env"]))
    assert (serve_fingerprint.TESSERA_SERVING_RESIDENCY_ENV
            == pin["serving_residency_env"])


def test_the_pins_residency_env_is_a_flag_the_contract_requires():
    """The pin transcribes the runtime's knob; the contract's cells require
    it. Derived from the packaged contract's own `requires_serve_flags`, so a
    runtime rename refuses here rather than silently un-recording residency."""
    pin = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    names: set[str] = set()
    for row in _packaged_contract()["lane_eligibility"]["cells"]:
        for flag in row.get("requires_serve_flags", ()):
            names.add(str(flag).split("=", 1)[0])
    assert names, "the contract must require at least one serve flag"
    assert pin["serving_residency_env"] in names


def test_the_pin_refuses_a_residency_env_that_is_not_the_reviewed_knob():
    """Renaming the knob is a reviewed change to the JSON and the reader's
    constant together: a JSON edit alone cannot move what the fingerprint
    records, and a constant edit alone cannot either."""
    from prismaquant.tessera_serving_runtime_pin import (
        TESSERA_SERVING_RESIDENCY_ENV,
    )

    payload = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    assert payload["serving_residency_env"] == TESSERA_SERVING_RESIDENCY_ENV
    payload["serving_residency_env"] = "TESSERA_OTHER_MODE"
    with pytest.raises(TesseraServingRuntimePinError, match="serving_residency_env"):
        parse_tessera_serving_runtime_pin(payload)


def test_the_tool_refuses_a_pin_without_the_residency_env(tmp_path):
    """An older snapshot's pin has no knob to record: refuse, do not run with
    the two-name allowlist and fingerprint two residencies identically."""
    import tools.serve_fingerprint as serve_fingerprint

    payload = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    del payload["serving_residency_env"]
    old = tmp_path / "old_pin.json"
    old.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="serving_residency_env"):
        serve_fingerprint._load_tessera_residency_env_from_pin(old)


def test_the_pin_requires_at_least_one_extension():
    """An empty list would restore the silent failure with a field to point at."""
    payload = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    payload["serving_native_extensions"] = []
    # Matched on the refusal's own words and not merely on the field name: a
    # tree that does not know the member at all rejects this payload as an
    # unexpected member, and that message names the field too. This test must
    # fail there rather than pass for the wrong reason.
    with pytest.raises(TesseraServingRuntimePinError,
                       match="serving_native_extensions must be a non-empty"):
        parse_tessera_serving_runtime_pin(payload)


@pytest.mark.parametrize("row,expected", [
    ({"module_name_prefix": "tessera_nvfp4_",
      "filename_glob": "tessera_nvfp4_*.so",
      "match": "whole_path_substring"}, "will not guess"),
    ({"module_name_prefix": "tessera_nvfp4_",
      "filename_glob": "tessera_nvfp4.so",
      "match": MATCH_BASENAME_FNMATCH}, "matches no library name"),
    ({"module_name_prefix": "tessera_nvfp4_",
      "filename_glob": "tessera_nvfp4_*.so"}, "expected exactly"),
    ({"module_name_prefix": "Tessera_NVFP4_",
      "filename_glob": "Tessera_NVFP4_*.so",
      "match": MATCH_BASENAME_FNMATCH}, "must be a lowercase module-name"),
])
def test_the_pin_refuses_a_row_no_fingerprint_could_use(row, expected):
    # Every case but the "expected exactly" one carries a well-formed
    # when_unavailable block -- derived from the installed contract, not
    # typed -- so the refusal under test is the named field's, not the
    # missing fourth member's.  The "expected exactly" case keeps testing
    # the member set itself.
    if expected != "expected exactly":
        row = dict(row, when_unavailable={
            mode: dict(behaviour)
            for mode, behaviour in sorted(
                _published_rows()[0]["when_unavailable"].items())})
    payload = json.loads(
        tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    payload["serving_native_extensions"] = [row]
    with pytest.raises(TesseraServingRuntimePinError, match=expected):
        parse_tessera_serving_runtime_pin(payload)


# --- link 3: the predicate is the rule the contract names --------------------

def test_the_tool_applies_the_rule_the_contract_names():
    """Not "a defensible predicate": the published one, on the published glob.

    Cross-checked against ``fnmatch`` on the basename directly, over paths
    derived from the contract's own glob, so a tool that quietly went back to
    a substring search disagrees here.
    """
    module = _serve_fingerprint()
    for row in _published_rows():
        assert row["match"] == MATCH_BASENAME_FNMATCH
        glob = row["filename_glob"]
        prefix = row["module_name_prefix"]
        cases = [
            # what torch actually writes: prefix + build identity + LIB_EXT
            f"/root/.cache/torch_extensions/py312_cu130/{prefix}9f2c/"
            f"{prefix}9f2c.so",
            f"/dqruns/ext/{prefix}abcdef01/{prefix}abcdef01.so",
            f"/x/{prefix}deadbeef.so",
            # the prefix in a DIRECTORY and not in the basename: the substring
            # predicate this replaced answered yes, the published rule does
            # not, and only one of them is the runtime's.
            f"/root/.cache/torch_extensions/{prefix}9f2c/unrelated.so",
            f"/opt/{prefix.rstrip('_')}/libtorch_cpu.so",
            # a stem reading would match this and nothing a serve maps
            f"/x/{prefix.rstrip('_')}.so",
        ]
        for path in cases:
            assert module.matches_tracked_extension(path) is bool(
                fnmatch.fnmatch(Path(path).name, glob)), path


@pytest.mark.parametrize("mapped", [
    "/root/.cache/torch_extensions/py312_cu130/tessera_window_gemv_9f2c/"
    "tessera_window_gemv_9f2c.so",
    "/dqruns/ext/tessera_window_gemv_abcdef01/tessera_window_gemv_abcdef01.so",
])
def test_a_resident_tessera_decoder_is_matched(mapped):
    """The `.so` the plugin JIT-builds carries a build-identity suffix, so the
    rule has to be applied to the glob the contract publishes.

    Parametrised on the window-GEMV library since the v32 withdrawals
    retired the span-2 decoder and its ``tessera_nvfp4_`` row; an nvfp4
    ``.so`` mapped in a container now matches NO tracked pattern, which is
    the honest fingerprint for a library the pinned runtime no longer
    loads, and is asserted apart in the unrelated-library test below.
    """
    assert _serve_fingerprint().matches_tracked_extension(mapped) is True


def test_an_unrelated_shared_object_is_still_not_matched():
    """Widening the match must not turn the fingerprint into a census of every
    mapped library."""
    module = _serve_fingerprint()
    for mapped in ("/usr/lib/x86_64-linux-gnu/libcudart.so.13",
                   "/usr/lib/python3.12/lib-dynload/_json.so",
                   "/root/.cache/torch_extensions/tessera_nvfp4_9f2c/"
                   "build.ninja"):
        assert module.matches_tracked_extension(mapped) is False


def test_the_residency_scan_records_the_decoder(tmp_path, monkeypatch):
    """End to end through the function the manifest actually calls.

    The predicate tests above prove the rule; this proves ``residency_scan``
    applies it to what ``/proc/<pid>/maps`` says, which is the only place the
    fingerprint ever reads it from.  With the call to
    ``matches_tracked_extension`` removed the scan records nothing and this
    fails on ``found``; with the substring predicate restored it records the
    build directory's unrelated library too.
    """
    module = _serve_fingerprint()
    prefix = _published_rows()[0]["module_name_prefix"]
    stem = f"{prefix}9f2c"
    maps = tmp_path / "1234" / "maps"
    maps.parent.mkdir()
    maps.write_text(
        "7f00-7f01 r-xp 00000000 00:00 1 "
        f"/root/.cache/torch_extensions/py312/{stem}/{stem}.so\n"
        "7f02-7f03 r-xp 00000000 00:00 2 "
        f"/root/.cache/torch_extensions/py312/{stem}/libtorch_python.so\n"
        "7f04-7f05 r-xp 00000000 00:00 3 /usr/lib/libcudart.so.13\n",
        encoding="utf-8")
    monkeypatch.setattr(
        module, "Path",
        lambda p: Path(str(p).replace("/proc", str(tmp_path))))
    found, readable, unreadable = module.residency_scan(["1234", "4321"])
    assert found == [f"{stem}.so"]
    assert readable == [1234] and unreadable == [4321]


def test_an_unknown_match_rule_is_refused_rather_than_approximated():
    """The tool implements a named set of rules and refuses a name outside it.

    Falling back to a substring search on an unknown rule is how a fingerprint
    comes to report a predicate the runtime never published.
    """
    module = _serve_fingerprint()
    with pytest.raises(ValueError, match="does not implement"):
        module.extension_predicate(
            {"module_name_prefix": "tessera_nvfp4_",
             "filename_glob": "tessera_nvfp4_*.so",
             "match": "whole_path_substring"})
    for row in module.TESSERA_NATIVE_EXTENSIONS:
        assert module.extension_predicate(row) is not None


def test_the_other_lanes_are_still_matched_by_substring():
    """The published-table arm is additive; it must not narrow the rest."""
    module = _serve_fingerprint()
    for mapped in ("/repo/prismaquant/kernels/nvfp4_fused.so",
                   "/usr/lib/python3/site-packages/flashinfer/_kernels.so"):
        assert module.matches_tracked_extension(mapped) is True


def test_stock_override_libraries_are_transcribed_and_fingerprinted(tmp_path, monkeypatch):
    """All published stock kernel/activation override libraries must move the fingerprint."""
    module = _serve_fingerprint()
    pin = load_tessera_serving_runtime_pin()
    raw_contract = _packaged_contract()
    published = [
        {k: ov["library"][k] for k in ("module_name_prefix", "filename_glob", "match")}
        for block in ("stock_kernel_overrides", "stock_activation_overrides")
        for ov in raw_contract.get(block, ())
        if isinstance(ov.get("library"), dict)
    ]
    assert pin.stock_override_library_rows() == published
    assert list(module.TESSERA_STOCK_OVERRIDE_LIBRARIES) == published
    assert len(published) == 3
    for name in ("tessera_mla_prefill_abc.so", "tessera_mhc_fused_abc.so",
                 "tessera_multi_term_nvfp4.so", "tessera_multi_term_nvfp4_sm120.so"):
        assert module.matches_tracked_extension(f"/tmp/cache/{name}") is True
    # Unlinked (still-mapped) libraries carry " (deleted)" in /proc/<pid>/maps.
    maps = tmp_path / "999" / "maps"
    maps.parent.mkdir()
    maps.write_text(
        "7f00-7f01 r-xp 00000000 00:00 1 /tmp/my cache/tessera_multi_term_nvfp4.so (deleted)\n"
        "7f02-7f03 r-xp 00000000 00:00 2 /tmp/tessera_mla_prefill_0123.so (deleted)\n"
        "7f04-7f05 r-xp 00000000 00:01 3 /memfd:tessera-wire-rs.so (deleted)\n",
        encoding="utf-8")
    monkeypatch.setattr(module, "Path", lambda p: Path(str(p).replace("/proc", str(tmp_path))))
    found, _, _ = module.residency_scan(["999"])
    assert found == ["memfd:tessera-wire-rs.so", "tessera_mla_prefill_0123.so", "tessera_multi_term_nvfp4.so"]
    # Contract v84 native_libraries (tessera-wire-rs.so) transcribed into pin and fingerprint.
    pub_libs = [
        {k: lib[k] for k in ("name", "filename_glob", "match", "abi_version", "sha256", "when_unavailable")}
        for lib in raw_contract.get("native_libraries", ())
    ]
    assert pin.native_library_rows() == pub_libs and list(module.TESSERA_NATIVE_LIBRARIES) == pub_libs
    assert [lib["name"] for lib in pub_libs] == ["tessera-wire-rs.so"]
    # #6050: the pin keeps the contract's library ABI and per-architecture digests (v88 values).
    assert (pub_libs[0]["abi_version"], pub_libs[0]["sha256"]) == (3, WIRE_RS_SHA256)
    assert module.matches_tracked_extension("/memfd:tessera-wire-rs.so") is True
    # Standalone loader refuses absent, empty, duplicate, or overlapping override tables.
    base = json.loads(tessera_serving_runtime_pin_path().read_text(encoding="utf-8"))
    overlap_row = {
        "module_name_prefix": "tessera_window_gemv_prefill_",
        "filename_glob": "tessera_window_gemv_prefill_*.so",
        "match": "basename_fnmatch",
    }
    # Disjoint prefixes whose globs still intersect on a shared basename (including Python 3.12 [z-a!]).
    two_match_pin = copy.deepcopy(base)
    for row in two_match_pin["serving_native_extensions"]:
        if row["module_name_prefix"] == "tessera_routed_fused_e2m1":
            row["filename_glob"] = "tessera_*e2m1*.so"
    bracket_overlap_pin = copy.deepcopy(base)
    for row in bracket_overlap_pin["serving_native_extensions"]:
        if row["module_name_prefix"] == "tessera_routed_fused_e2m1":
            row["filename_glob"] = "tessera_[z-a!]*.so"
    assert fnmatch.fnmatchcase("tessera_window_gemv_a.so", "tessera_[z-a!]*.so")
    assert module.fnmatch_globs_overlap("tessera_[z-a!]*.so", "tessera_window_gemv*.so") is True
    for mutated in (
        {k: v for k, v in base.items() if k != "serving_stock_override_libraries"},
        {**base, "serving_stock_override_libraries": []},
        {**base, "serving_stock_override_libraries": base["serving_stock_override_libraries"] * 2},
        {**base, "serving_stock_override_libraries": [*base["serving_stock_override_libraries"], overlap_row]},
        two_match_pin,
        bracket_overlap_pin,
    ):
        p = tmp_path / "pin.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(ValueError):
            module._load_tessera_override_libraries_from_pin(p)
    p = tmp_path / "pin_bracket_native.json"
    p.write_text(json.dumps(bracket_overlap_pin), encoding="utf-8")
    with pytest.raises(ValueError):
        module._load_tessera_native_extensions_from_pin(p)
    # Slash in module_name_prefix must be refused by all three pin readers.
    for reg, standalone_loader in (
        ("serving_native_extensions", module._load_tessera_native_extensions_from_pin),
        ("serving_stock_override_libraries", module._load_tessera_override_libraries_from_pin),
    ):
        slash_pin = copy.deepcopy(base)
        good_prefix = slash_pin[reg][0]["module_name_prefix"]
        slash_pin[reg][0].update(
            module_name_prefix="pkg/" + good_prefix,
            filename_glob="pkg/" + good_prefix + "*.so",
        )
        sp = tmp_path / f"slash_{reg}.json"
        sp.write_text(json.dumps(slash_pin), encoding="utf-8")
        with pytest.raises(TesseraServingRuntimePinError):
            parse_tessera_serving_runtime_pin(slash_pin, where="slash")
        with pytest.raises(ValueError, match="lowercase module-name prefix"):
            standalone_loader(sp)
    # Published runtime-contract reader also rejects slash prefixes in native_extensions.
    slash_contract = copy.deepcopy(raw_contract)
    good_nat = slash_contract["native_extensions"][0]["module_name_prefix"]
    slash_contract["native_extensions"][0].update(
        module_name_prefix="pkg/" + good_nat,
        filename_glob="pkg/" + good_nat + "*.so",
    )
    with pytest.raises(trc.TesseraContractError, match="lowercase module-name prefix"):
        trc._parse(slash_contract, commit="test", sha="test", path=str(trc.contract_path()))
    for bad_pin in (
        {**base, "serving_stock_override_libraries": [*base["serving_stock_override_libraries"], overlap_row]},
        two_match_pin,
        bracket_overlap_pin,
    ):
        with pytest.raises(TesseraServingRuntimePinError, match="overlap"):
            parse_tessera_serving_runtime_pin(bad_pin, where="overlap")
    # Omitting an override library from the pin refuses against the contract.
    contract = trc._parse(raw_contract, commit="test", sha="test", path=str(trc.contract_path()))
    stripped = {**base, "serving_stock_override_libraries": []}
    with pytest.raises(TesseraServingRuntimePinError, match="tessera_multi_term_nvfp4"):
        trc.require_pin_native_extensions_match_contract(
            contract, pin=parse_tessera_serving_runtime_pin(stripped, where="stripped"))
    # A second runtime scope reusing the identical activation library is deduplicated and accepted.
    shared_raw = copy.deepcopy(raw_contract)
    shared_act = copy.deepcopy(shared_raw["stock_activation_overrides"][0])
    shared_act["qualified_runtime"] = {**shared_act["qualified_runtime"], "mode": "compiled"}
    shared_raw["stock_activation_overrides"].append(shared_act)
    shared_contract = trc._parse(shared_raw, commit="test", sha="test", path=str(trc.contract_path()))
    trc.require_pin_native_extensions_match_contract(shared_contract, pin=pin)
    # Direct comparator rejects duplicate prefixes (even when broader glob precedes valid row) and digest conflicts.
    dup_native_ext = dataclasses.replace(contract.native_extensions[0], filename_glob="tessera_*.so")
    dup_pin_ext = dataclasses.replace(pin.serving_native_extensions[0], filename_glob="tessera_*.so")
    dup_pin_ov = dataclasses.replace(pin.serving_stock_override_libraries[0], filename_glob="tessera_*.so")
    conflicting_act = copy.deepcopy(shared_act)
    conflicting_act["library"]["source_sha256"] = "0" * 64
    for bad_c, bad_p in (
        (dataclasses.replace(contract, native_extensions=(dup_native_ext, *contract.native_extensions)), pin),
        (contract, dataclasses.replace(pin, serving_native_extensions=(dup_pin_ext, *pin.serving_native_extensions))),
        (contract, dataclasses.replace(pin, serving_stock_override_libraries=(dup_pin_ov, *pin.serving_stock_override_libraries))),
        (dataclasses.replace(contract, stock_activation_overrides=(*contract.stock_activation_overrides, conflicting_act)), pin),
    ):
        with pytest.raises(TesseraServingRuntimePinError):
            trc.require_pin_native_extensions_match_contract(bad_c, pin=bad_p)
    # Malformed override library objects (missing/bad source path, disallowed/invalid source_sha256, overlapping globs).
    for mutator in (
        lambda r: r["stock_kernel_overrides"][0]["library"].pop("source"),
        lambda r: r["stock_kernel_overrides"][0]["library"].update(source="csrc/."),
        lambda r: r["stock_kernel_overrides"][0]["library"].update(source="csrc//mla_prefill_mg.cu"),
        lambda r: r["stock_kernel_overrides"][0]["library"].update(source="csrc/mla_prefill_mg.cu\x00.cu"),
        lambda r: r["stock_kernel_overrides"][0]["library"].update(source_sha256="0" * 64),
        lambda r: r["stock_activation_overrides"][0]["library"].update(source="csrc/multi_term_nvfp4.cu\x00.cu"),
        lambda r: r["stock_activation_overrides"][0]["library"].update(source_sha256="not-a-sha256"),
        lambda r: r["stock_kernel_overrides"][0]["library"].update(filename_glob="tessera_*mla_prefill_*.so"),
    ):
        bad_raw = copy.deepcopy(raw_contract)
        mutator(bad_raw)
        with pytest.raises(trc.TesseraContractError):
            trc._parse(bad_raw, commit="test", sha="test", path=str(trc.contract_path()))
    stripped_libs = {**base, "serving_native_libraries": []}
    with pytest.raises(TesseraServingRuntimePinError, match="tessera-wire-rs.so"):
        trc.require_pin_native_extensions_match_contract(
            contract, pin=parse_tessera_serving_runtime_pin(stripped_libs, where="stripped_libs"))
    lib_row = base["serving_native_libraries"][0]
    bad_identities = [{**lib_row, **change} for change in (
        *({"abi_version": bad} for bad in (True, 3.0, "3", 0, -1, None)),
        *({"sha256": bad} for bad in (
            None, {}, [], "0" * 64, {"aarch64": "0" * 63}, {"aarch64": "A" * 64}, {"aarch64": None},
            {"AArch64": "0" * 64})),
    )] + [{k: v for k, v in lib_row.items() if k != dropped} for dropped in ("abi_version", "sha256")]
    for bad_lib_pin in (
        {k: v for k, v in base.items() if k != "serving_native_libraries"},
        {**base, "serving_native_libraries": []},
        {**base, "serving_native_libraries": base["serving_native_libraries"] * 2},
        *({**base, "serving_native_libraries": [row]} for row in bad_identities),
    ):
        p_lib = tmp_path / "bad_lib_pin.json"
        p_lib.write_text(json.dumps(bad_lib_pin), encoding="utf-8")
        with pytest.raises(ValueError):
            module._load_tessera_native_libraries_from_pin(p_lib)
    for row in (*bad_identities, {**lib_row, "sha256": {3: "0" * 64}}):
        with pytest.raises(TesseraServingRuntimePinError, match="abi_version|sha256"):
            parse_tessera_serving_runtime_pin({**base, "serving_native_libraries": [row]}, where="bad_identity")
    # A contract whose library ABI or one digest differs from the pin's is refused by name.
    published = contract.native_libraries[0]
    for field, moved in (("abi_version", 4), ("sha256", {**WIRE_RS_SHA256, "x86_64": "0" * 64}),
                         ("sha256", {"aarch64": WIRE_RS_SHA256["aarch64"]})):
        with pytest.raises(TesseraServingRuntimePinError, match=rf"tessera-wire-rs.so'\]\.{field}"):
            trc.require_pin_native_extensions_match_contract(
                dataclasses.replace(contract, native_libraries=({**published, field: moved},)), pin=pin)
    for mutator in (
        lambda r: r["native_libraries"][0].update(abi_version=True),
        lambda r: r["native_libraries"][0].update(sha256={"aarch64": "0" * 63}),
        lambda r: r["native_libraries"][0].pop("sha256"),
        lambda r: r["native_libraries"][0].pop("abi_version"),
    ):
        bad_raw = copy.deepcopy(raw_contract)
        mutator(bad_raw)
        with pytest.raises(trc.TesseraContractError, match="abi_version|sha256"):
            trc._parse(bad_raw, commit="test", sha="test", path=str(trc.contract_path()))
    for bad_contract in (
        dataclasses.replace(
            contract,
            stock_kernel_overrides=(
                {**contract.stock_kernel_overrides[0],
                 "library": {k: v for k, v in contract.stock_kernel_overrides[0]["library"].items() if k != "source"}},
                *contract.stock_kernel_overrides[1:],
            ),
        ),
        dataclasses.replace(
            contract,
            stock_kernel_overrides=(
                {**contract.stock_kernel_overrides[0],
                 "library": {**contract.stock_kernel_overrides[0]["library"], "source": "csrc/."}},
                *contract.stock_kernel_overrides[1:],
            ),
        ),
        dataclasses.replace(
            contract,
            stock_kernel_overrides=(
                {**contract.stock_kernel_overrides[0],
                 "library": {**contract.stock_kernel_overrides[0]["library"], "source_sha256": "0" * 64}},
                *contract.stock_kernel_overrides[1:],
            ),
        ),
        dataclasses.replace(
            contract,
            stock_activation_overrides=(
                {**contract.stock_activation_overrides[0],
                 "library": {**contract.stock_activation_overrides[0]["library"], "source_sha256": "bad"}},
            ),
        ),
    ):
        with pytest.raises(TesseraServingRuntimePinError):
            trc.require_pin_native_extensions_match_contract(bad_contract, pin=pin)


def test_manifest_records_each_pinned_native_library_with_its_unavailable_meaning():
    """#6050: the manifest says, per pinned library, whether it was found and what its absence means."""
    module = _serve_fingerprint()
    pinned = load_tessera_serving_runtime_pin().native_library_rows()
    assert [row["name"] for row in pinned] == ["tessera-wire-rs.so"]

    def rows(resident):
        return [{**row, "resident": resident} for row in pinned]

    manifest = module.self_manifest()
    assert manifest["native_library_status"] == module.native_library_status(manifest["resident_extensions"])
    assert module.native_library_status(["memfd:tessera-wire-rs.so"]) == rows(True)
    assert module.native_library_status(["tessera_multi_term_nvfp4.so"]) == rows(False)
    assert module.native_library_status(None) == rows(False)
    assert pinned[0]["when_unavailable"] == {"status": "substituted", "decoder": "python_reference"}
    # #6050: each row carries the pin's library ABI and per-architecture digests, as a copy.
    row = module.native_library_status(None)[0]
    assert (row["abi_version"], row["sha256"]) == (3, WIRE_RS_SHA256) and type(row["abi_version"]) is int
    row["sha256"]["aarch64"] = "changed-in-test"
    assert module.native_library_status(None)[0]["sha256"] == WIRE_RS_SHA256
    # A projection of resident_extensions: it never moves the stack fingerprint.
    flipped = {**manifest, "native_library_status": rows(True)}
    assert module.fingerprint(flipped) == module.fingerprint(manifest)
