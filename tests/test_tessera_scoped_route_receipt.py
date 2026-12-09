"""Producer-shaped census v2 remains bound to price, artifact and actual runtime."""
from copy import deepcopy
import hashlib
import json
import shutil

import pytest

from prismaquant import lane_eligibility as lane
from prismaquant import shipcard
from prismaquant import tessera_route_receipt as receipt
from prismaquant import tessera_shipcard
from prismaquant.digests import canonical_json_bytes
from prismaquant.shipcard_slots import make_record
from tessera import image_metadata


from tests.scoped_census_fixtures import (
    FAMILY, FORMAT, IMAGE, OWNER, _fill_scoped_card_slots, _launch, _scope_fields,
    _sha, _text, checkpoint_identity, fixture, make,
)


def _evidence_path(root, digest):
    return root / f"shipcard.route-census-{digest}.json"


def _changed_census(data, record, census):
    path = _evidence_path(data[3], record["census_evidence_sha256"])
    evidence = json.loads(path.read_bytes())
    evidence["census"] = census
    raw = canonical_json_bytes(evidence, where="fixture evidence")
    digest = hashlib.sha256(raw).hexdigest()
    _evidence_path(data[3], digest).write_bytes(raw)
    return {**record, "census_evidence_sha256": digest}


def _replay_census(slot, record, *, card=None, model_dir=None):
    if model_dir is None:
        return tessera_shipcard.verify_route_census_record(slot, record, card=card)
    with shipcard.open_checkpoint_snapshot(model_dir) as snapshot:
        return tessera_shipcard.verify_route_census_record(
            slot, record, card=card, model_dir=model_dir, checkpoint_snapshot=snapshot,
        )


@pytest.mark.parametrize("alias", ["lm_head", "language_model.lm_head", "both", "dual-context", "wrong-context"])
def test_glm_checkpoint_head_resolves_unique_price_key(tmp_path, monkeypatch, alias):
    owner = "language_model.lm_head"
    data = fixture(tmp_path, monkeypatch, structure="dense", owner=owner)
    census, binding, build, root, _ = data
    config, manifest, recipe = (json.loads(binding[key]) for key in
                                ("config_json", "manifest_json", "layer_config_json"))
    config.update(architectures=["Glm5NextForConditionalGeneration"], model_type="glm5_next")
    manifest["modules"][owner]["roles"][0]["tensor"] = "lm_head.weight"
    for key, filename, payload in (("config_json", "config.json", config),
                                    ("manifest_json", "tessera_serving_manifest.json", manifest)):
        binding[key] = _text(payload)
        (root / filename).write_text(binding[key])
        census["checkpoint_sidecars"][filename] = _sha(binding[key])
    census["checkpoint_identity"] = checkpoint_identity(root)
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    if alias == "lm_head":
        recipe[alias] = recipe.pop(owner)
        scope["by_unit"][alias] = scope["by_unit"].pop(owner)
    elif alias == "both":
        recipe["lm_head"] = "BF16"
    binding["layer_config_json"] = _text(recipe)
    build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))
    if alias == "both":
        with pytest.raises(receipt.TesseraRouteReceiptError, match="ambiguous output head aliases"):
            make(data)
        return
    record = make(data)
    assert record["passed"] and record["served_routes"] == ["TESSERA_FP8"]
    assert _replay_census(
        "route.census", record, card={"build": build}, model_dir=root) == []
    if alias in ("dual-context", "wrong-context"):
        contexts = scope["by_unit"]
        contexts["lm_head"] = contexts[owner] | {"residency": "streamed"}
        if alias == "wrong-context":
            contexts.pop(owner)
        binding["layer_config_json"] = _text(recipe)
        build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))
        raw = canonical_json_bytes(
            {"census": census, "layer_config_json": binding["layer_config_json"]}, where="fixture evidence")
        digest = hashlib.sha256(raw).hexdigest()
        _evidence_path(root, digest).write_bytes(raw)
        problems = _replay_census(
            "route.census", record | {"census_evidence_sha256": digest},
            card={"build": build}, model_dir=root)
        with pytest.raises(receipt.TesseraRouteReceiptError, match="output head.*context"):
            make(data)
        assert any("output head" in problem and "context" in problem for problem in problems)


@pytest.mark.parametrize("operation", ["fill", "replay"])
@pytest.mark.parametrize("head", ["lm_head", "language_model.lm_head"])
@pytest.mark.parametrize("source", ["lm_head.weight", "language_model.lm_head.weight"])
def test_glm_head_price_requires_head_owner(tmp_path, monkeypatch, operation, head, source):
    owner = "model.layers.0.self_attn.o_proj"
    data = fixture(tmp_path, monkeypatch, structure="dense", owner=owner)
    census, binding, build, root, _ = data
    config, manifest, recipe = (json.loads(binding[key]) for key in
                                ("config_json", "manifest_json", "layer_config_json"))
    config.update(architectures=["Glm5NextForConditionalGeneration"], model_type="glm5_next")
    config["quantization_config"]["config_groups"]["group_0"]["scheme"]["roles"] = [["lm_head", 128]]
    manifest["modules"][owner]["roles"][0].update(tensor=source, role="lm_head")
    for filename, payload in (("config.json", config), ("tessera_serving_manifest.json", manifest)):
        text = _text(payload)
        (root / filename).write_text(text)
        census["checkpoint_sidecars"][filename] = _sha(text)
    census["checkpoint_identity"] = checkpoint_identity(root)
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    recipe[head] = recipe.pop(owner)
    scope["by_unit"][head] = scope["by_unit"].pop(owner)
    binding["layer_config_json"] = _text(recipe)
    build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))
    if operation == "fill":
        with pytest.raises(receipt.TesseraRouteReceiptError, match="output head owner"):
            make(data)
    else:
        raw = canonical_json_bytes(
            {"census": census, "layer_config_json": binding["layer_config_json"]}, where="fixture evidence")
        digest = hashlib.sha256(raw).hexdigest()
        _evidence_path(root, digest).write_bytes(raw)
        problems = _replay_census(
            "route.census", {"passed": True, "census_evidence_sha256": digest},
            card={"build": build}, model_dir=root)
        assert any("output head owner" in problem for problem in problems)


def scoped_moe_fixture(tmp_path, monkeypatch):
    from prismaquant.tessera_serving_scope import ServingTarget, scope_provenance

    census, binding, build, root, _ = fixture(tmp_path, monkeypatch)
    target = ServingTarget(platform="sm_121", runtime_image=IMAGE,
                           execution_mode="eager", residency="resident")
    names = [f"model.layers.{layer}.feed_forward.experts.{expert}.{proj}"
             for layer in range(40) for expert in range(257)
             for proj in ("gate_proj", "up_proj", "down_proj")]
    assert len(names) == 30840
    scope = scope_provenance(target, dict.fromkeys(names, target.context("routed_moe")))
    config, manifest = json.loads(binding["config_json"]), json.loads(binding["manifest_json"])
    group = config["quantization_config"]["config_groups"]["group_0"]
    owners = [f"model.layers.{layer}.feed_forward.experts" for layer in range(40)]
    group["targets"], group["scheme"]["experts"] = owners, 257
    prototype = manifest["modules"][OWNER]
    roles = [role for role in prototype["roles"] if role["expert"] == 0]
    manifest["modules"] = {owner: {**prototype, "experts": 257, "roles": []} for owner in owners}
    for owner in owners:
        for expert in range(257):
            for role in roles:
                source = f"{owner}.{expert}.{role['role']}.weight"
                manifest["modules"][owner]["roles"].append({
                    **role, "tensor": source, "source_tensor": source, "expert": expert,
                    "source_slice": {**role["source_slice"], "expert": expert},
                })
    for phase, records in census["records"].items():
        observed = records.pop(OWNER + ".routed_experts")
        census["records"][phase] = {owner + ".routed_experts": observed for owner in owners}
        census["record_owner"][phase] = {owner + ".routed_experts": owner for owner in owners}
    allocation = dict.fromkeys(names, {"data_type": "tessera", "tessera_format": FORMAT})
    allocation["__prismaquant__"] = {"tessera_serving_scope": scope}
    binding["layer_config_json"] = _text(allocation)
    for doc, key, name in ((config, "config_json", "config.json"),
                           (manifest, "manifest_json", "tessera_serving_manifest.json")):
        binding[key] = _text(doc)
        (root / name).write_text(binding[key])
        census["checkpoint_sidecars"][name] = _sha(binding[key])
    build.update(_scope_fields(scope), layer_config_sha=_sha(binding["layer_config_json"]),
                 route_histogram={"schema": shipcard.ROUTE_HISTOGRAM_SCHEMA, "units_total": len(names),
                                  "route_status_counts": {"backed_with_serve_flag": len(names)},
                                  "activation_contracts": {}})
    census["checkpoint_identity"] = checkpoint_identity(root)
    return (census, binding, build, root, names), owners, observed


def test_09_open_scoped_moe(tmp_path, monkeypatch):
    data, owners, observed = scoped_moe_fixture(tmp_path, monkeypatch)
    _, _, build, root, names = data
    path = root / "shipcard.json"
    shipcard.open_shipcard(root, build=build, lane="tessera")
    _fill_scoped_card_slots(path, data, owners, observed)
    card = shipcard.load_shipcard(path)
    assert len(card["slots"]) == 8 and all(card["slots"].values())
    assert path.stat().st_size == 262144
    assert shipcard.verify(card, model_dir=root) == []

    record = card["slots"]["route.census"]
    evidence = json.loads(_evidence_path(root, record["census_evidence_sha256"]).read_bytes())
    allocation = json.loads(evidence["layer_config_json"])
    context = allocation["__prismaquant__"]["tessera_serving_scope"]["by_unit"][names[0]]
    context["runtime_image"] = context["runtime_image"][:-1] + "b"
    evidence["layer_config_json"] = _text(allocation)
    card["build"]["layer_config_sha"] = _sha(evidence["layer_config_json"])
    changed = canonical_json_bytes(evidence, where="changed scope evidence")
    digest = hashlib.sha256(changed).hexdigest()
    _evidence_path(root, digest).write_bytes(changed)
    record["census_evidence_sha256"] = digest
    problems = shipcard.verify(card, model_dir=root, required=["route.census"])
    assert any("serving scope differs" in problem for problem in problems)


@pytest.mark.parametrize("mutation,reason", [
    ("census", "evidence digest differs"),
    ("artifact", "artifact changed since"),
])
def test_compact_shipcard_rejects_changed_inputs(tmp_path, monkeypatch, mutation, reason):
    data = fixture(tmp_path, monkeypatch)
    _, _, build, root, _ = data
    shipcard.open_shipcard(root, build=build, lane="tessera")
    record = make(data)
    shipcard.fill_slot(root / "shipcard.json", "route.census", record)
    card = shipcard.load_shipcard(root / "shipcard.json")
    assert not _replay_census("route.census", record, card=card, model_dir=root)
    path = _evidence_path(root, record["census_evidence_sha256"])
    if mutation == "census":
        path.write_bytes(path.read_bytes().replace(b'"/model"', b'"/m0del"', 1))
    else:
        root = shutil.copytree(root, tmp_path / "different-checkpoint")
        (root / "model.safetensors").write_bytes(b"changed-weight-bytes")
        (root / "shipcard.json").unlink()
        (root / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME).unlink()
        shipcard.open_shipcard(root, build=build, lane="tessera")
    assert any(reason in problem for problem in shipcard.verify(card, model_dir=root, required=["route.census"]))


def test_one_observation_two_weight_sets(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    census, binding, build, root, _ = data
    first = shipcard.open_shipcard(root, build=build, lane="tessera")
    record = make(data)
    assert _replay_census(
        "route.census", record, card=first, model_dir=root) == []
    second = tmp_path / "different"
    second.mkdir()
    for name in ("config.json", "tessera_serving_manifest.json"):
        shutil.copyfile(root / name, second / name)
    (second / "model.safetensors").write_bytes(b"different checkpoint weights")
    another = shipcard.open_shipcard(second, build=build, lane="tessera")
    with pytest.raises(receipt.TesseraRouteReceiptError, match="weight_content_sha256"):
        make((census, binding, build, second, data[-1]))
    assert another["slots"]["route.census"] is None


@pytest.mark.parametrize("field", ["model_sha", "weight_content_sha256", "tessera_serving_manifest_sha256"])
def test_scoped_census_requires_each_digest(tmp_path, monkeypatch, field):
    data = fixture(tmp_path, monkeypatch)
    record = make(data)
    census, _, build, root, _ = data
    del census["checkpoint_identity"][field]
    with pytest.raises(receipt.TesseraRouteReceiptError, match=field):
        make(data)
    altered = _changed_census(data, record, census)
    problems = _replay_census(
        "route.census", altered, card={"build": build}, model_dir=root)
    assert any(field in problem for problem in problems)


def test_external_card_preserves_canonical_census_evidence(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    census, _, build, root, _ = data
    canonical = root / "shipcard.json"
    external = tmp_path / "draft.json"
    shipcard.open_shipcard(root, build=build, lane="tessera")
    first = make(data)
    shipcard.fill_slot(canonical, "route.census", first)
    shipcard.open_shipcard(root, build=build, lane="tessera", shipcard_path=external)
    census["checkpoint"] = "/other-mount/same-checkpoint"
    second = make(data)
    shipcard.fill_slot(external, "route.census", second)
    assert first["census_evidence_sha256"] != second["census_evidence_sha256"]
    assert first["model_sha"] == second["model_sha"]
    for path, record in ((canonical, first), (external, second)):
        assert not _replay_census(
            "route.census", record, card=shipcard.load_shipcard(path), model_dir=root)


def test_the_typed_launch_record_is_the_producers():
    """The census fixture types Tessera's launcher record; the producer emits it.

    Where Tessera's serving package is installed beside the tests (never from
    production), its resolver runs on the same pinned, present image, and its
    launcher export must declare the same reference the fixture declares.
    """
    runtime_image = pytest.importorskip("tessera.serving.runtime_image")
    launch = runtime_image.resolve(
        IMAGE, contract={"versions": {"default_serve_image": IMAGE}},
        inspector=lambda _: {"present": True, "repo_digests": [IMAGE], "local_id": "fixture"})
    assert launch == _launch(IMAGE)
    typed = {image_metadata.CENSUS_IMAGE_ENV: IMAGE,
             image_metadata.CENSUS_DECLARATION_ENV: json.dumps(_launch(IMAGE))}
    assert (image_metadata.declared_reference(IMAGE, env=runtime_image.container_env(launch))
            == image_metadata.declared_reference(IMAGE, env=typed))


@pytest.mark.parametrize("structure", ["dense", "routed_moe"])
def test_raw_v2_positive_retains_runtime_phase_owner_and_exact_price(tmp_path, monkeypatch, structure):
    data = fixture(tmp_path, monkeypatch, structure=structure)
    record = make(data)
    assert record["passed"] is True
    raw = _evidence_path(data[3], record["census_evidence_sha256"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == record["census_evidence_sha256"]
    assert json.loads(raw) == {"census": data[0], "layer_config_json": data[1]["layer_config_json"]}
    if structure == "routed_moe":
        assert record["served_decoders"] == ["torch_materialize_stock"]
        assert ":TRITON" in next(iter(data[0]["records"]["decode"].values()))["symbol"]
    assert _replay_census("route.census", record,
        card={"build": data[2]}, model_dir=data[3]) == []


@pytest.mark.parametrize("owner,operator,ceiling", [
    ("model.layers.0.self_attn.o_proj", None, 2), ("lm_head", None, 2),
    ("model.layers.0.self_attn.o_proj", "e4m3_per_row_unfloored_t2", 1),
])
def test_installed_v12_scoped_census_fill_and_replay(tmp_path, monkeypatch, owner, operator, ceiling):
    """Use the exact installed table, not a v10 stand-in, for the v2 policy."""
    loader = receipt._current_scoped_contract
    table, _formats = loader()
    assert table.schema == lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V12
    cell = next(c for c in table.cells
                if (c.id == "tessera_e4m3_k1_dense_sm121_decode" if operator is None else
                    c.platform == "sm_121" and c.structure == "dense" and c.activation_contract == operator
                    and c.runtime_exact_image_only))
    data = fixture(tmp_path, monkeypatch, structure="dense", owner=owner, image=cell.runtime_image, operator=operator)
    # A valid census must name this installed cell's published launches,
    # not the synthetic v10 fixture's torch_window stand-in.
    for phase, regime in (("decode", "decode"), ("prefill", "batch")):
        published = next(c for c in table.cells
                         if c.family == FAMILY and c.structure == "dense"
                         and c.regime == regime and c.runtime_image == cell.runtime_image
                         and c.activation_contract == cell.activation_contract and 1024 in c.rungs_q256)
        symbol, decoder = published.executes[0]
        for observation in data[0]["records"][phase].values():
            observation.update(symbol=symbol, decoder=decoder)
    # The fixture creates only artifact/census inputs. Restore the real
    # contract loader before exercising production fill and replay.
    monkeypatch.setattr(receipt, "_current_scoped_contract", loader)
    _check_census_tp_world(data, ceiling)


def _check_census_tp_world(data, ceiling):
    from tessera.serving.census import rank_census_record

    census, binding, build, root, _ = data
    recipe = json.loads(binding["layer_config_json"])
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    image = scope["target"]["runtime_image"]

    def world(size):
        return census | {
            "topology": {"observed_world_size": size, "requested_tensor_parallel_size": size},
            "ranks": [rank_census_record(rank=rank, world_size=size, node="fixture",
                        platform_token="sm_121", runtime_image=image, histogram={}, records=census["records"])
                      for rank in range(size)],
        }

    def bind(tp):
        scope["tp_degree"] = tp
        binding["layer_config_json"] = _text(recipe)
        build.update(layer_config_sha=_sha(binding["layer_config_json"]), **_scope_fields(scope))

    for tp in range(1, ceiling + 1):
        bind(tp)
        valid = world(tp)
        record = make((valid, *data[1:]))
        assert record["passed"] and record["served_routes"] == ["TESSERA_FP8"]
        assert _replay_census("route.census", record, card={"build": build}, model_dir=root) == []
    bad_worlds = [world(ceiling * 2), valid | {"ranks": valid["ranks"][:-1]}]
    if ceiling == 2:
        bad_worlds.extend([world(1), census, valid | {"ranks": valid["ranks"][:1] * 2}])
    for bad in bad_worlds:
        with pytest.raises(receipt.TesseraRouteReceiptError, match="census TP"):
            make((bad, *data[1:]))
        changed = _changed_census(data, record, bad)
        assert any("census TP" in problem for problem in _replay_census(
            "route.census", changed, card={"build": build}, model_dir=root))

    refused_tp = 2 * ceiling
    bind(refused_tp)
    reason = f"tp{refused_tp}_unattested"
    with pytest.raises(receipt.TesseraRouteReceiptError, match=reason):
        make((world(refused_tp), *data[1:]))
    raw = canonical_json_bytes({"census": world(refused_tp), "layer_config_json": binding["layer_config_json"]},
                               where="unattested TP receipt")
    digest = hashlib.sha256(raw).hexdigest()
    _evidence_path(root, digest).write_bytes(raw)
    problems = _replay_census("route.census", record | {"census_evidence_sha256": digest},
                     card={"build": build}, model_dir=root)
    assert any(reason in problem for problem in problems), problems


@pytest.mark.parametrize("operation", ["fill", "replay"])
@pytest.mark.parametrize("mutation", [
    "missing", "empty", "nonobject", "schema", "source", "env", "image",
    "record_missing", "record_nonobject", "record_schema", "refused", "refused_missing",
    "refused_nonbool", "resolved_reference", "repo_digests", "digests_missing",
    "digests_string", "digests_nonstring",
])
def test_runtime_declaration_refuses_at_fill_and_publication(tmp_path, monkeypatch, operation, mutation):
    data = fixture(tmp_path, monkeypatch, structure="dense")
    record = make(data)
    raw = data[0]
    declaration = raw["runtime_image_declaration"]
    launch = declaration["record"]
    other_image = IMAGE.replace("a" * 64, "b" * 64)
    if mutation == "missing": del raw["runtime_image_declaration"]
    elif mutation == "empty": raw["runtime_image_declaration"] = {}
    elif mutation == "nonobject": raw["runtime_image_declaration"] = []
    elif mutation == "schema": declaration["schema"] = "unsupported/99"
    elif mutation == "source": declaration["source"] = "operator_asserted"
    elif mutation == "env": declaration["env"] = []
    elif mutation == "image": declaration["image"] = other_image
    elif mutation == "record_missing": del declaration["record"]
    elif mutation == "record_nonobject": declaration["record"] = []
    elif mutation == "record_schema": launch["schema"] = "unsupported/99"
    elif mutation == "refused": launch["refused"] = True
    elif mutation == "refused_missing": del launch["refused"]
    elif mutation == "refused_nonbool": launch["refused"] = 0
    elif mutation == "resolved_reference": launch["resolved_reference"] = other_image
    elif mutation == "repo_digests": launch["repo_digests"] = [other_image]
    elif mutation == "digests_missing": del launch["repo_digests"]
    elif mutation == "digests_string": launch["repo_digests"] = IMAGE
    elif mutation == "digests_nonstring": launch["repo_digests"].append(None)
    if operation == "fill":
        with pytest.raises(receipt.TesseraRouteReceiptError, match="image.declaration"):
            make(data)
    else:
        record = _changed_census(data, record, raw)
        problems = _replay_census("route.census", record,
            card={"build": data[2]}, model_dir=data[3])
        assert problems and "image_declaration" in " ".join(problems)
    if mutation == "missing" and operation == "replay":
        assert "legacy" in " ".join(problems)


def test_runtime_declaration_replay_uses_carried_evidence_and_manifest_identity(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch, structure="dense")
    declaration = data[0]["runtime_image_declaration"]
    declaration["record"]["local_id"] = "another-daemon-config-digest"
    declaration["record"]["repo_digests"].append("mirror/runtime@sha256:" + "b" * 64)
    monkeypatch.setenv(image_metadata.CENSUS_IMAGE_ENV, "wrong-host-image")
    monkeypatch.setenv(image_metadata.CENSUS_DECLARATION_ENV, "not-json")
    record = make(data)
    assert record["passed"] is True
    assert _replay_census("route.census", record,
        card={"build": data[2]}, model_dir=data[3]) == []


@pytest.mark.parametrize("mutation", ["missing_image", "wrong_image", "wrong_mode", "compiled_disagrees",
    "wrong_residency", "wrong_platform", "missing_phase", "extra_phase", "missing_owner", "extra_owner",
    "forged_owner", "wrong_kind", "wrong_policy", "wrong_decoder", "wrong_symbol", "wrong_activation",
    "wrong_state", "missing_seal", "wrong_seal", "failed_verdict", "malformed_shape", "wrong_regime",
    "nonidentity_mapping"])
def test_raw_v2_refuses_unbound_or_contradictory_observations(tmp_path, monkeypatch, mutation):
    data = fixture(tmp_path, monkeypatch)
    raw = data[0]
    row = next(iter(raw["records"]["decode"].values()))
    if mutation == "missing_image": del raw["runtime"]["image"]
    elif mutation == "wrong_image": raw["runtime"]["image"] = IMAGE.replace("a" * 64, "b" * 64)
    elif mutation == "wrong_mode": raw["runtime"]["execution_mode"] = "compiled"
    elif mutation == "compiled_disagrees": raw["compiled"] = True
    elif mutation == "wrong_residency": raw["env"]["TESSERA_SERVE_MODE"] = "streamed"
    elif mutation == "wrong_platform": raw["device"]["capability"] = [9, 0]
    elif mutation == "missing_phase": del raw["records"]["prefill"]
    elif mutation == "extra_phase": raw["records"]["unknown"] = {}
    elif mutation == "missing_owner": raw["records"]["decode"] = {}
    elif mutation == "extra_owner": raw["records"]["decode"]["unexpected"] = deepcopy(row)
    elif mutation == "forged_owner": raw["record_owner"]["decode"][OWNER + ".routed_experts"] = "forged"
    elif mutation == "wrong_kind": row["kind"] = "fp8"
    elif mutation == "wrong_policy": row["policy"] = "TESSERA_FP8:streamed"
    elif mutation == "wrong_decoder": row["decoder"] = "unpublished"
    elif mutation == "wrong_symbol": row["symbol"] = "torch.mm"
    elif mutation == "wrong_activation": row["contract"] = "other"
    elif mutation == "wrong_state": row["state"] = "prepared"
    elif mutation == "missing_seal": del raw["checkpoint_sidecars"]
    elif mutation == "wrong_seal": raw["checkpoint_sidecars"]["config.json"] = "0" * 64
    elif mutation == "failed_verdict": raw["verdict"] = "REFUSED"
    elif mutation == "malformed_shape": row["shape"] = "1:128:128"
    elif mutation == "wrong_regime": row["shape"] = "M2:N128:K128"
    elif mutation == "nonidentity_mapping":
        raw["declared_name_mapping"] = {OWNER: "new_owner"}
        raw["declared_names_mapped_to_module_space"] = True
    with pytest.raises(receipt.TesseraRouteReceiptError): make(data)


@pytest.mark.parametrize("mutation", ["recipe", "target", "structure", "projection", "price_rung",
                                      "missing_build", "sidecar_on_disk"])
def test_independent_build_and_artifact_anchors_reject_rewritten_binding(tmp_path, monkeypatch, mutation):
    data = fixture(tmp_path, monkeypatch)
    census, binding, build, model_dir, units = data
    if mutation == "recipe": binding["layer_config_json"] += " "
    elif mutation == "target": build["tessera_serving_target"] = {}
    elif mutation in {"structure", "price_rung"}:
        recipe = json.loads(binding["layer_config_json"])
        if mutation == "structure": recipe["__prismaquant__"]["tessera_serving_scope"]["by_unit"][units[0]]["structure"] = "dense"
        else: recipe[units[0]] = {"data_type": "tessera", "tessera_format": "TESSERA_E4M3_K1_R1025"}
        binding["layer_config_json"] = _text(recipe)
        build["layer_config_sha"] = _sha(binding["layer_config_json"])
        build.update(_scope_fields(recipe["__prismaquant__"]["tessera_serving_scope"]))
    elif mutation == "projection":
        manifest = json.loads(binding["manifest_json"])
        manifest["modules"][OWNER]["roles"][0]["source_tensor"] = "forged.weight"
        binding["manifest_json"] = _text(manifest)
        census["checkpoint_sidecars"]["tessera_serving_manifest.json"] = _sha(binding["manifest_json"])
        (model_dir / "tessera_serving_manifest.json").write_text(binding["manifest_json"])
    elif mutation == "missing_build": build.clear()
    elif mutation == "sidecar_on_disk": (model_dir / "config.json").write_text("{}")
    with pytest.raises(receipt.TesseraRouteReceiptError): make(data)


def test_offline_replay_rejects_edited_scope_raw_record_and_stale_verdict(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    record = make(data)
    data[0]["runtime"]["image"] = "example/other@sha256:" + "b" * 64
    changed = _changed_census(data, record, data[0])
    problems = _replay_census("route.census", changed,
        card={"build": data[2]}, model_dir=data[3])
    assert any("runtime image/execution disagrees" in problem for problem in problems)
    record["scoped_verdict_sha256"] = "0" * 64
    problems = _replay_census("route.census", record,
        card={"build": data[2]}, model_dir=data[3])
    assert any("verdict differs" in problem for problem in problems)


def test_dense_undeclared_materialized_fallback_is_not_moe_permission(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch, structure="dense")
    for rows in data[0]["records"].values(): next(iter(rows.values()))["decoder"] = "torch_materialize_stock"
    with pytest.raises(receipt.TesseraRouteReceiptError): make(data)


def test_legacy_flat_parser_never_discards_explicit_runtime_context():
    with pytest.raises(receipt.TesseraRouteReceiptError, match="scope|runtime"):
        receipt.parse_route_records([{"route": "TESSERA_FP8", "decoder": "torch_window",
                                      "runtime_image": IMAGE, "execution_mode": "eager"}])


def test_scoped_shipcard_refuses_a_legacy_flat_census_without_changes(tmp_path, monkeypatch):
    _, binding, build, model_dir, _ = fixture(tmp_path, monkeypatch)
    records = [{"route": "TESSERA_FP8", "decoder": "native"}]
    before = deepcopy((records, binding, build))
    files = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(receipt.TesseraRouteReceiptError) as error:
        tessera_shipcard.make_route_census_record(make_record=make_record, tool="test", model_sha="fixture",
            route_records=records, build=build, model_dir=model_dir)
    assert str(error.value) == "scoped artifact cannot fill route.census from an unbound legacy flat list"
    assert (records, binding, build) == before
    assert {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files


def test_scoped_card_cannot_replay_flat_legacy_receipt(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    # A historical flat receipt: filled where no current scoped table existed
    # to refuse it (fill applies the same rule as verify, #214), then carried
    # onto a scoped card.
    with monkeypatch.context() as historical:
        def absent():
            raise ModuleNotFoundError("No module named 'tessera'", name="tessera")
        historical.setattr(receipt, "_current_scoped_contract", absent)
        legacy = tessera_shipcard.make_route_census_record(make_record=make_record, tool="legacy", model_sha="fixture",
            priced_routes=["TESSERA_FP8"], route_records=[{"route": "TESSERA_FP8", "decoder": "native"}],
            substitute_decoders=["fallback"])
        old_build = {"tessera_serving_scope": {}}
        with pytest.raises(receipt.TesseraRouteReceiptError, match="embedded Tessera serving scope"):
            tessera_shipcard.make_route_census_record(make_record=make_record, tool="legacy", model_sha="fixture", build=old_build,
                priced_routes=["TESSERA_FP8"], route_records=[{"route": "TESSERA_FP8", "decoder": "native"}],
                substitute_decoders=["fallback"])
        assert "embedded Tessera serving scope" in _replay_census(
            "route.census", legacy, card={"build": old_build})[0]
    assert _replay_census("route.census", legacy, card={"build": data[2]})
    # Filling that same flat list where the scoped table IS current refuses
    # by name, before any card sees it.
    with pytest.raises(receipt.TesseraRouteReceiptError, match="cannot attest an unbound legacy flat census"):
        tessera_shipcard.make_route_census_record(make_record=make_record, tool="legacy", model_sha="fixture",
            priced_routes=["TESSERA_FP8"], route_records=[{"route": "TESSERA_FP8", "decoder": "native"}],
            substitute_decoders=["fallback"])


def test_scoped_verification_requires_independent_artifact_files(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    record = make(data)
    assert tessera_shipcard.verify_route_census_record(
        "route.census", record, card={"build": data[2]}, model_dir=data[3],
    ) == ["route.census: scoped census requires an open checkpoint snapshot and a valid evidence digest"]


def test_missing_packaged_contract_is_typed_refusal(tmp_path, monkeypatch):
    data = fixture(tmp_path, monkeypatch)
    def unavailable():
        raise ModuleNotFoundError("no packaged Tessera")
    monkeypatch.setattr(receipt, "_current_scoped_contract", unavailable)
    with pytest.raises(receipt.TesseraRouteReceiptError, match="packaged Tessera"):
        make(data)


@pytest.mark.parametrize("missing_recipe", [False, True])
def test_cli_retains_full_v2_and_replays_against_card_and_model(tmp_path, monkeypatch, missing_recipe):
    from prismaquant.shipcard_cli import main
    data = fixture(tmp_path, monkeypatch)
    census, binding, build, model_dir, _units = data
    card_path = model_dir / "shipcard.json"
    shipcard.write_shipcard(card_path, shipcard.build_shipcard(model_dir, build=build, lane="tessera"))
    census_path = tmp_path / "census.json"
    census_path.write_text(_text(census))
    recipe_path = tmp_path / "layer_config.json"
    recipe_path.write_text(binding["layer_config_json"])
    args = ["fill-route-census", str(card_path), "--census", str(census_path), "--model-dir", str(model_dir)]
    if not missing_recipe:
        args += ["--layer-config", str(recipe_path)]
    assert main(args) == (2 if missing_recipe else 0)
    card = shipcard.load_shipcard(card_path)
    if missing_recipe:
        assert card["slots"]["route.census"] is None
    else:
        assert card["slots"]["route.census"]["census_evidence_sha256"]
        assert not [p for p in shipcard.verify(card, model_dir=model_dir) if p.startswith("route.census:")]
        card["build"]["layer_config_sha"] = "0" * 64
        assert any(p.startswith("route.census:") for p in shipcard.verify(card, model_dir=model_dir))


@pytest.mark.parametrize("defect", ["weight digest", "symlink", "default symlink"])
def test_scoped_census_fill_reads_weights_and_requires_real_root(tmp_path, monkeypatch, capsys, defect):
    from prismaquant.shipcard_cli import main

    census, binding, build, root, _ = fixture(tmp_path, monkeypatch)
    card = shipcard.open_shipcard(root, build=build, lane="tessera")
    card_path = root / "shipcard.json"
    census_path, recipe_path = tmp_path / "census.json", tmp_path / "layer_config.json"
    census_path.write_text(_text(census))
    recipe_path.write_text(binding["layer_config_json"])
    model_dir = root
    if defect == "weight digest":
        path = root / shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME
        manifest = json.loads(path.read_bytes())
        manifest["files"]["model.safetensors"]["sha256"] = "f" * 64
        path.write_text(_text(manifest))
        assert card["weight_stat_attestation"] == shipcard.weight_stat_attestation(root)
        reason = "weight content differs from the immutable export manifest"
    else:
        model_dir = tmp_path / "alias"
        model_dir.symlink_to(root, target_is_directory=True)
        reason = "artifact root must be a real directory"
    if defect == "default symlink":
        card_path = model_dir / card_path.name
    options = [] if defect == "default symlink" else ["--model-dir", str(model_dir)]
    assert main(["fill-route-census", str(card_path), "--census", str(census_path),
                 "--layer-config", str(recipe_path), *options]) == 2
    assert reason in capsys.readouterr().err
    assert shipcard.load_shipcard(card_path)["slots"]["route.census"] is None


def test_duplicate_json_keys_do_not_replace_price_units():
    with pytest.raises(receipt.TesseraRouteReceiptError, match="duplicate"):
        receipt.parse_census_json('{"unit": "BF16", "unit": "BF16"}', where="fixture")


def test_unknown_raw_schema_and_legacy_table_are_not_v5_evidence(tmp_path, monkeypatch):
    from dataclasses import replace
    data = fixture(tmp_path, monkeypatch)
    data[0]["schema"] = "tessera.serving.route_census/unknown"
    with pytest.raises(receipt.TesseraRouteReceiptError, match="schema"):
        make(data)
    data[0]["schema"] = receipt.SCOPED_CENSUS_SCHEMA
    table, formats = receipt._current_scoped_contract()
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (replace(table, schema=lane.LANE_ELIGIBILITY_SCHEMA_TESSERA_V4), formats))
    with pytest.raises(receipt.TesseraRouteReceiptError, match="v5|legacy"):
        make(data)


def test_member_dimensions_cannot_attest_executed_shape_predicates(tmp_path, monkeypatch):
    from dataclasses import replace
    data = fixture(tmp_path, monkeypatch, structure="dense")
    table, formats = receipt._current_scoped_contract()
    cells = tuple(replace(cell, predicates=(("out_features", "equals", 128),)) for cell in table.cells)
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (replace(table, cells=cells), formats))
    with pytest.raises(receipt.TesseraRouteReceiptError, match="predicate|executed"):
        make(data)


@pytest.mark.parametrize("structure,combined", [("routed_moe", False), ("routed_moe", True), ("dense", False)])
def test_compiled_scope_needs_single_attributable_moe_launch(tmp_path, monkeypatch, structure, combined):
    from dataclasses import replace
    data = fixture(tmp_path, monkeypatch, structure=structure)
    raw, binding, build, _model_dir, _units = data
    recipe = json.loads(binding["layer_config_json"])
    scope = recipe["__prismaquant__"]["tessera_serving_scope"]
    scope["target"]["execution_mode"] = "compiled"
    for context in scope["by_unit"].values(): context["execution_mode"] = "compiled"
    build.update(_scope_fields(scope))
    binding["layer_config_json"] = _text(recipe)
    build["layer_config_sha"] = _sha(binding["layer_config_json"])
    raw["runtime"]["execution_mode"], raw["compiled"] = "compiled", True
    for rows in raw["records"].values():
        for row in rows.values():
            row["shape"] = "M*:N128:K128"
            if combined: row["symbol"] = "torch.bmm+vllm.fused_moe.modular_kernel:TRITON"
    table, formats = receipt._current_scoped_contract()
    cells = tuple(replace(cell, execution_modes=("eager", "compiled")) for cell in table.cells)
    monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (replace(table, cells=cells), formats))
    if structure == "dense" or combined:
        with pytest.raises(receipt.TesseraRouteReceiptError): make(data)
    else:
        record = make(data)
        assert record["passed"] is True
        assert not _replay_census(
            "route.census", record, card={"build": build}, model_dir=data[3])


@pytest.mark.parametrize("assigned_t2,served_t2", [(True, True), (True, False), (False, True)])
def test_census_binds_activation_while_wire_is_identical(tmp_path, monkeypatch, assigned_t2, served_t2):
    from dataclasses import replace
    from prismaquant.activation_operators import FP8_T2

    data = fixture(tmp_path, monkeypatch, structure="dense")
    census, binding, build, model, units = data
    weight = model / "model.safetensors"
    wire_sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    if assigned_t2:
        assignment = json.loads(binding["layer_config_json"])
        for unit in units:
            assignment[unit]["activation_contract"] = FP8_T2
        binding["layer_config_json"] = _text(assignment)
        build["layer_config_sha"] = _sha(binding["layer_config_json"])
    if served_t2:
        config = json.loads(binding["config_json"])
        quant = config["quantization_config"]
        quant["quant_method"] = "tessera_activation_v1"
        quant["config_groups"]["group_0"]["scheme"]["activation_contract"] = FP8_T2
        manifest = json.loads(binding["manifest_json"])
        next(iter(manifest["modules"].values()))["activation_contract"] = FP8_T2
        for key, doc, path in (("config_json", config, "config.json"),
                               ("manifest_json", manifest, "tessera_serving_manifest.json")):
            binding[key] = _text(doc)
            (model / path).write_text(binding[key])
            census["checkpoint_sidecars"][path] = _sha(binding[key])
        for rows in census["records"].values():
            next(iter(rows.values()))["contract"] = FP8_T2
        census["checkpoint_identity"] = checkpoint_identity(model)
        table, formats = receipt._current_scoped_contract()
        scoped = replace(table, cells=tuple(replace(cell, activation_contract=FP8_T2) for cell in table.cells))
        monkeypatch.setattr(receipt, "_current_scoped_contract", lambda: (scoped, formats))
    assert hashlib.sha256(weight.read_bytes()).hexdigest() == wire_sha
    if assigned_t2 == served_t2:
        record = make(data)
        assert record["passed"]
        assert not _replay_census(
            "route.census", record, card={"build": build}, model_dir=model)
    else:
        with pytest.raises(receipt.TesseraRouteReceiptError, match="written activation_contract"):
            make(data)


@pytest.mark.parametrize("suffix", [b"", b"\n"])
def test_route_gates_read_only_the_exact_pinned_contract_bytes(tmp_path, monkeypatch, suffix):
    """#6080: route.census and route.trace refuse contract bytes the serving pin does not bind."""
    from prismaquant import tessera_route_trace_gate as gate
    from prismaquant import tessera_runtime_contract as runtime
    from prismaquant.tessera_serving_pin_core import TesseraServingRuntimePinError

    loader = receipt._current_scoped_contract
    data = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(receipt, "_current_scoped_contract", loader)
    copy = tmp_path / "installed_runtime_contract.json"
    copy.write_bytes(runtime.contract_path().read_bytes() + suffix)
    monkeypatch.setattr(runtime, "contract_path", lambda: copy)
    if not suffix:
        assert loader()[0].schema in lane.SCOPED_LANE_SCHEMAS and gate.load_trace_contract()[0]
        return
    for read in (loader, gate.load_trace_contract):
        with pytest.raises(TesseraServingRuntimePinError, match="is not the pinned Tessera"):
            read()
    with pytest.raises(receipt.TesseraRouteReceiptError, match="is not the pinned Tessera"):
        make(data)
