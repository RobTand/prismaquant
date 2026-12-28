"""Verify federated PACT catalog revision trees before Hub publication."""
from __future__ import annotations

from .contract_checks import exact_json_equals
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .federated_release_contracts import (
    SHIPCARD_FEDERATED_SLOT_NAME, shipcard_pool_attribution, validate_model_card_pool_attribution,
)
from .pact_campaign_report import authenticate_catalog_recipe
from .pact_checkpoint_catalog import (
    CHECK, INDEX, LICENSE_FILE, LOADER_FILES, REVISION_README, SENSITIVITY, SERVING, SHIPCARD,
    WEIGHT_INDEX, CheckpointCatalog, _collect_revision_trees, campaign_publisher, require, revision_shipcard,
)
from .pact_checkpoint_files import checked_tensor_header, loader_json
from .pact_checkpoint_reuse import revision_reuse


def verify_catalog_shards(root, catalog, recipe, files):
    """Check every shard header once, including shards outside the native tiers."""
    shards = CHECK.mapping(recipe.get("shards"), where="serving shards")
    require(shards.keys() == catalog.shards.keys(), "serving shard roster differs")
    for name, pin in catalog.shards.items():
        require(name.endswith(".safetensors") and files.get(name) == pin, f"catalog shard differs at {name}")
        header, offset, size = checked_tensor_header(root / name)
        row = shards[name]
        require(sorted(header.keys() - {"__metadata__"}) == row.get("tensors") and row["tensors"]
                and size == pin["bytes"] and size - offset == row.get("payload_bytes"),
                f"catalog shard layout differs at {name}")


def _verify_package_spec(spec, catalog, recipe, choices):
    raw = spec.read_bytes()
    doc = catalog.index
    require(bytes_sha256hex(raw) == doc.get("package_sha256"), "package spec differs")
    plan = loader_json(raw)
    require(plan.get("flagship") == doc["flagship"] and plan.get("repo_id") == doc["repo_id"],
            "package identity differs from spec")
    campaign_publisher(plan, catalog.publisher)
    if "variants" in plan:
        authenticate_catalog_recipe(spec, catalog, recipe)
        return
    tiers = CHECK.mapping(plan.get("tiers"), where="package spec tiers")
    require(tiers.keys() == choices.keys(), "package tiers differ from spec")
    for name, choice in choices.items():
        tier = tiers[name]
        require(all(exact_json_equals(tier.get(k), doc["tiers"][name].get(k))
                    for k in ("edition", "budget_bytes", "vision", "mtp", "release"))
                and exact_json_equals(tier.get("files"), catalog.selected_files(choice)),
                f"selected tier or files differ from spec at {name}")


def _verify_federated_catalog_revisions(roots, frozen, revisions, spec, reuse, shipcard, stored_blobs, publisher=None):
    def read(revision, path):
        if frozen:
            return frozen[revision][path]["read_bytes"]()
        return (roots[revision] / path).read_bytes()

    retired = "retired frame catalogs cannot authenticate published revisions"
    require("main" in revisions and SHIPCARD in revisions["main"], retired)
    main_card = revision_shipcard(read("main", SHIPCARD), roots["main"], shipcard, frozen_files=frozen.get("main"))
    require(SHIPCARD_FEDERATED_SLOT_NAME in main_card["slots"] and stored_blobs is None, retired)
    catalog = CheckpointCatalog(read("catalog", INDEX), read("catalog", SENSITIVITY), publisher=publisher)
    doc = catalog.index
    attr = shipcard_pool_attribution(main_card, catalog.attribution)
    require(attr.publisher_hf_namespace == catalog.publisher.hf_namespace, "wrong pool publisher")
    require(doc.get("catalog_revision") == "catalog" and doc.get("repo_id"), "missing publication identity")
    recipe = catalog._serving_recipe(read("catalog", SERVING))
    files = catalog.shards | catalog.table["assets"]
    inventory = revisions["catalog"]
    require(inventory.keys() - {REVISION_README, LICENSE_FILE} == files.keys() | {INDEX, SENSITIVITY, SERVING}
            and all(exact_json_equals(inventory.get(path), pin) for path, pin in files.items()),
            "catalog file roster or identity differs")
    verify_catalog_shards(roots["catalog"], catalog, recipe, inventory)
    choices, native = {}, {}
    for name, tier in doc["tiers"].items():
        choice = choices[name] = catalog.select(tier["budget_bytes"], tier["edition"], vision=tier["vision"],
                                               mtp=tier["mtp"], release=tier.get("release"))
        require(name not in ("main", "catalog") and catalog._tier_matches_choice(name, choice),
                f"tier differs from selected choice at {name}")
        if tier["native_revision"]:
            native[name] = choice
    require(doc.get("flagship") in native, "missing native flagship")
    native["main"] = native[doc["flagship"]]
    require(revisions.keys() == native.keys() | {"catalog"}, "published revisions differ from catalog")
    if spec is not None:
        _verify_package_spec(spec, catalog, recipe, choices)
    for name, choice in native.items():
        files = revisions[name]
        selected = catalog.selected_files(choice)
        metadata = catalog.revision_metadata(name, choice, attribution=attr)
        required = selected.keys() | metadata.keys() | set(LOADER_FILES) | {SHIPCARD}
        if name == "main":
            required.update((INDEX, SENSITIVITY))
            for path in (INDEX, SENSITIVITY):
                require(files.get(path) == inventory[path], f"main differs from catalog at {path}")
        require(files.keys() == required and all(exact_json_equals(files[path], pin) for path, pin in selected.items()),
                f"selected file roster or identity differs at {name}")
        mapping = loader_json(read(name, WEIGHT_INDEX)).get("weight_map")
        tensors = [(key, shard) for shard in choice.shards for key in recipe["shards"][shard]["tensors"]]
        require(len(dict(tensors)) == len(tensors) and mapping == dict(tensors), f"weight map differs at {name}")
        card = main_card
        if name != "main":
            card = revision_shipcard(read(name, SHIPCARD), roots[name], shipcard, frozen_files=frozen.get(name))
            shipcard_pool_attribution(card, attr)
        build = card["build"]
        require(build.get("revision") == name and build.get("files_sha256") == codec.sha256(
            {path: pin for path, pin in files.items() if path != SHIPCARD}), f"shipcard build differs at {name}")
        for path, expected in metadata.items():
            require(read(name, path) == expected, f"revision metadata differs at {name}/{path}")
    if REVISION_README in inventory:
        validate_model_card_pool_attribution(read("catalog", REVISION_README).decode(), attr)
    expected = revision_reuse(revisions, recipe["shards"], doc.get("release_ladders", {}))
    require(exact_json_equals(reuse, expected), "package reuse record differs")


def verify_federated_revision_trees(
    output, *, spec=None, shipcard=None, freeze_revision=None, stored_blobs=None, publisher=None,
):
    """Compare the upload plan and authenticate a federated catalog package."""
    roots, frozen, revisions, receipt = _collect_revision_trees(output, freeze_revision=freeze_revision)
    _verify_federated_catalog_revisions(
        roots, frozen, revisions, spec, receipt.get("reuse"), shipcard, stored_blobs, publisher,
    )
    return revisions
