"""Replay small CPU campaigns with one worker, one thread and a 4 GiB memory budget."""
from dataclasses import asdict
from struct import pack

import pytest

from prismaquant import pact_campaign_package as package, pact_campaign_report as report
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from prismaquant.pact_campaign_roles import block_format_key
from prismaquant.pact_checkpoint_catalog import INDEX, SENSITIVITY, SERVING, verify_revision_trees
from prismaquant.pact_checkpoint_files import tensor_parts, verify_catalog_shards
from prismaquant.pact_v2_binder import BlockOption, OperatorUse
from tests import test_pact_checkpoint_catalog as fixture
from tests.pact_v2_fixtures import BF, D, census_row, one_block, op_row, receipt_fixture


def _campaign(root, monkeypatch, *, sidecars=False, **kwargs):
    if sidecars:
        monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_vocab_capable", lambda: True)
        monkeypatch.setattr("prismaquant.pact_campaign_roles._tessera_qwen4_mtp_wires_capable", lambda: True)
        monkeypatch.setattr("prismaquant.pact_campaign_roles._selective_embedding_owners",
                            lambda: {"Qwen4MoeForConditionalGeneration": "language_model.model.embed_tokens"})
        kwargs.update(embed_format=fixture.FORMATS[0], mtp_wire_format=fixture.FORMATS[1], mtp_residency=True)
    return fixture._make_campaign(root, monkeypatch, **kwargs)


@pytest.mark.parametrize("change", ["flagship", "tokenizer.json", "chat_template.jinja", "processor_config.json",
                                    "extra", "size"])
def test_original_spec_refuses_a_different_publication(tmp_path, monkeypatch, change):
    spec = _campaign(tmp_path, monkeypatch)
    original = tmp_path / "original.json"
    original.write_bytes(codec.encoded(spec))
    if change == "flagship":
        spec["flagship"] = "blackwell-max-vl"
    elif change == "extra":
        spec["assets"]["extra.txt"] = write(tmp_path, "extra.txt", b"added")
    elif change == "size":
        other = campaign_json(original.read_bytes())
        other["assets"]["tokenizer.json"]["byte_count"] += 1
        original.write_bytes(codec.encoded(other))
    else:
        data = (tmp_path / change).read_bytes()
        spec["assets"][change] = write(tmp_path, "replacement", data + b" ")
    root = fixture._package(tmp_path, spec)
    verify_revision_trees(root, spec=tmp_path / "hf.json")
    with pytest.raises(ValueError, match="flagship" if change == "flagship" else "asset"):
        verify_revision_trees(root, spec=original)


@pytest.mark.parametrize("change", ["scale", "role", "embedding"])
def test_verify_refuses_resealed_physical_frames(tmp_path, monkeypatch, change):
    spec = _campaign(tmp_path, monkeypatch, sidecars=change == "embedding")
    publish = package._publish_revisions

    def replace(path, data):
        path.chmod(0o644)
        path.write_bytes(data)
        return bytes_sha256hex(data)

    def republish(output, root, catalog, recipe, *args):
        recipe = fixture._json(root / SERVING)
        prefix = "embed-tokens-" if change == "embedding" else "lm-head-tessera_e2m1"
        name, = [s for s in catalog.shards if s.startswith(prefix)]
        row = recipe["shards"][name]
        (owner, module), = row["modules"].items()
        tensor = owner + (".trellis_input_global_scale" if change == "scale" else ".wire_bytes")
        _, (_, begin, end) = tensor_parts(root, {tensor: name}, [tensor], {})[tensor]
        data = bytearray((root / name).read_bytes())
        if change == "scale":
            module["input_global_scale"] = 2.0
            data[begin:end] = pack("<f", 2.)
        else:
            data[end - 1] ^= 1
            if change == "role":
                module["roles"][0]["cached_blob_sha256"] = bytes_sha256hex(data[end - 2:end])
        catalog.shards[name]["sha256"] = replace(root / name, bytes(data))
        catalog.index.update(priced_frames_sha256=verify_catalog_shards(root, recipe, catalog),
                             sensitivity_sha256=replace(root / SENSITIVITY, codec.encoded(catalog.table)),
                             serving_sha256=replace(root / SERVING, codec.encoded(recipe)))
        replace(root / INDEX, codec.encoded(catalog.index))
        publish(output, root, catalog, recipe, *args)

    monkeypatch.setattr(package, "_publish_revisions", republish)
    root = fixture._package(tmp_path, spec)
    verify_revision_trees(root)
    with pytest.raises(ValueError, match="sidecar" if change == "embedding" else "frame"):
        verify_revision_trees(root, spec=tmp_path / "hf.json")


@pytest.mark.parametrize("head", ["variable", "fixed", "tied"])
def test_disk_rate_counts_each_planned_frame_once(tmp_path, monkeypatch, head):
    def put(root, name, raw):
        if name == "plan.json":
            doc = campaign_json(raw)
            doc["unquantizable_unique_params"] = doc["total_unique_params"] - doc["quantizable_params"]
            raw = codec.encoded(doc)
        return write(root, name, raw)

    monkeypatch.setattr(fixture, "write", put)
    spec = _campaign(tmp_path, monkeypatch, sidecars=head != "tied", fixed_head=head == "fixed", tied=head == "tied")
    refs = spec["variants"]
    plan = fixture._json(tmp_path / "plan.json")
    arm = fixture._json(tmp_path / "arm-0" / package.MANIFEST)["modules"]
    body = arm[fixture.BODY]["container_bytes"]
    output = arm[fixture.HEAD]["container_bytes"] if head != "tied" else 0
    disk = sum(m["container_bytes"] for m in arm.values()) + 8 + 10 + 14 + 4
    summary = read_pin(tmp_path, refs["blackwell"]["summary"])["tracks"]["blackwell"]
    replay = report.compare_variant_frontiers(refs, tmp_path)["variants"]["blackwell"]
    for track in (summary, replay):
        row = track["cases"]["full"]["pareto_curve"][0]
        assert row["wire_bytes"] == body + output
        assert row["payload_bpp"] == 8 * (body + (output if head == "variable" else 0)) / plan["quantizable_params"]
        assert row["total_disk_bytes"] == disk
        assert row["whole_model_disk_bpp"] == 8 * disk / plan["total_unique_params"]
        assert row["whole_model_resident_bpp"] == 8 * row["resident_by_rank"][0] / plan["total_unique_params"]
    if head == "fixed":
        root = fixture._package(tmp_path, spec)
        verify_revision_trees(root, spec=tmp_path / "hf.json")


@pytest.mark.parametrize("changed", ["b2.json", "wires.json"])
def test_replay_preserves_both_sampling_manifests_with_a_separate_text_gate(tmp_path, monkeypatch, changed):
    fit, held, text = (write(tmp_path, k, k.encode()) for k in ("fit", "held", "text"))

    def receipt(root):
        doc = receipt_fixture(root)
        doc["evidence"].update(fit_trace=fit, gate_trace=held, gate_ids=text)
        return doc

    def put(root, name, raw):
        if name in ("b2.json", "wires.json"):
            raw = codec.encoded(campaign_json(raw) | dict(fit_trace_sha256=fit["sha256"], gate_trace_sha256=held["sha256"]))
        return write(root, name, raw)

    monkeypatch.setattr(fixture, "receipt_fixture", receipt)
    monkeypatch.setattr(fixture, "write", put)
    refs = _campaign(tmp_path, monkeypatch)["variants"]["blackwell"]
    report.catalog_frontier(tmp_path, refs)
    prices = read_pin(tmp_path, refs["prices"])
    altered = fixture._json(tmp_path / changed) | {"gate_trace_sha256": text["sha256"]}
    ref = write(tmp_path, "changed", codec.encoded(altered))
    prices["inputs"].update(dict(sensitivity=[ref]) if changed == "b2.json" else dict(catalog=ref))
    with pytest.raises(ValueError, match="trace"):
        report.report_campaign(dict(prices=write(tmp_path / "blackwell", "other", codec.encoded(prices)),
                                    solved=report.file_ref(tmp_path / "blackwell/stage3_frontier_summary.json"),
                                    track="blackwell", summary_schema="fixture"), tmp_path / "blackwell", tmp_path / "other")


def test_adaptive_replay_keeps_fixed_formats_and_the_full_acquisition_domain():
    measured, fixed, pending = (BF + f"_R{q}" for q in (512, 768, 1024))
    inputs = dict(continuous=dict(adaptive={}), allowed_formats=[pending, fixed, measured], platform_tier="a16")
    prices = dict(inputs=inputs, allowed_formats=[fixed, measured], adaptive_formats={"m": [measured]})
    realized = {measured, fixed}
    assert report._verified_variant_formats(prices | dict(inputs=dict(continuous=inputs["continuous"],
                                                                      allowed_formats=inputs["allowed_formats"])),
                                            realized) == [fixed, measured]
    assert report._verified_variant_formats(prices | dict(platform_tier="a16"), realized) == [fixed, measured]
    assert inputs["allowed_formats"] == [pending, fixed, measured]
    with pytest.raises(ValueError, match="tier"):
        report._verified_variant_formats(prices, realized)


@pytest.mark.parametrize("private", [80, 120])
def test_mixed_shard_owns_its_private_bytes_and_shares_the_lut(tmp_path, private):
    low, high = BF + "_R1024", BF + "_R1088"
    anchor, other = low + "/m", low + "/n"
    assignment = {"gate": low, "up": high}
    tag = block_format_key(assignment)
    receipt = receipt_fixture(tmp_path)
    receipt["scope"]["operators"] = {anchor: op_row(BF, "m", list(assignment), [1024, 1024]),
                                     other: op_row(BF, "n", ["n"], [1024])}
    receipt["resident_inventory"] = [
        census_row(0, "floor", 10, [("stock", "fixed", "weight")]),
        census_row(0, "weights", 100, [(anchor, "m", "words")]),
        census_row(0, "lut", 7, [(anchor, "m", "lut"), (other, "n", "lut")]),
        census_row(0, "second", 40, [(other, "n", "words")])]
    option = BlockOption(assignment, 0, 1, {D: 1}, (OperatorUse(anchor, "m", tuple(assignment)),),
                         (private + 7,), (0,), (0,), time_source="lane_additive_fused_v1")
    schedule = one_block(tmp_path, receipt, option).schedule
    prices = dict(input_directory=str(tmp_path), inputs=dict(receipt=write(tmp_path, "receipt", codec.encoded(receipt))),
                  stock=[["stock", "fixed"]], schedule=write(tmp_path, "schedule", codec.encoded(asdict(schedule))),
                  frames={tag + "/m": dict(reference_operators=[anchor], resident_by_rank=[private + 7]),
                          anchor: {}, other: {}})
    rows = report._resident_backings(prices, tmp_path / "prices", {("m", tag): "mixed", ("m", low): "base",
                                                                   ("n", low): "second"})
    for selected, expected in [({"base"}, 117), ({"mixed"}, private + 17), ({"mixed", "second"}, private + 57)]:
        assert sum(size for shards, size in rows if not shards or selected.intersection(shards)) == expected
