"""Check reports against the Python results recorded at 2684635df.

Each digest covers the ordered verdicts, refusal messages and explicit defer
markers for one seeded sweep. A defer must now raise ReportDeclined.
"""
import dataclasses
import hashlib
import copy
import json
import random
from pathlib import Path

import pytest

from prismaquant import full_engine_resource_report as consumer
from prismaquant import resource_report_rs as bridge
from prismaquant.measured_runtime_prices import RuntimePriceError
from prismaquant.full_engine_resource_report import DOMAINS
from tests.full_engine_report_fixtures import CLOSED_STEPS, NON_STEP_ROWS, closed_report, stepped, supplied, written

BASELINES = {
    "test_every_fixture_reads_and_consumes_identically[closed]": "e44cb4bd9517c22576a32f36a7a3204ce645c6866ccb14b476633fda3b2ec223",
    "test_every_fixture_reads_and_consumes_identically[closed_row]": "a4afcf0d89101db265a9d002de48ec2eab8eb881ff69c0383c56d71128037952",
    "test_every_fixture_reads_and_consumes_identically[closed_steps]": "37c266684481e829f1d116450c30f77ea57308234d84126b451ed6815b3cb0c3",
    "test_every_fixture_reads_and_consumes_identically[rank0]": "48bd82f03ce93caa0c325037f21ea4b67c87575bf2e1b1d8fb17c8b517a209d2",
    "test_every_fixture_reads_and_consumes_identically[rank1]": "816b5ebb9b81c56de784363192a5410c825220449807a7a046f85556525862b0",
    "test_every_fixture_reads_and_consumes_identically[startup]": "85c10252a7c7d120efb920a44b9dc566dbdb579445cde72d21c8e7148d90f541",
    "test_every_fixture_reads_and_consumes_identically[startup_v2]": "dbaca96df99fda8b4affc15b2639aa5f7ae4a748b56e0b3bbfade77d1d19ace9",
    "test_every_fixture_reads_and_consumes_identically[stepped]": "b1c28a4133e4d5da513ef3b60d8f82fd0b9b13ce2fdff898cf8be1362a513d9b",
    "test_every_fixture_reads_and_consumes_identically[supplied]": "d6197eb4fb95c596c983c7ac31b14bcc224a3a714ade9ed307c82c9143f1e0f1",
    "test_every_fixture_reads_and_consumes_identically[v2]": "a3f5da7034598c6ece8bb00494815c240fa30997735c309fc853f80ad5561294",
    "test_every_fixture_reads_and_consumes_identically[views]": "4c384d42df568674e2c98f0d26b8940f6f05998f650da54499111ca8e2d7875d",
    "test_exotic_bytes_agree_or_defer[<lambda>0]": "dc2f898f48f7c314900900db4414827670462c2dbba456f0da853abddd6ac859",
    "test_exotic_bytes_agree_or_defer[<lambda>10]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>11]": "6f0d6b3df0d276e9559562f5d57242f42db1b64894bba8f300468e53ba71e371",
    "test_exotic_bytes_agree_or_defer[<lambda>12]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>13]": "1b8ac3284250f40215ae75c5c7fa68907193e7946151d9ed454fda110a917982",
    "test_exotic_bytes_agree_or_defer[<lambda>14]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>1]": "8052863ca6ebb0350700490a5dafe79eb6daf10d60979e2614c2592aa8d28166",
    "test_exotic_bytes_agree_or_defer[<lambda>2]": "3f0131622c8b5f0278497afca7fd980fa93cfd1048e922c6eaa79ccab8c7e6e8",
    "test_exotic_bytes_agree_or_defer[<lambda>3]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>4]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>5]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>6]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>7]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>8]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>9]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_invalid_admission_domain_states_refuse_in_member_order[consume]": "753757f1027c45a17fe5efdccc94554d7db47afa1d24da06f0742ef2056be208",
    "test_invalid_admission_domain_states_refuse_in_member_order[read]": "753757f1027c45a17fe5efdccc94554d7db47afa1d24da06f0742ef2056be208",
    "test_perturbed_consistent_ledgers_reach_the_recomputation_and_agree": "f7066d6af1e275213101de1186d15352e1102daced43365056a5c04de9011d8c",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-0]": "ac298b1e04955c800a8aaad47ff6e7a84918a69113681b657e76a76d5d6dfaf0",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-1]": "661823c8b9925eb8a9fba97206bc6e889bf434e737534852becc1031391ce7d8",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-2]": "3f98d01c8d587e807e6dd1b85f1da4148bfa9e4d2a37b123109b0825a949c86f",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-3]": "ccaff19f02a7ea3ad59193c1e67bb1a2e43c1c8bbd2e72fdeeefe4ff905e8845",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-0]": "7a15294849c73336e275ddb83a7f4353e472f409cc50f63665d4dac38a04e836",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-1]": "f5aa5e0d643d60dde4ae85f9edfce475b20165aa6a85c3b9efc8e57a1ad4945e",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-2]": "fd0c635e85a1c925081ac690bae1758af740de23d512f4413138caf1e8915ae5",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-3]": "495667fdc836da8f4622fa289580fb4048485615bb42bb41a730c9f5258aca63",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-0]": "b26555284dbe9c8eaf0761cb02b050e4dd45ac43dc22307976ae5c756682db29",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-1]": "33fe176a53c3dfaa94561d2b21b9e65c938fa3afc463489c7dda2c86ff4dc489",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-2]": "093c46db299a0fdaf4c503d1440bc91766d3f945181c89abe43b7d0c797ccae4",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-3]": "383642827a1dae779abea2779e99e97fba5f5fe6316d44787a15cef14ebe4a48",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-0]": "a45d98909d818e818caeaa098a54d8717591677d601686c9386fa024a551125e",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-1]": "d6cfe96821f3ce7ac16a81af40b407d063f6175540e7f05b5db7516dd137b3e6",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-2]": "9f5a67ed0dcd12f76783bbe5132b5b0be6d16c7291d2ce9f2025ef2eb657234a",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-3]": "e6186861bce587137cd654b1b7b995d5f25efbfd09d5b9d4d2c8a016f021e33c",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-0]": "a1bbe43c28193dd19bb18982de795635f5c7395a59f9103c9a300a505e0e9eda",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-1]": "63a775629804ff5d134de41ba470c4cb86852aa829bd5481dd21bcc68959dc2b",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-2]": "47fa4fd2ab447cb7fd69ec924f06b544277efca196190891987fc1ac1797303d",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-3]": "3189e28ae94c8b59979e534b37512de7b23ec5c86b117743d8dd044565f991bd",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-0]": "5b7a84e16fe44a55935b6e831bacd113828b6c04e4a559e403eaa998a86b404c",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-1]": "15f318ccc7044dab94686f312a524d8eb76efaa1aaf96cc582362a1e2add4a09",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-2]": "4ea6d54aca618deb92754fd3f82c9467d8ecdfc5be415777463a390eb603524c",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-3]": "b0bb46af9a301ddbcf60ab67a56d86ea34927af8ec5d548f60ce6061f6a5f4e3",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-0]": "92b83bc1b2a984cf3efc8d4ee58a46ae82085a358a5c2abbb713c1cdefc8d854",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-1]": "e30c9003094458cc7832d26cfe025b6c40bc93a1bd1ba3faa24baf897262927e",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-2]": "1cb79a960d957b1216e19a50e1e01382203b80d775104251149b958da206ce46",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-3]": "c61df01cc232c84c4dab3273edfc4199daf3195544abeec985a3ff45cabfb83d",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-0]": "794f506cf03adf44d9411eab213f5d9eb52988a89730ad60a1f93549c625f106",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-1]": "acf255f209c382e2505dea0e0c262b6f99e4d10e20ec94718efd24d72be07d41",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-2]": "8f149827f63163ee1b151fa6715a36c600ae214e5364dcc112770b692fe94d5f",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-3]": "d1480c1b3ef6332448c29ac58252fd92ff604f22b512ac243e40216615c22759",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-0]": "06e63654cb61e1cf128558f17441001175b8bd4eddbfa9f00ea890a15cb185eb",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-1]": "21199007cfe38158781557d39980c18b6fa4e6c5a645ce0e1316a0d5fba57dca",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-2]": "62c90aceafeb6c7ab728bf1db3e928b4e86fa6da358422ed3dbd0911de585c33",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-3]": "4ad634c2f62140656e4789f4e9c18b124d3ca64894e6272cb618874e8870229b",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-0]": "c3fa2697e441fe24cfc643464d964f46511c097bf2a9e3bb7407ed4d24641d8a",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-1]": "1ef6a76534a8135c1ed90f8485d5bbc10c7b203580f42ba1aec6fd9b81f9b70d",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-2]": "f4a3e441a748008fd34917a71de9dafc5f8246b2e7697e1bb1cf6c9411914c94",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-3]": "795611bb85b71a0d4495878e0269672af1a7b84a1b1c55dac6ba82b8bbed9b5e",
    "test_single_leaf_mutations_agree_with_the_oracle[views-0]": "2e3691c8479c4559aa2c3907bf0b341ae1ae440b707c231d84ac6606049417a2",
    "test_single_leaf_mutations_agree_with_the_oracle[views-1]": "41fb0349f2402042c6446c205bbe9e42bad58ead1bbe22b281bec163d3d32dc4",
    "test_single_leaf_mutations_agree_with_the_oracle[views-2]": "c0c0ad8b26759d09a72245d07f45347958cec91c941bdeb4ed9a0aba7aa96e3c",
    "test_single_leaf_mutations_agree_with_the_oracle[views-3]": "177cafc0b861f018a369113110b819b9eb2f1201851fe35e5574afe4ba68546d",
}


def rank_report(rank):
    path = Path(__file__).parent / "fixtures" / "tessera_full_engine_tp2" / f"report-rank{rank}.json"
    return json.loads(path.read_bytes())


def as_v2(doc):
    doc = copy.deepcopy(doc)
    doc["schema"] = consumer.REPORT_SCHEMA_V2
    doc["partition"]["observer_allocations"] = []
    for scope in (doc["partition"]["scope"], doc["derived"]["scope"]):
        scope["observer_allocation_count"] = 0
    states = {name: doc["partition"]["domains"][name]["state"] for name in DOMAINS}
    doc["derived"].update(
        admission={"closed": [n for n in DOMAINS if states[n] == "closed"], "domains": states,
                   "expressible": False, "open": [n for n in DOMAINS if states[n] != "closed"],
                   "reason": "synthetic", "refused": [], "scope": "synthetic", "verdict": "open",
                   "uncharged_allocation_count": 0, "unclassified_allocation_count": 0},
        fixed_resources={}, timing_terms=None)
    return doc


def with_startup_and_kv(doc):
    doc = copy.deepcopy(doc)
    obs, derived = doc["observations"], doc["derived"]
    obs.update(allocator_config="expandable_segments:True", worker_startup_records=[{
        "rank": 0, "memory_allocated_bytes": 10**6, "memory_reserved_bytes": 2 * 10**6, "scope": "after load",
        "receipt_resident_bytes": 4096, "workspace_resident_bytes": 0, "workspace_locked": True}],
        kv_observations=[{"group_page_size_bytes": [16], "num_blocks": 1, "runtime_admission": True, "scope": "pool",
                          "resolved_limits": {"max_num_batched_tokens": 8, "max_num_seqs": 2},
                          "storage": {"unique_physical_storage_bytes": 2048, "storages": [
                              {"address": 4096, "bytes": 2048, "device_id": 0, "device_type": "cuda", "owners": ["kv"]}]}}])
    derived.update(reserved_peak_bytes=2 * 10**6, reservation_slack_peak_bytes=10**6,
                   reservation_witness={"rank": 0, "memory_allocated_bytes": 10**6, "scope": "after load"})
    for name, evidence in (("worker_startup", "worker_startup_records"), ("cache_capacity", "kv_observations")):
        doc["partition"]["domains"][name] = {"state": "closed", "evidence": [evidence], "reason": None}
    return doc


def v3_with_views(rank):
    doc = rank_report(rank)
    obs, rows = doc["observations"], doc["observations"]["torch_allocations"]
    begin = min(row["allocate_index"] for row in rows) + 1
    obs["step_intervals"] = [{"step_id": "s0", "begin_index": begin, "end_index": begin + 3}]
    obs["step_coverage"] = {"declared": 1, "executed": 1, "state": "complete", "reason": None, "scope": "synthetic"}
    obs["owner_views"] = {"schema": "tessera.full_engine_ownership_observation.v1", "views": {
        "rules": ["r2", "r1"], "views": [{"allocation_id": row["allocation_id"], "class": "observer" if n else "fixed"}
                                         for n, row in enumerate(rows)]}}
    return doc


def random_rows(rng):
    rows = []
    for n in range(rng.randint(1, 6)):
        alloc = rng.randint(0, 45)
        free = rng.choice([None, alloc + rng.randint(2, 12)])
        owner = rng.choice(["fixed", "candidate", "kv", None])
        unit = rng.choice([None, "unit.a", "unit.b", "unit.c"])
        lifetime = rng.choice(["resident", "scratch", "activation", "non_step", "unclassified"])
        rows.append((f"0:{20000 + n * 100}:1", alloc, free, rng.choice([0, 64, 512, 4096]),
                     rng.choice(["outside_units", "inside_unit", "escapes_unit"]), owner, lifetime, unit))
    return rows


def paths(node, path=()):
    yield path
    for key, child in (node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()):
        yield from paths(child, path + (key,))


def edit(doc, path, new):
    """``doc`` with the leaf at ``path`` replaced, or removed when ``new`` is the type ``object``; other branches are shared."""
    doc = copy.copy(doc)
    if len(path) > 1:
        doc[path[0]] = edit(doc[path[0]], path[1:], new)
    elif new is object:
        del doc[path[0]]
    else:
        doc[path[0]] = new
    return doc


def mutations(doc, rng, limit):
    """``(path, new)`` single-leaf edits that pass or fail the reader at every depth."""
    every = [p for p in paths(doc) if p]
    for path in rng.sample(every, min(limit, len(every))):
        old, parent = doc, doc
        for key in path:
            parent, old = old, old[key]
        for new in (None, True, False, -1, 0, 1, old + 1 if type(old) is int else 2, "", " x", "x", 1.5, [], {}, ["x"], "0:9:9",
                    *([object] if isinstance(parent, dict) else [])):
            yield path, new


def fixtures():
    return {"supplied": supplied(), "stepped": stepped(), "closed": closed_report(),
            "closed_steps": closed_report(steps=CLOSED_STEPS, rows=NON_STEP_ROWS),
            "closed_row": closed_report(steps=CLOSED_STEPS, rows=[("0:30000:1", 3, 6, 100, "outside_units", "candidate", "non_step", None)]),
            "v2": as_v2(closed_report(steps=CLOSED_STEPS)), "rank0": rank_report(0), "rank1": rank_report(1),
            "startup": with_startup_and_kv(closed_report(steps=CLOSED_STEPS)),
            "startup_v2": as_v2(with_startup_and_kv(closed_report(steps=CLOSED_STEPS))), "views": v3_with_views(0)}


@pytest.fixture
def parity(tmp_path, request):
    digest = hashlib.sha256()

    def check(doc, mode="consume", **kwargs):
        call = consumer.consume_full_engine_resource_report if mode == "consume" else consumer.read_full_engine_resource_report
        try:
            result = "ok", call(written(tmp_path, doc), root=tmp_path, **kwargs)
        except bridge.ReportDeclined:
            result = ("defer",)
        except RuntimePriceError as exc:
            result = "raise", str(exc)
        digest.update(json.dumps(result, sort_keys=True, default=dataclasses.asdict).encode())
        return result

    yield check
    assert digest.hexdigest() == BASELINES[request.node.name]


@pytest.mark.parametrize("name", sorted(fixtures()))
def test_every_fixture_reads_and_consumes_identically(parity, name):
    doc = fixtures()[name]
    for mode in ("read", "consume"):
        assert parity(doc, mode)[0] == "ok"
    parity(doc, expected_run_identity={"device_id": 0, "rank": True, "x": [1]})


@pytest.mark.parametrize("part", range(4))
@pytest.mark.parametrize("name", sorted(fixtures()))
def test_single_leaf_mutations_agree_with_the_oracle(parity, name, part):
    # A quarter of each fixture's sampled paths in each node, so the round-robin Bazel shards divide the work.
    rng, doc, quarters = random.Random(f"5648:{name}"), fixtures()[name], {}
    for number, (path, new) in enumerate(mutations(doc, rng, 40 if name.startswith("rank") else 150)):
        if quarters.setdefault(path, len(quarters)) % 4 == part:
            parity(edit(doc, path, new), "consume" if number % 3 else "read")


def test_perturbed_consistent_ledgers_reach_the_recomputation_and_agree(parity):
    rng = random.Random(2026)
    accepted = 0
    for number in range(400):
        doc = closed_report(steps=rng.choice([None, CLOSED_STEPS, CLOSED_STEPS[:1]]), rows=random_rows(rng))
        for allocation in rng.sample(doc["observations"]["torch_allocations"], 2):
            allocation["bytes"] = allocation["allocator_block_bytes_observed"][0] = rng.choice([0, 1, 4096])
        accepted += parity(as_v2(doc) if number % 2 else doc)[0] == "ok"
    assert accepted > 200


@pytest.mark.parametrize("edit", [
    lambda t: t.replace('"device_id": 0', '"device_id": true', 1), lambda t: t.replace('"bytes": 4096', '"bytes": 4096.0', 1),
    lambda t: t.replace('"bytes": 4096', '"bytes": -0', 1), lambda t: t.replace('"bytes": 4096', '"bytes": NaN', 1),
    lambda t: t.replace('"bytes": 4096', '"bytes": 99999999999999999999999', 1),
    lambda t: t.replace('{"allocate_index"', '{"bytes": 1, "allocate_index"', 1), lambda t: "\ufeff" + t,
    lambda t: t + " x", lambda t: t[:-3], lambda t: t.replace('"schema"', '"schema": 1, "schema"', 1),
    lambda t: t.replace('"fixed"', '"fixed\\ud800"', 1), lambda t: t.replace('"unit.a"', '"unit.\u00e9"', 1),
    lambda t: "[" * 90 + t + "]" * 90, lambda t: t.replace('"eager"', '"ea\\u0000ger"', 1),
    lambda t: t.replace('"schema": "tessera', '"schema": "tessera\\u00a0', 1)])
def test_exotic_bytes_agree_or_defer(parity, edit):
    parity(edit(json.dumps(closed_report(steps=CLOSED_STEPS))).encode())


@pytest.mark.parametrize("mode", ["read", "consume"])
def test_invalid_admission_domain_states_refuse_in_member_order(parity, mode):
    doc = as_v2(closed_report(steps=CLOSED_STEPS))
    domains = doc["derived"]["admission"]["domains"]
    bad = {"timing_partition": "bogus", "worker_startup": "other"}
    doc["derived"]["admission"]["domains"] = {**bad, **{n: s for n, s in domains.items() if n not in bad}}
    outcome = parity(doc, mode)
    assert "timing_partition" in outcome[1]


def test_an_expected_string_of_surrogate_code_units_is_not_a_unicode_character(tmp_path):
    doc = supplied()
    doc["identity"]["run"]["device_uuid"] = doc["partition"]["identity"]["device_uuid"] = "\U0001f600"
    with pytest.raises(RuntimePriceError, match="expected_run_identity"):
        consumer.consume_full_engine_resource_report(
            written(tmp_path, doc), root=tmp_path, expected_run_identity={"device_uuid": "\ud83d\ude00"})
