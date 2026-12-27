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
    "test_every_fixture_reads_and_consumes_identically[closed]": "5a69098e9a6d4ba659e9fc95425f80428bac9cffab8a03115870043b6943397b",
    "test_every_fixture_reads_and_consumes_identically[closed_row]": "47b495ba1a76d676ebb5c7d82fca7a756ff52c17dde6143801c3bde2621c4df8",
    "test_every_fixture_reads_and_consumes_identically[closed_steps]": "580b9929f45fe2453cf980b290b9dbe6c43b3cc41c5e22a59e0fed73c5171703",
    "test_every_fixture_reads_and_consumes_identically[rank0]": "83dcea1409da2721e15201cbedb9cc100cb85afedc430d19488e8947b4867c4f",
    "test_every_fixture_reads_and_consumes_identically[rank1]": "27af72cd806f59a763e9f8d72dd7890c42d60f0d70d13783aa11ab36a1bf4b1a",
    "test_every_fixture_reads_and_consumes_identically[startup]": "c7f5318c3594b3606d23e84917f7bb0423af503f1ccd8d36cc694463cc563d0e",
    "test_every_fixture_reads_and_consumes_identically[startup_v2]": "4e8fadaa4f345a2972c3016c6dcb7756ed03e6d538e9da8f83856648a3768547",
    "test_every_fixture_reads_and_consumes_identically[stepped]": "547f60227f047da7d71ec1ea53cd98f9871453283660694cf52687b44ad63841",
    "test_every_fixture_reads_and_consumes_identically[supplied]": "8c6381fa99c54a61b25eaa14f32d60a54dc0328cab36e290da1525bea333b230",
    "test_every_fixture_reads_and_consumes_identically[v2]": "a3a803f6a99f4cf71a3e7505430a3e134e5a4386602806d931c2f7cc9a892a2a",
    "test_every_fixture_reads_and_consumes_identically[views]": "3db4729188154626c7cc0b5a6d7c1646c989818a1af388c01a219c0e5c8de908",
    "test_exotic_bytes_agree_or_defer[<lambda>0]": "dc2f898f48f7c314900900db4414827670462c2dbba456f0da853abddd6ac859",
    "test_exotic_bytes_agree_or_defer[<lambda>10]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>11]": "c2ce037b3ab95bd93347fa0e7c92daf7425159b5011e80504a74093d2bd15213",
    "test_exotic_bytes_agree_or_defer[<lambda>12]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>13]": "1b8ac3284250f40215ae75c5c7fa68907193e7946151d9ed454fda110a917982",
    "test_exotic_bytes_agree_or_defer[<lambda>14]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>1]": "8052863ca6ebb0350700490a5dafe79eb6daf10d60979e2614c2592aa8d28166",
    "test_exotic_bytes_agree_or_defer[<lambda>2]": "2f009204a67becbd8bdd6416711645256b78bcb7642abb7b29b1388cd649016f",
    "test_exotic_bytes_agree_or_defer[<lambda>3]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>4]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>5]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>6]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>7]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>8]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_exotic_bytes_agree_or_defer[<lambda>9]": "34133d85ff505e41c4f697bfd992e48c0e046fc8cf6aba73395135a18e76f42a",
    "test_invalid_admission_domain_states_refuse_in_member_order[consume]": "753757f1027c45a17fe5efdccc94554d7db47afa1d24da06f0742ef2056be208",
    "test_invalid_admission_domain_states_refuse_in_member_order[read]": "753757f1027c45a17fe5efdccc94554d7db47afa1d24da06f0742ef2056be208",
    "test_perturbed_consistent_ledgers_reach_the_recomputation_and_agree": "8fb7fc27d805329e01a86d2398cfc82701372d5611691c337ba19ce319625eab",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-0]": "470df75e833b94a955decdab32f781b99261b10f0c6b6055bf1bd9ccd4046786",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-1]": "6d2774f278f6f373fea238c355e691ecf4dffe112aaaf4f3b01ef50fc34c9656",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-2]": "d9f06ab914c2e0c13ee7c618d41d18a80f9e0c46eac4cf80553d682be1caa223",
    "test_single_leaf_mutations_agree_with_the_oracle[closed-3]": "8f2f951f80e6d07a62dc55fd93f8f39fb7478f8d173198989c58fe21dee5933b",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-0]": "977b75ba92ff30c58705f3652a5a2555b5ed6c70d439cca0b656175323da6dc6",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-1]": "28e898b365ac01ea4b5f2e899c56daddbc908e51873db61e95951fb2db68754b",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-2]": "8d314056a274cf82dfa4fedb3fcadfff4346ba35c5a879d034baef64ec4d674c",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_row-3]": "a9d55fa7f2104fd172f2b44a1f4fb5c162f9d722e1368bed0876c606f6bceafc",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-0]": "31ed675f72d4dfa55b8ad9080cdf13fc127fdcfda9a79814155248ab60b0a2d1",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-1]": "5a34748cdbc045af4c8d3724cbb8c6fac198db0668f04788762d136699580cdd",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-2]": "cf491217dcecc8735d019486ff43564449fd1e5ad0423e00314ebee1f7b87445",
    "test_single_leaf_mutations_agree_with_the_oracle[closed_steps-3]": "8818b160bc743ff688a8c19bb381728c9df04b5d896bd0220aaf98c74c731cd3",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-0]": "b3d8698091d81f6e88554541963f2329b15d85c77de9707a7baf0acbfee7cbfb",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-1]": "c3363501b3862370edca02c99e2ba34a745e2ca9db1ac324aac30866de002baf",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-2]": "a4de39c7274212699e7f1cbcea524464208a215024b1bc3a981476e418452e58",
    "test_single_leaf_mutations_agree_with_the_oracle[rank0-3]": "73515780b6e3a2a9d5d6182cd3fbb6114973d3e2654832e75436ee459ba6f253",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-0]": "3a52f51d0fc2edefd3df63021596509ba643bec7ef57886725473e9beb05e364",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-1]": "4fa3839abb8099968c5170d90d3e7b8c9a4aee6efbba2856115468480a92f7af",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-2]": "a1ce8e5ef3d693e349b2a7b5cffd0c225e90a1e303323d469a5140e895d4ea3e",
    "test_single_leaf_mutations_agree_with_the_oracle[rank1-3]": "7ac7b36354106baaf69b6ae94428d9f6b1bb0138cccd0d0727848901f0a90633",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-0]": "e56f2dfdd6a4ab780b73b84ab17cb9eb414cde20f53a7f0ab74a542c6cb2827d",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-1]": "a55a093fcb35148cfce75d2709892da1f4100f50296acd7120e4bbfa4df5dea0",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-2]": "bf45a73b3f7ade987edda27bb484de08f72ebf2f34af8b939c412bbd06eb22e0",
    "test_single_leaf_mutations_agree_with_the_oracle[startup-3]": "2945f2e7a14580d2a2873bdbbf5592107d0ae9a91b9f986c8857eccaa79a8555",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-0]": "cbeef41826b89ff429af95659906ba3ee188f7a07db16e39c53312eba7ed78ff",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-1]": "0cece3052e09883b2bf9812e2371a8add1d733108b28a02fa4d710e388c1955e",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-2]": "39eac64023b17513a86381b6b41385061c7447c2c84bf86150412ab8dbb03119",
    "test_single_leaf_mutations_agree_with_the_oracle[startup_v2-3]": "59665e6ee43815b6b2c59d1dbc022e47218a223431e5acc4ca5dc7cd3f353302",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-0]": "cf5f66ecadb57385f4563ef0672784bbecd020273e584048e17c7bd46d296234",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-1]": "33b0066117297a9646bd66e1444390b78864e42ef8fffddf3edfb16c92ab5d19",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-2]": "de8ccc36e866370b37776294257f55cff0fca56f8a0f3e8587aa8e25c986105c",
    "test_single_leaf_mutations_agree_with_the_oracle[stepped-3]": "c4f3e06f554fa9845e0137a32b281c9166d419535ec7a08fcb396fe699953311",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-0]": "e0f1057cf6e3cc6dd9c165b8c24367e1bc99309387a051a9daa338e68390c674",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-1]": "66d1f6ff106f97c4b2ea3b59dfb3c121d32e55843a207f6a91d5f7f4a3308837",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-2]": "b207ec66d62894089f767705dda3e0d10312c71e6119d26dfc8547dadb99bea4",
    "test_single_leaf_mutations_agree_with_the_oracle[supplied-3]": "652265ae3d2407fa630496efa03497e7bbdc405ec28944c1d4e2d53d9fe397ca",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-0]": "555fb806d28fcc86ed4d9cc9f454b36e3fa4455e2ea1fcc5b1c8af471cdb1be3",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-1]": "ae59102317ebf3dffafe490220823186c0b6c767e11824ae41ee18949848c1e4",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-2]": "d6d62be2004c3f31af865b0ecbfba7cc657a44f39437b38a1f31d05d5c1b8cd5",
    "test_single_leaf_mutations_agree_with_the_oracle[v2-3]": "43f61ce7b1af54110ef73fc165cc0a8ee198c624713ef08c0e152700c5bcbca5",
    "test_single_leaf_mutations_agree_with_the_oracle[views-0]": "d88b89e15a2f58175c2d8d9fb1f197e45929bdf01862a37a8798007c454954f9",
    "test_single_leaf_mutations_agree_with_the_oracle[views-1]": "afebc19a32da6ac9c434178181acf4a4c9e598d5d1f66b8a594756541f74cb20",
    "test_single_leaf_mutations_agree_with_the_oracle[views-2]": "eac0d14a2b90cfeffc53ebb89b0b42d41a29e1d9a0abac1cab907891fc3fd147",
    "test_single_leaf_mutations_agree_with_the_oracle[views-3]": "6a2c128976383b5a2dfefb02e54f68a5f2008a1901ee62c1800b75d10ef6cd74",
}


def rank_report(rank):
    path = Path(__file__).parent / "fixtures" / "full_engine_tp2" / f"report-rank{rank}.json"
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
    obs["owner_views"] = {"schema": "pqx.full_engine_ownership_observation.v1", "views": {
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
    lambda t: t.replace('"schema": "pqx', '"schema": "pqx\\u00a0', 1)])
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
