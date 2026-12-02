"""The opt-in Rust engine may change speed, never an outcome: refusals fall back, answers are checked."""
import json
import struct
import sys

import pytest

from prismaquant import tessera_allocator as ta

FAMILY = "TESSERA_E4M3_K1"


@pytest.fixture(autouse=True)
def engine_off(monkeypatch):
    monkeypatch.delenv(ta.TESSERA_ALLOCATOR_RS_ENV, raising=False)


@pytest.fixture(scope="module")
def menu():
    return [ta.build_tessera_allocator_candidate(
        "u", (256, 256), family=FAMILY, body_rate_q256=q, layout="tight", schedule=None,
        alphabets=None, predicted_dloss=loss, target_profile="research",
    ) for q, loss in ((256, 9.0), (512, 8.9), (1024, 4.0), (1536, 3.9), (2048, 1.0))]


def outcomes(menu):
    return (ta.tessera_pareto_frontier(menu).as_dict(), ta.tessera_rate_distortion_hull(menu).as_dict(),
            ta.adaptive_trellis_rate_surface(FAMILY, menu, max_new_points=3).as_dict())


def script(tmp_path, body):
    path = tmp_path / "engine"
    path.write_text(f"#!{sys.executable}\nimport json, sys\nrequest = json.load(sys.stdin)\n{body}\n")
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize("body", [
    "sys.exit(2)", "print('not json')", "print(json.dumps({'schema': 'other'}))",
    "print(json.dumps({'schema': 'prismaquant.tessera_allocator_rs.response.v1'}))",
])
def test_an_unusable_engine_changes_no_outcome(tmp_path, monkeypatch, menu, body):
    expected = outcomes(menu)
    monkeypatch.setenv(ta.TESSERA_ALLOCATOR_RS_ENV, script(tmp_path, body))
    assert outcomes(menu) == expected
    monkeypatch.setenv(ta.TESSERA_ALLOCATOR_RS_ENV, str(tmp_path / "missing"))
    assert outcomes(menu) == expected


def test_requests_carry_binary64_bit_patterns_and_exact_fields(tmp_path, monkeypatch, menu):
    log = tmp_path / "log"
    monkeypatch.setenv(ta.TESSERA_ALLOCATOR_RS_ENV, script(
        tmp_path, f"open({str(log)!r}, 'a').write(json.dumps(request) + '\\n'); sys.exit(2)"))
    outcomes(menu)
    sent = [json.loads(line) for line in log.read_text().splitlines()]
    assert [request["op"] for request in sent] == ["frontier", "frontier", "hull", "frontier", "hull", "refine"]
    first = sent[0]["candidates"][0]
    assert first["objective"] == struct.unpack("<Q", struct.pack("<d", 9.0))[0] == first["mean"]
    assert first["bytes"] == menu[0].memory_bytes and first["key"] == menu[0].allocator_key
    refine = sent[-1]
    assert refine["alpha"] is None and refine["observed"] == [256, 512, 1024, 1536, 2048]
    assert all(type(segment["width"]) is int for segment in refine["segments"])


def frontier_reply(menu):
    reference = ta.tessera_pareto_frontier(menu)
    where = {id(record): position for position, record in enumerate(menu)}
    marginals = [
        [str(x) for m in (s.objective_marginal_loss_per_byte_exact, s.mean_marginal_loss_per_byte_exact)
         for x in (m.numerator, m.denominator)]
        for s in reference.segments
    ]
    return {"schema": ta._RS_RESPONSE, "indices": [where[id(c)] for c in reference.candidates],
            "marginals": marginals}


def test_a_checked_engine_answer_replaces_the_reference_sort(monkeypatch, menu):
    expected = ta.tessera_pareto_frontier(menu).as_dict()
    reply = frontier_reply(menu)
    monkeypatch.setattr(ta, "_rust", lambda op, **body: reply if op == "frontier" else None)
    monkeypatch.setattr(ta, "_candidate_order_key", lambda record: pytest.fail("reference sort ran"))
    assert ta.tessera_pareto_frontier(menu).as_dict() == expected


@pytest.mark.parametrize("lie", [
    lambda reply: reply["indices"].pop(),
    lambda reply: reply["marginals"][0].__setitem__(0, str(int(reply["marginals"][0][0]) + 1)),
    lambda reply: reply["marginals"][0].__setitem__(1, "1_0"),
    lambda reply: reply["indices"].reverse(),
])
def test_a_wrong_engine_answer_falls_back(monkeypatch, menu, lie):
    expected = ta.tessera_pareto_frontier(menu).as_dict()
    reply = frontier_reply(menu)
    lie(reply)
    monkeypatch.setattr(ta, "_rust", lambda op, **body: reply)
    assert ta.tessera_pareto_frontier(menu).as_dict() == expected
