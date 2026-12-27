"""Check whole-group selection, census identity and seeded expert draws."""
import json

import pytest

from prismaquant.calibration_census import CAPTURE_UNITS_SCHEMA, draw_stack_sample, load_capture_selection


def _selection(*groups):
    return {
        "schema": CAPTURE_UNITS_SCHEMA,
        "groups": [{"key": key, "members": list(members)} for key, members in groups],
    }


def test_selection_is_checked_against_the_run_s_own_grouping():
    from prismaquant.calibration_census import select_capture_groups

    resolved = {"g:attn": ["q", "k", "v"], "u:down": ["down"]}
    assert select_capture_groups(
        _selection(("g:attn", ["k", "q", "v"])), resolved, where="w") == ["g:attn"]

    with pytest.raises(RuntimeError, match="does not contain"):
        select_capture_groups(_selection(("g:mlp", ["w1"])), resolved, where="w")
    # A group whose membership differs here is not the group that was planned:
    # a shard that quietly measured the smaller set would leave the merged
    # table short of rows nothing reported.
    with pytest.raises(RuntimeError, match="has members"):
        select_capture_groups(_selection(("g:attn", ["q", "k"])), resolved, where="w")
    with pytest.raises(RuntimeError, match="selected twice"):
        select_capture_groups(
            _selection(("u:down", ["down"]), ("u:down", ["down"])), resolved, where="w")


def test_group_key_puts_fused_siblings_and_a_whole_stack_together():
    from prismaquant.calibration_census import capture_group_key, resolve_capture_groups

    class Profile:
        def fused_sibling_group(self, name):
            return "layer0.qkv" if name.endswith(("q_proj", "k_proj")) else None

    class Member:
        module_qname = "layers.0.experts"

    members = {"layers.0.experts.3.w1": Member()}
    assert capture_group_key("layers.0.self_attn.q_proj", profile=Profile(),
                            expert_members={}) == "g:layer0.qkv"
    assert capture_group_key("layers.0.mlp.down_proj", profile=Profile(),
                            expert_members={}) == "u:layers.0.mlp.down_proj"
    assert capture_group_key("layers.0.experts.3.w1", profile=Profile(),
                            expert_members=members) == "s:layers.0.experts"

    groups = resolve_capture_groups(
        ["layers.0.self_attn.k_proj", "layers.0.self_attn.q_proj",
         "layers.0.experts.3.w1"],
        profile=Profile(), expert_members=members)
    assert groups == {
        "g:layer0.qkv": ["layers.0.self_attn.k_proj", "layers.0.self_attn.q_proj"],
        "s:layers.0.experts": ["layers.0.experts.3.w1"],
    }


def _census(counts, maxima=None):
    maxima = maxima or {name: 1.0 for name in counts}
    return {"counts": dict(counts), "max_abs": dict(maxima)}


def test_census_supplies_the_scope_s_counts_and_verifies_the_run_s_own():
    from prismaquant.calibration_census import census_max_abs, census_token_counts

    census = _census({"a": 16384, "b": 16384, "e": 512})
    # Without a census a run reports what it saw; with one it reports the
    # scope's, which is what makes a shard's fit_tokens the monolith's.
    assert census_token_counts(None, {"a": 16384, "b": 16384}) == (16384, 16384)
    assert census_token_counts(census, {"a": 16384}) == (16384, 512)
    assert census_max_abs(census, {"a": 1.0}) == {"a": 1.0, "b": 1.0, "e": 1.0}

    with pytest.raises(RuntimeError, match="does not cover"):
        census_token_counts(census, {"z": 1})
    with pytest.raises(RuntimeError, match="disagrees"):
        census_token_counts(census, {"a": 8192})
    with pytest.raises(RuntimeError, match="disagrees"):
        census_max_abs(census, {"a": 2.0})


def test_a_derived_census_names_its_base_census_s_draw(tmp_path):
    """The GLM MTP census covers units the body census never ran, over the
    body's draw. Its capture identity carries the body's (max, min) rows, so
    the pair is read off the hash-bound base census it names, and the run's
    own rows are still checked against the derived census's counts."""
    import hashlib
    from prismaquant.glm_mtp_capture import CENSUS_EXTENSION_SCHEMA
    from prismaquant.calibration_census import census_token_counts

    draw = {"text_sha256": "corpus", "fit_ids_sha256": "ids",
            "nsamples": 512, "seqlen": 512, "seed": 0}
    base = dict(_census({"a": 262144, "b": 13}), **draw)
    base_path = tmp_path / "census.json"
    base_path.write_text(json.dumps(base))
    ref = {"path": str(base_path), "sha256": hashlib.sha256(base_path.read_bytes()).hexdigest()}
    derived = dict(_census({"m": 261632, "n": 722}), **draw,
                   mtp_extension={"schema": CENSUS_EXTENSION_SCHEMA, "layer": 45,
                                  "base_census": ref})
    assert census_token_counts(derived, {}) == (262144, 13)
    assert census_token_counts(derived, {"m": 261632}) == (262144, 13)
    with pytest.raises(RuntimeError, match="disagrees"):
        census_token_counts(derived, {"m": 262144})
    with pytest.raises(RuntimeError, match="does not cover"):
        census_token_counts(derived, {"a": 262144})

    # The base is bound by its bytes, and must be the same draw.
    with pytest.raises(RuntimeError, match="sha256"):
        census_token_counts(dict(derived, mtp_extension=dict(
            derived["mtp_extension"], base_census=dict(ref, sha256="0" * 64))), {})
    other = dict(base, fit_ids_sha256="other")
    other_path = tmp_path / "other.json"
    other_path.write_text(json.dumps(other))
    with pytest.raises(RuntimeError, match="another draw"):
        census_token_counts(dict(derived, mtp_extension=dict(
            derived["mtp_extension"], base_census={
                "path": str(other_path),
                "sha256": hashlib.sha256(other_path.read_bytes()).hexdigest()})), {})
    with pytest.raises(RuntimeError, match="extension"):
        census_token_counts(dict(derived, mtp_extension=dict(
            derived["mtp_extension"], schema="another")), {})


def test_a_census_of_another_draw_is_refused():
    from prismaquant.calibration_census import require_census_draw

    identity = {"text_sha256": "corpus", "fit_ids_sha256": "ids"}
    require_census_draw({"text_sha256": "corpus", "fit_ids_sha256": "ids"},
                        identity, where="w")
    with pytest.raises(RuntimeError, match="different draws"):
        require_census_draw({"text_sha256": "corpus", "fit_ids_sha256": "other"},
                            identity, where="w")


def _sizes(*values):
    return {f"e{index}": float(value) for index, value in enumerate(values)}


def test_the_draw_is_fixed_size_and_deterministic_from_its_seed():

    sizes = _sizes(*[1.0 + index for index in range(32)])
    first = draw_stack_sample(sizes, 8, seed=0, stack="s:x|w1")
    again = draw_stack_sample(sizes, 8, seed=0, stack="s:x|w1")
    other = draw_stack_sample(sizes, 8, seed=1, stack="s:x|w1")
    assert len(first["units"]) == 8
    assert first["units"] == again["units"]
    # A different seed is allowed to draw the same set, but not by
    # construction: over a 32-unit frame these two must differ.
    assert first["units"] != other["units"]
    # And a different stack draws independently under one seed.
    assert first["units"] != draw_stack_sample(
        sizes, 8, seed=0, stack="s:x|w2")["units"]


def test_inclusion_probabilities_sum_to_the_sample_size():

    # No unit dominates, so nothing lands in the certainty stratum and every
    # pi is strictly interior.  sum(pi) == n is the identity that makes the
    # Horvitz-Thompson estimator unbiased; if it does not hold, nothing
    # downstream is an estimate of anything.
    sizes = _sizes(*[1.0 + 0.1 * index for index in range(32)])
    draw = draw_stack_sample(sizes, 8, seed=7, stack="s:y|w1")
    total = sum(draw["inclusion_probability"].values())
    assert abs(total - 8.0) < 1e-9
    assert not draw["certainty"]
    assert all(0.0 < value < 1.0
               for value in draw["inclusion_probability"].values())


def test_a_dominant_unit_is_taken_with_certainty_not_clipped():

    # One expert holding most of the stack's h_trace would want pi > 1 under a
    # plain proportional rule.  Clipping it to 1 and leaving the others alone
    # would make sum(pi) < n and bias the estimate low; the certainty stratum
    # is the correction, and this is the case that tells them apart.
    sizes = _sizes(1000.0, *[1.0] * 31)
    draw = draw_stack_sample(sizes, 4, seed=0, stack="s:z|w1")
    assert draw["certainty"] == ["e0"]
    assert draw["inclusion_probability"]["e0"] == 1.0
    assert "e0" in draw["units"]
    assert len(draw["units"]) == 4
    assert abs(sum(draw["inclusion_probability"].values()) - 4.0) < 1e-9


def test_asking_for_the_whole_frame_is_a_census_not_a_sample():

    sizes = _sizes(1.0, 2.0, 3.0)
    draw = draw_stack_sample(sizes, 8, seed=0, stack="s:z|w1")
    assert draw["method"] == "census"
    assert draw["units"] == ["e0", "e1", "e2"]
    assert set(draw["inclusion_probability"].values()) == {1.0}


def test_a_zero_importance_expert_gets_probability_zero_and_is_never_drawn():

    # Zero h_trace is exact, not small: under the campaign's Fisher convention
    # a token never routed to an expert contributes zero gradient, so that
    # expert's term in the stack total is zero and encoding it would buy
    # nothing. A negative weight is not a size at all and refuses.
    draw = draw_stack_sample(_sizes(1.0, 0.0, 1.1, 1.2, 1.3, 1.4), 3,
                             seed=0, stack="s:z|w1")
    assert draw["inclusion_probability"]["e1"] == 0.0
    assert "e1" not in draw["units"] and draw["zero_size"] == ["e1"]
    assert abs(sum(draw["inclusion_probability"].values()) - 3.0) < 1e-9
    with pytest.raises(RuntimeError, match="negative"):
        draw_stack_sample(_sizes(1.0, -1.0), 1, seed=0, stack="s:z|w1")


def test_a_single_random_draw_is_refused_because_it_has_no_error_bar():

    # One random draw admits no variance estimate. Stamping 0.0 for it would
    # read downstream as "measured exactly", so the refusal happens here --
    # before any GPU second is spent on a sample nothing can bound.
    with pytest.raises(RuntimeError, match="one randomly drawn expert"):
        draw_stack_sample(_sizes(*[1.0 + index for index in range(32)]), 1,
                          seed=0, stack="s:z|w1")


def test_the_draw_stamps_what_a_variance_estimate_will_need():

    # The permutation and the systematic start re-derive the sample
    # arithmetically, so a reader checks the draw rather than trusting a PRNG
    # to have been stable. The randomized order is not cosmetic: the practical
    # variance estimator for this design is only justified under it.
    draw = draw_stack_sample(_sizes(*[1.0 + index for index in range(32)]), 8,
                             seed=3, stack="s:z|w1")
    assert draw["method"] == "randomized_systematic_pps_with_take_all_v1"
    assert 0.0 <= draw["start"] < 1.0
    assert sorted(draw["permutation"]) == sorted(
        name for name, value in draw["inclusion_probability"].items()
        if 0.0 < value < 1.0)
    assert draw["permutation"] != sorted(draw["permutation"])
    assert draw["random_draws"] + len(draw["certainty"]) == 8
    assert len(draw["size_sha256"]) == 64


@pytest.mark.parametrize("field", ["sampled", "inclusion_probability", "inclusion_weights",
                                   "audit", "partition", "stack_samples"])
@pytest.mark.parametrize("nested", [False, True])
def test_capture_refuses_partial_group_evidence(tmp_path, field, nested):
    selection = _selection(("s:experts", ["w1", "w2"]))
    (selection["groups"][0] if nested else selection)[field] = {"w1": 0.5}
    path = tmp_path / "units.json"
    path.write_text(json.dumps(selection))
    with pytest.raises(RuntimeError, match="whole groups"):
        load_capture_selection(path)
