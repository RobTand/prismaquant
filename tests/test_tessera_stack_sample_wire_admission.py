"""Full measured-wire census rows cannot invent unencoded stack rungs."""
from types import SimpleNamespace

from prismaquant import tessera_campaign_table as campaign_table
from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile


def test_wire_backed_census_keeps_only_encoded_rungs_but_sample_still_estimates():
    family = "TESSERA_E2M1_K2"
    module = "model.layers.18.feed_forward.experts"
    profile = Lfm2MoeProfile()

    def fmt(rate):
        return f"{family}_R{rate}"

    def draw(weights, probability):
        return campaign_table.stack_sample_from_probe(
            f"{module}.gate_up_proj", {
                "_packed_experts_module": module, "_packed_param": "gate_up_proj",
                "num_experts": len(weights), "h_trace": sum(weights), "h_trace_per_expert": weights,
            }, profile, sampled_experts=[0, 1], inclusion_prob={0: probability, 1: probability}, seed=7)

    census = draw([1.0, 3.0], 1.0)
    sample = draw([1.0, 3.0, 2.0, 4.0], 0.5)
    members = [name for names in census.members.values() for name in names]
    anchors = {name: {family: [
        campaign_table.CampaignAnchor(
            name, family, fmt(rate), rate, dloss, dloss_stderr=0.0, memory_bytes=1024,
            bits_per_param=4.0, activation_contract="bfloat16", activation_quantized=False,
            wire_bytes=1100, seconds=1.0, hessian_applied=True)
        for rate, dloss in ((768, 0.04), (1024, 0.01))]}
        for name in members}
    menu = [SimpleNamespace(family=family, format_name=fmt(rate), body_rate_q256=rate,
                            admission=SimpleNamespace(activation_contract="bfloat16"))
            for rate in (768, 896, 1024)]

    def payload(draw, backed):
        return campaign_table.campaign_cost_payload(
            anchors, {name: menu for name in members}, loo={}, provenance={},
            stack_samples={draw.packed_qname: draw}, wire_backed=backed)

    assert fmt(896) in payload(census, frozenset())["costs"][census.packed_qname]
    assert fmt(896) in payload(sample, frozenset(members))["costs"][sample.packed_qname]
    backed = payload(census, frozenset(members))["costs"][census.packed_qname]
    assert set(backed) == {fmt(768), fmt(1024)}
