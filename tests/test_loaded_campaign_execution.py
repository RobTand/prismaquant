"""Check Stage 0 before a campaign loads any weights."""
import pytest

from prismaquant.pact_campaign_plan import campaign_plan_documents, refuse_retired_plan


@pytest.mark.parametrize("lane", [{}, {"lane": "pqx"}])
def test_pqx_requires_a_complete_spec_before_loading_the_checkpoint(tmp_path, lane):
    with pytest.raises(ValueError, match="incomplete PQX Stage 0 spec"):
        campaign_plan_documents(lane, tmp_path)
    spec = dict(lane, model="absent", tensor_parallel=2, candidate_formats={})
    with pytest.raises(ValueError, match="requires tensor_parallel=1"):
        campaign_plan_documents(spec, tmp_path)


def test_unsupported_lane_and_retired_producer_plans_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="unsupported PACT campaign lane"):
        campaign_plan_documents({"lane": "unknown"}, tmp_path)
    with pytest.raises(ValueError, match="wire-shard cannot use retired producer plans"):
        refuse_retired_plan("wire-shard")
