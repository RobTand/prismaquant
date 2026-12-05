"""Check measured launches and operative scales with the installed Tessera runtime."""
from pathlib import Path

from prismaquant.pact_campaign_io import serve_runtime_request
from prismaquant.pact_campaign_prices import assemble_prices
from tools.pact_runtime_scales import operative_scales
from tools.pact_runtime_rank_frames import catalog_rank_sizes
from tools.pact_runtime_measure import launch_agreement


if __name__ == "__main__":
    serve_runtime_request(lambda r: assemble_prices(r["spec"], Path(r["base"]), Path(r["output"]),
                                                   launch_agreement, operative_scales, rank_blob_sizes=catalog_rank_sizes, replay_recipe=r.get("replay_recipe")))
