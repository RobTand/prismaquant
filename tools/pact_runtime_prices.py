"""Price a campaign from the recorded Stage 2 evidence."""
from functools import partial
from pathlib import Path

from prismaquant.pact_campaign_io import runtime_command, serve_runtime_request
from prismaquant.pact_campaign_prices import UnrecordedPriceChecks, assemble_prices
from tools.pact_runtime_scales import operative_scales


def _reduce_in_serving_image(groups, device):
    return runtime_command(["-m", "tools.pact_runtime_scales"], dict(groups=groups, device=device))


def price_from_census(request):
    try:
        assemble_prices(request["spec"], Path(request["base"]), Path(request["output"]),
                        operative_scales=partial(operative_scales, reduce=_reduce_in_serving_image),
                        replay_recipe=request.get("replay_recipe"))
    except UnrecordedPriceChecks:
        runtime_command(["-m", "tools.pact_runtime_measure", "replay-prices"], request)


if __name__ == "__main__":
    serve_runtime_request(price_from_census)
