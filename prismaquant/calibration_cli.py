"""Cold command schema for calibration capture execution and planning.

The parser is the CLI authority. Numerical admission, immutable-source proof
and execution remain with the campaign operations.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence


class _PlanningParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def capture_argument_parser(*, description: str | None = None,
                             planning: bool = False) -> argparse.ArgumentParser:
    """Build the exact execution parser without initializing model runtimes."""
    parser_class = _PlanningParser if planning else argparse.ArgumentParser
    ap = parser_class(description=description)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", help="Base path for wait telemetry. Defaults to CACHE_DIR/capture.")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--nsamples", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibration-input", default=None,
                    help="Optional immutable calibration_ids safetensors draw; requires its SHA256 and real corpus.")
    ap.add_argument("--calibration-input-sha256", default=None,
                    help="Independent SHA256 of --calibration-input, binding its draw provenance.")
    ap.add_argument("--calibration-corpus", default=None,
                    help="Actual UTF-8 corpus file matching the pinned draw's provenance.text_sha256.")
    ap.add_argument("--vision-calibration",
                    help="Preprocessed GLM image batch in safetensors. Use with --pinned-roster-only.")
    ap.add_argument("--vision-calibration-sha256",
                    help="Independent SHA256 of --vision-calibration.")
    ap.add_argument("--max-act-rows", type=int, default=512)
    ap.add_argument("--layer-stride", type=int, default=1,
                    help="Capture every Nth decoder layer (1 = every Linear)")
    ap.add_argument("--units", help="JSON selection of complete capture groups.")
    ap.add_argument("--calibration-census", help="Full counts, maxima and groups for the same draw.")
    ap.add_argument("--census-out", default=None,
                    help="collect the calibration census over the whole scope, "
                         "write it here and exit. No Hessians, no retained "
                         "scoring rows, no encodes.")
    ap.add_argument("--attention-implementation", choices=("eager", "sdpa"), default=None,
                    help="Explicit HF attention backend required for canonical census/capture.")
    ap.add_argument("--streaming", action="store_true",
                    help="Use the source layer cache for census/capture or verify a complete capture.")
    ap.add_argument("--source-identity-cache", help="Authenticated source proof for selected reuse.")
    ap.add_argument("--source-identity-cache-sha256", help="Expected SHA256 of the source proof.")
    ap.add_argument("--source-snapshot-policy", default="whole-layer-v1",
                    choices=("whole-layer-v1", "selected-tensors-v1"))
    ap.add_argument("--source-scope", help="Profile scope for selected source tensors.")
    ap.add_argument("--streaming-cache-slots", type=int, default=2)
    ap.add_argument("--allow-pinned", default=None,
                    help="Comma-separated tokens: a profile-pinned Linear whose name contains one "
                         "enters the roster (the allocator's --allow-pinned grammar). A token that "
                         "lifts nothing refuses. The census records the lift (PQ #1843).")
    ap.add_argument("--pinned-roster-only", action="store_true",
                    help="Capture only the profile pins that --allow-pinned lifts.")
    ap.add_argument("--streaming-prefetch-workers", type=int, default=1)
    ap.add_argument("--streaming-cache-headroom-gb", type=float, default=24)
    ap.add_argument("--streaming-capture-policy", default="legacy",
                    choices=("legacy", "shared-inputs-release-v1", "shared-inputs-bounded-v1"),
                    help="Opt-in shared capture; bounded also checks phase ownership and physical memory.")
    ap.add_argument("--capture-load-policy", type=json.loads, default=None,
                    help="Explicit verified activation load v1 JSON policy; requires bounded capture or hash-bound selected streaming reuse.")
    ap.add_argument("--capture-calibration-out", default=None,
                    help="Capture full-census float32 prefix X and uncapped H once, then exit.")
    ap.add_argument("--capture-chain", default=None, choices=("prep", "quantum", "join"),
                    help="Run the streamed capture as layer-chain quanta (PQ #1885): prep seals "
                         "the identity and ranges once, each quantum captures one layer range "
                         "from its predecessor's boundary, and join publishes the manifest.")
    ap.add_argument("--capture-layer-range", default=None,
                    help="A capture chain quantum's source layers A:B.")
    ap.add_argument("--capture-chain-ranges", default=None,
                    help="A capture chain prep's layer ranges A:B,B:C,... tiling every source layer.")
    ap.add_argument("--capture-chain-boundary-storage", type=json.loads, default=None,
                    help="A capture chain prep's boundary storage policy JSON: where the quanta "
                         "pass hidden states along, and its byte ceilings.")
    ap.add_argument("--calibration-cache", default=None,
                    help="Verified capture manifest; prefetch the selected inputs and Grams.")
    ap.add_argument("--calibration-cache-sha256", default=None,
                    help="Expected capture manifest hash, sealed by the campaign planner.")
    return ap


def parse_capture_arguments(argv: Sequence[str] | None = None, *,
                             description: str | None = None) -> argparse.Namespace:
    """Parse external CLI values; execution normalizes and binds requests next."""
    return capture_argument_parser(description=description).parse_args(argv)


def capture_action_arguments(argv: Sequence[str]) -> list[str]:
    """The campaign arguments after an action's last Python module invocation."""
    items = [str(token) for token in argv]
    if '-m' not in items:
        raise ValueError('row argv runs no python module, so its demand cannot be derived')
    index = len(items) - 1 - items[::-1].index('-m')
    return items[index + 2:]


def explicit_capture_options(argv: Sequence[str]) -> dict[str, object]:
    """Parse partial planning argv using execution's syntax and conversions.

    Missing fields stay absent, including false/zero-valued explicit options.
    The planner supplies model and cache paths outside shared campaign argv;
    only those execution-only requirements are relaxed here.
    """
    parser = capture_argument_parser(planning=True)
    for action in parser._actions:
        if action.dest in {'model', 'out', 'cache_dir'}:
            action.required = False
        action.default = argparse.SUPPRESS
    items = [str(token) for token in argv]
    if items and not items[0].startswith('-'):
        items = capture_action_arguments(items)
    return vars(parser.parse_args(items))
