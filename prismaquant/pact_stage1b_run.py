"""The campaign entry point of Stage 1 with the Stage 1b fold: ``python -m prismaquant.pact_stage1b_run SPEC OUTPUT``.

It runs ``pact_campaign`` stage ``stage1`` with the folding Stage 1 below. No other module imports it."""
import sys


def stage1b(spec, base, output, *, device="cuda", exl3_backend=None, peers=()):
    """Stage 1 with the Stage 1b fold of every stored trellis render. ``pact_campaign_probe.stage1`` refuses an
    ``encoder_capture`` spec without these folders."""
    from functools import partial
    from .pqx_cache import PqxCache
    from .pact_campaign_probe import stage1
    from .pact_campaign_wire import _hout_unit
    from .pact_stage1b import EncoderMetric, Folder

    sigma = spec.get("fold_sigma", "full")

    def folds(plan, fit, wires, token_scope):
        metric = EncoderMetric(base, spec, partial(_hout_unit, plan), fit, token_scope)
        return {i: Folder(PqxCache(root), metric, sigma) for i, (root, _) in enumerate(wires)}

    return stage1(spec, base, output, device=device, exl3_backend=exl3_backend, folds=folds, peers=peers)


def main(argv=None):
    from .pact_campaign import main as campaign_main

    return campaign_main(["stage1", *(sys.argv[1:] if argv is None else argv)], stage1=stage1b)


if __name__ == "__main__":
    raise SystemExit(main())
