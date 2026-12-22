"""Encode small WINDOW frames for CPU tests with one worker and less than 1 GiB of tensors."""
from functools import cache


@cache
def shared_unit(fmt, name="proj", **options):
    import torch
    from tessera.export import encode_linear
    from tessera.export_serving import grid_for
    from tessera.shared_alphabet import strip_shared_alphabet
    from tessera.wire_recipes import served_recipe

    family, rate = fmt.split("_R")
    grid = grid_for({"TESSERA_BF16_K1": "BF16", "TESSERA_E4M3_K1": "E4M3", "TESSERA_E2M1_K2": "E2M1x2"}[family])
    weight = torch.randn(32, 256, generator=torch.Generator().manual_seed(6372))
    unit = encode_linear(weight, name=name, grid=grid, q256=int(rate), verify=False,
                         **vars(served_recipe(grid, int(rate))) | options)
    return unit.blob, *strip_shared_alphabet(unit.blob)
