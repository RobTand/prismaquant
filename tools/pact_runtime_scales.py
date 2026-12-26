"""Read physical scales and apply the NVFP4 activation contract to each routed group."""
from collections import defaultdict
from math import isfinite

from prismaquant.activation_operators import requires_input_global_scale
from prismaquant.pact_campaign_io import require, serve_runtime_request


def reduce_groups(groups, device):
    import torch
    from prismaquant.nvfp4_activation_contract import static_input_global_scale

    require(groups.keys() == {"w13", "w2"}, "incomplete routed activation scales")
    return {group: static_input_global_scale(torch.tensor(values, dtype=torch.float32, device=device), device).item()
            for group, values in groups.items()}


def operative_scales(info, physical=None, *, reduce=reduce_groups):
    if not requires_input_global_scale(info["contract"]):
        return
    if "source_layout" in info:
        grouped = defaultdict(list)
        for role in info["source_roles"]:
            grouped[role["group"]].append(role["input_global_scale"] if physical is None else physical[role["wire"]])
        return reduce(grouped, "cpu")
    return {"dense": info["input_global_scale"] if physical is None else physical[info["source_module"] + ".wire_bytes"]}


def checkpoint_scales(checkpoint, mapping, modules):
    from safetensors import safe_open
    from prismaquant.nvfp4_activation_contract import payload_input_scale_key

    expected = {name: info for name, info in modules.items() if requires_input_global_scale(info["contract"])}
    files = defaultdict(dict)
    for info in expected.values():
        wires = ([r["wire"] for r in info["source_roles"]] if "source_layout" in info
                 else [info["source_module"] + ".wire_bytes"])
        for wire in wires:
            key = payload_input_scale_key(wire)
            files[mapping[key]][key] = wire
    values = {}
    for filename, keys in files.items():
        with safe_open(checkpoint / filename, framework="pt", device="cpu") as shard:
            for key, wire in keys.items():
                require(shard.get_slice(key).get_dtype() == "F32", f"invalid activation scale dtype at {key}")
                value = shard.get_tensor(key).item()
                require(isfinite(value) and value > 0, f"invalid physical activation scale at {key}")
                values[wire] = value
    measured = {name: operative_scales(info, values) for name, info in expected.items()}
    require(all(measured[name] == operative_scales(info) for name, info in expected.items()),
            "physical activation scales differ from the served manifest")
    return measured


if __name__ == "__main__":
    serve_runtime_request(lambda r: reduce_groups(r["groups"], r["device"]))
