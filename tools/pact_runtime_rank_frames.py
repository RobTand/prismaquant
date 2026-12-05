"""Cut producer and mounted checkpoint frames with the serving runtime's TP slicer."""
from collections import defaultdict
from pathlib import Path
import sys

from prismaquant.digests import bytes_sha256hex
from prismaquant.pact_campaign_io import require, serve_runtime_request


def _rank_roles(plan, module, units, roles, blobs):
    from tessera.manifest import wire_fixture_id
    from tessera.serving.sharding import plan_shard, shard_parsed_roles
    from tessera.unit_artifact import build_unit_artifact
    from tessera.unit_codec import parse_unit_artifact
    from tessera.trellis import ConvCode

    degree = plan["tensor_parallel"]
    geometry, parsed, out_rows, widths = [], [], [], set()
    for blob, role in zip(blobs, roles, strict=True):
        require(bytes_sha256hex(blob) == role["cached_blob_sha256"], "producer frame blob differs")
        full_rows = role.get("source_rows",role["rows"])
        rows, cols = plan["rank_shapes"][units[role["tensor"]]]
        local, rem = divmod(rows*role["rows"], full_rows)
        require(not rem and local > 0, f"rank shape cannot split {module}/{role['role']}")
        geometry.append((role["role"], role["rows"]))
        widths.add((role["cols"],cols))
        out_rows.append(local)
        parsed.append((role["role"], parse_unit_artifact(blob)))
    (full_cols,cols), = widths
    for rank in range(degree):
        cut = plan_shard(module, roles=geometry, columns=full_cols, out_partitions=out_rows,
            in_size=cols, tp_rank=rank, tp_size=degree, input_size=full_cols,
            output_size=sum(r for _,r in geometry))
        local_roles = []
        for blob, (_, original), (name, part), rows in zip(
                blobs, parsed, shard_parsed_roles(parsed,cut), out_rows, strict=True):
            if part is not original:
                m = original.manifest
                _, _, blob = build_unit_artifact(part.unit, f"{module}.{name}.rank{rank}of{degree}",
                    part.forests, m.branch.root_q256, part.code or ConvCode(),
                    superblock=m.geometry.superblock_columns, container=m.branch.container,
                    fixture_id=wire_fixture_id(m.encoder_fixture_id))
            local_roles.append((name,rows,blob))
        yield local_roles


def catalog_rank_sizes(plan, module, info, records):
    from itertools import groupby
    units = {r["tensor"]: unit for r, unit in zip(info["source_roles"], info["member_order"], strict=True)}
    ranks = [[] for _ in range(plan["tensor_parallel"])]
    for _, group in groupby(zip(info["roles"], records, strict=True), key=lambda pair: pair[0].get("wire")):
        roles, blobs = [], []
        for role, record in group:
            blob = Path(record["rel_path"]).read_bytes()
            require(len(blob) == record["blob_bytes"], "catalog blob size differs")
            roles.append(role | {"cached_blob_sha256": record["blob_sha256"]})
            blobs.append(blob)
        for rank, parts in zip(ranks, _rank_roles(plan, module, units, roles, blobs), strict=True):
            rank.extend(len(blob) for _, _, blob in parts)
    return ranks


def producer_rank_frames(plan, modules, checkpoint):
    """Cut each exported frame with the Tessera loader and attest the framed rank bytes."""
    from safetensors import safe_open
    from tessera.checkpoint_identity import source_inventory
    from tessera.fused_frame import pack_fused, parse_fused
    degree = plan["tensor_parallel"]
    by_rank = [{} for _ in range(degree)]
    inventory = source_inventory(checkpoint)
    for module, info in modules.items():
        units = {r["tensor"]:name for r,name in zip(info["source_roles"], info["member_order"], strict=True)}
        frames = defaultdict(list)
        for role in info["roles"]:
            frames[role.get("wire", info["source_module"]+".wire_bytes")].append(role)
        for key, roles in frames.items():
            with safe_open(checkpoint/inventory[key], framework="pt", device="cpu") as reader:
                parent = reader.get_tensor(key).numpy().tobytes()
            members = parse_fused(parent)
            require([(v.name, v.rows) for v in members] == [(r["role"], r["rows"]) for r in roles],
                    f"producer frame role differs at {key}")
            for rank, local_roles in enumerate(_rank_roles(plan, module, units, roles, [v.blob for v in members])):
                frame = pack_fused(local_roles)
                by_rank[rank].setdefault(module,{})[key] = dict(bytes=len(frame), sha256=bytes_sha256hex(frame),
                    parent_sha256=bytes_sha256hex(parent), roles=[[n,r,bytes_sha256hex(b)] for n,r,b in local_roles])
    return by_rank


def measure_activation_k(operators):
    from tessera.serving.scheme import BF16_ACTIVATION_CONTRACT, require_full_activation_k

    verdicts = {}
    for fmt, operator in operators.items():
        verdicts[fmt] = {}
        for label, sharded in (("full_k", False), ("sharded_k", True)):
            refusal = None
            if operator not in (None, BF16_ACTIVATION_CONTRACT):
                try:
                    require_full_activation_k(fmt, operator, sharded)
                except ValueError as exc:
                    refusal = str(exc)
            verdicts[fmt][label] = refusal
    return verdicts


if __name__ == "__main__":
    if sys.argv[1:] == ["activation-k"]:
        serve_runtime_request(lambda r: measure_activation_k(r["operators"]))
    else:
        require(len(sys.argv) == 1, "unknown rank-frame command")
        serve_runtime_request(lambda r: producer_rank_frames(r["plan"], r["modules"], Path(r["checkpoint"])))
