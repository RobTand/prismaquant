"""Cut producer and mounted checkpoint frames with the serving runtime's TP slicer."""
from collections import defaultdict
from pathlib import Path
import sys

from prismaquant.digests import bytes_sha256hex
from prismaquant.pact_campaign_io import require, serve_runtime_request


def producer_rank_frames(plan, modules, checkpoint):
    """Cut each exported frame with the Tessera loader and attest the framed rank bytes."""
    from safetensors import safe_open
    from tessera.checkpoint_identity import source_inventory
    from tessera.fused_frame import pack_fused, parse_fused
    from tessera.manifest import wire_fixture_id
    from tessera.serving.sharding import plan_shard, shard_parsed_roles
    from tessera.unit_artifact import build_unit_artifact
    from tessera.unit_codec import parse_unit_artifact
    from tessera.trellis import ConvCode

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
            geometry, parsed, out_rows, widths = [], [], [], set()
            for member, role in zip(members, roles, strict=True):
                require((member.name,member.rows,bytes_sha256hex(member.blob)) ==
                        (role["role"],role["rows"],role["cached_blob_sha256"]), f"producer frame role differs at {key}")
                full_rows = role.get("source_rows",role["rows"])
                rows, cols = plan["rank_shapes"][units[role["tensor"]]]
                local, rem = divmod(rows*member.rows, full_rows)
                require(not rem and local > 0, f"rank shape cannot split {key}/{member.name}")
                geometry.append((member.name, member.rows))
                widths.add((role["cols"],cols))
                out_rows.append(local)
                parsed.append((member.name, parse_unit_artifact(member.blob)))
            (full_cols,cols), = widths
            for rank in range(degree):
                cut = plan_shard(module, roles=geometry, columns=full_cols, out_partitions=out_rows,
                    in_size=cols, tp_rank=rank, tp_size=degree, input_size=full_cols,
                    output_size=sum(r for _,r in geometry))
                local_roles = []
                for member, (_, original), (name, part), rows in zip(
                        members, parsed, shard_parsed_roles(parsed,cut), out_rows, strict=True):
                    blob = member.blob
                    if part is not original:
                        m = original.manifest
                        _, _, blob = build_unit_artifact(part.unit, f"{module}.{name}.rank{rank}of{degree}",
                            part.forests, m.branch.root_q256, part.code or ConvCode(),
                            superblock=m.geometry.superblock_columns, container=m.branch.container,
                            fixture_id=wire_fixture_id(m.encoder_fixture_id))
                    local_roles.append((name,rows,blob))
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
