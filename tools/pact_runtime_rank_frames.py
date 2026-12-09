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


def _embedding_rank_frames(degree, info, member, parent):
    """Each rank reads the whole embedding frame and gathers the rows of its vocabulary partition."""
    from tessera.vocab_geometry import embedding_partition
    from prismaquant.pact_checkpoint_files import role_blob_evidence

    field, read = role_blob_evidence(info)
    require(read(member.blob) == info["roles"][0][field], "producer frame blob differs")
    digest = bytes_sha256hex(parent)
    for rank in range(degree):
        _, start, stop = embedding_partition(member.rows, degree, rank)
        yield dict(bytes=len(parent), sha256=digest, parent_sha256=digest,
                   roles=[[member.name, stop - start, bytes_sha256hex(member.blob)]])


def producer_role_rank_sizes(plan, module, unit, role, blob):
    """Capture the bytes of one wire role on each rank during Stage 1 encoding."""
    return [len(parts[0][2]) for parts in _rank_roles(plan, module, {role["tensor"]: unit}, [role], [blob])]


def _role_rank_sizes(request):
    root = Path(request["root"])
    return {name: producer_role_rank_sizes(request["plan"], request["module"], entry["unit"],
                                          entry["role"], (root / name).read_bytes())
            for name, entry in request["entries"].items()}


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
            if info.get("structure") == "embedding_gather":
                rows = _embedding_rank_frames(degree, info, *members, parent)
            else:
                rows = (dict(bytes=len(frame), sha256=bytes_sha256hex(frame), parent_sha256=bytes_sha256hex(parent),
                             roles=[[n,r,bytes_sha256hex(b)] for n,r,b in local_roles])
                        for local_roles in _rank_roles(plan, module, units, roles, [v.blob for v in members])
                        for frame in [pack_fused(local_roles)])
            for rank, row in enumerate(rows):
                by_rank[rank].setdefault(module,{})[key] = row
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
    elif sys.argv[1:] == ["role-rank-sizes"]:
        serve_runtime_request(_role_rank_sizes)
    else:
        require(len(sys.argv) == 1, "unknown rank-frame command")
        serve_runtime_request(lambda r: producer_rank_frames(r["plan"], r["modules"], Path(r["checkpoint"])))
