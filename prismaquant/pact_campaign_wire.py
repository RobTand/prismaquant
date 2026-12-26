"""Encode a bounded wire shard and verify its receipt in the capture image."""
from collections import defaultdict
from dataclasses import asdict
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack, closing, contextmanager
from inspect import Parameter, signature
from itertools import batched, groupby
from pathlib import Path
import os

from .activation_operators import ACTIVATION_OPERATORS, grid_activation_contract, requires_input_global_scale, resolve_activation_contract, weight_format
from .wire_producer_contract import PRODUCER_IMAGE_ENV, TESSERA_PRODUCER_TARGET, probed_wire_gpu_arch, wire_producer_images
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex, is_sha256hex
from .io_engine import ENGINE, ordered_io_windows, submit_tracked
from .pqx_backend import validate_pqx_decoder
from .urtq_lane import pqx_format, render_production as render_urtq, trellis_lane
from .urtq_spec import QUANT_FORMAT as URTQ_FORMAT, urtq_linear_bytes, format_urtq_name, is_urtq_format_name
from .exl3_lane import descriptor_for_format, render_production as render_exl3
from .pqx_pool import CacheKey, PqxReader
from .pqx_spec import COMPAT_STRICT, NATIVE_LEAF_FORMATS, resolve_cohort_capabilities, trellis_linear_bytes
from .pact_campaign_io import bind_source, campaign_fit_draw, campaign_json, require_fit_calibration, shard_suffix, require_hessian_source, measured_environment, pin, read_pin, require, routed_hessian_policy, write, require_spark_host
from .pact_campaign_plan import (
    WINDOW_POLICY_KEYS, expected_recipe_window_source, output_head_tensor, refinement_blocks, requested_formats,
    require_tessera_plan, require_window_fields, require_wire_damping, require_wire_window_source,
    wire_damping_policy, wire_scale_policy, wire_window_policy,
)
from .pact_wire_catalog import allowed_producers, check_origin, check_wire_origins, join_wire_catalogs, physical_identity, physical_wire_copies, producer_ref
from .pact_campaign_io import catalog_roles, expected_wire_producer, require_wire_producer_receipt, publish_wire, qualified_image, require_wire_host, role_digest, wire_roles
from .fold_alias import base_format, is_fold


def shard_roster(plan, topo, spec, *, blocks=None):
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different wire topology")
    block, = [b for b in (blocks if blocks is not None else refinement_blocks(plan, topo, spec, Path("."))) if b["module"] == spec["block"]]
    start, end = spec["start"], spec["end"]
    require(0 <= start < end <= len(block["members"]), "invalid wire shard bounds")
    if "unit_formats" not in spec:
        return block, block["members"][start:end], [fmt for _, fmt in block["candidate_formats"]]
    selected = requested_formats(block, block["members"][start:end], spec["unit_formats"])
    return block, list(selected), list(dict.fromkeys(f for menu in selected.values() for f in menu))


def campaign_rosters(plan, topology, spec, stage, base=Path(".")):
    blocks = refinement_blocks(plan, topology, spec, base)
    fields = {"block", "start", "end"}
    if stage == "Stage 1":
        fields.add("wire_shard")
    if "shards" not in spec:
        return [(spec, *shard_roster(plan, topology, spec, blocks=blocks))]
    require(not fields & spec.keys(), f"bundled {stage} has single shard fields")
    items = spec["shards"]
    require(isinstance(items, list) and items, f"empty or invalid {stage} shards")
    common = {k: v for k, v in spec.items() if k != "shards"}
    rosters, seen = [], set()
    for item in items:
        require(isinstance(item, dict) and item.keys() - {"unit_formats"} == fields, f"invalid {stage} sub-shard")
        sub_spec = common | item
        block, members, formats = shard_roster(plan, topology, sub_spec, blocks=blocks)
        require(len(set(members)) == len(members) and seen.isdisjoint(members), f"overlapping {stage} shard members")
        require(stage != "wire-shard" or "unit_formats" in item or block["module"] not in plan["stacks"], "bundled wire shard contains a MoE stack")
        seen.update(members)
        rosters.append((sub_spec, block, members, formats))
    return rosters


def campaign_source(plan, spec, base, output, *, receipt=True):
    """Identify the source checkpoint and bind it to the plan. A teacher reload identifies it again
    (``receipt=False``): the job's one digest receipt is already written."""
    from tessera.serving_parts import source_identity
    from tessera.source_digest_cache import SourceDigestCache

    path = Path(spec["source_digest_cache"])
    path.mkdir(exist_ok=True, parents=True)
    source = Path(plan["model"])
    cache = SourceDigestCache(path, source=source)
    identity = source_identity(source, workers=1, digest_cache=cache)
    bind_source(plan, identity, read_pin(base, spec["source_files"]))
    if receipt:
        write(output, "source_digest_receipt.json", codec.encoded(cache.receipt()))
    return identity


def _hout_unit(plan, member):
    expert = plan["expert_units"].get(member)
    tensor = expert["tensor"] if expert else plan["source_keys"][member]
    return tensor.removesuffix(".weight")


def _load_hout_diags(base, spec, units, prefix=""):
    from tessera import activation_source
    from .pact_campaign_io import read_tensors

    ref = spec[prefix + "hout_diags"]
    subset = getattr(activation_source, "load_hout_diags_subset", None)
    if units is None or not callable(subset):
        return read_tensors(base, ref), None
    units = set(units)
    index = None
    if prefix + "hout_diags_index" in spec:
        index = read_pin(base, spec[prefix + "hout_diags_index"])
        require(isinstance(index, dict) and index.get("file_sha256") == ref["sha256"],
                "hout_diags index differs from the file pin")
    return subset(pin(base, ref).path, sorted(units), expected_file_sha256=ref["sha256"], index=index), units


@contextmanager
def _wire_activation(plan, spec, base, units=None, *, mtp=False, ldlq_sigma=None):
    from tessera.export import ActivationSource
    from .pact_campaign_fisher import validate_diags
    from .tessera_reuse_authority import CANONICAL_CAPTURE

    prefix = "mtp_" if mtp else ""
    hessian = pin(base, spec[prefix + "hessian_reference"])
    require(hessian.path.name.endswith(".references.json") and file_sha256hex(hessian.path) == hessian.sha256,
            "expected a pinned fit Hessian reference")
    ref = spec.get(prefix + "hout_diags")
    require(prefix + "hout_diags" not in spec or isinstance(ref, dict), "invalid hout_diags pin")
    settings = {} if ldlq_sigma is None else dict(ldlq_sigma=ldlq_sigma)
    if ref is not None:
        require(hasattr(ActivationSource, "hout_identity"),
                "hout_diags requires a Tessera ActivationSource with output row weights")
        settings["hout_diags"], units = _load_hout_diags(base, spec, units, prefix)
    activation = ActivationSource.from_capture(hessian.path, canonical_capture=CANONICAL_CAPTURE, **settings)
    with activation.hessians as owner:
        require(owner.document_sha256 == hessian.sha256, "opened Hessian reference differs from pin")
        identity = owner.canonical_manifest()["identity"]
        require_hessian_source(plan, read_pin(base, spec["source_files"]), identity["source_files"])
        require(identity.get("hout_diag_sha256") == (ref["sha256"] if ref else None),
                "hout_diags differ from the Hessian capture")
        if ref is not None:
            shapes = identity["units"]
            if units is not None:
                require(units <= shapes.keys(), "hout_diags differ from the Hessian unit roster")
                shapes = {name: shapes[name] for name in units}
            validate_diags(settings["hout_diags"], shapes)
        _, calibration = campaign_fit_draw(plan, spec, base)
        require_fit_calibration(plan, activation.provenance, calibration)
        yield activation


@contextmanager
def _wire_activations(plan, spec, base, owners, members, *, mtp=False):
    """Open one activation source per planned LDLQ sigma. ``members`` maps each module to the units it encodes.
    A sigma is part of each wire's input identity, so a prior wire is reused only at its own sigma."""
    damping = wire_damping_policy(plan, spec)
    sigma = {m: damping.get("routed_moe" if m in owners["stacks"] else "dense") for m in members}

    def units(s):  # Read lazily: only an output-Fisher map needs the unit names.
        return (_hout_unit(owners, n) for m, names in members.items() if sigma[m] == s for n in names)

    with ExitStack() as stack:
        sources = {s: stack.enter_context(_wire_activation(
            plan, spec, base, units(s), **({"mtp": True} if mtp else {}), **({} if s is None else {"ldlq_sigma": s})))
            for s in dict.fromkeys(sigma.values())}
        yield lambda module: sources[sigma[module]]


def _wire_provenance(plan, spec):
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    images = wire_producer_images(plan.get("environment"), spec.get("environment"))
    if images:
        platform = spec.get("producer_platform")
        require(platform in images, "missing wire producer platform")
        require_wire_host(spec["producer_platform"])
    else:
        require("producer_platform" not in spec, "unbound wire producer platform")
        require_spark_host()
    measured_environment(plan, spec, "producer" if images else "serving")
    require_pinned_tessera_runtime()
    if plan.get("environment"):
        qualified_image(plan, spec["environment"]["serving"]["image"])
    if not images and PRODUCER_IMAGE_ENV not in os.environ:
        return None  # Historical single-image jobs.
    import tessera
    import torch

    expected = expected_wire_producer(plan, spec)
    require(Path(tessera.__file__).resolve() == TESSERA_PRODUCER_TARGET / "tessera/__init__.py",
            "wire producer imported Tessera outside the pinned source mount")
    require(torch.cuda.device_count() == 1, "wire producer requires one visible GPU")
    observed = dict(expected, image=os.environ.get(PRODUCER_IMAGE_ENV), gpu_arch=probed_wire_gpu_arch(torch))
    require(observed == expected, "wire producer image or GPU differs from the campaign")
    return observed


def wire_shard(spec, base, output, *, device="cuda"):
    plan = read_pin(base, spec["plan_inputs"])
    producer = _wire_provenance(plan, spec)
    rosters = campaign_rosters(plan, read_pin(base, spec["topology"]), spec, "wire-shard", base)
    prior = None
    if "prior_catalog" in spec:
        document = read_pin(base, spec["prior_catalog"])
        for field in ("plan_inputs", "source_files", "hessian_reference", "hout_diags"):
            require(document.get(field) == spec.get(field), f"prior wire catalog differs on {field}")
        prior = document["catalog"]
    bundled = "shards" in spec
    require(not bundled or not (output.parent.is_symlink() or output.is_symlink()), "bundle output directory must not be a symlink")
    units = defaultdict(list)
    for _, block, members, _ in rosters:
        units[block["module"]].extend(members)
    with _wire_activations(plan, spec, base, plan, units) as activation:
        checkpoint = _wire_checkpoint(plan, spec, base, output)
        refs = []
        for sub, block, members, formats in rosters:
            directory = output / shard_suffix(sub) if bundled else output
            require(not bundled or not directory.is_symlink(), "wire shard directory must not be a symlink")
            ref = _encode_wire_shard(plan, sub, base, directory, device, block, members, formats, activation(block["module"]),
                                     checkpoint=checkpoint, producer=producer, prior=prior)
            refs.append(dict(ref, path=str(directory.relative_to(output) / ref["path"])))
        if bundled:
            ref = write(output, "bundle.json", codec.encoded(dict(shards=refs)))
            write(output, "bundle.pin.json", codec.encoded(ref))


def _dense_partitions(config, owner, runtime, rows, *, head_tensor):
    from tessera.export_serving import (
        MTP_TENSOR, construction_owner, mapped_head_owner, offered_head_owners, output_partitions,
        partition_members, source_padding_rows,
    )

    census = construction_owner(config)(owner)
    sizes = output_partitions(census, owner) if census else None
    if (sizes is not None and MTP_TENSOR.match(owner) and owner.endswith(".self_attn.qkv_proj")
            and len(sizes) == len(rows) + 1):
        sizes = sizes[:-1]
    if head_tensor in rows:
        require(rows.keys() == {head_tensor} and head_tensor == owner + ".weight"
                and mapped_head_owner(census, head_tensor, offered_head_owners(census)) == runtime,
                f"construction census differs from the output head plan for {owner}")
    else:
        require(sizes, f"construction census lacks output partitions for {owner}")
    members = list(rows)
    return partition_members(owner, members, rows, sizes, padding_rows=source_padding_rows(owner, members, config))


def _capture_rank_sizes(plan, module, output, pending):
    from .pact_campaign_io import runtime_command

    entries = {record["file"]: dict(unit=unit, role=role) for unit, role, record in pending}
    geometry = dict(tensor_parallel=plan["tensor_parallel"],
                    rank_shapes={unit: plan["rank_shapes"][unit] for unit, _, _ in pending})
    sizes = runtime_command(["-m", "tools.pact_runtime_rank_frames", "role-rank-sizes"],
                            dict(plan=geometry, module=module, root=str(output), entries=entries))
    for _, _, record in pending:
        record["rank_blob_bytes"] = sizes[record["file"]]


def _wire_checkpoint(plan, spec, base, output):
    from .pact_campaign_io import loader_inventory

    source = Path(plan["model"])
    loader_inventory(source, readonly=True)
    return campaign_json((source / "config.json").read_bytes()), campaign_source(plan, spec, base, output)["tensors"]


@contextmanager
def _wire_sources(source, checkpoint, device):
    """Open each shard once per module or packed expert tensor."""
    import torch
    from safetensors import safe_open
    from tessera.tensor_digest import tensor_identity
    from .fp8_block_decode import dequant_fp8_block_weight, dequant_mxfp4_block_weight, scale_values
    from .source_read_plan import source_descriptor

    model, source_map = checkpoint
    files = {}
    with ExitStack() as stack:
        def shard(key):
            require(key in source_map, f"missing checkpoint tensor {key}")
            path = source_map[key]
            if path not in files:
                files[path] = stack.enter_context(safe_open(source / path, framework="pt", device="cpu"))
            return files[path]

        def metadata(key):
            view = shard(key).get_slice(key)
            return dict(shape=view.get_shape(), dtype=view.get_dtype())

        def describe(key):
            return source_descriptor(key, source_map, model, metadata=metadata)

        def read(key):
            desc = describe(key)
            weight = shard(key).get_tensor(key)
            if desc.scale_key is None:
                return weight, {}
            scale = shard(desc.scale_key).get_tensor(desc.scale_key)
            factors = scale_values(scale)
            require(torch.isfinite(factors).all() and (desc.scale_direction != "divide" or factors.ne(0).all()),
                    f"{desc.scale_key}: expected finite scales and nonzero divisors")
            # Decode before slicing. A fused role can start inside a block.
            arithmetic = dict(cast_multiply_order=desc.cast_multiply_order, scale_direction=desc.scale_direction)
            if desc.packing_axis is None:
                decoded = dequant_fp8_block_weight(weight.to(device), scale, desc.block_shape, name=key, **arithmetic)
                kind = "native_fp8"
            else:
                decoded = dequant_mxfp4_block_weight(weight.to(device), scale.to(device), **arithmetic)
                kind = "native_mxfp4"
            return decoded, {kind: dict(weight=tensor_identity(weight), scale=tensor_identity(scale),
                                        scale_key=desc.scale_key, block=list(desc.block_shape), **arithmetic)}

        yield read, lambda key: describe(key).logical_shape


def _dense_roles(plan, spec, base, owner, runtime, shapes, model, entries):
    from tessera.export_serving import read_input_scales, validate_nvfp4_dense_input_scales

    rows = {key: shape[0] for key, shape in shapes.items()}
    parts = _dense_partitions(model, owner, runtime, rows, head_tensor=output_head_tensor(plan))
    partitions, scales = defaultdict(list), {}
    for part in parts:
        require(not part.padding_rows, f"{owner} needs padded source wires")
        partitions[part.tensor].append(part)
    if len(parts) > len(rows):
        for fmt, entry in entries.items():
            operator = grid_activation_contract(entry["grid"], entry.get("activation_contract"))
            if requires_input_global_scale(operator):
                ref = pin(base, spec["input_scales"])
                inputs, digest = read_input_scales(ref.path)
                require(digest == ref.sha256, "dense slice input scales differ")
                scales[fmt] = validate_nvfp4_dense_input_scales(
                    {owner: list(rows)}, {}, inputs, ref.path, operators=dict.fromkeys(rows, operator))[owner]
    return partitions, scales


_CPU_CHUNK_BYTES = 512 << 20


def _wire_chunk_budget(device):
    import torch

    if torch.device(device).type == "cuda":
        try:
            free, total = torch.cuda.mem_get_info(device)
        except (RuntimeError, AssertionError):
            pass
        else:
            return min(4 << 30, min(free, total) // 6)
    return _CPU_CHUNK_BYTES


def _wire_room(device, nbytes):
    """Whether a second wire input fits now beside the caller's. The chunk budget itself is read only once.

    The allocator returns its spare blocks before it fails, so they count as free. An eighth of the pool stays free."""
    import torch
    from .memory_management import cuda_memory_info

    info = cuda_memory_info(torch.device(device)) if torch.device(device).type == "cuda" else None
    if info is None:
        return True
    free, total = info
    return nbytes + total // 8 <= free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _wire_chunks(units, shapes, plane_count, *, batch_cap=None, budget_bytes=_CPU_CHUNK_BYTES, hessian_key=None):
    # Budget both weights and one Hessian and LDL factor per distinct metric and plane.
    limit = 16
    if batch_cap is not None:
        require(type(batch_cap) is int and batch_cap > 0, "invalid MoE batch cap")
        limit = min(limit, batch_cap)

    def geometry(unit):
        i, tensor, routed = unit
        rows, cols = (routed["rows"], routed["cols"]) if routed else shapes[tensor]
        if hessian_key is None:
            return rows, cols, i, None
        return rows, cols, hessian_key(unit), (routed.get("group"), routed.get("expert"))

    chunk, seen, size, shape = [], set(), 0, None
    for (rows, cols, key, _), siblings in groupby(units, geometry):
        weight, metric = 8 * rows * cols, 8 * plane_count * cols * cols
        # Keep siblings together across odd caps and byte boundaries when they fit.
        width = min(limit, max(1, (budget_bytes - metric) // weight))
        for group in batched(siblings, width):
            cost = len(group) * weight
            if chunk and (len(chunk) + len(group) > limit or
                          (hessian_key is not None and (rows, cols) != shape) or
                          size + cost + (0 if key in seen else metric) > budget_bytes):
                yield chunk
                chunk, seen, size = [], set(), 0
            shape = rows, cols
            chunk.extend(group)
            size += cost + (0 if key in seen else metric)
            seen.add(key)
    if chunk:
        yield chunk


def _copy_stream(device):
    """A discrete device gets its own stream for input copies. Unified memory copies nothing, so it keeps the caller's."""
    import torch
    from .memory_management import capability

    if torch.device(device).type != "cuda":
        return None, None
    current = torch.cuda.current_stream(device)
    return current, current if capability(device).unified else torch.cuda.Stream(device=device)


def _prefetch_chunks(chunks, prepare, device, *, charge=lambda chunk: 0, limit=0, admit=lambda chunk: True):
    """Keep two inputs: the caller's and the next one on the I/O worker. Join it before closing the source.

    ``charge(chunk)`` bounds both by ``limit`` bytes, and ``admit(chunk)`` reads the memory of the moment. An input
    that does not fit waits until the caller drops its own. No copy is in flight after the walk ends."""
    import torch
    from torch.utils._pytree import tree_iter

    # The worker alone reads the checkpoint and activation state. Native decode and hashing run on CPU.
    current, copies = _copy_stream(device)
    side = copies is not None and copies is not current

    def load(chunk):
        from traceback import clear_frames

        try:
            with torch.cuda.stream(copies):
                return [prepare(chunk), copies.record_event() if side else None]
        except BaseException as error:
            # A future retains its exception, including any partial input tensors.
            clear_frames(error.__traceback__)
            raise

    chunks, admitted = iter(chunks), []

    def feed():
        while admitted:
            yield admitted.pop()

    try:
        with closing(ordered_io_windows(feed(), lambda pool, chunk: lambda: pool.submit(load, chunk), workers=1)) as tasks:
            def start(chunk):
                admitted.append(chunk)
                return next(tasks)[1]

            following = next(chunks, None)
            held, pending = (0, None) if following is None else (charge(following), start(following))
            while pending is not None:
                result = pending.result()
                inputs, done = result
                result.clear()  # The finished future must not hold the input.
                if done is not None:  # The caller's kernels run after the copies, and the copies' memory outlives them.
                    current.wait_event(done)
                    for tensor in tree_iter(inputs):
                        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                            tensor.record_stream(current)
                    tensor = None  # The next load must not start beside the last leaf.
                following = next(chunks, None)
                ahead = 0 if following is None else charge(following)
                pending = start(following) if following is not None and held + ahead <= limit and admit(following) else None
                yield inputs
                del inputs
                if following is not None and pending is None:
                    pending = start(following)
                held = ahead
    finally:
        if side:  # The joined worker only queued its copies. They still read the sources that the caller closes next.
            copies.synchronize()


def _expert_metrics(units, activation):
    """Plan from commitments. The reader still verifies each sibling's capture."""
    from tessera.tensor_digest import tensor_identity

    owner = activation.hessians
    metrics = {}
    for i, tensor, _ in units:
        name = activation.unit_name(tensor)
        identity = owner.commitment(name) if hasattr(owner, "commitment") else tensor_identity(owner[name])
        metrics[i] = identity["sha256"]
    return metrics


def _expert_identity(activation):
    """Let Tessera verify its first Hessian commitment without hashing the source twice."""
    from functools import wraps
    from tessera.cached_unit import CachedUnitIdentity
    from tessera.export_serving import cached_input_identity

    # For its witness Tessera requests the same projection with and without
    # calibration. It reconstructs calibration from the commitment and compares
    # it to the full identity. Only reuse source fields within that one call.
    base = None

    def derive(*args, activation, **options):
        nonlocal base
        if base is None:
            base = cached_input_identity(None, *args, activation=activation, **options)
            return base
        require(activation is None, "unexpected second calibrated identity")
        return dict(base, calibration=None)

    committed = CachedUnitIdentity(derive, activation)

    @wraps(committed, updated=())
    def identity(*args, **options):
        nonlocal base
        try:
            return committed(*args, **options)
        finally:
            base = None

    return identity


def _option_target(fn):
    if getattr(fn, "__module__", None) == "tessera.export" and any(
            p.kind == Parameter.VAR_KEYWORD for p in signature(fn).parameters.values()):
        from tessera import linear_encoding

        name = fn.__name__
        name = {"encode_linear": "encode_linear_planes", "encode_linears": "encode_linears_planes"}.get(name, name)
        inner = getattr(linear_encoding, name, None)
        if callable(inner):
            return inner
    return fn


def _accepts_option(fn, key):
    return any(p.kind == Parameter.VAR_KEYWORD or (p.name == key and p.kind != Parameter.POSITIONAL_ONLY)
               for p in signature(_option_target(fn)).parameters.values())


def _require_options(fn, *policies):
    for key in dict.fromkeys(k for policy in policies for k in policy):
        require(_accepts_option(fn, key), f"Tessera does not support {key} on {fn}")


def _format_scale_policy(policy, grid, recipe, *, fmt=None, encode=None):
    from .activation_operators import candidate_scale_group_k
    from tessera.manifest import ScalePlaneKind

    if grid.name == "E2M1x2" and recipe.scale_plane == ScalePlaneKind.LUT:
        if isinstance(fmt, str) and (k := candidate_scale_group_k(fmt)):
            return dict(policy, scale_group_k=k)
        return policy
    options = {k: v for k, v in policy.items() if k == "scale_refit" or k in WINDOW_POLICY_KEYS}
    if grid.name == "E4M3":
        k = candidate_scale_group_k(fmt) if isinstance(fmt, str) else None
        require((recipe.scale_plane == ScalePlaneKind.MX) == (k is not None), "E4M3 scale_group_k differs from wire plane")
        if k is not None:
            key = "scale_group_k"
            if encode and not _accepts_option(encode, key):
                require(_accepts_option(encode, "group"), "Tessera cannot encode E4M3 MX scale_group_k or group")
                key = "group"
            options[key] = k
    return options


def _source_option(weight, *factories):
    from tessera.tensor_digest import tensor_identity

    if all(_accepts_option(fn, "source_identity") for fn in factories):
        return dict(source_identity=tensor_identity(weight))
    return {}


def _check_recipe(inputs, policy, *, recipe=None):
    # Tessera leaves the default four refits implicit and resolves grid and group together.
    recorded = inputs["recipe"]
    window = {k: policy[k] for k in WINDOW_POLICY_KEYS if k in policy}
    expected = expected_recipe_window_source(window, recorded if recipe is None else recipe)
    require_window_fields(recorded, expected, "Tessera identity")
    if recorded.get("grid") == "E4M3":
        plane = "mx" if "scale_group_k" in policy else "channel"
        require(recorded.get("scale_group_k") == policy.get("scale_group_k")
                and recorded.get("plane", recorded.get("scale_plane")) == plane
                and recorded.get("scale_plane", plane) == plane,
                "Tessera FP8 identity differs from the requested scale plane")
    for key, value in policy.items():
        if key in WINDOW_POLICY_KEYS:
            continue
        require(recorded.get(key, 4 if key == "scale_refit" else None) == value,
                f"Tessera identity does not bind {key}")


def _weighted_slice(activation, tensor, part, parent_rows, encoding_identity):
    """Only a producer that prices the same rows can attest their cache identity."""
    from tessera.tensor_digest import tensor_identity

    if getattr(activation, "hout_diags", None) is None:
        return {}
    require(all({"row_slice", "parent_rows"} <= signature(fn).parameters.keys() for fn in
                (activation.for_unit, activation.hout_identity, encoding_identity)),
            f"{tensor}: weighted dense row slices require Tessera row_slice support")
    rows = (part.row_offset, part.source_rows)
    key = activation.unit_name(tensor)
    wanted = tensor_identity(activation.hout_diags[key].narrow(0, *rows))
    settings = {"row_slice": rows, "parent_rows": parent_rows}
    require(activation.hout_identity(key, **settings) == wanted, f"{tensor}: wrong hout_diag slice identity")
    return settings


def _prepare_chunk(chunk, read, device, recipes, planes, activation, partitions, scales, requested,
                   *, metrics=None, derive=None, **policy):
    from copy import deepcopy
    import torch
    from .tessera_serving_runtime_pin import TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT
    from tessera.cached_unit import dense_role_input_identity, dense_role_name, encoding_input_identity
    from tessera.export_serving import cached_input_identity

    factories = (cached_input_identity, derive) if derive else (cached_input_identity,)
    policies = {fmt: _format_scale_policy(policy, grid, recipe, fmt=fmt) for fmt, (grid, _, recipe) in recipes.items()}
    for fn in factories:
        _require_options(fn, *(policies.values() or (policy,)))
    # The legacy factory hashes the weight on every call. Only its recipe varies by grid.
    legacy = not _accepts_option(cached_input_identity, "scale_group_k")
    aliases = defaultdict(list)
    for f, (fmt, (grid, rate, recipe)) in enumerate(recipes.items()):
        aliases[grid.name, rate, recipe, policies[fmt].get("scale_group_k")].append((f, fmt))
    prepared, shared = [], {}
    for i, tensor, routed in chunk:
        weight, binding = read(tensor, routed)
        weight = weight.contiguous()
        rows, cols = weight.shape
        whole_settings = None
        if metrics is not None and metrics[i] in shared:
            # A sibling still owns its verified capture and output Fisher vector.
            name = activation.unit_name(tensor)
            if hasattr(activation.hessians, "verified_identity"):
                activation.hessians.verified_identity(name)
            whole_settings = shared[metrics[i]]
            if activation.hout_diags is not None:
                whole_settings = {p: dict(extra, row_weight=activation.hout_diags[name])
                                  for p, extra in whole_settings.items()}
        for j, part in enumerate(partitions.get(tensor, (None,))):
            sliced = part is not None and (part.row_offset != 0 or part.source_rows != rows)
            settings = _weighted_slice(activation, tensor, part, rows, encoding_input_identity) if sliced else {}
            if whole_settings is None:
                whole_settings = {plane: activation.for_unit(tensor, cols, device, scale_plane=plane) for plane in planes}
                if metrics is not None:
                    shared[metrics[i]] = whole_settings
            extras = whole_settings
            if settings:  # One metric serves every slice of its tensor. Only the attested output weight is the slice's own.
                row_weight = activation.hout_diags[activation.unit_name(tensor)].narrow(0, *settings["row_slice"]).clone()
                extras = {plane: dict(extra, row_weight=row_weight) for plane, extra in extras.items()}
            role = weight.narrow(0, part.row_offset, part.source_rows) if sliced else weight
            name = dense_role_name(part, rows) if sliced else tensor
            rank_role = dict(role=routed["projection"] if routed else part.role, tensor=tensor,
                             rows=len(role), source_rows=rows, cols=cols)
            source = _source_option(role, *factories)
            base_key = None
            for group in aliases.values():
                fmt = group[0][1]
                if requested is not None:
                    group = [(f, fmt) for f, fmt in group if fmt in requested[i]]
                    if not group:
                        continue
                grid, rate, recipe = recipes[fmt]
                options = policies[fmt]
                if base_key is None:
                    fp32 = role.to(device).float()
                    if fp32.is_inference():
                        with torch.inference_mode(False):
                            fp32 = fp32.clone()
                key = () if legacy else (grid.name, recipe.scale_plane, options)
                if key != base_key or source or options:
                    base_key = key
                    if derive:
                        base = derive(role, tensor, routed, grid, rate, **source, **options)
                        require(base["calibration"]["hessian"]["sha256"] == metrics[i],
                                f"{tensor}: Hessian changed after wire planning")
                    else:
                        base = cached_input_identity(None, role, tensor, routed, grid, rate,
                                                     activation=activation, **settings, **source, **options)
                    _check_recipe(base, options, recipe=recipe)
                config = recipe.to_config()
                for f, alias in group:
                    inputs = deepcopy(base)
                    if not (source or options):
                        inputs["recipe"] = dict(grid=grid.name, q256=rate, **config)
                    identity = (dense_role_input_identity(inputs, part, rows, input_global_scale=scales.get(alias))
                                if sliced else inputs)
                    wire_key = codec.sha256(dict(producer=TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT,
                        name=name, recipe=config, grid=grid.name, q256=rate, inputs=physical_identity(identity),
                        **binding))
                    slot = ((i, f, j), rank_role, identity, binding)
                    prepared.append((fmt, (wire_key, name, identity), fp32, extras[recipe.scale_plane], slot))
    return prepared


def _column_scores(prepare, cache, weights, extras, options):
    transform = {k: options[k] for k in ("rotation", "with_diagonals") if k in options}
    tensors = ("ldl", "hessian_diag", "refit_metric", "row_weight")
    keys = [(id(w), *(id(extra.get(k)) for k in tensors), extra.get("ldl_block"), tuple(transform.items()))
            for w, extra in zip(weights, extras)]
    missing = {k: (w, extra) for k, w, extra in zip(keys, weights, extras) if k not in cache}
    if missing:
        batch, calibration = zip(*missing.values())
        per_unit = [{k: extra[k] for k in (*tensors, "ldl_block") if k in extra} for extra in calibration]
        scores = prepare(batch, per_unit=per_unit, **transform)
        cache.update(zip(missing, scores, strict=True))
    return [cache[k] for k in keys]


def _observed_option(fn, observed):
    if observed is not None and _accepts_option(fn, "observed_wire"):
        return dict(observed_wire=observed)
    return {}


def _encode_chunk(inputs, recipes, slots, submit, reuse, **policy):
    from tessera import export
    from tessera.export_serving import split_by_shared_schedule
    from tessera.manifest import ScalePlaneKind

    encode = export.encode_linears_planes
    policies = {fmt: _format_scale_policy(policy, grid, recipe, fmt=fmt, encode=encode) for fmt, (grid, _, recipe) in recipes.items()}
    _require_options(encode, *(policies.values() or (policy,)))
    prepare = getattr(export, "prepare_initial_lut_scales", None)
    fit = prepare and _accepts_option(encode, "initial_lut_scales")
    prepare_scores = getattr(export, "prepare_column_importance_scores", None)
    score = callable(prepare_scores) and _accepts_option(encode, "column_importance")
    starts, scores = {}, defaultdict(dict)
    prepared = defaultdict(lambda: defaultdict(list))
    for fmt, item, fp32, extra, slot in inputs:
        key, _, identity = item
        i, _, j = slot[0]
        if key not in slots and not (reuse and reuse(key, i, fmt, j, identity)):
            transform = {}
            if extra.get("diagonals") is not None:
                extra = {k: v for k, v in extra.items() if k != "with_diagonals"}
            elif score or (fit and recipes[fmt][2].scale_plane == ScalePlaneKind.LUT):
                extra = dict(extra)
                transform = {k: extra.pop(k) for k in ("half", "scale_headroom", "rotation", "with_diagonals") if k in extra}
                transform.setdefault("with_diagonals", False)
            prepared[fmt][fp32.shape, tuple(transform.items())].append((item, fp32, extra))
        slots[key].append(slot)
    for fmt in recipes:
        grid, rate, recipe = recipes[fmt]
        for (_, transform), group in prepared[fmt].items():
            for schedule in split_by_shared_schedule(group):
                for indices in batched(schedule, 16):
                    items, weights, extras = zip(*(group[k] for k in indices))
                    options = vars(recipe) | policies[fmt] | dict(transform)
                    if transform and fit and recipe.scale_plane == ScalePlaneKind.LUT:
                        binding = {k: options[k] for k in ("half", "scale_grid", "scale_group_k", "scale_headroom",
                                                          "rotation", "with_diagonals") if k in options}
                        keys = [(id(w), grid, tuple(binding.items())) for w in weights]
                        missing = {k: w for k, w in zip(keys, weights) if k not in starts}
                        if missing:
                            _require_options(prepare, binding)
                            planes = prepare(tuple(missing.values()), grid=grid, **binding)
                            starts.update(zip(missing, planes, strict=True))
                        options["initial_lut_scales"] = [starts[k] for k in keys]
                    if transform and score:
                        options["column_importance"] = _column_scores(prepare_scores, scores[grid, options.get("scale_group_k", options.get("group"))],
                                                                      weights, extras, options)
                    encoded = encode(weights, names=[item[1] for item in items],
                        per_unit=[dict(extra) for extra in extras], grid=grid, q256=rate, verify=True, **options)
                    for (key, _, identity), frame in zip(items, encoded, strict=True):
                        observed = getattr(frame[0], "observed_wire", None)
                        submit(key, frame[0].blob, identity, **_observed_option(submit, observed))
                    del encoded, frame, observed


def _write_role(output, filename, blob, identity, observed_wire=None):
    from tessera.cached_unit import make_unit_record

    record = make_unit_record(blob, identity, filename=filename, **_observed_option(make_unit_record, observed_wire))
    return _publish_role(output, blob, record, observed_wire)


def _record_storage(blob, record, observed_wire=None):
    from tessera.shared_alphabet import strip_shared_alphabet
    from .digests import bytes_sha256hex

    if record["identity"]["recipe"]["body"] == "window":
        stored, digest, _ = strip_shared_alphabet(blob, **_observed_option(strip_shared_alphabet, observed_wire))
        record.update(stored_blob_bytes=len(stored), stored_blob_sha256=bytes_sha256hex(stored),
                      shared_alphabet_sha256=digest)


def _publish_role(output, blob, record, observed_wire=None):
    _record_storage(blob, record, observed_wire)
    filename = record["file"]
    publish_wire(output / filename, record["blob_bytes"], record["blob_sha256"],
                 lambda path: write(path.parent, path.name, blob))
    return dict(record, rel_path=filename, source_wire_sha256=record["blob_sha256"])


@contextmanager
def _wire_writer(output, results):
    pending = {}
    queued_bytes = 0

    def collect(*, block):
        nonlocal queued_bytes
        if block:
            wait(pending, return_when=FIRST_COMPLETED)
        for future in tuple(pending):
            if future.done():
                wire_key, size = pending.pop(future)
                results[wire_key] = future.result()
                queued_bytes -= size

    def submit(wire_key, blob, identity, *, observed_wire=None):
        nonlocal queued_bytes
        size = len(blob)
        collect(block=False)
        while pending and (len(pending) >= 32 or queued_bytes + size > (256 << 20)):
            collect(block=True)
        observation = () if observed_wire is None else (observed_wire,)
        future = ENGINE.submit(_write_role, output, wire_key + ".tessera", blob, identity, *observation)
        pending[future] = wire_key, size
        queued_bytes += size

    try:
        yield submit
        while pending:
            collect(block=True)
    finally:
        wait([future for future in pending if not future.cancel()])


def _encode_wire_shard(plan, spec, base, output, device, block, members, formats, activation, *,
                       checkpoint=None, producer=None, prior=None):
    checkpoint = checkpoint or _wire_checkpoint(plan, spec, base, output)
    if "unit_formats" in spec:
        selected = requested_formats(block, block["members"][spec["start"]:spec["end"]], spec["unit_formats"])
        members, formats = list(selected), list(dict.fromkeys(f for menu in selected.values() for f in menu))
    catalog = _encode_module(plan, spec, base, output, device, block["module"], members, formats, activation, checkpoint,
                             block_members=block["members"], prior=prior, producer=producer)
    shard = dict(inputs=spec, catalog=catalog)
    if producer is not None:
        shard["producer"] = producer
    result = write(output, "wire-shard.json", codec.encoded(shard))
    write(output, "wire-shard.pin.json", codec.encoded(result))
    return result


def _encode_module(plan, spec, base, output, device, module, members, formats, activation, checkpoint, *,
                   mtp=False, block_members=(), prior=None, producer=None):
    require_tessera_plan(plan, "wire_shard")
    from tessera.export_serving import MOE_SOURCE_UNPACKED, grid_for, packed_expert_weight
    from .activation_operators import grid_family
    from .tessera_formats import tessera_served_wire_recipe
    from .pact_campaign_plan import format_entry

    owners = plan["mtp_plan"] if mtp else plan
    policy = wire_scale_policy(plan, spec) | wire_window_policy(plan, spec)
    entries = {fmt: plan["format_entries"][fmt] if not mtp and fmt in plan["format_entries"] else format_entry(fmt) for fmt in formats}
    kind = "routed_moe" if module in owners["stacks"] else "dense"
    recipes = {}
    for fmt in formats:
        entry = entries[fmt]
        grid, rate = grid_for(entry["grid"]), entry["q256"]
        require(type(rate) is int and rate > 0, "cached unit rung must be a positive integer")
        recipes[fmt] = grid, rate, tessera_served_wire_recipe(
            grid_family(grid.name), rate, structure=kind, scale_group_k=entry.get("scale_group_k"), refuse_unattested=False)
    require(len(recipes) == len(formats), "duplicate wire format")
    planes = tuple(dict.fromkeys(recipe.scale_plane for _, _, recipe in recipes.values()))
    requested = [set(spec["unit_formats"][n]) for n in members] if "unit_formats" in spec else None
    by_source = defaultdict(list)
    for i, name in enumerate(members):
        routed = owners["expert_units"].get(name)
        tensor = routed["tensor"] if routed else owners["source_keys"][name]
        by_source[routed["source_tensor"] if routed else tensor].append((i, tensor, routed))

    geometry = by_source.keys()
    if requested is not None and kind == "dense":
        geometry = [owners["source_keys"][n] for n in block_members]
    source = Path(plan["model"])
    slots, physical = defaultdict(list), {}
    reuse = None
    if prior is not None:
        from shutil import copyfile
        producers = allowed_producers(plan, spec, producer, expected_wire_producer)
        def reuse(key, i, fmt, j, identity):
            copies = physical_wire_copies(prior, fmt, members[i])
            if not copies:
                return False
            for row in copies[j]:
                path = Path(row["rel_path"])
                if (row.get("weight_wire_key") == key and path.is_file()
                        and physical_identity(row["identity"]) == physical_identity(identity)):
                    if producer is not None:
                        if "producer" not in row:
                            continue
                        check_origin(row, producers)
                    elif "producer" in row:
                        continue
                    filename = key + ".tessera"
                    publish_wire(output / filename, row["blob_bytes"], row["blob_sha256"],
                                 lambda dest: copyfile(path, dest), source=path)
                    physical[key] = dict(row, file=filename, rel_path=filename)
                    if (identity["recipe"]["body"] == "window"
                            and not {"stored_blob_bytes", "stored_blob_sha256", "shared_alphabet_sha256"} <= row.keys()):
                        _record_storage((output / filename).read_bytes(), physical[key])
                    if producer is not None:
                        physical[key]["copied_by"] = producer
                    return True
            return False
    budget, parts = _wire_chunk_budget(device), {}

    def encode(units, read, *, shapes=None, parts=None, scales=None, metrics=None, derive=None):
        def prepare(chunk):
            return _prepare_chunk(chunk, read, device, recipes, planes, activation, parts or {}, scales or {},
                                  requested, metrics=metrics, derive=derive, **policy)

        cap = spec.get("moe_batch_cap") if kind == "routed_moe" else None
        chunks = _wire_chunks(units, shapes, len(planes), batch_cap=cap, budget_bytes=budget,
                              hessian_key=(lambda unit: metrics[unit[0]]) if metrics is not None else None)

        def geometry(chunk):
            return [((u["rows"], u["cols"]) if u else shapes[tensor], metrics[i] if metrics else i) for i, tensor, u in chunk]

        def charge(chunk):
            """The bytes that ``_wire_chunks`` budgets: both weights, and a Hessian and LDL factor per metric and plane."""
            sizes = geometry(chunk)
            return (sum(8 * rows * cols for (rows, cols), _ in sizes)
                    + 8 * len(planes) * sum(cols**2 for cols in {key: cols for (_, cols), key in sizes}.values()))

        def admit(chunk):
            """The second input also needs the four FP32 planes of one factorization at a time."""
            return _wire_room(device, charge(chunk) + 16 * max(cols for (_, cols), _ in geometry(chunk))**2)

        with closing(_prefetch_chunks(chunks, prepare, device, charge=charge, limit=2 * budget, admit=admit)) as ready:
            for inputs in ready:
                try:
                    _encode_chunk(inputs, recipes, slots, submit, reuse, **policy)
                finally:
                    del inputs

    with _wire_writer(output, physical) as submit:
        if kind == "dense":
            with _wire_sources(source, checkpoint, "cpu") as (read, shape):
                shapes = {key: shape(key) for key in geometry}
                owner = module if mtp else plan["producer_modules"][module]
                parts, scales = _dense_roles(plan, spec, base, owner, owners["runtime_modules"][module], shapes, checkpoint[0], entries)
                encode((u for units in by_source.values() for u in units), lambda tensor, _: read(tensor),
                       shapes=shapes, parts=parts, scales=scales)
        else:
            unpacked = []
            for key, units in by_source.items():
                if len(units) == 1 and units[0][2]["source_layout"] == MOE_SOURCE_UNPACKED:
                    unpacked.extend(units)
                    continue
                with _wire_sources(source, checkpoint, "cpu") as (read, _):
                    packed, binding = read(key)
                    try:
                        encode(units, lambda _, unit: (packed_expert_weight(packed, unit), binding))
                    finally:
                        del packed
            if unpacked:
                with _wire_sources(source, checkpoint, "cpu") as (read, _):
                    def read_expert(_, unit):
                        weight, binding = read(unit["source_tensor"])
                        return packed_expert_weight(weight, unit), binding

                    if spec.get("moe_batch_cap") == 1:
                        encode(unpacked, read_expert)
                    else:
                        metrics = _expert_metrics(unpacked, activation)
                        unpacked.sort(key=lambda u: (u[2]["rows"], u[2]["cols"], u[2]["group"], u[2]["expert"], metrics[u[0]]))
                        encode(unpacked, read_expert, metrics=metrics, derive=_expert_identity(activation))

    require({slot for aliases in slots.values() for slot, *_ in aliases} == {
        (i, f, j) for units in by_source.values() for i, tensor, _ in units for f, fmt in enumerate(formats)
        if requested is None or fmt in requested[i] for j in range(len(parts.get(tensor, (None,))))},
        f"incomplete wire roles for {module}")
    if not mtp and plan["tensor_parallel"] > 1:
        pending = []
        for wire_key, aliases in sorted(slots.items(), key=lambda item: item[1][0][0]):
            (i, _, _), role, _, _ = aliases[0]
            record = physical[wire_key]
            pending.append((members[i], dict(role, cached_blob_sha256=record["source_wire_sha256"]), record))
        _capture_rank_sizes(plan, module, output, pending)
    records = {slot: dict(physical[key], weight_wire_key=key, identity=identity, **binding)
               for key, aliases in slots.items() for slot, _, identity, binding in aliases}
    if producer is not None:
        for role in records.values():
            if "copied_by" not in role:
                role.update(producer=producer, producer_receipt_sha256=producer_ref(role, producer))
    catalog = defaultdict(dict)
    for (i, f), keys in groupby(sorted(records), key=lambda key: key[:2]):
        roles = [records[key] for key in keys]
        catalog[formats[f]][members[i]] = roles[0] if len(roles) == 1 else roles
    return catalog


def wire_embedding(spec, base, output, *, device="cuda"):
    """Encode the planned input vocabulary once, without activation calibration."""
    from safetensors import safe_open
    from tessera.cached_unit import make_unit_record, verify_cached_unit
    from tessera.embedding_export import plan_embedding, pack_embedding
    from tessera.embedding_layout import EmbeddingLayout
    from tessera.export import encode_linear
    from tessera.export_serving import cached_input_identity
    from tessera.unit_artifact import parse_unit_metadata
    from tessera.vocab_geometry import embedding_partition
    from .pact_campaign_io import export_environment, export_source
    from .pact_campaign_plan import embedding_format_entry, mcw1_module_format, tessera_supports_mcw1_embedding
    from .pact_embedding import is_mcw1_format, mcw1_unit_rank_bytes, parse_mcw1_format
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    plan = read_pin(base, spec["plan_inputs"])
    policy = wire_scale_policy(plan, spec)
    wire_window_policy(plan, spec)  # Embeddings always use Gaussian tables.
    emb = plan.get("embedding")
    require(emb, "wire-embedding requires embedding in plan_inputs")
    require(not any(map(is_mcw1_format, emb.get("formats", [emb.get("format")]))) or tessera_supports_mcw1_embedding(),
            "the pinned Tessera cannot encode an MCW1 embed_tokens body (Tessera C11)")
    require(not {"hessian_reference", "hout_diags"} & spec.keys(), "wire-embedding is weights-only")
    read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different embedding wire topology")
    device = spec.get("device", device)
    require(device in ("cpu", "cuda"), "device must be cpu or cuda")
    if device == "cuda":
        require_spark_host()
    container = export_environment(plan, spec)
    require_pinned_tessera_runtime()
    if plan.get("environment"):
        qualified_image(plan, spec["image"])
    source, config, identity, snapshot, cache, proof = export_source(
        plan, spec, base, body="body_source" in spec, container=container)
    if proof:
        read_pin(base, spec["source_files"])
    from .pact_embedding import RAW_EMBEDDING_FORMATS, embedding_entries, lookup_bytes, rank_bytes
    from .pact_checkpoint_files import sidecar_frame_identity
    from .digests import bytes_sha256hex

    key, tp = emb["tensor"], plan["tensor_parallel"]

    def wire_mcw1(weight, embedding, fmt, entry):
        """The Tessera D12/C11 seam: encode one MCW1 lookup, record and frame it, and bind the carries of each rank.

        ``tessera_supports_mcw1_embedding`` checks each name that this seam calls. Stage 0 priced a kind 1 body by
        its rate target; the frame records the encoded carries that each later stage prices to 0 B."""
        from tessera.cached_unit import mcw1_input_identity
        from tessera.mcw1 import encode_mcw1

        body, owner = parse_mcw1_format(fmt), emb["owner"]
        blob = bytes(encode_mcw1(weight, kind=body.kind, **body.bands(), **body.rate()))
        inputs = mcw1_input_identity(weight, key, entry, **source_option)
        record = make_unit_record(blob, inputs, filename=f"embedding-{fmt}.tessera")
        verify_cached_unit(blob, record, inputs)
        frame, _, info, _ = pack_embedding(blob, embedding, fit_tp=tp, stock_twin=False, shared_tables={})
        record["stored_blob_bytes"] = info["roles"][0]["blob_bytes"]
        info["roles"][0]["cached_blob_sha256"] = record["blob_sha256"]
        record["frame"] = proof = sidecar_frame_identity(info | dict(source_module=owner),
                                                         {owner + ".wire_bytes": bytes_sha256hex(memoryview(frame.numpy()))})
        carry = proof["carry_blob_bytes_by_rank"]
        require(mcw1_module_format(info) == fmt and [info["rows"], info["cols"]] == emb["shape"] and carry is not None
                and mcw1_unit_rank_bytes(blob, tp)[1] == carry
                and proof["resident_bytes_by_rank"] == lookup_bytes(fmt, emb["shape"], tp, carry_blob_bytes_by_rank=carry)
                and [proof["resident_bytes_resident_mode"]] == lookup_bytes(
                    fmt, emb["shape"], 1, carry_blob_bytes_by_rank=[sum(carry)]),
                "encoded MCW1 lookup differs from its plan format or its carry pricing")
        return _publish_role(output, blob, record)

    shards = defaultdict(list)
    for name, filename in identity["tensors"].items():
        shards[filename].append(name)
    catalog = {}
    with safe_open(source / identity["tensors"][key], framework="pt", device="cpu") as handle:
        weight = handle.get_tensor(key)
        require(list(weight.shape) == emb["shape"], "embedding shape differs from plan")
        entries = embedding_entries(emb)
        if "formats" in emb:
            require(entries.keys() == set(emb["formats"]) - set(RAW_EMBEDDING_FORMATS) and
                    all(rank_bytes(emb, f) == lookup_bytes(f, emb["shape"], tp) for f in emb["formats"]),
                    "embedding formats or resident bytes differ from plan")
        source_option = _source_option(weight, cached_input_identity)
        for fmt, entry in entries.items():
            embedding = plan_embedding(source, shards, config, entry, tp, weight_name=key)
            require(embedding.structure == "embedding_gather" and embedding.owner == emb["owner"]
                    and entry == embedding_format_entry(fmt), "embedding owner or format differs from plan")
            if is_mcw1_format(fmt):
                catalog[fmt] = {emb["owner"]: wire_mcw1(weight.to(device), embedding, fmt, entry)}
                continue
            options = _format_scale_policy(policy, embedding.grid, embedding.recipe, fmt=fmt)
            encode_options = _format_scale_policy(policy, embedding.grid, embedding.recipe, fmt=fmt, encode=encode_linear)
            _require_options(encode_linear, encode_options)
            _require_options(cached_input_identity, options)
            inputs = cached_input_identity(None, weight, key, None, embedding.grid, embedding.q256,
                                           **source_option, **options)
            _check_recipe(inputs, options, recipe=embedding.recipe)
            exported = encode_linear(weight.to(device).float(), name=key, grid=embedding.grid, q256=embedding.q256,
                                     verify=True, **vars(embedding.recipe), **encode_options)
            blob = exported.blob
            filename = f"embedding-{fmt}.tessera" if "formats" in emb else "embedding.tessera"
            observed = getattr(exported, "observed_wire", None)
            record = make_unit_record(blob, inputs, filename=filename, **_observed_option(make_unit_record, observed))
            verify_cached_unit(blob, record, inputs, **_observed_option(verify_cached_unit, observed))
            meta = parse_unit_metadata(blob)
            sizes = [EmbeddingLayout(meta, *embedding_partition(meta.rows, tp, r)[1:]).resident_bytes() for r in range(tp)]
            require(sizes == rank_bytes(emb, fmt), "embedding resident bytes differ from plan")
            if "formats" in emb:
                frame, _, info, _ = pack_embedding(exported, embedding, fit_tp=tp, stock_twin=False, shared_tables={})
                record["stored_blob_bytes"] = info["roles"][0]["blob_bytes"]
                info["roles"][0]["cached_blob_sha256"] = record["blob_sha256"]
                digest = bytes_sha256hex(memoryview(frame.numpy()))
                record["frame"] = sidecar_frame_identity(info | dict(source_module=emb["owner"]),
                                                          {emb["owner"] + ".wire_bytes": digest})
                del frame
            catalog[fmt] = {emb["owner"]: _publish_role(output, blob, record, observed)}
            del blob, exported, observed
    snapshot.require_unchanged()
    if cache is not None:
        write(output, "source_digest_receipt.json", codec.encoded(cache.receipt()))
    result = write(output, "wire-embedding.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(output, "wire-embedding.pin.json", codec.encoded(result))
    return result


def wire_mtp(spec, base, output, *, device="cuda"):
    """Encode planned mtp.layers.* fixed-format wires against their canonical MTP Hessian reference."""
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    require_spark_host()
    plan = read_pin(base, spec["plan_inputs"])
    mtp_plan = plan.get("mtp_plan")
    require(mtp_plan, "wire-mtp requires mtp_plan in plan_inputs")
    read_pin(base, spec["topology"])
    require(plan["topology_sha256"] == spec["topology"]["sha256"], "different MTP wire topology")
    measured_environment(plan, spec, "serving")
    require_pinned_tessera_runtime()
    if plan.get("environment"):
        qualified_image(plan, spec["image"])
    units, roster = {module: mtp_plan["members"][module] for module in mtp_plan["formats"]}, defaultdict(set)
    for module, fmt in mtp_plan["formats"].items():
        roster[fmt].update(units[module])
    with _wire_activations(plan, spec, base, mtp_plan, units, mtp=True) as activation:
        checkpoint = _wire_checkpoint(plan, spec, base, output)
        catalog = join_wire_catalogs((
            {fmt: _encode_module(plan, spec, base, output, device, module, mtp_plan["members"][module], [fmt],
                                 activation(module), checkpoint, mtp=True)[fmt]}
            for module, fmt in sorted(mtp_plan["formats"].items())), roster=roster, verify=lambda path, size, sha256: (
                (output / path).stat().st_size == size and file_sha256hex(output / path) == sha256))
    result = write(output, "wire-shard.json", codec.encoded(dict(inputs=spec, catalog=catalog)))
    write(output, "wire-shard.pin.json", codec.encoded(result))
    return result


def _pqx_wire_pools(spec, base, shard, root):
    """Resolve each declaration relative to its owner. Keep the consumer's tier policies."""
    def resolve(owner, directory):
        entries = owner["pools"]
        require(isinstance(entries, (list, tuple)) and entries, "expected non-empty PQX pools")
        pools, paths = [], []
        for entry in entries:
            if isinstance(entry, str) or owner is spec and isinstance(entry, os.PathLike):
                require(os.fspath(entry), "empty PQX pool path")
                entry = (directory / entry).resolve()
                paths.append(str(entry))
            else:
                name = getattr(entry, "name", None)
                require(owner is spec and type(name) is str and name and callable(getattr(entry, "admits", None))
                        and hasattr(entry, "bytes_per_second"), "invalid PQX pool")
                if name not in ("device", "pinned"):
                    paths.append(os.path.realpath(name))
            pools.append(entry)
        return pools, paths

    if "pools" not in spec:
        return resolve(shard, root)[0] if "pools" in shard else root
    pools, paths = resolve(spec, base)
    if "pools" in shard:
        require(paths == resolve(shard, root)[1], "wire producer and B2 differ on pools")
    return pools


def stage1_wire_catalog(spec, base, plan, *, diags=None):
    ref = spec["wire_shard"]
    root = pin(base, ref).path.resolve().parent
    shard = read_pin(base, ref)
    for key in ("block", "start", "end", "plan_inputs", "topology", "source_files", "fit_ids", "calibration",
                "hessian_reference", "input_scales", "environment", "fit_trace", "gate_trace", "hout_diags"):
        require(spec.get(key) == shard["inputs"].get(key), f"wire producer and B2 differ on {key}")
    require(routed_hessian_policy(spec) == routed_hessian_policy(shard["inputs"]),
            "wire producer and B2 differ on the routed Hessian policy")
    if plan["stacks"]:
        for key in ("route_capture", "routing_traces"):
            require(spec[key]["sha256"] == shard["inputs"][key]["sha256"], f"wire producer and B2 differ on {key}")
    if plan.get("lane") == "pqx":
        policy = _pqx_wire_policy(plan)
        pools = _pqx_wire_pools(spec, base, shard, root)
        pool = PqxReader(pools)
        require(not shard["catalog"].keys() & NATIVE_LEAF_FORMATS.keys(), "a native PQX leaf has no producer record")

        def find(cell):
            name, fmt, record = cell
            key = _pqx_wire_key(name, fmt, record, **policy)
            pin_record = pool.get(key, size=record.get("size"), sha256=record.get("sha256"))
            if pin_record is None:
                raise FileNotFoundError(key.path)
            return pin_record["size"]
        cells = ((name, fmt, record) for fmt, group in shard["catalog"].items() for name, record in group.items())
        # The shared I/O pool reads a window of entries. Every key and pin check still precedes the ordered join.
        for window in batched(cells, ENGINE.width):
            checks = []
            try:
                for cell in window:
                    checks.append(submit_tracked(ENGINE, find, cell))
                for (_, _, record), check in zip(window, checks, strict=True):
                    record["size"] = check.result()
            finally:  # After an error no check may still read the pool.
                wait([check for check in checks if not check.cancel()])
        return pools, shard["catalog"]
    wire_scale_policy(plan, spec, shard["inputs"])
    wire_damping_policy(plan, spec, shard["inputs"])
    wire_window_policy(plan, spec, shard["inputs"])
    require_wire_producer_receipt(plan, shard)
    check_wire_origins(plan, shard, expected_wire_producer)
    require_wire_damping(plan, shard["catalog"])
    require_wire_window_source(plan, shard["catalog"])
    from tessera.tensor_digest import tensor_identity
    if "hout_diags" in spec and diags is None:
        units = (_hout_unit(plan, member) for group in shard["catalog"].values() for member in group)
        diags, _ = _load_hout_diags(base, spec, units)
    expected = {}
    for fmt, group in shard["catalog"].items():
        for member in group:
            for role in catalog_roles(shard["catalog"], fmt, member):
                identity = role["identity"]
                want = None
                if diags is not None:
                    vector = diags[_hout_unit(plan, member)]
                    part = identity.get("dense_slice", {})
                    bounds = (part.get("row_offset", 0), part.get("source_rows", len(vector)))
                    if (member, bounds) not in expected:
                        expected[member, bounds] = tensor_identity(vector.narrow(0, *bounds))
                    want = expected[member, bounds]
                require((identity.get("calibration") or {}).get("hout_diag") == want,
                        f"{member}: wire output Fisher identity differs from the campaign")
    return root, shard["catalog"]


STAGE1_TILE_ELEMENTS = 1 << 24


def rank_local_activation(spec):
    operator = resolve_activation_contract(spec.family, spec.activation_contract)
    return ACTIVATION_OPERATORS[operator]["scale_scope"] == "per_row_rank_local_k"


def _decode_role(raw, weight, recipe):
    from tessera.unit_artifact import parse_unit_artifact, read_unit_artifact, reconstruct_unit

    if bytes(raw[:4]) == b"MCW1":  # an input embedding E8 body (Tessera D12)
        from tessera.mcw1 import decode_mcw1
        decoded = decode_mcw1(bytes(raw)).to(weight.device)
        require(decoded.shape == weight.shape, "wire geometry differs from native weight")
        return decoded.to(weight.dtype)
    if weight.numel() <= STAGE1_TILE_ELEMENTS or recipe.get("body") != "window":
        decoded = read_unit_artifact(raw, device=weight.device)
        require(decoded.shape == weight.shape, "wire geometry differs from native weight")
        return decoded.to(weight.dtype)
    from tessera.slicing import shard_granularity, slice_unit

    parsed = parse_unit_artifact(raw, device=weight.device)
    require((parsed.manifest.geometry.rows, parsed.manifest.geometry.columns) == tuple(weight.shape),
            "wire geometry differs from native weight")
    granularity, _ = shard_granularity(parsed)
    rows = max(1, STAGE1_TILE_ELEMENTS // (weight.shape[1] * granularity)) * granularity
    result = weight.new_empty(weight.shape)
    for start in range(0, weight.shape[0], rows):
        stop = min(start + rows, weight.shape[0])
        unit = slice_unit(parsed, rows=(start, stop))
        result[start:stop].copy_(reconstruct_unit(unit, parsed.forests, parsed.code))
    return result


#: Wire bytes read and hashed ahead of the serial GPU decode. A larger wire is read only when the
#: decode asks for it, inside the per-role staging that ``stage1_space`` charges.
STAGE1_WIRE_READ_AHEAD = 256 << 20


def _role_file(root, part):
    return root / part["file"], part["blob_sha256"], part["blob_bytes"]


def render_groups(catalog, formats, name, root):
    """Formats that read the same ordered files can share one native projection."""
    groups = defaultdict(list)
    for fmt in formats:
        if pqx_format(fmt) and not trellis_lane(fmt):  # A native PQX leaf renders alone, with no producer file.
            groups[fmt, "native"].append((fmt, []))
            continue
        if trellis_lane(base := base_format(fmt)):  # A Stage 1b fold alias decodes with its encoder wire.
            record = catalog[base][name]
            groups[base, _pqx_wire_key(name, base, record)].append((fmt, [record]))
            continue
        parts = catalog_roles(catalog, fmt, name)
        files = tuple(_role_file(root, p) for p in parts)
        groups[weight_format(fmt), files].append((fmt, parts))
    return groups.values()


def _pqx_wire_policy(plan):
    policy = dict(compat_profile=plan.get("compat_profile", COMPAT_STRICT), must_understand=plan.get("must_understand", ()))
    resolve_cohort_capabilities(**policy)
    return policy


def _pqx_wire_key(name, fmt, record, *, compat_profile=None, must_understand=()):
    key = CacheKey(**record["cache_key"])
    require(key.unit == name and record.get("file", key.path) == key.path, f"{name}/{fmt}: different PQX cache key or file")
    if is_urtq_format_name(fmt):
        require(key.quant_format == URTQ_FORMAT and format_urtq_name(key.rate) == fmt, f"{name}/{fmt}: different URTQ1 key")
        desc = None
    else:
        desc = descriptor_for_format(fmt, key.descriptor, compat_profile=compat_profile, must_understand=must_understand)
    for fields in (record, record.get("descriptor", {})) if desc is not None else ():
        require(isinstance(fields, Mapping), f"{name}: invalid PQX descriptor")
        desc.check_fields(fields)
        require(fields.get("suffix", desc.suffix) == desc.suffix, f"{name}: different PQX suffix")
    if "size" in record:
        require(type(record["size"]) is int and record["size"] > 0, f"{name}: invalid PQX file size")
    if "sha256" in record:
        require(is_sha256hex(record["sha256"]), f"{name}: invalid PQX sha256 pin")
    return key


def pqx_wires(weights, formats, root, catalog, *, backend=None, header_only=False, plan=None, fold=None):
    """Read and render each trellis cell. A Stage 1b alias (``pact_stage1b.fold_alias``) renders the entry that
    ``fold`` publishes from the encoder render, or nothing when that fold does not exist.

    Each URTQ1 cell carries the ``guard`` verdict of its render (``urtq_encode_fast.guard_render``), also ``header_only``."""
    policy = _pqx_wire_policy(plan) if plan is not None else {}
    pool = PqxReader(root)
    renders, cells = {}, defaultdict(dict)
    require(fold is not None or not any(map(is_fold, formats)), "a fold alias needs a Stage 1b folder")
    formats = sorted(formats, key=is_fold)  # Each encoder render precedes its fold.

    def read(pair):
        name, alias = pair
        fmt = base_format(alias)
        record = catalog[fmt][name]
        key = _pqx_wire_key(name, fmt, record, **policy)
        desc = None if key.quant_format == URTQ_FORMAT else key.descriptor
        if not header_only and backend is not None and desc is not None:
            validate_pqx_decoder(backend, desc)
        shape = list(weights[name].shape)
        layout = (urtq_linear_bytes(*reversed(shape), key.rate) if desc is None
                  else trellis_linear_bytes(*reversed(shape), desc.tile_words))
        require(record.get("shape", shape) == shape and record.get("in_pad", layout.in_pad) == layout.in_pad
                and record.get("out_pad", layout.out_pad) == layout.out_pad, f"{name}: different PQX source shape")
        fields = dict(size=record.get("size"), shape=shape, sha256=record.get("sha256"))
        pinned = header_only and desc is not None  # The guard of an URTQ1 cell needs its planes.
        entry = pool.get(key, **fields) if pinned else pool.read_tensors(key, **fields)
        if entry is None:
            raise FileNotFoundError(key.path)
        pin, tensors = (entry, None) if pinned else entry[:2]
        cell = dict(shape=shape, cache_key=asdict(key), cache_path=key.path, cache_size=pin["size"],
                    wire_sha256=record.get("sha256"))
        return name, alias, cell, tensors, key, desc

    def render(name, fmt, key, tensors, desc, cell):
        if desc is None:
            from .urtq_encode_fast import guard_render

            w_hat = render_urtq(weights[name], fmt, qname=name, levers=dict(urtq_tensors=tensors))
            cell["guard"] = guard_render(weights[name], w_hat, key.rate).record()
            return w_hat
        return render_exl3(weights[name], fmt, qname=name, levers=dict(
            exl3_tensors=tensors, exl3_backend=backend, exl3_version=key.encoder_version, exl3_descriptor=desc))

    pairs = ((n, f) for n in weights for f in formats)
    with closing(_prefetch_chunks(pairs, read, "cpu")) as entries:
        for name, alias, cell, tensors, key, desc in entries:
            fmt = base_format(alias)
            if header_only:
                if desc is None:
                    render(name, fmt, key, tensors, desc, cell)
                cells[name][alias] = cell
            elif alias == fmt:
                cells[name][fmt], renders[name, fmt] = cell, render(name, fmt, key, tensors, desc, cell)
            elif folded := fold(name, fmt, weights[name], key, tensors, renders[name, fmt]):
                fold_key, fold_tensors = folded
                record = fold.records[name, fmt]["fold"]
                cells[name][alias] = dict(cell, cache_key=record["cache_key"], cache_path=fold_key.path,
                                          cache_size=record["size"], wire_sha256=record["sha256"])
                renders[name, alias] = render(name, fmt, fold_key, fold_tensors, desc, cells[name][alias])
            del tensors
    return renders, cells


def native_cell(weight):
    return dict(shape=list(weight.shape), render="stock_quantizer")


def native_renders(weights, formats):
    """PQX native leaves (``BF16``, ``FP8_E4M3``, ``FP8_E4M3_BLOCK``)
    render through the exact Stage-3 wire encoder in the source dtype.

    No producer wire exists for them in Stage 1; Stage 3 emits the same wire-exact bytes."""
    from .pqx_native_encode import render_native_pqx_weight

    renders, cells = {}, defaultdict(dict)
    for name, weight in weights.items():
        for fmt in formats:
            renders[name, fmt] = render_native_pqx_weight(fmt, weight)
            cells[name][fmt] = native_cell(weight)
    return renders, cells


HEALTH_TILE_ELEMENTS = 1 << 20
MAX_ROW_H_ENERGY_RATIO = 10.0
MAX_ROW_PQX_ENERGY_RATIO = 20.0


def health_tile_rows(rows, cols, weighted):
    # Reuse the native quantizer's three FP32 buffers for the unweighted check.
    return max(1, min(rows if weighted else rows // 4, HEALTH_TILE_ELEMENTS // cols))


def _wire_health(name, fmt, weight, render, hessian=None, *, pqx=False):
    """Return a diagnostic for a damaged render. Check joint null rows in Euclidean space."""
    import torch

    rows, cols = weight.shape
    if hessian is not None:
        require(hessian.shape == (cols, cols), f"{name}: wrong Stage 0 Hessian shape")
        hessian = hessian.to(device=weight.device, dtype=torch.float32)
        # Reduce first so validation needs no Gram-sized temporary.
        require(torch.stack(torch.aminmax(hessian)).isfinite().all(), f"{name}: non-finite Stage 0 Hessian")

    def metrics(w, r, hw, hr):
        dot = lambda a, b: (a * b).sum(1)
        return torch.stack((dot(w, hw), dot(r, hr), dot(r - w, hr - hw), dot(r, hw)))

    def tile(w, r):
        w, r = w.float(), r.float()
        plain = metrics(w, r, w, r)
        if hessian is None:
            return plain
        hw, hr = (torch.cat((w, r)) @ hessian).chunk(2)
        return torch.cat((plain, metrics(w, r, hw, hr)))

    step = health_tile_rows(rows, cols, hessian is not None)
    values = torch.cat([tile(w, r) for w, r in zip(weight.detach().split(step), render.detach().split(step), strict=True)], 1)
    finite = values.isfinite().all(0)
    values.nan_to_num_(0, 0, 0)
    ref, actual, err, cross = values[:4]
    mean = ref.mean()
    tol = mean * 1e-16
    dead = ref <= tol
    collapsed = actual <= torch.maximum(tol, ref * 1e-16)
    leak = dead & ~collapsed
    distortion = (((cross < 0) & (err > mean)) | (err > MAX_ROW_PQX_ENERGY_RATIO * mean)
                  if pqx else (cross < 0) | (err > 4 * ref))
    bad = ~dead & (collapsed | distortion)
    weighted = torch.zeros_like(finite)
    if hessian is not None:
        # A live row can have negative FP32 energy in a rank-one Gram.
        h_ref, h_actual, h_err, _ = values[4:]
        h_mean = h_ref.clamp_min(0).mean()
        htol = h_mean * 1e-16
        weighted = ~dead & (h_mean > 0) & ((h_ref > htol) | (h_actual > htol))
        bad = torch.where(weighted, h_err > MAX_ROW_H_ENERGY_RATIO * h_mean, bad)
    bad |= ~finite | leak
    if count := int(bad.sum()):
        if hessian is not None:
            ref, actual, err, cross = torch.where(weighted, values[4:], values[:4])
            tol = torch.where(weighted, htol, tol)
        defined = finite & (ref > tol)
        live = defined & (actual > tol)
        rel = (err.clamp_min(0) / torch.where(defined, ref, 1)).sqrt()
        severity = rel.masked_fill(~defined, torch.finfo(rel.dtype).max).masked_fill(~finite, torch.inf)
        worst = severity.masked_fill(~bad, -1).argmax().item()
        mode = "H-weighted" if weighted[worst] else "unweighted"
        reason = ("non-finite" if not finite[worst] else "dead-row leak" if leak[worst] else
                  "row collapse" if collapsed[worst] else "sign-flip" if cross[worst] < 0 else
                  "rel_l2 blowup" if defined[worst] and rel[worst] > 2 else "row energy blowup")
        cosine = (f"{float(cross[worst] / ref[worst].sqrt() / actual[worst].sqrt()):.7g}"
                  if live[worst] else "undefined")
        relative = f"{float(rel[worst]):.7g}" if defined[worst] else "undefined"
        return (f"{name}/{fmt} {mode} wire health: row={worst} {reason}, cos={cosine}, "
                f"rel_l2={relative}, unhealthy={count}/{rows}")


def _check_renders(weights, renders, hessians, *, gram_keys=None, cells=None, pqx=False):
    """Check all physical renders of a wave with one device Gram at a time."""
    groups, owners = defaultdict(dict), {}
    for (name, fmt), render in renders.items():
        key = owners.setdefault(gram_keys.get(name), name) if gram_keys is not None else name
        groups[key].setdefault((name, id(render)), []).append(fmt)

    def check(owner, hessian):
        if hessian is not None:
            hessian = hessian.to(weights[owner].device)
        for (name, _), aliases in groups[owner].items():
            fmt = aliases[0]
            msg = _wire_health(name, fmt, weights[name], renders[name, fmt], hessian, pqx=pqx)
            if msg:
                if cells is None:
                    raise ValueError(msg)
                for alias in aliases:
                    cells[name][alias]["wire_health"] = msg

    if callable(hessians):
        with closing(_prefetch_chunks(groups, hessians, "cpu")) as entries:
            for name, hessian in zip(groups, entries, strict=True):
                check(name, hessian)
                del hessian
    else:
        for name in groups:
            check(name, (hessians or {}).get(name))


def scored_wires(weights, formats, root, catalog, source_keys, identities, role_views=None, *, exl3_backend=None,
                 fold=None, hessians=None, check_health=True):
    """Read and decode each verified role once in the current wave, in first-use order.

    A PQX menu (trellis names, their Stage 1b fold aliases and native names) never reaches the Tessera reader."""
    if all(pqx_format(base_format(f)) for f in formats):
        trellis = [f for f in formats if trellis_lane(base_format(f))]
        renders, cells = (pqx_wires(weights, trellis, root, catalog, backend=exl3_backend, fold=fold)
                          if trellis else ({}, {}))
        native, native_cells = native_renders(weights, [f for f in formats if not trellis_lane(base_format(f))])
        merged = defaultdict(dict)
        for source in (cells, native_cells):
            for name, row in source.items():
                merged[name] |= row
        renders.update(native)
        if check_health:
            _check_renders(weights, renders, hessians, cells=merged, pqx=True)
        return renders, merged
    import torch
    from tessera.tensor_digest import tensor_identity
    from .io_engine import FixedBudget, ReadEntry, read_stream
    views = {} if role_views is None else role_views
    entries, groups = {}, []
    for name, weight in weights.items():
        if name not in identities:
            identities[name] = tensor_identity(weight)
        for group in render_groups(catalog, formats, name, root):
            aliases, variants = zip(*group)
            parts = []
            offset = 0
            for copies in zip(*variants, strict=True):
                record = copies[0]
                identity = record["identity"]
                role_weight, actual = weight, identities[name]
                if len(variants[0]) > 1:
                    section = identity["dense_slice"]
                    count = section["source_rows"]
                    require(section["row_offset"] == offset and section["padding_rows"] == 0
                            and section["tensor"] == source_keys[name],
                            f"noncontiguous or different dense slice for {name}")
                    role_weight = weight.narrow(0, offset, count)
                    section_key = (name, offset, count)
                    if section_key not in identities:
                        identities[section_key] = tensor_identity(role_weight)
                    actual = identities[section_key]
                    offset += count
                require(identity["source"] == actual,
                        f"wire differs from native source or cache for {name}")
                path, digest, size = _role_file(root, record)
                recipe = identity.get("recipe", {})
                key = path, digest, size, role_weight.shape, weight.dtype, weight.device, recipe.get("body")
                parts.append((key, copies, role_weight))
                if key not in views and key not in entries:
                    entries[key] = ReadEntry(key=(name, aliases[0], len(entries)), path=str(path), size=size,
                        limit=size, held_bytes=size, expected_sha256=digest, group=len(entries),
                        decoder=lambda raw, receipt, staged: (bytes(raw), None))
            require(len(parts) == 1 or offset == weight.shape[0], f"incomplete wire slices for {name}")
            groups.append((name, aliases, parts))
    renders, cells = {}, defaultdict(dict)
    largest = max((entry.size for entry in entries.values()), default=0)
    budget = FixedBudget(buffer_bytes=max(STAGE1_WIRE_READ_AHEAD, largest), headroom=STAGE1_WIRE_READ_AHEAD)
    with ExitStack() as stack:
        if entries:
            stream = stack.enter_context(read_stream(entries.values(), budget=budget))
        for name, aliases, parts in groups:
            keys = []
            for key, copies, role_weight in parts:
                path, digest, size = key[:3]
                if key not in views:
                    delivered, = stream.take(entries[key].group)
                    require(len(delivered.value) == size, f"wire differs from native source or cache for {name}")
                    views[key] = _decode_role(delivered.value, role_weight, copies[0]["identity"].get("recipe", {}))
                    del delivered
                    stream.release()
                keys.append(key)
                for copy in copies:
                    copy.update(file=str(path), rel_path=str(path))
            render = views[keys[0]]
            if len(parts) > 1:
                render = torch.cat([views[k] for k in keys])
                # Keep only views of the charged render. Release the per-role decode buffers now.
                views.update(zip(keys, render.split([len(w) for _, _, w in parts]), strict=True))
            wire_sha = role_digest([k[1] for k in keys])
            for fmt in aliases:
                renders[name, fmt] = render
                cells[name][fmt] = dict(shape=list(weights[name].shape), wire_sha256=wire_sha)
    if check_health:
        _check_renders(weights, renders, hessians, cells=cells, pqx=False)
    return renders, cells
