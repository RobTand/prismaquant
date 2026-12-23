"""Check native source identity through the teacher, the wire producer and Stage 1."""
import pytest
import torch
from safetensors.torch import save_file
from tessera.export import ActivationSource
from tessera.export_serving import MOE_SOURCE_UNPACKED, partition_members
from tessera.tensor_digest import tensor_identity

from prismaquant import layer_streaming, pact_campaign_wire as wire

FMT = "TESSERA_BF16_K1_R1024"
STACK = "model.layers.0.mlp.experts"


def encode(root, monkeypatch, kind, weight, scale, block=(128, 128), order=None):
    routed = kind == "expert"
    name = STACK + ".0.gate_proj" if routed else "model.layers.0.qkv_proj"
    key, module = name + ".weight", STACK if routed else name
    rows, cols = weight.shape
    config = dict(model_type="toy", quantization_config=dict(quant_method="fp8", weight_block_size=list(block)))
    if order:
        config["quantization_config"]["cast_multiply_order"] = order
    files = {key: "weight.safetensors"}
    save_file({key: weight}, root / files[key])
    if scale is not None:
        files[key + "_scale_inv"] = "scale.safetensors"
        save_file({key + "_scale_inv": scale}, root / "scale.safetensors")
    unit = dict(tensor=key, source_tensor=key, source_layout=MOE_SOURCE_UNPACKED,
                expert=0, projection="gate_proj", group="w13", rows=rows, cols=cols, source_slice=None)
    plan = dict(model=str(root), tensor_parallel=1, format_entries={}, source_keys={name: key},
                producer_modules={module: module}, runtime_modules={module: module},
                stacks={STACK: {}} if routed else {}, expert_units={name: unit} if routed else {})
    sizes = [64, rows - 64] if kind == "fused" else [rows]
    monkeypatch.setattr(wire, "_dense_partitions", lambda config, owner, runtime, shape, **kw:
                        partition_members(owner, [key], shape, sizes))
    activation = ActivationSource({name: torch.eye(cols)}, dict(text_sha256="a"*64, fit_tokens=1, fit_ids_sha256="b"*64))
    catalog = wire._encode_module(plan, {}, root, root, "cpu", module, [name], [FMT], activation, (config, files))
    return catalog, name, key, config, files


@pytest.mark.parametrize("kind", ["dense", "expert", "fused"])
@pytest.mark.parametrize("order,first", [(None, 1.1328125), ("bf16_before_multiply", 1.125)])
def test_fp8_teacher_matches_wire(tmp_path, monkeypatch, kind, order, first):
    codes = torch.randn(160, 160, generator=torch.Generator().manual_seed(6259))
    codes[0, 0] = 1.125
    codes = codes.to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.0038, 2.0], [0.5, 4.0]])
    catalog, name, key, config, files = encode(tmp_path, monkeypatch, kind, codes, scales, order=order)
    scale_map = layer_streaming._build_fp8_scale_inv_map(str(tmp_path), raw_weight_map=files, config=config)
    teacher = layer_streaming._read_layer_to_device(
        "model.layers.0.", {key: str(tmp_path / files[key])}, {key: key}, torch.bfloat16,
        torch.device("cpu"), fp8_scale_inv_map=scale_map)[key]
    assert teacher[0, 0] == first
    assert torch.equal(teacher[128:, 128:], codes[128:, 128:].bfloat16() * 4)
    renders, _ = wire.scored_wires({name: teacher}, [FMT], tmp_path, catalog, {name: key}, {})
    assert renders[name, FMT].shape == teacher.shape
    roles = wire.wire_roles(catalog[FMT][name])
    expected = teacher.split([64, 96]) if kind == "fused" else [teacher]
    assert [r["identity"]["source"] for r in roles] == [tensor_identity(w) for w in expected]
    for role in roles:
        assert role["native_fp8"] == dict(weight=tensor_identity(codes), scale=tensor_identity(scales),
                                          scale_key=key + "_scale_inv", block=[128, 128],
                                          scale_direction="multiply", cast_multiply_order=order or "f32_before_cast")
    teacher[-1, -1] += 1
    with pytest.raises(ValueError, match="wire differs from native source"):
        wire.scored_wires({name: teacher}, [FMT], tmp_path, catalog, {name: key}, {})


@pytest.mark.parametrize("scale, error", [
    (None, "missing checkpoint tensor .*weight_scale_inv"),
    ([[1.0, 2.0]], "weight_scale_inv.*expected"),
    ([[1.0], [float("nan")]], "weight_scale_inv.*finite"),
    ([[float("inf")], [1.0]], "weight_scale_inv.*finite"),
])
def test_invalid_scale_refuses_before_publication(tmp_path, monkeypatch, scale, error):
    codes = torch.ones(160, 32).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match=error):
        encode(tmp_path, monkeypatch, "expert", codes, None if scale is None else torch.tensor(scale))
    assert not list(tmp_path.glob("*.tessera"))


def test_physical_sources_with_equal_bf16_values_keep_distinct_keys(tmp_path, monkeypatch):
    codes = torch.randn(32, 32, generator=torch.Generator().manual_seed(6259)).to(torch.float8_e4m3fn)

    def record(weight, scale=None, block=(128, 128)):
        catalog, name, *_ = encode(tmp_path, monkeypatch, "dense", weight, scale, block)
        return catalog[FMT][name]

    decoded = codes.bfloat16() * 2
    original = record(decoded)
    assert "native_fp8" not in original
    assert original["identity"]["source"] == tensor_identity(decoded)
    for dtype in (torch.float16, torch.float32):
        plain = record(decoded.to(dtype))
        assert "native_fp8" not in plain
        assert plain["identity"]["source"] == tensor_identity(decoded.to(dtype))
        assert plain["blob_sha256"] == original["blob_sha256"]
    keys = {original["weight_wire_key"]}
    for scale, block in [(2.0, 128), (2.002, 128), (2.0, 32)]:
        native = record(codes, torch.tensor([[scale]]), (block, block))
        assert native["identity"] == original["identity"]
        assert native["blob_sha256"] == original["blob_sha256"]
        assert native["weight_wire_key"] not in keys
        keys.add(native["weight_wire_key"])


def test_full_blocks_with_scales_in_the_weight_shard(tmp_path):
    key = STACK + ".1.down_proj.weight"
    tensors = {key: torch.full((128, 256), 1.125).to(torch.float8_e4m3fn),
               key + "_scale_inv": torch.tensor([[1.0038, 2.]])}
    save_file(tensors, tmp_path / "model.safetensors")
    config = dict(quantization_config=dict(weight_block_size=[128, 128]))
    with wire._wire_sources(tmp_path, (config, dict.fromkeys(tensors, "model.safetensors")), "cpu") as (read, _):
        weight, _ = read(key)
    assert weight.dtype == torch.bfloat16
    assert torch.all(weight[:, :128] == 1.1328125)
    assert torch.all(weight[:, 128:] == 2.25)


@pytest.mark.parametrize("packed_dtype", [torch.int8, torch.uint8])
def test_wire_and_teacher_load_mixed_planes(tmp_path, packed_dtype):
    expert, dense = STACK + ".2.up_proj", "model.layers.0.dense"
    key, other = expert + ".weight", dense + ".weight"
    config = dict(text_config=dict(quantization_config=dict(expert_dtype="fp4", weight_block_size=[32, 32])))
    weights = {key: torch.full((2, 16), 0xD1, dtype=torch.uint8).view(packed_dtype),
               other: torch.full((33, 64), 1.5).to(torch.float8_e4m3fn)}
    scales = {expert + ".scale": torch.tensor([[126], [128]], dtype=torch.uint8).view(torch.float8_e8m0fnu),
              dense + ".scale": torch.tensor([[127, 129], [128, 126]], dtype=torch.uint8).view(torch.float8_e8m0fnu)}
    save_file(weights, tmp_path / "w.safetensors")
    save_file(scales, tmp_path / "s.safetensors")
    files = dict.fromkeys(weights, "w.safetensors") | dict.fromkeys(scales, "s.safetensors")
    mapping = layer_streaming._build_fp8_scale_inv_map(str(tmp_path), raw_weight_map=files, config=config)
    teacher = layer_streaming._read_layer_to_device(
        "model.layers.0.", dict.fromkeys(weights, str(tmp_path / "w.safetensors")), {k: k for k in weights},
        torch.bfloat16, torch.device("cpu"), fp8_scale_inv_map=mapping)
    with wire._wire_sources(tmp_path, (config, files), "cpu") as (read, shape):
        assert tuple(shape(key)) == (2, 32)
        packed, receipt = read(key)
        assert receipt["native_mxfp4"]["scale"] == tensor_identity(scales[expert + ".scale"])
        assert torch.equal(packed, torch.tensor([[0.25, -1.5], [1., -6.]]).repeat(1, 16))
        full, _ = read(other)
        assert torch.equal(full[:32], torch.tensor([1.5, 6.]).repeat_interleave(32).repeat(32, 1))
        assert torch.equal(full[32], torch.tensor([3., 0.75]).repeat_interleave(32))
        assert torch.equal(teacher[key], packed) and torch.equal(teacher[other], full)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_wire_refuses_unpaired_integer(tmp_path, dtype):
    key = STACK + ".0.up_proj.weight"
    save_file({key: torch.ones(2, 16, dtype=dtype)}, tmp_path / "w.safetensors")
    with wire._wire_sources(tmp_path, ({}, {key: "w.safetensors"}), "cpu") as (read, _):
        with pytest.raises(ValueError, match="missing checkpoint tensor"):
            read(key)


def test_wire_chunk_limits(monkeypatch):
    """One CPU, under 1 MiB. Use dimensions only."""
    units = [(i, str(i), dict(rows=2304, cols=5120)) for i in range(17)]

    def widths(**options):
        return [len(chunk) for chunk in wire._wire_chunks(units, {}, 1, **options)]

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (96 << 30, 120 << 30))
    large = wire._wire_chunk_budget("cuda:0")
    assert large == 4 << 30 and widths(budget_bytes=large) == [14, 3]
    assert widths(budget_bytes=wire._wire_chunk_budget("cpu")) == [1] * 17
    assert widths(budget_bytes=large, batch_cap=4) == [4, 4, 4, 4, 1]
    assert widths(budget_bytes=8 << 30, batch_cap=64) == [16, 1]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (12 << 30, 16 << 30))
    assert wire._wire_chunk_budget("cuda") == 2 << 30
    def unavailable(device):
        raise RuntimeError("no device memory counters")
    monkeypatch.setattr(torch.cuda, "mem_get_info", unavailable)
    assert wire._wire_chunk_budget("cuda") == 512 << 20
    for invalid in (0, -1, True):
        with pytest.raises(ValueError, match="invalid MoE batch cap"):
            widths(batch_cap=invalid)
    # Two 90 MiB weights and a 200 MiB metric need exactly 380 MiB.
    pair = lambda unit: unit[0] // 2
    assert widths(budget_bytes=380 << 20, hessian_key=pair) == [2] * 8 + [1]
    assert widths(budget_bytes=380 << 20) == [1] * 17
    assert widths(budget_bytes=(380 << 20) - 1, hessian_key=pair) == [1] * 17
    assert widths(budget_bytes=large, batch_cap=3, hessian_key=pair) == [2] * 7 + [3]
    assert widths(budget_bytes=670 << 20, hessian_key=lambda u: u[0] % 2) == [3] * 5 + [2]
    assert [len(c) for c in wire._wire_chunks(units, {}, 2, budget_bytes=large)] == [8, 8, 1]


def expert_source(root, packed):
    from tessera.source_digest_cache import SourceDigestCache

    model = root / "model"
    config = dict(quantization_config=dict(expert_dtype="fp4")) if not packed else {}
    cfg = wire.write(model, "config.json", wire.codec.encoded(config))
    gen = torch.Generator().manual_seed(6389)
    weights, units, hessians, diags = {}, {}, {}, {}
    for role, group, rows, cols in (("w1", "in", 32, 64), ("w2", "out", 64, 32), ("w3", "in", 32, 64)):
        source = STACK + "." + role
        if packed:
            weights[source] = torch.randn(3, rows, cols, generator=gen).bfloat16()
        for expert in range(3):
            name = f"{STACK}.{expert}.{role}"
            key = name + ".weight"
            if not packed:
                weights[key] = torch.randint(-128, 128, (rows, cols // 2), generator=gen, dtype=torch.int8)
                weights[name + ".scale"] = torch.full((rows, cols // 32), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            units[name] = dict(tensor=key, source_tensor=source if packed else key, expert=expert,
                source_layout="packed" if packed else MOE_SOURCE_UNPACKED, projection=role, group=group,
                source_slice=dict(expert=expert, selector="whole", transpose=False) if packed else None,
                rows=rows, cols=cols)
            hessians[name] = torch.eye(cols) * (expert + 1)
            diags[name] = torch.rand(rows, generator=gen) + 0.5
    path = model / "weights.safetensors"
    save_file(weights, path)
    cache = root / "cache"
    cache.mkdir()
    digest = SourceDigestCache(cache, source=model, quiescent_seconds=0).sha256(path)
    spec = dict(source_digest_cache=str(cache), source_files=wire.write(root, "files", wire.codec.encoded({path.name: digest})))
    plan = dict(model=str(model), tensor_parallel=2, format_entries={}, stacks={STACK: {}}, expert_units=units,
                rank_shapes={name: [u["rows"] // 2, u["cols"]] for name, u in units.items()},
                config_sha256=cfg["sha256"], index_sha256=None)
    activation = ActivationSource(hessians, dict(text_sha256="a"*64, fit_tokens=2, fit_ids_sha256="b"*64), hout_diags=diags)

    def run(cap, output):
        checkpoint = config, wire.campaign_source(plan, spec, root, output)["tensors"]
        return wire._encode_module(plan, dict(moe_batch_cap=cap), root, output, "cpu", STACK,
                                   list(units), [FMT], activation, checkpoint)

    return run, units, diags


@pytest.mark.parametrize("packed", [False, True])
def test_expert_wire_bytes_and_order(tmp_path, monkeypatch, packed):
    """Two CPUs, 4 GiB. Compare every published file, rank size and logical slot."""
    from tessera import export
    from unittest.mock import Mock

    run, units, diags = expert_source(tmp_path, packed)
    serial, batched = tmp_path / "serial", tmp_path / "batched"
    reference = run(1, serial)
    opens = Mock(wraps=wire._wire_sources)
    monkeypatch.setattr(wire, "_wire_sources", opens)
    prepare = wire._prepare_chunk
    def observe_chunk(chunk, *args, **kwargs):
        assert len({(u["rows"], u["cols"]) for _, _, u in chunk}) == 1
        return prepare(chunk, *args, **kwargs)
    monkeypatch.setattr(wire, "_prepare_chunk", observe_chunk)
    encode, batches, ranks = export.encode_linears_planes, [], []
    capture = wire._capture_rank_sizes

    def observe(weights, **kwargs):
        names = [name.removesuffix(".weight") for name in kwargs["names"]]
        for name, extra in zip(names, kwargs["per_unit"], strict=True):
            assert torch.equal(extra["row_weight"], diags[name])
        if not packed and names[0].endswith(".w1"):
            first, second = kwargs["per_unit"]
            assert first["ldl"] is second["ldl"]
        batches.append(names)
        return encode(weights, **kwargs)

    def rank_sizes(plan, module, output, pending):
        ranks.extend(name for name, _, _ in pending)
        capture(plan, module, output, pending)

    monkeypatch.setattr(export, "encode_linears_planes", observe)
    monkeypatch.setattr(wire, "_capture_rank_sizes", rank_sizes)
    actual = run(2 if packed else 3, batched)
    assert ranks == list(actual[FMT]) == list(units)
    assert opens.call_count == (3 if packed else 1)
    assert any(len(names) > 1 for names in batches)
    if not packed:
        for expert in range(3):
            assert [f"{STACK}.{expert}.w1", f"{STACK}.{expert}.w3"] in batches
        assert [f"{STACK}.{expert}.w2" for expert in range(3)] in batches
        assert all("native_mxfp4" in row for row in actual[FMT].values())
    assert wire.codec.encoded(actual) == wire.codec.encoded(reference)
    assert len(list(serial.glob("*.tessera"))) == len(units)
    assert (serial / "source_digest_receipt.json").is_file()
    assert {p.name: p.read_bytes() for p in batched.iterdir()} == {p.name: p.read_bytes() for p in serial.iterdir()}


@pytest.mark.parametrize("failure", ["encode", "read", "both", None])
def test_wire_prefetch_overlap_and_release(tmp_path, monkeypatch, failure):
    """Two CPUs, 4 GiB. Hold the first encode until the next input arrives."""
    from contextlib import contextmanager
    from threading import Event, current_thread
    from weakref import ref
    import safetensors
    from tessera import export

    run, _, _ = expert_source(tmp_path, False)
    encoding, ready = Event(), Event()
    completed = []
    workers, reads, buffers, closed, handles = set(), [], [], [], []
    sources, prepare, encode = wire._wire_sources, wire._prepare_chunk, export.encode_linears_planes
    read_error, encode_error = OSError("input failed"), RuntimeError("encode failed")
    original_open, chunks = safetensors.safe_open, wire._wire_chunks

    def observe_open(*args, **kwargs):
        handle = original_open(*args, **kwargs)
        if current_thread() in workers:
            handles.append(handle)
        return handle

    def bounded(*args, **kwargs):
        for index, chunk in enumerate(chunks(*args, **kwargs)):
            assert index <= len(completed) + 1
            yield chunk

    @contextmanager
    def observe_source(*args):
        with sources(*args) as (read, shape):
            def observe(key):
                workers.add(current_thread())
                reads.append(key)
                if len(reads) == 3:
                    assert encoding.wait(30)
                if len(reads) == 4 and failure in ("read", "both"):
                    ready.set()
                    raise read_error
                weight, binding = read(key)
                if len(reads) == 3:
                    buffers.append(ref(weight))
                return weight, binding
            try:
                yield observe, shape
            finally:
                closed.append(all(not thread.is_alive() for thread in workers))

    def observe_prepare(*args, **kwargs):
        inputs = prepare(*args, **kwargs)
        if len(reads) == 4:
            buffers.extend(ref(row[2]) for row in inputs)
            ready.set()
        return inputs

    def observe_encode(weights, **kwargs):
        if not encoding.is_set():
            encoding.set()
            assert ready.wait(30)
            assert len(reads) == 4
            if failure in ("encode", "both"):
                raise encode_error
        result = encode(weights, **kwargs)
        completed.append(kwargs["names"])
        return result

    monkeypatch.setattr(safetensors, "safe_open", observe_open)
    monkeypatch.setattr(wire, "_wire_chunks", bounded)
    monkeypatch.setattr(wire, "_wire_sources", observe_source)
    monkeypatch.setattr(wire, "_prepare_chunk", observe_prepare)
    monkeypatch.setattr(export, "encode_linears_planes", observe_encode)
    output = tmp_path / "out"
    if failure:
        error = read_error if failure == "read" else encode_error
        with pytest.raises(type(error)) as caught:
            run(2, output)
        assert caught.value is error
        if failure != "read":
            assert not list(output.glob("*.tessera"))
    else:
        assert len(run(2, output)[FMT]) == len(reads) == 9
    assert len(workers) == 1 and closed == [True]
    handle, = handles
    with pytest.raises(safetensors.SafetensorError, match="closed"):
        handle.keys()
    assert len(buffers) == (1 if failure in ("read", "both") else 3)
    assert all(buffer() is None for buffer in buffers)


@pytest.mark.parametrize("layout", ["sliced", "unpacked", "packed"])
def test_six_recipe_identities_hash_each_cpu_role_once(tmp_path, monkeypatch, layout):
    """Two CPUs, 4 GiB. Compare all wire keys with independent Tessera derivations."""
    from tessera import tensor_digest
    from tessera.cached_unit import dense_role_input_identity, dense_role_name, encoding_input_identity
    from tessera.export_serving import cached_input_identity, grid_for
    from tessera.wire_recipes import served_recipe

    sliced, packed = layout == "sliced", layout == "packed"
    name = "model.layers.0.fused" if sliced else STACK + ".0.w1"
    tensor = name + ".weight"
    source = STACK + ".w1" if packed else tensor
    weight = torch.randn(64, 32, generator=torch.Generator().manual_seed(6389)).bfloat16()
    save_file({source: weight.T.contiguous()[None] if packed else weight}, tmp_path / "w.safetensors")
    unit = dict(tensor=tensor, source_tensor=source, source_layout="packed" if packed else MOE_SOURCE_UNPACKED,
                source_slice=dict(expert=0, selector="whole", transpose=True) if packed else None,
                projection="w1", group="in", expert=0, rows=64, cols=32)
    entries = {f"{grid}-{rate}": dict(grid=grid, q256=rate)
               for grid in ("BF16", "E4M3", "E2M1x2") for rate in (768, 896)}
    entries["alias"] = entries["E2M1x2-896"]
    plan = dict(model=str(tmp_path), tensor_parallel=1, format_entries=entries, source_keys={name: tensor},
                producer_modules={name: name}, runtime_modules={name: name}, stacks={} if sliced else {STACK: {}},
                expert_units={} if sliced else {name: unit})
    parts = partition_members(name, [tensor], {tensor: 64}, [32, 32]) if sliced else [None]
    scales = {"E2M1x2-896": 0.25, "alias": 0.5}
    monkeypatch.setattr(wire, "_dense_roles", lambda *args: ({tensor: parts}, scales))
    activation = ActivationSource({name: torch.eye(32)}, dict(text_sha256="a"*64, fit_tokens=2, fit_ids_sha256="b"*64),
                                  hout_diags={name: torch.arange(1, 65).float()})
    digests = []
    def observe(value):
        if value.dtype == torch.bfloat16:
            assert value.device.type == "cpu"
            digests.append(tensor_identity(value))
            return digests[-1]
        return tensor_identity(value)

    with monkeypatch.context() as patch:
        patch.setattr(tensor_digest, "tensor_identity", observe)
        catalog = wire._encode_module(plan, {}, tmp_path, tmp_path, "cpu", name if sliced else STACK, [name],
                                      list(entries), activation, ({}, {source: "w.safetensors"}))
    roles = weight.chunk(2) if sliced else [weight]
    assert digests == [tensor_identity(role) for role in roles]
    producer = wire.expected_wire_producer({}, dict(image="test"))["tessera_commit"]
    for fmt, entry in entries.items():
        grid, rate = grid_for(entry["grid"]), entry["q256"]
        recipe = served_recipe(grid, rate, "dense" if sliced else "routed_moe")
        for record, role, part in zip(wire.wire_roles(catalog[fmt][name]), roles, parts, strict=True):
            if sliced:
                inputs = encoding_input_identity(role, tensor, grid, rate, activation=activation,
                                                 row_slice=(part.row_offset, 32), parent_rows=64)
                identity = dense_role_input_identity(inputs, part, 64, input_global_scale=scales.get(fmt))
                key = dense_role_name(part, 64)
            else:
                identity = cached_input_identity(None, role, tensor, unit, grid, rate, activation=activation)
                key = tensor
            assert record["identity"] == identity
            assert record["weight_wire_key"] == wire.codec.sha256(dict(producer=producer, name=key, grid=grid.name,
                q256=rate, recipe=recipe.to_config(), inputs=wire.physical_identity(identity)))
    first, alias = (wire.wire_roles(catalog[fmt][name])[0] for fmt in ("E2M1x2-896", "alias"))
    first["identity"]["source"].clear()
    assert alias["identity"]["source"] == tensor_identity(roles[0])
    if packed:
        from tessera.export import encode_linear

        extra = activation.for_unit(tensor, 32, "cpu", scale_plane=recipe.scale_plane)
        direct = encode_linear(weight.float(), name=tensor, grid=grid, q256=896, **vars(recipe), **extra)
        assert (tmp_path / alias["file"]).read_bytes() == direct.blob


def test_d4_batched_lut_and_source_reuse(tmp_path, monkeypatch):
    """Two CPUs, 1 GiB. Follow both role identities and the exact fit objects across six rates."""
    from types import SimpleNamespace
    from tessera import export, export_serving, tensor_digest

    weights = {f"u{i}.weight": torch.full((32, 64), i + 1, dtype=torch.bfloat16) for i in range(2)}
    save_file(weights, tmp_path / "weights.safetensors")
    names = {k.removesuffix(".weight"): k for k in weights}
    rates = (256, 384, 512, 640, 768, 896)
    entries = {str(q): dict(grid="E2M1x2", q256=q) for q in rates}
    entries["fp8"] = dict(grid="E4M3", q256=1024)
    plan = dict(model=str(tmp_path), tensor_parallel=1, format_entries=entries, source_keys=names,
                producer_modules=dict(pair="pair"), runtime_modules=dict(pair="pair"), stacks={}, expert_units={})
    checkpoint = {}, dict.fromkeys(weights, "weights.safetensors")
    activation = SimpleNamespace(for_unit=lambda *a, **kw: {})
    parts = {k: [SimpleNamespace(row_offset=0, source_rows=32, role=k)] for k in weights}
    monkeypatch.setattr(wire, "_dense_roles", lambda *a: (parts, {}))
    monkeypatch.setattr(wire, "_write_role", lambda out, filename, blob, identity: dict(blob=blob))
    observed, fits, seen = [], [], []

    def digest(weight):
        observed.append(tensor_identity(weight))
        return observed[-1]

    def identity(producer, role, name, routed, grid, rate, *, activation, source_identity, **options):
        assert source_identity is observed[-1] and source_identity == tensor_identity(weights[name])
        assert options == (policy if grid.name == "E2M1x2" else dict(scale_refit=policy["scale_refit"]))
        if grid.name == "E4M3":
            options["plane"] = "channel"
        return dict(source=source_identity, recipe=dict(grid=grid.name, q256=rate, **options))

    def prepare(batch, *, grid, scale_grid, scale_group_k, with_diagonals):
        assert (grid.name, scale_grid, scale_group_k, with_diagonals) == (
            "E2M1x2", policy["scale_grid"], policy["scale_group_k"], False)
        fits.append([(w, w._version) for w in batch])
        return tuple(fits[-1])

    def encode(batch, *, names, grid, q256, scale_refit, **options):
        assert scale_refit == policy["scale_refit"]
        seen.append(q256)
        if grid.name == "E4M3":
            assert not {"scale_grid", "scale_group_k", "initial_lut_scales"} & options.keys()
            return [(SimpleNamespace(blob=b"fp8"),) for _ in batch]
        frames = []
        assert (options["scale_grid"], options["scale_group_k"]) == (policy["scale_grid"], policy["scale_group_k"])
        for name, w, token, initial in zip(names, batch, options["initial_lut_scales"], fits[0], strict=True):
            assert token is initial and token[0] is w and token[1] == w._version
            assert torch.equal(w, weights[name].float())
            frames.append((SimpleNamespace(blob=bytes([int(w[0, 0])])),))
        return frames

    monkeypatch.setattr(export_serving, "cached_input_identity", identity)
    monkeypatch.setattr(tensor_digest, "tensor_identity", digest)
    monkeypatch.setattr(export, "prepare_initial_lut_scales", prepare, raising=False)
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    settings = dict(scale_refit=2, scale_grid="po2", scale_group_k=32)
    keys = set()
    fp8_keys = {}
    for change in ({}, dict(scale_refit=3), dict(scale_grid="ue4m3"), dict(scale_group_k=16)):
        policy = settings | change
        observed.clear()
        fits.clear()
        seen.clear()
        catalog = wire._encode_module(plan | policy, {}, tmp_path, tmp_path, "cpu", "pair", list(names),
                                      list(entries), activation, checkpoint)
        assert observed == [tensor_identity(w) for w in weights.values()]
        assert seen == [*rates, 1024] and len(fits) == 1 and len(fits[0]) == 2
        for name in names:
            row = catalog["fp8"][name]
            assert row["blob"] == b"fp8"
            assert row["identity"]["recipe"] == dict(grid="E4M3", q256=1024, plane="channel", scale_refit=policy["scale_refit"])
            fp8_keys.setdefault((name, policy["scale_refit"]), set()).add(row["weight_wire_key"])
        for rate in rates:
            for i, name in enumerate(names):
                row = catalog[str(rate)][name]
                assert row["blob"] == bytes([i + 1])
                assert row["identity"]["recipe"] == dict(grid="E2M1x2", q256=rate, **policy)
                assert row["weight_wire_key"] not in keys
                keys.add(row["weight_wire_key"])
    assert len(fp8_keys) == 4 and all(len(group) == 1 for group in fp8_keys.values())


def test_d4_lut_starts_follow_the_diagonal_mode(monkeypatch):
    """One CPU, 16 MiB. Use one weight in three diagonal modes."""
    from collections import defaultdict
    from types import SimpleNamespace
    from tessera import export
    from tessera.export_serving import grid_for
    from tessera.wire_recipes import served_recipe

    grid = grid_for("E2M1x2")
    weight = torch.zeros(32, 64)
    diagonals = object()
    starts = {True: object(), False: object()}
    fits, published = [], {}

    def prepare(batch, *, grid, with_diagonals):
        assert grid.name == "E2M1x2" and len(batch) == 1 and batch[0] is weight
        fits.append(with_diagonals)
        return [starts[with_diagonals]]

    def encode(batch, *, names, per_unit, **options):
        assert all("with_diagonals" not in extra for extra in per_unit)
        if names == ["external"]:
            assert per_unit == [{"diagonals": diagonals}]
            assert not {"with_diagonals", "initial_lut_scales"} & options.keys()
        else:
            mode = names == ["fit"]
            assert options["with_diagonals"] is mode and per_unit == [{}]
            assert options["initial_lut_scales"] == [starts[mode]]
        return [(SimpleNamespace(blob=name.encode()),) for name in names]

    monkeypatch.setattr(export, "prepare_initial_lut_scales", prepare, raising=False)
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    inputs = [("fp4", (name, name, {}), weight, extra, ((i, 0, 0),))
              for i, (name, extra) in enumerate((
                  ("plain", {}), ("fit", {"with_diagonals": True}),
                  ("external", {"diagonals": diagonals, "with_diagonals": True}),
              ))]
    wire._encode_chunk(inputs, {"fp4": (grid, 896, served_recipe(grid, 896))}, defaultdict(list),
                       lambda key, blob, identity: published.update({key: blob}), None)
    assert fits == [False, True]
    assert published == {"plain": b"plain", "fit": b"fit", "external": b"external"}


@pytest.mark.parametrize("key,value", [("scale_refit", 4), ("scale_grid", "po2"), ("scale_group_k", 32)])
def test_wire_policy_requires_both_tessera_interfaces(monkeypatch, key, value):
    from tessera import export, export_serving

    policy = {key: value}
    def unsupported(weights):
        pytest.fail("unsupported Tessera call")

    monkeypatch.setattr(export_serving, "cached_input_identity", unsupported)
    with pytest.raises(ValueError, match=key):
        wire._prepare_chunk([], None, "cpu", {}, [], None, {}, {}, None, **policy)
    monkeypatch.setattr(export, "encode_linears_planes", unsupported)
    with pytest.raises(ValueError, match=key):
        wire._encode_chunk([], {}, {}, None, None, **policy)


@pytest.mark.parametrize("policy", [dict(scale_grid="po2"), dict(scale_group_k=32)])
def test_pinned_tessera_batch_wrapper_accepts_scale_policy(policy):
    from tessera import export

    wire._require_options(export.encode_linears_planes, policy)  # An older producer refuses (test above).


def _embedding_spec(tmp_path, monkeypatch, **settings):
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    key = "model.embed_tokens.weight"
    source = tmp_path / "source"
    config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], vocab_size=64, hidden_size=256,
                  num_hidden_layers=1, tie_word_embeddings=False)
    cfg = wire.write(source, "config.json", wire.codec.encoded(config))
    weights = source / "model.safetensors"
    table = torch.arange(64 * 256, dtype=torch.float32).sin().reshape(64, 256).bfloat16()
    save_file({key: table, "lm_head.weight": table.flip(0)}, weights)
    topology = wire.write(tmp_path, "topology.json", b"{}")
    # TP1 holds 131072 table bytes, 7680 body bytes, 704 scale bytes and 2304 column bytes.
    embedding = dict(tensor=key, owner="model.embed_tokens", shape=[64, 256], format="TESSERA_E2M1_K2_R896",
                     entry=dict(grid="E2M1x2", q256=896), resident_bytes_by_rank=[141760])
    plan = dict(model=str(source), tensor_parallel=1, config_sha256=cfg["sha256"], index_sha256=None,
                topology_sha256=topology["sha256"], embedding=embedding, **settings)
    spec = dict(plan_inputs=wire.write(tmp_path, "plan_inputs.json", wire.codec.encoded(plan)), topology=topology,
                source_files=wire.write(tmp_path, "source_files.json", wire.codec.encoded({weights.name: wire.file_sha256hex(weights)})),
                device="cpu")
    return spec


def test_embedding_wrapper_refuses_a_scale_policy_the_producer_lacks(tmp_path, monkeypatch):
    """One CPU, 256 MiB. Read a real checkpoint and check Tessera's scalar entry point."""
    from tessera import export

    def encode_linear(weight, *, grid, q256):  # a producer before D1
        pytest.fail("unsupported Tessera call")
    monkeypatch.setattr(export, "encode_linear", encode_linear)
    spec = _embedding_spec(tmp_path, monkeypatch, scale_grid="po2")
    with pytest.raises(ValueError, match="Tessera does not support scale_grid on .*encode_linear"):
        wire.wire_embedding(spec, tmp_path, tmp_path / "wire")
    assert not (tmp_path / "wire").exists()


def test_pinned_tessera_accepts_d5_options():
    from tessera import export, linear_encoding, cached_unit, shared_alphabet

    assert wire._option_target(export.encode_linears_planes) is linear_encoding.encode_linears_planes
    assert wire._accepts_option(export.encode_linears_planes, "column_importance")
    assert wire._accepts_option(cached_unit.make_unit_record, "observed_wire")
    assert wire._accepts_option(shared_alphabet.strip_shared_alphabet, "observed_wire")


@pytest.mark.parametrize("grid_name,fit", [("E2M1x2", True), ("E2M1x2", False), ("E4M3", True)])
def test_column_scores_follow_each_binding_across_rates(monkeypatch, grid_name, fit):
    """One CPU, 16 MiB. Reuse a weight with equal but distinct calibration tensors."""
    from collections import defaultdict
    from types import SimpleNamespace
    from tessera import export
    from tessera.export_serving import grid_for
    from tessera.manifest import RotationState
    from tessera.wire_recipes import served_recipe

    grid = grid_for(grid_name)
    recipes = {q: (grid, q, served_recipe(grid, q)) for q in (224, 352, 480, 608, 736, 864)}
    weight = torch.ones(32, 64)
    tensors = dict(ldl=torch.eye(64), hessian_diag=torch.ones(64), refit_metric=torch.eye(64), row_weight=torch.ones(32))
    base = dict(tensors, ldl_block=16, refit_reach_floor=True, refit_metric_trailing=torch.eye(64))
    cases = dict(plain=base, other=base, block=dict(base, ldl_block=8), fit=dict(base, with_diagonals=True),
                 rotated=dict(base, rotation=RotationState.R_IN_ONLY), external=dict(base, diagonals=object()))
    cases.update({k: base | {k: v.clone()} for k, v in tensors.items()})
    weights = dict.fromkeys(cases, weight)
    weights["other"] = weight.clone()
    batches, handles, published = [], {}, {}

    def prepare(batch, *, per_unit, rotation=RotationState.NONE, with_diagonals):
        batches.append(len(batch))
        assert all(extra.keys() == tensors.keys() | {"ldl_block"} for extra in per_unit)
        return [SimpleNamespace(weight=w, calibration=extra, rotation=rotation, mode=with_diagonals,
                                versions=[t._version for t in (w, *(extra[k] for k in tensors))])
                for w, extra in zip(batch, per_unit, strict=True)]

    def encode(batch, *, names, per_unit, **options):
        assert options["verify"]
        if names == ["external"]:
            assert per_unit == [cases["external"]]
            assert not {"column_importance", "initial_lut_scales", "with_diagonals"} & options.keys()
        else:
            assert ("initial_lut_scales" in options) == (fit and grid_name == "E2M1x2")
            for name, w, extra, handle in zip(names, batch, per_unit, options["column_importance"], strict=True):
                expected = cases[name]
                assert handles.setdefault(name, handle) is handle
                assert w is handle.weight is weights[name] and not w.is_inference()
                assert handle.rotation is options.get("rotation", RotationState.NONE) is expected.get("rotation", RotationState.NONE)
                assert handle.mode is options["with_diagonals"] is (name == "fit")
                assert "rotation" not in extra and "with_diagonals" not in extra
                assert extra["refit_metric_trailing"] is base["refit_metric_trailing"]
                assert handle.calibration["ldl_block"] == extra["ldl_block"] == expected["ldl_block"]
                assert all(handle.calibration[k] is extra[k] is expected[k] for k in tensors)
                assert handle.versions == [t._version for t in (w, *(extra[k] for k in tensors))]
        return [(SimpleNamespace(blob=name.encode(), observed_wire=object()),) for name in names]

    monkeypatch.setattr(export, "prepare_column_importance_scores", prepare, raising=False)
    starts = (lambda batch, **kw: tuple(batch)) if fit else None
    monkeypatch.setattr(export, "prepare_initial_lut_scales", starts, raising=False)
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    inputs = [(q, ((q, name), name, {}), weights[name], extra, ((i, q, 0),))
              for q in recipes for i, (name, extra) in enumerate(cases.items())]
    wire._encode_chunk(inputs, recipes, defaultdict(list), lambda k, blob, identity: published.update({k: blob}), None)
    assert sorted(batches) == [1, 1, 1, 6]
    assert published == {(q, name): name.encode() for q in recipes for name in cases}


@pytest.mark.parametrize("mode", ["batch", "embedding", "absent", "legacy"])
def test_verified_wire_reaches_record_and_window_storage(tmp_path, monkeypatch, mode):
    """Two CPUs, 1 GiB. Check the published bytes with the pinned record and alphabet readers."""
    from collections import defaultdict
    from hashlib import sha256
    from types import SimpleNamespace
    from tessera import cached_unit, export, shared_alphabet
    from tessera.export_serving import cached_input_identity, grid_for
    from tessera.wire_recipes import served_recipe

    make, strip = cached_unit.make_unit_record, shared_alphabet.strip_shared_alphabet
    missing = object()
    frames, received = [], []

    def verified(blob):
        observation = None if mode == "absent" else cached_unit.ObservedWire(blob)
        frames.append(SimpleNamespace(blob=blob, observed_wire=observation))
        return frames[-1]

    def observe(fn):
        def read(blob, *args, observed_wire=missing, **kw):
            assert observed_wire is (missing if mode == "absent" else frames[0].observed_wire)
            received.append((fn, blob))
            return fn(blob, *args, **kw)
        return read

    if mode != "legacy":
        monkeypatch.setattr(cached_unit, "make_unit_record", observe(make))
        monkeypatch.setattr(shared_alphabet, "strip_shared_alphabet", observe(strip))
    weight, grid = torch.ones(32, 64), grid_for("E2M1x2")
    recipe = served_recipe(grid, 896)
    if mode == "embedding":
        spec = _embedding_spec(tmp_path, monkeypatch)
        encode = export.encode_linear
        def scalar(w, **options):
            assert options["verify"]
            return verified(encode(w, **options).blob)
        monkeypatch.setattr(export, "encode_linear", scalar)
        ref = wire.wire_embedding(spec, tmp_path, tmp_path)
        catalog = wire.read_pin(tmp_path, ref)["catalog"]
        record = next(iter(catalog.values()))["model.embed_tokens"]
    else:
        identity = cached_input_identity(None, weight, "unit.weight", None, grid, 896)
        unit = export.encode_linear(weight, name="unit.weight", grid=grid, q256=896, **vars(recipe))
        def batch(weights, *, verify, **kw):
            assert verify
            return [(verified(unit.blob),)]
        monkeypatch.setattr(export, "encode_linears_planes", batch)
        results = {}
        inputs = [("fmt", ("key", "unit.weight", identity), weight, {}, ((0, 0, 0),))]
        with wire._wire_writer(tmp_path, results) as submit:
            wire._encode_chunk(inputs, {"fmt": (grid, 896, recipe)}, defaultdict(list), submit, None)
        record = results["key"]
    frame, = frames
    blob = frame.blob
    if mode != "legacy":
        assert [fn for fn, _ in received] == [make, strip] and all(raw is blob for _, raw in received)
    assert (tmp_path / record["file"]).read_bytes() == blob
    stored, digest, _ = strip(blob)
    assert record["blob_sha256"] == sha256(blob).hexdigest()
    assert record["stored_blob_sha256"] == sha256(stored).hexdigest()
    assert record["shared_alphabet_sha256"] == digest


@pytest.fixture
def hout_capture(tmp_path, monkeypatch):
    """One CPU, 16 MiB. Use real file pins and a capture with one unused projection."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from safetensors.torch import save

    vectors = {"z": torch.tensor([1., 2., 3.]), "a": torch.tensor([9.], dtype=torch.float64), "unused": torch.ones(2)}
    ref = wire.write(tmp_path, "hout.safetensors", save(vectors))
    spec = dict(hout_diags=ref, source_files=wire.write(tmp_path, "sources", b"{}"),
                hessian_reference=wire.write(tmp_path, "fit.references.json", b"{}"))
    plan = dict(config_sha256="a"*64, index_sha256=None, fixed_members={}, stacks={},
                source_keys={"dense": "z.weight"}, expert_units={"routed": dict(tensor="a.weight")})
    identity = dict(source_files={"config.json": plan["config_sha256"]}, hout_diag_sha256=ref["sha256"],
                    units={"a": [1, 8], "z": [3, 8], "unused": [2, 8]})
    owner = SimpleNamespace(document_sha256=spec["hessian_reference"]["sha256"],
                            canonical_manifest=lambda: dict(identity=identity))
    def capture(path, *, canonical_capture, hout_diags):
        return SimpleNamespace(hessians=nullcontext(owner), provenance={}, hout_diags=hout_diags)
    monkeypatch.setattr(ActivationSource, "from_capture", capture)
    monkeypatch.setattr(wire, "campaign_fit_draw", lambda *a: (None, {}))
    return plan, spec, identity, vectors


@pytest.mark.parametrize("indexed", [False, True])
def test_wire_bundle_and_catalog_load_only_their_hout_units(tmp_path, monkeypatch, hout_capture, indexed):
    from types import MappingProxyType
    from safetensors import safe_open
    from tessera import activation_source

    plan, spec, identity, vectors = hout_capture
    index = dict(file_sha256=identity["hout_diag_sha256"]) if indexed else None
    if indexed:
        spec["hout_diags_index"] = wire.write(tmp_path, "index.json", wire.codec.encoded(index))
    requests = []
    def subset(path, units, *, expected_file_sha256, index):
        assert path == tmp_path / "hout.safetensors" and expected_file_sha256 == wire.file_sha256hex(path)
        requests.append((units, index))
        with safe_open(path, framework="pt") as file:
            return MappingProxyType({u: file.get_tensor(u) for u in units})
    monkeypatch.setattr(activation_source, "load_hout_diags_subset", subset, raising=False)
    monkeypatch.setattr("prismaquant.pact_campaign_io.read_tensors", lambda *a: pytest.fail("full diagonal read"))
    blocks = [dict(module=n, members=[n, "unused"], candidate_formats=[[FMT, FMT]]) for n in ("dense", "routed")]
    topology = wire.write(tmp_path, "topology", wire.codec.encoded(dict(blocks=blocks)))
    plan["topology_sha256"] = topology["sha256"]
    job = dict(spec, topology=topology, plan_inputs=wire.write(tmp_path, "plan", wire.codec.encoded(plan)),
               shards=[dict(block=b["module"], start=0, end=1) for b in blocks])
    monkeypatch.setattr(wire, "_wire_provenance", lambda *a: None)
    monkeypatch.setattr(wire, "_wire_checkpoint", lambda *a: ({}, {}))
    def encode(plan, spec, base, output, device, module, members, formats, activation, *args, **kwargs):
        assert activation.hout_diags.keys() == {"z", "a"}
        assert all(torch.equal(activation.hout_diags[u], vectors[u]) for u in ("z", "a"))
        return {}
    monkeypatch.setattr(wire, "_encode_module", encode)
    wire.wire_shard(job, tmp_path, tmp_path / "out", device="cpu")
    calibration = dict(hout_diag=tensor_identity(vectors["z"][1:]))
    role = dict(blob_bytes=1, blob_sha256="b"*64, source_wire_sha256="b"*64,
                identity=dict(calibration=calibration, dense_slice=dict(row_offset=1, source_rows=2)))
    def catalog(name):
        shard = dict(inputs=spec, catalog={FMT: {"dense": role}})
        return wire.stage1_wire_catalog(dict(spec, wire_shard=wire.write(tmp_path, name, wire.codec.encoded(shard))),
                                        tmp_path, plan)
    catalog("good")
    assert requests == [(["a", "z"], index), (["z"], index)]
    calibration["hout_diag"] = tensor_identity(vectors["z"][:2])
    with pytest.raises(ValueError, match="wire output Fisher identity"):
        catalog("wrong")
    if indexed:
        (tmp_path / "index.json").write_bytes(b"{}")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            catalog("bad-index")


def test_hout_subset_preserves_manifest_and_vector_checks(tmp_path, monkeypatch, hout_capture):
    from tessera import activation_source

    plan, spec, identity, vectors = hout_capture
    with wire._wire_activation(plan, spec, tmp_path, units={"z"}) as source:
        assert set(source.hout_diags) == {"z"}  # The pinned producer loads only the encoded units.
    selected = {"z": vectors["z"]}
    monkeypatch.setattr(activation_source, "load_hout_diags_subset", lambda *a, **kw: selected, raising=False)

    def refuse(reason):
        with pytest.raises(ValueError, match=reason), wire._wire_activation(plan, spec, tmp_path, units={"z"}):
            pytest.fail("invalid output weights reached the encoder")

    with monkeypatch.context() as patch:
        patch.setitem(identity, "hout_diag_sha256", "0"*64)
        refuse("differ from the Hessian capture")
    with monkeypatch.context() as patch:
        patch.delitem(identity["units"], "z")
        refuse("unit roster")
    selected.clear()
    refuse("unit roster")
    selected.update(vectors)
    refuse("unit roster")
    selected.clear()
    for vector in (torch.ones(2), torch.ones(3, dtype=torch.int32), torch.tensor([1., 2., float("nan")]),
                   torch.tensor([1., 0., 3.])):
        selected["z"] = vector
        refuse("finite, strictly positive weight")


def test_equal_rate_scale_groups_do_not_share_wires_or_fits(tmp_path, monkeypatch):
    """One CPU, 256 MiB. Use the same source and activation for both scales."""
    from types import SimpleNamespace
    from tessera import export, export_serving
    from prismaquant.pact_campaign_plan import format_entry

    save_file({"u.weight": torch.ones(32, 64, dtype=torch.bfloat16)}, tmp_path / "w.safetensors")
    fmts = ["TESSERA_E2M1_K2_R512_S64", "TESSERA_E2M1_K2_R512_S16"]
    plan = dict(model=str(tmp_path), tensor_parallel=1, source_keys={"u":"u.weight"}, scale_group_k=32,
                format_entries={f:format_entry(f) for f in fmts}, producer_modules={"u":"u"}, runtime_modules={"u":"u"},
                stacks={}, expert_units={})
    parts = {"u.weight":[SimpleNamespace(row_offset=0, source_rows=32, role="u")]}
    monkeypatch.setattr(wire, "_dense_roles", lambda *a: (parts, {}))
    monkeypatch.setattr(wire, "_write_role", lambda out, filename, blob, identity: dict(blob=blob))
    def identity(producer, role, name, routed, grid, rate, *, activation, **options):
        return dict(recipe=dict(grid=grid.name, q256=rate, **options))
    def prepare(batch, *, grid, scale_group_k, with_diagonals):
        return [bytes(w.numel() // (2 * scale_group_k)) for w in batch]
    scores = []
    def encode(batch, *, scale_group_k, initial_lut_scales, column_importance, **options):
        scores.extend(column_importance)
        return [(SimpleNamespace(blob=bytes([scale_group_k]) + plane),) for plane in initial_lut_scales]
    monkeypatch.setattr(export_serving, "cached_input_identity", identity)
    monkeypatch.setattr(export, "prepare_initial_lut_scales", prepare, raising=False)
    monkeypatch.setattr(export, "prepare_column_importance_scores", lambda batch, **kw: [object() for w in batch], raising=False)
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    catalog = wire._encode_module(plan, {}, tmp_path, tmp_path, "cpu", "u", ["u"], fmts,
                                  SimpleNamespace(for_unit=lambda *a, **kw: {}), ({}, {"u.weight":"w.safetensors"}))
    coarse, fine = [catalog[f]["u"] for f in fmts]
    assert coarse["weight_wire_key"] != fine["weight_wire_key"]
    assert coarse["blob"] == b"\x40" + bytes(16) and fine["blob"] == b"\x10" + bytes(64)
    assert len(set(scores)) == 2


@pytest.mark.parametrize("refit", [2, None])
def test_mx_wire_cache_identity(tmp_path, monkeypatch, refit):
    """One worker, 256 MiB. All five candidates share source and calibration."""
    from types import SimpleNamespace
    from tessera import export, export_serving
    from tessera.manifest import ScalePlaneKind
    from prismaquant.pact_campaign_plan import format_entry

    save_file({"u.weight": torch.ones(32, 256, dtype=torch.bfloat16)}, tmp_path / "w.safetensors")
    fmts = ["TESSERA_E4M3_K1_R1024"+s for s in ("", "_S32", "_S64", "_S128", "_S256")]
    plan = dict(model=str(tmp_path), tensor_parallel=1, source_keys={"u":"u.weight"}, scale_group_k=16, scale_refit=2,
                format_entries={f:format_entry(f) for f in fmts}, producer_modules={"u":"u"}, runtime_modules={"u":"u"},
                stacks={}, expert_units={})
    if refit is None:
        del plan["scale_refit"]
        fmts.reverse()
        monkeypatch.setattr(wire, "_source_option", lambda *args: {})
    parts = {"u.weight":[SimpleNamespace(row_offset=0, source_rows=32, role="u")]}
    monkeypatch.setattr(wire, "_dense_roles", lambda *a: (parts, {}))
    monkeypatch.setattr(wire, "_write_role", lambda out, filename, blob, identity: dict(blob=blob))
    def identity(producer, role, name, routed, grid, rate, *, activation, **options):
        plane = "mx" if "scale_group_k" in options else "channel"
        return dict(calibration={"plane": plane}, recipe=dict(grid=grid.name, q256=rate, plane=plane, **options))
    def encode(batch, *, scale_plane, scale_refit=None, scale_group_k=None, **options):
        assert scale_refit == refit and "initial_lut_scales" not in options
        assert scale_plane is (ScalePlaneKind.MX if scale_group_k else ScalePlaneKind.CHANNEL)
        return [(SimpleNamespace(blob=bytes(8192 // scale_group_k if scale_group_k else 64)),)]
    monkeypatch.setattr(export_serving, "cached_input_identity", identity)
    monkeypatch.setattr(export, "prepare_initial_lut_scales", lambda *a, **kw: pytest.fail("LUT fit on FP8"), raising=False)
    monkeypatch.setattr(export, "encode_linears_planes", encode)
    catalog = wire._encode_module(plan, {}, tmp_path, tmp_path, "cpu", "u", ["u"], fmts,
                                  SimpleNamespace(for_unit=lambda *a, **kw: {}), ({}, {"u.weight":"w.safetensors"}))
    if refit is None:
        fmts.reverse()
    rows = [catalog[f]["u"] for f in fmts]
    assert [r["identity"]["calibration"]["plane"] for r in rows] == ["channel"] + ["mx"] * 4
    with pytest.raises(ValueError, match="scale plane"):
        wire._check_recipe(dict(recipe=dict(grid="E4M3")), {})
    assert len({r["weight_wire_key"] for r in rows}) == 5
    assert [r["identity"]["recipe"].get("scale_group_k") for r in rows] == [None, 32, 64, 128, 256]
    assert [len(r["blob"]) for r in rows] == [64, 256, 128, 64, 32]
    with pytest.raises(ValueError, match="scale plane"):
        wire._check_recipe(dict(recipe=dict(grid="E4M3", plane="channel", scale_group_k=32)), dict(scale_group_k=32))
    mx = SimpleNamespace(scale_plane=ScalePlaneKind.MX)
    grid = SimpleNamespace(name="E4M3")
    assert wire._format_scale_policy({}, grid, mx, fmt=fmts[1], encode=lambda *, group: None) == {"group": 32}
    with pytest.raises(ValueError, match="cannot encode"):
        wire._format_scale_policy({}, grid, mx, fmt=fmts[1], encode=lambda: None)
