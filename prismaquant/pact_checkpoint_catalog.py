"""Select and materialize checkpoints from a PACT Hugging Face catalog."""

from __future__ import annotations

from binascii import a2b_base64, b2a_base64
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
from os import fstat
from stat import S_ISREG

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex, is_sha256hex
from .pact_campaign_roles import EDITIONS, resolve_platform_tier, tier_admits

GB = 10**9
INDEX = "manifests/index.json"
SENSITIVITY = "sensitivity.json"
SERVING = "manifests/serving.json"
CONFIG = "config.json"
WEIGHT_INDEX = "model.safetensors.index.json"
MANIFEST = "tessera_serving_manifest.json"
LOADER_FILES = (CONFIG, WEIGHT_INDEX, MANIFEST)
REVISION_README = "README" + ".md"
UPLOAD_PLAN = "upload-plan.json"
HEADS = ("vision", "mtp")
QWEN_VL = {"Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration"}
MTP_HEAD_ERROR = "The pinned MTP draft loader needs passthrough lm_head.weight or tied embeddings. Tessera wire heads need draft-loader support."
MTP_COUNTS = ("mtp_num_hidden_layers", "num_mtp_layers", "num_nextn_predict_layers")
MTP_ENGINE_ARGS = ("--speculative-config", '{"method":"mtp","num_speculative_tokens":1}')
CHECK = Contract()
require = CHECK.require
_FILE_PUNCTUATION = str.maketrans("", "", "_.@+-")
SCHEMA = "prismaquant.pact_checkpoint_catalog"
INDEX_SCHEMA = f"{SCHEMA}.index.v2"
SENSITIVITY_SCHEMA = f"{SCHEMA}.sensitivity.v2"
CARD_WINDOWS = (
    (10, "7", "9", ".5"), (12, "8.5", "11", ".5"), (16, "11", "14.5", ".5"),
    (20, "14", "18", ".5"), (24, "17", "21.5", ".5"), (32, "22.5", "29", ".5"),
    (40, "28", "36", "1"), (48, "33.5", "43", "1"), (64, "45", "57.5", "1"),
    (72, "50.5", "65", "2"), (80, "56", "72", "2"), (96, "67", "86.5", "2"),
    (128, "90", "115", "4"), (141, "99", "127", "4"), (192, "134", "173", "4"),
)


def flat_filename(name):
    return name.isascii() and name[:1].isalnum() and name.translate(_FILE_PUNCTUATION).isalnum()


def gb_bytes(value):
    digits = value.replace(".", "", 1) if isinstance(value, str) else ""
    if digits.isascii() and digits.isdecimal():
        whole, _, fraction = value.partition(".")
        require(not fraction[9:].rstrip("0"), "GB must represent a nonnegative whole byte count")
        return int(whole or "0") * GB + int(fraction[:9].ljust(9, "0"))
    from decimal import Decimal, InvalidOperation

    try:
        numerator, denominator = Decimal(value).as_integer_ratio()
    except (InvalidOperation, OverflowError, TypeError, ValueError) as exc:
        raise ValueError("GB must be a finite decimal") from exc
    size, remainder = divmod(numerator * GB, denominator)
    require(size >= 0 and remainder == 0, "GB must represent a nonnegative whole byte count")
    return size


def encode_choices(indices, width):
    size = (len(indices) * width + 7) // 8
    packed = sum(index << (i * width) for i, index in enumerate(indices))
    return b2a_base64(packed.to_bytes(size, "little"), newline=False).decode("ascii")


def encode_block_menus(blocks, shards):
    formats = sorted({fmt for menu in blocks.values() for fmt in menu})
    by_format = {fmt: i for i, fmt in enumerate(formats)}
    by_shard = {shard: i for i, shard in enumerate(sorted(shards))}
    return dict(formats=formats, blocks={
        block: [[by_format[fmt], by_shard[name], wire, resident, loss]
                for fmt, (name, wire, resident, loss) in sorted(menu.items())]
        for block, menu in blocks.items()
    })


def _checked_json(raw, digest, schema):
    if digest is not None:
        require(bytes_sha256hex(raw) == CHECK.sha256(digest, where=schema), f"{schema}: SHA-256 differs")
    doc = strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate field {key}"),
                            constant=lambda value: ValueError(f"invalid number {value}"))
    expected = {"index": INDEX_SCHEMA, "sensitivity": SENSITIVITY_SCHEMA}.get(schema, f"{SCHEMA}.{schema}.v1")
    require(isinstance(doc, dict) and doc.get("schema") == expected, f"invalid {schema} schema")
    return doc


def freeze_file(source, destination, digest, size=None):
    """Copy one stream into private package storage and verify the written bytes."""
    from .io_buffers import copy_extent

    with source.open("rb") as src, destination.open("xb") as dst:
        observed = fstat(src.fileno())
        require(S_ISREG(observed.st_mode), f"expected a regular file at {source}")
        count = observed.st_size
        require((size is None or size == count)
                and copy_extent(src.fileno(), dst.fileno(), 0, count) == digest
                and fstat(src.fileno()).st_size == count, f"file identity differs for {source.name}")
    destination.chmod(0o444)
    return dict(bytes=count, sha256=digest)


def verify_revision_trees(output):
    """Verify all local revision rosters and file bytes against the upload plan."""
    plan = output / UPLOAD_PLAN
    require(not plan.is_symlink() and plan.is_file(), "upload-plan.json must be a regular file")
    revisions = _checked_json(plan.read_bytes(), None, "upload")["revisions"]
    require({"main", "catalog"} <= revisions.keys(), "upload plan requires main and catalog revisions")
    for name, files in revisions.items():
        required = {INDEX, SENSITIVITY, SERVING} if name == "catalog" else set(LOADER_FILES)
        if name == "main":
            required.update((REVISION_README, INDEX, SENSITIVITY))
        require(required <= files.keys(), f"missing required files in revision {name}")
    require({p.name for p in output.iterdir()} == revisions.keys() | {UPLOAD_PLAN}, "revision roster differs")
    digests = {}
    for name, files in revisions.items():
        require(flat_filename(name), "invalid revision name")
        root = output / name
        require(root.is_dir() and not root.is_symlink(), f"invalid revision tree at {name}")
        paths = {}
        for path in root.rglob("*"):
            require(not path.is_symlink(), f"symlink in revision {name} at {path.name}")
            if not path.is_dir():
                paths[path.relative_to(root).as_posix()] = path
        require(paths.keys() == files.keys(), f"file roster differs in revision {name}")
        for filename, path in paths.items():
            stat = path.stat()
            record = files[filename]
            require(S_ISREG(stat.st_mode) and stat.st_size == record["bytes"], f"file identity differs for {path}")
            inode = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            if inode not in digests:
                digests[inode] = file_sha256hex(path)
            require(digests[inode] == record["sha256"], f"file identity differs for {path}")
    _verify_catalog_revisions(output, revisions)
    return revisions


def _mtp_fields(config):
    text = config.get("text_config", config)
    configs = (config, text) if text is not config else (config,)
    counts = [(obj, key) for obj in configs for key in MTP_COUNTS if key in obj]
    nested = [obj["mtp"] for obj in configs if "mtp" in obj]
    for obj in nested:
        require(isinstance(obj, dict) and "num_hidden_layers" in obj, "invalid MTP layer config")
        counts.append((obj, "num_hidden_layers"))
    values = {CHECK.integer(obj[key], where=key, minimum=0) for obj, key in counts}
    require(len(values) <= 1, "MTP config layer counts disagree")
    return counts, nested, bool(values - {0})


def available_heads(config):
    if "vision_config" in config:
        require(isinstance(config["vision_config"], dict) and config["vision_config"], "invalid vision_config")
    return "vision_config" in config, _mtp_fields(config)[2]


def required_engine_args(config, vision, mtp=False):
    architectures = set(config["architectures"])
    speculative = MTP_ENGINE_ARGS if mtp else ()
    if architectures & QWEN_VL or "vision_config" in config:
        require(available_heads(config)[0], "vision architecture has no vision_config")
        require(vision or architectures and architectures <= QWEN_VL,
                "text-only loading has no verified engine argument for this vision architecture")
        return speculative if vision else ("--language-model-only", *speculative)
    require(architectures and all(name.endswith("ForCausalLM") for name in architectures),
            "checkpoint architecture has no verified text-only loader")
    return speculative


def mtp_head_error(config, tensors):
    text = config.get("text_config", config)
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
    require(type(tied) is bool, "tie_word_embeddings must be a boolean")
    if any(name.endswith((".wire_bytes", ".wire")) and name.split(".")[-2] == "lm_head" for name in tensors):
        return MTP_HEAD_ERROR
    if tied and not any(name.endswith(".embed_tokens.weight") for name in tensors):
        return "The pinned MTP draft loader needs passthrough tied embeddings."
    if not tied and "lm_head.weight" not in tensors:
        return MTP_HEAD_ERROR
    return None


def component_config(config, *, vision, mtp):
    """Retain the loader architecture and set the MTP layer count."""
    from copy import deepcopy

    has_vision, has_mtp = available_heads(config)
    require(not vision or has_vision, "vision shards and vision_config disagree")
    require(not mtp or has_mtp, "MTP shards and config layer counts disagree")
    result = deepcopy(config)
    result.pop("language_model_only", None)
    require(result.get("speculative_config") is None, "speculative settings belong to the serving command")
    if not mtp:
        counts, nested, _ = _mtp_fields(result)
        for obj, key in counts:
            obj[key] = 0
        for obj in nested:
            if "layer_types" in obj:
                obj["layer_types"] = []
    return result


@dataclass(frozen=True)
class CheckpointChoice:
    edition: str
    formats: tuple[str, ...]
    shards: tuple[str, ...]
    resident_bytes: int
    loss_ticks: int
    wire_bytes: int
    budget_bytes: int
    kv_reserve_bytes: int
    vision: bool
    mtp: bool
    required_engine_args: tuple[str, ...]


class CheckpointCatalog:
    """Check a pinned catalog and find an exact budget optimum."""

    def __init__(self, index_raw, sensitivity_raw, *, index_sha256=None):
        self.index = _checked_json(index_raw, index_sha256, "index")
        self.table = _checked_json(sensitivity_raw, self.index["sensitivity_sha256"], "sensitivity")
        self.shards = self.table["shards"]
        blocks = self.table["blocks"]
        formats, names = self.table["formats"], sorted(self.shards)
        require(formats == sorted(set(formats)), "invalid catalog format roster")
        self.mixed_formats = CHECK.mapping(self.table["mixed_formats"], where="mixed block formats")
        require(self.mixed_formats.keys() <= set(formats), "unowned mixed block formats")
        require(all(map(is_sha256hex, self.mixed_formats)), "invalid mixed block choice digest")
        self.allowed = {edition: {
            fmt for fmt in formats if tier_admits(edition, self.mixed_formats.get(fmt, fmt))
        } for edition in EDITIONS}
        require(self.allowed["blackwell"] == set(formats), "unknown catalog format")
        self.formats, self.names = formats, names
        self.menus = tuple(blocks[block] for block in sorted(blocks))
        self.choice_width = self.table["choice_width"]
        self.components = self.table["components"]
        self.fixed_formats = CHECK.mapping(self.table.get("fixed_formats"), where="fixed frame formats")
        self.text_engine_args = tuple(self.index["text_only_engine_args"])
        require(self.components.keys() == {"base", "ple", *HEADS}, "invalid component roster")
        require(self.fixed_formats.keys() <= set(self.components["base"]["shards"])
                and all(tier_admits("a16", fmt, fixed=True) for fmt in self.fixed_formats.values()),
                "a16 excludes a fixed frame format")
        require(blocks and self.table["frontiers"].keys() == set(EDITIONS), "invalid edition or block roster")
        require(type(self.choice_width) is int
                and self.choice_width == max(1, (max(map(len, self.menus)) - 1).bit_length()) <= 16,
                "invalid frontier choice width")
        require(type(self.table["loss_scale"]) is int and self.table["loss_scale"] > 0, "invalid loss scale")
        require(0 < self.table["quantizable_params"] <= self.table["total_unique_params"], "invalid model counts")
        refs = []
        for record in self.components.values():
            refs.extend(record["shards"])
            CHECK.integer(record["resident_bytes"], where="component resident bytes", minimum=0)
            CHECK.integer(record["params"], where="component parameter count", minimum=0)
        require(sum(row["params"] for row in self.components.values()) == self.table["total_unique_params"]
                and self.components["base"]["params"] >= self.table["quantizable_params"], "model populations differ")
        require(self.components["ple"]["resident_bytes"] == 0, "host PLE has GPU resident bytes")
        format_count, shard_count = len(formats), len(names)
        for menu in self.menus:
            require(0 < len(menu) <= 65536, "invalid block menu")
            previous = -1
            for fmt, shard, wire, resident, loss in menu:
                if not (type(fmt) is int and previous < fmt < format_count
                        and type(shard) is int and 0 <= shard < shard_count):
                    raise ValueError("invalid block menu indexes")
                if not (type(wire) is type(resident) is type(loss) is int and wire >= 0 and resident >= 0 and loss >= 0):
                    raise ValueError("invalid block price")
                refs.append(names[shard])
                previous = fmt
        require(len(refs) == len(self.shards) and set(refs) == self.shards.keys(), "invalid shard ownership")
        for name, record in (self.shards | self.table["assets"]).items():
            size = record["bytes"]
            if not (flat_filename(name) and type(size) is int and size > 0 and is_sha256hex(record["sha256"])):
                raise ValueError(f"invalid file identity for {name}")
        require(not (self.shards.keys() & self.table["assets"].keys()), "loader asset collides with a shard")
        assets = self.table["assets"]
        require({"tokenizer_config.json", "tokenizer.json"} <= assets.keys(),
                "loader assets need a tokenizer config and vocabulary")
        self.resident = {}
        size = (len(blocks) * self.choice_width + 7) // 8
        encoded_choice_length = 4 * ((size + 2) // 3)
        for edition, rows in self.table["frontiers"].items():
            previous_resident, previous_loss = -1, None
            for resident, loss, indices in rows:
                require(type(resident) is int and resident > previous_resident and type(loss) is int and loss >= 0
                        and (previous_loss is None or loss < previous_loss) and len(indices) == encoded_choice_length,
                        f"invalid {edition} frontier")
                previous_resident, previous_loss = resident, loss
            require(rows, f"empty {edition} frontier")
            self.resident[edition] = tuple(row[0] for row in rows)

    @cached_property
    def frame_formats(self):
        return ({name: fmt for name, fmt in self.fixed_formats.items() if fmt not in ("BF16", "PASSTHROUGH")}
                | {self.names[shard]: self.formats[fmt] for menu in self.menus for fmt, shard, *_ in menu})

    def _heads(self, vision, mtp):
        require(type(vision) is bool and type(mtp) is bool, "vision and MTP must be boolean")
        refusal = self.components["mtp"]["refusal"]
        require(not mtp or not refusal, refusal or MTP_HEAD_ERROR)
        heads = [self.components[key] for key, enabled in zip(HEADS, (vision, mtp), strict=True) if enabled]
        require(all(record["shards"] for record in heads), "requested optional head is absent")
        return heads

    def select(self, budget_bytes, edition, *, vision=False, mtp=False, kv_reserve_bytes=0):
        """Minimize exact Stage 3 loss under the budget, including the selected heads."""
        edition = resolve_platform_tier(edition)
        require(type(budget_bytes) is int and type(kv_reserve_bytes) is int
                and 0 <= kv_reserve_bytes <= budget_bytes, "invalid weight budget or KV reserve")
        heads = self._heads(vision, mtp)
        extra = sum(record["resident_bytes"] for record in heads)
        cap = budget_bytes - kv_reserve_bytes
        row = bisect_right(self.resident[edition], cap - extra) - 1
        require(row >= 0, f"{edition} requires at least {self.resident[edition][0] + extra} resident bytes")
        resident, loss, indices = self.table["frontiers"][edition][row]
        packed = int.from_bytes(a2b_base64(indices, strict_mode=True), "little")
        mask = (1 << self.choice_width) - 1
        require(packed >> (self.choice_width * len(self.menus)) == 0, "unused frontier choice bits are set")
        formats, shards, wire, assigned_loss = [], [], 0, 0
        allowed = self.allowed[edition]
        for menu in self.menus:
            choice = packed & mask
            packed >>= self.choice_width
            require(choice < len(menu), "frontier references a missing format")
            fmt_index, shard, nbytes, _, ticks = menu[choice]
            fmt = self.formats[fmt_index]
            if fmt not in allowed:
                raise ValueError(f"{edition} frontier contains an excluded format")
            formats.append(fmt)
            shards.append(self.names[shard])
            wire += nbytes
            assigned_loss += ticks
        require(assigned_loss == loss, "frontier loss differs from the selected prices")
        for part in [self.components["base"], self.components["ple"], *heads]:
            shards.extend(part["shards"])
        require(not mtp or not any(name.startswith("lm-head-tessera_") for name in shards), MTP_HEAD_ERROR)
        args = (() if vision else self.text_engine_args) + (MTP_ENGINE_ARGS if mtp else ())
        return CheckpointChoice(edition, tuple(formats), tuple(sorted(shards)), resident + extra, loss,
                                wire, cap, kv_reserve_bytes, vision, mtp, args)

    def describe(self, choice, *, card_bytes=None):
        disk = sum(self.shards[name]["bytes"] for name in choice.shards)
        whole = self.table["total_unique_params"]
        resident_params = self.components["base"]["params"] + sum(
            row["params"] for row in self._heads(choice.vision, choice.mtp))
        return dict(edition=choice.edition, vision=choice.vision, mtp=choice.mtp, budget_bytes=choice.budget_bytes,
                    required_engine_args=list(choice.required_engine_args), resident_params=resident_params,
                    resident_bytes=choice.resident_bytes, kv_headroom_bytes=(card_bytes or choice.budget_bytes
                    + choice.kv_reserve_bytes)
                    - choice.resident_bytes, disk_bytes=disk, loss_ticks=choice.loss_ticks,
                    payload_bpp=8 * choice.wire_bytes / self.table["quantizable_params"],
                    whole_model_resident_bpp=8 * choice.resident_bytes / resident_params,
                    whole_model_disk_bpp=8 * disk / whole,
                    shards=list(choice.shards))

    def tier_diff(self, before, after):
        def selected(name):
            row = self.index["tiers"][self.index["flagship"] if name == "main" else name]
            return set(self.select(row["resident_bytes"], row["edition"], vision=row["vision"], mtp=row["mtp"]).shards)

        left, right = selected(before), selected(after)
        added, removed = sorted(right - left), sorted(left - right)
        return dict(added=added, removed=removed, reused=sorted(left & right),
                    byte_delta=sum(self.shards[n]["bytes"] for n in added)
                    - sum(self.shards[n]["bytes"] for n in removed))

    def materialize(self, choice, fetch, output, *, acknowledge_engine_args=False):
        """Fetch catalog files with fetch(name), then publish a complete local checkpoint."""
        from pathlib import Path
        from tempfile import TemporaryDirectory

        require(not choice.required_engine_args or acknowledge_engine_args is True,
                f"acknowledge required engine arguments: {' '.join(choice.required_engine_args)}")
        recipe = _checked_json(Path(fetch(SERVING)).read_bytes(), self.index["serving_sha256"], "serving")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
            stage = Path(tmp)
            self.write_checkpoint(choice, recipe, stage)
            for name, record in self.selected_files(choice).items():
                freeze_file(Path(fetch(name)), stage / name, record["sha256"], record["bytes"])
            require(not output.exists() and not output.is_symlink(), f"output exists at {output}")
            stage.rename(output)

    def selected_files(self, choice):
        return dict(self.table["assets"], **{name: self.shards[name] for name in choice.shards})

    def write_checkpoint(self, choice, recipe, output):
        for name, doc in self._checkpoint_documents(choice, recipe).items():
            with (output / name).open("xb") as handle:
                handle.write(codec.encoded(doc))

    def _checkpoint_documents(self, choice, recipe):
        from tessera.metadata import fp4_predicate_record, module_activation_contract, requires_input_global_scale

        from .activation_operators import checkpoint_method

        config = component_config(recipe["config"], vision=choice.vision, mtp=choice.mtp)
        modules, groups, mapping = _checkpoint_parts(recipe, choice.shards)
        if choice.mtp and (refusal := mtp_head_error(config, mapping)):
            raise ValueError(refusal)
        args = required_engine_args(config, choice.vision, choice.mtp)
        require(args == choice.required_engine_args, "checkpoint engine arguments differ")
        selected = set(choice.shards)
        for key, enabled in zip(HEADS, (choice.vision, choice.mtp), strict=True):
            names = set(self.components[key]["shards"])
            require((bool(names) and names <= selected) if enabled else names.isdisjoint(selected),
                    f"selected {key} shard roster differs")
        require(set(mapping.values()) == selected, "checkpoint shard roster differs")
        from .pact_checkpoint_files import verify_manifest_formats

        for shard in selected:
            row = recipe["shards"][shard]
            fmt = self.frame_formats.get(shard)
            require(fmt is None or fmt in self.allowed[choice.edition] or shard in self.fixed_formats,
                    f"{choice.edition} checkpoint contains an excluded format")
            verify_manifest_formats(shard, row, fmt, self.mixed_formats)
        method = checkpoint_method(module_activation_contract(g["scheme"]["family"], g["scheme"], name)
                                   for name, g in groups.items())
        config["quantization_config"] = recipe["quantization"] | dict(quant_method=method, config_groups=groups)
        checkpoint_size = sum(self.shards[name]["bytes"] for name in selected)
        payload = sum(recipe["shards"][name]["payload_bytes"] for name in selected)
        passthrough = sum(recipe["shards"][name]["passthrough_bytes"] for name in selected)
        totals = _manifest_totals(modules, passthrough, checkpoint_size)
        evidence = recipe["manifest"]
        routed = {name: row for name, row in modules.items() if row.get("structure") == "routed_moe"}
        moe = evidence["routed_moe"]
        roles = [role for row in routed.values() for role in row["roles"]]
        if evidence["per_rank"]:
            counts, _, _ = _mtp_fields(config)
            layers = counts[0][0][counts[0][1]] if counts else 0
            items = dict(
                routed_moe_resident_mode_bytes=sum(row["resident_bytes_resident_mode"] for row in routed.values()),
                dense_static_input_scale_bytes=4 * sum(
                    requires_input_global_scale(module_activation_contract(row["family"], row, name))
                    for name, row in modules.items() if name not in routed and evidence["pricing_backend"] == "cuda"),
                mtp_draft_embed_head_duplicate_bytes=recipe["mtp_duplicate_bytes"] if choice.mtp else 0)
            totals["per_rank"] = dict(tp_size=1, mtp_draft_layers=layers,
                                      ranks=[dict(rank=0, items=items, total_bytes=sum(items.values()))],
                                      note="These line items exclude other dense tensors and passthrough tensors.")
        manifest = {key: evidence[key] for key in ("git", "source", "serving_gate", "requires_lanes")}
        manifest.update(modules=modules, totals=totals, catalog_sha256=codec.sha256(self.index),
                        optional_heads=dict(vision=choice.vision, mtp=choice.mtp), required_engine_args=list(args),
                        vllm_fp4_predicate=fp4_predicate_record(method, recipe["quantization"]["format"],
                                                              evidence["fp4_attested"]),
                        routed_moe=moe | dict(
                            disposition=("mixed" if moe["modules"] else "quantized") if routed else "passed_through_bf16",
                            quantized_stacks=sorted(routed), quantized_logical_units=len(roles),
                            quantized_source_tensors=len({role.get("source_tensor", role["tensor"]) for role in roles})))
        return {CONFIG: config, WEIGHT_INDEX: dict(metadata=dict(total_size=payload), weight_map=mapping),
                MANIFEST: manifest}


def _checkpoint_parts(recipe, shards):
    modules, groups, mapping = {}, {}, {}
    for name in shards:
        row = recipe["shards"][name]
        tensors = row["tensors"]
        require(tensors and mapping.keys().isdisjoint(tensors), "selected shards have duplicate or missing tensors")
        require(modules.keys().isdisjoint(row["modules"]) and groups.keys().isdisjoint(row["groups"]),
                "selected shards have duplicate Tessera modules")
        modules.update(row["modules"])
        groups.update(row["groups"])
        mapping.update(dict.fromkeys(tensors, name))
    return modules, groups, mapping


def _verify_catalog_revisions(output, revisions):
    from .pact_checkpoint_files import validate_loader_assets, verify_catalog_shards

    root = output / "catalog"
    catalog = CheckpointCatalog((root / INDEX).read_bytes(), (root / SENSITIVITY).read_bytes())
    recipe = _checked_json((root / SERVING).read_bytes(), catalog.index["serving_sha256"], "serving")
    assets = catalog.table["assets"]
    require(revisions["catalog"] == catalog.shards | assets | {
        name: revisions["catalog"][name] for name in (INDEX, SENSITIVITY, SERVING)
    }, "catalog shard or asset roster differs from sensitivity")
    require(recipe["shards"].keys() == catalog.shards.keys(), "serving recipe shard roster differs from sensitivity")
    tiers = catalog.index["tiers"]
    published = {name: row for name, row in tiers.items() if row["native_revision"] is not None}
    flagship = catalog.index["flagship"]
    require(flagship in published and revisions.keys() == published.keys() | {"main", "catalog"}
            and all(row["native_revision"] == name for name, row in published.items()),
            "published revision roster differs from catalog")
    require(verify_catalog_shards(root, recipe["shards"], catalog.frame_formats, catalog.mixed_formats) ==
            catalog.index["priced_frames_sha256"],
            "verified frame identities differ from priced frames")
    for edition, budgets in catalog.resident.items():
        for budget in budgets:
            catalog.select(budget, edition)
    validate_loader_assets(root, assets, recipe["config"])
    loader_digests = {}
    for name, tier in (published | {"main": tiers[flagship]}).items():
        choice = catalog.select(tier["resident_bytes"], tier["edition"], vision=tier["vision"], mtp=tier["mtp"])
        require(not choice.required_engine_args, f"revision {name} requires engine arguments")
        actual = revisions[name]
        expected = catalog.selected_files(choice)
        if name == "main":
            expected.update({key: revisions["catalog"][key] for key in (INDEX, SENSITIVITY)})
            expected[REVISION_README] = actual[REVISION_README]
        require(expected == {key: value for key, value in actual.items() if key not in LOADER_FILES},
                f"shard or asset roster differs in revision {name}")
        identity = (choice.edition, choice.shards, choice.vision, choice.mtp)
        if identity not in loader_digests:
            loader_digests[identity] = {file: codec.sha256(doc)
                                        for file, doc in catalog._checkpoint_documents(choice, recipe).items()}
        for file, digest in loader_digests[identity].items():
            require(actual[file]["sha256"] == digest, f"loader document {file} differs in revision {name}")


def _manifest_totals(modules, passthrough, checkpoint_size):
    def summarize(rows):
        roles = [role for module in rows for role in module["roles"]]
        params = sum(role["rows"] * role["cols"] for role in roles)
        wire = sum(row["wire_bytes"] for row in rows)
        resident = sum(row["resident_bytes_resident_mode"] for row in rows)
        return dict(modules=len(rows), units=len(roles), quantized_params=params, wire_bytes=wire,
                    wire_bpp=8 * wire / params if params else None, resident_mode_bytes=resident,
                    resident_mode_bpp=8 * resident / params if params else None)

    rows = modules.values()
    totals = summarize(rows)
    disk = sum(row.get("checkpoint_tensor_bytes", row["container_bytes"]) for row in rows)
    params = totals["quantized_params"]
    return totals | dict(
        on_disk_bytes=disk, on_disk_bpp=8 * disk / params if params else None,
        by_family={family: summarize([row for row in rows if row["family"] == family])
                   for family in sorted({row["family"] for row in rows})},
        passthrough_bytes=passthrough, checkpoint_bytes=checkpoint_size,
        streamed_mode_note="Dense streamed storage depends on the reader. Routed WINDOW classes require resident mode.")


def _budget_label(size):
    whole, remainder = divmod(size, GB)
    return f"{whole}.{f'{remainder:09d}'.rstrip('0') or '0'}gb"


def tier_grid(catalog, edition, *, vision=False, mtp=False, epsilon=None):
    """Clip card windows and alias the retained checkpoints."""
    from dataclasses import replace
    from fractions import Fraction

    if epsilon is None:
        epsilon = Fraction(1, 2000)
    require(epsilon >= 0, "epsilon must be nonnegative")
    extra = sum(head["resident_bytes"] for head in catalog._heads(vision, mtp))
    low, high = (catalog.resident[edition][i] + extra for i in (0, -1))
    budgets, aliases = {low, high}, {}
    for card, *window in CARD_WINDOWS:
        start, stop, step = map(gb_bytes, window)
        if start > high or stop < low:
            continue
        clipped_start, clipped_stop = max(start, low), min(stop, high)
        first_step = start + (clipped_start - start + step - 1) // step * step
        budgets.update(range(first_step, clipped_stop + 1, step))
        budgets.update((clipped_start, clipped_stop))
        for mode, cap in (("kv", clipped_start), ("balanced", (clipped_start + clipped_stop) // 2),
                          ("max", clipped_stop)):
            aliases[f"{card}gb-{mode}"] = card * GB, cap
    previous = None
    kept = []
    for cap in sorted(budgets):
        choice = catalog.select(cap, edition, vision=vision, mtp=mtp)
        if previous is not None and (choice.loss_ticks == previous.loss_ticks or cap != high
                                    and previous.loss_ticks - choice.loss_ticks < epsilon * catalog.table["loss_scale"]):
            continue
        kept.append(choice)
        previous = choice
    final = replace(kept[-1], budget_bytes=high)
    sizes = [choice.resident_bytes for choice in kept]
    labels = {_budget_label(choice.budget_bytes): (choice, None) for choice in kept[1:-1]}
    labels["min"] = kept[0], None
    if high != low:
        labels["max"] = final, None
    return (labels
            | {name: (replace(kept[bisect_right(sizes, cap) - 1], budget_bytes=cap), card)
               for name, (card, cap) in aliases.items()})


def main(argv=None):
    from getopt import GetoptError, gnu_getopt
    from os.path import join
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        print("""Usage: REPOSITORY select --budget GB (--edition a16|fp8|blackwell | --platform TARGET)
       [--vision | --no-vision] [--mtp | --no-mtp] [--kv-reserve GB]
       [--output CHECKPOINT] [--acknowledge-engine-args]
       REPOSITORY diff BEFORE AFTER
       REPOSITORY verify""")
        return
    try:
        require(len(argv) >= 2, "expected REPOSITORY and select, diff, or verify")
        repository, command, *args = argv
        root = join(repository, "catalog")
        value_flags = ("budget", "vram-budget", "edition", "platform", "kv-reserve", "output")
        select_options = (*[name + "=" for name in value_flags],
                          "vision", "no-vision", "mtp", "no-mtp", "acknowledge-engine-args")
        options, operands = gnu_getopt(args, "", select_options if command == "select" else ())
        require(command in ("select", "diff", "verify") and len(operands) == (2 if command == "diff" else 0),
                "expected select, diff BEFORE AFTER, or verify")
        if command == "verify":
            from pathlib import Path

            print(f"Verified {len(verify_revision_trees(Path(repository)))} revision trees")
            return
        flags = {}
        for key, value in options:
            flag = key.removeprefix("--")
            flags[flag.removeprefix("no-").removeprefix("vram-")] = (
                value if flag in value_flags else not flag.startswith("no-"))
        if command == "select":
            require("budget" in flags, "select requires --budget")
            require(("edition" in flags) != ("platform" in flags), "select requires one of --edition and --platform")
            if "edition" in flags:
                tier = flags["edition"]
                require(tier in EDITIONS, f"invalid --edition {tier!r}")
            else:
                try:
                    tier = resolve_platform_tier(flags["platform"])
                except ValueError as exc:
                    raise ValueError(f"--platform: {exc}") from exc
        with open(join(root, INDEX), "rb") as index, open(join(root, SENSITIVITY), "rb") as sensitivity:
            catalog = CheckpointCatalog(index.read(), sensitivity.read())
        if command == "diff":
            result = catalog.tier_diff(*operands)
        else:
            choice = catalog.select(gb_bytes(flags["budget"]), tier, vision=flags.get("vision", False),
                                    mtp=flags.get("mtp", False), kv_reserve_bytes=gb_bytes(flags.get("kv-reserve", "0")))
            result = catalog.describe(choice)
            result["shards"] = {name: catalog.shards[name] for name in choice.shards}
            if "output" in flags:
                from pathlib import Path

                catalog.materialize(choice, Path(root).joinpath, Path(flags["output"]),
                                    acknowledge_engine_args=flags.get("acknowledge-engine-args", False))
        print(codec.encoded(result).decode("ascii"))
    except (GetoptError, KeyError, TypeError, ValueError, OSError) as exc:
        print(f"{sys.argv[0]}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
