"""Select and materialize checkpoints from a PACT Hugging Face catalog."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex

GB = 10**9
INDEX = "manifests/index.json"
SENSITIVITY = "sensitivity.json"
SERVING = "manifests/serving.json"
CONFIG = "config.json"
WEIGHT_INDEX = "model.safetensors.index.json"
MANIFEST = "tessera_serving_manifest.json"
EDITIONS = ("blackwell", "universal")
HEADS = ("vision", "mtp")
MTP_COUNTS = ("mtp_num_hidden_layers", "num_mtp_layers", "num_nextn_predict_layers")
CHECK = Contract()
require = CHECK.require
FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@+-]*")
SCHEMA = "prismaquant.pact_checkpoint_catalog"
CARD_WINDOWS = (
    (10, "7", "9", ".5"), (12, "8.5", "11", ".5"), (16, "11", "14.5", ".5"),
    (20, "14", "18", ".5"), (24, "17", "21.5", ".5"), (32, "22.5", "29", ".5"),
    (40, "28", "36", "1"), (48, "33.5", "43", "1"), (64, "45", "57.5", "1"),
    (72, "50.5", "65", "2"), (80, "56", "72", "2"), (96, "67", "86.5", "2"),
    (128, "90", "115", "4"), (141, "99", "127", "4"), (192, "134", "173", "4"),
)


def gb_bytes(value):
    try:
        size = Fraction(Decimal(value)) * GB
    except (InvalidOperation, OverflowError, TypeError, ValueError) as exc:
        raise ValueError("GB must be a finite decimal") from exc
    require(size >= 0 and size.denominator == 1, "GB must represent a nonnegative whole byte count")
    return int(size)


def _checked_json(raw, digest, schema):
    if digest is not None:
        require(bytes_sha256hex(raw) == CHECK.sha256(digest, where=schema), f"{schema}: SHA-256 differs")
    doc = strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate field {key}"),
                            constant=lambda value: ValueError(f"invalid number {value}"))
    require(isinstance(doc, dict) and doc.get("schema") == f"{SCHEMA}.{schema}.v1", f"invalid {schema} schema")
    return doc


def _verify_file(path, record):
    require(path.is_file() and path.stat().st_size == record["bytes"]
            and file_sha256hex(path) == record["sha256"], f"file identity differs for {path.name}")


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
    language_only = config.get("language_model_only", False)
    require(type(language_only) is bool, "language_model_only must be a boolean")
    return bool(config.get("vision_config")) and not language_only, _mtp_fields(config)[2]


def component_config(config, *, vision, mtp):
    """Apply the Qwen vision and MTP switches to a copy of the source config."""
    from copy import deepcopy

    has_vision, has_mtp = available_heads(config)
    require(not vision or has_vision, "vision shards and language_model_only disagree")
    require(not mtp or has_mtp, "MTP shards and config layer counts disagree")
    result = deepcopy(config)
    result["language_model_only"] = not vision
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


class CheckpointCatalog:
    """Check a pinned catalog and find an exact budget optimum."""

    def __init__(self, index_raw, sensitivity_raw, *, index_sha256=None):
        self.index = _checked_json(index_raw, index_sha256, "index")
        self.table = _checked_json(sensitivity_raw, self.index["sensitivity_sha256"], "sensitivity")
        self.shards = self.table["shards"]
        blocks = self.table["blocks"]
        self.menus = tuple(tuple(sorted(menu.items())) for _, menu in sorted(blocks.items()))
        self.components = self.table["components"]
        require(self.components.keys() == {"base", "ple", *HEADS}, "invalid component roster")
        require(blocks and self.table["frontiers"].keys() == set(EDITIONS), "invalid edition or block roster")
        require(type(self.table["loss_scale"]) is int and self.table["loss_scale"] > 0, "invalid loss scale")
        require(0 < self.table["quantizable_params"] <= self.table["total_unique_params"], "invalid model counts")
        refs = []
        for record in self.components.values():
            refs.extend(record["shards"])
            CHECK.integer(record["resident_bytes"], where="component resident bytes", minimum=0)
        require(self.components["ple"]["resident_bytes"] == 0, "host PLE has GPU resident bytes")
        for menu in self.menus:
            require(0 < len(menu) <= 256 and all(len(option) == 4 for _, option in menu), "invalid block menu")
            for _, (shard, wire, resident, loss) in menu:
                refs.append(shard)
                for value in (wire, resident, loss):
                    require(type(value) is int and value >= 0, "invalid block price")
        require(len(refs) == len(self.shards) and set(refs) == self.shards.keys(), "invalid shard ownership")
        for name, record in (self.shards | self.table["assets"]).items():
            CHECK.string(name, where="file name", pattern=FILE)
            CHECK.sha256(record["sha256"], where=name)
            CHECK.integer(record["bytes"], where=name, minimum=1)
        require(not (self.shards.keys() & self.table["assets"].keys()), "loader asset collides with a shard")
        self.resident = {}
        for edition, rows in self.table["frontiers"].items():
            previous_resident, previous_loss = -1, None
            for resident, loss, indices in rows:
                require(type(resident) is int and resident > previous_resident and type(loss) is int and loss >= 0
                        and (previous_loss is None or loss < previous_loss) and len(indices) == len(blocks) * 2,
                        f"invalid {edition} frontier")
                previous_resident, previous_loss = resident, loss
            require(rows, f"empty {edition} frontier")
            self.resident[edition] = tuple(row[0] for row in rows)

    def _heads(self, vision, mtp):
        require(type(vision) is bool and type(mtp) is bool, "vision and MTP must be boolean")
        heads = [self.components[key] for key, enabled in zip(HEADS, (vision, mtp), strict=True) if enabled]
        require(all(record["shards"] for record in heads), "requested optional head is absent")
        return heads

    def select(self, budget_bytes, edition, *, vision=False, mtp=False, kv_reserve_bytes=0):
        """Minimize exact Stage 3 loss under the budget, including the selected heads."""
        require(edition in EDITIONS, "unknown edition")
        require(type(budget_bytes) is int and type(kv_reserve_bytes) is int
                and 0 <= kv_reserve_bytes <= budget_bytes, "invalid weight budget or KV reserve")
        heads = self._heads(vision, mtp)
        extra = sum(record["resident_bytes"] for record in heads)
        cap = budget_bytes - kv_reserve_bytes
        row = bisect_right(self.resident[edition], cap - extra) - 1
        require(row >= 0, f"{edition} requires at least {self.resident[edition][0] + extra} resident bytes")
        resident, loss, indices = self.table["frontiers"][edition][row]
        formats, shards, wire, assigned_loss = [], [], 0, 0
        for menu, choice in zip(self.menus, bytes.fromhex(indices), strict=True):
            require(choice < len(menu), "frontier references a missing format")
            fmt, (shard, nbytes, _, ticks) = menu[choice]
            require(edition != "universal" or not fmt.startswith("TESSERA_E2M1_"), "Universal frontier contains Tessera-4")
            formats.append(fmt)
            shards.append(shard)
            wire += nbytes
            assigned_loss += ticks
        require(assigned_loss == loss, "frontier loss differs from the selected prices")
        for part in [self.components["base"], self.components["ple"], *heads]:
            shards.extend(part["shards"])
        return CheckpointChoice(edition, tuple(formats), tuple(sorted(shards)), resident + extra, loss,
                                wire, cap, kv_reserve_bytes, vision, mtp)

    def describe(self, choice, *, card_bytes=None):
        disk = sum(self.shards[name]["bytes"] for name in choice.shards)
        whole = self.table["total_unique_params"]
        return dict(edition=choice.edition, vision=choice.vision, mtp=choice.mtp, budget_bytes=choice.budget_bytes,
                    resident_bytes=choice.resident_bytes, kv_headroom_bytes=(card_bytes or choice.budget_bytes
                    + choice.kv_reserve_bytes)
                    - choice.resident_bytes, disk_bytes=disk, loss_ticks=choice.loss_ticks,
                    payload_bpp=8 * choice.wire_bytes / self.table["quantizable_params"],
                    whole_model_resident_bpp=8 * choice.resident_bytes / whole, whole_model_disk_bpp=8 * disk / whole,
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

    def materialize(self, choice, fetch, output):
        """Fetch catalog files with fetch(name), then publish a complete local checkpoint."""
        recipe = _checked_json(Path(fetch(SERVING)).read_bytes(), self.index["serving_sha256"], "serving")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
            stage = Path(tmp)
            self.write_checkpoint(choice, recipe, stage)
            for name, record in self.selected_files(choice).items():
                path = Path(fetch(name)).resolve(strict=True)
                _verify_file(path, record)
                (stage / name).symlink_to(path)
            require(not output.exists() and not output.is_symlink(), f"output exists at {output}")
            stage.rename(output)

    def selected_files(self, choice):
        return dict(self.table["assets"], **{name: self.shards[name] for name in choice.shards})

    def write_checkpoint(self, choice, recipe, output):
        from tessera.serving_parts import checkpoint_quant_method, summarize_modules

        config = component_config(recipe["config"], vision=choice.vision, mtp=choice.mtp)
        modules, groups, mapping = {}, {}, {}
        payload = passthrough = 0
        for name in choice.shards:
            row = recipe["shards"][name]
            tensors = row["tensors"]
            require(tensors and mapping.keys().isdisjoint(tensors), "selected shards have duplicate or missing tensors")
            require(modules.keys().isdisjoint(row["modules"]) and groups.keys().isdisjoint(row["groups"]),
                    "selected shards have duplicate Tessera modules")
            modules.update(row["modules"])
            groups.update(row["groups"])
            mapping.update(dict.fromkeys(tensors, name))
            payload += row["payload_bytes"]
            passthrough += row["passthrough_bytes"]
        if groups:
            config["quantization_config"] = recipe["quantization"] | dict(
                quant_method=checkpoint_quant_method(groups), config_groups=groups)
        checkpoint_size = sum(self.shards[name]["bytes"] for name in choice.shards)
        manifest = recipe["manifest"] | dict(modules=modules,
                                             totals=summarize_modules(modules, passthrough, checkpoint_size),
                                             catalog_sha256=codec.sha256(self.index),
                                             optional_heads=dict(vision=choice.vision, mtp=choice.mtp))
        for name, doc in ((CONFIG, config), (WEIGHT_INDEX, dict(metadata=dict(total_size=payload), weight_map=mapping)),
                          (MANIFEST, manifest)):
            with (output / name).open("xb") as handle:
                handle.write(codec.encoded(doc))


def _budget_label(size):
    whole, remainder = divmod(size, GB)
    return f"{whole}.{f'{remainder:09d}'.rstrip('0') or '0'}gb"


def tier_grid(catalog, edition, *, vision=False, mtp=False, epsilon=Fraction("0.0005")):
    """Clip card windows and alias the retained checkpoints."""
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
    sizes = [choice.resident_bytes for choice in kept]
    return ({_budget_label(choice.budget_bytes): (choice, None) for choice in kept}
            | {name: (replace(kept[bisect_right(sizes, cap) - 1], budget_bytes=cap), card)
               for name, (card, cap) in aliases.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="local staged repository")
    command = parser.add_subparsers(dest="command", required=True)
    select = command.add_parser("select")
    select.add_argument("--budget", required=True)
    select.add_argument("--edition", choices=EDITIONS, required=True)
    select.add_argument("--vision", action=argparse.BooleanOptionalAction, default=False)
    select.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=False)
    select.add_argument("--kv-reserve", default="0")
    select.add_argument("--output", type=Path)
    diff = command.add_parser("diff")
    diff.add_argument("before")
    diff.add_argument("after")
    args = parser.parse_args(argv)
    root = args.repository / "catalog"
    try:
        catalog = CheckpointCatalog((root / INDEX).read_bytes(), (root / SENSITIVITY).read_bytes())
        if args.command == "diff":
            result = catalog.tier_diff(args.before, args.after)
        else:
            choice = catalog.select(gb_bytes(args.budget), args.edition, vision=args.vision, mtp=args.mtp,
                                    kv_reserve_bytes=gb_bytes(args.kv_reserve))
            result = catalog.describe(choice)
            result["shards"] = {name: catalog.shards[name] for name in choice.shards}
            if args.output is not None:
                catalog.materialize(choice, root.joinpath, args.output)
        print(codec.encoded(result).decode("ascii"))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
