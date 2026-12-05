"""Resolve names at the recipe, probe, and cache boundaries."""


def strip_weight_leaf(tensor_name: str) -> str:
    """Drop a trailing ``.weight``; leave any other name unchanged.

    The recipe namespace spells units WITHOUT the parameter leaf (stats
    rows, assignment dicts, hook targets), while live/checkpoint/export
    spellings carry it. This module owns that conversion so consumers
    stop re-deriving it with private ``_recipe_name`` helpers.
    """
    name = str(tensor_name)
    return name[: -len(".weight")] if name.endswith(".weight") else name


def recipe_owner_name(name: str, profile=None) -> str:
    owner = strip_weight_leaf(name)
    if owner in getattr(profile, "output_head_names", lambda: ())():
        return profile.lm_head_name()
    owner = getattr(profile, "live_to_recipe_name", str)(owner)
    for root in getattr(profile, "visual_root_prefixes", lambda: ())():
        if root.startswith("model.") and owner.startswith(root[6:] + "."):
            return "model." + owner
    return owner


def recipe_owner_entries(entries, profile=None, *, where: str) -> dict:
    """Index entries by recipe owner. Refuse a second entry for an owner."""
    owners = {}
    spellings = {}
    for name, value in entries.items():
        owner = recipe_owner_name(name, profile)
        if owner in owners:
            raise ValueError(f"{where}: ambiguous aliases for {owner}: {spellings[owner]!r} and {name!r} (duplicate canonical owner)")
        owners[owner] = value
        spellings[owner] = name
    return owners
