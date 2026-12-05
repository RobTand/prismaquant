"""Profile pin overrides for scoped non-head units."""
from __future__ import annotations

from collections.abc import Iterable

from .output_head import is_lm_head_name as is_lm_head_name


def parse_allow_pinned(value: str | Iterable[str] | None) -> tuple[str, ...]:
    """Normalize the comma-separated profile pin lift syntax."""
    if value is None:
        return ()
    raw = value.split(",") if isinstance(value, str) else value
    return tuple(str(item).strip() for item in raw if str(item).strip())


def remaining_profile_pins(profile, *, allow_pinned=None) -> tuple[str, ...]:
    tokens = parse_allow_pinned(allow_pinned)
    return tuple(dict.fromkeys(
        pin for pin in (name.removesuffix(".weight") for name in profile.pinned_names())
        if not any(token in pin for token in tokens)
    ))
