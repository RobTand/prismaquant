"""Native panel kinds and their receipt readers."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable

from .native_panel_binding import PANEL_CONTRACTS, PanelContract, panel_contract


def _consume_dense(*args, **kwargs):
    from .native_operator_panel import consume_native_receipt
    return consume_native_receipt(*args, **kwargs)


def _consume_moe(*args, **kwargs):
    from .native_moe_panel import consume_moe_receipt
    return consume_moe_receipt(*args, **kwargs)


@dataclass(frozen=True)
class NativePanelKind(PanelContract):
    consume: Callable
    routed: bool = False


PANEL_KINDS = MappingProxyType({
    schema: NativePanelKind(**vars(kind), routed=kind.routed, consume=_consume_moe if kind.routed else _consume_dense)
    for schema, kind in PANEL_CONTRACTS.items()
})


def panel_kind(panel) -> NativePanelKind:
    return PANEL_KINDS[panel_contract(panel).schema]
