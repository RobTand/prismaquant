"""A model profile's contract for reading checkpoint layers outside the decoder."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch.nn as nn


@dataclass(frozen=True)
class SourceScope:
    """Checkpoint layers outside the decoder body that selected snapshots read.

    A profile declares one by name (:meth:`ModelProfile.source_scope`). The
    streamed source context builds ``build_skeleton``'s meta model in place of
    the body skeleton and maps checkpoint keys through ``live_name``, so the
    one loader (weight map, packer, authentication, layer cache and prefetch
    pool) reads these layers: selected snapshots read them, and preparation
    installs them (PQ #1338). A scope has no body forward and no
    initialization audit.

    * ``layers``: the checkpoint layer indices the scope covers.
    * ``num_layers``: the index bound the loader checks layers against.
    * ``layers_prefix``: the live-name prefix before the layer index.
    * ``load_contract_schema``: the census load contract a capture over this
      scope carries.
    * ``live_name``: checkpoint key to live name, or None to drop the key.
    * ``build_skeleton``: ``attn_implementation`` to the meta model.
    """

    name: str
    layers: tuple[int, ...]
    num_layers: int
    layers_prefix: str
    load_contract_schema: str
    live_name: Callable[[str], str | None]
    build_skeleton: Callable[[str | None], nn.Module]
