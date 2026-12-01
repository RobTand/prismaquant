"""The roster's layer reading, with its exact-string policy.

:mod:`prismaquant.qnames` owns the shared grammar only; this is the one
consumer policy the joint quanta, catalog extension and Stage B resource
planner share.
"""
from .qnames import LAYER_QNAME


def qname_layer(qname: object) -> int | None:
    """The layer a roster qname names, or None (§3.1's layer grammar).

    The shared qnames grammar, also used by the COST read-schedule binder:
    a roster qname embeds its layer as ``…layers.N…``, which is how a gap
    names its quantum's units and how the producer partitions the roster
    per layer.
    """
    if type(qname) is not str:
        return None
    match = LAYER_QNAME.match(qname)
    return None if match is None else int(match.group(1))
