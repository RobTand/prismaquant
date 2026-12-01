"""Lightweight owners for explicitly shared qname grammars.

LAYER_QNAME is the legacy roster grammar, not a general model-name parser.
It is greedy, permits Unicode decimal digits and requires a dot before layers.
DOTTED_LAYER_QNAME searches the first complete dotted layer component.
Caller-specific exact-string checks and refusals stay with each consumer.
"""
import re


LAYER_QNAME: re.Pattern[str] = re.compile(r"^.*\.layers\.(\d+)(?:\.|$)")

# Distinct from the greedy roster grammar above: both dots are required,
# and search() returns the first component even in a repeated layer path.
DOTTED_LAYER_QNAME: re.Pattern[str] = re.compile(r"\.layers\.(\d+)\.")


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
