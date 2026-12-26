"""Whole-layer export work under the producer's existing ownership rule."""
from __future__ import annotations


def whole_layer_partitions(tensors, producer) -> list[dict]:
    """Use the largest modulo domain with no empty owner.

    The producer owns names and ownership. Physical source shards do not
    define independent work: fused members and routed stacks stay together.
    """
    layers = {int(match.group(1)) for name in tensors
              if (match := producer.BODY_LAYER.match(name))}
    if not layers:
        raise ValueError("source has no whole-layer export work")
    for count in range(len(layers), 0, -1):
        owned = [[] for _ in range(count)]
        for name in sorted(tensors):
            owner = producer.partition_owner(name, count)
            if type(owner) is not int or not 0 <= owner < count:
                raise ValueError(f"producer returned an invalid partition owner for {name}")
            owned[owner].append(name)
        if all(owned):
            return [{"index": index, "source_tensors": names,
                     "source_shards": sorted({tensors[name] for name in names})}
                    for index, names in enumerate(owned)]
    raise ValueError("producer cannot partition this source")


def dispatch_partitions(tensors, producer, run, *, map_fn=map) -> list:
    """Take one tensor census, then call ``run(partition, count)`` for each whole-layer partition.

    ``map_fn(function, partitions)`` selects the executor. It must give the results in partition order, as ``map``,
    ``Executor.map`` and ``pact_campaign_offload.each_on_io_pool`` do. With ``each_on_io_pool``, ``run`` must not
    wait for the IO pool. Each result carries the index of its partition. A lost, repeated or misplaced result
    raises, and so does a failed partition: there is no partial result.
    """
    partitions = whole_layer_partitions(dict(tensors), producer)
    results = list(map_fn(lambda partition: (partition["index"], run(partition, len(partitions))), partitions))
    if (indices := [index for index, _ in results]) != list(range(len(partitions))):
        raise ValueError(f"partition dispatch lost a result or its order: {len(partitions)} partitions gave {indices}")
    return [result for _, result in results]
