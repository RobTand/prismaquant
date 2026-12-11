"""Measure physical wire and safetensors reuse in the materialized revisions."""
from collections import Counter


def revision_reuse(revisions, recipe, ladders):
    sizes = {}
    by_revision = {}
    for name, files in revisions.items():
        digests = set()
        for filename, record in files.items():
            if filename.endswith(".safetensors"):
                digest = record["sha256"]
                if sizes.setdefault(digest, record["bytes"]) != record["bytes"]:
                    raise ValueError("one packaged file digest has different lengths")
                digests.add(digest)
        by_revision[name] = digests

    roles = {shard: {role["cached_blob_sha256"] for mod in row["modules"].values() for role in mod["roles"]
                     if "cached_blob_sha256" in role} for shard, row in recipe.items()}

    def summarize(names):
        files = Counter(digest for name in names for digest in by_revision[name])
        wires = Counter(digest for name in names for digest in
                        {k for shard in revisions[name] for k in roles.get(shard, ())})
        incidences = wires.total()
        return dict(revisions=names, release_role_incidences=incidences, distinct_wire_digests=len(wires),
                    raw_digest_reuse_percent=100 * (incidences - len(wires)) / incidences if incidences else 0.,
                    unique_packaged_files=len(files), unique_packaged_bytes=sum(sizes[k] for k in files),
                    shared_file_percent=100 * sum(n >= 2 for n in files.values()) / len(files) if files else 0.,
                    adjacent_new_file_bytes=[sum(sizes[k] for k in by_revision[b] - by_revision[a])
                                             for a, b in zip(names, names[1:])])

    return dict(catalog_unique_packaged_bytes=sum(sizes.values()),
                native=summarize(sorted(revisions.keys() - {"catalog", "main"})),
                release_ladders={name: summarize(rows) for name, rows in sorted(ladders.items())})
