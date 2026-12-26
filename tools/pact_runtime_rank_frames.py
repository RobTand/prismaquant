"""Report the activation K contract and embedding partitions."""
import sys

from prismaquant.digests import bytes_sha256hex
from prismaquant.pact_campaign_io import require, serve_runtime_request
from prismaquant.pact_campaign_plan import measure_activation_k


def _embedding_rank_frames(degree, role, blob, parent):
    """Each rank reads the whole embedding frame and gathers the rows of its vocabulary partition."""
    from prismaquant.pact_embedding import embedding_partition
    digest, member_digest = bytes_sha256hex(parent), bytes_sha256hex(blob)
    for rank in range(degree):
        _, start, stop = embedding_partition(role["rows"], degree, rank)
        yield dict(bytes=len(parent), sha256=digest, parent_sha256=digest,
                   roles=[[role["role"], stop - start, member_digest]])


if __name__ == "__main__":
    require(sys.argv[1:] == ["activation-k"], "unknown rank-frame command")
    serve_runtime_request(lambda r: measure_activation_k(r["operators"]))
