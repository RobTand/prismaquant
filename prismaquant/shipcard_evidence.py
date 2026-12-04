"""Names and replay metadata for shipcard evidence."""
import re


CHECKPOINT_SNAPSHOT_ATTR = "accepts_snapshot"
ROUTE_CENSUS_EVIDENCE_PREFIX = "shipcard.route-census-"
_ROUTE_CENSUS_FILE = re.compile(r"shipcard\.route-census-[0-9a-f]{64}\.json(?:\.tmp[^/]*)?")


def route_census_evidence_name(digest: str) -> str:
    return f"{ROUTE_CENSUS_EVIDENCE_PREFIX}{digest}.json"


def is_route_census_evidence_file(relative: str) -> bool:
    return _ROUTE_CENSUS_FILE.fullmatch(relative) is not None


def replay_with_checkpoint_snapshot(policy):
    """Opt a lane replay in to the open checkpoint snapshot."""
    setattr(policy, CHECKPOINT_SNAPSHOT_ATTR, True)
    return policy
