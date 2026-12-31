"""Pin measured host roles and check them against the built-in fleet."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prismaquant.artifact_store import publish_atomic
from prismaquant.contract_checks import strict_json_loads
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.fleet_defaults import BUILTIN_FLEET, HOST_ELIGIBILITY_SCHEMA, HOST_EVIDENCE_SCHEMA, HostCapability
from prismaquant.wire_producer_contract import measured_host_evidence


def qualify_host(record, output, generation):
    proofs, roles = {}, {}
    for role, claim in record["qualifications"].items():
        evidence = measured_host_evidence(record, role, schema=HOST_EVIDENCE_SCHEMA)
        proofs[role] = evidence
        pin = dict(path=f"{role}.host_evidence.v1.json", sha256=codec.sha256(evidence))
        roles[role] = {k: v for k, v in claim.items() if k != "parity"} | dict(evidence=pin)
    measured = record | dict(qualifications=roles)
    host = HostCapability.measured(measured)
    for role, evidence in proofs.items():
        host.attest(role, evidence)
    document = dict(schema=HOST_ELIGIBILITY_SCHEMA, generation=generation, hosts=[measured])
    BUILTIN_FLEET.extended(document)
    for role, evidence in proofs.items():
        pin = roles[role]["evidence"]
        publish_atomic(output, codec.encoded(evidence), name=pin["path"], sha256=pin["sha256"])
    name = "host_eligibility.v1.json"
    pin = publish_atomic(output, codec.encoded(document), name=name)
    return dict(path=str((output / name).absolute()), sha256=pin["sha256"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generation", type=int, default=BUILTIN_FLEET.generation + 1)
    args = parser.parse_args(argv)
    record = strict_json_loads(args.measurements.read_bytes(), duplicate=ValueError, constant=ValueError)
    print(codec.encoded(qualify_host(record, args.output, args.generation)).decode())


if __name__ == "__main__":
    main()
