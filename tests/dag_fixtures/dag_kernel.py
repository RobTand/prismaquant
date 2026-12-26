"""Extracted fixtures from tests/test_parallel_08.py (auto-split to avoid test-to-test imports)."""

from pathlib import Path
from prismaquant import pact_campaign_io as pio
from prismaquant.digests import DIRECT_ASCII_STRICT as codec


IMAGE = "registry/producer@sha256:" + "a" * 64


def pinned(root, name, doc):
    ref = pio.write(root, name, codec.encoded(doc))
    return dict(path=str(root / name), sha256=ref["sha256"])


def kernel():
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    return load_tessera_serving_runtime_pin().contract_sha256


def held(root, *, numeric_class="sm_86", rate=1.05, image=IMAGE, kernel_sha=None):
    """One role claim. ``eligibility`` writes the evidence file that attests it."""
    return dict(numeric_class=numeric_class, rate=rate, image=image, kernel=kernel_sha or kernel(), evidence=None)


def evidence(host, role, **changes):
    claim = host["qualifications"][role]
    doc = dict(schema="prismaquant.host_evidence.v1", role=role, **{k: host.get(k) for k in (
        "host", "platform", "device", "gpus", "shares_per_gpu", "uma", "device_bytes", "host_bytes")},
        **{k: claim[k] for k in ("numeric_class", "rate", "image", "kernel")})
    if claim["numeric_class"] != host["device"]:
        doc["parity"] = dict(device=claim["numeric_class"], compared=4096, different=0)
    return doc | changes


def trixie(root, **changes):
    """The shape of an encode-only sm_86 card. The numbers are a fixture, not an admission."""
    return dict(host="trixie", platform="x86_64-cuda", device="sm_86", gpus=1, shares_per_gpu=1, cores=4, memory_gib=10,
                device_bytes=9 << 30, host_bytes=9 << 30, uma=False, scratch=["/var/tmp", "ext4"],
                qualifications=dict(encode=held(root))) | changes


def eligibility(root, *hosts, name="eligibility.json", **changes):
    hosts = [host | dict(qualifications={role: claim | dict(evidence=claim["evidence"] or {
        k: v if k == "sha256" else Path(v).name for k, v in pinned(
            root, f"{name}-{host['host']}-{role}-evidence.json", evidence(host, role)).items()})
        if claim.keys() == {"numeric_class", "rate", "image", "kernel", "evidence"} else claim
        for role, claim in host["qualifications"].items()}) for host in hosts]
    return pinned(root, name, dict(schema="prismaquant.host_eligibility.v1", generation=2, hosts=list(hosts)) | changes)
