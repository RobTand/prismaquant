"""Validate and publish the pinned input metadata without loading the encoder."""
from pathlib import Path

from .dag_federated_protocol import EXPERT_ROLE_ORDER, ComputeInputManifestV2, GramPacking, InputRole, check, codec, loads
from .digests import bytes_sha256hex
from .staged_manifest import read_document

WEIGHT_ROLES = tuple(InputRole(f"WEIGHT_{role.upper()}") for role in EXPERT_ROLE_ORDER)


def packed_gram_bytes(dim: int) -> int:
    check.integer(dim, where="Gram dimension", minimum=1)
    return dim * (dim + 1) // 2 * 4


def _pinned_metadata(pin, digest):
    raw = read_document(pin["path"], 1 << 20)[0]
    check.require(pin["sha256"] == digest == bytes_sha256hex(raw), "wrong public metadata pin")
    return raw


def prepared_inputs(manifest, pins, maximum):
    """Check all sizes before the controller admits a cell or writes any object."""
    raw = _pinned_metadata(pins["input_manifest"], manifest.input_manifest_sha256)
    inputs = ComputeInputManifestV2.parse(loads(raw))
    inputs.require_for(manifest)
    rates = manifest.expected_rate_bytes_map
    check.require(max(rates.values()) <= maximum, "candidate exceeds staging ceiling")
    sidecars = {}
    for entry in inputs.entries:
        if entry.role in WEIGHT_ROLES:
            check.require(entry.byte_size == 2 * manifest.k * manifest.n, "wrong BF16 weight size")
            continue
        width = manifest.n if entry.role in (InputRole.GRAM_H2, InputRole.PRIOR_H2) else manifest.k
        check.require(entry.gram_packing == GramPacking.FP32_UPPER_TRI_PACKED and entry.byte_start == 0
                      and entry.byte_size == packed_gram_bytes(width), "expected packed Gram")
        check.require(entry.byte_size <= maximum, "Gram exceeds staging ceiling")
        token = codec.sha256([manifest.sha256, entry.role])
        sidecars[entry.role] = "/".join(("sidecar", manifest.binding.campaign_id, manifest.cell_id, token, next(iter(rates))))
    return inputs, sidecars


def public_metadata(manifest, pins, maximum):
    inputs, keys = prepared_inputs(manifest, pins, maximum)
    contract = _pinned_metadata(pins["numeric_contract"], manifest.computation.numeric_contract_sha256)
    check.require(codec.encoded(check.mapping(loads(contract), where="contract")) == contract,
                  "noncanonical numeric contract")
    return inputs, keys, contract


def sidecars_for_offer(keys, generation):
    """Keep the DAG pins stable. Each signed reoffer starts a new staging generation."""
    if generation == 1:
        return keys
    result = {}
    for role, key in keys.items():
        prefix, token, label = key.rsplit("/", 2)
        result[role] = "/".join((prefix, codec.sha256([token, generation]), label))
    return result


def stage_sidecars(store, mint, inputs, keys, pins, expires):
    """A prep job can pin each role or publish a RollingGramWindow tree."""
    directory = Path(pins["input_manifest"]["path"]).parent
    for entry in inputs.entries:
        if entry.role not in keys:
            continue
        if entry.role in pins:
            check.require(pins[entry.role]["sha256"] == entry.sha256, "wrong sidecar pin")
            path = pins[entry.role]["path"]
        else:
            check.absolute_posix_path("/" + entry.source_uri_or_relpath, where="sidecar")
            path = (directory.parent if directory.name == "manifests" else directory) / entry.source_uri_or_relpath
        key = keys[entry.role]
        kind, campaign, cell, token, label = key.split("/")
        capability = mint.mint(kind=kind, campaign_id=campaign, cell_id=cell, upload_token_id=token,
                               rate_label=label, expected_byte_size=entry.byte_size, expires_utc_s=expires)
        body = read_document(path, entry.byte_size)[0]
        check.require(len(body) == entry.byte_size and bytes_sha256hex(body) == entry.sha256, "wrong sidecar bytes")
        receipt = store.put(capability, body, content_length=entry.byte_size, wire_sha256=entry.sha256)
        del body
        check.require(receipt["object_key"] == key and receipt["wire_sha256"] == entry.sha256
                      and receipt["byte_size"] == entry.byte_size, "wrong sidecar receipt")
