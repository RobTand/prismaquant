"""Measured single-role controls for dense Stage 2 timing fixtures."""
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex


def dense_control_capture(operator, phase, lane, roles, observations):
    return dict(dense_controls=[dict(operator=operator, phase=phase, lane=lane, role_order=roles,
                observations=[dict(rungs=qs, ticks=ticks) for qs, ticks in observations])])


def pin_dense_controls(root, receipt, model, observations):
    operator = model["operator"]
    capture = dense_control_capture(operator, model["phase"], model["lane"],
                                   receipt["scope"]["operators"][operator]["role_order"], observations)
    data = DIRECT_ASCII_STRICT.encoded(capture) + b"\n"
    digest = bytes_sha256hex(data)
    path = root / f"controls-{digest}.json"
    path.write_bytes(data)
    model["evidence"] = "controls"
    receipt["evidence"]["controls"] = dict(path=path.name, byte_count=len(data), sha256=digest)
