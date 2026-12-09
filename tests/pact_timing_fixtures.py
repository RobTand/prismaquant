"""Measured single-role controls for dense Stage 2 timing fixtures."""
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex


def dense_control_capture(operator, phase, lane, roles, observations):
    return dict(dense_controls=[dict(operator=operator, phase=phase, lane=lane, role_order=roles,
                observations=[dict(rungs=qs, ticks=ticks) for qs, ticks in observations])])


def pin_dense_controls(root, receipt, model, observations):
    operator = model["operator"]
    capture = dense_control_capture(operator, model["phase"], model["lane"],
                                   receipt["scope"]["operators"][operator]["role_order"], observations)
    model["evidence"] = "controls"
    pin_timing_capture(root, receipt, "controls", capture)
    pin_timing_capture(root, receipt, "trials", {"held_out":[held_out_capture(model)]})


def held_out_capture(model):
    return {k:model[k] for k in ("kind","operator","phase","lane")} | {"trials":model["held_out"]}


def routed_control_capture(operator, phase, lane, ref, ticks, observations):
    return dict(operator=operator, phase=phase, lane=lane, reference_q256=ref, reference_ticks=ticks,
                observations=[dict(group=g, coordinate=q, ticks=n, **(extra[0] if extra else {})) for g,q,n,*extra in observations])


def pin_timing_capture(root, receipt, label, capture):
    data = DIRECT_ASCII_STRICT.encoded(capture) + b"\n"
    digest = bytes_sha256hex(data)
    path = root / f"{label}-{digest}.json"
    path.write_bytes(data)
    receipt["evidence"][label] = dict(path=path.name, byte_count=len(data), sha256=digest)


def pin_measured_tuples(root, receipt, observations):
    rows = []
    for phase, keys, ticks in observations:
        readers = []
        for key in keys:
            op = receipt["scope"]["operators"][key]
            module, = op["modules"]
            readers.append(dict(operator=key, module=module, lane=op["launches"][phase], reference_rungs=op["reference_rungs"]))
        rows.append(dict(phase=phase, readers=readers, ticks=ticks))
    pin_timing_capture(root, receipt, "measured_whole_tuple", rows)
