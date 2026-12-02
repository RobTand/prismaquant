"""Compose the transient charge boundary for one device."""


def device_placement_bytes(resident_bytes, peak_scratch_bytes, activation_bytes, *,
                           fixed_device_bytes=0, non_step_transient_peak_bytes=None,
                           charge_activation=True):
    """Compose a one-device step charge with its separately measured off-step peak."""
    step = (resident_bytes + peak_scratch_bytes
            + (activation_bytes if charge_activation else 0) + fixed_device_bytes)
    return step if non_step_transient_peak_bytes is None else max(step, non_step_transient_peak_bytes)
