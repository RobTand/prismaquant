"""Replicated calibration worker helpers: device validation, ordered windows, and stop propagation."""
from __future__ import annotations


def replica_devices(devices):
    """Replicas give the serial bits only on one numerical device class. One device keeps its name.

    Call it on the caller's thread: a bare ``cuda`` is the current device of that thread."""
    import torch

    if len(devices) == 1:
        return devices
    devices = [torch.device("cuda", torch.cuda.current_device() if d.index is None else d.index) if d.type == "cuda"
               else torch.device(d.type) for d in map(torch.device, devices)]
    names = {torch.cuda.get_device_name(d) if d.type == "cuda" else d.type for d in devices}
    if len(names) != 1 or names != {"cpu"} and len(set(devices)) != len(devices):
        raise ValueError(f"replicas need distinct devices of one class: {devices}")
    return devices


def check_replicas(models, devices):
    """Every public replica entry: each replica owns its model, on its own device of one class."""
    if not models or len({id(model) for model in models}) != len(models):
        raise ValueError("each calibration replica needs its own model")
    return replica_devices(devices)


def scratch_shares(declared, count):
    """Divide each scratch directory by its replicas. A directory without a limit shares the bytes it can hold now."""
    from shutil import disk_usage

    if count == 1:
        return declared
    shares = []
    for d in declared:
        usage = disk_usage(d["path"]) if "max_bytes" not in d else None
        share = d["max_bytes"] // count if usage is None else max(1, (usage.free - usage.total // 10) // count)
        if share <= 0:
            raise ValueError(f"scratch tier {d['path']} holds {d['max_bytes']} bytes: less than one for each of {count} replicas")
        shares.append(d | {"max_bytes": share})
    return shares


class ReplicaStopped(RuntimeError):
    """A replica ended early because another one failed."""


class ReplicaStop:
    """The first failure of one replicated walk. A long item reads it at its batch boundaries."""

    def __init__(self):
        from threading import Condition
        self.changed, self.error = Condition(), None

    def fail(self, error):
        with self.changed:
            if self.error is None and not isinstance(error, ReplicaStopped):
                self.error = error
            self.changed.notify_all()

    def wait_for(self, ready):
        """Hold ``changed`` and wait for a peer. A failed walk ends the wait."""
        self.changed.wait_for(lambda: self.error is not None or ready())
        self.check()

    def check(self):
        if self.error is not None:
            raise ReplicaStopped("another replica failed") from self.error


def _caller_modes(devices):
    """Enter the caller's gradient, inference and autocast modes on a worker. A new thread starts with the defaults."""
    from contextlib import ExitStack, contextmanager
    import torch

    grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
    casts = [(kind, torch.get_autocast_dtype(kind)) for kind in sorted({"cpu", *(torch.device(d).type for d in devices)})
             if torch.is_autocast_enabled(kind)]

    @contextmanager
    def modes():
        with ExitStack() as scope:
            scope.enter_context(torch.inference_mode(inference))
            scope.enter_context(torch.set_grad_enabled(grad))
            for kind, dtype in casts:
                scope.enter_context(torch.autocast(kind, dtype=dtype))
            yield
    return modes


def fp32_gram(rows):
    """``rows^T rows`` in FP32. The caller's autocast must not lower the product."""
    import torch

    with torch.autocast(rows.device.type, enabled=False):
        return rows.t() @ rows


def replica_windows(run, items, replicas, devices, *, stop=None):
    """Yield ``run(replicas[j % N], item)`` in item order. Each replica runs one item at a time on its device.

    The shared ordered pool joins a window of N before the next one, so at most N results wait, and none after the
    caller drops it. A failed or closed walk cancels the items that did not start. It joins the others, and one that
    reads ``stop`` ends at its next batch. Enter it through ``closing``: an error in the consumer must also end it."""
    from contextlib import closing
    import torch
    from .io_engine import ordered_io_windows, submit_tracked

    count = len(replicas)
    if count == 1:
        yield from (run(replicas[0], item) for item in items)
        return

    stop, modes = stop or ReplicaStop(), _caller_modes(devices)

    def on_device(r, item):
        try:
            with modes():
                if torch.device(devices[r]).type != "cuda":
                    return [run(replicas[r], item)]
                with torch.cuda.device(devices[r]):  # A new thread starts on device zero. Some kernels launch on the current one.
                    return [run(replicas[r], item)]
        except BaseException as error:
            stop.fail(error)
            raise

    def submit(pool, pair):
        j, item = pair
        try:
            future = submit_tracked(pool, on_device, j % count, item)
        except BaseException as error:  # A started peer may wait for this one.
            stop.fail(error)
            raise
        return future.result, future.cancel

    with closing(ordered_io_windows(enumerate(items), submit, workers=count)) as results:
        try:
            for _, held in results:
                yield held.pop()  # The finished future must not hold the value.
        except ReplicaStopped:
            raise stop.error
        except BaseException as error:  # Also the close of a consumer that failed.
            stop.fail(error)
            raise
