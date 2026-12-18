"""Resolve EXL3 devices and load the optional encoder and decoder on demand."""


def exl3_device(device):
    """Resolve an unindexed CUDA device so upstream ``tensor.device == torch.device(devices[0])`` holds."""
    import torch

    if type(device) is bool:
        raise ValueError(f"EXL3 invalid device {device!r}")
    try:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"EXL3 invalid device {device!r}: {error}") from error
    return dev


def require_exl3_version(expected_version, actual_version=None):
    """The installed exllamav3 version, which must equal ``expected_version`` when one is given."""
    if expected_version is None:
        return actual_version
    if actual_version is None:
        from exllamav3.version import __version__ as actual_version
    if type(expected_version) is not str or actual_version != expected_version:
        raise ValueError(f"EXL3 version mismatch: installed {actual_version!r}, expected {expected_version!r}")
    return actual_version


def _exl3_decoder(expected_version=None):
    from types import SimpleNamespace
    require_exl3_version(expected_version)
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.quantize import had_k, had_n, preapply_had_l_, preapply_had_r_

    return SimpleNamespace(reconstruct=ext.reconstruct, had_k=had_k, had_n=had_n,
                           preapply_had_l_=preapply_had_l_, preapply_had_r_=preapply_had_r_)


def _load_quantize_backend(backend=None):
    """The upstream quantizer module and its version. A test passes a fake ``backend`` and gets no version."""
    if backend is not None:
        return backend, None
    from exllamav3.modules.quant.exl3_lib import quantize
    from exllamav3.version import __version__
    return quantize, __version__
