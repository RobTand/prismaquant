"""Resolve PQX devices. Check and load the exllamav3 encoder and decoder of the legacy trellis formats on demand."""
from .pqx_spec import EXTENDED_FORMAT, EXTENDED_HALF_RATES, HALF_MASK


def check_pqx_backend_capabilities(backend, descriptor, *, require_bf16_scales=False):
    caps = getattr(backend, "EXL3_EXTENDED_CAPABILITIES", None)
    if caps is None:
        caps = frozenset()
    if not isinstance(caps, (set, frozenset)):
        raise ValueError("invalid EXL3_EXTENDED_CAPABILITIES")
    rot = descriptor.rotation_dict
    if (rot["sides"], rot["kind"], rot["block_size"]) != ("in_out", "hadamard", 128) and "custom_rotation" not in caps:
        raise ValueError("PQX backend lacks custom_rotation")
    if require_bf16_scales and descriptor.scale_dtype == "bf16" and "bf16_scales" not in caps:
        raise ValueError("PQX backend lacks bf16_scales")
    if descriptor.ka == 7 and descriptor.period16_mask == HALF_MASK:
        required = "ka7_half"
    elif descriptor.period16_mask not in (0, HALF_MASK):
        required = "period16_mask"
    elif descriptor.rate in EXTENDED_HALF_RATES:
        required = "extended_half_rates"
    else:
        return
    if required not in caps:
        raise ValueError(f"PQX backend lacks {required}")


def validate_pqx_decoder(backend, descriptor):
    """Reject an unsupported operation before a pool read or device transfer."""
    def provides(name):
        return callable(getattr(backend, name, None))

    rot = descriptor.rotation_dict
    extended = descriptor.quant_format == EXTENDED_FORMAT
    if extended:
        check_pqx_backend_capabilities(backend, descriptor, require_bf16_scales=True)
        if provides("decode_extended"):
            return
        if rot["kind"] != "none" and (rot["kind"], rot["block_size"]) != ("hadamard", 128):
            raise ValueError("PQX rotation requires decode_extended")
        if descriptor.period16_mask not in (0, HALF_MASK) and not provides("reconstruct_extended"):
            raise ValueError("PQX period16_mask requires reconstruct_extended or decode_extended")
    if not (extended and provides("reconstruct_extended")) and not provides("reconstruct"):
        raise ValueError("PQX decoder requires reconstruct")
    for side, apply, size in (("in_only", "preapply_had_l_", "had_k"), ("out_only", "preapply_had_r_", "had_n")):
        if rot["sides"] in (side, "in_out") and (not provides(apply) or getattr(backend, size, None) is None):
            raise ValueError(f"PQX decoder requires {apply} and {size}")


def pqx_device(device):
    """Resolve an unindexed CUDA device so upstream ``tensor.device == torch.device(devices[0])`` holds."""
    import torch

    if type(device) is bool:
        raise ValueError(f"PQX invalid device {device!r}")
    try:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"PQX invalid device {device!r}: {error}") from error
    return dev


def require_exl3_version(expected_version, actual_version=None):
    """The installed exllamav3 version, which must equal ``expected_version`` when one is given."""
    if expected_version is None:
        return actual_version
    if actual_version is None:
        from exllamav3.version import __version__ as actual_version
    if type(expected_version) is not str or actual_version != expected_version:
        raise ValueError(f"exllamav3 version mismatch: installed {actual_version!r}, expected {expected_version!r}")
    return actual_version


def _exl3_decoder(expected_version=None):
    from types import SimpleNamespace
    require_exl3_version(expected_version)
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.quantize import had_k, had_n, preapply_had_l_, preapply_had_r_

    return SimpleNamespace(EXL3_EXTENDED_CAPABILITIES=frozenset(), reconstruct=ext.reconstruct, had_k=had_k, had_n=had_n,
                           preapply_had_l_=preapply_had_l_, preapply_had_r_=preapply_had_r_)


def _load_quantize_backend(backend=None):
    """The upstream quantizer module and its version. A test passes a fake ``backend`` and gets no version."""
    if backend is not None:
        return backend, None
    from exllamav3.modules.quant.exl3_lib import quantize
    from exllamav3.version import __version__
    return quantize, __version__
