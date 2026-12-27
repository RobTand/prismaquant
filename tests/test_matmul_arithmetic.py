"""The shared matmul pin and the bf16 reduction flag's stamp (PQ #1028).

Every Stage A, Stage B and joint AURA entry point pins its matmul settings
through ``matmul_arithmetic.pin_matmul_arithmetic``. The bf16 reduced-precision
reduction flag is a launch setting: unset keeps PyTorch's default and stamps
nothing, so every identity written before the flag was pinned keeps its bytes;
``off`` stamps it into every arithmetic identity, so a quantum run under
another setting cannot join the rest.
"""
from __future__ import annotations

from container_admission import ADMISSION, CIDFILE
from types import SimpleNamespace

import pytest
import torch

from prismaquant.joint_aura import arithmetic_identity
from prismaquant.joint_aura_rows import joint_identity_sha256
from prismaquant.matmul_arithmetic import (
    BF16_REDUCTION_ENV,
    BF16_REDUCTION_FIELD,
    MatmulArithmeticRefused,
    bf16_reduction_from_environment,
    bf16_reduction_of,
    bf16_reduction_stamp,
    pin_matmul_arithmetic,
)

MATMUL = torch.backends.cuda.matmul

#: ``arithmetic_identity``'s fields before the flag was pinned, in order.
DEFAULT_FIELDS = [
    "projection_backend", "projection_dtype", "delta_dtype", "measurement_dtype",
    "matmul_precision", "allow_tf32", "weight_projection", "residual", "aggregation"]


@pytest.fixture
def flags():
    """Restore every setting the pin touches, whatever a test leaves."""
    saved = (torch.get_float32_matmul_precision(), MATMUL.allow_tf32,
             MATMUL.allow_bf16_reduced_precision_reduction)
    torch.set_float32_matmul_precision("highest")
    MATMUL.allow_tf32 = False
    MATMUL.allow_bf16_reduced_precision_reduction = True
    yield
    torch.set_float32_matmul_precision(saved[0])
    MATMUL.allow_tf32 = saved[1]
    MATMUL.allow_bf16_reduced_precision_reduction = saved[2]


# ---- the launch setting ----------------------------------------------------

def test_unset_is_the_default_and_off_is_the_only_value():
    assert bf16_reduction_from_environment({}) is True
    assert bf16_reduction_from_environment({BF16_REDUCTION_ENV: "off"}) is False


@pytest.mark.parametrize("text,message", [
    ("on", "spells the default"),
    ("", "the only value"),
    ("OFF", "the only value"),
    (" off", "the only value"),
    ("0", "the only value"),
    ("false", "the only value"),
])
def test_any_other_setting_is_refused(text, message):
    with pytest.raises(MatmulArithmeticRefused, match=message):
        bf16_reduction_from_environment({BF16_REDUCTION_ENV: text})


def test_the_pin_sets_every_setting_the_entry_points_pinned(flags):
    torch.set_float32_matmul_precision("medium")
    MATMUL.allow_tf32 = True
    MATMUL.allow_bf16_reduced_precision_reduction = False
    assert pin_matmul_arithmetic({}) is True
    assert torch.get_float32_matmul_precision() == "highest"
    assert MATMUL.allow_tf32 is False
    assert MATMUL.allow_bf16_reduced_precision_reduction is True
    assert pin_matmul_arithmetic({BF16_REDUCTION_ENV: "off"}) is False
    assert MATMUL.allow_bf16_reduced_precision_reduction is False


def test_a_malformed_setting_refuses_before_anything_is_pinned(flags):
    torch.set_float32_matmul_precision("medium")
    with pytest.raises(MatmulArithmeticRefused):
        pin_matmul_arithmetic({BF16_REDUCTION_ENV: "on"})
    assert torch.get_float32_matmul_precision() == "medium"
    assert MATMUL.allow_bf16_reduced_precision_reduction is True


def test_the_pin_reads_the_process_environment_by_default(flags, monkeypatch):
    monkeypatch.setenv(BF16_REDUCTION_ENV, "off")
    assert pin_matmul_arithmetic() is False
    monkeypatch.delenv(BF16_REDUCTION_ENV)
    assert pin_matmul_arithmetic() is True


# ---- the stamp -------------------------------------------------------------

def test_the_default_stamps_nothing(flags):
    assert bf16_reduction_stamp() == {}
    default = arithmetic_identity(torch.bfloat16)
    assert list(default) == DEFAULT_FIELDS
    assert bf16_reduction_of(default) is True


def test_the_stamp_differs_when_the_flag_differs(flags):
    default = arithmetic_identity(torch.bfloat16)
    MATMUL.allow_bf16_reduced_precision_reduction = False
    assert bf16_reduction_stamp() == {BF16_REDUCTION_FIELD: False}
    off = arithmetic_identity(torch.bfloat16)
    assert off == {**default, BF16_REDUCTION_FIELD: False}
    assert joint_identity_sha256(off) != joint_identity_sha256(default)
    assert bf16_reduction_of(off) is False


@pytest.mark.parametrize("value", [True, 0, "false", None])
def test_a_stamped_default_or_malformed_stamp_is_refused(value):
    default = arithmetic_identity(torch.bfloat16)
    with pytest.raises(MatmulArithmeticRefused, match="is stamped"):
        bf16_reduction_of({**default, BF16_REDUCTION_FIELD: value})


# ---- the entry points ------------------------------------------------------


def test_the_container_forwards_the_sealed_setting_verbatim():
    from prismaquant.pact_campaign_container import podman_command

    spec = {"model": "/mnt/shared/model", "cwd": "/original/checkout",
            "python": "python3", "campaign_argv": [],
            "env": {"PYTHONPATH": ".", BF16_REDUCTION_ENV: "off"},
            "container": {"image": "qualified:fixed", "mounts": [
                {"source": "/mnt/shared", "target": "/mnt/shared"}]}}
    argv = podman_command(spec, ["python3"], cwd="/snapshot", admission=ADMISSION, cidfile=CIDFILE,
                          image_id="sha256:x", environ={})
    assert f"{BF16_REDUCTION_ENV}=off" in argv


# ---- the campaign join -----------------------------------------------------
