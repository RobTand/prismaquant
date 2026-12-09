"""Public calibration results expose full statistics and bounded scoring rows."""
from pathlib import Path
import subprocess
import sys
import weakref

import pytest
import torch
from prismaquant import tessera_calibration_forward as calibration_forward


def test_importing_capture_contract_does_not_load_models_or_commands(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = '''
import sys
sys.path.insert(0, ROOT)
class ForbiddenRuntime:
    def find_spec(self, name, path=None, target=None):
        if name == 'prismaquant.tessera_campaign' or name.startswith('tessera.serving') or name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm', 'tools', 'experiments'}:
            raise AssertionError('capture contract dependency: ' + name)
sys.meta_path.insert(0, ForbiddenRuntime())
from prismaquant.tessera_calibration_forward import CalibrationStatistics, capture_activation_statistics
assert 'torch' not in sys.modules and 'prismaquant.tessera_campaign' not in sys.modules
print('CAPTURE-CONTRACT-OK')
'''.replace('ROOT', repr(str(root)), 1)
    result = subprocess.run([sys.executable, '-c', script], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'CAPTURE-CONTRACT-OK'


def test_named_statistics_keep_full_rows_for_hessian_counts_and_maximum():
    import torch
    from prismaquant.tessera_calibration_forward import capture_activation_statistics

    model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    inputs = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    result = capture_activation_statistics(model, ['0'], [inputs], 1, 'cpu', want_hessian=True)
    assert torch.equal(result.rows['0'], torch.tensor([[1., 2.]]))
    assert torch.equal(result.hessians['0'], torch.tensor([[35., 44.], [44., 56.]]))
    assert result.token_counts == {'0': 3}
    assert result.max_abs == {'0': 6.}
    assert not model[0]._forward_pre_hooks


def test_boundary_capture_refuses_rank_one_ids_and_removes_hooks():
    import torch
    from prismaquant.tessera_calibration_forward import capture_activation_statistics

    model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    before = model[0].weight.detach().clone()
    forwards, boundaries, message = [], [], None
    try:
        capture_activation_statistics(model, ['0'], [torch.tensor([1, 2])], 1, 'cpu',
                                      boundary_consumer=lambda *call: boundaries.append(call),
                                      forward_batch=lambda batch: forwards.append(batch))
    except RuntimeError as refusal:
        message = str(refusal)
    assert message == 'boundary capture requires [sample, token] calibration IDs'
    assert forwards == []
    assert boundaries == []
    assert not model[0]._forward_pre_hooks
    assert torch.equal(model[0].weight, before)


# --- moved from test_tessera_capture_finalization.py ----------------------------------------
# The collector must release obsolete capture buffers during finalization.

def test_scoring_chunks_are_released_between_units(monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(4,4,bias=False),
                                torch.nn.Linear(4,4,bias=False)).to(torch.bfloat16)
    tokens = [torch.arange(12).reshape(3,4).to(torch.bfloat16)]
    original_cat = torch.cat
    previous = []
    def concatenate(chunks, *args, **kwargs):
        assert all(ref() is None for ref in previous), 'previous unit scoring chunks retained'
        previous[:] = [weakref.ref(value) for value in chunks]
        return original_cat(chunks, *args, **kwargs)
    monkeypatch.setattr(torch, 'cat', concatenate)
    rows, hessians, counts, maxima = calibration_forward.capture_activation_statistics(
        model,['0','1'],tokens,2,'cpu',want_hessian=True)
    x = tokens[0].float()
    y = model[0](tokens[0]).float()
    assert torch.equal(rows['0'],x[:2]) and torch.equal(rows['1'],y[:2])
    assert torch.equal(hessians['0'],x.T@x) and torch.equal(hessians['1'],y.T@y)
    assert counts == {'0':3,'1':3}
    assert maxima == {'0':float(x.abs().max()),'1':float(y.abs().max())}


# --- moved from test_tessera_capture_row_counts.py ----------------------------------------
# Actual CPU tensor regression for calibration counts independent of H/score rows.

@pytest.mark.parametrize('cap', [0, 2])
def test_dense_capture_counts_all_rows_without_hessian_or_retained_rows(cap):
    net = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)).eval()
    batches = [torch.arange(12, dtype=torch.float32).reshape(3, 4),
               torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)]
    rows, hess, counts, maxima = calibration_forward.capture_activation_statistics(
        net, ['0'], batches, max_rows=cap, device='cpu', want_hessian=False)
    assert counts == {'0': 6}
    assert hess == {}
    assert maxima == {'0': 23.0}
    assert (None if rows['0'] is None else rows['0'].shape[0]) == (None if cap == 0 else cap)


def test_hessian_mode_keeps_full_gram_and_same_row_count():
    net = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)).eval()
    batches = [torch.arange(24, dtype=torch.float32).reshape(6, 4)]
    rows, hess, counts, maxima = calibration_forward.capture_activation_statistics(
        net, ['0'], batches, max_rows=0, device='cpu', want_hessian=True)
    assert counts == {'0': 6}
    assert rows['0'] is None
    torch.testing.assert_close(hess['0'], batches[0].T @ batches[0])
