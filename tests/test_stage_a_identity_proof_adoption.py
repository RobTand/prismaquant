"""PQ #1497: a Stage A row adopts the campaign's source proof instead of hashing.

A selected-source row reads a few tensors from a few shards. Before this
change it hashed each of those shards whole, on its GPU reservation, before
its first encode. The row now adopts the campaign's streamed identity proof
through ``CaptureSourceAuthentication.adopt_streamed_identity_cache``, the
same check the joint pass uses (#1374), and in certified mode a proof that
refuses leaves every read to hash fresh.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_selected_source_authentication import selected_source_fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))


def _write_proof(source, out, *, config=None):
    """A real ``streamed_model.identity_cache.v1`` proof of ``source``.

    Built by the production builder, so the row validates it exactly as it
    would validate the campaign's proof. The fixture's shards are hashed here,
    before the row starts counting.
    """
    from prismaquant.streamed_model_identity import build_streamed_model_identity

    weight_map = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    runner = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(to_dict=lambda: config or {})),
        context=SimpleNamespace(weight_ckpt={}, weight_shard={
            name: str(source / shard) for name, shard in weight_map.items()}))
    build_streamed_model_identity(runner, str(source), identity_cache_path=out)
    return out, hashlib.sha256(out.read_bytes()).hexdigest()


def _proof_argv(argv, proof, digest):
    return [*argv, '--source-identity-cache', str(proof),
            '--source-identity-cache-sha256', digest]


def test_a_row_with_an_adoptable_proof_hashes_no_payload_shard(monkeypatch, tmp_path, capsys):
    """The regression: zero full-file payload hashes, and the same weights."""
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, digest)) == campaign.EXIT_EMPTY_MENU
    assert state['hashed'] == []
    assert state['copied'] and torch.equal(state['copied'][0], state['selected'])
    assert '[source] adopted 3 full-file SHA proofs' in capsys.readouterr().out


def test_a_pinned_proof_checks_bytes_read_from_the_shard(monkeypatch, tmp_path):
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    selected = state['source'] / 'selected.safetensors'
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    state['hashed'].clear()
    selected_info = selected.stat()
    read = os.preadv

    def corrupt_read(fd, buffers, offset):
        count = read(fd, buffers, offset)
        if count and os.path.samestat(os.fstat(fd), selected_info):
            buffers[0][0] ^= 1
        return count

    monkeypatch.setattr(os, 'preadv', corrupt_read)
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        campaign.main(_proof_argv(argv, proof, digest))
    assert state['hashed'] == []


@pytest.mark.parametrize('variant', ['custom', 'extra-tensor', 'missing-tensor', 'header', 'rebuilt'])
def test_pinned_index_matches_the_roster_and_checks_header_metadata(tmp_path, monkeypatch, variant):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from prismaquant.mapped_weights import DescriptorShardReader
    from prismaquant import tessera_calibration_cache as cc

    root = tmp_path / 'model'
    root.mkdir()
    path = root / 'model.safetensors'
    expected = torch.arange(64).float().reshape(8, 8)
    save_file({'w': expected}, path)
    (root / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'w': path.name}}))
    proof, pin = _write_proof(root, tmp_path / 'proof.json')
    source = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    owner = cc.CaptureSourceAuthentication(
        root, {'source_files': source, 'census_sha256': '0' * 64}, {}, manifest_sha256=None)

    if variant == 'rebuilt':
        proof, pin = _write_proof(root, proof, config={'model_type': 'changed'})
        assert json.loads(proof.read_bytes())['shard_tensor_digests'] == {}
    elif variant in ('extra-tensor', 'missing-tensor'):
        data = json.loads(proof.read_bytes())
        tensors = data['shard_tensor_digests'][str(path)]['tensor_sha256']
        if variant == 'extra-tensor':
            tensors['absent'] = tensors['w']
        else:
            del tensors['w']
        proof.write_text(json.dumps(data))
        pin = hashlib.sha256(proof.read_bytes()).hexdigest()
    assert owner.adopt_streamed_identity_cache(proof, expected_sha256=pin) == 1

    if variant == 'header':
        before = os.pread

        def read(fd, count, offset):
            data = before(fd, count, offset)
            if offset == 8:
                return data.replace(b'"w"', b'"v"')
            return data

        monkeypatch.setattr(os, 'pread', read)
        with pytest.raises(RuntimeError, match='content changed during consumption'):
            with owner.safe_open(safe_open, path, framework='pt') as reader:
                reader.keys()
        with pytest.raises(RuntimeError, match='content changed during consumption'):
            owner.close()
        return

    def custom(fd, **kwargs):
        return DescriptorShardReader(fd, **kwargs)

    with owner:
        with owner.safe_open(custom if variant == 'custom' else safe_open, path, framework='pt') as reader:
            result = reader.get_tensor('w')
        assert torch.equal(result, expected)
        assert owner.receipt()['payload_bytes_hashed'] == (0 if variant == 'custom' else 328)


@pytest.fixture
def pinned_shard(tmp_path):
    from safetensors.torch import save_file
    from prismaquant.tessera_calibration_cache import CaptureSourceAuthentication

    root = tmp_path / 'model'
    root.mkdir()
    path = root / 'model.safetensors'
    save_file({'w': torch.arange(64).float().reshape(8, 8)}, path)
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': path.name}}))
    proof, pin = _write_proof(root, tmp_path / 'proof.json')
    identity = dict(source_files={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
                    census_sha256='0' * 64)
    owner = CaptureSourceAuthentication(root, identity, {}, manifest_sha256=None)
    assert owner.adopt_streamed_identity_cache(proof, expected_sha256=pin) == 1
    return path, owner


@pytest.mark.parametrize('operation', ['keys', 'metadata', 'shape'])
def test_pinned_custom_reader_verifies_header_for_metadata(pinned_shard, operation):
    from prismaquant.mapped_weights import DescriptorShardReader

    path, owner = pinned_shard

    def opener(fd, **kwargs):
        return DescriptorShardReader(fd, **kwargs)

    with owner:
        with owner.safe_open(opener, path, framework='pt') as reader:
            if operation == 'keys':
                assert reader.keys() == ['w']
            elif operation == 'metadata':
                assert reader.metadata() is None
            else:
                assert reader.get_slice('w').get_shape() == [8, 8]
        receipt = owner.receipt()
    assert receipt['payload_bytes_hashed'] == 0
    assert receipt['payload_bytes_verified'] == 72
    print(f'{operation=} header_verified=72 payload_hashed=0')


def test_custom_reader_without_header_proof_fails_closed_for_known_header(pinned_shard):
    from prismaquant.mapped_weights import DescriptorShardReader

    class Adapter:
        def __init__(self, fd, **kwargs):
            self.reader = DescriptorShardReader(fd, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.reader.__exit__(*exc)

        def keys(self):
            return self.reader.keys()

    path, owner = pinned_shard
    with pytest.raises(RuntimeError, match='cannot prove header digest'):
        with owner.safe_open(Adapter, path, framework='pt') as reader:
            reader.keys()
    for op in (owner.receipt, owner.close):
        with pytest.raises(RuntimeError, match='verification failed'):
            op()


def test_strict_completion_refuses_untouched_adopted_shard(monkeypatch, pinned_shard):
    from prismaquant import staged_tier_policy

    _, owner = pinned_shard
    monkeypatch.setattr(staged_tier_policy, '_ACTIVE', frozenset({'ssd'}))

    def read_pool(*_args):
        pytest.fail('strict completion read unstaged source bytes')

    monkeypatch.setattr(os, 'pread', read_pool)
    monkeypatch.setattr(os, 'preadv', read_pool)
    with pytest.raises(staged_tier_policy.TierPolicyRefused, match=r'whole-source-not-staged.*model\.safetensors'):
        with owner:
            owner.authenticate_complete_source()
    print('untouched adopted shard refused pool_bytes=0')


def _restamp(path):
    """Same bytes, a new ctime: the proof no longer names this object."""
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))


def _mutate_restoring_mtime(path):
    before = path.stat()
    with path.open('r+b') as handle:
        handle.seek(-1, 2)
        old = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([old[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.parametrize('predicate', ['production', 'admit-anything'])
def test_a_shard_restamped_after_the_proof_refuses_adoption_and_hashes_fresh(
        monkeypatch, tmp_path, capsys, predicate):
    """The mutation test. A shard's stat fingerprint changes after the proof
    is written; the row refuses the whole proof and hashes what it reads.

    ``admit-anything`` mutates the driver, not the fixture: with the
    production reuse predicate replaced by one that admits any fingerprint,
    the same input adopts and hashes nothing. That is what shows the refusal
    comes from the fingerprint check and not from something else in the row.
    """
    from prismaquant import streamed_identity_cache

    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    _restamp(state['source'] / 'selected.safetensors')
    if predicate == 'admit-anything':
        monkeypatch.setattr(streamed_identity_cache, 'stat_fingerprint_reusable', lambda *_a: True)
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, digest)) == campaign.EXIT_EMPTY_MENU
    assert torch.equal(state['copied'][0], state['selected'])
    out = capsys.readouterr().out
    if predicate == 'production':
        assert 'names another object' in out
        assert 'payload reads use the current source-authentication policy' in out
        assert sorted(name for name, _ in state['hashed']) == [
            'head.safetensors', 'selected.safetensors']
    else:
        assert state['hashed'] == []


def test_a_proof_file_that_differs_from_its_declared_digest_is_not_adopted(
        monkeypatch, tmp_path, capsys):
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, _ = _write_proof(state['source'], tmp_path / 'source-identity.json')
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, '0' * 64)) == campaign.EXIT_EMPTY_MENU
    assert 'differs from its declared SHA256' in capsys.readouterr().out
    assert sorted(name for name, _ in state['hashed']) == [
        'head.safetensors', 'selected.safetensors']


def test_a_malformed_proof_is_refused_and_the_row_hashes_fresh(monkeypatch, tmp_path, capsys):
    """A proof whose shard rows lack ``path`` refuses; it never stops the row."""
    from prismaquant import streamed_identity_cache

    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, _ = _write_proof(state['source'], tmp_path / 'source-identity.json')
    record = json.loads(proof.read_text())
    malformed = {**record['identity'], 'shards': [
        {key: value for key, value in row.items() if key != 'path'}
        for row in record['identity']['shards']]}
    monkeypatch.setattr(streamed_identity_cache, '_read_streamed_model_identity_cache',
                        lambda *_a, **_k: (record, malformed))
    digest = hashlib.sha256(proof.read_bytes()).hexdigest()
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, digest)) == campaign.EXIT_EMPTY_MENU
    out = capsys.readouterr().out
    assert 'streamed source identity cache shard coverage differs' in out
    assert 'payload reads use the current source-authentication policy' in out
    assert sorted(name for name, _ in state['hashed']) == [
        'head.safetensors', 'selected.safetensors']


def test_a_content_edit_behind_a_restored_mtime_still_refuses_the_row(monkeypatch, tmp_path):
    """Integrity is kept: the refused proof falls back to a fresh hash, and the
    fresh hash does not match the canonical capture."""
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    _mutate_restoring_mtime(state['source'] / 'selected.safetensors')
    with pytest.raises(RuntimeError, match='content differs from sealed capture'):
        campaign.main(_proof_argv(argv, proof, digest))


def test_the_proof_flags_go_together_and_only_on_a_selected_row(monkeypatch, tmp_path, capsys):
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        campaign.main([*argv, '--source-identity-cache', str(tmp_path / 'p.json')])
    assert 'go together' in capsys.readouterr().err
    plain = list(argv)
    at = plain.index('--calibration-cache')
    assert plain[at + 2] == '--calibration-cache-sha256'
    del plain[at:at + 4]
    with pytest.raises(SystemExit):
        campaign.main(_proof_argv(plain, tmp_path / 'p.json', '0' * 64))
    assert 'requires selected streaming capture reuse' in capsys.readouterr().err


@pytest.mark.parametrize('context', ['meta', 'inference'])
def test_mapped_weights_slice_after_first_import_under_torch_context(tmp_path, context):
    import subprocess
    import sys
    from safetensors.torch import save_file

    shard = tmp_path / 'cpu.safetensors'
    save_file({'w': torch.arange(24).reshape(3, 4, 2)}, shard)
    script = (
        "import sys, torch\n"
        "ctx = torch.device('meta') if sys.argv[1] == 'meta' else torch.inference_mode()\n"
        "with ctx:\n"
        "    import prismaquant.mapped_weights as mw\n"
        "assert mw._UNIT_PROXY.device.type == 'cpu' and not mw._UNIT_PROXY.is_inference()\n"
        "w = torch.arange(24).reshape(3, 4, 2)\n"
        "with open(sys.argv[2], 'rb') as f, mw.DescriptorShardReader(f.fileno(), 'pt') as r:\n"
        "    for ix in ([2, 0], True, torch.tensor(True), (True, [1])):\n"
        "        assert torch.equal(r.get_slice('w')[ix], w[ix])\n"
        "    with torch.device('meta'):\n"
        "        out = r.get_slice('w')[[2, 0]]\n"
        "        assert out.device.type == 'cpu' and torch.equal(out, w[[2, 0]])\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run([sys.executable, '-c', script, context, str(shard)],
                          capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr or proc.stdout
