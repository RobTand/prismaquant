"""Actual private interpreter/source controls for the installed Tessera gate."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import venv

import pytest

from tools import check_tessera_dev_install as checker
from tools.resolve_tessera_dev_pin import PIN_NAME, PIN_SOURCE, resolve_literal_pin

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = b'{"schema": "tessera.runtime_contract.v1", "executes": []}\n'
CONTRACT_SHA = hashlib.sha256(CONTRACT).hexdigest()


@pytest.fixture(scope='module')
def install_template(tmp_path_factory):
    root = tmp_path_factory.mktemp('tessera-install')
    clone, env = root / 'clone', root / 'private'
    def git(*args):
        return subprocess.check_output(
            ['git', '-C', str(clone), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *args],
            text=True,
        ).strip()

    clone.mkdir()
    git('init', '-q')
    (clone / 'pyproject.toml').write_text(
        '[build-system]\nrequires = ["setuptools>=77"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "tessera-quant"\nversion = "0.1.0"\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\nexclude = ["tessera._dev*"]\n'
        '[tool.setuptools.package-data]\n"tessera.serving" = ["runtime_contract.json"]\n'
    )
    package = clone / 'src/tessera'
    for subpackage in ('serving', '_dev'):
        (package / subpackage).mkdir(parents=True)
        (package / subpackage / '__init__.py').touch()
    (package / '__init__.py').touch()
    (package / 'serving/runtime_contract.json').write_bytes(CONTRACT)
    (package / '_dev/tooling.py').write_text('# Source-only tooling\n')
    for version in (1, 2):
        (package / 'encode.py').write_text(f'VERSION = {version}\n')
        git('add', '-A')
        git('commit', '-q', '-m', f'Encoder {version}')

    commit = git('rev-parse', 'HEAD')
    pin = root / 'pin.py'
    pin.write_text(f'TESSERA_DEV_PIN_COMMIT = {commit!r}\nTESSERA_DEV_PIN_CONTRACT_SHA256 = {CONTRACT_SHA!r}\n')
    venv.create(env, with_pip=False, symlinks=True)
    site, = env.glob('lib/python*/site-packages')
    shutil.copytree(package, site / 'tessera', ignore=shutil.ignore_patterns('_dev'))
    info = site / 'tessera_quant-0.1.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: tessera-quant\nVersion: 0.1.0\n')
    (info / 'top_level.txt').write_text('tessera\n')
    (info / 'direct_url.json').write_text(json.dumps({'vcs_info': {'vcs': 'git', 'commit_id': commit}}))
    return env, site.relative_to(env), info.name, clone, pin


@pytest.fixture
def install(tmp_path, install_template):
    env, site_rel, info_name, clone, pin = install_template
    private = tmp_path / 'private'
    shutil.copytree(env, private, symlinks=True)
    site = private / site_rel
    return private / 'bin/python', site, site / info_name, clone, pin


def check(install):
    python, _, _, clone, pin = install
    return checker.check_install(str(python), clone=clone, pin_source=pin)


def test_correct_private_package_is_checked_against_real_git_source(install):
    ok, report = check(install)
    assert ok, report
    assert report['installed']['contract_sha256'] == CONTRACT_SHA
    assert report['installed']['package_path'].endswith('/tessera')
    assert report['expected']['package_files'] > 1


@pytest.mark.parametrize('mutation,reason', [
    ('wrong-commit', 'Git provenance'), ('editable', 'editable'),
    ('changed', 'installed bytes differ'), ('missing', 'installed bytes differ'),
    ('unlisted', 'installed bytes differ'), ('dev-stray', 'installed bytes differ'),
    ('no-owner', 'import ownership'),
    ('ambiguous-owner', 'import ownership'), ('shadow', 'symlinked'),
])
def test_positive_then_real_install_mutations_refuse(install, mutation, reason):
    assert check(install)[0]
    python, site, info, _, _ = install
    if mutation in {'wrong-commit', 'editable'}:
        path = info / 'direct_url.json'
        value = json.loads(path.read_text())
        if mutation == 'wrong-commit':
            value['vcs_info']['commit_id'] = '0' * 40
        else:
            value['dir_info'] = {'editable': True}
        path.write_text(json.dumps(value))
    elif mutation == 'changed':
        (site / 'tessera/encode.py').write_text('VERSION = 99\n')
    elif mutation == 'missing':
        (site / 'tessera/encode.py').unlink()
    elif mutation == 'unlisted':
        (site / 'tessera/foreign.py').write_text('EXTRA = 1\n')
    elif mutation == 'dev-stray':
        (site / 'tessera/_dev').mkdir(exist_ok=True)
        (site / 'tessera/_dev/evil.py').write_text('EXTRA = 1\n')
    elif mutation == 'no-owner':
        (info / 'top_level.txt').unlink()
    elif mutation == 'ambiguous-owner':
        other = site / 'foreign-1.dist-info'; other.mkdir()
        (other / 'METADATA').write_text('Metadata-Version: 2.1\nName: foreign\nVersion: 1\n')
        (other / 'top_level.txt').write_text('tessera\n')
    else:
        target = site / 'tessera'
        moved = site / 'other-tessera'
        target.rename(moved)
        target.symlink_to(moved, target_is_directory=True)
    ok, report = check(install)
    assert not ok, report
    assert reason in report['refusal']


def test_local_provenance_needs_independent_exact_bytes(install):
    _, site, info, _, _ = install
    (info / 'direct_url.json').write_text(json.dumps({'url': 'file:///private-source', 'dir_info': {}}))
    assert check(install)[0]
    (site / 'tessera/encode.py').write_text('VERSION = 0\n')
    assert not check(install)[0]


def test_install_check_refuses_non_object_provenance_without_changes(install):
    _, site, info, _, _ = install
    provenance = info / 'direct_url.json'
    for value in ([], {'dir_info': []}):
        provenance.write_text(json.dumps(value))
        before = {p: p.read_bytes() for p in site.rglob('*') if p.is_file()}
        ok, report = check(install)
        assert ok is False
        assert report['passed'] is False
        assert report['refusal'] == 'ValueError: invalid installed provenance'
        assert {p: p.read_bytes() for p in site.rglob('*') if p.is_file()} == before


def test_missing_interpreter_is_a_named_refusal(install):
    _, site, _, clone, pin = install
    ok, report = checker.check_install(str(site / 'no-python'), clone=clone, pin_source=pin)
    assert not ok and 'FileNotFoundError' in report['refusal']


def test_checker_never_imports_tessera_or_serving(install):
    python, site, _, _, _ = install
    (site / 'tessera/__init__.py').write_text("raise AssertionError('package initialized')\n")
    identity, absent = checker.pin['installed_identity'](str(python))
    assert absent is None and identity['contract_sha256'] == CONTRACT_SHA


def test_guard_reads_the_existing_pin_without_numerical_imports():
    printed = subprocess.check_output([sys.executable, '-I', str(ROOT / 'tools/resolve_tessera_dev_pin.py')], text=True).strip()
    assert checker.reviewed_commit() == printed


# --- moved from test_tessera_dev_pin_resolver.py --------------------------------------------
# Single-owner pin parser and safe script invocation, without PB machinery.

@pytest.mark.parametrize('body', ['X = 1\n', 'X = "a"\nX = "b"\n', 'X = 42\n', 'X = "ABC"\n'])
def test_invalid_or_duplicate_pin_refuses(tmp_path, body):
    source = tmp_path / 'pin.py'; source.write_text(body)
    with pytest.raises(SystemExit):
        resolve_literal_pin(source, 'X')


@pytest.mark.parametrize('mode', ['-I', '-s'])
def test_pinned_script_does_not_need_its_directory_on_import_path(tmp_path, mode):
    script = Path(__file__).resolve().parents[1] / 'tools/resolve_tessera_dev_pin.py'
    done = subprocess.run([sys.executable, mode, str(script)], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == resolve_literal_pin(PIN_SOURCE, PIN_NAME)


def test_resolve_annotated_literal_pin(tmp_path):
    pin = '0123456789abcdef0123456789abcdef01234567'
    source = tmp_path / 'pin.py'
    source.write_text(f'X: str = "{pin}"\n', encoding='utf-8')
    assert resolve_literal_pin(source, 'X') == pin
