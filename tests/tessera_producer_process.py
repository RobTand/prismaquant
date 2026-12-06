"""Run a producer consumer with the serving and tensor runtimes blocked."""
import os
from pathlib import Path
import subprocess
import sys

from tessera import metadata

_ROOT = Path(__file__).resolve().parents[1]
_TESSERA_ROOT = Path(metadata.__file__).resolve().parents[1]
_FORBID_RUNTIME = '''
import sys
class ForbiddenRuntime:
    def find_spec(self, name, path=None, target=None):
        if 'serving' in name.split('.') or name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm'}:
            raise AssertionError('forbidden runtime import: ' + name)
sys.meta_path.insert(0, ForbiddenRuntime())
'''


def run_producer_script(directory, script, *args, include_tests=False):
    roots = (_TESSERA_ROOT, _ROOT, _ROOT / 'tests') if include_tests else (_TESSERA_ROOT, _ROOT)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, roots)))
    result = subprocess.run([sys.executable, '-c', _FORBID_RUNTIME + script, *args],
                            cwd=directory, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()
