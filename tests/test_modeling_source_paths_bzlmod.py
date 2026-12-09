"""#3281: a modeling-source binding accepts Bazel (Bzlmod) canonical repository paths, and nothing wider.

Pure tests on synthetic strings: no host path is resolved. The path policy is a pathname check only;
the installed-class agreement and the file digest stay the source authority (docs/design/bzlmod-modeling-source-paths.md).
"""
import pytest

from prismaquant.original_diagnostic_inputs import _binding

SHA = "0" * 64
BZLMOD = ("/root/.cache/bazel/_bazel_root/0123/execroot/_main/bazel-out/k8-fastbuild/bin/tests/t.runfiles/"
          "rules_python++pip+pq_pip_312_transformers/site-packages/transformers/models/llama/modeling_llama.py")
SITE = "/usr/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py"


@pytest.mark.parametrize("path", [BZLMOD, SITE, "/a+b/c++d/+", "/x/rules_python++python+pq/lib.py"])
def test_a_normalized_absolute_path_is_accepted(path):
    assert _binding({"path": path, "sha256": SHA}, "modeling source") == {"path": path, "sha256": SHA}


@pytest.mark.parametrize("path, why", [
    ("site-packages/modeling_llama.py", "non-root absolute"),
    ("/", "non-root absolute"),
    ("", "non-empty"),
    ("/a/./b.py", "traversal-free"),
    ("/a/../b.py", "traversal-free"),
    ("/a/+/../b.py", "traversal-free"),
    ("//a/b.py", "traversal-free"),
    ("/a//b.py", "traversal-free"),
    ("/a/b/", "traversal-free"),
    (" /a/b.py", "padding or control"),
    ("/a/b.py ", "padding or control"),
    ("/a/\x00b.py", "padding or control"),
    ("/a/\nb.py", "padding or control"),
    ("/a b/c.py", "traversal-free"),
    ("/a/$HOME/c.py", "traversal-free"),
    ("/a/b;c.py", "traversal-free"),
    ("/a/`b`.py", "traversal-free"),
    ("/a/b|c.py", "traversal-free"),
    ("/a/*.py", "traversal-free"),
    ("/a/~b/c.py", "traversal-free"),
    ("/a/b\\c.py", "traversal-free"),
])
def test_every_other_unnormalized_or_shell_path_is_refused(path, why):
    with pytest.raises(RuntimeError, match=why):
        _binding({"path": path, "sha256": SHA}, "modeling source")


def test_a_bzlmod_path_does_not_relax_the_digest():
    with pytest.raises(RuntimeError, match="SHA256"):
        _binding({"path": BZLMOD, "sha256": SHA.upper()}, "modeling source")
