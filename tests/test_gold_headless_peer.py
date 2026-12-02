"""The peer launcher that keeps rank 1 alive, and rank 0 from hanging forever.

vLLM spawns its workers, and a spawned worker re-imports the LAUNCHING FILE as
`__mp_main__`. A gold driver that ships callables through `apply_model` /
`collective_rpc` pickles them as `__main__.<name>`, so under the stock
`/usr/local/bin/vllm` peer those names are missing, rank 1 dies with
`AttributeError`, and rank 0 waits on it with no timeout (2026-09-14, GLM-5.3
4-layer stub, stopped by hand after 30 minutes).

These tests never import vLLM: the CLI entry point is replaced, so what is
checked is the launcher's contract -- the driver namespace really is copied
into the module that will become `__mp_main__`, and the stock argv is passed
through unchanged.
"""
from __future__ import annotations

import pathlib
import sys
import types

import pytest

if not (pathlib.Path(__file__).resolve().parents[1] / "tools").is_dir():
    pytest.skip("requires a repo checkout (tools/ scripts)",
                allow_module_level=True)

from tools import gold_headless_peer


@pytest.fixture
def peer_driver(tmp_path, monkeypatch):
    """Load a driver from the checkout declared by this peer."""
    path = tmp_path / "pq_peer_worker.py"
    path.write_text("def capture_source():\n    return __file__\n")
    monkeypatch.setenv(gold_headless_peer.ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(gold_headless_peer.DRIVER_ENV, path.stem)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    yield path
    sys.modules.pop(path.stem, None)


@pytest.fixture
def fake_vllm_cli(monkeypatch):
    """Replace the stock CLI entry point and record the argv it received."""
    seen: dict[str, list[str]] = {}

    def main() -> None:
        seen["argv"] = list(sys.argv)

    cli_main = types.ModuleType("vllm.entrypoints.cli.main")
    cli_main.main = main
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.entrypoints", types.ModuleType("vllm.entrypoints")),
        ("vllm.entrypoints.cli", types.ModuleType("vllm.entrypoints.cli")),
        ("vllm.entrypoints.cli.main", cli_main),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def test_the_drivers_public_names_reach_the_module_that_becomes_mp_main(
    peer_driver, fake_vllm_cli,
):
    """The whole point: a spawned worker re-imports THIS file, so the driver's
    callables must be resolvable as globals of it."""
    gold_headless_peer.main(["serve", "/models/stub", "--node-rank", "1",
                             "--headless"])
    assert pathlib.Path(gold_headless_peer.capture_source()) == peer_driver
    assert fake_vllm_cli["argv"][0] == "vllm"


def test_stock_argv_is_passed_through_unchanged_under_a_vllm_argv0(
    peer_driver, fake_vllm_cli,
):
    """The peer must be a stock serve in every respect except its namespace."""
    arguments = ["serve", "/models/stub", "--node-rank", "1", "--headless",
                 "--tensor-parallel-size", "2", "--enforce-eager"]
    gold_headless_peer.main(list(arguments))
    assert fake_vllm_cli["argv"] == ["vllm", *arguments]


def test_an_unnamed_driver_refuses_instead_of_launching_a_bare_serve(
    monkeypatch, fake_vllm_cli,
):
    """A default driver would be right for one gold tool and hang rank 0 for
    another, so absence refuses rather than guessing."""
    monkeypatch.delenv(gold_headless_peer.DRIVER_ENV, raising=False)
    with pytest.raises(SystemExit) as exit_info:
        gold_headless_peer.main(["serve", "/models/stub", "--headless"])
    assert "PQ_GOLD_PEER_DRIVER" in str(exit_info.value)
    assert "argv" not in fake_vllm_cli


def test_no_serve_arguments_refuses_rather_than_starting_an_empty_cli(
    peer_driver, fake_vllm_cli,
):
    with pytest.raises(SystemExit):
        gold_headless_peer.main([])
    assert "argv" not in fake_vllm_cli


def test_the_namespace_copy_leaves_the_launching_modules_identity_alone(peer_driver):
    """Copying `__name__`/`__file__` from the driver would destroy exactly the
    `__mp_main__` identity this launcher exists to establish."""
    namespace = {"__name__": "__main__", "__file__": "/peer/launcher.py"}
    copied = gold_headless_peer.load_driver_namespace(
        peer_driver.stem,
        root=peer_driver.parent,
        namespace=namespace,
    )
    assert "capture_source" in copied
    assert pathlib.Path(namespace["capture_source"]()) == peer_driver
    assert not any(name.startswith("__") for name in copied)
    assert namespace["__name__"] == "__main__"
    assert namespace["__file__"] == "/peer/launcher.py"


def test_the_spawned_workers_reimport_gets_the_driver_namespace(
    peer_driver, fake_vllm_cli,
):
    """The mechanism itself, exercised the way multiprocessing exercises it.

    A spawned vLLM worker re-imports the launching FILE with
    `run_name="__mp_main__"`. Top-level code runs; `main()` and anything under
    `if __name__ == "__main__"` do not. So the driver names must be present in
    the globals that re-import produces -- and the stock CLI must NOT have been
    started by it, or every worker would try to launch a server.

    Calling `main()` directly (as the tests above do) cannot catch this: it
    inspects the already-imported module object rather than the namespace the
    spawn actually builds.
    """
    import runpy

    produced = runpy.run_path(
        gold_headless_peer.__file__, run_name="__mp_main__")
    assert pathlib.Path(produced["capture_source"]()) == peer_driver
    assert "argv" not in fake_vllm_cli


def test_importing_without_the_driver_variable_stays_inert(monkeypatch):
    """The module-level load is gated, so a doc tool or a test that merely
    imports this file does not drag a driver in behind it."""
    import runpy

    monkeypatch.delenv(gold_headless_peer.DRIVER_ENV, raising=False)
    produced = runpy.run_path(
        gold_headless_peer.__file__, run_name="__mp_main__")
    assert "capture_source" not in produced
    assert produced["_DRIVER"] == ""


def test_a_relative_root_override_refuses():
    """A relative root resolves against the peer's working directory, which is
    not the coordinator's; that is how two ranks come to import two trees."""
    import os

    os.environ[gold_headless_peer.ROOT_ENV] = "relative/checkout"
    try:
        with pytest.raises(ValueError, match="absolute"):
            gold_headless_peer.repository_root()
    finally:
        del os.environ[gold_headless_peer.ROOT_ENV]


def test_absolute_peer_root_override_keeps_the_declared_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "other checkout"
    checkout.mkdir()
    marker = checkout / "marker"
    marker.write_bytes(b"declared checkout")
    monkeypatch.setenv(gold_headless_peer.ROOT_ENV, str(checkout))
    assert gold_headless_peer.repository_root() == checkout
    assert list(checkout.iterdir()) == [marker]
    assert marker.read_bytes() == b"declared checkout"
