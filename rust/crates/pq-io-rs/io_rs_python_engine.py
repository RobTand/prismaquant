"""pytest plugin: run the whole session on the Python reference, as io_rs.library() is None.

``PYTHONPATH=rust/crates/pq-io-rs pytest -p io_rs_python_engine ...`` hides the engine that
``rust_engines.locate_engine`` would find, so the Python reference runs; a configuration set in
the environment is still loaded and checked. tests/test_io_rs.py compares both engines itself,
so it does not run under this plugin.
"""
import os

from prismaquant import io_rs

_named = io_rs.library
io_rs.library = lambda: _named() if io_rs.LIB_ENV in os.environ or io_rs.SHA_ENV in os.environ else None
