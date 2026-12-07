"""pytest plugin: run the whole session as a host without the pinned library does.

``PYTHONPATH=rust/crates/pq-io-rs pytest -p io_rs_python_engine ...`` hides
``io_rs.PINS``'s file, so the Python reference runs; a configuration set in
the environment is still loaded and checked.
"""
from prismaquant import io_rs

io_rs._io_rs_pinned = lambda: None
