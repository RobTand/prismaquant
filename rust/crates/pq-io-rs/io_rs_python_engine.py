"""pytest plugin: run the whole session on the Python IO reference.

``PYTHONPATH=rust/crates/pq-io-rs pytest -p io_rs_python_engine ...`` covers
the path hosts without the pinned library take, on a host that has it.
"""
from prismaquant import io_rs

io_rs.library = lambda: None
