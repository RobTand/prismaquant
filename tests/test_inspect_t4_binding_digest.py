"""Check the T4 binding inspection journal lookup."""

from pathlib import Path
from types import SimpleNamespace

from tools import inspect_t4_binding


def test_t4_binding_opens_the_original_keyed_journal(monkeypatch, capsys):
    qname = "model.language_model.layers.10.mlp.experts.0.down_proj"
    native_cell = SimpleNamespace(
        metadata={"verified_cells": {(qname, "f"): {"qualified": True}}},
        activation_max_abs={qname: 2}, activation_scales={qname: 1})
    records = {b"production.pkl": native_cell, b"journal.pkl": {"payload": b"unit"},
               b"unit": {"wire_records": {"f": {"identity": "old"}}}}
    monkeypatch.setattr(inspect_t4_binding, "pickle", SimpleNamespace(loads=records.__getitem__))
    paths = []

    def read(path):
        paths.append(path.name)
        return b"production.pkl" if path.name == "production.pkl" else b"journal.pkl"

    monkeypatch.setattr(Path, "read_bytes", read)
    inspect_t4_binding.main()
    assert paths == [
        "production.pkl", "f250e462797b58479633db47ac23caf87b77289e6814b536643681b38646182f.pkl"
    ]
    assert capsys.readouterr().out.splitlines()[-1] == 'oldidentity f "old"'
