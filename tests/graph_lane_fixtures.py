"""Synthetic graph verification for shipcard tests."""
import pytest

from prismaquant import lane_spec


def bind_graph_verifier(monkeypatch, verify):
    original = lane_spec.single_lane_hook
    monkeypatch.setattr(lane_spec, "single_lane_hook", lambda name:
                        verify if name == "graph_equality_verify" else original(name))


@pytest.fixture
def synthetic_graph_lane(monkeypatch):
    bind_graph_verifier(monkeypatch, lambda receipt, scope: None)
