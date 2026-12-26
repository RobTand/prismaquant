"""Extracted fixtures from tests/test_capture_layer_chain.py (auto-split to avoid test-to-test imports)."""

import json
from pathlib import Path
import torch
import importlib.metadata
from prismaquant import capture_layer_chain as chain
from prismaquant.streamed_boundary_artifacts import LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA
from prismaquant.streaming_model import _SELECTED_INITIALIZATION_SCHEMA, _initialization_digest, merge_selected_initialization_witnesses, validate_streaming_selected_initialization_witness


def _witness(layers, total, *, head_shape=(4,)):
    """A valid selected witness over a two-record head and one record per layer."""
    state = {"model.embed.weight": {"shape": list(head_shape), "dtype": "torch.bfloat16",
                                    "kind": "checkpoint"},
             "model.norm.weight": {"shape": [4], "dtype": "torch.bfloat16", "kind": "checkpoint"}}
    for layer in layers:
        state[f"model.layers.{layer}.w"] = {"shape": [4, 4], "dtype": "torch.bfloat16",
                                            "kind": "checkpoint"}
    return validate_streaming_selected_initialization_witness({
        "schema": _SELECTED_INITIALIZATION_SCHEMA, "scope": "streamed_text_source_selected",
        "status": "completed", "model_class": "fixture.LM",
        # The capture contract binds the witness to the running transformers.
        "transformers_version": importlib.metadata.version("transformers"),
        "dtype": "torch.bfloat16", "layers_prefix": "model.layers.", "total_model_layers": total,
        "observed_layers": sorted(layers), "head_state_names": sorted(
            ["model.embed.weight", "model.norm.weight"]),
        "state": state, "persistent_tensors": len(state), "derived_buffers": 0,
        "state_sha256": _initialization_digest(state), "source_map_sha256": "0" * 64})


def _boundary_policy(path):
    return {"schema": LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, "capture_order": "layer_major",
            "directory": str(path), "max_resident_bytes": 1 << 20,
            "max_auxiliary_bytes": 1 << 20, "max_artifact_bytes": 1 << 24, "prefetch_batches": 1}


class _Chain:
    """A two-layer capture over the ``capture`` fixture's units: ``a`` in layer 0, ``b`` in 1."""

    UNITS = {(0, 1): ["a"], (1, 2): ["b"]}

    def __init__(self, tmp_path, *, dtype=torch.bfloat16, n_batches=2, root=None,
                 prepare=True):
        from prismaquant import calibration_capture_cache as cache
        self.cache = cache
        self.source = tmp_path / "source"
        self.source.mkdir()
        (self.source / "config.json").write_text("{}")
        (self.source / "model.safetensors").write_bytes(b"capture chain source fixture")
        self.witnesses = {(0, 1): _witness([0], 2), (1, 2): _witness([1], 2)}
        contract = merge_selected_initialization_witnesses(self.witnesses.values())
        runtime = dict(torch=torch.__version__, cuda=torch.version.cuda,
                       transformers=importlib.metadata.version("transformers"))
        census = dict(model=str(self.source), counts={"a": 5, "b": 7},
                      max_abs={"a": 4.0, "b": 8.0}, unit_shapes={"a": [3, 2], "b": [3, 2]},
                      layer_stride=1, anchor_groups={"u:a": ["a"], "u:b": ["b"]},
                      model_load_contract=contract, attention_implementation="eager",
                      capture_runtime=runtime)
        self.census = tmp_path / "census.json"
        self.census.write_text(json.dumps(census))
        self.counts, self.maxima = census["counts"], census["max_abs"]
        self.acts = {"a": torch.tensor([[1., 2.], [3., 4.]]), "b": torch.ones(2, 2)}
        self.hessians = {"a": torch.eye(2) * 13, "b": torch.eye(2) * 25}
        self.contract = contract
        self.root = tmp_path / "capture" if root is None else Path(root)
        self.boundaries = tmp_path / "boundaries"
        self.mono = tmp_path / "monolith"
        self.n_batches = n_batches
        torch.manual_seed(1885)
        self.hidden = [torch.randn(1, 3, 4).to(dtype) for _ in range(n_batches)]
        self.received = {}
        if prepare:
            self.prepare()

    def prepare(self):
        # The prep seals the traversal identity and reads no payload (PQ #1896).
        with self.cache.record_capture_source(self.census, model=self.source) as source:
            self.prep = chain.prepare(self.root, census_path=self.census, ranges=[(0, 1), (1, 2)],
                n_batches=self.n_batches, boundary_storage=_boundary_policy(self.boundaries),
                identity=lambda: self.identity(source))["document"]
        return self.prep

    def identity(self, source_authentication=None):
        return self.cache.capture_identity(self.census, calibration={"fit_ids_sha256": "draw"},
            max_act_rows=2, model_load_contract=self.contract, attention_implementation="eager",
            source_authentication=source_authentication)

    def quantum(self, layers, *, fail=False):
        owner = chain.authenticate_quantum_source(self.root, census_path=self.census,
                                                  model=self.source)
        with owner:
            quantum = chain.ChainQuantum(self.root, layers, num_layers=2,
                                         source_authentication=owner)
            identity = self.identity(owner)
            identity = quantum.require_identity(identity, n_batches=self.n_batches)
            writer = self.cache.CaptureWriter(self.root, census_path=self.census, identity=identity)
            units = self.UNITS[layers]
            with quantum.owner():
                frontier = quantum.frontier()
                if frontier is not None:
                    self.received[layers] = list(frontier.hidden_batches())
                consume = quantum.boundary_consumer()
                for index, hidden in enumerate(self.hidden if consume is not None else ()):
                    consume(index, hidden)
                writer.write(acts={u: self.acts[u] for u in units},
                             hessians={u: self.hessians[u] for u in units},
                             counts={u: self.counts[u] for u in units},
                             maxima={u: self.maxima[u] for u in units})
                if fail:
                    raise RuntimeError("fixture quantum failure")
                return quantum.complete(witness=self.witnesses[layers],
                                        verified=writer.verify_entries(units))

    def monolith(self):
        return self.cache.publish_capture(self.mono, census_path=self.census,
            identity=self.identity(), acts=self.acts, hessians=self.hessians,
            counts=self.counts, maxima=self.maxima)

    def reseal(self, path, field, change):
        document = json.loads(Path(path).read_text())
        change(document)
        body = {key: value for key, value in document.items() if key != field}
        document[field] = chain.canonical_json_sha256(body, where="fixture")
        Path(path).write_text(json.dumps(document))

    def boundary_files(self):
        fragment = json.loads(chain.fragment_path(self.root, 0, 1).read_text())
        return [Path(record["path"]) for record in fragment["boundary"]]
