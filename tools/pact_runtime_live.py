"""Measure one local vLLM tensor-parallel worker. Storage keys never leave the process."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from functools import cached_property
import os
from unittest.mock import patch

from prismaquant.pact_campaign_io import require, runtime_reply


class PrefixComplete(Exception):
    """Stop after the measured left operator of one physical boundary."""


class TraceIndex:
    """Locate prefix ends in one captured order, including the last measured operator."""

    def __init__(self, names):
        self.order = list(names)
        self.ends = {name: end for end, name in enumerate(self.order, 1)}
        require(len(self.ends) == len(self.order), "duplicate operator in captured order")

    def prefix(self, stop_after):
        if stop_after is None:
            return self.order
        require(stop_after in self.ends, "operator missing from captured order")
        return self.order[:self.ends[stop_after]]


class LiveProbe:
    embedding = None

    def __init__(self, model, names, manifests, expected_rank_count, scratch, position_channels, embedding=None):
        import torch
        from tessera.serving import telemetry
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        self.rank = get_tensor_model_parallel_rank()
        self.position_channels = position_channels
        require(get_tensor_model_parallel_world_size() == expected_rank_count, "unexpected TP world size")
        self.model, self.stack = model, ExitStack()
        self.variable = {name for name, info in manifests.items() if not info["fixed"]}
        self.prefixes, self.live, self.inputs = {}, {}, {}
        self.handles, self.outputs = {}, {}
        self.counts = Counter()
        self.mode = None
        self.graph_events = []
        self.torch = torch
        named = dict(model.named_modules())
        for name, runtime in names.items():
            candidates = (runtime + ".routed_experts", runtime) if "source_layout" in manifests[name] else (runtime,)
            module = next((named[k] for k in candidates if k in named and
                           callable(getattr(getattr(named[k], "quant_method", None), "resident_tensors", None))), None)
            require(module is not None and id(module) not in self.prefixes, f"missing or repeated CUDA owner {runtime}")
            self.prefixes[id(module)], self.live[name] = name, module
        if embedding is not None:
            require(embedding in named and id(named[embedding]) not in self.prefixes,
                    f"missing or repeated embedding owner {embedding}")
            self.embedding = named[embedding]
        self.head = {name for name, module in self.live.items() if isinstance(module, ParallelLMHead)}
        try:
            for name, module in self.live.items():
                method = module.quant_method
                self.stack.enter_context(patch.object(method, "apply", self.wrap(name, module, method.apply)))
            original_forward = model.forward
            def forward(*args, **kwargs):
                try:
                    result = original_forward(*args, **kwargs)
                except PrefixComplete:
                    require(self.stop_after is not None, "unexpected prefix cut")
                    return self.full_output
                if self.mode == "capture":
                    self.full_output = result
                return result

            self.stack.enter_context(patch.object(model, "forward", forward))
            self.stack.enter_context(model.register_forward_pre_hook(self.before))
            self.stack.enter_context(model.register_forward_hook(self.after, with_kwargs=True))
            tracer = telemetry.start_route_trace(str(Path(scratch) / f"route-rank-{self.rank}.json"))
            self.stack.callback(telemetry.stop_route_trace)
            original = tracer.count
            def count(layer, record):
                original(layer, record)
                self.record_dispatch(layer, record)
            self.stack.enter_context(patch.object(tracer, "count", count))
            cuda_graph = getattr(torch.cuda, "CUDAGraph", None)
            if cuda_graph is not None and callable(getattr(cuda_graph, "replay", None)):
                original_replay = cuda_graph.replay
                def replay(graph, *args, **kwargs):
                    if self.mode == "graph_whole":
                        start = self.event()
                        result = original_replay(graph, *args, **kwargs)
                        end = self.event()
                        self.graph_events.append((start, end))
                        return result
                    if self.mode:
                        self.graph_events.append((None, None))
                    return original_replay(graph, *args, **kwargs)
                self.stack.enter_context(patch.object(cuda_graph, "replay", replay))
        except BaseException:
            self.stack.close()
            raise

    def record_dispatch(self, layer, record):
        if self.mode and self.mode != "graph_whole" and not self.cut:
            if (layer is self.embedding and record["kind"] == "embedding_gather"
                    and record["state"] == "served" and record["reason"] is None):
                self.gathers += 1  # The censused embedding owner dispatches its gather. No block operator owns this record.
                return
            name = self.prefixes.get(id(layer))
            if not name or record["state"] != "served" or record["reason"] is not None:
                self.unmatched += 1
                return
            self.counts[name] += 1
            self.records[name] = dict(record)

    def event(self):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def wrap(self, name, owner, original):
        from inspect import signature
        parameters = signature(original)
        def run(layer, x, *args, **kwargs):
            if not self.mode or self.cut or self.mode == "graph_whole":
                return original(layer, x, *args, **kwargs)
            require(layer is owner and name not in self.handles, f"duplicate native invocation at {name}")
            operands = (layer, x, *args)
            if name in self.routes or self.mode == "capture":
                call = parameters.bind(*operands, **kwargs)
                if name in self.routes:
                    for key, wanted in zip(("topk_ids", "topk_weights"), self.routes[name], strict=True):
                        actual = call.arguments[key]
                        require(wanted.shape == actual.shape, "route shape differs")
                        call.arguments[key] = wanted.to(actual)
                if self.mode == "capture":
                    def capture(value):
                        return value.detach().clone() if self.torch.is_tensor(value) else value
                    self.inputs[name] = (original, tuple(map(capture, call.args)),
                                         {k:capture(v) for k,v in call.kwargs.items()})
                operands, kwargs = call.args, call.kwargs
            start = self.event() if self.mode in ("joined", "left") else None
            out = original(*operands, **kwargs)
            end = self.event() if start is not None else None
            self.handles[name] = (start, end) if start is not None else None
            if self.mode == "capture":
                self.outputs[name] = out.detach().clone()
            if name == self.stop_after:
                self.end, self.cut = end, True
                raise PrefixComplete
            if self.hidden is not None and self.handles.keys() == self.live.keys():
                self.end = end if end is not None else self.event()
            return out
        return run

    def begin(self, mode, prompts, routes=None, stop_after=None):
        self.mode, self.prompts, self.stop_after = mode, prompts, stop_after
        self.cut = False
        if routes is not None:  # A phase uploads its static routes once. Later forwards of the phase omit them.
            self.routes = {k: tuple(self.torch.as_tensor(x, device="cuda") for x in v) for k,v in routes.items()}
        if mode == "capture":
            self.inputs.clear()
            self.outputs.clear()
        self.handles, self.records = {}, {}
        self.graph_events = []
        self.counts.clear()
        self.unmatched = self.gathers = 0
        self.hidden = None

    def before(self, model, args):
        if self.mode and self.mode != "graph_whole":
            self.start = self.event()

    def after(self, model, args, kwargs, hidden):
        if not self.mode or self.mode == "graph_whole":
            return
        if not self.cut and self.handles.keys() == self.live.keys():
            self.end = self.event()
        ids = kwargs.get("input_ids", args[0] if args else None)
        pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
        positions = [i for seq in self.prompts for i in range(len(seq))]
        expected = positions if self.position_channels == 1 else [positions] * self.position_channels
        require(self.hidden is None and ids.flatten().tolist() == [i for seq in self.prompts for i in seq]
                and pos.tolist() == expected,
                "vLLM split or changed the requested forward")
        self.hidden = hidden.detach() if self.mode == "logits" else True

    def finish(self):
        mode = self.mode
        self.mode = None
        self.torch.cuda.synchronize()
        if mode == "graph_whole":
            require(len(self.graph_events) == 1,
                    f"compiled decode step expected 1 CUDA graph replay, observed {len(self.graph_events)}")
            start, end = self.graph_events[0]
            return dict(rank=self.rank, whole=start.elapsed_time(end), graph_replays=1)
        require(not self.graph_events, "unexpected CUDA graph replay during eager probe step")
        expected = self.live
        if self.stop_after is not None:
            expected = self.trace_index.prefix(self.stop_after)
            require(list(self.handles) == expected, "cut prefix differs from the captured order")
        require(self.hidden is not None, "missing measured forward")
        self.check_dispatches(expected, gathers=int(self.embedding is not None))
        if mode == "capture":
            self.trace_index = TraceIndex(self.inputs)
        order = [k for k in self.handles if k in self.variable]
        timed = [k for k in order if self.handles[k] is not None]
        isolated = {k: self.handles[k][0].elapsed_time(self.handles[k][1]) for k in timed}
        joined = {r: self.handles[l][0].elapsed_time(self.handles[r][1]) for l,r in zip(timed, timed[1:])}
        return dict(rank=self.rank, whole=self.start.elapsed_time(self.end), order=order, elapsed=isolated, joined=joined, records=self.records)

    def check_dispatches(self, expected, gathers=0):
        # A measured forward gathers its input embedding one time. The head projection gathers nothing.
        require(set(self.handles) == set(expected) and self.unmatched == 0 and self.gathers == gathers
                and self.counts == Counter(dict.fromkeys(expected, 1)),
                "native dispatch census differs from the measured call")

    def score_logits(self, hidden):
        self.begin("head_logits", (), {})
        try:
            logits = self.model.compute_logits(hidden)
        finally:
            self.mode = None
        self.check_dispatches(self.head)
        require(not self.graph_events, "unexpected CUDA graph replay during compute_logits")
        return logits, dict(records=self.records, fallback_dispatches=self.unmatched)

    @cached_property
    def isolated_cpu_masks(self):
        return set()

    def isolate(self, order, cycles):
        self.isolated_cpu_masks.add(tuple(sorted(os.sched_getaffinity(0))))
        self.torch.cuda.synchronize()
        events, same = {}, []
        for name in order:
            method, args, kwargs = self.inputs[name]
            self.torch.cuda._sleep(cycles)
            start = self.event()
            out, ref = method(*args, **kwargs), self.outputs[name]
            events[name] = start, self.event()
            require(out.dtype == ref.dtype and out.shape == ref.shape, f"isolated output differs at {name}")
            same.append((out == ref).all())  # Value equality on the device: NaN differs and -0.0 equals 0.0.
        self.torch.cuda.synchronize()
        self.isolated_cpu_masks.add(tuple(sorted(os.sched_getaffinity(0))))
        for name, ok in zip(order, self.torch.stack(same).tolist() if same else ()):
            require(ok, f"isolated output differs at {name}")
        return {name: a.elapsed_time(b) for name,(a,b) in events.items()}

    def extensions(self, patterns):
        """Hash each mapped Tessera kernel from the worker that issued its launch."""
        from fnmatch import fnmatchcase
        from prismaquant.digests import file_digest_sha256hex
        import os
        found = {}
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(None, 5)
            if len(fields) != 6 or "x" not in fields[1]:
                continue
            path = Path(fields[5].removesuffix(" (deleted)"))
            if not any(fnmatchcase(path.name, pattern) for pattern in patterns):
                continue
            require(fields[5] == str(path), f"mapped Tessera extension was deleted: {path}")
            with path.open("rb") as handle:
                st = os.fstat(handle.fileno())
                device = tuple(int(n, 16) for n in fields[3].split(":"))
                require((os.major(st.st_dev), os.minor(st.st_dev)) == device and st.st_ino == int(fields[4]),
                        f"mapped Tessera extension changed: {path}")
                digest = file_digest_sha256hex(handle)
            require(found.setdefault(path.name, digest) == digest, "different builds of one mapped extension")
        require(found, "no mapped Tessera kernel")
        return found

    def inventory(self, labels):
        by_storage = {}
        fixed = set()
        stock = "stock" if self.rank == 0 else f"rank{self.rank}/stock"
        def add(op, name, tensor, value):
            if value.is_cuda and (size := value.untyped_storage().nbytes()):
                key = (value.device, value.untyped_storage().data_ptr())
                row = by_storage.setdefault(key, dict(rank=self.rank, backing=f"storage-{len(by_storage)}",
                                                        byte_count=size, owners=[]))
                row["owners"].append(dict(operator=op,module=name,tensor=tensor))
                if op == stock:
                    fixed.add(name)
        for name, mod in self.live.items():
            for tensor, value in mod.quant_method.resident_tensors(mod):
                add(labels[name], name, tensor.removeprefix("tessera_native.") if tensor.startswith("tessera_native.decoded.") else tensor, value)
        for native, mod in self.model.named_modules():
            name = self.prefixes.get(id(mod), native or "<root>")
            op = labels.get(name, stock)
            for kind, items in (("parameter", mod.named_parameters),("buffer", mod.named_buffers)):
                for tensor, value in items(recurse=False, remove_duplicate=False):
                    add(op,name,f"{kind}.{tensor}",value)
        from prismaquant.pact_cpu_placement import placement_evidence
        return dict(rank=self.rank, isolated_cpu_placement=placement_evidence(self.isolated_cpu_masks),
                    backings=list(by_storage.values()), fixed_modules=sorted(fixed),
                    resident_cuda_bytes=sum(row["byte_count"] for row in by_storage.values()))


def live_probe_worker(model, request):
    from vllm.distributed import get_tensor_model_parallel_rank
    return runtime_reply(dict(request, rank=get_tensor_model_parallel_rank()),
                         lambda: worker_action(model, request["action"], request["args"]))


def worker_action(model, action, args):
    if action == "open":
        model._prismaquant_pact_probe = LiveProbe(model, **args)
        return model._prismaquant_pact_probe.rank
    probe = model._prismaquant_pact_probe
    if action == "close":
        probe.stack.close()
        del model._prismaquant_pact_probe
    elif action == "inventory":
        return probe.inventory(args["labels"][probe.rank])
    elif action == "logits":
        from prismaquant.pact_campaign_gold import score_window
        return score_window(probe, **args)
    else:
        return getattr(probe, action)(**args)
