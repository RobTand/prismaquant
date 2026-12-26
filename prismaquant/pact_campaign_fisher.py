"""Capture output-channel Fisher weights for a PACT fit population."""
from contextlib import contextmanager, nullcontext

import torch

from .tessera_calibration_forward import ReplicaStop


HEAD_CHUNK = 256
HEAD_PLANE_BYTES = 32 << 20


def _token_chunks(vocab):
    return min(HEAD_CHUNK, max(1, HEAD_PLANE_BYTES // (4 * vocab)))


def host_copy(tensors):
    """Start device copies into pinned host buffers. The returned call waits for their event and gives the buffers."""
    if not tensors[0].is_cuda:
        return lambda: [t.cpu() for t in tensors]
    host = [torch.empty_like(t, device="cpu", pin_memory=True).copy_(t, non_blocking=True) for t in tensors]
    done = torch.cuda.current_stream(tensors[0].device).record_event()

    def ready(_held=tensors):  # The sources live until the copy ends.
        done.synchronize()
        return host
    return ready


def draw_sizes(length, vocab, mask=None, *, whole=False):
    """The rows of each draw of one sequence, in order. ``whole`` gives the native post-head order of ``backward``."""
    step = _token_chunks(vocab)
    if mask is not None and not whole:  # The head pull selects its rows inside each token chunk.
        return [n for n in (int(chunk.sum()) for chunk in mask.split(step)) if n]
    count = length if mask is None else int(mask.sum())
    return [min(step, count - start) for start in range(0, count, step)]


def check_logit_mask(mask, shape, *, allow_empty=False):
    """A slice of a checked draw may select nothing. A whole draw must select a position."""
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != shape:
        raise ValueError("logit_mask must be a bool tensor shaped like the logit positions")
    if not (allow_empty or bool(mask.any())):
        raise ValueError("logit_mask selects no logit position")
    return mask


class OutputFisher:
    def __init__(self):
        self.sums = {}
        self.tokens = 0
        self.routed_counts = {}
        self.provenance = dict(normalization="per_token", route_weight_included=True,
                               unrouted_fallback_units=[], zero_grad_fallback_units=[], floored_zero_rows={})
        self.generator = torch.Generator(device="cpu").manual_seed(1)

    def tap(self, names, output, rows=None, *, groups=None):
        def accumulate(grad):
            if rows is not None:
                grad = grad[rows[0]:rows[1]]
            if groups is not None:
                if grad.size(-2) != groups:
                    raise ValueError(f"grouped Fisher output differs for {names}")
                grad = grad.flatten(-2)
            vector = grad.detach().reshape(-1, grad.shape[-1]).float().square().sum(0)
            for name, part in zip(names, vector.chunk(len(names)), strict=True):
                self.add(name, part)
        output.requires_grad_(True).register_hook(accumulate)

    def add(self, name, part):
        if name in self.sums:
            self.sums[name].add_(part)
        else:
            self.sums[name] = part.clone()

    def commit(self, owner, sequence):
        """The taps of one batch at one decoder layer are complete. The serial sums already hold them."""

    @torch.no_grad()
    def draw_states(self, sequences, vocab):
        """Advance the one draw over each sequence's ``draw_sizes``. Return the state at every sequence boundary.

        A one-sample multinomial takes noise by shape. The probabilities never change the state."""
        states = [self.generator.get_state()]
        uniform = torch.ones(_token_chunks(vocab), vocab)
        for sizes in sequences:
            for rows in sizes:
                torch.multinomial(uniform[:rows], 1, generator=self.generator)
            states.append(self.generator.get_state())
        return states

    @torch.no_grad()
    def _start(self, logits, mask=None):
        """Start one chunk's probabilities toward the CPU. A position outside ``mask`` draws nothing."""
        rows = logits.flatten(0, -2)
        active = None if mask is None else mask.flatten().to(rows.device)
        p = (rows if active is None else rows[active]).float().softmax(-1)
        return active, p, host_copy([p])

    @torch.no_grad()
    def _sample(self, logits, active, p, host):
        if len(p):
            labels = torch.multinomial(host()[0], 1, generator=self.generator).to(p.device)
            p.scatter_add_(1, labels, p.new_full(labels.shape, -1))
            self.tokens += len(labels)
        if active is None:
            return p.view_as(logits)
        out = p.new_zeros(len(active), p.shape[-1])
        out[active] = p
        return out.view_as(logits)

    def _draw(self, rows):
        return self._sample(rows, *self._start(rows))

    @torch.no_grad()
    def cotangent(self, logits, out=None, *, logit_mask=None, allow_empty=False):
        """Sample complete rows in order. Only one probability chunk crosses to the CPU.

        A position outside ``logit_mask`` gets a zero cotangent and draws nothing."""
        rows = logits.flatten(0, -2)
        if logit_mask is not None:
            active = check_logit_mask(logit_mask, logits.shape[:-1], allow_empty=allow_empty).flatten().to(rows.device)
            out = rows.new_zeros(rows.shape, dtype=torch.float32) if out is None else out.view_as(rows).zero_()
            if active.any():
                out[active] = self.cotangent(rows[active]).to(out.dtype)
            return out.view_as(logits)
        step = _token_chunks(rows.shape[-1])
        if out is None:
            if len(rows) <= step:
                return self._draw(rows).view_as(logits)
            out = rows.new_empty(rows.shape, dtype=torch.float32)
        for chunk, dest in zip(rows.split(step), out.split(step), strict=True):
            dest.copy_(self._draw(chunk))
        return out.view_as(logits)

    def pull_head(self, hidden, head, *, reserve=None, logit_mask=None):
        """Give a standalone pull the same cast lifetime as a one-group sweep."""
        cache = getattr(head, "fp32_weight_cache", None)
        with cache(reserve=reserve) if cache else nullcontext():
            return self.pull_head_chunks(hidden, head, logit_mask=logit_mask)

    def pull_head_chunks(self, hidden, head, *, logit_mask=None, allow_empty=False):
        """Pull one token chunk through the native head. Its hook sees the native output dtype."""
        step = _token_chunks(head.out_features)
        if logit_mask is not None:
            check_logit_mask(logit_mask, hidden.shape[:-1], allow_empty=allow_empty)
        gradient = torch.empty_like(hidden)

        def start(at):
            h = hidden[at].detach().requires_grad_(True)
            with torch.enable_grad():
                logits = head(h)
            return at, h, logits, self._start(logits, None if logit_mask is None else logit_mask[at])

        # The next chunk's forward and host copy run while the CPU samples this one. Draws and pulls keep their order.
        chunks = ((slice(row, row + 1), slice(first, first + step))
                  for row in range(len(hidden)) for first in range(0, hidden.shape[1], step))
        ahead = start(at) if (at := next(chunks, None)) else None
        while ahead:
            at, h, logits, draw = ahead
            ahead = start(following) if (following := next(chunks, None)) else None
            gradient[at], = torch.autograd.grad(logits, h, self._sample(logits, *draw))
        return gradient

    def backward(self, logits, sequences, *, logit_mask=None, allow_empty=False):
        """Small models without decoder boundaries use their native post-head operations."""
        rows = logits.reshape(sequences, -1, logits.shape[-1])
        gradient = torch.empty_like(rows)
        masks = [None] * sequences if logit_mask is None else check_logit_mask(
            logit_mask, rows.shape[:-1], allow_empty=allow_empty)
        for row, dest, mask in zip(rows, gradient, masks, strict=True):
            self.cotangent(row, dest, logit_mask=mask, allow_empty=True)
        logits.backward(gradient.reshape_as(logits))

    def record_routes(self, groups, ids, experts):
        counts = torch.bincount(ids.reshape(-1).long(), minlength=experts).tolist()
        for units in groups.values():
            for expert, names in units.items():
                for name in names:
                    self.routed_counts[name] = self.routed_counts.get(name, 0) + counts[expert]

    def finish(self, keys, shapes, tokens):
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"hout_diag capture needs a positive token count, not {tokens!r}")
        silent = {n for n, count in self.routed_counts.items() if count == 0}
        missing = keys.keys() - self.sums.keys() - silent
        if self.tokens != tokens or missing or self.sums.keys() - keys.keys():
            raise ValueError(f"incomplete hout_diag capture: {self.tokens}/{tokens} tokens, missing units {sorted(missing)[:3]}")
        result = {}
        for name, key in sorted(keys.items()):
            if name in silent:
                if name in self.sums and self.sums.pop(name).count_nonzero():
                    raise ValueError(f"{key}: nonzero cotangent for unrouted expert")
                vector = torch.ones(shapes[key][0], dtype=torch.float32)
                self.provenance["unrouted_fallback_units"].append(key)
            else:
                vector = self.sums.pop(name).div_(tokens).cpu()
                if not vector.isfinite().all() or (vector < 0).any():
                    raise ValueError(f"{key}: invalid squared gradient")
                zero = vector == 0
                if zero.all():
                    vector.fill_(1)
                    self.provenance["zero_grad_fallback_units"].append(key)
                elif zero.any():
                    floor = min(float(vector[~zero].min()), 1e-12 * float(vector.max()))
                    if floor < 2**-149:  # Keep a strictly positive floor below the float32 range.
                        vector = vector.double()
                    vector[zero] = floor
                    self.provenance["floored_zero_rows"][key] = int(zero.sum())
            result[key] = vector
        validate_diags(result, shapes)
        return result


class FisherFold:
    """Add the squared rows of N replicas in batch order at each decoder layer: the serial FP32 left fold.

    A waiting batch holds one host vector per visited unit and head chunk. No replica restarts the draw, and none gives
    a partial sum: FP32 addition is not associative.

    With ``window``, at most that many batches of one layer are on the host. A replica that is ahead waits before its
    host copy. Every replica must then cut its sweep alike (``agree``): the oldest batch is never behind a wait."""

    def __init__(self, total, batches, *, window=None, stop=None):
        self.total, self.batches, self.window = total, batches, window or batches
        self.stop = stop or ReplicaStop()
        self.lock, self.waiting, self.done, self.cuts = self.stop.changed, {}, {}, []

    def agree(self, batches, replicas):
        """The one slice length of every replica, in batches: the smallest that any of them can place."""
        with self.lock:
            self.cuts.append(batches)
            self.lock.notify_all()
            self.stop.wait_for(lambda: len(self.cuts) == replicas)
            return min(self.cuts)

    def admit(self, owner, batch):
        with self.lock:
            self.stop.wait_for(lambda: batch < self.done.get(owner, 0) + self.window)

    def put(self, owner, batch, parts):
        with self.lock:
            self.stop.check()
            waiting, done = self.waiting.setdefault(owner, {}), self.done.get(owner, 0)
            if not done <= batch < self.batches or batch in waiting:
                raise ValueError(f"repeated or foreign Fisher batch {batch} at {owner}")
            waiting[batch] = parts
            while done in waiting:
                for name, part in waiting.pop(done):
                    self.total.add(name, part)
                done += 1
            self.done[owner] = done
            self.lock.notify_all()

    def close(self, shards, device, guard=None):
        """Refuse a missing batch, then give the total its integer counts and its sums on the device that divides."""
        short = [owner for owner, done in self.done.items() if done != self.batches]
        if short or not self.done or any(shard.pulled != len(shard.rows) for shard in shards):
            raise ValueError(f"missing Fisher batches at {short[:3]}")
        for shard in shards:
            self.total.tokens += shard.tokens
            for name, count in shard.routed_counts.items():
                self.total.routed_counts[name] = self.total.routed_counts.get(name, 0) + count
        if guard is not None and torch.device(device).type != "cpu":
            from .memory_management import reserve_allocation
            reserve_allocation(guard.check, "Fisher final transfer", device_bytes=sum(t.nbytes for t in self.total.sums.values()))
        self.total.sums = {name: part.to(device) for name, part in self.total.sums.items()}


class FisherShard(OutputFisher):
    """The whole batches of one replica. Each head pull starts at the serial generator state of its first sequence.

    ``batches`` maps a local batch to its global index, ``rows`` a local sequence to its global row."""

    def __init__(self, fold, batches, rows, states):
        super().__init__()
        self.fold, self.batches, self.rows, self.states = fold, batches, rows, states
        self.parts, self.pulled = [], 0

    def add(self, name, part):
        self.parts.append((name, part))

    def commit(self, owner, sequence):
        parts, self.parts = self.parts, []
        self.fold.admit(owner, self.batches[sequence])
        if parts:
            names, vectors = zip(*parts)
            parts = list(zip(names, torch.cat(vectors).cpu().split([len(v) for v in vectors])))  # One host transfer.
        self.fold.put(owner, self.batches[sequence], parts)

    @contextmanager
    def _assigned(self, sequences):
        rows = self.rows[self.pulled:self.pulled + sequences]
        if len(rows) != sequences or rows[-1] - rows[0] != sequences - 1:
            raise ValueError("a Fisher head pull splits an original batch")
        self.generator.set_state(self.states[rows[0]])
        yield
        self.pulled += sequences
        if not torch.equal(self.generator.get_state(), self.states[rows[-1] + 1]):
            raise ValueError("Fisher draw differs from its assigned generator states")

    def pull_head_chunks(self, hidden, head, **masks):
        with self._assigned(len(hidden)):
            return super().pull_head_chunks(hidden, head, **masks)

    def backward(self, logits, sequences, **masks):
        with self._assigned(sequences):
            super().backward(logits, sequences, **masks)


def validate_diags(diags, shapes):
    if diags.keys() != shapes.keys():
        raise ValueError("hout_diags differ from the Hessian unit roster")
    for name, vector in diags.items():
        if (vector.dtype not in (torch.float32, torch.float64) or vector.shape != (shapes[name][0],)
                or not (vector.isfinite() & (vector > 0)).all()):
            raise ValueError(f"{name}: hout_diag must have one finite, strictly positive weight per output row")
