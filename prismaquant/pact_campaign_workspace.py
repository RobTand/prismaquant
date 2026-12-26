"""Plan resident Stage 1 waves against the capture guard's CPU, CUDA and host limits."""
from collections import defaultdict
from functools import cache
from typing import NamedTuple

from .urtq_spec import QUANT_FORMAT as URTQ_FORMAT, urtq_linear_bytes
from .pqx_spec import MAX_SAFETENSORS_HEADER_BYTES, ExtendedEncodeDescriptor, trellis_linear_bytes
from .memory_management import reserve_allocation
from .pact_campaign_io import wire_roles
from .pact_campaign_wire import STAGE1_TILE_ELEMENTS, STAGE1_WIRE_READ_AHEAD, health_tile_rows


class Stage1Space(NamedTuple):
    renders: int = 0
    host: int = 0
    decode: int = 0
    score: int = 0
    score_host: int = 0

    def beside(self, device, host):
        """Charge a concurrent source read once, during both decode and scoring."""
        if not (device or host):
            return self
        return self._replace(host=self.host + host, decode=self.decode + device,
                             score=self.score + device if self.score else 0, score_host=self.score_host + host)

    def check(self, callback):
        decode = reserve_allocation(callback, "Stage 1 wire decode", cpu_bytes=self.host,
                                    device_bytes=self.renders + self.decode)
        return decode and (not self.score or reserve_allocation(callback, "Stage 1 scoring workspace",
                               cpu_bytes=self.score_host, device_bytes=self.renders + self.score))


#: Live FP64 tensors at the peak of ``pact_scale_projection.project_scales`` (Stage 1b): K x K are the metric H, the
#: product D and its symmetrized copy, the Schur complement with its row and column selections, the cross term and the
#: Cholesky factor; N x K are W, W_hat, dW, P = dW H, Q = W_hat H, the Fisher-weighted W_hat and two transients.
FOLD_KK_TENSORS, FOLD_NK_TENSORS = 8, 8
#: A native PQX leaf renders through its stock quantizer: the FP32 upcast, the scaled codes and the FP32 dequantized
#: result live together before the cast back to the source dtype.
NATIVE_RENDER_FP32_COPIES = 3


def fold_workspace_bytes(out_features, in_features):
    """Bytes of the Stage 1b projection temporaries of one ``[N, K]`` weight."""
    return 8 * (FOLD_KK_TENSORS * in_features ** 2 + FOLD_NK_TENSORS * out_features * in_features)


def stage1_space(weights, records, *, cuda, sigma_bytes, graph_bytes, gpu_unpack=True, lookup=False, sequence_rows=None,
                 fold=False, entry_bytes=None):
    """Charge source hashing and one producer role decode at a time.

    ``sequence_rows`` (a ``pact_b2_rows.B2Rows``) adds the rows each key retains for the whole draw to the render bytes
    and the tiled scale-row scratch (two FP32 tiles) to the scoring workspace. A weight without a producer record is a
    native PQX leaf: no file, its stock quantizer's FP32 work. ``fold`` adds the Stage 1b projection temporaries, which
    live after the encoder render is decoded and before its fold is rendered."""
    host = decode = score = wires = health = capture = 0
    for name, w in weights.items():
        rows, cols = w.shape
        size = (entry_bytes or {}).get(name, 0)
        # Current entry, the next pinned read, its byte stream and deserialized tensors.
        capture = max(capture, 4 * size)
        # One device Gram, seven FP32 row tiles and the per-row reductions and masks.
        tile = health_tile_rows(rows, cols, bool(size)) * cols
        health = max(health, (4 * cols**2 if size else 0) + 28 * tile + 128 * rows)
        host = max(host, w.nbytes * (1 if w.is_contiguous() else 2) if cuda else 0)
        if fold:
            decode = max(decode, fold_workspace_bytes(*w.shape))
        record = records.get(name)
        if record is None:
            decode = max(decode, NATIVE_RENDER_FP32_COPIES * 4 * w.numel())
            if graph_bytes:
                tile = min(w.numel(), max(w.shape[1], STAGE1_TILE_ELEMENTS))
                score = max(score, graph_bytes if lookup else graph_bytes + 32 * tile)
            continue
        parts = wire_roles(record)
        if "cache_key" in record:
            key = record["cache_key"]
            if key.get("quant_format") == URTQ_FORMAT:
                layout = urtq_linear_bytes(*reversed(w.shape), key["rate"], has_bias=True)
                # The FP32 reference render holds int64 windows, hashes and byte sums (4 x 8 bytes per weight),
                # the FP16 codewords and their layout copy (2 x 2) and the FP32 product and transpose (2 x 4).
                workspace = 44 * layout.in_pad * layout.out_pad
            else:
                fields = ("rate", "quant_format", "period16_mask", "rotation", "scale_dtype")
                desc = ExtendedEncodeDescriptor.from_params(**{k: key[k] for k in fields if k in key})
                layout = trellis_linear_bytes(*reversed(w.shape), desc.tile_words, has_bias=True)
                workspace = 10 * layout.in_pad * layout.out_pad  # Hadamard uses two FP32 tiles.
            # One prefetched entry, the current load and its byte copies.
            host = max(host, 4 * record.get("size", layout.disk_bytes + 8 + MAX_SAFETENSORS_HEADER_BYTES))
            decode = max(decode, layout.resident_bytes + workspace)
            parts = ()
        wires += sum(part["blob_bytes"] for part in parts)
        for part in parts:
            identity = part["identity"]
            rows = identity.get("dense_slice", {}).get("source_rows", w.shape[0])
            elements = rows * w.shape[1]
            recipe = identity.get("recipe", {})
            # A WINDOW parse holds byte body words, scales and three packed plane buffers.
            # Replay widens bits, states and shifts to int64. Limit that work to a row tile.
            # The producer writes release-free units. K2 cuts must contain whole row pairs.
            window = recipe.get("body") == "window"
            tile = min(elements, max(2 * w.shape[1], STAGE1_TILE_ELEMENTS)) if window else elements
            scratch = (6 * elements + 40 * tile if window else 96 * elements)
            scratch += 12 << recipe.get("window_bits", 0)
            # parse() copies the plane region. The reader slices its planes and stages a bytearray.
            staging = 4 * part["blob_bytes"]
            if window:
                arity = 2 if recipe.get("grid") == "E2M1x2" else 1
                bits = (recipe["q256"] * arity + 255) // 256
                if not cuda or not gpu_unpack or bits > 8:
                    # unpackbits expands the whole packed body. _from_bits widens
                    # only one column at a time for fields wider than one byte.
                    steps = rows // arity
                    staging += steps * (w.shape[1] * (bits + (4 if bits > 8 else 1)) + 16 * bits + 8)
            host = max(host, staging)
            decode = max(decode, scratch + (w.nbytes if len(parts) > 1 else 0))
        if graph_bytes:
            tile = min(w.numel(), max(w.shape[1], STAGE1_TILE_ELEMENTS))
            score = max(score, graph_bytes if lookup else graph_bytes + 32 * tile)
    host += min(STAGE1_WIRE_READ_AHEAD, wires)  # Verified wires waiting for the decode.
    # Health runs after all producer reads and decoder temporaries have drained.
    host, decode = max(host, capture), max(decode, health)
    if cuda:
        host += sigma_bytes
    else:
        decode += host + sigma_bytes
        host = 0
    # A trellis render is the FP32 decode (dW is scored in FP32), whatever the source dtype.
    renders = sum(4 * w.numel() if "cache_key" in records.get(name, {}) else w.nbytes for name, w in weights.items())
    if sequence_rows is not None:
        renders += sum(sequence_rows.retained_bytes(w.shape[0]) for w in weights.values())
        score += 8 * STAGE1_TILE_ELEMENTS
    # A variable wave retains all its renders through the check and the score.
    if graph_bytes:
        score = max(score, health if cuda else health + capture)
    return Stage1Space(renders, host, decode, score, capture if graph_bytes and cuda else 0)


def stage1_waves(spaces, guard, *, single=False):
    """Try one wave first. Find the fewest bins if the full roster exceeds a limit."""
    fits = guard.reservation_probe()
    total = sum(item.renders for item in spaces.values())
    upper = total + max(max(s.score, s.decode) for s in spaces.values())

    @cache
    def capacity(host):
        """Largest simultaneous device request after charging these CPU bytes."""
        low, high = -1, upper
        while low < high:
            mid = (low + high + 1) // 2
            if reserve_allocation(fits, "Stage 1 wave planning", cpu_bytes=host, device_bytes=mid):
                low = mid
            else:
                high = mid - 1
        return low

    score_host = max(s.score_host for s in spaces.values())
    max_payload = capacity(score_host) - min(s.score for s in spaces.values())
    groups = defaultdict(list)
    for key, item in spaces.items():
        # For a decode to fit, cumulative render bytes must finish by this
        # limit. Earliest limit first is feasible whenever any order is.
        deadline = min(max_payload, capacity(item.host) - item.decode)
        score_limit = capacity(score_host) - item.score
        if item.renders > min(deadline, score_limit):
            if single:
                return []
            item.check(guard.check)  # Publish the live guard's indivisible refusal.
            return stage1_waves(spaces, guard)  # A reclaimer made room. Read it again.
        groups[item.renders, deadline, score_limit].append(key)
    groups = sorted(groups.items(), key=lambda pair: (pair[0][1], -pair[0][0], pair[0][2]))
    def greedy(count=0):
        bins = [[] for _ in range(count)]
        loads = [(0, max_payload)] * count
        for (size, deadline, limit), keys in groups:
            for key in keys:
                order = range(len(loads))
                if count:
                    order = sorted(order, key=lambda i: loads[i][0])
                for i in order:
                    resident, ceiling = loads[i]
                    if resident + size <= min(ceiling, limit, deadline):
                        loads[i] = resident + size, min(ceiling, limit)
                        bins[i].append(key)
                        break
                else:
                    if count:
                        return None
                    bins.append([key])
                    loads.append((size, limit))
        return bins

    # Volume proves optimality when first-fit reaches the lower bound.
    # Otherwise search smaller bin counts, grouping equal requests and bin states.
    bins = greedy()
    if len(bins) == 1:
        return bins
    if single:
        return []
    for count in range(max(2, (total + max_payload - 1) // max_payload), len(bins)):
        trial = [[] for _ in range(count)]
        loads = [(0, max_payload)] * count

        def place(group, remaining, start):
            (size, deadline, limit), keys = groups[group]
            if sum(ceiling for _, ceiling in loads) < total:
                return False
            if size and sum(max(0, min(ceiling, limit, deadline) - resident) // size
                            for resident, ceiling in loads[start:]) < remaining:
                return False
            visited = set()
            for i in range(start, count):
                prior = loads[i]
                if prior in visited:
                    continue
                visited.add(prior)
                resident, ceiling = prior
                room = min(ceiling, limit, deadline) - resident
                if room < 0:
                    continue
                # Splitting zero-byte items can only lower more bin ceilings.
                choices = range(min(remaining, room // size), 0, -1) if size else (remaining,)
                for n in choices:
                    loads[i] = resident + n * size, min(ceiling, limit)
                    trial[i].extend(keys[remaining - n:remaining])
                    if n == remaining:
                        if group + 1 == len(groups) or place(group + 1, len(groups[group + 1][1]), 0):
                            return True
                    elif place(group, remaining - n, i + 1):
                        return True
                    del trial[i][-n:]
                    loads[i] = prior
            return False

        if place(0, len(groups[0][1]), 0):
            bins = trial
            break
    # Distribute renders across the minimum number of waves to leave headroom
    # for allocator state retained after each decode. Keep a known feasible packing.
    return greedy(len(bins)) or bins


def reserve_stage1_wave(check, wave, spaces):
    # A later decode with larger host and device requests covers both checks.
    requests = []
    resident = score = 0
    for key in wave:
        item = spaces[key]
        resident += item.renders
        requests.append((item.host, resident + item.decode))
        score = max(score, item.score)
    requests.append((max(spaces[key].score_host for key in wave), resident + score))
    peak = -1
    for host, device in sorted(requests, reverse=True):
        if device > peak:
            if not reserve_allocation(check, "Stage 1 renders and workspace", cpu_bytes=host, device_bytes=device):
                return False
            peak = device
    return True
