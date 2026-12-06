"""Plan resident Stage 1 waves against the capture guard's CPU, CUDA and host limits."""
from collections import defaultdict
from typing import NamedTuple

from .memory_management import reserve_allocation
from .pact_campaign_io import wire_roles
from .pact_campaign_wire import STAGE1_TILE_ELEMENTS


class Stage1Space(NamedTuple):
    renders: int = 0
    host: int = 0
    decode: int = 0
    score: int = 0

    def check(self, callback, resident=0, score=0):
        decode = reserve_allocation(callback, "Stage 1 wire decode", cpu_bytes=self.host,
                                    device_bytes=resident + self.renders + self.decode)
        return decode and (not self.score or reserve_allocation(callback, "Stage 1 scoring workspace",
                               device_bytes=resident + self.renders + max(self.score, score)))


def stage1_space(weights, records, *, cuda, sigma_bytes, graph_bytes, gpu_unpack=True):
    """Charge source hashing and one producer role decode at a time."""
    host = decode = score = 0
    for name, w in weights.items():
        host = max(host, w.nbytes * (1 if w.is_contiguous() else 2) if cuda else 0)
        parts = wire_roles(records[name])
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
            score = max(score, graph_bytes + 32 * tile)
    if cuda:
        host += sigma_bytes
    else:
        decode += host + sigma_bytes
        host = 0
    return Stage1Space(sum(w.nbytes for w in weights.values()), host, decode, score)


def stage1_waves(spaces, guard):
    """Try one wave first. Find the fewest bins if the full roster exceeds a limit."""
    fits = guard.reservation_probe()
    # Pack large renders first. For equal renders, retire the largest scratch first.
    ordered = sorted(spaces, key=lambda k: (spaces[k].renders, spaces[k].host + spaces[k].decode, spaces[k].decode, spaces[k].score), reverse=True)
    bins, usage = [], []
    for key in ordered:
        item = spaces[key]
        for i, (resident, score) in enumerate(usage):
            if item.check(fits, resident, score):
                usage[i] = resident + item.renders, max(score, item.score)
                bins[i].append(key)
                break
        else:
            if not item.check(fits):
                item.check(guard.check)  # Publish the live guard's indivisible refusal.
            bins.append([key])
            usage.append((item.renders, item.score))

    # All items fit one wave exactly when first-fit opens only one bin.
    # Volume and the cheapest scoring workspace bound the number from below.
    total = sum(item.renders for item in spaces.values())
    floor = min(item.score for item in spaces.values())
    for count in range(2, len(bins)):
        if not reserve_allocation(fits, "Stage 1 scoring workspace", device_bytes=(total + count - 1) // count + floor):
            continue
        # Place identical requests together and skip interchangeable bin states.
        groups = defaultdict(list)
        for key in ordered:
            groups[spaces[key]].append(key)
        groups = list(groups.items())
        trial = [[] for _ in range(count)]
        loads = [(0, 0)] * count

        def place(group, remaining, start):
            item, keys = groups[group]
            visited = set()
            for i in range(start, count):
                prior = loads[i]
                if prior in visited:
                    continue
                visited.add(prior)
                resident, score = prior
                for n in range(remaining, 0, -1):
                    batch = item._replace(renders=n * item.renders)
                    if not batch.check(fits, resident, score):
                        continue
                    loads[i] = resident + batch.renders, max(score, item.score)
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
            return trial
    return bins


def reserve_stage1_wave(guard, wave, spaces):
    # A later decode with larger host and device requests covers both checks.
    requests = []
    resident = score = 0
    for key in wave:
        item = spaces[key]
        resident += item.renders
        requests.append((item.host, resident + item.decode))
        score = max(score, item.score)
    requests.append((0, resident + score))
    peak = -1
    for host, device in sorted(requests, reverse=True):
        if device > peak:
            reserve_allocation(guard.check, "Stage 1 renders and workspace", cpu_bytes=host, device_bytes=device)
            peak = device
