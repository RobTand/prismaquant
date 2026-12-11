"""Record CPU affinity at isolated launches and identify the physical cores sharing L3."""
from pathlib import Path


def _cpu_list(raw):
    cpus = set()
    for field in raw.strip().split(","):
        lo, _, hi = field.partition("-")
        cpus.update(range(int(lo), int(hi or lo)+1))
    return sorted(cpus)


def placement_evidence(masks, sysfs=Path("/sys/devices/system/cpu")):
    result = []
    for mask in sorted(masks):
        cores, caches = [], []
        for cpu in mask:
            root = sysfs / f"cpu{cpu}"
            try:
                cores.append(_cpu_list((root/"topology/thread_siblings_list").read_text()))
                l3, = (p for p in (root/"cache").glob("index*") if (p/"level").read_text().strip() == "3")
                caches.append(_cpu_list((l3/"shared_cpu_list").read_text()))
            except (OSError, ValueError):
                return []
        result.append(dict(cpus=list(mask), core_siblings=cores, l3_shared=caches))
    return result


def require_single_l3(samples):
    if len(samples) != 1:
        raise ValueError("affine timing requires one observed CPU affinity mask")
    row, = samples
    cpus, cores, caches = row["cpus"], row["core_siblings"], row["l3_shared"]
    if (len(cpus) != 5 or cpus != sorted(set(cpus)) or len(cores) != 5 or len(caches) != 5
            or any(c not in siblings for c,siblings in zip(cpus,cores))
            or any(set(a).intersection(b) for i,a in enumerate(cores) for b in cores[i+1:])
            or any(cache != caches[0] or not set(cpus).issubset(cache) for cache in caches)):
        raise ValueError("affine timing requires five physical cores in one L3")
