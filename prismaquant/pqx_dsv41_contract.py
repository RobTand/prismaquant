"""The numerical contract shared by the DSV4.1 workers and the pool reader."""


def check_method(m, where="B2 method"):
    """The pinned sweep uses Rademacher probes at unit temperature on the fit draw."""
    if not (m.get("draw_role") == "b2_fit" and m.get("probe_distribution") == "rademacher"
            and type(m.get("temperature")) in (int, float) and m["temperature"] == 1
            and type(m.get("seed")) is int and all(type(m.get(k)) is int and m[k] > 0 for k in ("probes", "seq_len"))):
        raise ValueError(f"{where}: B2 method requires b2_fit, rademacher, temperature 1 and exact integers for seed, probes and seq_len")
