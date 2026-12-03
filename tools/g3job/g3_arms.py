"""Plan G3 arm order and register manifest picks."""
ARMS = {"null": (None, False), "a8_w": ("a8", False), "a8_wa": ("a8", True),
        "t8r_w": ("t8r", False), "t8r_wa": ("t8r", True),
        # the pre-registered law-fit pick (out9/lawfit_total_pick.csv, sha 2a1c7dda); its wires come
        # from the T8R export, the A8 export or the census wire cache, per row (manifest v2 "root")
        "lawfit_w": ("lawfit", False), "lawfit_wa": ("lawfit", True),
        # placement arms (codec-decomp 2026-09-30): the A8 pick with some unit kinds kept as the
        # source BF16 tensor (passthrough), which serving runs as a BF16 GEMM on BF16 activations,
        # so the W+A arm puts no activation QDQ on them.  Multi-pass only.
        "a8_shared_src_w": ("a8", False), "a8_shared_src_wa": ("a8", True),
        "a8_routed_only_w": ("a8", False), "a8_routed_only_wa": ("a8", True)}
#: unit kinds an arm keeps as source BF16 passthrough (not substituted, no W+A hooks)
SRC_KINDS = {"a8_shared_src_w": frozenset({"shared"}), "a8_shared_src_wa": frozenset({"shared"}),
             "a8_routed_only_w": frozenset({"shared", "dense"}),
             "a8_routed_only_wa": frozenset({"shared", "dense"})}


def arm_wants(arm, rows):
    """Per row, the identity the arm runs on: the arm's rendered sha256, or None for the source
    slice (the null arm, a unit kind the arm keeps as passthrough, or a pick row whose format is
    SOURCE)."""
    key, keep = ARMS[arm][0], SRC_KINDS.get(arm, frozenset())
    return [None if key is None or r["kind"] in keep or r.get(key + "_format") == "SOURCE"
            else r[key + "_rendered_sha256"] for r in rows]


# ------------------------------------------------------------------ manifest v3 picks
#: activation contracts (pinned runtime_contract.json lane_eligibility sm_121 "executes", copied
#: per format into manifest v3) that serving runs on unquantized 16-bit activations: no W+A hook
UNQUANTIZED_CONTRACTS = frozenset({"bf16_unquantized", "source_bf16"})
QUANTIZED_CONTRACT = "fp8_per_token_dynamic"


def register_picks(m):
    """Manifest v3: every named pick becomes two arms, NAME_w and NAME_wa, keyed "pick_NAME".
    Per row the pick's format selects rendered identity, wire and activation contract from the
    row's formats table ("SOURCE" = the source slice, no wire, 16-bit activations)."""
    names = m.get("picks") or []
    for name in names:
        key = "pick_" + name
        for arm, wa in ((name + "_w", False), (name + "_wa", True)):
            if arm in ARMS:
                raise SystemExit(f"pick arm {arm} collides with a built-in arm")
            ARMS[arm] = (key, wa)
        for r in m["rows"]:
            fmt = r["pick"][name]
            r[key + "_format"] = fmt
            if fmt == "SOURCE":
                r[key + "_contract"] = "source_bf16"
                continue
            ent = r["formats"][fmt]
            r[key + "_rendered_sha256"] = ent["rendered_sha256"]
            r[key + "_rendered_shape"] = ent["rendered_shape"]
            r[key + "_wire"] = ent["wire"]
            r[key + "_contract"] = ent["contract"]
    return names


def hook_skip(arm, rows):
    """What a W+A arm leaves unquantized on one layer: the placement arms' SRC_KINDS, or, for a
    pick arm, every (kind, role) whose contract runs 16-bit activations ("routed" for the whole
    routed stack, which must carry one contract per layer).  Refuses a contract G3 has no
    activation model for (e2m1 static, EXL3)."""
    if arm in SRC_KINDS:
        return SRC_KINDS[arm]
    key = ARMS[arm][0]
    if key is None or not key.startswith("pick_"):
        return frozenset()
    by = {}
    for r in rows:
        by.setdefault("routed" if r["kind"] == "routed" else (r["kind"], r["role"]), set()).add(r[key + "_contract"])
    skip = set()
    for unit, cs in sorted(by.items(), key=str):
        if len(cs) != 1:
            raise SystemExit(f"{arm}: {unit} mixes activation contracts {sorted(cs)} within one layer")
        (c,) = cs
        if c in UNQUANTIZED_CONTRACTS:
            skip.add(unit)
        elif c != QUANTIZED_CONTRACT:
            raise SystemExit(f"{arm}: {unit} executes {c!r}, which G3 has no activation model for")
    return frozenset(skip)


def source_indices(arms, rows):
    wants = [arm_wants(a, rows) for a in arms]
    return [i for i in range(len(rows)) if any(w[i] is None for w in wants)]


def plan_arms(arms, by_layer):
    """Per layer, per arm: the row indices the arm decodes, and how many rows it carries.

    The null arm runs on the installed source, so it may only come first.  After each arm's
    install every row carries exactly the identity that arm names (arm_wants): its rendered
    identity, or the source slice for the null arm and for the unit kinds a placement arm keeps as
    passthrough.  Nothing restores a source slice once overwritten, so an arm order that would
    need one is refused (run the arms that keep more source first)."""
    if not arms or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise SystemExit(f"arms must be distinct names from {sorted(ARMS)}: {arms}")
    if "null" in arms and arms[0] != "null":
        raise SystemExit("the null arm runs on the installed source and must come first")
    plan, totals = {}, {a: {"decoded": 0, "carried": 0} for a in arms}
    for a in arms:
        if SRC_KINDS.get(a) or (ARMS[a][0] or "").startswith("pick_"):
            totals[a]["source_kept"] = 0
    for layer, rows in sorted(by_layer.items()):
        installed = [None] * len(rows)          # None = the source slice
        steps = []
        for arm in arms:
            key = ARMS[arm][0]
            if key is None:
                steps.append({"arm": arm, "key": None, "decode": []})
                continue
            want = arm_wants(arm, rows)
            restore = [i for i, (have, need) in enumerate(zip(installed, want)) if need is None and have is not None]
            if restore:
                raise SystemExit(f"layer {layer}: arm {arm} keeps {len(restore)} source rows an earlier arm "
                                 "overwrote; order the arms that keep more source first")
            idx = [i for i, (have, need) in enumerate(zip(installed, want)) if have != need]
            for i in idx:
                installed[i] = want[i]
            if installed != want:
                raise SystemExit(f"layer {layer}: arm {arm} would not run on its own identities")
            steps.append({"arm": arm, "key": key, "decode": idx})
            kept = sum(1 for w in want if w is None)
            totals[arm]["decoded"] += len(idx)
            totals[arm]["carried"] += len(rows) - len(idx) - kept
            if kept:
                totals[arm]["source_kept"] = totals[arm].get("source_kept", 0) + kept
        plan[layer] = steps
    return plan, totals
