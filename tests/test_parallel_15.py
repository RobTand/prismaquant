"""Package 15: parallel fits, one worker for each file, and batched reads keep the bits of the serial code.

No test reads a clock. The reference values come from the serial calls or from the code before the change (71aa1559)."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import math
import multiprocessing
import os
from threading import Barrier, get_ident

import pytest
from safetensors.torch import load_file, save_file
from tessera.fused_frame import parse_fused
from tessera.manifest import ScalePlaneKind as Plane
import torch
from torch import nn

from prismaquant import pact_qad as qad, pact_qad_diag_sv as diag, pact_rco_runner as rco, pqx_qad, urtq_dual_gn as gn
from prismaquant.digests import bytes_sha256hex, file_sha256hex
from prismaquant.pact_shared_expert_fit import SharedExpertFitConfig, fit_shared_expert, fit_shared_experts
from tests.pact_qad_fixtures import DIAG_SV_CODEC, diag_sv_unit, fused_frame, rewrite_diag_sv
from tests.parallel_fixtures import TinyLM, reversed_map, thread_map, urtq1_leaf

THREADS = {"one": partial(thread_map, 1), "two": partial(thread_map, 2), "all": partial(thread_map, 8), "reversed": reversed_map}


@pytest.fixture(autouse=True)
def one_torch_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


# ------------------------------------------------------------------------------------------ shared expert fits
def _fits():
    """A regular fit, a rank-deficient fit, a zero design, a wide output with held-out rows and a BF16 weight."""
    gen = torch.Generator().manual_seed(77)
    def fit(n, d_in, d_out, config, *, zero=False, dtype=torch.float32, held=False):
        x = torch.zeros(n, d_in) if zero else torch.randn(n, d_in, generator=gen)
        data = dict(d_old=torch.randn(d_out, d_in, generator=gen).to(dtype), x=x, residual=torch.randn(n, d_out, generator=gen),
                    weights=torch.rand(n, generator=gen) + .1, config=config)
        return data | (dict(eval_x=torch.randn(5, d_in, generator=gen), eval_residual=torch.randn(5, d_out, generator=gen)) if held else {})
    none = SharedExpertFitConfig(0., 0.)
    return dict(e3=fit(40, 6, 4, SharedExpertFitConfig()), e0=fit(3, 6, 4, none), e2=fit(9, 6, 4, none, zero=True),
                e1=fit(40, 5, 8, SharedExpertFitConfig(.5, .01), held=True), e4=fit(40, 6, 4, none, dtype=torch.bfloat16))


def _spawn_map(fn, items):
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"), initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return list(pool.map(fn, items))


@pytest.mark.parametrize("name", [None, *THREADS, "spawn"])
def test_expert_fits_keep_order_bits_solver_and_diagnostics(name):
    fits = _fits()
    expected = {e: fit_shared_expert(**inputs) for e, inputs in fits.items()}
    result = fit_shared_experts(fits, **({} if name is None else dict(ordered_map=(THREADS | dict(spawn=_spawn_map))[name])))
    assert list(result) == ["e3", "e0", "e2", "e1", "e4"]
    assert [r.diagnostics.solver for r in result.values()] == ["cholesky", "gelsd", "zero", "cholesky", "cholesky"]
    for expert, fit in result.items():
        assert fit.diagnostics == expected[expert].diagnostics
        assert torch.equal(fit.d_new, expected[expert].d_new) and torch.equal(fit.delta_weight, expected[expert].delta_weight)


def test_the_batched_spectrum_read_has_the_values_of_the_single_reads():
    x = _fits()["e3"]["x"].double()
    inputs = _fits()["e3"] | dict(weights=None)
    gram = x.T @ x
    gram = 0.5 * (gram + gram.T)
    eigenvalues, d = torch.linalg.eigvalsh(gram), fit_shared_expert(**inputs).diagnostics
    assert (d.min_eig, d.max_eig, d.mean_gram_diag) == (eigenvalues[0].item(), eigenvalues[-1].item(), gram.diagonal().mean().item())


@pytest.mark.parametrize("name", THREADS)
def test_the_first_invalid_expert_refuses(name):
    fits = _fits()
    fits["e0"]["x"], fits["e4"]["residual"] = torch.full((3, 6), math.nan), torch.full((40, 4), math.nan)
    with pytest.raises(ValueError, match="^x must"):
        fit_shared_experts(fits, ordered_map=THREADS[name])


# ----------------------------------------------------------------------------------------------- PQX Stage 4 arms
K, N = 32, 16


def _arms(root):
    src = root / "in.safetensors"
    save_file(urtq1_leaf(K, N), src)
    arm = lambda name, r: (src, root / f"{name}.safetensors", {"p": torch.full((N,), r)}, {"p": (K, N)})
    return dict(selected=arm("s", 1.125), control=arm("c", .875))


def test_both_arms_overlap_and_match_the_serial_files(tmp_path, monkeypatch):
    """Each arm waits for the other inside its fit, so a serial loop cannot pass."""
    arms, fit = _arms(tmp_path), pqx_qad.fit_output_scales
    serial = {name: fit(arm[0], tmp_path / f"serial-{name}", *arm[2:]) for name, arm in arms.items()}
    meet, workers = Barrier(2), set()

    def meeting(*arm):
        workers.add(get_ident())
        meet.wait(60)
        return fit(*arm)

    monkeypatch.setattr(pqx_qad, "fit_output_scales", meeting)
    receipts = pqx_qad.fit_selected_and_uniform_arms(arms, ordered_map=THREADS["two"])
    assert receipts == serial and list(receipts) == ["selected", "control"] and len(workers) == 2
    for name, arm in arms.items():
        assert arm[1].read_bytes() == (tmp_path / f"serial-{name}").read_bytes()


def test_arms_that_share_a_written_file_refuse_before_any_write(tmp_path):
    arms = _arms(tmp_path)
    (tmp_path / "link").symlink_to(tmp_path)
    src, dst = arms["selected"][:2]
    before = src.read_bytes()
    same = dict(arms, control=(src, tmp_path / "link" / dst.name, *arms["control"][2:]))
    chained = dict(arms, control=(dst, *arms["control"][1:]))  # The control would read what the selected arm writes.
    in_place = dict(arms, control=(src, src, *arms["control"][2:]))  # The selected arm would read what the control writes.
    for bad in (same, chained, in_place):
        with pytest.raises(ValueError, match="file of the other arm"):
            pqx_qad.fit_selected_and_uniform_arms(bad)
    assert src.read_bytes() == before and sorted(p.name for p in tmp_path.iterdir()) == ["in.safetensors", "link"]


@pytest.mark.parametrize("run", [map, *THREADS.values()])
def test_a_refused_arm_leaves_no_file_and_the_first_arm_reports(tmp_path, run):
    arms = _arms(tmp_path)
    bad = {n: (*arm[:2], {"p": torch.full((N,), 1e9 if n == "selected" else math.nan)}, arm[3]) for n, arm in arms.items()}
    with pytest.raises(ValueError, match="full repack and rescore"):
        pqx_qad.fit_selected_and_uniform_arms(bad, ordered_map=run)
    assert [p.name for p in tmp_path.iterdir()] == ["in.safetensors"]


# ------------------------------------------------------------------------------------------- DIAG_SV shard rewrite
ROWS = 64


@pytest.fixture(scope="module")
def unit():
    return diag_sv_unit(Plane.CHANNEL)


def _checkpoint(root, unit, files=5):
    """Two wires with two members each in every shard. The keys of the shards interleave."""
    root.mkdir()
    mapping, modules, digests = {}, {}, {}
    for f in range(files):
        shard = {}
        for owner in (f"m{f}", f"m{f + files}"):
            shard[owner + ".wire_bytes"] = fused_frame((owner + "a", ROWS, unit), (owner + "b", ROWS, unit))
            modules[owner] = dict(roles=[dict(role=owner + s, rows=ROWS, tensor=f"{owner}{s}.weight",
                                              **(dict(cached_blob_sha256="old") if s == "a" else {})) for s in "ab"])
        save_file(shard, root / f"{f}.safetensors")
        mapping |= dict.fromkeys(shard, f"{f}.safetensors")
        digests |= {k: bytes_sha256hex(t.numpy().tobytes()) for k, t in shard.items()}
    pins = {name: "old" for name in [*set(mapping.values()), "kept"]}
    manifest = dict(modules=modules, release=dict(output_sha256=dict(pins)), export_partition=dict(output_sha256={"0.safetensors": "old"}))
    slots, _ = diag.collect_diag_sv_slots(root, modules, mapping, codec_fns=DIAG_SV_CODEC)
    # The last wire keeps its scales, so its shard changes once and no digest of that wire is reported.
    last = max(s.wire_key for s in slots)
    news = [s.old_sv if s.wire_key == last else (s.old_sv.float() * (1 + (i + 1) / 64)).half() for i, s in enumerate(slots)]
    return manifest, mapping, digests, slots, news, last


def _serial_rewrite(root, manifest, mapping, digests, slots, news):
    """The walk before the file workers (71aa1559) on this fixture, with one member rewrite at a time."""
    from safetensors import safe_open
    changes, updates = {}, {}
    for slot, sv in zip(slots, news):
        if not torch.equal(slot.old_sv, sv):
            changes.setdefault(slot.wire_key, []).append((slot, sv))
    tensors = {name: load_file(root / name) for name in set(mapping.values())}
    for key in sorted(changes):
        members = [(m.name, m.rows, m.blob) for m in parse_fused(tensors[mapping[key]][key].numpy().tobytes())]
        for slot, sv in changes[key]:
            blob = rewrite_diag_sv(members[slot.member_index][2], sv)
            members[slot.member_index] = (*members[slot.member_index][:2], blob)
            role = manifest["modules"][slot.owner]["roles"][slot.role_index]
            if "cached_blob_sha256" in role:
                role["cached_blob_sha256"] = bytes_sha256hex(blob)
        frame = fused_frame(*members)
        updates[key] = bytes_sha256hex(frame.numpy().tobytes())
        path = root / mapping[key]
        with safe_open(path, framework="pt") as shard:
            data = {k: shard.get_tensor(k) for k in shard.keys()}
        raw = path.read_bytes()
        path.write_bytes(raw.replace(data[key].numpy().tobytes(), frame.numpy().tobytes()))
    for pins in (manifest["release"]["output_sha256"], manifest["export_partition"]["output_sha256"]):
        for name in {mapping[k] for k in updates} & pins.keys():
            pins[name] = file_sha256hex(root / name)
    return updates


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_file_workers_write_the_serial_bytes_pins_and_updates(tmp_path, unit, monkeypatch, workers):
    monkeypatch.setattr(diag, "FILE_WORKERS", workers)
    roots = tmp_path / "new", tmp_path / "old"
    (manifest, mapping, digests, slots, news, last), (old_manifest, *old, _) = (_checkpoint(r, unit) for r in roots)
    expected = _serial_rewrite(roots[1], old_manifest, *old)
    updates, changed, dirty = diag.rewrite_diag_sv_wires(roots[0], manifest, mapping, digests, {}, slots, news, codec_fns=DIAG_SV_CODEC)
    assert updates == expected and list(updates) == sorted(updates) and last not in updates and changed == 18 and dirty
    assert manifest == old_manifest and manifest["release"]["output_sha256"]["kept"] == "old"
    for name in set(mapping.values()):
        assert (roots[0] / name).read_bytes() == (roots[1] / name).read_bytes()


def test_one_inode_has_one_worker_also_through_a_hard_link(tmp_path, unit, monkeypatch):
    """Two names of one shard: the workers of different files overlap (barrier), the two names never do."""
    root = tmp_path / "c"
    manifest, mapping, digests, slots, news, _ = _checkpoint(root, unit, files=2)
    os.link(root / "0.safetensors", root / "alias.safetensors")
    mapping["m2.wire_bytes"] = "alias.safetensors"
    owners, meet, first = {}, Barrier(2), set()
    work = diag._rewrite_file

    def spy(wires, *args):
        owners.update({key: get_ident() for key, _ in wires})
        if get_ident() not in first:
            first.add(get_ident())
            meet.wait(60)
        return work(wires, *args)

    monkeypatch.setattr(diag, "_rewrite_file", spy)
    updates, _, _ = diag.rewrite_diag_sv_wires(root, manifest, mapping, digests, {}, slots, news, codec_fns=DIAG_SV_CODEC)
    assert owners["m0.wire_bytes"] == owners["m2.wire_bytes"] != owners["m1.wire_bytes"]
    stored = load_file(root / "0.safetensors")
    assert {k: bytes_sha256hex(t.numpy().tobytes()) for k, t in stored.items()} == {k: updates[k] for k in stored}


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_the_failure_of_the_least_key_is_raised_and_the_manifest_stays(tmp_path, unit, monkeypatch, workers):
    monkeypatch.setattr(diag, "FILE_WORKERS", workers)
    manifest, mapping, digests, slots, news, _ = _checkpoint(tmp_path / "c", unit)
    before = deepcopy(manifest)
    # m5 is the second wire of the first shard. m1 is the first wire of the second shard and has the lesser key.
    digests |= {"m5.wire_bytes": "0" * 64, "m1.wire_bytes": "0" * 64}
    with pytest.raises(ValueError, match="changed before rewrite at m1.wire_bytes"):
        diag.rewrite_diag_sv_wires(tmp_path / "c", manifest, mapping, digests, {}, slots, news, codec_fns=DIAG_SV_CODEC)
    assert manifest == before


# ------------------------------------------------------------------------------------ ordered optimizers and probes
def test_the_measured_kl_adds_in_sample_order(monkeypatch):
    """These four losses give three different FP64 sums: in order, reversed and compensated (``sum`` of Python 3.12)."""
    values = [1e8, .1, -1e8, .3]
    losses = iter(torch.tensor(values))
    monkeypatch.setattr(qad, "_objective", lambda *a: (next(losses), 1))
    expected = 0
    for value in torch.tensor(values).tolist():
        expected += value
    assert len({expected, sum(torch.tensor(values).tolist()), sum(reversed(values))}) == 3
    model = nn.Linear(1, 1)
    split = [qad.QadSample(str(i), None, torch.zeros(1)) for i in range(4)]
    assert qad._measure_qad(model, split, None, None, set()) == expected / 4
    with pytest.raises(ValueError, match="empty or non-finite KL"):
        qad._measure_qad(model, [], None, None, set())


@pytest.mark.parametrize("vector", [False, True])
def test_the_search_telemetry_is_the_cost_of_each_step(monkeypatch, vector):
    seen, step = [], rco.RCOSearchStep.step

    def spy(self, tau):
        stats = step(self, tau)
        seen.append(stats.expected_cost.tolist())  # The read of each step before the change.
        return stats

    monkeypatch.setattr(rco.RCOSearchStep, "step", spy)
    costs = torch.tensor([[1., 2., 4.], [1., 3., 5.], [2., 3., 4.]], dtype=torch.float64)
    target = 8.
    if vector:
        costs, target = torch.stack((costs, costs.flip(0)), -1), torch.tensor([8., 9.], dtype=torch.float64)
    gain = torch.tensor([3., 2., 1.], dtype=torch.float64)
    run = partial(rco.run_rco_search, list("abc"), list("xyz"), costs, None, target,
                  lambda valid: lambda p, i: (p * gain).sum(), config=rco.RCOConfig(steps=6, lr=.3, seed=4))
    result = run()
    assert [row["expected_cost"] for row in result.telemetry] == seen and len({str(c) for c in seen}) == (6 if vector else len({str(c) for c in seen}))
    assert list(result.telemetry[0]) == ["step", "tau", "kl", "expected_cost", "retraction_iters", "grad_raw_norm", "grad_proj_norm"]
    seen.clear()
    again = run()
    assert again.telemetry == result.telemetry and torch.equal(again.final_alpha, result.final_alpha)


KEYS = ("q_proj", "o_proj")


def _dual_case():
    gen = torch.Generator().manual_seed(19)
    teacher, student = (TinyLM(seed=11) for _ in range(2))
    train, held = (torch.randint(0, 24, (n, 10), generator=gen) for n in (8, 4))
    hidden = lambda model, ids: torch.stack([model.hidden(row[None]) for row in ids])
    goal = teacher.lm_head(hidden(teacher, held)).log_softmax(-1)
    base = {k: student.get_submodule(k).weight.detach().T.clone() for k in KEYS}
    su, sv = ({k: (1 + .15 * torch.randn(16, generator=gen)).half() for k in KEYS} for _ in range(2))

    def render(model, su, sv):
        for k in KEYS:
            model.get_submodule(k).weight.data.copy_((base[k] * su[k].float()[:, None] * sv[k].float()[None]).T)

    def score(model):
        with torch.no_grad():
            return float((goal.exp() * (goal - model.lm_head(hidden(model, held)).log_softmax(-1))).sum(-1).mean())

    args = student, KEYS, su, sv, train, hidden(teacher, train)
    options = dict(render_fn=partial(render, student), eval_select_kl=lambda: score(student), head_weight=student.lm_head.weight.detach(),
                   forward_hidden=lambda m, ids: m.hidden(ids), n_probes=3, seed=5)
    return args, options, render, score


@pytest.mark.parametrize("fit", [gn.fit_urtq_dual_gn, gn.fit_urtq_woodbury_gn])
@pytest.mark.parametrize("name", THREADS)
def test_frozen_snapshots_choose_the_candidate_of_the_live_model(fit, name):
    """Each candidate gets its own copy of the student. The probes and their random draw stay on the one live model."""
    args, options, *_ = _dual_case()
    su, sv, report = fit(*args, **options)
    assert report["final_select_kl"] < report["steps"][0]["select_kls"].get("0.0", math.inf)
    args, options, render, score = _dual_case()

    def evaluate(candidates):
        student = args[0]
        def one(scales):
            snapshot = deepcopy(student)
            render(snapshot, *scales)
            return score(snapshot)
        return THREADS[name](one, candidates)

    su2, sv2, report2 = fit(*args, **options, evaluate=evaluate)
    assert report2 == report and all(torch.equal(su[k], su2[k]) and torch.equal(sv[k], sv2[k]) for k in KEYS)


def test_probe_residuals_have_the_values_of_the_single_reads():
    """The residual of probe p uses draw p of the one generator. This is the loop with ``.item()`` for each probe."""
    (model, keys, _, _, ids, teacher), options, *_ = _dual_case()
    slices, total = gn.build_scale_slices(model, keys)
    head = options["head_weight"] * 1.1
    _, z = gn._collect_dual_probes(model, keys, slices, total, ids, teacher, n_probes=3, seed=5, device=torch.device("cpu"),
                                   forward_hidden=options["forward_hidden"], head_weight=head)
    gen, expected = torch.Generator().manual_seed(5), []
    for s in range(len(ids)):
        want = nn.functional.linear(teacher[s], head).float()
        delta, pi = nn.functional.linear(model.hidden(ids[s:s + 1]), head).float() - want, want.softmax(-1)
        for _ in range(3):
            xi = torch.randint(0, 2, pi.shape, generator=gen, dtype=torch.int8)
            u = pi.sqrt() * (xi.float() * 2 - 1)
            g = (u - pi * u.sum(-1, keepdim=True)) * (1 / math.sqrt(ids.shape[1] - 1))
            expected.append((g * delta).sum(dtype=torch.float64).item())
    assert z.dtype == torch.float64 and z.tolist() == expected


def test_candidate_choice_keeps_the_first_of_equal_kl_and_each_label(monkeypatch):
    """Steps: hold, an invalid update, then KLs 2, 1, 1, NaN and a second hold. The first KL of 1 wins."""
    def update(keys, su, sv, slices, theta, *, alpha, trust_clip):
        if theta is None:
            raise ValueError("no stored form")
        return {"k": theta}, {"k": -theta}, {}

    monkeypatch.setattr(gn, "apply_log_scale_update", update)
    steps = [("0.0", 9, 0.0), ("bad", None, 1.), ("a", 2, 1.), ("b", 1, 2.), ("c", 1, 3.), ("d", math.nan, 4.), ("0.0", 9, 0.0)]
    pick = lambda best, evaluate: gn._best_candidate("k", "su", "sv", {}, steps, best, 1., evaluate)
    kls = lambda candidates: [su["k"] for su, _ in candidates]
    chosen, su, sv, best, by_label = pick(3., kls)
    assert (chosen, su, sv, best) == (3, {"k": 1}, {"k": -1}, 1.0)
    assert list(by_label) == ["0.0", "bad", "a", "b", "c", "d"] and by_label["bad"] is None and by_label["0.0"] == 1.0
    assert pick(1., kls)[:4] == (None, "su", "sv", 1.)
    for wrong in (lambda c: kls(c)[1:], lambda c: kls(c) + [0.]):
        with pytest.raises(ValueError, match="one held-out KL"):
            pick(3., wrong)
