"""Completion-only evaluation masks (#6450): bank key order, trace masks, Stage 4 KL and selection, Stage 1 B2."""
import json
from math import exp, fsum, isclose, log, log1p, sqrt
from statistics import stdev
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load, save

from prismaquant import on_policy_traces as traces, pact_campaign_gold as gold
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.kl_fisher import (
    fisher_probe_logit_gradients, fisher_probe_scalar, fisher_quadratic_form, measure_teacher_noise_floor,
)
from prismaquant.on_policy_prompts import SPLITS, prompt_bank, prompt_pack_sha256
from prismaquant.on_policy_sampling import Sampling
from prismaquant.on_policy_traces import Trace, TraceConfig, TraceDisjointnessError, generate_pair, generate_trace
from prismaquant.on_policy_verify import COMPLETION_FIELDS, COMPLETION_METRICS, verify_disjoint
from prismaquant.pact_campaign_select import completion_scope, held_out_metrics, window_weights
from prismaquant.tokenizer_identity import build_tokenizer_identity

# -- 1. The bank renders the same tools from code and from a manifest ------------------------------------------------

#: The bank digests in the published v88 pair (``pq-5774-qwen4-v88/on-policy-traces/pair/*/manifest.json``).
V88_PACKS = {"calibration": "1eb7b29d0f9ae86f902765b05c6ff8c2728bd3c2da6399e215fd3c012866bf74",
             "held_out_eval": "ae9bb0588ea09fdc0e7e2026e61f966e23b413529444b23152990f1dc3b22e10"}
#: ``lookup_stock`` as the bank built it before #6450, in insertion order.
OLD_LOOKUP_STOCK = {"type": "function", "function": {
    "name": "lookup_stock", "description": "Fetch the latest quoted price of a listed company.",
    "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}}
#: The same tool as ``json.dumps`` writes it after a load of the v88 held-out manifest.
MANIFEST_LOOKUP_STOCK = ('{"function": {"description": "Fetch the latest quoted price of a listed company.", '
                         '"name": "lookup_stock", "parameters": {"properties": {"ticker": {"type": "string"}}, '
                         '"required": ["ticker"], "type": "object"}}, "type": "function"}')


def test_tool_schemas_replay_from_a_manifest_in_the_same_key_order():
    for split in SPLITS:
        bank = prompt_bank(split)
        assert prompt_pack_sha256(bank) == V88_PACKS[split]
        replayed = json.loads(codec.encoded(dict(prompts=bank)))["prompts"]
        # Dict equality (the verifier's bank check) and the text an input-order template renders both hold.
        assert replayed == bank and [json.dumps(p["tools"]) for p in replayed] == [json.dumps(p["tools"]) for p in bank]
    stock, = (t for p in prompt_bank("held_out_eval") if p["tools"] for t in p["tools"]
              if t["function"]["name"] == "lookup_stock" and p["prompt_id"].endswith("/0000"))
    assert json.dumps(stock) == MANIFEST_LOOKUP_STOCK
    assert stock == OLD_LOOKUP_STOCK and json.dumps(OLD_LOOKUP_STOCK) != MANIFEST_LOOKUP_STOCK


# -- 2. Traces record, seal and verify the mask ----------------------------------------------------------------------

PROMPT, COMPLETION = 7, 5  # Prompt ids are below 100 and sampled ids are 200 or more, so each id shows its role.
CONFIG = TraceConfig(seq_len=16, target_tokens=64, sampling=Sampling(0.7, 0.95, 32, 5))


class Model:
    def __init__(self, root):
        root.mkdir()
        for name, raw in (("config.json", b'{"architectures": ["Fake"]}'), ("tokenizer.json", b'{"model": {}}'),
                          ("model.safetensors", b"weights")):
            (root / name).write_bytes(raw)
        files = {name: bytes_sha256hex((root / name).read_bytes()) for name in ("config.json", "model.safetensors")}
        self.model_id, self.checkpoint = root.name, dict(files=files, sha256=codec.sha256(files))
        self.tokenizer_sha256 = build_tokenizer_identity(root)["content_sha256"]

    def render(self, messages, tools, template_kwargs):
        text = messages[0]["content"] + "".join(t["function"]["name"] for t in tools)
        return [1] + [2 + ord(c) % 97 for c in text[:PROMPT - 1]]

    def decode(self, ids):
        return " ".join(map(str, ids))


class Sampler:
    serving = {"backend": "hf", "device": "cpu"}

    def complete(self, request, sampling, seed):
        return [200 + (7 * seed + k) % 50 for k in range(COMPLETION)]


def test_trace_marks_sampled_tokens_across_row_boundaries(tmp_path):
    trace = generate_trace(Model(tmp_path / "m"), Sampler(), "calibration", CONFIG, backend="hf")
    expected = trace.ids >= 200
    assert trace.completion_mask.dtype == torch.bool and torch.equal(trace.completion_mask, expected)
    # Twelve-token requests in 16-token rows: rows 0, 1 and 3 start in a prompt and row 2 in a completion.
    assert [bool(row[0]) for row in expected] == [False, False, True, False]
    m = trace.manifest
    assert (m["completion_tokens"], m["prompt_tokens"]) == (25, 39)
    assert m["completion_mask_sha256"] == bytes_sha256hex(bytes(int(b) for b in expected.flatten().tolist()))


def test_published_pair_seals_and_verifies_the_mask(tmp_path):
    out = tmp_path / "pair"
    generate_pair(Model(tmp_path / "m"), Sampler(), CONFIG, out, backend="hf", eval_target_tokens=64)
    traces.verify_published_traces(out)
    for split in SPLITS:
        tensors = load((out / split / "ids.safetensors").read_bytes())
        assert set(tensors) == {"input_ids", "completion_mask"}
        assert torch.equal(tensors["completion_mask"], tensors["input_ids"] >= 200)
    assert traces.main(["verify", str(out)]) == 0


def _rewrite(root, tensors=None, manifest=None):
    """Change one split's ids file or manifest; the manifest's ``ids_file_sha256`` follows the file."""
    raw = (root / "ids.safetensors").read_bytes()
    if tensors is not None:
        with safe_open(str(root / "ids.safetensors"), framework="pt") as reader:
            metadata = reader.metadata()
        raw = save(tensors(load(raw)), metadata=metadata)
        (root / "ids.safetensors").write_bytes(raw)
    doc = json.loads((root / "manifest.json").read_bytes())
    (root / "manifest.json").write_bytes(codec.encoded((manifest or dict)(doc) | {"ids_file_sha256": bytes_sha256hex(raw)}))


def _flip(t):
    mask = t["completion_mask"].clone()
    mask[1, 5] = ~mask[1, 5]
    return t | {"completion_mask": mask}


TAMPER = {
    "flipped_bit": (dict(tensors=_flip), "completion_mask_sha256"),
    "stripped_mask": (dict(tensors=lambda t: {"input_ids": t["input_ids"]}), "completion_mask"),
    "unrecorded_mask": (dict(manifest=lambda m: {k: v for k, v in m.items() if k not in COMPLETION_FIELDS}), "completion_mask"),
    "moved_count": (dict(manifest=lambda m: m | {"completion_tokens": m["completion_tokens"] + 1,
                                                 "prompt_tokens": m["prompt_tokens"] - 1}), "completion_mask_sha256"),
    "digest": (dict(manifest=lambda m: m | {"completion_mask_sha256": "0" * 64}), "completion_mask_sha256"),
    "no_target": (dict(tensors=lambda t: t | {"completion_mask": torch.zeros_like(t["completion_mask"])}), "completion_mask"),
    # A completion at column 0 predicts no target of its window.
    "column_zero": (dict(tensors=lambda t: t | {"completion_mask": torch.arange(16).expand(4, 16) == 0}), "completion_mask"),
    "integer_mask": (dict(tensors=lambda t: t | {"completion_mask": t["completion_mask"].to(torch.uint8)}), "completion_mask"),
}


@pytest.mark.parametrize("case", sorted(TAMPER))
def test_tampered_masks_and_counts_refuse(tmp_path, case):
    out = tmp_path / "pair"
    generate_pair(Model(tmp_path / "m"), Sampler(), CONFIG, out, backend="hf", eval_target_tokens=64)
    edit, field = TAMPER[case]
    _rewrite(out / "held_out_eval", **edit)
    with pytest.raises(TraceDisjointnessError) as raised:
        traces.load_trace(out / "held_out_eval")
    assert raised.value.field == field


def test_manifest_needs_all_three_mask_fields_covering_every_position(tmp_path):
    model = Model(tmp_path / "m")
    cal, held = (generate_trace(model, Sampler(), split, CONFIG, backend="hf").manifest for split in SPLITS)
    verify_disjoint(cal, held)
    for bad in ({k: v for k, v in held.items() if k != "prompt_tokens"}, held | {"prompt_tokens": held["prompt_tokens"] + 1},
                held | {"completion_tokens": 0, "prompt_tokens": 64}, held | {"completion_mask_sha256": "x"}):
        with pytest.raises(TraceDisjointnessError) as raised:
            verify_disjoint(cal, bad)
        assert raised.value.field == "held_out.completion_mask"


def test_a_trace_without_completion_targets_is_not_published(tmp_path):
    from prismaquant.pact_planning_contracts import completion_logit_mask

    class Silent(Sampler):
        def complete(self, request, sampling, seed):
            return []

    trace = generate_trace(Model(tmp_path / "m"), Silent(), "calibration", CONFIG, backend="hf")
    assert not trace.completion_mask.any() and (trace.manifest["completion_tokens"], trace.manifest["prompt_tokens"]) == (0, 64)
    with pytest.raises(ValueError, match="no completion target"):
        traces.write_trace(trace, tmp_path / "out")
    with pytest.raises(ValueError, match="no completion target"):  # Completions at column 0 only score no target.
        traces.write_trace(Trace(trace.ids, trace.manifest, trace.calibration, torch.arange(16).expand(4, 16) == 0),
                           tmp_path / "column")
    with pytest.raises(ValueError, match="no completion target"):  # Stage 1 refuses such a fit file too.
        completion_logit_mask(trace.completion_mask, trace.ids.shape)
    with pytest.raises(ValueError, match="shaped like the fit ids"):
        completion_logit_mask(trace.ids >= 200, trace.ids[:, 1:].shape)


def test_legacy_trace_without_a_mask_still_verifies(tmp_path):
    model, loaded = Model(tmp_path / "m"), {}
    for split in SPLITS:
        trace = generate_trace(model, Sampler(), split, CONFIG, backend="hf")
        legacy = {k: v for k, v in trace.manifest.items() if k not in COMPLETION_FIELDS}
        traces.write_trace(Trace(trace.ids, legacy, trace.calibration), tmp_path / split)
        assert set(load((tmp_path / split / "ids.safetensors").read_bytes())) == {"input_ids"}
        loaded[split] = traces.load_trace(tmp_path / split)
    (cal, cal_ids), (held, held_ids) = loaded.values()
    verify_disjoint(cal, held, calibration_ids=cal_ids, held_out_ids=held_ids)
    with pytest.raises(TraceDisjointnessError) as raised:  # A mask read from the file needs a manifest that records it.
        verify_disjoint(cal, held, calibration_ids=cal_ids, calibration_mask=cal_ids >= 200)
    assert raised.value.field == "completion_mask"


@pytest.mark.parametrize("replace_mask", [False, True], ids=["published", "changed-mask"])
def test_dual_report_weights_a_masked_arm_by_the_gates_completion_targets(tmp_path, monkeypatch, replace_mask):
    out = tmp_path / "pair"
    generate_pair(Model(tmp_path / "m"), Sampler(), CONFIG, out, backend="hf", eval_target_tokens=64)
    held = json.loads((out / "held_out_eval" / "manifest.json").read_bytes())
    source, gate, text_gate = traces.source_checkpoint_sha256(held["checkpoint"]), held["ids_file_sha256"], "1" * 64
    tensors = load((out / "held_out_eval" / "ids.safetensors").read_bytes())
    scope = completion_scope(tensors["input_ids"], tensors["completion_mask"])
    counts = scope["completion_tokens_per_sample"]
    assert counts == [int(row[1:].sum()) for row in tensors["completion_mask"]] and all(counts)

    def teacher(sha, logits, **metrics):
        return dict(kind="teacher", verdict="pass", model_sha256=source,
                    metrics=dict(gate_ids_sha256=sha, teacher_logits_sha256=logits, eval_window_count=4, **metrics))

    def arm(sha, logits, kl, **metrics):
        return dict(arm_name="a", kind="uniform", verdict="pass", model_sha256=source, native_dispatches=1,
                    fallback_dispatches=0, teacher_logits=dict(sha256=logits),
                    artifact=dict(weight_content_sha256="d" * 64, assignment_sha256="a" * 64),
                    metrics=dict(gate_ids_sha256=sha, teacher_logits_sha256=logits, eval_window_count=4, kl_per_sample=kl,
                                 **metrics))

    kl = [0.1, 0.4, 0.7, 0.2]
    text = dict(teacher=teacher(text_gate, "2" * 64), arms={"a": arm(text_gate, "2" * 64, [0.1, 0.2, 0.3, 0.4])})
    policy = dict(teacher=teacher(gate, "4" * 64, **scope), arms={"a": arm(gate, "4" * 64, kl, **scope)})
    if replace_mask:
        verify = traces.verify_published_traces

        def change_after_verify(pair):
            manifests = verify(pair)
            # Move a completion target without changing any window count.
            mask = tensors["completion_mask"]
            assert not mask[0, 6] and mask[0, 7]
            mask[0, 6:8] = mask[0, 6:8].flip(0)
            (pair / "held_out_eval" / "ids.safetensors").write_bytes(save(tensors))
            return manifests

        monkeypatch.setattr(traces, "verify_published_traces", change_after_verify)
        with pytest.raises(ValueError, match="held_out_eval/ids.safetensors SHA-256 mismatch"):
            traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=text_gate)
        return
    report = traces.dual_kl_report(text, policy, pair=out, text_gate_ids_sha256=text_gate)
    assert report["arms"]["a"]["text"]["kl_mean"] == (0.1 + 0.2 + 0.3 + 0.4) / 4
    assert isclose(report["arms"]["a"]["on_policy"]["kl_mean"], fsum(c * v for c, v in zip(counts, kl)) / sum(counts),
                   rel_tol=1e-15) and report["arms"]["a"]["on_policy"]["windows"] == 4
    refused = {  # Each record must carry the gate's own scope, the text gate none.
        "fabricated weights": dict(on_policy=dict(policy, arms={"a": arm(gate, "4" * 64, kl, **scope | {
            "completion_tokens_per_sample": [10, 0, 5, 1], "scored_window_count": 3})})),
        "unmasked teacher": dict(on_policy=dict(policy, teacher=teacher(gate, "4" * 64))),
        "unmasked arm": dict(on_policy=dict(policy, arms={"a": arm(gate, "4" * 64, kl)})),
        "text arm scope": dict(text=dict(text, arms={"a": arm(text_gate, "2" * 64, kl, prompt_kl_mean=0.1)})),
        "text teacher scope": dict(text=dict(text, teacher=teacher(text_gate, "2" * 64, eval_mask_scope="completion")))}
    for case, change in refused.items():
        args = dict(text=text, on_policy=policy) | change
        with pytest.raises(ValueError, match="completion scope differs|completion-scoped metrics on an unmasked gate"):
            traces.dual_kl_report(args["text"], args["on_policy"], pair=out, text_gate_ids_sha256=text_gate)


# -- 3. Stage 4 scores and selects on completion targets only ----------------------------------------------------------

PROMPT_KL = 0.5


def _row(kl):
    """Logits ``(log a, log(1 - a))`` whose KL from the uniform pair is ``kl``: ``4 a (1 - a) == exp(-2 kl)``."""
    a = (1 - sqrt(1 - exp(-2 * kl))) / 2
    return [log(a), log1p(-a)]


def _probe(rows):
    return SimpleNamespace(rank=0, hidden=torch.tensor(rows, dtype=torch.float64), score_logits=lambda x: (x, {}))


#: Three 9-token windows: four completion targets at KL 0.02, eight at KL 0.03, and none.
TOKENS = [0, 1] * 4 + [0]
MASKS = [[False] * 4 + [True] * 4 + [False], [True] * 9, [False] * 9]
LEVELS = [0.02, 0.03, None]


def _windows(tmp_path):
    teacher, student, oracle = [], [], []
    for i, (mask, level) in enumerate(zip(MASKS, LEVELS)):
        kls = [level if m else PROMPT_KL for m in mask[1:]]
        rows = [_row(kl) for kl in kls] + [_row(0.1)]
        path = tmp_path / f"window-{i}.npy"
        written = gold.score_window(_probe([[log(0.5)] * 2] * 9), TOKENS, path, None, completion_mask=mask)
        teacher.append(written)
        ref = dict(written["window"], path=str(path))
        student.append(gold.score_window(_probe(rows), TOKENS, None, ref, completion_mask=mask))
        nll = [-rows[t][TOKENS[t + 1]] for t in range(8)]
        oracle.append(dict(kl=kls, nll=nll, mask=mask[1:], unmasked=gold.score_window(_probe(rows), TOKENS, None, ref)))
    return teacher, student, oracle


def test_score_window_scores_completion_targets_and_keeps_the_all_target_sums(tmp_path):
    teacher, student, oracle = _windows(tmp_path)
    for value, written, o, level in zip(student, teacher, oracle, LEVELS):
        assert written["window"]["shape"] == [8, 2]  # The teacher window keeps every target.
        count = sum(o["mask"])
        assert (value["completion_count"], value["prompt_count"]) == (count, 8 - count)
        comp_nll = [n for n, m in zip(o["nll"], o["mask"]) if m]
        if count:
            assert isclose(value["kl"], level, rel_tol=1e-12) and isclose(value["nll"], fsum(comp_nll) / count, rel_tol=1e-12)
        else:
            assert value["kl"] is None and value["nll"] is None
        assert isclose(value["prompt_kl_sum"], PROMPT_KL * (8 - count), rel_tol=1e-12, abs_tol=1e-15)
        # The all-target sums are the unmasked score: the legacy result is unchanged.
        assert isclose(value["all_token_kl_sum"] / 8, o["unmasked"]["kl"], rel_tol=1e-12)
        assert isclose(value["all_token_nll_sum"] / 8, o["unmasked"]["nll"], rel_tol=1e-12)
        assert {"completion_count", "completion_kl_sum"}.isdisjoint(o["unmasked"])
    for bad in ([1] * 9, torch.ones(9, 1, dtype=torch.bool)):  # Integers, or a [T, 1] tensor that len() reads as T.
        with pytest.raises(ValueError, match="one bool per gate token"):
            gold.score_window(_probe([[0., 0.]] * 9), TOKENS, tmp_path / "x.npy", None, completion_mask=bad)


def test_completion_metrics_are_token_weighted_with_additive_prompt_diagnostics(tmp_path):
    written, student, oracle = _windows(tmp_path)
    metrics = gold.completion_metrics(student, student=True)
    completion, prompt = 12, 12
    comp_nll = fsum(n for o in oracle for n, m in zip(o["nll"], o["mask"]) if m)
    assert metrics["completion_tokens_per_sample"] == [4, 8, 0] and metrics["scored_window_count"] == 2
    assert (metrics["completion_token_count"], metrics["prompt_token_count"], metrics["prompt_token_fraction"]) == (12, 12, 0.5)
    mean = (0.02 * 4 + 0.03 * 8) / 12
    # The window-cluster SE of a ratio mean: sqrt(n / (n - 1) * sum((c_i * (y_i - mean))^2)) / sum(c_i).
    stderr = sqrt(2 * ((4 * (0.02 - mean)) ** 2 + (8 * (0.03 - mean)) ** 2)) / 12
    expected = dict(kl_mean=mean, kl_max=0.03, kl_p95=0.02 + 0.95 * 0.01, kl_p99=0.02 + 0.99 * 0.01,
                    kl_stderr=stderr, ppl=exp(comp_nll / completion), prompt_kl_mean=PROMPT_KL,
                    all_token_kl_mean=(0.02 * 4 + 0.03 * 8 + PROMPT_KL * prompt) / 24,
                    prompt_share_of_kl=PROMPT_KL * prompt / (0.02 * 4 + 0.03 * 8 + PROMPT_KL * prompt))
    for key, value in expected.items():
        assert isclose(metrics[key], value, rel_tol=1e-12), key
    assert all(isclose(a, b, rel_tol=1e-12) for a, b in zip(metrics["kl_per_sample"], [0.02, 0.03], strict=True))
    f = metrics["prompt_token_fraction"]
    assert isclose(metrics["all_token_kl_mean"], (1 - f) * metrics["kl_mean"] + f * metrics["prompt_kl_mean"], rel_tol=1e-12)

    gate_ids, gate_mask = torch.tensor([TOKENS] * 3), torch.tensor(MASKS)
    scope = completion_scope(gate_ids, gate_mask)
    weights = window_weights(metrics, scope, "arm")
    assert weights == [4, 8]
    held_out_metrics(metrics, weights, scope, "arm")
    teacher = gold.completion_metrics(written, student=False)
    held_out_metrics(teacher, window_weights(teacher, scope, "teacher"), scope, "teacher", student=False)
    zero = metrics | dict(kl_per_sample=[0., 0.], kl_mean=0., kl_stderr=0., kl_p95=0., kl_p99=0., kl_max=0.,
                          all_token_kl_mean=0., prompt_kl_mean=0., prompt_share_of_kl=0.)
    held_out_metrics(zero, weights, scope, "arm")
    for wrong, match in ((dict(completion_tokens_per_sample=[4, 7, 1]), "completion scope differs"),
                         (dict(completion_tokens_per_sample=[4, 8, False]), "completion scope differs"),  # False == 0
                         (dict(eval_mask_scope="all"), "completion scope differs"),
                         (dict(kl_mean=0.025), "inconsistent held-out sequence metrics"),
                         (dict(kl_stderr=stdev([0.02, 0.03]) / sqrt(2)), "inconsistent held-out sequence metrics"),
                         (dict(ppl=metrics["ppl"] * 1.01), "inconsistent held-out sequence NLL"),
                         (dict(all_token_ppl=metrics["all_token_ppl"] * 1.01), "inconsistent completion and prompt NLL"),
                         (dict(prompt_nll_mean=None), "inconsistent completion and prompt NLL"),
                         (dict(prompt_kl_mean=0.4), "inconsistent completion and prompt KL")):
        with pytest.raises(ValueError, match=match):
            held_out_metrics(metrics | wrong, window_weights(metrics | wrong, scope, "arm"), scope, "arm")
    with pytest.raises(ValueError, match="inconsistent completion and prompt KL"):  # Zero total KL has no prompt share.
        held_out_metrics(zero | dict(prompt_share_of_kl=0.5), weights, scope, "arm")
    for wrong in (dict(nll_per_sample=teacher["nll_per_sample"][:1]), dict(ppl=teacher["ppl"] * 1.01)):
        with pytest.raises(ValueError, match="inconsistent held-out sequence NLL"):
            held_out_metrics(teacher | wrong, weights, scope, "teacher", student=False)
    with pytest.raises(ValueError, match="unmasked gate"):  # A masked record on an unmasked gate.
        window_weights(metrics, None, "arm")
    plain = {k: v for k, v in metrics.items() if k not in COMPLETION_METRICS}
    for key in sorted(COMPLETION_METRICS):  # Any one completion-only metric is a masked claim.
        with pytest.raises(ValueError, match="unmasked gate"):
            window_weights(plain | {key: metrics[key]}, None, "arm")
    with pytest.raises(ValueError, match="completion scope differs"):  # An unmasked record on a masked gate.
        window_weights(plain, scope, "arm")
    for bad in (gate_mask.long(), gate_mask[:, :-1], gate_mask[:, :, None], gate_mask & (torch.arange(3) == 1)[:, None]):
        with pytest.raises(ValueError, match="completion targets in two windows"):
            completion_scope(gate_ids, bad)


def test_unmasked_gate_weights_each_window_once():
    metrics = dict(eval_window_count=2, kl_per_sample=[0.1, 0.3], nll_per_sample=[1., 2.], kl_mean=0.2,
                   kl_stderr=stdev([0.1, 0.3]) / sqrt(2), ppl=exp(1.5), kl_p95=0.29, kl_p99=0.298, kl_max=0.3)
    weights = window_weights(metrics, None, "arm")
    assert weights == [1, 1]
    held_out_metrics(metrics, weights, None, "arm")
    assert completion_scope(torch.ones(2, 3), None) is None


def test_masked_arm_scores_in_chunks_passes_selection_and_parses_as_a_served_validation(tmp_path):
    """End to end on real windows: 20 tokens score in three KL chunks, one window is prompt only, selection accepts
    the teacher and the arm, and the arm's metrics parse in the served-validation receipt that Stage 4 writes."""
    from prismaquant.pact_v2_promotion import (
        PQX_PAYLOAD_BPP_SCOPE, PQX_SERVED_VALIDATION_SCHEMA, PactV2ServedValidation,
    )
    from prismaquant.pqx_runtime import ALLOCATOR_CENSUS_SCOPE, APPROVED_WHEELS, PIN as RUNTIME

    tokens, masks = [0, 1] * 10, [[False] * 10 + [True] * 10, [False] * 20, [False, True] * 10]
    assert gold.kl_chunk_rows(len(tokens)) == [16, 3, 1]
    levels = [0.001 * (t + 1) for t in range(19)]  # The KL of target t + 1.
    teacher, student = [], []
    for i, mask in enumerate(masks):
        path = tmp_path / f"window-{i}.npy"
        teacher.append(gold.score_window(_probe([[log(0.5)] * 2] * 20), tokens, path, None, completion_mask=mask))
        ref = dict(teacher[-1]["window"], path=str(path))
        rows = [_row(kl * (i + 1)) for kl in levels] + [_row(0.1)]
        student.append(gold.score_window(_probe(rows), tokens, None, ref, completion_mask=mask))
    scope = completion_scope(torch.tensor([tokens] * 3), torch.tensor(masks))
    arm, gold_teacher = gold.completion_metrics(student, student=True), gold.completion_metrics(teacher, student=False)
    held_out_metrics(gold_teacher, window_weights(gold_teacher, scope, "teacher"), scope, "teacher", student=False)
    held_out_metrics(arm, window_weights(arm, scope, "arm"), scope, "arm")
    scored = [kl * (i + 1) for i, mask in enumerate(masks) for kl, m in zip(levels, mask[1:]) if m]
    assert arm["completion_tokens_per_sample"] == [10, 0, 10] and isclose(arm["kl_mean"], fsum(scored) / 20, rel_tol=1e-12)
    digest = "a" * 64
    unit_shapes = {f"model.layers.{i}.mlp.down_proj": [128, 128, False] for i in range(2)}
    control_assignment = {layer: "URTQ1_KA3_MAAAA" for layer in unit_shapes}
    upper_assignment = {layer: "URTQ1_KA4_M0000" for layer in unit_shapes}
    receipt = dict(
        schema=PQX_SERVED_VALIDATION_SCHEMA,
        runtime_contract_sha256=RUNTIME["contract_sha256"],
        frontier_sha256=digest, point_id=digest, assignment_sha256=digest,
        scope_digest=digest, proposal_config_sha256=digest, exported_wire_sha256="3" * 64,
        serve_mode="resident",
        teacher_logits_sha256=digest, eval_window_count=len(masks), payload_bpp=4.25,
        # The served_arm mapping of an arm's metrics into its receipt.
        full_vocab_kl_mean=arm["kl_mean"], full_vocab_kl_stderr=arm["kl_stderr"], ppl=arm["ppl"],
        kl_tail={k: arm[k] for k in ("kl_p95", "kl_p99", "kl_max")}, live_resident_bytes=[8],
        solver_resident_by_rank=[8], resident_cap_bytes=None, native_dispatches=1, fallback_dispatches=0,
        verdict="pass",
        pqx=dict(
            lane="pqx", byte_population=PQX_PAYLOAD_BPP_SCOPE,
            runtime=dict((k, RUNTIME[k]) for k in ("package", "commit", "contract_sha256")) | {
                "wheel_sha256": APPROVED_WHEELS[RUNTIME["commit"]]["cuda-aarch64"]},
            fit_draw_sha256="7" * 64, eval_draw_sha256="8" * 64, draws_disjoint=True,
            gate_scope="bind_time_static_route_census",
            route_census={"urtq1": dict(native=3, fallback=0, plain=1)},
            allocator_census=dict(scope=ALLOCATOR_CENSUS_SCOPE, allocated_by_rank=[8],
                                  reserved_by_rank=[1032], max_reserved_delta_bytes=2 * 1024 * 1024),
            unit_shapes=unit_shapes,
            allowed_formats=["URTQ1_KA3_M0000", "URTQ1_KA3_MAAAA", "URTQ1_KA4_M0000"],
            selected=dict(fitted=True, reloaded=True, payload_bytes=16392, artifact_sha256="3" * 64,
                          assignment_sha256=digest, nll=2.0, ppl=arm["ppl"],
                          kl=arm["kl_mean"], kl_max=arm["kl_max"]),
            control=dict(fitted=True, reloaded=True, payload_bytes=15368, artifact_sha256="9" * 64,
                         assignment_sha256=codec.sha256(control_assignment), uniform_format="URTQ1_KA3_MAAAA",
                         assignment=control_assignment, next_rung_format="URTQ1_KA4_M0000",
                         next_rung_payload_bytes=17416, nll=2.01, ppl=7.6, kl=.032, kl_max=.17),
            upper_control=dict(fitted=True, reloaded=True, payload_bytes=17416, artifact_sha256="a" * 64,
                               assignment_sha256=codec.sha256(upper_assignment), uniform_format="URTQ1_KA4_M0000",
                               assignment=upper_assignment, nll=1.95, ppl=7.3, kl=.025, kl_max=.14),
        ),
    )
    parsed = PactV2ServedValidation.parse(codec.encoded(receipt))
    assert parsed.kl_tail == receipt["kl_tail"]
    assert (parsed.full_vocab_kl_mean, parsed.full_vocab_kl_stderr, parsed.ppl) == (arm["kl_mean"], arm["kl_stderr"], arm["ppl"])


def test_token_count_override_is_a_global_count_of_at_least_the_selected_positions():
    logits = torch.randn(1, 4, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    mask, silent = torch.tensor([[True, False, True, False]]), torch.zeros(1, 4, dtype=torch.bool)
    for offset in ({}, dict(global_row_offset=0)):
        # A microbatch with no priced position still takes the global count: its probe is exactly zero.
        probe = fisher_probe_scalar(logits, seed=1, token_scope="all", position_mask=silent, token_count_override=5,
                                    _probe=True, **offset)
        assert probe.shape == logits.shape and not probe.any()
        fisher_probe_scalar(logits, seed=1, token_scope="all", position_mask=mask, token_count_override=2, **offset)
        for bad in (0, -1, 1, True, 2.0):  # Two positions are priced.
            with pytest.raises(ValueError, match="token_count_override"):
                fisher_probe_scalar(logits, seed=1, token_scope="all", position_mask=mask, token_count_override=bad, **offset)
    with pytest.raises(ValueError, match="token_count_override"):  # Unmasked: every one of the four positions.
        fisher_probe_scalar(logits, seed=1, token_scope="all", token_count_override=3)


# -- 4. Stage 1 B2 over completion logits ------------------------------------------------------------------------------


def test_masked_probe_is_the_autograd_gradient_and_unbiased_for_the_masked_quadratic_form():
    generator = torch.Generator().manual_seed(6450)
    logits = torch.randn(2, 5, 6, generator=generator, dtype=torch.float64)
    delta = 0.1 * torch.randn(2, 5, 6, generator=generator, dtype=torch.float64)
    mask = torch.tensor([[False, True, True, False, False], [True, False, False, False, True]])
    leaf = logits.clone().requires_grad_(True)
    for seed, closed in zip(range(4), fisher_probe_logit_gradients(logits, seeds=range(4), token_scope="all",
                                                                   distribution="rademacher", position_mask=mask)):
        scalar = fisher_probe_scalar(leaf, seed=seed, token_scope="all", distribution="rademacher", position_mask=mask)
        assert torch.equal(closed, torch.autograd.grad(scalar, leaf)[0])
        assert not closed[~mask].any() and closed[mask].abs().sum() > 0
    draws = 20000
    values = [0.5 * float((fisher_probe_scalar(logits, seed=s, token_scope="all", position_mask=mask, _probe=True)
                          * delta).sum()) ** 2 for s in range(draws)]
    expected = float(fisher_quadratic_form(logits, delta, token_scope="all", position_mask=mask))
    # Four standard errors of a mean of squared Gaussians (variance 2 m^2 per draw).
    assert abs(fsum(values) / draws - expected) < 4 * sqrt(2 / draws) * expected
    # A perturbation at masked positions only has zero masked Fisher cost.
    assert float(fisher_quadratic_form(logits, delta * ~mask[..., None], token_scope="all", position_mask=mask)) == 0.0
    assert isclose(float(fisher_quadratic_form(logits, delta, token_scope="all", position_mask=torch.ones(2, 5, dtype=torch.bool))),
                   float(fisher_quadratic_form(logits, delta, token_scope="all")), rel_tol=1e-6)
    for bad in (mask.long(), mask[:1], torch.zeros_like(mask)):
        with pytest.raises(ValueError, match="position_mask"):
            fisher_quadratic_form(logits, delta, token_scope="all", position_mask=bad)


def test_b2_protocol_binds_the_completion_count_of_a_completion_scoped_draw():
    from prismaquant.pact_continuous_surface import measurement_protocol

    doc = dict(total_seqs=2, k_probes=4, seed_base=1, seq_len=3, token_scope="all", probe_distribution="rademacher",
               temperature=1.0, components=["W", "A", "WA"])
    assert measurement_protocol(doc) == (2, 4, 1, 3, "all", "rademacher", 1.0, ["W", "A", "WA"])  # As before #6450.
    masked = doc | dict(token_scope="completion", completion_tokens=3)
    assert measurement_protocol(masked) == (2, 4, 1, 3, "completion", "rademacher", 1.0, ["W", "A", "WA"], 3)
    assert measurement_protocol(masked) != measurement_protocol(masked | dict(completion_tokens=4))
    for bad in (doc | dict(completion_tokens=3), masked | dict(completion_tokens=0), masked | dict(completion_tokens=True),
                {k: v for k, v in masked.items() if k != "completion_tokens"}):
        with pytest.raises(ValueError, match="completion_tokens"):
            measurement_protocol(bad)


def test_causal_prompt_inputs_carry_completion_cotangents():
    """Logit ``t`` of a causal model reads inputs ``0..t``: masking a prompt logit leaves its input's gradient."""
    x = torch.randn(1, 6, 4, generator=torch.Generator().manual_seed(1), dtype=torch.float64, requires_grad=True)
    weight = torch.randn(4, 5, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    logits = x.cumsum(1) @ weight
    mask = torch.tensor([[False, False, True, True, False, False]])
    scalar = fisher_probe_scalar(logits, seed=3, token_scope="all", position_mask=mask)
    grad, = torch.autograd.grad(scalar, x)
    assert grad[0, :4].abs().sum(-1).min() > 0  # Prompt inputs before a completion logit.
    assert not grad[0, 4:].any()  # Inputs after the last completion logit.


def test_noise_floor_adds_the_bisect_rms_scaled_noise_and_is_exactly_zero_without_it():
    from prismaquant.kl_fisher import forward_kl_per_token

    torch.manual_seed(0)
    embed = torch.nn.Embedding(11, 8).to(torch.bfloat16)
    head = torch.nn.Linear(8, 11, bias=False).to(torch.bfloat16)

    class Pair(torch.nn.Module):  # An embedding whose hook output is a tuple.
        weight = embed.weight

        def forward(self, ids):
            return embed(ids), None

    class Model(torch.nn.Module):
        def __init__(self, lookup):
            super().__init__()
            self.lookup, self.head = lookup, head

        def get_input_embeddings(self):
            return self.lookup

        def forward(self, input_ids, use_cache):
            out = self.lookup(input_ids)
            return SimpleNamespace(logits=self.head((out if torch.is_tensor(out) else out[0]).cumsum(1)))

    model = Model(embed).train()
    ids = torch.randint(0, 11, (3, 7), generator=torch.Generator().manual_seed(4))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 4:] = True
    zero = measure_teacher_noise_floor(model, ids, mask, sigma=0.0)
    assert (zero["all_token_kl_mean"], zero["completion_kl_mean"], zero["prompt_kl_mean"]) == (0.0, 0.0, 0.0)
    assert (zero["completion_token_count"], zero["prompt_token_fraction"]) == (9, 9 / 18) and model.training
    first = measure_teacher_noise_floor(model, ids, mask)
    assert first == measure_teacher_noise_floor(Model(Pair()), ids, mask) and first["sigma"] == 3e-3 and first["seed"] == 1000
    # The oracle: window i adds sigma * rms * N(0, 1) from a generator seeded 1000 + i (the bisect's probe.py).
    sums = {True: [], False: []}
    with torch.no_grad():
        for i, (row, scored) in enumerate(zip(ids, mask[:, 1:].tolist())):
            e = embed(row[None])
            noise = torch.randn(e.shape, generator=torch.Generator().manual_seed(1000 + i))
            noisy = (e.float() + 3e-3 * e.float().pow(2).mean(-1, keepdim=True).sqrt() * noise).to(e.dtype)
            p, q = (head(x.cumsum(1))[0, :-1].double().log_softmax(-1) for x in (e, noisy))
            for value, s in zip(forward_kl_per_token(q, p).tolist(), scored):
                sums[s].append(max(0.0, value))
    assert first["completion_kl_mean"] == fsum(sums[True]) / 9 > 0 and first["prompt_kl_mean"] == fsum(sums[False]) / 9
    assert 0 <= first["prompt_share_of_kl"] <= 1 and measure_teacher_noise_floor(model, ids, mask, seed=1) != first
    for bad, kwargs in ((torch.zeros_like(mask), {}), (mask[:, :1], {}), (mask, dict(sigma=float("nan"))),
                        (mask, dict(sigma=-1.0))):
        with pytest.raises(ValueError, match="completion target|sigma"):
            measure_teacher_noise_floor(model, ids if bad.shape == ids.shape else ids[:, :1], bad, **kwargs)
