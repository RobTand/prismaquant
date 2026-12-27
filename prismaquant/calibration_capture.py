"""Collect or verify calibration statistics on a resident or streamed model."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

from . import calibration_forward, calibration_capture_cache as store
from .calibration_census import calibration_census
from .calibration_census import (
    CaptureRoster, ExpertPopulation, capture_layer_scope, capture_roster,
    census_max_abs, census_token_counts, load_calibration_census, load_capture_selection,
    pinned_roster_block, require_capture_population, require_census_draw,
    resolve_capture_groups, selected_capture_unit_names,
)
from .calibration_data import calibration_identity
from .calibration_requests import (
    CaptureJoinRequest, CapturePrepRequest, CaptureQuantum, CaptureRequest, CaptureScopeRequest,
    CensusRequest, capture_chain_bookend_request, capture_scope_request, census_request,
    streamed_calibration_request,
)
from .cost_stage_checkpoint import atomic_write_bytes
from .digests import (
    DIRECT_ASCII_INDENT2_LAX, DIRECT_ASCII_SPACED_LAX, bytes_sha256hex, indent2_json_file_bytes,
)
from .expert_projection import checked_projected_units, project_capture_experts


def _calibration_tokens(model_path: str, n: int, seqlen: int, seed: int):
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    # Use the canonical repository: newer Hub URI validation rejects the
    # legacy namespace-free alias while resolving the dataset metadata.
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(data["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    generator = torch.Generator().manual_seed(int(seed))
    out = []
    for _ in range(int(n)):
        start = int(torch.randint(
            0, max(1, ids.shape[0] - seqlen - 1), (1,), generator=generator,
        ).item())
        out.append(ids[start:start + seqlen].unsqueeze(0))
    return out, text


def _calibration_parameters(request) -> dict[str, object]:
    """Draw metadata, separate from the CLI seed when a saved draw is supplied."""
    parameters: dict[str, object] = {"source": "wikitext-2-raw-v1/train", "split_role": "calibration",
                  "model": str(request.model), "seed": int(request.seed),
                  "nsamples": int(request.nsamples), "seqlen": int(request.seqlen)}
    receipt = request.calibration_input_receipt
    if receipt is not None:
        provenance = receipt["provenance"]
        parameters.update(source=provenance["source"], seed=provenance["seed"],
                          calibration_input=receipt)
    return parameters


def memory_admission_detail(*, plan_bytes, cap_bytes, baseline_bytes=None):
    """Show the plan, limit and available bytes at admission."""
    detail = dict(plan_bytes=int(plan_bytes), cap_bytes=int(cap_bytes))
    if baseline_bytes is not None:
        detail['baseline_bytes'] = int(baseline_bytes)
    detail['slack_bytes'] = (int(cap_bytes) - int(baseline_bytes or 0)
                             - int(plan_bytes))
    return detail


def _streamed_capture_identity(args, census, tokens, corpus_text, *, attention_implementation,
                               guard=None, release_read_pages=None, source_authentication=None,
                               unit_names=None):
    """The canonical capture identity of this draw over the census's source.

    Through a streamed capture's recording owner (PQ #1896) this is the
    traversal identity: nothing is hashed here, and the capture binds the
    digests of the bytes it read at its seal. A full-scope capture passes no
    ``unit_names`` and takes the unchanged full identity; a selected capture
    passes its explicit full-group unit scope, and the identity carries
    ``unit_scope="selected"`` with exactly those units' shape map.
    """
    if (census.get('model_load_contract') or {}).get('schema') != 'prismaquant.streaming_initialization.v1':
        raise RuntimeError('streamed capture requires a census from the qualified streaming source route')
    hi, lo = census_token_counts(census, {})
    calibration = calibration_identity(corpus_text, tokens, fit_tokens=hi,
        **_calibration_parameters(args), fit_tokens_min=lo)
    require_census_draw(census, calibration, where="streamed calibration capture")
    # The recorded witness describes the census. The new traversal's own
    # witness is compared at completion; no from-config model is stamped
    # as an already completed checkpoint load before it runs.
    return store.capture_identity(args.calibration_census, calibration=calibration,
        max_act_rows=args.max_act_rows, model_load_contract=census['model_load_contract'],
        attention_implementation=attention_implementation,
        **({} if unit_names is None else {'unit_names': unit_names}),
        resource_check=None if guard is None else guard.check,
        release_read_pages=guard is not None if release_read_pages is None else release_read_pages,
        source_authentication=source_authentication)


def _require_automatic_capture_recording(args):
    """The campaign's automatic recording decision, before original-source reads.

    Explicit descriptor-owner operations and selected capture reuse retain
    their existing contract. This seam owns automatic monolith and chain
    admission; source digests and stat/lifetime fences are not immutability.
    """
    if args.streaming and args.capture_calibration_out:
        store.require_automatic_capture_source_recording()


def run_capture_chain_join(request: CaptureJoinRequest) -> int:
    """Publish a completed chain after the existing automatic-source gate."""
    store.require_automatic_capture_source_recording()
    from . import capture_layer_chain as chain
    record = chain.join(request.capture_calibration_out,
                        census_path=request.calibration_census)
    print(f"[campaign] joined streamed calibration capture: {record['manifest']}", flush=True)
    return 0


def run_capture_chain_prep(request: CapturePrepRequest, saved_calibration) -> int:
    """Seal a chain's draw, source identity, scope and layer-boundary plan."""
    store.require_automatic_capture_source_recording()
    from . import capture_layer_chain as chain
    census = load_calibration_census(request.calibration_census, request=request)
    # The prep has no model: the selected scope is derived from the census's
    # own anchor groups, through the same helper the model rows confirm with.
    unit_names = None
    if request.units:
        unit_names = selected_capture_unit_names(
            load_capture_selection(request.units), request=request,
            resolved=census["anchor_groups"])
        print(f"[campaign] --units full-group capture takes {len(unit_names)} "
              "units of the census scope", flush=True)
    tokens, corpus_text = (saved_calibration if saved_calibration is not None else
                           _calibration_tokens(request.model, request.nsamples, request.seqlen, request.seed))
    # The prep reads no payload (PQ #1896): it seals the traversal identity,
    # the quanta record the digests of what they read, and the join binds them.
    with store.record_capture_source(request.calibration_census, model=request.model) as source:
        record = chain.prepare(request.capture_calibration_out, census_path=request.calibration_census,
            ranges=request.capture_chain_ranges, n_batches=len(tokens),
            boundary_storage=request.capture_chain_boundary_storage,
            identity=lambda: _streamed_capture_identity(request, census, tokens, corpus_text,
                attention_implementation=request.attention_implementation,
                source_authentication=source, unit_names=unit_names))
    print(f"[campaign] prepped streamed calibration capture chain: {record['path']}", flush=True)
    return 0


def _write_capture_load_execution(args, writer, *, guard, resources):
    """A verified-load capture row's replay and seal receipts, beside its cache."""
    if writer is None or writer.load_execution is None:
        return
    execution_record = dict(schema='prismaquant.capture_load_run.v1',
        replay=writer.load_execution, seal=writer.seal_load_execution,
        resources=resources, memory_guard=None if guard is None else guard.snapshot())
    atomic_write_bytes(Path(args.cache_dir)/'capture-load-execution.json',
        (DIRECT_ASCII_INDENT2_LAX.text(execution_record)+'\n').encode())


def run_census(request: CensusRequest, *, counts, maxima, groups,
               dense_targets, expert_targets, shapes, identity, expert_projection,
               model_load_contract, attention_implementation, capture_runtime,
               pinned_roster, expected_units) -> int:
    """Publish the counted scope only when every expected unit was observed."""
    payload = calibration_census(
        counts, maxima, args=request, groups=groups,
        dense_targets=dense_targets,
        expert_targets=expert_targets,
        shapes=shapes,
        identity=identity, expert_projection=expert_projection,
        model_load_contract=model_load_contract,
        attention_implementation=attention_implementation, capture_runtime=capture_runtime,
        pinned_roster=pinned_roster)
    if not payload["counts"] or set(payload["max_abs"]) != set(payload["counts"]):
        raise RuntimeError("the census requires counts and maxima for the same nonempty scope")
    if set(payload["counts"]) != set(expected_units):
        raise RuntimeError(
            "the census did not observe every unit in scope: missing "
            + ", ".join(sorted(set(expected_units) - set(payload["counts"]))))
    out = Path(request.census_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out, indent2_json_file_bytes(payload))
    print(f"[campaign] wrote {out}: {len(payload['counts'])} units, rows "
          f"{min(payload['counts'].values())}..{max(payload['counts'].values())}, "
          f"{len(payload['anchor_groups'])} anchor groups", flush=True)
    return 0


def run_streamed_calibration(request: CensusRequest | CaptureRequest, runner, profile, *, population,
                              dense_targets, expert_targets, scope_groups,
                              tokens, corpus_text, census,
                              attention_implementation, capture_runtime,
                              pinned_roster=None,
                              capture_guard=None):
    """Wire canonical collection to the existing resident layer traversal.

    A capture reads its source once (PQ #1896): the runner reads through the
    recording owner that hashes each file at its first payload read, and the
    seal binds those digests. ``capture_guard`` is the bounded capture's
    memory guard, created before the runner so the owner's hashes check it.
    """
    import torch
    from .routed_experts import refresh_packed_expert_projections
    from .output_head import is_lm_head_name

    capture = request if isinstance(request, CaptureRequest) else None
    targets = [*dense_targets, *expert_targets]
    modules = dict(runner.model.named_modules())
    selected_expert_targets = set(expert_targets)
    selected_members = {member.qname: member for member in population.members
                        if member.qname in selected_expert_targets}
    weights = {name: modules[name].weight for name in dense_targets}
    weights.update({name: member.weight for name, member in selected_members.items()})
    shapes = {name: list(weight.shape) for name, weight in weights.items()}
    # The capture's unit scope is the whole selection's, before a quantum
    # narrows ``targets`` to its own layer range: the prep sealed exactly
    # this identity, and every quantum must re-derive the same one.
    capture_unit_names = sorted(targets) if (capture is not None and capture.units) else None
    names_by_layer = {}
    for name in targets:
        layer = None if is_lm_head_name(name, profile) else runner.layer_index_for_qname(name)
        names_by_layer.setdefault(layer, []).append(name)
    projection = snapshot = None
    if population.declared:
        if census is None:
            from .checkpoint_identity import SourceSnapshot
            from .file_identity import file_stat_signature
            snapshot = SourceSnapshot(Path(request.model), lambda path: file_stat_signature(path.stat()))
        elif not census.get("expert_projection"):
            raise RuntimeError("the census lacks the declared expert projection")
        projection, _ = project_capture_experts(
            population, weights=weights, model_path=request.model, measured=set(),
            projection=None if census is None else census["expert_projection"], source_snapshot=snapshot)
    del weights

    capture_policy = 'legacy' if capture is None else capture.streaming_capture_policy
    shared_capture = capture_policy in ('shared-inputs-release-v1', 'shared-inputs-bounded-v1')
    bounded_capture = capture_policy == 'shared-inputs-bounded-v1'
    capture_load_policy = None if capture is None else capture.capture_load_policy
    guard = capture_guard
    if guard is None and bounded_capture and runner.device.type == 'cuda':
        from .memory_management import CaptureMemoryGuard
        guard = CaptureMemoryGuard(runner.device)
    if guard is not None:
        guard.check('before_capture_identity')
    source = runner.context.source_authentication
    # A capture chain quantum (PQ #1885) runs layers [start, stop) of this
    # same traversal; everything else about the capture is unchanged.
    quantum = None
    if capture is not None and isinstance(capture.phase, CaptureQuantum):
        from .capture_layer_chain import ChainQuantum
        quantum = ChainQuantum(capture.capture_calibration_out, capture.phase.layer_range,
                               num_layers=runner.num_layers,
                               source_authentication=runner.context.source_authentication)
    layer_stop = runner.num_layers if quantum is None else quantum.stop
    terminal_names = names_by_layer.get(None, ())
    if quantum is not None:
        targets = [name for layer in range(quantum.start, quantum.stop)
                   for name in names_by_layer.get(layer, ())]
        if quantum.last:
            targets.extend(terminal_names)
    writer = None
    if census is not None:
        # The capture reads its source once (PQ #1896): the runner reads
        # through a recording owner, which hashes each file at its first
        # payload read through the descriptor its tensors are read through.
        # The identity binds no digests yet; the seal (or the chain's join)
        # binds what was read.
        if not getattr(source, 'is_recording', False):
            raise RuntimeError('a streamed capture reads its source through its recording owner')
        identity = _streamed_capture_identity(request, census, tokens, corpus_text,
            attention_implementation=attention_implementation, source_authentication=source,
            unit_names=capture_unit_names)
        if quantum is not None:
            identity = quantum.require_identity(identity, n_batches=len(tokens))
        writer = store.CaptureWriter(capture.capture_calibration_out,
            census_path=capture.calibration_census, identity=identity,
            release_file_pages=bounded_capture,
            resource_check=None if guard is None else guard.check,
            verified_load_policy=capture_load_policy)

    if shared_capture and writer is None:
        raise RuntimeError('shared-inputs-release-v1 requires streamed calibration capture')
    counts, maxima, telemetry = {}, {}, []
    if guard is not None:
        from .autoscale import streamed_calibration_resources
        resources = streamed_calibration_resources(request.model, unit_shapes=shapes,
            counts=census['counts'], nsamples=request.nsamples, seqlen=request.seqlen,
            max_act_rows=capture.max_act_rows, cache_slots=capture.streaming_cache_slots,
            prefetch_workers=capture.streaming_prefetch_workers,
            headroom_gb=capture.streaming_cache_headroom_gb, capture_policy=capture_policy,
            capture_load_policy=capture_load_policy,
            source_recording=getattr(source, 'is_recording', False))
        if resources['memory_bytes'] > guard.cap_bytes:
            # The numbers, not just the verdict: a row that dies here is
            # otherwise diagnosable only by unpickling a completed row's
            # cost.pkl (RobTand/prismaquant#522). This predicate is the
            # capture path's, so it carries no baseline term -- the guard has
            # taken no reading yet.
            raise RuntimeError(
                'capture cgroup budget is smaller than its checked phase plan: '
                + DIRECT_ASCII_SPACED_LAX.text(memory_admission_detail(
                    plan_bytes=resources['memory_bytes'],
                    cap_bytes=guard.cap_bytes)))
        if 'source_retained_page_bytes' in resources:
            # Clean page cache, outside the plan (PQ #1896). Past the slack the
            # kernel reclaims retained pages and their ranges are read again,
            # so this line says whether the source can be read once.
            print(json.dumps({'capture_source_retained_pages': {
                'retained_bytes': resources['source_retained_page_bytes'],
                'slack_bytes': guard.cap_bytes - resources['memory_bytes']}}), flush=True)
        additional = max(sum(value for key, value in phase.items() if key not in
            ('nonbody_source_bytes', 'declared_headroom_bytes'))
            for phase in resources['phases'].values())
        guard.check('before_capture_source_traversal', reserve_bytes=additional)
    runner.context.begin_source_initialization_audit()

    def visit(layer, forward_batch):
        names = names_by_layer.get(layer, [])
        if bounded_capture and layer is not None:
            # No loader allocation can race with growing capture tensors.
            runner.context.settle_prefetched_layers(range(
                layer+1, min(layer_stop, layer+1+runner.prefetch_lookahead)))
        members = [selected_members[name] for name in names if name in selected_members]
        live = refresh_packed_expert_projections(members, profile)
        if live:
            checked_projected_units(projection['stacks'],
                weights={m.qname: m.weight for m in live}, model_path=request.model,
                source=projection['producer']['source'], measured={m.qname for m in live},
                resource_check=None if guard is None else guard.check,
                release_source_pages=guard is not None,
                # Every source read of a capture goes through its recording owner.
                **({} if source is None else {'source_authentication': source}))
        # The source identity check is complete. The collector creates its own
        # live views; this caller must not pin old packed storage through return.
        del live
        completed_source_released = False
        settled_prefetch = None
        def release_completed_source():
            nonlocal completed_source_released, settled_prefetch
            if bounded_capture:
                settled_prefetch = runner.context.settle_prefetched_layers(range(
                    layer+1, min(layer_stop, layer+1+runner.prefetch_lookahead)))
            runner.context.release_completed_layer(layer)
            completed_source_released = True

        expected_groups = None
        if bounded_capture:
            from .routed_experts import declared_shared_capture_groups
            expected_groups = declared_shared_capture_groups({name: shapes[name] for name in names}, profile)
            if guard is not None:
                capture_bytes = sum(4*(shapes[name][1]**2+capture.max_act_rows*shapes[name][1])
                                    for name in expected_groups)
                guard.check('before_capture_tensor_growth', reserve_bytes=capture_bytes)
        def checked_forward(batch):
            guard.check('before_capture_forward')
            value = forward_batch(batch)
            guard.check('after_capture_forward')
            return value

        before = time.perf_counter()
        acts, hessians, rows, amax = calibration_forward.capture_activation_statistics(runner.model, names, tokens,
            capture.max_act_rows if writer is not None else 0, runner.device,
            want_hessian=writer is not None, profile=profile,
            forward_batch=forward_batch if guard is None else checked_forward,
            shared_packed_inputs=shared_capture,
            on_forwards_complete=release_completed_source if shared_capture and layer is not None else None,
            expected_shared_input_groups=expected_groups,
            direct_input=layer is None,
            resource_check=None if guard is None else guard.check)
        collected = time.perf_counter()
        counts.update(rows)
        maxima.update(amax)
        if writer is not None:
            writer.write(acts=acts, hessians=hessians, counts=rows, maxima=amax)
        if quantum is not None and layer is not None:
            from .joint_run_progress import log_progress
            log_progress(layer - quantum.start + 1, "capture", unit="layers")
        flushed = time.perf_counter()
        record = dict(layer=layer, units=len(names), capture_policy=capture_policy,
            completed_source_released=completed_source_released, collect_seconds=collected-before,
            flush_seconds=flushed-collected,
            capture_tensor_bytes=sum(t.numel()*t.element_size()
                for t in [*acts.values(), *hessians.values()] if t is not None))
        if bounded_capture:
            record['settled_prefetch'] = settled_prefetch
            record['physical_memory_guard'] = None if guard is None else guard.snapshot()
        telemetry.append(record)
        del acts, hessians
        if runner.device.type == 'cuda':
            torch.cuda.empty_cache()
        if guard is not None:
            record['released_capture_memory'] = guard.check('after_capture_output_release')
        print(json.dumps({'streamed_calibration_layer': record}), flush=True)

    try:
        if quantum is None:
            runner.visit_layer_batches(tokens, visit, tail_visitor=visit if terminal_names else None)
        else:
            with quantum.owner():
                runner.visit_layer_batches(tokens, visit, start=quantum.frontier(),
                    stop_layer=quantum.stop, boundary_consumer=quantum.boundary_consumer(),
                    tail_visitor=visit if terminal_names and quantum.last else None)
                if set(counts) != set(targets) or any(value <= 0 for value in counts.values()):
                    raise RuntimeError('capture chain quantum did not observe every unit of its layers')
                # The census checks hold per unit, so the quanta's union is the monolith's.
                census_token_counts(census, counts)
                census_max_abs(census, maxima)
                fragment = quantum.complete(
                    witness=runner.context.source_selected_initialization_witness(
                        range(quantum.start, quantum.stop)),
                    verified=writer.verify_entries(targets), terminal_names=terminal_names)
    except BaseException:
        if guard is not None:
            failure = dict(completed_layers=telemetry, physical_memory_guard=guard.snapshot())
            atomic_write_bytes(Path(request.cache_dir)/'capture-memory-refusal.json',
                (DIRECT_ASCII_INDENT2_LAX.text(failure)+'\n').encode())
        raise
    if quantum is not None:
        _write_capture_load_execution(request, writer, guard=guard,
                                      resources=resources if guard is not None else None)
        Path(request.cache_dir, 'streamed-calibration-telemetry.json').write_text(
            DIRECT_ASCII_INDENT2_LAX.text(telemetry)+'\n')
        print(f"[campaign] capture chain layers {quantum.start}:{quantum.stop} complete: "
              f"{fragment}", flush=True)
        return 0
    contract = runner.context.source_initialization_contract()
    if set(counts) != set(targets) or any(value <= 0 for value in counts.values()):
        raise RuntimeError('streamed calibration did not observe every in-scope unit')
    hi, lo = census_token_counts(census, counts)
    calibration = calibration_identity(corpus_text, tokens, fit_tokens=hi,
        **_calibration_parameters(request), fit_tokens_min=lo)
    if writer is not None:
        census_max_abs(census, maxima)
        # The files the forward never read (MTP sidecars, tokenizer assets)
        # are hashed now; every other digest was recorded by its read.
        source_receipt = source.authenticate_complete_source()
        receipt = writer.finish(model_load_contract=contract,
                                source_files=source.recorded_source_files())
        _write_capture_load_execution(request, writer, guard=guard,
                                      resources=resources if guard is not None else None)
        atomic_write_bytes(Path(request.cache_dir)/'capture-source-authentication.json',
                           indent2_json_file_bytes(source_receipt))
        print(f"[campaign] complete streamed calibration capture: {receipt}", flush=True)
    else:
        if snapshot is not None:
            snapshot.require_unchanged()
        run_census(request, counts=counts, maxima=maxima, groups=scope_groups,
            dense_targets=dense_targets, expert_targets=expert_targets, shapes=shapes,
            identity=calibration, expert_projection=projection, model_load_contract=contract,
            attention_implementation=attention_implementation, capture_runtime=capture_runtime,
            pinned_roster=pinned_roster, expected_units=targets)
    telemetry_path = Path(request.cache_dir)/'streamed-calibration-telemetry.json'
    telemetry_path.write_text(DIRECT_ASCII_INDENT2_LAX.text(telemetry)+'\n')
    return 0


def _prefetch_selected_capture(args, *, expected_identity, census, names, device,
                               resources, guard=None):
    """Use the existing resident prefetch and publish its separate load receipt."""
    from .exact_activation_contract import normalize_verified_activation_load
    policy = normalize_verified_activation_load(args.capture_load_policy)
    execution = {} if policy is not None else None
    values, capture = store.prefetch_capture(args.calibration_cache,
        expected_identity=expected_identity, census=census, census_path=getattr(args, "calibration_census", None), names=names, device=device,
        expected_sha256=args.calibration_cache_sha256,
        resource_check=None if guard is None else guard.check, release_file_pages=True,
        **(dict(verified_load_policy=policy, load_execution=execution) if policy is not None else {}))
    if execution is None:
        return values, capture, None
    return values, capture, _publish_capture_load_execution(
        args.cache_dir, capture=capture, execution=execution, resources=resources, guard=guard)


def _publish_capture_load_execution(cache_dir, *, capture, execution, resources, guard=None):
    """Keep each verified load receipt under its content digest."""
    record = dict(schema='prismaquant.capture_load_run.v1', capture=capture,
        prefetch=execution, resources=resources,
        memory_guard=None if guard is None else guard.snapshot())
    raw = indent2_json_file_bytes(record)
    digest = bytes_sha256hex(raw)
    output = Path(cache_dir)/f'capture-load-execution-{digest}.json'
    atomic_write_bytes(output, raw)
    return dict(path=str(output.resolve()), sha256=digest)


def main(argv: "Sequence[str] | None" = None) -> int:
    from contextlib import ExitStack
    from .io_spans import CaptureWaitTelemetry
    with CaptureWaitTelemetry() as waits, ExitStack() as source_scope:
        result = _main(argv, source_scope=source_scope, waits=waits)
        waits.returncode = result
        return result


@dataclass(frozen=True, slots=True)
class ResolvedCaptureScope:
    """The whole census and the complete groups selected for this capture."""
    population: ExpertPopulation
    roster: CaptureRoster
    pinned_roster: dict | None
    dense_targets: list[str]
    expert_targets: list[str]
    expert_members: dict
    census_dense_targets: list[str]
    census_expert_targets: list[str]
    scope_groups: dict[str, list[str]]
    census: dict | None
    census_only: bool
    selection: dict | None
    selected_groups: list[str]


def resolve_capture_scope(request: CaptureScopeRequest, model, profile, *,
                          selected_capture_census=None, capture_unit_names=None) -> ResolvedCaptureScope:
    """Resolve the same scope for resident and streamed capture."""
    census_only = bool(request.census_out)
    if census_only and request.units:
        raise RuntimeError(
            "--census-out takes the whole scope; it cannot be narrowed by --units")
    if census_only and request.calibration_census:
        raise RuntimeError("--census-out writes a census; it does not read one")

    population = (ExpertPopulation(members=(), declared={}, packed_in_scope={},
                                   omitted_outside_layer_stride={})
                  if request.pinned_roster_only else
                  require_capture_population(model, profile, request.layer_stride))
    roster = capture_roster(profile.campaign_dense_owner_names(model), profile,
                            allow_pinned=request.allow_pinned, pinned_roster_only=request.pinned_roster_only)
    pinned_roster = pinned_roster_block(request, roster)
    dense = capture_layer_scope(roster.dense, request.layer_stride)
    experts = population.qnames
    members = {member.qname: member for member in population.members}
    groups = resolve_capture_groups([*dense, *experts], profile=profile, expert_members=members)
    census = selected_capture_census
    if census is None and request.calibration_census:
        census = load_calibration_census(request.calibration_census, request=request)
    if census is not None:
        if (set(census["counts"]) != set(dense).union(experts) or census["anchor_groups"] != groups
                or census.get("pinned_roster") != pinned_roster):
            raise RuntimeError("calibration census scope differs from the loaded model")
        modules = dict(model.named_modules())
        shapes = {name: list(modules[name].weight.shape) for name in dense}
        shapes.update({name: list(member.weight.shape) for name, member in members.items()})
        if census["unit_shapes"] != shapes:
            raise RuntimeError("calibration census geometry differs from the loaded model")
        if bool(population.declared) != bool(census.get("expert_projection")):
            raise RuntimeError("calibration census expert projection differs from the loaded model")
    selection = None
    selected = sorted(groups)
    if request.units:
        selection = load_capture_selection(request.units)
        confirmed = selected_capture_unit_names(selection, request=request, resolved=groups)
        if capture_unit_names is not None and confirmed != capture_unit_names:
            raise RuntimeError(f"--units {request.units}: the loaded scope differs from the census selection")
        selected = [entry["key"] for entry in selection["groups"]]
    keep = {name for key in selected for name in groups[key]}
    return ResolvedCaptureScope(
        population=population, roster=roster, pinned_roster=pinned_roster,
        dense_targets=[name for name in dense if name in keep],
        expert_targets=[name for name in experts if name in keep],
        expert_members={name: member for name, member in members.items() if name in keep},
        census_dense_targets=dense, census_expert_targets=experts, scope_groups=groups,
        census=census, census_only=census_only, selection=selection, selected_groups=selected)


def run_loaded_capture(args, model, profile, *, scope, tokens, corpus_text,
                       vision_pixels, vision_targets, device, capture_identity,
                       model_load_contract, attention_implementation, capture_runtime):
    """Measure the resident draw once and publish the census or its capture."""
    census, census_only = scope.census, scope.census_only
    targets = [*scope.dense_targets, *scope.expert_targets]
    projection = None
    if scope.population.declared:
        projection, _ = project_capture_experts(
            scope.population, model_path=args.model, measured=set(scope.expert_targets),
            weights={name: member.weight for name, member in scope.expert_members.items()},
            projection=None if census is None else census["expert_projection"])
    vision_forward = {}
    if vision_pixels is not None:
        pixels = vision_pixels.to(device=device)

        def forward_images(grid):
            return model.get_image_features(pixel_values=pixels, image_grid_thw=grid)

        vision_forward = {"forward_batch": forward_images}
    acts, hessians, hessian_rows, act_max_abs = calibration_forward.capture_activation_statistics(
        model, targets, tokens, 0 if census_only else args.max_act_rows, device,
        want_hessian=not census_only, profile=profile, **vision_forward)
    if vision_forward:
        del vision_forward, forward_images, pixels
    missing_vision = sorted(name for name in vision_targets.intersection(targets)
                            if not hessian_rows.get(name) or (not census_only and acts.get(name) is None))
    if missing_vision:
        raise RuntimeError("vision calibration observed no scoring rows for " + ", ".join(missing_vision))
    hessian_token_count, hessian_token_min = census_token_counts(census, hessian_rows)
    hessian_identity = calibration_identity(
        corpus_text, tokens, fit_tokens=int(hessian_token_count),
        **_calibration_parameters(args), fit_tokens_min=int(hessian_token_min))
    if census is not None:
        require_census_draw(census, hessian_identity,
                            where=f"--calibration-census {args.calibration_census}")
        census_max_abs(census, act_max_abs)
    if args.capture_calibration_out:
        calibration_cache = store.publish_capture(
            args.capture_calibration_out, census_path=args.calibration_census,
            identity=capture_identity, acts=acts, hessians=hessians,
            counts=hessian_rows, maxima=act_max_abs)
        print(f"[campaign] complete calibration capture: {calibration_cache}", flush=True)
        return 0
    modules = dict(model.named_modules())
    shapes = {name: modules[name].weight.shape for name in scope.dense_targets}
    shapes.update({name: member.weight.shape for name, member in scope.expert_members.items()})
    return run_census(census_request(args), counts=hessian_rows, maxima=act_max_abs,
        groups=scope.scope_groups, dense_targets=scope.dense_targets,
        expert_targets=scope.expert_targets, shapes=shapes,
        identity=hessian_identity, expert_projection=projection,
        model_load_contract=model_load_contract, attention_implementation=attention_implementation,
        capture_runtime=capture_runtime, pinned_roster=scope.pinned_roster, expected_units=targets)


def _main(argv, *, source_scope, waits) -> int:
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    import torch

    from .calibration_cli import capture_argument_parser
    ap = capture_argument_parser(description=__doc__)
    args = ap.parse_args(argv)
    if sum(map(bool, (args.census_out, args.capture_calibration_out, args.calibration_cache))) != 1:
        ap.error("choose one of --census-out, --capture-calibration-out or --calibration-cache")
    if args.census_out and (args.units or args.calibration_census):
        ap.error("--census-out requires the whole scope and cannot read --units or --calibration-census")
    calibration_options = (args.calibration_input, args.calibration_input_sha256,
                           args.calibration_corpus)
    if any(value is not None for value in calibration_options) and not all(calibration_options):
        ap.error("--calibration-input, --calibration-input-sha256 and --calibration-corpus go together")
    if bool(args.vision_calibration) != bool(args.vision_calibration_sha256):
        ap.error("--vision-calibration and --vision-calibration-sha256 go together")
    args.calibration_input_receipt = None
    saved_calibration = None
    vision_pixels = None
    if args.vision_calibration:
        if args.streaming or not args.pinned_roster_only or any(calibration_options):
            ap.error("--vision-calibration requires a resident --pinned-roster-only scope and its own draw")
        from .calibration_data import load_vision_calibration
        from .visual_linears import VISION_CALIBRATION_SCHEMA

        digest = args.vision_calibration_sha256
        vision_pixels, grid = load_vision_calibration(args.vision_calibration, expected_sha256=digest)
        args.nsamples = grid.shape[0]
        args.calibration_input_receipt = {
            "schema": VISION_CALIBRATION_SCHEMA, "artifact_sha256": digest,
            "provenance": {"source": "glm-preprocessed-images", "seed": args.seed},
        }
        image_calibration = ([grid], VISION_CALIBRATION_SCHEMA + ":" + digest)
    if args.calibration_input is not None:
        from .calibration_data import load_calibration_corpus, load_calibration_input
        ids, receipt = load_calibration_input(args.calibration_input,
            expected_sha256=args.calibration_input_sha256,
            n_samples=args.nsamples, seqlen=args.seqlen)
        provenance = receipt["provenance"]
        if type(provenance.get("seed")) is not int:
            raise ValueError("exact calibration provenance requires an integer seed")
        if not isinstance(provenance.get("source"), str) or not provenance["source"].strip():
            raise ValueError("exact calibration provenance requires a nonempty source")
        if provenance.get("model") != str(args.model):
            raise ValueError("exact calibration provenance model differs from this campaign")
        corpus_text = load_calibration_corpus(args.calibration_corpus,
            expected_sha256=provenance.get("text_sha256"))
        saved_calibration = (list(ids.split(1, dim=0)), corpus_text)
        args.calibration_input_receipt = receipt
    from .exact_activation_contract import normalize_verified_activation_load
    try:
        args.capture_load_policy = normalize_verified_activation_load(args.capture_load_policy)
    except ValueError as exc:
        ap.error(str(exc))
    if args.streaming_capture_policy != "legacy" and not (args.streaming and args.capture_calibration_out):
        ap.error("--streaming-capture-policy requires --streaming and --capture-calibration-out")
    selected_source = bool(args.streaming and args.units and args.calibration_cache
                           and args.calibration_cache_sha256
                           and not (args.census_out or args.capture_calibration_out))
    if bool(args.source_identity_cache) != bool(args.source_identity_cache_sha256):
        ap.error('--source-identity-cache and --source-identity-cache-sha256 go together')
    if args.source_identity_cache and not selected_source:
        ap.error('--source-identity-cache requires selected streaming capture reuse')
    if args.source_snapshot_policy != 'whole-layer-v1' and not selected_source:
        ap.error('--source-snapshot-policy requires selected streaming capture reuse')
    if args.source_scope is not None and args.source_snapshot_policy != 'selected-tensors-v1':
        ap.error('--source-scope requires --source-snapshot-policy selected-tensors-v1')
    if args.pinned_roster_only and not args.allow_pinned:
        ap.error('--pinned-roster-only requires --allow-pinned')
    if args.capture_load_policy is not None and not (selected_source or (
            args.streaming and args.capture_calibration_out and
            args.streaming_capture_policy == 'shared-inputs-bounded-v1')):
        ap.error('--capture-load-policy requires streamed shared-inputs-bounded-v1 capture or hash-bound selected streaming reuse')
    if args.streaming and args.calibration_cache and not selected_source:
        ap.error("streaming reuse requires --units and --calibration-cache-sha256")
    if args.streaming and (args.streaming_cache_slots < 2 or args.streaming_prefetch_workers < 1):
        ap.error("streaming calibration requires at least two cache slots and one prefetch worker")
    if not args.attention_implementation:
        ap.error("canonical census/capture requires explicit --attention-implementation")
    if args.calibration_cache_sha256 and not args.calibration_cache:
        ap.error("--calibration-cache-sha256 requires --calibration-cache")
    if args.capture_calibration_out or args.calibration_cache:
        if not args.calibration_census:
            ap.error("capture/reuse requires --calibration-census")
        if args.max_act_rows < 1:
            ap.error("capture/reuse requires positive --max-act-rows")
    if args.capture_chain is not None:
        if not (args.streaming and args.capture_calibration_out):
            ap.error("--capture-chain requires --streaming and --capture-calibration-out")
        if bool(args.capture_layer_range) != (args.capture_chain == "quantum"):
            ap.error("--capture-layer-range is a capture chain quantum's, and every quantum names one")
        if any((value is not None) != (args.capture_chain == "prep")
               for value in (args.capture_chain_ranges, args.capture_chain_boundary_storage)):
            ap.error("--capture-chain-ranges and --capture-chain-boundary-storage are the "
                     "capture chain prep's, and the prep names both")
        from .capture_layer_chain import (CaptureChainRefused, parse_layer_range,
                                          parse_layer_ranges, require_layer_tiling)
        from .streamed_boundary_artifacts import check_boundary_storage
        try:
            if args.capture_layer_range is not None:
                args.capture_layer_range = parse_layer_range(args.capture_layer_range)
            if args.capture_chain_ranges is not None:
                args.capture_chain_ranges = require_layer_tiling(
                    parse_layer_ranges(args.capture_chain_ranges))
                check_boundary_storage(args.capture_chain_boundary_storage)
        except (CaptureChainRefused, ValueError) as exc:
            ap.error(str(exc))
    elif (args.capture_layer_range or args.capture_chain_ranges
          or args.capture_chain_boundary_storage is not None):
        ap.error("--capture-layer-range, --capture-chain-ranges and "
                 "--capture-chain-boundary-storage require --capture-chain")
    _require_automatic_capture_recording(args)
    if args.capture_chain in ("prep", "join"):
        # Neither runs a forward, so neither loads the model.
        request = capture_chain_bookend_request(args)
        if isinstance(request, CaptureJoinRequest):
            return run_capture_chain_join(request)
        return run_capture_chain_prep(request, saved_calibration)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    waits.start(args.out or Path(args.cache_dir) / "capture", device)
    if (args.streaming_capture_policy == "shared-inputs-bounded-v1" or selected_source) and device == "cuda":
        from .autoscale import require_bounded_capture_environment
        require_bounded_capture_environment(os.environ)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    source_authentication = None
    selected_guard = None
    waits.before_gpu_work()
    if selected_source:
        if device == "cuda":
            from .memory_management import CaptureMemoryGuard
            selected_guard = CaptureMemoryGuard(device)
        source_authentication = source_scope.enter_context(
            store.authenticate_selected_capture_source(
                args.calibration_census, args.calibration_cache,
                expected_sha256=args.calibration_cache_sha256, model=args.model,
                max_act_rows=args.max_act_rows, attention_implementation=args.attention_implementation,
                calibration_parameters={key: _calibration_parameters(args)[key]
                                        for key in ('nsamples', 'seqlen', 'seed')},
                resource_check=None if selected_guard is None else selected_guard.check,
                release_read_pages=True))
        if args.source_identity_cache:
            # Before the runner or any payload read: every shard the snapshot
            # reads then carries the campaign's proof instead of a fresh hash
            # under this GPU reservation (PQ #1497).
            source_authentication.adopt_identity_proof_or_hash(
                args.source_identity_cache, args.source_identity_cache_sha256)
    selected_capture_census = None
    capture_unit_names = None
    if args.capture_calibration_out and args.units:
        selected_capture_census = load_calibration_census(args.calibration_census, request=args)
        capture_unit_names = selected_capture_unit_names(
            load_capture_selection(args.units), request=args,
            resolved=selected_capture_census["anchor_groups"])
        print(f"[campaign] --units full-group capture takes {len(capture_unit_names)} "
              "units of the census scope", flush=True)

    capture_guard = None
    if args.streaming and args.capture_calibration_out:
        # A streamed capture reads its source once (PQ #1896): the runner
        # reads through a recording owner that hashes each file at its first
        # payload read, through the held descriptor the tensors are then read
        # through, and keeps its pages for them. A bounded capture's guard
        # exists before the runner so those hashes check it, and the owner
        # drops each file's pages after its last consumer.
        bounded = args.streaming_capture_policy == 'shared-inputs-bounded-v1'
        if bounded and device == 'cuda':
            from .memory_management import CaptureMemoryGuard
            capture_guard = CaptureMemoryGuard(device)
        page_policy = dict(resource_check=None if capture_guard is None else capture_guard.check,
                           release_read_pages=bounded)
        if args.capture_chain == "quantum":
            # A chain quantum's owner is bound to the prep's seal and stat
            # record; nothing it does not read is hashed (PQ #1885).
            from .capture_layer_chain import authenticate_quantum_source
            source_authentication = source_scope.enter_context(authenticate_quantum_source(
                args.capture_calibration_out, census_path=args.calibration_census,
                model=args.model, **page_policy))
        else:
            source_authentication = source_scope.enter_context(
                store.record_capture_source(
                    args.calibration_census, model=args.model, **page_policy))

    from .model_profiles import detect_profile
    profile = detect_profile(args.model)
    runner = None
    if args.streaming:
        from .cost_streaming import build_streamed_causal_lm
        runner = build_streamed_causal_lm(args.model, device=torch.device(device), dtype=torch.bfloat16,
            profile=profile, offload_folder=str(cache_dir/'source-offload'),
            max_cache_slots=args.streaming_cache_slots,
            prefetch_workers=args.streaming_prefetch_workers,
            cache_headroom_gb=args.streaming_cache_headroom_gb,
            prefetch_min_available_gb=args.streaming_cache_headroom_gb,
            prefetch_lookahead=args.streaming_cache_slots-1, require_prefetched_residency=True,
            attn_implementation=args.attention_implementation,
            **({'source_snapshot_only': True}
               if args.source_snapshot_policy == 'selected-tensors-v1' else {}),
            **({'source_scope': args.source_scope} if args.source_scope is not None else {}),
            **({'source_authentication': source_authentication} if source_authentication is not None else {}))
        source_scope.callback(runner.shutdown)
        model = runner.model
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map=device, trust_remote_code=False,
            attn_implementation=args.attention_implementation)
    model.eval()
    if saved_calibration is not None:
        # The decoder's vocabulary: a multimodal wrapper config (GLM-5.3's Glm5NextConfig) keeps
        # vocab_size on its text sub-config, and get_text_config() returns a text-only config
        # itself (#1913).
        config = model.config
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        vocab_size = getattr(text_config, "vocab_size", None)
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("exact calibration input requires a positive model vocab_size")
        if any(bool((batch >= vocab_size).any()) for batch in saved_calibration[0]):
            raise ValueError("exact calibration token IDs exceed the model vocabulary")
    model_load_contract = None
    import importlib.metadata
    from prismaquant import pretrained_initialization_contract
    if runner is None:
        model_load_contract = pretrained_initialization_contract(model)
    attention_implementation = model.config._attn_implementation
    if attention_implementation != args.attention_implementation:
        raise RuntimeError("loaded model attention backend differs from explicit request")
    capture_runtime = dict(torch=torch.__version__,cuda=torch.version.cuda,
        transformers=importlib.metadata.version("transformers"))

    scope = resolve_capture_scope(capture_scope_request(args), model, profile,
        selected_capture_census=selected_capture_census, capture_unit_names=capture_unit_names)
    census = scope.census
    dense_targets, expert_targets = scope.dense_targets, scope.expert_targets
    targets = [*dense_targets, *expert_targets]
    census_targets = [*scope.census_dense_targets, *scope.census_expert_targets]

    vision_prefixes = (tuple(root + "." for root in profile.visual_root_prefixes())
                       if profile.name == "glm5_next" else ())
    vision_targets = {name for name in census_targets if name.startswith(vision_prefixes)}
    if vision_targets and vision_pixels is None:
        raise RuntimeError("selected vision owners require --vision-calibration")
    if vision_pixels is not None:
        if not vision_targets or vision_targets != set(census_targets):
            raise RuntimeError("--vision-calibration requires an explicitly selected GLM vision-only scope")
        tokens, corpus_text = image_calibration
    elif saved_calibration is None:
        tokens, corpus_text = _calibration_tokens(
            args.model, args.nsamples, args.seqlen, args.seed)
    else:
        tokens, corpus_text = saved_calibration
    completed_capture = (Path(args.capture_calibration_out) / "capture_manifest.json"
                         if args.capture_calibration_out and args.capture_chain is None else None)
    completed_capture_reuse = completed_capture is not None and completed_capture.is_file()
    if runner is not None:
        if not selected_source and not completed_capture_reuse:
            return run_streamed_calibration(streamed_calibration_request(args), runner, profile,
                population=scope.population, dense_targets=dense_targets, expert_targets=expert_targets,
                scope_groups=scope.scope_groups, tokens=tokens, corpus_text=corpus_text, census=census,
                attention_implementation=attention_implementation, capture_runtime=capture_runtime,
                pinned_roster=scope.pinned_roster, capture_guard=capture_guard)
        model_load_contract = census["model_load_contract"]
    resources = None
    if selected_source:
        witness_schema = ('prismaquant.streaming_initialization.v1' if args.source_scope is None
                          else profile.source_scope(args.source_scope, args.model).load_contract_schema)
        if (census.get('model_load_contract') or {}).get('schema') != witness_schema:
            raise RuntimeError('selected source requires the qualified streaming census witness'
                               + ('' if args.source_scope is None else
                                  f' of source scope {args.source_scope!r} ({witness_schema})'))
        from .campaign_rows import selected_capture_resources
        resources = selected_capture_resources(args.model,
            cache_slots=args.streaming_cache_slots, prefetch_workers=args.streaming_prefetch_workers,
            source_snapshot_policy=args.source_snapshot_policy, source_scope=args.source_scope,
            unit_shapes={name: census["unit_shapes"][name] for name in targets},
            counts=census["counts"], max_act_rows=args.max_act_rows,
            capture_load_policy=args.capture_load_policy, headroom_gb=args.streaming_cache_headroom_gb)
        if selected_guard is not None:
            selected_guard.check("before_selected_capture_identity")
            baseline = selected_guard.baseline_bytes()
            if baseline + resources["memory_bytes"] > selected_guard.cap_bytes:
                raise RuntimeError("selected capture exceeds the cgroup limit: " +
                    DIRECT_ASCII_SPACED_LAX.text(memory_admission_detail(
                        plan_bytes=resources["memory_bytes"], cap_bytes=selected_guard.cap_bytes,
                        baseline_bytes=baseline)))

    capture_identity = None
    if census is not None:
        hi, lo = census_token_counts(census, {})
        bound_calibration = calibration_identity(
            corpus_text, tokens, fit_tokens=hi,
            **_calibration_parameters(args), fit_tokens_min=lo)
        require_census_draw(census, bound_calibration, where="calibration capture")

        capture_manifest = None
        if completed_capture_reuse:
            capture_manifest = store.require_capture_contract(completed_capture)
        elif args.calibration_cache:
            capture_manifest = store.require_capture_contract(
                args.calibration_cache, expected_sha256=args.calibration_cache_sha256)
        expected_unit_names = capture_unit_names
        if capture_manifest is not None:
            stored_units = (sorted(capture_manifest['identity']['units'])
                            if capture_manifest['identity'].get('unit_scope') == 'selected'
                            else None)
            # A completed capture is reused only for the scope it actually
            # published: a run requesting units the stored capture does not
            # cover -- a different selection, or the full scope over a
            # selected capture -- refuses here, before any forward.
            if completed_capture is not None and capture_unit_names != stored_units:
                raise RuntimeError(
                    f"scope mismatch: the completed capture at "
                    f"{completed_capture} published "
                    f"{'the whole census scope' if stored_units is None else sorted(stored_units)} "
                    f"and this run requests "
                    f"{'the whole census scope' if capture_unit_names is None else sorted(capture_unit_names)}")
            if args.calibration_cache:
                missing = sorted(set(targets) - set(capture_manifest['entries']))
                if missing:
                    raise RuntimeError(
                        f"calibration cache does not cover requested units: {missing}")
            expected_unit_names = stored_units
        capture_identity = store.capture_identity(
            args.calibration_census, calibration=bound_calibration,
            max_act_rows=args.max_act_rows, model_load_contract=model_load_contract,
            attention_implementation=attention_implementation, unit_names=expected_unit_names,
            source_authentication=None if completed_capture_reuse else source_authentication,
            resource_check=None if selected_guard is None else selected_guard.check,
            release_read_pages=selected_source)
    if args.calibration_cache:
        with waits.ledger.measure("capture_prefetch"):
            _, record, _receipt = _prefetch_selected_capture(
                args, expected_identity=capture_identity, census=census, names=targets,
                device=device, resources=resources, guard=selected_guard)
        print(f"[campaign] verified calibration capture: {record}", flush=True)
        return 0
    if completed_capture_reuse:
        with waits.ledger.measure("capture_prefetch"):
            _, record = store.prefetch_capture(
                completed_capture, expected_identity=capture_identity, census=census,
                census_path=args.calibration_census, names=sorted(capture_identity['units']), device="cpu")
        print(f"[campaign] complete calibration capture reused: {record}", flush=True)
        return 0
    return run_loaded_capture(args, model, profile, scope=scope, tokens=tokens, corpus_text=corpus_text,
        vision_pixels=vision_pixels, vision_targets=vision_targets, device=device, capture_identity=capture_identity,
        model_load_contract=model_load_contract, attention_implementation=attention_implementation,
        capture_runtime=capture_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
