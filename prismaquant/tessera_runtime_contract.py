"""Read the Tessera serving plugin's own packaged runtime contract.

Principle 14 in one file: every statement PrismaQuant makes about what a
Tessera artifact *serves* -- which family, at which rate, on which route,
behind which serve flags, at which tensor-parallel world size -- is read from
``tessera/serving/runtime_contract.json``, the table the plugin packages and
publishes, or it is refused.  Nothing here decides anything; it parses.

Since Tessera contract v7 that table also publishes what the plugin *LOADS*
(``native_extensions``: which CUDA library, under which filename pattern,
matched by which named rule, and what runs instead when it is absent), which
is the other §7.4 fact PrismaQuant used to maintain on this side by hand.
:func:`require_pin_native_extensions_match_contract` is the refusal that keeps
the serving pin a transcription of it.

The cell grammar has one home in ``lane_eligibility``. This reader adds the
development answer pin, format ranges, native-extension identity and fused
module licence; export uses the same parsed cells under the separate serving
pin. Since lane schema v4, residency scopes each cell and ``executes`` names
its launches. Both readers retain those fields and reject malformed or
overlapping claims through the shared parser. Neither accepts a Gridbook
schema; that serving lane was retired on 2026-09-02.

**Additive fields** (#1548).  Every object this reader walks goes through
:func:`prismaquant.record_fields.admit_fields`: a field or block it does not
know is accepted and never read, so a Tessera release that only adds one needs
no reader change and moves no value in :func:`contract_answer`.  A field the
producer lists in an object's ``must_understand`` array, and this reader does
not know, refuses the contract.  Keyed tables whose keys are conditions (a
lane's ``requires``, a unit's ``loader_axes``) stay closed.

**The dev pin.** This reader provides an explicit development answer pin.
Serving and export separately require the exact commit and packaged contract
digest in ``tessera_serving_runtime_pin``; that gate does not require a release
tag. The development override is explicit:

* ``PRISMAQUANT_TESSERA_DEV_PIN=<anything non-empty>`` opts in.  The value is
  recorded verbatim in provenance as what the operator asked for; it is not
  the gate.
* the installed contract's **answer** -- every value the ADMISSION gate
  reads, in the vocabulary of :func:`contract_answer` -- must equal
  :data:`TESSERA_DEV_PIN_ANSWER`, loaded from the packaged reviewed-answer
  data, or the read raises with a field-level diff
  naming what moved.
* unset disables this development reader: it returns ``None`` without reading
  a contract. This does not replace the separate serving/export pin checks.

There is no third state.  A mismatch never degrades to "unattested" -- that
would turn a stale pin into a silently empty menu, which is the failure mode
this whole file exists to prevent.

**Why the answer and not the bytes** (issue #38).  This pin used to compare
the environment's value against an exact commit and the file's sha256 against
a recorded one.  Both legs fired on *identity*, and the thing they name is an
editable checkout on the same box, so every Tessera commit that touched the
contract -- a prose ``detail``, a changelog paragraph, a ``contract_version``
bump -- turned PrismaQuant's attested path off and a fistful of tests red in a
repo nobody was editing, while the two rungs' meaning had not moved at all.
That is principle 14 read backwards: prose fields explain, they are never a
value a gate reads, so a prose edit is not a thing to re-review.  The gate now
reads the answer.  A commit that moves no answer passes silently; a commit
that moves one refuses and says which field, which is a review prompt rather
than a corruption warning.  :data:`TESSERA_DEV_PIN_COMMIT` and
:data:`TESSERA_DEV_PIN_CONTRACT_SHA256` survive as the *record of the review*
-- the build and the bytes a human read when the answer was accepted -- and
travel into provenance alongside the bytes this run actually read, so
prose-only drift is visible without being fatal.

This is deliberately weaker than an exact contract-byte pin: it admits any
Tessera whose table answers identically, which is exactly the claim
this development reader makes about it. The serving pin independently requires
the reviewed contract bytes, whether or not the pinned version is a release.

The contract's own identity (commit, sha, path, schema, contract_version)
travels into every allocation's provenance as ``tessera_dev_pin`` so a
shipcard records which table admitted its units.
"""
from __future__ import annotations

import fnmatch
import re
import json
import os
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from .tessera_formats import TesseraFamily

from .lane_eligibility import (
    EligibilityCell,
    EligibilityTable,
    load_eligibility_table,
    LaneContractSnapshot,
    _copy_lane_view,
    _DIGEST_IMAGE,
    QUALIFICATION_DEVICE_QUALIFIED,
    SCOPED_LANE_SCHEMAS,
    cell_evidence_admits,
    cell_lane_admits,
    LANE_ELIGIBILITY_SCHEMA_TESSERA,
    LANE_ELIGIBILITY_SCHEMA_TESSERA_V4,
    LaneClaim,
    LaneEligibilityError,
    ServingContext,
    eligibility_table_from_contract,
    cell_matches_serving_context,
    native_rung_cells,
    parse_lane_claim,
)
from . import record_fields
from .activation_operators import ACTIVATION_OPERATORS, FP8_T2, NVFP4_T2, TESSERA_QUANT_METHODS
from .tessera_activation_attestation import ROW_TERM_OPS, RowTermVector, parse_row_terms, verify_row_terms
from . import tessera_contract_resource
from .tessera_serving_runtime_pin import native_extension_contract_row, native_library_identity_problem
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, canonical_json_bytes

__all__ = [
    "FUSED_MODULE_FIELD_LICENCES",
    "FUSED_MODULE_SCHEMA",
    "FusedModuleLicence",
    "MATCH_BASENAME_FNMATCH",
    "TESSERA_CONTRACT_SCHEMA",
    "TESSERA_DEV_PIN_COMMIT",
    "TESSERA_DEV_PIN_ANSWER",
    "TESSERA_DEV_PIN_CONTRACT_SHA256",
    "TESSERA_DEV_PIN_ENV",
    "TESSERA_LANE_SCHEMA",
    "TesseraContract",
    "TesseraContractError",
    "TesseraNativeExtension",
    "cell_activation_projection",
    "ActivationQuantizerAttestation",
    "ActivationQuantizerGeneration",
    "ActivationQuantizerVector",
    "ACTIVATION_QUANTIZER_SCHEMA",
    "ACTIVATION_QUANTIZER_SCHEMAS",
    "ACTIVATION_QUANTIZER_SCHEMA_V1",
    "ACTIVATION_QUANTIZER_SCHEMA_V2",
    "ACTIVATION_QUANTIZER_SCHEMA_V3",
    "platform_backs",
    "pinned_platform_axis",
    "contract_answer",
    "packaged_activation_quantizers",
    "packaged_contract_payload",
    "packaged_routed_unit_capability",
    "require_activation_quantizer_attested",
    "describe_dev_pin",
    "dev_pin_requested",
    "load_tessera_contract",
    "read_tessera_contract",
    "RuntimeContractSnapshot",
    "read_runtime_snapshot",
    "installed_runtime_snapshot",
    "pinned_tensor_parallel_limits",
    "require_pin_native_extensions_match_contract",
]


class TesseraContractError(RuntimeError):
    """The Tessera runtime contract is absent, malformed, or off its pin."""


#: The schema ids this reader accepts.  Both are checked before any key is
#: read: an older table is not a subset of this one, and "missing field" is the
#: wrong error to hand someone whose contract predates the field.
#: ``TESSERA_LANE_SCHEMA`` retains the legacy v10 alias. Accepted grammars
#: are the closed ``TESSERA_LANE_SCHEMAS`` set below; scoped behavior uses
#: ``SCOPED_LANE_SCHEMAS``, which also includes the active v11 pin. A single
#: legacy alias must never decide whether a table carries runtime scope.
TESSERA_CONTRACT_SCHEMA = "tessera.runtime-contract.v1"
TESSERA_LANE_SCHEMA = LANE_ELIGIBILITY_SCHEMA_TESSERA
TESSERA_LANE_SCHEMAS = frozenset(
    {LANE_ELIGIBILITY_SCHEMA_TESSERA_V4} | SCOPED_LANE_SCHEMAS)
#: The ``fused_module`` block's own schema id, checked the same way.
FUSED_MODULE_SCHEMA = "tessera.fused-module.v1"

#: The only two licences a ``fused_module.fields`` entry may carry.  An
#: unknown token is REFUSED rather than mapped onto either: "shared" and
#: "per_member" are the two answers a group allocator can act on, and a third
#: word this reader does not know is a constraint it would silently drop.
FUSED_MODULE_FIELD_LICENCES = frozenset({"shared", "per_member"})

#: The development override.  See the module docstring; there is no default.
TESSERA_DEV_PIN_ENV = "PRISMAQUANT_TESSERA_DEV_PIN"

#: The Tessera commit this pin's answer was reviewed against.  Declared and
#: recorded; NOT compared to anything.  A moving ``master`` is not a review
#: event -- :data:`TESSERA_DEV_PIN_ANSWER` is what refuses. Re-pinned
#: 2026-09-09 to b1eb1dccc (Tessera #437/#438) for the opt-in best-form
#: window encoder and explicit tile controls. Actual GLM endpoint runs retain
#: exact wire bytes and scores; no encoder default or serving cell changes.
#: The pin also includes the reviewed cached-export and rank-local TP2 intake
#: fixes (#434/#436), whose bounded controls do not qualify a full GLM serve.
#: Previously re-pinned
#: 2026-09-08 to 07ad344c3 (Tessera #431) for explicit packed checkpoint
#: execution and strict typed export carriers, retaining the exact contract
#: bytes and admission answer. Previously re-pinned
#: 2026-09-08 to 9d2314819 (Tessera #429) for bounded canonical Hessian
#: references and their nonblocking file refusal. The allocator/serving-cell
#: answer remains unchanged; the raw contract additionally records LFM
#: construction output sizes. The admission answer was last changed at
#: contract v22 / lane schema v9 (Tessera master 8ed1d9a, the merge of its
#: #332, which answers its #327; v21 landed at b8b1cb38 in its #313 and the
#: release e78959ed carried v20). At that review both pins were aligned on
#: b1eb1dccc: they name ONE object, and
#: letting them drift is how two of this repository's own spec files came to
#: disagree about one runtime.  Between the v17 review and this one the
#: answer moved in exactly four places and nowhere else -- no family, rung,
#: route status, launch, image or version moved, and the ten cell ids are the
#: same ten in the same order: the lane schema (v6 -> v8); every cell's
#: evidence gained ``smoke.attribution`` / ``smoke.control`` (v7) and
#: ``artifact`` (v8); every native extension gained its ``lane`` predicate
#: (v20); and the two ``routed_moe`` cells' ``smoke.status`` moved from
#: ``repetitive`` to ``recorded`` (v21, Tessera #313, receipt
#: ``docs/measurements/moe-smoke-recorded-2026-09-05.md``), with the v18
#: control retired from them (``attribution: unattributed``, ``control:
#: null`` -- the shape the BF16 cells already used).
#:
#: The answer below TRANSCRIBES what the runtime publishes, including its two
#: ``routed_moe`` cells.  Transcribing them does not admit them: admission is
#: a separate predicate (``lane_eligibility.cell_evidence_admits``) that
#: refuses on ``smoke.status`` alone.  Under v17 and v20 it refused both
#: routed-MoE cells on the degenerate greedy smoke the runtime recorded
#: (``repetitive``); under v21 the runtime records a smoke through the
#: checkpoint's own chat template that does not degenerate on either arm, the
#: status reads ``recorded``, and the SAME status-only rule admits both cells
#: with no predicate change here (prismaquant #198, option C).  That is the
#: mechanism working as designed: the evidence block is part of the answer,
#: so the clean smoke re-staled the pin and this literal's diff is the review
#: a human reads before anything is admitted.  Whether routed-MoE Tessera is
#: PROMOTED past the menu still requires the independent artifact and serving
#: gates; #198 records the resolved producer remeasurement decision.
#:
#: What moved v21 -> v22 (Tessera #332, answering its #327), and nothing
#: else -- same ten cell ids in the same order, no family, rung, route
#: status, launch, image or version:
#:   1. lane_schema v8 -> v9;
#:   2. every cell's ``evidence.smoke`` gained ``record`` -- ``null`` on the
#:      eight dense cells, and on the two ``routed_moe`` cells the
#:      instrument, the rule, the reference and the rows the status was
#:      derived over;
#:   3. those two cells' ``smoke.attribution`` moved ``unattributed`` ->
#:      ``shared_with_reference``, DERIVED from the record by Tessera's own
#:      ``derive_smoke_attribution`` rather than asserted.
#: Why that is a re-review and not a bump: at v21 the ``recorded`` status
#: rested on a repetition rule that lived only in a dated measurements file,
#: was checked by nothing, and was satisfiable by an empty completion
#: (Tessera #327, P1).  v22 puts the rule and its observations in the
#: contract, so the status this pin admits on is one a reader can re-derive
#: -- which ``lane_eligibility.parse_cell_evidence`` does, through Tessera's
#: ``derive_smoke_status``, refusing a published status the record does not
#: derive.  The admission itself is unchanged: ``cell_evidence_admits`` is
#: still status-only and still ``{repetitive}``.
#:
#: What moved v22 -> v23 (Tessera #456, merged as #464), and nothing else --
#: same ten cell ids in the same order, byte for byte, and no family, rung,
#: route status, launch, activation contract, image or version:
#:   1. lane_schema v9 -> v10;
#:   2. ``lane_eligibility.platforms`` entries stopped being bare keys. Each
#:      now carries ``backend`` (``cuda | hip``), exactly one of
#:      ``compute_capability`` / ``gcn_arch``, a ``serve_image`` that is a
#:      digest iff the platform has at least one cell and ``null`` otherwise,
#:      and ``executes`` -- a map over every family in ``formats[]`` whose
#:      value is that family's own route contract or ``null``;
#:   3. two AMD platforms arrived, ``gfx1151`` (Strix Halo, RDNA3.5) and
#:      ``gfx1201`` (RDNA4), with ``serve_image: null``, NO cells,
#:      ``TESSERA_BF16_K1`` backed and ``TESSERA_E4M3_K1`` /
#:      ``TESSERA_E2M1_K2`` ``null``.
#: Why the answer below moves by exactly ONE entry: the answer is the
#: projection an ADMISSION gate reads, and at this pin nothing here decides on
#: a platform's ``executes``.  The platform axis is published and admitted as
#: grammar; the first gate that reads it (the platform-aware serving route,
#: PrismaQuant #528) widens this projection, and widening a projection is its
#: own re-review by the rule stated above.  ``contract_version`` itself is not
#: in the answer (22 -> 23 alone would not have re-staled it); the lane schema
#: is, and a v10 document read by a v9-closed reader is refused by name, which
#: is the designed fail-closed rather than a compatibility break.
#:
#: What moved v23 -> v24 (Tessera #474, merged as 27be1a602, with its #475
#: on top), and nothing else:
#:   1. two NEW cells, ``tessera_bf16_k1_dense_gfx1201_decode`` and
#:      ``..._batch`` -- ``TESSERA_BF16_K1`` dense on ``gfx1201`` (RDNA4,
#:      RX 9070 XT) at rung q256 = 1792, ``route_status``
#:      ``backed_with_serve_flag``, ``qualification`` ``device_qualified``,
#:      executing ``[{torch.mm, torch_window}]`` on a ROCm vLLM image;
#:   2. ``lane_eligibility.platforms.gfx1201.serve_image`` stops being
#:      ``null`` -- v10 requires it to be an image one of that platform's OWN
#:      cells attests, and at v23 it had none.
#: The lane schema does NOT move: v24 is additive for a v10 reader, every
#: field these cells carry is a field v10 already defines, and the ten
#: ``sm_121`` cells are byte-identical -- the answer's drift is exactly the
#: two NEW lines and no reviewed line changed.
#:
#: What moved v24 -> v29 (Tessera master 4c384e6049, the merge of its #517,
#: 88 commits after 7dbbacbd), and nothing else -- no rate range, attested
#: rung, quant method, fused module, native extension or lane schema, and the
#: twelve v24 cells are byte-identical in the answer:
#:   1. ``activation_quantizers`` (v25, Tessera #484/#485) stops being empty:
#:      the ``sm_121`` / ``e2m1_group16_ue4m3_static`` table, eleven probe
#:      groups run on ``torch.ops._C.scaled_fp4_quant``.  This FLIPS
#:      ``require_activation_quantizer_attested`` for that contract from
#:      "publishes no quantiser" to recomputing every group with PrismaQuant's
#:      own oracle -- the review of a rounding rule #567/#574 asked for;
#:   2. ``TESSERA_E2M1_K2``'s ``row`` loader axis ``refused`` -> ``sharded``
#:      (v26), so a column-parallel K2 unit stops being unloadable at TP > 1;
#:   3. two NEW cells (v28): ``tessera_e2m1_k2_routed_moe_sm121_decode_resident``
#:      and ``..._batch_resident`` -- ``TESSERA_E2M1_K2`` routed MoE at q896,
#:      ``backed_with_serve_flag``, ``device_qualified``, executing
#:      ``vllm.fused_moe.modular_kernel`` through ``torch_materialize_stock``,
#:      eager only, evidence grade ``route_only`` with ``smoke.status:
#:      not_recorded``;
#:   4. every unit's ``max_world_size`` 1 -> 2 (v29), each citing the served
#:      TP2 receipt ``glm53_a4_stub_tp2_sm121`` that
#:      :func:`_require_world_size_receipt` now requires above 1.
#: v27's per-format ``structures`` lists are grammar no gate here reads, so
#: they are not in the answer.
#:
#: ITEM 3 IS AN ADMISSION, AND A HUMAN'S CALL.  ``cell_evidence_admits``
#: refuses only ``repetitive``; ``not_recorded`` is not a refusal, so
#: accepting this answer admits routed-MoE ``TESSERA_E2M1_K2_R896`` on
#: ``sm_121`` at those two scopes on a ``route_only`` grade with no recorded
#: smoke.  That is a routed-MoE promotion under principle 9 and it is flagged
#: for review in the pull request rather than decided by this literal
#: (prismaquant #198).
#:
#: THIS ONE IS NOT A RE-TRANSCRIPTION.  The two bumps before it moved grammar
#: or prose and admitted what the previous pin admitted; this one admits a
#: route that did not exist on this side.  ``cell_evidence_admits`` is
#: status-only and both cells publish ``smoke.status: recorded``, so accepting
#: this answer flips ``ServingLaneSpec.route_status_for`` and
#: ``tessera_render.tessera_attesting_cells`` for ``TESSERA_BF16_K1_R1792``
#: on ``gfx1201`` from ``unattested``/``:no_cell`` to
#: ``backed_with_serve_flag``.  That is the whole review: the Tessera-16
#: W16A16 lane is now attested on one AMD device.  ``gfx1151`` still ships no
#: cell and still answers ``:no_cell`` for every family -- backing is
#: permission to price, a cell is permission to ship, and only one of the two
#: AMD platforms crossed that line.
#:
#: Two scope facts the receipts carry, recorded because a claim inherits the
#: scope of the artifact it was measured on (principle 14's corollary): the
#: grade is ``kl_lower_bound`` (a top-1024 teacher-student intersection bound,
#: KL >= 0.004906 over 4088 prefill positions for batch and >= 0.004804 over
#: 256 M=1 positions for decode), NOT ``kl_full_vocab`` -- no instrument in
#: either tree produces a full-vocab KL, so a producer-side gate that expected
#: one would refuse an artifact for a measurement that does not exist.  And
#: the receipt's own scope line says gfx1201 under WSL2 proves the HIP code
#: path; it says nothing about gfx1151 numerics and nothing about performance.
#:
#: The resident-H integration uses the reviewed runtime tree from Tessera
#: PR #441, which this pin supersedes without changing any priced byte: the
#: producer source identity changes and existing priced bytes keep their seal.
#: No release tag names this development commit.
#: Re-pinned 2026-09-19 to cc739a55c -- Tessera master's merge of #563,
#: the head at which the #562 (D2/D2b, stacked on #560's
#: flash/506-routed-full-domain-rates-20260918) union with #563's docs
#: fix-forward is complete -- for the coordinated post-#560-lineage bump
#: (PrismaQuant #760).  Contract v32, lane schema still v10.  The digest is
#: bound by the one command against the canonical remote, never an
#: installed copy.  THE GATED LANDING IS EXECUTED: the union digest
#: predicted while the gate was written (`712a15e4…`) went stale because
#: #563's rework resolved two master conflicts on its branch; the measured
#: bytes at the union head are what this pin names.  Tessera master has
#: since advanced past contract v33 (#568), whose activation-quantizer
#: schema v2 this reader now reads (RobTand/prismaquant#926): the READER no
#: longer blocks a bump, and which commit to pin stays a separate review
#: with its own answer diff.
#: Re-pinned 2026-09-22 to acf9eafa6 -- Tessera master after #588, #590 and
#: #592 -- so PrismaQuant #940 (the rooted ``tessera.cached_units.v2``
#: reader) and #945 (fenced source-digest adoption) are tested against the
#: pin rather than a vendored tree.  Contract v32 -> v34, lane schema v10.
#: The answer diff below is the review: see the v34 note inside the literal.
#: Re-pinned 2026-09-22 to 07bfcc0e9 -- Tessera master after #580, #582, #583,
#: #585 and #596 (``SourceDigestCache.adopt``).  The packaged contract is
#: byte-identical to ``acf9eafa6``'s, so the answer below does not move.
#: Re-pinned 2026-09-26 to af7a86d43 -- Tessera master's merge of #621
#: (contract v38: the GLM serving image's window cells, tessera#604).
#: Contract v34 -> v38, lane schema still v10.  The answer moves, and its
#: diff is the review: see the v38 note at the head of the literal.
#: Re-pinned 2026-09-26 to d2a645502 -- Tessera master after #625, #626 and
#: #630. The composed cached-unit reader and Hessian-reference collection are
#: needed by PQ #1413. Serving files are byte-identical to f790bcc1a, the
#: completed GLM text-only trial's source. The packaged v38 contract and the
#: reviewed admission answer below are unchanged from af7a86d43.
#: Re-pinned 2026-09-26 to 09d6559d7 after Tessera #633. Its GLM MTP
#: mapper and route-census implementation map layer-45 MTP module names onto
#: the existing v38 BF16 routed R1024 cell; MTP serving qualification is still
#: pending. The packaged
#: contract bytes and the admission answer below remain unchanged.
#: Re-pinned 2026-09-27 to 4c4ff1c2e after Tessera #646. This adopts #641's
#: v39 admission scopes as well as the cached reader, under PQ #1456.
#: Re-pinned 2026-09-27 to f94929def after Tessera #663 (tessera#662): the
#: served recipe moves into ``tessera.export`` and the cached-unit receipts
#: stamp it per structure, under PQ #1502. The packaged v39 contract and the
#: admission answer below are unchanged.
#: Re-pinned 2026-09-27 to a3e83875d after Tessera #671 (tessera#670): the
#: rooted cached-unit reader accepts the v3 catalog extension, under PQ
#: #1524. The packaged v39 contract and the admission answer are unchanged.
#: Re-pinned 2026-09-27 to 20bf5346 after Tessera #669 (tessera#668): a
#: mixed-rate window span runs its rate calls on per-rate CUDA streams, bit
#: for bit, under PQ #1527. The packaged v39 contract and the admission answer
#: are unchanged.
#: Re-pinned 2026-09-27 to db5b6e23, the merge of Tessera #675 (tessera#599
#: step 2; its tree equals the PR head 43da1c39): the
#: rooted cached-unit reader and the Hessian reference reader take PrismaQuant's
#: record checks from ``prismaquant/tessera_reuse_authority.py`` instead of
#: naming PQ schemas, under PQ #1537. Contract v40 adds only the
#: ``producer_interface`` block (which export drivers take
#: ``--producer-authority``), so the SHA-256 below moves and the admission
#: answer does not.
#: Re-pinned 2026-09-28 to 38e96012, Tessera master after #678, #685 and
#: #686, under PQ #1274. Contract v41 lets a cell name its serving code
#: (no packaged cell does); v42 (tessera#640) adds the fused routed window
#: MoE lane. The answer moves in two places, both additive for admission:
#: two NEW ``native_extensions`` rows, and one more launch pair in the four
#: window routed cells' ``executes``. ``export.py`` and ``grammar.py`` did not
#: move.
#: Re-pinned 2026-09-28 to a5f3b232cb, Tessera master's merge of #691
#: (tessera#687), on top of #693, under PQ #1616. v43 (#693) names the fused
#: window kernel's dense identity as a second launch in the six dense window
#: cells; v44 (#691) moves the supported exporter into the installed package
#: and publishes the serving plan schema, moving no answer. (PQ #1616.)
#: Re-pinned 2026-09-29 to a21d74d89b, Tessera master's merge of #701
#: (tessera#694), under PQ #1702. It crosses the 15 master merges since
#: a5f3b232cb, all at contract v44 (listed in
#: ``tessera_serving_runtime_pin``), and #701's contract v45, whose two
#: fused routed lanes read every column rate and gate their routed-expert
#: launch to rates 1-6.
#: Re-pinned 2026-09-29 to 83460680ed, Tessera master's merge of #725
#: (tessera#724), under PQ #1719: the routed window intake repacks in place
#: into the loader's scratch. The packaged v45 contract and the admission
#: answer are unchanged.
#: Re-pinned 2026-09-29 to b40c93cb73, Tessera master's merge of #730
#: (tessera#729), under PQ #1739: the routed MoE loader keeps the tensor-
#: parallel row-cut start state in the permuted column order. The packaged
#: v45 contract and the admission answer are unchanged.
#: Re-pinned 2026-10-05 to public master 2dbac191 (PQ #2262). Contract
#: v56 uses lane schema v11, rule-derived window coverage, four extensions
#: and 22 eager cells. The literal is the complete existing-reader projection
#: from PB bb291153; no compiled or full-artifact qualification is inferred.
#: Re-pinned 2026-10-16 to API-only aaa417003f; the v60 table bytes are unchanged.
#: The installed contract supplies the generated admission answer.
#: Re-pinned 2026-12-03 to ea05d50e11 (contract v75, #5602): scopes IMG-N routed
#: E4M3 to class launches (v70), publishes TESSERA_E2M1_K2 allowable_rungs and
#: cell run_tables [[7]] (v71), moves activation_quantizers to v3 with sm_121
#: and bare-metal ROCm gfx1151/gfx1201 row_terms_v1 vectors (v72-v75), and marks
#: fused_module activation_contract shared (v74).
#: Contract v83 extends the Qwen4 rung ladders and records gfx1201 KL evidence.
#: Contract v87 adds 12 Qwen4 cells and updates both Qwen4 construction rows.
#: Contract v88 adds 16 Qwen4 cells (incl. full-band E4M3 T1 and E2M1 T2 routed from R128) and updates both Qwen4 construction rows.
#: Contract v89 retains all 82 cells and adds 16 Qwen4 cells for image 008bfe7b (TP1, resident, eager).
#: At fd7b0af2d198 contract v89 retains all 98 cells, adds 8 Qwen4 cells for image 593d0337 and the
#: tessera_mcw1_gather_ extension, and moves both Qwen4 construction rows to that image.
TESSERA_DEV_PIN_COMMIT = "fd7b0af2d198846d243c71414a763b6dd2ebd17e"

#: sha256 of ``tessera/serving/runtime_contract.json`` at that commit -- the
#: bytes a human read when the answer below was accepted.  Recorded, and
#: compared into provenance against the bytes this run read, so prose-only
#: drift is visible; it is not the refusal.
TESSERA_DEV_PIN_CONTRACT_SHA256 = (
    "30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef"
)

#: Reviewed admission values, separate from the installed runtime's identity.
#: Cell rows retain the positional projection produced by contract_answer.
#: Moving any gate-read value requires review of this data and its pin together.
TESSERA_DEV_PIN_ANSWER = json.loads(
    (Path(__file__).resolve().parent / "tessera_runtime" / "reviewed_answer.json")
    .read_text(encoding="utf-8")
)


#: What a published ``activation_contract`` string executes as, in the
#: vocabulary the allocator prices in: ``(act_bits, act_group_size)``.
#: A transcription of the runtime's vocabulary, in exactly one place, and
#: fail-closed: a contract string not listed here raises rather than
#: guessing, because guessing an A side is the currency error this table
#: exists to prevent (2026-08-17, 87 GB on NVFP4_CB).  Each leg is pinned
#: against the producer route for the family that publishes it -- the
#: ``tessera_serving_route`` contract quoted -- so the two halves of one
#: A side cannot drift apart without renaming one of them:
#:
#: * ``e2m1_group16_ue4m3_static``: 4-bit E2M1 activations in groups of 16
#:   with static scales -- ``w4a4-nvfp4-e2m1-group16-ue4m3``,
#:   ``(act_bits, act_group_size) == (4, 16)``.
#: * ``fp8_per_token_dynamic``: 8-bit FP8 activations with per-token dynamic
#:   scales -- ``w8a8-dynamic-e4m3-channel``, ``(8, 0)``: group 0 is the
#:   registry's spelling for ungrouped (the same one the ``FP8_E4M3`` row
#:   carries), and the dynamic half lives in the activation quantiser the
#:   route borrows by reference, not in the group size.
#: * ``bf16_unquantized``: 16-bit activations, no quantisation --
#:   ``w16a16-bf16-channel``, ``(16, 0)``.
_CELL_ACTIVATION_PROJECTION = {
    "e2m1_group16_ue4m3_static": (4, 16),
    NVFP4_T2: (4, 16),
    "fp8_per_token_dynamic": (8, 0),
    FP8_T2: (8, 0),
    "bf16_unquantized": (16, 0),
}


def cell_activation_projection(cell_contract: str) -> tuple[int, int]:
    """Project a cell's ``activation_contract`` onto ``(act_bits, act_group_size)``.

    The comparison :func:`prismaquant.tessera_menu.route_admission` runs:
    the producer prices ``tessera_serving_route``'s ``(act_bits,
    act_group_size)`` while the runtime executes the cell's string, and the
    two vocabularies do not match character for character.  Comparing the
    projection refuses a family whose priced A side is not the executed one.
    An unpublished string raises :class:`TesseraContractError` -- a new
    runtime vocabulary is a thing to transcribe in
    :data:`_CELL_ACTIVATION_PROJECTION`, never a thing to admit blind.
    """
    try:
        return _CELL_ACTIVATION_PROJECTION[str(cell_contract)]
    except KeyError:
        raise TesseraContractError(
            f"cell activation contract {cell_contract!r} is not a published "
            f"vocabulary this reader transcribes "
            f"({sorted(_CELL_ACTIVATION_PROJECTION)}); transcribing a new "
            "runtime vocabulary is a review, and admitting it blind would "
            "price an A side nothing executed"
        ) from None


@dataclass(frozen=True, slots=True)
class TesseraNativeExtension:
    """One ``native_extensions[]`` row, verbatim in the fields we read.

    The contract says what the plugin EXECUTES in ``formats`` /
    ``lane_eligibility``; this table says what it LOADS.  PrismaQuant needs it
    because §7.4 keys reproducibility on extension residency: a KL is
    bit-identical inside one container session and drifts 4-8x across them,
    keyed purely on whether a lane's ``.so`` was resident, so an A/B is
    comparable only across serves whose native-extension residency matches.
    A lane whose library no fingerprint pattern matches reports "nothing
    resident", and two serves the rule cannot tell apart get compared.

    ``match`` is the field that makes this principle 14 rather than a guess:
    the runtime names the RULE a consumer applies, so a consumer does not have
    to decide whether the published string is a stem, a prefix or a pattern.
    """

    #: The constant the runtime's JIT load path passes to
    #: ``cpp_extension.load``, trailing separator included.
    module_name_prefix: str
    #: The library name that produces.  A glob, because the module name
    #: carries a build-identity hash and no exact basename exists.
    filename_glob: str
    #: The rule that turns ``filename_glob`` into a decision.
    match: str
    #: Where the sources live in the runtime's tree -- identity, not answer.
    source: str
    #: The runtime module that loads it -- identity, not answer.
    loaded_by: str
    #: The routes that need it.
    routes: tuple[str, ...]
    #: Per residency mode, what a serve does when the library is absent:
    #: ``{"resident": {"status": "substituted", "decoder": "..."},
    #: "streamed": {"status": "refused", "decoder": None}}``.  This is what
    #: makes an absent ``.so`` readable: in one mode the serve keeps running on
    #: a NAMED substitute decoder and is a different numeric object, in the
    #: other there is no serve at all.
    when_unavailable: Mapping[str, Mapping[str, Any]]
    #: What the extension's kernel READS (contract v20): the decoder name it
    #: stamps and, when it publishes one, the predicate a unit's wire must
    #: satisfy for the lane to take it (``lane.requires``).  Parsed by
    #: ``lane_eligibility.parse_lane_claim`` -- the same reader the serving
    #: pin's table uses -- and decided by ``cell_lane_admits`` in
    #: :meth:`TesseraContract.native_cells`, so the development contract
    #: admits a rung on exactly the terms the pinned one does.
    lane: LaneClaim

    #: The four fields a residency predicate -- and the reading of an absent
    #: library -- is made of, as published. One spelling with the pin's row.
    as_contract_row = native_extension_contract_row


@dataclass(frozen=True, slots=True)
class FusedModuleLicence:
    """``fused_module``: what one vLLM-fused module's roles must SHARE.

    The value a producer's group allocator reads instead of guessing.  vLLM
    merges q/k/v and gate/up into one Linear and builds ONE quant method per
    module, so everything that selects a method or a tile is a module fact;
    the RATE is not, because every decoder in the plugin is fed from each
    member's own parsed manifest.  Which of the two a field is is exactly what
    :attr:`fields` says, and it is checked on the Tessera side against
    ``tessera.serving.scheme.FUSED_MODULE_FIELDS`` -- the dict the loader
    itself gates on -- so the table cannot drift from the code.

    Read, never inferred.  ``prismaquant.allocator_candidates`` folds a fused
    group's menu over the fields this block marks ``per_member`` and holds
    every ``shared`` one fixed; a contract that re-tightens ``q256`` to
    ``shared`` therefore stops the fold rather than leaving it enumerating
    rungs the exporter refuses (prismaquant #132, RobTand/tessera#37).

    Every attribute here is a value a gate on this side decides on, which is
    what makes :meth:`answer` the block's whole projection into
    :func:`contract_answer`.  The block's ``container`` is deliberately not
    among them: this contract reader does not consume the sidecar's magic.
    The export lane hands container production to the external producer.
    """

    #: The block's own schema id.  A gate: the reader refuses a block carrying
    #: another id rather than reading it as a subset of this one.
    schema: str
    #: ``field -> "shared" | "per_member"``, verbatim.
    fields: Mapping[str, str]
    #: How a mixed-rung module is SPELLED in the checkpoint's scheme.
    #: Recorded and carried into the fold's receipt for the external producer.
    sidecar_q256: str
    #: Whether a container receipt covers a SERVED mixed-rung module.  False
    #: today: the relaxation is proven by a decode identity, not by a serve.
    #: A shipcard for an artifact that ships one has to say so.
    mixed_rung_receipt: bool

    def licence_for(self, field: str) -> str:
        """``"shared"``/``"per_member"`` for ``field``; an unpublished field raises.

        Absence is not permission.  A field the contract does not name is one
        this runtime has published nothing about, and guessing either way is
        the assertion principle 14 refuses.
        """
        try:
            return self.fields[str(field)]
        except KeyError:
            raise TesseraContractError(
                f"the Tessera contract's fused_module block publishes no "
                f"licence for {field!r}; it names "
                f"{sorted(self.fields)}. A field it does not name is not "
                "'probably per-member' -- ask Tessera to publish it."
            ) from None

    def is_per_member(self, field: str) -> bool:
        """Is ``field`` free to differ between one module's roles?"""
        return self.licence_for(field) == "per_member"

    def shared_fields(self) -> frozenset[str]:
        """Every field the module's roles must agree on."""
        return frozenset(
            name for name, licence in self.fields.items() if licence == "shared"
        )

    def per_member_fields(self) -> frozenset[str]:
        """Every field each role may hold on its own."""
        return frozenset(
            name for name, licence in self.fields.items()
            if licence == "per_member"
        )

    def answer(self) -> dict:
        """The gate-read projection, for :func:`contract_answer`.

        Derived from this object rather than from the JSON block, so the
        answer carries exactly what the reader kept and a field the reader
        does not parse cannot reach the pin.
        """
        return {
            "schema": str(self.schema),
            "fields": {str(k): str(v) for k, v in sorted(self.fields.items())},
            "sidecar_q256": str(self.sidecar_q256),
            "mixed_rung_receipt": bool(self.mixed_rung_receipt),
        }


@dataclass(frozen=True, slots=True)
class TesseraContract:
    """The plugin's packaged contract, parsed.  Every field is read, not typed."""

    #: ``family -> (lo, hi)`` inclusive q256 rate range the reader accepts.
    reader_rate_range: Mapping[str, tuple[int, int]]
    #: ``family -> the rungs a ``lane_eligibility`` cell attests``.
    attested_rungs: Mapping[str, frozenset[int]]
    cells: tuple[EligibilityCell, ...]
    #: The libraries the plugin loads into a serving process, in the table's
    #: order.  Non-empty by construction: :func:`_parse` refuses a contract
    #: that publishes no table rather than reading one as "loads nothing".
    native_extensions: tuple[TesseraNativeExtension, ...]
    #: ``family -> max tensor-parallel world size``, closed world.
    max_world_size: Mapping[str, int]
    #: ``family -> axis -> status`` from the same unit rows: what this build's
    #: LOADER does with a shard on each axis.  A different question from the
    #: ceiling beside it -- ``max_world_size`` says what a served receipt
    #: covers, this says whether the cut loads at all -- and a family the
    #: block does not list publishes neither.
    loader_axes: Mapping[str, Mapping[str, str]]
    #: What one vLLM-fused module's roles must share, and what is free.
    fused_module: FusedModuleLicence
    quant_method: str
    contract_version: int
    plugin_version: str
    #: ``versions.default_serve_image``: the ONE serve-image pin every harness
    #: reads. It replaced ``versions.attested_on`` at contract v17, which had
    #: made a single global claim about the runtime every cell was measured on
    #: -- false the moment one cell was measured on a dev wheel. The per-cell
    #: truth now lives on the cells (``runtime_image``/``runtime_vllm``/
    #: ``runtime_torch``); this is a default, and identity, not a gate input.
    default_serve_image: str
    #: Identity -- what travels into provenance.
    commit: str
    sha256: str
    path: str
    lane_schema: str
    regimes: tuple[str, ...]
    allowable_rungs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: ``activation_contract -> the runtime's own quantiser table``, empty when
    #: the contract publishes none.  Empty is not "fine": it is what
    #: :func:`require_activation_quantizer_attested` REFUSES on, which is the
    #: only reading principle 14 allows for an unattested rounding rule.  The
    #: PARSER stays permissive so a contract published before the block existed
    #: still parses and every other gate on it keeps working; the PREFLIGHT is
    #: where absence bites, and it bites only the lane that is about to price
    #: an activation residual with PrismaQuant's own re-implementation.
    #:
    #: Three levels since Tessera contract v33 (activation-quantizer schema
    #: v2): ``[platform][image][activation_contract]``.  The middle level is
    #: the IMAGE the table was generated in -- its content digest when the
    #: contract names one, the reference verbatim when it does not -- because
    #: a platform may publish one table per serving image and the consumer
    #: admits a cell only under the attestation whose image is the executing
    #: one.  A v1 contract parses into the same shape with exactly one image
    #: level, so nothing below reads two schemas.
    activation_quantizers: Mapping[str, Mapping[str, Mapping[
        str, "ActivationQuantizerAttestation | RowTermAttestation"]]] = field(default_factory=dict)
    activation_operators: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    supported_quant_methods: tuple[str, ...] = ()
    stock_kernel_overrides: tuple[Mapping[str, Any], ...] = ()
    stock_activation_overrides: tuple[Mapping[str, Any], ...] = ()
    native_libraries: tuple[Mapping[str, Any], ...] = ()

    @property
    def requires_serving_context(self) -> bool:
        return self.lane_schema in SCOPED_LANE_SCHEMAS

    def governs(self, family: str) -> bool:
        """Does the contract publish this payload family at all?"""
        return str(family) in self.reader_rate_range

    def native_cells(self, family: str, rate_q256: int, *,
                     serving_context: ServingContext | None = None,
                     _serving_source_cache: list[str | None] | None = None,
                     ) -> tuple[EligibilityCell, ...]:
        """V5 admits every required regime only under one explicit context.

        Context-free v4 keeps its historical family/rate projection. An
        explicit runtime query cannot borrow that unscoped claim. V5 never uses
        the first matching cell to infer an image, execution mode or structure.
        """
        return native_rung_cells(
            self, family, rate_q256, serving_context=serving_context,
            _serving_source_cache=_serving_source_cache)

    @property
    def lanes(self) -> tuple[LaneClaim, ...]:
        """Every extension's lane claim, in table order, for the lane gate."""
        return tuple(ext.lane for ext in self.native_extensions)

    def identity(self) -> dict:
        """The ``tessera_dev_pin`` provenance block.

        Records the review *and* the read: which Tessera build and bytes a
        human accepted this answer against, which bytes this run actually
        consumed, and whether the two are the same file.  They can differ
        legitimately -- the gate is the answer, not the bytes -- and a
        shipcard that could not tell the two apart would be asserting a
        review it did not get.
        """
        return {
            "requested": dev_pin_requested(),
            "commit": self.commit,
            "contract_sha256": self.sha256,
            "reviewed_contract_sha256": TESSERA_DEV_PIN_CONTRACT_SHA256,
            "bytes_are_the_reviewed_bytes":
                self.sha256 == TESSERA_DEV_PIN_CONTRACT_SHA256,
            "contract_path": self.path,
            "schema": TESSERA_CONTRACT_SCHEMA,
            "contract_version": self.contract_version,
            "plugin_version": self.plugin_version,
            "quant_method": self.quant_method,
            "default_serve_image": self.default_serve_image,
            "native_extensions": [
                {
                    "module_name_prefix": ext.module_name_prefix,
                    "filename_glob": ext.filename_glob,
                    "match": ext.match,
                    "source": ext.source,
                    "loaded_by": ext.loaded_by,
                    "routes": list(ext.routes),
                    "when_unavailable": {
                        mode: dict(behaviour)
                        for mode, behaviour in sorted(
                            ext.when_unavailable.items())
                    },
                }
                for ext in self.native_extensions
            ],
            "note": (
                "development override: this allocation's Tessera routes "
                "were admitted by the packaged "
                "contract, whose ANSWER (every value the admission gate "
                "reads) equals the one reviewed at the named commit. Its "
                "scope is admission: the export lane's structures/platforms/"
                "regimes require the separate exact serving pin. This development "
                "contract need not have the reviewed bytes; "
                "bytes_are_the_reviewed_bytes says which"
            ),
        }


def describe_dev_pin(identity: "Mapping[str, Any]") -> str:
    """One human-readable line for a :meth:`TesseraContract.identity` block.

    Since the pin became an *answer* pin, bytes that differ from the reviewed
    ones are legal: a Tessera commit adding a block no gate reads moves the
    file and not the answer, and the answer is what admitted the routes.  But
    that makes ``bytes_are_the_reviewed_bytes`` the one field a reader needs
    and the one the old log line left out -- it printed a sha with nothing to
    compare it against, so "these are not the bytes a human reviewed" existed
    only inside a provenance blob nobody opens.  Name it here.
    """

    line = (f"commit={identity['commit'][:12]} "
            f"contract_sha={identity['contract_sha256'][:12]}")
    if not identity["bytes_are_the_reviewed_bytes"]:
        line += (f" (reviewed {identity['reviewed_contract_sha256'][:12]}, "
                 "answer equal)")
    return (f"{line} plugin={identity['plugin_version']} "
            f"contract_v{identity['contract_version']}")


def contract_answer(contract: "TesseraContract") -> dict:
    """Exactly the values the gates on THIS pin decide on, canonicalised, and no more.

    Two gates read the dev pin: admission -- which ``(family, rate)`` the
    allocator may put on the menu and under which route status -- and the
    serve fingerprint's native-extension residency (prismaquant #133).  The
    answer is their union and nothing else.  It is deliberately NOT every
    value any PrismaQuant gate reads out of this file: ``lane_eligibility.structures``,
    ``platforms`` and ``regimes`` are read by the EXPORT lane's own reader
    (``tessera_export_lane.require_declared_structure`` through
    ``lane_eligibility.load_eligibility_table``), which is gated by the
    RELEASE pin -- an exact reviewed commit and contract SHA, refusing
    unresolved sentinels or mismatched installed contract bytes.  Pulling them in here would make an export-lane edit re-stale
    the allocator's menu, which is issue #38's own failure mode wearing a
    different hat.  Each pin covers the values its own gates read.

    Principle 14's line, made mechanical.  ``detail``, ``rationale``, the
    changelog and every other prose field explains; none of them is a value a
    gate reads, so none of them appears here.  Neither do ``contract_version``,
    ``plugin_version`` or ``default_serve_image``: those are the table's *identity*,
    which travels into provenance, and a version bump that moved no answer is
    not a thing to re-review.

    What is here is what a GATE decides on.  Most of it is the admission
    decision -- which families exist, the rate range the decoder accepts for
    each, the rungs a cell attests, the tensor-parallel ceiling, the canonical
    ``quant_method`` this producer writes into the checkpoint, and every cell
    field the route gate reads.  Two contracts with the same answer admit the
    same units.

    Schema v4's executed launches and residency scope are retained per cell.
    They identify which serving path the route claim covers; a changed
    decoder or narrowed residency therefore requires the same review as a
    changed rung, even when the cell's id and route status stay unchanged.

    ``native_extensions`` is here for a second gate, not the admission one:
    §7.4 says an A/B's arms must have identical native-extension residency,
    ``tools/serve_fingerprint.py`` decides residency by matching mapped
    libraries, and the prefix, the glob and the ``match`` rule are the values
    that decision is made of -- with ``when_unavailable`` the value that says
    what an ABSENT library means (a named substitute decoder, or no serve at
    all).  Those move the fingerprint's behaviour, so they are answer.
    ``source`` and ``loaded_by`` name files and modules in the runtime's own
    tree and move nothing on this side, so they are identity and stay out,
    exactly like ``plugin_version``.  ``lane`` (contract v20) IS answer: its
    ``decoder`` is what binds a cell's launch to the extension, and its
    ``requires`` is the predicate ``native_cells`` and the export gate
    decide this producer's plan against -- a lane that widens or narrows
    what it reads changes which rungs are admitted, and is a re-review.

    ``fused_module`` is here for a third (prismaquant #132): the group
    knapsack's fold reads it, so a contract that re-tightened ``q256`` to
    ``shared`` would change what this producer may allocate.  It carries
    exactly the block's values this reader parses -- see
    :class:`FusedModuleLicence` -- which is why ``container`` is NOT here.
    This reader does not consume the sidecar's magic, and a value in the answer
    that no gate reads makes
    a re-review out of a field nobody uses.  The block's three ``*_note`` keys
    are prose and stay out for the same reason ``rationale`` does.
    """
    return {
        "schema": TESSERA_CONTRACT_SCHEMA,
        "lane_schema": contract.lane_schema,
        **({"required_regimes": sorted(contract.regimes)}
           if contract.requires_serving_context else {}),
        "quant_method": contract.quant_method,
        "fused_module": contract.fused_module.answer(),
        "native_extensions": [
            {
                "module_name_prefix": ext.module_name_prefix,
                "filename_glob": ext.filename_glob,
                "match": ext.match,
                "routes": sorted(ext.routes),
                "when_unavailable": {
                    mode: {"status": behaviour["status"],
                           "decoder": behaviour["decoder"]}
                    for mode, behaviour in sorted(ext.when_unavailable.items())
                },
                "lane": ext.lane.answer(),
            }
            for ext in sorted(contract.native_extensions,
                              key=lambda e: e.module_name_prefix)
        ],
        **({"native_libraries": [
            {
                "name": str(lib["name"]),
                "filename_glob": str(lib["filename_glob"]),
                "match": str(lib["match"]),
                "when_unavailable": {
                    "status": str(lib["when_unavailable"]["status"]),
                    "decoder": (None if lib["when_unavailable"]["decoder"] is None
                                else str(lib["when_unavailable"]["decoder"])),
                },
            }
            for lib in sorted(contract.native_libraries, key=lambda item: str(item["name"]))
        ]} if contract.native_libraries else {}),
        "activation_quantizers": [
            contract.activation_quantizers[platform][image][name].answer()
            for platform in sorted(contract.activation_quantizers)
            for image in sorted(contract.activation_quantizers[platform])
            for name in sorted(contract.activation_quantizers[platform][image])
        ],
        "families": {
            family: {
                "reader_rate_range_q256": [int(rng[0]), int(rng[1])],
                "attested_rungs_q256": sorted(
                    int(r) for r in contract.attested_rungs.get(family, ())),
                "max_world_size": int(contract.max_world_size.get(family, 0)),
                "loader_axes": {
                    str(axis): str(status) for axis, status in
                    sorted(contract.loader_axes.get(family, {}).items())
                },
                **({"allowable_rungs": {k: v for k, v in contract.allowable_rungs[family].items()
                                       if k != "evidence"}}
                   if family in contract.allowable_rungs else {}),
            }
            for family, rng in sorted(contract.reader_rate_range.items())
        },
        "cells": sorted(
            [
                cell.id,
                cell.platform,
                cell.family,
                cell.structure,
                cell.regime,
                sorted(int(r) for r in cell.rungs_q256),
                cell.activation_contract,
                cell.route_status,
                cell.qualification,
                cell.requires_plugin,
                sorted(cell.requires_serve_flags),
                [list(launch) for launch in sorted(cell.executes)],
                sorted(cell.residency_modes),
            ] + ([{"launch_scopes": [
                {"symbol": symbol, "decoder": decoder,
                 "rungs_q256": sorted(scope)}
                for symbol, decoder, scope in sorted(
                    (symbol, decoder, scope)
                    for (symbol, decoder), scope
                    in zip(cell.executes, cell.launch_rungs_q256)
                    if scope is not None)]}]
                if any(scope is not None
                       for scope in cell.launch_rungs_q256) else [])
            + ([{"image": cell.runtime_image,
                   "execution_modes": sorted(cell.execution_modes),
                   "max_world_size": cell.max_world_size,
                   **({"kernel_build": cell.runtime_kernel_build} if cell.runtime_kernel_build else {}),
                   **({"graph_mode": cell.graph_mode} if cell.graph_mode != "none" else {}),
                   **cell.runtime_image_policy()}]
                 if contract.requires_serving_context else [])
            # v6's per-cell runtime versions and evidence. Both are ANSWER,
            # not identity: ``cell_evidence_admits`` decides on the evidence
            # block, so a flipped smoke status or a new KL kind changes which
            # units this producer may put on the menu -- and a re-review is
            # exactly what should stand between Tessera recording a smoke and
            # PrismaQuant admitting the route it names. The versions are here
            # for the same reason the image is: they scope the claim.
            + ([cell.runtime_vllm, cell.runtime_torch, cell.evidence.answer()]
               if cell.evidence is not None else [])
            + ([{"run_tables": [list(t) for t in cell.run_tables],
                 "covered_rungs_q256": sorted(cell.covered_rungs_q256)}]
               if cell.run_tables is not None else [])
            + ([{"arithmetic_identity": cell.arithmetic_identity}]
               if cell.arithmetic_identity else [])
            for cell in contract.cells
        ),
    }


def _answer_drift(reviewed: Mapping[str, Any], installed: Mapping[str, Any]
                  ) -> list[str]:
    """Field-level lines naming what moved, so the refusal is reviewable."""
    lines: list[str] = []
    for key in ("schema", "lane_schema", "quant_method", "required_regimes"):
        if reviewed.get(key) != installed.get(key):
            lines.append(
                f"  {key}: reviewed {reviewed.get(key)!r}, installed "
                f"{installed.get(key)!r}")
    r_fused = dict(reviewed.get("fused_module", {}))
    i_fused = dict(installed.get("fused_module", {}))
    r_lic = dict(r_fused.pop("fields", {}) or {})
    i_lic = dict(i_fused.pop("fields", {}) or {})
    for key in sorted(set(r_fused) | set(i_fused)):
        if r_fused.get(key) != i_fused.get(key):
            lines.append(
                f"  fused_module.{key}: reviewed {r_fused.get(key)!r}, "
                f"installed {i_fused.get(key)!r}")
    for field in sorted(set(r_lic) | set(i_lic)):
        if field not in r_lic:
            lines.append(
                f"  fused_module.fields[{field}]: NEW ({i_lic[field]!r}), not "
                "in the reviewed answer")
        elif field not in i_lic:
            lines.append(
                f"  fused_module.fields[{field}]: GONE from the installed "
                f"contract (reviewed {r_lic[field]!r})")
        elif r_lic[field] != i_lic[field]:
            lines.append(
                f"  fused_module.fields[{field}]: reviewed "
                f"{r_lic[field]!r}, installed {i_lic[field]!r}")
    r_fam, i_fam = reviewed.get("families", {}), installed.get("families", {})
    for family in sorted(set(r_fam) | set(i_fam)):
        if family not in r_fam:
            lines.append(f"  families[{family}]: NEW, not in the reviewed answer")
        elif family not in i_fam:
            lines.append(f"  families[{family}]: GONE from the installed contract")
        elif r_fam[family] != i_fam[family]:
            for k in sorted(set(r_fam[family]) | set(i_fam[family])):
                if r_fam[family].get(k) != i_fam[family].get(k):
                    lines.append(
                        f"  families[{family}].{k}: reviewed "
                        f"{r_fam[family].get(k)!r}, installed "
                        f"{i_fam[family].get(k)!r}")
    r_ext = {row["module_name_prefix"]: row
             for row in reviewed.get("native_extensions", ())}
    i_ext = {row["module_name_prefix"]: row
             for row in installed.get("native_extensions", ())}
    for prefix in sorted(set(r_ext) | set(i_ext)):
        if prefix not in r_ext:
            lines.append(
                f"  native_extensions[{prefix}]: NEW, not in the reviewed "
                "answer -- a library a serve can map that no fingerprint on "
                "this side was reviewed against")
        elif prefix not in i_ext:
            lines.append(
                f"  native_extensions[{prefix}]: GONE from the installed "
                "contract")
        elif r_ext[prefix] != i_ext[prefix]:
            for key in sorted(set(r_ext[prefix]) | set(i_ext[prefix])):
                if r_ext[prefix].get(key) != i_ext[prefix].get(key):
                    lines.append(
                        f"  native_extensions[{prefix}].{key}: reviewed "
                        f"{r_ext[prefix].get(key)!r}, installed "
                        f"{i_ext[prefix].get(key)!r}")
    r_lib = {row["name"]: row for row in reviewed.get("native_libraries", ())}
    i_lib = {row["name"]: row for row in installed.get("native_libraries", ())}
    for name in sorted(set(r_lib) | set(i_lib)):
        if name not in r_lib:
            lines.append(
                f"  native_libraries[{name}]: NEW, not in the reviewed answer -- "
                "a pinned native library a serve can map that no fingerprint was reviewed against")
        elif name not in i_lib:
            lines.append(f"  native_libraries[{name}]: GONE from the installed contract")
        elif r_lib[name] != i_lib[name]:
            lines.append(
                f"  native_libraries[{name}]: reviewed {r_lib[name]!r}, installed {i_lib[name]!r}")
    # Keyed by (platform, contract name, generated image): a platform may
    # publish one table per serving image since Tessera contract v33, and a
    # two-field key would fold them onto each other -- the second image's
    # table would then drift with nothing to compare it against.
    r_quant = {(row[0], row[1], row[2]): row
               for row in reviewed.get("activation_quantizers", ())}
    i_quant = {(row[0], row[1], row[2]): row
               for row in installed.get("activation_quantizers", ())}
    for name in sorted(set(r_quant) | set(i_quant), key=lambda scope: (*scope[:2], scope[2] or "")):
        if name not in r_quant:
            lines.append(
                f"  activation_quantizers[{name}]: NEW, not in the reviewed "
                "answer -- a rounding rule this producer has not read")
        elif name not in i_quant:
            lines.append(
                f"  activation_quantizers[{name}]: GONE from the installed "
                "contract -- a quantiser that was attested is now asserted")
        elif list(r_quant[name]) != list(i_quant[name]):
            lines.append(
                f"  activation_quantizers[{name}]: reviewed {r_quant[name]!r}, "
                f"installed {i_quant[name]!r}")
    r_cells = {tuple(c[:1])[0]: c for c in reviewed.get("cells", ())}
    i_cells = {tuple(c[:1])[0]: c for c in installed.get("cells", ())}
    for cell_id in sorted(set(r_cells) | set(i_cells)):
        if cell_id not in r_cells:
            lines.append(f"  cells[{cell_id}]: NEW, not in the reviewed answer")
        elif cell_id not in i_cells:
            lines.append(f"  cells[{cell_id}]: GONE from the installed contract")
        elif list(r_cells[cell_id]) != list(i_cells[cell_id]):
            lines.append(
                f"  cells[{cell_id}]: reviewed {r_cells[cell_id]!r}, installed "
                f"{i_cells[cell_id]!r}")
    return lines


def dev_pin_requested() -> str:
    """The commit the environment asks for, or ``""``."""
    return str(os.environ.get(TESSERA_DEV_PIN_ENV, "")).strip()


def contract_path():
    """Locate installed producer metadata via :func:`tessera_contract_resource.contract_resource_path`."""
    return tessera_contract_resource.contract_resource_path()


def packaged_contract_payload() -> dict:
    """The installed Tessera's ``runtime_contract.json``, parsed.

    Read through ``contract_path`` (backed by ``tessera_contract_resource.contract_resource_path``,
    the one resolver producer readers share) so these bytes are the bytes every other
    gate on this side reads.
    """
    from importlib.resources import as_file

    with as_file(contract_path()) as path:
        return json.loads(path.read_text(encoding="utf-8"))


def pinned_platform_axis():
    """The pinned contract's platform entries, loaded once per contract file.

    Returned as the whole :class:`~prismaquant.lane_eligibility.
    EligibilityTable` rather than a bare map, because the three-state answer
    (backed / unbacked / unstated) lives on it and a caller that reduced it to
    a boolean here would lose the difference between "this runtime says no"
    and "this table was never asked".

    An absent or unreadable table is an absence, not a zero: every platform
    then reads ``unstated`` and :func:`platform_backs` answers False, which is
    fail-closed and is what "no pinned runtime claims this route" should mean.
    """

    try:
        from importlib.resources import as_file

        with as_file(contract_path()) as path:
            return load_eligibility_table(contract_path=path)
    except Exception:  # pragma: no cover - an absent runtime is an absence
        return EligibilityTable(
            present=False, runtime_version="", runtime_commit="",
            contract_sha256="",
            absent_reason="the pinned Tessera contract could not be read")


def platform_backs(
    family: "str | TesseraFamily",
    target_platform: str,
    *,
    table=None,
) -> bool:
    """Does the PINNED runtime execute ``family`` natively on ``target_platform``?

    This replaces the SM comparison as the thing a gate decides on. An SM
    number is an NVIDIA vocabulary: it has no answer for ``gfx1151``, and
    resolving one from a platform id was a producer asserting what another
    runtime does -- exactly what principle 14 refuses. The contract publishes
    the answer per platform per family (``lane_eligibility.platforms[*]
    .executes``), so it is READ here, never derived from an id.

    Fail-closed on all three ways of not knowing: no table, a platform the
    table does not carry, and ``executes: null``. Only the last is a measured
    refusal; the caller that wants to tell them apart asks
    :meth:`EligibilityTable.platform_executes` for the third state.
    """
    from .tessera_formats import get_tessera_family

    spec = get_tessera_family(family)
    if table is None:
        table = pinned_platform_axis()
    if not getattr(table, "present", False):
        return False
    return bool(table.platform_backs(spec.name, target_platform))


def _require(block: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in block:
        raise TesseraContractError(f"{where} publishes no {key!r}")
    return block[key]


def _admit(block: Any, where: str, *, required: Sequence[str] = (),
           optional: Sequence[str] = ()) -> Mapping[str, Any]:
    """One contract object through the shared tolerant rule (#1548).

    A field this reader does not know is accepted and never read; one the
    producer marks ``must_understand`` that this reader does not know refuses
    the contract.  See :mod:`prismaquant.record_fields`.
    """
    return record_fields.admit_fields(block, where, required=required,
                                      optional=optional, error=TesseraContractError)


#: The top-level members PrismaQuant reads somewhere, by any reader of this
#: contract.  ``construction`` and ``changelog`` are published and read by no
#: one here, so a producer that marks either ``must_understand`` is refused.
_CONTRACT_MEMBERS_READ = (
    "schema", "contract_version", "quant_method", "versions", "native_extensions",
    "native_libraries", "formats", "lane_eligibility", "tensor_parallel",
    "expert_parallel", "fused_module", "activation_quantizers",
    "producer_interface", "activation_operators", "supported_quant_methods",
    "stock_kernel_overrides", "stock_activation_overrides",
)

#: The ``formats[]`` row members PrismaQuant reads somewhere.  The rows travel
#: as whole mappings into several consumers (``lane_eligibility`` and the
#: Tessera export lane among them), so this is their union.
_FORMAT_ROW_MEMBERS_READ = (
    "kind", "family", "grid", "name_pattern", "activation_contract", "activation_contracts",
    "reader_rate_range_q256", "reader_rate_step_q256", "attested_rungs_q256",
    "candidate_rungs_q256", "attested_wire", "residency_modes", "structures",
    "mode", "n_sub", "rungs", "allowable_rungs", "native_terminal_q256",
)


#: The one ``native_extensions[].match`` rule this reader implements.  A
#: contract naming another rule is REFUSED rather than read with this one:
#: the whole reason ``match`` is a value is that the predicate is not
#: guessable from the glob.
MATCH_BASENAME_FNMATCH = "basename_fnmatch"

_NATIVE_EXTENSION_MEMBERS = (
    "module_name_prefix", "filename_glob", "match", "source", "loaded_by",
    "routes", "when_unavailable", "lane",
)


def _parse_native_extensions(
    entries: Any, *, where: str
) -> tuple[TesseraNativeExtension, ...]:
    """Read ``native_extensions``, refusing anything a fingerprint can't use.

    Published since Tessera contract v7.  An older table does not carry it,
    and the honest answer there is a refusal: "this contract does not say what
    the plugin loads" is not the same statement as "the plugin loads nothing",
    and reading the second from the first is how a Tessera serve came to
    fingerprint as a stock serve in the first place.
    """
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise TesseraContractError(f"{where} must be a JSON array")
    if not entries:
        raise TesseraContractError(
            f"{where} is empty. A contract that publishes no loadable library "
            "makes every serve fingerprint identical on the one axis §7.4 "
            "keys reproducibility on, so an empty table is refused rather "
            "than read as 'loads nothing'."
        )
    from .tessera_serving_runtime_pin import (
        _EXTENSION_PREFIX_RE,
        library_matchers_overlap,
    )
    parsed: list[TesseraNativeExtension] = []
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        at = f"{where}[{i}]"
        if not isinstance(entry, Mapping):
            raise TesseraContractError(f"{at} must be a JSON object")
        _admit(entry, at, required=_NATIVE_EXTENSION_MEMBERS)
        raw_prefix = entry["module_name_prefix"]
        if not isinstance(raw_prefix, str) or _EXTENSION_PREFIX_RE.fullmatch(raw_prefix) is None:
            raise TesseraContractError(
                f"{at}.module_name_prefix must be a lowercase module-name prefix, got {raw_prefix!r}"
            )
        prefix = raw_prefix
        if prefix in seen:
            raise TesseraContractError(
                f"{at}.module_name_prefix {prefix!r} is declared twice")
        seen.add(prefix)
        rule = str(entry["match"])
        if rule != MATCH_BASENAME_FNMATCH:
            raise TesseraContractError(
                f"{at}.match is {rule!r}; this reader implements only "
                f"{MATCH_BASENAME_FNMATCH!r} (fnmatch the glob against the "
                "BASENAME of a mapped .so) and will not apply that predicate "
                "to a rule it does not know. The rule is a published value "
                "precisely because it is not guessable from the glob."
            )
        glob = str(entry["filename_glob"])
        # By MEANING, not by spelling, the same way the runtime's own
        # validator checks it: a library name this load path can produce must
        # match. A glob that matches nothing a serve maps is a fingerprint
        # that reports every serve identical.
        if not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob):
            raise TesseraContractError(
                f"{at}.filename_glob {glob!r} matches no library name the "
                f"load path can produce ({prefix}<build identity>.so)"
            )
        when = entry["when_unavailable"]
        if not isinstance(when, Mapping) or not when:
            raise TesseraContractError(
                f"{at}.when_unavailable must be a non-empty object keyed by "
                "residency mode"
            )
        behaviours: dict[str, Mapping[str, Any]] = {}
        for mode, behaviour in when.items():
            if not isinstance(behaviour, Mapping):
                raise TesseraContractError(
                    f"{at}.when_unavailable[{mode!r}] must be an object")
            _admit(behaviour, f"{at}.when_unavailable[{mode!r}]",
                   required=("status", "decoder"))
            behaviours[str(mode)] = {
                "status": str(behaviour["status"]),
                "decoder": (None if behaviour["decoder"] is None
                            else str(behaviour["decoder"])),
            }
        routes = entry["routes"]
        if (not isinstance(routes, Sequence)
                or isinstance(routes, (str, bytes)) or not routes):
            raise TesseraContractError(
                f"{at}.routes must name at least one route that needs it")
        # The lane block is read by the serving pin's reader, so the two
        # contracts a producer holds -- the pinned one and this development
        # one -- refuse the same block for the same reason, once.
        try:
            lane = parse_lane_claim(entry["lane"], f"{at}.lane", extension=prefix)
        except LaneEligibilityError as exc:
            raise TesseraContractError(str(exc)) from exc
        parsed.append(TesseraNativeExtension(
            module_name_prefix=prefix,
            filename_glob=glob,
            match=rule,
            source=str(entry["source"]),
            loaded_by=str(entry["loaded_by"]),
            routes=tuple(str(r) for r in routes),
            when_unavailable=behaviours,
            lane=lane,
        ))
    for i, ext_a in enumerate(parsed):
        for ext_b in parsed[i + 1:]:
            if library_matchers_overlap(
                ext_a.module_name_prefix, ext_a.filename_glob,
                ext_b.module_name_prefix, ext_b.filename_glob,
            ):
                raise TesseraContractError(
                    f"{where}: library matchers {ext_a.module_name_prefix!r} "
                    f"({ext_a.filename_glob!r}) and {ext_b.module_name_prefix!r} "
                    f"({ext_b.filename_glob!r}) overlap on loadable basenames"
                )
    return tuple(parsed)


def require_pin_native_extensions_match_contract(
    contract: "TesseraContract",
    pin: "Any | None" = None,
) -> None:
    """Refuse a pin whose extension table is not the pinned contract's.

    The middle link of the §7.4 chain.  ``tools/serve_fingerprint.py`` runs
    inside a serving container from a bootstrap with no installed package, so
    it can read neither this contract nor the pin's reader module: it reads
    the transported pin JSON beside itself -- a member of its gold-producer
    source closure -- and ``tests/test_tessera_serve_fingerprint.py`` refuses
    a tool that does not read the pin.  That test was the ONLY refusal in the
    chain, and the link it checked was the one that was already sound -- the
    pin itself was a hand-written claim about another runtime, maintained one
    repository over, where nothing here could refuse it on drift.  Rename the
    extension in the plugin and a Tessera serve fingerprinted as "nothing
    resident", which is the hole that existed before 2026-09-03, when the
    pattern named no Tessera library at all.

    Compared over the fields a residency predicate -- and the reading of an
    absent library -- is MADE of -- prefix, glob, the match rule, and what
    runs when the library is absent (``when_unavailable``) -- keyed by prefix,
    in both directions: a library the contract publishes and the pin omits
    makes the fingerprint go quietly short, and a library the pin invents is
    a claim about a runtime that does not load it.  A substitute decoder the
    pin mistranscribes names the wrong fallback in the §7.4 refusal, so the
    block is compared value for value, not merely for presence.
    """
    from .tessera_serving_runtime_pin import (
        TesseraServingRuntimePinError,
        library_matchers_overlap,
        load_tessera_serving_runtime_pin,
    )

    if pin is None:
        pin = load_tessera_serving_runtime_pin()
    lines: list[str] = []
    published: dict[str, dict[str, Any]] = {}
    published_rows: list[dict[str, Any]] = []
    for ext in contract.native_extensions:
        row = ext.as_contract_row()
        prefix = row["module_name_prefix"]
        published_rows.append(row)
        if prefix in published:
            lines.append(f"  contract.native_extensions[{prefix!r}]: duplicate library prefix")
        else:
            published[prefix] = row
    pinned: dict[str, dict[str, Any]] = {}
    pinned_rows: list[dict[str, Any]] = []
    for row in pin.native_extension_rows():
        prefix = row["module_name_prefix"]
        pinned_rows.append(row)
        if prefix in pinned:
            lines.append(f"  pin.serving_native_extensions[{prefix!r}]: duplicate library prefix")
        else:
            pinned[prefix] = row
    for prefix in sorted(set(published) | set(pinned)):
        if prefix not in pinned:
            lines.append(
                f"  {prefix!r}: the contract publishes it and the pin omits "
                "it -- a serve loading it would fingerprint as nothing "
                "resident")
        elif prefix not in published:
            lines.append(
                f"  {prefix!r}: the pin declares it and the contract "
                "publishes no such extension")
        elif published[prefix] != pinned[prefix]:
            for key in sorted(set(published[prefix]) | set(pinned[prefix])):
                if published[prefix].get(key) != pinned[prefix].get(key):
                    lines.append(
                        f"  {prefix!r}.{key}: contract "
                        f"{published[prefix].get(key)!r}, pin "
                        f"{pinned[prefix].get(key)!r}")
    pub_overrides: dict[str, dict[str, str]] = {}
    pub_override_source: dict[str, str] = {}
    pub_override_full_lib: dict[str, dict[str, Any]] = {}
    pub_override_rows: list[dict[str, str]] = []
    for block_name, entries, allow_digest in (
        ("stock_kernel_overrides", contract.stock_kernel_overrides, False),
        ("stock_activation_overrides", contract.stock_activation_overrides, True),
    ):
        for idx, ov in enumerate(entries):
            if not isinstance(ov, Mapping):
                lines.append(f"  {block_name}[{idx}]: override entry must be an object")
                continue
            if "library" not in ov or ov["library"] is None:
                continue
            try:
                row = _validate_override_library_object(
                    ov["library"], f"{block_name}[{idx}].library",
                    allow_source_sha256=allow_digest,
                )
            except TesseraContractError as exc:
                lines.append(f"  {exc}")
                continue
            full_lib = dict(ov["library"])
            prefix = row["module_name_prefix"]
            if prefix in published:
                lines.append(
                    f"  {block_name}[{prefix!r}]: duplicate library prefix with native_extensions"
                )
                pub_override_rows.append(row)
                continue
            if prefix in pub_overrides:
                if (block_name == "stock_activation_overrides"
                        and pub_override_source.get(prefix) == "stock_activation_overrides"
                        and pub_override_full_lib.get(prefix) == full_lib):
                    continue
                lines.append(
                    f"  {block_name}[{prefix!r}]: duplicate library prefix across contract tables"
                )
                pub_override_rows.append(row)
                continue
            pub_overrides[prefix] = row
            pub_override_source[prefix] = block_name
            pub_override_full_lib[prefix] = full_lib
            pub_override_rows.append(row)
    pin_overrides: dict[str, dict[str, str]] = {}
    pin_override_rows: list[dict[str, str]] = []
    for row in pin.stock_override_library_rows():
        prefix = row["module_name_prefix"]
        pin_override_rows.append(row)
        if prefix in pinned or prefix in pin_overrides:
            lines.append(
                f"  pin.serving_stock_override_libraries[{prefix!r}]: duplicate library prefix"
            )
        else:
            pin_overrides[prefix] = row
    pub_libs: dict[str, dict[str, Any]] = {}
    pub_lib_rows: list[dict[str, Any]] = []
    for idx, lib in enumerate(contract.native_libraries):
        if not isinstance(lib, Mapping):
            lines.append(f"  native_libraries[{idx}]: entry must be an object")
            continue
        name = lib.get("name")
        row = {
            "name": name,
            "filename_glob": lib.get("filename_glob"),
            "match": lib.get("match"),
            "abi_version": lib.get("abi_version"),
            "sha256": lib.get("sha256"),
            "when_unavailable": (
                {"status": lib["when_unavailable"].get("status"),
                 "decoder": lib["when_unavailable"].get("decoder")}
                if isinstance(lib.get("when_unavailable"), Mapping) else None
            ),
        }
        pub_lib_rows.append(row)
        if name in published or name in pub_overrides or name in pub_libs:
            lines.append(f"  native_libraries[{name!r}]: duplicate library identifier")
        else:
            pub_libs[name] = row
    pin_libs: dict[str, dict[str, Any]] = {}
    pin_lib_rows: list[dict[str, Any]] = []
    for row in pin.native_library_rows():
        name = row["name"]
        pin_lib_rows.append(row)
        if name in pinned or name in pin_overrides or name in pin_libs:
            lines.append(f"  pin.serving_native_libraries[{name!r}]: duplicate library identifier")
        else:
            pin_libs[name] = row
    for label, items in (
        ("contract", [
            *((r["module_name_prefix"], r["filename_glob"]) for r in (*published_rows, *pub_override_rows)),
            *((r["name"], r["filename_glob"]) for r in pub_lib_rows if isinstance(r.get("filename_glob"), str)),
        ]),
        ("pin", [
            *((r["module_name_prefix"], r["filename_glob"]) for r in (*pinned_rows, *pin_override_rows)),
            *((r["name"], r["filename_glob"]) for r in pin_lib_rows),
        ]),
    ):
        for i, (id_a, glob_a) in enumerate(items):
            for id_b, glob_b in items[i + 1:]:
                if library_matchers_overlap(id_a, glob_a, id_b, glob_b):
                    lines.append(
                        f"  {label}: library matchers {id_a!r} "
                        f"({glob_a!r}) and {id_b!r} "
                        f"({glob_b!r}) overlap on loadable basenames"
                    )
    for name in sorted(set(pub_libs) | set(pin_libs)):
        if name not in pin_libs:
            lines.append(
                f"  native_libraries[{name!r}]: the contract publishes it "
                "and the pin omits it -- a serve loading it would fingerprint identically to fallback")
        elif name not in pub_libs:
            lines.append(
                f"  native_libraries[{name!r}]: the pin declares it and "
                "the contract publishes no such native library")
        elif pub_libs[name] != pin_libs[name]:
            for key in sorted(set(pub_libs[name]) | set(pin_libs[name])):
                if pub_libs[name].get(key) != pin_libs[name].get(key):
                    lines.append(
                        f"  native_libraries[{name!r}].{key}: contract "
                        f"{pub_libs[name].get(key)!r}, pin {pin_libs[name].get(key)!r}")
    for prefix in sorted(set(pub_overrides) | set(pin_overrides)):
        if prefix not in pin_overrides:
            lines.append(
                f"  stock_overrides[{prefix!r}]: the contract publishes it "
                "and the pin omits it -- a serve loading it would fingerprint as stock")
        elif prefix not in pub_overrides:
            lines.append(
                f"  stock_overrides[{prefix!r}]: the pin declares it and "
                "the contract publishes no such override library")
        elif pub_overrides[prefix] != pin_overrides[prefix]:
            for key in sorted(set(pub_overrides[prefix]) | set(pin_overrides[prefix])):
                if pub_overrides[prefix].get(key) != pin_overrides[prefix].get(key):
                    lines.append(
                        f"  stock_overrides[{prefix!r}].{key}: contract "
                        f"{pub_overrides[prefix].get(key)!r}, pin "
                        f"{pin_overrides[prefix].get(key)!r}")
    if lines:
        raise TesseraServingRuntimePinError(
            "The Tessera serving pin's serving_native_extensions is not the "
            f"pinned contract's native_extensions table ({contract.path}):\n"
            + "\n".join(lines) + "\n"
            "The pin is a TRANSCRIPTION of that table (principle 14: a claim "
            "about another runtime is attested, never asserted), and "
            "tools/serve_fingerprint.py carries the same rows because it "
            "cannot read either file from inside a serving container. Fix the "
            "pin, and the tool's TESSERA_NATIVE_EXTENSIONS with it, in one "
            "commit."
        )

#: The ``activation_quantizers`` grammars this reader implements.  A block
#: naming any other schema is REFUSED rather than read with one of these: the
#: whole point of the block is that nothing here guesses at a runtime's
#: arithmetic, and guessing at the shape it published it in is the same
#: mistake one level up.
#:
#: v1 (Tessera contract v25) publishes ``platforms[p]`` as one attestation
#: object.  v2 (Tessera contract v33, tessera#555) publishes a LIST of them,
#: one per serving image, because the fp4 rounding decision belongs to the
#: runtime's compiled operator and two builds of one operator are two objects.
#: Both are read here, into the same three-level table: a v1 block is a v2
#: list of one.  What the list costs is that "which attestation" stops being
#: obvious, and the answer is never "the first one" -- see
#: :func:`require_activation_quantizer_attested`.
ACTIVATION_QUANTIZER_SCHEMA_V1 = "tessera.activation-quantizer.v1"
ACTIVATION_QUANTIZER_SCHEMA_V2 = "tessera.activation-quantizer.v2"
ACTIVATION_QUANTIZER_SCHEMA_V3 = "tessera.activation-quantizer.v3"
#: Kept as the v1 spelling for callers that import it by its old name.
ACTIVATION_QUANTIZER_SCHEMA = ACTIVATION_QUANTIZER_SCHEMA_V1
ACTIVATION_QUANTIZER_SCHEMAS = (ACTIVATION_QUANTIZER_SCHEMA_V1,
                                ACTIVATION_QUANTIZER_SCHEMA_V2,
                                ACTIVATION_QUANTIZER_SCHEMA_V3)

#: The vocabulary of one ``contracts[]`` entry this reader transcribes.  Each
#: is a fact about what the published vectors MEAN, and a different value is a
#: different quantiser -- so each is compared, never defaulted.
_ATTESTED_UNIT = "group"
_ATTESTED_GRID = "E2M1"
_ATTESTED_BLOCK_SCALE = "UE4M3"
_ATTESTED_OP = "torch.ops._C.scaled_fp4_quant"
_ATTESTED_GLOBAL_SCALE = "static_per_module"

_ACTIVATION_CONTRACT_MEMBERS = (
    "op", "unit", "unit_length", "grid", "block_scale", "global_scale",
    "vectors",
)
_ACTIVATION_VECTOR_MEMBERS = (
    "id", "boundary", "global_scale", "input", "stored_scale", "codes",
)
#: The members of ``platforms[p]`` this reader reads.  ``generated`` is the
#: scope the table was taken under (RobTand/prismaquant#715).  A further member
#: is accepted and never read unless the producer marks it ``must_understand``
#: (#1548).
_ACTIVATION_PLATFORM_MEMBERS = ("contracts", "generated")
#: The fields of ``platforms[p].generated`` this reader requires.  All of them:
#: a table that names its box but not its build, or its build but not its
#: image, does not say what a consumer has to compare against.
_ACTIVATION_GENERATED_MEMBERS = (
    "image", "vllm", "torch", "device", "compute_capability", "driver",
    "generator_sha256",
)


@dataclass(frozen=True, slots=True)
class ActivationQuantizerVector:
    """One probe group the runtime ran its kernel on, verbatim.

    Bit patterns rather than decimal literals, because the disagreement this
    table settles lives at ties: a decimal that re-parses one ULP off the
    midpoint tests the arithmetic instead of the rounding RULE, and would make
    the attestation pass or fail on the JSON writer's formatting.

    A whole group of ``unit_length`` values, not one element, which is what
    lets this attest BOTH halves of the quantiser -- the ``amax -> UE4M3``
    scale the kernel stored, and the code each element became under it.
    """

    #: The generator's name for this probe, and the boundary it covers.
    #: Identity: the coverage check below is numeric, so a mislabelled probe
    #: cannot buy coverage it does not reach.
    id: str
    boundary: str
    #: IEEE-754 binary32 bits of the module's ``trellis_input_global_scale``.
    global_scale_bits: int
    #: bfloat16 bit patterns, one per element of the group.
    input_bits: tuple[int, ...]
    #: The ``float8_e4m3fn`` byte the kernel STORED for this group.
    stored_scale_byte: int
    #: The codes the kernel emitted, read back from its packed output: bit 3
    #: the sign, bits 0..2 the index into the positive E2M1 magnitudes.
    codes: tuple[int, ...]

    def as_row(self) -> list:
        return [self.id, self.boundary, self.global_scale_bits,
                list(self.input_bits), self.stored_scale_byte, list(self.codes)]


@dataclass(frozen=True, slots=True)
class ActivationQuantizerGeneration:
    """``activation_quantizers.platforms[p].generated``: the table's scope.

    The vectors say what the kernel emitted.  This says WHICH kernel: the
    image the runtime ran to emit them, and the build inside it.  The two are
    one claim -- principle 14's corollary is that a capability claim inherits
    the scope of the artifact it was measured on -- and until #715 this
    producer read the vectors and dropped the scope, so a cell measured in
    another build of the same operator carried an attestation that did not
    cover it.

    Published at the PLATFORM level, not per contract: #715's text quotes it
    under ``contracts[...]``, but the pinned bytes (``db9ca4c0…``, Tessera
    ``4c384e6049``) and master both publish it beside ``contracts``, one
    generation for every contract the platform attests.  Each row for the
    platform carries it, which is the same fact addressed the way a consumer
    reads it.
    """

    image: str | None
    vllm: str | None
    torch: str
    device: str
    compute_capability: str | None
    driver: str
    generator_sha256: str
    gcn_arch: str | None = None

    def as_stamp(self) -> dict:
        """The scope, as a producer freezes it beside the attestation."""
        return {field: getattr(self, field)
                for field in (*_ACTIVATION_GENERATED_MEMBERS, "gcn_arch")
                if field in ("image", "vllm") or getattr(self, field) is not None}


@dataclass(frozen=True, slots=True)
class ActivationQuantizerAttestation:
    """One ``activation_quantizers.platforms[p].contracts[c]`` entry.

    What the name-only ``activation_contract`` field never said.  The string
    ``"e2m1_group16_ue4m3_static"`` names a quantiser; it does not say what
    that quantiser does at a tie, at the top of the lattice, or at the block
    scale's underflow, and PrismaQuant's priced activation residual is the
    output of its own re-implementation of exactly those decisions
    (``nvfp4_activation_contract.nvfp4_activation_qdq_served``).  Two
    implementations of one name are two objects, and on 2026-09-13 they were
    measured to be: single E2M1 code flips on ~3.4% of one tensor, 0.0957 and
    0.1436 of divergence on the activation representation, while the GEMM gate
    passed on both.  This is the table that makes the rule attested rather than
    asserted.
    """

    platform: str
    activation_contract: str
    op: str
    unit: str
    unit_length: int
    grid: str
    block_scale: str
    #: How the global scale is supplied, as the runtime names it.
    global_scale: str
    vectors: tuple[ActivationQuantizerVector, ...]
    #: The platform's ``generated`` block, or ``None`` when the table
    #: publishes none.  ``None`` is not a pass: it travels into the stamp as
    #: an explicit absence and the consumer refuses an unscoped attestation
    #: (RobTand/prismaquant#715).
    generated: "ActivationQuantizerGeneration | None" = None

    def answer(self) -> list:
        """The gate-read projection, for :func:`contract_answer`.

        Every vector is in it.  A table that silently dropped the 1.75 midpoint
        would admit the same families while attesting strictly less, so the
        vectors ARE answer, not identity.  ``op`` is in it too: the same table
        produced by a different symbol is a different claim about what a serve
        runs.

        ``generated.image`` joined it at Tessera contract v33 (schema v2),
        when a platform started publishing one table per serving image: the
        image is what SELECTS which table covers a measurement
        (:func:`require_activation_quantizer_attested`), so it is a value an
        admission decision is made of rather than provenance -- and without it
        two byte-identical tables project two identical rows, which the
        answer's drift key would then read as one.  The rest of ``generated``
        stays out: ``vllm`` and ``torch`` are inside the image the digest
        already pins, ``device``, ``compute_capability`` and ``driver`` are
        host facts nothing here compares, and ``generator_sha256`` names the
        script.  ``generator`` stays out for the same reason.
        """
        return [self.platform, self.activation_contract,
                self.generated.image if self.generated else None,
                self.op, self.unit,
                int(self.unit_length), self.grid, self.block_scale,
                self.global_scale, [v.as_row() for v in self.vectors]]


@dataclass(frozen=True, slots=True)
class RowTermAttestation:
    platform: str
    activation_contract: str
    generated: ActivationQuantizerGeneration
    backend: str
    op: str
    kernel_build: str
    vectors: tuple[RowTermVector, ...]

    def answer(self) -> list:
        return [self.platform, self.activation_contract, self.generated.image,
                self.backend, self.op, self.kernel_build, [vector.as_row() for vector in self.vectors]]


_BARE_METAL_ATTESTATION = "bare-metal"
ActivationAttestations = Mapping[str, Mapping[str, Mapping[
    str, ActivationQuantizerAttestation | RowTermAttestation]]]


def _parse_activation_quantizers(payload: Mapping[str, Any], path: str) -> ActivationAttestations:
    """Read ``activation_quantizers``, or read that there is none.

    Absence is permitted HERE and refused in
    :func:`require_activation_quantizer_attested`.  The split is deliberate:
    every other gate on this contract -- admission, the fingerprint, the fused
    licence -- was sound before this block existed, and making the parser
    refuse would take them all down to fix an activation-pricing defect they
    have nothing to do with.  What must never happen is the other reading: a
    missing block silently satisfying a check.
    """
    block = payload.get("activation_quantizers")
    if block is None:
        return {}
    where = f"{path}.activation_quantizers"
    if not isinstance(block, Mapping):
        raise TesseraContractError(f"{where} must be a JSON object")
    schema = block.get("schema")
    if schema not in ACTIVATION_QUANTIZER_SCHEMAS:
        raise TesseraContractError(
            f"{where}.schema is {schema!r}; this reader implements only "
            f"{list(ACTIVATION_QUANTIZER_SCHEMAS)}. A quantiser table in a "
            "grammar this reader has not been taught is a review, not a thing "
            "to read with the grammar it happens to have.")
    v3 = schema == ACTIVATION_QUANTIZER_SCHEMA_V3
    _admit(block, where, required=("schema", "generator") if v3 else ("schema",),
           optional=("platforms",))
    if v3 and (not isinstance(block["generator"], str)
               or not block["generator"].startswith("experiments/")):
        raise TesseraContractError(f"{where}.generator must be a path under experiments/")
    platforms = _require(block, "platforms", where)
    if not isinstance(platforms, Mapping):
        raise TesseraContractError(f"{where}.platforms must be a JSON object")
    lane = payload.get("lane_eligibility")
    lane_cells = lane.get("cells", ()) if v3 and isinstance(lane, Mapping) else ()
    if not isinstance(lane_cells, (list, tuple)):
        lane_cells = ()
    table = {}
    for platform, published in platforms.items():
        spot = f"{where}.platforms[{platform}]"
        if v3 and lane is not None and (
                not isinstance(lane, Mapping) or platform not in lane.get("platforms", {})):
            raise TesseraContractError(f"{spot} is not a published platform")
        if schema != ACTIVATION_QUANTIZER_SCHEMA_V1:
            if not isinstance(published, list):
                raise TesseraContractError(
                    f"{spot} must be a JSON array under {schema!r}: the schema publishes one "
                    "attestation per serving image, and a reader that also "
                    "accepted the v1 object here would be guessing which "
                    "grammar it was handed.")
            if not published:
                raise TesseraContractError(
                    f"{spot} is an empty array. A platform that publishes no "
                    "attestation at all says nothing this reader can price "
                    "against; publish one or publish no platform entry.")
            entries = [(f"{spot}[{i}]", item)
                       for i, item in enumerate(published)]
        else:
            if not isinstance(published, Mapping):
                raise TesseraContractError(f"{spot} must be a JSON object")
            entries = [(spot, published)]
        by_image = {}
        row_operators = set()
        served = tuple(cell.get("activation_contract") for cell in lane_cells
                       if isinstance(cell, Mapping) and cell.get("platform") == platform)
        lane_platform = lane.get("platforms", {}).get(platform) if isinstance(lane, Mapping) else None
        bare_metal = (v3 and platform in ("gfx1151", "gfx1201")
                      and isinstance(lane_platform, Mapping)
                      and lane_platform.get("backend") == "hip"
                      and lane_platform.get("gcn_arch") == platform
                      and "serve_image" in lane_platform and lane_platform["serve_image"] is None)
        for at, entry in entries:
            key, rows = _parse_activation_platform_entry(
                entry, platform=str(platform), where=at, v3=v3, served=served,
                bare_metal=bare_metal)
            if key in by_image:
                raise TesseraContractError(
                    f"{at} publishes a second attestation for image {key!r}, "
                    "which the reader already read on this platform. Two "
                    "tables for one image are two answers to one question, "
                    "and picking either is a guess; publish one attestation "
                    "per image.")
            for row in rows.values():
                if isinstance(row, RowTermAttestation):
                    scope = (row.activation_contract, row.platform, row.backend)
                    if scope in row_operators:
                        raise TesseraContractError(f"{at}: duplicate row-term attestation for {scope}")
                    row_operators.add(scope)
            by_image[key] = rows
        if len(by_image) > 1 and "" in by_image:
            raise TesseraContractError(
                f"{spot} publishes {len(by_image)} attestations and one of "
                "them names no `generated` block, so nothing says which image "
                "it covers. With more than one table on a platform the image "
                "is what selects, and an unscoped table cannot be selected "
                "(RobTand/prismaquant#715).")
        table[str(platform)] = by_image
    return table


def _parse_activation_platform_entry(
    entry: Any, *, platform: str, where: str, v3: bool = False, served: Sequence[str] = (),
    bare_metal: bool = False,
) -> tuple[str, dict]:
    """One ``platforms[p]`` attestation: its image key and its contract rows.

    The same object under both grammars -- v1 publishes exactly one of these
    and v2 a list of them -- so the member vocabulary, the scope block and the
    contract rows are read here once and the caller only decides how many to
    expect.

    The KEY is the image the table was generated in: its content digest when
    the contract names a digest reference, and the reference verbatim when it
    does not.  A digest is what the consumer compares (a tag moves, and one
    digest can sit behind two repository names), so keying on it makes two
    tables for one build a refusal at read time rather than an ambiguity at
    selection time.  A table with no ``generated`` block keys on ``""``: it
    names no image, which is permitted for a lone v1 table -- the consumer
    refuses it as unscoped -- and refused beside a second table above.
    """
    if not isinstance(entry, Mapping):
        raise TesseraContractError(f"{where} must be a JSON object")
    # A member beside the quantiser tables that nothing here reads is
    # accepted; one the producer says a reader may not skip is refused.
    _admit(entry, where, optional=_ACTIVATION_PLATFORM_MEMBERS)
    contracts = _require(entry, "contracts", where)
    if not isinstance(contracts, Mapping):
        raise TesseraContractError(f"{where}.contracts must be a JSON object")
    arch_field = None
    if v3:
        arch_field = "gcn_arch" if platform.startswith("gfx") else "compute_capability"
    allow_null_image = bare_metal and bool(contracts) and contracts.keys() <= ROW_TERM_OPS.keys()
    generated = _parse_activation_generated(entry.get("generated"), f"{where}.generated",
                                            arch_field=arch_field, allow_null_image=allow_null_image)
    if v3 and (generated is None or not contracts or (
            generated.image is not None and not _DIGEST_IMAGE.fullmatch(generated.image))):
        raise TesseraContractError(f"{where} requires a digest-pinned generated image and contracts")
    rows = {}
    for name, row in contracts.items():
        at = f"{where}.contracts[{name}]"
        if name in ROW_TERM_OPS:
            if not v3:
                raise TesseraContractError(f"{at} requires {ACTIVATION_QUANTIZER_SCHEMA_V3}")
            try:
                backend, op, build, vectors = parse_row_terms(row, name, platform, at)
            except ValueError as exc:
                raise TesseraContractError(str(exc)) from exc
            if not re.fullmatch(r"[0-9a-f]{64}", generated.generator_sha256):
                raise TesseraContractError(f"{at}.generated.generator_sha256 must name a generator SHA-256")
            if backend == "cuda" and (
                    generated.compute_capability is None
                    or not re.fullmatch(r"[0-9]+\.[0-9]+", generated.compute_capability)
                    or platform != "sm_" + generated.compute_capability.replace(".", "")):
                raise TesseraContractError(f"{at}.generated.compute_capability must match the CUDA platform")
            if backend == "rocm" and generated.gcn_arch != platform:
                raise TesseraContractError(f"{at}.generated.gcn_arch must match the ROCm platform")
            rows[name] = RowTermAttestation(platform, name, generated, backend, op, build, vectors)
        else:
            if v3 and name != "e2m1_group16_ue4m3_static":
                raise TesseraContractError(f"{at} has no static group probe grammar")
            if v3 and name not in served:
                raise TesseraContractError(f"{at} has no cell on {platform!r} that executes {name!r}")
            rows[str(name)] = _parse_activation_contract(
                row, platform=platform, name=str(name), where=at, generated=generated)
    if generated is None:
        return "", rows
    return (activation_image_key(generated.image) if generated.image is not None else _BARE_METAL_ATTESTATION), rows


def activation_image_key(reference: Any) -> str:
    """The key one image reference is read under, digest first.

    ``repository@sha256:<64 hex>`` keys on the 64 hex digits alone, because
    that is the only part that names bytes: the same build reaches a local
    registry under another repository name, and the GLM-5.3 campaign image is
    exactly that case.  Anything else -- a tag, a bare name -- keys on the
    reference verbatim, so it parses and can never be selected by a digest
    comparison.
    """
    text = str(reference)
    return text.split("@sha256:", 1)[1] if _DIGEST_IMAGE.fullmatch(text) else text


def _parse_activation_generated(entry: Any, where: str, *, arch_field: str | None = None,
                                allow_null_image: bool = False
                                ) -> "ActivationQuantizerGeneration | None":
    """Read the table's scope, or read that it publishes none.

    Absence returns ``None`` rather than refusing, for the same reason
    :func:`_parse_activation_quantizers` permits a missing block: every other
    gate on this contract was sound before the scope existed.  The refusal
    lives where the claim is consumed -- an attested stamp with no scope is
    ``not verified`` at
    :func:`native_operator_panel.require_panel_execution_scope` -- so a
    missing scope can never become a silent pass.

    A PRESENT block is read strictly: every member this reader compares must
    be present, and each a non-empty string.  A half-written scope is worse
    than none, because it looks like an answer.  A member added beside them
    is accepted and never read (#1548).
    """
    if entry is None:
        return None
    if not isinstance(entry, Mapping):
        raise TesseraContractError(f"{where} must be a JSON object")
    fields = _ACTIVATION_GENERATED_MEMBERS
    if arch_field == "gcn_arch":
        fields = tuple("gcn_arch" if field == "compute_capability" else field for field in fields)
    _admit(entry, where, required=fields)
    nullable = ("image", "vllm") if allow_null_image and entry["image"] is None and entry["vllm"] is None else ()
    for field in fields:
        value = entry[field]
        if field not in nullable and (not isinstance(value, str) or not value.strip()):
            raise TesseraContractError(
                f"{where}.{field} must be a non-empty string, got {value!r}")
    return ActivationQuantizerGeneration(
        **({"compute_capability": None} | {field: entry[field] for field in fields}))


def _parse_activation_contract(entry: Any, *, platform: str, name: str,
                               where: str,
                               generated: "ActivationQuantizerGeneration | None" = None,
                               ) -> ActivationQuantizerAttestation:
    if not isinstance(entry, Mapping):
        raise TesseraContractError(f"{where} must be a JSON object")
    # Each member here is a fact about what the vectors MEAN, so each is
    # required and compared.  A member added beside them is accepted and
    # never read, unless the producer marks it must-understand (#1548).
    _admit(entry, where, required=_ACTIVATION_CONTRACT_MEMBERS)
    length = _require(entry, "unit_length", where)
    if type(length) is not int or length < 1:
        raise TesseraContractError(
            f"{where}.unit_length must be a positive integer, got {length!r}")
    raw = _require(entry, "vectors", where)
    if (not isinstance(raw, Sequence) or isinstance(raw, (str, bytes))
            or not raw):
        raise TesseraContractError(f"{where}.vectors must be a non-empty array")
    vectors = []
    for i, vector in enumerate(raw):
        spot = f"{where}.vectors[{i}]"
        if not isinstance(vector, Mapping):
            raise TesseraContractError(f"{spot} must be a JSON object")
        _admit(vector, spot, required=_ACTIVATION_VECTOR_MEMBERS)
        inputs = vector["input"]
        codes = vector["codes"]
        for field, value in (("input", inputs), ("codes", codes)):
            if (not isinstance(value, Sequence)
                    or isinstance(value, (str, bytes))
                    or len(value) != length):
                raise TesseraContractError(
                    f"{spot}.{field} must carry exactly unit_length "
                    f"({length}) entries, got "
                    f"{len(value) if hasattr(value, '__len__') else value!r}")
        vectors.append(ActivationQuantizerVector(
            id=str(vector["id"]), boundary=str(vector["boundary"]),
            global_scale_bits=_parse_hex(vector["global_scale"], 8, spot,
                                         "global_scale"),
            input_bits=tuple(_parse_hex(bits, 4, spot, "input")
                             for bits in inputs),
            stored_scale_byte=_parse_byte(vector["stored_scale"], spot),
            codes=tuple(_parse_code(code, spot) for code in codes),
        ))
    return ActivationQuantizerAttestation(
        platform=platform, activation_contract=name,
        op=str(_require(entry, "op", where)),
        unit=str(_require(entry, "unit", where)),
        unit_length=length,
        grid=str(_require(entry, "grid", where)),
        block_scale=str(_require(entry, "block_scale", where)),
        global_scale=str(_require(entry, "global_scale", where)),
        vectors=tuple(vectors),
        generated=generated,
    )


def _parse_hex(value: Any, digits: int, where: str, key: str) -> int:
    """``"0x3f800000"`` -> ``int``, or refuse.

    Lowercase, ``0x``-prefixed, exactly ``digits`` wide.  Strict because a
    short form is ambiguous about width and a decimal integer here would be a
    different field.
    """
    text = str(value)
    if (len(text) != digits + 2 or not text.startswith("0x")
            or any(c not in "0123456789abcdef" for c in text[2:])):
        raise TesseraContractError(
            f"{where}.{key} must be '0x' plus {digits} lowercase hex digits, "
            f"got {value!r}")
    return int(text, 16)


def _parse_byte(value: Any, where: str) -> int:
    if type(value) is not int or not 0 <= value <= 255:
        raise TesseraContractError(
            f"{where}.stored_scale must be an integer byte 0..255, got "
            f"{value!r}")
    return value


def _parse_code(value: Any, where: str) -> int:
    if type(value) is not int or not 0 <= value <= 15:
        raise TesseraContractError(
            f"{where}.codes entries must be integers 0..15, got {value!r}")
    return value


def packaged_activation_quantizers() -> tuple[str, dict]:
    """The installed runtime's quantiser tables, with the bytes' digest.

    Read straight from the packaged JSON through :func:`contract_path`, NOT
    through :func:`load_tessera_contract`: that one is the development pin and
    returns ``None`` when the pin is not requested, and "the pin is not
    requested" must not be a way for an unattested quantiser to be priced.
    The digest travels with the table so a producer can stamp WHICH bytes
    attested it. It must also match the independently reviewed serving pin:
    otherwise an installed v25 table would admit fp4 pricing while the pin
    still declares v24, bypassing the review that moves the pin.
    """
    from importlib.resources import as_file

    with as_file(contract_path()) as path:
        raw = Path(path).read_bytes()
    sha = bytes_sha256hex(raw)
    from .tessera_serving_runtime_pin import (
        load_tessera_serving_runtime_pin,
        require_exact_tessera_runtime_pin,
    )

    require_exact_tessera_runtime_pin(
        load_tessera_serving_runtime_pin(), installed_contract_sha256=sha)
    payload = json.loads(raw.decode("utf-8"))
    return sha, _parse_activation_quantizers(payload, str(contract_path()))


#: The contract version that first publishes per-unit (one expert projection)
#: rung assignment for routed expert stacks (PrismaQuant #2319; the shared
#: D36 contract with RobTand/tessera#967).  A mixed-rate routed stack is
#: expressible only when the INSTALLED runtime publishes at least this
#: version AND the exact capability block below; both checks refuse by name,
#: and neither moves the dev pin, the serving pin or any admission answer.
ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION = 57
#: ``producer_interface.routed_units`` -- the exact block the v57 contract
#: publishes, transcribed here and compared field for field.  A renamed or
#: reworded field is a different capability, not this one.
ROUTED_UNIT_ASSIGNMENT_SCHEMA = "tessera.routed-unit-assignment.v1"
ROUTED_UNIT_ASSIGNMENT_BLOCK = {
    "schema": ROUTED_UNIT_ASSIGNMENT_SCHEMA,
    "plannable_unit": "expert_projection",
    "plan_field": "unit_q256",
    "q256_spelling": "int_or_per_role_or_expert_role_matrix",
    "production_admission": "requires_lane_qualification",
}


def packaged_routed_unit_capability() -> tuple[str, dict]:
    """The installed runtime's per-unit routed assignment capability.

    Read straight from the packaged JSON through :func:`contract_path`, like
    :func:`packaged_activation_quantizers`, and deliberately NOT through the
    dev pin: the pin's reviewed answer is a v45-era admission answer, and a
    capability read must refuse on the CAPABILITY (this version plus this
    block), never on a pin nobody moved.  There is no serving-pin leg here
    either -- which bytes installed is not what this gate decides; the block
    itself carries ``production_admission`` and nothing here relaxes it.

    Returns ``(contract_sha256, capability_block)``.  Refuses, naming the
    required contract version, when no tessera package is importable, the
    packaged table is unreadable, ``contract_version`` is below
    :data:`ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION`, or the published block
    is not exactly :data:`ROUTED_UNIT_ASSIGNMENT_BLOCK`.
    """
    from importlib.resources import as_file

    try:
        with as_file(contract_path()) as path:
            raw = Path(path).read_bytes()
    except (ImportError, ModuleNotFoundError, OSError, AttributeError,
            TypeError, ValueError) as exc:
        raise TesseraContractError(
            "no installed tessera.serving package to read a per-unit routed "
            f"assignment capability from ({exc}); mixed-rate routed stacks "
            "require the Tessera runtime contract "
            f"v{ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION} with "
            f"producer_interface.routed_units ({ROUTED_UNIT_ASSIGNMENT_SCHEMA})"
        ) from exc
    sha = bytes_sha256hex(raw)
    where = str(path)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TesseraContractError(
            f"{where}: packaged contract is not readable JSON ({exc}); "
            "mixed-rate routed stacks require the Tessera runtime contract "
            f"v{ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION} with "
            f"producer_interface.routed_units ({ROUTED_UNIT_ASSIGNMENT_SCHEMA})"
        ) from exc
    version = payload.get("contract_version")
    if type(version) is not int or version < ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION:
        raise TesseraContractError(
            f"{where}: contract_version {version!r} does not support per-unit "
            "routed assignment; mixed-rate routed stacks require the Tessera "
            f"runtime contract v{ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION} "
            f"with producer_interface.routed_units ({ROUTED_UNIT_ASSIGNMENT_SCHEMA})"
        )
    producer = payload.get("producer_interface")
    if not isinstance(producer, Mapping) or "routed_units" not in producer:
        raise TesseraContractError(
            f"{where}: publishes no producer_interface.routed_units; "
            "mixed-rate routed stacks require the Tessera runtime contract "
            f"v{ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION} with "
            f"producer_interface.routed_units ({ROUTED_UNIT_ASSIGNMENT_SCHEMA})"
        )
    block = producer["routed_units"]
    if block != ROUTED_UNIT_ASSIGNMENT_BLOCK:
        if not isinstance(block, Mapping):
            published = repr(block)
            fields: list[str] = ["<not an object>"]
        else:
            published = ""
            fields = sorted(
                key for key in set(block) | set(ROUTED_UNIT_ASSIGNMENT_BLOCK)
                if block.get(key) != ROUTED_UNIT_ASSIGNMENT_BLOCK.get(key))
        raise TesseraContractError(
            f"{where}: producer_interface.routed_units is not the per-unit "
            f"routed assignment capability this reader requires "
            f"({'; '.join(f'{key}: published {block.get(key)!r}, required '
                          f'{ROUTED_UNIT_ASSIGNMENT_BLOCK.get(key)!r}' for key in fields)
              if published == '' else published}); mixed-rate routed stacks "
            "require the Tessera runtime contract "
            f"v{ROUTED_UNIT_ASSIGNMENT_CONTRACT_VERSION} "
            f"({ROUTED_UNIT_ASSIGNMENT_SCHEMA})"
        )
    return sha, dict(block)


def _select_activation_attestation_set(
    table: Mapping[str, Any], *, platform: str, executing_image: str | None,
) -> "Mapping[str, ActivationQuantizerAttestation | RowTermAttestation]":
    """The one attestation this run may price against, or a refusal.

    Since Tessera contract v33 a platform may publish several tables, one per
    serving image, and the rule is the one the consumer already enforces on a
    frozen panel: a cell is covered only by the attestation whose
    ``generated.image`` is the image it EXECUTES in (#715).  Reading that rule
    forward to the point the stamp is produced is what makes the list safe:

    * one table, no image named by the caller -- read it, exactly as a v1
      contract has always been read.  The image still travels into the stamp,
      and ``native_operator_panel.require_panel_execution_scope`` still
      refuses the panel when the executing image is another one, so this is
      the same verdict taken later rather than a gap.
    * an image named -- select by CONTENT DIGEST.  Exactly one table may
      match; none is a refusal that names both sides, and a reference with no
      digest is a refusal rather than a comparison made on a name.
    * several tables and no image named -- REFUSED.  There is no first entry
      here: picking one would be the producer asserting which build it ran,
      which is the assertion principle 14 exists to refuse.
    """
    by_image = table.get(platform) or {}
    if not by_image:
        return {}
    if executing_image is None and _BARE_METAL_ATTESTATION in by_image:
        return by_image[_BARE_METAL_ATTESTATION]
    if executing_image:
        if not _DIGEST_IMAGE.fullmatch(executing_image):
            raise TesseraContractError(
                f"the executing image {executing_image!r} is not a digest "
                "reference (repository@sha256:<64 lowercase hex>), so there "
                "is nothing here to compare against the attested image: a tag "
                "names a moving target. Name the digest the serve resolved "
                "(RobTand/prismaquant#715).")
        key = activation_image_key(executing_image)
        if key in by_image:
            return by_image[key]
        raise TesseraContractError(
            f"the pinned Tessera contract publishes no quantiser attestation "
            f"generated in the executing image on {platform!r}.\n"
            f"  executing image: {executing_image}\n"
            f"  attested images: {sorted(by_image) or 'none'}\n"
            "Two builds of one operator are two objects (#567), so a table "
            "taken in another image does not cover this run. Re-measure in an "
            "attested image, or publish a table generated in this one; there "
            "is no tolerance and no allow-list here.")
    if len(by_image) > 1:
        raise TesseraContractError(
            f"the pinned Tessera contract publishes {len(by_image)} quantiser "
            f"attestations on {platform!r}, one per serving image "
            f"({sorted(by_image)}), and this call named none. Which rounding "
            "rule covers a measurement is decided by the image it executes "
            "in, never by the order the contract lists them in: pass "
            "executing_image=<repository@sha256:...> "
            "(RobTand/prismaquant#715, #926).")
    return next(iter(by_image.values()))


def require_activation_quantizer_attested(
    activation_contract: str,
    *,
    platform: str,
    table: ActivationAttestations | None = None,
    contract_sha256: str = "",
    executing_image: str | None = "",
    kernel_build: str | None = None,
) -> dict:
    """Check the runtime's probe bytes and return the attestation stamp.

    Row-term verification requires the executing image digest and kernel build.
    Pass None as the image for a published bare-metal ROCm attestation.
    Static verification checks the probe coverage, scale bytes, and element
    codes. A platform with several image records requires an image digest
    to select a record.
    """
    sha = contract_sha256
    if table is None:
        sha, table = packaged_activation_quantizers()
    published = _select_activation_attestation_set(
        table, platform=str(platform), executing_image=executing_image)
    row = published.get(str(activation_contract))
    if row is None:
        raise TesseraContractError(
            "the pinned Tessera contract publishes no quantiser attestation "
            f"for {activation_contract!r} on {platform!r} (it publishes "
            f"{ {p: {i: sorted(c) for i, c in by_image.items()} for p, by_image in table.items()} or 'nothing at all'}"
            ").\n"
            "PrismaQuant prices this contract's activation residual with its "
            "OWN re-implementation of the rounding rule "
            "(nvfp4_activation_contract.nvfp4_activation_qdq_served), and "
            "principle 14 reads an unattested claim about another runtime as "
            "REFUSED, not as fine. Publish activation_quantizers beside "
            "activation_contract -- generated by running the kernel -- and "
            "this passes or names what disagrees (RobTand/prismaquant#567).")
    if isinstance(row, RowTermAttestation):
        if not executing_image and not (executing_image is None and row.generated.image is None):
            raise TesseraContractError("a row_terms_v1 attestation requires the executing_image")
        if not kernel_build:
            raise TesseraContractError("a row_terms_v1 attestation requires the executing kernel_build")
        if kernel_build == row.kernel_build:
            try:
                verify_row_terms(row.activation_contract, row.vectors)
            except ValueError as exc:
                raise TesseraContractError(str(exc)) from exc
            return {
                "schema": "prismaquant.activation_quantizer_attestation.v1",
                "activation_contract": row.activation_contract,
                "platform": row.platform,
                "op": row.op,
                "kernel_build": kernel_build,
                "backend": row.backend,
                "vectors": len(row.vectors),
                "contract_sha256": sha,
                "generated": row.generated.as_stamp(),
                "oracle": "prismaquant.tessera_activation_attestation",
                "attests": ["row_terms_v1"],
            }
    elif kernel_build is None:
        return _verify_static_activation_quantizer(row, sha)
    raise TesseraContractError(
        f"the quantiser attestation for {activation_contract!r} does not match kernel_build {kernel_build!r}")


def _verify_static_activation_quantizer(row: ActivationQuantizerAttestation, sha: str) -> dict:
    import torch

    from .nvfp4_activation_contract import (
        E2M1_MIDPOINTS,
        FP4_E2M1_MAX,
        FP4_GROUP_SIZE,
        nvfp4_e2m1_code,
        nvfp4_e2m1_normalize,
        nvfp4_group_stored_scale,
    )

    activation_contract, platform = row.activation_contract, row.platform
    for field, value, expected in (
            ("op", row.op, _ATTESTED_OP),
            ("unit", row.unit, _ATTESTED_UNIT),
            ("grid", row.grid, _ATTESTED_GRID),
            ("block_scale", row.block_scale, _ATTESTED_BLOCK_SCALE),
            ("global_scale", row.global_scale, _ATTESTED_GLOBAL_SCALE),
            ("unit_length", row.unit_length, FP4_GROUP_SIZE)):
        if value != expected:
            raise TesseraContractError(
                f"the quantiser attestation for {activation_contract!r} on "
                f"{platform!r} publishes {field}={value!r}; PrismaQuant's "
                f"oracle implements {expected!r}, and a table taken under "
                "another vocabulary attests a different quantiser. "
                "Transcribing a new one is a review, never a thing to admit "
                "blind.")

    scale_lines, code_lines = [], []
    reached, signed, saturating = set(), False, False
    for vector in row.vectors:
        g = _bits_to_f32([vector.global_scale_bits])
        grouped = _bits_to_bf16(vector.input_bits).reshape(1, 1, -1).float()
        stored = nvfp4_group_stored_scale(grouped, g)
        byte = int(stored.view(torch.uint8).reshape(-1)[0])
        if byte != vector.stored_scale_byte:
            scale_lines.append(
                f"  {vector.id} ({vector.boundary}): the runtime stored "
                f"{vector.stored_scale_byte:#04x}, PrismaQuant derives "
                f"{byte:#04x}")
            continue
        used = stored.float() / g
        underflow = used == 0
        normalized = nvfp4_e2m1_normalize(
            grouped, torch.where(underflow, torch.ones_like(used), used))
        ours = nvfp4_e2m1_code(
            torch.where(underflow, torch.zeros_like(normalized), normalized)
        ).reshape(-1).tolist()
        for i, (mine, theirs) in enumerate(zip(ours, vector.codes)):
            if not _e2m1_codes_agree(int(mine), theirs):
                code_lines.append(
                    f"  {vector.id} ({vector.boundary}) element {i}: input "
                    f"{vector.input_bits[i]:#06x} at stored_scale "
                    f"{vector.stored_scale_byte:#04x} -- the runtime emitted "
                    f"code {theirs}, PrismaQuant's oracle emits {int(mine)}")
        if not bool(underflow.reshape(-1)[0]):
            scale = float(used.reshape(-1)[0])
            for value in _bits_to_bf16(vector.input_bits).float().tolist():
                if value < 0.0:
                    signed = True
                magnitude = abs(value) / scale
                if magnitude > FP4_E2M1_MAX:
                    saturating = True
                for midpoint in E2M1_MIDPOINTS:
                    if magnitude == midpoint:
                        reached.add(midpoint)
        elif any(bits >> 15 for bits in vector.input_bits):
            signed = True

    gaps = [f"midpoint t={m} is not reached by any vector"
            for m in E2M1_MIDPOINTS if m not in reached]
    if not signed:
        gaps.append("no vector has a negative input; the sign convention and "
                    "the negative-zero code are unattested")
    if not saturating:
        gaps.append("no vector has an element above the top code; the "
                    "saturation convention is unattested")
    for byte, why in ((0x00, "the block the runtime zeroes"),
                      (0x01, "the smallest nonzero stored scale")):
        if not any(v.stored_scale_byte == byte for v in row.vectors):
            gaps.append(f"no vector carries stored_scale {byte:#04x} ({why}); "
                        "the block-scale underflow boundary is unattested")
    if gaps and not scale_lines:
        raise TesseraContractError(
            f"the quantiser attestation for {activation_contract!r} on "
            f"{platform!r} does not cover the points where the rounding RULE "
            "decides:\n" + "\n".join(f"  {gap}" for gap in gaps) + "\n"
            "A table that omits the ties attests nothing about the "
            "disagreement it is here to settle.")
    if scale_lines or code_lines:
        raise TesseraContractError(
            "PrismaQuant's activation quantiser is not the one the pinned "
            f"Tessera runtime executes for {activation_contract!r} on "
            f"{platform!r} ({row.op}):\n"
            + "\n".join(scale_lines + code_lines) + "\n"
            "The measurement is right and the oracle is wrong (principle 1): "
            "fix nvfp4_group_stored_scale / nvfp4_e2m1_normalize / "
            "nvfp4_e2m1_magnitude_index until every vector agrees. Do NOT "
            "widen a tolerance -- with a bit-identical stored scale the honest "
            "per-element bound is zero, and a code flip is a wrong activation, "
            "not a rounding epsilon.")
    return {
        "schema": "prismaquant.activation_quantizer_attestation.v1",
        "activation_contract": row.activation_contract,
        "platform": row.platform,
        "op": row.op,
        "vectors": len(row.vectors),
        "elements": sum(len(v.codes) for v in row.vectors),
        "boundaries": sorted({v.boundary for v in row.vectors}),
        "contract_sha256": sha,
        # WHICH kernel emitted the vectors this stamp reproduces: read from
        # the contract bytes, never from the driver or the environment.  A
        # consumer compares the executing image against this one and refuses
        # a cell measured on another build of the same operator (#715).
        "generated": row.generated.as_stamp() if row.generated else None,
        "generated_absent_because": None if row.generated else (
            "the pinned contract publishes no activation_quantizers"
            ".platforms[<platform>].generated block, so the table states no "
            "image or build it was taken under; an attestation with no scope "
            "is not verified (RobTand/prismaquant#715)"),
        "oracle": "prismaquant.nvfp4_activation_contract",
        "attests": ["amax_to_ue4m3_stored_scale", "value_to_code_rounding"],
        "does_not_attest": ["non_dyadic_used_scale"],
    }


def _bits_to_f32(bits: "list[int]"):
    """Unsigned binary32 patterns as the floats they are.

    Through ``int32`` because that is what ``view(torch.float32)`` needs, and a
    negative float's pattern has the top bit set, which is out of range as an
    unsigned Python int.  The wrap is exact: it is the same 32 bits either way.
    """
    import torch

    return torch.tensor(
        [b - (1 << 32) if b >= (1 << 31) else b for b in bits],
        dtype=torch.int32).view(torch.float32)


def _bits_to_bf16(bits: "tuple[int, ...]"):
    """Unsigned bfloat16 patterns as the values the kernel was handed."""
    import torch

    return torch.tensor(
        [b - (1 << 16) if b >= (1 << 15) else b for b in bits],
        dtype=torch.int16).view(torch.bfloat16)


def _e2m1_codes_agree(ours: int, theirs: int) -> bool:
    """Code equality, with the one equivalence the grid actually has.

    ``0`` and ``8`` are ``+0`` and ``-0``: they dequantise to the same number,
    so no GEMM and no measurement downstream can tell them apart, and treating
    them as a disagreement would refuse on a difference that cannot exist in
    any observable. Every other pair of codes is a different magnitude.
    """
    return ours == theirs or {ours, theirs} <= {0, 8}


def _parse_fused_module(payload: Mapping[str, Any], path: str
                        ) -> FusedModuleLicence:
    """Read ``fused_module``, or refuse.

    Required, not defaulted.  A contract without this block has published
    nothing about what a fused module's roles may disagree on, and the two
    ways to default it are both assertions: "everything shared" would invent a
    constraint this runtime does not state, and "the rate is free" is the exact
    prose claim reading the block exists to replace.

    Only the values a gate on this side decides on are kept, which is what
    makes :meth:`FusedModuleLicence.answer` the whole block's projection.
    ``container`` is read past deliberately: there is no Tessera export leg to
    write a sidecar with, so nothing here consumes the magic, and parsing it
    would put a field nobody uses into the pin's answer and make a re-review
    out of it.  The day a writer reads it, it joins the dataclass and the
    answer in one commit.
    """
    where = f"{path}.fused_module"
    block = _require(payload, "fused_module", path)
    if not isinstance(block, Mapping):
        raise TesseraContractError(f"{where} must be a JSON object")
    # ``container`` and the ``*_note`` prose are published and not read, so
    # they are not in the understood set: a producer that marks one
    # must-understand is refused rather than skipped.
    _admit(block, where, optional=("schema", "fields", "sidecar_q256",
                                   "mixed_rung_receipt"))
    schema = block.get("schema")
    if schema != FUSED_MODULE_SCHEMA:
        raise TesseraContractError(
            f"{where}.schema must be {FUSED_MODULE_SCHEMA!r}, got {schema!r}. "
            "A block with another id is not a subset of this one, so it is "
            "refused rather than partially read."
        )
    fields = _require(block, "fields", where)
    if not isinstance(fields, Mapping) or not fields:
        raise TesseraContractError(
            f"{where}.fields must be a non-empty object mapping a field name "
            "to its licence"
        )
    parsed: dict[str, str] = {}
    for name, licence in fields.items():
        if licence not in FUSED_MODULE_FIELD_LICENCES:
            raise TesseraContractError(
                f"{where}.fields[{name!r}] is {licence!r}; this reader knows "
                f"only {sorted(FUSED_MODULE_FIELD_LICENCES)} and will not "
                "guess at a third licence's meaning -- a token it mapped onto "
                "'per_member' would widen a group allocator's menu on a word "
                "it did not understand"
            )
        parsed[str(name)] = str(licence)
    if ((payload.get("contract_version", 0) >= 74 or "activation_contract" in parsed)
            and parsed.get("activation_contract") != "shared"):
        raise TesseraContractError(f"{where}.fields.activation_contract must be shared")
    receipt = _require(block, "mixed_rung_receipt", where)
    if not isinstance(receipt, bool):
        raise TesseraContractError(
            f"{where}.mixed_rung_receipt must be a JSON boolean, got "
            f"{receipt!r}. It is the difference between "
            "\"a serve has covered a mixed-rung module\" and \"a decode "
            "identity has\", and a truthy string answers neither question."
        )
    return FusedModuleLicence(
        schema=str(schema),
        fields=parsed,
        sidecar_q256=str(_require(block, "sidecar_q256", where)),
        mixed_rung_receipt=receipt,
    )


#: The shard axes ``tensor_parallel.units[].loader_axes`` may name, in
#: Tessera's own vocabulary (``tessera.serving.sharding.AXES``).  A unit that
#: names another axis, or omits one of these, is refused rather than read with
#: the axes this reader happens to know: the point of publishing a status per
#: axis is that the answer is not derivable from the axis's name.
TP_LOADER_AXES = ("column", "row")

#: What a published axis status may say.  ``sharded`` is "this build's loader
#: accepts a shard on this axis", ``refused`` is "it does not, on every rank".
#: Neither is an attestation: ``max_world_size`` in the same unit row is the
#: attestation, and the two are separate questions (a loader that would cut an
#: axis it has never been measured cutting is still unattested).
TP_LOADER_AXIS_SHARDED = "sharded"
TP_LOADER_AXIS_REFUSED = "refused"
TP_LOADER_AXIS_STATUSES = (TP_LOADER_AXIS_SHARDED, TP_LOADER_AXIS_REFUSED)


def _parse_loader_axes(block: Any, where: str) -> dict[str, str]:
    """Read one unit's per-axis loader statuses, or refuse the table.

    There is no default here on purpose.  A missing block, an axis this
    reader does not share, a status it does not know, and a ``status`` read
    off the prose beside it are all the same failure: a claim about what
    another runtime's loader does, read as something other than what was
    published (principle 14).  Reading absence as ``sharded`` would price a
    cut the loader refuses on every rank.
    """
    if not isinstance(block, Mapping):
        raise TesseraContractError(
            f"{where} publishes no usable 'loader_axes' mapping (got "
            f"{type(block).__name__}). This reader will not assume an axis "
            "shards because the table did not say it does not."
        )
    if set(block) != set(TP_LOADER_AXES):
        raise TesseraContractError(
            f"{where}.loader_axes names axes {sorted(block)}; this reader "
            f"implements exactly {sorted(TP_LOADER_AXES)} and refuses a "
            "vocabulary it does not share rather than reading the axes it "
            "recognises and dropping the rest"
        )
    axes: dict[str, str] = {}
    for axis in sorted(TP_LOADER_AXES):
        entry = block[axis]
        if not isinstance(entry, Mapping):
            raise TesseraContractError(
                f"{where}.loader_axes.{axis} must be an object carrying a "
                f"'status', got {entry!r}"
            )
        _admit(entry, f"{where}.loader_axes.{axis}", required=("status",))
        status = str(_require(entry, "status", f"{where}.loader_axes.{axis}"))
        if status not in TP_LOADER_AXIS_STATUSES:
            raise TesseraContractError(
                f"{where}.loader_axes.{axis}.status is {status!r}; this "
                f"reader knows {sorted(TP_LOADER_AXIS_STATUSES)}. The "
                "``reason`` beside it is prose and is never the value a gate "
                "reads."
            )
        axes[axis] = status
    return axes


def _parse_tensor_parallel(
    payload: Mapping[str, Any], path: str,
) -> tuple[dict[str, int], dict[str, dict[str, str]]]:
    """Read both facts the ``tensor_parallel`` unit rows publish.

    ``max_world_size`` is the ATTESTATION bound -- the largest world size a
    served receipt covers -- and ``loader_axes`` is what this build's loader
    does with each shard axis.  They answer different questions and they are
    read together here so a unit row cannot be half-read: a family with a
    ceiling and no axis claim is a table this reader refuses.
    """
    tp = _admit(_require(payload, "tensor_parallel", path),
                f"{path}.tensor_parallel",
                optional=("semantics", "units", "world_size_receipts"))
    if str(tp.get("semantics")) != "closed_world":
        raise TesseraContractError(
            f"{path}.tensor_parallel.semantics is "
            f"{tp.get('semantics')!r}; this reader treats the block as a closed "
            "world (a family absent from it is not attested at any degree) and "
            "will not read an open-world table under that assumption"
        )
    receipts = _parse_world_size_receipts(tp, path)
    world: dict[str, int] = {}
    axes: dict[str, dict[str, str]] = {}
    for i, unit in enumerate(tp.get("units", ())):
        where = f"{path}.tensor_parallel.units[{i}]"
        _admit(unit, where, required=("unit", "max_world_size"),
               optional=("world_size_receipt", "loader_axes"))
        name = str(_require(unit, "unit", where))
        declared = int(_require(unit, "max_world_size", where))
        if declared > 1:
            _require_world_size_receipt(unit, name, declared, receipts, where)
        world[name] = declared
        axes[name] = _parse_loader_axes(unit.get("loader_axes"), where)

    return world, axes


def _parse_world_size_receipts(
    tp: Mapping[str, Any], path: str,
) -> dict[str, tuple[int, frozenset[str]]]:
    """``receipt id -> (world_size, executed_units)``, the two members a gate needs.

    Contract v29 (Tessera #517) raised ``max_world_size`` above 1 and, in the
    same bump, published the served run that covers it.  This reads only the
    family ceiling and the units executed. The lane reader also checks the
    receipt scope when it derives the ceiling for each cell.
    """
    rows = tp.get("world_size_receipts", ())
    where_block = f"{path}.tensor_parallel.world_size_receipts"
    if not isinstance(rows, (list, tuple)):
        raise TesseraContractError(f"{where_block} must be a list")
    receipts: dict[str, tuple[int, frozenset[str]]] = {}
    for i, row in enumerate(rows):
        where = f"{where_block}[{i}]"
        _admit(row, where, required=("id", "world_size", "executed_units"), optional=("platform", "serves"))
        receipt_id = str(_require(row, "id", where))
        if receipt_id in receipts:
            raise TesseraContractError(
                f"{where}: receipt id {receipt_id!r} is published twice")
        world_size = _require(row, "world_size", where)
        if (isinstance(world_size, bool) or not isinstance(world_size, int)
                or world_size < 1):
            raise TesseraContractError(
                f"{where}.world_size must be a positive integer, got "
                f"{world_size!r}")
        executed = _require(row, "executed_units", where)
        if (not isinstance(executed, (list, tuple))
                or not all(isinstance(u, str) for u in executed)):
            raise TesseraContractError(
                f"{where}.executed_units must be a list of unit names")
        receipts[receipt_id] = (world_size, frozenset(executed))
    return receipts


def _require_world_size_receipt(
    unit: Mapping[str, Any],
    name: str,
    declared: int,
    receipts: Mapping[str, tuple[int, frozenset[str]]],
    where: str,
) -> None:
    """Refuse a ceiling above 1 that no published served run covers.

    A world size of 1 is what a unit serves with no collective, and every
    contract before v29 published it with no receipt, so it needs none here.
    Above 1 the ceiling is a claim about a run: the unit must name a receipt,
    the receipt must be published, it must have EXECUTED this unit, and it
    must have served at least the declared world.  A receipt at a smaller
    world than the ceiling claims would let ``tessera_tp_world_attested``
    admit a degree nobody served.
    """
    receipt_id = unit.get("world_size_receipt")
    if receipt_id is None:
        raise TesseraContractError(
            f"{where}: {name} declares max_world_size {declared} but names no "
            "world_size_receipt; a ceiling above 1 is admitted only on a "
            "published served run, never on the table's word")
    if str(receipt_id) not in receipts:
        raise TesseraContractError(
            f"{where}: {name} cites world_size_receipt {receipt_id!r}, which "
            "tensor_parallel.world_size_receipts does not publish")
    world_size, executed = receipts[str(receipt_id)]
    if name not in executed:
        raise TesseraContractError(
            f"{where}: world_size_receipt {receipt_id!r} did not execute "
            f"{name} (executed_units {sorted(executed)}), so it attests no "
            "world size for it")
    if world_size < declared:
        raise TesseraContractError(
            f"{where}: {name} declares max_world_size {declared} but "
            f"world_size_receipt {receipt_id!r} served world size "
            f"{world_size}; the ceiling may not exceed the run that covers it")


def _parse_tensor_parallel_limits(payload: Mapping[str, Any], path: str) -> dict[str, int]:
    """Read the closed-world TP ceiling for both pin paths."""
    return _parse_tensor_parallel(payload, path)[0]


def published_tensor_parallel_limits(path: str, sha: str) -> Mapping[str, int]:
    """Read packaged TP metadata, keyed by the attesting table identity.

    This accessor reports ceilings only; it does not grant TP admission.
    """
    return _published_tensor_parallel(path, sha)[0]


def pinned_tensor_parallel_limits(*, table_sha256: str | None = None) -> Mapping[str, int]:
    """The closed-world TP limits of the exact installed serving pin."""
    from importlib.resources import as_file
    from .tessera_serving_runtime_pin import (
        TesseraServingRuntimePinError, load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin,
    )

    pin = load_tessera_serving_runtime_pin()
    with as_file(contract_path()) as path:
        raw = path.read_bytes()
        sha = bytes_sha256hex(raw)
        if table_sha256 is not None and sha != table_sha256:
            raise TesseraServingRuntimePinError("matched cells differ from the installed tensor-parallel contract")
        require_exact_tessera_runtime_pin(
            pin, installed_contract_sha256=sha)
        return _parse_contract_bytes(raw, str(path), pin.producer_commit).max_world_size


def tp_world_admission(family: str, degree: int, limits: Mapping[str, int] | None,
                       *, refusal: str = "", regimes=None) -> tuple[bool, str]:
    if degree <= 1:
        return True, ""
    if limits is None:
        return False, f"tp_unattested: {refusal}"
    ceiling = limits.get(family)
    if ceiling is None:
        return False, f"tp_unattested: the pinned contract's closed-world tensor_parallel block does not list {family}"
    if regimes is not None:
        ceiling = min(ceiling, min((r.max_world_size for r in regimes), default=1))
    if degree > ceiling:
        return False, (f"tp{degree}_unattested: the pinned contract attests {family} up to world size {ceiling}; "
                       f"no world_size_receipt covers {family} at world size {degree}")
    return True, ""


def published_tensor_parallel_axes(
    path: str, sha: str,
) -> Mapping[str, Mapping[str, str]]:
    """``family -> axis -> status``, read from a contract file on disk.

    The packaged-table route admission uses this reader when it holds a
    contract path rather than a loaded contract.
    """
    return _published_tensor_parallel(path, sha)[1]


def _published_tensor_parallel(
    path: str, sha: str,
) -> tuple[Mapping[str, int], Mapping[str, Mapping[str, str]]]:
    snapshot = read_runtime_snapshot(path)
    if snapshot.sha256 != sha:
        raise TesseraContractError(
            f"{path}: tensor-parallel metadata digest differs from attesting table")
    return snapshot.tensor_parallel


def _parse_activation_metadata(payload: Mapping[str, Any], path: str, version: int) -> dict:
    fields = ("activation_operators", "supported_quant_methods", "stock_activation_overrides")
    if version >= 72:
        for name in fields:
            _require(payload, name, path)
    if "activation_operators" in payload:
        operators = payload["activation_operators"]
        # Equality alone treats booleans and integral floats as integers.
        if operators != ACTIVATION_OPERATORS or any(
                type(operators[name][key]) is not type(value)
                for name, fields in ACTIVATION_OPERATORS.items() for key, value in fields.items()):
            raise TesseraContractError(f"{path}.activation_operators disagrees with the frozen operator registry")
    methods = payload.get("supported_quant_methods", [])
    if "supported_quant_methods" in payload and methods != list(TESSERA_QUANT_METHODS):
        raise TesseraContractError(f"{path}.supported_quant_methods disagrees with the frozen operator registry")
    if version >= 74:
        where = f"{path}.quant_method"
        method = _require(payload, "quant_method", path)
        if not isinstance(method, Mapping):
            raise TesseraContractError(f"{where} must be an object")
        _admit(method, where, required=("canonical", "accepted"), optional=("legacy",))
        if method["canonical"] != TESSERA_QUANT_METHODS[0] or method["accepted"] != methods:
            raise TesseraContractError(f"{where} disagrees with supported_quant_methods")
    overrides = payload.get("stock_activation_overrides", [])
    _validate_stock_activation_overrides(overrides, payload, path)
    return {
        "activation_operators": deepcopy(payload.get("activation_operators", {})),
        "supported_quant_methods": tuple(methods),
        "stock_activation_overrides": tuple(deepcopy(overrides)),
    }


def _validate_stock_activation_overrides(overrides: Any, payload: Mapping[str, Any], path: str) -> None:
    where = f"{path}.stock_activation_overrides"
    if not isinstance(overrides, list):
        raise TesseraContractError(f"{where} must be an array")
    if not overrides:
        return
    selectors = set()
    libraries = [entry for key in ("native_extensions", "stock_kernel_overrides")
                 for entry in payload.get(key, ())]
    libraries = [entry.get("library", entry) for entry in libraries
                 if isinstance(entry, Mapping)]
    activation_libraries = []
    for i, override in enumerate(overrides):
        at = f"{where}[{i}]"
        required = {"activation_operator", "stock_quant_method", "overrides", "loaded_by",
                    "evidence", "qualified_runtime"}
        _admit(override, at, required=required, optional=("library",))
        unknown = override.keys() - required - {"library"}
        if unknown:
            raise TesseraContractError(f"{at} has unknown fields {sorted(unknown)}")
        operator = override["activation_operator"]
        if not isinstance(operator, str) or operator not in payload.get("activation_operators", {}):
            raise TesseraContractError(f"{at}.activation_operator must name a published operator")
        method = override["stock_quant_method"]
        if not isinstance(method, str) or not method.strip():
            raise TesseraContractError(f"{at}.stock_quant_method must name a stock quant method")
        scope = override["qualified_runtime"]
        if not isinstance(scope, dict) or not scope:
            raise TesseraContractError(f"{at}.qualified_runtime must be a non-empty object")
        try:
            runtime_key = canonical_json_bytes(scope, where=f"{at}.qualified_runtime")
        except ValueError as exc:
            raise TesseraContractError(str(exc)) from exc
        target = override["overrides"]
        if (not isinstance(target, Mapping) or not target
                or any(not isinstance(key, str) or not isinstance(value, str) or not value
                       for key, value in target.items())):
            raise TesseraContractError(f"{at}.overrides must name the stock target")
        loader = override["loaded_by"]
        if not isinstance(loader, str) or not re.fullmatch(r"tessera\.serving(?:\.[a-zA-Z_]\w*)+", loader):
            raise TesseraContractError(f"{at}.loaded_by must name a Tessera serving module")
        evidence = override["evidence"]
        if not isinstance(evidence, list):
            raise TesseraContractError(f"{at}.evidence must be an array")
        for j, receipt in enumerate(evidence):
            spot = f"{at}.evidence[{j}]"
            _admit(receipt, spot, required=("gate", "receipt"))
            if any(not isinstance(receipt[key], str) or not receipt[key] for key in ("gate", "receipt")):
                raise TesseraContractError(f"{spot} must name the gate and receipt")
        library = override.get("library")
        prefix = None
        if library is not None:
            spot = f"{at}.library"
            validated_lib = _validate_override_library_object(
                library, spot, allow_source_sha256=True,
            )
            prefix, pattern = validated_lib["module_name_prefix"], validated_lib["filename_glob"]
        selector = (method, operator, runtime_key, prefix)
        if selector in selectors:
            raise TesseraContractError(f"{at} repeats a stock activation override")
        selectors.add(selector)
        if library is not None and library not in activation_libraries:
            from .tessera_serving_runtime_pin import library_matchers_overlap
            for other in libraries:
                if (isinstance(other, Mapping)
                        and isinstance(other.get("module_name_prefix"), str)
                        and isinstance(other.get("filename_glob"), str)
                        and library_matchers_overlap(
                            other["module_name_prefix"], other["filename_glob"],
                            prefix, pattern)):
                    raise TesseraContractError(f"{at}.library.filename_glob overlaps another registered library")
            libraries.append(library)
            activation_libraries.append(library)


def _validate_override_library_object(
    library: Any, spot: str, *, allow_source_sha256: bool = False,
) -> dict[str, str]:
    """Validate an override ``library`` object (source, registry-gated source_sha256, and matcher)."""
    from .tessera_serving_runtime_pin import _EXTENSION_PREFIX_RE, _SHA256_RE

    if not isinstance(library, Mapping):
        raise TesseraContractError(f"{spot} must be an object or null")
    required = {"module_name_prefix", "filename_glob", "match", "source"}
    allowed = required | ({"source_sha256"} if allow_source_sha256 else set())
    missing = sorted(required - set(library))
    unknown = sorted(set(library) - allowed)
    if missing or unknown:
        raise TesseraContractError(
            f"{spot}: invalid library fields (missing={missing}, unknown={unknown})"
        )
    prefix = library["module_name_prefix"]
    pattern = library["filename_glob"]
    match = library["match"]
    source = library["source"]
    if (not isinstance(prefix, str) or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None
            or not isinstance(pattern, str) or not pattern
            or match != MATCH_BASENAME_FNMATCH
            or not fnmatch.fnmatch(f"{prefix}.so", pattern)
            or not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", pattern)):
        raise TesseraContractError(
            f"{spot}: invalid library matcher (prefix={prefix!r}, glob={pattern!r}, match={match!r})"
        )
    parts = source.split("/") if isinstance(source, str) else []
    if (not isinstance(source, str) or not source.startswith("csrc/")
            or "\\" in source or "\x00" in source or len(parts) < 2
            or any(part in ("", ".", "..") for part in parts)):
        raise TesseraContractError(f"{spot}.source must name a packaged csrc/ file, got {source!r}")
    if "source_sha256" in library:
        digest = library["source_sha256"]
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
            raise TesseraContractError(
                f"{spot}.source_sha256 must be a 64-hex lowercase SHA-256 digest, got {digest!r}"
            )
    return {
        "module_name_prefix": prefix,
        "filename_glob": pattern,
        "match": match,
    }


def _validate_stock_kernel_overrides(overrides: Any, payload: Mapping[str, Any], path: str) -> None:
    where = f"{path}.stock_kernel_overrides"
    if not isinstance(overrides, list):
        raise TesseraContractError(f"{where} must be an array")
    if not overrides:
        return
    from .tessera_serving_runtime_pin import library_matchers_overlap
    registered: list[Mapping[str, Any]] = [
        entry for entry in payload.get("native_extensions", ())
        if isinstance(entry, Mapping) and isinstance(entry.get("module_name_prefix"), str)
        and isinstance(entry.get("filename_glob"), str)
    ]
    for i, override in enumerate(overrides):
        at = f"{where}[{i}]"
        if not isinstance(override, Mapping):
            raise TesseraContractError(f"{at} must be an object")
        if "library" not in override or override["library"] is None:
            continue
        library = override["library"]
        spot = f"{at}.library"
        validated = _validate_override_library_object(
            library, spot, allow_source_sha256=False,
        )
        prefix, pattern = validated["module_name_prefix"], validated["filename_glob"]
        for other in registered:
            if library_matchers_overlap(
                other["module_name_prefix"], other["filename_glob"],
                prefix, pattern,
            ):
                raise TesseraContractError(f"{spot}.filename_glob overlaps another registered library")
        registered.append(library)


def _parse(payload: Mapping[str, Any], *, commit: str, sha: str, path: str,
           snapshot: RuntimeContractSnapshot | None = None,
           ) -> TesseraContract:
    schema = payload.get("schema")
    if schema != TESSERA_CONTRACT_SCHEMA:
        raise TesseraContractError(
            f"{path}: schema must be {TESSERA_CONTRACT_SCHEMA!r}, got "
            f"{schema!r}. An older contract is not a subset of this one, so it "
            "is refused rather than partially read."
        )
    # Top-level blocks this reader does not know are accepted and never
    # read (#1548); presence of each block it needs is checked where it is
    # read, by name.
    _admit(payload, path, optional=_CONTRACT_MEMBERS_READ)
    contract_version = payload.get("contract_version", 0)
    if type(contract_version) is not int:
        raise TesseraContractError(f"{path}.contract_version must be an integer")
    reader_range: dict[str, tuple[int, int]] = {}
    attested: dict[str, frozenset[int]] = {}
    formats = _require(payload, "formats", path)
    if not isinstance(formats, Sequence) or isinstance(formats, (str, bytes)):
        raise TesseraContractError(f"{path}.formats must be a JSON array")
    for i, entry in enumerate(formats):
        if not isinstance(entry, Mapping):
            raise TesseraContractError(f"{path}.formats[{i}] must be an object")
        where = f"{path}.formats[{i}]"
        _admit(entry, where, optional=_FORMAT_ROW_MEMBERS_READ)
        kind = str(_require(entry, "kind", where))
        if kind != "tessera_wire":
            raise TesseraContractError(
                f"{where}.kind is {kind!r}; this reader knows only "
                "'tessera_wire' and will not guess at another kind's rung "
                "vocabulary"
            )
        family = str(_require(entry, "family", where))
        lo, hi = (int(v) for v in _require(entry, "reader_rate_range_q256", where))
        reader_range[family] = (lo, hi)
        # ``attested_rungs_q256`` is the field's name since Tessera contract
        # v2; ``candidate_rungs_q256`` is the deprecated alias it kept so the
        # rename stayed additive, and Tessera's own reader refuses the two if
        # they disagree.  Read the current name first so this reader survives
        # the alias being dropped, and accept the alias alone so it can still
        # read a v1 table.  Reading the alias *preferentially* is how the gap
        # the rename closed would reopen: the alias never was the decodable
        # set.
        rungs = entry.get("attested_rungs_q256", entry.get("candidate_rungs_q256"))
        if rungs is None:
            raise TesseraContractError(
                f"{where} publishes no 'attested_rungs_q256' (nor its "
                "deprecated alias 'candidate_rungs_q256')"
            )
        attested[family] = frozenset(int(r) for r in rungs)

    # The extension table is read BEFORE the lane table because the lane
    # table's cells launch through it: its own refusals (no table, an empty
    # one, a match rule this reader cannot apply, a lane block it cannot
    # decide) come first and by their own names.
    extensions = _parse_native_extensions(
        _require(payload, "native_extensions", path),
        where=f"{path}.native_extensions",
    )
    kernel_overrides = payload.get("stock_kernel_overrides", [])
    _validate_stock_kernel_overrides(kernel_overrides, payload, path)
    raw_native_libs = payload.get("native_libraries", [])
    if not isinstance(raw_native_libs, Sequence) or isinstance(raw_native_libs, (str, bytes)):
        raise TesseraContractError(f"{path}.native_libraries must be a list")
    for idx, entry in enumerate(raw_native_libs):
        at = f"{path}.native_libraries[{idx}]"
        if not isinstance(entry, Mapping):
            raise TesseraContractError(f"{at} must be an object")
        _admit(entry, at, required=("name", "filename_glob", "match", "when_unavailable"),
               optional=("source", "loaded_by", "abi_version", "sha256"))
        if entry["match"] != MATCH_BASENAME_FNMATCH:
            raise TesseraContractError(f"{at}.match is {entry['match']!r}; expected {MATCH_BASENAME_FNMATCH!r}")
        when = entry["when_unavailable"]
        if not isinstance(when, Mapping):
            raise TesseraContractError(f"{at}.when_unavailable must be an object")
        _admit(when, f"{at}.when_unavailable", required=("status", "decoder"))
        # Published together or not at all (older contracts): the pin transcribes both (#6050).
        if entry.keys() & {"abi_version", "sha256"}:
            problem = native_library_identity_problem(entry.get("abi_version"), entry.get("sha256"))
            if problem:
                raise TesseraContractError(f"{at}.{problem}")
    activation_metadata = _parse_activation_metadata(payload, path, contract_version)

    world, loader_axes = _parse_tensor_parallel(payload, path)
    lane = _require(payload, "lane_eligibility", path)
    if not isinstance(lane, Mapping):
        raise TesseraContractError(f"{path}.lane_eligibility must be an object")
    lane_schema = lane.get("schema")
    if lane_schema not in TESSERA_LANE_SCHEMAS:
        raise TesseraContractError(
            f"{path}.lane_eligibility.schema must be one of {sorted(TESSERA_LANE_SCHEMAS)!r}, "
            f"got {lane_schema!r}"
        )
    try:
        # The lane table is read beside the extension table it launches
        # through (contract v20): the reader binds every extension launch a
        # cell names to that extension's lane. The predicate itself is NOT
        # decided here -- loading a contract imports no encoder and no
        # serving code; admission (``native_cells``) does.
        if snapshot is None:
            table = eligibility_table_from_contract(payload, version="", commit=commit,
                                                    sha256=sha, path=path)
        else:
            table = snapshot.eligibility
    except LaneEligibilityError as exc:
        raise TesseraContractError(f"{path}: {exc}") from exc
    for cell in table.cells:
        if cell.predicates:
            raise TesseraContractError(
                f"{path}.lane_eligibility.cells[{cell.id!r}].predicates "
                "cannot be evaluated by shape-free development admission; "
                "a constrained route must not enter an unconditional menu. "
                "Pass structural facts through admission before accepting "
                "predicated cells."
            )

    fused = _parse_fused_module(payload, path)

    versions = payload.get("versions", {})
    method = payload.get("quant_method", {})
    return TesseraContract(
        reader_rate_range=reader_range,
        attested_rungs=attested,
        cells=table.cells,
        native_extensions=extensions,
        max_world_size=world,
        loader_axes=loader_axes,
        fused_module=fused,
        quant_method=str(method.get("canonical", "")),
        contract_version=contract_version,
        plugin_version=str(versions.get("tessera", "")),
        default_serve_image=str(versions.get("default_serve_image", "")),
        commit=commit,
        sha256=sha,
        path=path,
        lane_schema=table.schema,
        regimes=table.regimes,
        activation_quantizers=_parse_activation_quantizers(payload, path),
        allowable_rungs={str(e["family"]): dict(e["allowable_rungs"])
                         for e in formats if "allowable_rungs" in e}
        if table.schema in ("tessera.lane-eligibility.v11",
                            "tessera.lane-eligibility.v12") else {},
        stock_kernel_overrides=tuple(deepcopy(kernel_overrides)),
        native_libraries=tuple(deepcopy(raw_native_libs)),
        **activation_metadata,
    )


@dataclass(frozen=True)
class RuntimeContractSnapshot(LaneContractSnapshot):
    """Captured metadata bytes and the facts derived from those same bytes.

    Parsing does not grant admission. Serving verifies this snapshot's exact
    digest; development separately compares its admission answer. Lane facts
    retain structural predicates that shape-free development admission refuses.
    """

    @cached_property
    def _tensor_parallel(self) -> tuple[Mapping[str, int], Mapping[str, Mapping[str, str]]]:
        return _parse_tensor_parallel(self._payload, self.path)

    @property
    def tensor_parallel(self) -> tuple[Mapping[str, int], Mapping[str, Mapping[str, str]]]:
        """A query's own validated world-size and loader-axis maps."""
        return deepcopy(self._tensor_parallel)

    def native_rung_verdict(
        self, name: str, *, serving_context=None,
        _serving_source_cache: list[str | None] | None = None,
    ):
        """Query the captured facts without exposing cached mutable collections."""
        from .lane_eligibility import native_rung_verdict

        verdict = native_rung_verdict(
            name, self._eligibility, self._format_rows,
            serving_context=serving_context,
            _serving_source_cache=_serving_source_cache)
        return _copy_lane_view(verdict, verdict.cells)

    @property
    def runtime_version(self) -> str:
        return self._eligibility.runtime_version

    @property
    def requires_serving_context(self) -> bool:
        return self._eligibility.requires_serving_context

    def reader_rate_range(self, family: str) -> tuple[int, int] | None:
        """The published reader range, independent of cell and pin admission."""
        row = self._format_rows.get(str(family))
        if not isinstance(row, Mapping):
            return None
        try:
            lo, hi = (int(value) for value in row["reader_rate_range_q256"])
        except (KeyError, TypeError, ValueError):
            return None
        return lo, hi

    def require_exact_pin(self):
        """Require the tracked serving identity for THESE captured bytes."""
        from .tessera_serving_runtime_pin import (
            load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin,
        )

        pin = load_tessera_serving_runtime_pin()
        require_exact_tessera_runtime_pin(
            pin, installed_contract_sha256=self.sha256)
        return pin


def read_runtime_snapshot(path: str | Path) -> RuntimeContractSnapshot:
    """Capture a metadata document once; parsed facts cache by its bytes."""
    return RuntimeContractSnapshot.from_bytes(Path(path).read_bytes(), str(path))


def installed_runtime_snapshot() -> RuntimeContractSnapshot:
    """Capture the installed package resource without importing serving code."""
    from importlib.resources import as_file

    with as_file(contract_path()) as path:
        return read_runtime_snapshot(path)


def evidence_admitted_cells(contract, *, table=None):
    if table is None:
        table = RuntimeContractSnapshot.from_bytes(DIRECT_ASCII_STRICT.encoded(dict(contract)),
                                                   "Tessera runtime contract")._eligibility
    admitted = {cell.id for cell in table.cells if cell.qualification == QUALIFICATION_DEVICE_QUALIFIED
                and cell.requires_plugin == "tessera" and cell_evidence_admits(cell)[0]}
    return [cell for cell in contract.get("lane_eligibility", {}).get("cells", []) if cell["id"] in admitted]


def qualified_image(plan, image, *, contract=None, pinned=None):
    """Bind an unambiguous model architecture to qualified cells on the requested image.

    ``pinned`` is the serving image of the campaign plan. A different ``image`` must be that runtime with other
    Tessera code: the cells of the two images have one platform, vLLM, torch and kernel build, which is the vLLM and the
    kernel build of the construction census, and the cells of ``image`` name their code (#6184).
    """
    architectures = plan.get("architectures")
    if not (isinstance(architectures, list) and architectures
            and all(isinstance(name, str) and name.strip() for name in architectures)):
        raise ValueError("campaign plan requires a non-empty architectures list")
    if contract is None:
        contract = installed_runtime_snapshot()
    table = None
    if isinstance(contract, RuntimeContractSnapshot):
        contract.require_exact_pin()
        table = contract._eligibility
        contract = json.loads(contract.raw)

    censuses = contract.get("construction", {}).get("architectures", ())
    entries = [next((row for row in censuses if row["architecture"] == arch), None) for arch in architectures]
    mismatch = "serving image differs from the construction census"
    if not entries or not all(entries):
        raise ValueError(mismatch)
    census, *aliases = entries
    if not all(entry == census | {"architecture": entry["architecture"]} for entry in aliases):
        raise ValueError(mismatch)
    admitted = evidence_admitted_cells(contract, table=table)
    cells = [cell for cell in admitted if cell["runtime"]["image"] == image]
    if not cells:
        raise ValueError("serving image has no qualified Tessera cell")
    source = census["runtime"]
    if pinned not in (None, image):
        bases = [{(cell.get("platform"), *(cell["runtime"].get(key) for key in ("vllm", "torch", "kernel_build")))
                  for cell in admitted if cell["runtime"]["image"] == name} for name in (pinned, image)]
        _, vllm, _, build = base = bases[0].pop() if len(bases[0]) == 1 and bases[0] == bases[1] else (None,) * 4
        if not (all(isinstance(value, str) and value.strip() for value in base)
                and (source.get("vllm"), source.get("kernel_build", build)) == (vllm, build)
                and all(cell["runtime"].get(key) for cell in cells for key in ("tessera_commit", "serving_source_sha256"))):
            raise ValueError("serving image differs from the campaign plan")
    image_id = source.get("image_id")
    if source["image"] == image or (image_id and image.endswith("@" + image_id)):
        return cells
    vllm, build = source.get("vllm"), source.get("kernel_build")
    matching = [cell for cell in admitted if vllm and cell["runtime"].get("vllm") == vllm
                and (build is None or cell["runtime"].get("kernel_build") == build)]
    declared = cells[0]["runtime"].get("kernel_build")
    if not (len(matching) == len(cells) and all(c["runtime"]["image"] == image for c in matching)
            and isinstance(declared, str) and declared.strip()
            and all(c["runtime"].get("kernel_build") == declared for c in matching)):
        raise ValueError(mismatch)
    return cells


@lru_cache(maxsize=8)
def _cached_contract_bytes(raw: bytes, path: str, commit: str) -> TesseraContract:
    snapshot = RuntimeContractSnapshot.from_bytes(raw, path)
    return _parse(snapshot._payload, commit=commit, sha=snapshot.sha256,
                  path=path, snapshot=snapshot)


def _parse_contract_bytes(raw: bytes, path: str, commit: str) -> TesseraContract:
    contract = _cached_contract_bytes(raw, path, commit)
    return _copy_lane_view(contract, contract.cells)


def read_tessera_contract(path: str, expected_sha256: str, commit: str) -> TesseraContract:
    """Read a declared contract and refuse bytes outside its declared identity."""
    raw = Path(path).read_bytes()
    if bytes_sha256hex(raw) != expected_sha256:
        raise TesseraContractError(
            f"{path}: contract bytes differ from the declared digest {expected_sha256}")
    return _parse_contract_bytes(raw, path, commit)


def load_tessera_contract() -> "TesseraContract | None":
    """The packaged Tessera contract under the dev pin, or ``None``.

    ``None`` means this development pin is not requested. Serving and export
    have separate exact pin checks. Every other failure --
    a contract whose *answer* is not the reviewed one, a missing or malformed
    file -- raises.  A mismatch never degrades to "unattested"; that would turn
    a stale pin into a silently empty menu.
    """
    requested = dev_pin_requested()
    if not requested:
        return None
    from importlib.resources import as_file

    with as_file(contract_path()) as path:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise TesseraContractError(
                f"cannot read the packaged Tessera contract at {path}: {exc}"
            ) from exc
        sha = bytes_sha256hex(raw)
        contract = _parse_contract_bytes(raw, str(path), TESSERA_DEV_PIN_COMMIT)
        drift = _answer_drift(TESSERA_DEV_PIN_ANSWER, contract_answer(contract))
        if drift:
            raise TesseraContractError(
                "Tessera moved and its answer moved with it -- re-review the pin.\n"
                f"The pin in {__name__} was reviewed against Tessera "
                f"{TESSERA_DEV_PIN_COMMIT} (contract sha256 "
                f"{TESSERA_DEV_PIN_CONTRACT_SHA256}); {path} hashes to {sha} and "
                "publishes a different answer:\n" + "\n".join(drift) + "\n"
                "This is not a corruption warning. Read what moved, decide whether "
                "PrismaQuant should admit it, and update TESSERA_DEV_PIN_ANSWER in "
                "tessera_runtime/reviewed_answer.json together with the commit and "
                "sha in the same commit -- that diff is the "
                "review."
            )
        # The middle link of the §7.4 chain, checked wherever both objects are in
        # hand.  It is deliberately AFTER the answer check: a moved answer is the
        # more informative refusal, and the pin cannot be judged against a
        # contract this producer has not accepted.
        require_pin_native_extensions_match_contract(contract)
        return contract
