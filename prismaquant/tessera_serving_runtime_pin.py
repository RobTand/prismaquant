"""Strict, torch-free reader for PrismaQuant's Tessera serving-runtime pin.

Tessera serves ITSELF.  Since 2026-09-02 the Tessera repository ships its own
vLLM plugin -- package ``tessera.serving``, entry point
``tessera = "tessera.serving:register"`` under
``[project.entry-points."vllm.general_plugins"]``, registering
``quant_method = "tessera"`` -- so the runtime that reads Tessera bytes is
Tessera's, not Gridbook's.  Gridbook's Tessera lane is withdrawn; its contract
v14, which carried the two Tessera rows, was never released, so nothing that
shipped is broken by the move.  This module is the producer side of the new
boundary and it is deliberately the same shape as
``gridbook_serving_runtime_pin.py``: PrismaQuant never vendors or imports the
serving runtime's *serving* half, and compatibility crosses the repository
boundary through exactly two objects -- this immutable pin, and the contract
the runtime packages (``tessera/serving/runtime_contract.json``, read through
``importlib.resources``).

**THE PIN IS AN EXACT COMMIT PLUS THE CONTRACT'S DIGEST -- NOT A TAG.**
Until 2026-09-04 this pin required a Tessera RELEASE, and admission was
fail-closed because no tag existed.  Rob's instruction retired that:
*"can we just pin prismaquant to latest version of tessera? then we won't have
to keep cutting releases."*  "Latest" is read here as **an exact commit plus
the packaged contract's raw SHA-256**, never as a floating ref.  A floating
ref (``main``, "an installed source tree", "whatever imports") is precisely
the failure principle 14 exists to prevent, and this module's own history
names it: admission would flip to True the moment somebody put the Tessera
source tree on ``PYTHONPATH``.

Immutability now comes from those two values rather than from a tag, and the
DIGEST is the enforced half.  PrismaQuant cannot verify a sibling checkout's
git history from inside its own process -- a commit string is a claim about
another repository -- but it CAN hash the contract bytes it is about to read,
which is the only thing about the runtime a gate here actually consumes.  So:

* :data:`TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256` is checked against
  the installed ``tessera/serving/runtime_contract.json``, byte for byte, and
  a mismatch REFUSES.  A stray Tessera checkout on ``PYTHONPATH`` whose
  contract is not the pinned one is refused exactly as a PENDING pin was.
* :data:`TESSERA_SERVING_RUNTIME_PINNED_COMMIT` is recorded identity: it says
  which reviewed Tessera commit those bytes came from, so a shipcard and a
  human can find the tree, and so ``git`` can settle any question the digest
  raises.  The two are bound at review time by one command
  (``git -C <tessera> show HEAD:src/tessera/serving/runtime_contract.json |
  sha256sum``), which is what the pin's provenance records.

**``version_is_release`` is ADVISORY.**  It is still required, still parsed,
still recorded, and it still cannot be ``true`` over a PENDING commit -- so it
keeps saying something true for an actual release.  What it no longer does is
GATE: requiring it would re-impose the tag Rob just removed, and the
immutability it was standing in for is now carried directly by the digest.

**Moving the pin is ONE reviewed change, not three.**  Following the Gridbook
discipline (a pin whose schema, version, commit and digest cannot move by
halves), moving it means editing, in a single commit: the JSON pin's
``commit``/``version``/``contract_sha256``, AND the module constants
:data:`TESSERA_SERVING_RUNTIME_PINNED_VERSION` /
:data:`TESSERA_SERVING_RUNTIME_PINNED_COMMIT` /
:data:`TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256` below.  The reader
requires the pin to equal the constants, so a JSON edit alone cannot admit
anything and a constant edit alone cannot either.

**THE EXTENSION TABLE IS TRANSCRIBED, AND REFUSED AGAINST ITS SOURCE.**
``serving_native_extensions`` is not this repository's opinion about which
CUDA extensions the Tessera plugin loads: since Tessera contract v7 the
runtime publishes that itself, in ``native_extensions``, as a
``module_name_prefix``/``filename_glob``/``match`` triple plus the
``when_unavailable`` block saying what a serve does when the library is
absent.  The pin transcribes all four because
``tools/serve_fingerprint.py`` runs inside a serving container from
a bootstrap with no installed package and can read neither the contract nor
this reader module -- but the pin is JSON, so the tool reads the transported
pin file beside itself (a member of its gold-producer source closure, hence
digest-covered) and refuses a missing or malformed one instead of falling
back to a constant -- and
``tessera_runtime_contract.require_pin_native_extensions_match_contract``
refuses a transcription that is not the pinned contract's table.  So the chain
is contract -> pin -> fingerprint with a refusal at each link, instead of a
refusal at the last link only.  It used to be the last link only, and the
hand-written value was already wrong by one character: the pin said
``"tessera_nvfp4"`` where the load path's constant is ``"tessera_nvfp4_"``.

**No wheel digest, and why.**  Gridbook's serving pin additionally binds an
exact reviewed wheel SHA-256, because Gridbook is installed into a serving
container from a published archive.  Tessera's plugin is installed from a
source checkout (``pip install --no-deps --no-build-isolation -e <tessera>``)
and publishes no wheel, so asserting a digest here would be a claim about an
artifact that does not exist.  The commit is the binding fact and it is the one
this pin carries; when Tessera starts publishing wheels, a ``wheel_sha256``
member is added here and to the JSON in the same reviewed commit.

**A consequence worth stating.**  Under commit pinning, a developer checkout
of Tessera that has moved past the pin makes this repository's Tessera tests
go RED, by design: the installed contract is not the pinned contract, and
fail-closed is the whole point.  The fix is environmental -- install Tessera
at the pinned commit -- never a check that reads whatever is installed.

**``repository`` names the origin the pin was reviewed from.**  It is the
reviewed identity of the runtime, not a reachability claim, and no gate here
fetches from it.

**Pin schema v3 splits the one commit into three facts (#1549, #1561).**  A
v2 pin threads one Tessera commit through the producer venv, the serve and the
contract.  A v3 pin names them separately:

* ``producer_commit`` -- the Tessera the producer venv carries, and the only
  field that names a venv.  It equals ``TESSERA_DEV_PIN_COMMIT``.
* ``serving_commit`` -- the Tessera the serve installs.  It is identity for a
  person, like the v2 ``commit``, and :attr:`TesseraServingRuntimePin.commit`
  reads it.
* ``serving_source_sha256`` -- ``tessera.serving.source_identity.
  serving_source_sha256()`` of that tree (algorithm
  ``tessera.package_source.v1``, Tessera contract v41).  It is the value
  compared: a lane cell whose ``runtime.serving_source_sha256`` differs, or
  which names no code, does not match
  (``lane_eligibility.cell_serving_code_admits``), and every rank of a traced
  serve must stamp it (``tessera_route_trace_gate``).
* ``contract_sha256`` -- unchanged: the bytes every export and admission gate
  reads.

A v2 pin reads as the three commits being equal and as naming no code digest
(``serving_source_sha256 is None``), so every code check is skipped and every
gate answers exactly as it did before v3 existed.  A v3 pin admits a cell
only once that cell was censused with the code fields stamped at
``serving_commit``; until then it admits nothing, which is fail-closed.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import fnmatch
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any
from .digests import bytes_sha256hex
from . import tessera_contract_resource


#: v2 (2026-09-04) added ``contract_sha256`` and demoted ``version_is_release``
#: from gate to record.  The schema id moves with the member set, exactly as
#: the Gridbook pin's did when ``version_is_release`` was added, so a v1 pin is
#: refused rather than read as a v2 with a field missing.
TESSERA_SERVING_RUNTIME_PIN_SCHEMA = (
    "prismaquant.tessera_serving_runtime_pin.v2"
)
#: v3 (#1561) replaces ``commit`` with ``producer_commit``, ``serving_commit``
#: and ``serving_source_sha256``.  Both schemas are read; the tracked pin is
#: v2 until a reviewed bump activates v3.
TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3 = (
    "prismaquant.tessera_serving_runtime_pin.v3"
)
TESSERA_SERVING_RUNTIME_REPOSITORY = (
    "https://github.com/RobTand/tessera.git"
)

#: The contract schema this pin binds.  ``parse_tessera_serving_runtime_pin``
#: refuses a pin naming any other, so a runtime that moves its contract schema
#: cannot be pinned by halves -- the same "three are one change" rule the
#: Gridbook pins carry.
TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA = "tessera.runtime-contract.v1"

#: The conspicuous sentinels a pin carries while no Tessera commit has been
#: reviewed (they outlived the release-tag requirement Rob retired).  They
#: are structurally ACCEPTED by the parser -- so the pin file is reviewable,
#: and so this module has something honest to say -- and REFUSED by every live
#: admission gate through :func:`require_exact_tessera_runtime_pin`.
TESSERA_SERVING_RUNTIME_COMMIT_PENDING = "PENDING_TESSERA_RELEASE_COMMIT"
TESSERA_SERVING_RUNTIME_VERSION_PENDING = "PENDING_TESSERA_RELEASE_VERSION"
TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING = "PENDING_TESSERA_CONTRACT_SHA256"

#: The exact reviewed Tessera runtime: a commit, the distribution version at
#: that commit, and the SHA-256 of the ``runtime_contract.json`` it packages.
#:
#: Bound at review time by one command against the CANONICAL remote, so the
#: commit and the digest cannot be two independent assertions about one
#: runtime -- and so the binding does not depend on whose working tree ran it::
#:
#:     TS=$(mktemp -d) && git -C "$TS" init -q
#:     git -C "$TS" fetch -q https://github.com/RobTand/tessera master
#:     SHA=$(git -C "$TS" rev-parse FETCH_HEAD)
#:     git -C "$TS" cat-file -p "$SHA:src/tessera/serving/runtime_contract.json" | sha256sum
#:
#: First recorded 2026-09-04T21:29-04:00 against Tessera master at 5acc2a6f
#: (contract v17, lane schema ``tessera.lane-eligibility.v6``, its PR #176).
#: Re-pinned 2026-09-05 to Tessera master at 8ed1d9a -- the merge of its
#: PR #332, and master's tip when this was bound (contract v22, lane schema
#: ``tessera.lane-eligibility.v9``).  The release checkout Rob named,
#: e78959ed, carried contract v20; two published moves lie past it.  #313
#: (b8b1cb38) re-measured the routed-MoE smoke through the checkpoint's own
#: chat template and recorded it clean (v21, receipt
#: ``docs/measurements/moe-smoke-recorded-2026-09-05.md``; prismaquant #198
#: option C).  #332 then answered Tessera's own #327 (P1): that ``recorded``
#: rested on a repetition rule which lived only in the measurements file and
#: was checked by nothing, so v22 moves the rule and its rows INTO the
#: contract as ``smoke.record`` and derives both the status and the
#: attribution from them.  Relative to the first pin (v17) the lane table
#: also gained a smoke control and attribution (v7), an encoder artifact
#: (v8) and the per-extension lane predicate (v20), and
#: ``tessera_runtime_contract.TESSERA_DEV_PIN_ANSWER`` moved with all of it in
#: the same commit.  Re-check it against the COMMIT rather than a past HEAD,
#: which nobody can re-run::
#:
#:     git -C "$TS" cat-file -p 387eda36fd410d6b2a4fb86b22285eab2a5e072c:src/tessera/serving/runtime_contract.json | sha256sum
#:
#: Re-pinned 2026-09-05 to ba582d4 (Tessera #356) for the priced-input
#: exporter snapshot API required by PrismaQuant #231. The v22 contract bytes
#: and reviewed admission answer are unchanged. Producer API dependencies can
#: require a newer pin even when the published runtime contract is identical.
#: No git tag names this commit, so ``version_is_release`` stays false in the
#: JSON beside this module: ``0.1.0`` is what the checkout's ``pyproject``
#: says, not a cut release.
#: Re-pinned 2026-09-08 to 9d2314819 (Tessera #429) for the bounded
#: canonical Hessian reader and FIFO refusal. The raw contract additionally
#: carries LFM construction output sizes; the admission answer, native
#: extensions and serving-cell table are unchanged. Native TP2 remains an
#: explicit research construction with no runtime-cell promotion.
#: Re-pinned 2026-09-08 to 07ad344c3 (Tessera #431) for the explicit
#: packed checkpoint execution declaration and strict typed export carriers.
#: Contract bytes and admission answers remain unchanged. This is a producer
#: API/source dependency, with no full-model or TP2 qualification claim.
#: Re-pinned 2026-09-09 to b1eb1dccc for the opt-in best-form encoder and
#: tile controls (#437/#438), including reviewed cached-export and rank-local
#: intake fixes (#434/#436). Actual GLM pricing preserves measured bytes and
#: scores; the unchanged contract and answer grant no new serving qualification.
#: Re-pinned 2026-09-12 to 1c827abc4 (Tessera #464, closing its #456): runtime
#: contract v23 / lane-eligibility schema v10, which turns each
#: ``lane_eligibility.platforms`` entry into an object stating its backend and
#: what it EXECUTES per family, and adds the two AMD platforms (``gfx1151``,
#: ``gfx1201``) with no cells. The ten ``sm_121`` cells are byte-identical and
#: ``versions.default_serve_image`` is unchanged, so this pin admits exactly
#: what the previous one did; what it adds is grammar, not qualification.
#: Re-pinned 2026-09-13 to 7dbbacbd0 (Tessera #474, merged at 27be1a602, plus
#: its #475): runtime contract v24, and the FIRST cells on a platform that is
#: not ``sm_121``. ``gfx1201`` (RDNA4, RX 9070 XT) gains two
#: ``TESSERA_BF16_K1`` dense cells, decode and batch, at rung q256 = 1792, and
#: its ``serve_image`` stops being ``null``. The lane-eligibility schema does
#: NOT move -- v24 is additive for a v10 reader, every field the new cells
#: carry is one v10 already defines -- and the ten ``sm_121`` cells are
#: byte-identical. So this pin admits everything the previous one did AND, for
#: the first time, a route on an AMD device: ``route_status_for`` answers
#: ``backed_with_serve_flag`` for ``TESSERA_BF16_K1_R1792`` on ``gfx1201``
#: where it answered ``unattested`` with ``:no_cell`` before. ``gfx1151``
#: still ships no cell and still answers ``:no_cell`` for every family.
#: The contract bytes are byte-identical between 27be1a602 (where v24 entered)
#: and 7dbbacbd0 (master's tip at review), and the digest below is computed
#: from ``git show 7dbbacbd0:src/tessera/serving/runtime_contract.json``, never
#: from an installed copy.
#: Re-pinned 2026-09-15 to 4c384e604 (Tessera #517, closing PrismaQuant #632):
#: runtime contract v29, lane schema still v10. Four admission facts move, and
#: ``TESSERA_DEV_PIN_ANSWER``'s diff is their review: every Tessera unit's
#: ``max_world_size`` 1 -> 2 on the served TP2 receipt
#: ``glm53_a4_stub_tp2_sm121``, so Tessera rungs survive a TP2 allocation;
#: ``TESSERA_E2M1_K2``'s ``row`` loader axis becomes ``sharded`` (v26); the
#: ``sm_121`` fp4 activation-quantiser table is published (v25); and two
#: routed-MoE ``TESSERA_E2M1_K2`` q896 cells arrive with ``route_only`` grade
#: and ``smoke.status: not_recorded`` (v28), which ``cell_evidence_admits``
#: does not refuse. The digest is from ``git cat-file`` on the canonical
#: remote's object, never from an installed copy.
#: Re-pinned 2026-09-19 to cc739a55c -- Tessera master's merge of #563, the
#: head at which the #562 (D2/D2b, stacked on #560's
#: flash/506-routed-full-domain-rates-20260918) union with the docs
#: fix-forward is complete -- for the coordinated post-#560-lineage bump
#: (PrismaQuant #760): contract v32, lane schema still v10. Master-side history since v29 withdrew the eight
#: non-E2M1_K2 dense cells (its #538 and the A4 retirement; the four
#: ``recorded`` TESSERA_BF16_K1 rows among them) and retired the span-2 CUDA
#: decoder, so the pin's ``serving_native_extensions`` drops the
#: ``tessera_nvfp4_`` row; #560 widens the routed E2M1_K2 reader domain to
#: [128..896] step 128 on the unchanged ``not_recorded`` pair; D2 reverts the
#: unreceipted dense half of that widen and D2b scopes served KL receipts to
#: the rung they measured (the ``q256`` key this reader now parses and
#: projects). The routed-MoE ``recorded`` pair (E4M3_K1, q1024) is
#: byte-identical, so the status-only evidence gate admits the same scope.
#: GATED LANDING, executed 2026-09-19: the pin is repointed to
#: ``cc739a55c`` -- Tessera master's merge of #563, the head at which the
#: #562/#563 union is complete and no v33 work has landed -- and the digest
#: is the MEASURED hash of that commit's contract, taken by ``git show``
#: after both tessera PRs merged.  The union digest predicted while the
#: gate was written (``712a15e4…``) went stale: #563's rework resolved two
#: master conflicts on its branch, so the landed union bytes differ from
#: the prediction.  Master has since advanced to contract v33 (tessera
#: #568, activation-quantizer schema v2); this pin does NOT chase it -- the
#: v33 reader migration is owed to the NEXT bump, not folded into this one.
#: Re-pinned 2026-09-22 to acf9eafa6 -- Tessera master after #588 (rooted
#: cached units, ``tessera.cached_units.v2``), #590 (fenced source digests in
#: whole cached exports) and #592 -- so PrismaQuant #940 and #945 run against
#: the pinned reader instead of a vendored one: contract v32 -> v34, lane
#: schema still v10.  v33 publishes the activation-quantiser table as a list
#: per platform (the v2 grammar this reader has parsed since #957); v34
#: (#579) attests the fused window GEMM and mints four dense ``sm_121`` cells,
#: ``TESSERA_BF16_K1`` q1792 and ``TESSERA_E4M3_K1`` q1024, batch and decode,
#: on ``tessera::window_gemm_dense``.  They carry ``route_only`` grade and
#: ``smoke.status: not_recorded``, which ``cell_evidence_admits`` does not
#: refuse, so this pin ADMITS those two dense rungs on ``sm_121`` where the
#: v32 pin answered ``unattested``.  The digest is from ``git show`` of the
#: canonical remote's object, never from an installed copy.
#: Re-pinned 2026-09-22 to 07bfcc0e9 -- Tessera master after #580, #582,
#: #583 and #585 (the declared resident-tensor census, the wire-derived
#: footprint and the native-unpriced acquisition producer) and #596
#: (``SourceDigestCache.adopt``).  The packaged contract is byte-identical to ``acf9eafa6``'s
#: (v34, digest ``d37c9448…``), so admission does not move: this is a
#: commit-only move and the answer diff is empty.
#: Re-pinned 2026-09-26 to af7a86d43 -- Tessera master's merge of #621,
#: contract v38 (digest ``04d5a20a…``, lane schema v10).  v35-v38 add an fp4
#: activation-quantiser row for the spark-vllm-nccl230@a5424378 image,
#: withdraw the dense BF16_K1 q1792 pair (#614), mint dense and routed
#: E4M3_K1/BF16_K1 cells on spark-vllm-nccl230@f8dbe1a0 (#604), and reuse the
#: two routed E4M3_K1 cell ids for q896 on that image in place of the
#: withdrawn q1024 claim on eugr/spark-vllm@0afec8d4.
#: Re-pinned 2026-09-26 to d2a645502 after Tessera #625, #626 and #630.
#: The packaged v38 contract and reviewed answer below are byte-identical to
#: af7a86d43's; f790bcc1a's serving source is unchanged at this commit.
#: Re-pinned 2026-09-26 to 09d6559d7 after Tessera #633. The GLM MTP runtime
#: mapper and route census move; contract v38 and this reviewed answer do not.
#: Re-pinned 2026-09-27 to 4c4ff1c2e after Tessera #646: explicit cached
#: reader proof mode and v2 multi-rung activation policy. This also adopts
#: #641's v39 scopes; the reviewed admission answer and scope tests move
#: with this pin, not the serving gates or kernel identities.
#: Re-pinned 2026-09-27 to f94929def after Tessera #663: the served recipe
#: per structure reaches the cached-unit receipts (PQ #1502). Contract v39 and
#: this reviewed answer do not move.
#: Re-pinned 2026-09-27 to a3e83875d after Tessera #671: rooted cached units
#: read the v3 catalog extension (PQ #1524). Contract v39 and this reviewed
#: answer do not move.
#: Re-pinned 2026-09-27 to 20bf5346 after Tessera #669: a mixed-rate window
#: span runs its rate calls on per-rate CUDA streams, bit-exact (PQ #1527).
#: Contract v39 and this reviewed answer do not move.
#: Re-pinned 2026-09-27 to db5b6e23, the merge of Tessera #675 (tessera#599
#: step 2; tree equal to the PR head 43da1c39): PQ's
#: cached-unit and Hessian-reference record checks move to PQ's reuse authority
#: (PQ #1537). Contract v40 adds only the ``producer_interface`` block, so
#: the contract SHA-256 moves and this reviewed answer does not.
#: Re-pinned 2026-09-28 to 38e96012, Tessera master after #678 (v41), #685
#: (v42, tessera#640) and #686 (PQ #1274). v42 publishes two lane-bearing
#: native extensions for the fused routed window MoE lane, so the pin JSON's
#: ``serving_native_extensions`` gains their rows, and the four window routed
#: cells name the fused pair beside the compact pair. The pin stays schema v2:
#: v41 lets a cell stamp its serving code, and no v42 cell does, so a v3 pin
#: would admit no cell. The digest a v3 pin at this commit would carry is
#: ``445da73b…`` (``prismaquant/tessera_runtime/README.md``).
#: Re-pinned 2026-09-28 to a5f3b232cb, Tessera master's merge of #691
#: (tessera#687), on top of #693. v43 (#693) names the fused window
#: kernel's dense identity as a second launch in the six dense window cells;
#: v44 (#691) moves the supported exporter into the installed package and
#: publishes the serving plan schema -- the packaged contract gains the
#: ``src/tessera/export_serving.py`` driver beside the shim, and the
#: admission answer does not move from v43. The pin stays schema v2: no v44
#: cell stamps serving code.
#: Re-pinned 2026-09-29 to a21d74d89b, Tessera master's merge of #701
#: (tessera#694, PQ #1702). It crosses the 15 master merges since a5f3b232cb
#: (#656, #699, #700, #705, #707, #709, #711, #713, #715-#718, #720, #722,
#: #723), all at contract v44, and #701's contract v45: the two fused routed
#: lanes read ``column_rates`` [1..8] (was [4]) and publish
#: ``column_rates_routed_moe`` [1..6], the rates their routed-expert launch
#: reaches. No cell's executes, rungs or activation contract moves, and the
#: JSON's extension rows are unchanged. The pin stays schema v2.
#: Re-pinned 2026-09-29 to 83460680ed, Tessera master's merge of #725
#: (tessera#724, PQ #1719), so the pin names the Tessera the GLM-5.3 T8R
#: release serve runs. The crossing is that one merge, and its package diff
#: is ``compact_prep.py`` and ``kernel_wire.py``: the routed window intake
#: repacks in place into the loader's scratch. The contract bytes do not move
#: (v45, ``0869f326…``), so no admission answer moves. The pin stays schema
#: v2.
#: Re-pinned 2026-09-29 to b40c93cb73, Tessera master's merge of #730
#: (tessera#729, PQ #1739): the routed MoE loader stored the tensor-parallel
#: row-cut start state in the original column order, which corrupted rank-1
#: gate/up weights on mixed-rate stacks. The crossing is three merges (#726,
#: #728, #730) touching ``export_serving.py``, ``native_window_moe.py``,
#: ``serving_parts.py`` and the census tool. The contract bytes do not move
#: (v45, ``0869f326…``), so no admission answer moves. The pin stays schema
#: v2.
#: Re-pinned 2026-10-05 to fetched public master 2dbac191 (PQ #2262),
#: contract v56 / 47f180ef, lane schema v11. Root graph_receipt is v2 with
#: all nine scope fields. Schema v2 remains one producer/serving commit;
#: no code-digest/v3 activation, compiled-cell or release-card waiver.
#: Re-pinned 2026-10-07 to fca4c6ce0 (Tessera #1033, PQ #2426).
#: Contract v60 retains the v56 cells and extension rows.
#: API-only exact-v60 backport reviewed 2026-10-16: public producer metadata
#: owns smoke grammar, lane decisions, fused ownership and image replay.
#: Contract bytes, native qualification and both admission policies are unchanged.
#: Re-pinned 2026-12-03 to ea05d50e11 (contract v75, lane schema v12, 18 cells;
#: #5602): scopes IMG-N routed E4M3 to the class-launch pair (v70), adds
#: TESSERA_E2M1_K2 allowable_rungs + cell run_tables [[7]] (v71), adds
#: activation_operators / supported_quant_methods / stock_activation_overrides
#: and tessera.activation-quantizer.v3 row_terms_v1 vectors for sm_121 and
#: bare-metal ROCm gfx1151/gfx1201 (v72-v75), and marks fused_module
#: activation_contract shared (v74). Native extension rows are unchanged.
#: Contract v83 extends the Qwen4 rung ladders and records gfx1201 KL evidence.
#: Re-pinned 2026-12-09 to d4cc54645c (contract v86, PQ #5774): publishes
#: native_libraries (tessera-wire-rs.so; v84), moves routed fused window
#: extensions to refused/class-launch decoders (v85), and adds the Qwen4ExpMTP
#: draft construction census (v86).
TESSERA_SERVING_RUNTIME_PINNED_COMMIT = (
    "d4cc54645c7adee5cc89dcb1de49df25101d293f"
)
TESSERA_SERVING_RUNTIME_PINNED_VERSION = "0.1.0"
TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256 = (
    "04fa6ed23f6e547d4a34d38fbaaf08c3c5d39f96f004e89b93eea3e563c5090c"
)
#: The v3 split (#1561).  ``TESSERA_SERVING_RUNTIME_PINNED_COMMIT`` above is
#: the SERVING commit; the producer commit and the serving code digest are
#: pinned separately.  Under the tracked v2 pin the producer commit is the one
#: commit and there is no code digest (``None``), so no code check runs.  The
#: producer commit must equal ``tessera_runtime_contract.TESSERA_DEV_PIN_COMMIT``,
#: which names the venv; ``tests/test_tessera_serving_code_identity.py``
#: enforces that, because this module imports nothing from the package.
TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT = (
    "d4cc54645c7adee5cc89dcb1de49df25101d293f"
)
TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256: str | None = None

#: The vLLM plugin entry-point name the released runtime registers.  It is the
#: value every packaged eligibility cell publishes in ``requires_plugin``, and
#: ``tessera_render.tessera_lane_admission`` refuses a cell that claims a route
#: without naming it.
TESSERA_SERVING_PLUGIN_NAME = "tessera"

#: The ``quantization_config.quant_method`` value that selects the plugin.
#: There is no enable flag; the checkpoint selects the runtime.
TESSERA_SERVING_QUANT_METHOD = "tessera"

#: The rule the runtime names for turning a ``filename_glob`` into a
#: decision: fnmatch the glob against the BASENAME of a mapped ``.so``.  It is
#: a VALUE in the contract (``native_extensions[].match``) rather than prose,
#: because a consumer cannot otherwise tell a stem from a prefix from a
#: pattern -- and a substring search over the whole mapped path, which is what
#: this repository used to do, is a different predicate that matches
#: ``/x/tessera_nvfp4/unrelated.so`` too.
MATCH_BASENAME_FNMATCH = "basename_fnmatch"

#: The one operator knob the plugin declares.  Named here because a serve
#: command that omits it is serving a different residency than the pin's
#: receipts covered -- and transcribed into the pin JSON's
#: ``serving_residency_env`` member because ``tools/serve_fingerprint.py``
#: records it in the serving stack's environment projection: the tool is
#: stdlib-only inside a serving container, so the name it projects reaches it
#: through the JSON, not through this constant.  The parser requires the two
#: to agree, so renaming the knob is a reviewed change to both in one commit.
TESSERA_SERVING_RESIDENCY_ENV = "TESSERA_SERVE_MODE"

_REQUIRED_MEMBERS = {
    "schema",
    "repository",
    "commit",
    "version",
    "version_is_release",
    "contract_sha256",
    "runtime_contract_schema",
    "plugin_entry_point",
    "serving_residency_env",
    "serving_native_extensions",
}
#: v3 carries the same members with ``commit`` split in three (#1561).
_REQUIRED_MEMBERS_V3 = (_REQUIRED_MEMBERS - {"commit"}) | {
    "producer_commit",
    "serving_commit",
    "serving_source_sha256",
}
_MEMBERS_BY_SCHEMA = {
    TESSERA_SERVING_RUNTIME_PIN_SCHEMA: _REQUIRED_MEMBERS,
    TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3: _REQUIRED_MEMBERS_V3,
}
_OPTIONAL_MEMBERS = frozenset({
    "serving_stock_override_libraries",
    "serving_native_libraries",
})
_OVERRIDE_LIBRARY_MEMBERS = frozenset({
    "module_name_prefix",
    "filename_glob",
    "match",
})
_NATIVE_LIBRARY_MEMBERS = frozenset({
    "name",
    "filename_glob",
    "match",
    "when_unavailable",
})
_NATIVE_LIBRARY_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")


def _split_fnmatch_atoms(pattern: str) -> tuple[str, ...]:
    """Split an fnmatch pattern into '*' or single-character fnmatch atoms."""
    atoms: list[str] = []
    idx, limit = 0, len(pattern)
    while idx < limit:
        char = pattern[idx]
        if char == "*":
            if not atoms or atoms[-1] != "*":
                atoms.append("*")
            idx += 1
        elif char == "[":
            end = idx + 1
            if end < limit and pattern[end] == "!":
                end += 1
            if end < limit and pattern[end] == "]":
                end += 1
            while end < limit and pattern[end] != "]":
                end += 1
            if end >= limit:
                atoms.append("[")
                idx += 1
            else:
                atoms.append(pattern[idx:end + 1])
                idx = end + 1
        else:
            atoms.append(char)
            idx += 1
    return tuple(atoms)


@lru_cache(maxsize=4096)
def _globs_overlap(glob_a: str, glob_b: str) -> bool:
    atoms_a = _split_fnmatch_atoms(glob_a)
    atoms_b = _split_fnmatch_atoms(glob_b)
    # Endpoint-closure alphabet over Linux basename codepoints U = [1..0x10FFFF] \ {'/'}:
    # every non-empty equivalence class of any Boolean combination of intervals whose
    # endpoints appear in glob_a or glob_b contains at least one point in `codes`.
    codes = {1, 46, 48, 0x10FFFF}
    for char in glob_a + glob_b:
        cp = ord(char)
        for pt in (cp - 1, cp, cp + 1):
            if 1 <= pt <= 0x10FFFF and pt != 47:
                codes.add(pt)
    alphabet = tuple(chr(pt) for pt in sorted(codes))

    def _mask(atom: str) -> int | None:
        if atom == "*":
            return None
        bits = 0
        for bit_idx, ch in enumerate(alphabet):
            if fnmatch.fnmatchcase(ch, atom):
                bits |= 1 << bit_idx
        return bits

    masks_a = tuple(_mask(atom) for atom in atoms_a)
    masks_b = tuple(_mask(atom) for atom in atoms_b)
    len_a, len_b = len(masks_a), len(masks_b)
    visited = {(0, 0)}
    frontier = [(0, 0)]
    while frontier:
        pos_a, pos_b = frontier.pop()
        if pos_a == len_a and pos_b == len_b:
            return True
        star_a = pos_a < len_a and masks_a[pos_a] is None
        star_b = pos_b < len_b and masks_b[pos_b] is None
        candidates: list[tuple[int, int]] = []
        if star_a:
            candidates.append((pos_a + 1, pos_b))
            if pos_b < len_b and (star_b or masks_b[pos_b]):
                candidates.append((pos_a, pos_b + 1))
        if star_b:
            candidates.append((pos_a, pos_b + 1))
            if pos_a < len_a and (star_a or masks_a[pos_a]):
                candidates.append((pos_a + 1, pos_b))
        if (pos_a < len_a and pos_b < len_b and not star_a and not star_b
                and (masks_a[pos_a] & masks_b[pos_b])):
            candidates.append((pos_a + 1, pos_b + 1))
        for nxt in candidates:
            if nxt not in visited:
                visited.add(nxt)
                frontier.append(nxt)
    return False


def library_matchers_overlap(
    prefix_a: str, glob_a: str, prefix_b: str, glob_b: str,
) -> bool:
    """Exact decidable check: True iff any basename matches both fnmatch globs."""
    del prefix_a, prefix_b
    return (
        _globs_overlap(glob_a, glob_b)
        if glob_a <= glob_b
        else _globs_overlap(glob_b, glob_a)
    )
_FULL_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_VERSION_RE = re.compile(r"[0-9]+(?:[.][0-9]+)*(?:[A-Za-z0-9.+-]*)?")

#: The exact keys one ``serving_native_extensions`` row carries, spelled the
#: way the runtime's ``native_extensions`` table spells them.  Verbatim, so the
#: contract-vs-pin refusal in ``tessera_runtime_contract`` is a dict
#: comparison over the same field names rather than a re-mapping that could
#: itself be the drift.  ``when_unavailable`` joined this set for PrismaQuant
#: #142: a manifest that records only the basenames it *found* cannot say what
#: an absent library *means*, so the pin transcribes the block that says it --
#: per residency mode, the substitute decoder a serve keeps running on, or
#: that there is no serve at all.
_NATIVE_EXTENSION_MEMBERS = {
    "module_name_prefix",
    "filename_glob",
    "match",
    "when_unavailable",
}

#: A JIT extension module name is a Python identifier and the loaded `.so` is
#: that name plus a build-identity suffix, so what the pin declares is the
#: PREFIX -- including its trailing separator, exactly as the runtime
#: publishes it.
_EXTENSION_PREFIX_RE = re.compile(r"[a-z][a-z0-9_]*")


class TesseraServingRuntimePinError(ValueError):
    """The Tessera serving pin is missing, pending, or malformed."""


def native_extension_contract_row(row) -> dict:
    """One native-extension row as the contract spells it (PQ #1302).

    The single owner of this four-field row. The pin's transcription and the
    development contract's parsed row
    (``tessera_runtime_contract.TesseraNativeExtension``) both bind it as
    ``as_contract_row``, so a field-level comparison between them compares
    one spelling. It lives here because this module imports nothing from the
    package.
    """
    return {
        "module_name_prefix": row.module_name_prefix,
        "filename_glob": row.filename_glob,
        "match": row.match,
        "when_unavailable": {
            mode: {"status": behaviour["status"],
                   "decoder": behaviour["decoder"]}
            for mode, behaviour in sorted(row.when_unavailable.items())
        },
    }


@dataclass(frozen=True)
class TesseraServingNativeExtension:
    """One row of the runtime's ``native_extensions`` table, transcribed.

    The development contract's ``TesseraNativeExtension`` parses the same
    table row with three more identity fields and a lane claim; the two classes
    differ in what they carry, and share one row spelling,
    :func:`native_extension_contract_row` (PQ #1302).

    Four fields and no fifth, because these four are what a residency
    decision -- and the reading of an ABSENT library -- is made of: WHICH
    module the load path builds (``module_name_prefix``), WHICH filename that
    produces (``filename_glob``), WHICH RULE turns the glob into a decision
    (``match``), and WHAT RUNS INSTEAD when the library is absent
    (``when_unavailable``: per residency mode, the substitute decoder a serve
    keeps running on, or that there is no serve at all).  ``source``/
    ``loaded_by``/``routes`` name files, modules and route ids in the
    runtime's own tree and move nothing on this side, so they are identity and
    stay out -- exactly like ``plugin_version`` stays out of the dev-pin
    answer -- while ``when_unavailable`` is read by ``tools/kl_ab.py``'s §7.4
    refusal (PrismaQuant #142), which is why it is transcribed here rather
    than merely read from the contract where it is needed.
    """

    #: The constant Tessera's JIT load path itself passes to
    #: ``cpp_extension.load``, e.g. ``"tessera_nvfp4_"``.  It carries its
    #: trailing separator: the module name is the prefix plus a build-identity
    #: hash, so the prefix is not a stem and trimming it would be a
    #: transcription that changed the value.
    module_name_prefix: str
    #: The library name that produces, e.g. ``"tessera_nvfp4_*.so"``.  There is
    #: no exact basename to pin -- the build identity is in the name.
    filename_glob: str
    #: The rule a consumer applies, named by the runtime rather than guessed by
    #: the consumer: ``"basename_fnmatch"`` means fnmatch the glob against the
    #: BASENAME of a mapped ``.so``.  A substring search over the whole mapped
    #: path is a DIFFERENT predicate and only one of them is the runtime's.
    match: str
    #: Per residency mode, what a serve does when the library is absent, e.g.
    #: ``{"resident": {"status": "substituted",
    #: "decoder": "torch_materialize_stock"}, "streamed": {"status":
    #: "refused", "decoder": None}}``.  Stored as a plain
    #: ``{mode: {"status": str, "decoder": str | None}}`` mapping, modes in
    #: sorted order, so the transcription compares field for field.
    when_unavailable: Mapping[str, Mapping[str, str | None]]

    as_contract_row = native_extension_contract_row


@dataclass(frozen=True)
class TesseraServingOverrideLibrary:
    """One stock activation override library matcher transcribed from the contract."""

    module_name_prefix: str
    filename_glob: str
    match: str

    def as_contract_row(self) -> dict[str, str]:
        return {
            "module_name_prefix": self.module_name_prefix,
            "filename_glob": self.filename_glob,
            "match": self.match,
        }


@dataclass(frozen=True)
class TesseraServingNativeLibrary:
    """One pinned native shared-library matcher transcribed from contract ``native_libraries`` (v84)."""

    name: str
    filename_glob: str
    match: str
    when_unavailable: Mapping[str, str | None]

    def as_contract_row(self) -> dict:
        return {
            "name": self.name,
            "filename_glob": self.filename_glob,
            "match": self.match,
            "when_unavailable": {
                "status": self.when_unavailable["status"],
                "decoder": self.when_unavailable["decoder"],
            },
        }


@dataclass(frozen=True)
class TesseraServingRuntimePin:
    schema: str
    repository: str
    commit: str
    version: str
    #: ADVISORY since pin schema v2.  Recorded and structurally constrained (a
    #: PENDING commit/version cannot be marked released), read by no gate: see
    #: the module docstring for why requiring it would re-impose the tag.
    version_is_release: bool
    #: SHA-256 of the ``runtime_contract.json`` the pinned commit packages.
    #: The ENFORCED half of the pin -- the one fact about the serving runtime
    #: this producer can verify from inside its own process.
    contract_sha256: str
    runtime_contract_schema: str
    plugin_entry_point: str
    #: The serving runtime's one operator knob, transcribed so the serve
    #: fingerprint can project it: ``tools/serve_fingerprint.py`` records this
    #: name out of each server process's environment, and its value rides the
    #: performance-stack fingerprint.  A serve that omits it serves a different
    #: residency than the pin's receipts covered.
    serving_residency_env: str
    #: The CUDA extensions the released plugin loads into a serving process,
    #: transcribed from the runtime contract's own ``native_extensions``
    #: table.  This is the reproducibility contract's half of the pin, not the
    #: admission half: §7.4 says an A/B's arms must have identical extension
    #: residency, and a lane whose `.so` no fingerprint pattern matches
    #: reports "nothing resident" -- a serve running Tessera's own native
    #: decode looking exactly like a stock serve.
    #:
    #: The chain is contract -> pin -> tool, with a refusal at each link.
    #: ``tessera_runtime_contract.require_pin_native_extensions_match_contract``
    #: refuses a pin that is not the pinned contract's table;
    #: ``tools/serve_fingerprint.py`` is stdlib-only and cannot read this reader
    #: module from inside a serving container, so it reads the transported pin
    #: JSON beside itself -- and refuses a missing or malformed one -- while
    #: ``tests/test_tessera_serve_fingerprint.py`` refuses any disagreement.
    serving_native_extensions: tuple[TesseraServingNativeExtension, ...]
    #: The Tessera the producer venv carries (#1561).  Under v2 it is
    #: ``commit``; under v3 it is the pin's ``producer_commit``, and ``commit``
    #: is the ``serving_commit``.
    producer_commit: str = ""
    #: The serving code digest a v3 pin names; ``None`` under v2, which is
    #: what makes every code check a skip.
    serving_source_sha256: str | None = None
    #: Loadable libraries published under ``stock_kernel_overrides[].library`` and
    #: ``stock_activation_overrides[].library`` (tracked by ``serve_fingerprint``
    #: so a serve mapping any stock override never fingerprints as stock).
    serving_stock_override_libraries: tuple[
        TesseraServingOverrideLibrary, ...
    ] = ()
    #: Pinned native cdylibs published under ``native_libraries[]`` (contract v84,
    #: e.g. ``tessera-wire-rs.so`` mapped via sealed memfd) so ``serve_fingerprint``
    #: distinguishes Rust-backed serves from Python-reference serves.
    serving_native_libraries: tuple[TesseraServingNativeLibrary, ...] = ()

    @property
    def serving_commit(self) -> str:
        """The Tessera the serve installs: v2's ``commit``, v3's ``serving_commit``."""
        return self.commit

    def native_extension_rows(self) -> list[dict]:
        """Every row as the contract spells it, in the pin's order."""
        return [ext.as_contract_row() for ext in self.serving_native_extensions]

    def stock_override_library_rows(self) -> list[dict[str, str]]:
        """Every stock kernel/activation override library matcher, in pin order."""
        return [lib.as_contract_row()
                for lib in self.serving_stock_override_libraries]

    def native_library_rows(self) -> list[dict]:
        """Every pinned native library matcher, in pin order."""
        return [lib.as_contract_row() for lib in self.serving_native_libraries]

    @property
    def commit_is_resolved(self) -> bool:
        return _FULL_COMMIT_RE.fullmatch(self.commit) is not None

    @property
    def version_is_resolved(self) -> bool:
        return (self.version != TESSERA_SERVING_RUNTIME_VERSION_PENDING
                and _VERSION_RE.fullmatch(self.version) is not None)

    @property
    def contract_sha256_is_resolved(self) -> bool:
        return _SHA256_RE.fullmatch(self.contract_sha256) is not None


def parse_tessera_serving_runtime_pin(
    payload: Mapping[str, Any],
    *,
    where: str = "tessera_serving_runtime_pin.json",
) -> TesseraServingRuntimePin:
    """Structural read of a pin payload.  Accepts the PENDING sentinels.

    Accepting a pending pin *structurally* is what lets the file be reviewed
    before a tag exists.  It admits nothing: only
    :func:`require_exact_tessera_runtime_pin` is a gate, and it refuses
    every sentinel.
    """
    schema = payload.get("schema") if isinstance(payload, Mapping) else None
    members = (_MEMBERS_BY_SCHEMA.get(schema, _REQUIRED_MEMBERS)
               if isinstance(schema, str) else _REQUIRED_MEMBERS)
    if (not isinstance(payload, Mapping)
            or not (members <= set(payload) <= (members | _OPTIONAL_MEMBERS))):
        observed = sorted(payload) if isinstance(payload, Mapping) else []
        raise TesseraServingRuntimePinError(
            f"{where}: expected exactly {sorted(members)}, "
            f"got {observed}"
        )
    if not isinstance(schema, str) or schema not in _MEMBERS_BY_SCHEMA:
        raise TesseraServingRuntimePinError(
            f"{where}: unsupported schema {payload['schema']!r}"
        )
    if payload["repository"] != TESSERA_SERVING_RUNTIME_REPOSITORY:
        raise TesseraServingRuntimePinError(
            f"{where}: repository differs from the reviewed Tessera origin"
        )
    serving_source_sha256: str | None = None
    if schema == TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3:
        # v3 has no PENDING story: the sentinels belong to the release-tag era
        # v2 ended, and a v3 pin exists only to name exact code.  Every split
        # field must be exact, or the pin is malformed.
        for member in ("producer_commit", "serving_commit"):
            value = payload[member]
            if not isinstance(value, str) or _FULL_COMMIT_RE.fullmatch(value) is None:
                raise TesseraServingRuntimePinError(
                    f"{where}: {member} must be a full lowercase Git SHA, "
                    f"got {value!r}"
                )
        serving_source_sha256 = payload["serving_source_sha256"]
        if (not isinstance(serving_source_sha256, str)
                or _SHA256_RE.fullmatch(serving_source_sha256) is None):
            raise TesseraServingRuntimePinError(
                f"{where}: serving_source_sha256 must be 64 lowercase hex "
                "digits (tessera.serving.source_identity.serving_source_sha256 "
                f"of serving_commit), got {serving_source_sha256!r}"
            )
        if _SHA256_RE.fullmatch(str(payload["contract_sha256"])) is None:
            raise TesseraServingRuntimePinError(
                f"{where}: a v3 pin names exact code, so contract_sha256 must "
                "be 64 lowercase hex digits and not a pending sentinel"
            )
        if _VERSION_RE.fullmatch(str(payload["version"])) is None:
            raise TesseraServingRuntimePinError(
                f"{where}: a v3 pin names exact code, so version must be a "
                "release version and not a pending sentinel"
            )
        commit = payload["serving_commit"]
        producer_commit = payload["producer_commit"]
    else:
        commit = payload["commit"]
        producer_commit = commit
    if not isinstance(commit, str) or (
        _FULL_COMMIT_RE.fullmatch(commit) is None
        and commit != TESSERA_SERVING_RUNTIME_COMMIT_PENDING
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: commit must be a full lowercase SHA or the exact "
            f"pending sentinel {TESSERA_SERVING_RUNTIME_COMMIT_PENDING!r}"
        )
    version = payload["version"]
    if not isinstance(version, str) or (
        _VERSION_RE.fullmatch(version) is None
        and version != TESSERA_SERVING_RUNTIME_VERSION_PENDING
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: version must be a release version or the exact "
            f"pending sentinel {TESSERA_SERVING_RUNTIME_VERSION_PENDING!r}"
        )
    contract_sha256 = payload["contract_sha256"]
    if not isinstance(contract_sha256, str) or (
        _SHA256_RE.fullmatch(contract_sha256) is None
        and contract_sha256 != TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: contract_sha256 must be 64 lowercase hex digits (the "
            "SHA-256 of the runtime_contract.json the pinned commit packages) "
            f"or the exact pending sentinel "
            f"{TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING!r}"
        )
    released = payload["version_is_release"]
    if not isinstance(released, bool):
        raise TesseraServingRuntimePinError(
            f"{where}: version_is_release must be a JSON boolean"
        )
    if released and (commit == TESSERA_SERVING_RUNTIME_COMMIT_PENDING
                     or version == TESSERA_SERVING_RUNTIME_VERSION_PENDING):
        raise TesseraServingRuntimePinError(
            f"{where}: a pending commit/version cannot be marked released"
        )
    if payload["runtime_contract_schema"] != (
        TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: serving runtime contract must be "
            f"{TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA}"
        )
    entry_point = payload["plugin_entry_point"]
    if not isinstance(entry_point, str) or not entry_point.startswith(
        f"{TESSERA_SERVING_PLUGIN_NAME} = "
    ):
        raise TesseraServingRuntimePinError(
            f"{where}: plugin_entry_point must name the "
            f"{TESSERA_SERVING_PLUGIN_NAME!r} vllm.general_plugins entry "
            "point the released runtime registers"
        )
    residency_env = payload["serving_residency_env"]
    if (not isinstance(residency_env, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", residency_env) is None):
        raise TesseraServingRuntimePinError(
            f"{where}: serving_residency_env must be an environment-variable "
            f"name, got {residency_env!r}"
        )
    if residency_env != TESSERA_SERVING_RESIDENCY_ENV:
        raise TesseraServingRuntimePinError(
            f"{where}: serving_residency_env is {residency_env!r}; it must name "
            f"the {TESSERA_SERVING_RESIDENCY_ENV!r} operator knob the released "
            "runtime declares. A serving-lane env belongs to another runtime, "
            "so the fingerprint projects this name rather than a typed one -- "
            "and renaming it is a reviewed change to the JSON and the reader's "
            "constant in one commit."
        )
    rows = payload["serving_native_extensions"]
    if not isinstance(rows, (list, tuple)) or not rows:
        raise TesseraServingRuntimePinError(
            f"{where}: serving_native_extensions must be a non-empty list of "
            "rows transcribing the runtime contract's native_extensions "
            "table; an empty table is a fingerprint that reports every serve "
            "identical"
        )
    extensions: list[TesseraServingNativeExtension] = []
    seen: set[str] = set()
    for i, row in enumerate(rows):
        at = f"{where}.serving_native_extensions[{i}]"
        if not isinstance(row, Mapping) or set(row) != _NATIVE_EXTENSION_MEMBERS:
            observed = sorted(row) if isinstance(row, Mapping) else []
            raise TesseraServingRuntimePinError(
                f"{at}: expected exactly {sorted(_NATIVE_EXTENSION_MEMBERS)}, "
                f"got {observed}. The keys are the runtime contract's own "
                "spelling so the two tables compare field for field."
            )
        prefix = row["module_name_prefix"]
        if (not isinstance(prefix, str)
                or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None):
            raise TesseraServingRuntimePinError(
                f"{at}.module_name_prefix must be a lowercase module-name "
                f"prefix, got {prefix!r}"
            )
        if prefix in seen:
            raise TesseraServingRuntimePinError(
                f"{at}.module_name_prefix {prefix!r} is declared twice"
            )
        seen.add(prefix)
        glob = row["filename_glob"]
        if not isinstance(glob, str) or not glob:
            raise TesseraServingRuntimePinError(
                f"{at}.filename_glob must be a non-empty string"
            )
        # Checked by MEANING and not by spelling, the way the runtime's own
        # validator checks it: a library name the load path can produce must
        # match, or the pin transcribes a glob that matches nothing a serve
        # maps -- which reads as "no lane extension resident" on every arm.
        if not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob):
            raise TesseraServingRuntimePinError(
                f"{at}.filename_glob {glob!r} matches no library name the "
                f"load path can produce ({prefix}<build identity>.so)"
            )
        rule = row["match"]
        if rule != MATCH_BASENAME_FNMATCH:
            raise TesseraServingRuntimePinError(
                f"{at}.match is {rule!r}; this reader knows only "
                f"{MATCH_BASENAME_FNMATCH!r} and will not guess at another "
                "rule's predicate. The rule is a value because a consumer "
                "cannot otherwise tell a stem from a prefix from a pattern."
            )
        when = row["when_unavailable"]
        if not isinstance(when, Mapping) or not when:
            raise TesseraServingRuntimePinError(
                f"{at}.when_unavailable must be a non-empty object keyed by "
                "residency mode, transcribing the runtime contract's "
                "native_extensions table: it says what a serve does when "
                "this library is absent, which is what makes an absent .so "
                "readable"
            )
        behaviours: dict[str, dict[str, str | None]] = {}
        for mode, behaviour in when.items():
            bat = f"{at}.when_unavailable[{mode!r}]"
            if not isinstance(mode, str) or not mode:
                raise TesseraServingRuntimePinError(
                    f"{at}.when_unavailable keys must be non-empty residency "
                    f"mode names, got {mode!r}")
            if not isinstance(behaviour, Mapping):
                raise TesseraServingRuntimePinError(
                    f"{bat} must be an object with 'status' and 'decoder'")
            for member in ("status", "decoder"):
                if member not in behaviour:
                    raise TesseraServingRuntimePinError(
                        f"{bat} publishes no {member!r}")
            status = behaviour["status"]
            decoder = behaviour["decoder"]
            if not isinstance(status, str) or not status:
                raise TesseraServingRuntimePinError(
                    f"{bat}.status must be a non-empty string, "
                    f"got {status!r}")
            if decoder is not None and (
                    not isinstance(decoder, str) or not decoder):
                raise TesseraServingRuntimePinError(
                    f"{bat}.decoder must be a decoder name or null, "
                    f"got {decoder!r}")
            behaviours[str(mode)] = {"status": str(status),
                                     "decoder": (None if decoder is None
                                                 else str(decoder))}
        extensions.append(TesseraServingNativeExtension(
            module_name_prefix=prefix,
            filename_glob=glob,
            match=rule,
            when_unavailable=behaviours,
        ))
    override_libraries: list[TesseraServingOverrideLibrary] = []
    if "serving_stock_override_libraries" in payload:
        ov_rows = payload["serving_stock_override_libraries"]
        if not isinstance(ov_rows, (list, tuple)):
            raise TesseraServingRuntimePinError(
                f"{where}: serving_stock_override_libraries must be a list"
            )
        seen_ov: set[str] = set()
        for i, row in enumerate(ov_rows):
            at = f"{where}.serving_stock_override_libraries[{i}]"
            if not isinstance(row, Mapping) or set(row) != _OVERRIDE_LIBRARY_MEMBERS:
                observed = sorted(row) if isinstance(row, Mapping) else []
                raise TesseraServingRuntimePinError(
                    f"{at}: expected exactly {sorted(_OVERRIDE_LIBRARY_MEMBERS)}, got {observed}"
                )
            prefix = row["module_name_prefix"]
            if not isinstance(prefix, str) or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None:
                raise TesseraServingRuntimePinError(
                    f"{at}.module_name_prefix must be a lowercase module-name prefix, got {prefix!r}"
                )
            if prefix in seen_ov or prefix in seen:
                raise TesseraServingRuntimePinError(
                    f"{at}.module_name_prefix {prefix!r} is declared twice"
                )
            seen_ov.add(prefix)
            glob = row["filename_glob"]
            if not isinstance(glob, str) or not glob:
                raise TesseraServingRuntimePinError(f"{at}.filename_glob must be a non-empty string")
            if (not fnmatch.fnmatch(f"{prefix}.so", glob)
                    or not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob)):
                raise TesseraServingRuntimePinError(
                    f"{at}.filename_glob {glob!r} must match both {prefix}.so and {prefix}<suffix>.so"
                )
            rule = row["match"]
            if rule != MATCH_BASENAME_FNMATCH:
                raise TesseraServingRuntimePinError(
                    f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}"
                )
            override_libraries.append(TesseraServingOverrideLibrary(
                module_name_prefix=prefix,
                filename_glob=glob,
                match=rule,
            ))
    native_libraries: list[TesseraServingNativeLibrary] = []
    if "serving_native_libraries" in payload:
        lib_rows = payload["serving_native_libraries"]
        if not isinstance(lib_rows, (list, tuple)):
            raise TesseraServingRuntimePinError(
                f"{where}: serving_native_libraries must be a list"
            )
        seen_libs: set[str] = set()
        for i, row in enumerate(lib_rows):
            at = f"{where}.serving_native_libraries[{i}]"
            if not isinstance(row, Mapping) or set(row) != _NATIVE_LIBRARY_MEMBERS:
                observed = sorted(row) if isinstance(row, Mapping) else []
                raise TesseraServingRuntimePinError(
                    f"{at}: expected exactly {sorted(_NATIVE_LIBRARY_MEMBERS)}, got {observed}"
                )
            name = row["name"]
            if not isinstance(name, str) or _NATIVE_LIBRARY_NAME_RE.fullmatch(name) is None:
                raise TesseraServingRuntimePinError(
                    f"{at}.name must be a lowercase library basename, got {name!r}"
                )
            if name in seen_libs or name in seen or name in seen_ov:
                raise TesseraServingRuntimePinError(f"{at}.name {name!r} is declared twice")
            seen_libs.add(name)
            glob = row["filename_glob"]
            if not isinstance(glob, str) or not glob:
                raise TesseraServingRuntimePinError(f"{at}.filename_glob must be a non-empty string")
            if not (fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(f"memfd:{name}", glob)):
                raise TesseraServingRuntimePinError(
                    f"{at}.filename_glob {glob!r} must match {name!r} or 'memfd:{name}'"
                )
            rule = row["match"]
            if rule != MATCH_BASENAME_FNMATCH:
                raise TesseraServingRuntimePinError(
                    f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}"
                )
            when = row["when_unavailable"]
            if not isinstance(when, Mapping) or set(when) != {"status", "decoder"}:
                raise TesseraServingRuntimePinError(
                    f"{at}.when_unavailable must have exact keys ['decoder', 'status']"
                )
            status, decoder = when["status"], when["decoder"]
            if not isinstance(status, str) or not status:
                raise TesseraServingRuntimePinError(f"{at}.when_unavailable.status must be non-empty")
            if decoder is not None and (not isinstance(decoder, str) or not decoder):
                raise TesseraServingRuntimePinError(f"{at}.when_unavailable.decoder must be a non-empty string or null")
            native_libraries.append(TesseraServingNativeLibrary(
                name=name,
                filename_glob=glob,
                match=rule,
                when_unavailable={"status": status, "decoder": decoder},
            ))
    combined = [
        *((item.module_name_prefix, item.filename_glob)
          for item in (*extensions, *override_libraries)),
        *((item.name, item.filename_glob) for item in native_libraries),
    ]
    for i, (pa, ga) in enumerate(combined):
        for pb, gb in combined[i + 1:]:
            if library_matchers_overlap(pa, ga, pb, gb):
                raise TesseraServingRuntimePinError(
                    f"{where}: library matchers {pa!r} ({ga!r}) and {pb!r} ({gb!r}) "
                    "overlap on loadable basenames"
                )
    return TesseraServingRuntimePin(
        schema=str(payload["schema"]),
        repository=str(payload["repository"]),
        commit=commit,
        version=version,
        version_is_release=released,
        contract_sha256=contract_sha256,
        runtime_contract_schema=str(payload["runtime_contract_schema"]),
        plugin_entry_point=entry_point,
        serving_residency_env=residency_env,
        serving_native_extensions=tuple(extensions),
        producer_commit=producer_commit,
        serving_source_sha256=serving_source_sha256,
        serving_stock_override_libraries=tuple(override_libraries),
        serving_native_libraries=tuple(native_libraries),
    )


def _reject_duplicate_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TesseraServingRuntimePinError(
                f"tessera_serving_runtime_pin.json: duplicate member {key!r}"
            )
        result[key] = value
    return result


def tessera_serving_runtime_pin_path() -> Path:
    return (
        Path(__file__).resolve().parent
        / "tessera_runtime"
        / "tessera_serving_runtime_pin.json"
    )


def _read_pin(location: Path) -> TesseraServingRuntimePin:
    try:
        payload = json.loads(
            location.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_members,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TesseraServingRuntimePinError(
            f"{location}: cannot read serving pin: {exc}"
        ) from exc
    return parse_tessera_serving_runtime_pin(payload, where=str(location))


@lru_cache(maxsize=1)
def _load_tracked_pin() -> TesseraServingRuntimePin:
    return _read_pin(tessera_serving_runtime_pin_path())


def _clone_pin(pin: TesseraServingRuntimePin) -> TesseraServingRuntimePin:
    """Return a caller-owned copy isolating the nested ``when_unavailable`` dicts."""
    return replace(
        pin,
        serving_native_extensions=tuple(
            replace(
                ext,
                when_unavailable={
                    mode: dict(behaviour)
                    for mode, behaviour in ext.when_unavailable.items()
                },
            )
            for ext in pin.serving_native_extensions
        ),
    )


def load_tessera_serving_runtime_pin(
    path: Path | str | None = None,
) -> TesseraServingRuntimePin:
    """The tracked pin, or an explicit one.

    ``path`` exists for tests and for reviewing a candidate pin file; the
    tracked pin is the only one any gate reads, and it is cached because it is
    immutable within a process.
    """
    if path is None:
        return _clone_pin(_load_tracked_pin())
    return _read_pin(Path(path))


_DEFAULT_LOAD_PIN = load_tessera_serving_runtime_pin


def installed_tessera_contract_sha256() -> str:
    """SHA-256 of the ``runtime_contract.json`` the INSTALLED Tessera packages.

    Read and validate the installed resource on each call.

    Raises :class:`TesseraServingRuntimePinError` when there is no importable
    Tessera at all, because "no runtime" and "the wrong runtime" must both
    refuse; neither may read as "fine".
    """
    try:
        raw = tessera_contract_resource.contract_resource_path().read_bytes()
        json.loads(raw)
        return bytes_sha256hex(raw)
    except TesseraServingRuntimePinError:
        raise
    except Exception as exc:  # ImportError, OSError, ModuleNotFoundError...
        raise TesseraServingRuntimePinError(
            "cannot read the installed Tessera runtime contract, so the pin "
            f"cannot be verified: {exc}"
        ) from exc


def _split_disagrees(pin: TesseraServingRuntimePin) -> bool:
    """Whether the v3 split fields disagree with their constants.

    Under a v2 pin the producer commit IS the commit already compared, so the
    only v3 fact left is that no code digest is pinned: constants naming a
    digest while the file is v2 are half a bump, and refuse.
    """
    if pin.schema != TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3:
        return TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256 is not None
    return (
        pin.producer_commit != TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT
        or pin.serving_source_sha256
        != TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256
    )


def _split_suffix(producer_commit: str, digest: str | None,
                  pin: TesseraServingRuntimePin) -> str:
    """The v3 fields of a refusal line; empty under v2, whose message is unchanged."""
    if pin.schema != TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3:
        return ""
    return f" / producer {producer_commit} / code {digest}"


def require_exact_tessera_runtime_pin(
    pin: TesseraServingRuntimePin,
    *,
    installed_contract_sha256: str,
) -> None:
    """Refuse anything that is not the exact pinned Tessera runtime.

    A pure predicate over two inputs -- the tracked pin and the digest of the
    contract actually installed -- so the rule can be tested without an
    importable Tessera and cannot be satisfied by reading whatever happens to
    be on ``PYTHONPATH``. :func:`require_pinned_tessera_runtime` resolves these
    inputs; captured contract snapshots also call this predicate directly.

    Three conjuncts, in the order a reader needs them:

    1. The pin is RESOLVED -- no PENDING sentinel in the commit, the version
       or the digest.
    2. The pin EQUALS the module constants.  This is the "one reviewed change"
       rule: a JSON edit alone admits nothing and a constant edit alone admits
       nothing.  Since v3 the producer commit and the serving code digest are
       compared too; under v2 they are the one commit and ``None``, so the
       comparison is the one it always was.
    3. The INSTALLED contract hashes to the pinned digest. A checkout on
       ``PYTHONPATH`` with different contract bytes is refused. Under v2,
       matching contract bytes do not verify the installed code's commit.
       Exact installed Git provenance and package bytes need separate
       qualification.

    ``version_is_release`` is deliberately absent from all three.  Rob retired
    the tag requirement; a gate that still demanded the flag would re-impose
    it.
    """
    if not (pin.commit_is_resolved and pin.version_is_resolved
            and pin.contract_sha256_is_resolved):
        raise TesseraServingRuntimePinError(
            "the Tessera serving runtime pin is still PENDING, so no Tessera "
            "route may be admitted. "
            f"pin.version={pin.version!r} pin.commit={pin.commit!r} "
            f"pin.contract_sha256={pin.contract_sha256!r}"
        )
    if (
        pin.commit != TESSERA_SERVING_RUNTIME_PINNED_COMMIT
        or pin.version != TESSERA_SERVING_RUNTIME_PINNED_VERSION
        or pin.contract_sha256 != TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256
        or _split_disagrees(pin)
    ):
        raise TesseraServingRuntimePinError(
            "the tracked Tessera pin file and this module's constants "
            "disagree; they are ONE reviewed change and neither half admits "
            "anything alone.\n"
            f"  constants: {TESSERA_SERVING_RUNTIME_PINNED_VERSION!r} / "
            f"{TESSERA_SERVING_RUNTIME_PINNED_COMMIT} / "
            f"{TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256}"
            + _split_suffix(TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT,
                            TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256,
                            pin)
            + "\n"
            f"  pin file:  {pin.version!r} / {pin.commit} / "
            f"{pin.contract_sha256}"
            + _split_suffix(pin.producer_commit, pin.serving_source_sha256, pin)
        )
    if installed_contract_sha256 != pin.contract_sha256:
        raise TesseraServingRuntimePinError(
            "the installed Tessera is not the pinned Tessera. Its "
            "runtime_contract.json hashes to\n"
            f"  {installed_contract_sha256}\n"
            "and the pin binds\n"
            f"  {pin.contract_sha256}\n"
            f"  (Tessera commit {TESSERA_SERVING_RUNTIME_PINNED_COMMIT}, "
            f"version {TESSERA_SERVING_RUNTIME_PINNED_VERSION}).\n"
            "Install Tessera at the pinned commit, or move the pin -- which "
            "is a reviewed change to "
            "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json AND "
            "the constants in prismaquant/tessera_serving_runtime_pin.py, "
            "together. Reading whatever is installed is the floating ref this "
            "pin exists to refuse."
        )


def require_pinned_tessera_runtime(
    pin: TesseraServingRuntimePin | None = None,
) -> None:
    """The live gate: the tracked pin against the installed contract's bytes."""
    if pin is None:
        pin = load_tessera_serving_runtime_pin()
    require_exact_tessera_runtime_pin(
        pin, installed_contract_sha256=installed_tessera_contract_sha256())


def pinned_serving_source_sha256() -> str | None:
    """The serving code digest the tracked pin names, or ``None`` (#1561).

    ``None`` is the v2 answer: the pin names no code, so the cell matcher and
    the route-trace gate skip the code check and answer exactly as they did
    before v3 existed.  A string is a v3 pin: a cell that names other code,
    or none, does not match, and a traced serve must stamp this digest on
    every rank.  It is the DEFAULT of both checks, so a caller that passes
    nothing is checked against the tracked pin rather than skipped.

    Reads the tracked pin only.  It does not require the installed contract
    to be the pinned one; :func:`require_pinned_tessera_runtime` does that,
    and an unreadable pin raises here, which no caller reads as a pass.
    """
    if load_tessera_serving_runtime_pin is _DEFAULT_LOAD_PIN:
        return _load_tracked_pin().serving_source_sha256
    return load_tessera_serving_runtime_pin().serving_source_sha256


__all__ = [
    "MATCH_BASENAME_FNMATCH",
    "TESSERA_SERVING_PLUGIN_NAME",
    "TESSERA_SERVING_QUANT_METHOD",
    "TESSERA_SERVING_RESIDENCY_ENV",
    "TESSERA_SERVING_RUNTIME_COMMIT_PENDING",
    "TESSERA_SERVING_RUNTIME_CONTRACT_SCHEMA",
    "TESSERA_SERVING_RUNTIME_CONTRACT_SHA256_PENDING",
    "TESSERA_SERVING_RUNTIME_PINNED_COMMIT",
    "TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256",
    "TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT",
    "TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256",
    "TESSERA_SERVING_RUNTIME_PINNED_VERSION",
    "TESSERA_SERVING_RUNTIME_PIN_SCHEMA",
    "TESSERA_SERVING_RUNTIME_PIN_SCHEMA_V3",
    "TESSERA_SERVING_RUNTIME_REPOSITORY",
    "TESSERA_SERVING_RUNTIME_VERSION_PENDING",
    "TesseraServingNativeExtension",
    "TesseraServingRuntimePin",
    "TesseraServingRuntimePinError",
    "load_tessera_serving_runtime_pin",
    "parse_tessera_serving_runtime_pin",
    "pinned_serving_source_sha256",
    "installed_tessera_contract_sha256",
    "require_exact_tessera_runtime_pin",
    "require_pinned_tessera_runtime",
    "tessera_serving_runtime_pin_path",
]
