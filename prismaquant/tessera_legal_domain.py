"""The complete legal Tessera rate domain for GLM, and its support ledger.

Work package A of the quality-prefill experiment
(``docs/design/tessera_quality_prefill_experiment.md`` section 2.1).  It answers
one question and refuses to answer any other: **which ``(family, rate)`` pairs
exist at the pins this process actually reads, what do their bytes weigh, and
what does each of five independent support facts say about them.**

Three properties are the whole point.

**The domain is derived, never asserted.**  Every rate comes from
``tessera_formats.family_q256_bounds`` walked against
``tessera_menu.tessera_shape_legal`` at the real GLM Linear shapes.  The
audited counts -- 1,793 for ``TESSERA_E4M3_K1`` and 3,841 for
``TESSERA_BF16_K1`` -- are stated here as an *oracle to compare against*
(:data:`AUDITED_RATE_COUNTS`), never as the value returned.  If the derivation
disagrees, :func:`audit_oracle_report` reports the disagreement; nothing in
this module clamps a domain to reach a number.

**The five support facts are five sets, not a ladder.**  ``producer_legal``,
``reader_supported``, ``implemented_route``, ``native_qualification`` and
``export_and_served_validation`` are five separate fields on
:class:`SupportFacts`, each with its own ``source`` string naming the table
that answered.  Membership in one implies nothing about the next.  At the
current pin that asymmetry is extreme and it is the ledger's main content:
5,634 producer-legal candidates, and exactly three ``(family, rate,
structure)`` cells with native qualification.  A ledger that let singleton
attestation shrink the research domain would be wrong, so
:func:`build_inventory` computes the domain without consulting the attestation
at all and attaches it afterwards.

**A pin the code reads is not a pin the inventory was frozen under.**
:func:`live_pins` re-reads every pin at call time; :data:`FROZEN_PINS` records
what they were when the audited counts were taken; :func:`pin_drift` reports
the difference.  ``__main__`` prints the pin block and the drift verdict
*before* the counts, so a stale pin can never arrive as a silent number.

What this module deliberately does not do: it defines no manifest schema, no
driver CLI, no population selection and no allocation.  Its return values are
plain frozen dataclasses and dicts; the manifest package is expected to wrap
them.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from typing import Mapping, Sequence

from .quality_prefill_population import RateDomain as _RateDomain
from .tessera_formats import (
    TesseraFamily,
    TesseraFormatError,
    family_q256_bounds,
    get_tessera_family,
    mx_scale_bits_q256 as mx_scale_bits_q256,
    mx_scale_bytes,
    lut_scale_bytes,
    scale_plane_name,
    tessera_wire_recipe,
)
from .tessera_runtime_contract import packaged_contract_payload
from .digests import file_sha256hex


SCHEMA = "prismaquant.tessera_legal_domain.v1"

#: The two families section 2.1 requires.  Tessera-8 and Tessera-16.
PRIMARY_FAMILIES = ("TESSERA_E4M3_K1", "TESSERA_BF16_K1")

#: Retained as an existing, separately licensed control (section 2.1).  It is
#: NOT part of the primary roster and never enters a primary count.  Until
#: the 2026-09-19 pin it was the one family whose producer domain exceeded
#: its reader range (R128-R896 written, R896-R896 read); #560's full-domain
#: widen closed that gap, and the ledger's ability to express such a
#: divergence -- a fact about the READER, distinct from the writer's -- is
#: now witnessed against a narrowed range in
#: ``tests/test_tessera_legal_domain.py`` rather than by the live pin.
CONTROL_FAMILIES = ("TESSERA_E2M1_K2",)

#: The counts the frozen source audit derived, to compare a fresh derivation
#: against.  ``tessera-legal-domain-source-audit-01.md``, SHA-256
#: ``b2ec2c6be76c6c0c557ffa642a9290e26f960b9781fb0e843c9d101fbc2c88b2``.
#: **This is an oracle, not an answer.**  Nothing reads it to produce a domain.
AUDITED_RATE_COUNTS = {"TESSERA_E4M3_K1": 1793, "TESSERA_BF16_K1": 3841}

#: The audit's stated table-width transitions, likewise an oracle.  The widths
#: this module reports come from ``tessera_wire_recipe(family, rate)``.
AUDITED_BF16_TABLE_TRANSITIONS = ((256, 14), (3585, 15), (3841, 16))

#: The model this inventory is built for.  ``export_and_served_validation`` is
#: scope-bound to it: a cell's evidence artifact counts only when the artifact
#: is this model.  Principle 14's corollary -- a recorded capability claim
#: inherits the scope of the artifact it was measured on -- so an artifact from
#: another model is recorded in the fact's ``detail`` and never in its value.
ARTIFACT_SCOPE = "GLM-5.3-Flash"


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

#: Where the real GLM-5.3-Flash config lives when it is mounted.  The shapes
#: below are derived from it by :func:`glm_linear_shapes`; the test re-derives
#: them from this file rather than trusting the constant.
GLM53_CONFIG_PATH = "/mnt/shared/models/GLM-5.3-Flash-BF16/config.json"


def glm_linear_shapes(config: Mapping[str, object]) -> tuple[tuple[int, int], ...]:
    """The distinct ``(rows, columns)`` a GLM text-tower Linear takes.

    ``rows`` is out-features and ``columns`` is in-features, which is the
    orientation every Tessera accountant in the tree uses: the Bresenham rate
    schedule walks the *column* axis (``TesseraFamily.column_schedule``) and a
    CHANNEL scale plane charges one fp16 per *row*.

    Three widths generate all five shapes -- ``hidden_size`` (attention and
    every MLP input), ``intermediate_size`` (the dense MLP) and
    ``moe_intermediate_size`` (a shared or routed expert) -- so the roster is
    derived from the config's own three integers rather than transcribed.
    """
    text = config.get("text_config", config)
    if not isinstance(text, Mapping):
        raise TesseraFormatError("config.text_config must be an object")
    try:
        hidden = int(text["hidden_size"])
        dense = int(text["intermediate_size"])
        expert = int(text["moe_intermediate_size"])
    except KeyError as exc:
        raise TesseraFormatError(
            f"GLM config publishes no {exc.args[0]!r}; the Linear shapes "
            "cannot be derived and must not be guessed"
        ) from exc
    shapes = {
        (hidden, hidden),   # attention projections that square the residual
        (dense, hidden),    # dense MLP gate/up
        (hidden, dense),    # dense MLP down
        (expert, hidden),   # shared / routed expert gate/up
        (hidden, expert),   # shared / routed expert down
    }
    return tuple(sorted(shapes))


#: The five shapes :func:`glm_linear_shapes` derives from the GLM-5.3-Flash
#: config (hidden 4096, dense 12288, expert 2048).  Frozen so the domain walk
#: needs no mounted model; ``tests/test_tessera_legal_domain.py`` re-derives
#: them from the real config when it is mounted and refuses on a mismatch.
GLM53_LINEAR_SHAPES = (
    (2048, 4096), (4096, 2048), (4096, 4096), (4096, 12288), (12288, 4096),
)


# ---------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class DomainPins:
    """Every pin that decides what this module answers.

    ``producer_installed_contract_sha256`` is the only field that describes the
    ``tessera`` package actually importable in this process; the rest are
    literals PrismaQuant tracks.  They are separate on purpose: a producer that
    is not the pinned one is exactly the drift :func:`pin_drift` exists to
    surface, and collapsing the two would hide it.

    The optional split fields transcribe v3's separately reviewed producer
    commit and serving-source digest (PQ #1768). Missing fields stay absent in
    the legacy projection; neither is inferred from another pin. A future v3
    frozen state must record both, rather than inventing a code scope for v2.
    """

    reader_dev_pin_commit: str
    reader_dev_pin_contract_sha256: str
    serving_runtime_pinned_commit: str
    serving_runtime_pinned_version: str
    serving_runtime_pinned_contract_sha256: str
    producer_installed_contract_sha256: str
    serving_runtime_pinned_producer_commit: str | None = None
    serving_runtime_pinned_serving_source_sha256: str | None = None

    def as_dict(self) -> dict[str, str]:
        fields = {
            "reader_dev_pin_commit": self.reader_dev_pin_commit,
            "reader_dev_pin_contract_sha256": self.reader_dev_pin_contract_sha256,
            "serving_runtime_pinned_commit": self.serving_runtime_pinned_commit,
            "serving_runtime_pinned_version": self.serving_runtime_pinned_version,
            "serving_runtime_pinned_contract_sha256":
                self.serving_runtime_pinned_contract_sha256,
            "producer_installed_contract_sha256":
                self.producer_installed_contract_sha256,
        }
        for name, value in (
            ("serving_runtime_pinned_producer_commit",
             self.serving_runtime_pinned_producer_commit),
            ("serving_runtime_pinned_serving_source_sha256",
             self.serving_runtime_pinned_serving_source_sha256),
        ):
            if value is not None:
                fields[name] = value
        return fields


#: The producer commit the *specification* names as the frozen study producer.
#: Documentary only, and deliberately NOT a member of :class:`DomainPins`: it
#: appears nowhere in PrismaQuant's source, it is 25 commits after the reader
#: pin, and putting it in the comparable block would make the drift report fire
#: on every run against a value no code reads.  The frozen source audit records
#: that its pertinent recipe and contract behaviour match the reader pin; this
#: module derives from the reader pin's own packaged contract and says so.
SPEC_NAMED_STUDY_PRODUCER = "d403cc5a3199a348cc7ee6262f4adbdab8138745"


#: sha256 of the *source files* this module's numbers are derived through, at
#: each Tessera state that exists on this box.  The point is that ``import
#: tessera`` resolves to whatever is installed -- on this box an editable
#: install of a working checkout at ``a9eb572e``, which is neither pin and is
#: not a descendant of either.  A number derived through that state is derived
#: through none of the pins, and would match the audit only by coincidence.
#: :func:`tessera_source_state` hashes the bytes actually imported and names
#: which state they are, so every derived number carries its origin.
#:
#: ``grammar.py``'s refusals set the domain endpoints; its audited bytes are
#: :data:`TESSERA_GRAMMAR_DIGESTS` (one digest through the v29 pin, a second,
#: behaviour-preserving one from the v31 pin through the 2026-09-19 v32
#: re-pin).  ``export.py`` separates the states, and it is where
#: ``_window_bits_for`` and ``wire_recipe`` live.
#:
#: The key ``reader-pin-387eda36`` names the state the audit was *taken*
#: through, not today's reader pin.  The reader pin moved to ``cc739a55``
#: (contract v32, the 2026-09-19 union-head re-pin), and ``export.py`` there
#: moved with it -- #563's rework carries docstring corrections into the
#: exporter, so the bytes are no longer the frozen study producer's and state
#: identity moves with them: :func:`tessera_source_state` resolves an import
#: at the current pin under the name ``reader-pin-cc739a55``, the additive
#: entry this re-pin records, which is in
#: :data:`TESSERA_EQUIVALENT_SOURCE_STATES` because the edits are prose-only
#: and the wire is unchanged.  The ``reader-pin-387eda36`` entry
#: is kept because it is a real state with distinct bytes, and because
#: re-labelling it would erase which bytes the audit actually read.  A future
#: pin whose ``export.py`` digest is NEW belongs here as a new entry, and the
#: numbers derived through it are a re-measurement, not a re-transcription.
TESSERA_SOURCE_STATES = {
    "reader-pin-387eda36": {
        "commit": "387eda36fd410d6b2a4fb86b22285eab2a5e072c",
        "export.py":
            "9f7604bcba619673a6fe6d3de97737c39ba4d372749ef7f946bf53cd9dd92e87",
    },
    "study-producer-d403cc5a": {
        "commit": "d403cc5a3199a348cc7ee6262f4adbdab8138745",
        "export.py":
            "b1b04f269edc137b7d4b2195b332a647501ace067ecb8eb7304d05eab5b8950d",
    },
    "reader-pin-cc739a55": {
        "commit": "cc739a55cdfaaaa58ee8d39f1e7fbf55888750ab",
        "export.py":
            "d9c89d926328dcd2fe12c1a4bce45129a2c25774230d8d5c7e65f430254b53c9",
    },
    "reader-pin-09d6559d": {
        "commit": "09d6559d7f386c94d69cf61f080cc7fac5bf0eb0",
        "export.py":
            "96fefc6af9bbb5057610d289df38277535994ea0626fca1b09b4bcef4ca050b9",
    },
    "reader-pin-f94929de": {
        "commit": "f94929defd9fa00b8726160a2cd436f02733b6dc",
        "export.py":
            "4e2e84876350a13acd27ae861a767b645f4e9a4bbb50bb26a3c2a65b69f459fd",
    },
    "reader-pin-38e96012": {
        "commit": "38e960127478b651e42c14d52acf2274b54bca38",
        "export.py":
            "e54f3f1b56d54fe2b6701ccadf3e74770e41385cff884a63118bf16f8590fedc",
    },
    "reader-pin-a5f3b232": {
        "commit": "a5f3b232cb3c424b537a06713c728c86153d55fb",
        "export.py":
            "427a8f973b5d41e65473eeb687bfe4b627021bc95a321fda4059b2c75b8a37c3",
    },
    "reader-pin-b40c93cb": {
        "commit": "b40c93cb73745097e57a1ba4cf5b9eee166c759a",
        "export.py":
            "2127e82b05ba52538dfae1d043f2d75a9b53dd51b8f2f43cd234d62aec2a587d",
    },
    "reader-pin-2dbac191": {
        "commit": "2dbac1910c88254d9c6391f02a34c4b07e516803",
        "export.py":
            "21b352ad9f9ce64b2348e4c7dfafb8bf880d7aa81bfb4e055f2ead23f86dc512",
    },
    "reader-pin-fca4c6ce0": {
        "commit": "fca4c6ce0e16c41d94a1a3c4cfc21c4548dec6bb",
        "export.py":
            "3538d1275321e625682de38ef40107cf541d0cf1eadbf32d8d08dba5672373ba",
    },
    "reader-pin-8bf496ab": {
        "commit": "8bf496abdb7d598a3132f6b4b7cb7d7e96199d13",
        "export.py": "fe4ad3b27f6a9423e45e3b6fc9a5d60f9ac10633f175590051da16977265ec51",
    },
    "reader-pin-ea05d50e": {
        "commit": "ea05d50e11a26230fc9134a9938462d3a9005857",
        "export.py": "17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318",
        "wire_recipes.py": "7bfca65daec216c1a283151c87474eaf0edf9258ebe6b59f4a065c6a902dc6ba",
    },
    "reader-pin-d983ef2d": {
        "commit": "d983ef2dc9f42a8c42dfbe2559d4b4ee05674160",
        "export.py": "17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318",
        "wire_recipes.py": "a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d",
        "grammar.py": "9f7b3d5be84802ce3f5ae3288b02a0e03ea230d40fa47946b136bf1b31e95606",
    },
    "reader-pin-47c9d81b": {
        "commit": "47c9d81b1d1fcc8b0e43cec2ae369a739f15e4ea",
        "export.py": "17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318",
        "wire_recipes.py": "a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d",
        "grammar.py": "a63724def606fde4cd531c6525084598ae944011add8c147a2ff086a0a324f6a",
    },
    "reader-pin-4313b26b": {
        "commit": "4313b26ba64b188c0c4d5dd30287507788f64b48",
        "export.py": "17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318",
        "wire_recipes.py": "a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d",
        "grammar.py": "ba216df21824500f83cd347ec5da1c6eb112eaa67fd6bffc9c28d3121aebc0e8",
    },
    "reader-pin-d4cc5464": {
        "commit": "d4cc54645c7adee5cc89dcb1de49df25101d293f",
        "export.py": "17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318",
        "wire_recipes.py": "a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d",
        "grammar.py": "9bafb08dc651b8c7bef98e1f5a227b7d3995c00b86ea42f0860458bdc0c4b1d5",
    },
    "reader-pin-23b4a4c1": {
        "commit": "23b4a4c144900089d5bf3017d411fefa1ebc7887",
        "export.py": "17806f10198b7a8696d49be3d7daba5cfc416bc913e76924d49abe570909f318",
        "wire_recipes.py": "a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d",
        "grammar.py": "87e5b33b8e8c11c5f3e2b97c5e5055ecef5d83dd6ec2ae248df4564b454891e4",
    },
    "reader-pin-d5fab080": {
        "commit": "d5fab08085aa2551cfaa8a69d392cc5c262f7fb9",
        "export.py": "7bcc31dc597bdc44e9adecdf51dfcf75108cd838e25aeb7eddf7a53f3784c400",
        "wire_recipes.py": "a45c3115906b750027127ca682fa260ba5d554d4a6dc7ec29c6ace99df87295d",
        "grammar.py": "87e5b33b8e8c11c5f3e2b97c5e5055ecef5d83dd6ec2ae248df4564b454891e4",
    },
    "reader-pin-fd7b0af2": {
        "commit": "fd7b0af2d198846d243c71414a763b6dd2ebd17e",
        "export.py": "a57115e6fc1a7c2bb1c055c253d4db0e49727ced2e375a65141a571df0f94740",
        "wire_recipes.py": "b890b696518ec289a40fb8a240d166e942ae3b90d64250286cf7bae0976d4575",
        "grammar.py": "ef3c8ff706c045be27ea2015d1f56deee6cf96e8726019e11eb098c1b53c4058",
    },
    "unpinned-working-checkout-a9eb572e": {
        "commit": "a9eb572e1b90b17f716562192910681e65430fba",
        "export.py":
            "79e8b8f4301870c943b79bde4c411e59958a74cd6c2ce0a821efe4c1ea9c1c3b",
    },
}

#: The AUDITED ``grammar.py`` digests -- every byte-state a number here may be
#: derived through.  ``f2545274…`` is the bytes at the three frozen states in
#: :data:`TESSERA_SOURCE_STATES`.  ``9ae1f824…`` is the bytes at the pin, from
#: the v31 pin (Tessera ``79ddd4c60``) through the 2026-09-19 v32 re-pin
#: (``cc739a55``, where the bytes are unchanged): the delta is
#: behaviour-preserving -- memo plumbing on ``completion_widths`` /
#: ``completion_limit_from_elements`` (hit-checked against the stored rates,
#: inert when ``memo`` is ``None``), a ``_LEGAL_RANGE`` membership fast-path
#: in the rate refusal that returns the same verdict for the same ``(rate,
#: cap)``, and a message-variable rename that prints the same domain.  The
#: rate-range and whole-unit-quota refusals that set the domain endpoints
#: have not moved, so the roster is not a function of which audited state is
#: imported.  That is a derived fact, not an assumption: it is asserted
#: against the importable tree by the tests, and at the v32 pin the audit
#: walk re-derives the frozen counts through the new bytes -- that pass is
#: what makes the digest move a re-transcription rather than a
#: re-measurement.  A future pin whose ``grammar.py`` digest is NOT in this
#: set is a re-measurement, not a re-transcription.
TESSERA_GRAMMAR_DIGESTS = frozenset({
    "f2545274c8e03534d040c64fb4fd1a02085de7b5eb106f80e8fb31b05454fac8",
    "9ae1f824afd316950e2ea224df994a9048e90a616d78300a2baf054783786da4",
    "9f7b3d5be84802ce3f5ae3288b02a0e03ea230d40fa47946b136bf1b31e95606",
    "a63724def606fde4cd531c6525084598ae944011add8c147a2ff086a0a324f6a",
    "ba216df21824500f83cd347ec5da1c6eb112eaa67fd6bffc9c28d3121aebc0e8",
    "9bafb08dc651b8c7bef98e1f5a227b7d3995c00b86ea42f0860458bdc0c4b1d5",
    "87e5b33b8e8c11c5f3e2b97c5e5055ecef5d83dd6ec2ae248df4564b454891e4",
    "ef3c8ff706c045be27ea2015d1f56deee6cf96e8726019e11eb098c1b53c4058",
})

#: The states whose ``export.py`` bytes produce the same wire for the two
#: primary families. The window-width and wire-recipe rules are unchanged
#: across these audited states. The original study producer adds an MX
#: scale plane that neither primary WINDOW-over-CHANNEL family reaches.
#: So a number derived through either is derived through both, and this module
#: says so from the bytes rather than repeating the audit's prose.
#: At 2dbac191 the cap expression delegates to manifest.body_rate_cap,
#: whose WINDOW branch returns the same payload_bits; grammar.py and
#: wire_recipe are unchanged. The PB audit walk still rederives the counts.
#: At fca4c6ce0 the exporter extracts the same per-unit key set into a constant.
#: The WINDOW rules and grammar bytes stay unchanged.
TESSERA_EQUIVALENT_SOURCE_STATES = (
    "reader-pin-387eda36", "study-producer-d403cc5a", "reader-pin-cc739a55",
    "reader-pin-09d6559d", "reader-pin-f94929de", "reader-pin-38e96012",
    "reader-pin-a5f3b232", "reader-pin-b40c93cb",
    "reader-pin-2dbac191", "reader-pin-fca4c6ce0", "reader-pin-8bf496ab",
    "reader-pin-ea05d50e", "reader-pin-d983ef2d", "reader-pin-47c9d81b", "reader-pin-4313b26b",
    "reader-pin-d4cc5464", "reader-pin-23b4a4c1", "reader-pin-d5fab080", "reader-pin-fd7b0af2",
)


_file_digest = file_sha256hex


def tessera_source_state() -> dict[str, object]:
    """Which Tessera source state the importable package actually is.

    Reads the bytes of the ``tessera.export`` and ``tessera.grammar`` modules
    that ``import`` resolves to and matches them against
    :data:`TESSERA_SOURCE_STATES`.  An unrecognised state is reported as such
    rather than guessed at -- the caller then knows its numbers came from a
    state this module has never compared against the pins.
    """
    import inspect
    import tessera.export as _export
    import tessera.grammar as _grammar

    export_digest = _file_digest(_export.__file__)
    grammar_digest = _file_digest(_grammar.__file__)
    recipe_mod = inspect.getmodule(getattr(_export, "wire_recipe", None))
    wire_recipes_digest = (
        _file_digest(recipe_mod.__file__)
        if recipe_mod is not None and recipe_mod is not _export and getattr(recipe_mod, "__file__", None)
        else None
    )
    named = [
        name for name, state in TESSERA_SOURCE_STATES.items()
        if state["export.py"] == export_digest
        and state.get("wire_recipes.py") == wire_recipes_digest
        and state.get("grammar.py", grammar_digest) == grammar_digest
    ]
    state = named[0] if len(named) == 1 else None
    return {
        "schema": SCHEMA,
        "state": state,
        "is_a_pin": state in TESSERA_EQUIVALENT_SOURCE_STATES,
        "commit": (
            TESSERA_SOURCE_STATES[state]["commit"] if state else None
        ),
        "export_path": _export.__file__,
        "export_sha256": export_digest,
        "wire_recipes_sha256": wire_recipes_digest,
        "grammar_sha256": grammar_digest,
        "grammar_matches_every_state": grammar_digest in TESSERA_GRAMMAR_DIGESTS,
        "verdict": (
            f"deriving through {state} "
            + ("(a pin, and the two pins' wire is byte-identical for these "
               "families)" if state in TESSERA_EQUIVALENT_SOURCE_STATES
               else "-- NOT a pin: these numbers are derived through no pinned "
                    "state")
            if state else
            "UNRECOGNISED tessera source state: these numbers are derived "
            "through bytes this module has not compared against either pin"
        ),
    }


def live_pins() -> DomainPins:
    """Re-read every pin from the code and the installed package, right now.

    Nothing here is a literal typed in this file.  The two tracked pins are
    read from the modules that own them, and the producer digest is hashed off
    the ``runtime_contract.json`` inside the importable ``tessera``.
    """
    from .tessera_runtime_contract import (
        TESSERA_DEV_PIN_COMMIT,
        TESSERA_DEV_PIN_CONTRACT_SHA256,
    )
    from .tessera_serving_runtime_pin import (
        TESSERA_SERVING_RUNTIME_PINNED_COMMIT,
        TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256,
        TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT,
        TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256,
        TESSERA_SERVING_RUNTIME_PINNED_VERSION,
        installed_tessera_contract_sha256,
    )

    return DomainPins(
        reader_dev_pin_commit=TESSERA_DEV_PIN_COMMIT,
        reader_dev_pin_contract_sha256=TESSERA_DEV_PIN_CONTRACT_SHA256,
        serving_runtime_pinned_commit=TESSERA_SERVING_RUNTIME_PINNED_COMMIT,
        serving_runtime_pinned_version=TESSERA_SERVING_RUNTIME_PINNED_VERSION,
        serving_runtime_pinned_contract_sha256=(
            TESSERA_SERVING_RUNTIME_PINNED_CONTRACT_SHA256
        ),
        producer_installed_contract_sha256=installed_tessera_contract_sha256(),
        serving_runtime_pinned_producer_commit=(
            TESSERA_SERVING_RUNTIME_PINNED_PRODUCER_COMMIT
            if TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256 is not None
            else None
        ),
        serving_runtime_pinned_serving_source_sha256=(
            TESSERA_SERVING_RUNTIME_PINNED_SERVING_SOURCE_SHA256
        ),
    )


#: What :func:`live_pins` returned when :data:`AUDITED_RATE_COUNTS` was taken.
#: Every value was read from the code and the installed package at that moment,
#: not transcribed from prose; they are literals *here* only so that a later
#: run has something to diff against.
#:
#: **Re-taken 2026-09-12 for the v23 pin**, and the re-take is the reason the
#: audited counts did not have to be re-measured with it.  The pin moved
#: ``387eda36`` -> ``1c827abc`` (contract v22 -> v23, lane schema v9 -> v10).
#: The counts in :data:`AUDITED_RATE_COUNTS` are decided by two files, and both
#: were hashed at the new pin rather than assumed:
#:
#: * ``src/tessera/grammar.py`` is ``f2545274…`` at ``1c827abc`` -- the same
#:   bytes as at every state in :data:`TESSERA_SOURCE_STATES`, so the rate-range
#:   and whole-unit-quota refusals that set the domain endpoints have not moved.
#: * ``src/tessera/export.py`` is ``b1b04f26…`` at ``1c827abc``, which is
#:   BYTE-IDENTICAL to the frozen study producer ``d403cc5a`` already named in
#:   :data:`TESSERA_EQUIVALENT_SOURCE_STATES`.  So the new reader pin's wire
#:   bytes are a state this module had already audited as one answer for the
#:   primary families, and :func:`tessera_source_state` names it by that digest.
#:
#: What v23 changed is the ``platforms`` entry in the packaged contract's lane
#: table (#527), which no number here reads.  A pin move whose ``export.py`` or
#: ``grammar.py`` digest were NEW would land here as a re-measurement, not as a
#: re-transcription; this one is a re-transcription because the bytes say so.
#:
#: **Re-taken 2026-09-13 for the v24 pin, and it is a re-transcription for the
#: same reason.**  The pin moved ``1c827abc`` -> ``7dbbacbd`` (contract v23 ->
#: v24), and both deciding files were hashed at the new commit rather than
#: assumed:
#:
#: * ``src/tessera/grammar.py`` is ``f2545274…`` at ``7dbbacbd`` -- unchanged,
#:   so the rate-range and whole-unit-quota refusals that set the domain
#:   endpoints have not moved.
#: * ``src/tessera/export.py`` is ``b1b04f26…`` at ``7dbbacbd`` -- the same
#:   bytes as at ``1c827abc`` and as the frozen study producer ``d403cc5a``,
#:   so :func:`tessera_source_state` keeps naming an import at the current pin
#:   ``study-producer-d403cc5a`` and no new entry belongs in
#:   :data:`TESSERA_SOURCE_STATES`.
#:
#: What v24 changed is two cells on ``gfx1201`` and that platform's
#: ``serve_image``, which no number here reads: the legal domain is a fact
#: about the rate grammar and the wire recipe, not about which device serves
#: them.  :data:`AUDITED_RATE_COUNTS` therefore does not need re-measuring.
#:
#: **Re-taken 2026-09-15 for the v29 pin, and it is a re-transcription for the
#: same reason.**  The pin moved ``7dbbacbd`` -> ``4c384e60`` (contract v24 ->
#: v29, 88 commits), and both deciding files were hashed at the new commit:
#: ``src/tessera/grammar.py`` is still ``f2545274…`` and
#: ``src/tessera/export.py`` is still ``b1b04f26…``, so
#: :func:`tessera_source_state` keeps naming ``study-producer-d403cc5a`` and no
#: :data:`TESSERA_SOURCE_STATES` entry is added.  What v25-v29 changed -- a
#: quantiser table, a loader axis, format structure lists, two routed-MoE
#: cells and the tensor-parallel ceiling -- is serving scope, which no number
#: here reads.
#:
#: **Re-taken 2026-09-19 for the v32 pin, and for the first time the grammar
#: moved -- as a re-transcription carried by a test, not by prose.**  The pin
#: moved ``4c384e60`` -> ``cc739a55`` (Tessera master's merge of the #562
#: D2/D2b head stacked on #560's lineage, then #563's docs fix-forward;
#: contract v29 -> v32), and both deciding files were hashed at the final
#: union head (``e4a3a7d4`` was the pre-#562-merge intermediate; the pin's
#: own gated-landing note required repointing to the union before merge):
#:
#: * ``src/tessera/export.py`` moved to ``d9c89d92…`` at the union: #563's
#:   rework carries docstring corrections into the exporter, so the bytes
#:   are no longer the frozen study producer's ``b1b04f26…`` and state
#:   identity moves with them -- :func:`tessera_source_state` names an
#:   import at the current pin ``reader-pin-cc739a55``, the new
#:   :data:`TESSERA_SOURCE_STATES` entry this re-pin adds.  The edits are
#:   comments and docstrings only; every rate/grammar decision the domain
#:   reads is unchanged by them, which is why the entry is additive and
#:   ``study-producer-d403cc5a`` stays for the checkouts that still carry
#:   those bytes.
#: * ``src/tessera/grammar.py`` is NEW bytes relative to the v29 pin,
#:   ``9ae1f824…``, and UNCHANGED between ``e4a3a7d4`` and the union head:
#:   the inter-pin history added caller-owned memoisation to the completion
#:   and rate-schedule walks and an O(1) range-membership fast path whose
#:   acceptance predicate is spelled as keeping the ORIGINAL domain
#:   semantics exactly.  The rate-range and whole-unit-quota refusals that
#:   set this module's endpoints are therefore claimed unchanged
#:   BYTES-ASIDE, which is not this module's standard of proof -- so the
#:   standard is met the only way it can be:
#:   ``test_legal_rate_count_is_the_audited_count`` re-derives the frozen
#:   counts through the new grammar at the new pin, and its pass IS the
#:   re-transcription.  If that walk ever disagrees with
#:   :data:`AUDITED_RATE_COUNTS` under ``9ae1f824…``, this is a
#:   re-measurement, not a transcription, and the counts move by review.
#:
#: **Re-taken 2026-09-22 for the v34 pin, a re-transcription.**  The pin moved
#: ``cc739a55`` -> ``acf9eafa`` (contract v32 -> v34), and both deciding files
#: were hashed at the new commit: ``src/tessera/export.py`` is still
#: ``d9c89d92…`` and ``src/tessera/grammar.py`` is still ``9ae1f824…``, so
#: :func:`tessera_source_state` keeps naming ``reader-pin-cc739a55`` (state
#: identity is the ``export.py`` digest, and a second entry with the same
#: digest would make the match ambiguous) and no entry is added.  What v33
#: and v34 changed -- the per-image quantiser list and four dense cells --
#: is serving scope, which no number here reads.
#:
#: **Re-taken 2026-09-22 for ``07bfcc0e9``, still a re-transcription.**  The
#: pin moved ``acf9eafa`` -> ``07bfcc0e`` with the contract unchanged (v34,
#: ``d37c9448…``); ``export.py`` is still ``d9c89d92…`` and ``grammar.py``
#: still ``9ae1f824…`` at the new commit, so only the two commit fields move.
#:
#: **Re-taken 2026-09-26 for ``af7a86d43`` (contract v38), a re-transcription.**
#: The pin moved ``07bfcc0e`` -> ``af7a86d43`` (contract v34 -> v38,
#: ``04d5a20a…``).  ``export.py`` is still ``d9c89d92…`` and ``grammar.py``
#: still ``9ae1f824…`` at the new commit, so no source-state entry is added.
#: What v35-v38 changed -- a quantiser row, withdrawn and minted cells and
#: the family rows' attested rungs -- is serving scope, which no number here
#: reads.
#:
#: **Re-taken 2026-09-26 for ``09d6559d7`` (contract v38, unchanged), a
#: re-transcription with one additive source state.**  The pin moved
#: ``af7a86d43`` -> ``09d6559d7`` for the GLM MTP composed cached-unit cohort
#: (PrismaQuant #1413); the packaged contract is still ``04d5a20a…`` and
#: ``grammar.py`` is still ``9ae1f824…``.  ``export.py`` moved to
#: ``96fefc6a…``: the delta is confined to ``ActivationSource``, which now
#: also accepts a ``*.collection.references.json`` Hessian owner
#: (``REFERENCE_OWNER_TYPES``) wherever it accepted ``ReferenceHessians``.
#: ``_window_bits_for``, ``wire_recipe``, the WINDOW raw-cap expression and
#: the ``*_WINDOW_BITS`` constants are byte-identical, so the new
#: ``reader-pin-09d6559d`` state joins
#: :data:`TESSERA_EQUIVALENT_SOURCE_STATES` and no count moves:
#: ``test_legal_rate_count_is_the_audited_count`` re-derived the frozen
#: counts through the installed 09d bytes (PrismaBuild ``f12448eff0e5``).
#: **Re-taken 2026-09-27 for ``4c4ff1c2e`` (contract v39).** Admission
#: scopes move, not wire grammar. ``export.py`` remains ``96fefc6a…`` and
#: ``grammar.py`` remains ``9ae1f824…``: reuse the uniquely identified
#: ``reader-pin-09d6559d`` byte-state, not a duplicate digest entry. Legal
#: rate counts are unchanged; the reviewed admission answer is separate.
#: **Re-taken 2026-09-27 for ``f94929def`` (contract v39, unchanged), a
#: re-transcription with one additive source state.**  Tessera #663
#: (tessera#662) moved ``served_recipe(grid, q256, structure)`` into
#: ``export.py`` from the serving experiment and imported the structure names
#: from the new ``tessera.structure``, so ``export.py`` is now
#: ``4e2e8487…``.  ``_window_bits_for``, ``wire_recipe``, the WINDOW raw-cap
#: expression and the ``*_WINDOW_BITS`` constants are byte-identical, and
#: ``grammar.py`` is still ``9ae1f824…``, so ``reader-pin-f94929de`` joins
#: :data:`TESSERA_EQUIVALENT_SOURCE_STATES` and no count moves.  The served
#: recipe differs from ``wire_recipe`` only for a routed E2M1x2 stack below
#: the cap, which no ``PRIMARY_FAMILIES`` rung reaches.
#: **Re-taken 2026-09-27 for ``a3e83875d`` (contract v39, unchanged), a
#: re-transcription.**  Tessera #671 (tessera#670) adds the v3 catalog
#: extension to the rooted cached-unit reader only.  ``export.py`` remains
#: ``4e2e8487…`` and ``grammar.py`` remains ``9ae1f824…``: reuse the
#: uniquely identified ``reader-pin-f94929de`` byte-state, not a duplicate
#: digest entry.  No count moves (PQ #1524).
#: **Re-taken 2026-09-27 for ``20bf5346`` (contract v39, unchanged), a
#: re-transcription.**  Tessera #669 (tessera#668) changes ``encode.py`` and
#: docs only.  ``export.py`` remains ``4e2e8487…`` and ``grammar.py`` remains
#: ``9ae1f824…``: the ``reader-pin-f94929de`` byte-state still applies, and no
#: count moves (PQ #1527).
#: **Re-taken 2026-09-27 for ``db5b6e23`` (contract v40, additive), a
#: re-transcription with one additive source state.**  ``db5b6e23`` is the
#: merge of Tessera #675, whose tree equals the PR head ``43da1c39``.  #675
#: (tessera#599 step 2) moves PrismaQuant's record checks out of the rooted
#: cached-unit and Hessian reference readers; ``ActivationSource.from_capture``
#: gains a ``canonical_capture`` keyword it passes to those readers, and its
#: docstring says so, so ``export.py`` is now ``e54f3f1b…``.
#: ``_window_bits_for``, ``wire_recipe``, the WINDOW raw-cap expression and the
#: ``*_WINDOW_BITS`` constants are byte-identical, and ``grammar.py`` is still
#: ``9ae1f824…``, so ``reader-pin-db5b6e23`` joins
#: :data:`TESSERA_EQUIVALENT_SOURCE_STATES` and no count moves (PQ #1537).
#: **Re-taken 2026-09-28 for ``38e96012`` (contract v42), a rename of that
#: byte-state.**  Tessera #678 (v41, optional serving-code fields on a cell),
#: #685 (v42, the fused routed window MoE lane) and #684/#686 (suite source
#: verifier, docs) leave ``export.py`` at ``e54f3f1b…`` and ``grammar.py`` at
#: ``9ae1f824…``, so ``reader-pin-db5b6e23`` is renamed
#: ``reader-pin-38e96012`` and no count moves (PQ #1274).
#: **Re-taken 2026-09-28 for ``a5f3b232cb`` (contract v44), a new entry.**
#: Tessera #693 (v43, the fused dense second launch) and #691 (v44, the
#: supported exporter move) move ``export.py`` by one docstring line only
#: (``e54f3f1b…`` -> ``427a8f97…``); ``_window_bits_for``, ``wire_recipe``,
#: the WINDOW constants and ``grammar.py`` (``9ae1f824…``) are byte-identical,
#: so ``reader-pin-a5f3b232`` joins the equivalent states and no count moves
#: (PQ #1616).
#: **Re-taken 2026-09-29 for ``a21d74d89b`` (contract v45), a new entry.**
#: Tessera #709 (the seal-header fold) moves ``export.py`` inside
#: ``ActivationSource`` only: the Hessian capture digest's header now comes
#: from ``hessian_capture.v1_seal_header`` instead of an inline
#: ``json.dumps`` (``427a8f97…`` -> ``2127e82b…``). #701 (v45) does not touch
#: it. ``_window_bits_for``, ``wire_recipe``, the WINDOW constants and
#: ``grammar.py`` (``9ae1f824…``) are byte-identical, so
#: ``reader-pin-a21d74d8`` joins the equivalent states and no count moves
#: (PQ #1702).
#: **Re-pinned 2026-09-29 for ``83460680ed`` (contract v45), a rename of that
#: byte-state.**  Tessera #725 (tessera#724, the window intake repacks in place
#: into the loader's scratch) leaves ``export.py`` at ``2127e82b…`` and
#: ``grammar.py`` at ``9ae1f824…``, so ``reader-pin-a21d74d8`` is renamed
#: ``reader-pin-83460680`` and no count moves (PQ #1719).
#: **Re-pinned 2026-09-29 for ``b40c93cb73`` (contract v45), a rename of that
#: byte-state.**  Tessera #730 (tessera#729, the routed loader keeps the
#: row-cut start state in the permuted column order) leaves ``export.py`` at
#: ``2127e82b…`` and ``grammar.py`` at ``9ae1f824…``, so
#: ``reader-pin-83460680`` is renamed ``reader-pin-b40c93cb`` and no count
#: moves (PQ #1739).
#: Re-taken 2026-10-05 for public 2dbac191 / v56 (PQ #2262). The source
#: audit is the exact exporter/grammar crossing, not private 608bb equality.
#: Re-taken 2026-10-07 for fca4c6ce0 / v60 (PQ #2426).
#: The historical study producer and measured values stay unchanged.
#: Re-taken 2026-10-16 for the aaa417003f public API delivery. The v60
#: contract, export.py fingerprint and grammar.py fingerprint are unchanged;
#: the existing source-state match and audited rate counts remain authoritative.
#: Re-taken 2026-11-16 for 8bf496ab / v68 in Flux, PQ #3677.
#: The full rate walk retains E4M3 1793 and BF16 3841 legal rates, with no holes.
#: BF16 table widths still change at R3585 and R3841. Grammar bytes are unchanged.
#: The exporter changes E2M1 serving bytes; primary E4M3/BF16 recipes stay unchanged.
#: Contract v69 keeps the v68 exporter and grammar byte state, PQ #3720.
#: Re-taken 2026-12-03 for ea05d50e / v75 in Flux (#5602): grammar.py removes
#: TYPE_CHECKING and renames one docstring symbol with zero logic change;
#: export.py extracts wire_recipes/activation_source/linear_encoding while
#: preserving all primary E4M3/BF16 legal counts (1793 / 3841) and BF16 table
#: transitions ((256, 14), (3585, 15), (3841, 16)).
#: At 130ae767 the exporter, wire recipes, and grammar match reader-pin-ea05d50e.
#: At v83 the grammar caches schedules and groups equal column rates.
#: At v86 (d4cc54645c) grammar.py adds importance_rate_schedule and require_span_rates;
#: export.py, wire_recipes.py, and all primary legal-rate counts are unchanged.
#: At v87 require_span_rates refuses boolean and noninteger rates.
#: At v88 (23b4a4c144) export.py, wire_recipes.py, and grammar.py match v87 (e9e959e0);
#: includes T#2906/#2949 multi-class E2M1x2 arity=2, T#2909 hout_diag, T#2910 routing-weighted MoE Hessians,
#: T#2948 Kronecker-Fisher column score hdiag, and 16 Qwen4 v88 cells (incl. full-band E4M3 T1 256..2048).
#: At 8c6fa26cd7fe contract v88, wire_recipes.py, and grammar.py are unchanged; export.py adds
#: destination/name validation (e4f8cb92f), and export_serving.py adds #2977 (hout_diags partition options),
#: #2905/#2959 cached embedding/blob prefetch, and #3003/#3004 export speedups.
#: At d5fab08085aa (v89), export.py, wire_recipes.py and grammar.py match the bytes at 8c6fa26cd7fe.
#: At fd7b0af2d198 (v89), grammar.py only adds the window_source names and validators. wire_recipes.py
#: and export.py add the E4M3 MX wire only for an explicit scale_group_k or explicit scale_plane=MX with a valid group, so default recipes stay unchanged.
FROZEN_PINS = DomainPins(
    reader_dev_pin_commit="fd7b0af2d198846d243c71414a763b6dd2ebd17e",
    reader_dev_pin_contract_sha256=(
        "30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef"
    ),
    serving_runtime_pinned_commit="fd7b0af2d198846d243c71414a763b6dd2ebd17e",
    serving_runtime_pinned_version="1.89.0",
    serving_runtime_pinned_contract_sha256=(
        "30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef"
    ),
    producer_installed_contract_sha256=(
        "30ffb63da2cd8daaf5a7c3484c09723061a8ffdea28c8be2d3fbaeb87707acef"
    ),
)


def pin_drift(
    frozen: DomainPins = FROZEN_PINS, live: "DomainPins | None" = None,
) -> dict[str, object]:
    """Field-by-field difference between the frozen and the live pins.

    Returns a report, never a refusal: the caller decides whether a drifted pin
    is a reason to stop.  What the report guarantees is that a drifted run
    cannot be mistaken for the frozen one -- ``matches`` is False and
    ``differences`` names every field with both values.
    """
    observed = live_pins() if live is None else live
    frozen_fields = frozen.as_dict()
    live_fields = observed.as_dict()
    differences = {
        name: {"frozen": frozen_fields.get(name), "live": live_fields.get(name)}
        for name in dict.fromkeys((*frozen_fields, *live_fields))
        if frozen_fields.get(name) != live_fields.get(name)
    }
    return {
        "schema": SCHEMA,
        "matches": not differences,
        "frozen": frozen_fields,
        "live": live_fields,
        "differences": differences,
        "spec_named_study_producer": SPEC_NAMED_STUDY_PRODUCER,
        "verdict": (
            "frozen pins match the pins the code reads"
            if not differences else
            "PIN DRIFT: the inventory was frozen under different pins; "
            f"{len(differences)} field(s) differ -- "
            + ", ".join(sorted(differences))
        ),
    }


# ---------------------------------------------------------------------------
# The five support facts
# ---------------------------------------------------------------------------

FACT_PRODUCER_LEGAL = "producer_legal"
FACT_READER_SUPPORTED = "reader_supported"
FACT_IMPLEMENTED_ROUTE = "implemented_route"
FACT_NATIVE_QUALIFICATION = "native_qualification"
FACT_EXPORT_AND_SERVED_VALIDATION = "export_and_served_validation"

#: The five names, in the order section 2.1 lists them.  Exported so a consumer
#: can assert there are five and that it handles all of them.
SUPPORT_FACT_NAMES = (
    FACT_PRODUCER_LEGAL,
    FACT_READER_SUPPORTED,
    FACT_IMPLEMENTED_ROUTE,
    FACT_NATIVE_QUALIFICATION,
    FACT_EXPORT_AND_SERVED_VALIDATION,
)


@dataclass(frozen=True, slots=True)
class SupportFact:
    """One of the five facts: a value, the table that answered, and why.

    ``source`` names the table, never this module.  ``detail`` explains and is
    never read as a value (principle 14).
    """

    name: str
    value: bool
    source: str
    detail: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name, "value": self.value,
            "source": self.source, "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class SupportFacts:
    """Five independent facts about one candidate.  **Never one Boolean.**

    There is deliberately no ``supported`` property and no ``all()`` helper.
    Collapsing these is the failure the spec names: a candidate can be
    producer-legal and reader-unsupported, or reader-supported and natively
    unqualified, and the ledger has to be able to say so.
    """

    producer_legal: SupportFact
    reader_supported: SupportFact
    implemented_route: SupportFact
    native_qualification: SupportFact
    export_and_served_validation: SupportFact

    def facts(self) -> tuple[SupportFact, ...]:
        return (
            self.producer_legal, self.reader_supported,
            self.implemented_route, self.native_qualification,
            self.export_and_served_validation,
        )

    def disagree(self) -> bool:
        """Do the five facts not all carry the same value?"""
        values = {fact.value for fact in self.facts()}
        return len(values) > 1

    def as_dict(self) -> dict[str, object]:
        return {fact.name: fact.as_dict() for fact in self.facts()}


# ---------------------------------------------------------------------------
# Serving scopes, derived from the contract's own cells
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class AttestedCell:
    """One native-qualification cell, exactly as the pinned contract wrote it.

    Its ``serving_context`` is built from the cell's own platform, structure,
    runtime image, execution mode and the residency its ``requires_serve_flags``
    names -- never from a default this module chose.  The routed-MoE cells run
    on a *different* runtime image than the dense ones, and asking with the
    contract's ``default_serve_image`` reports them unattested; deriving the
    scope from the cell is what keeps that from reading as an absence.
    """

    cell_id: str
    family: str
    rate_q256: int
    structure: str
    platform: str
    regime: str
    residency: str
    runtime_image: str
    execution_mode: str
    route_status: str
    requires_serve_flags: tuple[str, ...]
    activation_contract: str
    evidence_grade: str
    evidence_artifact_id: "str | None"
    smoke_status: str

    def serving_context(self):
        from .lane_eligibility import ServingContext

        return ServingContext(
            platform=self.platform, structure=self.structure,
            residency=self.residency, runtime_image=self.runtime_image,
            execution_mode=self.execution_mode,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell_id, "family": self.family,
            "rate_q256": self.rate_q256, "structure": self.structure,
            "platform": self.platform, "regime": self.regime,
            "residency": self.residency, "runtime_image": self.runtime_image,
            "execution_mode": self.execution_mode,
            "route_status": self.route_status,
            "requires_serve_flags": list(self.requires_serve_flags),
            "activation_contract": self.activation_contract,
            "evidence_grade": self.evidence_grade,
            "evidence_artifact_id": self.evidence_artifact_id,
            "smoke_status": self.smoke_status,
        }


_RESIDENCY_FLAG = "TESSERA_SERVE_MODE="


def _residencies_from_flags(flags: Sequence[str]) -> tuple[str, ...]:
    """The residency modes a cell's ``requires_serve_flags`` names.

    ``TESSERA_SERVE_MODE=resident|streamed`` is the contract's own spelling for
    a cell that serves under either, so the ``|`` split is the table's grammar
    and not a convenience here.
    """
    for flag in flags:
        if flag.startswith(_RESIDENCY_FLAG):
            value = flag[len(_RESIDENCY_FLAG):]
            return tuple(part for part in value.split("|") if part)
    return ()


_DEFAULT_PACKAGED_CONTRACT_PAYLOAD = packaged_contract_payload


def _parse_attested_cells(data: Mapping[str, object]) -> tuple[AttestedCell, ...]:
    from .lane_eligibility import eligibility_table_from_contract

    table = eligibility_table_from_contract(
        data, version="", commit="", sha256="", path="runtime_contract")
    covered = {c.id: c.covered_rates for c in table.cells}
    rows: list[AttestedCell] = []
    for cell in (data.get("lane_eligibility") or {}).get("cells", ()):
        runtime = cell.get("runtime") or {}
        image = runtime.get("image")
        if not image:
            continue
        flags = tuple(cell.get("requires_serve_flags") or ())
        residencies = _residencies_from_flags(flags)
        modes = tuple(str(mode) for mode in (runtime.get("execution_modes") or ()))
        if not residencies or not modes:
            continue
        cell_id = str(cell.get("id"))
        family = str(cell.get("family"))
        structure = str(cell.get("structure"))
        platform = str(cell.get("platform"))
        regime = str(cell.get("regime"))
        runtime_image = str(image)
        route_status = str(cell.get("route_status"))
        activation_contract = str(cell.get("activation_contract"))
        evidence = cell.get("evidence") or {}
        evidence_grade = str(evidence.get("grade"))
        artifact = evidence.get("artifact")
        evidence_artifact_id = (
            None if not isinstance(artifact, Mapping) else str(artifact.get("id"))
        )
        smoke_status = str((evidence.get("smoke") or {}).get("status"))
        for rate in covered[str(cell["id"])]:
            rate_q256 = int(rate)
            for residency in residencies:
                for mode in modes:
                    rows.append(AttestedCell(
                        cell_id=cell_id,
                        family=family,
                        rate_q256=rate_q256,
                        structure=structure,
                        platform=platform,
                        regime=regime,
                        residency=residency,
                        runtime_image=runtime_image,
                        execution_mode=mode,
                        route_status=route_status,
                        requires_serve_flags=flags,
                        activation_contract=activation_contract,
                        evidence_grade=evidence_grade,
                        evidence_artifact_id=evidence_artifact_id,
                        smoke_status=smoke_status,
                    ))
    return tuple(rows)


@lru_cache(maxsize=4)
def _attested_cells_for_raw(raw: bytes) -> tuple[AttestedCell, ...]:
    return _parse_attested_cells(json.loads(raw.decode("utf-8")))


def attested_cells(payload: "Mapping[str, object] | None" = None
                   ) -> tuple[AttestedCell, ...]:
    """Every native-qualification cell the pinned contract publishes.

    One row per ``(cell, rate, residency)`` the cell names, because a cell that
    serves under two residency modes is two distinct serving scopes and
    flattening them would lose the serve flag one of them needs.
    """
    if payload is None and packaged_contract_payload is _DEFAULT_PACKAGED_CONTRACT_PAYLOAD:
        from importlib.resources import as_file
        from . import tessera_runtime_contract as _runtime_contract

        with as_file(_runtime_contract.contract_path()) as path:
            raw = path.read_bytes()
        return _attested_cells_for_raw(raw)
    data = packaged_contract_payload() if payload is None else payload
    return _parse_attested_cells(data)


def native_qualification_set(payload: "Mapping[str, object] | None" = None
                             ) -> frozenset[tuple[str, int, str]]:
    """The ``(family, rate_q256, structure)`` triples a runtime qualifies.

    Confirmed against the seam rather than read off the JSON alone:
    ``tessera_menu``'s route admission is asked with each cell's own derived
    serving context, and a triple enters only when that seam calls it attested.
    A cell whose scope the seam refuses is therefore absent here, which is the
    fail-closed direction.
    """
    return _native_qualification_set(attested_cells(payload))


def _native_qualification_set(cells: Sequence[AttestedCell]) -> frozenset[tuple[str, int, str]]:
    from .activation_operators import candidate_format
    from .tessera_menu import _admission_runtime, _route_admission

    if not cells:
        return frozenset()
    try:
        runtime = _admission_runtime()
    except Exception:
        return frozenset()

    triples: set[tuple[str, int, str]] = set()
    seen: set[tuple[str, object]] = set()
    contexts: dict[tuple[str, str, str, str, str], object] = {}
    source_cache: list[str | None] = []
    pin_ok: list[bool] = []
    for cell in cells:
        key = (cell.family, cell.rate_q256, cell.structure)
        if key in triples:
            continue
        try:
            name = candidate_format(f"{cell.family}_R{cell.rate_q256}", cell.activation_contract)
            ctx_key = (
                cell.platform, cell.structure, cell.residency,
                cell.runtime_image, cell.execution_mode,
            )
            context = contexts.get(ctx_key)
            if context is None:
                context = cell.serving_context()
                contexts[ctx_key] = context
            query = (name, context)
            if query in seen:
                continue
            seen.add(query)
            admission = _route_admission(
                name, runtime, serving_context=context,
                _serving_source_cache=source_cache, _pin_ok=pin_ok)
        except Exception:
            continue
        if admission.attested:
            triples.add(key)
    return frozenset(triples)


# ---------------------------------------------------------------------------
# Bytes
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ByteAccount:
    """Exact serialized bytes of one candidate at one shape, by component.

    Every field comes from ``tessera_footprint.tessera_tensor_payload_breakdown``
    -- the accountant the exporter's own bytes are priced through -- so a
    number here is a number the wire writes.  ``R/256`` is **not** the
    bits-per-parameter: at ``TESSERA_BF16_K1_R1792`` on a ``(2048, 4096)``
    Linear the body alone is 7.0 bits/weight and the unit still pays a
    32,768-byte window table and a 4,096-byte channel plane on top.

    The four component fields sum to :attr:`total_bytes` exactly; the test
    recomputes that sum from the components rather than reading the total.
    """

    family: str
    rate_q256: int
    rows: int
    columns: int
    body_kind: str
    scale_plane: str
    table_width_bits: int
    #: The schedule's body bits, already in bytes: the payload planes the
    #: Bresenham schedule writes for every weight.
    body_bytes: int
    #: The WINDOW body's inline table (``2**L`` grid codes), or the TCQ body's
    #: ALPHABET plane.
    table_bytes: int
    #: A TCQ body's DESCENDANT plane.  Zero on a WINDOW body, which has no
    #: forest.
    descendant_bytes: int
    #: The scale plane: one fp16 per output row on CHANNEL, a block plane
    #: otherwise.
    scale_bytes: int
    #: Padding and alignment the tight layout still charges, and any sidecar
    #: header.  Zero at ``layout="tight"`` with no sidecar; carried as its own
    #: field so it can never be silently folded into another component.
    alignment_and_header_bytes: int
    total_bytes: int
    exact_bits_per_weight: Fraction

    def components(self) -> dict[str, int]:
        return {
            "body_bytes": self.body_bytes,
            "table_bytes": self.table_bytes,
            "descendant_bytes": self.descendant_bytes,
            "scale_bytes": self.scale_bytes,
            "alignment_and_header_bytes": self.alignment_and_header_bytes,
        }

    def as_dict(self) -> dict[str, object]:
        payload = {
            "family": self.family, "rate_q256": self.rate_q256,
            "rows": self.rows, "columns": self.columns,
            "body_kind": self.body_kind, "scale_plane": self.scale_plane,
            "table_width_bits": self.table_width_bits,
            "total_bytes": self.total_bytes,
            "exact_bits_per_weight": str(self.exact_bits_per_weight),
        }
        payload.update(self.components())
        return payload


def byte_account(
    family: "str | TesseraFamily", rate_q256: int, shape: Sequence[int],
    *, structure: "str | None" = None, scale_group_k: int | None = None,
) -> ByteAccount:
    """Price the serialized components of one candidate at one shape.

    ``structure`` selects the served recipe. The footprint supplies the default
    layout and its container cost. For a different LUT group size, replace
    the scale plane bytes and keep the footprint's container cost.
    """
    from .tessera_footprint import tessera_tensor_payload_breakdown

    from .tessera_formats import pricing_family

    spec, scale_group_k = pricing_family(family, rate_q256, scale_group_k)
    payload = tessera_tensor_payload_breakdown(
        shape, family=spec.name, body_rate_q256=int(rate_q256),
        structure=structure,
    )
    rows, columns = shape
    table = int(payload["alphabet_bytes"])
    descendant = int(payload["descendant_bytes"])
    # The sidecar header and the container side bytes (manifest, container
    # header, fused framing, #1609) are both bytes the unit carries beside its
    # plane region; the account labels them together.
    header = (
        int(payload["sidecar_header_bytes"])
        + int(payload.get("container_side_bytes", 0))
    )
    total = int(payload["total_bytes"])
    # The scale plane is the only remaining per-unit charge, and the body is
    # what is left.  Deriving the pair by subtraction rather than by a second
    # formula is deliberate: the total is the exporter's, and any component
    # this module invented could disagree with it.
    plane = str(payload["scale_contract"])
    scale = _scale_plane_bytes(plane, rows, columns)
    body = total - table - descendant - header - scale
    if body < 0:
        raise TesseraFormatError(
            f"{spec.name}_R{rate_q256} at {(rows, columns)}: component sum "
            f"{table + descendant + header + scale} exceeds the exporter's "
            f"total {total}; the plane labelling is wrong, not the total"
        )
    if spec.name == "TESSERA_E4M3_K1" and scale_group_k is not None:
        plane = "mx"
        new_scale = mx_scale_bytes(rows, columns, scale_group_k)
        total += new_scale - scale
        scale = new_scale
    elif plane == "lut16" and scale_group_k not in (None, 16):
        new_scale = lut_scale_bytes(rows, columns, scale_group_k)
        total += new_scale - scale
        scale = new_scale
    return ByteAccount(
        family=spec.name, rate_q256=int(rate_q256), rows=rows, columns=columns,
        body_kind=str(payload["body_kind"]),
        scale_plane=plane,
        table_width_bits=int(payload["window_bits"]),
        body_bytes=body, table_bytes=table, descendant_bytes=descendant,
        scale_bytes=scale, alignment_and_header_bytes=header,
        total_bytes=total,
        exact_bits_per_weight=Fraction(total * 8, rows * columns),
    )


def _scale_plane_bytes(plane: str, rows: int, columns: int) -> int:
    """Split out the CHANNEL and LUT planes from the default footprint."""
    if plane == "channel":
        return 2 * rows
    if plane == "lut16":
        return lut_scale_bytes(rows, columns)
    return 0


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

#: Every BF16 rung decodes to a plain BF16 tile, and none of them is a copy of
#: the source bytes.  The flag travels on the candidate so no consumer has to
#: infer it from ``terminal_format``.
FLAG_NOT_SOURCE_BF16_PASSTHROUGH = "NOT_SOURCE_BF16_PASSTHROUGH"
#: The rung sits at the top of its family's domain.  Carried separately from
#: the passthrough flag because the two say different things.
FLAG_DOMAIN_ENDPOINT = "DOMAIN_ENDPOINT"
#: The rung's table is wider than the family's 14-bit default.
FLAG_WIDENED_TABLE = "WIDENED_TABLE"


@dataclass(frozen=True, slots=True)
class RateCandidate:
    """One ``(family, rate)`` of the legal domain, with its support ledger."""

    family: str
    rate_q256: int
    format_name: str
    #: The body and scale plane the exporter writes at THIS rung, resolved per
    #: rung because the recipe may legally vary with it.
    body_kind: str
    scale_plane: str
    #: ``window_bits`` -- the inline table's width.  14 by default, widened by
    #: the producer to the schedule's rate where that is larger.
    table_width_bits: int
    #: What a decoded tile materialises as.  ``BF16`` here means "decodes to a
    #: plain BF16 tile", which is a statement about the *output* of the window
    #: body and is NOT source-byte passthrough.
    terminal_format: "str | None"
    #: The wire's own description: a WINDOW body over a CHANNEL scale plane
    #: with an inline ALPHABET table.
    representation: str
    #: Always False, and always present so nothing has to infer its absence.
    source_bf16_passthrough: bool
    #: Why it is False, in one sentence, for the report to quote.
    passthrough_note: str
    activation_contract: str
    flags: tuple[str, ...]
    support: SupportFacts
    #: The structure this ledger row was resolved for.  ``native_qualification``
    #: is a joint fact of the rate AND the structure, so a row without one
    #: would be answering a question nobody asked.
    structure: str

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family, "rate_q256": self.rate_q256,
            "format_name": self.format_name, "structure": self.structure,
            "body_kind": self.body_kind, "scale_plane": self.scale_plane,
            "table_width_bits": self.table_width_bits,
            "terminal_format": self.terminal_format,
            "representation": self.representation,
            "source_bf16_passthrough": self.source_bf16_passthrough,
            "passthrough_note": self.passthrough_note,
            "activation_contract": self.activation_contract,
            "flags": list(self.flags),
            "support": self.support.as_dict(),
        }


def table_width_bits(family: "str | TesseraFamily", rate_q256: int) -> int:
    """The inline table's width at this rung, from the producer's own recipe.

    No lookup table of transition points: ``tessera.export.wire_recipe`` is
    asked per rung and reports the width it will hand the encoder.  The BF16
    transitions at 3585 and 3841 are therefore *observed* here, not restated --
    which is what makes the boundary-witness tests confirm a derivation.
    """
    spec = get_tessera_family(family)
    return int(tessera_wire_recipe(spec, int(rate_q256)).window_bits)


def table_width_transitions(family: "str | TesseraFamily") -> tuple[tuple[int, int], ...]:
    """Every rate at which :func:`table_width_bits` changes, and its new width.

    The first entry is always the domain's lower endpoint with its width, so
    the sequence describes the whole domain rather than only its steps.
    """
    spec = get_tessera_family(family)
    lo, hi = family_q256_bounds(spec)
    transitions: list[tuple[int, int]] = []
    previous: "int | None" = None
    for rate in range(lo, hi + 1):
        width = table_width_bits(spec, rate)
        if width != previous:
            transitions.append((rate, width))
            previous = width
    return tuple(transitions)


def _body_kind_name(recipe) -> str:
    """``"window"`` or ``"tcq"``, through Tessera's own enum.

    ``WireRecipe.body`` is not guaranteed to arrive as an enum member -- the
    export seam builds recipes from raw config values -- so it is normalised
    the way every other reader in the tree does it, through ``BodyKind(...)``.
    Formatting the attribute with ``str()`` reads ``2`` on a plain int and
    produced a "TCQ body over a 2 scale plane" label for a WINDOW rung.
    """
    from tessera.manifest import BodyKind

    return BodyKind(recipe.body).name.lower()


def schedule_signature(
    family: "str | TesseraFamily",
    rate_q256: int,
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
) -> tuple:
    """Everything the canonical resolver decides about one rung.

    The wire recipe -- body, span, scale plane, table width -- **and** the set
    of distinct per-column rates Tessera's own Bresenham scheduler lays down at
    each shape.  The second half is what makes a 256-multiple a transition: at
    ``R = 256k`` over a column count divisible by 256 the schedule is uniform
    at rate ``k``, and at ``R = 256k + 1`` it becomes the mixed ``{k, k+1}``
    walk.  That is a different schedule, not a rounding of the same one, and a
    screen that treated the two as one regime would be interpolating across it.
    """
    spec = get_tessera_family(family)
    rate = int(rate_q256)
    recipe = tessera_wire_recipe(spec, rate)
    per_shape = []
    for shape in shapes:
        columns = int(shape[1])
        per_shape.append((
            columns,
            spec.column_schedule_rates(rate, columns, recipe=recipe),
        ))
    return (
        _body_kind_name(recipe), int(recipe.span),
        scale_plane_name(recipe.scale_plane),
        int(recipe.window_bits), tuple(per_shape),
    )


def resolver_transitions(
    family: "str | TesseraFamily",
    rates: "Sequence[int] | None" = None,
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
) -> tuple[int, ...]:
    """Every legal rate at which the resolver's answer changes.

    **A transition names the FIRST rate of the NEW regime.**  ``ceil(3585/256)``
    is 15 and ``3584/256`` is exactly 14, so the width changes at 3585 and 3584
    still belongs to the old regime; the same reading makes ``256k`` -- where
    the schedule becomes uniform -- the transition rather than ``256k - 1``.

    The domain's first rate is not a transition: nothing precedes it.  Section
    5.3's mandatory set gets it from the domain ends instead.

    At the GLM widths this returns every 256-multiple above the lower endpoint
    and every ``256k + 1``, and the two table-width transitions are a subset of
    the second group (3585 = 14*256+1, 3841 = 15*256+1).
    """
    spec = get_tessera_family(family)
    walk = tuple(rates) if rates is not None else legal_rates(spec, shapes)[0]
    transitions: list[int] = []
    previous = None
    for rate in walk:
        signature = schedule_signature(spec, rate, shapes)
        if previous is not None and signature != previous:
            transitions.append(rate)
        previous = signature
    return tuple(transitions)


#: The narrow object work package A hands work package C — one class, defined
#: in C (:class:`prismaquant.quality_prefill_population.RateDomain`) and
#: imported here. A owns the derivation below; C owns the type, because C has
#: no Tessera dependency and this module has one at import time, so a shared
#: definition can only live on C's side. Its refusals — empty, unsorted or
#: duplicated rates, a transition outside the domain, a non-tuple field — are
#: C's and raise ``PopulationSelectionError``; this module previously raised
#: :class:`~prismaquant.tessera_formats.TesseraFormatError` for the first
#: three, and nothing in the tree guarded those constructions with it.
RateDomain = _RateDomain


def legal_rate_domain(
    family: str,
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
) -> RateDomain:
    """The provider work package C consumes: family name in, domain out.

    ``Callable[[str], RateDomain]``.  Bind ``shapes`` with ``functools.partial``
    to ask about a different model's widths; the default is GLM-5.3-Flash.
    """
    spec = get_tessera_family(family)
    rates, holes = legal_rates(spec, shapes)
    if holes:
        raise TesseraFormatError(
            f"{spec.name}: {len(holes)} rate(s) inside the producer's own "
            f"bounds are refused at these shapes ({sorted(holes)[:5]}); the "
            "domain is reported with the holes, never silently clamped"
        )
    return RateDomain(
        family=spec.name, rates=rates,
        transition_rates=resolver_transitions(spec, rates, shapes),
    )


def rate_domain_payload(
    family: str,
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
) -> dict[str, object]:
    """:func:`legal_rate_domain` as plain data, for ``RateDomain(**payload)``."""
    domain = legal_rate_domain(family, shapes)
    return {
        "family": domain.family, "rates": domain.rates,
        "transition_rates": domain.transition_rates,
    }


def legal_rates(
    family: "str | TesseraFamily",
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
) -> tuple[tuple[int, ...], dict[int, tuple[str, ...]]]:
    """``(rates legal at EVERY shape, {rate: refusals})``.

    The domain is the producer's ``family_q256_bounds`` walked against
    ``tessera_menu.tessera_shape_legal`` at each shape.  A rate that any shape
    refuses is excluded from the first value and its reasons are recorded in
    the second -- a *hole*, which the spec asks to be reported rather than
    smoothed.  At the GLM widths there are none, because every column count is
    divisible by 256 and the arity is one, so the exact-quota grammar closes on
    every integer q256.
    """
    spec = get_tessera_family(family)
    lo, hi = family_q256_bounds(spec)
    legal: list[int] = []
    holes: dict[int, tuple[str, ...]] = {}
    for rate in range(lo, hi + 1):
        refusals = _shape_refusals(spec, rate, shapes)
        if refusals:
            holes[rate] = refusals
        else:
            legal.append(rate)
    return tuple(legal), holes


def _shape_refusals(spec, rate, shapes) -> tuple[str, ...]:
    from .tessera_menu import tessera_shape_legal

    refusals = []
    for shape in shapes:
        dims = tuple(shape)
        ok, reason = tessera_shape_legal(spec, rate, dims)
        if not ok:
            refusals.append(f"{dims}: {reason}")
    return tuple(refusals)


def _reader_range(family: str, payload=None) -> "tuple[int, int] | None":
    payload = packaged_contract_payload() if payload is None else payload
    for row in payload.get("formats") or ():
        if row.get("family") == family:
            span = row.get("reader_rate_range_q256")
            if span:
                return (int(span[0]), int(span[1]))
    return None


def support_facts(
    family: "str | TesseraFamily",
    rate_q256: int,
    structure: str,
    *,
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
    native_set: "frozenset[tuple[str, int, str]] | None" = None,
    cells: "Sequence[AttestedCell] | None" = None,
    artifact_scope: str = ARTIFACT_SCOPE,
) -> SupportFacts:
    """Read the five independent facts for one candidate."""
    spec = get_tessera_family(family)
    rate = int(rate_q256)
    pins = live_pins()
    bounds = family_q256_bounds(spec)
    refusals = _shape_refusals(spec, rate, shapes) if bounds[0] <= rate <= bounds[1] else ()
    span = _reader_range(spec.name)
    rows = attested_cells() if cells is None else cells
    key = (spec.name, rate, structure)
    matching = tuple(cell for cell in rows
                     if (cell.family, cell.rate_q256, cell.structure) == key)
    if native_set is None:
        native_set = _native_qualification_set(
            matching if cells is None else tuple(
                cell for cell in attested_cells()
                if (cell.family, cell.rate_q256, cell.structure) == key))
    return _support_facts(
        spec, rate, structure, pins=pins, bounds=bounds, refusals=refusals,
        span=span, qualified=key in native_set, matching=matching,
        artifact_scope=artifact_scope)


def _support_facts(spec, rate, structure, *, pins, bounds, refusals, span,
                   qualified, matching, artifact_scope) -> SupportFacts:
    from .tessera_formats import tessera_serving_route

    lo, hi = bounds
    in_bounds = lo <= rate <= hi
    producer = SupportFact(
        name=FACT_PRODUCER_LEGAL,
        value=bool(in_bounds and not refusals),
        source=(
            "tessera.grammar via tessera_formats.family_q256_bounds + "
            f"tessera_menu.tessera_shape_legal @ contract "
            f"{pins.producer_installed_contract_sha256[:12]}"
        ),
        detail=(
            f"domain [{lo}, {hi}]" if in_bounds and not refusals
            else f"outside [{lo}, {hi}]" if not in_bounds
            else "; ".join(refusals)
        ),
    )

    reader = SupportFact(
        name=FACT_READER_SUPPORTED,
        value=bool(span is not None and span[0] <= rate <= span[1]),
        source=(
            "tessera runtime_contract.json formats[].reader_rate_range_q256 @ "
            f"{pins.serving_runtime_pinned_contract_sha256[:12]}"
        ),
        detail=(
            "the pinned contract publishes no reader range for this family"
            if span is None else f"reader range [{span[0]}, {span[1]}]"
        ),
    )

    try:
        route = tessera_serving_route(spec, rung=rate)
        has_route = route is not None and route.materialises
        route_detail = (
            f"{route.contract} -> {route.terminal_format}"
            if has_route else
            f"{route.contract} does not materialise into a stock format; "
            "no implemented execution route"
        )
    except TesseraFormatError as exc:
        has_route, route_detail = False, str(exc)
    implemented = SupportFact(
        name=FACT_IMPLEMENTED_ROUTE,
        value=bool(has_route),
        source="tessera_formats.tessera_serving_route",
        detail=route_detail,
    )

    native = SupportFact(
        name=FACT_NATIVE_QUALIFICATION,
        value=bool(qualified),
        source=(
            "tessera_menu.route_admission against runtime_contract.json "
            f"lane_eligibility.cells @ {pins.reader_dev_pin_commit[:12]}"
        ),
        detail=(
            f"a device-qualified cell covers {spec.name} R{rate} on {structure}"
            if qualified else
            f"no device-qualified cell covers {spec.name} R{rate} on "
            f"{structure} at this pin; attestation is exact membership and "
            "does not extrapolate to a neighbouring rate or structure"
        ),
    )

    with_artifact = [cell for cell in matching if cell.evidence_artifact_id]
    in_scope = [
        cell for cell in with_artifact
        if artifact_scope.lower() in str(cell.evidence_artifact_id).lower()
    ]
    out_of_scope = sorted({
        str(cell.evidence_artifact_id) for cell in with_artifact
    } - {str(cell.evidence_artifact_id) for cell in in_scope})
    if in_scope:
        detail = (
            "artifacts " + ", ".join(sorted({
                str(c.evidence_artifact_id) for c in in_scope
            })) + "; grades " + ", ".join(sorted({
                c.evidence_grade for c in in_scope
            }))
        )
    elif out_of_scope:
        detail = (
            f"the pinned contract records exported artifact(s) "
            + ", ".join(out_of_scope)
            + f" for this cell, but none of them is a {artifact_scope} "
            "artifact; a capability claim inherits the scope of the artifact "
            "it was measured on, so this is recorded and not counted"
        )
    else:
        detail = (
            "no cell at this pin records an exported artifact for this "
            "candidate, so no complete assignment has passed export plus "
            "served validation"
        )
    validated = SupportFact(
        name=FACT_EXPORT_AND_SERVED_VALIDATION,
        value=bool(in_scope),
        source=(
            "tessera runtime_contract.json lane_eligibility.cells[].evidence @ "
            f"{pins.serving_runtime_pinned_contract_sha256[:12]} "
            f"scoped to {artifact_scope}"
        ),
        detail=detail,
    )

    return SupportFacts(
        producer_legal=producer, reader_supported=reader,
        implemented_route=implemented, native_qualification=native,
        export_and_served_validation=validated,
    )


def _candidate(
    spec: TesseraFamily, rate: int, structure: str, facts: SupportFacts,
) -> RateCandidate:
    from .tessera_formats import tessera_serving_route

    recipe = tessera_wire_recipe(spec, rate)
    route = tessera_serving_route(spec, rung=rate)
    lo, hi = family_q256_bounds(spec)
    width = int(recipe.window_bits)
    body = _body_kind_name(recipe)
    plane = scale_plane_name(recipe.scale_plane)
    terminal = route.terminal_format if route is not None else None

    flags: list[str] = []
    if terminal == "BF16":
        flags.append(FLAG_NOT_SOURCE_BF16_PASSTHROUGH)
    if rate == hi:
        flags.append(FLAG_DOMAIN_ENDPOINT)
    if width > 14:
        flags.append(FLAG_WIDENED_TABLE)

    return RateCandidate(
        family=spec.name, rate_q256=rate,
        format_name=f"{spec.name}_R{rate}", structure=structure,
        body_kind=body, scale_plane=plane, table_width_bits=width,
        terminal_format=terminal,
        representation=f"{body.upper()} body over a {plane.upper()} scale plane",
        source_bf16_passthrough=False,
        passthrough_note=(
            "a WINDOW body over a CHANNEL scale plane with an inline "
            f"{1 << width}-entry ALPHABET table; it decodes TO a "
            f"{terminal} tile and is not a copy of the source bytes. Its "
            "error, its artifact bytes including that table, and its "
            "throughput against source BF16 are all unmeasured."
        ),
        activation_contract=(route.contract if route is not None else ""),
        flags=tuple(flags), support=facts,
    )


# ---------------------------------------------------------------------------
# The inventory
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class FamilyInventory:
    """The complete legal rate domain of one family, plus its ledger."""

    family: str
    rate_lo: int
    rate_hi: int
    rate_count: int
    rates: tuple[int, ...]
    holes: dict[int, tuple[str, ...]]
    table_width_transitions: tuple[tuple[int, int], ...]
    #: Every legal rate at which the canonical resolver's answer changes --
    #: the value work package C reads as ``RateDomain.transition_rates``.
    resolver_transitions: tuple[int, ...]
    candidates_by_structure: dict[str, tuple[RateCandidate, ...]]

    def as_dict(self) -> dict[str, object]:
        return {
            "family": self.family,
            "rate_lo": self.rate_lo, "rate_hi": self.rate_hi,
            "rate_count": self.rate_count,
            "holes": {k: list(v) for k, v in self.holes.items()},
            "table_width_transitions": [
                list(t) for t in self.table_width_transitions
            ],
            "resolver_transitions": list(self.resolver_transitions),
            "structures": sorted(self.candidates_by_structure),
        }


#: The unit structures the contract itself names.  Read from the table rather
#: than typed, so a new structure joins the ledger by joining the contract.
def contract_structures(payload=None) -> tuple[str, ...]:
    payload = packaged_contract_payload() if payload is None else payload
    lanes = payload.get("lane_eligibility") or {}
    return tuple(sorted(lanes.get("structures") or ()))


def build_inventory(
    families: Sequence[str] = PRIMARY_FAMILIES,
    *,
    shapes: Sequence[Sequence[int]] = GLM53_LINEAR_SHAPES,
    structures: "Sequence[str] | None" = None,
    ledger_rates: "Sequence[int] | None" = None,
    artifact_scope: str = ARTIFACT_SCOPE,
) -> dict[str, object]:
    """Derive the legal domain and attach support facts to selected rates.

    The ledger covers boundary witnesses, qualified rates and ``ledger_rates``.
    The legal domain derives from the producer and shape grammar.
    """
    pins = live_pins()
    drift = pin_drift(live=pins)
    payload = packaged_contract_payload()
    structures = tuple(structures or contract_structures(payload))
    cells = (
        attested_cells()
        if packaged_contract_payload is _DEFAULT_PACKAGED_CONTRACT_PAYLOAD
        else attested_cells(payload)
    )
    native_set = _native_qualification_set(cells)
    cells_by_rate = {}
    for cell in cells:
        cells_by_rate.setdefault((cell.family, cell.rate_q256, cell.structure), []).append(cell)

    inventories: dict[str, FamilyInventory] = {}
    for family in families:
        spec = get_tessera_family(family)
        rates, holes = legal_rates(spec, shapes)
        legal = set(rates)
        bounds = family_q256_bounds(spec)
        reader_span = _reader_range(spec.name, payload)
        transitions = table_width_transitions(spec)
        steps = resolver_transitions(spec, rates, shapes)
        witnesses = boundary_witnesses(spec, rates, transitions)
        wanted = sorted(set(witnesses) | {
            rate for (fam, rate, _s) in native_set if fam == spec.name
        } | set(ledger_rates or ()))
        by_structure: dict[str, tuple[RateCandidate, ...]] = {}
        for structure in structures:
            rows = []
            for rate in wanted:
                if rate not in legal:
                    continue
                key = (spec.name, rate, structure)
                facts = _support_facts(
                    spec, rate, structure, pins=pins, bounds=bounds, refusals=(),
                    span=reader_span, qualified=key in native_set,
                    matching=cells_by_rate.get(key, ()),
                    artifact_scope=artifact_scope,
                )
                rows.append(_candidate(spec, rate, structure, facts))
            by_structure[structure] = tuple(rows)
        lo, hi = bounds
        inventories[spec.name] = FamilyInventory(
            family=spec.name, rate_lo=lo, rate_hi=hi,
            rate_count=len(rates), rates=rates, holes=holes,
            table_width_transitions=transitions,
            resolver_transitions=steps,
            candidates_by_structure=by_structure,
        )

    return {
        "schema": SCHEMA,
        "pins": pins.as_dict(),
        "pin_drift": drift,
        "tessera_source_state": tessera_source_state(),
        "shapes": [list(s) for s in shapes],
        "artifact_scope": artifact_scope,
        "structures": list(structures),
        "families": inventories,
        "native_qualification_set": sorted(native_set),
        "attested_cells": [cell.as_dict() for cell in cells],
        "audit_oracle": audit_oracle_report(inventories),
    }


def boundary_witnesses(
    family: "str | TesseraFamily",
    rates: "Sequence[int] | None" = None,
    transitions: "Sequence[tuple[int, int]] | None" = None,
) -> tuple[int, ...]:
    """Domain ends, every table-width transition, and its immediate neighbour.

    Section 5.3's mandatory set for this axis: the two endpoints, each rate at
    which the recipe changes, and the last legal rate below it, so a test can
    witness a transition from both sides.
    """
    spec = get_tessera_family(family)
    lo, hi = family_q256_bounds(spec)
    ordered = tuple(rates) if rates is not None else tuple(range(lo, hi + 1))
    legal = set(ordered)
    steps = [rate for rate, _width in (
        transitions if transitions is not None
        else table_width_transitions(spec)
    )]
    witnesses = {ordered[0], ordered[-1]}
    index = {rate: position for position, rate in enumerate(ordered)}
    for rate in steps:
        if rate not in legal:
            continue
        witnesses.add(rate)
        position = index[rate]
        if position:
            # The previous LEGAL rate, not ``rate - 1``: a rate one integer
            # away need not be legal, and package C reads the neighbour the
            # same way.
            witnesses.add(ordered[position - 1])
    return tuple(sorted(witnesses))


def audit_oracle_report(
    inventories: Mapping[str, FamilyInventory],
) -> dict[str, object]:
    """Compare the derived counts against the frozen audit's, and say so.

    This never adjusts a count.  A disagreement is reported with both numbers
    and the pin that produced the derived one, which is the finding the spec
    asks for.
    """
    rows = {}
    for family, expected in AUDITED_RATE_COUNTS.items():
        inventory = inventories.get(family)
        if inventory is None:
            continue
        rows[family] = {
            "derived": inventory.rate_count,
            "audited": expected,
            "agrees": inventory.rate_count == expected,
            "holes": len(inventory.holes),
        }
    return {
        "source": "tessera-legal-domain-source-audit-01.md",
        "source_sha256": (
            "b2ec2c6be76c6c0c557ffa642a9290e26f960b9781fb0e843c9d101fbc2c88b2"
        ),
        "families": rows,
        "agrees": all(row["agrees"] for row in rows.values()) if rows else False,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def format_report(inventory: Mapping[str, object]) -> str:
    """The human-readable inventory: pins and drift FIRST, then counts."""
    lines: list[str] = []
    drift = inventory["pin_drift"]
    lines.append("Tessera legal rate domain -- GLM Linear shapes")
    lines.append("")
    lines.append("Pins the code reads at this execution:")
    for name, value in inventory["pins"].items():
        lines.append(f"  {name:42s} {value}")
    lines.append(f"  {'spec_named_study_producer (documentary)':42s} "
                 f"{SPEC_NAMED_STUDY_PRODUCER}")
    lines.append("")
    lines.append(f"Pin drift: {drift['verdict']}")
    for name, pair in sorted(drift["differences"].items()):
        lines.append(f"    {name}: frozen={pair['frozen']} live={pair['live']}")
    lines.append("")
    state = inventory["tessera_source_state"]
    lines.append(f"Tessera source state: {state['verdict']}")
    lines.append(f"  {'export.py':42s} {state['export_sha256']}")
    lines.append(f"  {'export.py path':42s} {state['export_path']}")
    lines.append(
        f"  {'grammar.py an audited byte-state':42s} "
        f"{state['grammar_matches_every_state']}"
    )
    lines.append("")
    lines.append(f"Shapes (rows, columns): {inventory['shapes']}")
    lines.append("")
    lines.append("Legal rate domain:")
    for family, entry in inventory["families"].items():
        lines.append(
            f"  {family:20s} R{entry.rate_lo}-R{entry.rate_hi}  "
            f"count {entry.rate_count}  holes {len(entry.holes)}"
        )
        widths = ", ".join(f"R{r}->L{w}" for r, w in entry.table_width_transitions)
        lines.append(f"  {'':20s} table width: {widths}")
        steps = entry.resolver_transitions
        lines.append(
            f"  {'':20s} resolver transitions: {len(steps)} "
            f"({sum(1 for r in steps if r % 256 == 0)} at a 256-multiple, "
            f"{sum(1 for r in steps if r % 256 == 1)} at 256k+1)"
        )
        for rate, reasons in sorted(entry.holes.items()):
            lines.append(f"  {'':20s} HOLE R{rate}: {reasons[0]}")
    lines.append("")
    oracle = inventory["audit_oracle"]
    lines.append(f"Audit oracle ({oracle['source']}):")
    for family, row in sorted(oracle["families"].items()):
        verdict = "agrees" if row["agrees"] else "DISAGREES"
        lines.append(
            f"  {family:20s} derived {row['derived']} vs audited "
            f"{row['audited']} -- {verdict}"
        )
    lines.append("")
    lines.append("Native qualification (exact cell membership, not a range):")
    for family, rate, structure in inventory["native_qualification_set"]:
        lines.append(f"  {family}_R{rate} on {structure}")
    lines.append(
        f"  total {len(inventory['native_qualification_set'])} "
        "(family, rate, structure) triples"
    )
    lines.append("")
    lines.append("Support ledger at the boundary witnesses:")
    header = (
        f"  {'candidate':30s} {'struct':11s} {'L':>3s}  "
        + "  ".join(f"{n[:12]:12s}" for n in SUPPORT_FACT_NAMES)
    )
    lines.append(header)
    for family, entry in inventory["families"].items():
        for structure, rows in sorted(entry.candidates_by_structure.items()):
            for candidate in rows:
                marks = "  ".join(
                    f"{('yes' if f.value else 'no'):12s}"
                    for f in candidate.support.facts()
                )
                flags = ("  " + ",".join(candidate.flags)) if candidate.flags else ""
                lines.append(
                    f"  {candidate.format_name:30s} {structure:11s} "
                    f"{candidate.table_width_bits:3d}  {marks}{flags}"
                )
    return "\n".join(lines)


def main(argv: "Sequence[str] | None" = None) -> int:
    inventory = build_inventory()
    print(format_report(inventory))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
