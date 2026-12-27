"""No new run-gate seals on the campaign path (PQ #1147).

Rob, 2026-09-24: "All sealing should be disabled until further notice." A run
seal compares a recorded identity with the running one and refuses. Those go
through ``prismaquant.dev_mode.seal_check``, which refuses only under
``PRISMAQUANT_DEV_MODE=0``.

This lint finds every ``if`` whose test compares two non-literal values with
``==`` or ``!=`` and whose body raises, and every ``_require(...)`` or
``require(...)`` call whose first argument is such a comparison. A site counts
when a name on either side mentions ``sha256``, ``identity`` or ``digest``, or
a resource ceiling (``max_*bytes``, ``gpu_bytes``, ``limit``, ``limits``,
``ceiling``). Inside a ``for`` loop over a literal tuple or list, a side that
uses the loop variable also carries the names in that literal, so
``for field in ("plan_sha256", ...): if header[field] != requested: raise``
counts. Every such site on the campaign path is on the allowlist below with
its reason. Most are byte integrity: bytes that do not hash to the digest they
were stored under, or a record that does not reproduce its own seal. A new site
fails this test until it goes through ``seal_check`` or earns an allowlist
entry with a reason.

The allowlist keys on (file, enclosing function) with an exact count, so a new
seal inside an allowlisted function also fails. Converting a site to
``seal_check`` lowers the count and fails the test too, until the entry is
updated.

The ``_require`` call form and the resource-ceiling names were added after a
Stage B device limit (``joint_stageb_resources.enforce_device_policy``) went
unseen: ``_require(config["max_gpu_bytes"] == limits["gpu_bytes"], ...)``.
Helpers that take the two values as arguments (``_same(a, b, ...)``) are still
outside the lint.
"""
from __future__ import annotations

import ast
from collections import Counter
from functools import cache, partial
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The campaign path: Stage A, Stage B, the join, the dispatchers, the catalog
# extension, the qualification, and the modules they call for identities,
# resource ceilings and plans.
MODULES = (
    "prismaquant/aura_cost.py",
    "prismaquant/aura_checkpoint_journal.py",
    "prismaquant/aura_provenance.py",
    "prismaquant/joint_price_step.py",
    "prismaquant/cost_currency.py",
    'prismaquant/cost_streaming.py',
    'prismaquant/streamed_boundary_artifacts.py',
    'prismaquant/streamed_identity_cache.py',
    'prismaquant/bound_checkpoint.py',
    'prismaquant/streamed_model_identity.py',
    "prismaquant/dev_mode.py",
    "prismaquant/joint_checkpoint_records.py",
    "prismaquant/joint_projection_backend.py",
    "prismaquant/joint_projection_contract.py",
    "prismaquant/joint_served_activation.py",
    "prismaquant/memory_management.py",
    "prismaquant/stage_inputs.py",
    "prismaquant/pact_campaign_container.py",
    "tools/pact_campaign_namespace.py",
)

INTEGRITY = "integrity"
STRUCTURE = "structure"
WALL = "wall"
AMBIGUOUS = "ambiguous"
RESOURCE = "resource"

# (file, enclosing function) -> (count, kind, reason). ``wall`` is a data or
# layout identity (calibration, roster, probes) that dev mode must not cross.
# ``resource`` is a resource or OOM guard over the running values, which stays
# in both modes.
# ``ambiguous`` was listed in the PQ #1147 report; the ruling (2026-09-24)
# keeps each such site a refusal in both modes, as on main.
ALLOWLIST = {
    # Native migration: these checks authenticate owned bytes, launch geometry,
    # and containment. They are independent of dev-mode resume compatibility.
    ("prismaquant/pact_campaign_container.py", "staged_input_environment"): (
        1, INTEGRITY, "the staged manifest names the declared scientific read contract"),
    ("prismaquant/pact_campaign_container.py", "native_admission"): (
        1, INTEGRITY, "saved native launch bytes reproduce the authenticated launch digest"),
    ("prismaquant/pact_campaign_container.py", "run_owned_container"): (
        1, STRUCTURE, "actual container ID, image, CPU affinity and device roster match admission"),
    ("prismaquant/aura_checkpoint_journal.py", "_decode_unit"): (
        1, INTEGRITY, "a unit checkpoint's envelope digest against its payload bytes"),
    ("prismaquant/aura_cost.py", "compute_aura_cost_streamed"): (
        1, INTEGRITY, "render coverage against the roster and the render tensor proof"),
    ("prismaquant/joint_price_step.py", "JointResumeContract.require_probe"): (
        1, AMBIGUOUS, "full-run restored probe equality retains its existing strict policy"),
    ("prismaquant/joint_price_step.py", "JointResumeContract.require_activation"): (
        1, AMBIGUOUS, "full-run restored activation identity retains its existing strict policy"),
    ("prismaquant/joint_price_step.py", "JointPriceStep.restore_unit"): (
        1, INTEGRITY, "actual restored rendered-weight identity against its admitted tensor proof"),
    ("prismaquant/aura_cost.py", "compute_aura_cost_streamed.commit_streamed_units"): (
        1, AMBIGUOUS, "the source execution backend changed during one measurement"),
    ("prismaquant/aura_cost.py", "compute_aura_cost_streamed._record_joint_operator"): (
        1, INTEGRITY, "the operator measured is the render the cache holds, within one run"),
    ('prismaquant/streamed_boundary_artifacts.py', "StreamedBoundaryArtifacts.inspect_published_session"): (
        3, WALL, "the bind digest covers calibration/data and reproduces the selected "
        "generation's session; a dev resume first checks fields and adopts the stored "
        "bind identity (wall). Pending-only exact policy equality authenticates the "
        "issued empty namespace, including byte ceilings; the requested completed "
        "metadata owner's session, policy, label and bound fields agree (structure). "
        "Ordinary resume byte-ceiling differences still go through seal_check"),
    ('prismaquant/streamed_boundary_artifacts.py', "StreamedBoundaryArtifacts._entry_identity"): (
        1, STRUCTURE, "a boundary reference names a live generation"),
    ('prismaquant/streamed_model_identity.py', "_strict_streamed_digest_entries"): (
        1, INTEGRITY, "an explicit streamed proof's recorded checkpoint map against the live index"),
    ('prismaquant/streamed_model_identity.py', "_hash_one_source_shard"): (
        1, INTEGRITY, "a source shard changed while it was hashed"),
    ('prismaquant/streamed_model_identity.py', "build_source_checkpoint_identity"): (
        1, INTEGRITY, "source metadata changed while it was hashed"),
    ('prismaquant/bound_checkpoint.py', "BoundCheckpoint._require_bytes"): (
        1, INTEGRITY, "checkpoint metadata and held shard bytes match the input binding"),
    ('prismaquant/streamed_model_identity.py', "read_production_cache_index"): (
        1, INTEGRITY, "the production cache index bytes match the KL receipt"),
    ('prismaquant/streamed_identity_cache.py', "_read_streamed_model_identity_cache"): (
        1, INTEGRITY, "an identity cache for another source is not this source's hashes"),
    ('prismaquant/streamed_model_identity.py', "validate_source_model_binding"): (
        2, INTEGRITY, "a binding's checkpoint schema and content digest against its own serialized body"),
    ('prismaquant/streamed_identity_cache.py', "validate_streamed_model_identity"): (
        2, INTEGRITY, "the identity schema, and content_sha256 against its shard digests"),
    ('prismaquant/streamed_model_identity.py', "validate_cached_streamed_model_identity"): (
        1, INTEGRITY, "a cached identity whose tensor-to-shard map is not this checkpoint's"),
    ("prismaquant/joint_served_activation.py", "bind_joint_served_quantizer"): (
        1, AMBIGUOUS, "a format override against the served quantizer binding"),
    ("prismaquant/joint_projection_backend.py", "normalize_projection_backend"): (
        1, INTEGRITY, "the kernel binary against its packaged qualification"),
    ("prismaquant/joint_projection_contract.py", "validate_projection_backend_identity"): (
        1, AMBIGUOUS, "a serialized arithmetic record must name a qualified backend "
        "(numerics; the runtime comparison is a seal_check)"),
    ("prismaquant/joint_projection_backend.py", "prewarm_projection_backend"): (
        3, INTEGRITY, "the compiled source, flags and loaded binary against the "
        "qualification's bytes"),
    # Opt-in #1986 namespace ownership only; no general source/calibration gate.
    ("tools/pact_campaign_namespace.py", "prepare_namespace_requests"): (
        2, INTEGRITY, "the explicit original roster and container-content input bindings "
        "must reproduce the independently supplied namespace preparation inputs"),
    ("tools/pact_campaign_namespace.py", "validate_namespace_request"): (
        1, INTEGRITY, "the materialized request reproduces its immutable namespace request digest"),
    ("tools/pact_campaign_namespace.py", "namespace_publication_record"): (
        1, STRUCTURE, "the published namespace contains exactly its explicitly selected request roster"),
    ("tools/pact_campaign_namespace.py", "require_namespace_publication"): (
        1, INTEGRITY, "the row binding reproduces the durable namespace ownership digest"),
    # Pre-existing adapter integrity checks newly covered by this lint.
    ("prismaquant/pact_campaign_container.py", "inspect_or_load"): (
        1, INTEGRITY, "the image archive bytes reproduce the explicitly declared content digest"),
    ("prismaquant/pact_campaign_container.py", "main"): (
        1, INTEGRITY, "the inspected Docker image content reproduces its declared content digest"),
    ("prismaquant/stage_inputs.py", "bound"): (
        1, INTEGRITY, "an artifact's bytes against the digest it was bound under"),
    # Moved unchanged from the former projection module, which this lint never
    # scanned, when stage_inputs.py joined the campaign path (PQ #1555).
    ("prismaquant/stage_inputs.py", "require_source_identity"): (
        1, STRUCTURE, "a producer source identity record carries exactly the four "
        "declared keys; a shape check, not a seal"),
    ("prismaquant/joint_served_activation.py", "_policy_bytes"): (
        1, INTEGRITY, "policy input bytes against their bound digest"),
    ("prismaquant/joint_served_activation.py", "verify_policy"): (
        1, INTEGRITY, "the policy's inputs did not change while it was derived"),
}

_NAMES = re.compile(r"sha256|identity|digest|max_\w*bytes|gpu_bytes|^limits?$|ceiling",
                    re.IGNORECASE)
_LITERALS = (ast.Constant, ast.Set, ast.Dict, ast.List, ast.Tuple)
# Assertion helpers whose first argument is the checked condition.
_REQUIRE_HELPERS = {"_require", "require"}


def _texts(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            yield child.id
        elif isinstance(child, ast.Attribute):
            yield child.attr
        elif isinstance(child, ast.Constant) and isinstance(child.value, str) \
                and len(child.value) < 80:
            yield child.value


def _is_identity_compare(test, loops=()) -> bool:
    """``loops``: (loop variable names, literal iterable) of each enclosing ``for``."""
    for node in ast.walk(test):
        if not isinstance(node, ast.Compare):
            continue
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            if (isinstance(op, (ast.Eq, ast.NotEq))
                    and not isinstance(left, _LITERALS)
                    and not isinstance(right, _LITERALS)):
                texts = [text for side in (left, right) for text in _texts(side)]
                for targets, iterable in loops:
                    if targets & set(texts):
                        texts.extend(_texts(iterable))
                if any(_NAMES.search(text) for text in texts):
                    return True
            left = right
    return False


class _Sites(ast.NodeVisitor):
    def __init__(self):
        self.stack: list[str] = []
        self.loops: list[tuple[set, ast.AST]] = []
        self.found: list[tuple[str, int]] = []

    def _scope(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def visit_For(self, node):
        if not isinstance(node.iter, (ast.Tuple, ast.List)):
            self.generic_visit(node)
            return
        targets = {name.id for name in ast.walk(node.target) if isinstance(name, ast.Name)}
        self.loops.append((targets, node.iter))
        self.generic_visit(node)
        self.loops.pop()

    def _site(self, node):
        self.found.append((".".join(self.stack) or "<module>", node.lineno))

    def visit_If(self, node):
        if _is_identity_compare(node.test, self.loops) and any(
                isinstance(statement, ast.Raise) for statement in node.body):
            self._site(node)
        self.generic_visit(node)

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Name) and node.func.id in _REQUIRE_HELPERS
                and node.args and _is_identity_compare(node.args[0], self.loops)):
            self._site(node)
        self.generic_visit(node)


def seal_sites(source: str) -> list[tuple[str, int]]:
    """(enclosing function, line) of each identity check the lint counts in ``source``."""
    visitor = _Sites()
    visitor.visit(ast.parse(source))
    return visitor.found


def violations(sources: dict[str, str], *, scan=seal_sites) -> list[str]:
    """Every difference between the scanned sites and the allowlist."""
    lines: dict = {}
    for path, source in sources.items():
        for scope, line in scan(source):
            lines.setdefault((path, scope), []).append(line)
    problems = []
    for key in sorted(lines.keys() | ALLOWLIST):
        count = len(lines.get(key, ()))
        allowed = ALLOWLIST.get(key, (0, None, None))[0]
        if count > allowed:
            problems.append(
                f"{key[0]}:{lines[key]} {key[1]}: {count} identity check site(s), "
                f"{allowed} allowed. A run seal goes through dev_mode.seal_check; "
                "a byte-integrity check needs an ALLOWLIST entry with its reason")
        elif count < allowed:
            problems.append(
                f"{key[0]} {key[1]}: the allowlist names {allowed} site(s), {count} "
                "remain; lower the entry")
    return problems


def _campaign_sources() -> dict[str, str]:
    return {path: (ROOT / path).read_text() for path in MODULES}


@pytest.fixture(scope="module")
def _copy_campaign_sources():
    return _campaign_sources().copy


@pytest.fixture
def sources(_copy_campaign_sources):
    return _copy_campaign_sources()


@pytest.fixture(scope="module")
def check_campaign():
    @cache
    def scan(source):
        return tuple(seal_sites(source))

    return partial(violations, scan=scan)


def test_every_campaign_seal_goes_through_seal_check(sources, check_campaign):
    assert check_campaign(sources) == []


def test_d32_consumers_add_no_run_identity_refusals():
    # Reuse the campaign ratchet at the newly repaired consumers. These counts
    # admit own-byte digests, complete numeric structure and same-vector probe
    # coordinates, never recorded-versus-running provenance refusal.
    scopes = {
        'prismaquant/calibration_capture_cache.py': {
            'CaptureMetadataOwner.__init__': 1,
            'CaptureMetadataOwner._assert_unchanged': 0,
            'prefetch_capture': 4,  # manifest bytes, owned manifest binding, sealed census bytes for unrouted experts, entry bytes
        },
        'prismaquant/joint_aura_rows.py': {
            'paired_assignment_difference': 0,
            '_validated_assignment': 1,  # operator coordinate against the row's own unit
            'require_probe_alignment': 1,  # same mathematical probe coordinates
        },
    }
    for path, expected in scopes.items():
        counts = Counter(scope for scope, _line in seal_sites((ROOT/path).read_text()))
        assert {scope: counts[scope] for scope in expected} == expected


# The Original reader qualification (PR #2216) joins a reader proof to its
# selected producer through two helpers of prismaquant/source_generation.py
# that the lint above cannot see. ``_same`` always refuses: a correctness join.
# ``_recorded_same`` is the D32 seal and goes through ``seal_check``. Neither
# call names a sha256, identity or digest, so the name filter never fired and
# the module is outside MODULES. Each row is the reviewed pair (``_same``
# joins, ``_recorded_same`` seals) of one function. A new comparison there
# fails the test until it takes the helper that matches its kind.
READER_JOINS = {
    # Target, readset, calibration, model and dispatch: which data the proof is about.
    "_require_original_reader_target": (1, 0),
    # Actual native runtime, config, reservation and staged delivery binding
    # are correctness joins. Native execution facts refuse in every mode.
    "_require_original_reader_producer": (4, 0),
    # The row against its own executed request, the family's compatibility and the
    # target source and runtime refuse in both modes. The restamp join is a seal.
    "_require_original_qualified_source": (4, 1),
}


class _HelperCalls(ast.NodeVisitor):
    def __init__(self):
        self.stack: list[str] = []
        self.found: list[tuple[str, str]] = []

    def _scope(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in {"_same", "_recorded_same"}:
            self.found.append((".".join(self.stack), node.func.id))
        self.generic_visit(node)


def _reader_join_counts(source: str) -> dict[str, tuple[int, int]]:
    visitor = _HelperCalls()
    visitor.visit(ast.parse(source))
    counts = Counter(visitor.found)
    return {scope: (counts[(scope, "_same")], counts[(scope, "_recorded_same")])
            for scope in READER_JOINS}


def test_original_reader_producer_joins_are_each_classified():
    source = (ROOT / "prismaquant/source_generation.py").read_text()
    assert _reader_join_counts(source) == READER_JOINS


def test_a_new_original_reader_join_fails_the_classification():
    source = (ROOT / "prismaquant/source_generation.py").read_text()
    marker = "    _same(runtime['config'], reader_authority['source_model_identity']['config'],\n"
    assert marker in source
    added = "    _same(runtime['native_runtime'], result.publication['runtime'], 'selected reader nonce')\n"
    assert _reader_join_counts(source.replace(marker, added + marker, 1)) != READER_JOINS


def test_allowlist_keys_are_unique():
    tree = ast.parse(Path(__file__).read_text())
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "ALLOWLIST"
                              for target in node.targets))
    assert isinstance(assignment.value, ast.Dict)
    keys = []
    for key in assignment.value.keys:
        assert key is not None
        keys.append(ast.literal_eval(key))
    assert len(keys) == len(set(keys))


def test_every_allowlist_entry_gives_its_kind_and_reason():
    for key, (count, kind, reason) in ALLOWLIST.items():
        assert key[0] in MODULES, key
        assert count >= 1, key
        assert kind in {INTEGRITY, STRUCTURE, WALL, AMBIGUOUS, RESOURCE}, key
        assert isinstance(reason, str) and len(reason) > 20, key


def test_the_lint_does_not_flag_seal_check():
    assert not [scope for scope, _ in seal_sites((ROOT / "prismaquant/dev_mode.py").read_text())
                if scope == "seal_check"]


NEW_SEAL = '''

def load_run(record, running):
    if record["plan_sha256"] != running.plan_sha256:
        raise RuntimeError("the run binds another plan")
'''

INSIDE = '        directory = Path(self.config["directory"]) / str(session["generation"])\n'
NEW_SEAL_IN_AN_ALLOWED_FUNCTION = INSIDE + (
    "        if record_prepared_identity != running_identity:\n"
    "            raise RuntimeError(\"the record binds another prepared payload\")\n")


@pytest.mark.parametrize("allowed", [False, True], ids=["new-function", "allowlisted-function"])
def test_a_new_seal_fails_the_lint(allowed, sources, check_campaign):
    path = "prismaquant/streamed_boundary_artifacts.py"
    if allowed:
        assert INSIDE in sources[path]
        sources[path] = sources[path].replace(INSIDE, NEW_SEAL_IN_AN_ALLOWED_FUNCTION, 1)
    else:
        sources[path] += NEW_SEAL
    problems = check_campaign(sources)
    assert len(problems) == 1
    assert "seal_check" in problems[0]
    assert ("StreamedBoundaryArtifacts.inspect_published_session: 4" if allowed else "load_run: 1") in problems[0]


NEW_SEAL_FORMS = {
    "require-call": '''

def load_limits(config, limits):
    _require(config["max_gpu_bytes"] == limits["gpu_bytes"], "device limit differs")
''',
    "loop-field": '''

def load_header(header, plan, prepared):
    for field, requested in (("plan_sha256", plan), ("prepared_sha256", prepared)):
        if header.get(field) != requested:
            raise RuntimeError("the run seals another " + field)
''',
    "resource-ceiling": '''

def load_ceiling(declared, boundary_storage):
    if declared != int(boundary_storage["max_artifact_bytes"]):
        raise RuntimeError("the template declares another ceiling")
''',
}


@pytest.mark.parametrize("form", sorted(NEW_SEAL_FORMS))
def test_the_lint_sees_each_seal_form(form, sources, check_campaign):
    """The forms the Stage B device limit showed: a call, a loop field, a ceiling."""
    path = "prismaquant/streamed_boundary_artifacts.py"
    sources[path] += NEW_SEAL_FORMS[form]
    problems = check_campaign(sources)
    assert len(problems) == 1
    function = {"require-call": "load_limits", "loop-field": "load_header",
                "resource-ceiling": "load_ceiling"}[form]
    assert f"{function}: 1" in problems[0]


def test_the_lint_ignores_a_comparison_with_a_literal(sources, check_campaign):
    path = "prismaquant/streamed_boundary_artifacts.py"
    sources[path] += '''

def load_schema(policy):
    _require(policy["gpu_bytes"] != 0, "the policy bounds no device")
'''
    assert check_campaign(sources) == []


def test_converting_a_site_requires_lowering_its_entry(sources, check_campaign):
    path = "prismaquant/streamed_boundary_artifacts.py"
    source = sources[path]
    line = '        if canonical_json_sha256(identity, where="exact boundary source") != session["run_identity_sha256"]:'
    assert line in source
    sources[path] = source.replace(line, "        if False:", 1)
    problems = check_campaign(sources)
    assert problems == [f"{path} StreamedBoundaryArtifacts.inspect_published_session: the allowlist names 3 site(s), 2 remain; "
                        "lower the entry"]


@pytest.mark.parametrize("path,scope,existing,indent,allowed", [
    ('prismaquant/streamed_boundary_artifacts.py', "StreamedBoundaryArtifacts.inspect_published_session",
     '        directory = Path(self.config["directory"]) / str(session["generation"])\n',
     "        ", 3),
    ('prismaquant/streamed_boundary_artifacts.py', "StreamedBoundaryArtifacts.rebind",
     '        session, directory = self.inspect_published_session(session, identity=identity)\n',
     "        ", 0),
], ids=["published-session", "rebind"])
def test_original_classifications_do_not_admit_another_run_seal(
        path, scope, existing, indent, allowed, sources, check_campaign):
    """Exact classification counts leave no room for a new run-identity refusal."""
    assert sources[path].count(existing) == 1
    extra = (f"{indent}if running_plan_sha256 != recorded_plan_sha256:\n"
             f"{indent}    raise RuntimeError('new run seal')\n")
    sources[path] = sources[path].replace(existing, extra + existing, 1)
    problems = check_campaign(sources)
    assert len(problems) == 1
    assert (f"{scope}: {allowed + 1} identity check site(s), {allowed} allowed"
            in problems[0])
