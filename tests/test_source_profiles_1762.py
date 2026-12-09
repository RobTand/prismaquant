"""Additive source framing, not a pin migration or serving qualification."""
from __future__ import annotations

import hashlib
from importlib import metadata
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile

import pytest

from prismaquant import digests, runtime_provenance, tessera_reader
from prismaquant.measured_runtime_prices import RuntimePriceError, identity_sha256, parse_runtime_context


V1 = 'prismaquant.source_tree.v1'
V2 = 'prismaquant.source_tree.v2'
CPP = (b'constexpr char embedded[] = R"BIN(before\0after)BIN";\n'
       b'static_assert(sizeof(embedded) == 13);\n'
       b'static_assert(embedded[6] == 0);\n'
       b'static_assert(embedded[7] == \'a\');\n'
       b'int main() { return embedded[12]; }\n')


def legacy(files):
    result = hashlib.sha256()
    for name in sorted(files, key=Path):
        if Path(name).suffix in tessera_reader.SOURCE_SUFFIXES:
            result.update(name.encode('utf-8') + b'\0' + files[name] + b'\0')
    return result.hexdigest()


def framed(files):
    result = hashlib.sha256(V2.encode('ascii') + b'\0')
    for name in sorted(files, key=lambda name: name.encode('utf-8')):
        if Path(name).suffix in tessera_reader.SOURCE_SUFFIXES:
            encoded, content = name.encode('utf-8'), files[name]
            result.update(len(encoded).to_bytes(8, 'big') + encoded)
            result.update(len(content).to_bytes(8, 'big') + content)
    return result.hexdigest()


def profiles(caller, files, root):
    if caller == 'producer':
        return runtime_provenance._source_profiles(files)
    root.mkdir()
    for name, raw in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return tessera_reader._source_tree_profiles(root)[0]


@pytest.mark.parametrize('caller', ['producer', 'reader'])
def test_counterexample_keeps_v1_but_separates_v2(tmp_path, caller):
    merged = {'__init__.py': b'', 'a.py': b'first\0b.py\0second'}
    split = {'__init__.py': b'', 'a.py': b'first', 'b.py': b'second'}
    left = profiles(caller, merged, tmp_path / 'merged')
    right = profiles(caller, split, tmp_path / 'split')
    assert left[V1] == right[V1] == legacy(split)
    assert left[V2] == framed(merged) != framed(split) == right[V2]


@pytest.mark.parametrize('caller', ['producer', 'reader'])
def test_legitimate_cpp_nul_is_accepted_and_stable(tmp_path, caller):
    files = {'__init__.py': b'', 'embedded.cpp': CPP}
    expected = {V1: '02f1f416bc3b045161dd9e984b7431c3219c71e0812a2280f4c855cdedc4c0d9',
                V2: framed(files)}
    assert len(CPP) == 196 and CPP.count(b'\0') == 1
    assert profiles(caller, files, tmp_path / 'first') == expected
    assert profiles(caller, files, tmp_path / 'second') == expected


def test_byte_order_u64_lengths_and_profile_tag():
    files = {'é.py': b'\0', 'a/b.py': b'child', 'a.py': b'parent', '__init__.py': b''}
    observed = runtime_provenance._source_profiles(files)
    assert observed == {V1: legacy(files), V2: framed(files)}
    assert runtime_provenance._source_profiles(dict(reversed(list(files.items())))) == observed
    assert runtime_provenance._source_profiles({})[V2] == hashlib.sha256(V2.encode() + b'\0').hexdigest()


@pytest.mark.parametrize('left_v2,right_v2', [(True, False), (False, True), (False, False)])
def test_gate_legacy_only_side_is_explicit(left_v2, right_v2):
    left = {V1: 'a' * 64, **({V2: 'b' * 64} if left_v2 else {})}
    right = {V1: 'a' * 64, **({V2: 'c' * 64} if right_v2 else {})}
    result = digests.compare_source_profiles(left, right)
    assert result == {'status': 'legacy_framing', 'profile': V1, 'sha256': 'a' * 64}


def test_gate_v2_mismatch_fails_even_when_v1_matches():
    with pytest.raises(ValueError, match='v2.*mismatch'):
        digests.compare_source_profiles({V1: 'a' * 64, V2: 'b' * 64},
                                        {V1: 'a' * 64, V2: 'c' * 64})
    result = digests.compare_source_profiles({V1: 'a' * 64, V2: 'b' * 64},
                                            {V1: 'c' * 64, V2: 'b' * 64})
    assert result == {'status': 'framed_v2', 'profile': V2, 'sha256': 'b' * 64}


@pytest.mark.parametrize('bad', [{V1: 'not-a-sha'}, {V1: 'a' * 64, V2: 'bad'},
                                  {V1: 'a' * 64, 'unknown.source.v2': 'b' * 64}])
def test_gate_refuses_malformed_or_unrecognized_profiles(bad):
    with pytest.raises(ValueError):
        digests.compare_source_profiles(bad, {V1: 'a' * 64})


def test_reader_reports_legacy_framing_and_dual_profiles(tmp_path):
    root = tmp_path / 'tessera'
    root.mkdir()
    (root / '__init__.py').write_text('MARKER = "reader"\n# source-profile metadata regression\n')
    (root / 'cached_unit.py').write_text('def verify_cached_unit(*args): return __name__, args\n')
    (root / 'unit_artifact.py').write_text(
        'def read_unit_artifact(*args, **kwargs): return __name__, args, kwargs\n')
    both = tessera_reader._source_tree_profiles(root)[0]
    declared = {'path': str(root), 'source_sha256': both[V1]}
    namespace = 'tessera_reader_' + both[V2]
    assert namespace not in sys.modules
    try:
        reader = tessera_reader.load_declared_reader(declared)
        assert reader is not None
        assert reader.identity['source_framing']['status'] == 'legacy_framing'
        assert reader.identity['source_profiles'] == both
        dual = tessera_reader.load_declared_reader({**declared, 'source_profiles': both})
        assert dual is not None
        assert dual.identity['source_framing']['status'] == 'framed_v2'
        with pytest.raises(ValueError, match='v2.*mismatch'):
            tessera_reader.load_declared_reader({**declared, 'source_profiles': {**both, V2: '0' * 64}})
    finally:
        for name in tuple(sys.modules):
            if name == namespace or name.startswith(namespace + '.'):
                del sys.modules[name]
        for finder in tuple(sys.meta_path):
            if isinstance(finder, tessera_reader._ReaderFinder) and finder.namespace == namespace:
                sys.meta_path.remove(finder)


class Evidence:
    def __init__(self, root):
        self.root = root

    def raw(self, name, raw):
        path = self.root / name
        path.write_bytes(raw)
        return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}

    def put(self, name, value):
        return self.raw(name, json.dumps(value, sort_keys=True).encode())

    def get(self, reference):
        return json.loads((self.root / reference["path"]).read_bytes())

    def replace(self, reference, value):
        reference.update(self.put(reference["path"], value))


@pytest.fixture(scope="module")
def relation_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("source-profile-evidence")
    evidence = Evidence(root)
    context = {
        "schema": "prismaquant.measured_runtime_context.v2",
        "runtime_identity_kind": "prismaquant.runtime_provenance_relation.v1",
        "serving_context": {"platform": "sm_121", "structure": "dense",
            "residency": "resident", "runtime_image": "example.invalid/runtime@sha256:" + "a" * 64,
            "execution_mode": "eager"},
        "gpu_identity": "synthetic-gpu", "runtime_sha256": "b" * 64,
        "source_sha256": "c" * 64, "calibration_sha256": "d" * 64,
        "prompt_tokens": 512, "batch_size": 1, "tensor_parallel": 1,
        "graph_mode": "eager", "operator_routes": {"layer": {"FP8": "synthetic"}},
    }

    manifest = evidence.put("image-manifest.json", {"schemaVersion": 2,
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": {"digest": "sha256:" + "8" * 64}})
    image = "example.invalid/runtime@sha256:" + manifest["sha256"]
    context["serving_context"]["runtime_image"] = image
    image_id = "sha256:" + "8" * 64
    served_artifact = root / "served-artifact"
    served_artifact.mkdir()
    (served_artifact / "tessera_serving_manifest.json").write_text(json.dumps(
        {"modules": {"synthetic-module": {"family": "TESSERA_BF16"}}}))
    config = evidence.put("config.json", {"runtime_image": image, "engine_args": {}, "environment": {},
        "artifact": {"path": str(served_artifact), "scope": "synthetic served artifact"}})
    package_files = {name: {"sha256": hashlib.sha256(name.encode()).hexdigest(), "bytes": len(name)}
                     for name in ("__init__.py", "cached_unit.py", "serving/runtime_contract.json")}
    source_files = {name: name.encode() for name in package_files}
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, raw in dict(source_files, **{"_dev/example.py": b"synthetic development source"}).items():
            info = tarfile.TarInfo("src/tessera/" + name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    archive_ref = evidence.raw("plugin.tar", buffer.getvalue())
    installed_digest = hashlib.sha256()
    for name, raw in sorted(source_files.items()):
        if name.endswith(".py"):
            installed_digest.update(name.encode() + b"\0" + raw + b"\0")
    installed_sha256 = installed_digest.hexdigest()
    installation = {"registry_base": image, "launcher_declared_image_id": image_id, "core_manifest_sha256": "1" * 64,
                    "core_files_unchanged": 42, "plugin_files": package_files, "plugin_source_commit": "2" * 40,
                    "plugin_archive_sha256": archive_ref["sha256"], "plugin_entrypoints": {"tessera": "tessera.serving:register"}}
    installer = evidence.put("installation.json", installation)
    package = {"schema": "tessera.loaded_package_identity.v1", "package_path": "/installed/tessera",
               "installer_evidence_sha256": installer["sha256"], "encoder_source_sha256": installed_sha256,
               "package_files": package_files, "package_files_unchanged_from_installer": True,
               "module_identity_errors": [], "loaded_tessera_modules": {
                   name: {"file": "/installed/tessera/" + filename, "origin": "/installed/tessera/" + filename,
                          "sha256": package_files[filename]["sha256"]}
                   for name, filename in (("tessera", "__init__.py"), ("tessera.cached_unit", "cached_unit.py"))}}
    post_package = evidence.put("package.json", package)
    runs = {}
    for name, scope in (("native", "native_operator"), ("engine", "full_engine")):
        binary = evidence.raw(name + "-observer.so", (name + " observer bytes").encode())
        source = evidence.raw(name + "-observer.cpp", b"synthetic collector source")
        build = evidence.put(name + "-build.json", {"source_sha256": source["sha256"], "output_sha256": binary["sha256"]})
        harness = evidence.raw(name + "-harness.py", b"synthetic harness source")
        analysis = evidence.raw(name + "-analysis.py", b"synthetic analysis source")
        loaded_path = "/measurement/" + name + "-observer.so"
        base = {"schema": "tessera.native_dense_runtime.v1", "image": image,
                "execution": {"mode": "resident", "execution_mode": "eager", "tensor_parallel": 1},
                "gpu": {"uuid": "synthetic-gpu", "capability": [12, 1]},
                "versions": {"torch": "synthetic"}, "arithmetic": {"tf32": False},
                "source": {"tessera_package_sha256": installed_sha256,
                           "runtime_contract_sha256": package_files["serving/runtime_contract.json"]["sha256"],
                           "harness_sha256": harness["sha256"]},
                "image_declaration": {"record": {"refused": False, "present": True, "gated": True,
                    "pinned": image, "required": image, "reason": "pinned",
                    "resolved_reference": image, "requested": image,
                    "repo_digests": [image], "local_id": image_id, "selection": {"configuration_sha256": config["sha256"]}}},
                "native_libraries": {"/usr/lib/libtorch.so": "5" * 64, loaded_path: binary["sha256"]}}
        observer = {"library_sha256": binary["sha256"], "loaded_path": loaded_path, "analysis_source_sha256": analysis["sha256"]}
        sources = {"harness_sha256": harness}
        if scope == "native_operator":
            base["resource_collector"] = observer
            raw = base
            sources["resource_analysis_source_sha256"] = analysis
            audit = {"native_returncode": 0, "manifest_sha256": "1" * 64, "stock_files_unchanged": 42}
        else:
            raw = {"schema": "tessera.full_engine_runtime.v1", "base": base,
                   "actual_execution": base["execution"], "configuration_sha256": config["sha256"],
                   "loaded_package": package, "execution": {"engine_args": {}, "environment": {}},
                   "source": {"full_engine_worker_sha256": harness["sha256"]},
                   "instrumentation": {"resource_collector": observer}}
            sources["full_engine_worker_sha256"] = harness
            base["native_libraries"]["/usr/lib/engine-extra.so"] = "6" * 64
            audit = {"core_audit_" + phase: {"manifest_sha256": "1" * 64, "unchanged_files": 42}
                     for phase in ("before", "after")}
        runs[name] = {"scope": scope, "runtime_field": None, "runtime": evidence.put(name + "-runtime.json", raw),
                      "installation": dict(installer), "post_core": evidence.put(name + "-audit.json", audit),
                      "post_package": dict(post_package),
                      "instrumentation": {"artifacts": {}, "libraries": [{"role": "resource_collector", "loaded_path": loaded_path,
                          "artifact": binary, "source": source, "build_receipt": build}], "python_sources": sources}}
    relation = {"schema": "prismaquant.runtime_provenance_relation.v1", "configuration": config, "image_manifest": manifest, "runs": runs,
                "package_source": {"archive": archive_ref, "prefix": "src/tessera", "excluded_files": ["_dev/example.py"]},
                "full_engine_run_id": "engine", "production_dependencies": [{"native_run_id": "native",
                    "native_path": "/usr/lib/libtorch.so", "full_engine_path": "/usr/lib/libtorch.so", "sha256": "5" * 64}],
                "full_engine_extra_libraries": {"/usr/lib/engine-extra.so": {"sha256": "6" * 64, "scope": "full_engine"}}}
    return root, json.dumps((relation, context))


@pytest.fixture
def relation_fixture(tmp_path, relation_inputs):
    root, raw = relation_inputs
    for file in root.iterdir():
        if file.is_file():
            shutil.copyfile(file, tmp_path / file.name)
    relation, context = json.loads(raw)
    return Evidence(tmp_path), relation, context


def relation_load(fixture):
    evidence, relation, context = fixture
    context = dict(context, runtime_sha256=identity_sha256(relation))
    return runtime_provenance.load_runtime_relation(
        evidence.put("relation.json", relation), context=parse_runtime_context(context), root=evidence.root)


def test_runtime_relation_preserves_record_and_reports_legacy(relation_fixture):
    _, record, _ = relation_fixture
    old = json.dumps(record, sort_keys=True)
    result = relation_load(relation_fixture)
    assert json.dumps(record, sort_keys=True) == old
    assert result['source_framing']['status'] == 'legacy_framing'
    assert all(run['source_framing']['status'] == 'legacy_framing' for run in result['runs'].values())


def test_runtime_relation_v2_mismatch_is_not_a_legacy_pass(relation_fixture):
    evidence, record, _ = relation_fixture
    run = record['runs']['native']
    package = evidence.get(run['post_package'])
    package['source_profiles'] = {V1: package['encoder_source_sha256'], V2: '0' * 64}
    evidence.replace(run['post_package'], package)
    engine = record['runs']['engine']
    engine['post_package'] = dict(run['post_package'])
    engine_raw = evidence.get(engine['runtime'])
    engine_raw['loaded_package'] = package
    evidence.replace(engine['runtime'], engine_raw)
    with pytest.raises(RuntimePriceError, match='v2.*mismatch'):
        relation_load(relation_fixture)


@pytest.mark.parametrize('kind', ['malformed_v2', 'unknown_profile', 'incoherent_v1'])
def test_runtime_relation_refuses_bad_advertised_package_profiles(relation_fixture, kind):
    evidence, record, _ = relation_fixture
    ref = record['runs']['native']['post_package']
    package = evidence.get(ref)
    profiles = {V1: package['encoder_source_sha256']}
    if kind == 'malformed_v2':
        profiles[V2] = 'not-a-sha'
    elif kind == 'unknown_profile':
        profiles['unknown.source.v2'] = '0' * 64
    else:
        profiles[V1] = '0' * 64
    package['source_profiles'] = profiles
    evidence.replace(ref, package)
    engine = record['runs']['engine']
    engine['post_package'] = dict(ref)
    raw = evidence.get(engine['runtime'])
    raw['loaded_package'] = package
    evidence.replace(engine['runtime'], raw)
    with pytest.raises(RuntimePriceError, match='source.*profile'):
        relation_load(relation_fixture)


def test_runtime_relation_v2_compares_strong_profiles_not_cross_run_v1(relation_fixture):
    evidence, record, _ = relation_fixture
    files = {name: name.encode() for name in
             ('__init__.py', 'cached_unit.py', 'serving/runtime_contract.json')}
    both = {V1: legacy(files), V2: framed(files)}
    package_ref = record['runs']['native']['post_package']
    package = evidence.get(package_ref)
    package['source_profiles'] = both
    evidence.replace(package_ref, package)
    for name, run in record['runs'].items():
        run['post_package'] = dict(package_ref)
        raw = evidence.get(run['runtime'])
        base = raw if name == 'native' else raw['base']
        base['source']['tessera_package_sha256'] = '9' * 64 if name == 'native' else both[V1]
        base['source']['tessera_package_source_profiles'] = {
            V1: base['source']['tessera_package_sha256'], V2: both[V2]}
        if name == 'engine':
            raw['loaded_package'] = package
        evidence.replace(run['runtime'], raw)
    # JSON canonicalization sorts run IDs. Observe the differing native v1
    # before the full-engine metadata, so the pre-fix RED names that gate.
    record['runs']['zengine'] = record['runs'].pop('engine')
    record['full_engine_run_id'] = 'zengine'
    result = relation_load(relation_fixture)
    assert result['source_framing']['status'] == 'framed_v2'
    assert all(run['source_framing']['status'] == 'framed_v2' for run in result['runs'].values())


def test_actual_installed_git_v1_identity_is_unchanged():
    try:
        distribution = metadata.distribution('tessera-quant')
    except metadata.PackageNotFoundError:
        pytest.skip('needs an installed Git-provenanced Tessera distribution')
    direct_url = distribution.read_text('direct_url.json')
    if direct_url is None:
        pytest.skip('needs Tessera Git direct_url.json provenance')
    url = json.loads(direct_url)
    if url.get('vcs_info', {}).get('vcs') != 'git':
        pytest.skip('needs a non-editable Git-provenanced Tessera install')
    commit = url['vcs_info']['commit_id']
    assert len(commit) == 40 and all(c in '0123456789abcdef' for c in commit)
    assert not url.get('dir_info', {}).get('editable', False)
    root = Path(str(distribution.locate_file('tessera'))).resolve()
    # A qualified non-editable install may be shared through a base-venv .pth.
    # Actual file-map and imported encoder ownership define source identity.
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*'))
             if p.is_file() and p.suffix in tessera_reader.SOURCE_SUFFIXES}
    expected = legacy(files)
    assert runtime_provenance._source_digest(files) == expected
    assert tessera_reader._source_tree(root)[0] == expected
    import tessera.cached_unit as installed_encoder
    assert installed_encoder.__file__ is not None
    assert Path(installed_encoder.__file__).resolve().parent == root
    installed_encoder.encoder_source_sha256.cache_clear()
    assert installed_encoder.encoder_source_sha256() == expected
    print(json.dumps({'actual_package': str(root), 'commit': commit,
                      'files': len(files), 'legacy_sha256': expected}, sort_keys=True))


# Moved from test_spaced_json_profile_routing_1884 (PQ #6031).
# Keep default-spaced identity JSON while consolidating its encoding owner.
def test_spaced_profile_addition_keeps_legacy_positional_compact_constructor():
    profile = digests.JsonProfile("legacy-positional", True, True, str)
    assert profile.encoded({"v": "雪", "n": float("nan")}) == br'{"n":NaN,"v":"\u96ea"}'


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, b"{}"),
        ([], b"[]"),
        ({"z": "雪", "a": "é\n\0"}, br'{"a": "\u00e9\n\u0000", "z": "\u96ea"}'),
        (
            {"n": float("nan"), "p": float("inf"), "m": float("-inf"), "z": -0.0},
            b'{"m": -Infinity, "n": NaN, "p": Infinity, "z": -0.0}',
        ),
        ({10: "ten", 2: "two"}, b'{"2": "two", "10": "ten"}'),
        ({"tuple": (True, None, {"b": 2, "a": 1})}, b'{"tuple": [true, null, {"a": 1, "b": 2}]}'),
        ({"s": "\ud800"}, br'{"s": "\ud800"}'),
        ({"x": False, "y": True}, b'{"x": false, "y": true}'),
    ],
)
def test_named_spaced_profile_literal_bytes_and_streamed_hash(value, expected):
    profile = digests.DIRECT_ASCII_SPACED_LAX
    assert profile.text(value) == expected.decode("utf-8")
    assert profile.encoded(value) == expected
    expected_sha = hashlib.sha256(expected).hexdigest()
    assert profile.sha256(value) == expected_sha
    assert profile.sha256_streamed(value) == expected_sha


def test_named_spaced_profile_does_not_redefine_the_compact_encoders():
    spaced = digests.DIRECT_ASCII_SPACED_LAX
    assert spaced.name == "direct-ascii-spaced-lax"
    assert spaced.separators == (", ", ": ")
    assert spaced.ensure_ascii is True and spaced.allow_nan is True
    assert spaced.default is None
    for compact in (
        digests.DIRECT_UTF8_STRICT, digests.DIRECT_ASCII_STRICT,
        digests.DIRECT_ASCII_LAX, digests.DIRECT_ASCII_LAX_DEFAULT_STR,
    ):
        assert compact.separators == (",", ":")
    value = {"a": 1, "b": 2}
    assert spaced.encoded(value) == b'{"a": 1, "b": 2}'
    assert digests.DIRECT_ASCII_LAX.encoded(value) == b'{"a":1,"b":2}'
    assert spaced.sha256(value) != digests.DIRECT_ASCII_LAX.sha256(value)


@pytest.mark.parametrize("value", [object(), {("tuple",): 1}, {1: "int", "s": "str"}])
def test_named_spaced_profile_keeps_native_type_refusals_without_fallback(value):
    with pytest.raises(TypeError) as old_refusal:
        json.dumps(value, sort_keys=True)
    with pytest.raises(TypeError) as shared_refusal:
        digests.DIRECT_ASCII_SPACED_LAX.text(value)
    assert str(shared_refusal.value) == str(old_refusal.value)
    assert shared_refusal.value.__cause__ is None


def test_named_spaced_profile_keeps_circular_reference_refusal():
    value = []
    value.append(value)
    with pytest.raises(ValueError) as refused:
        digests.DIRECT_ASCII_SPACED_LAX.text(value)
    assert str(refused.value) == "Circular reference detected"
    assert refused.value.__cause__ is None
