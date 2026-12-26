"""The fanout must execute the sealed source in its declared rootless Podman runtime."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from prismaquant import tessera_campaign_rows as campaign_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from container_admission import ADMISSION, CIDFILE, stub_launch, with_admission
from container_inspection_fixture import inspection


def spec():
    return {
        "model": "/mnt/shared/model", "cwd": "/original/checkout",
        "python": "python3", "campaign_argv": [],
        "env": {"PYTHONPATH": ".:/producer/src", "OMP_NUM_THREADS": "4"},
        "container": {"image": "qualified:fixed", "mounts": [
            {"source": "/mnt/shared", "target": "/mnt/shared"},
            {"source": "/producer", "target": "/producer", "readonly": True},
        ]},
    }


def test_container_row_keeps_row_arguments_and_declared_runtime():
    row = campaign_rows.campaign_row(spec(), ["--units", "/mnt/shared/units.json"],
                        mem_gb=48, timeout_s=600)
    assert row["argv"][:3] == ["python3", "-m", "tools.tessera_campaign_container"]
    cut = row["argv"].index("--")
    assert row["argv"][cut + 1:] == [
        "python3", "-u", "-m", "prismaquant.tessera_campaign",
        "--units", "/mnt/shared/units.json"]
    assert json.loads(row["argv"][4])["container"] == spec()["container"]
    assert row["demand"] == {"gpu": 1, "cpu": 4, "mem_gb": 48}
    assert row["retry_safe"] is True
    assert row["container_images"] == ["qualified:fixed"]
    assert "progress_phases" not in row


def test_declared_checkout_mount_matches_native_admission():
    source = ADMISSION["source"]
    mount = dict(source=source["checkout"], commit=source["commit"], target="/workspace", readonly=True)
    data = dict(container={"image": "fixture"}, env={"PYTHONPATH": "/workspace"}, checkout_mount=mount)
    def command():
        return _runner().podman_command(data, ["python3"], cwd=source["checkout"], admission=ADMISSION,
                                        cidfile=CIDFILE, image_id="sha256:"+"a"*64)
    assert command().count("type=bind,src=/worker/snapshot,dst=/workspace,readonly") == 1
    for change in [dict(commit="f"*40), dict(source="/another"), dict(readonly=False), dict(target="/elsewhere")]:
        data["checkout_mount"] = mount | change
        with pytest.raises(RuntimeError, match="differs from the admitted source"):
            command()
    data.update(checkout_mount=mount, env={"PYTHONPATH": "/other"})
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        command()


def test_container_uses_worker_snapshot_and_native_cpuset_without_shell():
    runner = importlib.import_module("tools.tessera_campaign_container")
    argv = runner.podman_command(spec(), ["python3", "a path;$(touch bad)"],
                                 cwd="/worker/snapshot", admission=ADMISSION, cidfile=CIDFILE,
                                 image_id="sha256:resolved")
    assert argv[:2] == [runner.PODMAN, "create"]
    assert argv[argv.index("--cidfile") + 1] == CIDFILE
    for flag in ("--pull=never", "--cgroups=disabled", "--network=none", "--env-host=false"):
        assert flag in argv
    assert argv[argv.index("--cpuset-cpus") + 1] == "21,22,23,30"
    assert ("--user=0:0" in argv) or ("--userns=keep-id" in argv and "--user=1000:1000" in argv)
    assert "type=bind,src=/worker/snapshot,dst=/workspace,readonly" in argv
    assert not any("/original/checkout" in arg for arg in argv)
    assert "PYTHONPATH=.:/producer/src" in argv
    assert "type=bind,src=/producer,dst=/producer,readonly" in argv
    assert argv[-3:] == ["sha256:resolved", "python3", "a path;$(touch bad)"]
    assert "docker" not in " ".join(argv) and "--gpus" not in argv and "--device" not in argv


def test_native_publication_identity_crosses_the_explicit_container_environment():
    runner = importlib.import_module("tools.tessera_campaign_container")
    environ = {"FLUX_JOB_ID": "123", "OUT": "/mnt/shared/jobs/owned", "API_TOKEN": "private"}
    argv = runner.podman_command(spec(), ["python3"], cwd="/worker/snapshot",
        admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved", environ=environ)
    forwarded = dict(argv[index + 1].split("=", 1) for index, value in enumerate(argv) if value == "--env")
    assert forwarded["FLUX_JOB_ID"] == "123"
    assert forwarded["OUT"] == environ["OUT"]
    assert "API_TOKEN" not in forwarded


EP = dict(ep_size=2, nodes=2, hosts=["worker0", "worker1"], master_addr="worker0", master_port=29501,
          rank=1, world_size=2, local_rank=0)


@pytest.fixture
def ep_launch(monkeypatch, tmp_path):
    runner = _runner()
    source = ADMISSION["source"]
    directory = tmp_path / "worker1"
    directory.mkdir()
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "worker1.example")
    monkeypatch.setitem(runner._spec_contract, "validate_pact_mounts", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "_select_pact_local_cache_parent", lambda: str(tmp_path))
    mount = dict(source=source["checkout"], commit=source["commit"], target="/workspace", readonly=True)
    env = dict(FLUX_JOB_NNODES="2", FLUX_TASK_RANK="1", FLUX_TASK_LOCAL_ID="0", CUDA_VISIBLE_DEVICES="0",
               MASTER_PORT="1234", NCCL_DEBUG="INFO", API_TOKEN="private")

    def launch(stage="stage2", *, single=False, owned=False, environment=None, **fields):
        request = dict(pact_stage=stage, container=dict(image="fixture"), checkout_mount=mount,
                       env=runner._spec_contract["pact_container_environment"](stage, "fixture"), **fields)
        command = ["python3", "-m", runner._spec_contract["PACT_MODULE"], stage, "/job", "/result"]
        admission = with_admission(gpus=1, record_dir=str(directory))
        if not single:
            admission["hosts"] = ("worker0", "worker1")
        kwargs = dict(cwd=source["checkout"], image_id="sha256:" + "b" * 64,
                      admission=admission, environ=env | (environment or {}))
        if owned:
            return runner.run_owned_container(request, command, record_dir=directory, content_sha256=None, **kwargs)
        return runner.podman_command(request, command, cidfile=CIDFILE, **kwargs)
    return launch


def test_network_is_off_without_multi_host_serving_admission(ep_launch):
    for stage in sorted(_runner()._spec_contract["PACT_CONTAINER_STAGES"]):
        serving = stage in ("stage2", "stage4")
        argv = ep_launch(stage, single=serving)
        assert "--network=none" in argv and "--env-host=false" in argv and "--network=host" not in argv
        assert not any(arg.startswith(("MASTER_", "NCCL_", "RANK=", "WORLD_SIZE=")) for arg in argv)
        with pytest.raises(RuntimeError, match="distributed"):
            ep_launch(stage, single=serving, distributed=EP)
    with pytest.raises(RuntimeError, match="network"):
        ep_launch(network="host")


def test_serving_network_rejects_foreign_or_malformed_requests(ep_launch, monkeypatch):
    for change in (dict(ep_size=0), dict(ep_size=3), dict(ep_size=True), dict(nodes=1), dict(world_size=3), dict(rank=True),
                   dict(nodes=3, world_size=3), dict(ep_size=1, nodes=1, world_size=1, rank=0), dict(rank=2),
                   dict(rank=0), dict(local_rank=-1), dict(hosts=["worker0", "other"]), dict(hosts=["worker1"] * 2),
                   dict(master_addr="bad host"), dict(master_addr="a\0b"), dict(env={"LD_PRELOAD": "bad"}),
                   dict(env={"NCCL_IB_HCA": "a\nB=x"}), dict(env={"RANK": "0"}), dict(extra=True),
                   *(dict(master_port=p) for p in (True, 0, 1023, 65536, 70000, "1024"))):
        with pytest.raises(RuntimeError, match="distributed"):
            ep_launch(distributed=EP | change)
    with pytest.raises(RuntimeError, match="dimensions"):
        ep_launch(distributed=dict(EP, ep_size=1, local_rank=1), environment=dict(FLUX_TASK_LOCAL_ID="1"))
    for change in (dict(FLUX_JOB_NNODES="1"), dict(FLUX_TASK_RANK="0"), dict(FLUX_TASK_LOCAL_ID="1")):
        with pytest.raises(RuntimeError, match="Flux"):
            ep_launch(distributed=EP, environment=change)
    for path in ("/dev/kfd", "/dev/infiniband/../kfd", "/dev/infiniband/absent"):
        with pytest.raises(RuntimeError, match="RDMA"):
            ep_launch(distributed=dict(EP, rdma_devices=[path]))
    monkeypatch.setattr(_runner().socket, "gethostname", lambda: "worker0")
    with pytest.raises(RuntimeError, match="Flux"):
        ep_launch(distributed=EP)


@pytest.mark.parametrize("ep", [1, 2])
@pytest.mark.parametrize("stage,mode,device", [("stage2", "host", "/dev/infiniband"), ("stage4", "host", "/dev/infiniband/uverbs0"),
                                                ("stage4", "none", "/dev/infiniband"), ("stage2", "host", "/dev/kfd")])
def test_network_is_explicit_and_recorded_before_create(ep_launch, monkeypatch, tmp_path, stage, mode, device, ep):
    from types import SimpleNamespace

    ib, cid = "/dev/infiniband", "a" * 64
    tuning = dict(NCCL_IB_DISABLE="0", NCCL_SOCKET_IFNAME="=eth0", NCCL_IB_HCA="mlx5_0",
                  GLOO_SOCKET_IFNAME="eth0", UCX_NET_DEVICES="mlx5_0:1")
    config = dict(EP, ep_size=ep, env=tuning, rdma_devices=[ib])
    is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda p: str(p) == ib or is_dir(p))
    directory = tmp_path / "worker1"
    record = directory / "container.json"

    def podman(argv, **kwargs):
        if argv[1] == "create":
            assert json.loads(record.read_bytes())["network"] == "host"
            assert {"--network=host", "--env-host=false", "--cgroups=disabled", "--device=" + ib} <= set(argv)
            assert "--network=none" not in argv
            forwarded = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--env"]
            distributed = [v for v in forwarded if v.startswith(("MASTER_", "RANK=", "WORLD_SIZE=", "LOCAL_RANK=",
                                                                 "NCCL_", "GLOO_", "UCX_", "API_TOKEN="))]
            assert sorted(distributed) == sorted(["MASTER_ADDR=worker0", "MASTER_PORT=29501", "RANK=1",
                                                  "WORLD_SIZE=2", "LOCAL_RANK=0", *(f"{k}={v}" for k, v in tuning.items())])
            Path(argv[argv.index("--cidfile") + 1]).write_text(cid)
        host = dict(NetworkMode=mode, CpusetCpus="21,22,23,30", Devices=[dict(PathOnHost=device, PathInContainer=device)])
        return subprocess.CompletedProcess(argv, int(argv[1] == "container"),
                                           json.dumps([dict(Id=cid, Image="b" * 64, HostConfig=host)]), "")

    monkeypatch.setattr(subprocess, "run", podman)
    allowed = mode == "host" and device != "/dev/kfd"
    def start(argv):
        assert allowed and argv[1] == "start"
        return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", start)
    code = ep_launch(stage, owned=True, distributed=config)
    assert code == (0 if allowed else _runner().EXIT_CREATE_FAILED)
    saved = json.loads(record.read_bytes())
    assert saved["removed"] and saved["cidfile"] == str(directory / "container.cid")
    assert {k: saved[k] for k in EP} == dict(EP, ep_size=ep) and saved["network"] == "host"


def test_native_admission_refuses_before_namespace_directories_are_created(monkeypatch):
    runner = importlib.import_module("tools.tessera_campaign_container")
    touched = []
    monkeypatch.setattr(runner, "validate_namespace_launch", lambda *a, **kw: touched.append("namespace"))
    def refuse(_environ):
        raise RuntimeError("unadmitted")
    monkeypatch.setattr(runner, "native_admission", refuse)
    with pytest.raises(RuntimeError, match="unadmitted"):
        runner.main(["--spec", json.dumps(spec()), "--", "python3"])
    assert touched == []


def _argv_with_budget(budget, admission=ADMISSION):
    runner = importlib.import_module("tools.tessera_campaign_container")
    declared = spec()
    if budget is not _ABSENT:
        declared["box_memory_gb"] = budget
    return runner.podman_command(declared, ["python3"], cwd="/worker/snapshot",
                                 admission=admission, cidfile=CIDFILE, image_id="sha256:resolved")


_ABSENT = object()


def test_a_declared_budget_within_the_admission_is_recorded_not_kernel_enforced():
    """D1 (probe job fV3wqkMnFq): with ``--cgroups=disabled`` podman accepts ``--memory``
    but does not enforce it, so none is emitted and ``HostConfig.Memory`` is never evidence.
    The bound is the job unit's; the declared cap only has to fit the admitted memory."""
    argv = _argv_with_budget(10)
    assert "--memory" not in argv and "--memory-swap" not in argv


def test_a_declared_budget_above_the_admission_is_refused():
    with pytest.raises(RuntimeError, match="104 GiB exceeds the admitted 16 GiB"):
        _argv_with_budget(104)


def test_a_spec_declaring_no_budget_keeps_the_previous_invocation():
    """Every row that ran before this existed declared none."""
    argv = _argv_with_budget(_ABSENT)
    assert "--memory" not in argv and "--memory-swap" not in argv


@pytest.mark.parametrize("budget", [0, -4, True, "104", float("nan")])
def test_an_unusable_memory_budget_is_refused_not_coerced(budget):
    """A cap that cannot be a cap is a fail-closed error, never a default."""
    with pytest.raises(RuntimeError, match="must be a positive number of GiB"):
        _argv_with_budget(budget)


def _argv_with_fields(cpu_gb=_ABSENT, box_gb=_ABSENT):
    runner = importlib.import_module("tools.tessera_campaign_container")
    declared = spec()
    if cpu_gb is not _ABSENT:
        declared["cpu_memory_gb"] = cpu_gb
    if box_gb is not _ABSENT:
        declared["box_memory_gb"] = box_gb
    return runner.podman_command(declared, ["python3"], cwd="/worker/snapshot",
                                 admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved")


def test_the_container_cap_is_the_cpu_field_not_the_box_capacity():
    """``cpu_memory_gb`` is what the container may charge; ``box_memory_gb`` is capacity."""
    big = with_admission(memory_gib=64)
    runner = importlib.import_module("tools.tessera_campaign_container")
    declared = spec()
    declared["cpu_memory_gb"], declared["box_memory_gb"] = 34, 114
    runner.podman_command(declared, ["python3"], cwd="/worker/snapshot", admission=big,
                          cidfile=CIDFILE, image_id="sha256:resolved")
    with pytest.raises(RuntimeError, match="34 GiB exceeds the admitted 16 GiB"):
        _argv_with_fields(cpu_gb=34, box_gb=114)


def test_a_spec_sealed_before_the_cpu_field_keeps_its_old_cap():
    """Backwards: v3 and every earlier spec declared only box_memory_gb."""
    with pytest.raises(RuntimeError, match="104 GiB exceeds the admitted 16 GiB"):
        _argv_with_fields(cpu_gb=_ABSENT, box_gb=104)


def test_host_adapter_needs_no_prismaquant_dependencies_and_forwards_no_progress(tmp_path):
    """The host launcher must build its container argv before importing the pinned image.

    Sparklina's minimal action interpreter deliberately has no
    ``compressed_tensors``.  Before #601 importing this module initialized
    ``prismaquant`` first and failed there, even though that dependency belongs
    to the qualified container.  ``-S`` also makes this a minimal interpreter
    check rather than accidentally satisfying the dependency from site-packages.
    """

    root = Path(__file__).resolve().parents[1]
    script = f"""
import json
import os
import sys
sys.path.insert(0, {str(root)!r})
from tools import tessera_campaign_container as runner
spec = {json.dumps(spec())!r}
environ = {{
    "PRISMABUILD_ACTION_PROGRESS_PATH": "/mnt/shared/queue/k.progress",
    "PRISMABUILD_ACTION_PROGRESS_TOKEN": "minted-token",
}}
admission = {json.dumps(ADMISSION)!r}
argv = runner.podman_command(json.loads(spec), ["python3"], cwd="/snapshot",
                            admission=json.loads(admission), cidfile={CIDFILE!r},
                            image_id="sha256:resolved", environ=environ)
assert not any("PRISMABUILD_ACTION_PROGRESS" in part for part in argv)
assert not hasattr(runner, "progress_environment")
"""
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run([sys.executable, "-S", "-c", script],
                               cwd=tmp_path, env=environment,
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_host_launcher_validates_with_the_package_spec_contract():
    """One owner: the launcher runs the planners' contract, loaded by path."""
    from prismaquant import campaign_container_spec as contract

    runner = importlib.import_module("tools.tessera_campaign_container")
    assert (Path(runner.validate_container.__code__.co_filename).resolve()
            == Path(contract.__file__).resolve())
    for name in ("SAFE_PATH_ENV", "CHECKOUT_COMMIT_ENV",
                 "BOUNDED_CAPTURE_ENV", "GPU_RUNTIME_FLAGS", "DEFAULT_GPU_RUNTIME"):
        assert getattr(runner, name) == getattr(contract, name), name


@pytest.mark.parametrize("target", ["/", "/workspace", "/workspace/tools", "/mnt/../workspace"])
def test_spec_refuses_mounts_that_hide_the_sealed_source(tmp_path, target):
    data = spec()
    data["container"]["mounts"][0]["target"] = target
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="workspace|canonical"):
        campaign_rows.load_spec(path)


def test_host_rows_remain_direct():
    data = spec()
    del data["container"]
    assert campaign_rows.campaign_row(data, [], mem_gb=40, timeout_s=60)["argv"] == [
        "python3", "-u", "-m", "prismaquant.tessera_campaign"]


@pytest.mark.parametrize('container', [False, True])
def test_materialization_row_preserves_its_subcommand_and_resource_demand(container):
    data = spec()
    data['env']['MIMALLOC_PURGE_DELAY'] = '10'
    data['cpus'] = 2
    data['tags'] = ['gb10']
    if not container:
        del data['container']
    arguments = ['run', '--plan', '/mnt/shared/plan.json', '--group', '0',
                 '--anchor-batch-size', '2']
    row = campaign_rows.campaign_row(data, arguments, module='prismaquant.tessera_materialization',
                        mem_gb=48, timeout_s=600)
    command = ['python3', '-u', '-m', 'prismaquant.tessera_materialization', *arguments]
    if container:
        assert row['argv'][:4] == [
            'python3', '-m', 'tools.tessera_campaign_container', '--spec']
        assert json.loads(row['argv'][4]) == {
            'container': data['container'], 'env': data['env']}
        assert row['argv'][5:] == ['--', *command]
    else:
        assert row['argv'] == command
    assert row['demand'] == {'gpu': 1, 'cpu': 2, 'mem_gb': 48}
    assert row['env'] == data['env']
    assert row['tags'] == ['gb10']
    assert row['timeout_s'] == 600
    assert row['retry_safe'] is True


def test_actual_image_content_cannot_be_overridden_and_cpu_mode_requests_no_gpu():
    runner = importlib.import_module('tools.tessera_campaign_container')
    data = spec()
    argv = runner.podman_command(data, ['python3'], cwd='/snapshot', admission=ADMISSION, cidfile=CIDFILE,
        image_id='sha256:resolved', content_sha256='a'*64)
    assert '--gpus' not in argv
    assert 'PRISMAQUANT_CONTAINER_CONTENT_SHA256='+'a'*64 in argv
    data['env']['PRISMAQUANT_CONTAINER_CONTENT_SHA256'] = 'b'*64
    with pytest.raises(RuntimeError, match='inspected launcher'):
        runner.validate_container(data)


def test_spec_cannot_supply_the_checkout_commit():
    runner = _runner()
    data = spec()
    data['env'][runner.CHECKOUT_COMMIT_ENV] = 'a' * 40
    with pytest.raises(RuntimeError, match='inspected launcher'):
        runner.validate_container(data)


def _git_checkout(root):
    """A committed checkout with a tracked package file; returns its HEAD."""
    (root / 'prismaquant').mkdir(parents=True)
    (root / 'prismaquant' / 'x.py').write_text('X = 1\n')
    env = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
           'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t', 'HOME': str(root)}
    for args in (['init', '-q'], ['add', '-A'], ['commit', '-q', '-m', 'seal']):
        subprocess.run(['git', '-C', str(root), *args], check=True, env=env, capture_output=True)
    return subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True,
                          capture_output=True, text=True).stdout.strip()


def test_checkout_commit_is_read_on_the_host_and_refuses_changed_package_bytes(tmp_path):
    """The container has no git; the launcher reads HEAD and performs the exactness check.

    ``PRISMAQUANT_IDENTITY_GIT_COMMIT`` also disables ``aura_provenance``'s
    checkpoint-owner ``git diff`` check inside the container, so a checkout
    whose tracked package bytes differ from HEAD must be refused here, before a commit the
    bytes do not match is stamped on a checkpoint.
    """
    runner = _runner()
    assert runner.checkout_commit(str(tmp_path)) is None
    root = tmp_path / 'checkout'
    head = _git_checkout(root)
    assert runner.checkout_commit(str(root)) == head
    argv = runner.podman_command(spec(), ['python3'], cwd=str(root), admission=ADMISSION, cidfile=CIDFILE,
                                 image_id='sha256:resolved', checkout_commit=head)
    assert f'{runner.CHECKOUT_COMMIT_ENV}={head}' in argv
    assert not any(item.startswith(runner.CHECKOUT_COMMIT_ENV) for item in
                   runner.podman_command(spec(), ['python3'], cwd=str(root), admission=ADMISSION, cidfile=CIDFILE,
                                         image_id='sha256:resolved'))
    # An untracked file is not part of a commit; the package digest covers it.
    (root / 'prismaquant' / 'untracked.py').write_text('U = 1\n')
    assert runner.checkout_commit(str(root)) == head
    (root / 'prismaquant' / 'x.py').write_text('X = 2\n')
    with pytest.raises(RuntimeError, match='differ from that commit'):
        runner.checkout_commit(str(root))
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/nowhere\n')
    with pytest.raises(RuntimeError, match='cannot read|no commit'):
        runner.checkout_commit(str(root))


def test_main_hands_the_checkout_commit_to_the_container(monkeypatch, tmp_path, capsys):
    runner = _runner()
    launched = []
    monkeypatch.setattr(runner, 'inspect_or_load', lambda container: [inspection()])
    monkeypatch.setattr(runner, 'verify_pinned_import', lambda *args, **kwargs: {})
    stub_launch(monkeypatch, runner, launched)
    data = spec()
    data['container'].pop('archive', None)
    root = tmp_path / 'checkout'
    head = _git_checkout(root)
    monkeypatch.chdir(root)
    assert runner.main(['--spec', json.dumps(data), '--', 'python3', '-c', 'pass']) == 0
    assert f'{runner.CHECKOUT_COMMIT_ENV}={head}' in launched[0]
    assert json.loads(capsys.readouterr().out.splitlines()[0])['checkout_commit'] == head


def test_image_archive_requires_content_digest_and_refuses_changed_bytes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    runner = importlib.import_module('tools.tessera_campaign_container')
    data = spec()
    path = tmp_path/'image.tar'
    path.write_bytes(b'changed archive')
    data['container']['archive'] = dict(path=str(path), sha256='a'*64)
    with pytest.raises(RuntimeError, match='image content digest'):
        runner.validate_container(data)
    data['container']['content_sha256'] = 'b'*64
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        assert argv[:3] == [runner.PODMAN, 'image', 'inspect']
        return SimpleNamespace(returncode=1, stdout='', stderr='absent')
    monkeypatch.setattr(runner.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='archive bytes changed'):
        runner.inspect_or_load(data['container'])
    assert len(calls) == 1


def _runner():
    return importlib.import_module('tools.tessera_campaign_container')


def test_a_cpu_admission_withholds_the_device_whatever_the_spec_says():
    """Only the native admission decides. An empty or granting CUDA_VISIBLE_DEVICES is not consulted."""
    for environ in ({}, {'CUDA_VISIBLE_DEVICES': ''}, {'CUDA_VISIBLE_DEVICES': '0'}):
        attached, reason = _runner().gpu_attachment(ADMISSION, environ)
        assert attached is False and 'no GPU' in reason


def test_a_gpu_admission_attaches_only_the_assigned_cdi_device():
    argv = _runner().podman_command(spec(), ['python3'], cwd='/checkout', image_id='sha256:' + 'a' * 64,
        admission=with_admission(gpus=1), cidfile='/cid', environ={'CUDA_VISIBLE_DEVICES': '1'})
    assert argv[argv.index('--device') + 1] == 'nvidia.com/gpu=1'
    for environ in ({}, {'CUDA_VISIBLE_DEVICES': ''}, {'CUDA_VISIBLE_DEVICES': '0,1'}):
        with pytest.raises(RuntimeError, match='exactly one CUDA_VISIBLE_DEVICES index'):
            _runner().gpu_attachment(with_admission(gpus=1), environ)


def test_a_malformed_admission_is_refused():
    runner = _runner()
    for bad in ({}, {**ADMISSION, 'schema': 'other'}, {**ADMISSION, 'affinity': []},
                {**ADMISSION, 'affinity': [3, 1]}, {k: v for k, v in ADMISSION.items() if k != 'gpus'}):
        with pytest.raises(RuntimeError, match='admission is missing or malformed'):
            runner.gpu_attachment(bad, {})


def test_main_withholds_the_device_and_launches_with_the_native_cpuset(monkeypatch, tmp_path):
    """The same property through the real entry point, on the argv it would run."""

    runner = _runner()
    launched = []
    monkeypatch.setattr(runner, 'inspect_or_load', lambda container: [inspection()])
    stub_launch(monkeypatch, runner, launched)
    data = spec()
    data['container'].pop('archive', None)
    # main() also refuses a launch that would import PrismaQuant from the
    # sealed checkout rather than the pinned mount (#519), so this row names a
    # pinned tree it can actually reach.
    pinned, checkout = tmp_path / 'pinned', tmp_path / 'checkout'
    for root in (pinned, checkout):
        (root / 'prismaquant').mkdir(parents=True)
        (root / 'prismaquant' / '__init__.py').write_text(f'TREE = {root.name!r}\n')
    data['container']['mounts'] = [
        {'source': str(pinned), 'target': str(pinned), 'readonly': True}]
    data['env']['PYTHONPATH'] = str(pinned)
    monkeypatch.chdir(checkout)
    assert runner.main(['--spec', json.dumps(data), '--', 'python3', '-c', 'pass']) == 0
    argv = launched[0]
    assert '--gpus' not in argv and '--device' not in argv
    assert argv[argv.index('--cpuset-cpus') + 1] == '21,22,23,30'


def test_no_launch_without_a_native_job(monkeypatch):
    runner = _runner()
    monkeypatch.delenv('FLUX_JOB_ID', raising=False)
    monkeypatch.delenv('OUT', raising=False)
    with pytest.raises(RuntimeError, match='admitted native job'):
        runner.native_admission({})


def test_pb_context_is_never_forwarded():
    runner = _runner()
    retired = ('PRISMABUILD_ACTION_KEY', 'PRISMABUILD_ACTION_NONCE', 'PRISMABUILD_ACTION_SCOPE',
               'PRISMABUILD_READER_HELPER_ROOT', 'PRISMABUILD_QUEUE_ROOT',
               'PRISMABUILD_ACTION_PROGRESS_PATH', 'PRISMABUILD_ACTION_PROGRESS_TOKEN',
               'PRISMABUILD_LOCAL_SCRATCH_IO', 'PRISMABUILD_LOCAL_SCRATCH_PAIRS')
    argv = runner.podman_command(spec(), ['python3'], cwd='/snapshot', admission=ADMISSION,
                                 cidfile=CIDFILE, image_id='sha256:x',
                                 environ={name: 'x' for name in retired})
    assert not any(name in part for part in argv for name in retired)
    assert not hasattr(runner, 'reader_context_environment')


def test_only_the_listed_ambient_names_are_read(tmp_path):
    runner = _runner()

    class Recording(dict):
        seen = None

        def get(self, key, default=None):
            self.seen.add(key)
            return super().get(key, default)

        def __contains__(self, key):
            self.seen.add(key)
            return super().__contains__(key)

        def __getitem__(self, key):
            self.seen.add(key)
            return super().__getitem__(key)

    environ = Recording({'SECRET_TOKEN': 'x', 'HOME': '/home/x', 'PATH': '/bin'})
    environ.seen = set()
    runner.podman_command(spec(), ['python3'], cwd='/snapshot', admission=ADMISSION,
                          cidfile=CIDFILE, image_id='sha256:x', environ=environ)
    assert environ.seen <= set(runner.AMBIENT_SETTINGS), sorted(environ.seen - set(runner.AMBIENT_SETTINGS))


# --- #6312 item 2: a Stage B spill reaches the rdma scratch tiers that its launch declares

RAM = {"source": "/ram", "target": "/ram"}


def _spill_launch(tiers, mounts):
    """A Stage B spec with its spill root on a local disk, and the environment that its row seals."""
    runner = _runner()
    sealed = {runner.STAGE_B_SPILL_ENV[0]: "/nvme/scratch/spill", runner.STAGE_B_SPILL_ENV[1]: "4096",
              runner.SCRATCH_TIERS_ENV: tiers if isinstance(tiers, str) else json.dumps(tiers)}
    data = spec()
    data["container"]["mounts"] = [{"source": "/nvme/scratch", "target": "/nvme/scratch"}, *mounts]
    data["env"].update(sealed)
    return runner, data, sealed


def test_a_stage_b_launch_gets_the_rdma_tier_bind_and_the_tier_list():
    ram = "/mnt/shared/ram/spill"  # an NFS over RDMA RAM disk can be below the read-only bind of /mnt/shared
    tiers = [dict(path="/nvme/other", bytes_per_second=1.5e9),  # a local tier is not a spill home: it needs no bind
             dict(path=ram, bytes_per_second=11e9, rdma=True, max_bytes=1 << 30)]
    runner, data, sealed = _spill_launch(tiers, [{"source": "/mnt/shared", "target": "/mnt/shared", "readonly": True},
                                                 {"source": ram, "target": ram}])
    # The dispatcher builds the row environment from the spec alone; the launcher then finds the list in its own.
    assert runner.local_scratch_request_environment(data) == sealed
    argv = runner.podman_command(data, ["python3"], cwd="/worker/snapshot", admission=ADMISSION, cidfile=CIDFILE,
                                 image_id="sha256:x", environ=sealed)
    assert argv[argv.index(f"type=bind,src={ram},dst={ram}") - 1] == "--mount"
    assert argv[argv.index(f"{runner.SCRATCH_TIERS_ENV}={json.dumps(tiers)}") - 1] == "--env"
    spill_only = {name: sealed[name] for name in runner.STAGE_B_SPILL_ENV}
    for launch in (spill_only, spill_only | {runner.SCRATCH_TIERS_ENV: "[]"}):  # not the list that the spec holds
        with pytest.raises(RuntimeError, match="disagrees with the sealed launch"):
            runner.local_scratch_environment(data, launch)
    del data["env"][runner.SCRATCH_TIERS_ENV]  # the launch alone can hold the list, as it can hold the spill root
    assert runner.local_scratch_environment(data, sealed) == sealed
    data["env"][runner.SCRATCH_TIERS_ENV] = sealed[runner.SCRATCH_TIERS_ENV]
    # Without a declared spill the list is not this rule's: a PACT stage checks its own tiers.
    del data["env"][runner.STAGE_B_SPILL_ENV[0]], data["env"][runner.STAGE_B_SPILL_ENV[1]]
    assert runner.local_scratch_request_environment(data) == {}


@pytest.mark.parametrize("tier, mounts, match", [
    ({}, [], "writable identity bind"),
    ({}, [RAM | {"readonly": True}], "writable identity bind"),
    ({}, [{"source": "/elsewhere", "target": "/ram"}], "writable identity bind"),
    ({}, [RAM, {"source": "/x", "target": "/ram/tier/inner"}], "nested container mounts"),
    ({}, [RAM, {"source": "/ram/tier/inputs", "target": "/inputs", "readonly": True}], "source of a read-only mount"),
    ({"max_bytes": "64"}, [RAM], "positive byte ceiling"),
    ({"max_bytes": 0}, [RAM], "positive byte ceiling"),
    ({"max_bytes": True}, [RAM], "positive byte ceiling"),
    ({"path": "/ram/../nvme/scratch"}, [RAM], "canonical absolute root"),
    ({"path": "/mnt/shared"}, [{"source": "/mnt/shared", "target": "/mnt/shared"}], "canonical absolute root"),
    ({"path": 7}, [RAM], "canonical absolute root"),
    ({"path": "/mnt/shared/tessera-pins/ram"}, [{"source": "/mnt/shared", "target": "/mnt/shared"}], "overlaps the Tessera pins"),
    ({"path": "/nvme/scratch/spill/ram"}, [], "other scratch"),
    ({"path": "/nvme/scratch"}, [], "other scratch"),
])
def test_an_rdma_tier_without_its_own_writable_identity_bind_refuses_the_launch(tier, mounts, match):
    declared = {"path": "/ram/tier", "rdma": True, "max_bytes": 1 << 20, "bytes_per_second": 11e9} | tier
    runner, data, sealed = _spill_launch([declared], mounts)
    with pytest.raises(RuntimeError, match=match):
        runner.local_scratch_environment(data, sealed)
    with pytest.raises(RuntimeError, match=match):
        runner.podman_command(data, ["python3"], cwd="/worker/snapshot", admission=ADMISSION, cidfile=CIDFILE,
                              image_id="sha256:x", environ=sealed)


@pytest.mark.parametrize("tiers", ["{", "7", '{"path": "/ram/tier"}', '[{"rdma": true, "max_bytes": 4096}]',
                                   '[{"rdma": true, "path": "/ram/tier"}]', '["/ram/tier"]'])
def test_a_tier_list_that_is_not_a_list_of_tier_objects_refuses_the_launch(tiers):
    runner, data, sealed = _spill_launch(tiers, [RAM])
    with pytest.raises(RuntimeError, match="must be a JSON list of objects"):
        runner.local_scratch_environment(data, sealed)


def test_an_rdma_tier_behind_a_symlink_refuses_the_launch(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    tier = dict(path=str(tmp_path / "link" / "tier"), rdma=True, max_bytes=4096)
    runner, data, sealed = _spill_launch([tier], [{"source": str(tmp_path), "target": str(tmp_path)}])
    with pytest.raises(RuntimeError, match="scratch path contains a symlink"):
        runner.local_scratch_environment(data, sealed)


# --- the bounded capture environment the pass requires before it touches CUDA

def _bounded_spec(**env_overrides):
    data = spec()
    data["container"]["image"] = "qualified:fixed"
    data["cpu_memory_gb"] = 21
    data["env"] = {**data["env"], **env_overrides}
    return data


def test_the_two_bounded_capture_constants_cannot_drift():
    """The launcher's copy is compared against the pass's, so it cannot go stale.

    ``require_bounded_capture_environment`` is called at the joint pass's first
    bounded step -- minutes into loading the model on this campaign -- so a
    launcher that supplied a stale value would kill a run that had already paid
    for its loader. This is the comparison that makes the host-side copy safe.
    """
    from prismaquant import autoscale

    assert _runner().BOUNDED_CAPTURE_ENV == autoscale.BOUNDED_CAPTURE_ENV


def test_the_launcher_supplies_the_bounded_capture_environment(tmp_path):
    """A sealed spec that omits the names still gets a container that can start.

    ``bounded`` is the caller stating the row is bounded, which ``main`` derives
    from the row's own sealed environment -- the only marker the host-side
    adapter sees -- so this is the decision the launch path makes.
    """
    data = _bounded_spec()
    assert "MIMALLOC_PURGE_DELAY" not in data["env"]
    argv = _runner().podman_command(
        data, ["python3", "-c", "pass"], cwd=str(tmp_path), admission=with_admission(memory_gib=32), cidfile=CIDFILE,
        image_id="sha256:" + "a" * 64, environ={}, bounded=True)
    forwarded = [argv[index + 1] for index, value in enumerate(argv)
                 if value == "--env"]
    for name, expected in _runner().BOUNDED_CAPTURE_ENV.items():
        assert f"{name}={expected}" in forwarded, (name, forwarded)
    # The CPU cap itself (`--memory`/`--memory-swap` from the spec's own
    # ``cpu_memory_gb``) is the launcher change on RobTand/prismaquant#663, not
    # this one: this delivery supplies the environment the bounded pass refuses
    # without, and the two land together. Asserting the cap here would make this
    # test fail on a tree that has neither, which is what it did.


def test_only_a_bounded_row_is_handed_the_bounded_environment(tmp_path):
    """A legacy spec's own value survives into the docker argv, not just the row.

    ``data['env']`` is what dispatch seals, and
    ``test_legacy_manifest_keeps_explicit_allocator_environment`` pins that a
    legacy row keeps the ``MIMALLOC_PURGE_DELAY=10`` its class declares. The
    launcher then merged ``BOUNDED_CAPTURE_ENV`` into the forwarded environment
    of every row, so the container actually started with ``0`` and the sealed
    declaration never reached the process that reads it. The defaults are the
    bounded path's, so they are merged only for a bounded row -- and a bounded
    spec that contradicts them is refused on that same path rather than
    overridden.
    """
    runner = _runner()
    legacy = spec()
    legacy["env"] = {**legacy["env"], "MIMALLOC_PURGE_DELAY": "10"}
    argv = runner.podman_command(
        legacy, ["python3", "-c", "pass"], cwd=str(tmp_path), admission=ADMISSION, cidfile=CIDFILE,
        image_id="sha256:" + "a" * 64, environ={})
    forwarded = [argv[index + 1] for index, value in enumerate(argv)
                 if value == "--env"]
    assert "MIMALLOC_PURGE_DELAY=10" in forwarded, forwarded
    assert "MIMALLOC_PURGE_DELAY=0" not in forwarded, forwarded
    assert not [entry for entry in forwarded
                if entry.startswith("PRISMAQUANT_RELEASE_SOURCE_PAGES=")]

    with pytest.raises(RuntimeError,
                       match="contradicts the bounded capture contract"):
        runner.podman_command(
            legacy, ["python3", "-c", "pass"], cwd=str(tmp_path), admission=ADMISSION, cidfile=CIDFILE,
            image_id="sha256:" + "a" * 64, environ={},
            bounded=True)


def test_a_spec_that_contradicts_the_bounded_capture_contract_refuses():
    """A bounded row's spec may omit it; it may not weaken it.

    The contract binds the BOUNDED path, which is why every call here says so:
    a legacy row that declares its own purge delay is not a bounded capture row
    and keeps the environment it was sealed with.
    """
    data = _bounded_spec(MIMALLOC_PURGE_DELAY="60000")
    with pytest.raises(RuntimeError) as refused:
        _runner().validate_container(data, bounded=True)
    assert "contradicts the bounded capture contract" in str(refused.value)

    ok = _bounded_spec(PRISMAQUANT_RELEASE_SOURCE_PAGES="1",
                       MIMALLOC_PURGE_DELAY="0")
    _runner().validate_container(ok, bounded=True)
    # The same spec on the legacy path is untouched: the rule is the bounded
    # capture path's, and applying it everywhere was refusing unrelated work.
    _runner().validate_container(data)


# -- the immutable staged manifest crosses the container boundary (unit 4d) ---------------------


def _binding(tmp_path):
    from staged_native_fixtures import fixture
    _source, data, binding, _contract = fixture(tmp_path)
    return data, binding


def _environ(binding):
    return {"PRISMAQUANT_STAGED_MANIFEST": binding["path"],
            "PRISMAQUANT_STAGED_MANIFEST_SHA256": binding["sha256"],
            "PRISMAQUANT_READ_CONTRACT_SHA256": binding["read_contract_sha256"],
            "PRISMAQUANT_READ_CONTRACT_PATH": binding["read_contract_path"],
            "PRISMAQUANT_STAGED_ALLOWED_TIERS": "ssd"}


def _staged_spec(mounts):
    declared = spec()
    declared["container"]["mounts"] = mounts
    return declared


def _argv(tmp_path, environ, declared=None):
    runner = importlib.import_module("tools.tessera_campaign_container")
    return runner.podman_command(declared or _staged_spec([]), ["python3"],
                                 cwd="/snapshot", admission=ADMISSION, cidfile=CIDFILE,
                                 image_id="sha256:resolved", environ=environ)


def _mounts(argv):
    return [argv[i + 1] for i, flag in enumerate(argv) if flag == "--mount"]


def _files(binding):
    return [{"source": binding["path"], "target": binding["path"], "readonly": True},
            {"source": binding["read_contract_path"], "target": binding["read_contract_path"], "readonly": True}]


def test_the_manifest_crosses_with_its_phase_namespace_bound_readonly(tmp_path):
    data, binding = _binding(tmp_path)
    argv = _argv(tmp_path, _environ(binding), _staged_spec(_files(binding)))
    namespace = data["lifetime"]["namespace"]
    assert f"type=bind,src={namespace},dst={namespace},readonly" in _mounts(argv)
    forwarded = dict(argv[i + 1].split("=", 1) for i, flag in enumerate(argv) if flag == "--env")
    for name, value in _environ(binding).items():
        assert forwarded[name] == value


def test_manifest_and_contract_paths_are_translated_through_declared_mounts(tmp_path):
    data, binding = _binding(tmp_path)
    declared = _staged_spec([{"source": binding["path"], "target": "/staged/manifest.json", "readonly": True},
                             {"source": binding["read_contract_path"], "target": "/staged/contract.json",
                              "readonly": True}])
    argv = _argv(tmp_path, _environ(binding), declared)
    forwarded = dict(argv[i + 1].split("=", 1) for i, flag in enumerate(argv) if flag == "--env")
    assert forwarded["PRISMAQUANT_STAGED_MANIFEST"] == "/staged/manifest.json"
    assert forwarded["PRISMAQUANT_READ_CONTRACT_PATH"] == "/staged/contract.json"
    assert forwarded["PRISMAQUANT_STAGED_MANIFEST_SHA256"] == binding["sha256"]


def test_without_a_manifest_the_argv_is_byte_identical(tmp_path):
    assert _argv(tmp_path, {}) == _argv(tmp_path, None)
    assert not any("STAGED" in flag or "READ_CONTRACT" in flag for flag in _argv(tmp_path, {}))


def test_a_manifest_outside_every_declared_mount_is_refused(tmp_path):
    _data, binding = _binding(tmp_path)
    declared = _staged_spec([{"source": "/elsewhere", "target": "/elsewhere", "readonly": True}])
    with pytest.raises(RuntimeError, match="not inside any declared container mount"):
        _argv(tmp_path, _environ(binding), declared)


def test_a_partial_binding_is_refused_not_guessed(tmp_path):
    _data, binding = _binding(tmp_path)
    environ = _environ(binding)
    del environ["PRISMAQUANT_READ_CONTRACT_PATH"]
    with pytest.raises(RuntimeError, match="partial staged-input binding"):
        _argv(tmp_path, environ, _staged_spec(_files(binding)))


def test_staged_container_refuses_a_non_ssd_tier_before_reading_files(tmp_path):
    runner = importlib.import_module("tools.tessera_campaign_container")
    declared = spec()
    environ = dict(zip(runner.STAGED_ENV, (
        str(tmp_path / "manifest.json"), "a" * 64, "b" * 64,
        str(tmp_path / "contract.json"), "hdd")))
    before = json.dumps([declared, environ], sort_keys=True)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(RuntimeError) as refused:
        runner.staged_input_environment(declared, environ)
    assert str(refused.value) == "staged inputs are admitted from the ssd tier only"
    assert json.dumps([declared, environ], sort_keys=True) == before
    assert list(tmp_path.iterdir()) == []


def test_a_changed_manifest_or_contract_digest_is_refused(tmp_path):
    from prismaquant.staged_manifest import ManifestRefused
    _data, binding = _binding(tmp_path)
    environ = {**_environ(binding), "PRISMAQUANT_STAGED_MANIFEST_SHA256": "0" * 64}
    with pytest.raises(ManifestRefused):
        _argv(tmp_path, environ, _staged_spec(_files(binding)))
    environ = {**_environ(binding), "PRISMAQUANT_READ_CONTRACT_SHA256": "0" * 64}
    with pytest.raises(RuntimeError, match="read contract digest differs"):
        _argv(tmp_path, environ, _staged_spec(_files(binding)))


def test_a_host_local_manifest_cannot_cross_the_container_boundary(tmp_path):
    from prismaquant.staged_manifest import publish_staged_json
    data, binding = _binding(tmp_path)
    local = {**data, "lifetime": {"mode": "host_local_cache", "root": str(tmp_path / "cache"),
                                  "owner_host": "dl380g10"}}
    path = tmp_path / "host-local.json"
    digest = publish_staged_json(path, local)
    environ = {**_environ(binding), "PRISMAQUANT_STAGED_MANIFEST": str(path),
               "PRISMAQUANT_STAGED_MANIFEST_SHA256": digest}
    declared = _staged_spec([{"source": str(path), "target": str(path), "readonly": True},
                             {"source": binding["read_contract_path"],
                              "target": binding["read_contract_path"], "readonly": True}])
    with pytest.raises(RuntimeError, match="cannot cross the container boundary.*descriptor transfer"):
        _argv(tmp_path, environ, declared)


def test_a_writable_mount_over_the_phase_namespace_is_refused(tmp_path):
    _data, binding = _binding(tmp_path)
    declared = _staged_spec([{"source": str(tmp_path), "target": str(tmp_path)}])
    with pytest.raises(RuntimeError, match="readonly identity mount"):
        _argv(tmp_path, _environ(binding), declared)


def test_a_readonly_mount_already_covering_the_namespace_is_not_bound_twice(tmp_path):
    _data, binding = _binding(tmp_path)
    declared = _staged_spec([{"source": str(tmp_path), "target": str(tmp_path), "readonly": True}])
    mounts = _mounts(_argv(tmp_path, _environ(binding), declared))
    assert sum(1 for m in mounts if f"dst={tmp_path}" in m) == 1
    assert sum(1 for m in mounts if f"dst={tmp_path}/phase" in m) == 0


def test_the_launcher_owned_names_are_the_staged_launch_names_and_a_spec_cannot_set_them():
    from prismaquant import staged_manifest
    runner = importlib.import_module("tools.tessera_campaign_container")
    assert runner.STAGED_ENV == (staged_manifest.PATH_ENV, staged_manifest.SHA_ENV, staged_manifest.READ_ENV,
                                 "PRISMAQUANT_READ_CONTRACT_PATH", "PRISMAQUANT_STAGED_ALLOWED_TIERS")
    for name in runner.STAGED_ENV:
        data = spec()
        data["env"][name] = "x"
        with pytest.raises(RuntimeError, match="supplied by the launcher"):
            runner.validate_container(data)


@pytest.mark.parametrize("mode", ["good", "missing", "readonly", "remapped", "nested", "conflict"])
def test_cotangent_scratch_preserves_sealed_local_path_identity(mode):
    runner = importlib.import_module("tools.tessera_campaign_container")
    declared = spec()
    root = "/home/rob/pb-scratch/glm-stageb"
    env = {runner.COTANGENT_SCRATCH_ENV[0]: root,
           runner.COTANGENT_SCRATCH_ENV[1]: str(36 << 30)}
    if mode != "missing":
        declared["container"]["mounts"].append({
            "source": root if mode != "remapped" else "/different/host-path",
            "target": root, "readonly": mode == "readonly"})
    if mode == "nested":
        declared["container"]["mounts"].append({
            "source": "/other", "target": root + "/payload"})
    if mode == "conflict":
        declared["env"][runner.COTANGENT_SCRATCH_ENV[0]] = "/different"
    if mode == "good":
        argv = runner.podman_command(declared, ["python3"], cwd="/worker/snapshot",
            admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved", environ=env)
        assert f"{runner.COTANGENT_SCRATCH_ENV[0]}={root}" in argv
        assert f"{runner.COTANGENT_SCRATCH_ENV[1]}={36 << 30}" in argv
    else:
        with pytest.raises(RuntimeError, match="cotangent scratch"):
            runner.podman_command(declared, ["python3"], cwd="/worker/snapshot",
                admission=ADMISSION, cidfile=CIDFILE, image_id="sha256:resolved", environ=env)


def test_tessera_load_built_launcher_boundaries_and_builder_masking(tmp_path, monkeypatch):
    from prismaquant import campaign_container_spec as contract
    from tools import build_tessera_extension_bank as bank_builder

    runner = importlib.import_module("tools.tessera_campaign_container")
    assert (runner.TESSERA_LOAD_BUILT_ENV, runner.TESSERA_BUILT_SHA256_ENV, runner.NATIVE_LIBRARY_RECORD_ENV, runner.TESSERA_LOAD_BUILT_TARGET) == (
        contract.TESSERA_LOAD_BUILT_ENV, contract.TESSERA_BUILT_SHA256_ENV, contract.NATIVE_LIBRARY_RECORD_ENV, contract.TESSERA_LOAD_BUILT_TARGET)
    for env_key in (runner.NATIVE_LIBRARY_RECORD_ENV, runner.TESSERA_BUILT_SHA256_ENV):
        forged = spec(); forged["env"][env_key] = "x"
        with pytest.raises(RuntimeError, match="supplied by the launcher"):
            runner.validate_container(forged)
    for bad, err in (
        (spec() | {"env": spec()["env"] | {runner.TESSERA_LOAD_BUILT_ENV: str(runner.TESSERA_LOAD_BUILT_TARGET)}}, "pinned tessera_built"),
        (spec() | {"pact_stage": "stage1", "tessera_built": {"path": "/bank", "build_json_sha256": "a" * 64}}, "serving stages"),
        (spec() | {"pact_stage": "stage2", "tessera_built": {"path": "/bank", "build_json_sha256": "a" * 64}}, runner.TESSERA_LOAD_BUILT_ENV),
    ):
        with pytest.raises(RuntimeError, match=err):
            runner.validate_container(bad)
    monkeypatch.setattr(runner, "_select_pact_local_cache_parent", lambda: str(tmp_path))
    cmd = ["python3", "-m", contract.PACT_MODULE, "stage2", "/in.json", "/out.json"]
    plain = runner._prepare_pact_kernel_cache({"pact_stage": "stage2"}, cmd)
    assert plain is not None and not (plain / runner.NATIVE_LIBRARY_RECORD_SUBDIR).exists()
    with_bank = runner._prepare_pact_kernel_cache({"pact_stage": "stage2", "tessera_built": {"path": "/bank", "build_json_sha256": "a" * 64}}, cmd)
    assert with_bank is not None and (with_bank / runner.NATIVE_LIBRARY_RECORD_SUBDIR).is_dir()
    # Builder tmpxft_<PID> masking with stub cuobjdump + objcopy; missing/failing objcopy & missing --contract refuse.
    fake_bin = tmp_path / "bin"; fake_bin.mkdir()
    cuobjdump, objcopy = fake_bin / "cuobjdump", fake_bin / "objcopy"
    cuobjdump.write_text("#!/bin/sh\nif [ \"$1\" = \"--extract-elf\" ]; then cp \"$3\" ./k.1.sm_121.cubin; else cat \"$2\"; fi\n")
    objcopy.write_text("#!/bin/sh\nout=${2#.text=}; cp \"$3\" \"$out\"\n")
    cuobjdump.chmod(0o755); objcopy.chmod(0o755)
    monkeypatch.setattr(bank_builder, "_find_cuobjdump", lambda: str(cuobjdump))
    monkeypatch.setattr(bank_builder.shutil, "which", lambda name: str(objcopy) if name == "objcopy" else None)
    so1, so2 = tmp_path / "a.so", tmp_path / "b.so"
    so1.write_text("Function : _Z3foov_tmpxft_00001234_00000000_7\n")
    so2.write_text("Function : _Z3foov_tmpxft_00009999_00000000_7\n")
    assert bank_builder._canonical_code_digests(so1) == bank_builder._canonical_code_digests(so2)
    monkeypatch.setattr(bank_builder.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="objcopy is required"):
        bank_builder._canonical_code_digests(so1)
    monkeypatch.setattr(bank_builder, "DEFAULT_CONTRACT_PATH", tmp_path / "absent.json")
    with pytest.raises(ValueError, match="requires --contract"):
        bank_builder.build_bank(tmp_path / "out", list(bank_builder.DEFAULT_MODULES), image_digest="sha256:" + "a" * 64)
    with pytest.raises(ValueError, match="non-empty subset"):
        bank_builder.build_bank(tmp_path / "out", ["rogue_ext"], image_digest="sha256:" + "a" * 64)


def test_stage2_grant_uses_one_l3(tmp_path):
    from tools.tessera_campaign_container import stage2_l3

    for cpu in (5, 9, 15, 19):
        directory = tmp_path / f"cpu{cpu}/cache/index3"
        directory.mkdir(parents=True)
        (directory / "level").write_text("3")
        (directory / "shared_cpu_list").write_text("0-9" if cpu < 10 else "10-19")
    assert stage2_l3([15, 19], tmp_path) == "10-19"
    with pytest.raises(RuntimeError, match="one L3"):
        stage2_l3([9, 15], tmp_path)


def test_wire_producer_inspection_binds_repository_digest_and_architecture(monkeypatch):
    runner = _runner()
    ref = "registry/amd@sha256:" + "1" * 64
    data = inspection() | dict(Architecture="amd64", RepoDigests=[ref])
    for architecture, references in (("amd64", [ref]), ("arm64", [ref]), ("amd64", ["alias@" + ref.split("@")[1]]),
                                     ("amd64", []), ("amd64", [ref.replace("1", "2")])):
        observed = data | dict(Architecture=architecture, RepoDigests=references)
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, json.dumps([observed])))
        if architecture == "amd64" and references == [ref]:
            assert runner.inspect_or_load({"image": ref}, producer_platform="x86_64-rocm")[0]["Id"] == data["Id"]
        else:
            with pytest.raises(ValueError, match="producer"):
                runner.inspect_or_load({"image": ref}, producer_platform="x86_64-rocm")


def test_wire_producer_rocm_argv(monkeypatch):
    from types import SimpleNamespace
    import stat
    runner = _runner()
    monkeypatch.setattr(runner.os, "uname", lambda: SimpleNamespace(machine="x86_64"))
    source = ADMISSION["source"]
    document = dict(pact_stage="wire-shard", producer_platform="x86_64-rocm",
                    checkout_mount=dict(source=source["checkout"], commit=source["commit"], target="/workspace", readonly=True),
                    container={"image": "registry/amd@sha256:" + "a" * 64})
    command = ["python3", "-m", runner._spec_contract["PACT_MODULE"], "wire-shard", "/spec", "/out"]
    monkeypatch.setitem(runner._spec_contract, "validate_pact_mounts", lambda *a, **k: None)
    real_stat = Path.stat
    def device_stat(path, *a, **k):
        if str(path) in ("/dev/kfd", "/dev/dri"):
            return SimpleNamespace(st_gid=990, st_mode=stat.S_IFCHR if str(path) == "/dev/kfd" else stat.S_IFDIR)
        return real_stat(path, *a, **k)
    monkeypatch.setattr(Path, "stat", device_stat)
    devices = {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"}
    def create(environ, gpus=1):
        return runner.podman_command(document, command, cwd=source["checkout"], image_id="sha256:" + "a" * 64,
            admission=with_admission(gpus=gpus), cidfile=CIDFILE, environ=environ)
    argv = create(devices)
    assert "--device=/dev/kfd" in argv and "--device=/dev/dri" in argv
    assert argv[argv.index("--group-add") + 1] == "990"
    assert "HIP_VISIBLE_DEVICES=0" in argv and "ROCR_VISIBLE_DEVICES=0" in argv
    assert argv[argv.index("--cpuset-cpus") + 1] == "21,22,23,30"
    assert not any("nvidia" in arg for arg in argv)
    for bad in ({}, {"HIP_VISIBLE_DEVICES": "0,1"}, devices | {"ROCR_VISIBLE_DEVICES": "1"}):
        with pytest.raises(RuntimeError, match="GPU|visible|VISIBLE"):
            create(bad)
    mapped = {"CUDA_VISIBLE_DEVICES": "0", "FLUX_GPU_SHARES": "0,1,2,3"}
    with pytest.raises(RuntimeError, match="GPU grant"):
        create(devices | mapped, 4)
    monkeypatch.setattr(runner.os, "uname", lambda: SimpleNamespace(machine="aarch64"))
    with pytest.raises(RuntimeError, match="worker architecture"):
        create(devices)
    document["producer_platform"] = "aarch64-cuda"
    cuda = create({"CUDA_VISIBLE_DEVICES": "2"})
    assert cuda[cuda.index("--device") + 1] == "nvidia.com/gpu=2"
    assert "--device=/dev/kfd" not in cuda and "--group-add" not in cuda
    full = create(mapped, 4)
    assert full.count("--device") == 1 and full[full.index("--device") + 1] == "nvidia.com/gpu=0"
    for grant in (0, 1, 2, 3, 5, 4.0, True):
        with pytest.raises(RuntimeError, match="GPU grant"):
            create(mapped, grant)
    for bad in ({"CUDA_VISIBLE_DEVICES": "0"}, mapped | {"CUDA_VISIBLE_DEVICES": "0,1"},
                mapped | {"FLUX_GPU_SHARES": "0,1,2"}, mapped | {"FLUX_GPU_SHARES": "0,1,2,2"}):
        with pytest.raises(RuntimeError, match="GPU|CUDA_VISIBLE_DEVICES"):
            create(bad, 4)
    with pytest.raises(RuntimeError, match="GPU shares"):
        create(mapped | {"FLUX_GPU_SHARES": "0"})


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_pqx_checkout_without_tessera(tmp_path, stage):
    runner = _runner()
    contract = runner._spec_contract
    pkg = tmp_path / "prismaquant"
    pkg.mkdir()
    (pkg / "__init__.py").touch()
    engines = {"cpu": {"crates": {"solver": {"path": "/engines/bin/solver"}}}}
    (pkg / "rust_bins_manifests.json").write_text(json.dumps(
        dict(schema="prismaquant.rust_bins_manifests.v1", architectures=engines)))
    source = ADMISSION["source"] | dict(checkout=str(tmp_path))
    checkout = dict(source=str(tmp_path), target="/workspace", readonly=True, commit=source["commit"])
    image = "fixture@sha256:" + "a" * 64
    command = ["python3", "-m", contract["PACT_MODULE"], stage, "/job", "/result"]
    environment = contract["pact_container_environment"]
    env = environment(stage, image, lane="pqx")
    request = dict(pact_stage=stage, pact_lane="pqx", checkout_mount=checkout, env=env, container=dict(image=image))
    assert env == dict(PYTHONPATH="/workspace", PACT_IMAGE_DIGEST=image.split("@")[1], PACT_LANE="pqx") | (
        {"FLA_CACHE_MODE": "strict"} if stage == "stage1" else {})
    assert "PACT_LANE" not in environment(stage, image)
    assert runner._prepare_pact_built_bank(request, command, str(tmp_path)) is None
    assert runner.verify_pinned_import(request, cwd=str(tmp_path))["pinned_by_default"]
    argv = runner.podman_command(request, command, cwd=str(tmp_path), admission=ADMISSION | dict(source=source),
                                 cidfile=CIDFILE, image_id=image.split("@")[1])
    assert "PYTHONPATH=/workspace" in argv and all("/tessera-" not in arg and "TESSERA_" not in arg for arg in argv)
    check = contract["validate_pact_mounts"]
    for target in ("TESSERA_PRODUCER_TARGET", "TESSERA_CONTRACT_TARGET", "TESSERA_LOAD_BUILT_TARGET"):
        with pytest.raises(RuntimeError, match="overlaps"):
            check(request, stage, [dict(source="/data", target=str(contract[target]), readonly=True)], tmp_path)
    for path in (str(contract["TESSERA_PINS_ROOT"]), "/engines/bin"):
        with pytest.raises(RuntimeError, match="overlaps"):
            check(request, stage, [dict(source=path, target="/scratch", readonly=False)], tmp_path)
    for extra in (dict(tessera_built={}), dict(tessera_cached_producer="commit"),
                  *(dict(pact_lane=v) for v in (None, "foo", 123, []))):
        with pytest.raises(RuntimeError):
            runner.validate_container(request | extra)
        with pytest.raises(RuntimeError):
            check(request | extra, stage, [], tmp_path)
        with pytest.raises(RuntimeError):
            runner._prepare_pact_built_bank(request | extra, command, str(tmp_path))
    for flag in (dict(built_extensions=True), dict(cached_producer="commit")):
        with pytest.raises(RuntimeError):
            environment(stage, image, lane="pqx", **flag)
    request.pop("pact_lane")
    for fields in ({}, dict(pact_lane="tessera")):
        with pytest.raises(FileNotFoundError, match="runtime_pin"):
            check(request | fields, stage, [], tmp_path)
