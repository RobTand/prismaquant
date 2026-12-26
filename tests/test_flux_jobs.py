"""Stdlib boundary tests; run directly in admitted Flux, without PB conftest."""

from contextlib import contextmanager
import hashlib
import json
import os
import re
import runpy
from pathlib import Path
import shutil
import signal
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

import pytest
from unittest.mock import patch

from prismaquant import flux_jobs as jobs


PAYLOAD_CODE = compile(jobs._PAYLOAD, '<flux payload>', 'exec')


class FluxJobsTests(unittest.TestCase):
    def test_native_unit_identity_is_canonical_for_all_saved_spellings(self):
        for value in ('fE23pNdDTV', 'ƒE23pNdDTV', '1667135277367296'):
            with self.subTest(value=value):
                self.assertEqual(jobs.job_unit_name(value), 'shell-fE23pNdDTV:sys.service')

    def test_generated_native_python_boundaries_disable_user_site(self):
        source = {'checkout': '/owned/source', 'commit': 'a' * 40}
        resources = jobs.FluxResources(1, 1, 0, 30)
        args = jobs._native_arguments(['/bin/true'], source, resources, Path('/owned/record'), (), {}, None)
        start = args.index('/usr/bin/python3')
        self.assertEqual(args[start:start + 3], ['/usr/bin/python3', '-s', '-c'])
        args = jobs._native_arguments(['/bin/true'], source, resources, Path('/owned/record'), (), {}, {'fixture': True})
        start = args.index('/usr/bin/python3', args.index(jobs._PAYLOAD))
        self.assertEqual(args[start:start + 4], ['/usr/bin/python3', '-s', '-m', 'prismaquant.staged_launch'])

    def test_wire_producer_celestia_submission(self):
        resources = jobs.FluxResources(3, 7, 1, 100, placement="host:celestia")
        _, run = self.submit_fixture(resources=resources)
        command = run.call_args.args[0]
        self.assertIn("--requires=host:celestia", command)
        self.assertIn("--resources-shape=slot/[core=3;memory=7;gpu=1]", command)
        self.assertEqual(command[-5:], ["/usr/bin/flock", "--no-fork", "/tmp/celestia_gpu.lock", "/bin/echo", "known"])

    def test_native_allocation_sets_are_finite_and_unique(self):
        self.assertEqual(jobs._allocation_ids('1-3,7'), {1, 2, 3, 7})
        for value in ('', '1-999999999', '2-1', '1,1', '1-2,2-3', '-1', '0-4096', 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                jobs._allocation_ids(value)

    def test_ascii_and_unicode_f58_are_one_saved_identity(self):
        submission, _ = self.submit_fixture(self.completed('fBqv3wNoLK\n'))
        self.assertEqual(submission.job_id, 'fBqv3wNoLK')
        self.assertEqual(jobs.load_submission(self.record), submission)
        self.assertEqual(jobs.job_id_number('fBqv3wNoLK'),
                         jobs.job_id_number('ƒBqv3wNoLK'))
        # Independently captured native status from the pre-fix admitted run.
        self.assertEqual(jobs.job_id_number('fE23pNdDTV'), 1667135277367296)

    def test_saved_unicode_receipt_still_loads(self):
        submission, _ = self.submit_fixture()
        for name in ('submission.json', 'submitted-job.json'):
            path = self.record / name
            receipt = json.loads(path.read_text())
            receipt['job_id'] = 'ƒBqv3wNoLK'
            path.write_text(json.dumps(receipt))
        self.assertEqual(jobs.load_submission(self.record), submission)

    def test_ascii_job_environment_cannot_be_disabled(self):
        self.assertEqual(jobs._environment(self.record, {'FLUX_F58_FORCE_ASCII': '1'})
                         ['FLUX_F58_FORCE_ASCII'], '1')
        with self.assertRaisesRegex(ValueError, 'unsupported environment setting'):
            jobs._environment(self.record, {'FLUX_F58_FORCE_ASCII': '0'})

    def test_launch_encoding_keeps_exact_utf8_lax_identity_bytes(self):
        self.assertEqual(jobs._json_bytes({'n': float('nan'), 'a': 'ƒ'}),
                         b'{"a":"\xc6\x92","n":NaN}\n')

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(jobs, '_SHARED_ROOT', self.root))
        self.checkout = self.root / 'source'
        self.checkout.mkdir()
        self.record = self.root / 'record'
        self.source = {'checkout': str(self.checkout), 'commit': 'a' * 40, 'tree': 'b' * 40}
        self.profile = {'profile': jobs._PROFILE, 'uri': 'local:///fixture/run/local-0', 'broker_starttime': '123.5'}
        self.resources = jobs.FluxResources(2, 3, 0, 60)
        self.instance = self.root / 'INSTANCE'
        self.enterContext(patch.object(jobs, '_INSTANCE', self.instance))

    def completed(self, stdout='', rc=0, stderr=''):
        return subprocess.CompletedProcess([], rc, stdout, stderr)

    def submit(self, argv, **options):
        defaults = dict(checkout=self.checkout, resources=self.resources, record_dir=self.record)
        return jobs.submit_job(argv, **(defaults | options))

    def submit_fixture(self, response=None, **kwargs):
        if response is None:
            response = self.completed('ƒBqv3wNoLK\n')
        with patch.object(jobs, '_source_identity', return_value=self.source), \
                patch.object(jobs, '_profile_identity', return_value=self.profile), \
                patch.object(jobs, '_flux_run', return_value=response) as run:
            submission = self.submit(['/bin/echo', 'known'], **kwargs)
        return submission, run

    def test_profile_renders_stock_slot_and_memory_and_portability(self):
        submission, run = self.submit_fixture(afterok=('123', '456'))
        command = run.call_args.args[0]
        self.assertEqual(command[:2], ['submit', '--env=-*'])
        self.assertIn('--resources-shape=slot/[core=2;memory=3]', command)
        self.assertFalse(any('node/' in a or 'perf' in a for a in command if a.startswith(('--resources-shape=', '--requires='))))
        self.assertIn('--time-limit=60s', command)
        self.assertIn('--dependency=afterok:123', command)
        self.assertIn('--dependency=afterok:456', command)
        self.assertFalse(any(a.startswith(('-N', '--nodes')) for a in command))
        self.assertEqual([a for a in command if a.startswith('--requires')],
                         ['--requires=host:dl380g10,sparky,sparklina'])
        exported = [a for a in command if a.startswith('--env=')][1:]
        self.assertEqual(len(exported), 9)
        self.assertFalse(any(a.startswith('--env=LD_LIBRARY_PATH=') for a in exported))
        self.assertIn('--env=FLUX_F58_FORCE_ASCII=1', exported)
        self.assertIn('--env=OMP_NUM_THREADS=1', exported)
        self.assertIn('--env=OUT=' + str(self.record), exported)
        self.assertEqual(jobs.load_submission(self.record), submission)
        self.assertEqual(json.loads((self.record / 'submission.json').read_text())['state'], 'submitted')

    def test_placement_is_explicit_and_closed(self):
        resources = jobs.FluxResources(1, 1, 0, 30, 'host:dl380g10')
        self.resources = resources
        _, run = self.submit_fixture()
        self.assertIn('--requires=host:dl380g10', run.call_args.args[0])
        for placement in ('perf', 'nic-sparky', 'host:unknown', 'aarch64|host:dl380g10'):
            with self.subTest(placement=placement), self.assertRaises(ValueError):
                jobs.FluxResources(1, 1, 0, 30, placement)

    def test_single_node_receipt_preserves_original_bytes(self):
        saved, run = self.submit_fixture(resources=jobs.FluxResources(2, 3, 0, 60, nodes=1))
        argv = run.call_args.args[0]
        self.assertFalse(any(arg in ('-N', '-n') for arg in argv))
        self.assertIn(jobs._PAYLOAD, argv)
        self.assertNotIn('PACT_CONTAINER_RECORD_DIR', jobs._PAYLOAD)
        expected = dict(schema='pq.flux.launch.v1', source=self.source, profile=self.profile,
                        resources=dict(cores=2, memory_gib=3, gpus=0, walltime_s=60, placement='portable'),
                        afterok=[], argv=['/bin/echo', 'known'], native_argv=argv, record_dir=str(self.record),
                        qualification='cpu-executor-only; finite-staged-v1; publication/pilots unqualified')
        raw = (json.dumps(expected, sort_keys=True, separators=(',', ':'), ensure_ascii=False) + '\n').encode()
        self.assertEqual((self.record / 'launch.json').read_bytes(), raw)
        self.assertEqual(saved.launch_sha256, hashlib.sha256(raw).hexdigest())

    def test_two_node_submission_and_resume(self):
        for placement in ('host:sparky', 'host:sparky,sparky', 'host:sparky,unknown', 'gb10'):
            with self.assertRaises(ValueError):
                jobs.FluxResources(5, 60, 4, 600, placement, nodes=2)
        resources = jobs.FluxResources(5, 60, 4, 600, 'hosts:sparklina,sparky', nodes=2)
        self.live_instance()
        with self.mock_instance():
            self.online = '0-1'
            with self.assertRaisesRegex(ValueError, 'eligible ranks'):
                jobs._profile_identity(resources)
            self.online = '1,4'
            profile = jobs._profile_identity(resources)
            self.assertEqual([r['rank'] for r in profile['rank_health'] if r['eligible']], [1, 4])
        saved, run = self.submit_fixture(resources=resources)
        argv = run.call_args.args[0]
        self.assertNotIn('-N', argv)
        self.assertNotIn('-n', argv)
        self.assertIn('--requires=host:sparklina,sparky', argv)
        self.assertIn('--resources-shape=node=2/socket/numanode/slot/[core=5;memory=60;gpu=4]', argv)
        launch = jobs.validate_launch(saved, source=self.source, argv=['/bin/echo', 'known'], resources=resources)
        self.assertEqual(launch['resources']['nodes'], 2)
        with self.assertRaisesRegex(ValueError, 'application intent'):
            jobs.validate_launch(saved, source=self.source, argv=['/bin/echo', 'known'],
                                 resources=jobs.FluxResources(5, 60, 4, 600, 'host:sparky'))

    def test_each_host_owns_its_container_and_collect_checks_both(self):
        from prismaquant import native_results
        from tools.tessera_campaign_container import native_admission

        self.profile.update(config_sha256='c' * 64, r_sha256='d' * 64)
        hosts = ['sparky', 'sparklina']
        resources = jobs.FluxResources(2, 3, 1, 60, 'host:sparklina,sparky', nodes=2)
        saved, run = self.submit_fixture(resources=resources)
        argv = run.call_args.args[0]
        payload = argv[argv.index('-c') + 1]
        context = dict(job_id=saved.job_id, record_dir=str(self.record), source=self.source,
                       launch_sha256=saved.launch_sha256, resources=resources.launch_fields())
        (self.record / 'active-allocation.json').write_text(json.dumps(dict(execution=dict(nodelist=hosts))))

        def launch(*args, **kwargs):
            admission = native_admission(os.environ)
            self.assertEqual(os.environ['OUT'], str(self.record))
            self.assertEqual(admission['hosts'], tuple(hosts))
            directory = Path(admission['record_dir'])
            cid = directory / 'container.cid'
            cid.write_text(host)
            (directory / 'container.json').write_text(json.dumps(dict(
                job_id=saved.job_id, launch_sha256=saved.launch_sha256, cidfile=str(cid), removed=True)))
            return SimpleNamespace(pid=123, wait=lambda **_: 0, poll=lambda: 0)

        for rank, host in enumerate(hosts):
            env = dict(OUT=str(self.record), FLUX_SCRATCH=str(self.root), FLUX_JOB_ID=saved.job_id,
                       FLUX_JOB_NNODES='2', FLUX_TASK_RANK=str(rank))
            with patch.dict(os.environ, env, clear=True), patch.object(jobs.socket, 'gethostname', return_value=host), \
                    patch.object(native_results, 'execution_context', return_value=context), \
                    patch.object(sys, 'argv', ['payload', self.source['commit'], '3', '/bin/true']), \
                    patch.object(subprocess, 'check_output', side_effect=[self.source['commit'], '', '', 'ext4']), \
                    patch.object(subprocess, 'Popen', side_effect=launch), patch('signal.signal'), \
                    patch('ctypes.CDLL', return_value=SimpleNamespace(prctl=lambda *_: 0)), \
                    patch('os.killpg', side_effect=ProcessLookupError()), patch('os.waitpid', side_effect=ChildProcessError()), \
                    self.assertRaises(SystemExit) as exit:
                exec(payload, {})
            self.assertEqual(exit.exception.code, 0)
        self.assertFalse((self.record / 'container.json').exists())
        self.assertEqual([(self.record / h / 'container.cid').read_text() for h in hosts], hosts)
        self.assertEqual(self.collect_fixture(submission=saved).status, 'succeeded')
        collision = self.record / 'container.cid'
        collision.write_text('unowned')
        self.assertEqual(self.collect_fixture(submission=saved).status, 'unknown')
        collision.unlink()
        for host in hosts:
            record = self.record / host / 'container.json'
            raw = record.read_text()
            record.write_text(json.dumps(dict(json.loads(raw), removed=False)))
            self.assertEqual(self.collect_fixture(submission=saved).status, 'unknown')
            record.write_text(raw)

    def test_bounds_do_not_silently_round_or_allow_missing_walltime(self):
        for args in ((0, 1, 0, 1), (True, 1, 0, 1), (1, 1, -1, 1),
                     (1, 1, 0, 0), (1, 1, 0, None), (1, 1.5, 0, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                jobs.FluxResources(*args)

    def test_credentials_context_and_unqualified_contracts_refuse_before_submit(self):
        for setting in ({'API_TOKEN': 'fixture'}, {'PB_ACTION_KEY': 'fixture'},
                        {'PQ_REQUIRE_STRICT_STAGING': '1'}, {'PQ_REQUIRE_AUTHENTICATED_OUTPUT': '1'},
                        {'PATH': '/tmp/custom'}, {'OMP_NUM_THREADS': '3'}, {'OUT': '/tmp/foreign'}):
            with self.subTest(keys=list(setting)), patch.object(jobs, '_flux_run') as run, self.assertRaises(ValueError):
                self.submit(['/bin/true'], environment=setting)
            run.assert_not_called()
        self.assertFalse(self.record.exists())

    def test_invalid_intent_is_never_submitted(self):
        for argv in ('shell string', [], ['bad\0arg']):
            with self.subTest(argv=argv), patch.object(jobs, '_flux_run') as run, self.assertRaises(ValueError):
                self.submit(argv)
            run.assert_not_called()
        for dependencies in (('not-a-native-ID',), ('--help',), ('123', '123'), ('f1',)):
            with self.subTest(dependencies=dependencies), self.assertRaises(ValueError):
                self.submit(['/bin/true'], afterok=dependencies)
        with self.assertRaises(ValueError):
            self.submit(['/bin/true'], record_dir=self.checkout / 'record')

    def test_lost_ack_is_durable_and_no_blind_resubmit(self):
        with patch.object(jobs, '_source_identity', return_value=self.source), \
                patch.object(jobs, '_profile_identity', return_value=self.profile), \
                patch.object(jobs, '_flux_run', side_effect=subprocess.TimeoutExpired('flux', 30)) as run:
            with self.assertRaises(jobs.SubmissionUnknown):
                self.submit(['/bin/true'])
            self.assertEqual(run.call_count, 1)
            with self.assertRaises(jobs.SubmissionUnknown):
                jobs.load_submission(self.record)
            with self.assertRaises(FileExistsError):
                self.submit(['/bin/true'])
            self.assertEqual(run.call_count, 1)
        receipt = json.loads((self.record / 'submission.json').read_text())
        self.assertEqual(receipt['state'], 'unknown')
        self.assertIsNone(receipt['job_id'])
        self.assertTrue((self.record / 'launch.json').exists())

    def test_bad_submit_responses_stay_unknown(self):
        for index, response in enumerate((self.completed(''), self.completed('123\n456'),
                                          self.completed('123\n', 1, 'submit diagnostic'), self.completed('bad id'))):
            self.record = self.root / f'record-{index}'
            with self.subTest(index=index), self.assertRaises(jobs.SubmissionUnknown):
                self.submit_fixture(response)
            self.assertEqual((self.record / 'submit.stdout').read_text(), response.stdout)
            self.assertEqual((self.record / 'submit.stderr').read_text(), response.stderr)
            with self.assertRaises(jobs.SubmissionUnknown):
                jobs.load_submission(self.record)

    def test_diagnostic_write_failure_keeps_acknowledged_receipt(self):
        write = Path.write_text
        def fail(path, *args, **kwargs):
            if path.name.startswith('submit.'):
                raise OSError('injected diagnostic failure')
            return write(path, *args, **kwargs)
        with patch.object(Path, 'write_text', fail):
            submission, _ = self.submit_fixture()
        self.assertEqual(jobs.load_submission(self.record), submission)

    def test_recovery_write_failure_names_available_evidence(self):
        publish = jobs._publish_flux_json
        def fail(path, value):
            if path.name == 'submitted-job.json':
                raise OSError('injected recovery failure')
            return publish(path, value)
        with patch.object(jobs, '_publish_flux_json', side_effect=fail):
            with self.assertRaisesRegex(jobs.SubmissionUnknown, 'only in this exception and submit.stdout'):
                self.submit_fixture()
        self.assertFalse((self.record / 'submitted-job.json').exists())
        self.assertTrue((self.record / 'submit.stdout').is_file())
        with self.assertRaises(jobs.SubmissionUnknown):
            jobs.load_submission(self.record)

    def test_acknowledged_job_survives_receipt_or_jobid_write_failure(self):
        publish = jobs._publish_flux_json
        write = Path.write_text
        for filename in ('submission.json', 'jobid'):
            self.record = self.root / ('failure-' + filename)
            def fail_publish(path, value):
                if path.name == filename and value.get('state') == 'submitted':
                    raise OSError('injected receipt failure')
                return publish(path, value)
            def fail_write(path, *args, **kwargs):
                if path.name == filename:
                    raise OSError('injected write failure')
                return write(path, *args, **kwargs)
            with self.subTest(filename=filename), \
                    patch.object(jobs, '_publish_flux_json', side_effect=fail_publish), \
                    patch.object(Path, 'write_text', fail_write):
                with self.assertRaisesRegex(jobs.SubmissionUnknown, 'submitted as'):
                    self.submit_fixture()
            submission = jobs.load_submission(self.record)
            self.assertEqual(submission.job_id, 'fBqv3wNoLK')
            self.assertTrue((self.record / 'submitted-job.json').exists())
            result = self.collect_fixture(submission=submission)
            self.assertEqual((result.status, result.payload_exit, result.query_error), ('succeeded', 0, None))

    def test_modified_launch_and_foreign_handle_refuse(self):
        submission, _ = self.submit_fixture()
        foreign = jobs.FluxSubmission('123', self.record, submission.launch_sha256)
        with self.assertRaises(ValueError):
            jobs.cancel_job(foreign)
        intent = json.loads((self.record / 'launch.json').read_text())
        intent['argv'] = ['/bin/false']
        (self.record / 'launch.json').write_text(json.dumps(intent))
        with self.assertRaises(ValueError):
            jobs.load_submission(self.record)

    def test_cancellation_query_failure_never_becomes_payload_failure(self):
        submission, _ = self.submit_fixture()
        with patch.object(jobs, '_flux_run', return_value=self.completed('', 1, 'fixture transport unavailable')) as run:
            result = jobs.cancel_job(submission)
        self.assertEqual((result.status, result.payload_exit), ('unknown', None))
        self.assertIn('cancel identity:', result.query_error)
        self.assertEqual([call.args[0] for call in run.call_args_list], [['getattr', 'broker.starttime']])

    def test_saved_launch_requires_exact_placement_and_effective_environment(self):
        environment = {'XDG_RUNTIME_DIR': '/run/user/1000'}
        submission, _ = self.submit_fixture(environment=environment)
        intent = dict(argv=['/bin/echo', 'known'], source=self.source,
                      resources=self.resources, environment=environment)
        jobs.validate_launch(submission, **intent)
        with self.assertRaisesRegex(ValueError, 'application intent'):
            jobs.validate_launch(submission, **{**intent, 'environment': {}})
        with self.assertRaisesRegex(ValueError, 'application intent'):
            jobs.validate_launch(submission, **{**intent, 'resources': jobs.FluxResources(2, 3, 0, 60, 'gb10')})

    def test_a_row_passes_its_stage_b_spill_settings_in_checked_form_only(self):
        # #6312: the preflight of a native row refused a declared Stage B spill, as it refuses each application setting.
        from tools import tessera_campaign_container as adapter
        names = (*adapter.STAGE_B_SPILL_ENV, adapter.SCRATCH_TIERS_ENV)
        tiers = json.dumps([{'path': '/scratch/nvme', 'bytes_per_second': 1.5e9, 'max_bytes': 1 << 30}])
        declared = dict(zip(names, ('/scratch/spill', '4096', tiers)))
        mount = {'source': '/scratch/spill', 'target': '/scratch/spill', 'readonly': False}
        # The settings of a row are the ones that the launcher reads from its sealed spec.
        spill = adapter.local_scratch_request_environment({'container': {'mounts': [mount]}, 'env': declared})
        self.assertEqual(spill, declared)
        submission, run = self.submit_fixture(environment=spill)
        self.assertLessEqual({f'--env={name}={value}' for name, value in spill.items()}, set(run.call_args.args[0]))
        jobs.validate_launch(submission, argv=['/bin/echo', 'known'], source=self.source, resources=self.resources,
                             environment=spill)
        self.assertEqual((*jobs._SPILL_ENV, jobs._SCRATCH_TIERS_ENV), names)
        root, ceiling, listed = names
        self.assertEqual(jobs._environment(self.record, {root: '/scratch/spill', ceiling: '4096'})[root], '/scratch/spill')
        malformed = [{root: '/scratch/spill'}, {ceiling: '4096'}, {listed: tiers}, {ceiling: '4096', listed: tiers},
                     *({**spill, root: bad} for bad in ('scratch/spill', '/', '//scratch/spill', '/scratch/../etc',
                                                        '/scratch/spill/', '/scratch/$HOME', '/scratch/{{tmpdir}}',
                                                        '/scratch/spill\n', '', None)),
                     *({**spill, ceiling: bad} for bad in ('0', '-1', '4096 ', '4e3', '٤٠٩٦', '', 4096)),
                     *({**spill, listed: bad} for bad in (
                         'tiers', '{}', '[1]', '[{}]', '[{"path": "nvme"}]', '[{"path": "/a", "path": "/b"}]',
                         '[{"path": "/scratch/$HOME"}]', '[{"path": "/a", "max_bytes": NaN}]', '')),
                     # R1: each tier has the form that its readers accept, and a path has no edge space.
                     {**spill, root: '/scratch/spill '},
                     *({**spill, listed: json.dumps([tier | bad])} for tier in [{'path': '/a'}] for bad in (
                         {'mount': '/b'}, {'bytes_per_second': True}, {'bytes_per_second': -1}, {'max_bytes': True},
                         {'max_bytes': 0}, {'max_bytes': 1e9}, {'max_bytes': 1, 'rdma': 1}, {'rdma': True},
                         {'path': '/a '}, {'path': '/a\nb'}, {'hca': 1}, {'hca': ''})),
                     {**spill, listed: '[{"path": "/a", "bytes_per_second": 1e999}]'},
                     {**spill, listed: '[{"path": "/a", "bytes_per_second": 1}, {"path": "/b"}]'}]
        for good in ('[]', '[{"path": "/a"}]', '[{"path": "/a", "bytes_per_second": 2}, {"path": "/b", '
                     '"bytes_per_second": 1.5, "max_bytes": 9, "rdma": true, "hca": "mlx5_0"}]'):
            self.assertEqual(jobs._environment(self.record, {**spill, listed: good})[listed], good)
        for setting in malformed:
            with self.subTest(setting=setting), self.assertRaisesRegex(ValueError, 'malformed Stage B spill'):
                jobs._environment(self.record, setting)
        # Each other application setting stays refused, beside a spill in good form also.
        for name in ('PRISMAQUANT_STAGE_B_COTANGENT_ROOT', 'PRISMAQUANT_STAGE_B_SPILL_ROOTS', 'API_TOKEN'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'unsupported environment setting'):
                jobs._environment(self.record, {**spill, name: '/scratch/other'})

    def current_job(self, submission, worker):
        """``verify_current_job`` in a worker with the environment ``worker``; the fixture answers each Flux query."""
        answers = {'eventlog': '\n'.join(json.dumps({'name': name}) for name in ('submit', 'alloc', 'start')),
                   'info': json.dumps(self.allocation()),
                   'get': json.dumps({'version': 1, 'execution': {'R_lite': [{'rank': '5'}]}})}
        scope, read_text = f'0::/user.slice/{jobs.job_unit_name(submission.job_id)}\n', Path.read_text
        def read(path, *args, **kwargs):
            return scope if str(path) == '/proc/self/cgroup' else read_text(path, *args, **kwargs)
        with patch.dict(os.environ, worker, clear=True), patch.object(Path, 'read_text', read), \
                patch.object(jobs, '_instance_uri', return_value=self.profile['uri']), \
                patch.object(jobs, '_checked', side_effect=lambda args, uri=None: answers[args[1]]), \
                patch.object(jobs.socket, 'gethostname', return_value='worker5'), \
                patch.object(os, 'sched_getaffinity', return_value={20, 21}):
            return jobs.verify_current_job(job_id=submission.job_id, record_dir=submission.record_dir,
                                           source=self.source)

    def test_a_worker_is_admitted_with_the_spill_settings_of_its_saved_launch_only(self):
        # #6312 R1: the admission of a worker rebuilt the saved launch without its spill settings, so each row with
        # a Stage B spill was refused in its own job.
        from tools import tessera_campaign_container as adapter
        root, ceiling, listed = (*adapter.STAGE_B_SPILL_ENV, adapter.SCRATCH_TIERS_ENV)
        spill = {root: '/scratch/spill', ceiling: '4096'}
        rdma = spill | {listed: json.dumps([
            {'path': '/mnt/shared/ram/spill', 'bytes_per_second': 1.1e10, 'max_bytes': 1 << 30, 'rdma': True,
             'hca': 'mlx5_0'}, {'path': '/scratch/nvme', 'bytes_per_second': 1.5e9}])}
        workers = [{}, spill, rdma, spill | {root: '/scratch/other'}, spill | {ceiling: '4097'},
                   rdma | {listed: '[]'}, spill | {root: 'scratch/spill'}, {root: '/scratch/spill'}]
        for index, declared in enumerate((spill, rdma, {})):
            self.record = self.root / f'record-{index}'
            submission, _ = self.submit_fixture(environment=declared)
            with self.subTest(declared=sorted(declared)):
                self.assertEqual(self.current_job(submission, declared)[0], submission)
            # A worker with other settings, or with none, is not the saved launch.
            for worker in workers:
                if worker != declared:
                    with self.subTest(declared=sorted(declared), worker=worker), self.assertRaisesRegex(
                            ValueError, 'differs from application intent|malformed Stage B spill'):
                        self.current_job(submission, worker)

    def test_instance_replacement_refuses_cancellation_of_reused_id(self):
        submission, _ = self.submit_fixture()
        with patch.object(jobs, '_flux_run', return_value=self.completed('new-generation\n')) as run:
            result = jobs.cancel_job(submission)
        self.assertEqual(result.status, 'unknown')
        self.assertIn('instance changed', result.query_error)
        self.assertEqual([call.args[0] for call in run.call_args_list], [['getattr', 'broker.starttime']])

    def test_saved_dependencies_accept_native_aliases_without_rewriting_launch(self):
        submission, _ = self.submit_fixture(afterok=('fE23pNdDTV',))
        before = (self.record / 'launch.json').read_bytes()
        for dependency in ('fE23pNdDTV', 'ƒE23pNdDTV', '1667135277367296'):
            jobs.validate_launch(submission, argv=['/bin/echo', 'known'], source=self.source,
                                 resources=self.resources, afterok=(dependency,))
        self.assertEqual((self.record / 'launch.json').read_bytes(), before)
        with self.assertRaisesRegex(ValueError, 'dependencies'):
            jobs.validate_launch(submission, argv=['/bin/echo', 'known'], source=self.source,
                                 resources=self.resources, afterok=('123',))

    def test_malformed_receipt_is_a_boundary_refusal(self):
        self.submit_fixture()
        (self.record / 'launch.json').write_text('[]')
        with self.assertRaises(ValueError):
            jobs.load_submission(self.record)

    def collect_fixture(self, *, finish=0, result=1, exception=None, malformed=None,
                        clean=True, allocated=True, status_rc=None, wrong_id=False, cleanup_ok=True,
                        submission=None):
        if submission is None:
            submission, _ = self.submit_fixture()
        events = [{'name': 'submit'}]
        if allocated:
            events += [{'name': 'alloc'}, {'name': 'start'}]
            (self.record / 'scratch.json').write_text(json.dumps({'job_id': submission.job_id, 'path': '/fixture'}))
            (self.record / 'cleanup.json').write_text(json.dumps({'job_id': submission.job_id, 'path': '/fixture', 'removed': cleanup_ok, 'process_group_empty': cleanup_ok}))
            if malformed == 'scratch-duplicate':
                path = self.record / 'scratch.json'
                path.write_bytes(b'{"job_id":"foreign",' + path.read_bytes()[1:])
            elif malformed == 'cleanup-oversize':
                (self.record / 'cleanup.json').write_bytes(b' ' * ((1 << 20) + 1))
            elif malformed == 'cleanup-symlink':
                path = self.record / 'cleanup.json'
                path.rename(self.record / 'cleanup-target')
                path.symlink_to(self.record / 'cleanup-target')
        if finish is not None:
            events.append({'name': 'finish', 'context': {'status': finish}})
        if exception:
            events.append({'name': 'exception', 'context': {'type': exception}})
        if clean:
            events.append({'name': 'clean'})
        def run(args, **kwargs):
            if args[0] == 'getattr':
                return self.completed('123.5\n')
            if args[1] == 'eventlog':
                return self.completed('bad-json' if malformed == 'eventlog' else '\n'.join(map(json.dumps, events)))
            if args[1] == 'info':
                return self.completed(json.dumps({'version': 1, 'execution': {'R_lite': [{'rank': '0'}]}}), 0 if allocated else 1)
            if args[1] == 'status':
                native = {'id': 123 if wrong_id else jobs.job_id_number(submission.job_id), 'exception_occurred': exception is not None, 'result': result, 'waitstatus': finish}
                return self.completed('bad-json' if malformed == 'status' else json.dumps(native),
                                      status_rc if status_rc is not None else (0 if result == 1 else 125))
            if args[1] == 'wait-event':
                return self.completed()
            self.fail('unexpected native query')
        with patch.object(jobs, '_flux_run', side_effect=run):
            return jobs.collect_job(submission, wait=clean)

    def test_terminal_success_requires_positive_native_evidence(self):
        result = self.collect_fixture()
        self.assertEqual((result.status, result.payload_exit, result.query_error), ('succeeded', 0, None))
        self.assertTrue((self.record / 'R.json').exists())
        self.assertTrue((self.record / 'eventlog.json').exists())

    def test_real_reader_rejects_incomplete_or_conflicting_success(self):
        submission, _ = self.submit_fixture()
        client = self.root / 'flux'
        client.write_text("""#!/bin/sh
cd "${0%/*}" || exit 1
case "$1:$2" in
    getattr:broker.starttime) echo 123.5 ;;
    job:wait-event) exit 0 ;;
    job:eventlog) cat events ;;
    job:status) cat status ;;
    job:info) cat allocation ;;
    *) exit 99 ;;
esac
""")
        client.chmod(0o700)
        self.enterContext(patch.object(jobs, '_client_environment', return_value={'PATH': f'{self.root}:/usr/bin:/bin'}))
        receipt = {'job_id': submission.job_id, 'path': '/scratch'}
        (self.record / 'scratch.json').write_text(json.dumps(receipt))
        (self.record / 'cleanup.json').write_text(json.dumps(dict(receipt, removed=True, process_group_empty=True)))
        (self.root / 'allocation').write_text('{"version":1,"execution":{"R_lite":[{"rank":"0"}]}}')

        def collect(*statuses, missing=(), reported=0):
            events = [{'name': name} for name in ('alloc', 'start') if name not in missing]
            events += [{'name': 'finish', 'context': {'status': value}} for value in statuses]
            (self.root / 'events').write_text('\n'.join(map(json.dumps, [*events, {'name': 'clean'}])))
            (self.root / 'status').write_text(json.dumps({'id': jobs.job_id_number(submission.job_id),
                'exception_occurred': False, 'result': 1, 'waitstatus': reported}))
            outcome = jobs.collect_job(submission)
            self.assertEqual((self.root / 'events').read_bytes(), (self.record / 'eventlog.json').read_bytes())
            return outcome

        self.assertEqual(collect(0).status, 'succeeded')
        for result in (collect(7 << 8, 0), collect(0, 0), collect(2**80), collect(0, reported=256),
                       collect(0, missing={'start'}), collect(0, missing={'alloc'})):
            self.assertEqual(result.status, 'unknown')
            self.assertIn('eventlog:', result.query_error)
        (self.root / 'allocation').unlink()
        (self.record / 'cleanup.json').unlink()
        self.assertEqual(collect(0, missing={'alloc', 'start'}).status, 'unknown')
        self.assertNotEqual((self.record / 'R.returncode').read_text().strip(), '0')
        failed = self.collect_fixture(finish=7 << 8, result=2, submission=submission)
        self.assertEqual(failed.status, 'failed')
        observed = jobs.collect_job(submission)
        self.assertEqual((observed.status, observed.payload_exit), ('failed', 7))
        self.assertIn('eventlog:', observed.query_error)

    def test_failure_or_cancel_before_allocation_needs_no_scratch(self):
        for native, status in ((2, 'failed'), (4, 'canceled')):
            self.record = self.root / status
            result = self.collect_fixture(finish=None, allocated=False, result=native)
            self.assertEqual((result.status, result.payload_exit, result.query_error), (status, None, None))

    def test_payload_failure_is_separate_from_query_failure(self):
        result = self.collect_fixture(finish=7 << 8, result=2, status_rc=7)
        self.assertEqual((result.status, result.payload_exit, result.query_error), ('failed', 7, None))

    def test_completed_payload_with_late_fatal_exception_stays_failed(self):
        for cleanup_ok in (True, False):
            with self.subTest(cleanup_ok=cleanup_ok):
                self.record = self.root / f'late-fatal-{cleanup_ok}'
                result = self.collect_fixture(finish=0, result=1, exception='exec',
                                              status_rc=125, cleanup_ok=cleanup_ok)
                self.assertEqual((result.status, result.payload_exit), ('failed', 0))
                if cleanup_ok:
                    self.assertIsNone(result.query_error)
                else:
                    self.assertIn('scratch:', result.query_error)

    def test_other_native_status_id_never_authorizes_selected_job(self):
        result = self.collect_fixture(wrong_id=True)
        self.assertEqual(result.status, 'unknown')
        self.assertIn('status:', result.query_error)

    def test_conclusive_failure_survives_cleanup_error(self):
        result = self.collect_fixture(finish=7 << 8, result=2, status_rc=7, cleanup_ok=False)
        self.assertEqual((result.status, result.payload_exit), ('failed', 7))
        self.assertIn('cleanup unverified', result.query_error)

    def test_success_without_cleanup_stays_unavailable(self):
        result = self.collect_fixture(cleanup_ok=False)
        self.assertEqual((result.status, result.payload_exit), ('unknown', 0))
        self.assertIn('cleanup unverified', result.query_error)

    def test_cleanup_reads_are_bounded_strict_and_owned(self):
        positive = self.collect_fixture()
        self.assertEqual((positive.status, positive.payload_exit), ('succeeded', 0))
        for mutation in ('scratch-duplicate', 'cleanup-oversize', 'cleanup-symlink'):
            with self.subTest(mutation=mutation):
                self.record = self.root / mutation
                result = self.collect_fixture(malformed=mutation)
                self.assertEqual((result.status, result.payload_exit), ('unknown', 0))
                self.assertIn('cleanup unverified', result.query_error)

    def test_query_failure_keeps_observed_payload_exit(self):
        result = self.collect_fixture(finish=7 << 8, result=2, malformed='status')
        self.assertEqual((result.status, result.payload_exit), ('unknown', 7))
        self.assertIn('status:', result.query_error)

    def test_dependency_failure_does_not_require_nonexistent_allocation(self):
        result = self.collect_fixture(finish=None, result=2, exception='dependency', allocated=False)
        self.assertEqual((result.status, result.payload_exit, result.query_error), ('dependency-failed', None, None))
        self.assertTrue((self.record / 'stdout.missing').exists())

    def test_cancel_is_terminal_native_result(self):
        result = self.collect_fixture(finish=15, result=4, exception='cancel')
        self.assertEqual((result.status, result.payload_exit, result.query_error), ('canceled', -15, None))

    def test_nonblocking_collection_does_not_wait_or_claim_success(self):
        result = self.collect_fixture(finish=None, clean=False)
        self.assertEqual((result.status, result.payload_exit, result.query_error), ('running', None, None))
        self.assertFalse((self.record / 'status.json').exists())

    def test_bad_eventlog_is_unknown(self):
        result = self.collect_fixture(malformed='eventlog')
        self.assertEqual(result.status, 'unknown')
        self.assertIn('eventlog:', result.query_error)

    def test_real_git_source_identity_refuses_dirty_attached_and_ignored(self):
        def git(*args):
            return subprocess.run(['git', '-C', str(self.checkout), *args], check=True,
                                  capture_output=True, text=True).stdout.strip()
        git('init', '-q')
        (self.checkout / 'payload').write_text('known source\n')
        (self.checkout / '.gitignore').write_text('ignored\n')
        git('add', 'payload', '.gitignore')
        git('-c', 'user.name=Flux fixture', '-c', 'user.email=fixture@invalid', 'commit', '-qm', 'fixture')
        with self.assertRaisesRegex(ValueError, 'detached'):
            jobs._source_identity(self.checkout)
        git('checkout', '--detach', '-q')
        identity = jobs._source_identity(self.checkout)
        self.assertEqual(identity['commit'], git('rev-parse', 'HEAD'))
        (self.checkout / 'payload').write_text('changed\n')
        with self.assertRaisesRegex(ValueError, 'clean'):
            jobs._source_identity(self.checkout)
        git('checkout', '--', 'payload')
        (self.checkout / 'ignored').write_text('untracked runtime\n')
        with self.assertRaisesRegex(ValueError, 'clean'):
            jobs._source_identity(self.checkout)

    def test_stock_shape_includes_only_requested_resources(self):
        self.assertEqual(jobs._shape(self.resources), 'slot/[core=2;memory=3]')
        self.assertEqual(jobs._shape(jobs.FluxResources(1, 1, 0, 120)), 'slot/[core=1;memory=1]')
        self.assertEqual(jobs._shape(jobs.FluxResources(4, 8, 2, 3600)),
                         'slot/[core=4;memory=8;gpu=2]')

    def instance_query(self, args, **kwargs):
        if args[0] == 'getattr':
            return self.completed('900.5\n')
        if args[0] == 'config':
            return self.completed(self.live_config)
        if args[0] == 'kvs':
            return self.completed(self.live_r)
        if args[0] == 'resource':
            return self.completed(self.online)
        if args[0] == 'hostlist':
            return self.completed('dl380g10 sparky sparklina unknown\n')
        if args[0] == 'overlay':
            return self.completed(self.overlay)
        if args[0] == 'submit':
            return self.completed('12345\n')
        self.fail('unexpected query')

    def live_instance(self):
        self.live_config = '{"sched-fluxion-resource":{"policy":"low"}}\n'
        self.live_r = json.dumps({'version': 1, 'execution': {'R_lite': [
            {'rank': '0-1'}, {'rank': '4-5'}],
            'nodelist': ['dl380g10,sparky,sparklina,unknown']}}) + '\n'
        self.online = '0-1,4-5\n'
        self.overlay = '0 coordinator: full\n1 worker1: full\n4 worker4: full\n5 worker5: full\n'

    @contextmanager
    def mock_instance(self, *, uri=None, query=None):
        with patch.dict(os.environ, {'FLUX_URI': uri or self.profile['uri']}), \
                patch.object(jobs, '_flux_run', side_effect=query or self.instance_query) as run:
            yield run

    def test_real_container_admission_consumes_real_launch_profile(self):
        from prismaquant import native_results
        from tools.tessera_campaign_container import native_admission

        self.live_instance()
        with self.mock_instance(), patch.object(jobs, '_source_identity', return_value=self.source):
            submission = self.submit(['/bin/true'])
        launch = json.loads((self.record / 'launch.json').read_bytes())
        context = {'job_id': submission.job_id, 'record_dir': str(self.record),
            'launch_sha256': submission.launch_sha256, 'source': self.source,
            'resources': launch['resources']}
        environ = {'FLUX_JOB_ID': submission.job_id, 'OUT': str(self.record)}
        # Only the independently verified running-job context is a unit seam.
        # The saved launch, profile producer and admission consumer are real.
        with patch.dict(os.environ, environ), \
                patch.object(native_results, 'execution_context', return_value=context):
            admission = native_admission(environ)
        self.assertEqual(admission['profile'], {key: launch['profile'][key]
            for key in ('profile', 'config_sha256', 'r_sha256')})
        self.assertEqual(admission['profile']['r_sha256'],
                         hashlib.sha256(self.live_r.encode()).hexdigest())

    def test_empty_live_config_is_hashed_without_refusal(self):
        self.live_instance()
        self.live_config = '{}\n'
        with self.mock_instance():
            profile = jobs._profile_identity(self.resources)
        self.assertEqual(profile['config_sha256'], hashlib.sha256(b'{}\n').hexdigest())

    def test_host_mapping_follows_ranks_not_R_lite_order(self):
        # ``flux R decode --include=RANK --nodelist`` of Flux 0.91 gives hosts in rank order for unsorted rows too.
        self.live_instance()
        model = json.loads(self.live_r)
        model['execution']['R_lite'].reverse()
        self.live_r = json.dumps(model)
        self.online = '0'
        self.overlay = '0 worker0: full\n1 worker1: offline\n4 coordinator: offline\n5 worker5: offline\n'
        with self.mock_instance():
            profile = jobs._profile_identity(jobs.FluxResources(1, 1, 0, 30, 'host:dl380g10'))
            self.assertEqual([row['rank'] for row in profile['rank_health'] if row['eligible']], [0])
            self.online = '4'
            with self.assertRaisesRegex(ValueError, 'eligible rank.*online'):
                jobs._profile_identity(jobs.FluxResources(1, 1, 0, 30, 'host:dl380g10'))

    def test_missing_nodelist_refuses_clearly(self):
        self.live_instance()
        model = json.loads(self.live_r)
        del model['execution']['nodelist']
        self.live_r = json.dumps(model)
        with self.mock_instance(), self.assertRaisesRegex(ValueError, 'live Flux R requires a nonempty nodelist'):
            jobs._profile_identity(self.resources)

    def test_unbound_identity_records_health_without_imposing_portable_placement(self):
        self.live_instance()
        self.online = '0'
        self.overlay = self.overlay.replace('worker1: full', 'worker1: offline').replace('worker4: full', 'worker4: offline').replace('worker5: full', 'worker5: offline')
        with self.mock_instance(), patch.object(jobs, '_source_identity', return_value=self.source):
            profile = jobs._profile_identity()
            self.assertTrue(all(row['eligible'] is None for row in profile['rank_health']))
            self.assertEqual([row['rank'] for row in profile['rank_health'] if not row['online']], [1, 4, 5])
            jobs.validate_job(checkout=self.checkout,
                              resources=jobs.FluxResources(1, 1, 0, 30, 'host:dl380g10'))
            jobs.validate_job(checkout=self.checkout, resources=self.resources)

    def test_changed_instance_identity_submits_and_records_observations(self):
        self.live_instance()
        hashes = []
        for index in range(2):
            self.record = self.root / f'new-instance-{index}'
            if index:
                self.live_config = '{"sched-fluxion-resource":{"policy":"high"}}\n'
                self.live_r = self.live_r.replace('4-5', '7-8')
                self.online = '0-1,7-8\n'
                self.overlay = self.overlay.replace('4 worker4', '7 worker7').replace('5 worker5', '8 worker8')
            uri = f'local:///coordinator/run-{index}/local-0'
            with self.mock_instance(uri=uri) as run, patch.object(jobs, '_source_identity', return_value=self.source):
                submission = self.submit(['/bin/true'])
            receipt = json.loads((self.record / 'submission.json').read_text())
            profile = receipt['profile']
            self.assertEqual(profile, json.loads((self.record / 'launch.json').read_text())['profile'])
            self.assertEqual((profile['uri'], profile['broker_starttime']), (uri, '900.5'))
            self.assertEqual(profile['config_sha256'], hashlib.sha256(self.live_config.encode()).hexdigest())
            self.assertEqual(profile['r_sha256'], hashlib.sha256(self.live_r.encode()).hexdigest())
            self.assertEqual(submission.job_id, '12345')
            self.assertEqual(sum(call.args[0][0] == 'submit' for call in run.call_args_list), 1)
            self.assertTrue(all(call.kwargs['uri'] == uri for call in run.call_args_list))
            hashes.append((profile['config_sha256'], profile['r_sha256']))
        self.assertNotEqual(hashes[0][0], hashes[1][0])
        self.assertNotEqual(hashes[0][1], hashes[1][1])

    def test_invalid_online_ranks_or_ambiguous_overlay_refuse_before_submit(self):
        for online, overlay in (
                ('', None), ('0-1,4-6', None),
                (None, '0 coordinator: full\n1 worker1: full\n4 worker4: full\n4 worker4: offline\n'),
                (None, '0 coordinator: full\n1 worker1: full\n4 worker4: full\n4 worker4: full\n')):
            self.live_instance()
            if online is not None:
                self.online = online
            if overlay is not None:
                self.overlay = overlay
            with self.subTest(online=online, overlay=overlay), self.mock_instance() as run, \
                    patch.object(jobs, '_source_identity', return_value=self.source), \
                    self.assertRaises(ValueError):
                self.submit(['/bin/true'])
            self.assertFalse(any(call.args[0][0] == 'submit' for call in run.call_args_list))
            self.assertFalse(self.record.exists())

    def test_one_spark_offline_allows_portable_and_host_submits(self):
        for placement, online, succeeds in (
                ('host:dl380g10', '0,4', True), ('x86_64', '0', True),
                ('portable', '0,4', True), ('portable', '5', False),
                ('portable', '', False), ('aarch64', '0', False), ('aarch64', '5', False)):
            self.live_instance()
            model = json.loads(self.live_r)
            model['execution']['properties'] = {'x86_64': '0,5', 'aarch64': '1,4-5'}
            self.live_r = json.dumps(model)
            self.online = online
            self.overlay = '0 coordinator: partial\n1 worker1: offline\n4 worker4: offline\n5 worker5: offline\n'
            for rank in jobs._allocation_ids(online) if online else ():
                self.overlay = self.overlay.replace(f'worker{rank}: offline', f'worker{rank}: full')
            self.record = self.root / ('health-' + placement.replace(':', '-') + '-' + str(succeeds) + '-' + online)
            resources = jobs.FluxResources(1, 1, 0, 30, placement)
            with self.subTest(placement=placement, online=online), self.mock_instance(), \
                    patch.object(jobs, '_source_identity', return_value=self.source):
                if succeeds:
                    jobs.validate_job(checkout=self.checkout, resources=resources)
                    self.submit(['/bin/true'], resources=resources)
                    health = json.loads((self.record / 'submission.json').read_text())['profile']['rank_health']
                    self.assertEqual([row['rank'] for row in health if not row['online']],
                                     [rank for rank in (0, 1, 4, 5)
                                      if rank not in jobs._allocation_ids(online)])
                    self.assertFalse(health[-1]['eligible'])
                    if placement == 'x86_64':
                        launch = json.loads((self.record / 'launch.json').read_text())
                        self.assertIn('--requires=host:dl380g10,sparky,sparklina & x86_64', launch['native_argv'])
                else:
                    with self.assertRaises(ValueError):
                        jobs.validate_job(checkout=self.checkout, resources=resources)

    def test_instance_restarting_during_preflight_refuses_submission(self):
        self.live_instance()
        starts = iter(('900.5\n', '901.0\n'))
        def query(args, **kwargs):
            if args[0] == 'getattr':
                return self.completed(next(starts))
            return self.instance_query(args, **kwargs)
        with self.mock_instance(query=query) as run, \
                patch.object(jobs, '_source_identity', return_value=self.source), \
                self.assertRaisesRegex(ValueError, 'changed during preflight'):
            self.submit(['/bin/true'])
        self.assertFalse(any(call.args[0][0] == 'submit' for call in run.call_args_list))
        self.assertFalse(self.record.exists())

    def test_missing_uri_and_missing_or_repeated_live_ranks_refuse(self):
        for uri in ('local:///bad uri', 'local:///bad\0uri'):
            with patch.object(os, 'environ', {'FLUX_URI': uri}), self.assertRaises(ValueError):
                jobs._instance_uri()
        for rows in ([], [{'rank': '0-2'}, {'rank': '2'}], [{'rank': ''}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                jobs._instance_ranks({'version': 1, 'execution': {'R_lite': rows}})

    def allocation(self, core_class=None):
        cores = [{'type': 'core', 'id': i, 'rank': 5,
                  'properties': {'os-pus': str(i + 20)}} for i in (0, 1)]
        if core_class is not None:
            for core in cores:
                core['properties']['core-type'] = core_class
        nodes = cores + [{'type': 'memory', 'id': i, 'rank': 5} for i in (0, 1, 2)]
        if core_class:
            nodes += [{'type': core_class, 'id': i, 'rank': 5} for i in (0, 1)]
        return {'version': 1, 'execution': {'R_lite': [{'rank': '5', 'children': {'core': '0-1'}}],
                'nodelist': ['worker5']}, 'scheduling': {'graph': {'nodes': [
                    {'metadata': node} for node in nodes]}}}

    def test_allocation_accepts_any_core_class_and_ranks_from_live_R(self):
        ranks = jobs._instance_ranks({'version': 1, 'execution': {'R_lite': [{'rank': '0-1,4-5'}]}})
        with patch.object(jobs.socket, 'gethostname', return_value='worker5'), \
                patch.object(os, 'sched_getaffinity', return_value={20, 21}):
            for core_class in ('eff', 'perf', None):
                with self.subTest(core_class=core_class):
                    jobs._require_allocation(self.allocation(core_class), self.resources, ranks)

    def test_pair_checks_both_hosts_and_only_local_affinity(self):
        self.enterContext(patch.dict(os.environ, FLUX_JOB_NNODES='2', FLUX_TASK_RANK='0'))
        resources = jobs.FluxResources(2, 3, 0, 60, 'host:sparklina,sparky', nodes=2)
        allocation = self.allocation()
        allocation['execution']['nodelist'] = ['sparky,sparklina']
        allocation['execution']['R_lite'] = [{'rank': '5', 'children': {'core': '0-1'}},
                                             {'rank': '4', 'children': {'core': '5-6'}}]
        nodes = allocation['scheduling']['graph']['nodes']
        for item in self.allocation()['scheduling']['graph']['nodes']:
            leaf = item['metadata']
            leaf['rank'] = 4
            if leaf['type'] == 'core':
                leaf['id'] += 5
                leaf['properties']['os-pus'] = str(leaf['id'])
            nodes.append(item)
        with patch.object(jobs.socket, 'gethostname', return_value='sparky'), \
                patch.object(os, 'sched_getaffinity', return_value={5, 6}):
            jobs._require_allocation(allocation, resources, {4, 5})
        with patch.dict(jobs._HOSTS, {'spark1': (), 'spark2': ()}), \
                patch.object(jobs.socket, 'gethostname', return_value='spark1'), \
                patch.object(os, 'sched_getaffinity', return_value={5, 6}), \
                patch.object(jobs, '_checked', return_value='spark1 spark2\n') as query:
            pair = jobs.FluxResources(2, 3, 0, 60, 'host:spark2,spark1', nodes=2)
            compressed = dict(allocation, execution=dict(allocation['execution'], nodelist=['spark[1-2]']))
            jobs._require_allocation(compressed, pair, {4, 5})
            query.assert_called_once_with(['hostlist', '--expand', 'spark[1-2]'], uri=None)
            query.return_value = 'spark2 spark1\n'
            with self.assertRaisesRegex(ValueError, 'task rank'):
                jobs._require_allocation(compressed, pair, {4, 5})
            with patch.dict(os.environ, FLUX_TASK_RANK='1'), self.assertRaisesRegex(ValueError, 'affinity'):
                jobs._require_allocation(compressed, pair, {4, 5})
        os.environ['FLUX_TASK_RANK'] = '1'
        with patch.object(jobs.socket, 'gethostname', return_value='sparklina'), \
                patch.object(os, 'sched_getaffinity', return_value={20, 21}):
            jobs._require_allocation(allocation, resources, {4, 5})
            nodes.pop()
            with self.assertRaisesRegex(ValueError, 'admitted resources'):
                jobs._require_allocation(allocation, resources, {4, 5})

    def test_allocation_refuses_counts_rank_core_ids_and_physical_affinity_mismatch(self):
        mutations = {
            'missing-core': lambda a: a['scheduling']['graph']['nodes'].pop(0),
            'missing-memory': lambda a: a['scheduling']['graph']['nodes'].pop(),
            'extra-gpu': lambda a: a['scheduling']['graph']['nodes'].append({'metadata': {'type': 'gpu', 'rank': 5, 'id': 0}}),
            'foreign-leaf': lambda a: a['scheduling']['graph']['nodes'][0]['metadata'].update(rank=1),
            'core-ids': lambda a: a['execution']['R_lite'][0]['children'].update(core='1-2'),
            'pu': lambda a: a['scheduling']['graph']['nodes'][0]['metadata']['properties'].update({'os-pus': '19'}),
        }
        with patch.object(jobs.socket, 'gethostname', return_value='worker5'), \
                patch.object(os, 'sched_getaffinity', return_value={20, 21}):
            for label, mutate in mutations.items():
                allocation = self.allocation()
                mutate(allocation)
                with self.subTest(label=label), self.assertRaises(ValueError):
                    jobs._require_allocation(allocation, self.resources, {0, 1, 5})
            with self.assertRaisesRegex(ValueError, 'rank differs'):
                jobs._require_allocation(self.allocation(), self.resources, {0, 1, 4})

    def test_legacy_profile_launch_still_validates_and_collects_without_rewriting(self):
        self.profile['profile'] = jobs._LEGACY_PROFILE
        submission, _ = self.submit_fixture()
        launch = json.loads((self.record / 'launch.json').read_text())
        launch['native_argv'] = jobs._native_arguments(launch['argv'], self.source,
            self.resources, self.record, [], jobs._environment(self.record, None), None,
            profile=jobs._LEGACY_PROFILE)
        # An actual old receipt has no extra profile evidence member.
        (self.record / 'submitted-job.json').unlink()
        jobs._publish_flux_json(self.record / 'launch.json', launch)
        jobs._publish_flux_json(self.record / 'submission.json', {
            'schema': 'pq.flux.submission.v1', 'state': 'submitted', 'job_id': submission.job_id,
            'launch_sha256': hashlib.sha256(jobs._json_bytes(launch)).hexdigest()})
        submission = jobs.load_submission(self.record)
        before = (self.record / 'launch.json').read_bytes()
        jobs.validate_launch(submission, argv=launch['argv'], source=self.source, resources=self.resources)
        with patch.dict(os.environ, {'FLUX_URI': 'local:///different-coordinator'}), \
                patch.object(jobs, '_flux_run', return_value=self.completed('123.5\n')) as run:
            jobs._validate_submission(submission)
            with self.assertRaisesRegex(RuntimeError, 'another Flux instance'):
                jobs.validate_dependency(submission)
        self.assertEqual(run.call_args.kwargs['uri'], self.profile['uri'])
        self.assertEqual((self.record / 'launch.json').read_bytes(), before)
        self.record = self.root / 'legacy-terminal'
        result = self.collect_fixture()
        self.assertEqual((result.status, result.payload_exit, result.query_error), ('succeeded', 0, None))

    def test_resolver_uses_minimal_environment_and_short_timeout(self):
        with patch.object(os, 'environ', {}), \
                patch.object(subprocess, 'run', return_value=self.completed('local:///fleet/local-2\n')) as run:
            self.assertEqual(jobs._instance_uri(), 'local:///fleet/local-2')
        self.assertEqual(run.call_args.args[0], [jobs._URI_RESOLVER])
        self.assertEqual(run.call_args.kwargs['env'], {'PATH': '/usr/bin:/bin'})
        self.assertEqual(run.call_args.kwargs['timeout'], 5)

    def test_empty_uri_tries_resolver(self):
        with patch.object(os, 'environ', {'FLUX_URI': ''}), \
                patch.object(subprocess, 'run', return_value=self.completed('local:///fleet/local-2\n')) as run:
            self.assertEqual(jobs._instance_uri(), 'local:///fleet/local-2')
        run.assert_called_once()
        with patch.object(os, 'environ', {'FLUX_URI': ''}), \
                patch.object(subprocess, 'run', side_effect=FileNotFoundError()), \
                self.assertRaisesRegex(ValueError, 'FLUX_URI.*resolver.*tried both sources'):
            jobs._instance_uri()

    def test_explicit_uri_does_not_call_resolver(self):
        with patch.object(os, 'environ', {'FLUX_URI': 'local:///chosen'}), \
                patch.object(subprocess, 'run') as run:
            self.assertEqual(jobs._instance_uri(), 'local:///chosen')
        run.assert_not_called()

    def test_resolver_failure_and_missing_resolver_refuse(self):
        for output, rc in (('local:///fleet\n', 1), ('', 0), ('ssh://fleet/path\n', 0),
                           ('local:///fleet\nextra\n', 0), (' local:///fleet\n', 0),
                           ('local:///bad uri\n', 0), ('local:///bad\0uri', 0)):
            with self.subTest(output=output, rc=rc), patch.object(os, 'environ', {}), \
                    patch.object(subprocess, 'run', return_value=self.completed(output, rc)), \
                    self.assertRaisesRegex(ValueError, 'resolver failed'):
                jobs._instance_uri()
        for error in (FileNotFoundError(), subprocess.TimeoutExpired('resolver', 5)):
            with patch.object(os, 'environ', {}), \
                    patch.object(subprocess, 'run', side_effect=error), \
                    self.assertRaisesRegex(ValueError, 'resolver is unavailable'):
                jobs._instance_uri()

    def test_client_prefix_is_lazy_and_follows_instance_changes(self):
        self.instance.write_text('/opt/flux-client fleet-run\n')
        with patch.object(Path, 'read_text', side_effect=AssertionError('import touched filesystem')):
            runpy.run_module('prismaquant.flux_jobs', run_name='prismaquant._import_probe', alter_sys=True)
        self.assertEqual(jobs._client_environment()['PATH'],
                         '/opt/flux-client/install/bin:/opt/flux-client/deps/bin:/usr/bin:/bin')
        self.instance.write_text('/new/client other-run\n')
        with patch.object(os, 'environ', {'FLUX_URI': 'local:///chosen'}), \
                patch.object(subprocess, 'run', return_value=self.completed()) as run:
            jobs._flux_run(['resource', 'list'])
        self.assertEqual(run.call_args.args[0][0], '/new/client/install/bin/flux')
        self.assertEqual(run.call_args.kwargs['env']['LD_LIBRARY_PATH'],
                         '/new/client/install/lib:/new/client/deps/lib')

    def test_missing_or_malformed_instance_refuses(self):
        for value in ('', '/opt/flux', 'relative run\n', '/opt/flux run extra\n',
                      '/opt/flux run\n/other run\n', '/opt/../flux run\n',
                      '/opt/flux ../run\n', '/opt/flux run\x00', '/opt//flux run\n'):
            self.instance.write_text(value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'INSTANCE'):
                jobs._client_environment()
        self.instance.unlink()
        with self.assertRaisesRegex(ValueError, 'INSTANCE'):
            jobs._client_environment()

    def test_payload_uses_system_tools_without_coordinator_scratch(self):
        with patch.dict(os.environ, {'FLUX_SCRATCH': '/unqualified/coordinator-root'}):
            environment = jobs._environment(self.record, None)
        self.assertEqual(environment['PATH'], '/usr/bin:/bin')
        self.assertNotIn('FLUX_SCRATCH', environment)
        self.assertNotIn('LD_LIBRARY_PATH', environment)

    def test_instance_scratch_is_qualified_used_and_removed(self):
        self.run_payload_memory_case(False)

    def test_unreadable_memory_peak_is_nonfatal(self):
        self.run_payload_memory_case(True)

    def test_memory_receipt_write_failure_preserves_payload_exit(self):
        self.run_payload_memory_case(False, write_failure=True, payload_exit=7)

    def test_memory_bookkeeping_preserves_early_wrapper_error(self):
        self.run_payload_memory_case(False, early_failure=True)

    def test_unresolved_process_group_keeps_scratch(self):
        self.run_payload_memory_case(False, stuck=True)

    def run_payload_memory_case(self, unreadable, *, write_failure=False,
                                early_failure=False, payload_exit=0, stuck=False):
        scratch_root = self.root / 'instance-scratch'
        scratch_root.mkdir()
        self.record.mkdir()
        def query(args, **kwargs):
            if args[0] == '/usr/bin/findmnt':
                self.assertEqual(args[-1], str(scratch_root))
                return 'xfs\n'
            return self.source['commit'] if args[1:] == ['rev-parse', 'HEAD'] else ''
        fake_cgroup = self.root / 'proc-self-cgroup'
        fake_cgroup.write_text('0::/user.slice/shell-f123:sys.service\n')
        fake_peak = self.root / 'sys-fs-cgroup/user.slice/shell-f123:sys.service/memory.peak'
        fake_peak.parent.mkdir(parents=True)
        if not unreadable:
            fake_peak.write_text('123456\n')
        original_read = Path.read_text
        def read(path, *args, **kwargs):
            if str(path) == '/proc/self/cgroup':
                return original_read(fake_cgroup)
            if str(path) == '/sys/fs/cgroup/user.slice/shell-f123:sys.service/memory.peak':
                return original_read(fake_peak)
            return original_read(path, *args, **kwargs)
        original_write = Path.write_text
        def write(path, data, *args, **kwargs):
            if write_failure and 'memory_peak_bytes' in data:
                return original_write(path, data[:12])
            return original_write(path, data, *args, **kwargs)
        def affinity(pid):
            if early_failure:
                raise RuntimeError('fixture affinity unavailable')
            return {0}
        environment = {'OUT': str(self.record), 'FLUX_SCRATCH': str(scratch_root), 'FLUX_JOB_ID': 'ƒ123'}
        child = SimpleNamespace(pid=123, wait=lambda **_: payload_exit, poll=lambda: payload_exit)
        clock = [0]
        with patch.dict(os.environ, environment, clear=True), \
                patch.object(sys, 'argv', ['payload', self.source['commit'], '3', '/bin/true']), \
                patch.object(jobs.socket, 'gethostname', return_value='dl380g10'), \
                patch.object(subprocess, 'check_output', side_effect=query), \
                patch.object(subprocess, 'Popen', return_value=child), \
                patch.object(os, 'killpg', side_effect=None if stuck else ProcessLookupError()) as kill, \
                patch('time.monotonic', lambda: clock[0]), \
                patch('time.sleep', lambda _: clock.__setitem__(0, clock[0] + 1)), \
                patch.object(os, 'sched_getaffinity', side_effect=affinity), \
                patch.object(Path, 'read_text', read), \
                patch.object(Path, 'write_text', write), \
                patch('ctypes.CDLL', return_value=SimpleNamespace(prctl=lambda *_: 0)), patch('os.waitpid', side_effect=ChildProcessError()), \
                patch('signal.signal'), self.assertRaises(RuntimeError if early_failure else SystemExit) as exit:
            exec(PAYLOAD_CODE, {})
        if stuck:
            cleanup = json.loads((self.record / 'cleanup.json').read_text())
            self.assertEqual(exit.exception.code, 1)
            self.assertEqual([c.args for c in kill.call_args_list if c.args[1]],
                             [(123, signal.SIGTERM), (123, signal.SIGKILL)])
            self.assertTrue((scratch_root / 'f123').is_dir())
            self.assertFalse(cleanup['removed'] or cleanup['process_group_empty'])
            self.assertEqual(cleanup['process_group'], 123)
            return
        self.assertFalse((scratch_root / 'f123').exists())
        self.assertTrue(json.loads((self.record / 'cleanup.json').read_text())['removed'])
        if early_failure:
            self.assertEqual(str(exit.exception), 'fixture affinity unavailable')
            self.assertFalse((self.record / 'scratch.json').exists())
            return
        self.assertEqual(exit.exception.code, payload_exit)
        observation = json.loads((self.record / 'scratch.json').read_text())
        if write_failure:
            self.assertEqual(observation['child_pid'], 123)
            self.assertNotIn('memory_peak_bytes', observation)
            return
        self.assertEqual(observation['memory_gib'], 3)
        self.assertEqual(observation['memory_peak_bytes'], None if unreadable else 123456)
        if unreadable:
            self.assertEqual(observation['memory_peak_error'], 'FileNotFoundError')
        else:
            self.assertNotIn('memory_peak_error', observation)
        self.assertEqual(observation['root_source'], 'instance')
        self.assertEqual(observation['path'], str(scratch_root / 'f123'))
        self.assertFalse((scratch_root / 'f123').exists())
        self.assertTrue(json.loads((self.record / 'cleanup.json').read_text())['removed'])

    def test_launcher_allow_lists_have_no_secret_like_names(self):
        from tools import tessera_campaign_container as adapter
        from prismaquant import staged_manifest
        names = {*jobs._environment(self.record, {'XDG_RUNTIME_DIR': '/run/user/1000'}),
                 *adapter.AMBIENT_SETTINGS, *adapter.BOUNDED_CAPTURE_ENV,
                 *adapter.CONTAINER_CACHE_ENV, adapter.SAFE_PATH_ENV,
                 adapter.CHECKOUT_COMMIT_ENV, adapter.DEV_MODE_ENV,
                 staged_manifest.PATH_ENV, staged_manifest.SHA_ENV, staged_manifest.READ_ENV,
                 'PRISMAQUANT_READ_CONTRACT_PATH', 'PRISMAQUANT_STAGED_ALLOWED_TIERS'}
        # Container cache entries pair an environment name with its subdirectory.
        names = {name[0] if isinstance(name, tuple) else name for name in names}
        self.assertFalse([name for name in names if re.search('KEY|TOKEN|SECRET|PASS|AUTH', name.upper())])
        # Prefill delegates its entire native allow-list to this shared owner.
        from prismaquant import quality_prefill_flux
        self.assertIs(quality_prefill_flux.flux_jobs, jobs)

    def test_client_never_inherits_ambient_environment(self):
        self.instance.write_text('/opt/flux-client fleet-run\n')
        with patch.dict(os.environ, {'FLUX_URI': self.profile['uri'], 'PB_ACTION_KEY': 'fixture', 'API_TOKEN': 'fixture', 'FLUX_KVS_NAMESPACE': 'fixture'}), \
                patch.object(subprocess, 'run', return_value=self.completed()) as run:
            jobs._flux_run(['resource', 'list'])
        self.assertEqual(set(run.call_args.kwargs['env']), {'PATH', 'HOME', 'LD_LIBRARY_PATH', 'FLUX_URI'})


@pytest.fixture(scope="module")
def authenticated_source(tmp_path_factory):
    checkout = tmp_path_factory.mktemp("authenticated-source")

    def git(*args):
        return subprocess.run(["git", "-C", str(checkout), *args],
                              check=True, capture_output=True, text=True).stdout

    (checkout / "committed.py").write_text("# authenticated source\n")
    git("init", "-q")
    git("add", "committed.py")
    git("-c", "user.name=CPU fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "authenticated source")
    git("checkout", "--detach", "-q")
    head, tree = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    return checkout, head, tree


@pytest.mark.parametrize("placement", ["inside", "sibling"])
def test_generated_fixture_placement_preserves_the_source_cleanliness_guard(
        tmp_path, placement, authenticated_source):
    source, head, tree = authenticated_source
    checkout = tmp_path / "authenticated-checkout"
    shutil.copytree(source, checkout)
    workspace = (checkout / "generated" if placement == "inside"
                 else checkout.parent / "fixture-work")
    workspace.mkdir()
    (workspace / "fixture.py").write_text("# independently generated fixture\n")
    if placement == "inside":
        with pytest.raises(ValueError, match="source checkout must be clean"):
            jobs._source_identity(checkout)
    else:
        snapshots = jobs._source_identity(checkout)
        assert snapshots["commit"] == head
        assert snapshots["tree"] == tree and snapshots["checkout"] == str(checkout)


if __name__ == '__main__':
    unittest.main()


def test_fixture_root_survives_a_linked_temporary_directory(tmp_path, monkeypatch):
    target = tmp_path / 'target'
    target.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(tempfile, 'tempdir', str(link))
    result = unittest.TestResult()
    FluxJobsTests('test_profile_renders_stock_slot_and_memory_and_portability').run(result)
    assert result.wasSuccessful()


@pytest.mark.parametrize('write_error', [True, False])
def test_wrapper_reaps_group_on_receipt_failure_or_orphaned_worker(tmp_path, write_error):
    # Run the subreaper in a private process. No broker or host filesystem is required.
    setup = """
socket.gethostname = lambda: 'dl380g10'
subprocess.check_output = lambda args, **kw: 'xfs' if args[0].endswith('findmnt') else ('commit' if 'HEAD' in args else '')
"""
    if write_error:
        setup += """
write = pathlib.Path.write_text
def fail_once(path, data):
    if 'child_pid' in data and 'memory_peak_bytes' not in data:
        raise OSError('receipt full')
    return write(path, data)
pathlib.Path.write_text = fail_once
"""
    wrapper = jobs._PAYLOAD.replace('out = pathlib', setup + 'out = pathlib')
    worker = 'import os, signal; os.fork() and os._exit(0); signal.pause()'
    result = subprocess.run([sys.executable, '-c', wrapper, 'commit', '3', sys.executable, '-c', worker],
                            env={**os.environ, 'OUT': str(tmp_path), 'FLUX_SCRATCH': str(tmp_path),
                                 'FLUX_JOB_ID': 'f123'}, capture_output=True, timeout=30)
    assert result.returncode == int(write_error), result.stderr
    if write_error:
        assert b'receipt full' in result.stderr
    pid = json.loads((tmp_path / 'scratch.json').read_text())['child_pid']
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    cleanup = json.loads((tmp_path / 'cleanup.json').read_text())
    assert cleanup['process_group_empty'] and cleanup['removed'] and not (tmp_path / 'f123').exists()
