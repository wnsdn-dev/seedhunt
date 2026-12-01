"""Coordinator/worker fault tests: no real wallet data or GPU needed."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coordinator as c
from worker_gpu import GpuWorker, LeaseGuard, LeaseLost, save_found


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'state.sqlite3'
        self.clock = Clock()
        self.cfg = {'target_address': '0x' + '11' * 20,
                    'unknown_positions': [1, 4, 7, 10]}
        self.s = self.new_state()

    def tearDown(self):
        self.s.db.close()
        self.directory.cleanup()

    def new_state(self, **kwargs):
        return c.State(self.cfg, 'test-only-token', state_file=self.path,
                       space_hi=10000, job_size=100, lease_ttl=20,
                       clock=self.clock, **kwargs)

    def who(self, owner='A'):
        return {'protocol': 2, 'search_id': self.s.search_id,
                'worker_id': owner, 'vm': owner, 'gpu': 'fake'}

    def claim(self, owner='A'):
        return self.s.claim(self.who(owner))

    def body(self, job, owner='A', checked=None):
        return dict(self.who(owner), job_id=job['job_id'], lease=job['lease'],
                    checked=job['skip'] if checked is None else checked)

    def test_grow_8_to_32_without_overlap(self):
        with ThreadPoolExecutor(max_workers=32) as pool:
            first = list(pool.map(self.claim, [f'g{i}' for i in range(8)]))
            extra = list(pool.map(self.claim, [f'g{i}' for i in range(8, 32)]))
        ranges = sorted((j['lo'], j['hi']) for j in first + extra)
        self.assertEqual(ranges, [(i*100, (i+1)*100) for i in range(32)])
        self.assertEqual(self.s.status()['gpus'], 32)
        self.assertEqual([(j['lo'], j['hi']) for j in first],
                         [(self.claim(f'g{i}')['lo'], self.claim(f'g{i}')['hi']) for i in range(8)])

    def test_claim_response_loss_is_idempotent(self):
        a, b = self.claim(), self.claim()
        self.assertEqual(a, b)
        self.assertEqual(self.s.status()['jobs_leased'], 1)

    def test_checkpoint_restart_and_stale_owner_fencing(self):
        a = self.claim()
        self.s.report('heartbeat', self.body(a, checked=40))
        self.s.db.close()
        self.s = self.new_state()
        b = self.claim('B')
        self.assertEqual(b['lo'], 100)  # restart must retain A's unexpired lease
        self.clock.now += 21
        replacement = self.claim('C')
        self.assertEqual(replacement['job_id'], a['job_id'])
        self.assertEqual(replacement['skip'], 40)
        self.assertNotEqual(replacement['lease'], a['lease'])
        for action in ['heartbeat', 'complete', 'release', 'found']:
            with self.assertRaises(c.QueueError):
                self.s.report(action, self.body(a, checked=100))
        self.assertIsNone(self.s.status()['found'])
        self.assertEqual(self.s.status()['raw_done'], 40)

    def test_same_identity_cannot_reuse_old_token(self):
        a = self.claim()
        self.clock.now += 21
        b = self.claim()
        self.assertEqual(a['job_id'], b['job_id'])
        with self.assertRaises(c.QueueError):
            self.s.report('heartbeat', self.body(a))

    def test_expiry_is_checked_even_without_reassignment(self):
        a = self.claim()
        self.clock.now += 20
        with self.assertRaises(c.QueueError):
            self.s.report('heartbeat', self.body(a, checked=10))

    def test_invalid_checkpoints_never_advance(self):
        a = self.claim()
        for checked in [-1, 101, 3.5, True]:
            with self.assertRaises(c.QueueError):
                self.s.report('heartbeat', self.body(a, checked=checked))
        self.s.report('heartbeat', self.body(a, checked=50))
        for action, value in [('heartbeat', 49), ('complete', 99)]:
            with self.assertRaises(c.QueueError):
                self.s.report(action, self.body(a, checked=value))
        self.assertEqual(self.s.status()['raw_done'], 50)

    def test_completed_report_retry_and_exhaustive_coverage(self):
        for i in range(100):
            a = self.claim()
            self.assertEqual(a['lo'], i*100)
            self.s.report('complete', self.body(a, checked=a['hi']))
            self.s.report('complete', self.body(a, checked=a['hi']))
        status = self.s.status()
        self.assertEqual(status['pct'], 100)
        self.assertEqual(status['jobs_done'], 100)
        self.assertEqual(self.claim()['reason'], 'exhausted')

    def test_pending_vs_exhausted(self):
        for i in range(100):
            self.claim(str(i))
        self.assertTrue(self.claim('waiter')['wait'])
        self.clock.now += 21
        self.assertIn('job_id', self.claim('waiter'))

    def test_release_after_drain_retains_progress(self):
        a = self.claim()
        self.s.report('release', self.body(a, checked=27))
        b = self.claim('B')
        self.assertEqual((b['lo'], b['skip'], b['hi']), (0, 27, 100))

    def test_found_stops_other_workers_and_survives_restart(self):
        a, b = self.claim(), self.claim('B')
        self.s.report('found', self.body(a))
        self.assertTrue(self.s.report('heartbeat', self.body(b, 'B'))['stop'])
        self.s.db.close()
        self.s = self.new_state()
        self.assertEqual(self.claim('C')['reason'], 'found')
        self.assertNotIn('lease', self.s.status()['found'])

    def test_mismatched_search_and_configuration_rejected(self):
        self.s.db.close()
        changed = dict(self.cfg, target_address='different')
        with self.assertRaises(ValueError):
            c.State(changed, 'test-only-token', state_file=self.path,
                    space_hi=10000, job_size=100, lease_ttl=20)
        self.s = self.new_state()
        with self.assertRaises(c.QueueError):
            self.s.claim(dict(self.who(), protocol=1))

    def test_status_does_not_expose_lease_or_known_words(self):
        job = self.claim()
        text = json.dumps(self.s.status())
        self.assertNotIn(job['lease'], text)
        self.assertNotIn('known_words', text)
        self.assertNotIn('search_id', text)

    def test_api_auth_and_stale_status_code(self):
        c.S = self.s
        cli = c.app.test_client()
        self.assertEqual(cli.get('/api/config').status_code, 401)
        headers = {'X-Auth-Token': 'test-only-token'}
        a = cli.post('/api/claim', json=self.who(), headers=headers).get_json()
        self.clock.now += 21
        response = cli.post('/api/heartbeat', json=self.body(a), headers=headers)
        self.assertEqual(response.status_code, 409)
        self.assertTrue(response.get_json()['stop'])

    def test_legacy_import_preserves_only_completed_prefixes(self):
        legacy = Path(self.directory.name) / 'old.json'
        legacy.write_text(json.dumps({'skips': {'1': 123, '2': 7500}, 'found': None}))
        path = Path(self.directory.name) / 'import.sqlite3'
        state = c.State(self.cfg, 'test', state_file=path, space_hi=10000,
                        job_size=100, legacy=legacy, legacy_total=2)
        self.assertEqual(state.status()['raw_done'], 2623)
        pending = state.db.execute("SELECT lo,hi FROM jobs WHERE state='pending' ORDER BY lo").fetchall()
        self.assertEqual(tuple(pending[0]), (123, 223))
        self.assertTrue(any(tuple(r) == (7500, 7600) for r in pending))
        state.db.close()

    def test_corrupt_database_not_reset(self):
        p = Path(self.directory.name) / 'corrupt.sqlite3'
        p.write_bytes(b'broken state')
        with self.assertRaises(Exception):
            c.State(self.cfg, 'test', state_file=p)
        self.assertEqual(p.read_bytes(), b'broken state')


class WorkerTests(unittest.TestCase):
    def test_late_ack_and_local_deadline(self):
        clock = Clock()
        stop = threading.Event()
        guard = LeaseGuard(stop, clock(), 20, clock)
        clock.now += 16
        self.assertTrue(guard.is_set())
        with self.assertRaises(LeaseLost):
            LeaseGuard(stop, clock() - 20, 20, clock)

    def test_network_failure_stops_before_second_batch(self):
        clock = Clock()
        stop = threading.Event()
        class Engine:
            completed_hi = 0
            batches = 0
            def run(self, lo, hi, progress, stop):
                for i in range(10):
                    if stop.is_set():
                        break
                    self.batches += 1
                    self.completed_hi += 10
                    clock.now += 6
                    progress(self.completed_hi, 10)
        class Client:
            def post(self, path, body):
                raise OSError('disconnected')
        engine = Engine()
        worker = GpuWorker(Client(), engine, {'worker_id': 'A'}, stop, '.', clock=clock, log=lambda *a, **k: None)
        worker.run_job({'job_id': 1, 'lease': 'public', 'lease_ttl': 20,
                        'lo': 0, 'hi': 100, 'skip': 0}, clock())
        self.assertEqual(engine.batches, 1)

    def test_completion_only_after_full_engine_run(self):
        calls = []
        class Engine:
            completed_hi = 100
            def run(self, lo, hi, progress, stop):
                progress(100, 10)
                return None
        class Client:
            def post(self, path, body):
                calls.append((path, body))
                return {'ok': True, 'lease_ttl': 20}
        worker = GpuWorker(Client(), Engine(), {'worker_id': 'A'}, threading.Event(), '.', log=lambda *a, **k: None)
        worker.run_job({'job_id': 1, 'lease': 'public', 'lease_ttl': 20,
                        'lo': 0, 'hi': 100, 'skip': 0}, worker.clock())
        self.assertEqual([x[0] for x in calls], ['/api/complete'])
        self.assertEqual(calls[0][1]['checked'], 100)

    def test_stopped_partial_job_does_not_mark_complete(self):
        calls = []
        shutdown = threading.Event()
        class Engine:
            completed_hi = 20
            def run(self, lo, hi, progress, stop):
                progress(20, 10)
                shutdown.set()
                return None
        class Client:
            def post(self, path, body):
                calls.append((path, body))
                return {'ok': True}
        worker = GpuWorker(Client(), Engine(), {'worker_id': 'A'}, shutdown, '.', log=lambda *a, **k: None)
        worker.run_job({'job_id': 1, 'lease': 'public', 'lease_ttl': 20,
                        'lo': 0, 'hi': 100, 'skip': 0}, worker.clock())
        self.assertEqual(calls[0][0], '/api/release')
        self.assertEqual(calls[0][1]['checked'], 20)

    def test_found_is_saved_even_if_server_unreachable(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            class Engine:
                def run(self, *a, **k):
                    return 42
                def mnemonic(self, index):
                    return 'public test mnemonic placeholder'
            class Client:
                def post(self, path, body):
                    calls.append((path, body))
                    raise OSError()
            worker = GpuWorker(Client(), Engine(), {'worker_id': 'A'}, threading.Event(), directory, log=lambda *a, **k: None)
            worker.run_job({'job_id': 1, 'lease': 'public', 'lease_ttl': 20,
                            'lo': 0, 'hi': 100, 'skip': 0}, worker.clock())
            path = Path(directory) / 'FOUND_LOCAL.txt'
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertIn('placeholder', path.read_text())
            self.assertNotIn('mnemonic', json.dumps(calls))
            self.assertTrue(worker.notification_failed)

    def test_existing_found_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            first = save_found(directory, 'public example one')
            second = save_found(directory, 'public example two')
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_text().strip(), 'public example one')


class EngineControlTests(unittest.TestCase):
    def test_hit_never_checkpoints_before_local_recovery(self):
        import importlib.util
        import types
        import numpy as np
        fake_cl = types.ModuleType('pyopencl')
        fake_cl.enqueue_fill_buffer = lambda *a: None
        fake_cl.enqueue_copy = lambda *a: types.SimpleNamespace(wait=lambda: None)
        with patch.dict(sys.modules, {'pyopencl': fake_cl}):
            spec = importlib.util.spec_from_file_location('engine_for_test', ROOT / 'engine_core.py')
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        e = mod.Engine.__new__(mod.Engine)
        e.q, e.b_out, e.zero = None, None, None
        e.batch, e.inflight = 10, 1
        e.out = np.array([1, 42, 0, 0], np.uint32)
        e._enqueue_batch = lambda *a: None
        reported = []
        hit = e.run(0, 100, progress=lambda *a: reported.append(a))
        self.assertEqual(hit, 42)
        self.assertEqual(reported, [])
        self.assertEqual(e.completed_hi, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
