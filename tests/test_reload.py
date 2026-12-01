"""Live settings changes: queue knobs, range growth, search switches, resync."""
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coordinator as c
from worker_gpu import GpuWorker, Resync

BASE = {'target_address': '0x' + '11' * 20, 'unknown_positions': [1, 4, 7, 10],
        'space_hi': 1000, 'job_size': 100, 'lease_ttl': 20}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class ReloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'state.sqlite3'
        self.config = Path(self.directory.name) / 'public-test.json'
        self.write(BASE)
        self.clock = Clock()
        self.s = c.State(dict(BASE), 'test-only-token', state_file=self.path,
                         clock=self.clock, config_file=self.config)

    def tearDown(self):
        self.s.db.close()
        self.directory.cleanup()

    def write(self, cfg):
        self.config.write_text(json.dumps(cfg))

    def who(self, owner='A', search=None):
        return {'protocol': c.PROTOCOL, 'search_id': search or self.s.search_id,
                'worker_id': owner, 'vm': owner, 'gpu': 'fake'}

    def claim(self, owner='A'):
        return self.s.claim(self.who(owner))

    def complete(self, job, owner='A'):
        return self.s.report('complete', dict(self.who(owner), job_id=job['job_id'],
                                              lease=job['lease'], checked=job['hi']))

    def test_queue_knobs_change_without_touching_running_jobs(self):
        running = self.claim('A')
        self.assertEqual((running['lo'], running['hi']), (0, 100))
        self.write(dict(BASE, job_size=250, lease_ttl=60, price=1.5, space_hi=2000))
        self.assertTrue(self.s.reload_from_file())
        self.assertFalse(self.s.reload_from_file())
        later = self.claim('B')
        self.assertEqual((later['lo'], later['hi']), (100, 350))
        self.assertEqual(later['lease_ttl'], 60)
        # The job claimed before the change keeps its own boundaries.
        self.assertEqual(self.s.claim(self.who('A'))['hi'], 100)
        status = self.s.status()
        self.assertEqual((status['raw_total'], status['price'], status['job_size']),
                         (2000, 1.5, 250))

    def test_range_growth_adds_work_and_shrink_below_progress_is_refused(self):
        for _ in range(10):
            self.complete(self.claim())
        self.assertEqual(self.s.claim(self.who())['reason'], 'exhausted')
        self.write(dict(BASE, space_hi=1200))
        self.s.reload_from_file()
        self.assertEqual((self.s.claim(self.who())['lo'],
                          self.s.claim(self.who())['hi']), (1000, 1100))
        self.write(dict(BASE, space_hi=500))
        with self.assertRaises(ValueError):
            self.s.reload_from_file()
        self.assertEqual(self.s.hi, 1200)

    def test_bad_edit_is_ignored_and_previous_settings_survive(self):
        before = (self.s.search_id, self.s.settings, self.s.config_version)
        self.config.write_text('{"not": "valid search config"')
        self.assertFalse(self.s.poll_config(log=lambda *a, **k: None))
        self.write(dict(BASE, unknown_positions=[1, 1, 7, 10]))
        self.assertFalse(self.s.poll_config(log=lambda *a, **k: None))
        self.assertEqual((self.s.search_id, self.s.settings, self.s.config_version), before)
        self.assertTrue(self.claim()['job_id'])

    def test_search_change_keeps_both_queues_and_fences_old_workers(self):
        first = self.s.search_id
        old = self.claim('A')
        self.complete(old)
        self.assertEqual(self.s.status()['raw_done'], 100)
        self.write(dict(BASE, target_address='0x' + '22' * 20))
        self.assertTrue(self.s.poll_config(log=lambda *a, **k: None))
        self.assertNotEqual(self.s.search_id, first)
        self.assertEqual(self.s.status()['raw_done'], 0)
        with self.assertRaises(c.QueueError) as caught:
            self.s.claim(self.who('A', search=first))
        self.assertTrue(caught.exception.resync)
        self.assertEqual(caught.exception.status, 409)
        fresh = self.claim('A')
        self.assertEqual((fresh['lo'], fresh['hi']), (0, 100))
        self.complete(fresh)
        # Reverting the edit resumes the first search where it stopped.
        self.write(BASE)
        self.assertTrue(self.s.poll_config(log=lambda *a, **k: None))
        self.assertEqual(self.s.search_id, first)
        self.assertEqual(self.s.status()['raw_done'], 100)
        self.assertEqual(self.claim('A')['lo'], 100)

    def test_old_search_report_cannot_touch_the_new_queue(self):
        job = self.claim('A')
        self.write(dict(BASE, target_address='0x' + '33' * 20))
        self.s.reload_from_file()
        with self.assertRaises(c.QueueError) as caught:
            self.s.report('complete', dict(self.who('A'), job_id=job['job_id'],
                                           lease=job['lease'], checked=job['hi']))
        self.assertTrue(caught.exception.resync)
        self.assertEqual(self.s.status()['raw_done'], 0)

    def test_protocol_2_state_is_not_reused(self):
        path = Path(self.directory.name) / 'old.sqlite3'
        old = c.State(dict(BASE), 'test-only-token', state_file=path, clock=self.clock)
        old.put_meta('settings', {'version': 2})
        old.db.close()
        with self.assertRaises(ValueError):
            c.State(dict(BASE), 'test-only-token', state_file=path, clock=self.clock)


class WorkerResyncTests(unittest.TestCase):
    def test_worker_requests_resync_instead_of_dying(self):
        body = json.dumps({'stop': True, 'resync': True, 'reason': 'changed'}).encode()

        class RejectingClient:
            def post(self, path, payload):
                raise urllib.error.HTTPError('http://test/api/claim', 409, 'Conflict',
                                             {}, io.BytesIO(body))

        worker = GpuWorker(RejectingClient(), None, {'worker_id': 'w'},
                           threading.Event(), '/tmp', log=lambda *a, **k: None)
        with self.assertRaises(Resync):
            worker.run()

    def test_plain_conflict_keeps_retrying(self):
        calls = []

        class BusyClient:
            def post(self, path, payload):
                calls.append(path)
                raise urllib.error.HTTPError('http://test/api/claim', 409, 'Conflict',
                                             {}, io.BytesIO(b'{"stop": true}'))

        shutdown = threading.Event()
        worker = GpuWorker(BusyClient(), None, {'worker_id': 'w'}, shutdown, '/tmp',
                           wait=lambda _: shutdown.set(), log=lambda *a, **k: None)
        worker.run()
        self.assertEqual(calls, ['/api/claim'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
