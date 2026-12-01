"""Real HTTP coordinator processes. Public fake config only; no GPU required."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class HttpQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.config = self.dir / 'public-test.json'
        self.config.write_text(json.dumps({'target_address': '0x' + '00' * 20,
                                            'unknown_positions': [1, 4, 7, 10]}))
        self.state = self.dir / 'state.sqlite3'
        self.port = free_port()
        self.token = 'public-test-token'
        self.process = None

    def tearDown(self):
        self.stop()
        self.tmp.cleanup()

    def start(self, lease=10, reload_interval=0.2):
        env = dict(os.environ, SEEDHUNT_TOKEN=self.token)
        self.process = subprocess.Popen([sys.executable, str(ROOT / 'coordinator.py'),
            '--config', str(self.config), '--state', str(self.state), '--port', str(self.port),
            '--host', '127.0.0.1', '--space-hi', '1000', '--job-size', '100',
            '--lease-ttl', str(lease), '--reload-interval', str(reload_interval)],
            cwd=self.dir, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                return self.request('/api/config')
            except Exception:
                time.sleep(0.05)
        raise AssertionError('coordinator did not start')

    def stop(self, force=False):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            self.process.wait(timeout=10)
        self.process = None

    def request(self, path, body=None):
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}',
            data=json.dumps(body).encode() if body is not None else None,
            headers={'Content-Type': 'application/json', 'X-Auth-Token': self.token})
        with urllib.request.urlopen(req, timeout=2) as response:
            return json.load(response)

    def test_restart_retains_lease_then_expiry_reassigns_and_fences(self):
        config = self.start(lease=10)
        identity = {'protocol': 3, 'search_id': config['search_id'], 'worker_id': 'old', 'vm': 'test', 'gpu': 'fake'}
        old = self.request('/api/claim', identity)
        self.request('/api/heartbeat', dict(identity, job_id=old['job_id'], lease=old['lease'], checked=37, rate=1.0))
        self.stop(force=True)
        self.start(lease=10)
        new_identity = dict(identity, worker_id='new')
        other = self.request('/api/claim', new_identity)
        self.assertEqual((other['lo'], other['hi']), (100, 200))
        time.sleep(10.2)
        replacement = self.request('/api/claim', dict(identity, worker_id='replacement'))
        self.assertEqual((replacement['job_id'], replacement['skip']), (old['job_id'], 37))
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request('/api/complete', dict(identity, job_id=old['job_id'], lease=old['lease'], checked=100))
        self.assertEqual(caught.exception.code, 409)
        self.assertEqual(self.request('/api/status')['raw_done'], 37)

    def test_edited_config_applies_live_and_workers_resync(self):
        config = self.start(lease=10)
        identity = {'protocol': 3, 'search_id': config['search_id'],
                    'worker_id': 'old', 'vm': 'test', 'gpu': 'fake'}
        job = self.request('/api/claim', identity)
        self.request('/api/complete', dict(identity, job_id=job['job_id'],
                                           lease=job['lease'], checked=job['hi']))
        self.config.write_text(json.dumps({'target_address': '0x' + '77' * 20,
                                           'unknown_positions': [1, 4, 7, 10],
                                           'job_size': 250}))
        deadline = time.time() + 10
        while time.time() < deadline:
            updated = self.request('/api/config')
            if updated['search_id'] != config['search_id']:
                break
            time.sleep(0.05)
        self.assertNotEqual(updated['search_id'], config['search_id'])
        self.assertEqual(updated['job_size'], 250)
        self.assertEqual(self.request('/api/status')['raw_done'], 0)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request('/api/claim', identity)
        self.assertEqual(caught.exception.code, 409)
        self.assertTrue(json.load(caught.exception)['resync'])
        fresh = self.request('/api/claim', dict(identity, search_id=updated['search_id']))
        self.assertEqual((fresh['lo'], fresh['hi']), (0, 250))
        # Reverting restores the first search and its finished prefix.
        self.config.write_text(json.dumps({'target_address': '0x' + '00' * 20,
                                           'unknown_positions': [1, 4, 7, 10]}))
        reloaded = self.request('/api/reload', {})
        self.assertEqual(reloaded['search_id'], config['search_id'])
        self.assertEqual(self.request('/api/status')['raw_done'], 100)

    def test_real_worker_resyncs_after_a_live_config_change(self):
        config = self.start(lease=10)
        worker = subprocess.Popen([sys.executable, str(ROOT / 'tests/fake_gpu_worker.py'),
            '--server', f'http://127.0.0.1:{self.port}', '--vm', 'resync',
            '--heartbeat', '0.05', '--workdir', str(self.dir)],
            env=dict(os.environ, SEEDHUNT_TOKEN=self.token, TEST_GPUS='1'),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
        try:
            deadline = time.time() + 5
            while self.request('/api/status')['gpus'] != 1 and time.time() < deadline:
                time.sleep(0.01)
            self.config.write_text(json.dumps({'target_address': '0x' + '88' * 20,
                                               'unknown_positions': [1, 4, 7, 10]}))
            _, stderr = worker.communicate(timeout=30)
            self.assertEqual(worker.returncode, 0, stderr.decode())
            status = self.request('/api/status')
            self.assertEqual(status['raw_done'], 1000)
            self.assertNotEqual(self.request('/api/config')['search_id'],
                                config['search_id'])
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGKILL)
                worker.wait()

    def test_downloads_have_only_published_files(self):
        self.start()
        for name in ['install.sh', 'worker_gpu.py', 'engine_core.py', 'eth_bip39.cl',
                     'pbkdf2_experimental.cl', 'sha512_digest.inc', 'english.txt']:
            urllib.request.urlopen(f'http://127.0.0.1:{self.port}/{name}', timeout=2).read()
        for name in ['coordinator.py', 'search.json', '..%2fsearch.json']:
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(f'http://127.0.0.1:{self.port}/{name}', timeout=2)

    def test_real_worker_processes_scale_and_finish_queue(self):
        self.start(lease=10)
        workers = []
        try:
            for count, name in [(2, 'initial'), (3, 'added')]:
                process = subprocess.Popen([sys.executable, str(ROOT / 'tests/fake_gpu_worker.py'),
                    '--server', f'http://127.0.0.1:{self.port}', '--vm', name,
                    '--heartbeat', '0.05', '--workdir', str(self.dir)],
                    env=dict(os.environ, SEEDHUNT_TOKEN=self.token, TEST_GPUS=str(count)),
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
                workers.append(process)
                if name == 'initial':
                    deadline = time.time() + 5
                    while self.request('/api/status')['gpus'] != 2 and time.time() < deadline:
                        time.sleep(0.01)
            for process in workers:
                _, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, stderr.decode())
            status = self.request('/api/status')
            self.assertEqual(status['raw_done'], 1000)
            self.assertEqual(status['pct'], 100)
            self.assertEqual(status['jobs_done'], 10)
            self.assertTrue(any(w['vm'] == 'added' for w in status['workers']))
        finally:
            for process in workers:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == '__main__':
    unittest.main(verbosity=2)
