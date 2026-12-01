"""One VM process; each GPU independently leases and checkpoints small jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid

PROTOCOL = 3


class LeaseLost(Exception):
    pass


class Resync(Exception):
    """The coordinator's search configuration changed; rebuild against the new one."""


class Client:
    def __init__(self, url, token, timeout=5):
        self.url, self.token, self.timeout = url.rstrip('/'), token, timeout

    def request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data,
                                     headers={'X-Auth-Token': self.token,
                                              'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            return json.load(response)

    def get(self, path):
        return self.request(path)

    def post(self, path, body):
        return self.request(path, body)


class LeaseGuard:
    """Never start another GPU batch after local expiry or cancellation."""
    def __init__(self, shutdown, sent_at, ttl, clock=time.monotonic):
        self.shutdown, self.clock = shutdown, clock
        self.cancelled = False
        self.renew(sent_at, ttl)

    def renew(self, sent_at, ttl):
        if not isinstance(ttl, (float, int)) or ttl <= 0:
            raise LeaseLost('no remaining lease')
        # Request-start time, not response receipt; reserve 20% for latency/drain.
        self.deadline = sent_at + ttl * 0.8
        if self.clock() >= self.deadline:
            self.cancelled = True
            raise LeaseLost('lease acknowledgement arrived too late')

    def is_set(self):
        return self.cancelled or self.shutdown.is_set() or self.clock() >= self.deadline


def wants_resync(error):
    try:
        return bool(json.load(error).get('resync'))
    except Exception:
        return False


def save_found(directory, mnemonic):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'FOUND_LOCAL.txt'
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            path = directory / ('FOUND_LOCAL-' + uuid.uuid4().hex + '.txt')
    with os.fdopen(fd, 'w') as f:
        f.write(mnemonic + '\n')
        f.flush()
        os.fsync(f.fileno())
    return path


class GpuWorker:
    def __init__(self, client, engine, identity, shutdown, workdir, *, heartbeat=5,
                 clock=time.monotonic, wait=None, log=print):
        self.client, self.engine, self.identity = client, engine, identity
        self.shutdown, self.workdir, self.heartbeat = shutdown, workdir, heartbeat
        self.clock = clock
        self.wait = wait or shutdown.wait
        self.log = log
        self.found = False
        self.notification_failed = False
        self.cfg = None
        self.rpc_url = None

    def sweep(self, mnemonic):
        if not self.cfg:
            return
        try:
            import sweeper
            result = sweeper.sweep(mnemonic, self.cfg, self.workdir,
                                   rpc_url=self.rpc_url, log=self.log)
            self.log(f"[sweep] status={result.get('status')} "
                     f"{result.get('tx_hash') or result.get('error') or ''}", flush=True)
        except Exception as exc:
            # The mnemonic is already saved locally; never lose it to a sweep bug.
            self.log(f'[sweep] skipped after error: {type(exc).__name__}', flush=True)

    def report(self, action, job, guard, checked, rate):
        sent = self.clock()
        if guard.is_set():
            raise LeaseLost('lease ended before report')
        payload = dict(self.identity, job_id=job['job_id'], lease=job['lease'],
                       checked=checked, rate=rate)
        try:
            result = self.client.post('/api/' + action, payload)
            if result.get('stop'):
                self.shutdown.set()
            if action == 'heartbeat' and not result.get('stop'):
                guard.renew(sent, result['lease_ttl'])
            return result
        except Exception as exc:
            guard.cancelled = True
            raise LeaseLost('report not acknowledged; stop this job') from exc

    def run_job(self, job, sent_at):
        guard = LeaseGuard(self.shutdown, sent_at, job['lease_ttl'], self.clock)
        start = job['skip']
        checked, rate = start, 0.0
        last_report = self.clock()
        interval = min(self.heartbeat, job['lease_ttl'] / 4)
        self.log(f"[{self.identity['worker_id']}] job {job['job_id']} "
                 f"[{job['lo']}, {job['hi']}) resume {start}", flush=True)

        def progress(done, current_rate):
            nonlocal checked, rate, last_report
            checked, rate = start + done, current_rate
            if guard.is_set():
                return
            if self.clock() - last_report >= interval:
                self.report('heartbeat', job, guard, checked, rate)
                last_report = self.clock()

        drained = False
        completed = False
        try:
            hit = self.engine.run(start, job['hi'], progress=progress, stop=guard)
            drained = True
            if hit is not None:
                path = save_found(self.workdir, self.engine.mnemonic(hit))
                self.found = True
                # Send while this guard is valid, before stopping sibling GPUs.
                try:
                    self.report('found', job, guard, checked, rate)
                except LeaseLost:
                    self.notification_failed = True
                    self.log('[found] coordinator not notified; result remains local', flush=True)
                finally:
                    self.shutdown.set()
                self.log(f'[found] saved only on this VM: {path}', flush=True)
                self.sweep(self.engine.mnemonic(hit))
                return
            if guard.is_set():
                # GPU work is drained now. Do not renew an expired lease.
                return
            if self.engine.completed_hi != job['hi']:
                raise RuntimeError('engine returned an incomplete job without cancellation')
            self.report('complete', job, guard, job['hi'], rate)
            completed = True
        except LeaseLost:
            drained = True
            self.log('[lease] disconnected or expired; job stopped, retrying claim', flush=True)
        finally:
            # Release only after run() has drained; lost/expired leases are reclaimed by TTL.
            if (drained and not completed and not self.found and not guard.cancelled
                    and self.clock() < guard.deadline):
                try:
                    self.client.post('/api/release', dict(self.identity,
                                     job_id=job['job_id'], lease=job['lease'],
                                     checked=checked, rate=0))
                except Exception:
                    pass

    def run(self):
        while not self.shutdown.is_set():
            sent = self.clock()
            try:
                job = self.client.post('/api/claim', self.identity)
            except urllib.error.HTTPError as exc:
                if exc.code == 409 and wants_resync(exc):
                    raise Resync('coordinator settings changed') from exc
                if exc.code in (400, 401, 403):
                    raise RuntimeError('coordinator rejected configuration/authentication') from exc
                self.wait(2)
                continue
            except Exception:
                self.wait(2)
                continue
            if job.get('stop'):
                self.log(f"[worker] stopped: {job.get('reason')}", flush=True)
                self.shutdown.set()
                return
            if job.get('wait'):
                self.wait(job.get('retry_after', 2))
                continue
            try:
                self.run_job(job, sent)
            except LeaseLost:
                self.wait(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', required=True)
    p.add_argument('--token', default=os.getenv('SEEDHUNT_TOKEN', ''))
    p.add_argument('--vm', default=socket.gethostname())
    p.add_argument('--worker-id', help='display prefix; a unique boot/GPU suffix is added')
    p.add_argument('--workdir', default=os.getcwd())
    p.add_argument('--wordlist', default=str(Path(__file__).with_name('english.txt')))
    p.add_argument('--batch', type=int, default=1 << 24)
    p.add_argument('--inflight', type=int, default=8)
    p.add_argument('--pbkdf2-variant', default='direct64',
                   choices=('reference', 'direct64', 'pair2', 'split64'),
                   help='non-reference variants require GPU validation before real searches')
    p.add_argument('--pbkdf2-loops', type=int, default=256)
    p.add_argument('--pbkdf2-local-size', type=int)
    p.add_argument('--heartbeat', type=float, default=5)
    p.add_argument('--gpus', type=int, default=0, help='0 uses every detected GPU')
    p.add_argument('--rpc-url', help='Ethereum JSON-RPC URL; overrides search.json rpc_url')
    a = p.parse_args()
    if not a.token or a.heartbeat <= 0 or a.gpus < 0:
        p.error('token required; heartbeat must be positive; GPU count cannot be negative')
    import engine_core
    devices = engine_core.gpu_devices()
    if a.gpus:
        devices = devices[:a.gpus]
    if not devices:
        p.error('no OpenCL GPU detected')
    shutdown = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: shutdown.set())
    client = Client(a.server, a.token)
    words = engine_core.load_wordlist(a.wordlist)

    def fetch_config():
        """Current coordinator config; waits out restarts and rejected edits."""
        while not shutdown.is_set():
            try:
                response = client.get('/api/config')
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 401, 403):
                    raise SystemExit('coordinator rejected authentication') from None
                shutdown.wait(2)
                continue
            except Exception:
                shutdown.wait(2)
                continue
            if response.get('protocol') != PROTOCOL:
                raise SystemExit('coordinator/worker versions differ; upgrade both')
            try:
                engine_core.validate_config(response['config'], words)
            except Exception as exc:
                print(f'[worker] coordinator config unusable: {exc}', flush=True)
                shutdown.wait(2)
                continue
            return response
        return None

    response = fetch_config()
    if response is None:
        return
    session = uuid.uuid4().hex[:16]
    errors = []

    def run_gpu(i, device):
        try:
            current = response
            while not shutdown.is_set():
                # Compilation must not consume a lease.
                engine = engine_core.Engine(device, current['config'], words,
                                            batch=a.batch, inflight=a.inflight,
                                            pbkdf2_variant=a.pbkdf2_variant,
                                            pbkdf2_loops=a.pbkdf2_loops,
                                            pbkdf2_local_size=a.pbkdf2_local_size)
                identity = {'protocol': PROTOCOL, 'search_id': current['search_id'],
                            'worker_id': f'{a.worker_id or a.vm}:{session}:gpu{i}',
                            'vm': a.vm, 'gpu': device.name.strip()}
                worker = GpuWorker(client, engine, identity, shutdown, a.workdir,
                                   heartbeat=a.heartbeat)
                worker.cfg = current['config']
                worker.rpc_url = a.rpc_url or current['config'].get('rpc_url')
                try:
                    worker.run()
                except Resync:
                    print(f'[gpu{i}] coordinator settings changed; reloading', flush=True)
                    updated = fetch_config()
                    if updated is None:
                        return
                    current = updated
                    continue
                if worker.notification_failed:
                    errors.append('found result is local but not acknowledged by coordinator')
                return
        except Exception as exc:
            errors.append(type(exc).__name__)
            print(f'[gpu{i}] stopped with error: {type(exc).__name__}', flush=True)
            shutdown.set()

    threads = [threading.Thread(target=run_gpu, args=(i, d)) for i, d in enumerate(devices)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
