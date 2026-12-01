"""Durable, dynamically claimed GPU jobs with expiring, fenced leases."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import sqlite3
import threading
import time

from flask import Flask, abort, jsonify, render_template, request, send_file

RAW_TOTAL = 1 << 44  # default space: four unknown words
MAX_UNKNOWN = 5
HERE = Path(__file__).resolve().parent
PROTOCOL = 3
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384
S = None


class QueueError(Exception):
    def __init__(self, message, status=409, resync=False):
        super().__init__(message)
        self.status = status
        self.resync = resync


def raw_total(cfg):
    """Raw candidate count for this config; one 11-bit index per unknown word."""
    if 'unknown_positions' not in cfg:
        raise ValueError('search config needs unknown_positions')
    positions = sorted(int(x) for x in cfg['unknown_positions'])
    if (len(set(positions)) != len(positions)
            or not 1 <= len(positions) <= MAX_UNKNOWN
            or any(not 0 <= pos < 12 for pos in positions)):
        raise ValueError(
            f'unknown_positions must be 1..{MAX_UNKNOWN} distinct positions in 0..11')
    return 1 << (11 * len(positions))


def queue_settings(cfg, defaults):
    """Queue knobs that may change while a search runs; search.json wins over CLI."""
    total = raw_total(cfg)
    out = {}
    for name, cast in (('space_hi', int), ('job_size', int),
                       ('lease_ttl', float), ('price', float)):
        value = cfg.get(name, defaults[name])
        out[name] = total if name == 'space_hi' and value is None else cast(value)
    if not 0 < out['space_hi'] <= total:
        raise ValueError(f'space_hi must be in 1..{total} for this unknown count')
    if out['job_size'] < 1:
        raise ValueError('job_size must be positive')
    if out['lease_ttl'] < 10 or not math.isfinite(out['lease_ttl']):
        raise ValueError('lease TTL must be at least 10 seconds')
    if out['price'] < 0 or not math.isfinite(out['price']):
        raise ValueError('invalid GPU price')
    return out


def search_fingerprint(cfg):
    fields = ('known_words', 'unknown_positions', 'target_address', 'path',
              'addr_limit', 'passphrase', 'bip39_passphrase')
    data = {k: cfg[k] for k in fields if k in cfg}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class State:
    search_id = None
    settings = None

    def __init__(self, cfg, token, price=0.79, *, state_file='seedhunt_state.sqlite3',
                 space_lo=0, space_hi=None, job_size=1 << 28,
                 lease_ttl=120, clock=time.time, legacy=None, legacy_total=None,
                 config_file=None):
        if not token:
            raise ValueError('SEEDHUNT_TOKEN is required')
        if space_lo < 0:
            raise ValueError('space_lo cannot be negative')
        self.token, self.clock, self.lo = token, clock, space_lo
        self.config_file = Path(config_file) if config_file else None
        self.config_mtime = None
        # CLI values are defaults only; search.json may override them at any time.
        self.defaults = {'space_hi': space_hi, 'job_size': job_size,
                         'lease_ttl': lease_ttl, 'price': price}
        self.lock = threading.RLock()
        path = Path(state_file)
        if path.suffix == '.json':
            raise ValueError('use a new SQLite filename; JSON needs explicit import')
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA busy_timeout=10000')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, lo INTEGER NOT NULL, hi INTEGER NOT NULL,
                checkpoint INTEGER NOT NULL, state TEXT NOT NULL,
                owner TEXT, lease TEXT, expires REAL, billed REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                search TEXT NOT NULL,
                CHECK (lo <= checkpoint AND checkpoint <= hi AND lo < hi),
                CHECK (state IN ('pending', 'leased', 'done')));
            CREATE INDEX IF NOT EXISTS jobs_state ON jobs(search, state, id);
            CREATE UNIQUE INDEX IF NOT EXISTS one_live_job_per_owner
                ON jobs(search, owner) WHERE state = 'leased';
            CREATE TABLE IF NOT EXISTS workers (
                owner TEXT PRIMARY KEY, vm TEXT NOT NULL, gpu TEXT NOT NULL,
                last_seen REAL NOT NULL, state TEXT NOT NULL, job INTEGER, rate REAL NOT NULL,
                search TEXT NOT NULL);
        ''')
        with self.transaction():
            if self.get_meta('settings') is not None:
                raise ValueError('protocol 2 state file; start this version on a new state')
            version = self.get_meta('protocol')
            if version is not None and version != PROTOCOL:
                raise ValueError('state belongs to a different coordinator protocol')
            self.put_meta('protocol', PROTOCOL)
        if self.config_file and self.config_file.exists():
            self.config_mtime = self.config_file.stat().st_mtime
        self.apply(cfg, legacy=legacy, legacy_total=legacy_total)

    def apply(self, cfg, *, legacy=None, legacy_total=None):
        """Install a config and queue settings live. True when something changed.

        Queue knobs take effect immediately; running jobs keep their boundaries.
        A changed search keeps its own queue and progress, so reverting the edit
        resumes the earlier search instead of discarding it.
        """
        settings = queue_settings(cfg, self.defaults)
        search_id = search_fingerprint(cfg)
        with self.transaction():
            stored = self.get_meta('search:' + search_id)
            if stored is None:
                self.put_meta('search:' + search_id,
                              {'lo': self.lo, 'started': self.clock()})
                self.put_meta('cursor:' + search_id, self.lo)
                self.put_meta('gpu_seconds:' + search_id, 0)
                self.put_meta('reassigned:' + search_id, 0)
                self.put_meta('found:' + search_id, None)
            else:
                if stored['lo'] != self.lo:
                    raise ValueError('--space-lo differs from the stored value for this search')
                if legacy:
                    raise ValueError('legacy import requires a fresh state database')
            queued = self.db.execute('SELECT coalesce(max(hi),0) FROM jobs WHERE search=?',
                                     (search_id,)).fetchone()[0]
            floor = max(queued, self.get_meta('cursor:' + search_id))
            if settings['space_hi'] < floor:
                raise ValueError('space_hi cannot drop below candidates already queued')
            changed = (search_id, settings) != (self.search_id, self.settings)
            self.cfg, self.search_id, self.settings = cfg, search_id, settings
            self.hi, self.job_size = settings['space_hi'], settings['job_size']
            self.ttl, self.price = settings['lease_ttl'], settings['price']
            if changed:
                self.put_meta('config_version',
                              (self.get_meta('config_version') or 0) + 1)
                self.put_meta('active_search', search_id)
            if legacy and stored is None:
                self.import_legacy(legacy, legacy_total)
            self.config_version = self.get_meta('config_version')
        return changed

    def reload_from_file(self):
        """Re-read search.json now; raises without changing anything if invalid."""
        if not self.config_file:
            raise ValueError('coordinator was started without a config file')
        text = self.config_file.read_text()
        self.config_mtime = self.config_file.stat().st_mtime
        return self.apply(json.loads(text))

    def poll_config(self, log=print):
        """Apply an edited search.json as soon as it lands; bad edits are ignored."""
        if not self.config_file:
            return False
        try:
            mtime = self.config_file.stat().st_mtime
        except OSError:
            return False
        if mtime == self.config_mtime:
            return False
        try:
            if self.reload_from_file():
                log(f'[coordinator] settings reloaded; search '
                    f'{self.search_id[:12]} version {self.config_version}', flush=True)
                return True
        except Exception as exc:
            log(f'[coordinator] search.json change rejected, keeping previous: {exc}',
                flush=True)
        return False

    @contextmanager
    def transaction(self):
        with self.lock:
            self.db.execute('BEGIN IMMEDIATE')
            try:
                yield
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK')
                raise

    def get_meta(self, key):
        row = self.db.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put_meta(self, key, value):
        self.db.execute('INSERT OR REPLACE INTO meta VALUES (?,?)',
                        (key, json.dumps(value)))

    def import_legacy(self, filename, total):
        if not total or not 1 <= total <= self.hi - self.lo:
            raise ValueError('--legacy-total must match the old fixed slot count')
        data = json.loads(Path(filename).read_text())
        skips = {int(k): int(v) for k, v in data['skips'].items()}
        if any(not 1 <= k <= total for k in skips):
            raise ValueError('legacy slot outside --legacy-total')
        span = (self.hi - self.lo) // total
        for slot in range(1, total + 1):
            lo = self.lo + (slot - 1) * span
            hi = self.hi if slot == total else lo + span
            checkpoint = skips.get(slot, lo)
            # Old unstarted slots sometimes stored zero rather than their lower bound.
            checkpoint = lo if checkpoint == 0 else checkpoint
            if not lo <= checkpoint <= hi:
                raise ValueError('legacy checkpoint outside its original slot')
            if checkpoint > lo:
                self.db.execute('INSERT INTO jobs(lo,hi,checkpoint,state,search) VALUES (?,?,?,?,?)',
                                (lo, checkpoint, checkpoint, 'done', self.search_id))
            for start in range(checkpoint, hi, self.job_size):
                self.db.execute('INSERT INTO jobs(lo,hi,checkpoint,state,search) VALUES (?,?,?,?,?)',
                                (start, min(hi, start + self.job_size), start, 'pending',
                                 self.search_id))
        self.put_meta('cursor:' + self.search_id, self.hi)
        if data.get('found'):
            found = {k: data['found'].get(k) for k in ('worker_id', 'vm', 'address', 'at')}
            self.put_meta('found:' + self.search_id, found)

    def bill(self, job, now):
        found = self.get_meta('found:' + job['search'])
        cutoff = min(now, found['at']) if found and found.get('at') else now
        elapsed = max(0, min(cutoff, job['expires']) - job['billed'])
        key = 'gpu_seconds:' + job['search']
        self.put_meta(key, self.get_meta(key) + elapsed)
        self.db.execute('UPDATE jobs SET billed=? WHERE id=?', (now, job['id']))

    def reap(self, now):
        rows = self.db.execute("SELECT * FROM jobs WHERE state='leased' AND expires<=?",
                               (now,)).fetchall()
        for row in rows:
            self.bill(row, now)
            self.db.execute("UPDATE workers SET state='dead',rate=0 WHERE owner=?",
                            (row['owner'],))
            self.db.execute("UPDATE jobs SET state='pending',owner=NULL,lease=NULL,expires=NULL,billed=NULL WHERE id=?",
                            (row['id'],))

    def check_request(self, d):
        if d.get('protocol') != PROTOCOL:
            raise QueueError('worker protocol does not match; upgrade both sides', 400)
        if d.get('search_id') != self.search_id:
            raise QueueError('search configuration changed; reload your config', 409,
                             resync=True)
        owner = d.get('worker_id')
        if not isinstance(owner, str) or not 1 <= len(owner) <= 200:
            raise QueueError('invalid worker ID', 400)
        return owner

    def stopped(self):
        return self.get_meta('found:' + self.search_id) is not None

    def job_reply(self, row, now):
        return {'protocol': PROTOCOL, 'search_id': self.search_id, 'stop': False,
                'job_id': row['id'], 'lo': row['lo'], 'hi': row['hi'],
                'skip': row['checkpoint'], 'lease': row['lease'],
                'lease_ttl': max(0, row['expires'] - now)}

    def claim(self, d):
        owner = self.check_request(d)
        now = self.clock()
        with self.transaction():
            self.reap(now)
            if self.stopped():
                return {'stop': True, 'reason': 'found'}
            previous = self.db.execute(
                "SELECT * FROM jobs WHERE state='leased' AND owner=? AND search=?",
                (owner, self.search_id)).fetchone()
            if previous:
                return self.job_reply(previous, now)
            row = self.db.execute(
                "SELECT * FROM jobs WHERE state='pending' AND search=? ORDER BY id LIMIT 1",
                (self.search_id,)).fetchone()
            if not row:
                cursor = self.get_meta('cursor:' + self.search_id)
                if cursor < self.hi:
                    hi = min(self.hi, cursor + self.job_size)
                    job_id = self.db.execute(
                        "INSERT INTO jobs(lo,hi,checkpoint,state,search) VALUES (?,?,?,'pending',?)",
                        (cursor, hi, cursor, self.search_id)).lastrowid
                    self.put_meta('cursor:' + self.search_id, hi)
                    row = self.db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            vm, gpu = str(d.get('vm', '?'))[:160], str(d.get('gpu', '?'))[:160]
            if not row:
                self.db.execute("INSERT OR REPLACE INTO workers VALUES (?,?,?,?,'idle',NULL,0,?)",
                                (owner, vm, gpu, now, self.search_id))
                outstanding = self.db.execute(
                    "SELECT 1 FROM jobs WHERE state!='done' AND search=? LIMIT 1",
                    (self.search_id,)).fetchone()
                if outstanding:
                    return {'wait': True, 'retry_after': min(5, self.ttl / 4)}
                return {'stop': True, 'reason': 'exhausted'}
            if row['attempts']:
                key = 'reassigned:' + self.search_id
                self.put_meta(key, self.get_meta(key) + 1)
            self.db.execute("UPDATE jobs SET state='leased',owner=?,lease=?,expires=?,billed=?,attempts=attempts+1 WHERE id=?",
                            (owner, secrets.token_hex(24), now + self.ttl, now, row['id']))
            self.db.execute("INSERT OR REPLACE INTO workers VALUES (?,?,?,?,'running',?,0,?)",
                            (owner, vm, gpu, now, row['id'], self.search_id))
            return self.job_reply(self.db.execute('SELECT * FROM jobs WHERE id=?',
                                                 (row['id'],)).fetchone(), now)

    def report(self, action, d):
        owner = self.check_request(d)
        now = self.clock()
        with self.transaction():
            row = self.db.execute('SELECT * FROM jobs WHERE id=?', (d.get('job_id'),)).fetchone()
            if row and row['search'] != self.search_id:
                raise QueueError('job belongs to a previous configuration', 409, resync=True)
            if (not row or row['owner'] != owner or not isinstance(d.get('lease'), str)
                    or not secrets.compare_digest(row['lease'] or '', d['lease'])):
                raise QueueError('lease has been replaced')
            if row['state'] == 'done' and action == 'complete':
                return {'ok': True, 'stop': self.stopped()}
            if row['state'] != 'leased' or row['expires'] <= now:
                raise QueueError('lease expired')
            checked = d.get('checked', row['checkpoint'])
            rate = d.get('rate', 0)
            if (type(checked) is not int or not row['checkpoint'] <= checked <= row['hi']
                    or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0):
                raise QueueError('invalid checkpoint or rate', 400)
            if action == 'complete' and checked != row['hi']:
                raise QueueError('cannot complete an unfinished job', 400)
            self.bill(row, now)
            self.db.execute('UPDATE jobs SET checkpoint=? WHERE id=?', (checked, row['id']))
            self.db.execute('UPDATE workers SET last_seen=?,rate=? WHERE owner=?', (now, rate, owner))
            if action == 'heartbeat':
                self.db.execute('UPDATE jobs SET expires=? WHERE id=?', (now + self.ttl, row['id']))
            elif action == 'complete':
                self.db.execute("UPDATE jobs SET state='done' WHERE id=?", (row['id'],))
                self.db.execute("UPDATE workers SET state='idle',rate=0 WHERE owner=?", (owner,))
            elif action == 'release':
                self.db.execute("UPDATE jobs SET state='pending',owner=NULL,lease=NULL,expires=NULL,billed=NULL WHERE id=?", (row['id'],))
                self.db.execute("UPDATE workers SET state='idle',rate=0 WHERE owner=?", (owner,))
            elif action == 'found':
                if not self.stopped():
                    worker = self.db.execute('SELECT vm,gpu FROM workers WHERE owner=?', (owner,)).fetchone()
                    self.put_meta('found:' + self.search_id,
                                  {'worker_id': owner, 'vm': worker['vm'],
                                          'gpu': worker['gpu'], 'job_id': row['id'],
                                          'address': self.cfg.get('target_address'), 'at': now})
            else:
                raise QueueError('unknown action', 400)
            return {'ok': True, 'stop': self.stopped(), 'lease_ttl': self.ttl}

    def status(self):
        now = self.clock()
        with self.transaction():
            self.reap(now)
            done = self.db.execute(
                'SELECT coalesce(sum(checkpoint-lo),0) FROM jobs WHERE search=?',
                (self.search_id,)).fetchone()[0]
            counts = dict(self.db.execute(
                'SELECT state,count(*) FROM jobs WHERE search=? GROUP BY state',
                (self.search_id,)).fetchall())
            cursor = self.get_meta('cursor:' + self.search_id)
            pending = counts.get('pending', 0) + math.ceil((self.hi - cursor) / self.job_size)
            workers = []
            for w in self.db.execute(
                    'SELECT w.*,j.lo,j.hi,j.checkpoint FROM workers w '
                    'LEFT JOIN jobs j ON w.job=j.id WHERE w.search=? ORDER BY w.owner',
                    (self.search_id,)):
                workers.append({'worker_id': w['owner'], 'vm': w['vm'], 'gpu': w['gpu'],
                                'state': w['state'], 'job_id': w['job'], 'rate': w['rate'],
                                'age': max(0, now - w['last_seen']),
                                'pct': 100 * (w['checkpoint'] - w['lo']) / (w['hi'] - w['lo']) if w['lo'] is not None else 0})
            if self.stopped():
                for worker in workers:
                    if worker['state'] == 'running':
                        worker['state'], worker['rate'] = 'idle', 0
            live = [w for w in workers if w['state'] == 'running']
            rate = sum(w['rate'] for w in live) if not self.stopped() else 0
            seconds = self.get_meta('gpu_seconds:' + self.search_id)
            for j in self.db.execute(
                    "SELECT expires,billed FROM jobs WHERE state='leased' AND search=?",
                    (self.search_id,)):
                found = self.get_meta('found:' + self.search_id)
                cutoff = min(now, found['at']) if found and found.get('at') else now
                seconds += max(0, min(cutoff, j['expires']) - j['billed'])
            return {'workers': workers, 'active': len(live), 'gpus': len(live),
                    'dead': sum(w['state'] == 'dead' for w in workers),
                    'rate': rate, 'raw_done': done, 'raw_total': self.hi - self.lo,
                    'pct': 100 * done / (self.hi - self.lo),
                    'jobs_pending': pending, 'jobs_leased': counts.get('leased', 0),
                    'jobs_done': counts.get('done', 0),
                    'reassigned': self.get_meta('reassigned:' + self.search_id),
                    'eta': (self.hi - self.lo - done) / rate if rate else None,
                    'elapsed': now - self.get_meta('search:' + self.search_id)['started'],
                    'gpu_hours': seconds / 3600,
                    'cost': seconds / 3600 * self.price, 'price': self.price,
                    'config_version': self.config_version,
                    'job_size': self.job_size, 'lease_ttl': self.ttl,
                    'found': self.get_meta('found:' + self.search_id)}


def auth():
    if not secrets.compare_digest(request.headers.get('X-Auth-Token', ''), S.token):
        abort(401)


@app.errorhandler(QueueError)
def queue_error(exc):
    return jsonify({'stop': True, 'resync': exc.resync, 'reason': str(exc)}), exc.status


@app.route('/api/config')
def config():
    auth()
    cfg = {k: v for k, v in S.cfg.items() if not k.startswith('_')}
    return jsonify({'protocol': PROTOCOL, 'search_id': S.search_id, 'config': cfg,
                    'config_version': S.config_version, 'space_lo': S.lo,
                    'space_hi': S.hi, 'job_size': S.job_size, 'lease_ttl': S.ttl})


@app.route('/api/reload', methods=['POST'])
def reload_config():
    auth()
    try:
        changed = S.reload_from_file()
    except Exception as exc:
        raise QueueError(f'config rejected, previous settings kept: {exc}', 400) from None
    return jsonify({'ok': True, 'changed': changed, 'search_id': S.search_id,
                    'config_version': S.config_version, 'space_hi': S.hi,
                    'job_size': S.job_size, 'lease_ttl': S.ttl})


@app.route('/api/claim', methods=['POST'])
def claim():
    auth()
    return jsonify(S.claim(request.get_json(force=True)))


@app.route('/api/<action>', methods=['POST'])
def report(action):
    auth()
    if action not in ('heartbeat', 'complete', 'release', 'found'):
        abort(404)
    return jsonify(S.report(action, request.get_json(force=True)))


@app.route('/api/status')
def status():
    return jsonify(S.status())


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/<name>')
def download(name):
    paths = {'worker_gpu.py': 'worker_gpu.py', 'engine_core.py': 'engine_core.py',
             'sweeper.py': 'sweeper.py', 'ref.py': 'ref.py',
             'eth_bip39.cl': 'engine/eth_bip39.cl', 'english.txt': 'english.txt',
             'pbkdf2_experimental.cl': 'engine/pbkdf2_experimental.cl',
             'sha512_digest.inc': 'engine/sha512_digest.inc',
             'install.sh': 'install-worker.sh'}
    if name not in paths:
        abort(404)
    return send_file(HERE / paths[name], mimetype='text/plain')


def main():
    global S
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='search.json')
    p.add_argument('--state', default=os.getenv('SEEDHUNT_STATE', 'seedhunt_state.sqlite3'))
    p.add_argument('--space-lo', type=int, default=0)
    p.add_argument('--space-hi', type=int,
                   help='default: the whole space implied by unknown_positions')
    p.add_argument('--job-size', type=int, default=1 << 28)
    p.add_argument('--lease-ttl', type=float, default=120)
    p.add_argument('--price', type=float, default=0.79)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--reload-interval', type=float, default=2,
                   help='seconds between search.json change checks; 0 disables polling')
    p.add_argument('--total', type=int, help='obsolete; rejected to prevent unsafe reuse')
    p.add_argument('--import-legacy-state')
    p.add_argument('--legacy-total', type=int)
    a = p.parse_args()
    if a.total is not None:
        p.error('--total was removed: workers now claim jobs dynamically')
    if (not Path(a.state).exists() and Path('seedhunt_state.json').exists()
            and not a.import_legacy_state):
        p.error('legacy state exists: stop all old workers, then explicitly import it')
    cfg = json.loads(Path(a.config).read_text())
    S = State(cfg, os.getenv('SEEDHUNT_TOKEN', ''), a.price, state_file=a.state,
              space_lo=a.space_lo, space_hi=a.space_hi, job_size=a.job_size,
              lease_ttl=a.lease_ttl, legacy=a.import_legacy_state,
              legacy_total=a.legacy_total, config_file=a.config)
    signal.signal(signal.SIGHUP, lambda *_: S.poll_config())
    if a.reload_interval > 0:
        def watch():
            while True:
                time.sleep(a.reload_interval)
                S.poll_config()

        threading.Thread(target=watch, daemon=True).start()
    print('[coordinator] dynamic queue; search.json edits apply live')
    app.run(host=a.host, port=a.port, threaded=True)


if __name__ == '__main__':
    main()
