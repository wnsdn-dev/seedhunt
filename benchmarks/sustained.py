"""Sustained throughput of the shipped engine on the public fixture."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_core as ec
f = json.loads((ROOT / 'puzzle_fixture.json').read_text())
cfg = {'known_words': f['known'], 'unknown_positions': f['unknown_positions'], 'target_address': f['target_address']}
e = ec.Engine(ec.gpu_devices()[0], cfg, ec.load_wordlist(ROOT / 'english.txt'))
e.run(0, 1 << 25)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 31
t = time.perf_counter(); hit = e.run(1 << 30, (1 << 30) + n); dt = time.perf_counter() - t
print(json.dumps({'raw': n, 'seconds': round(dt, 2), 'raw_M_s': round(n / dt / 1e6, 2), 'hit': hit, 'completed': e.completed_hi == (1 << 30) + n}))
a = f['answer_N']
print('fixture found:', e.run(a - (1 << 24), a + 1000) == a)
