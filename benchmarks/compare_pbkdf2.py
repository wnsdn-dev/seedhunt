"""GPU-only A/B benchmark. Fixed public fixture; no RPC or wallet config inputs."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyopencl as cl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_core as ec


def verify(engine, fixture):
    from ref import derive, mnemonic_to_seed
    from coincurve import PrivateKey
    from Crypto.Hash import keccak

    expected = fixture['answer_N']
    if engine.run(expected, expected + 1) != expected:
        raise AssertionError('public fixture single-candidate search failed')
    cl.enqueue_fill_buffer(engine.q, engine.b_out, engine.zero, 0, 16)
    engine._enqueue_batch(expected, 1, debug=True)
    got = np.zeros(192, np.uint8)
    cl.enqueue_copy(engine.q, got, engine.b_dbg).wait()
    seed = mnemonic_to_seed(fixture['answer_mnemonic'])
    key = derive(seed)
    pub = PrivateKey(key).public_key.format(False)[1:]
    digest = keccak.new(digest_bits=256, data=pub).digest()
    if bytes(got) != seed + key + pub + digest:
        raise AssertionError('public seed/key/pub/address comparison failed')
    if engine.run(expected - 4096, expected + 17) != expected:
        raise AssertionError('public fixture range search failed')
    if engine.run(0, 8192) is not None:
        raise AssertionError('unexpected match in negative fixture range')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=1 << 31)
    p.add_argument('--batch', type=int, default=1 << 22)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--local-size', type=int)
    p.add_argument('--loop-chunk', type=int, default=256)
    p.add_argument('--variant', choices=['all', *ec.PBKDF2_VARIANTS], default='all')
    args = p.parse_args()
    if not 1 <= args.count <= 1 << 40 or args.batch < 1:
        p.error('count must be 1..2^40 and batch must be positive')
    devices = ec.gpu_devices()
    if not 0 <= args.gpu < len(devices):
        p.error('an actual GPU is required; CPU correctness: tests/test_pbkdf2_variants.py')
    fixture = json.loads((ROOT / 'puzzle_fixture.json').read_text())
    cfg = {'known_words': fixture['known'],
           'unknown_positions': fixture['unknown_positions'],
           'target_address': fixture['target_address']}
    words = ec.load_wordlist(ROOT / 'english.txt')
    order = [*ec.PBKDF2_VARIANTS, 'reference'] if args.variant == 'all' else [args.variant]
    for variant in order:
        engine = ec.Engine(devices[args.gpu], cfg, words, batch=args.batch,
                           pbkdf2_variant=variant, pbkdf2_loops=args.loop_chunk,
                           pbkdf2_local_size=args.local_size)
        verify(engine, fixture)
        engine.run(0, min(args.count, 1 << 25))
        start = time.perf_counter()
        hit = engine.run(1 << 30, (1 << 30) + args.count)
        seconds = time.perf_counter() - start
        if hit is not None or engine.completed_hi != (1 << 30) + args.count:
            raise AssertionError('benchmark did not complete its entire range')
        print(json.dumps({'device': engine.dev.name, 'variant': variant,
                          'local_size': engine.seed_local, 'loop_chunk': engine.pbkdf2_loops,
                          'raw_candidates': args.count, 'seconds': seconds,
                          'raw_candidates_per_second': args.count / seconds,
                          'window_at_least_30_seconds': seconds >= 30,
                          'correctness': 'passed'}), flush=True)
        engine.q.finish()


if __name__ == '__main__':
    main()
