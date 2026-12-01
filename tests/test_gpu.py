"""Run on an OpenCL GPU; all mnemonic data is deterministic, public test data."""
import hashlib
import json
import os
import sys
import threading
import unittest
from pathlib import Path

import numpy as np
import pyopencl as cl
from coincurve import PrivateKey
from Crypto.Hash import keccak

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine_core import Engine, RAW_TOTAL, TABLE_POINTS, gpu_devices, load_wordlist
from ref import mnemonic_to_seed, derive, N


class GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = load_wordlist(ROOT / 'english.txt')
        cls.fixture = json.loads((ROOT / 'puzzle_fixture.json').read_text())
        cls.cfg = {'known_words': cls.fixture['known'],
                   'unknown_positions': cls.fixture['unknown_positions'],
                   'target_address': cls.fixture['target_address']}
        devices = gpu_devices()
        if not devices:
            raise unittest.SkipTest('requires an OpenCL GPU')
        cls.engine = Engine(
            devices[0], cls.cfg, cls.words, batch=1 << 20, inflight=2,
            pbkdf2_variant=os.environ.get('SEEDHUNT_PBKDF2_VARIANT', 'reference'))

    def test_fixed_base_table(self):
        e = self.engine
        table = np.zeros((TABLE_POINTS, 16), np.uint32)
        cl.enqueue_copy(e.q, table, e.b_preg).wait()
        for pos in range(64):
            for digit in range(1, 16):
                scalar = digit << (pos * 4)
                pub = PrivateKey(scalar.to_bytes(32, 'big')).public_key.format(False)[1:]
                row = table[pos * 15 + digit - 1]
                got = b''.join(int(x).to_bytes(4, 'big') for x in row[:8][::-1])
                got += b''.join(int(x).to_bytes(4, 'big') for x in row[8:][::-1])
                self.assertEqual(got, pub)

    def test_scalar_edges(self):
        e = self.engine
        src = (ROOT / 'engine/eth_bip39.cl').read_text() + '''
KERNEL_FQ void test_mul(GLOBAL_AS const u32 *keys,
  GLOBAL_AS secp256k1_t *table, GLOBAL_AS u32 *result) {
  const u32 gid = get_global_id(0);
  u32 k[8], x[8], y[8];
  for (u32 i=0; i<8; i++) k[i]=keys[gid*8+i];
  point_mul_xy(x,y,k,table);
  for (u32 i=0; i<8; i++) {result[gid*16+i]=x[i]; result[gid*16+8+i]=y[i];}
}
'''
        from engine_core import HASHCAT_INC, build_definitions
        p = cl.Program(e.ctx, src).build(options=['-I', HASHCAT_INC] +
                                         ['-D' + x for x in build_definitions(e.dev)])
        values = [1, 2, 15, 16, 17, N-1, N-2, 1 << 255]
        values += [int.from_bytes(hashlib.sha256(f'public scalar {i}'.encode()).digest(), 'big') % (N-1) + 1 for i in range(64)]
        keys = np.array([[(k >> (32*i)) & 0xffffffff for i in range(8)] for k in values], np.uint32)
        bkeys = cl.Buffer(e.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=keys)
        result = np.zeros((len(values), 16), np.uint32)
        bout = cl.Buffer(e.ctx, cl.mem_flags.WRITE_ONLY, result.nbytes)
        cl.Kernel(p, 'test_mul')(e.q, (len(values),), None, bkeys, e.b_preg, bout)
        cl.enqueue_copy(e.q, result, bout).wait()
        for scalar, row in zip(values, result):
            got = b''.join(int(x).to_bytes(4, 'big') for x in row[:8][::-1])
            got += b''.join(int(x).to_bytes(4, 'big') for x in row[8:][::-1])
            self.assertEqual(got, PrivateKey(scalar.to_bytes(32, 'big')).public_key.format(False)[1:])

    def test_pipeline_random_public_vectors(self):
        e = self.engine
        cases = [(0, 1, 2, 3), (8, 9, 10, 11), (0, 5, 6, 11), (1, 4, 7, 10)]
        for case in range(32):
            entropy = hashlib.sha256(f'PUBLIC seedhunt test vector {case}'.encode()).digest()[:16]
            bits = (int.from_bytes(entropy, 'big') << 4) | (hashlib.sha256(entropy).digest()[0] >> 4)
            indices = [(bits >> (11*(11-i))) & 2047 for i in range(12)]
            unknown = cases[case % len(cases)]
            known = np.array([0 if i in unknown else value for i, value in enumerate(indices)], np.uint32)
            index = sum(indices[pos] << (11*j) for j, pos in enumerate(unknown))
            mnemonic = ' '.join(self.words[i] for i in indices)
            seed = mnemonic_to_seed(mnemonic)
            key = derive(seed)
            pub = PrivateKey(key).public_key.format(False)[1:]
            digest = keccak.new(digest_bits=256, data=pub).digest()
            cl.enqueue_copy(e.q, e.b_known, known)
            cl.enqueue_copy(e.q, e.b_upos, np.array(unknown, np.uint32))
            cl.enqueue_copy(e.q, e.b_tgt, np.frombuffer(digest[-20:], np.uint8))
            cl.enqueue_fill_buffer(e.q, e.b_out, e.zero, 0, 16)
            e._enqueue_batch(index, 1, debug=True)
            cl.enqueue_copy(e.q, e.out, e.b_out).wait()
            debug = np.zeros(192, np.uint8)
            cl.enqueue_copy(e.q, debug, e.b_dbg).wait()
            self.assertEqual(bytes(debug), seed + key + pub + digest)
            self.assertEqual(int(e.out[0]), 1)
            self.assertEqual(int(e.out[1]) | (int(e.out[2]) << 32), index)
        cl.enqueue_copy(e.q, e.b_known, np.array(e.known_idx, np.uint32))
        cl.enqueue_copy(e.q, e.b_upos, np.array(e.unknown, np.uint32))
        cl.enqueue_copy(e.q, e.b_tgt, np.frombuffer(bytes.fromhex(self.cfg['target_address'][2:]), np.uint8)).wait()

    def test_filter_boundaries(self):
        e = self.engine
        for lo in [0, 2040, (1 << 33) - 2048, RAW_TOTAL - 4096]:
            want = []
            for n in range(lo, lo+4096):
                full = list(e.known_idx)
                for j, pos in enumerate(e.unknown):
                    full[pos] = (n >> (11*j)) & 2047
                bits = 0
                for value in full:
                    bits = (bits << 11) | value
                if bits & 15 == hashlib.sha256((bits >> 4).to_bytes(16, 'big')).digest()[0] >> 4:
                    want.append(n)
            cl.enqueue_fill_buffer(e.q, e.b_count, e.zero, 0, 4)
            e.k_filter(e.q, (4096,), None, np.uint64(lo), np.uint64(4096), e.b_known, e.b_upos, e.b_cand, e.b_count, np.uint32(e.maxc), e.b_out)
            count = np.zeros(1, np.uint32)
            cl.enqueue_copy(e.q, count, e.b_count).wait()
            got = np.zeros(int(count[0]), np.uint64)
            cl.enqueue_copy(e.q, got, e.b_cand).wait()
            self.assertEqual(sorted(int(x) for x in got), want)

    def test_search_reuse_stop_and_resume(self):
        e = self.engine
        answer = self.fixture['answer_N']
        self.assertEqual(e.run(answer-(1 << 20)+17, answer+19), answer)
        self.assertIsNone(e.run(0, 12345))
        stop = threading.Event()
        self.assertIsNone(e.run(0, 1 << 24, progress=lambda *_: stop.set(), stop=stop))
        checkpoint = e.completed_hi
        self.assertEqual(checkpoint, 2 * e.batch)
        self.assertIsNone(e.run(checkpoint, 1 << 24))
        self.assertEqual(e.completed_hi, 1 << 24)
        stop.set()
        self.assertIsNone(e.run(0, 4096, stop=stop))
        self.assertEqual(e.completed_hi, 0)
        self.assertIsNone(e.run(RAW_TOTAL, RAW_TOTAL))

    def test_overflow_never_advances_checkpoint(self):
        e = self.engine
        maxc, work_items = e.maxc, e.seed_work_items
        try:
            lanes = 2 if e.pbkdf2_variant == 'pair2' else 1
            e.maxc = 32 * lanes
            e.seed_work_items = 32
            with self.assertRaisesRegex(RuntimeError, 'overflow'):
                e.run(0, 4096)
            self.assertEqual(e.completed_hi, 0)
        finally:
            e.maxc, e.seed_work_items = maxc, work_items


if __name__ == '__main__':
    unittest.main(verbosity=2)
