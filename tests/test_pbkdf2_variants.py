"""CPU OpenCL (POCL) correctness of the experimental PBKDF2 variants.
Public deterministic mnemonics only. Proves equality with hashlib, not GPU speed."""
import hashlib
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import pyopencl as cl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_core as ec

HC = os.environ.get('SEEDHUNT_HASHCAT', str(ROOT / '.deps/hashcat/OpenCL'))
HARNESS = '''
KERNEL_FQ void t_seed(GLOBAL_AS const u8 *text, GLOBAL_AS const u32 *len, GLOBAL_AS u64 *out)
{
  const u32 g = get_global_id(0);
  u8 m[216]; for (u32 i = 0; i < 216; i++) m[i] = 0;
  for (u32 i = 0; i < len[g]; i++) m[i] = text[g * 128 + i];
  u64 s[8];
#ifdef SEEDHUNT_PBKDF2_DIRECT64
  sh_seed_direct(m, len[g], s);
#else
  bip39s_pbkdf2_seed(m, len[g], s);
#endif
  for (u32 i = 0; i < 8; i++) out[g * 8 + i] = s[i];
}
#ifdef SEEDHUNT_PBKDF2_PAIR2
KERNEL_FQ void t_pair(GLOBAL_AS const u8 *text, GLOBAL_AS const u32 *len, GLOBAL_AS u64 *out)
{
  const u32 g = get_global_id(0) * 2;
  u8 a[108], b[108];
  for (u32 i = 0; i < 108; i++) { a[i] = 0; b[i] = 0; }
  for (u32 i = 0; i < len[g]; i++) a[i] = text[g * 128 + i];
  for (u32 i = 0; i < len[g + 1]; i++) b[i] = text[(g + 1) * 128 + i];
  u64 s0[8], s1[8];
  sh_seed_pair(a, len[g], b, len[g + 1], s0, s1);
  for (u32 i = 0; i < 8; i++) { out[g * 8 + i] = s0[i]; out[(g + 1) * 8 + i] = s1[i]; }
}
#endif
'''


def mnemonics(words, n):
    result = []
    for case in range(n):
        ent = hashlib.sha256(f'PUBLIC pbkdf2 vector {case}'.encode()).digest()[:16]
        bits = (int.from_bytes(ent, 'big') << 4) | (hashlib.sha256(ent).digest()[0] >> 4)
        result.append(' '.join(words[(bits >> (11 * (11 - i))) & 2047] for i in range(12)))
    # shortest and longest possible 12-word mnemonics (3- and 8-letter words)
    result.append(' '.join([min(words, key=len)] * 12))
    result.append(' '.join([max(words, key=len)] * 12))
    return result


class VariantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        devices = [d for p in cl.get_platforms()
                   for d in p.get_devices(device_type=cl.device_type.CPU)]
        if not devices:
            raise unittest.SkipTest('no CPU OpenCL device')
        cls.dev = devices[0]
        cls.ctx = cl.Context([cls.dev])
        cls.q = cl.CommandQueue(cls.ctx)
        cls.words = ec.load_wordlist(ROOT / 'english.txt')
        cls.cases = mnemonics(cls.words, 30)          # 32 total, even for pairs
        cls.want = [hashlib.pbkdf2_hmac('sha512', m.encode(), b'mnemonic', 2048)
                    for m in cls.cases]
        text = np.zeros((len(cls.cases), 128), np.uint8)
        for i, m in enumerate(cls.cases):
            text[i, :len(m)] = np.frombuffer(m.encode(), np.uint8)
        mf = cl.mem_flags
        cls.b_text = cl.Buffer(cls.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=text)
        cls.b_len = cl.Buffer(cls.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                              hostbuf=np.array([len(m) for m in cls.cases], np.uint32))
        cls.times = {}
        cls.programs = {}

    def program(self, variant):
        if variant in self.programs:
            return self.programs[variant]
        opts = ['-I', HC, '-I', str(ROOT / 'engine')] + \
            ['-D' + d for d in ec.build_definitions(self.dev)]
        if variant != 'reference':
            opts.append('-DSEEDHUNT_PBKDF2_' + variant.upper())
        # This unit harness omits address kernels requiring OpenCL 2.0.
        # test_offline_pipeline.py executes those kernels separately.
        full = (ROOT / 'engine/eth_bip39.cl').read_text()
        src = full[:full.index('KERNEL_FQ void eth_search')] + HARNESS
        prg = cl.Program(self.ctx, src).build(options=opts)
        self.programs[variant] = prg
        return prg

    def run_variant(self, variant, kernel):
        prg = self.program(variant)
        out = np.zeros((len(self.cases), 8), np.uint64)
        b_out = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, out.nbytes)
        n = len(self.cases) // 2 if kernel == 't_pair' else len(self.cases)
        k = cl.Kernel(prg, kernel)
        k(self.q, (n,), None, self.b_text, self.b_len, b_out).wait()
        t = time.perf_counter()
        k(self.q, (n,), None, self.b_text, self.b_len, b_out).wait()
        self.times[variant] = time.perf_counter() - t
        cl.enqueue_copy(self.q, out, b_out).wait()
        got = [b''.join(int(x).to_bytes(8, 'big') for x in row) for row in out]
        self.assertEqual(got, self.want)

    def test_reference(self):
        self.run_variant('reference', 't_seed')

    def test_direct64(self):
        self.run_variant('direct64', 't_seed')

    def test_pair2(self):
        self.run_variant('pair2', 't_pair')

    def test_real_seed_kernels_with_odd_counts(self):
        import json
        fixture = json.loads((ROOT / 'puzzle_fixture.json').read_text())
        known = [0] * 12
        word_indices = {word: i for i, word in enumerate(self.words)}
        for pos, word in fixture['known'].items():
            known[int(pos)] = word_indices[word]
        unknown = fixture['unknown_positions']
        wb, wl = np.zeros((2048, 8), np.uint8), np.zeros(2048, np.uint8)
        for i, word in enumerate(self.words):
            wb[i, :len(word)] = np.frombuffer(word.encode(), np.uint8)
            wl[i] = len(word)
        mf = cl.mem_flags

        def ro(a):
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
        buffers = [ro(wb), ro(wl), ro(np.array(known, np.uint32)),
                   ro(np.array(unknown, np.uint32))]
        for count in [0, 1, 2, 3, 31, 32, 33, 65]:
            candidates = np.array([((1 << 44) - 1 - i * 997) for i in range(count)], np.uint64)
            b_candidates = ro(candidates if count else np.zeros(1, np.uint64))
            b_count = ro(np.array([count], np.uint32))
            want = []
            for number in candidates:
                full = list(known)
                for j, pos in enumerate(unknown):
                    full[pos] = (int(number) >> (11 * j)) & 2047
                mnemonic = ' '.join(self.words[i] for i in full)
                want.append(hashlib.pbkdf2_hmac('sha512', mnemonic.encode(), b'mnemonic', 2048))
            for variant in ec.PBKDF2_VARIANTS:
                with self.subTest(count=count, variant=variant):
                    out = np.full((count + 1, 8), 0xABABABABABABABAB, np.uint64)
                    b_out = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out)
                    name = 'eth_seed_pair' if variant == 'pair2' else 'eth_seed'
                    if variant == 'split64':
                        name = 'eth_seed_init'
                    size = (count + 1) // 2 if variant == 'pair2' else count
                    size = max(32, ((size + 31) // 32) * 32)
                    kernel = cl.Kernel(self.program(variant), name)
                    if variant == 'split64':
                        state = cl.Buffer(self.ctx, mf.READ_WRITE, size * 256)
                        kernel(self.q, (size,), None, *buffers, b_candidates,
                               b_count, state, np.uint32(size)).wait()
                        loop = cl.Kernel(self.program(variant), 'eth_seed_loop')
                        for start in range(1, 2048, 300):
                            rounds = min(300, 2048 - start)
                            loop(self.q, (size,), None, b_count, state, b_out,
                                 np.uint32(size), np.uint32(rounds),
                                 np.uint32(start + rounds == 2048)).wait()
                    else:
                        kernel(self.q, (size,), None, *buffers,
                               b_candidates, b_count, b_out).wait()
                    cl.enqueue_copy(self.q, out, b_out).wait()
                    got = [b''.join(int(x).to_bytes(8, 'big') for x in row) for row in out[:count]]
                    self.assertEqual(got, want)
                    self.assertTrue(np.all(out[count] == 0xABABABABABABABAB))

    @classmethod
    def tearDownClass(cls):
        print('\nCPU-OpenCL seconds for 32 seeds (NOT a GPU prediction):',
              {k: round(v, 3) for k, v in cls.times.items()})


if __name__ == '__main__':
    unittest.main(verbosity=2)
