"""Any 1..5 unknown positions, public fixture wallet only; no real wallet data."""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pyopencl as cl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coordinator
import engine_core as ec


def fixture_config(unknown, words):
    """Config whose answer is the public fixture mnemonic with `unknown` blanked."""
    mnemonic = json.loads((ROOT / 'puzzle_fixture.json').read_text())['answer_mnemonic']
    indices = [words.index(word) for word in mnemonic.split()]
    cfg = {'known_words': {str(i): words[idx] for i, idx in enumerate(indices)
                           if i not in unknown},
           'unknown_positions': list(unknown),
           'target_address': json.loads(
               (ROOT / 'puzzle_fixture.json').read_text())['target_address']}
    answer = sum(indices[pos] << (11 * j) for j, pos in enumerate(sorted(unknown)))
    return cfg, answer, mnemonic


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words = ec.load_wordlist(ROOT / 'english.txt')

    def test_space_matches_unknown_count(self):
        for count in range(1, 6):
            self.assertEqual(ec.raw_total(count), 2048 ** count)
            cfg, _, _ = fixture_config(list(range(count)), self.words)
            self.assertEqual(coordinator.raw_total(cfg), 2048 ** count)

    def test_counts_outside_1_to_5_rejected(self):
        for unknown in ([], [0, 1, 2, 3, 4, 5], [0, 0], [12], [-1]):
            cfg = {'known_words': {}, 'unknown_positions': unknown,
                   'target_address': '0x' + '11' * 20}
            with self.subTest(unknown=unknown):
                with self.assertRaises(ValueError):
                    coordinator.raw_total(cfg)
                with self.assertRaises(ValueError):
                    ec.validate_config(cfg, self.words)

    def test_known_words_must_cover_the_rest(self):
        cfg, _, _ = fixture_config([3, 7], self.words)
        cfg['known_words'].pop('0')
        with self.assertRaises(ValueError):
            ec.validate_config(cfg, self.words)

    def test_coordinator_range_limited_to_derived_space(self):
        cfg, _, _ = fixture_config([5, 9], self.words)
        with self.assertRaises(ValueError):
            coordinator.State(cfg, 'test-only-token', state_file=Path(
                os.environ.get('TMPDIR', '/tmp')) / 'seedhunt-nonexistent-dir/x.sqlite3',
                space_hi=2048 ** 2 + 1)


class CpuPipelineTests(unittest.TestCase):
    """Runs the real kernels on CPU OpenCL; one candidate per unknown count."""

    def test_each_unknown_count_finds_the_fixture_wallet(self):
        cpus = [d for p in cl.get_platforms()
                for d in p.get_devices(device_type=cl.device_type.CPU)]
        if not cpus:
            self.skipTest('requires CPU OpenCL')
        words = ec.load_wordlist(ROOT / 'english.txt')
        original_build = cl.Program.build

        def cpu_build(program, options=None, **kwargs):
            return original_build(program, options=[*options, '-cl-std=CL2.0'], **kwargs)

        cases = [[11], [0, 4], [1, 4, 7], [1, 4, 7, 10], [0, 2, 4, 6, 8]]
        with patch.object(ec, 'HASHCAT_INC', os.environ.get(
                'SEEDHUNT_HASHCAT', str(ROOT / '.deps/hashcat/OpenCL'))), \
                patch.object(cl.Program, 'build', cpu_build):
            for unknown in cases:
                cfg, answer, mnemonic = fixture_config(unknown, words)
                with self.subTest(unknown=unknown):
                    engine = ec.Engine(cpus[0], cfg, words, batch=64, inflight=1,
                                       pbkdf2_variant='direct64')
                    self.assertEqual(engine.space, 2048 ** len(unknown))
                    self.assertEqual(engine.mnemonic(answer), mnemonic)
                    self.assertEqual(engine.run(answer, answer + 1), answer)
                    with self.assertRaises(ValueError):
                        engine.run(0, engine.space + 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
