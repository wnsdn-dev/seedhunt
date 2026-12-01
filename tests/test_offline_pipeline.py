"""Actual full-kernel execution on CPU OpenCL 2.0; never runs a worker/RPC."""
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

import pyopencl as cl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import engine_core as ec
from benchmarks.compare_pbkdf2 import verify


class OfflinePipelineTests(unittest.TestCase):
    def test_all_variants_match_public_wallet_and_resume(self):
        cpus = [d for p in cl.get_platforms()
                for d in p.get_devices(device_type=cl.device_type.CPU)]
        if not cpus:
            self.skipTest('requires CPU OpenCL')
        fixture = json.loads((ROOT / 'puzzle_fixture.json').read_text())
        cfg = {'known_words': fixture['known'],
               'unknown_positions': fixture['unknown_positions'],
               'target_address': fixture['target_address']}
        words = ec.load_wordlist(ROOT / 'english.txt')
        original_build = cl.Program.build

        def cpu_build(program, options=None, **kwargs):
            return original_build(program, options=[*options, '-cl-std=CL2.0'],
                                  **kwargs)

        # CPU-only compatibility option; do not change the validated NVIDIA default.
        with patch.object(ec, 'HASHCAT_INC', os.environ.get('SEEDHUNT_HASHCAT',
                          str(ROOT / '.deps/hashcat/OpenCL'))), \
                patch.object(cl.Program, 'build', cpu_build):
            for variant in ec.PBKDF2_VARIANTS:
                with self.subTest(variant=variant):
                    engine = ec.Engine(cpus[0], cfg, words, batch=256, inflight=2,
                                       pbkdf2_variant=variant)
                    verify(engine, fixture)
                    from test_gpu import GpuTests
                    checks = GpuTests()
                    checks.engine, checks.words, checks.cfg = engine, words, cfg
                    checks.test_pipeline_random_public_vectors()
                    checks.test_filter_boundaries()
                    with patch.object(engine, 'batch', 4096):
                        checks.test_overflow_never_advances_checkpoint()
                    stop = threading.Event()
                    hit = engine.run(0, 4096, progress=lambda *_: stop.set(), stop=stop)
                    self.assertIsNone(hit)
                    self.assertEqual(engine.completed_hi, 512)
                    self.assertIsNone(engine.run(engine.completed_hi, 4096))
                    self.assertEqual(engine.completed_hi, 4096)
                    if variant == 'split64':
                        for chunk in (1, 127, 512, 2047):
                            engine.pbkdf2_loops = chunk
                            expected = fixture['answer_N']
                            self.assertEqual(engine.run(expected, expected + 1), expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
