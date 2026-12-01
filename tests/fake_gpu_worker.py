"""Process-level tests only: deliberately slow fake GPU, never part of installer."""
import os
from pathlib import Path
import runpy
import sys
import time
import types

module = types.ModuleType('engine_core')
count = int(os.environ.get('TEST_GPUS', '1'))
module.gpu_devices = lambda: [types.SimpleNamespace(name='TEST GPU') for _ in range(count)]
module.load_wordlist = lambda _: []
module.validate_config = lambda *_: None


class Engine:
    def __init__(self, *args, **kwargs):
        self.completed_hi = None

    def run(self, lo, hi, progress=None, stop=None):
        self.completed_hi = lo
        while self.completed_hi < hi:
            if stop.is_set():
                return None
            time.sleep(0.02)
            self.completed_hi = min(hi, self.completed_hi + 10)
            if progress:
                progress(self.completed_hi - lo, 500)
        return None


module.Engine = Engine
sys.modules['engine_core'] = module
runpy.run_path(str(Path(__file__).resolve().parents[1] / 'worker_gpu.py'), run_name='__main__')
