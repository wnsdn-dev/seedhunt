"""GPU BIP39 checksum -> PBKDF2 -> fixed-base secp256k1 -> Ethereum address."""
import os
from math import lcm
import time
from pathlib import Path

import numpy as np
import pyopencl as cl

HERE = Path(__file__).resolve().parent
KERNEL_SRC = next(
    (p for p in (HERE / "eth_bip39.cl", HERE / "engine/eth_bip39.cl")
     if p.exists()), HERE / "engine/eth_bip39.cl"
)
HASHCAT_INC = os.environ.get(
    "SEEDHUNT_HASHCAT", os.path.expanduser("~/hashcat/OpenCL")
)
SUPPORTED_PATH = "m/44'/60'/0'/0/0"
RAW_TOTAL = 1 << 44  # default space: four unknown words
MAX_UNKNOWN = 5
TABLE_POINTS = 64 * 15
PBKDF2_VARIANTS = ("reference", "direct64", "pair2", "split64")
FEATURES = (
    "ADD ADDC SUB SUBC VADD VADDC VADD_CO VADDC_CO VSUB VSUBB VSUB_CO "
    "VSUBB_CO VPERM VADD3 VBFE BFE LOP3 MOV64 PRMT SHFW"
).split()


def gpu_devices():
    devices = []
    for platform in cl.get_platforms():
        try:
            devices.extend(platform.get_devices(device_type=cl.device_type.GPU))
        except cl.LogicError:
            continue
    return devices


def load_wordlist(path):
    words = Path(path).read_text().splitlines()
    if (len(words) != 2048 or len(set(words)) != 2048
            or any(not w.isascii() or not w.isalpha()
                   or not w.islower() or not 1 <= len(w) <= 8 for w in words)):
        raise ValueError("expected the 2048-word English BIP39 wordlist")
    return words


def raw_total(unknown_count):
    """Raw candidate count: one 11-bit word index per unknown position."""
    if not isinstance(unknown_count, int) or not 1 <= unknown_count <= MAX_UNKNOWN:
        raise ValueError(f"unknown positions must number 1..{MAX_UNKNOWN}")
    return 1 << (11 * unknown_count)


def validate_config(cfg, words):
    unknown = sorted(int(x) for x in cfg["unknown_positions"])
    if (len(set(unknown)) != len(unknown)
            or not 1 <= len(unknown) <= MAX_UNKNOWN
            or any(not 0 <= pos < 12 for pos in unknown)):
        raise ValueError(
            f"unknown_positions must be 1..{MAX_UNKNOWN} distinct positions in 0..11")
    known = {int(k): v for k, v in cfg["known_words"].items()}
    if (set(known) & set(unknown)
            or set(known) | set(unknown) != set(range(12))):
        raise ValueError("known and unknown positions must partition positions 0..11")
    if cfg.get("path", SUPPORTED_PATH) != SUPPORTED_PATH:
        raise ValueError("only m/44'/60'/0'/0/0 is supported")
    if cfg.get("addr_limit", 1) != 1:
        raise ValueError("only the first address is supported")
    if cfg.get("passphrase") or cfg.get("bip39_passphrase"):
        raise ValueError("additional BIP39 passphrases are not supported")
    sweep_to = cfg.get("sweep_to")
    if sweep_to is not None:
        clean = sweep_to[2:] if str(sweep_to).lower().startswith("0x") else str(sweep_to)
        try:
            ok = len(bytes.fromhex(clean)) == 20
        except ValueError:
            ok = False
        if not ok:
            raise ValueError("sweep_to must be a 20-byte 0x address")
    rpc_url = cfg.get("rpc_url")
    if rpc_url is not None and not str(rpc_url).startswith(("http://", "https://")):
        raise ValueError("rpc_url must be an http(s) endpoint")
    indices = {word: i for i, word in enumerate(words)}
    if any(word not in indices for word in known.values()):
        raise ValueError("known words must belong to the English BIP39 wordlist")
    known_idx = [indices[known[i]] if i in known else 0 for i in range(12)]
    address = cfg["target_address"]
    if address.lower().startswith("0x"):
        address = address[2:]
    try:
        target = bytes.fromhex(address)
    except ValueError:
        raise ValueError("target address must be 20 hexadecimal bytes") from None
    if len(target) != 20:
        raise ValueError("target address must be 20 hexadecimal bytes")
    return unknown, known_idx, target


def build_definitions(dev):
    definitions = ["KERNEL_STATIC", "DGST_R0=0", "DGST_R1=1", "DGST_R2=2",
                   "DGST_R3=3", "DGST_ELEM=5", "SECP256K1_TMPS_TYPE="]
    enabled = set()
    if dev.vendor_id == 0x10DE:
        major = dev.compute_capability_major_nv
        minor = dev.compute_capability_minor_nv
        sm = major * 100 + minor * 10
        definitions.extend(["VENDOR_ID=32", "DEVICE_VENDOR_ID=32",
                            "DEVICE_TYPE=4", f"CUDA_ARCH={sm}"])
        if sm >= 120:
            enabled.update(["ADD", "ADDC", "SUB", "SUBC", "MOV64", "PRMT"])
        if sm >= 500:
            enabled.add("LOP3")
        if sm >= 320:
            enabled.add("SHFW")
    definitions.extend(f"HAS_{name}={int(name in enabled)}" for name in FEATURES)
    return definitions


class Engine:
    """One GPU, in-order batches, shared precomputed generator table."""

    space = RAW_TOTAL  # replaced per instance from the unknown-position count

    def __init__(self, dev, cfg, words, batch=1 << 22, inflight=8,
                 pbkdf2_variant="reference", pbkdf2_loops=256,
                 pbkdf2_local_size=None):
        if pbkdf2_variant not in PBKDF2_VARIANTS:
            raise ValueError("unknown PBKDF2 variant")
        if not isinstance(pbkdf2_loops, int) or not 1 <= pbkdf2_loops <= 2047:
            raise ValueError("PBKDF2 loop chunk must be in 1..2047")
        if pbkdf2_local_size is not None and (
                not isinstance(pbkdf2_local_size, int) or pbkdf2_local_size < 1):
            raise ValueError("PBKDF2 local size must be a positive integer")
        self.pbkdf2_variant = pbkdf2_variant
        self.pbkdf2_loops = pbkdf2_loops
        if batch < 1 or inflight < 1:
            raise ValueError("batch and inflight must be positive")
        self.dev, self.batch, self.inflight = dev, batch, inflight
        self.words = words
        self.unknown, self.known_idx, target = validate_config(cfg, words)
        self.space = raw_total(len(self.unknown))
        self.completed_hi = None
        wb = bytearray(2048 * 8)
        wl = bytearray(2048)
        for i, word in enumerate(words):
            encoded = word.encode("ascii")
            wl[i] = len(encoded)
            wb[i * 8:i * 8 + len(encoded)] = encoded

        self.ctx = cl.Context([dev])
        self.q = cl.CommandQueue(self.ctx)
        options = ["-I", HASHCAT_INC, "-I", str(Path(KERNEL_SRC).parent),
                   f"-DSEEDHUNT_UNKNOWN_CNT={len(self.unknown)}"]
        if pbkdf2_variant != "reference":
            options.append("-DSEEDHUNT_PBKDF2_" + pbkdf2_variant.upper())
        options.extend("-D" + item for item in build_definitions(dev))
        self.prg = cl.Program(self.ctx, Path(KERNEL_SRC).read_text()).build(
            options=options
        )
        self.k_filter = cl.Kernel(self.prg, "eth_filter")
        seed_kernel = "eth_seed_pair" if pbkdf2_variant == "pair2" else "eth_seed"
        if pbkdf2_variant == "split64":
            seed_kernel = "eth_seed_init"
            self.k_loop = cl.Kernel(self.prg, "eth_seed_loop")
        self.k_seed = cl.Kernel(self.prg, seed_kernel)
        self.k_search = cl.Kernel(self.prg, "eth_search")
        self.local = (32,) if dev.vendor_id == 0x10DE else None
        self.seed_local = ((pbkdf2_local_size,) if pbkdf2_local_size
                           else self.local)
        if self.seed_local:
            kernels = [self.k_seed]
            if pbkdf2_variant == "split64":
                kernels.append(self.k_loop)
            limit = min(k.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE,
                                             dev) for k in kernels)
            if self.seed_local[0] > min(limit, dev.max_work_item_sizes[0]):
                raise ValueError("PBKDF2 local size exceeds kernel/device limit")
        mf = cl.mem_flags

        def readonly(data):
            return cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                             hostbuf=data)

        self.b_wb = readonly(np.frombuffer(wb, np.uint8))
        self.b_wl = readonly(np.frombuffer(wl, np.uint8))
        self.b_known = readonly(np.array(self.known_idx, np.uint32))
        self.b_upos = readonly(np.array(self.unknown, np.uint32))
        self.b_tgt = readonly(np.frombuffer(target, np.uint8))
        lanes = 2 if pbkdf2_variant == "pair2" else 1
        alignment = lcm(32, (self.seed_local or (32,))[0] * lanes)
        self.maxc = ((max(4096, batch // 4) + alignment - 1) // alignment) * alignment
        self.seed_work_items = self.maxc // 2 if pbkdf2_variant == "pair2" else self.maxc
        self.b_cand = cl.Buffer(self.ctx, mf.READ_WRITE, self.maxc * 8)
        self.b_count = cl.Buffer(self.ctx, mf.READ_WRITE, 4)
        self.b_seeds = cl.Buffer(self.ctx, mf.READ_WRITE, self.maxc * 64)
        if pbkdf2_variant == "split64":
            self.b_pbkdf2 = cl.Buffer(self.ctx, mf.READ_WRITE, self.maxc * 256)
        self.b_dbg = cl.Buffer(self.ctx, mf.READ_WRITE, 192)
        self.b_preg = cl.Buffer(self.ctx, mf.READ_WRITE, TABLE_POINTS * 16 * 4)
        self.out = np.zeros(4, np.uint32)
        self.zero = np.zeros(1, np.uint32)
        self.b_out = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                               hostbuf=self.out)
        cl.Kernel(self.prg, "init_preg")(
            self.q, (TABLE_POINTS,), None, self.b_preg
        ).wait()

    def mnemonic(self, n):
        if not 0 <= n < self.space:
            raise ValueError("candidate index outside the search space")
        full = list(self.known_idx)
        for j, pos in enumerate(self.unknown):
            full[pos] = (n >> (11 * j)) & 2047
        return " ".join(self.words[i] for i in full)

    def _enqueue_batch(self, pos, count, debug=False):
        cl.enqueue_fill_buffer(self.q, self.b_count, self.zero, 0, 4)
        self.k_filter(
            self.q, (count,), None, np.uint64(pos), np.uint64(count),
            self.b_known, self.b_upos, self.b_cand, self.b_count,
            np.uint32(self.maxc), self.b_out
        )
        args = (self.b_wb, self.b_wl, self.b_known, self.b_upos,
                self.b_cand, self.b_count)
        if self.pbkdf2_variant == "split64":
            self.k_seed(self.q, (self.seed_work_items,), self.seed_local,
                        *args, self.b_pbkdf2, np.uint32(self.maxc))
            for start in range(1, 2048, self.pbkdf2_loops):
                rounds = min(self.pbkdf2_loops, 2048 - start)
                self.k_loop(self.q, (self.seed_work_items,), self.seed_local,
                            self.b_count, self.b_pbkdf2, self.b_seeds,
                            np.uint32(self.maxc), np.uint32(rounds),
                            np.uint32(start + rounds == 2048))
        else:
            self.k_seed(self.q, (self.seed_work_items,), self.seed_local,
                        *args, self.b_seeds)
        self.k_search(
            self.q, (self.maxc,), self.local, self.b_cand, self.b_count,
            self.b_tgt, self.b_preg, self.b_seeds, self.b_out, self.b_dbg,
            np.uint32(debug)
        )

    def run(self, lo, hi, progress=None, stop=None):
        """Search [lo, hi); completed_hi advances only after GPU completion.

        Returns a matching index or None. A stopped run may be incomplete;
        callers must not checkpoint past completed_hi.
        """
        if not 0 <= lo <= hi <= self.space:
            raise ValueError("invalid candidate range")
        self.completed_hi = lo
        cl.enqueue_fill_buffer(self.q, self.b_out, self.zero, 0, 16)
        last_time = time.perf_counter()
        last_done = 0
        pos = lo
        while pos < hi:
            if stop is not None and stop.is_set():
                break
            for _ in range(self.inflight):
                if pos >= hi:
                    break
                count = min(self.batch, hi - pos)
                self._enqueue_batch(pos, count)
                pos += count
            cl.enqueue_copy(self.q, self.out, self.b_out).wait()
            if self.out[3]:
                raise RuntimeError("candidate buffer overflow; checkpoint not advanced")
            # A hit must be saved locally before any checkpoint can skip it.
            if self.out[0]:
                return int(self.out[1]) | (int(self.out[2]) << 32)
            self.completed_hi = pos
            now = time.perf_counter()
            done = pos - lo
            if progress:
                progress(done, (done - last_done) / max(1e-9, now - last_time))
            last_done, last_time = done, now
        return None
