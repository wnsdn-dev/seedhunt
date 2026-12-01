# seedhunt — dynamic GPU recovery queue (protocol 3)

[한국어](README.ko.md)

For an owner recovering a 12-word English BIP39 wallet with **one to five unknown
words in any positions**, no additional passphrase, and the known Ethereum address
at **`m/44'/60'/0'/0/0`**. Other paths/address indices are rejected.

The unknown count comes from `unknown_positions` in `search.json`; engine, kernels
and coordinator size the space from it. Each extra unknown word multiplies the raw
space by 2048: 2048 (1 word), 4.19M (2), 8.59G (3), 17.59T (4), 36.03P (5). At the
measured 30.42M raw/s one GPU covers 3 unknown words in minutes, 4 in about
6.7 days, and 5 is out of reach.
Never send real wallet words, credentials or recovered output to any third party.

## What changed

The coordinator gives each GPU a small fixed candidate interval, not a permanent
fraction of the whole search. Any number of additional VMs can join at any time.
Each VM discovers all GPUs **when its worker starts**; hardware hot-add within a
running VM requires restarting that worker. Faster GPUs claim more jobs naturally.
`--total` no longer exists. Default job size is 268,435,456 raw candidates.

Measured on one RTX PRO 6000 Blackwell: 30.42M raw candidates/s sustained over
70.6 seconds with the current defaults (`direct64`, batch 2^24). Single-GPU
measurement; multi-GPU scaling has not been measured.

## Live settings

`search.json` is re-read while the search runs: the coordinator polls it every
`--reload-interval` seconds (default 2, `0` disables), on `SIGHUP`, and on
`POST /api/reload`. CLI flags are only defaults; these optional `search.json` keys
override them and take effect immediately.

| Key | Effect when changed |
| --- | --- |
| `job_size` | New jobs use the new size; running jobs keep their boundaries |
| `lease_ttl` | Applies from the next heartbeat/claim |
| `space_hi` | Grows the range and queues the added candidates; it cannot drop below candidates already queued |
| `price` | Cost/dashboard figures only |

Editing the wallet fields (`known_words`, `unknown_positions`, `target_address`,
`path`, `addr_limit`) is a **different search**. Each search keeps its own queue,
checkpoints and progress in the same database, so reverting the edit resumes the
earlier search instead of discarding it. Workers detect the change on their next
request, stop the job they hold, fetch the new config and rebuild their engine; a
worker still on the old search is refused with `409` and `"resync": true`.

An invalid edit (bad JSON, a rejected range, an unusable unknown count) is logged
and ignored, leaving the previous settings running.

## Start the coordinator

Use a persistent disk; a non-preemptible coordinator is recommended. It can also
run the GPU worker. Ubuntu example:

```sh
sudo apt-get install -y python3-flask
cp search.json.example search.json
chmod 600 search.json
# Edit search.json locally; do not paste it into chat.
umask 077
# Create once, retain the same token for restarts. Do not overwrite an existing one.
test -f coordinator.token || python3 -c 'import secrets; print(secrets.token_hex(32))' > coordinator.token
export SEEDHUNT_TOKEN="$(cat coordinator.token)"
python3 coordinator.py --config search.json --state seedhunt_state.sqlite3 --port 8080
```

Place the coordinator and workers on a trusted private network/VPN, or configure
HTTPS with a reverse proxy before using public networks. **Plain HTTP does not
encrypt the token or known words.** Restrict inbound access to your own machines.
The dashboard exposes progress/host metadata to anyone who can reach its port.

## Start workers — add more whenever needed

On the coordinator's GPU VM:

```sh
export SEEDHUNT_SERVER=http://localhost:8080
export SEEDHUNT_TOKEN="$(cat coordinator.token)"
curl -fsSL "$SEEDHUNT_SERVER/install.sh" | bash
```

On additional GPU VMs, set the same token locally and set `SEEDHUNT_SERVER` to the
coordinator's **private/VPN address or HTTPS URL**, then run the same install command.
No GPU count or VM count is required. Use a unique VM hostname for readable labels;
a random worker-session suffix prevents identity collisions even if names repeat.

The installer needs existing GPU drivers/OpenCL, Git, Python, NumPy and PyOpenCL.
It installs Python/OpenCL runtime packages on apt-based machines, pins hashcat's
OpenCL sources to a tested revision, and does not delete an existing hashcat clone.
For manual starts: `python3 worker_gpu.py --server "$SEEDHUNT_SERVER"` (token from env).

## Disconnects, leases and checkpoints

- Every GPU has a unique worker-session identity and an opaque lease token per job.
- Only the current owner/token can report, renew, complete, release or report a match.
- Default server lease: 120 seconds. Heartbeats normally occur every 5 seconds,
  after completed GPU batch groups; network request timeout is 5 seconds.
- A failed heartbeat stops that job; its worker later reconnects and claims work.
  A local monotonic deadline also prevents new batches after lease validity ends.
- GPU calls already submitted cannot necessarily be interrupted. They must drain;
  **do not assume zero simultaneous physical computation during every possible
  GPU/OS stall or network partition**. Expired/stale reports are always rejected.
- Checkpoints advance only over completed candidate prefixes, committed durably in
  SQLite transactions. A recovered match is saved locally before reporting progress
  that could skip it.
- Completed work whose acknowledgement was lost may be repeated. This is
  **at-least-once computation, not an exactly-once guarantee**; replay is intentional
  to avoid missed candidates. No unsearched work is marked complete on cancellation.
- A restart retains unexpired leases; it does not immediately give live work away.
  Expired work resumes at its persisted checkpoint, with a new token.
- Preserve the SQLite database **and its WAL/SHM sidecars** on a persistent disk.
  For file-based backups, stop the coordinator cleanly first (or use SQLite backup).
  Disk loss is not recoverable from worker memory; backup separately.
- Reopening an existing state keeps every search it contains; `--space-lo`, however,
  is fixed per search, and corrupt state fails closed instead of resetting.
- Protocol 2 state databases are refused; start this version on a new state file.

## Upgrading the old fixed-slot version

**Stop every old coordinator and worker first.** Old workers cannot be fenced by
this new protocol, so do not run old and new versions alongside one another.
Upgrade both coordinator and all workers. Keep the old state untouched as a backup.

If no real search ran, use a new state database and start normally. If old progress
must be preserved, explicitly import it once into a **fresh** SQLite database:

```sh
python3 coordinator.py --config search.json --state migrated.sqlite3 \
  --import-legacy-state seedhunt_state.json --legacy-total 8
```

`--legacy-total` must be the old VM slot count, not the GPU count. Use the original
`--space-lo` / `--space-hi` if the old search used a restricted range. The old JSON
contained no search fingerprint: **you must verify it belongs to exactly the same
wallet configuration and range**. Only recorded completed prefixes are imported;
unfinished tails become queue jobs. Later restarts omit both import flags.

## Optional automatic sweep (send ETH on recovery)

If `search.json` sets `sweep_to` and `rpc_url`, the finding VM, immediately after
saving the mnemonic locally, derives the key **on that VM only**, reads the balance
and current fees from your node, and broadcasts an EIP-1559 transfer of the whole
balance minus the maximum gas cost to `sweep_to`. The private key and mnemonic
stay on that VM; the signed transaction is sent to your RPC and becomes public on
chain. The coordinator never receives the private key or mnemonic.

- With `rpc_url` present, sending is the default; no extra flag is needed.
- With no `rpc_url`, it can only write an unsigned `SWEEP.json` (reading fees/nonce
  and broadcasting both require a node). Override per VM with `--rpc-url`.
- It refuses to sign if the recovered key does not derive `target_address`.
- `max_fee_per_gas` = 2x base fee + priority tip, so the tx survives a few blocks of
  base-fee rise; `value` is balance minus that fee cap over 21000 gas.
- If the balance cannot cover the fee, it records `skipped` and sends nothing.
- If broadcasting fails (e.g. a public RPC rate-limits), the signed transaction is
  saved in `SWEEP.json` on that VM so you can resubmit it yourself.
- A public RPC such as `https://eth-mainnet.g.alchemy.com/public` works but may
  rate-limit; your own node or a keyed provider endpoint is more reliable.
- `SWEEP.json` is written mode 0600. A cloud-recovered key is exposed: after the
  sweep confirms, stop reusing that wallet.

## Match handling and privacy

Known words/configuration live on the coordinator **and are sent to authorized
GPU workers**, not only the coordinator. Lease/progress state and the dashboard do
not contain mnemonic words. Recovered words are written only on the finding VM to
`FOUND_LOCAL.txt` with mode 0600; existing files are never overwritten. A suffix is
used if a result file already exists. The coordinator receives only match metadata.
If notification fails after local recovery, the worker logs that fact and stops
locally; other VMs may continue until the coordinator is informed. Preserve the
finding VM's disk. Treat a cloud-recovered mnemonic as exposed and move funds to a
fresh wallet created on a clean device after recovery.

## Tests

No real wallet data is needed or accepted by these tests:

```sh
python3 -m unittest discover -s tests -p 'test_queue.py' -v
python3 -m unittest discover -s tests -p 'test_http_queue.py' -v
python3 -m unittest discover -s tests -p 'test_reload.py' -v
# Real kernels on CPU OpenCL, every unknown-position count:
python3 tests/test_unknown_counts.py
# On an OpenCL GPU; requires coincurve and pycryptodome for the CPU oracle:
python3 tests/test_gpu.py
# Sweep/signing (installs eth-account to cross-check, or skips that one test):
python3 -m unittest discover -s tests -p 'test_sweeper.py' -v
```

The queue tests cover growth, non-overlapping assignments, persistence, stale
reports, lease expiry, cancellation, completion retries and legacy migration.
The reload tests cover live queue-knob changes, range growth, refused shrinks and
invalid edits, search switches with preserved per-search progress, and worker resync.
The GPU tests use only public deterministic vectors and a public fixture.
Hashcat primitives are MIT licensed; the installer fetches their license with the
pinned dependency. See THIRD_PARTY_NOTICES.md.


## PBKDF2 variants (measured on RTX PRO 6000 Blackwell)

All four variants passed `tests/test_gpu.py` on an RTX PRO 6000 Blackwell Server
Edition (driver 580.196.07). Sustained throughput over 2^31 raw candidates, public
fixture only:

| Variant | batch 2^22 | batch 2^24 | Status |
| --- | --- | --- | --- |
| `reference` | 29.95M raw/s | 30.18M raw/s | correct |
| `direct64` | 30.19M raw/s | **30.42M raw/s** | correct, worker default |
| `pair2` | 27.20M raw/s | not measured | correct, slower |
| `split64` | 29.86M raw/s | not measured | correct, no gain |

`--local-size` 32/64/128 are within 0.1% of each other; 256 is ~7% slower.
`--pbkdf2-loops` 64/512/1024 change `split64` by under 0.3%.

Worker defaults are now `--pbkdf2-variant direct64 --batch 16777216`. Pass
`--pbkdf2-variant reference` to fall back.

### How close this is to the hardware limit

On the same card, hashcat mode 40034 (PBKDF2-HMAC-SHA512, pure kernel) benchmarks
at 4174.9 kH/s at 999 iterations, i.e. about 2.04M/s scaled to BIP39's 2048
iterations. The engine sustains 30.42M raw candidates/s; one in sixteen passes the
BIP39 checksum, so it runs about 1.90M full PBKDF2-HMAC-SHA512 derivations/s **and**
the secp256k1 and Keccak-256 work on top. That is roughly 93% of hashcat's
PBKDF2-only rate, so remaining headroom on this GPU is small.

### Correctness without a GPU

Install PoCL (a CPU OpenCL implementation) and use an isolated virtual environment;
distro PyOpenCL built for NumPy 1.x may fail if user-site NumPy 2 shadows it.
The following versions were used for the offline checks:

```sh
sudo apt-get install -y pocl-opencl-icd python3-venv
python3 -m venv .venv-cl
.venv-cl/bin/pip install numpy==1.26.4 pyopencl==2024.3 coincurve==20.0.0 \
  pycryptodome==3.20.0 Flask==3.0.3 eth-account==0.13.5
# Point to the pinned hashcat checkout from install-worker.sh, or another local
# checkout at 398115ed5812be5b4c30f47dd4645fed24bcfd63:
export SEEDHUNT_HASHCAT=/absolute/path/to/hashcat/OpenCL
.venv-cl/bin/python tests/test_pbkdf2_variants.py
.venv-cl/bin/python tests/test_offline_pipeline.py
```

The PBKDF2 tests compare reference/direct64/pair2 with `hashlib.pbkdf2_hmac`
on 32 public inputs (including minimum/maximum mnemonic lengths). All variants,
including split64, are tested with candidate counts 0, 1, 2, 3, 31, 32, 33 and 65,
including a sentinel for out-of-bounds writes.
The pipeline test executes the actual kernels on CPU OpenCL 2.0: a public wallet
fixture and 32 deterministic vectors, seed/key/public-key/address equality,
checksum boundaries, overflow rejection, cancellation and resumption.
The `-cl-std=CL2.0` option is test-only; production NVIDIA build options are unchanged.
No tests read user wallet configuration or broadcast real transactions.

### GPU comparison when hardware is available

Run from the extracted source directory with `SEEDHUNT_HASHCAT` set as above:

```sh
for variant in reference direct64 pair2 split64; do
  SEEDHUNT_PBKDF2_VARIANT="$variant" python3 tests/test_gpu.py || exit 1
done
python3 benchmarks/compare_pbkdf2.py --gpu 0
```

The benchmark uses only the bundled public fixture, not `search.json`, and has no
sweep/RPC support. It checks correctness, warms up, then runs reference/direct64/
pair2/split64/reference over the same range. JSON output separates raw candidates/s from
elapsed seconds. Default count is 2^31; increase `--count` if any measurement takes
under 30 seconds. Repeat the comparison on an idle GPU before choosing a variant.
Physical NVIDIA validation, sustained performance and multi-GPU scaling of the
experimental variants remain unverified.

The generated include is shipped; users need not run its generator. To reproduce:

```sh
python3 tools/generate_sha512_digest.py "$SEEDHUNT_HASHCAT/inc_types.h" engine/sha512_digest.inc
```

### Correction: the earlier "GPU ceiling" figure

An earlier estimate of ~11.5M PBKDF2/s for this card came from hashcat mode 12000,
which is PBKDF2-HMAC-**SHA1**, not SHA-512. The SHA-512 mode is 40034 in the pinned
revision, and it benchmarks at 4174.9 kH/s at 999 iterations on this card
(`hashcat -b -m 40034`), about 2.04M/s scaled to 2048 iterations.
