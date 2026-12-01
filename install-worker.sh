#!/usr/bin/env bash
# One-command seedhunt GPU worker install + run.
# On each GPU VM:
#   curl -fsSL http://COORD_IP:8080/install.sh | SEEDHUNT_SERVER=http://COORD_IP:8080 SEEDHUNT_TOKEN=xxxx bash
# One worker process drives EVERY GPU on the VM.
set -euo pipefail
: "${SEEDHUNT_SERVER:?set SEEDHUNT_SERVER=http://COORD_IP:8080}"
: "${SEEDHUNT_TOKEN:?set SEEDHUNT_TOKEN=... (printed by the coordinator)}"
DIR="${SEEDHUNT_DIR:-$HOME/seedhunt}"
EXTRA="${SEEDHUNT_ARGS:-}"

echo "[seedhunt] installing into $DIR"
mkdir -p "$DIR"; cd "$DIR"

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y python3 python3-pip git python3-numpy python3-pyopencl ocl-icd-libopencl1 python3-pycryptodome
fi
python3 -c "import pyopencl, numpy" 2>/dev/null || python3 -m pip install --user --break-system-packages pyopencl numpy
# coincurve + keccak are needed to derive the key and sign the optional sweep locally
python3 -c "import coincurve, Crypto" 2>/dev/null || python3 -m pip install --user --break-system-packages coincurve pycryptodome

# the kernel includes hashcat's audited OpenCL primitives (SHA-512, secp256k1, BIP32)
# pinned to the commit the kernel was validated against
HASHCAT_REV=398115ed5812be5b4c30f47dd4645fed24bcfd63
HC="$DIR/deps/hashcat-$HASHCAT_REV"
if [ ! -d "$HC" ]; then
  mkdir -p "$DIR/deps"
  git clone -q --no-checkout --depth 1 https://github.com/hashcat/hashcat.git "$HC"
  git -C "$HC" fetch -q --depth 1 origin "$HASHCAT_REV"
  git -C "$HC" checkout -q --detach "$HASHCAT_REV"
fi
if [ "$(git -C "$HC" rev-parse HEAD)" != "$HASHCAT_REV" ]; then
  echo "[seedhunt] unexpected dependency revision; refusing to overwrite" >&2
  exit 1
fi
export SEEDHUNT_HASHCAT="$HC/OpenCL"

for f in worker_gpu.py engine_core.py sweeper.py ref.py; do
  curl -fsSL "$SEEDHUNT_SERVER/$f" -H "X-Auth-Token: $SEEDHUNT_TOKEN" -o "$f"
done
for f in eth_bip39.cl pbkdf2_experimental.cl sha512_digest.inc; do
  curl -fsSL "$SEEDHUNT_SERVER/$f" -H "X-Auth-Token: $SEEDHUNT_TOKEN" -o "$f"
done
curl -fsSL "$SEEDHUNT_SERVER/english.txt"  -H "X-Auth-Token: $SEEDHUNT_TOKEN" -o english.txt

echo "[seedhunt] GPUs on this VM:"
nvidia-smi -L || echo "  (no nvidia-smi found)"

echo "[seedhunt] starting worker -> $SEEDHUNT_SERVER"
read -r -a EXTRA_ARGS <<< "$EXTRA"
exec python3 worker_gpu.py --server "$SEEDHUNT_SERVER" \
     --workdir "$DIR" "${EXTRA_ARGS[@]}"
