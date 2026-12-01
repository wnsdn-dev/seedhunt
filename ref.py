"""CPU reference: BIP39 mnemonic -> ETH address. Correctness anchor for the CUDA kernel."""
import hashlib, hmac, unicodedata
from coincurve import PrivateKey
from Crypto.Hash import keccak

N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141

def mnemonic_to_seed(m, passphrase=""):
    m = unicodedata.normalize("NFKD", m)
    salt = unicodedata.normalize("NFKD", "mnemonic" + passphrase)
    return hashlib.pbkdf2_hmac("sha512", m.encode(), salt.encode(), 2048, 64)

def master_key(seed):
    I = hmac.new(b"Bitcoin seed", seed, hashlib.sha512).digest()
    return I[:32], I[32:]

def ckd_priv(k, c, index):
    if index >= 0x80000000:
        data = b"\x00" + k + index.to_bytes(4, "big")
    else:
        data = PrivateKey(k).public_key.format(True) + index.to_bytes(4, "big")
    I = hmac.new(c, data, hashlib.sha512).digest()
    ki = (int.from_bytes(I[:32], "big") + int.from_bytes(k, "big")) % N
    return ki.to_bytes(32, "big"), I[32:]

def derive(seed, path="m/44'/60'/0'/0/0"):
    k, c = master_key(seed)
    for p in path.split("/")[1:]:
        idx = int(p[:-1]) + 0x80000000 if p.endswith("'") else int(p)
        k, c = ckd_priv(k, c, idx)
    return k

def eth_address(priv):
    pub = PrivateKey(priv).public_key.format(False)[1:]
    h = keccak.new(digest_bits=256); h.update(pub)
    return "0x" + h.hexdigest()[-40:]

def mnemonic_to_address(m, path="m/44'/60'/0'/0/0", passphrase=""):
    return eth_address(derive(mnemonic_to_seed(m, passphrase), path))

if __name__ == "__main__":
    import json
    # 1) Official BIP39 vectors: mnemonic -> seed (passphrase "TREZOR")
    v = json.load(open("/tmp/bip39_vectors.json"))["english"]
    bad = [x for x in v if mnemonic_to_seed(x[1], "TREZOR").hex() != x[2]]
    print(f"BIP39 seed vectors: {len(v)-len(bad)}/{len(v)} pass")
    # 2) Known ETH vector (hardhat/ganache default mnemonic, account 0)
    tests = [
      ("test test test test test test test test test test test junk",
       "m/44'/60'/0'/0/0", "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266"),
      ("test test test test test test test test test test test junk",
       "m/44'/60'/0'/0/1", "0x70997970c51812dc3a010c7d01b50e0d17dc79c8"),
      ("abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about",
       "m/44'/60'/0'/0/0", "0x9858effd232b4033e47d90003d41ec34ecaeda94"),
    ]
    for mn, path, want in tests:
        got = mnemonic_to_address(mn, path)
        print(("PASS " if got == want else "FAIL "), path, got, "" if got==want else f"(want {want})")
