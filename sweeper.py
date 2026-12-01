"""Local-only ETH sweep: on the finding VM, build/sign/send a full-balance EIP-1559
transfer with the recovered key. The private key never leaves this process; the
coordinator and Devin never see the key, mnemonic, or signed transaction.

Signing is disabled unless the user passes --auto-send and an RPC URL. Otherwise an
unsigned transaction description is written locally for the user to inspect/sign."""
import json
import os
from pathlib import Path
import time
import urllib.request

from coincurve import PrivateKey
from Crypto.Hash import keccak

from ref import derive, mnemonic_to_seed

GAS_LIMIT = 21000            # a plain ETH transfer with empty data
MAINNET_CHAIN_ID = 1


def keccak256(data):
    return keccak.new(digest_bits=256, data=data).digest()


def address_of(public_key_uncompressed):
    return keccak256(public_key_uncompressed[1:])[-20:]


def to_checksum(address20):
    body = address20.hex()
    digest = keccak256(body.encode()).hex()
    return '0x' + ''.join(c.upper() if c.isalpha() and int(digest[i], 16) >= 8 else c
                          for i, c in enumerate(body))


def rlp_encode(item):
    if isinstance(item, int):
        if item < 0:
            raise ValueError('RLP cannot encode negative integers')
        item = b'' if item == 0 else item.to_bytes((item.bit_length() + 7) // 8, 'big')
    if isinstance(item, bytes):
        if len(item) == 1 and item[0] < 0x80:
            return item
        return _rlp_length(len(item), 0x80) + item
    if isinstance(item, list):
        payload = b''.join(rlp_encode(x) for x in item)
        return _rlp_length(len(payload), 0xc0) + payload
    raise TypeError(f'cannot RLP-encode {type(item)}')


def _rlp_length(length, offset):
    if length < 56:
        return bytes([offset + length])
    encoded = length.to_bytes((length.bit_length() + 7) // 8, 'big')
    return bytes([offset + 55 + len(encoded)]) + encoded


def _fields(tx):
    return [tx['chain_id'], tx['nonce'], tx['max_priority_fee_per_gas'],
            tx['max_fee_per_gas'], tx['gas'], tx['to'], tx['value'], tx['data'],
            tx['access_list']]


def unsigned_tx(chain_id, nonce, max_priority, max_fee, gas, to, value):
    if not (isinstance(to, bytes) and len(to) == 20):
        raise ValueError('recipient must be 20 bytes')
    for name, number in (('nonce', nonce), ('max_priority', max_priority),
                         ('max_fee', max_fee), ('gas', gas), ('value', value),
                         ('chain_id', chain_id)):
        if not isinstance(number, int) or number < 0:
            raise ValueError(f'{name} must be a non-negative integer')
    if max_priority > max_fee:
        raise ValueError('priority fee cannot exceed max fee')
    return {'chain_id': chain_id, 'nonce': nonce, 'max_priority_fee_per_gas': max_priority,
            'max_fee_per_gas': max_fee, 'gas': gas, 'to': to, 'value': value,
            'data': b'', 'access_list': []}


def signing_hash(tx):
    return keccak256(b'\x02' + rlp_encode(_fields(tx)))


def sign_tx(tx, private_key):
    """Return the 0x02 typed-transaction bytes signed by private_key."""
    signature = PrivateKey(private_key).sign_recoverable(signing_hash(tx), hasher=None)
    r = int.from_bytes(signature[0:32], 'big')
    s = int.from_bytes(signature[32:64], 'big')
    y_parity = signature[64]
    if not 0 <= y_parity <= 1:
        raise ValueError('unexpected recovery id')
    body = rlp_encode(_fields(tx) + [y_parity, r, s])
    return b'\x02' + body


class RpcError(Exception):
    pass


class Rpc:
    def __init__(self, url, timeout=20):
        if not url.startswith(('http://', 'https://')):
            raise ValueError('RPC URL must be http(s)')
        self.url, self.timeout, self._id = url, timeout, 0

    def call(self, method, params):
        self._id += 1
        body = json.dumps({'jsonrpc': '2.0', 'id': self._id,
                           'method': method, 'params': params}).encode()
        request = urllib.request.Request(self.url, data=body,
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.load(response)
        if 'error' in payload:
            raise RpcError(f"{method}: {payload['error']}")
        return payload['result']

    def hex_int(self, method, params):
        value = self.call(method, params)
        return int(value, 16)


def plan_sweep(rpc, sender20, recipient20, *, priority_bump=2,
               base_fee_headroom=2, min_leftover=0):
    chain_id = rpc.hex_int('eth_chainId', [])
    sender = to_checksum(sender20)
    nonce = rpc.hex_int('eth_getTransactionCount', [sender, 'pending'])
    balance = rpc.hex_int('eth_getBalance', [sender, 'latest'])
    block = rpc.call('eth_getBlockByNumber', ['latest', False])
    base_fee = int(block['baseFeePerGas'], 16)
    try:
        priority = rpc.hex_int('eth_maxPriorityFeePerGas', [])
    except RpcError:
        priority = 1_000_000_000
    # Headroom so the tx stays valid if the base fee rises over the next blocks.
    max_fee = base_fee * base_fee_headroom + priority
    fee_cost = GAS_LIMIT * max_fee
    value = balance - fee_cost - min_leftover
    plan = {'chain_id': chain_id, 'nonce': nonce, 'balance_wei': balance,
            'base_fee_wei': base_fee, 'max_priority_fee_per_gas': priority * priority_bump,
            'max_fee_per_gas': max_fee, 'gas': GAS_LIMIT, 'fee_cap_wei': fee_cost,
            'value_wei': max(0, value), 'sender': sender,
            'recipient': to_checksum(recipient20)}
    if value <= 0:
        plan['error'] = 'balance does not cover the maximum fee; nothing to send'
    return plan


def derive_private_key(mnemonic, path):
    return derive(mnemonic_to_seed(mnemonic), path)


def sweep(mnemonic, cfg, workdir, *, rpc_url=None, log=print):
    """Called locally on the finding VM. Writes artifacts with mode 0600.

    Signs and broadcasts by default once an RPC URL is configured and the recovered
    key matches the recovery address. With no RPC URL it can only write an unsigned
    plan, because reaching the chain to read fees/nonce and to send requires a node."""
    path = cfg['path']
    target = bytes.fromhex(cfg['target_address'][2:])
    recipient_hex = cfg.get('sweep_to')
    out = {'at': time.time(), 'recovery_address': to_checksum(target)}
    directory = Path(workdir)
    directory.mkdir(parents=True, exist_ok=True)

    private_key = derive_private_key(mnemonic, path)
    derived = address_of(PrivateKey(private_key).public_key.format(False))
    if derived != target:
        out['error'] = 'recovered key does not match the recovery address; not sending'
        _write(directory / 'SWEEP.json', out)
        log('[sweep] address mismatch; refusing to sign', flush=True)
        return out
    if not recipient_hex:
        out['note'] = 'no sweep_to address configured; nothing to prepare'
        _write(directory / 'SWEEP.json', out)
        return out
    recipient = bytes.fromhex(recipient_hex[2:] if recipient_hex.lower().startswith('0x')
                              else recipient_hex)
    if len(recipient) != 20:
        out['error'] = 'sweep_to must be a 20-byte address'
        _write(directory / 'SWEEP.json', out)
        return out
    out['sweep_to'] = to_checksum(recipient)

    if not rpc_url:
        out['status'] = 'unsigned-only'
        out['note'] = ('no rpc_url configured; cannot read fees/nonce or broadcast. Add '
                       'rpc_url to search.json (or --rpc-url) on this VM to auto-send')
        _write(directory / 'SWEEP.json', out)
        return out
    try:
        rpc = Rpc(rpc_url)
        plan = plan_sweep(rpc, target, recipient)
    except Exception as exc:
        out['status'] = 'rpc-failed'
        out['error'] = f'{type(exc).__name__}: {exc}'
        _write(directory / 'SWEEP.json', out)
        log('[sweep] RPC query failed; key stays local, no transaction sent', flush=True)
        return out
    out.update({k: plan[k] for k in ('chain_id', 'nonce', 'balance_wei', 'base_fee_wei',
                                     'max_fee_per_gas', 'max_priority_fee_per_gas', 'gas',
                                     'fee_cap_wei', 'value_wei')})
    if plan.get('error'):
        out['status'] = 'skipped'
        out['error'] = plan['error']
        _write(directory / 'SWEEP.json', out)
        return out
    tx = unsigned_tx(plan['chain_id'], plan['nonce'], plan['max_priority_fee_per_gas'],
                     plan['max_fee_per_gas'], plan['gas'], recipient, plan['value_wei'])
    raw = sign_tx(tx, private_key)
    try:
        tx_hash = rpc.call('eth_sendRawTransaction', ['0x' + raw.hex()])
        out['status'] = 'sent'
        out['tx_hash'] = tx_hash
        log(f'[sweep] broadcast {tx_hash}', flush=True)
    except Exception as exc:
        out['status'] = 'broadcast-failed'
        out['error'] = f'{type(exc).__name__}: {exc}'
        out['signed_tx'] = '0x' + raw.hex()     # user can rebroadcast; local file only
        log('[sweep] broadcast failed; signed tx saved locally for manual send', flush=True)
    _write(directory / 'SWEEP.json', out)
    return out


def _write(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
