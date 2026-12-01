"""Sweep/signing tests. Uses only throwaway/public test keys; never real secrets.
Signing is cross-checked against eth-account when it is installed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sweeper
from coincurve import PrivateKey

# A well-known PUBLIC test key (hardhat account #0). No real funds.
TEST_KEY = bytes.fromhex('ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80')
TEST_ADDR = bytes.fromhex('f39fd6e51aad88f6f4ce6ab8827279cfffb92266')


class FakeRpc:
    def __init__(self, **values):
        self.values = values
        self.sent = []

    def call(self, method, params):
        if method == 'eth_sendRawTransaction':
            self.sent.append(params[0])
            return '0x' + 'ab' * 32
        if method == 'eth_getBlockByNumber':
            return {'baseFeePerGas': hex(self.values['base_fee'])}
        raise sweeper.RpcError(method)

    def hex_int(self, method, params):
        return {'eth_chainId': 1, 'eth_getTransactionCount': self.values['nonce'],
                'eth_getBalance': self.values['balance'],
                'eth_maxPriorityFeePerGas': self.values['priority']}[method]


class SweeperTests(unittest.TestCase):
    def test_address_and_checksum(self):
        derived = sweeper.address_of(PrivateKey(TEST_KEY).public_key.format(False))
        self.assertEqual(derived, TEST_ADDR)
        self.assertEqual(sweeper.to_checksum(TEST_ADDR),
                         '0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266')

    def test_rlp_matches_reference(self):
        self.assertEqual(sweeper.rlp_encode(0), b'\x80')
        self.assertEqual(sweeper.rlp_encode(b''), b'\x80')
        self.assertEqual(sweeper.rlp_encode(1024), b'\x82\x04\x00')
        self.assertEqual(sweeper.rlp_encode([]), b'\xc0')
        self.assertEqual(sweeper.rlp_encode(b'dog'), b'\x83dog')

    def test_signed_tx_matches_eth_account(self):
        try:
            from eth_account import Account
        except ImportError:
            self.skipTest('eth-account not installed')
        tx = sweeper.unsigned_tx(1, 7, 2_000_000_000, 50_000_000_000,
                                 21000, TEST_ADDR, 123_456_789)
        raw = sweeper.sign_tx(tx, TEST_KEY)
        reference = Account.sign_transaction(
            {'type': 2, 'chainId': 1, 'nonce': 7, 'maxPriorityFeePerGas': 2_000_000_000,
             'maxFeePerGas': 50_000_000_000, 'gas': 21000,
             'to': sweeper.to_checksum(TEST_ADDR), 'value': 123_456_789, 'data': b'',
             'accessList': []}, TEST_KEY)
        # Byte-identical signed tx (incl. signature) to eth-account is the proof.
        self.assertEqual(raw, bytes(reference.raw_transaction))

    def test_plan_leaves_nothing_and_covers_fee(self):
        rpc = FakeRpc(base_fee=100_000_000_000, priority=1_000_000_000,
                      nonce=3, balance=5 * 10**16)
        plan = sweeper.plan_sweep(rpc, TEST_ADDR, TEST_ADDR)
        self.assertEqual(plan['max_fee_per_gas'], 100_000_000_000 * 2 + 1_000_000_000)
        self.assertEqual(plan['value_wei'],
                         5 * 10**16 - 21000 * plan['max_fee_per_gas'])
        self.assertNotIn('error', plan)

    def test_plan_flags_insufficient_balance(self):
        rpc = FakeRpc(base_fee=100_000_000_000, priority=1_000_000_000, nonce=0, balance=1)
        self.assertIn('error', sweeper.plan_sweep(rpc, TEST_ADDR, TEST_ADDR))

    def test_sweep_refuses_on_address_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {'path': "m/44'/60'/0'/0/0", 'target_address': '0x' + '11' * 20,
                   'sweep_to': '0x' + '22' * 20, 'rpc_url': 'http://node.invalid'}
            out = sweeper.sweep('public test mnemonic', cfg, d, rpc_url=cfg['rpc_url'],
                                log=lambda *a, **k: None)
            self.assertIn('does not match', out['error'])
            self.assertEqual((Path(d) / 'SWEEP.json').stat().st_mode & 0o777, 0o600)

    def test_unsigned_only_without_rpc(self):
        with tempfile.TemporaryDirectory() as d:
            key, cfg = self._fixture_cfg(sweep_to='0x' + '22' * 20)
            out = sweeper.sweep(self.MNEMONIC, cfg, d, rpc_url=None, log=lambda *a, **k: None)
            self.assertEqual(out['status'], 'unsigned-only')
            self.assertEqual(out['sweep_to'], sweeper.to_checksum(bytes([0x22] * 20)))

    def test_default_send_broadcasts_full_balance(self):
        with tempfile.TemporaryDirectory() as d:
            key, cfg = self._fixture_cfg(sweep_to='0x' + '22' * 20)
            rpc = FakeRpc(base_fee=20_000_000_000, priority=1_000_000_000,
                          nonce=0, balance=10**18)
            import unittest.mock as mock
            with mock.patch.object(sweeper, 'Rpc', return_value=rpc):
                out = sweeper.sweep(self.MNEMONIC, cfg, d, rpc_url='http://node',
                                    log=lambda *a, **k: None)
            self.assertEqual(out['status'], 'sent')
            self.assertEqual(len(rpc.sent), 1)
            self.assertTrue(rpc.sent[0].startswith('0x02'))
            self.assertGreater(out['value_wei'], 0)

    def test_broadcast_failure_keeps_signed_tx_local(self):
        with tempfile.TemporaryDirectory() as d:
            key, cfg = self._fixture_cfg(sweep_to='0x' + '22' * 20)
            rpc = FakeRpc(base_fee=20_000_000_000, priority=1_000_000_000, nonce=0, balance=10**18)
            rpc.call = self._raise_on_send(rpc)
            import unittest.mock as mock
            with mock.patch.object(sweeper, 'Rpc', return_value=rpc):
                out = sweeper.sweep(self.MNEMONIC, cfg, d, rpc_url='http://node', log=lambda *a, **k: None)
            self.assertEqual(out['status'], 'broadcast-failed')
            self.assertTrue(out['signed_tx'].startswith('0x02'))
            saved = json.loads((Path(d) / 'SWEEP.json').read_text())
            self.assertEqual(saved['signed_tx'], out['signed_tx'])

    def _raise_on_send(self, rpc):
        original = rpc.call
        def call(method, params):
            if method == 'eth_sendRawTransaction':
                raise sweeper.RpcError('rate limited')
            return original(method, params)
        return call

    MNEMONIC = ('test test test test test test test test test test test junk')

    def _fixture_cfg(self, sweep_to):
        key = sweeper.derive_private_key(self.MNEMONIC, "m/44'/60'/0'/0/0")
        addr = sweeper.address_of(PrivateKey(key).public_key.format(False))
        cfg = {'path': "m/44'/60'/0'/0/0", 'target_address': '0x' + addr.hex(),
               'sweep_to': sweep_to, 'rpc_url': 'http://node'}
        return key, cfg


if __name__ == '__main__':
    unittest.main(verbosity=2)
