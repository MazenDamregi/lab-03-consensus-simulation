"""
Test suite for Lab 03 — Consensus: PoW, PoS and gossip networking.
42 tests covering ledger, fork choice, PoW, PoS and gossip.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import statistics
import time
from typing import List

import pytest

from consensus.chain import (
    MAX, GENESIS_TARGET, GENESIS_HASH,
    Transaction, Block, BlockHeader, BlockTree, Ledger,
    compute_merkle_root, target_to_difficulty, difficulty_to_target,
)
from consensus.pow import retarget, mine_block, simulate_mining, interval_statistics
from consensus.pos import (
    BeaconState, Checkpoint, Attestation,
    run_scenario_1, run_scenario_2, run_scenario_3,
    compute_loss_table, INITIAL_BALANCE,
)
from consensus.network import Node, GossipNetwork, BlockMessage, TxMessage, run_gossip_demo


# ===================================================================
# Ledger tests
# ===================================================================

class TestTransaction:
    def test_tx_hash_deterministic(self):
        tx = Transaction("alice", "bob", 10.0, 0)
        assert tx.tx_hash() == tx.tx_hash()

    def test_tx_hash_differs(self):
        tx1 = Transaction("alice", "bob", 10.0, 0)
        tx2 = Transaction("alice", "bob", 10.0, 1)
        assert tx1.tx_hash() != tx2.tx_hash()


class TestLedger:
    def test_credit(self):
        ld = Ledger()
        ld.credit("alice", 100.0)
        assert ld.balances["alice"] == 100.0

    def test_valid_transaction(self):
        ld = Ledger()
        ld.credit("alice", 100.0)
        tx = Transaction("alice", "bob", 50.0, 0)
        ld.apply_transaction(tx)
        assert ld.balances["alice"] == 50.0
        assert ld.balances["bob"] == 50.0

    def test_bad_nonce_rejected(self):
        ld = Ledger()
        ld.credit("alice", 100.0)
        tx = Transaction("alice", "bob", 10.0, 1)  # nonce should be 0
        with pytest.raises(ValueError, match="bad nonce"):
            ld.apply_transaction(tx)

    def test_repeated_nonce_rejected(self):
        ld = Ledger()
        ld.credit("alice", 100.0)
        tx1 = Transaction("alice", "bob", 10.0, 0)
        ld.apply_transaction(tx1)
        tx2 = Transaction("alice", "bob", 10.0, 0)  # same nonce
        with pytest.raises(ValueError, match="bad nonce"):
            ld.apply_transaction(tx2)

    def test_insufficient_balance_rejected(self):
        ld = Ledger()
        ld.credit("alice", 10.0)
        tx = Transaction("alice", "bob", 50.0, 0)
        with pytest.raises(ValueError, match="insufficient balance"):
            ld.apply_transaction(tx)

    def test_sequential_nonces(self):
        ld = Ledger()
        ld.credit("alice", 100.0)
        for i in range(5):
            tx = Transaction("alice", "bob", 1.0, i)
            ld.apply_transaction(tx)
        assert ld.nonces["alice"] == 5
        assert ld.balances["alice"] == 95.0


# ===================================================================
# Block tree / fork choice tests
# ===================================================================

def _make_block(height, prev_hash, target=MAX, txs=None, nonce_start=0):
    """Helper: mine a trivial block."""
    txs = txs or []
    merkle = compute_merkle_root(txs)
    for nonce in range(nonce_start, nonce_start + 10_000_000):
        header = BlockHeader(height, prev_hash, merkle, time.time(), target, nonce)
        bh = header.block_hash()
        if int(bh, 16) <= target:
            return Block(header=header, transactions=txs)
    raise RuntimeError("could not mine block")


class TestBlockTree:
    def test_add_genesis_child(self):
        tree = BlockTree()
        b1 = _make_block(1, GENESIS_HASH)
        assert tree.add_block(b1) is True
        assert tree.tip_height == 1

    def test_heaviest_chain(self):
        tree = BlockTree()
        b1 = _make_block(1, GENESIS_HASH)
        tree.add_block(b1)
        b2 = _make_block(2, b1.block_hash())
        tree.add_block(b2)
        assert tree.tip_height == 2

    def test_retains_losing_branch(self):
        tree = BlockTree()
        b1 = _make_block(1, GENESIS_HASH, nonce_start=0)
        tree.add_block(b1)
        # Fork: another block at height 1
        b1b = _make_block(1, GENESIS_HASH, nonce_start=1000000)
        tree.add_block(b1b)
        # Both should be in the tree
        assert b1.block_hash() in tree.blocks
        assert b1b.block_hash() in tree.blocks

    def test_reorg_on_heavier_chain(self):
        tree = BlockTree()
        b1 = _make_block(1, GENESIS_HASH, nonce_start=0)
        tree.add_block(b1)
        b2 = _make_block(2, b1.block_hash())
        tree.add_block(b2)
        old_tip = tree.tip_hash

        # Create a competing chain of length 3
        b1b = _make_block(1, GENESIS_HASH, nonce_start=5000000)
        tree.add_block(b1b)
        b2b = _make_block(2, b1b.block_hash())
        tree.add_block(b2b)
        b3b = _make_block(3, b2b.block_hash())
        tree.add_block(b3b)

        assert tree.tip_height == 3
        assert tree.tip_hash != old_tip

    def test_duplicate_block_ignored(self):
        tree = BlockTree()
        b1 = _make_block(1, GENESIS_HASH)
        tree.add_block(b1)
        # Same block again
        assert tree.add_block(b1) is False


# ===================================================================
# PoW tests
# ===================================================================

class TestRetarget:
    def test_doubles(self):
        assert retarget(1000, 300, 600) == 2000

    def test_halves(self):
        assert retarget(1000, 1200, 600) == 500

    def test_clamp_up(self):
        # actual << expected → wants to increase a lot, clamped to 4×
        assert retarget(1000, 6, 600) == 4000

    def test_clamp_down(self):
        # actual >> expected → wants to decrease a lot, clamped to /4
        assert retarget(1000, 60000, 600) == 250

    def test_floor_at_one(self):
        # Even extreme lowering can't go below 1
        assert retarget(1, 60000, 600) >= 1.0


class TestMining:
    def test_mine_block_valid_hash(self):
        target = GENESIS_TARGET
        result = mine_block(GENESIS_HASH, 1, target)
        assert result is not None
        block, hashes = result
        assert int(block.block_hash(), 16) <= target

    def test_mine_block_correct_height(self):
        result = mine_block(GENESIS_HASH, 1, GENESIS_TARGET)
        assert result is not None
        block, _ = result
        assert block.height == 1

    def test_mine_chain(self):
        prev = GENESIS_HASH
        for h in range(1, 4):
            result = mine_block(prev, h, GENESIS_TARGET)
            assert result is not None
            block, _ = result
            prev = block.block_hash()


class TestIntervalStatistics:
    def test_statistics_basic(self):
        intervals = [1.0, 2.0, 3.0, 4.0, 5.0]
        stats = interval_statistics(intervals)
        assert abs(stats["mean"] - 3.0) < 0.01
        assert abs(stats["median"] - 3.0) < 0.01

    def test_statistics_empty(self):
        assert interval_statistics([]) == {}

    def test_simulate_mining_runs(self):
        chain, stats = simulate_mining(blocks=5, workers=1, target_seconds=0.1)
        assert len(chain) == 5
        assert "mean" in stats


# ===================================================================
# PoS tests
# ===================================================================

class TestCasperJustification:
    def test_full_participation_justifies(self):
        state = BeaconState(validator_count=9)
        target = Checkpoint(1, state._epoch_root(1))
        atts = [
            Attestation(v, state.genesis, target) for v in range(9)
        ]
        r = state.process_epoch(1, atts)
        assert r["justified"] is not None

    def test_six_of_nine_does_not_justify(self):
        """Strictly greater than 2/3 required: 6/9 == 2/3, not enough."""
        state = BeaconState(validator_count=9)
        target = Checkpoint(1, state._epoch_root(1))
        atts = [
            Attestation(v, state.genesis, target) for v in range(6)
        ]
        r = state.process_epoch(1, atts)
        assert r["justified"] is None

    def test_seven_of_nine_justifies(self):
        """7/9 > 2/3, enough."""
        state = BeaconState(validator_count=9)
        target = Checkpoint(1, state._epoch_root(1))
        atts = [
            Attestation(v, state.genesis, target) for v in range(7)
        ]
        r = state.process_epoch(1, atts)
        assert r["justified"] is not None

    def test_scenario_1_finalises(self):
        state = BeaconState(validator_count=64)
        results = run_scenario_1(state)
        # Epoch 1 justifies
        assert results[0]["justified"] is not None
        # Epoch 2 justifies and finalises epoch 1
        assert results[1]["justified"] is not None
        assert results[1]["finalized"] is not None
        # Epoch 3 finalises epoch 2
        assert results[2]["finalized"] is not None


class TestSlashing:
    def test_double_vote_detected(self):
        state = BeaconState()
        cp1 = Checkpoint(1, "root_a")
        cp2 = Checkpoint(1, "root_b")
        a1 = Attestation(0, state.genesis, cp1)
        a2 = Attestation(0, state.genesis, cp2)
        assert state.detect_double_vote(a1, a2) is True

    def test_surround_vote_detected(self):
        state = BeaconState()
        # att1 source=0, target=3 surrounds att2 source=1, target=2
        a1 = Attestation(0, Checkpoint(0, "r0"), Checkpoint(3, "r3"))
        a2 = Attestation(0, Checkpoint(1, "r1"), Checkpoint(2, "r2"))
        assert state.detect_surround_vote(a1, a2) is True

    def test_lone_equivocator_loss(self):
        state = BeaconState(validator_count=64)
        bal, loss = run_scenario_2(state)
        # Loss should be about 2.41 ETH
        assert 2.0 < loss < 3.0
        assert 29.0 < bal < 30.5

    def test_twenty_offenders_loss(self):
        state = BeaconState(validator_count=64)
        bal, avg_loss = run_scenario_3(state, 20)
        # Loss should be about 29.43 ETH each
        assert avg_loss > 25.0

    def test_loss_table(self):
        table = compute_loss_table(64, [1, 5, 10, 20, 30])
        assert len(table) == 5
        # Loss should increase with more offenders
        losses = [l for _, l in table]
        assert losses == sorted(losses)
        # 1 offender: ~2.41
        assert 2.0 <= table[0][1] <= 3.0
        # 30 offenders: 32.00
        assert table[4][1] == 32.0

    def test_thirty_offenders_max_loss(self):
        """30 of 64 → loss saturates at the full 32 ETH balance."""
        table = compute_loss_table(64, [30])
        assert table[0][1] == 32.0


class TestInactivityLeak:
    def test_no_leak_during_grace_period(self):
        state = BeaconState(validator_count=10)
        state.epochs_since_finality = 3  # within grace period
        penalties = state.apply_inactivity_leak(5, participating_validators=set())
        assert len(penalties) == 0

    def test_leak_after_grace_period(self):
        state = BeaconState(validator_count=10)
        state.epochs_since_finality = 5  # past grace period
        penalties = state.apply_inactivity_leak(10, participating_validators={0, 1, 2})
        # Only non-participants get penalised
        assert 0 not in penalties
        assert 1 not in penalties
        assert 2 not in penalties
        assert len(penalties) == 7  # validators 3-9

    def test_leak_spares_participants(self):
        state = BeaconState(validator_count=5)
        state.epochs_since_finality = 10
        all_validators = set(range(5))
        penalties = state.apply_inactivity_leak(15, participating_validators=all_validators)
        assert len(penalties) == 0


# ===================================================================
# Gossip network tests
# ===================================================================

class TestNode:
    def test_receive_block(self):
        node = Node("n0")
        b = _make_block(1, GENESIS_HASH)
        msg = BlockMessage(block=b, sender_id="n1")
        assert node.receive_block(msg) is True
        assert node.tree.tip_height == 1

    def test_deduplication(self):
        node = Node("n0")
        b = _make_block(1, GENESIS_HASH)
        msg = BlockMessage(block=b, sender_id="n1")
        node.receive_block(msg)
        # Same block again
        assert node.receive_block(msg) is False


class TestGossipNetwork:
    @pytest.mark.asyncio
    async def test_connected_converges(self):
        net = GossipNetwork(num_nodes=4, seed=42)
        await net.run_phase(5)
        # All nodes should have the same tip
        heights = net.heights()
        assert len(heights) <= 2  # may differ by at most 1 due to propagation delay

    @pytest.mark.asyncio
    async def test_partition_creates_fork(self):
        net = GossipNetwork(num_nodes=4, seed=42)
        await net.run_phase(3)
        net.partition(["node0", "node1"], ["node2", "node3"])
        await net.run_phase(5)
        # Should have at least 2 distinct tips
        tips = net.distinct_tips()
        assert tips >= 2

    @pytest.mark.asyncio
    async def test_heal_reconciles(self):
        net = GossipNetwork(num_nodes=4, seed=42)
        await net.run_phase(3)
        net.partition(["node0", "node1"], ["node2", "node3"])
        await net.run_phase(5)
        net.heal()
        # Share blocks after healing
        for node in net.nodes:
            chain = node.tree.get_chain()
            for block in chain:
                for peer in net.nodes:
                    if peer.node_id != node.node_id:
                        peer.receive_block(BlockMessage(block=block, sender_id=node.node_id))
        await net.run_phase(3)
        # Should be closer to convergence
        assert net.distinct_tips() <= 2

    @pytest.mark.asyncio
    async def test_no_cross_partition_messages(self):
        net = GossipNetwork(num_nodes=4, seed=42)
        net.partition(["node0", "node1"], ["node2", "node3"])
        # node0 mines a block
        b = net.nodes[0].mine_block_instant()
        assert b is not None
        # node2 should NOT have it
        assert b.block_hash() not in net.nodes[2].seen_blocks

    @pytest.mark.asyncio
    async def test_mempool_prune_after_block(self):
        node = Node("n0")
        node.tree = BlockTree(initial_balances={"alice": 100.0})
        tx = Transaction("alice", "bob", 10.0, 0)
        node.receive_transaction(TxMessage(transaction=tx, sender_id="n1"))
        assert len(node.mempool) == 1
        # Mine a block including that transaction
        b = _make_block(1, GENESIS_HASH, txs=[tx])
        # Need the tree to accept it
        node2_tree = BlockTree(initial_balances={"alice": 100.0})
        node2_tree.add_block(b)
        # Simulate: add the block to our node
        node.tree = node2_tree
        node._prune_mempool()
        assert len(node.mempool) == 0
