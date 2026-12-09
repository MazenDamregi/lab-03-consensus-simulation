"""
Part C — Gossip networking: asynchronous nodes with mempool, deduplication,
block relay, partition support, and post-heal reconciliation.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from consensus.chain import (
    Block, BlockHeader, BlockTree, Transaction,
    compute_merkle_root, GENESIS_HASH, GENESIS_TARGET, MAX,
)


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

@dataclass
class BlockMessage:
    block: Block
    sender_id: str


@dataclass
class TxMessage:
    transaction: Transaction
    sender_id: str


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class Node:
    """
    A gossip-network node with mempool, block tree, and deduplication.
    """

    def __init__(self, node_id: str, is_miner: bool = True):
        self.node_id = node_id
        self.is_miner = is_miner
        self.tree = BlockTree()
        self.mempool: List[Transaction] = []
        self.seen_blocks: Set[str] = set()
        self.seen_txs: Set[str] = set()
        self.peers: List["Node"] = []
        self.partitioned_from: Set[str] = set()
        self.mining = False
        self._inbox: asyncio.Queue = asyncio.Queue()

    def add_peer(self, peer: "Node") -> None:
        if peer not in self.peers and peer.node_id != self.node_id:
            self.peers.append(peer)

    def can_reach(self, peer: "Node") -> bool:
        return peer.node_id not in self.partitioned_from

    def receive_block(self, msg: BlockMessage) -> bool:
        """Process a received block. Returns True if accepted."""
        bh = msg.block.block_hash()
        if bh in self.seen_blocks:
            return False
        self.seen_blocks.add(bh)

        tip_changed = self.tree.add_block(msg.block)

        if tip_changed:
            # Prune mempool: remove txs that are now in the chain
            self._prune_mempool()

        return True

    def receive_transaction(self, msg: TxMessage) -> bool:
        """Process a received transaction. Returns True if accepted."""
        tx_hash = msg.transaction.tx_hash()
        if tx_hash in self.seen_txs:
            return False
        self.seen_txs.add(tx_hash)

        # Validate against current ledger
        if self.tree.ledger.validate_transaction(msg.transaction):
            self.mempool.append(msg.transaction)
            return True
        return False

    def _prune_mempool(self) -> None:
        """Remove transactions that are already in the canonical chain."""
        chain_tx_hashes = set()
        for block in self.tree.get_chain():
            for tx in block.transactions:
                chain_tx_hashes.add(tx.tx_hash())
        self.mempool = [
            tx for tx in self.mempool if tx.tx_hash() not in chain_tx_hashes
        ]

    async def relay_block(self, block: Block, latency: float = 0.01) -> None:
        """Relay a block to all reachable peers."""
        msg = BlockMessage(block=block, sender_id=self.node_id)
        for peer in self.peers:
            if self.can_reach(peer):
                await asyncio.sleep(latency * random.random())
                peer.receive_block(msg)
                # Peer relays onward
                await peer.relay_block_onward(block, self.node_id, latency)

    async def relay_block_onward(
        self, block: Block, from_id: str, latency: float = 0.01
    ) -> None:
        """Relay a block received from another node to other peers."""
        for peer in self.peers:
            if peer.node_id != from_id and self.can_reach(peer):
                await asyncio.sleep(latency * random.random())
                peer.receive_block(BlockMessage(block=block, sender_id=self.node_id))

    def mine_block_instant(self, target: Optional[int] = None) -> Optional[Block]:
        """
        Mine a block with minimal work (for simulation — not real PoW).
        Uses a simple nonce search at difficulty 1.
        """
        if target is None:
            target = MAX  # trivial target for simulation

        prev_hash = self.tree.tip_hash
        height = self.tree.tip_height + 1
        txs = list(self.mempool[:10])  # up to 10 txs
        merkle = compute_merkle_root(txs)
        ts = time.time()

        for nonce in range(1_000_000):
            header = BlockHeader(
                height=height,
                prev_hash=prev_hash,
                merkle_root=merkle,
                timestamp=ts,
                target=target,
                nonce=nonce,
            )
            bh = header.block_hash()
            if int(bh, 16) <= target:
                block = Block(header=header, transactions=txs)
                self.receive_block(BlockMessage(block=block, sender_id=self.node_id))
                return block

        return None


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class GossipNetwork:
    """
    Manages a set of nodes in a ring + random edges topology.
    Supports partition and heal.
    """

    def __init__(
        self,
        num_nodes: int = 8,
        seed: int = 42,
        mean_block_time: float = 0.1,
    ):
        self.rng = random.Random(seed)
        self.mean_block_time = mean_block_time
        self.nodes: List[Node] = [
            Node(f"node{i}", is_miner=True) for i in range(num_nodes)
        ]

        # Ring topology
        for i in range(num_nodes):
            self.nodes[i].add_peer(self.nodes[(i + 1) % num_nodes])
            self.nodes[(i + 1) % num_nodes].add_peer(self.nodes[i])

        # Random extra edges
        num_extra = max(1, num_nodes // 2)
        for _ in range(num_extra):
            a = self.rng.randint(0, num_nodes - 1)
            b = self.rng.randint(0, num_nodes - 1)
            if a != b:
                self.nodes[a].add_peer(self.nodes[b])
                self.nodes[b].add_peer(self.nodes[a])

    def partition(self, group_a: List[str], group_b: List[str]) -> None:
        """Partition the network: nodes in group_a cannot reach group_b and vice versa."""
        for node in self.nodes:
            if node.node_id in group_a:
                node.partitioned_from = set(group_b)
            elif node.node_id in group_b:
                node.partitioned_from = set(group_a)

    def heal(self) -> None:
        """Remove all partitions."""
        for node in self.nodes:
            node.partitioned_from = set()

    async def run_phase(
        self,
        duration_blocks: int = 10,
        miners: Optional[List[str]] = None,
    ) -> None:
        """
        Run a phase: each miner mines blocks with random delays.
        """
        target = MAX  # trivial difficulty for simulation

        miner_nodes = [
            n for n in self.nodes
            if miners is None or n.node_id in miners
        ]

        blocks_mined = 0
        while blocks_mined < duration_blocks:
            # Pick a random miner
            miner = self.rng.choice(miner_nodes)
            block = miner.mine_block_instant(target)
            if block:
                await miner.relay_block(block, latency=0.001)
                blocks_mined += 1
            await asyncio.sleep(0.001)

    def get_tips(self) -> Dict[str, Tuple[str, int]]:
        """Return each node's tip hash and height."""
        return {
            n.node_id: (n.tree.tip_hash, n.tree.tip_height)
            for n in self.nodes
        }

    def distinct_tips(self) -> int:
        tips = set()
        for n in self.nodes:
            tips.add(n.tree.tip_hash)
        return len(tips)

    def heights(self) -> List[int]:
        return sorted(set(n.tree.tip_height for n in self.nodes))

    def converged(self) -> bool:
        return self.distinct_tips() == 1

    def all_reorg_depths(self) -> Dict[str, List[int]]:
        return {n.node_id: list(n.tree.reorg_depths) for n in self.nodes}


# ---------------------------------------------------------------------------
# Full demo runner
# ---------------------------------------------------------------------------

async def run_gossip_demo(
    num_nodes: int = 8,
    seed: int = 42,
    mean_block_time: float = 0.05,
    blocks_per_phase: int = 10,
) -> dict:
    """Run the three-phase gossip demo: connected → partitioned → healed."""
    net = GossipNetwork(num_nodes=num_nodes, seed=seed, mean_block_time=mean_block_time)

    # Phase 1: Connected
    all_miners = [n.node_id for n in net.nodes]
    await net.run_phase(blocks_per_phase, miners=all_miners)
    phase1 = {
        "tips": net.distinct_tips(),
        "heights": net.heights(),
        "converged": net.converged(),
    }

    # Phase 2: Partitioned
    half = num_nodes // 2
    group_a = [f"node{i}" for i in range(half)]
    group_b = [f"node{i}" for i in range(half, num_nodes)]
    net.partition(group_a, group_b)
    await net.run_phase(blocks_per_phase, miners=all_miners)
    phase2 = {
        "tips": net.distinct_tips(),
        "heights": net.heights(),
        "converged": net.converged(),
    }

    # Phase 3: Heal
    net.heal()
    # Sync: each node shares its tip with all peers
    for node in net.nodes:
        chain = node.tree.get_chain()
        for block in chain:
            for peer in node.peers:
                if node.can_reach(peer):
                    peer.receive_block(BlockMessage(block=block, sender_id=node.node_id))

    await net.run_phase(blocks_per_phase, miners=all_miners)
    phase3 = {
        "tips": net.distinct_tips(),
        "heights": net.heights(),
        "converged": net.converged(),
        "reorg_depths": net.all_reorg_depths(),
    }

    return {"phase1": phase1, "phase2": phase2, "phase3": phase3, "network": net}
