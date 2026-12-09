"""
Shared ledger: transactions, blocks, account state, and a block tree with
heaviest-chain fork choice.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX = (1 << 256) - 1          # 2^256 - 1
GENESIS_TARGET = MAX >> 16    # ~65 536 expected hashes per block


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Transaction:
    sender: str
    recipient: str
    amount: float
    nonce: int
    fee: float = 0.0

    def tx_hash(self) -> str:
        payload = f"{self.sender}:{self.recipient}:{self.amount}:{self.nonce}:{self.fee}"
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class BlockHeader:
    height: int
    prev_hash: str
    merkle_root: str
    timestamp: float
    target: int
    nonce: int = 0

    def header_bytes(self) -> bytes:
        payload = (
            f"{self.height}:{self.prev_hash}:{self.merkle_root}:"
            f"{self.timestamp}:{self.target}:{self.nonce}"
        )
        return payload.encode()

    def block_hash(self) -> str:
        return hashlib.sha256(hashlib.sha256(self.header_bytes()).digest()).hexdigest()


@dataclass
class Block:
    header: BlockHeader
    transactions: List[Transaction] = field(default_factory=list)

    @property
    def height(self) -> int:
        return self.header.height

    @property
    def prev_hash(self) -> str:
        return self.header.prev_hash

    @property
    def timestamp(self) -> float:
        return self.header.timestamp

    @property
    def target(self) -> int:
        return self.header.target

    def block_hash(self) -> str:
        return self.header.block_hash()

    def difficulty(self) -> float:
        return GENESIS_TARGET / self.target if self.target > 0 else float("inf")


def compute_merkle_root(txs: List[Transaction]) -> str:
    if not txs:
        return hashlib.sha256(b"").hexdigest()
    hashes = [tx.tx_hash() for tx in txs]
    while len(hashes) > 1:
        if len(hashes) % 2 == 1:
            hashes.append(hashes[-1])
        new = []
        for i in range(0, len(hashes), 2):
            combined = hashes[i] + hashes[i + 1]
            new.append(hashlib.sha256(combined.encode()).hexdigest())
        hashes = new
    return hashes[0]


# ---------------------------------------------------------------------------
# Account-based ledger
# ---------------------------------------------------------------------------

class Ledger:
    """Account state with balance and sequential-nonce validation."""

    def __init__(self) -> None:
        self.balances: Dict[str, float] = {}
        self.nonces: Dict[str, int] = {}

    def copy(self) -> "Ledger":
        ld = Ledger()
        ld.balances = dict(self.balances)
        ld.nonces = dict(self.nonces)
        return ld

    def credit(self, addr: str, amount: float) -> None:
        self.balances[addr] = self.balances.get(addr, 0.0) + amount

    def apply_transaction(self, tx: Transaction) -> None:
        bal = self.balances.get(tx.sender, 0.0)
        expected_nonce = self.nonces.get(tx.sender, 0)
        if tx.nonce != expected_nonce:
            raise ValueError(
                f"bad nonce: expected {expected_nonce}, got {tx.nonce}"
            )
        total = tx.amount + tx.fee
        if total > bal:
            raise ValueError(
                f"insufficient balance: need {total}, have {bal}"
            )
        self.balances[tx.sender] = bal - total
        self.balances[tx.recipient] = self.balances.get(tx.recipient, 0.0) + tx.amount
        self.nonces[tx.sender] = expected_nonce + 1

    def validate_transaction(self, tx: Transaction) -> bool:
        try:
            copy = self.copy()
            copy.apply_transaction(tx)
            return True
        except ValueError:
            return False


# ---------------------------------------------------------------------------
# Block tree with heaviest-chain fork choice
# ---------------------------------------------------------------------------

GENESIS_HASH = "0" * 64


class BlockTree:
    """
    Maintains the full tree of blocks (retaining losing branches).
    Fork choice follows the heaviest (most cumulative work) chain.
    """

    def __init__(self, initial_balances: Optional[Dict[str, float]] = None) -> None:
        self.blocks: Dict[str, Block] = {}          # hash → Block
        self.children: Dict[str, List[str]] = {}     # hash → [child hashes]
        self.tip_hash: str = GENESIS_HASH
        self.tip_height: int = 0
        self.cumulative_work: Dict[str, float] = {GENESIS_HASH: 0.0}

        # Ledger states at each block hash
        genesis_ledger = Ledger()
        if initial_balances:
            for addr, bal in initial_balances.items():
                genesis_ledger.credit(addr, bal)
        self.ledger_at: Dict[str, Ledger] = {GENESIS_HASH: genesis_ledger}

        # Reorg tracking
        self.reorg_depths: List[int] = []

    def _work_of(self, block: Block) -> float:
        return block.difficulty()

    def add_block(self, block: Block) -> bool:
        """
        Add a block to the tree. Returns True if the tip changed (i.e.
        the new block is on the heaviest chain).
        """
        bh = block.block_hash()
        if bh in self.blocks:
            return False

        parent_hash = block.prev_hash
        if parent_hash != GENESIS_HASH and parent_hash not in self.blocks:
            return False

        # Validate block hash against target
        hash_int = int(bh, 16)
        if hash_int > block.target:
            return False

        # Apply transactions to get the new ledger state
        parent_ledger = self.ledger_at.get(parent_hash)
        if parent_ledger is None:
            return False
        new_ledger = parent_ledger.copy()
        for tx in block.transactions:
            try:
                new_ledger.apply_transaction(tx)
            except ValueError:
                return False

        # Store the block
        self.blocks[bh] = block
        self.ledger_at[bh] = new_ledger
        self.children.setdefault(parent_hash, []).append(bh)

        # Cumulative work
        parent_work = self.cumulative_work.get(parent_hash, 0.0)
        self.cumulative_work[bh] = parent_work + self._work_of(block)

        # Fork choice: does this become the new tip?
        old_tip = self.tip_hash
        if self.cumulative_work[bh] > self.cumulative_work.get(old_tip, 0.0):
            # Check for reorg
            if old_tip != GENESIS_HASH and old_tip != parent_hash:
                # Find common ancestor
                old_chain = self._chain_to_genesis(old_tip)
                new_chain = self._chain_to_genesis(bh)
                old_set = set(old_chain)
                depth = 0
                for h in new_chain:
                    if h in old_set:
                        break
                # Count blocks reverted from old tip
                for h in old_chain:
                    if h in set(new_chain):
                        break
                    depth += 1
                if depth > 0:
                    self.reorg_depths.append(depth)

            self.tip_hash = bh
            self.tip_height = block.height
            return True

        return False

    def _chain_to_genesis(self, block_hash: str) -> List[str]:
        """Return list of hashes from block_hash back to genesis."""
        chain = []
        h = block_hash
        while h != GENESIS_HASH and h in self.blocks:
            chain.append(h)
            h = self.blocks[h].prev_hash
        chain.append(GENESIS_HASH)
        return chain

    def get_chain(self) -> List[Block]:
        """Return the canonical chain as a list of blocks (genesis-first)."""
        hashes = self._chain_to_genesis(self.tip_hash)
        hashes.reverse()
        return [self.blocks[h] for h in hashes if h in self.blocks]

    @property
    def tip(self) -> Optional[Block]:
        if self.tip_hash == GENESIS_HASH:
            return None
        return self.blocks.get(self.tip_hash)

    @property
    def ledger(self) -> Ledger:
        return self.ledger_at[self.tip_hash]


# ---------------------------------------------------------------------------
# Utility: target ↔ difficulty
# ---------------------------------------------------------------------------

def target_to_difficulty(target: int) -> float:
    if target <= 0:
        return float("inf")
    return GENESIS_TARGET / target


def difficulty_to_target(difficulty: float) -> int:
    if difficulty <= 0:
        return GENESIS_TARGET
    return int(GENESIS_TARGET / difficulty)
