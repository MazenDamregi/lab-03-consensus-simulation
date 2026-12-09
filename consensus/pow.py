"""
Part A — Proof of Work: header hashing, retarget, parallel mining,
interval statistics.
"""

from __future__ import annotations

import hashlib
import math
import multiprocessing
import os
import statistics
import time
from typing import Dict, List, Optional, Tuple

from consensus.chain import (
    MAX, GENESIS_TARGET, Block, BlockHeader, BlockTree,
    Transaction, compute_merkle_root, target_to_difficulty,
    difficulty_to_target, GENESIS_HASH,
)


# ---------------------------------------------------------------------------
# Difficulty retargeting
# ---------------------------------------------------------------------------

def retarget(
    current_difficulty: float,
    actual_seconds: float,
    expected_seconds: float,
) -> float:
    """
    Retarget difficulty. Negative-feedback loop with 4× clamp.

    new_difficulty = current_difficulty × (actual / expected)
    clamped to [current/4, current×4].
    """
    if expected_seconds <= 0:
        return current_difficulty
    ratio = actual_seconds / expected_seconds
    # Clamp ratio to [0.25, 4.0]
    ratio = max(0.25, min(4.0, ratio))
    new_diff = current_difficulty / ratio
    # Floor at difficulty 1
    new_diff = max(1.0, new_diff)
    return new_diff


# ---------------------------------------------------------------------------
# Mining (single-process)
# ---------------------------------------------------------------------------

def mine_block(
    prev_hash: str,
    height: int,
    target: int,
    transactions: Optional[List[Transaction]] = None,
    start_nonce: int = 0,
    stride: int = 1,
    stop_event: Optional[multiprocessing.Event] = None,
) -> Optional[Tuple[Block, int]]:
    """
    Mine a single block by brute-force nonce search.
    Returns (block, hashes_tried) or None if stopped.
    """
    txs = transactions or []
    merkle = compute_merkle_root(txs)
    ts = time.time()
    nonce = start_nonce
    hashes = 0

    while True:
        if stop_event is not None and hashes % 10000 == 0 and stop_event.is_set():
            return None

        header = BlockHeader(
            height=height,
            prev_hash=prev_hash,
            merkle_root=merkle,
            timestamp=ts,
            target=target,
            nonce=nonce,
        )
        bh = header.block_hash()
        hashes += 1
        if int(bh, 16) <= target:
            return Block(header=header, transactions=txs), hashes
        nonce += stride


def _worker(
    prev_hash: str,
    height: int,
    target: int,
    worker_id: int,
    num_workers: int,
    stop_event_flag,
    result_queue,
):
    """Worker for parallel mining."""
    txs: List[Transaction] = []
    merkle = compute_merkle_root(txs)
    ts = time.time()
    nonce = worker_id
    hashes = 0

    while True:
        if hashes % 5000 == 0 and stop_event_flag.is_set():
            return

        header = BlockHeader(
            height=height,
            prev_hash=prev_hash,
            merkle_root=merkle,
            timestamp=ts,
            target=target,
            nonce=nonce,
        )
        bh = header.block_hash()
        hashes += 1
        if int(bh, 16) <= target:
            result_queue.put((Block(header=header, transactions=txs), hashes))
            stop_event_flag.set()
            return
        nonce += num_workers


def mine_parallel(
    prev_hash: str,
    height: int,
    target: int,
    workers: int = 2,
    transactions: Optional[List[Transaction]] = None,
) -> Tuple[Block, int]:
    """
    Mine using multiple processes with strided nonce search and early
    termination.
    """
    if workers <= 1:
        result = mine_block(prev_hash, height, target, transactions)
        assert result is not None
        return result

    ctx = multiprocessing.get_context("spawn")
    stop_event = ctx.Event()
    result_queue = ctx.Queue()

    processes = []
    for i in range(workers):
        p = ctx.Process(
            target=_worker,
            args=(prev_hash, height, target, i, workers, stop_event, result_queue),
        )
        p.start()
        processes.append(p)

    block, hashes = result_queue.get(timeout=120)
    stop_event.set()

    for p in processes:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()

    return block, hashes


# ---------------------------------------------------------------------------
# Simulation with retargeting
# ---------------------------------------------------------------------------

def simulate_mining(
    blocks: int = 20,
    workers: int = 1,
    target_seconds: float = 0.5,
    retarget_window: int = 10,
    seed: Optional[int] = None,
) -> Tuple[List[Block], Dict]:
    """
    Mine *blocks* blocks with live retargeting every *retarget_window* blocks.
    Returns (chain, stats_dict).
    """
    chain: List[Block] = []
    intervals: List[float] = []
    prev_hash = GENESIS_HASH
    current_target = GENESIS_TARGET
    current_diff = 1.0
    difficulties: List[float] = [current_diff]

    prev_time = time.time()

    for h in range(1, blocks + 1):
        block, _ = mine_block(prev_hash, h, current_target, start_nonce=0, stride=1)
        now = time.time()
        interval = now - prev_time
        intervals.append(interval)
        prev_time = now

        chain.append(block)
        prev_hash = block.block_hash()

        # Retarget every window
        if h % retarget_window == 0 and h >= retarget_window:
            actual = sum(intervals[-retarget_window:])
            expected = retarget_window * target_seconds
            current_diff = retarget(current_diff, actual, expected)
            current_target = difficulty_to_target(current_diff)

        difficulties.append(current_diff)

    # Compute stats
    if intervals:
        mean_iv = statistics.mean(intervals)
        median_iv = statistics.median(intervals)
        stdev_iv = statistics.stdev(intervals) if len(intervals) > 1 else 0.0
        stats = {
            "mean": mean_iv,
            "median": median_iv,
            "stdev": stdev_iv,
            "median_over_mean": median_iv / mean_iv if mean_iv > 0 else 0,
            "stdev_over_mean": stdev_iv / mean_iv if mean_iv > 0 else 0,
            "intervals": intervals,
            "difficulties": difficulties,
            "min_interval": min(intervals),
            "max_interval": max(intervals),
        }
    else:
        stats = {}

    return chain, stats


# ---------------------------------------------------------------------------
# Interval statistics helpers
# ---------------------------------------------------------------------------

def interval_statistics(intervals: List[float]) -> Dict[str, float]:
    """Compute mean, median, stdev, and their ratios."""
    if not intervals:
        return {}
    mean_iv = statistics.mean(intervals)
    median_iv = statistics.median(intervals)
    stdev_iv = statistics.stdev(intervals) if len(intervals) > 1 else 0.0
    return {
        "mean": mean_iv,
        "median": median_iv,
        "stdev": stdev_iv,
        "median_over_mean": median_iv / mean_iv if mean_iv > 0 else 0,
        "stdev_over_mean": stdev_iv / mean_iv if mean_iv > 0 else 0,
    }
