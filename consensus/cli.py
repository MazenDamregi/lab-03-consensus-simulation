"""
CLI demo runners for all three parts.
"""

from __future__ import annotations

import asyncio
import sys


def run_pow_demo(blocks: int = 20, workers: int = 1):
    """Part A — Proof of Work demonstration."""
    from consensus.pow import retarget, simulate_mining, interval_statistics

    print("=" * 60)
    print("Part A — Proof of Work")
    print("=" * 60)

    # Retarget arithmetic
    print("\nRetarget arithmetic:")
    cases = [
        (1000, 300, 600),
        (1000, 1200, 600),
        (1000, 6, 600),
        (1000, 60000, 600),
    ]
    for d, a, e in cases:
        r = retarget(d, a, e)
        print(f"  retarget({d}, {a}, {e}) = {r:.0f}")

    # Mine blocks
    print(f"\nMining {blocks} blocks with {workers} worker(s)...")
    chain, stats = simulate_mining(
        blocks=blocks, workers=workers, target_seconds=0.5, retarget_window=10
    )

    if stats:
        print(f"\nInterval statistics ({blocks} blocks):")
        print(f"  mean:              {stats['mean']:.4f} s")
        print(f"  median:            {stats['median']:.4f} s")
        print(f"  stdev:             {stats['stdev']:.4f} s")
        print(f"  median / mean:     {stats['median_over_mean']:.3f}  (theory: 0.693)")
        print(f"  stdev / mean:      {stats['stdev_over_mean']:.3f}  (theory: 1.0)")
        print(f"  min interval:      {stats['min_interval']:.4f} s")
        print(f"  max interval:      {stats['max_interval']:.4f} s")


def run_pos_demo():
    """Part B — Proof of Stake demonstration."""
    from consensus.pos import (
        BeaconState, Checkpoint, Attestation,
        run_scenario_1, run_scenario_2, run_scenario_3,
        compute_loss_table,
    )

    print("=" * 60)
    print("Part B — Proof of Stake (Casper FFG)")
    print("=" * 60)

    # Scenario 1 — Finality
    print("\n--- Scenario 1: Finality ---")
    state = BeaconState(validator_count=64)
    results = run_scenario_1(state)
    for r in results:
        j = r["justified"]
        f = r["finalized"]
        print(
            f"  epoch {r['epoch']}: justified={j}, finalized={f}"
        )

    # Scenario 2 — Lone equivocator
    print("\n--- Scenario 2: Lone equivocator ---")
    state2 = BeaconState(validator_count=64)
    bal, loss = run_scenario_2(state2)
    print(f"  32.0000 -> {bal:.4f} ETH, loss {loss:.4f} ETH")

    # Scenario 3 — 20 offenders
    print("\n--- Scenario 3: 20 coordinated offenders ---")
    state3 = BeaconState(validator_count=64)
    bal, avg_loss = run_scenario_3(state3, 20)
    print(f"  32.0000 -> {bal:.4f} ETH, loss each {avg_loss:.4f} ETH")

    # Loss table
    print("\n--- Loss table ---")
    table = compute_loss_table()
    print(f"  {'Offenders':>10} {'Loss (ETH)':>12}")
    for n, loss in table:
        print(f"  {n:>10} {loss:>12.2f}")


def run_gossip_demo(nodes: int = 8, seed: int = 42):
    """Part C — Gossip network demonstration."""
    from consensus.network import run_gossip_demo as _run

    print("=" * 60)
    print(f"Part C — Gossip Network ({nodes} nodes, seed={seed})")
    print("=" * 60)

    result = asyncio.run(_run(num_nodes=nodes, seed=seed))

    for phase_name in ["phase1", "phase2", "phase3"]:
        p = result[phase_name]
        label = {
            "phase1": "Connected",
            "phase2": "Partitioned",
            "phase3": "Healed",
        }[phase_name]
        print(
            f"\n  {label}: tips={p['tips']} "
            f"heights={p['heights']} converged={p['converged']}"
        )

    reorgs = result["phase3"].get("reorg_depths", {})
    print("\n  Reorg depths:")
    for nid, depths in sorted(reorgs.items()):
        if depths:
            print(f"    {nid}: {depths}")


async def _run_gossip(nodes, mean_block_time=0.05, seed=42, blocks_per_phase=10):
    from consensus.network import run_gossip_demo as _run
    return await _run(num_nodes=nodes, seed=seed, mean_block_time=mean_block_time,
                      blocks_per_phase=blocks_per_phase)
