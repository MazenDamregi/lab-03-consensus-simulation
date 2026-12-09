# Lab 03 — Consensus: Proof of Work, Proof of Stake and gossip networking

**Óbuda University · Introduction to Blockchain Programming**

**Author:** Mazen Damergi

## What it does

An implementation of three consensus mechanisms:

- **Part A — Proof of Work:** header hashing, clamped difficulty retargeting, multiprocess mining with strided search and early termination, interval statistics (exponential distribution verification)
- **Part B — Proof of Stake (Casper FFG):** justification (strict >2/3 threshold), finalisation, slashing (double-vote and surround-vote), correlated penalty, inactivity leak
- **Part C — Gossip networking:** async nodes with mempool, deduplication, block relay, partition/heal support, heaviest-chain fork choice with reorg tracking

All three parts share one ledger (`chain.py`) with account state, sequential-nonce validation, and a block tree with heaviest-chain fork choice that retains losing branches.

## Quick start

```bash
pip install -e ".[dev]"

# Run all tests
pytest -v

# Run all demos
python -m consensus

# Run individual parts
python -m consensus pow --blocks 100 --workers 1
python -m consensus pos
python -m consensus gossip --nodes 12
```

## Repository layout

```
consensus/
  chain.py      — Block, Transaction, Ledger, BlockTree with fork choice
  pow.py        — Part A: retarget, mining, interval statistics
  pos.py        — Part B: Casper FFG, slashing, inactivity leak
  network.py    — Part C: gossip network with partition support
  cli.py        — demo runners
  __main__.py   — entry point

tests/
  test_consensus.py — 42 tests
```

## Tests

```bash
pytest -v
# 42 passed
```
