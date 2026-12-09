"""
Part B — Proof of Stake: Casper FFG justification and finalisation,
slashing (double-vote, surround-vote), correlated penalty, inactivity leak.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Checkpoint:
    epoch: int
    root: str

    def __repr__(self) -> str:
        short = self.root[:8] if len(self.root) > 8 else self.root
        return f"Checkpoint(epoch={self.epoch}, root={short})"


@dataclass(frozen=True)
class Attestation:
    validator: int
    source: Checkpoint
    target: Checkpoint

    def __repr__(self) -> str:
        return (
            f"Attestation(v={self.validator}, "
            f"source=e{self.source.epoch}, target=e{self.target.epoch})"
        )


# ---------------------------------------------------------------------------
# Beacon state
# ---------------------------------------------------------------------------

INITIAL_BALANCE = 32.0
EFFECTIVE_BALANCE_MAX = 32.0
BASE_REWARD_FACTOR = 64
INACTIVITY_PENALTY_QUOTIENT = 2 ** 26  # ~67M
MIN_SLASHING_PENALTY_QUOTIENT = 32
PROPORTIONAL_SLASHING_MULTIPLIER = 3
INACTIVITY_GRACE_PERIOD = 4  # epochs without finality before leak starts


class BeaconState:
    """Simplified Casper FFG state machine."""

    def __init__(self, validator_count: int = 64, balance: float = INITIAL_BALANCE):
        self.validator_count = validator_count
        self.balances: List[float] = [balance] * validator_count
        self.slashed: List[bool] = [False] * validator_count

        # Genesis checkpoint
        self.genesis = Checkpoint(0, self._epoch_root(0))
        self.justified: Set[Checkpoint] = {self.genesis}
        self.finalized: Set[Checkpoint] = {self.genesis}
        self.current_justified: Optional[Checkpoint] = self.genesis
        self.current_finalized: Optional[Checkpoint] = self.genesis

        # For tracking attestations per epoch
        self.attestation_history: Dict[int, List[Attestation]] = {}

        # For inactivity leak
        self.epochs_since_finality: int = 0
        self.last_finalized_epoch: int = 0

    def _epoch_root(self, epoch: int) -> str:
        return hashlib.sha256(f"epoch-{epoch}".encode()).hexdigest()

    def total_active_stake(self) -> float:
        return sum(
            b for i, b in enumerate(self.balances) if not self.slashed[i]
        )

    def total_stake(self) -> float:
        return sum(self.balances)

    # ----- Justification and finalisation -----

    def process_epoch(
        self,
        epoch: int,
        attestations: Optional[List[Attestation]] = None,
    ) -> dict:
        """
        Process attestations for *epoch*. Each attestation links a source
        checkpoint to a target checkpoint.

        Returns a dict with justification/finalisation results.
        """
        if attestations is None:
            attestations = []

        self.attestation_history[epoch] = attestations

        target_cp = Checkpoint(epoch, self._epoch_root(epoch))

        # Sum attesting stake per (source, target)
        attesting_stake = 0.0
        source_cp = None
        for att in attestations:
            if att.target == target_cp and att.source in self.justified:
                if not self.slashed[att.validator]:
                    attesting_stake += min(self.balances[att.validator], EFFECTIVE_BALANCE_MAX)
                    source_cp = att.source

        total = self.total_active_stake()

        result = {
            "epoch": epoch,
            "attesting_stake": attesting_stake,
            "total_stake": total,
            "justified": None,
            "finalized": None,
        }

        # Justification: strictly greater than 2/3
        if total > 0 and attesting_stake > (2 * total / 3):
            self.justified.add(target_cp)
            self.current_justified = target_cp
            result["justified"] = target_cp

            # Finalisation: if the source is the immediately preceding
            # justified checkpoint
            if source_cp is not None:
                # Check for consecutive justified checkpoints for finalisation
                if source_cp.epoch == epoch - 1 and source_cp in self.justified:
                    self.finalized.add(source_cp)
                    self.current_finalized = source_cp
                    result["finalized"] = source_cp
                    self.last_finalized_epoch = source_cp.epoch
                    self.epochs_since_finality = 0

        # Track finality gap for inactivity leak
        if result["finalized"] is None:
            self.epochs_since_finality += 1

        return result

    # ----- Slashing -----

    def detect_double_vote(
        self, att1: Attestation, att2: Attestation
    ) -> bool:
        """Two attestations from the same validator with the same target epoch
        but different target roots."""
        return (
            att1.validator == att2.validator
            and att1.target.epoch == att2.target.epoch
            and att1.target.root != att2.target.root
        )

    def detect_surround_vote(
        self, att1: Attestation, att2: Attestation
    ) -> bool:
        """att1 surrounds att2: att1.source < att2.source and att2.target < att1.target."""
        return (
            att1.validator == att2.validator
            and att1.source.epoch < att2.source.epoch
            and att2.target.epoch < att1.target.epoch
        )

    def slash_validator(
        self,
        validator_id: int,
        total_slashed_in_period: int = 1,
    ) -> float:
        """
        Slash a validator. Returns the total ETH lost.

        The penalty has two parts:
        1. Initial penalty: balance / MIN_SLASHING_PENALTY_QUOTIENT
        2. Correlated penalty: 3 × (slashed_stake / total_stake) × balance

        The correlated penalty is what makes coordinated attacks expensive.
        """
        if self.slashed[validator_id]:
            return 0.0

        self.slashed[validator_id] = True
        bal = self.balances[validator_id]

        # Initial penalty
        initial_penalty = bal / MIN_SLASHING_PENALTY_QUOTIENT  # bal/32

        # Correlated penalty: 3 × (total_slashed / total) × balance
        total = sum(self.balances)
        slashed_stake = total_slashed_in_period * bal
        correlated_penalty = (
            PROPORTIONAL_SLASHING_MULTIPLIER * slashed_stake / total * bal
        )

        total_penalty = initial_penalty + correlated_penalty
        total_penalty = min(total_penalty, bal)  # Can't lose more than balance

        self.balances[validator_id] = bal - total_penalty
        return total_penalty

    def slash_validators(
        self,
        validator_ids: List[int],
    ) -> List[float]:
        """Slash multiple validators simultaneously (correlated penalty)."""
        losses = []
        n = len(validator_ids)
        for vid in validator_ids:
            loss = self.slash_validator(vid, total_slashed_in_period=n)
            losses.append(loss)
        return losses

    # ----- Inactivity leak -----

    def apply_inactivity_leak(
        self,
        epoch: int,
        participating_validators: Set[int],
    ) -> Dict[int, float]:
        """
        Apply inactivity leak penalties. Only kicks in after INACTIVITY_GRACE_PERIOD
        epochs without finality, and only penalises non-participating validators.

        Returns dict of {validator_id: penalty_amount}.
        """
        penalties: Dict[int, float] = {}

        if self.epochs_since_finality <= INACTIVITY_GRACE_PERIOD:
            return penalties

        for vid in range(self.validator_count):
            if self.slashed[vid]:
                continue
            if vid not in participating_validators:
                # Penalty proportional to epochs since finality
                effective_balance = min(self.balances[vid], EFFECTIVE_BALANCE_MAX)
                penalty = (
                    effective_balance
                    * self.epochs_since_finality
                    / INACTIVITY_PENALTY_QUOTIENT
                )
                penalty = min(penalty, self.balances[vid])
                self.balances[vid] -= penalty
                penalties[vid] = penalty

        return penalties


# ---------------------------------------------------------------------------
# Convenience: run the five scenarios from the lab
# ---------------------------------------------------------------------------

def run_scenario_1(state: BeaconState) -> List[dict]:
    """Finality: 3 epochs of full participation."""
    results = []
    n = state.validator_count
    genesis = state.genesis

    for epoch in range(1, 4):
        prev_justified = state.current_justified
        target = Checkpoint(epoch, state._epoch_root(epoch))
        atts = [
            Attestation(validator=v, source=prev_justified, target=target)
            for v in range(n)
        ]
        r = state.process_epoch(epoch, atts)
        results.append(r)

    return results


def run_scenario_2(state: BeaconState) -> Tuple[float, float]:
    """A lone equivocator: one validator double-votes."""
    loss = state.slash_validator(0, total_slashed_in_period=1)
    return state.balances[0], loss


def run_scenario_3(state: BeaconState, num_offenders: int = 20) -> Tuple[float, float]:
    """Coordinated attack: multiple validators double-vote."""
    offenders = list(range(num_offenders))
    losses = state.slash_validators(offenders)
    avg_loss = sum(losses) / len(losses) if losses else 0
    return state.balances[0], avg_loss


def compute_loss_table(
    validator_count: int = 64,
    offender_counts: Optional[List[int]] = None,
) -> List[Tuple[int, float]]:
    """Produce the loss-per-validator vs number of offenders table."""
    if offender_counts is None:
        offender_counts = [1, 5, 10, 20, 30]

    table = []
    for n_off in offender_counts:
        s = BeaconState(validator_count=validator_count)
        offenders = list(range(n_off))
        losses = s.slash_validators(offenders)
        avg_loss = sum(losses) / len(losses)
        table.append((n_off, round(avg_loss, 2)))
    return table
