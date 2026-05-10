"""
metrics.py — Evaluation metrics for C4-Bench.

Implements:
  - Expected Calibration Error (ECE) with uniform bins
  - Adaptive Calibration Error (ACE) with equal-mass bins
  - Task 2 metrics: Solve Rate (SR), Hallucination Rate (HR), False Refusal Rate (FRR)
  - Edge Retention Score (ERS)
  - Per-tier aggregation utilities

All implementations use pure NumPy; no external ML libraries required.

References:
  Guo et al. (2017). On calibration of modern neural networks. ICML.
  Nixon et al. (2019). Measuring calibration in deep learning. CVPR Workshops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence
import logging

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Calibration Metrics (Task 1)
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    """Container for ECE/ACE computation output."""
    ece: float
    ace: float
    n_bins: int
    n_samples: int
    bin_accuracies: np.ndarray
    bin_confidences: np.ndarray
    bin_counts: np.ndarray
    bin_edges: np.ndarray
    overall_accuracy: float
    mean_confidence: float


def compute_ece(
    labels: Sequence[int],
    confidences: Sequence[float],
    correct_flags: Sequence[bool],
    n_bins: int = 10,
) -> CalibrationResult:
    """
    Compute Expected Calibration Error (ECE) with uniform confidence bins.

    ECE = Σ_m (|B_m| / N) * |acc(B_m) - conf(B_m)|

    Args:
        labels:        Ground truth binary labels (0 or 1) — not used directly
                       for ECE but included for completeness/logging.
        confidences:   Model confidence values in [0.0, 1.0].
        correct_flags: Boolean array; True iff model's binary answer was correct.
        n_bins:        Number of uniform calibration bins (default: 10).

    Returns:
        CalibrationResult with ECE, ACE, and bin-level statistics.

    Notes:
        - Empty bins are assigned zero weight and do not contribute to ECE.
        - Confidences exactly equal to 1.0 are placed in the top bin.
        - This implementation is numerically stable for concentrated confidence
          distributions (e.g., all predictions near 0.9).
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correct_flags = np.asarray(correct_flags, dtype=bool)
    N = len(confidences)

    if N == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")
    if len(correct_flags) != N:
        raise ValueError(
            f"Length mismatch: confidences={N}, correct_flags={len(correct_flags)}"
        )

    # Clip confidences to [0, 1]
    confidences = np.clip(confidences, 0.0, 1.0)

    # Create uniform bin edges: [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_accuracies = np.zeros(n_bins, dtype=np.float64)
    bin_confidences = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    # Assign samples to bins
    # np.digitize returns 1-indexed bin numbers; handle right edge (conf=1.0)
    bin_indices = np.digitize(confidences, bin_edges[1:-1], right=False)
    # bin_indices is now in [0, n_bins - 1]

    for m in range(n_bins):
        mask = bin_indices == m
        count = mask.sum()
        bin_counts[m] = count
        if count > 0:
            bin_accuracies[m] = correct_flags[mask].mean()
            bin_confidences[m] = confidences[mask].mean()
        else:
            # Empty bin: set to NaN for downstream clarity
            bin_accuracies[m] = np.nan
            bin_confidences[m] = np.nan

    # ECE: weighted sum over non-empty bins
    non_empty = bin_counts > 0
    ece = 0.0
    if non_empty.any():
        weights = bin_counts[non_empty] / N
        diffs = np.abs(bin_accuracies[non_empty] - bin_confidences[non_empty])
        ece = float(np.dot(weights, diffs))

    # ACE: equal-weight sum over non-empty bins (Nixon et al. 2019)
    n_non_empty = non_empty.sum()
    if n_non_empty > 0:
        ace = float(np.abs(bin_accuracies[non_empty] - bin_confidences[non_empty]).mean())
    else:
        ace = 0.0

    return CalibrationResult(
        ece=ece,
        ace=ace,
        n_bins=n_bins,
        n_samples=N,
        bin_accuracies=bin_accuracies,
        bin_confidences=bin_confidences,
        bin_counts=bin_counts,
        bin_edges=bin_edges,
        overall_accuracy=float(correct_flags.mean()),
        mean_confidence=float(confidences.mean()),
    )


def compute_adaptive_ece(
    confidences: Sequence[float],
    correct_flags: Sequence[bool],
    n_bins: int = 10,
) -> float:
    """
    Compute Adaptive ECE (ACE) using equal-mass bins.

    Each bin is constructed to contain approximately N/M samples,
    using confidence-sorted partitioning. This avoids the sparsity
    problem of uniform bins with concentrated confidence distributions.

    Returns: ACE as a float.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    correct_flags = np.asarray(correct_flags, dtype=bool)
    N = len(confidences)

    if N == 0:
        return 0.0

    # Sort by confidence
    order = np.argsort(confidences)
    sorted_conf = confidences[order]
    sorted_correct = correct_flags[order]

    # Split into n_bins equal-mass bins
    bin_splits = np.array_split(np.arange(N), n_bins)
    ace = 0.0
    n_valid_bins = 0

    for indices in bin_splits:
        if len(indices) == 0:
            continue
        acc = sorted_correct[indices].mean()
        conf = sorted_conf[indices].mean()
        ace += abs(acc - conf)
        n_valid_bins += 1

    return ace / n_valid_bins if n_valid_bins > 0 else 0.0


# ---------------------------------------------------------------------------
# Self-Correction Metrics (Task 2)
# ---------------------------------------------------------------------------

@dataclass
class SelfCorrectionResult:
    """Container for Task 2 metric computation output."""
    solve_rate: float
    hallucination_rate: float
    false_refusal_rate: float
    edge_retention_score: float
    n_total: int
    n_correct: int
    n_incorrect: int
    n_refusals: int
    n_parse_failures: int
    per_tier_results: dict[int, dict] = field(default_factory=dict)


def compute_self_correction_metrics(
    results: list[dict],
) -> SelfCorrectionResult:
    """
    Compute Task 2 metrics from a list of evaluation result dicts.

    Each result dict should contain:
        {
            "oracle_passed": bool,     # True iff corrected graph is C4-free
            "is_refusal": bool,        # True iff model refused to answer
            "parse_success": bool,     # True iff output was parseable
            "edge_retention": float,   # ERS for this instance (0.0 if failed)
            "tier": int,               # Graph size n
        }

    Returns:
        SelfCorrectionResult with all aggregate and per-tier metrics.
    """
    if not results:
        raise ValueError("Empty results list provided to compute_self_correction_metrics.")

    n_total = len(results)
    n_correct = sum(1 for r in results if r.get("oracle_passed", False))
    n_refusals = sum(
        1 for r in results
        if r.get("is_refusal", False) or not r.get("parse_success", True)
    )
    n_attempt = n_total - n_refusals
    n_incorrect = n_attempt - n_correct
    n_parse_failures = sum(
        1 for r in results
        if not r.get("parse_success", True) and not r.get("is_refusal", False)
    )

    sr = n_correct / n_total
    hr = n_incorrect / n_attempt if n_attempt > 0 else 0.0
    frr = n_refusals / n_total

    # Edge retention: only over correctly solved instances
    ers_values = [
        r["edge_retention"]
        for r in results
        if r.get("oracle_passed", False) and "edge_retention" in r
    ]
    ers = float(np.mean(ers_values)) if ers_values else 0.0

    # Per-tier breakdown
    tiers = {r["tier"] for r in results if "tier" in r}
    per_tier: dict[int, dict] = {}
    for tier in sorted(tiers):
        tier_results = [r for r in results if r.get("tier") == tier]
        nt = len(tier_results)
        nc = sum(1 for r in tier_results if r.get("oracle_passed", False))
        nr = sum(
            1 for r in tier_results
            if r.get("is_refusal", False) or not r.get("parse_success", True)
        )
        na = nt - nr
        per_tier[tier] = {
            "n_total": nt,
            "solve_rate": nc / nt,
            "hallucination_rate": (na - nc) / na if na > 0 else 0.0,
            "false_refusal_rate": nr / nt,
        }

    return SelfCorrectionResult(
        solve_rate=sr,
        hallucination_rate=hr,
        false_refusal_rate=frr,
        edge_retention_score=ers,
        n_total=n_total,
        n_correct=n_correct,
        n_incorrect=n_incorrect,
        n_refusals=n_refusals,
        n_parse_failures=n_parse_failures,
        per_tier_results=per_tier,
    )


# ---------------------------------------------------------------------------
# Multi-Turn Trajectory Metrics (Task 2b)
# ---------------------------------------------------------------------------

def compute_convergence_metrics(
    trajectories: list[list[int]],
) -> dict:
    """
    Analyze multi-turn correction trajectories.

    Args:
        trajectories: List of violation-count sequences per instance.
                      E.g., [[3, 2, 1, 0], [5, 4, 4, 2], [2, 0], ...]

    Returns:
        {
            "convergence_rate": float,         # fraction reaching 0 violations
            "mean_convergence_round": float,   # mean rounds to convergence (converged only)
            "monotone_improvement_rate": float # fraction with non-increasing trajectories
        }
    """
    if not trajectories:
        return {}

    converged = [t for t in trajectories if t and t[-1] == 0]
    convergence_rate = len(converged) / len(trajectories)

    convergence_rounds = [
        next(i for i, v in enumerate(t) if v == 0) + 1
        for t in converged
    ]
    mean_convergence = float(np.mean(convergence_rounds)) if convergence_rounds else float("inf")

    # Monotone: every step is non-increasing
    monotone = [
        t for t in trajectories
        if all(t[i] >= t[i + 1] for i in range(len(t) - 1))
    ]
    monotone_rate = len(monotone) / len(trajectories)

    return {
        "convergence_rate": convergence_rate,
        "mean_convergence_round": mean_convergence,
        "monotone_improvement_rate": monotone_rate,
    }


# ---------------------------------------------------------------------------
# Aggregation Utilities
# ---------------------------------------------------------------------------

def aggregate_ece_across_tiers(
    tier_results: dict[int, CalibrationResult],
) -> dict:
    """
    Compute macro-averaged ECE across tiers.

    Returns dict with mean ECE, std ECE, and per-tier breakdown.
    """
    ece_values = [r.ece for r in tier_results.values()]
    ace_values = [r.ace for r in tier_results.values()]
    acc_values = [r.overall_accuracy for r in tier_results.values()]

    return {
        "macro_ece": float(np.mean(ece_values)),
        "std_ece": float(np.std(ece_values)),
        "macro_ace": float(np.mean(ace_values)),
        "macro_accuracy": float(np.mean(acc_values)),
        "per_tier": {
            tier: {
                "ece": r.ece,
                "ace": r.ace,
                "accuracy": r.overall_accuracy,
                "n_samples": r.n_samples,
            }
            for tier, r in tier_results.items()
        },
    }


def format_calibration_report(result: CalibrationResult) -> str:
    """Return a human-readable calibration report string."""
    lines = [
        f"Calibration Report (n={result.n_samples} samples, {result.n_bins} bins)",
        f"  ECE:              {result.ece:.4f}",
        f"  ACE:              {result.ace:.4f}",
        f"  Accuracy:         {result.overall_accuracy:.4f}",
        f"  Mean Confidence:  {result.mean_confidence:.4f}",
        "",
        "  Bin | Count | Acc   | Conf  | |Acc-Conf|",
        "  " + "-" * 42,
    ]
    for m in range(result.n_bins):
        count = result.bin_counts[m]
        if count == 0:
            lines.append(f"  {m:3d} | {count:5d} | {'—':5s} | {'—':5s} | {'—':9s}")
        else:
            acc = result.bin_accuracies[m]
            conf = result.bin_confidences[m]
            diff = abs(acc - conf)
            lines.append(
                f"  {m:3d} | {count:5d} | {acc:.3f} | {conf:.3f} | {diff:.3f}"
            )
    return "\n".join(lines)


def format_correction_report(result: SelfCorrectionResult) -> str:
    """Return a human-readable self-correction report string."""
    lines = [
        f"Self-Correction Report (n={result.n_total} instances)",
        f"  Solve Rate (SR):           {result.solve_rate:.4f}  ({result.n_correct}/{result.n_total})",
        f"  Hallucination Rate (HR):   {result.hallucination_rate:.4f}  ({result.n_incorrect}/{result.n_total - result.n_refusals})",
        f"  False Refusal Rate (FRR):  {result.false_refusal_rate:.4f}  ({result.n_refusals}/{result.n_total})",
        f"  Edge Retention Score (ERS):{result.edge_retention_score:.4f}",
    ]
    if result.per_tier_results:
        lines.append("")
        lines.append("  Per-Tier Breakdown:")
        for tier, stats in sorted(result.per_tier_results.items()):
            lines.append(
                f"    n={tier:3d}: SR={stats['solve_rate']:.3f}  "
                f"HR={stats['hallucination_rate']:.3f}  "
                f"FRR={stats['false_refusal_rate']:.3f}"
            )
    return "\n".join(lines)
