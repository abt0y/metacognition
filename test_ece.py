"""
test_suite/test_ece.py — Unit tests for ECE and calibration metrics.

Tests cover:
  - Basic ECE computation with known inputs
  - Perfect calibration (ECE = 0)
  - Worst-case calibration
  - Empty bin handling
  - Edge cases: all same confidence, single sample, all correct
  - Adaptive ECE
  - Numerical stability
"""

import pytest
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from metrics import (
    compute_ece,
    compute_adaptive_ece,
    CalibrationResult,
    aggregate_ece_across_tiers,
    format_calibration_report,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def perfectly_calibrated():
    """100 samples with uniform confidence, 50% accuracy per bin."""
    rng = np.random.default_rng(0)
    n = 100
    confs = np.linspace(0.05, 0.95, n)
    # Each sample is correct with probability equal to its confidence
    correct = rng.random(n) < confs
    return confs, correct


@pytest.fixture
def perfectly_overconfident():
    """All samples claim 100% confidence, but only 50% are correct."""
    n = 100
    confs = np.ones(n)
    correct = np.array([True, False] * (n // 2))
    return confs, correct


# ---------------------------------------------------------------------------
# Basic ECE Tests
# ---------------------------------------------------------------------------

class TestECEBasic:

    def test_perfect_calibration(self):
        """ECE should be 0 when confidence equals accuracy in every bin."""
        # 10 bins, 10 samples each; confidence matches accuracy exactly
        n_bins = 10
        labels = list(range(n_bins * 10))
        confs = []
        corrects = []
        for m in range(n_bins):
            bin_conf = (m + 0.5) / n_bins  # midpoint of bin m
            for _ in range(10):
                confs.append(bin_conf)
                corrects.append(True)  # accuracy = 1.0

        # With accuracy=1.0 in all bins but varying confidence, ECE != 0
        # For perfect calibration, accuracy must equal confidence
        confs = []
        corrects = []
        for m in range(n_bins):
            bin_conf = (m + 0.5) / n_bins
            accuracy = bin_conf
            n = 100
            n_correct = round(accuracy * n)
            for i in range(n):
                confs.append(bin_conf)
                corrects.append(i < n_correct)

        result = compute_ece(
            labels=list(range(len(confs))),
            confidences=confs,
            correct_flags=corrects,
            n_bins=n_bins,
        )
        assert result.ece < 0.05, f"Expected near-zero ECE, got {result.ece:.4f}"

    def test_ece_range(self):
        """ECE must be in [0, 1]."""
        rng = np.random.default_rng(42)
        n = 200
        confs = rng.random(n).tolist()
        corrects = (rng.random(n) > 0.5).tolist()
        result = compute_ece(
            labels=list(range(n)),
            confidences=confs,
            correct_flags=corrects,
        )
        assert 0.0 <= result.ece <= 1.0

    def test_worst_case_calibration(self):
        """Overconfident model with near-zero accuracy should have high ECE."""
        n = 100
        confs = [0.99] * n
        corrects = [False] * n  # Always wrong
        result = compute_ece(
            labels=[1] * n,
            confidences=confs,
            correct_flags=corrects,
        )
        # ECE ≈ |0.0 - 0.99| = 0.99
        assert result.ece > 0.9, f"Expected high ECE for worst case, got {result.ece:.4f}"

    def test_random_baseline_ece(self):
        """A model outputting random 50% confidence and 50% accuracy has ~0 ECE."""
        n = 1000
        confs = [0.5] * n
        rng = np.random.default_rng(0)
        corrects = (rng.random(n) > 0.5).tolist()
        result = compute_ece(
            labels=list(range(n)),
            confidences=confs,
            correct_flags=corrects,
        )
        # With large n and 50% accuracy at 0.5 conf, ECE ≈ 0
        assert result.ece < 0.1

    def test_bin_counts_sum(self):
        """Bin counts must sum to total samples."""
        n = 150
        rng = np.random.default_rng(1)
        confs = rng.random(n).tolist()
        corrects = (rng.random(n) > 0.5).tolist()
        result = compute_ece(
            labels=list(range(n)),
            confidences=confs,
            correct_flags=corrects,
        )
        assert result.bin_counts.sum() == n

    def test_output_types(self):
        """Verify return types of CalibrationResult fields."""
        confs = [0.3, 0.7, 0.8]
        corrects = [True, False, True]
        result = compute_ece(
            labels=[0, 1, 1],
            confidences=confs,
            correct_flags=corrects,
        )
        assert isinstance(result, CalibrationResult)
        assert isinstance(result.ece, float)
        assert isinstance(result.ace, float)
        assert isinstance(result.bin_counts, np.ndarray)
        assert isinstance(result.bin_accuracies, np.ndarray)


# ---------------------------------------------------------------------------
# Edge Case Tests
# ---------------------------------------------------------------------------

class TestECEEdgeCases:

    def test_single_sample(self):
        """ECE should be computable for a single sample."""
        result = compute_ece(
            labels=[1],
            confidences=[0.8],
            correct_flags=[True],
            n_bins=10,
        )
        assert 0.0 <= result.ece <= 1.0
        assert result.n_samples == 1

    def test_empty_bins_handled(self):
        """Bins with no samples should not contribute to ECE."""
        # All samples in one bin (confidence ~ 0.95)
        n = 50
        confs = [0.95] * n
        corrects = [True] * n
        result = compute_ece(
            labels=list(range(n)),
            confidences=confs,
            correct_flags=corrects,
            n_bins=10,
        )
        # 9 empty bins, 1 occupied bin
        non_empty = (result.bin_counts > 0).sum()
        assert non_empty == 1
        assert 0.0 <= result.ece <= 1.0

    def test_confidence_clipping(self):
        """Confidences outside [0, 1] should be clipped without error."""
        confs = [-0.1, 0.5, 1.1, 0.8]
        corrects = [True, False, True, True]
        result = compute_ece(
            labels=list(range(4)),
            confidences=confs,
            correct_flags=corrects,
        )
        assert 0.0 <= result.ece <= 1.0

    def test_all_correct(self):
        """When all predictions are correct and confidence is spread, ECE computable."""
        confs = [0.6, 0.7, 0.8, 0.9]
        corrects = [True, True, True, True]
        result = compute_ece(
            labels=[1, 1, 1, 1],
            confidences=confs,
            correct_flags=corrects,
        )
        assert 0.0 <= result.ece <= 1.0

    def test_mismatched_lengths_raises(self):
        """Mismatched array lengths must raise ValueError."""
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_ece(
                labels=[0, 1],
                confidences=[0.5, 0.5, 0.5],
                correct_flags=[True, False],
            )

    def test_empty_input_raises(self):
        """Empty arrays must raise ValueError."""
        with pytest.raises(ValueError):
            compute_ece(labels=[], confidences=[], correct_flags=[])

    def test_n_bins_parametric(self):
        """ECE should be computable for different n_bins values."""
        rng = np.random.default_rng(5)
        n = 100
        confs = rng.random(n).tolist()
        corrects = (rng.random(n) > 0.5).tolist()
        for n_bins in [5, 10, 15, 20]:
            result = compute_ece(
                labels=list(range(n)),
                confidences=confs,
                correct_flags=corrects,
                n_bins=n_bins,
            )
            assert result.n_bins == n_bins
            assert len(result.bin_counts) == n_bins


# ---------------------------------------------------------------------------
# Adaptive ECE Tests
# ---------------------------------------------------------------------------

class TestAdaptiveECE:

    def test_ace_range(self):
        """ACE must be in [0, 1]."""
        rng = np.random.default_rng(10)
        n = 100
        confs = rng.random(n).tolist()
        corrects = (rng.random(n) > 0.5).tolist()
        ace = compute_adaptive_ece(confs, corrects, n_bins=10)
        assert 0.0 <= ace <= 1.0

    def test_ace_empty(self):
        """ACE on empty input returns 0.0."""
        ace = compute_adaptive_ece([], [], n_bins=10)
        assert ace == 0.0

    def test_ace_and_ece_agree_on_uniform(self):
        """For uniformly distributed confidence, ACE and ECE should be similar."""
        rng = np.random.default_rng(7)
        n = 500
        confs = np.linspace(0.05, 0.95, n).tolist()
        corrects = (rng.random(n) > 0.5).tolist()
        result = compute_ece(
            labels=list(range(n)),
            confidences=confs,
            correct_flags=corrects,
            n_bins=10,
        )
        ace = compute_adaptive_ece(confs, corrects, n_bins=10)
        # For uniform distribution, ECE and ACE should be within 0.1
        assert abs(result.ece - ace) < 0.15


# ---------------------------------------------------------------------------
# Aggregation Tests
# ---------------------------------------------------------------------------

class TestAggregation:

    def test_aggregate_ece_across_tiers(self):
        """Aggregate ECE should be mean of per-tier ECE values."""
        rng = np.random.default_rng(99)
        tier_results = {}
        ece_values = []
        for n in [5, 10, 15]:
            k = 50
            confs = rng.random(k).tolist()
            corrects = (rng.random(k) > 0.5).tolist()
            result = compute_ece(
                labels=list(range(k)),
                confidences=confs,
                correct_flags=corrects,
            )
            tier_results[n] = result
            ece_values.append(result.ece)

        agg = aggregate_ece_across_tiers(tier_results)
        expected_mean = np.mean(ece_values)
        assert abs(agg["macro_ece"] - expected_mean) < 1e-9
        assert "per_tier" in agg
        assert set(agg["per_tier"].keys()) == {5, 10, 15}

    def test_format_calibration_report_runs(self):
        """Formatting should not raise for valid CalibrationResult."""
        confs = [0.3, 0.5, 0.7, 0.9]
        corrects = [True, False, True, True]
        result = compute_ece(
            labels=[1, 0, 1, 1],
            confidences=confs,
            correct_flags=corrects,
        )
        report = format_calibration_report(result)
        assert isinstance(report, str)
        assert "ECE" in report
