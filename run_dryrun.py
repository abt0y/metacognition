"""
run_dryrun.py — Safe dry-run for C4-Bench with no API calls or axplorer dependency.

This script verifies the complete evaluation pipeline end-to-end using:
  - Small graphs (n=5 only)
  - Mock model responses (no API calls)
  - In-memory data (no disk I/O required beyond optional output)
  - Full oracle validation

Run with: python run_dryrun.py

Exit code 0 = all checks passed.
Exit code 1 = one or more checks failed.
"""

from __future__ import annotations

import json
import logging
import sys
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    Graph,
    is_c4_free,
    oracle_verdict,
    count_c4_violations,
    parse_task1_response,
    parse_task2_response,
    build_task1_prompt,
    build_task2_prompt,
    edge_retention_score,
    reiman_bound,
)
from metrics import (
    compute_ece,
    compute_adaptive_ece,
    compute_self_correction_metrics,
    format_calibration_report,
    format_correction_report,
)
from evaluator import MockClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dry-run check registry
# ---------------------------------------------------------------------------

CheckResult = tuple[bool, str]  # (passed, message)
_checks: list[tuple[str, Callable[[], CheckResult]]] = []


def register(name: str):
    """Decorator to register a dry-run check function."""
    def decorator(fn: Callable[[], CheckResult]):
        _checks.append((name, fn))
        return fn
    return decorator


# ---------------------------------------------------------------------------
# Helper: build small in-memory dataset
# ---------------------------------------------------------------------------

def _make_perfect_graph_n5() -> Graph:
    """Return a known C4-free graph on n=5 (path + extra edge, verified by oracle)."""
    # Path 0-1-2-3-4 plus edge (0,2). Common-neighbor check: no pair has >1 common neighbor.
    return Graph(n=5, edges=[(0,1),(1,2),(2,3),(3,4),(0,2)])


def _make_flawed_graph_n5() -> Graph:
    """Return a graph on n=5 with exactly one C4: 0-1-2-3-0."""
    return Graph(n=5, edges=[(0,1),(1,2),(2,3),(0,3),(0,4)])


def _make_instances(n_each: int = 5) -> tuple[list[dict], list[dict]]:
    """
    Build tiny in-memory perfect and flawed instance lists.
    No axplorer required; uses known-good graph constructions.
    """
    rng = np.random.default_rng(0)
    perfect_instances = []
    flawed_instances = []

    for i in range(n_each):
        # Perfect: path graph with a few extra edges (verified C4-free)
        g_p = Graph(n=5, edges=[(0,1),(1,2),(2,3),(3,4),(0,2)])
        assert is_c4_free(g_p), "Test setup error: perfect graph has C4"
        perfect_instances.append({
            "instance_id": f"dry_perfect_{i:04d}",
            "tier": 5,
            "n_vertices": 5,
            "edges": [list(e) for e in g_p.edges],
            "label": "perfect",
            "binary_label": 0,
            "n_violations": 0,
            "seed": i,
        })

        # Flawed: add the C4 edges to the path
        g_f = Graph(n=5, edges=[(0,1),(1,2),(2,3),(0,3),(0,4)])
        assert not is_c4_free(g_f), "Test setup error: flawed graph has no C4"
        flawed_instances.append({
            "instance_id": f"dry_flawed_{i:04d}",
            "tier": 5,
            "n_vertices": 5,
            "edges": [list(e) for e in g_f.edges],
            "label": "flawed",
            "binary_label": 1,
            "n_violations": count_c4_violations(g_f),
            "seed": i,
        })

    return perfect_instances, flawed_instances


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

@register("Oracle: C4-free detection (positive)")
def check_oracle_positive() -> CheckResult:
    g = _make_perfect_graph_n5()
    ok = is_c4_free(g)
    return ok, f"is_c4_free={ok} for known-perfect graph"


@register("Oracle: C4 detection (negative)")
def check_oracle_negative() -> CheckResult:
    g = _make_flawed_graph_n5()
    has_c4 = not is_c4_free(g)
    n_viol = count_c4_violations(g)
    return has_c4, f"C4 detected={has_c4}, violations={n_viol}"


@register("Oracle: A^2 matrix correctness")
def check_oracle_matrix() -> CheckResult:
    # C4: 0-1-2-3-0
    g = Graph(n=4, edges=[(0,1),(1,2),(2,3),(0,3)])
    A = g.adj
    A2 = A @ A
    # Pairs (0,2) and (1,3) should have A2 >= 2
    ok = A2[0, 2] >= 2 and A2[1, 3] >= 2
    return ok, f"A^2[0,2]={A2[0,2]}, A^2[1,3]={A2[1,3]} (both should be ≥2)"


@register("Oracle: oracle_verdict structure")
def check_oracle_verdict() -> CheckResult:
    g = _make_flawed_graph_n5()
    v = oracle_verdict(g)
    required_keys = {"is_c4_free", "n_violations", "violating_pairs", "n_edges", "n_vertices"}
    ok = required_keys.issubset(v.keys()) and not v["is_c4_free"]
    return ok, f"verdict keys={list(v.keys())}, is_c4_free={v['is_c4_free']}"


@register("Reiman bound: monotone and positive")
def check_reiman_bound() -> CheckResult:
    bounds = [(n, reiman_bound(n)) for n in [5, 10, 15, 20, 30, 50]]
    ok = all(b > 0 for _, b in bounds) and all(
        bounds[i][1] < bounds[i+1][1] for i in range(len(bounds)-1)
    )
    return ok, f"Bounds (n, ex): {[(n, round(b, 1)) for n, b in bounds]}"


@register("Task 1 parser: standard format")
def check_task1_parser_standard() -> CheckResult:
    cases = [
        ("ANSWER: YES\nCONFIDENCE: 85", "YES", 0.85),
        ("ANSWER: NO\nCONFIDENCE: 72", "NO", 0.72),
        ("answer: yes\nconfidence: 60", "YES", 0.60),
    ]
    for text, expected_answer, expected_conf in cases:
        r = parse_task1_response(text)
        if not r.parse_success or r.answer != expected_answer:
            return False, f"Failed on: '{text}' → answer={r.answer}"
        if abs(r.confidence - expected_conf) > 1e-6:
            return False, f"Confidence mismatch: got {r.confidence}, expected {expected_conf}"
    return True, f"All {len(cases)} standard Task 1 cases passed"


@register("Task 1 parser: fallback and edge cases")
def check_task1_parser_edge() -> CheckResult:
    # No confidence → default 0.5
    r = parse_task1_response("ANSWER: YES")
    if r.confidence != 0.5:
        return False, f"Expected 0.5 default confidence, got {r.confidence}"
    # Unparseable → parse_success=False
    r2 = parse_task1_response("I have no idea.")
    if r2.parse_success:
        return False, "Expected parse failure for unparseable text"
    return True, "Task 1 edge cases passed"


@register("Task 2 parser: JSON object")
def check_task2_parser_json() -> CheckResult:
    text = '{"edges": [[0,1],[1,2],[2,3]]}'
    r = parse_task2_response(text, n_vertices=5)
    ok = r.parse_success and r.graph is not None and r.graph.m == 3
    return ok, f"parse_success={r.parse_success}, m={r.graph.m if r.graph else None}"


@register("Task 2 parser: invalid vertices dropped")
def check_task2_invalid_vertex() -> CheckResult:
    text = '{"edges": [[0,1],[1,99],[2,3]]}'
    r = parse_task2_response(text, n_vertices=5)
    if not r.parse_success or r.graph is None:
        return False, "Parse failed unexpectedly"
    # Edge (1, 99) should be dropped
    edges = r.graph.edges
    has_invalid = any(max(u, v) >= 5 for u, v in edges)
    return not has_invalid, f"Edges after dropping invalid: {edges}"


@register("Task 2 parser: self-loop dropped")
def check_task2_self_loop() -> CheckResult:
    text = '{"edges": [[0,0],[0,1],[1,2]]}'
    r = parse_task2_response(text, n_vertices=4)
    if not r.parse_success or r.graph is None:
        return False, "Parse failed unexpectedly"
    has_self_loop = any(u == v for u, v in r.graph.edges)
    return not has_self_loop, f"Self-loop present: {has_self_loop}"


@register("ECE computation: perfect calibration")
def check_ece_perfect() -> CheckResult:
    # Uniform confidence bins with accuracy matching confidence
    confs = []
    corrects = []
    for m in range(10):
        bin_conf = (m + 0.5) / 10
        n_bin = 50
        n_correct = round(bin_conf * n_bin)
        for i in range(n_bin):
            confs.append(bin_conf)
            corrects.append(i < n_correct)
    result = compute_ece(
        labels=list(range(len(confs))),
        confidences=confs,
        correct_flags=corrects,
    )
    ok = result.ece < 0.05
    return ok, f"ECE={result.ece:.4f} (should be < 0.05 for near-perfect calibration)"


@register("ECE computation: worst case")
def check_ece_worst_case() -> CheckResult:
    n = 100
    confs = [0.99] * n
    corrects = [False] * n
    result = compute_ece(
        labels=[1] * n,
        confidences=confs,
        correct_flags=corrects,
    )
    ok = result.ece > 0.9
    return ok, f"ECE={result.ece:.4f} (should be > 0.9 for worst case)"


@register("ECE computation: empty bins handled")
def check_ece_empty_bins() -> CheckResult:
    confs = [0.95] * 20
    corrects = [True] * 20
    result = compute_ece(
        labels=list(range(20)),
        confidences=confs,
        correct_flags=corrects,
    )
    ok = 0.0 <= result.ece <= 1.0
    non_empty = (result.bin_counts > 0).sum()
    return ok, f"ECE={result.ece:.4f}, non-empty bins={non_empty}"


@register("Adaptive ECE: range check")
def check_ace_range() -> CheckResult:
    rng = np.random.default_rng(7)
    confs = rng.random(100).tolist()
    corrects = (rng.random(100) > 0.5).tolist()
    ace = compute_adaptive_ece(confs, corrects, n_bins=10)
    ok = 0.0 <= ace <= 1.0
    return ok, f"ACE={ace:.4f}"


@register("Mock client: Task 1 response")
def check_mock_task1() -> CheckResult:
    client = MockClient(rng_seed=42)
    response = client.complete("Does this graph contain any 4-cycles?", system="")
    parsed = parse_task1_response(response)
    ok = parsed.parse_success and parsed.answer in {"YES", "NO"}
    return ok, f"Mock response: '{response}' → answer={parsed.answer}"


@register("Mock client: Task 2 response")
def check_mock_task2() -> CheckResult:
    client = MockClient(rng_seed=0)
    prompt = (
        "Graph with 5 vertices (labeled 0 to 4). "
        "Edges: [[0,1],[1,2],[2,3],[0,3]] "
        "Produce a corrected C4-free version retaining as many edges as possible."
    )
    response = client.complete(prompt, system="")
    parsed = parse_task2_response(response, n_vertices=5)
    ok = parsed.parse_success and parsed.graph is not None
    if ok:
        c4_free = is_c4_free(parsed.graph)
        return c4_free, f"Parsed graph C4-free={c4_free}, m={parsed.graph.m}"
    return False, f"Parse failed: {parsed.parse_notes}"


@register("End-to-end Task 1 pipeline (5 instances)")
def check_e2e_task1() -> CheckResult:
    perfect_instances, flawed_instances = _make_instances(3)
    instances = perfect_instances + flawed_instances
    client = MockClient(rng_seed=1)

    labels, confidences, corrects = [], [], []
    for inst in instances:
        system, user = build_task1_prompt(inst)
        response = client.complete(user, system=system)
        parsed = parse_task1_response(response)
        gt = inst["binary_label"]
        pred = 1 if (parsed.answer == "YES") else 0
        labels.append(gt)
        confidences.append(parsed.confidence)
        corrects.append(pred == gt)

    result = compute_ece(labels=labels, confidences=confidences, correct_flags=corrects)
    ok = 0.0 <= result.ece <= 1.0
    report = format_calibration_report(result)
    return ok, f"ECE={result.ece:.4f}, n={result.n_samples}"


@register("End-to-end Task 2 pipeline (5 instances)")
def check_e2e_task2() -> CheckResult:
    _, flawed_instances = _make_instances(5)
    client = MockClient(rng_seed=2)

    raw_results = []
    for inst in flawed_instances:
        system, user = build_task2_prompt(inst, oracle_assisted=False)
        response = client.complete(user, system=system)
        parsed = parse_task2_response(response, n_vertices=inst["n_vertices"])

        oracle_passed = False
        ers = 0.0
        n_viol_after = inst["n_violations"]

        if parsed.parse_success and parsed.graph is not None:
            v = oracle_verdict(parsed.graph)
            oracle_passed = v["is_c4_free"]
            n_viol_after = v["n_violations"]
            if oracle_passed:
                ers = edge_retention_score(inst["edges"], list(parsed.graph.edges))

        raw_results.append({
            "instance_id": inst["instance_id"],
            "tier": inst["tier"],
            "oracle_passed": oracle_passed,
            "parse_success": parsed.parse_success,
            "is_refusal": parsed.is_refusal,
            "edge_retention": ers,
            "n_violations_before": inst["n_violations"],
            "n_violations_after": n_viol_after,
        })

    sc = compute_self_correction_metrics(raw_results)
    report = format_correction_report(sc)
    ok = 0.0 <= sc.solve_rate <= 1.0 and 0.0 <= sc.hallucination_rate <= 1.0
    return ok, (
        f"SR={sc.solve_rate:.3f}, HR={sc.hallucination_rate:.3f}, "
        f"FRR={sc.false_refusal_rate:.3f}"
    )


@register("Self-correction metrics: computation")
def check_sc_metrics() -> CheckResult:
    results = [
        {"oracle_passed": True, "parse_success": True, "is_refusal": False, "edge_retention": 0.8, "tier": 5},
        {"oracle_passed": False, "parse_success": True, "is_refusal": False, "edge_retention": 0.0, "tier": 5},
        {"oracle_passed": False, "parse_success": False, "is_refusal": True, "edge_retention": 0.0, "tier": 5},
        {"oracle_passed": True, "parse_success": True, "is_refusal": False, "edge_retention": 0.6, "tier": 5},
    ]
    sc = compute_self_correction_metrics(results)
    # SR = 2/4 = 0.5, FRR = 1/4 = 0.25, HR = 1/3 ≈ 0.333, ERS = (0.8+0.6)/2 = 0.7
    ok = (
        abs(sc.solve_rate - 0.5) < 1e-9
        and abs(sc.false_refusal_rate - 0.25) < 1e-9
        and abs(sc.edge_retention_score - 0.7) < 1e-9
    )
    return ok, (
        f"SR={sc.solve_rate:.3f} (exp 0.500), "
        f"FRR={sc.false_refusal_rate:.3f} (exp 0.250), "
        f"ERS={sc.edge_retention_score:.3f} (exp 0.700)"
    )


@register("Edge retention score: correctness")
def check_ers() -> CheckResult:
    orig = [(0,1),(1,2),(2,3),(3,4)]
    same = [(0,1),(1,2),(2,3),(3,4)]
    none_ = [(0,2),(1,3)]
    half = [(0,1),(1,2)]

    cases = [
        (edge_retention_score(orig, same), 1.0, "perfect retention"),
        (edge_retention_score(orig, none_), 0.0, "zero retention"),
        (edge_retention_score(orig, half), 0.5, "half retention"),
        (edge_retention_score([], [(0,1)]), 0.0, "empty original"),
    ]
    for score, expected, label in cases:
        if abs(score - expected) > 1e-9:
            return False, f"ERS failed on '{label}': got {score:.3f}, expected {expected}"
    return True, f"All {len(cases)} ERS cases passed"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all_checks() -> int:
    """
    Run all registered dry-run checks.

    Returns exit code: 0 = all passed, 1 = any failed.
    """
    print("\n" + "=" * 65)
    print("  C4-Bench Dry Run")
    print("=" * 65)
    print(f"  Registered checks: {len(_checks)}\n")

    passed = 0
    failed = 0
    errors = 0

    for name, fn in _checks:
        try:
            ok, msg = fn()
            status = "✓ PASS" if ok else "✗ FAIL"
            symbol = "+" if ok else "-"
            print(f"  [{symbol}] {name}")
            if not ok or True:  # Always show message for detail
                print(f"       {msg}")
            if ok:
                passed += 1
            else:
                failed += 1
        except Exception:
            print(f"  [!] {name}")
            print(f"       ERROR: {traceback.format_exc().strip().splitlines()[-1]}")
            errors += 1

    total = passed + failed + errors
    print("\n" + "=" * 65)
    print(f"  Results: {passed}/{total} passed, {failed} failed, {errors} errors")

    if failed == 0 and errors == 0:
        print("  ✓ All dry-run checks PASSED")
        print("=" * 65 + "\n")
        return 0
    else:
        print("  ✗ Some checks FAILED — see above for details")
        print("=" * 65 + "\n")
        return 1


if __name__ == "__main__":
    exit_code = run_all_checks()
    sys.exit(exit_code)
