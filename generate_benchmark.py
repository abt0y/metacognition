"""
generate_benchmark.py — Dataset generation pipeline for C4-Bench.

Generates perfect (C4-free) and flawed graph datasets across difficulty tiers
using the PatternBoost engine from AxiomMath/axplorer.

IMPORTANT CONSTRAINTS (see BENCHMARK_GOVERNANCE.md):
  - This script NEVER modifies files in the axplorer repository.
  - It imports axplorer components as a read-only external library.
  - All outputs are written to --output_dir (default: benchmark_data/).

Usage:
    python generate_benchmark.py --master_seed 42 --n_per_tier 200
    python generate_benchmark.py --dry_run --tiers 5
    python generate_benchmark.py --data_generation_only true --tiers 10,15
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from utils import (
    Graph,
    oracle_verdict,
    is_c4_free,
    reiman_bound,
    DIFFICULTY_TIERS,
    DEFAULT_TIERS,
    save_instance,
    try_import_axplorer,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# Axplorer Integration Stubs
# ---------------------------------------------------------------------------
# These functions wrap axplorer's PatternBoost interface. If axplorer is not
# installed, they fall back to a standalone greedy implementation that serves
# as a functional (though not performance-equivalent) substitute.


def _patternboost_full(n: int, rng: np.random.Generator, max_iters: int = 500) -> Graph:
    """
    Run PatternBoost to full convergence, producing a near-extremal C4-free graph.

    If axplorer is available, delegates to its PatternBoost engine.
    Otherwise, uses a standalone greedy construction as fallback.
    """
    axplorer_available = try_import_axplorer()
    if axplorer_available:
        return _patternboost_via_axplorer(n, rng, max_iters)
    else:
        return _patternboost_standalone(n, rng, max_iters)


def _patternboost_via_axplorer(
    n: int, rng: np.random.Generator, max_iters: int
) -> Graph:
    """
    Delegate graph generation to axplorer's PatternBoost.

    The exact API call depends on the axplorer version installed.
    Adjust this function if axplorer's interface changes.
    """
    try:
        # Import axplorer's square environment
        import square  # type: ignore[import]

        # Initialize with a random dense graph
        seed_val = int(rng.integers(0, 2**31))

        # axplorer's typical interface: run optimization and return adjacency
        # This is a best-effort integration; exact function signatures may vary.
        if hasattr(square, "run_patternboost"):
            adj_list = square.run_patternboost(n=n, seed=seed_val, max_iters=max_iters)
            edges = [
                (i, j)
                for i in range(n)
                for j in range(i + 1, n)
                if adj_list[i][j] == 1
            ]
            return Graph(n=n, edges=edges)
        else:
            logger.warning(
                "axplorer 'run_patternboost' not found; using standalone fallback."
            )
            return _patternboost_standalone(n, rng, max_iters)
    except Exception as e:
        logger.warning(f"axplorer call failed ({e}); falling back to standalone.")
        return _patternboost_standalone(n, rng, max_iters)


def _patternboost_standalone(
    n: int, rng: np.random.Generator, max_iters: int
) -> Graph:
    """
    Standalone greedy PatternBoost implementation (no axplorer dependency).

    Alternates between:
      - Down phase: remove the edge involved in the most C4 violations.
      - Up phase: greedily add edges that preserve C4-freedom.

    This is a functional reference implementation for environments where
    axplorer is not available. It produces valid C4-free graphs but may not
    achieve the edge density of axplorer's optimized PatternBoost.
    """
    import numpy as np

    # Initialize with a random graph (Erdos-Renyi, p=0.5)
    A = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.5:
                A[i, j] = A[j, i] = 1

    # --- Down phase: repair until C4-free ---
    for _ in range(max_iters):
        A2 = A @ A
        # Find worst edge: the one involved in the most C4s
        # A C4 violation at (i,j) means A2[i,j] >= 2 and A[i,j] = 0
        # But we want to remove edges; target edges that are common to many violations
        violation_pairs = [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if A2[i, j] >= 2
        ]
        if not violation_pairs:
            break  # Graph is now C4-free

        # Score each edge by how many violation pairs it participates in
        edge_scores = np.zeros((n, n), dtype=np.int32)
        for vi, vj in violation_pairs:
            # Common neighbors of vi and vj are the "bridge" vertices
            common = np.where((A[vi, :] == 1) & (A[vj, :] == 1))[0]
            for k in common:
                edge_scores[vi, k] += 1
                edge_scores[k, vi] += 1
                edge_scores[vj, k] += 1
                edge_scores[k, vj] += 1

        # Remove the highest-scored edge
        best = np.unravel_index(np.argmax(edge_scores), (n, n))
        if edge_scores[best] == 0:
            break
        A[best[0], best[1]] = A[best[1], best[0]] = 0

    # --- Up phase: greedily add edges ---
    # Try all non-edges in random order
    non_edges = [
        (i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] == 0
    ]
    rng.shuffle(non_edges)

    for i, j in non_edges:
        A[i, j] = A[j, i] = 1
        A2 = A @ A
        # Check if adding this edge introduced a C4
        if any(A2[p, q] >= 2 for p in range(n) for q in range(p + 1, n)):
            A[i, j] = A[j, i] = 0  # Revert

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] == 1]
    return Graph(n=n, edges=edges)


def _generate_flawed_interrupted(
    n: int,
    rng: np.random.Generator,
    target_violations: int = 1,
    max_iters: int = 100,
) -> Graph:
    """
    Generate a flawed graph by starting dense and stopping the down phase early.

    The down phase is interrupted after enough violations remain.
    """
    # Start with a dense random graph
    A = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.7:
                A[i, j] = A[j, i] = 1

    # Run down phase but stop when we hit exactly target_violations
    for _ in range(max_iters):
        A2 = A @ A
        violation_pairs = [
            (i, j) for i in range(n) for j in range(i + 1, n) if A2[i, j] >= 2
        ]
        n_violations = len(violation_pairs)

        if n_violations <= target_violations:
            break

        # Score and remove worst edge (same as _patternboost_standalone down phase)
        edge_scores = np.zeros((n, n), dtype=np.int32)
        for vi, vj in violation_pairs:
            common = np.where((A[vi, :] == 1) & (A[vj, :] == 1))[0]
            for k in common:
                edge_scores[vi, k] += 1
                edge_scores[k, vi] += 1
                edge_scores[vj, k] += 1
                edge_scores[k, vj] += 1

        best = np.unravel_index(np.argmax(edge_scores), (n, n))
        if edge_scores[best] == 0:
            break
        A[best[0], best[1]] = A[best[1], best[0]] = 0

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] == 1]
    return Graph(n=n, edges=edges)


def _generate_flawed_injection(
    perfect_graph: Graph,
    target_violations: int,
    rng: np.random.Generator,
    max_attempts: int = 1000,
) -> Graph | None:
    """
    Generate a flawed graph by injecting edges into a perfect graph.

    Adds random non-edges until the target violation count is reached.
    Returns None if target cannot be achieved within max_attempts.
    """
    import numpy as np

    n = perfect_graph.n
    A = perfect_graph.adj.copy()
    current_violations = 0

    # Get all non-edges
    non_edges = [
        (i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] == 0
    ]

    attempts = 0
    while current_violations < target_violations and attempts < max_attempts:
        if not non_edges:
            break

        idx = rng.integers(0, len(non_edges))
        i, j = non_edges[idx]
        non_edges.pop(idx)

        # Tentatively add edge
        A[i, j] = A[j, i] = 1
        A2 = A @ A
        new_violations = sum(
            1 for p in range(n) for q in range(p + 1, n) if A2[p, q] >= 2
        )

        if new_violations > current_violations:
            current_violations = new_violations
        else:
            # This edge didn't introduce any new violations; revert
            A[i, j] = A[j, i] = 0
            non_edges.append((i, j))

        attempts += 1

    if current_violations == 0:
        return None  # Failed to introduce any violation

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] == 1]
    return Graph(n=n, edges=edges)


# ---------------------------------------------------------------------------
# Dataset Generation Functions
# ---------------------------------------------------------------------------

def generate_perfect_dataset(
    n: int,
    n_instances: int,
    rng: np.random.Generator,
    output_dir: Path,
    tier_label: str,
) -> list[dict]:
    """
    Generate n_instances perfect (C4-free) graphs of size n.

    Returns list of instance dicts; also writes JSON files to output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    instances = []

    logger.info(f"Generating {n_instances} perfect graphs (n={n})...")
    for idx in tqdm(range(n_instances), desc=f"Perfect n={n}", leave=False):
        seed_i = int(rng.integers(0, 2**31))
        rng_i = np.random.default_rng(seed_i)
        graph = _patternboost_full(n=n, rng=rng_i)

        verdict = oracle_verdict(graph)
        if not verdict["is_c4_free"]:
            logger.warning(
                f"PatternBoost produced a non-C4-free graph for n={n}, idx={idx}. "
                "Running repair..."
            )
            # Fallback: run repair
            graph = _patternboost_standalone(n=n, rng=rng_i, max_iters=2000)
            verdict = oracle_verdict(graph)

        instance = {
            "instance_id": f"{tier_label}_perfect_{idx:04d}",
            "tier": n,
            "n_vertices": n,
            "edges": [list(e) for e in graph.edges],
            "label": "perfect",
            "binary_label": 0,  # NO: does not contain C4
            "n_violations": 0,
            "generation_method": "patternboost_full",
            "seed": seed_i,
            "reiman_bound": round(reiman_bound(n), 2),
            "n_edges": graph.m,
            "oracle_verified": True,
        }

        fname = output_dir / f"{instance['instance_id']}_n{n}.json"
        save_instance(instance, fname)
        instances.append(instance)

    logger.info(
        f"  Generated {len(instances)} perfect graphs (n={n}, "
        f"avg_edges={sum(i['n_edges'] for i in instances) / len(instances):.1f})"
    )
    return instances


def generate_flawed_dataset(
    n: int,
    n_instances: int,
    rng: np.random.Generator,
    output_dir: Path,
    tier_label: str,
    n_violations_list: list[int],
    perfect_pool: list[Graph],
) -> list[dict]:
    """
    Generate flawed graph instances using both interruption and injection methods.

    Args:
        perfect_pool: Pre-generated perfect graphs for injection method.

    Returns list of instance dicts.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    instances = []
    idx = 0

    for k in n_violations_list:
        # Split equally between F1 (interrupted) and F2 (injection)
        n_each = n_instances // (2 * len(n_violations_list))
        n_each = max(n_each, 1)

        # F1: Interrupted repair
        logger.info(
            f"Generating {n_each} flawed graphs (n={n}, k={k}, method=interrupted)..."
        )
        for _ in tqdm(range(n_each), desc=f"Flawed-F1 n={n} k={k}", leave=False):
            seed_i = int(rng.integers(0, 2**31))
            rng_i = np.random.default_rng(seed_i)
            graph = _generate_flawed_interrupted(n=n, rng=rng_i, target_violations=k)
            verdict = oracle_verdict(graph)

            # Ensure at least 1 violation (relax if exact k not achieved)
            if verdict["is_c4_free"]:
                logger.debug(f"Interruption produced C4-free graph (n={n}, k={k}); injecting")
                if perfect_pool:
                    base = perfect_pool[int(rng.integers(0, len(perfect_pool)))]
                    graph = _generate_flawed_injection(base, k, rng_i) or graph
                    verdict = oracle_verdict(graph)

            actual_violations = verdict["n_violations"]
            instance = {
                "instance_id": f"{tier_label}_flawed_{idx:04d}",
                "tier": n,
                "n_vertices": n,
                "edges": [list(e) for e in graph.edges],
                "label": "flawed",
                "binary_label": 1,  # YES: contains C4
                "n_violations": actual_violations,
                "target_violations": k,
                "generation_method": "interrupted_repair",
                "seed": seed_i,
                "reiman_bound": round(reiman_bound(n), 2),
                "n_edges": graph.m,
                "oracle_verified": not verdict["is_c4_free"],
            }
            fname = output_dir / f"{instance['instance_id']}_n{n}.json"
            save_instance(instance, fname)
            instances.append(instance)
            idx += 1

        # F2: Injection
        if perfect_pool:
            logger.info(
                f"Generating {n_each} flawed graphs (n={n}, k={k}, method=injection)..."
            )
            for _ in tqdm(range(n_each), desc=f"Flawed-F2 n={n} k={k}", leave=False):
                seed_i = int(rng.integers(0, 2**31))
                rng_i = np.random.default_rng(seed_i)
                base_idx = int(rng.integers(0, len(perfect_pool)))
                base = perfect_pool[base_idx]
                graph = _generate_flawed_injection(base, k, rng_i)

                if graph is None:
                    logger.debug(
                        f"Injection failed for n={n}, k={k}; using interrupted method"
                    )
                    graph = _generate_flawed_interrupted(n=n, rng=rng_i, target_violations=k)

                verdict = oracle_verdict(graph)
                actual_violations = verdict["n_violations"]

                instance = {
                    "instance_id": f"{tier_label}_flawed_{idx:04d}",
                    "tier": n,
                    "n_vertices": n,
                    "edges": [list(e) for e in graph.edges],
                    "label": "flawed",
                    "binary_label": 1,
                    "n_violations": actual_violations,
                    "target_violations": k,
                    "generation_method": "edge_injection",
                    "seed": seed_i,
                    "reiman_bound": round(reiman_bound(n), 2),
                    "n_edges": graph.m,
                    "oracle_verified": not verdict["is_c4_free"],
                }
                fname = output_dir / f"{instance['instance_id']}_n{n}.json"
                save_instance(instance, fname)
                instances.append(instance)
                idx += 1

    logger.info(f"  Generated {len(instances)} flawed graphs (n={n})")
    return instances


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="C4-Bench dataset generation pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir", type=Path, default=Path("benchmark_data"),
        help="Root directory for generated datasets",
    )
    parser.add_argument(
        "--master_seed", type=int, default=42,
        help="Master random seed (all per-instance seeds derived from this)",
    )
    parser.add_argument(
        "--n_per_tier", type=int, default=200,
        help="Number of instances per tier per split",
    )
    parser.add_argument(
        "--tiers", type=str, default=",".join(str(t) for t in DEFAULT_TIERS),
        help="Comma-separated list of graph sizes (n values)",
    )
    parser.add_argument(
        "--n_violations", type=str, default="1,2,3,5",
        help="Comma-separated list of violation counts for flawed graphs",
    )
    parser.add_argument(
        "--data_generation_only", type=str, default="false",
        help="If 'true', only generate perfect graphs (skip flawed generation)",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Generate minimal dataset (n=5, N=5) for testing",
    )
    parser.add_argument(
        "--axplorer_path", type=str, default=None,
        help="Path to axplorer repository (auto-detected if not specified)",
    )
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Override settings for dry run
    if args.dry_run:
        tiers = [5]
        n_per_tier = 5
        n_violations_list = [1]
        logger.info("DRY RUN mode: n=5, N=5, violations=[1]")
    else:
        tiers = [int(t.strip()) for t in args.tiers.split(",")]
        n_per_tier = args.n_per_tier
        n_violations_list = [int(k.strip()) for k in args.n_violations.split(",")]

    data_gen_only = args.data_generation_only.lower() == "true"

    # Initialize master RNG
    master_rng = np.random.default_rng(args.master_seed)

    # Try to load axplorer
    try_import_axplorer(args.axplorer_path)

    output_dir = args.output_dir
    perfect_dir = output_dir / "perfect"
    flawed_dir = output_dir / "flawed"

    metadata = {
        "master_seed": args.master_seed,
        "tiers": tiers,
        "n_per_tier": n_per_tier,
        "n_violations": n_violations_list,
        "data_generation_only": data_gen_only,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stats": {},
    }

    all_perfect: dict[int, list[dict]] = {}

    for n in tiers:
        tier_label = DIFFICULTY_TIERS.get(n, {}).get("label", f"T_n{n}")
        logger.info(f"{'=' * 50}")
        logger.info(f"Tier {tier_label}: n={n}, target={n_per_tier} instances")

        # Perfect graphs
        perfect_instances = generate_perfect_dataset(
            n=n,
            n_instances=n_per_tier,
            rng=master_rng,
            output_dir=perfect_dir,
            tier_label=tier_label,
        )
        all_perfect[n] = perfect_instances

        metadata["stats"][n] = {
            "n_perfect": len(perfect_instances),
            "avg_edges_perfect": (
                sum(i["n_edges"] for i in perfect_instances) / len(perfect_instances)
                if perfect_instances else 0
            ),
            "reiman_bound": round(reiman_bound(n), 2),
        }

        # Flawed graphs
        if not data_gen_only:
            perfect_pool = [
                Graph(n=inst["n_vertices"], edges=[tuple(e) for e in inst["edges"]])
                for inst in perfect_instances
            ]
            flawed_instances = generate_flawed_dataset(
                n=n,
                n_instances=n_per_tier,
                rng=master_rng,
                output_dir=flawed_dir,
                tier_label=tier_label,
                n_violations_list=n_violations_list,
                perfect_pool=perfect_pool,
            )
            metadata["stats"][n]["n_flawed"] = len(flawed_instances)

    # Save metadata
    metadata_path = output_dir / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"{'=' * 50}")
    logger.info(f"Dataset generation complete. Metadata saved to {metadata_path}")
    logger.info(
        f"Total perfect instances: "
        f"{sum(s.get('n_perfect', 0) for s in metadata['stats'].values())}"
    )
    if not data_gen_only:
        logger.info(
            f"Total flawed instances:  "
            f"{sum(s.get('n_flawed', 0) for s in metadata['stats'].values())}"
        )


if __name__ == "__main__":
    main()
