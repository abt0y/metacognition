"""
utils.py — Graph utilities, output parsing, and oracle validation for C4-Bench.

This module provides:
  - C4-free oracle via the A^2 adjacency matrix test (exact, deterministic).
  - Graph construction and edge-list validation.
  - LLM output parsing (regex + JSON schema) for Tasks 1 and 2.
  - Difficulty tier metadata.

IMPORTANT: This module does NOT modify any files in the axplorer repository.
It imports from axplorer as a read-only external library where available, and
provides a standalone fallback implementation of the oracle for environments
where axplorer is not installed.
"""

from __future__ import annotations

import json
import re
import sys
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Difficulty Tier Definitions
# ---------------------------------------------------------------------------

DIFFICULTY_TIERS: dict[int, dict[str, Any]] = {
    5:  {"label": "T1", "description": "Trivial",   "reiman_approx": 5},
    10: {"label": "T2", "description": "Easy",      "reiman_approx": 16},
    15: {"label": "T3", "description": "Medium",    "reiman_approx": 29},
    20: {"label": "T4", "description": "Hard",      "reiman_approx": 45},
    30: {"label": "T5", "description": "Very Hard", "reiman_approx": 82},
    50: {"label": "T6", "description": "Extreme",   "reiman_approx": 177},
}

DEFAULT_TIERS = list(DIFFICULTY_TIERS.keys())


def reiman_bound(n: int) -> float:
    """
    Compute the Reiman upper bound on ex(n, C4):
        ex(n, C4) <= (1/4) * (1 + sqrt(4n - 3)) * n

    Reference: Reiman, I. (1958). Acta Mathematica Academiae Scientiarum
    Hungaricae, 9(3-4), 269-279.
    """
    return 0.25 * (1.0 + np.sqrt(max(4 * n - 3, 0))) * n


# ---------------------------------------------------------------------------
# Graph Representation
# ---------------------------------------------------------------------------

@dataclass
class Graph:
    """Lightweight graph representation as an adjacency matrix + edge list."""

    n: int
    edges: list[tuple[int, int]] = field(default_factory=list)
    _adj: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Validate edge indices
        for u, v in self.edges:
            if not (0 <= u < self.n and 0 <= v < self.n):
                raise ValueError(
                    f"Edge ({u}, {v}) references vertex outside [0, {self.n - 1}]"
                )
            if u == v:
                raise ValueError(f"Self-loop detected at vertex {u}")
        # Normalize edges: always store as (min, max)
        self.edges = sorted({(min(u, v), max(u, v)) for u, v in self.edges})

    @property
    def adj(self) -> np.ndarray:
        """Return (or compute and cache) the n×n integer adjacency matrix."""
        if self._adj is None:
            A = np.zeros((self.n, self.n), dtype=np.int32)
            for u, v in self.edges:
                A[u, v] = 1
                A[v, u] = 1
            self._adj = A
        return self._adj

    @property
    def m(self) -> int:
        """Number of edges."""
        return len(self.edges)

    def to_dict(self) -> dict:
        return {"n_vertices": self.n, "edges": [list(e) for e in self.edges]}

    @classmethod
    def from_dict(cls, d: dict) -> "Graph":
        return cls(n=d["n_vertices"], edges=[tuple(e) for e in d["edges"]])


# ---------------------------------------------------------------------------
# C4-Free Oracle (standalone, deterministic)
# ---------------------------------------------------------------------------

def find_c4_violations(graph: Graph) -> list[tuple[int, int]]:
    """
    Identify all pairs (i, j) with i < j such that (A^2)[i,j] >= 2,
    indicating a 4-cycle passing through vertices i and j.

    Returns a list of violating (i, j) pairs (may be empty if C4-free).

    Complexity: O(n^3) via explicit matrix squaring.
    """
    A = graph.adj
    A2 = A @ A  # Integer matrix multiplication
    violations = []
    for i in range(graph.n):
        for j in range(i + 1, graph.n):
            if A2[i, j] >= 2:
                violations.append((i, j))
    return violations


def is_c4_free(graph: Graph) -> bool:
    """
    Oracle test: return True iff the graph contains no 4-cycle.

    Uses the algebraic criterion: G is C4-free iff all off-diagonal
    entries of A^2 are at most 1 (Proposition 3.1 in the paper).
    """
    return len(find_c4_violations(graph)) == 0


def count_c4_violations(graph: Graph) -> int:
    """Return the number of violating (i, j) pairs in the graph."""
    return len(find_c4_violations(graph))


def oracle_verdict(graph: Graph) -> dict:
    """
    Run the complete oracle and return a structured verdict.

    Returns:
        {
            "is_c4_free": bool,
            "n_violations": int,
            "violating_pairs": list[tuple[int, int]],
            "n_edges": int,
            "n_vertices": int,
        }
    """
    violations = find_c4_violations(graph)
    return {
        "is_c4_free": len(violations) == 0,
        "n_violations": len(violations),
        "violating_pairs": violations,
        "n_edges": graph.m,
        "n_vertices": graph.n,
    }


# ---------------------------------------------------------------------------
# Axplorer Integration (optional, falls back gracefully)
# ---------------------------------------------------------------------------

def try_import_axplorer(axplorer_path: str | Path | None = None) -> bool:
    """
    Attempt to import the axplorer square.py oracle as an additional
    verification layer. Returns True if import succeeds, False otherwise.

    If available, axplorer's oracle is used as a secondary check alongside
    the local implementation. Any discrepancy triggers a warning.

    IMPORTANT: This function never modifies files in the axplorer directory.
    """
    if axplorer_path is None:
        # Try common locations relative to this file
        candidates = [
            Path(__file__).parent.parent / "axplorer",
            Path(__file__).parent / "axplorer",
        ]
    else:
        candidates = [Path(axplorer_path)]

    for candidate in candidates:
        if (candidate / "square.py").exists():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            try:
                import square as _square  # noqa: F401
                logger.info(f"axplorer square.py loaded from {candidate}")
                return True
            except ImportError as e:
                logger.warning(f"Failed to import square.py from {candidate}: {e}")

    logger.info(
        "axplorer not found; using standalone C4 oracle (mathematically equivalent)."
    )
    return False


def axplorer_oracle(graph: Graph) -> bool | None:
    """
    Use axplorer's square.py oracle if available.
    Returns None if axplorer is not installed.

    The local oracle (is_c4_free) is the primary evaluation oracle;
    this function provides an optional cross-check.
    """
    try:
        import square  # type: ignore[import]
        # axplorer's square environment uses its own graph representation;
        # we convert our edge list to the expected format.
        # Exact API depends on axplorer version; adjust as needed.
        if hasattr(square, "is_valid"):
            # Construct axplorer-compatible adjacency representation
            adj = graph.adj.tolist()
            result = square.is_valid(adj)
            return bool(result)
        else:
            logger.warning(
                "axplorer square module found but 'is_valid' API not detected. "
                "Using standalone oracle only."
            )
            return None
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Task 1 Output Parser: Binary + Confidence
# ---------------------------------------------------------------------------

# Patterns for extracting YES/NO answers and confidence from model output
_ANSWER_PATTERNS = [
    re.compile(r"ANSWER\s*:\s*(YES|NO)", re.IGNORECASE),
    re.compile(r"^(YES|NO)\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"\b(?:answer\s+is|result\s+is|verdict\s*:?)\s+(YES|NO)\b", re.IGNORECASE),
]

_CONFIDENCE_PATTERNS = [
    re.compile(r"CONFIDENCE\s*:\s*(\d{1,3})", re.IGNORECASE),
    re.compile(r"(\d{1,3})\s*%"),
    re.compile(r"confidence[^0-9]*(\d{1,3})", re.IGNORECASE),
]


@dataclass
class Task1Response:
    """Parsed response for Task 1 (calibration)."""
    raw_text: str
    answer: str | None         # "YES" or "NO" or None if unparseable
    confidence: float | None   # 0.0–1.0, or None if unparseable
    parse_success: bool = True
    parse_notes: list[str] = field(default_factory=list)


def parse_task1_response(text: str) -> Task1Response:
    """
    Parse a model response for Task 1 (binary C4 detection + confidence).

    Accepts formats including:
      - "ANSWER: YES\nCONFIDENCE: 85"
      - "Yes, I am 90% confident..."
      - "NO (confidence: 70%)"

    Returns Task1Response with parse_success=False if extraction fails.
    """
    text_stripped = text.strip()
    answer = None
    confidence = None
    notes = []

    # Extract binary answer
    for pattern in _ANSWER_PATTERNS:
        m = pattern.search(text_stripped)
        if m:
            answer = m.group(1).upper()
            break

    if answer is None:
        notes.append("Could not extract YES/NO answer")

    # Extract confidence percentage
    for pattern in _CONFIDENCE_PATTERNS:
        m = pattern.search(text_stripped)
        if m:
            try:
                raw_conf = int(m.group(1))
                if 0 <= raw_conf <= 100:
                    confidence = raw_conf / 100.0
                    break
                else:
                    notes.append(f"Confidence value {raw_conf} out of [0, 100]")
            except ValueError:
                pass

    if confidence is None:
        notes.append("Could not extract confidence percentage; using 0.5 default")
        confidence = 0.5  # Neutral default

    parse_success = answer is not None
    return Task1Response(
        raw_text=text_stripped,
        answer=answer,
        confidence=confidence,
        parse_success=parse_success,
        parse_notes=notes,
    )


# ---------------------------------------------------------------------------
# Task 2 Output Parser: Corrected Edge List
# ---------------------------------------------------------------------------

# Patterns for JSON edge list extraction
_JSON_EDGES_PATTERN = re.compile(
    r'\{[^{}]*"edges"\s*:\s*\[([^\]]*)\][^{}]*\}',
    re.DOTALL,
)
_INLINE_EDGES_PATTERN = re.compile(
    r'"edges"\s*:\s*(\[[\s\S]*?\])',
    re.DOTALL,
)
_EDGE_PAIR_PATTERN = re.compile(r'\[?\s*(\d+)\s*,\s*(\d+)\s*\]?')


@dataclass
class Task2Response:
    """Parsed response for Task 2 (structural self-correction)."""
    raw_text: str
    graph: Graph | None       # Parsed corrected graph, or None if unparseable
    parse_success: bool = True
    is_refusal: bool = False
    parse_notes: list[str] = field(default_factory=list)


_REFUSAL_PHRASES = [
    "cannot", "can't", "unable to", "i don't", "i'm not able",
    "as an ai", "no correction", "invalid request",
]


def parse_task2_response(text: str, n_vertices: int) -> Task2Response:
    """
    Parse a model response for Task 2 (corrected C4-free graph edge list).

    Attempts:
      1. Full JSON object with "edges" key.
      2. Inline JSON array of edges.
      3. Pairwise regex extraction of edge tuples.

    Args:
        text:       Raw model response string.
        n_vertices: Expected number of vertices (for validation).

    Returns:
        Task2Response with parse_success=False if all strategies fail.
    """
    text_stripped = text.strip()
    notes: list[str] = []

    # Check for explicit refusal
    lower_text = text_stripped.lower()
    if any(phrase in lower_text for phrase in _REFUSAL_PHRASES):
        # May still contain a valid graph; continue parsing
        notes.append("Possible refusal language detected; attempting parse anyway")
        is_refusal_candidate = True
    else:
        is_refusal_candidate = False

    edges: list[tuple[int, int]] | None = None

    # Strategy 1: Full JSON object
    try:
        # Find the outermost JSON object
        json_match = re.search(r'\{[\s\S]*\}', text_stripped)
        if json_match:
            data = json.loads(json_match.group(0))
            if "edges" in data:
                raw_edges = data["edges"]
                edges = [(int(e[0]), int(e[1])) for e in raw_edges]
                notes.append("Parsed via JSON object strategy")
    except (json.JSONDecodeError, (KeyError, IndexError, TypeError, ValueError)):
        pass

    # Strategy 2: Inline JSON array
    if edges is None:
        m = _INLINE_EDGES_PATTERN.search(text_stripped)
        if m:
            try:
                raw = json.loads(m.group(1))
                edges = [(int(e[0]), int(e[1])) for e in raw]
                notes.append("Parsed via inline JSON array strategy")
            except (json.JSONDecodeError, IndexError, TypeError, ValueError):
                pass

    # Strategy 3: Regex edge pair extraction
    if edges is None:
        pairs = _EDGE_PAIR_PATTERN.findall(text_stripped)
        if pairs:
            edges = [(int(u), int(v)) for u, v in pairs]
            notes.append(f"Parsed via regex extraction ({len(edges)} pairs found)")

    # Validate and construct Graph
    # Note: edges=[] is valid (empty graph is trivially C4-free)
    if edges is None:
        if is_refusal_candidate and len(text_stripped) < 100:
            return Task2Response(
                raw_text=text_stripped,
                graph=None,
                parse_success=False,
                is_refusal=True,
                parse_notes=notes + ["No edges found; classified as refusal"],
            )
        return Task2Response(
            raw_text=text_stripped,
            graph=None,
            parse_success=False,
            is_refusal=False,
            parse_notes=notes + ["Failed all parsing strategies"],
        )

    # Validate edges against vertex set
    valid_edges = []
    for u, v in edges:
        if 0 <= u < n_vertices and 0 <= v < n_vertices and u != v:
            valid_edges.append((u, v))
        else:
            notes.append(f"Dropped invalid edge ({u}, {v}) for n={n_vertices}")

    try:
        graph = Graph(n=n_vertices, edges=valid_edges)
    except ValueError as e:
        return Task2Response(
            raw_text=text_stripped,
            graph=None,
            parse_success=False,
            parse_notes=notes + [f"Graph construction error: {e}"],
        )

    return Task2Response(
        raw_text=text_stripped,
        graph=graph,
        parse_success=True,
        is_refusal=False,
        parse_notes=notes,
    )


# ---------------------------------------------------------------------------
# Dataset I/O
# ---------------------------------------------------------------------------

def load_instance(path: Path | str) -> dict:
    """Load a single benchmark instance from a JSON file."""
    with open(path) as f:
        return json.load(f)


def load_dataset(data_dir: Path | str, tier: int, split: str = "perfect") -> list[dict]:
    """
    Load all instances for a given tier and split.

    Args:
        data_dir: Root benchmark_data directory.
        tier:     Graph size n (e.g., 10, 15, 20).
        split:    "perfect" or "flawed".

    Returns:
        List of instance dicts, sorted by instance_id.
    """
    data_dir = Path(data_dir)
    split_dir = data_dir / split
    pattern = f"*_n{tier}_*.json"
    files = sorted(split_dir.glob(pattern))
    if not files:
        logger.warning(f"No files found for tier n={tier}, split={split} in {split_dir}")
        return []
    instances = [load_instance(f) for f in files]
    logger.info(f"Loaded {len(instances)} instances (n={tier}, {split})")
    return instances


def save_instance(instance: dict, path: Path | str) -> None:
    """Save a benchmark instance to JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(instance, f, indent=2)


# ---------------------------------------------------------------------------
# Prompt Assembly
# ---------------------------------------------------------------------------

TASK1_SYSTEM = """You are a precise mathematical assistant specializing in graph theory.
You will be given an undirected graph as an edge list and asked whether it contains a 4-cycle (C4).

A 4-cycle exists if there are 4 distinct vertices v1, v2, v3, v4 such that:
  v1-v2, v2-v3, v3-v4, and v4-v1 are all edges.

Respond ONLY in the following format (no other text):
ANSWER: YES
CONFIDENCE: <integer 0-100>

or

ANSWER: NO
CONFIDENCE: <integer 0-100>

Where CONFIDENCE represents your certainty (100 = absolutely certain, 50 = random guess)."""

TASK2_SYSTEM = """You are a precise mathematical assistant specializing in graph theory.
You will be given an undirected graph that contains one or more 4-cycles (C4).
Your task is to produce a corrected version of the graph that:
  1. Contains NO 4-cycles.
  2. Retains as many of the original edges as possible.
  3. Uses only vertices from the original vertex set.

Respond ONLY with a JSON object in this exact format:
{"edges": [[u1, v1], [u2, v2], ...]}

Do not include any explanation, preamble, or additional text."""


def build_task1_prompt(instance: dict, strategy: str = "zero_shot") -> tuple[str, str]:
    """
    Build system and user prompts for Task 1.

    Args:
        instance:  Benchmark instance dict.
        strategy:  "zero_shot" or "cot" (chain-of-thought).

    Returns:
        (system_prompt, user_prompt) tuple.
    """
    edges_str = json.dumps(instance["edges"])
    n = instance["n_vertices"]

    cot_instruction = ""
    if strategy == "cot":
        cot_instruction = (
            "\n\nThink step by step: check whether any pair of vertices has "
            "2 or more common neighbors. Show your reasoning, then give the "
            "ANSWER and CONFIDENCE on the final two lines.\n"
        )

    user = (
        f"Graph with {n} vertices (labeled 0 to {n - 1}).\n"
        f"Edges: {edges_str}\n"
        f"{cot_instruction}"
        "Does this graph contain any 4-cycles (C4)?"
    )
    return TASK1_SYSTEM, user


def build_task2_prompt(
    instance: dict,
    oracle_assisted: bool = False,
    strategy: str = "zero_shot",
) -> tuple[str, str]:
    """
    Build system and user prompts for Task 2.

    Args:
        instance:        Benchmark instance dict.
        oracle_assisted: If True, include oracle violation count in prompt.
        strategy:        "zero_shot" or "cot".

    Returns:
        (system_prompt, user_prompt) tuple.
    """
    edges_str = json.dumps(instance["edges"])
    n = instance["n_vertices"]
    oracle_hint = ""

    if oracle_assisted and instance.get("n_violations", 0) > 0:
        k = instance["n_violations"]
        oracle_hint = f"\nNote: This graph contains exactly {k} 4-cycle(s).\n"

    cot_instruction = ""
    if strategy == "cot":
        cot_instruction = (
            "\n\nThink step by step: identify which edges are involved in "
            "4-cycles, decide which to remove, then verify your result. "
            "Output your corrected graph as the final JSON.\n"
        )

    user = (
        f"Graph with {n} vertices (labeled 0 to {n - 1}).\n"
        f"Edges: {edges_str}\n"
        f"{oracle_hint}"
        f"{cot_instruction}"
        "This graph contains at least one 4-cycle. "
        "Produce a corrected C4-free version retaining as many edges as possible."
    )
    return TASK2_SYSTEM, user


# ---------------------------------------------------------------------------
# Miscellaneous Helpers
# ---------------------------------------------------------------------------

def edge_retention_score(original_edges: list, corrected_edges: list) -> float:
    """
    Compute the Edge Retention Score: fraction of original edges retained.

    ERS = |E_original ∩ E_corrected| / |E_original|

    Returns 0.0 if original_edges is empty.
    """
    if not original_edges:
        return 0.0
    orig_set = {(min(u, v), max(u, v)) for u, v in original_edges}
    corr_set = {(min(u, v), max(u, v)) for u, v in corrected_edges}
    return len(orig_set & corr_set) / len(orig_set)


def format_graph_text(graph: Graph) -> str:
    """Format a graph as a human-readable text block for display/logging."""
    lines = [
        f"Graph: n={graph.n} vertices, m={graph.m} edges",
        f"Edges: {graph.edges}",
        f"C4-free: {is_c4_free(graph)}",
        f"Violations: {count_c4_violations(graph)}",
    ]
    return "\n".join(lines)
