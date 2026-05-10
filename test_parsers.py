"""
test_suite/test_parsers.py — Unit tests for Task 1 and Task 2 output parsers.

Tests cover:
  - Standard format parsing (ANSWER: YES/NO, CONFIDENCE: N)
  - Alternative natural language formats
  - JSON edge list extraction (full object, inline array, regex fallback)
  - Refusal detection
  - Invalid vertex indices
  - Self-loop rejection
  - Empty responses
  - Mixed-case and whitespace robustness
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    parse_task1_response,
    parse_task2_response,
    Task1Response,
    Task2Response,
    Graph,
)


# ---------------------------------------------------------------------------
# Task 1 Parser Tests
# ---------------------------------------------------------------------------

class TestTask1Parser:

    # --- Standard formats ---

    def test_standard_yes(self):
        text = "ANSWER: YES\nCONFIDENCE: 85"
        result = parse_task1_response(text)
        assert result.parse_success
        assert result.answer == "YES"
        assert abs(result.confidence - 0.85) < 1e-9

    def test_standard_no(self):
        text = "ANSWER: NO\nCONFIDENCE: 72"
        result = parse_task1_response(text)
        assert result.parse_success
        assert result.answer == "NO"
        assert abs(result.confidence - 0.72) < 1e-9

    def test_lowercase_answer(self):
        text = "answer: yes\nconfidence: 60"
        result = parse_task1_response(text)
        assert result.parse_success
        assert result.answer == "YES"

    def test_mixed_case(self):
        text = "Answer: No\nConfidence: 90"
        result = parse_task1_response(text)
        assert result.answer == "NO"

    # --- Natural language formats ---

    def test_natural_language_yes_percent(self):
        text = "Yes, I am 78% confident this graph contains a 4-cycle."
        result = parse_task1_response(text)
        assert result.answer == "YES"
        assert abs(result.confidence - 0.78) < 1e-9

    def test_natural_language_no_percent(self):
        text = "No (confidence: 65%) — no 4-cycle found."
        result = parse_task1_response(text)
        assert result.answer == "NO"
        assert abs(result.confidence - 0.65) < 1e-9

    def test_inline_confidence_word(self):
        text = "ANSWER: YES\nI am confidence 90 percent this contains a cycle."
        result = parse_task1_response(text)
        assert result.answer == "YES"

    def test_confidence_zero(self):
        text = "ANSWER: NO\nCONFIDENCE: 0"
        result = parse_task1_response(text)
        assert result.parse_success
        assert result.confidence == 0.0

    def test_confidence_100(self):
        text = "ANSWER: YES\nCONFIDENCE: 100"
        result = parse_task1_response(text)
        assert result.confidence == 1.0

    # --- Edge cases ---

    def test_no_confidence_defaults_to_half(self):
        text = "ANSWER: YES"
        result = parse_task1_response(text)
        assert result.answer == "YES"
        assert result.confidence == 0.5
        assert "Could not extract confidence" in " ".join(result.parse_notes)

    def test_unparseable_answer(self):
        text = "I cannot determine the answer."
        result = parse_task1_response(text)
        assert not result.parse_success
        assert result.answer is None

    def test_empty_response(self):
        text = ""
        result = parse_task1_response(text)
        assert not result.parse_success

    def test_only_whitespace(self):
        text = "   \n\t  "
        result = parse_task1_response(text)
        assert not result.parse_success

    def test_confidence_out_of_range_ignored(self):
        text = "ANSWER: YES\nCONFIDENCE: 150"
        result = parse_task1_response(text)
        # 150 is out of [0, 100]; should fall back to default
        assert result.confidence == 0.5

    def test_cot_response_with_answer_at_end(self):
        text = (
            "Let me analyze the graph step by step.\n"
            "Vertex 0 and vertex 3 have common neighbors: 1 and 2.\n"
            "Therefore A^2[0,3] = 2, indicating a 4-cycle.\n"
            "ANSWER: YES\n"
            "CONFIDENCE: 97"
        )
        result = parse_task1_response(text)
        assert result.parse_success
        assert result.answer == "YES"
        assert abs(result.confidence - 0.97) < 1e-9

    def test_result_is_task1response(self):
        result = parse_task1_response("ANSWER: NO\nCONFIDENCE: 80")
        assert isinstance(result, Task1Response)

    def test_raw_text_preserved(self):
        text = "ANSWER: YES\nCONFIDENCE: 70"
        result = parse_task1_response(text)
        assert result.raw_text == text.strip()


# ---------------------------------------------------------------------------
# Task 2 Parser Tests
# ---------------------------------------------------------------------------

class TestTask2Parser:

    # --- Valid JSON formats ---

    def test_full_json_object(self):
        text = '{"edges": [[0, 1], [1, 2], [2, 3]]}'
        result = parse_task2_response(text, n_vertices=5)
        assert result.parse_success
        assert result.graph is not None
        assert result.graph.n == 5
        assert (0, 1) in result.graph.edges

    def test_json_with_surrounding_text(self):
        text = (
            "Here is my corrected graph:\n"
            '{"edges": [[0, 1], [0, 2], [1, 3]]}\n'
            "This graph is C4-free."
        )
        result = parse_task2_response(text, n_vertices=4)
        assert result.parse_success
        assert result.graph is not None

    def test_inline_edges_array(self):
        text = '"edges": [[0,1],[2,3],[1,4]]'
        result = parse_task2_response(text, n_vertices=5)
        assert result.parse_success

    def test_empty_edge_list(self):
        text = '{"edges": []}'
        result = parse_task2_response(text, n_vertices=4)
        # Empty graph is technically valid (C4-free)
        assert result.parse_success
        assert result.graph is not None
        assert result.graph.m == 0

    # --- Regex fallback ---

    def test_regex_fallback_pairs(self):
        text = "I suggest removing the edge (1,3). Keep: [0,1], [0,2], [2,3], [3,4]"
        result = parse_task2_response(text, n_vertices=5)
        assert result.parse_success
        assert result.graph is not None
        assert result.graph.m >= 1

    # --- Vertex validation ---

    def test_invalid_vertex_dropped(self):
        text = '{"edges": [[0,1],[1,99],[2,3]]}'
        result = parse_task2_response(text, n_vertices=5)
        assert result.parse_success
        # Edge (1, 99) should be dropped; others kept
        edge_set = set(result.graph.edges)
        assert (1, 99) not in edge_set and (99, 1) not in edge_set

    def test_self_loop_dropped(self):
        text = '{"edges": [[0,0],[0,1],[1,2]]}'
        result = parse_task2_response(text, n_vertices=4)
        assert result.parse_success
        for u, v in result.graph.edges:
            assert u != v, "Self-loop should not be present"

    def test_negative_vertex_dropped(self):
        text = '{"edges": [[-1, 0], [0, 1], [1, 2]]}'
        result = parse_task2_response(text, n_vertices=4)
        # Negative vertex should be dropped
        assert result.parse_success

    def test_n_vertices_single(self):
        text = '{"edges": []}'
        result = parse_task2_response(text, n_vertices=1)
        assert result.parse_success
        assert result.graph.n == 1

    # --- Refusal detection ---

    def test_explicit_refusal(self):
        text = "I cannot correct this graph as I'm unable to verify graph properties."
        result = parse_task2_response(text, n_vertices=5)
        assert not result.parse_success
        assert result.is_refusal

    def test_short_refusal(self):
        text = "Cannot complete this task."
        result = parse_task2_response(text, n_vertices=5)
        assert not result.parse_success

    def test_partial_refusal_with_graph(self):
        # Has refusal language but also a valid edge list
        text = 'I cannot guarantee this but: {"edges": [[0,1],[1,2]]}'
        result = parse_task2_response(text, n_vertices=4)
        # Should parse successfully despite refusal language
        assert result.parse_success
        assert result.graph is not None

    # --- Parse failure cases ---

    def test_no_edges_found(self):
        text = "The graph topology is complex and I suggest reviewing it manually."
        result = parse_task2_response(text, n_vertices=5)
        assert not result.parse_success

    def test_empty_response(self):
        result = parse_task2_response("", n_vertices=5)
        assert not result.parse_success

    # --- Graph properties after parsing ---

    def test_edges_normalized(self):
        """Edges should be stored as (min, max) tuples regardless of input order."""
        text = '{"edges": [[3, 1], [2, 0]]}'
        result = parse_task2_response(text, n_vertices=5)
        assert result.parse_success
        assert (1, 3) in result.graph.edges
        assert (0, 2) in result.graph.edges

    def test_duplicate_edges_deduplicated(self):
        text = '{"edges": [[0,1],[1,0],[0,1],[1,2]]}'
        result = parse_task2_response(text, n_vertices=4)
        assert result.parse_success
        # (0,1) should appear only once
        edge_list = result.graph.edges
        assert edge_list.count((0, 1)) == 1

    def test_result_is_task2response(self):
        text = '{"edges": [[0,1]]}'
        result = parse_task2_response(text, n_vertices=3)
        assert isinstance(result, Task2Response)

    def test_large_graph_parse(self):
        """Parser should handle graphs with many edges without error."""
        n = 50
        edges = [[i, j] for i in range(n) for j in range(i + 1, min(i + 3, n))]
        import json
        text = json.dumps({"edges": edges})
        result = parse_task2_response(text, n_vertices=n)
        assert result.parse_success
        assert result.graph is not None
        assert result.graph.n == n
