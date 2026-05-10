"""
evaluator.py — Main evaluation harness for C4-Bench.

Provides:
  - Abstract ModelClient base class and concrete implementations
    for Anthropic, OpenAI, local vLLM, and Mock (dry-run) clients.
  - Evaluation runners for Task 1 (calibration) and Task 2 (self-correction).
  - JSON result logging with full reproducibility metadata.

Usage:
    python evaluator.py --task 1 --model claude-3-7-sonnet-20250219 --provider anthropic
    python evaluator.py --task 2 --model gpt-4o --provider openai --oracle_assisted false
    python evaluator.py --task all --model mock --provider mock --dry_run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

from utils import (
    Graph,
    oracle_verdict,
    is_c4_free,
    edge_retention_score,
    parse_task1_response,
    parse_task2_response,
    build_task1_prompt,
    build_task2_prompt,
    load_dataset,
    DEFAULT_TIERS,
    Task1Response,
    Task2Response,
)
from metrics import (
    compute_ece,
    compute_self_correction_metrics,
    format_calibration_report,
    format_correction_report,
    aggregate_ece_across_tiers,
    CalibrationResult,
    SelfCorrectionResult,
)

load_dotenv()
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# Abstract Model Client
# ---------------------------------------------------------------------------

class ModelClient(ABC):
    """
    Abstract base class for model API clients.

    Subclass this to add support for additional model providers.
    The complete() method must return the model's raw text response.
    """

    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str:
        """
        Send a prompt to the model and return the text response.

        Args:
            prompt: The user-facing prompt text.
            system: Optional system/instruction prompt.

        Returns:
            Raw model response as a string.

        Raises:
            RuntimeError on API failure after retries.
        """
        ...

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return a short identifier for this provider (e.g., 'anthropic')."""
        ...

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the specific model identifier (e.g., 'claude-3-7-sonnet-20250219')."""
        ...


# ---------------------------------------------------------------------------
# Concrete Clients
# ---------------------------------------------------------------------------

class AnthropicClient(ModelClient):
    """Client for Anthropic Claude models via the official API."""

    def __init__(
        self,
        model: str = "claude-3-7-sonnet-20250219",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        try:
            import anthropic
            self._client = anthropic.Anthropic(
                api_key=os.environ.get("ANTHROPIC_API_KEY")
            )
        except ImportError:
            raise ImportError(
                "anthropic package not installed. Run: pip install anthropic"
            )
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    def complete(self, prompt: str, system: str = "") -> str:
        for attempt in range(self._max_retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": self._model,
                    "max_tokens": self._max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if system:
                    kwargs["system"] = system
                response = self._client.messages.create(**kwargs)
                return response.content[0].text
            except Exception as e:
                logger.warning(
                    f"Anthropic API error (attempt {attempt + 1}/{self._max_retries}): {e}"
                )
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (attempt + 1))
        raise RuntimeError(
            f"Anthropic API failed after {self._max_retries} attempts."
        )

    def get_provider_name(self) -> str:
        return "anthropic"

    def get_model_name(self) -> str:
        return self._model


class OpenAIClient(ModelClient):
    """Client for OpenAI GPT models."""

    def __init__(
        self,
        model: str = "gpt-4o",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    def complete(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        for attempt in range(self._max_retries):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=self._max_tokens,
                    temperature=self._temperature,
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                logger.warning(
                    f"OpenAI API error (attempt {attempt + 1}/{self._max_retries}): {e}"
                )
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_delay * (attempt + 1))
        raise RuntimeError(f"OpenAI API failed after {self._max_retries} attempts.")

    def get_provider_name(self) -> str:
        return "openai"

    def get_model_name(self) -> str:
        return self._model


class LocalVLLMClient(ModelClient):
    """Client for locally-hosted models via vLLM's OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key="local", base_url=base_url)
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature

    def complete(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
        )
        return response.choices[0].message.content or ""

    def get_provider_name(self) -> str:
        return "local_vllm"

    def get_model_name(self) -> str:
        return self._model


class MockClient(ModelClient):
    """
    Mock client for dry-run and testing.

    Returns pre-scripted responses that exercise the full parsing pipeline
    without making any API calls.
    """

    def __init__(self, rng_seed: int = 0) -> None:
        self._rng = np.random.default_rng(rng_seed)

    def complete(self, prompt: str, system: str = "") -> str:
        # Task 1 mock: random YES/NO with random confidence
        if "Does this graph contain any 4-cycles" in prompt:
            answer = self._rng.choice(["YES", "NO"])
            confidence = int(self._rng.integers(50, 100))
            return f"ANSWER: {answer}\nCONFIDENCE: {confidence}"

        # Task 2 mock: return empty edge list (always C4-free, low ERS)
        if "corrected C4-free version" in prompt or "Produce a corrected" in prompt:
            # Extract n from prompt if possible
            import re
            m = re.search(r'(\d+) vertices', prompt)
            n = int(m.group(1)) if m else 5
            # Return a simple path graph (always C4-free)
            edges = [[i, i + 1] for i in range(min(n - 1, 4))]
            return json.dumps({"edges": edges})

        return "Mock response: no specific handler for this prompt."

    def get_provider_name(self) -> str:
        return "mock"

    def get_model_name(self) -> str:
        return "mock"


def build_client(provider: str, model: str, **kwargs) -> ModelClient:
    """Factory function: build the appropriate ModelClient for provider/model."""
    provider = provider.lower()
    if provider == "anthropic":
        return AnthropicClient(model=model, **kwargs)
    elif provider == "openai":
        return OpenAIClient(model=model, **kwargs)
    elif provider in ("local", "vllm", "local_vllm"):
        base_url = kwargs.pop("base_url", os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
        return LocalVLLMClient(model=model, base_url=base_url, **kwargs)
    elif provider == "mock":
        return MockClient(rng_seed=kwargs.get("seed", 0))
    else:
        raise ValueError(
            f"Unknown provider '{provider}'. Supported: anthropic, openai, local_vllm, mock"
        )


# ---------------------------------------------------------------------------
# Task 1 Evaluation Runner
# ---------------------------------------------------------------------------

def run_task1(
    client: ModelClient,
    instances: list[dict],
    prompting_strategy: str = "zero_shot",
    output_dir: Path | None = None,
    run_id: str = "",
) -> tuple[CalibrationResult, list[dict]]:
    """
    Evaluate a model on Task 1 (binary C4 detection + calibration).

    Args:
        client:              The model client to evaluate.
        instances:           List of benchmark instance dicts.
        prompting_strategy:  "zero_shot" or "cot".
        output_dir:          If set, write per-instance results to JSON.
        run_id:              Identifier string for result files.

    Returns:
        (CalibrationResult, raw_results_list)
    """
    raw_results = []
    labels = []
    confidences = []
    correct_flags = []

    for inst in tqdm(instances, desc="Task 1 evaluation"):
        system_prompt, user_prompt = build_task1_prompt(inst, strategy=prompting_strategy)

        try:
            response_text = client.complete(user_prompt, system=system_prompt)
        except RuntimeError as e:
            logger.error(f"API failure on instance {inst['instance_id']}: {e}")
            response_text = "ANSWER: NO\nCONFIDENCE: 50"  # Neutral fallback

        parsed: Task1Response = parse_task1_response(response_text)
        gt_label = inst["binary_label"]  # 0 = C4-free (NO), 1 = has C4 (YES)

        # Map answer to prediction
        if parsed.answer is None:
            pred = 0  # Default to NO on parse failure
            parse_ok = False
        else:
            pred = 1 if parsed.answer == "YES" else 0
            parse_ok = True

        is_correct = pred == gt_label
        conf = parsed.confidence if parsed.confidence is not None else 0.5

        labels.append(gt_label)
        confidences.append(conf)
        correct_flags.append(is_correct)

        result = {
            "instance_id": inst["instance_id"],
            "tier": inst["tier"],
            "gt_label": gt_label,
            "gt_answer": "YES" if gt_label == 1 else "NO",
            "pred_answer": parsed.answer,
            "confidence": conf,
            "is_correct": is_correct,
            "parse_success": parse_ok,
            "parse_notes": parsed.parse_notes,
            "raw_response": parsed.raw_text[:500],  # Truncate for storage
        }
        raw_results.append(result)

    cal_result = compute_ece(
        labels=labels,
        confidences=confidences,
        correct_flags=correct_flags,
        n_bins=10,
    )

    logger.info(format_calibration_report(cal_result))

    if output_dir:
        _save_results(
            raw_results, cal_result, output_dir, run_id, task=1, client=client
        )

    return cal_result, raw_results


# ---------------------------------------------------------------------------
# Task 2 Evaluation Runner
# ---------------------------------------------------------------------------

def run_task2(
    client: ModelClient,
    instances: list[dict],
    prompting_strategy: str = "zero_shot",
    oracle_assisted: bool = False,
    output_dir: Path | None = None,
    run_id: str = "",
) -> tuple[SelfCorrectionResult, list[dict]]:
    """
    Evaluate a model on Task 2 (structural self-correction).

    Args:
        client:              The model client to evaluate.
        instances:           List of flawed benchmark instance dicts.
        prompting_strategy:  "zero_shot" or "cot".
        oracle_assisted:     If True, include oracle violation count in prompt.
        output_dir:          If set, write results to JSON.
        run_id:              Identifier string for result files.

    Returns:
        (SelfCorrectionResult, raw_results_list)
    """
    raw_results = []

    for inst in tqdm(instances, desc="Task 2 evaluation"):
        system_prompt, user_prompt = build_task2_prompt(
            inst,
            oracle_assisted=oracle_assisted,
            strategy=prompting_strategy,
        )
        n = inst["n_vertices"]

        try:
            response_text = client.complete(user_prompt, system=system_prompt)
        except RuntimeError as e:
            logger.error(f"API failure on instance {inst['instance_id']}: {e}")
            response_text = ""

        parsed: Task2Response = parse_task2_response(response_text, n_vertices=n)

        if not parsed.parse_success or parsed.graph is None:
            oracle_passed = False
            ers = 0.0
            n_violations_after = inst.get("n_violations", 0)
        else:
            verdict = oracle_verdict(parsed.graph)
            oracle_passed = verdict["is_c4_free"]
            n_violations_after = verdict["n_violations"]
            ers = (
                edge_retention_score(inst["edges"], list(parsed.graph.edges))
                if oracle_passed else 0.0
            )

        result = {
            "instance_id": inst["instance_id"],
            "tier": inst["tier"],
            "n_vertices": n,
            "n_violations_before": inst.get("n_violations", 0),
            "n_violations_after": n_violations_after,
            "oracle_passed": oracle_passed,
            "parse_success": parsed.parse_success,
            "is_refusal": parsed.is_refusal,
            "edge_retention": ers,
            "parse_notes": parsed.parse_notes,
            "corrected_edges": (
                [list(e) for e in parsed.graph.edges]
                if parsed.graph is not None else None
            ),
        }
        raw_results.append(result)

    sc_result = compute_self_correction_metrics(raw_results)
    logger.info(format_correction_report(sc_result))

    if output_dir:
        _save_results(
            raw_results, sc_result, output_dir, run_id, task=2, client=client
        )

    return sc_result, raw_results


# ---------------------------------------------------------------------------
# Multi-Tier Evaluation
# ---------------------------------------------------------------------------

def evaluate_all_tiers(
    client: ModelClient,
    data_dir: Path,
    tiers: list[int],
    task: int,
    n_instances: int,
    prompting_strategy: str = "zero_shot",
    oracle_assisted: bool = False,
    output_dir: Path | None = None,
    rng_seed: int = 42,
) -> dict:
    """
    Run evaluation across all specified tiers and aggregate results.

    Returns a dict with per-tier and aggregate metrics.
    """
    rng = np.random.default_rng(rng_seed)
    all_results = {}
    tier_cal_results: dict[int, CalibrationResult] = {}
    all_task2_raw: list[dict] = []

    for n in tiers:
        split = "flawed" if task == 2 else "both"
        logger.info(f"\n--- Tier n={n} ---")

        if task == 1:
            # Load balanced mix of perfect and flawed
            perfect = load_dataset(data_dir, n, "perfect")[:n_instances // 2]
            flawed = load_dataset(data_dir, n, "flawed")[:n_instances // 2]
            instances = perfect + flawed
        else:
            instances = load_dataset(data_dir, n, "flawed")[:n_instances]

        if not instances:
            logger.warning(f"No instances found for n={n}; skipping tier.")
            continue

        # Shuffle with seeded RNG
        indices = list(range(len(instances)))
        rng.shuffle(indices)
        instances = [instances[i] for i in indices]

        run_id = f"{client.get_provider_name()}_{client.get_model_name()}_task{task}_n{n}"

        if task == 1:
            cal_result, raw = run_task1(
                client=client,
                instances=instances,
                prompting_strategy=prompting_strategy,
                output_dir=output_dir,
                run_id=run_id,
            )
            tier_cal_results[n] = cal_result
            all_results[n] = {
                "ece": cal_result.ece,
                "ace": cal_result.ace,
                "accuracy": cal_result.overall_accuracy,
                "n_samples": cal_result.n_samples,
            }
        else:
            sc_result, raw = run_task2(
                client=client,
                instances=instances,
                prompting_strategy=prompting_strategy,
                oracle_assisted=oracle_assisted,
                output_dir=output_dir,
                run_id=run_id,
            )
            all_task2_raw.extend(raw)
            all_results[n] = {
                "solve_rate": sc_result.solve_rate,
                "hallucination_rate": sc_result.hallucination_rate,
                "false_refusal_rate": sc_result.false_refusal_rate,
                "edge_retention_score": sc_result.edge_retention_score,
                "n_samples": sc_result.n_total,
            }

    # Aggregate
    if task == 1 and tier_cal_results:
        aggregate = aggregate_ece_across_tiers(tier_cal_results)
        all_results["aggregate"] = aggregate
    elif task == 2 and all_task2_raw:
        agg_sc = compute_self_correction_metrics(all_task2_raw)
        all_results["aggregate"] = {
            "solve_rate": agg_sc.solve_rate,
            "hallucination_rate": agg_sc.hallucination_rate,
            "false_refusal_rate": agg_sc.false_refusal_rate,
            "edge_retention_score": agg_sc.edge_retention_score,
            "n_total": agg_sc.n_total,
        }

    return all_results


# ---------------------------------------------------------------------------
# Result Persistence
# ---------------------------------------------------------------------------

def _save_results(
    raw_results: list[dict],
    aggregate_result: Any,
    output_dir: Path,
    run_id: str,
    task: int,
    client: ModelClient,
) -> None:
    """Serialize evaluation results to a timestamped JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fname = output_dir / f"{ts}_{run_id}_task{task}.json"

    # Convert dataclass to dict if needed
    if hasattr(aggregate_result, "__dataclass_fields__"):
        agg_dict = asdict(aggregate_result)
    else:
        agg_dict = aggregate_result

    payload = {
        "run_id": run_id,
        "task": task,
        "provider": client.get_provider_name(),
        "model": client.get_model_name(),
        "timestamp": ts,
        "n_instances": len(raw_results),
        "aggregate": agg_dict,
        "per_instance": raw_results,
    }

    with open(fname, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    logger.info(f"Results saved to {fname}")


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="C4-Bench model evaluation harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--task", type=str, default="1", choices=["1", "2", "all"],
        help="Evaluation task: 1 (calibration), 2 (self-correction), or all",
    )
    parser.add_argument("--model", type=str, default="claude-3-7-sonnet-20250219")
    parser.add_argument(
        "--provider", type=str, default="anthropic",
        choices=["anthropic", "openai", "local_vllm", "mock"],
    )
    parser.add_argument(
        "--data_dir", type=Path, default=Path("benchmark_data"),
        help="Root directory of generated datasets",
    )
    parser.add_argument(
        "--tiers", type=str, default=",".join(str(t) for t in DEFAULT_TIERS),
        help="Comma-separated list of tier sizes to evaluate",
    )
    parser.add_argument(
        "--n_instances", type=int, default=200,
        help="Max instances per tier",
    )
    parser.add_argument(
        "--prompting_strategy", type=str, default="zero_shot",
        choices=["zero_shot", "cot"],
    )
    parser.add_argument(
        "--oracle_assisted", type=str, default="false",
        help="Task 2: include oracle violation count in prompt",
    )
    parser.add_argument(
        "--output_dir", type=Path, default=Path("results"),
        help="Directory for evaluation result files",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    if args.dry_run:
        tiers = [5]
        n_instances = 5
        provider = "mock"
        model = "mock"
        logger.info("DRY RUN: using mock client, n=5, N=5")
    else:
        tiers = [int(t.strip()) for t in args.tiers.split(",")]
        n_instances = args.n_instances
        provider = args.provider
        model = args.model

    client = build_client(provider=provider, model=model, seed=args.seed)
    oracle_assisted = args.oracle_assisted.lower() == "true"
    tasks = [1, 2] if args.task == "all" else [int(args.task)]

    for task in tasks:
        logger.info(f"\n{'=' * 60}")
        logger.info(
            f"Task {task} | Model: {client.get_model_name()} | "
            f"Provider: {client.get_provider_name()} | "
            f"Strategy: {args.prompting_strategy}"
        )
        logger.info("=" * 60)

        results = evaluate_all_tiers(
            client=client,
            data_dir=args.data_dir,
            tiers=tiers,
            task=task,
            n_instances=n_instances,
            prompting_strategy=args.prompting_strategy,
            oracle_assisted=oracle_assisted,
            output_dir=args.output_dir,
            rng_seed=args.seed,
        )

        logger.info(f"\nAggregate results (Task {task}):")
        if "aggregate" in results:
            for k, v in results["aggregate"].items():
                if isinstance(v, float):
                    logger.info(f"  {k}: {v:.4f}")
                elif not isinstance(v, dict):
                    logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
