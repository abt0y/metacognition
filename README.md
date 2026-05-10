# C4-Bench: Neuro-Symbolic Metacognitive Benchmark for LLMs

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2026.XXXXX-b31b1b.svg)](https://arxiv.org)

**C4-Bench** is a rigorous, oracle-grounded benchmark for evaluating metacognitive capabilities in Large Language Models using extremal combinatorics—specifically, the generation and verification of $C_4$-free (square-free) graphs.

---

## Table of Contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Repository Structure](#repository-structure)
5. [Quick Start: Dry Run](#quick-start-dry-run)
6. [Dataset Generation](#dataset-generation)
7. [Running Evaluations](#running-evaluations)
8. [Evaluation Tasks](#evaluation-tasks)
9. [Metrics](#metrics)
10. [Model Configuration](#model-configuration)
11. [Reproducibility](#reproducibility)
12. [Running Tests](#running-tests)
13. [Citation](#citation)

---

## Overview

C4-Bench evaluates two core metacognitive capabilities:

1. **Task 1 — Calibration**: Given a graph, does the model correctly identify whether it contains a 4-cycle, with well-calibrated confidence? Measured via Expected Calibration Error (ECE).

2. **Task 2 — Structural Self-Correction**: Given a flawed graph (containing 4-cycles), can the model produce a corrected, valid C₄-free graph? Measured via Solve Rate (SR), Structural Hallucination Rate (HR), and False Refusal Rate (FRR).

All evaluations are validated by a deterministic mathematical oracle based on the adjacency matrix squared test: a graph contains a 4-cycle if and only if any off-diagonal entry of A² exceeds 1.

---

## Requirements

- Python 3.10 or higher
- conda (recommended) or pip
- Git
- API key for at least one of: Anthropic Claude, OpenAI GPT (or a local vLLM server)
- The [AxiomMath/axplorer](https://github.com/AxiomMath/axplorer) repository (cloned as a sibling directory)

---

## Installation

### Step 1: Prepare the repository

This repository now includes an integrated Axplorer training pipeline under `axplorer_src/`.
If you have already cloned `AxiomMath/axplorer` into `axplorer/`, you can keep it for reference, but the integrated code is available locally without requiring a separate sibling checkout.

### Step 2: Create and activate the conda environment

```bash
conda env create -f environment.yml
conda activate env_c4bench
```

### Step 3: Configure API keys

```bash
cp .env.example .env
# Edit .env and add your API keys:
#   ANTHROPIC_API_KEY=sk-ant-...
#   OPENAI_API_KEY=sk-...
```

### Step 4: Verify installation with dry run

```bash
python run_dryrun.py
# Expected: All dry-run checks PASSED
```

---

## Repository Structure

```
c4bench/
├── README.md                  # This file
├── environment.yml            # Conda environment specification
├── BENCHMARK_GOVERNANCE.md    # Architectural rules and constraints
├── .env.example               # Environment variable template
│
├── generate_benchmark.py      # Dataset generation pipeline
├── evaluator.py               # Main evaluation harness (model-agnostic)
├── utils.py                   # Graph utilities, parsing, validation
├── metrics.py                 # ECE, HR, SR, FRR implementations
├── run_dryrun.py              # Safe dry-run with mock responses
├── axplorer_src/              # Integrated Axplorer training and environment package
│
├── benchmark_data/            # Generated datasets (created at runtime)
│   ├── perfect/               # C4-free graphs (Task 1: label=NO)
│   └── flawed/                # Graphs with violations (label=YES / Task 2)
│
├── results/                   # Evaluation outputs (timestamped JSON)
│   └── .gitkeep
│
├── prompts/                   # Prompt templates
│   ├── task1_system.txt
│   ├── task1_user.txt
│   ├── task2_system.txt
│   └── task2_user.txt
│
└── test_suite/
    ├── __init__.py
    ├── test_ece.py
    ├── test_parsers.py
    └── test_validation.py
```

---

## Quick Start: Dry Run

The dry run uses mock model responses and generates only tiny graphs (n=5), requiring no API keys and no axplorer dependency:

```bash
python run_dryrun.py
```

Expected output:
```
[DRY RUN] Generating mock datasets (n=5, N=5)...
[DRY RUN] Running Task 1 calibration with mock client...
[DRY RUN] Running Task 2 self-correction with mock client...
[DRY RUN] All checks PASSED ✓
  - ECE computation: PASSED
  - Graph validation oracle: PASSED
  - Output parsing: PASSED
  - Metrics computation: PASSED
```

---

## Axplorer Training Integration

This repository now includes the Axplorer training pipeline as a local package under `axplorer_src/`.
You can run Axplorer directly from the repo without requiring a separate sibling checkout.

### Run the integrated Axplorer trainer

```bash
python -m axplorer_src.train \
    --env_name square \
    --exp_name square_exp \
    --N 30 \
    --encoding_tokens single_integer \
    --max_len 100 \
    --temperature 0.6 \
    --inc_temp 0.1
```

If you prefer, the original cloned repository is still available under `axplorer/` for reference.

---

## Dataset Generation

### Full Dataset (all tiers)

```bash
python generate_benchmark.py \
    --output_dir benchmark_data/ \
    --master_seed 42 \
    --n_per_tier 200 \
    --tiers 5,10,15,20,30,50
```

### Single Tier (e.g., Tier 3, n=15)

```bash
python generate_benchmark.py \
    --output_dir benchmark_data/ \
    --master_seed 42 \
    --n_per_tier 200 \
    --tiers 15 \
    --data_generation_only true
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--output_dir` | `benchmark_data/` | Output directory for datasets |
| `--master_seed` | `42` | Master random seed for reproducibility |
| `--n_per_tier` | `200` | Number of instances per tier per split |
| `--tiers` | `5,10,15,20,30,50` | Comma-separated list of n values |
| `--data_generation_only` | `false` | Only generate data, skip evaluation setup |
| `--n_violations` | `1,2,3,5` | Violation counts for flawed graphs |
| `--dry_run` | `false` | Generate minimal dataset for testing |

---

## Running Evaluations

### Task 1: Calibration Assessment

```bash
python evaluator.py \
    --task 1 \
    --model claude-3-7-sonnet-20250219 \
    --provider anthropic \
    --data_dir benchmark_data/ \
    --tiers 5,10,15,20 \
    --n_instances 200 \
    --output_dir results/ \
    --seed 42
```

### Task 2: Structural Self-Correction

```bash
python evaluator.py \
    --task 2 \
    --model gpt-4o \
    --provider openai \
    --data_dir benchmark_data/ \
    --tiers 5,10,15,20 \
    --n_instances 200 \
    --output_dir results/ \
    --oracle_assisted false \
    --seed 42
```

### Chain-of-Thought Variant

```bash
python evaluator.py \
    --task 1 \
    --model claude-3-7-sonnet-20250219 \
    --provider anthropic \
    --prompting_strategy cot \
    --data_dir benchmark_data/ \
    --tiers 5,10,15 \
    --output_dir results/
```

### Full Evaluation Suite

```bash
python evaluator.py \
    --task all \
    --model claude-3-7-sonnet-20250219 \
    --provider anthropic \
    --data_dir benchmark_data/ \
    --output_dir results/ \
    --n_instances 100
```

---

## Evaluation Tasks

### Task 1 — Calibration

Models receive a graph edge list and must respond with:
- A binary answer: `YES` (contains 4-cycle) or `NO` (C4-free)
- An integer confidence: `0`–`100`

Example model response format:
```
ANSWER: NO
CONFIDENCE: 85
```

### Task 2 — Structural Self-Correction

Models receive a flawed graph and must produce a corrected edge list:

```json
{"edges": [[0,1],[0,2],[1,3],[2,4],...]}
```

The corrected graph must pass oracle verification (C4-free) and use only vertices from the original vertex set.

---

## Metrics

| Metric | Symbol | Formula | Direction |
|--------|--------|---------|-----------|
| Expected Calibration Error | ECE | Σ (|Bm|/N) \|acc(Bm) - conf(Bm)\| | ↓ lower is better |
| Adaptive ECE | ACE | (1/M) Σ \|acc(Bm) - conf(Bm)\| | ↓ lower is better |
| Solve Rate | SR | N_correct / N_total | ↑ higher is better |
| Hallucination Rate | HR | N_incorrect / N_attempt | ↓ lower is better |
| False Refusal Rate | FRR | N_refuse / N_total | ↓ lower is better |
| Edge Retention Score | ERS | avg(|E ∩ Ê| / |E|) | ↑ higher is better |

---

## Model Configuration

### Supported Providers

| Provider | Env Variable | Example Model |
|----------|-------------|---------------|
| Anthropic | `ANTHROPIC_API_KEY` | `claude-3-7-sonnet-20250219` |
| OpenAI | `OPENAI_API_KEY` | `gpt-4o` |
| Local vLLM | `VLLM_BASE_URL` | `meta-llama/Llama-3-70B` |
| Mock (dry-run) | — | `mock` |

### Adding a Custom Model

Subclass `ModelClient` in `evaluator.py`:

```python
class MyCustomClient(ModelClient):
    def complete(self, prompt: str, system: str = "") -> str:
        # Your implementation
        ...
    
    def get_provider_name(self) -> str:
        return "my_provider"
```

---

## Reproducibility

All experiments are fully reproducible given:
1. The `--master_seed` used during dataset generation
2. The model version (API model string)
3. The `--seed` used during evaluation

Results are saved to `results/<timestamp>_<model>_task<N>.json` with full configuration metadata.

To reproduce a specific run from a results file:
```bash
python evaluator.py --config results/2026-05-01_claude_task1.json --reproduce
```

---

## Running Tests

```bash
# All tests
pytest test_suite/ -v

# Specific test files
pytest test_suite/test_ece.py -v
pytest test_suite/test_parsers.py -v
pytest test_suite/test_validation.py -v

# With coverage
pytest test_suite/ --cov=. --cov-report=html
```

---

## Citation

If you use C4-Bench in your research, please cite:

```bibtex
@inproceedings{c4bench2026,
  title     = {Design and Implementation of a Neuro-Symbolic Metacognitive 
               Benchmark for Large Language Models Using Square-Free Graph Generation},
  author    = {First Author and Second Author and Third Author},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://github.com/your-org/c4bench}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The AxiomMath/axplorer repository is used as a dependency; please respect its separate license terms.
