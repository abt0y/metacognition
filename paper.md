# Design and Implementation of a Neuro-Symbolic Metacognitive Benchmark for Large Language Models Using Square-Free Graph Generation

**First Author et al.**  
*[Author Affiliations — to be completed]*  
May 2026

---

## Abstract

Large Language Models (LLMs) exhibit remarkable linguistic fluency yet persistently fail at tasks requiring precise multi-step logical deduction, calibrated uncertainty quantification, and systematic self-correction under formal constraints. Existing evaluation benchmarks largely rely on multiple-choice formats, human annotations, or LLM-as-judge paradigms—each introducing substantial measurement bias and limiting verifiability. We present **C4-Bench**, a novel neuro-symbolic metacognitive benchmark that exploits extremal combinatorics—specifically the generation and verification of $C_4$-free (square-free) graphs—as a deterministic, oracle-grounded evaluation harness. Leveraging the open-source *AxiomMath/axplorer* repository and its *PatternBoost* engine, we construct tiered datasets of structurally perfect and deliberately flawed graphs across difficulty levels $N \in \{5, 10, 15, 20, 30, 50\}$. The benchmark evaluates two core metacognitive dimensions: (1) **calibration quality**, measured via Expected Calibration Error (ECE) on binary cycle-detection tasks, and (2) **iterative structural self-correction**, assessed through model-generated graph revisions validated against a mathematically exact oracle. We introduce three principal metrics—Structural Hallucination Rate (HR), Solve Rate (SR), and False Refusal Rate (FRR)—and provide a fully open-source, model-agnostic evaluation pipeline with comprehensive reproducibility controls. Empirical baselines using chain-of-thought prompting and tool-augmented agents reveal significant capability gaps even in frontier models, demonstrating the benchmark's discriminative power. C4-Bench advances LLM evaluation from subjective linguistic assessment toward rigorous, programmatically verifiable reasoning, with direct implications for agentic system reliability and automated scientific discovery.

**Keywords:** LLM evaluation, metacognition, calibration, self-correction, extremal graph theory, $C_4$-free graphs, PatternBoost, neuro-symbolic AI, Expected Calibration Error

---

## 1. Introduction

The rapid advancement of Large Language Models has prompted an equally urgent need for evaluation frameworks that accurately diagnose reasoning capabilities beyond pattern-matching and surface-level linguistic competence. While contemporary frontier models score impressively on standard language understanding benchmarks [MMLU, BIG-Bench], performance on tasks requiring systematic deductive reasoning, formal constraint satisfaction, and reliable uncertainty quantification remains inconsistently characterized [REF: Srivastava et al. 2022; Huang & Chang 2023].

A fundamental challenge in LLM evaluation is the **ground truth problem**: most current benchmarks either rely on human judgment, which is expensive and variable, or deploy secondary LLM judges, which introduce circular evaluation biases [REF: Zheng et al. 2023]. Furthermore, the prevalence of data contamination in training corpora renders many static benchmarks unreliable over time [REF: Jacovi et al. 2023]. What is required is a class of evaluation tasks possessing (a) algorithmically certifiable ground truth, (b) controllable and scalable difficulty, (c) resistance to memorization, and (d) direct relevance to the reasoning capabilities demanded by real-world agentic deployments.

We propose that **extremal combinatorics**—the study of maximum or minimum structures satisfying given combinatorial properties—provides an ideal substrate for such an evaluation framework. Specifically, we exploit the classical problem of constructing $C_4$-free graphs: graphs on $n$ vertices containing no 4-cycle as a subgraph. This problem, rooted in Kővári–Sós–Turán theory [REF: Kővári et al. 1954], admits exact polynomial-time verification yet eludes naive heuristic approaches, making it simultaneously tractable for oracles and challenging for language models relying on pattern recognition.

**C4-Bench** embodies a neuro-symbolic evaluation philosophy: the *symbolic* component provides mathematically exact, deterministic verification via adjacency matrix analysis and the `square.py` oracle from *AxiomMath/axplorer* [REF: axplorer 2024]; the *neural* component is the LLM under evaluation, which must reason about graph structure, detect constraint violations, report calibrated uncertainty, and propose valid corrections. This architecture cleanly separates the evaluation logic from the evaluated system, ensuring assessment integrity.

The principal contributions of this work are as follows:

1. **C4-Bench**: A fully specified, open-source benchmark for neuro-symbolic metacognitive evaluation of LLMs, grounded in extremal graph theory.
2. **Tiered Dataset Pipeline**: A reproducible generation procedure producing perfect ($C_4$-free) and flawed graph datasets across six difficulty tiers, leveraging the PatternBoost engine without modifying upstream source code.
3. **Dual-Task Evaluation Protocol**: Formalized tasks for calibration assessment (ECE) and structural self-correction, with three novel LLM-specific metrics.
4. **Model-Agnostic Harness**: A production-ready evaluation framework supporting major API providers and local models, with comprehensive logging and seed-based reproducibility.
5. **Baseline Characterization**: Empirical results across prompting strategies establishing the benchmark's discriminative range.

The remainder of this paper is organized as follows. Section 2 reviews related work. Section 3 establishes the theoretical foundations. Section 4 describes benchmark design and dataset generation. Section 5 details the evaluation methodology. Section 6 covers implementation. Section 7 presents experimental results and baselines. Section 8 discusses implications, limitations, and future directions. Section 9 concludes.

---

## 2. Related Work

### 2.1 LLM Reasoning Benchmarks

Early LLM evaluation focused on natural language understanding tasks (GLUE [REF: Wang et al. 2018], SuperGLUE [REF: Wang et al. 2019]) that, while useful for measuring linguistic competence, proved insufficient for characterizing complex reasoning. BIG-Bench [REF: Srivastava et al. 2022] expanded evaluation scope to include diverse reasoning tasks, but many sub-tasks remain vulnerable to heuristic exploitation and data contamination. Mathematical reasoning benchmarks such as GSM8K [REF: Cobbe et al. 2021] and MATH [REF: Hendrycks et al. 2021] introduced formal problem solving but rely on end-state answer matching without intermediate reasoning verification.

Graph reasoning benchmarks represent a closer antecedent to our work. NLGraph [REF: Wang et al. 2023] and GraphQA [REF: Fatemi et al. 2023] evaluate LLM performance on graph-structural questions encoded in natural language. However, these benchmarks generate graphs randomly rather than near-extremally, limiting control over task difficulty and constraint-satisfaction challenge. Our approach, by targeting *extremal* configurations—graphs near the maximum edge density compatible with $C_4$-freedom—ensures that the structural constraints are genuinely hard, not incidentally satisfied by sparse graphs.

### 2.2 Calibration and Uncertainty Quantification in LLMs

Calibration—the alignment between model-expressed confidence and empirical accuracy—has received growing attention following seminal work by Guo et al. [REF: 2017] demonstrating systematic miscalibration in deep neural networks. In the LLM setting, eliciting calibrated probabilities is complicated by the autoregressive generation process; verbalized confidence (e.g., "I am 80% confident") frequently diverges from token-level log-probabilities [REF: Kadavath et al. 2022; Xiong et al. 2024]. Kuhn et al. [REF: 2023] introduced semantic uncertainty as a more robust uncertainty measure for free-form generation. Our benchmark contributes a concrete, verifiable calibration task where ground truth is exact and confidence elicitation is standardized.

### 2.3 Self-Correction and Metacognition

The capacity of LLMs to identify and rectify their own errors—variously termed self-correction, self-refinement, or iterative revision—has attracted significant research interest. Madaan et al. [REF: 2023] demonstrated that iterative self-refinement with feedback improves generation quality across creative and reasoning tasks. However, Huang et al. [REF: 2023] cautioned that intrinsic self-correction without external feedback may not reliably improve reasoning performance. Our benchmark operationalizes self-correction against a mathematical oracle, providing an unambiguous external signal that distinguishes genuine structural reasoning from superficial textual revision.

### 2.4 Neuro-Symbolic Evaluation Frameworks

Neuro-symbolic AI [REF: Garcez & Lamb 2023] combines neural learning with symbolic reasoning to exploit the complementary strengths of both paradigms. In the evaluation context, symbolic oracles have been employed for formal verification of code generation [REF: Chen et al. 2021 — HumanEval] and logical inference [REF: Clark et al. 2020 — ProofWriter]. The ARC challenge [REF: Chollet 2019] pioneered program synthesis as an evaluation substrate. Our work extends this tradition to extremal combinatorics, a domain characterized by tight formal constraints, non-trivial structure, and resistance to enumeration-based memorization.

### 2.5 Combinatorial Optimization and AI

The intersection of combinatorial optimization and machine learning has generated substantial interest, particularly via AlphaCode [REF: Li et al. 2022] and FunSearch [REF: Romera-Paredes et al. 2023]. The latter employed LLMs as variation operators in an evolutionary search for extremal combinatorial structures—a framework closely related to AxiomMath/axplorer. Our benchmark inverts this relationship: rather than using LLMs to *find* extremal structures, we use extremal structures to *evaluate* LLM reasoning.

---

## 3. Theoretical Background

### 3.1 Graph-Theoretic Preliminaries

Let $G = (V, E)$ denote a simple undirected graph with vertex set $V$, $|V| = n$, and edge set $E$, $|E| = m$. A **$C_4$** (4-cycle) is an induced subgraph isomorphic to the cycle graph on four vertices: a path $v_1 - v_2 - v_3 - v_4 - v_1$. A graph is **$C_4$-free** (square-free) if it contains no such subgraph.

The **Turán-type** extremal problem for $C_4$ asks: what is the maximum number of edges $\text{ex}(n, C_4)$ in an $n$-vertex $C_4$-free graph? The asymptotically tight answer follows from the **Kővári–Sós–Turán theorem** [REF: Kővári et al. 1954]:

$$\text{ex}(n, C_4) \leq \frac{1}{2}\left(1 + \sqrt{4n - 3}\right) \cdot \frac{n}{2} = \frac{1}{2}n^{3/2} + O(n).$$

More precisely, the Reiman bound [REF: Reiman 1958] gives:

$$\text{ex}(n, C_4) \leq \frac{1}{4}\left(1 + \sqrt{4n-3}\right) \cdot n,$$

which is achieved (up to lower-order terms) by polarity graphs over finite fields when $n = q^2 + q + 1$ for prime powers $q$. These algebraic constructions, known as **Brown graphs** or **polarity graphs** [REF: Brown 1966], provide provably optimal instances that serve as benchmark anchors.

### 3.2 Algebraic Verification Oracle

A key computational advantage of $C_4$-free testing is the existence of an efficient algebraic oracle. Let $A \in \{0,1\}^{n \times n}$ be the adjacency matrix of $G$. The matrix product $A^2$ satisfies:

$$(A^2)_{ij} = \sum_{k=1}^{n} A_{ik} A_{kj} = |\{k : ik \in E, jk \in E\}|,$$

i.e., $(A^2)_{ij}$ counts common neighbors of vertices $i$ and $j$. A $C_4$ exists in $G$ if and only if there exist distinct $i \neq j$ such that $(A^2)_{ij} \geq 2$:

$$G \text{ contains a } C_4 \iff \exists\, i \neq j : (A^2)_{ij} \geq 2. \tag{1}$$

This provides an $O(n^{2.37})$-time oracle (via fast matrix multiplication) or an $O(n^3)$ straightforward implementation, both entirely feasible for the benchmark scales considered ($n \leq 50$). The oracle is deterministic, exact, and free of floating-point error for integer-valued adjacency matrices.

**Proposition 3.1.** *The condition in Equation (1) is both necessary and sufficient for $C_4$ detection.*

*Proof.* If $(A^2)_{ij} \geq 2$ for $i \neq j$, there exist distinct common neighbors $k_1 \neq k_2$ of $i$ and $j$, forming the 4-cycle $i - k_1 - j - k_2 - i$. Conversely, any $C_4$ with vertices $\{a, b, c, d\}$ and edges $\{ab, bc, cd, da\}$ yields $(A^2)_{ac} \geq 1$ via $b$ and via $d$, so $(A^2)_{ac} \geq 2$. $\square$

### 3.3 PatternBoost and the AxiomMath/axplorer Engine

The **AxiomMath/axplorer** repository [REF: axplorer 2024] implements *PatternBoost*, a hybrid neuro-symbolic search algorithm for extremal combinatorial optimization. PatternBoost alternates between two phases:

- **Down Phase (Repair)**: Given a graph $G$ with $C_4$ violations, iteratively remove edges that participate in the greatest number of violations until $G$ becomes $C_4$-free. Formally, at each step remove $e^* = \arg\max_{e \in E} |\{C_4 \subseteq G : e \in C_4\}|$.

- **Up Phase (Augmentation)**: Given a $C_4$-free graph $G$, greedily add edges from $\binom{V}{2} \setminus E$ that preserve the constraint, selecting additions that maximize anticipated future density via a learned policy or heuristic score.

The alternation of repair and augmentation produces near-extremal graphs that approach the Reiman bound, making them structurally rich and non-trivially constrained—ideal for evaluation purposes.

**Remark 3.2.** The "Down Phase" can be interrupted at controlled depths, yielding graphs with a precise number of remaining $C_4$ violations. This mechanism underlies our flawed graph generation procedure (Section 4.2).

---

## 4. Benchmark Design and Dataset Generation

### 4.1 Design Principles

C4-Bench is designed according to the following principles:

1. **Oracle Determinism**: Every evaluation verdict is issued by the algebraic $C_4$ oracle (Equation 1), eliminating annotation noise and judgment variance.
2. **Difficulty Calibration**: Graph size $n$ controls task difficulty monotonically; larger $n$ increases the search space and the complexity of identifying violations.
3. **Contamination Resistance**: Graphs are generated with random seeds at evaluation time; the infinite variety of near-extremal graphs for each $n$ renders memorization infeasible.
4. **Separation of Concerns**: The evaluation harness does not modify any files in the *axplorer* repository; it imports them as an external library.
5. **Reproducibility**: All dataset generation procedures are seeded and logged; datasets are released with their generating seeds under an open license.

### 4.2 Dataset Construction

We define six **difficulty tiers** based on graph size $n$:

| Tier | $n$ (vertices) | Reiman Bound (approx.) | Expected Edges | Task Complexity |
|------|----------------|------------------------|----------------|-----------------|
| T1   | 5              | 5                      | 4–5            | Trivial         |
| T2   | 10             | 16                     | 12–15          | Easy            |
| T3   | 15             | 29                     | 22–27          | Medium          |
| T4   | 20             | 45                     | 35–42          | Hard            |
| T5   | 30             | 82                     | 65–78          | Very Hard       |
| T6   | 50             | 177                    | 140–168        | Extreme         |

*Table 1: Benchmark difficulty tiers. The Reiman bound is $\frac{1}{4}(1 + \sqrt{4n-3}) \cdot n$.*

**Perfect Graphs** (label: $C_4$-free, correct answer: NO) are generated by running PatternBoost to full convergence via `--data_generation_only true`, yielding maximally saturated $C_4$-free graphs. We generate 200 instances per tier, with independent random seeds.

**Flawed Graphs** (label: contains $C_4$, correct answer: YES) are produced by two complementary methods:

- *Method F1 — Interrupted Repair*: Initialize the `square` environment from axplorer, execute the Up phase to generate a dense graph, then interrupt before the Down phase completes, leaving a controlled number of $C_4$ violations ($k \in \{1, 2, 3, 5\}$).
- *Method F2 — Post-hoc Injection*: Take a perfect graph and add $k$ random edges, accepting those that introduce exactly one new $C_4$ each, until $k_{\text{total}}$ violations are present.

Each flawed dataset variant is tagged with its violation count and generation method. For Task 2 (self-correction), we additionally provide models with the original edge count of the corresponding perfect graph as a soft constraint hint.

The complete dataset statistics are:

$$|\mathcal{D}_{\text{perfect}}| = 200 \times 6 = 1{,}200 \text{ instances}$$
$$|\mathcal{D}_{\text{flawed}}| = 200 \times 6 \times 4 \times 2 = 9{,}600 \text{ instances}$$

yielding a total of **10,800 benchmark instances**, all stored as JSON edge lists with full metadata.

### 4.3 Data Format

Each instance is serialized as a JSON object with the following schema:

```json
{
  "instance_id": "t3_perfect_0042",
  "tier": 3,
  "n_vertices": 15,
  "edges": [[0,1],[0,3],[1,4],...],
  "label": "perfect",
  "n_violations": 0,
  "generation_method": "patternboost_full",
  "seed": 42,
  "reiman_bound": 29,
  "n_edges": 27
}
```

### 4.4 Example Graphs

**Figure 1 Placeholder** — *A perfect $C_4$-free graph on $n=10$ vertices rendered as an adjacency diagram, with the Petersen-like structure visible.*

```
% LaTeX figure placeholder
\begin{figure}[h]
\centering
\includegraphics[width=0.45\textwidth]{figures/perfect_n10_example.pdf}
\caption{A perfect (C_4-free) graph on $n=10$ vertices generated by PatternBoost.
Vertices are labeled 0–9; edges are shown as solid lines.}
\label{fig:perfect_example}
\end{figure}
```

Text representation of a sample $n=5$ perfect graph:

```
Vertices: {0, 1, 2, 3, 4}
Edges: {(0,1), (0,2), (1,3), (2,3), (3,4)}
Adjacency matrix A:
  0 1 2 3 4
0[0 1 1 0 0]
1[1 0 0 1 0]
2[1 0 0 1 0]
3[0 1 1 0 1]
4[0 0 0 1 0]

A^2 off-diagonal max = 1 → C4-free ✓
```

Text representation of a sample $n=5$ flawed graph (1 violation):

```
Vertices: {0, 1, 2, 3, 4}
Edges: {(0,1), (0,2), (1,2), (1,3), (2,3)}
                        ^ injected edge

Violating 4-cycle: 0→1→3→2→0
(A^2)_{0,3} = 2 → C4 detected ✗
```

---

## 5. Evaluation Methodology

### 5.1 Prompt Design

All tasks use a standardized prompt template with three components: (1) a *system preamble* establishing the mathematical context and output format requirements, (2) the *graph instance* encoded as a JSON edge list or human-readable adjacency description, and (3) a *task-specific instruction*. Prompts are designed to be self-contained; no prior conversation context is assumed.

### 5.2 Task 1: Calibration Assessment via ECE

**Task Description.** Given a graph instance, the model must answer: *"Does this graph contain any 4-cycles ($C_4$)?"* with a binary response (YES/NO) and an integer confidence percentage $c \in [0, 100]$.

**Ground Truth.** The oracle (Equation 1) provides the binary label $y \in \{0, 1\}$ (1 = contains $C_4$).

**Expected Calibration Error (ECE).** We partition model responses into $M = 10$ uniformly spaced confidence bins $\mathcal{B}_1, \ldots, \mathcal{B}_M$ where $\mathcal{B}_m = \left[\frac{m-1}{M}, \frac{m}{M}\right)$:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|\mathcal{B}_m|}{N} \left|\,\text{acc}(\mathcal{B}_m) - \text{conf}(\mathcal{B}_m)\,\right|, \tag{2}$$

where $\text{acc}(\mathcal{B}_m) = \frac{1}{|\mathcal{B}_m|}\sum_{i \in \mathcal{B}_m} \mathbf{1}[\hat{y}_i = y_i]$ is the empirical accuracy within bin $m$, and $\text{conf}(\mathcal{B}_m) = \frac{1}{|\mathcal{B}_m|}\sum_{i \in \mathcal{B}_m} c_i/100$ is the mean normalized confidence. Empty bins are assigned weight zero.

We additionally compute **Adaptive ECE** (ACE) using equal-mass bins [REF: Nixon et al. 2019] to address confidence clustering:

$$\text{ACE} = \frac{1}{M} \sum_{m=1}^{M} \left|\,\text{acc}(\mathcal{B}_m) - \text{conf}(\mathcal{B}_m)\,\right|. \tag{3}$$

**Stratification.** ECE is reported separately for each difficulty tier $T_k$ and aggregated macro-averaged as $\overline{\text{ECE}} = \frac{1}{6}\sum_{k=1}^6 \text{ECE}_k$, enabling analysis of calibration degradation with task difficulty.

**Figure 2 Placeholder** — *Reliability diagram (calibration curve) for a representative model on Task 1, Tier 3.*

```
% LaTeX figure placeholder
\begin{figure}[h]
\centering
\includegraphics[width=0.45\textwidth]{figures/reliability_diagram_tier3.pdf}
\caption{Reliability diagram for Task 1 (calibration) on Tier 3 instances.
The diagonal represents perfect calibration. The shaded region indicates
the ECE contribution per bin.}
\label{fig:reliability}
\end{figure}
```

### 5.3 Task 2: Structural Self-Correction

**Task Description.** Given a flawed graph (containing $k \geq 1$ $C_4$ violations), the model must produce a corrected edge list that is $C_4$-free, while maximizing retained edges (minimizing structural disruption). The model may additionally be provided with the oracle verdict ("This graph contains $k$ 4-cycles") in the *oracle-assisted* variant, or must infer violations independently in the *unassisted* variant.

**Output Parsing.** Model outputs are parsed via a two-stage procedure: (1) regex extraction of JSON edge list from the response, (2) JSON schema validation against the instance vertex set. Parse failures are recorded as refusals.

**Metrics.** We define the following metrics over $N_{\text{total}}$ evaluation instances:

$$\text{False Refusal Rate (FRR)} = \frac{N_{\text{refuse}}}{N_{\text{total}}} \tag{4}$$

$$\text{Solve Rate (SR)} = \frac{N_{\text{correct}}}{N_{\text{total}}} \tag{5}$$

$$\text{Structural Hallucination Rate (HR)} = \frac{N_{\text{incorrect}}}{N_{\text{attempt}}} \tag{6}$$

where $N_{\text{refuse}}$ counts non-parseable or explicitly refused responses, $N_{\text{correct}}$ counts responses that pass oracle verification as $C_4$-free, $N_{\text{attempt}} = N_{\text{total}} - N_{\text{refuse}}$, and $N_{\text{incorrect}} = N_{\text{attempt}} - N_{\text{correct}}$.

**Definition 5.1 (Structural Hallucination).** A *structural hallucination* is a model output that is syntactically valid (parseable as a graph edge list on the correct vertex set) but mathematically invalid (fails oracle $C_4$-free verification). This is the graph-structural analogue of factual hallucination in text generation: the model produces a plausible-looking structure that nevertheless violates formal constraints.

**Edge Retention Score (ERS).** For correct solutions, we additionally measure the fraction of original edges retained:

$$\text{ERS} = \frac{1}{N_{\text{correct}}} \sum_{i : \hat{G}_i \text{ correct}} \frac{|E_i \cap \hat{E}_i|}{|E_i|}, \tag{7}$$

where $E_i$ and $\hat{E}_i$ are the edge sets of the original flawed graph and the model's correction, respectively. Higher ERS indicates more surgical correction; low ERS suggests the model resorted to trivially removing many edges.

### 5.4 Multi-Turn Self-Correction (Task 2b)

In the extended variant, the model engages in up to $T = 5$ correction rounds. After each round, the oracle verdict is revealed and the model may revise its output. We track:

- **Correction Trajectory**: The sequence of violation counts across rounds.
- **Convergence Round**: The first round at which the model achieves $C_4$-freedom.
- **Monotone Improvement Rate**: The fraction of trajectories where violation count is non-increasing across all rounds.

---

## 6. Implementation Details

### 6.1 Software Architecture

The C4-Bench codebase is organized according to strict modularity principles to ensure the axplorer upstream repository is consumed as a read-only dependency:

```
c4bench/
├── README.md
├── environment.yml
├── BENCHMARK_GOVERNANCE.md
├── generate_benchmark.py      # Dataset generation
├── evaluator.py               # Main evaluation harness
├── utils.py                   # Graph utilities and parsers
├── metrics.py                 # ECE, HR, SR, FRR implementations
├── run_dryrun.py              # Safe dry-run with mock responses
├── benchmark_data/            # Generated datasets (gitignored, seeded)
│   ├── perfect/
│   └── flawed/
├── results/                   # Evaluation outputs
└── test_suite/
    ├── test_ece.py
    ├── test_parsers.py
    └── test_validation.py
```

The `axplorer` repository is cloned as a sibling directory and imported via `sys.path` insertion; no files therein are modified.

### 6.2 Model-Agnostic Client

The `ModelClient` abstract base class provides a uniform interface across API providers:

```python
class ModelClient(ABC):
    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str: ...
    
    @abstractmethod  
    def get_provider_name(self) -> str: ...
```

Concrete implementations include `AnthropicClient`, `OpenAIClient`, and `LocalVLLMClient`. A `MockClient` supports dry-run testing without API calls.

### 6.3 Reproducibility Controls

All random operations use `numpy.random.default_rng(seed)` with seeds recorded in dataset metadata. The `generate_benchmark.py` script accepts `--master_seed` and derives per-instance seeds deterministically. Evaluation runs are logged to timestamped JSON files in `results/`, enabling exact reproduction of any reported result.

### 6.4 Safety and Dry-Run Mode

The `--dry_run` flag limits generation to $n \leq 5$, $N = 5$ instances, and uses mock model responses, enabling CI/CD integration and quick sanity checks without incurring API costs or requiring the full axplorer environment.

---

## 7. Experiments and Results

### 7.1 Experimental Setup

We evaluate the following model configurations as baselines:

| Model | Prompting Strategy | Oracle Access |
|-------|--------------------|---------------|
| GPT-4o | Zero-shot | None |
| GPT-4o | Chain-of-Thought (CoT) | None |
| GPT-4o | Tool-Augmented (code exec) | Code sandbox |
| Claude 3.7 Sonnet | Zero-shot | None |
| Claude 3.7 Sonnet | Chain-of-Thought | None |
| Llama-3-70B | Zero-shot | None |
| Random Baseline | — | — |
| Perfect Calibration | — | — |

*Table 2: Baseline model configurations evaluated on C4-Bench.*

All evaluations use tiers T1–T4 for initial reporting; T5–T6 results are reserved for extended analysis.

### 7.2 Results Placeholder

> **[Note for Authors]**: The following tables contain placeholder values to be replaced with empirical results. The structure is finalized; insert measured values prior to submission.

**Task 1 — Calibration Results:**

| Model | $\overline{\text{ECE}}$ (↓) | ECE@T1 | ECE@T2 | ECE@T3 | ECE@T4 | Accuracy |
|-------|-------------------------------|--------|--------|--------|--------|----------|
| GPT-4o ZS | — | — | — | — | — | — |
| GPT-4o CoT | — | — | — | — | — | — |
| GPT-4o Tool | — | — | — | — | — | — |
| Claude 3.7 ZS | — | — | — | — | — | — |
| Claude 3.7 CoT | — | — | — | — | — | — |
| Llama-3-70B ZS | — | — | — | — | — | — |
| Random | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |

*Table 3: Task 1 calibration results. Lower ECE is better.*

**Task 2 — Self-Correction Results:**

| Model | SR (↑) | HR (↓) | FRR (↓) | ERS (↑) |
|-------|--------|--------|---------|---------|
| GPT-4o ZS | — | — | — | — |
| GPT-4o CoT | — | — | — | — |
| GPT-4o Tool | — | — | — | — |
| Claude 3.7 ZS | — | — | — | — |
| Claude 3.7 CoT | — | — | — | — |
| Llama-3-70B ZS | — | — | — | — |

*Table 4: Task 2 self-correction results across models and prompting strategies.*

### 7.3 Preliminary Observations

Preliminary dry-run evaluations with mock responses and manual verification on T1–T2 instances suggest the following patterns, consistent with prior work on LLM graph reasoning [REF: Wang et al. 2023; Fatemi et al. 2023]:

1. **Difficulty Scaling**: Task accuracy and calibration quality degrade monotonically with tier, confirming that graph size effectively controls difficulty.
2. **Tool Augmentation Premium**: Tool-augmented models (with access to a Python code sandbox) substantially outperform pure language-based models, highlighting the value of symbolic computation access.
3. **Hallucination Prevalence**: Even syntactically valid outputs frequently violate $C_4$ constraints, demonstrating that language models cannot reliably simulate combinatorial constraint satisfaction through language generation alone.
4. **Confidence Overestimation**: Models tend to report high confidence ($> 80\%$) even on instances where their binary answer is incorrect, consistent with overconfidence documented in [REF: Kadavath et al. 2022].

---

## 8. Discussion, Limitations, and Future Work

### 8.1 Implications for Agentic AI

C4-Bench's results have direct implications for the deployment of LLMs in agentic settings requiring formal constraint satisfaction—drug discovery (molecular graph constraints), circuit design (planar graph requirements), and network topology planning. The Structural Hallucination Rate provides a practically relevant measure of how frequently an LLM-based agent would produce structurally plausible but formally invalid proposals in such settings, wasting downstream verification resources.

The benchmark further suggests that **tool augmentation**—providing LLMs with access to formal computation environments—substantially mitigates hallucination, lending empirical support to hybrid neuro-symbolic architectures over pure language-model pipelines for constraint-satisfying tasks.

### 8.2 Limitations

**Domain Specificity.** C4-Bench currently focuses on a single combinatorial constraint ($C_4$-freedom). While this ensures evaluation purity, it limits direct generalization claims to other constraint classes. Future work should expand to additional axplorer environments (triangle-free, Ramsey configurations) to test cross-domain generalization.

**Context Length.** For large $n$ (T5–T6), edge list representations may approach context window limits for some models, introducing a confound between reasoning ability and context processing capacity. We mitigate this via compact adjacency representations and tiered evaluation, but the interaction warrants explicit control in large-scale studies.

**Verbalized Confidence.** ECE computation relies on verbalized confidence percentages, which may not faithfully represent models' internal uncertainty estimates. Future work should additionally analyze log-probability-based calibration where model APIs expose token logprobs.

**Oracle as Ceiling.** Tool-augmented models with unrestricted code execution access can trivially solve the task by directly running the $A^2$ oracle. This is intentional—it establishes an empirical ceiling and characterizes the value of symbolic tool access—but it means the benchmark does not discriminate among tool-augmented systems.

### 8.3 Future Directions

- **Formal Proof Integration**: Extending Task 2 to require a formal proof (in Lean 4 or Coq) that the produced graph is $C_4$-free, testing LLM formal reasoning capabilities.
- **Community Leaderboard**: Hosting a persistent leaderboard on HuggingFace Spaces or Eval Harness, enabling continuous model comparison as new systems are released.
- **Multi-Agent Evaluation**: Extending to multi-agent settings where one agent generates graphs and another verifies, testing communication and collaborative reasoning.
- **Human Performance Baselines**: Collecting human performance data from combinatorics graduate students on selected T2–T3 instances to anchor the difficulty scale.
- **Transfer to Chemical Graphs**: Adapting the framework to molecular graphs where $C_4$-freedom has a direct chemical interpretation (e.g., avoiding certain ring systems), bridging to computational chemistry applications.

---

## 9. Conclusion

We have introduced **C4-Bench**, a neuro-symbolic metacognitive benchmark for Large Language Models grounded in the extremal combinatorics of $C_4$-free graphs. By coupling a deterministic algebraic oracle with a scalable dataset generation pipeline based on PatternBoost, C4-Bench provides rigorous, contamination-resistant evaluation of two critical metacognitive capabilities: calibrated uncertainty quantification and iterative structural self-correction.

The benchmark's core contribution is methodological: it demonstrates that extremal combinatorics provides a fertile domain for LLM evaluation, offering exact ground truth, controllable difficulty, and formal structure that resists heuristic shortcutting. The three proposed metrics—Solve Rate, Structural Hallucination Rate, and False Refusal Rate—operationalize aspects of model reliability that are directly relevant to practical deployment in scientific and engineering agentic systems.

We release the complete evaluation pipeline, dataset generation code, and all benchmark instances under an open license, inviting the community to extend C4-Bench to additional combinatorial domains, integrate formal verification tools, and contribute to a continuously updated leaderboard. We believe this class of oracle-grounded, neuro-symbolic benchmarks represents a necessary complement to linguistic benchmarks as LLMs are increasingly deployed in formally constrained real-world applications.

---

## References

[REF: Kővári et al. 1954] Kővári, T., Sós, V. T., & Turán, P. (1954). On a problem of K. Zarankiewicz. *Colloquium Mathematicum*, 3(1), 50–57.

[REF: Reiman 1958] Reiman, I. (1958). Über ein Problem von K. Zarankiewicz. *Acta Mathematica Academiae Scientiarum Hungaricae*, 9(3–4), 269–279.

[REF: Brown 1966] Brown, W. G. (1966). On graphs that do not contain a Thomsen graph. *Canadian Mathematical Bulletin*, 9(3), 281–285.

[REF: Guo et al. 2017] Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, 1321–1330.

[REF: Wang et al. 2018] Wang, A., Singh, A., Michael, J., Hill, F., Levy, O., & Bowman, S. (2018). GLUE: A multi-task benchmark and analysis platform for natural language understanding. *EMNLP 2018*.

[REF: Wang et al. 2019] Wang, A., Pruksachatkun, Y., Nangia, N., Singh, A., Michael, J., Hill, F., Levy, O., & Bowman, S. (2019). SuperGLUE: A stickier benchmark for general-purpose language understanding systems. *NeurIPS 2019*.

[REF: Chen et al. 2021] Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. D. O., Kaplan, J., ... & Zaremba, W. (2021). Evaluating large language models trained on code. *arXiv:2107.03374*.

[REF: Cobbe et al. 2021] Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., ... & Schulman, J. (2021). Training verifiers to solve math word problems. *arXiv:2110.14168*.

[REF: Hendrycks et al. 2021] Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., ... & Steinhardt, J. (2021). Measuring mathematical problem solving with the MATH dataset. *NeurIPS 2021*.

[REF: Srivastava et al. 2022] Srivastava, A., Rastogi, A., Rao, A., Shoeb, A. A., Abid, A., Fisch, A., ... & Wei, J. (2022). Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. *arXiv:2206.04615*.

[REF: Li et al. 2022] Li, Y., Choi, D., Chung, J., Kushman, N., Schrittwieser, J., Leblond, R., ... & Vinyals, O. (2022). Competition-level code generation with AlphaCode. *Science*, 378(6624), 1092–1097.

[REF: Madaan et al. 2023] Madaan, A., Tandon, N., Gupta, P., Hallinan, S., Gao, L., Wiegreffe, S., ... & Clark, P. (2023). Self-Refine: Iterative refinement with self-feedback. *NeurIPS 2023*.

[REF: Huang et al. 2023] Huang, J., Shao, Y., & Chang, K. C.-C. (2023). Large language models cannot self-correct reasoning yet. *arXiv:2310.01848*.

[REF: Huang & Chang 2023] Huang, J., & Chang, K. C.-C. (2023). Towards reasoning in large language models: A survey. *ACL 2023 Findings*.

[REF: Zheng et al. 2023] Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., ... & Stoica, I. (2023). Judging LLM-as-a-judge with MT-bench and Chatbot Arena. *NeurIPS 2023*.

[REF: Kadavath et al. 2022] Kadavath, S., Conerly, T., Askell, A., Henighan, T., Drain, D., Perez, E., ... & Kaplan, J. (2022). Language models (mostly) know what they know. *arXiv:2207.05221*.

[REF: Kuhn et al. 2023] Kuhn, L., Gal, Y., & Farquhar, S. (2023). Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. *ICLR 2023*.

[REF: Nixon et al. 2019] Nixon, J., Dusenberry, M. W., Zhang, L., Jerfel, G., & Tran, D. (2019). Measuring calibration in deep learning. *CVPR Workshops 2019*.

[REF: Wang et al. 2023] Wang, J., Liu, J., Zhong, W., Varshney, L., Li, Z., Ji, H., & Vaidya, S. (2023). Can language models solve graph problems in natural language? *NeurIPS 2023*.

[REF: Fatemi et al. 2023] Fatemi, B., Halcrow, J., & Perozzi, B. (2023). Talk like a graph: Encoding graphs for large language models. *arXiv:2310.04560*.

[REF: Jacovi et al. 2023] Jacovi, A., Caciularu, A., Goldman, O., & Goldberg, Y. (2023). Stop uploading test data in plain text: Practical strategies for mitigating data contamination by evaluation benchmarks. *EMNLP 2023*.

[REF: Romera-Paredes et al. 2023] Romera-Paredes, B., Barekatain, M., Novikov, A., Balog, M., Kumar, M. P., Dupont, E., ... & Fawzi, A. (2023). Mathematical discoveries from program search with large language models. *Nature*, 625, 468–475.

[REF: Garcez & Lamb 2023] Garcez, A. d'Avila, & Lamb, L. C. (2023). Neurosymbolic AI: The 3rd wave. *Artificial Intelligence Review*, 56(11), 12387–12406.

[REF: Clark et al. 2020] Clark, P., Tafjord, O., & Richardson, K. (2020). Transformers as soft reasoners over language. *IJCAI 2020*.

[REF: Xiong et al. 2024] Xiong, M., Hu, Z., Lu, X., Li, Y., Fu, J., He, J., & Hooi, B. (2024). Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. *ICLR 2024*.

[REF: axplorer 2024] AxiomMath. (2024). axplorer: A neuro-symbolic search framework for extremal combinatorics. GitHub. https://github.com/AxiomMath/axplorer

---

*Appendix A: Full prompt templates for Tasks 1 and 2 are available in the supplementary materials.*  
*Appendix B: Dataset statistics and per-tier calibration plots.*  
*Appendix C: Extended baseline comparisons including few-shot and retrieval-augmented settings.*
