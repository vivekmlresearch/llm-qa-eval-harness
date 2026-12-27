# LLM Evaluation & Interpretability (`v3.2`)

An enterprise-grade, Material 3 Expressive **LLM Evaluation, Interpretability & Compute Research Suite** combining a zero-server browser workbench (`index.html`), a versioned Python QA evaluation harness (`eval_harness/`), live next-token probability prediction (Google Gemini API + in-browser WebGPU/WASM open weights), transformer layer weight heatmaps, and an interactive **JAX · Flax NNX · Tunix · MaxText** lab..

**Live Interactive App (GitHub Pages):** https://vivekmlresearch.github.io/llm-qa-eval-harness/

---

## Application Screenshots

### 1. LLM Control Tower & Production Agentic Metrics
Monitors fleet health, SPIFFE identity, Cloud DLP redactions, Model Armor alerts, the 10 prioritized production agentic metrics, online drift & slice performance, and **Reasoning-Effort vs Quality & Cost** curves.

![LLM Control Tower](docs/screenshots/control-tower.png)

### 2. Live Top-10 Next-Token Predictor
Streams real next-token predictions and top-10 softmax probability distributions with per-step **Entropy (bits)** and **Perplexity (PPL)**, researcher probes (`HLE-Diamond`, `Knowledge Conflict`, `IFBench`, `Sycophancy`, `AgentDojo`, `BFCL/MCP`), `Top-P` / `Top-K` / `Reasoning Effort` controls, and support for **Google Gemini API** (Free & Paid tiers) as well as **in-browser WebGPU/WASM open weights** (`SmolLM2`, `Phi-4`, `Gemma 4`).

![Live Top-10 Predictor](docs/screenshots/live-top10-predictor.png)

### 3. Evaluation & Quality — 3-Pillar LLM Research Framework
Evaluates datasets against versioned, SHA-256-verified scoring criteria (`v1.0.0`, `v1.1.0`, `v2.0.0`), highlights exact offending answer spans linked to retrieved source passages, applies **Cloud DLP** PHI/PII redaction and **Model Armor** safety checks, and tracks **Citation Precision** and **Omniscience** across the 3-Pillar Research Suite.

![Evaluation & Quality](docs/screenshots/evaluation-quality.png)

### 4. Layer Weights Flow & Attention Matrix Heatmaps
Visualizes tokenization, embedding projections, pre-norm residual blocks, multi-head scaled dot-product attention (`softmax((Q·Kᵀ)/√d_head)·V`), GELU MLP activations, and all 6 weight matrices (`W_q`, `W_k`, `W_v`, `W_o`, `W_up`, `W_down`) using direct HTML5 2D Canvas `ImageData` pixel buffers with interactive cell inspection.

![Layer Weights Flow](docs/screenshots/layer-weights-flow.png)

### 5. Google AI Training & Compute Stack — JAX · Flax NNX · Tunix · MaxText
Explains and runs real enterprise tasks across **JAX** (`jit`, `grad`, `vmap`), **Flax NNX** (`nnx.Module`, `nnx.Param`), **Tunix** (GRPO post-training with verifiable rewards), and **MaxText** (3D `Data × FSDP × Tensor` mesh sharding & HBM/MFU estimation) — runnable **free in-browser** via `Float32Array` compute or with your **Gemini API key** stored in `sessionStorage` only.

![JAX, Flax NNX, Tunix, and MaxText Lab](docs/screenshots/jax-nnx-tunix-maxtext.png)

---

## Key Capabilities

### Material 3 Expressive UI & Enterprise Controls ([`DESIGN.md`](DESIGN.md))
- **Light Mode Default + Dark Mode**: Tonal surface hierarchy, dynamic color tokens, `Google Sans Flex` & `Roboto Mono` typography, and WCAG 2.2 AA contrast.
- **Adaptive & Accessible**: Responsive desktop navigation rail → mobile bottom bar, `Compact` / `Comfortable` density toggle, `Reduce Motion` toggle (`prefers-reduced-motion` aware), and `Ctrl+K` / `Cmd+K` **Command Palette**.
- **Role-Adaptive Views**: Switch between `Agent Operator`, `Compliance Auditor`, `Eval Analyst`, `Executive`, and `Platform Admin`.

### 8 Interactive Surfaces in [`index.html`](index.html)
1. **LLM Control Tower**: Active ADK agents, A2A orchestration graph, HITL approval queue with SPIFFE signing, 10 prioritized agentic metrics (Task Completion, Trajectory Score, Tool Calling Accuracy, Citation Precision, Over-refusal, Prompt Injection Success, P90/P99 Latency + Cost, Paraphrase Consistency, Slice Drift, Reasoning-Effort vs Quality curve).
2. **Live Top-10 Predictor**:
   - **Google Gemini API**: `Gemini 2.5 Flash`, `2.5 Flash-Lite`, `2.5 Pro`, `Gemini 3 Pro Preview` with `responseLogprobs: true, logprobs: 10`. API key stays strictly in your browser `sessionStorage`.
   - **In-Browser Open Weights**: `@huggingface/transformers@4` + ONNX Runtime Web (`WebGPU` / `WASM SIMD`) for `SmolLM2-135M/360M`, `Phi-4-mini-instruct-ONNX`, and `gemma-4-E2B/E4B-it-ONNX` (with custom GCS/CDN mirror URL support).
   - **Custom Remote Endpoint**: Connect any OpenAI-compatible vLLM / Cloud Run endpoint.
3. **Evaluation & Quality**: 3-Pillar LLM Research Evaluation Framework (`Core Capability & Reasoning`, `Groundedness, Faithfulness & Knowledge`, `Safety, Robustness & Alignment`), live criteria switching (`v1.0.0` / `v1.1.0` / `v2.0.0`), Cloud DLP PHI/PII redaction toggle, human feedback capture, and JSON report export.
4. **Trace Explorer & Audit**: End-to-end execution traces (`prompt → tool calls → intermediate results → final output`), "Why did the agent do this?" explainability, Model Armor safety flags, and exportable compliance trace packages.
5. **Skills Studio (`skills.md`)**: Live `skills.md` editor, schema validator, and ADK/MCP capability binding.
6. **Layer Weights Flow**: Interactive transformer pipeline diagram, attention head heatmaps, and full-layer weight matrix zoom with min/max/mean/std statistics.
7. **JAX / NNX / Tunix / MaxText**: Dual-mode enterprise sandbox (Free In-Browser `Float32Array` Compute + Gemini API live Python synthesis) with real-time `<canvas>` telemetry charts.
8. **Licensing & Storage**: License matrix (`Apache-2.0`, `MIT`, `Gemma Terms of Use`, `GCP Service Terms`) and GCS/Hugging Face weight-hosting guidance.

---

## Python Evaluation Harness (`eval_harness/`)

The Python package provides deterministic, CI-friendly evaluation with versioned criteria, pluggable judges, PII/safety scoring, and multi-format reporting.

### Installation & CLI Quick Start

```bash
pip install -e .

# 1. Validate versioned scoring criteria and SHA-256 hashes
qa-eval validate-criteria

# 2. Run offline evaluation with the local heuristic judge
qa-eval run --dataset examples/sample_qa_dataset.json --criteria-version 2.0.0 --output-dir eval_output

# 3. Run with an OpenAI-compatible LLM judge
OPENAI_API_KEY=... qa-eval run --dataset examples/sample_qa_dataset.json --judge openai:gpt-4o-mini --output-dir eval_output_v2

# 4. Compare two evaluation runs after a model or prompt change
qa-eval compare eval_output/report.json eval_output_v2/report.json

# 5. Launch the interactive HTML workbench locally
qa-eval serve --port 8080
```

### Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Repository Structure

```text
llm-eval-harness/
├── index.html                  # Self-contained M3 Expressive web workbench (v3.2)
├── DESIGN.md                   # Material 3 Expressive design tokens & rationale
├── LICENSING.md                # Codebase & open-weights licensing details
├── pyproject.toml              # Python package config & `qa-eval` CLI entrypoint
├── docs/
│   └── screenshots/            # Live UI screenshots embedded in README.md
├── eval_harness/
│   ├── cli.py                  # CLI commands: validate-criteria, run, compare, serve
│   ├── criteria.py             # Criteria loader & SHA-256 integrity verification
│   ├── criteria_defs/          # Versioned JSON criteria (v1.0.0, v1.1.0, v2.0.0)
│   ├── evaluator.py            # Scoring, failure classification & span-to-passage linking
│   ├── judges.py               # Local heuristic judge & OpenAI-compatible LLM judge
│   ├── models.py               # Pydantic data models for cases, scores & reports
│   ├── pii_safety.py           # Cloud DLP-style PHI/PII detection & safety evaluation
│   └── reporters.py            # Terminal, JSON, Markdown & HTML report generators
├── examples/                   # Sample QA datasets
├── skills/                     # Agent skill definitions (skills.md)
└── tests/                      # Unit and golden regression tests (12 tests)
```

---

## Security & Privacy

- **Zero Server-Side Key Storage**: Any Google Gemini API key or Remote Bearer Token entered in the UI is kept strictly in your browser (`sessionStorage` if opted in) and sent directly from your browser to the selected API endpoint.
- **PII / PHI Protection**: Includes Cloud DLP-aligned PHI/PII detection and redaction workflows in both the Python harness (`eval_harness/pii_safety.py`) and the interactive UI.

## License

- Repository code & evaluation harness: **Apache-2.0** (see [`LICENSING.md`](LICENSING.md)).
- Third-party open-weight models (`SmolLM2`, `Phi-4`, `Gemma 4`) remain subject to their respective upstream licenses (`Apache-2.0`, `MIT`, and `Gemma Terms of Use`).
