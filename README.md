# LLM QA Evaluation Harness

A versioned, testable evaluation harness for question-answering (QA) apps.

**Build Using Antigravity:** https://vivekmlresearch.github.io/llm-qa-eval-harness/

## Features

- **Multi-metric scoring**: Scores every test case on **faithfulness**, **relevance**, and **completeness** against a reference answer.
- **Structured failure diagnosis**: For every low-scoring case, identifies the failure type (`hallucination`, `missing_context`, `wrong_retrieval`, or `refusal`), quotes the exact offending span from `model_answer`, and links it back to the retrieved source passage.
- **Dashboard & summary**: Outputs a terminal dashboard table, Markdown report, and interactive HTML dashboard, plus a summary of the most common failure mode.
- **Versioned & testable criteria**: Semantic-versioned, SHA-256-hashed criteria in `eval_harness/criteria_defs/` with unit and regression tests, plus `compare` for tracking deltas across model or prompt changes.

## Quick Start

```bash
pip install -e .

# Validate versioned criteria
qa-eval validate-criteria

# Run evaluation with the offline local heuristic judge
qa-eval run --dataset examples/sample_qa_dataset.json --criteria-version 1.0.0 --output-dir eval_output

# Run with an OpenAI-compatible LLM judge
OPENAI_API_KEY=... qa-eval run --dataset examples/sample_qa_dataset.json --judge openai:gpt-4o-mini --output-dir eval_output_v2

# Compare two runs after a model or prompt change
qa-eval compare eval_output/report.json eval_output_v2/report.json

# Run unit and golden regression tests
python3 -m unittest discover -s tests -v

# Launch the interactive HTML playground locally
qa-eval serve --port 8080
```

## Interactive HTML Frontend

Open [`index.html`](index.html) directly in any browser (or enable **GitHub Pages** on `main` / root) to:
- Switch between versioned criteria (`v1.0.0` vs `v1.1.0`) live
- Test custom QA cases with retrieved passages or load failure-mode presets
- View the live dashboard table, failure-mode distribution, highlighted offending spans, and linked passages
- Export `report.json` directly from the browser
