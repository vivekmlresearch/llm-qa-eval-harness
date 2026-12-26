# Licensing & Model Attribution

## 1. Harness Codebase
- **License**: Apache License 2.0
- Applies to all Python (`eval_harness/`), frontend (`index.html`), criteria definitions (`eval_harness/criteria_defs/`), and test code in this repository.

## 2. Open-Weights Models Supported in the Live Predictor
Model weights are **not** stored in this GitHub repository; they are fetched on demand from Hugging Face Hub or a user-configured remote weight host (e.g., Google Cloud Storage / Cloud Run).

| Model | Provider | Parameters | License | Commercial Use | Redistribution / Notes |
| --- | --- | --- | --- | --- | --- |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | Hugging Face | 135M | **Apache-2.0** | Yes | Permissive; attribution required |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Hugging Face | 360M | **Apache-2.0** | Yes | Permissive; attribution required |
| `onnx-community/Phi-4-mini-instruct-ONNX-GQA` | Microsoft | 3.8B | **MIT** | Yes | Permissive; include MIT copyright & notice |
| `onnx-community/gemma-4-E2B-it-ONNX` | Google DeepMind | E2B | **Gemma Terms of Use** | Subject to Gemma Terms | Requires accepting Google Gemma Terms of Use & Prohibited Use Policy |

## 3. Google Cloud DLP (Sensitive Data Protection)
- Used optionally via `GoogleCloudDLPScanner` (`eval_harness/pii_safety.py`) for enterprise PHI/PII inspection and de-identification (`content:inspect` & `content:deidentify`), subject to Google Cloud Platform Terms of Service. Offline/browser fallback uses the Apache-2.0 local scanner included in this repo.
