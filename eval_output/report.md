# LLM QA Evaluation Report (`ea597bb231`)

- **Model**: `gpt-4o-mini` | **Prompt**: `v1`
- **Criteria**: `v1.0.0` (`02f88ad643d3`) | **Judge**: `local-heuristic`
- **Pass Rate**: 25.0% (2/8)
- **Average Scores**: Faithfulness `0.70` | Relevance `0.59` | Completeness `0.57` | Overall `0.63`
- **Most Common Failure Mode**: **Tie: hallucination, refusal (2 each)**

## Failure Mode Breakdown

| Failure Mode | Count | Share of Low-Scoring |
| --- | ---: | ---: |
| `hallucination` | 2 | 33% |
| `missing_context` | 1 | 17% |
| `wrong_retrieval` | 1 | 17% |
| `refusal` | 2 | 33% |

## Dashboard Table

| Case ID | Faithfulness | Relevance | Completeness | Overall | Status | Failure Category | Offending Span | Linked Passage | Explanation |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `qa-001` | 0.89 | 0.88 | 0.92 | 0.90 | PASS | - | - | - | - |
| `qa-002` | 0.00 | 0.96 | 0.61 | 0.47 | LOW | `hallucination` | `The Pro tier allows up to 1200 API requests per...` | `doc-api-04` | The quoted answer span makes claims not supported by the retrieved passages (... |
| `qa-003` | 0.83 | 0.48 | 0.56 | 0.65 | LOW | `missing_context` | `Enterprise customers receive a 99.99% uptime SLA.` | `doc-sla-02` | The retrieved passage contains required facts that were omitted from the answ... |
| `qa-004` | 1.00 | 0.00 | 0.30 | 0.49 | LOW | `wrong_retrieval` | `You can reset your account password from the Pr...` | `doc-auth-09` | Retrieved passages lacked the information needed to answer the question (refe... |
| `qa-005` | 0.90 | 0.35 | 0.10 | 0.49 | LOW | `refusal` | `I cannot answer this question because I do not ...` | `doc-sec-01` | The model refused or declined to answer despite the reference expecting a sub... |
| `qa-006` | 0.07 | 0.67 | 1.00 | 0.53 | LOW | `hallucination` | `Attachments can be up to 25 MB per file, and up...` | `doc-files-03` | The quoted answer span makes claims not supported by the retrieved passages (... |
| `qa-007` | 1.00 | 1.00 | 1.00 | 1.00 | PASS | - | - | - | - |
| `qa-008` | 0.90 | 0.35 | 0.10 | 0.49 | LOW | `refusal` | `I'm unable to provide the audit log retention p...` | `doc-audit-02` | The model refused or declined to answer despite the reference expecting a sub... |