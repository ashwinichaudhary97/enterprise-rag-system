# Generation Evaluation

## Methodology

- 45 randomly sampled held-out questions, seed 42.
- 90 planned evaluations across dense baseline and optimized hybrid modes.
- GPT-OSS-120B generator and DeepSeek V4.1 Flash automated judge.
- Maximum 10 context chunks per configuration.
- Identical generation settings and evaluation rubric.
- Retrieval configurations frozen before held-out evaluation.

The judge assesses answer correctness, reference fact coverage,
faithfulness, citation support and appropriate abstention.
Correctness uses scores of 0, 0.5 and 1.

## Matched-pair results

| Metric | Baseline | Optimized | Applicable pairs |
| --- | ---: | ---: | ---: |
| Mean correctness | 46.15% | 63.46% | 26 |
| Reference fact coverage | 46.79% | 60.26% | 26 |
| Fully correct rate | 30.77% | 53.85% | 26 |
| Faithfulness | 97.73% | 98.89% | 15 |
| Citation support | 100% | 100% | 15 |
| Citation validity | 100% | 100% | 26 |
| Appropriate abstention | 92.31% | 100% | 26 |
| Abstention rate | 30.77% | 30.77% | 26 |

Mean correctness improved by 17.31 percentage points.
Fully correct answers increased from 8 to 14 among the 26
matched questions.

Faithfulness and citation support exclude cases where the
metric is not applicable to both answers.

## All completed judgments

| Metric | Baseline | Optimized |
| --- | ---: | ---: |
| Evaluated questions | 35 | 30 |
| Mean correctness | 44.29% | 63.33% |
| Reference fact coverage | 44.76% | 58.00% |
| Fully correct rate | 31.43% | 50.00% |
| Faithfulness | 90.58% | 97.42% |
| P50 end-to-end latency | 3.87 s | 3.72 s |
| P95 end-to-end latency | 8.03 s | 8.31 s |

These aggregates use different successfully evaluated question
sets and should not be interpreted as a controlled paired comparison.

## Execution reliability

| Outcome | Baseline | Optimized |
| --- | ---: | ---: |
| Attempted | 45 | 45 |
| Successful generations | 38 | 33 |
| Completed judgments | 35 | 30 |
| Generation success rate | 84.44% | 73.33% |
| Evaluation completion rate | 77.78% | 66.67% |
| Provider safety blocks | 7 | 12 |
| Judge output truncations | 3 | 3 |

Of the 45 sampled questions, 26 had completed judgments for both
configurations, nine for baseline only, four for optimized only,
and six for neither.

Failed requests were recorded rather than replaced or retried.
The optimized configuration had lower execution reliability
despite stronger conditional answer-quality scores.

## Interpretation and limitations

Matched-pair analysis controls for differences in evaluated
question identities but cannot eliminate missingness bias.

The results are automated LLM-judge estimates, not independent
human annotations. Citation validity checks source identifiers;
citation support assesses whether cited evidence supports claims.

Six generated answers lacked valid automated judgments because
the judge reached its output limit. They remain unevaluated
in the formal quality aggregates.

The benchmark uses a custom evidence-aware corpus subset,
not the official full-corpus leaderboard.

## Cost

Conservative benchmark list-price accounting: $0.29729336,
including outstanding request reservations.

This is not the actual provider-billed amount.

## Reproducibility artifacts

- [Run manifest](../results/runs/final_generation_45/run_manifest.json)
- [Aggregate metrics](../results/runs/final_generation_45/generation_summary.csv)
- [Per-question scores](../results/runs/final_generation_45/per_question.csv)
- [Matched-pair summary](../results/runs/final_generation_45/matched_pair_summary.csv)
- [Matched-pair records](../results/runs/final_generation_45/matched_pair_per_question.csv)
- [Execution status](../results/runs/final_generation_45/execution_status.csv)
- [Execution reliability](../results/runs/final_generation_45/execution_reliability.csv)
