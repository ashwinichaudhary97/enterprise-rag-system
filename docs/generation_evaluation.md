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

## Subsequent Prompt Evaluation

The remaining 105 questions from the original test partition
were used to compare the original prompt against a revised
completeness-oriented prompt, with hybrid retrieval and
a ten-chunk context budget.

| Metric | Original prompt | Revised prompt |
| --- | ---: | ---: |
| Mean correctness | 66.67% | 69.17% |
| Reference fact coverage | 58.41% | 61.61% |
| Faithfulness | 95.33% | 96.22% |
| Citation support | 100% | 100% |
| Appropriate abstention | 96.67% | 95.00% |

There were 60 matched evaluations, including 52 jointly
applicable faithfulness and citation-support pairs.
The original prompt completed 68 of 105 evaluations,
and the revised prompt completed 65 of 105.

The revised prompt was selected for subsequent development.

## Expanded Evidence Context

The 65 successfully judged revised-prompt questions were reused
to evaluate expanded context. This is development optimization,
not independent held-out evaluation.

The revised prompt was retained while context selection changed
from ten distinct-document chunks to 15 chunks with a maximum
of three per document.

| Metric | Previous context | Expanded context | Pairs |
| --- | ---: | ---: | ---: |
| Mean correctness | 67.86% | 79.46% | 56 |
| Reference fact coverage | 61.84% | 73.57% | 56 |
| Faithfulness | 96.02% | 98.82% | 48 |
| Citation support | 100% | 98.96% | 48 |
| Citation validity | 100% | 100% | 56 |
| Appropriate abstention | 94.64% | 98.21% | 56 |

Of 65 attempted expanded-context evaluations, 56 completed.
Four generation failures and five invalid judgments prevented
evaluation of the remaining nine questions.

Across all 56 completed evaluations:

| Metric | Expanded context |
| --- | ---: |
| Mean correctness | 79.46% |
| Fully correct answers | 69.64% |
| Reference fact coverage | 73.57% |
| Faithfulness | 98.91% |
| Citation support | 99.04% |
| Citation validity | 100% |
| Appropriate abstention | 98.21% |
| Median end-to-end latency | 4.41 s |
| P95 end-to-end latency | 7.48 s |

Faithfulness and citation support each use 52 applicable answers.

## Additional Optimization Experiments

| Comparison | Matched questions | Expanded context | Candidate |
| --- | ---: | ---: | ---: |
| Reranked augmentation | 54 | 79.63% | 82.41% |
| High reasoning | 48 | 84.38% | 82.29% |

Reranked augmentation improved conditional correctness but
reduced faithfulness and introduced additional CPU inference
overhead. It was not selected.

High reasoning increased the reasoning effort and completion
token limit together. It reduced matched correctness and
increased mean end-to-end latency from 4.67 to 8.57 seconds.
It was not selected.

Answer refinement was stopped after 28 of 56 planned questions.
All 28 attempted evaluations completed, with mean correctness
of 73.21%. Refinement was not selected.

The selected configuration retains the revised prompt, expanded
context, default reasoning effort and weighted hybrid retrieval
without reranking or answer refinement.

## Final Evaluation Scope

The original retrieval evaluation remains independent of the
subsequent generation optimization.

Generation comparisons use automated judgments and conditional
matched subsets. Different comparison subsets must not be
treated as directly comparable overall scores.

The 84.38% correctness result applies specifically to the
48-question matched reasoning comparison. The overall completed
expanded-context correctness score is 79.46%.

The final generation configuration has not been independently
evaluated on a fresh test set or evaluated across all 150
original test questions.

## Optimization Artifacts

Original aggregate and matched comparison CSV files are
available in [generation optimization results](../results/runs/generation_optimization/).


## Final configuration validation

See [final configuration validation](final_configuration_validation.md) for the paired development comparison and extended benchmark coverage.
