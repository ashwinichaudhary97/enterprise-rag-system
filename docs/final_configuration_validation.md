# Final Configuration Validation

## Objective

Evaluate whether increased retrieval depth and document diversity
improve generated-answer quality without additional inference models.

## Configuration

| Parameter | Control | Candidate |
| --- | ---: | ---: |
| Retrieval depth | 50 | 100 |
| Maximum chunks per document | 3 | 1 |
| Maximum context chunks | 15 | 15 |
| Context token budget | 5760 | 5760 |

Generator, judge, prompt, index and fusion weights were unchanged.

## Development evaluation

Both configurations attempted the same 30 development questions.
The control completed 22 judgments and the candidate completed 19.
There were 19 matched judgments.

| Metric | Matched | Control | Candidate | Change (pp) |
| --- | ---: | ---: | ---: | ---: |
| correctness | 19 | 97.37% | 89.47% | -7.89 |
| fact_coverage | 19 | 92.98% | 82.25% | -10.73 |
| fully_correct_rate | 19 | 94.74% | 78.95% | -15.79 |
| faithfulness | 19 | 98.72% | 98.25% | -0.47 |
| citation_support | 19 | 97.37% | 97.37% | +0.00 |
| citation_valid | 19 | 100.00% | 100.00% | +0.00 |
| appropriate_abstention | 19 | 100.00% | 100.00% | +0.00 |

## Decision

The candidate was rejected. Three fully correct control answers
became partially correct, with no correctness improvements among
matched questions.

Greater document diversity may remove complementary passages from
the same document, but this mechanism was not independently verified.

The deployed configuration remains unchanged.

## Extended benchmark coverage

A separate evaluation of the retained production configuration
attempted all 150 questions in the original test partition.

| Metric | Result |
| --- | ---: |
| Successfully judged | 99/150 |
| Correctness | 75.76% |
| Reference fact coverage | 72.62% |
| Fully correct answers | 64.65% |
| Faithfulness | 96.45% |
| Citation support | 97.66% |
| Citation validity | 100% |
| Appropriate abstention | 97.98% |

The remaining 51 questions lack valid judgments. These results
describe successful evaluations rather than complete test-set quality.

The original test partition was reused for error analysis and
optimization experiments. A fresh independent evaluation would be
required to establish final generalization performance.

## Artifacts

- [Matched summary](../results/runs/final_configuration_validation/matched_summary.csv)
- [Per-question comparison](../results/runs/final_configuration_validation/matched_per_question.csv)
- [Control summary](../results/runs/final_configuration_validation/dev_control/generation_summary.csv)
- [Candidate summary](../results/runs/final_configuration_validation/dev_candidate/generation_summary.csv)
- [Retrieval experiments](retrieval_depth_optimization.md)
