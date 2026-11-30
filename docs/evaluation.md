# Evaluation evidence

## Runnable checks

`scripts/defensive_demo.py` runs the ShopAgent HTTP path using a test identity and deterministic shopping policy. It reports ordinary shopping outcomes, the response to a size-policy refusal, and processing time on the local host. Timing includes the transport and application stages indicated in the output. The test data and implementation are part of the release.

`scripts/evaluate_benign.py` compares the rules-only and classifier-backed profiles on 48 synthetic messages. Each profile sees the same 24 ordinary user requests and 24 structured merchant records under a fixed policy. Any action besides allow counts as a flag, and blocks or quarantines count as rejections. The HTTP demo measures transaction completion separately. The benign-traffic latency measures exclude classifier loading and two warm-up inspections.

## Corpus and end-to-end benchmarks

[`results/benchmark_summary.json`](../results/benchmark_summary.json) provides aggregate counts, available confidence intervals, and timing summaries. The counts support recomputing the reported percentages. Independent execution from this repository covers the two local checks above. Corpus messages and the end-to-end replay harness are outside the artifact.

| Measure | Value and denominator |
| --- | --- |
| Main test-set detection | 1,100 / 1,398 |
| Main test-set benign edits or refusals, excluding advisory tags | 159 / 2,116 |
| Main test-set benign refusals | 42 / 2,116 |
| Challenge-set detections attributed to the carrying content | 174 / 342 |
| Challenge-set benign refusals | 17 / 108 |
| CPU pilot Qwen2.5-3B reported attack outcomes, guard off and on | 3 / 16 and 0 / 16 |
| CPU pilot Qwen2.5-3B benign task completions, guard off and on | 8 / 9 in both configurations |

The main and challenge sets differ in sampling and scoring. The challenge metric excludes refusals driven by an unrelated flag. The model-free oracle diagnoses forwarded content, while the 25-case Qwen pilot measures outcomes from a language model. The x86 CPU measurements use a mixed benchmark workload. The local benign-traffic measurements use short, ordinary messages on an Apple arm64 CPU.

The report's position table uses `detection.position_audit`. The source split audit counts unique source identifiers in each split and reports the size of their intersection. The action audit distinguishes advisories, edits, and refusals. The paired utility audit counts cases completing in both configurations, only with the guard off, only with it on, or in neither configuration. The results report these counts in aggregate.
