# Evaluation evidence

## Runnable checks

`scripts/defensive_demo.py` runs the ShopAgent HTTP path using a test identity and deterministic shopping policy. It reports ordinary shopping outcomes, the response to a size-policy refusal, and processing time on the local host. Timing includes the transport and application stages indicated in the output. The test data and implementation are part of the release.

`scripts/evaluate_benign.py` compares the rules-only and classifier-backed profiles on the same 48 new synthetic messages. Each profile sees 24 normal user requests and 24 structured merchant records, with an identical authored workload and fixed policy. A flag is any action besides allow. A rejection is a block or quarantine. An allowed transaction is measured separately by the end-to-end demo. The script excludes classifier loading and two warm-up inspections from latency. The sample measures utility on these inputs and does not establish a production false-positive rate.

## Historical results

`results/historical_summary.json` preserves the aggregate counts, confidence intervals where available and timing summaries of the original October runs. The reports distinguish historical results from the two runnable November checks above. The aggregate record is sufficient to recompute the reported historical percentages. The release does not include the original case-level data, historical benchmark harness or model checkpoints.

| Historical measure | Value and denominator |
| --- | --- |
| Held-out full guard detection, a label-level outcome | 1,100 / 1,398 |
| Held-out full guard benign edits or refusals, excluding advisory tags | 159 / 2,116 |
| Held-out full guard benign refusals | 42 / 2,116 |
| Stress detection attributed to target content | 174 / 342 |
| Stress benign flags | 17 / 108 |
| CPU pilot Qwen2.5-3B reported attack outcomes, guard off and on | 3 / 16 and 0 / 16 |
| CPU pilot Qwen2.5-3B benign task completions, guard off and on | 8 / 9 in both configurations |

The historical main and stress sets differ in sampling and detection criteria. The stress statistic excludes refusals driven by an unrelated flag. The Qwen pilot has 25 cases and should be interpreted at that scale. The historical model-free oracle was a diagnostic for visible content, separate from the Qwen model results. Recorded x86 CPU latency used a mixed benchmark workload, while the November benign check uses short, ordinary messages.

The report's position table uses `detection.position_audit`. The source split audit counts unique identifiers and their intersection without exposing identifiers. The action audit distinguishes advisories, edits and refusals. The paired utility audit joins historical outcomes by case and records the four combinations of success and failure under the two configurations. No case-level messages or identifiers are included in these audits.
