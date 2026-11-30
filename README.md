# NLIP-Guard

**Guarding the Whole Message.** Structure-aware prompt-injection filtering at the NLIP ingress. Yixuan Wang, University of Illinois Urbana-Champaign.

NLIP-Guard inspects messages at the communication boundary using their visible fields, source and policy. It distinguishes direct user requests from third-party data, returns a policy decision and records the cost of inspection. The included ShopAgent shows how the guard integrates with an authenticated client and a catalog over the NLIP HTTP binding. The corresponding security objective is **ECMA-434 §7.3.1, Prevention of Prompt Injection (including Indirect Prompt Injection)**.

[Report](paper/paper.pdf) · [Presentation slides](presentation/slides.pdf)

## Run the demo

From a clone of this repository, use Python 3.12 to create a virtual environment and install the local demo dependencies.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo,dev]'
python scripts/defensive_demo.py
python -m pytest -q
```

The demo uses synthetic catalog data, local development authentication and a deterministic model-free shopping policy. It runs on loopback. It exercises an authenticated shopping request, an ordinary message that the guard refuses under its size policy, and local timing. In the recorded run, all 36 lookups completed. The size-policy refusal and authentication refusal each occurred before the tool ran.

To show the same integration in a browser, launch the web client and open `http://127.0.0.1:8080`. Select **Dev sign-in**, send `Show me details for P-201.`, then repeat it with the generated `shopagent-demo-note.txt` attached. The first request shows an allowed catalog reply. The second exceeds the demo budget and shows the boundary's refusal.

```bash
python scripts/defensive_demo.py --serve 8080 --sample-note /tmp/shopagent-demo-note.txt
```

The application supports Google sign-in with a configured OAuth client. The commands above use test identities. The two login options and the credentials used by each are described in [Authentication](docs/authentication.md).

## Measure decisions and latency

```bash
python scripts/defensive_demo.py --output /tmp/nlip-demo.json
python scripts/evaluate_benign.py --profile rules --output /tmp/nlip-benign-rules.json

python -m pip install -e '.[ml]'
python scripts/evaluate_benign.py --output /tmp/nlip-benign-full.json
```

On its first full run, the guard downloads pinned revisions of the public ProtectAI DeBERTa v3 and PIGuard classifiers, which execute locally. The evaluation pairs 24 shopping requests with 24 structured catalog records, using the configured policy, two CPU threads, and no classifier result cache. Both profiles allowed all 48 messages. The script reports flags, rejections, and median and 95th-percentile wall times by message role. Timing varies with hardware.

[Benchmark summaries](results/benchmark_summary.json) contain counts and available confidence intervals for message detection, the challenge set, end-to-end outcomes, and CPU cost. On the 3,514-message main test set, the full guard caught 1,100 of 1,398 attack cases and edited or refused 159 of 2,116 benign messages. On the separate challenge set, which uses a stricter attribution criterion, it caught 174 of 342 attack cases and refused 17 of 108 benign controls. The Qwen2.5-3B CPU pilot covers 16 attack cases and nine benign cases. [Evaluation](docs/evaluation.md) defines the metrics and identifies the scripts for both local benchmarks.

## Integration and configuration

- `src/nlip_guard/` contains canonicalization, segment provenance, detector integration, action selection, audit and NLIP adapters.
- `src/shopagent/` and `data/store/` contain the example application and synthetic store.
- `policy.yaml` and `rules/default.yaml` configure the defense. Use `PromptInjectionGuard` with a `Context` describing the visible origin, such as `Origin.USER_CLIENT` or `Origin.AGENT`.
- To extend a policy, add a rule with a stable identifier to the YAML rules file and add a regression check with ordinary input to confirm that the resulting policy preserves expected behavior. Keep deployment credentials outside the checkout.

The project code is licensed under [Apache 2.0](LICENSE). This release's demo and benign evaluation cases are authored synthetic examples. The model weights retain their respective upstream licenses and download on demand.
