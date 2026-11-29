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

On its first full run, the guard downloads pinned revisions of the public ProtectAI DeBERTa v3 and PIGuard classifiers. Both classifiers execute locally. The benign-message evaluation uses 24 shopping intents paired with 24 structured catalog records. It uses the release policy, two CPU threads for model inference and a disabled classifier result cache. Both profiles allowed all 48 messages in the recorded run. The script reports flags, rejections, and median and 95th-percentile wall times by message role. These are controlled sample measurements and timing will vary with hardware.

The archived counts and confidence intervals in [historical_summary.json](results/historical_summary.json) are from the October 2026 detection, stress, end-to-end and CPU-cost runs. The main test set contained 3,514 messages. With the full guard, 1,100 of 1,398 attack messages were detected and 159 of 2,116 benign messages were flagged. The separate stress set used a stricter attribution criterion, with 174 of 342 detections and 17 of 108 benign flags. The Qwen2.5-3B CPU pilot covered 16 attack cases and 9 benign cases. Historical aggregate evidence and the new runnable measurements are described in [Evaluation](docs/evaluation.md).

## Integration and configuration

- `src/nlip_guard/` contains canonicalization, segment provenance, detector integration, action selection, audit and NLIP adapters.
- `src/shopagent/` and `data/store/` contain the example application and synthetic store.
- `policy.yaml` and `rules/default.yaml` configure the defense. Use `PromptInjectionGuard` with a `Context` describing the visible origin, such as `Origin.USER_CLIENT` or `Origin.AGENT`.
- To extend a policy, add a rule with a stable identifier to the YAML rules file and add a regression check with ordinary input to confirm that the resulting policy preserves expected behavior. Keep deployment credentials outside the checkout.

The project code is licensed under [Apache 2.0](LICENSE). This release's demo and benign evaluation cases are authored synthetic examples. The model weights retain their respective upstream licenses and download on demand.
