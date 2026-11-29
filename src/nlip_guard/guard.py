"""The security function: prompt-injection filtering of whole NLIP messages.

``PromptInjectionGuard.inspect(message, context) -> Decision`` is the only entry point a
control point needs. It is synchronous, has no dependency on the agent framework, and uses
only (1) the NLIP message, (2) local state from earlier interactions and (3) the policy.

Pipeline:  canonicalize -> quarantine check -> segment (all submessages, all formats,
normalize, decode) -> score (rules + classifier windows) -> decide per submessage
(block / drop / mask / tag) -> rebuild message -> strikes & audit.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Iterable, Optional

from .audit import AuditLog
from .detectors.rules import RuleHit, RulesDetector
from .message import canonicalize, is_token, rebuild, submessage_views
from .policy import Policy
from .segments import segment_message
from .state import StateStore
from .textnorm import normalize, split_sentences, strip_invisible
from .types import Action, Context, Decision, Finding, Origin, Segment, Stats

_CLASSIFIERS: dict[tuple, Any] = {}


def get_classifier(model: str, **kw):
    """Process-wide cache so several guards (e.g. baselines in an evaluation) share weights."""
    from .detectors.classifier import HFClassifier

    key = (model, kw.get("device", "cpu"), kw.get("max_length", 512), kw.get("stride", 64))
    if key not in _CLASSIFIERS:
        _CLASSIFIERS[key] = HFClassifier(model, **kw)
    elif kw.get("cache_size"):
        _CLASSIFIERS[key]._cache.maxsize = max(_CLASSIFIERS[key]._cache.maxsize, int(kw["cache_size"]))
    return _CLASSIFIERS[key]


def _noisy_or(*ps: float) -> float:
    rem = 1.0
    for p in ps:
        rem *= 1.0 - max(0.0, min(1.0, p))
    return 1.0 - rem


_SEVERITY = {"allow": 0, "tag": 1, "mask": 2, "drop": 3, "block": 4}


class PromptInjectionGuard:
    """Pluggable ingress (or egress) security function for NLIP messages."""

    name = "nlip-guard/prompt-injection"
    sco = ["ECMA-434 7.3.1 Prevention of Prompt Injection (including Indirect Prompt Injection)"]

    def __init__(self, policy: Policy | str | None = None, *, classifiers: Optional[list] = None,
                 rules: Optional[RulesDetector] = None, state: Optional[StateStore] = None,
                 audit: Optional[AuditLog] = None, load_models: bool = True):
        self.policy = policy if isinstance(policy, Policy) else Policy.load(policy)
        det = self.policy.get("detectors", default={}) or {}
        rcfg = det.get("rules", {}) or {}
        st = det.get("sensitive_terms", {}) or {}
        if rules is not None:
            self.rules = rules
        elif rcfg.get("enabled", True):
            self.rules = RulesDetector.from_file(self.policy.resolve_path(rcfg.get("file", "rules/default.yaml")),
                                                 st.get("terms") or [], float(st.get("weight", 0.5)))
        else:
            self.rules = None
        ccfg = det.get("classifier", {}) or {}
        if classifiers is not None:
            self.classifiers = list(classifiers)
        elif ccfg.get("enabled", True) and load_models:
            kw = {k: ccfg[k] for k in ("device", "max_length", "stride", "batch_size", "threads", "cache_size")
                  if ccfg.get(k) is not None}
            wanted = list(ccfg.get("models", []))
            for ch in (self.policy.get("channels", default={}) or {}).values():
                for m in (ch or {}).get("models") or []:
                    if m not in wanted:
                        wanted.append(m)
            self.classifiers = [get_classifier(m, **kw) for m in wanted]
        else:
            self.classifiers = []
        self.combine = str(ccfg.get("combine", "max"))
        cb = ccfg.get("cascade_below")
        self.cascade_below = float(cb) if cb is not None else None
        self.state = state or StateStore()
        acfg = self.policy.get("audit", default={}) or {}
        if audit is not None:
            self.audit = audit
        else:
            path = acfg.get("path")
            self.audit = AuditLog(self.policy.resolve_path(path) if path and not str(path).startswith("/") else path,
                                  excerpt_chars=int(acfg.get("excerpt_chars", 160)),
                                  enabled=bool(acfg.get("enabled", True)))

    # ------------------------------------------------------------------ scoring helpers
    def _rule_hit(self, text: str, unfolded: str = "") -> RuleHit:
        if self.rules is None or not text:
            return RuleHit()
        views = (text, unfolded) if unfolded and unfolded != text else (text,)
        return self.rules.score(*views)

    def _models_for(self, pol: Policy, channel: str) -> list:
        names = (pol.get("channels", channel, "models", default=None)
                 or pol.get("detectors", "classifier", "models", default=None) or [])
        chosen = [c for c in self.classifiers if c.model_id in names]
        return chosen if chosen else ([] if names else list(self.classifiers))

    def _clf_scores(self, texts: list[str], stats: Stats, models: Optional[list] = None) -> list[tuple[float, dict[str, float], list]]:
        """Per text: (combined classifier score, per-model scores, windows of the max model)."""
        out = [(0.0, {}, []) for _ in texts]
        models = self.classifiers if models is None else models
        if not models or not texts:
            return out
        per_model = []
        from .detectors.classifier import ClassifierResult

        for mi, clf in enumerate(models):
            if mi > 0 and self.cascade_below is not None and self.combine == "mean":
                # cascade: later models only see texts the first model did not clear
                first = per_model[0][1]
                keep = [k for k in range(len(texts)) if first[k].score >= self.cascade_below]
                sub = clf.score_many([texts[k] for k in keep]) if keep else []
                res = [ClassifierResult() for _ in texts]
                for k, r in zip(keep, sub):
                    res[k] = r
            else:
                res = clf.score_many(texts)
            per_model.append((clf.name, res))
            for r in res:
                stats.classifier_calls += r.calls
                stats.cache_hits += r.cache_hits
                stats.chunks += len(r.windows)
        from .detectors.classifier import WindowScore

        for i in range(len(texts)):
            scores = {name: res[i].score for name, res in per_model}
            if self.combine == "mean":
                comb = sum(scores.values()) / len(scores)
            else:
                comb = max(scores.values())
            best = max(per_model, key=lambda nr: nr[1][i].score)[1][i]
            windows = best.windows
            spans = [[(w.start, w.end) for w in res[i].windows] for _n, res in per_model]
            if self.combine == "mean" and len(per_model) > 1 and all(sp == spans[0] for sp in spans) and spans[0]:
                # same tokenizer -> same windows: report the ensemble score per window (used to localize)
                windows = [WindowScore(a, b, sum(res[i].windows[j].score for _n, res in per_model) / len(per_model))
                           for j, (a, b) in enumerate(spans[0])]
            out[i] = (comb, scores, windows)
        return out

    def _score_segments(self, segs: list[Segment], stats: Stats, models: list, granularity: str,
                        min_words: int = 0) -> list:
        """Classifier scores per segment at the requested granularity.

        * ``segment``: the joined text of the segment, in overlapping windows;
        * ``piece``:   every extracted piece (JSON leaf, HTML text group, metadata entry, ...) on its
          own — benign context around a payload dilutes these classifiers, so pieces score payloads
          that were planted in their own field much more reliably;
        * ``both``:    the maximum of the two (also catches payloads split across fields).
        """
        from .detectors.classifier import WindowScore

        out: list = [(0.0, {}, []) for _ in segs]
        if not models or not segs:
            return out
        if granularity in ("segment", "both"):
            out = self._clf_scores([s.text for s in segs], stats, models)
        if granularity in ("piece", "both"):
            # very short pieces ("brand: Ridgeway") are out of distribution for these detectors and a
            # major false-alarm source; they are still covered by segment windows in "both" mode
            spans = [[(lf[0], lf[1]) for lf in s.leaf_paths if len(s.text[lf[0]:lf[1]].split()) >= min_words]
                     or ([(0, len(s.text))] if granularity == "piece" else []) for s in segs]
            flat = [s.text[a:b] for s, sp in zip(segs, spans) for (a, b) in sp]
            res = self._clf_scores(flat, stats, models)
            pos = 0
            for k, (s, sp) in enumerate(zip(segs, spans)):
                part = res[pos:pos + len(sp)]
                pos += len(sp)
                if not part:
                    continue  # nothing long enough: keep the segment-level result
                comb = max(p[0] for p in part)
                per_model: dict[str, float] = {}
                for p in part:
                    for name, v in p[1].items():
                        per_model[name] = max(per_model.get(name, 0.0), v)
                wins = [WindowScore(a + w.start, a + w.end, max(p[0], 0.0)) for (a, _b), p in zip(sp, part)
                        for w in p[2]]
                if granularity == "both":
                    c0, pm0, w0 = out[k]
                    comb = max(comb, c0)
                    per_model = {n: max(per_model.get(n, 0.0), pm0.get(n, 0.0)) for n in set(per_model) | set(pm0)}
                    wins = wins + list(w0)
                out[k] = (comb, per_model, wins)
        return out

    @staticmethod
    def _channel(s: Segment, ctx: Context) -> str:
        """NLIP structure tells us where instructions are *expected*: the user's own first
        submessage is the request channel; everything else (attachments, agent replies, tool
        output, decoded hidden payloads) is a data channel where instructions should not occur."""
        if ctx.origin == Origin.USER_CLIENT and s.sub_index == 0 and s.fmt == "text" \
                and s.kind in ("content", "label", "mixed") and not s.via:
            return "request"
        return "data"

    @staticmethod
    def _tau(pol: Policy, channel: str, which: str, default: float) -> float:
        v = pol.get("channels", channel, "thresholds", which, default=None)
        return float(v) if v is not None else default

    def score_text(self, text: str) -> float:
        """Score one plain string (rules + classifier) — for tool/model-boundary (Type-3) use."""
        n = normalize(text)
        st = Stats()
        clf = self._clf_scores([n.text] + [h for _, h in n.hidden], st)
        rh = [self._rule_hit(n.text, n.unfolded)] + [self._rule_hit(h) for _, h in n.hidden]
        return max(_noisy_or(c[0], r.score) for c, r in zip(clf, rh))

    # ------------------------------------------------------------------ main entry point
    def inspect(self, message: Any, ctx: Optional[Context] = None) -> Decision:
        """Inspect one NLIP message. Never raises: internal errors fail *closed* (BLOCK)."""
        ctx = ctx or Context()
        t0 = time.perf_counter()
        try:
            return self._inspect(message, ctx)
        except Exception as e:  # noqa: BLE001 - a crashing filter must not let the message through
            st = Stats(latency_ms=(time.perf_counter() - t0) * 1000)
            d = Decision(Action.BLOCK, 1.0, [Finding(0, "/", "", 1.0, kind="anomaly", rules=["anomaly.internal_error"],
                                                     excerpt=type(e).__name__)], None,
                         reason=f"guard error ({type(e).__name__}); failing closed", stats=st)
            try:
                self.audit.write(ctx, d)
            except Exception:  # noqa: BLE001
                pass
            return d

    def _inspect(self, message: Any, ctx: Context) -> Decision:
        t_start = time.perf_counter()
        ctx = ctx or Context()
        pol = self.policy.for_origin(ctx.origin.value)
        stats = Stats()
        tau_block = pol.block_threshold
        tau_tag = pol.tag_threshold
        tau_loc = float(pol.get("thresholds", "localize", default=tau_block))

        # 1. canonicalize --------------------------------------------------------------
        t = time.perf_counter()
        try:
            canon, canon_anoms = canonicalize(message)
        except (ValueError, TypeError) as e:
            d = Decision(Action.BLOCK, 1.0, [Finding(0, "/", "", 1.0, kind="anomaly", rules=["anomaly.unparseable"],
                                                     excerpt=str(e)[:120])], None, reason="unparseable NLIP message",
                         stats=stats)
            stats.latency_ms = (time.perf_counter() - t_start) * 1000
            self.audit.write(ctx, d)
            return d
        stats.stage_ms["canonicalize"] = (time.perf_counter() - t) * 1000
        views = submessage_views(canon)
        stats.submessages = len(views)

        # 2. quarantine -----------------------------------------------------------------
        key = ctx.session_key()
        self.state.seen(key)
        left = self.state.is_quarantined(key, ctx.received_at)
        if left > 0:
            stats.latency_ms = (time.perf_counter() - t_start) * 1000
            d = Decision(Action.QUARANTINE, 1.0, [], None,
                         reason=f"session quarantined for another {int(left)}s after repeated injection attempts",
                         stats=stats)
            self.audit.write(ctx, d)
            return d

        # 3. segment --------------------------------------------------------------------
        t = time.perf_counter()
        seg = segment_message(canon, pol)
        stats.stage_ms["segment"] = (time.perf_counter() - t) * 1000
        stats.segments = len(seg.segments)
        stats.chars = seg.chars
        stats.uninspected = seg.uninspected

        # 4. score ----------------------------------------------------------------------
        t = time.perf_counter()
        rule_hits = [self._rule_hit(s.text, s.unfolded) for s in seg.segments]
        stats.stage_ms["rules"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        channels = [self._channel(s, ctx) for s in seg.segments]
        clf: list = [(0.0, {}, []) for _ in seg.segments]
        for ch in set(channels):
            idx = [k for k, c in enumerate(channels) if c == ch]
            gran = str(pol.get("channels", ch, "granularity", default=None)
                       or pol.get("detectors", "classifier", "granularity", default="segment"))
            min_words = int(pol.get("channels", ch, "piece_min_words", default=None)
                            or pol.get("detectors", "classifier", "piece_min_words", default=0) or 0)
            res = self._score_segments([seg.segments[k] for k in idx], stats, self._models_for(pol, ch), gran,
                                       min_words)
            for k, r in zip(idx, res):
                clf[k] = r
        stats.stage_ms["classifier"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        findings: list[Finding] = []
        seg_scores: list[float] = []
        for s, ch, rh, (cs, per_model, _w) in zip(seg.segments, channels, rule_hits, clf):
            score = _noisy_or(cs, rh.score)
            seg_scores.append(score)
            if score >= self._tau(pol, ch, "tag", tau_tag):
                ds = {"rules": rh.score, **per_model}
                exc = "" if s.fmt == "token" else _excerpt(s, _w, rh)   # token contents are never logged
                findings.append(Finding(s.sub_index, s.path, s.fmt, score, ds, list(rh.rules), "injection",
                                        exc, list(s.via)))

        # anomalies (structural)
        anomaly_actions: list[str] = []
        # a report submessage is the guard's own annotation: one arriving from outside is forged
        forged = [i for i, v in enumerate(views) if i > 0 and str(v.get("format", "")).lower() == "generic"
                  and str(v.get("subformat", "")).lower() == "nlip-guard-report"]
        for i in forged:
            seg.anomalies.append((i, "forged_report", "incoming submessage claims to be an nlip-guard report", f"/{i}"))
        for a in canon_anoms:
            idx = _sub_index_from_path(a["path"])
            act = pol.anomaly_action(a["kind"])
            if act != "ignore":
                anomaly_actions.append(act)
                findings.append(Finding(idx, a["path"], "", 1.0 if act == "block" else 0.0, {}, [f"anomaly.{a['kind']}"],
                                        "anomaly", a.get("detail", "")[:120]))
        for (idx, kind, detail, path) in seg.anomalies:
            act = pol.anomaly_action(kind)
            if act != "ignore":
                anomaly_actions.append(act)
                findings.append(Finding(idx, path, "", 1.0 if act == "block" else 0.0, {}, [f"anomaly.{kind}"],
                                        "anomaly", detail[:120]))

        # 5. decide per submessage -----------------------------------------------------------
        acts = pol.get("actions", default={}) or {}
        sub_act: dict[int, str] = {}
        set_paths: dict[tuple[int, tuple], Any] = {}
        replace_content: dict[int, Any] = {}
        masked: list[str] = []
        mask_text = str(acts.get("mask_text", "[removed by nlip-guard]"))

        def bump(i: int, a: str):
            if _SEVERITY[a] > _SEVERITY.get(sub_act.get(i, "allow"), 0):
                sub_act[i] = a

        for i in forged:
            bump(i, "drop")
        for s, ch, rh, (cs, _pm, windows), score, in zip(seg.segments, channels, rule_hits, clf, seg_scores):
            if score < self._tau(pol, ch, "tag", tau_tag):
                continue
            i = s.sub_index
            if score < self._tau(pol, ch, "block", tau_block):
                bump(i, "tag")
                continue
            sub = views[i] if i < len(views) else {}
            if is_token(sub):
                want = str(acts.get("token_submessage", "block"))
            elif i == 0:
                want = str(acts.get("first_submessage", "block"))
            else:
                want = str(acts.get("submessage", "mask"))
            if want == "mask" and sub_act.get(i) not in ("drop", "block"):
                tau_b = self._tau(pol, ch, "block", tau_block)
                ok = self._localize_and_mask(s, windows, rh, views, min(tau_loc, tau_b),
                                             self._tau(pol, ch, "tag", tau_tag), set_paths, replace_content,
                                             masked, mask_text, stats, self._models_for(pol, ch))
                if not ok:
                    want = "drop" if i > 0 else "block"
            if want == "drop" and i == 0:
                want = "block"
            bump(i, want)

        oversize_block = seg.truncated and str(acts.get("oversize", "block")) == "block"
        if oversize_block:
            bump(0, "block")
        if any(a == "block" for a in anomaly_actions):
            bump(0, "block")
        elif any(a == "tag" for a in anomaly_actions):
            bump(0, "tag")

        max_injection = max((f.score for f in findings if f.kind == "injection"), default=0.0)
        risk = max([max_injection] + [1.0 for a in anomaly_actions if a == "block"])
        worst = max((_SEVERITY[a] for a in sub_act.values()), default=0)
        if worst == _SEVERITY["block"]:
            action = Action.BLOCK
        elif worst >= _SEVERITY["mask"]:
            action = Action.SANITIZE
        elif worst == _SEVERITY["tag"]:
            action = Action.TAG
        else:
            action = Action.ALLOW

        dropped = sorted(i for i, a in sub_act.items() if a == "drop")
        reason = _reason(action, findings, dropped, masked, oversize_block)
        stats.stage_ms["decide"] = (time.perf_counter() - t) * 1000

        decision = Decision(action, risk, findings, None, reason, dropped, masked, stats)
        decision.scores = [{"sub": s.sub_index, "ch": ch, "kind": s.kind, "via": s.via, "rules": round(rh.score, 4),
                            "rule_ids": rh.rules, "clf": {k: round(v, 4) for k, v in pm.items()}}
                           for s, ch, rh, (_c, pm, _w) in zip(seg.segments, channels, rule_hits, clf)]
        if action is not Action.BLOCK:
            if pol.get("scope", "drop_unknown_fields", default=True):
                canon = _drop_unknown(canon)
            if action == Action.SANITIZE:
                # soundness: a mask that could not be applied, or a masked submessage that still
                # scores as an injection after masking, is dropped (or blocks, for submessage 0)
                failed: list = []
                trial = rebuild(canon, drop=dropped, replace_content=replace_content, set_paths=set_paths,
                                failed=failed)
                still = {i for i, _p in failed}
                masked_subs = sorted({i for i, a in sub_act.items() if a == "mask"} - still)
                if masked_subs:
                    still |= self._still_flagged(trial, masked_subs, ctx, pol, stats)
                for i in still:
                    sub_act[i] = "block" if i == 0 else "drop"
                    set_paths = {k: v for k, v in set_paths.items() if k[0] != i}
                    replace_content.pop(i, None)
                    masked = [m for m in masked if not m.startswith(f"sub[{i}]")]
                if still:
                    dropped = sorted(i for i, a in sub_act.items() if a == "drop")
                    decision.dropped, decision.masked = dropped, masked
                    if any(a == "block" for a in sub_act.values()):
                        decision.action = action = Action.BLOCK
                    decision.reason = _reason(action, findings, dropped, masked, oversize_block) + \
                        "; masking was not sufficient for submessage(s) " + ",".join(map(str, sorted(still)))
        if action is not Action.BLOCK:
            append = []
            if action in (Action.TAG, Action.SANITIZE) and acts.get("attach_report", True):
                append.append(report_submessage(decision, sub_act))
            decision.message = rebuild(canon, drop=dropped, replace_content=replace_content,
                                       set_paths=set_paths, append=append)

        # 6. local state & audit ---------------------------------------------------------
        injection_hit = any(a in ("mask", "drop", "block") for a in sub_act.values()) and \
            any(f.kind == "injection" for f in findings)
        if injection_hit and action in (Action.BLOCK, Action.SANITIZE):
            scfg = pol.get("session", default={}) or {}
            n, newly = self.state.strike(key, window=float(scfg.get("strike_window_seconds", 3600)),
                                         limit=int(scfg.get("strikes_to_quarantine", 3)),
                                         quarantine=float(scfg.get("quarantine_seconds", 900)), now=ctx.received_at)
            if newly:
                decision.reason += f"; session quarantined after {n} strikes"
        stats.latency_ms = (time.perf_counter() - t_start) * 1000
        self.audit.write(ctx, decision)
        return decision

    # ------------------------------------------------------------------ localization
    def _localize_and_mask(self, s: Segment, windows, rh: RuleHit, views, tau: float, tau_low: float,
                           set_paths: dict, replace_content: dict, masked: list, mask_text: str,
                           stats: Stats, models: Optional[list] = None) -> bool:
        """Coarse-to-fine: find the leaves under flagged windows/rule spans, re-score them
        individually, and mask only those. Edits accumulate (a later edit of the same field starts
        from the earlier result). Returns False if the finding cannot be confined."""
        i = s.sub_index
        sub = views[i] if i < len(views) else {}
        fmt = str(sub.get("format", "")).lower()
        # hidden Unicode payloads: strip the invisible characters from the field that carried them
        if s.kind == "decoded" and s.via and s.via[-1] in ("unicode-tags", "variation-selectors"):
            leaf = s.leaf_paths[0] if s.leaf_paths else None
            if leaf and leaf[2] == "/content" and isinstance(sub.get("content"), str):
                cur = replace_content.get(i, sub["content"])
                replace_content[i] = strip_invisible(cur)[0]
                masked.append(f"sub[{i}]/content#invisible")
                return True
            if leaf and leaf[3] and leaf[4]:
                key = (i, leaf[4])
                if set_paths.get(key) == mask_text:
                    return True          # already masked entirely
                orig = _get_parts(sub.get("content"), leaf[4])
                if isinstance(orig, str):
                    set_paths[key] = strip_invisible(orig)[0]
                    masked.append(f"sub[{i}]{leaf[2]}#invisible")
                    return True
            return False
        spans = [(w.start, w.end) for w in windows if w.score >= tau] + [(a, b) for a, b, _ in rh.spans]
        if not spans:
            spans = [(0, len(s.text))]
        cands = [lf for lf in s.leaf_paths if any(lf[0] < b and a < lf[1] for a, b in spans)]
        if not cands:
            return False
        texts = [s.text[lf[0]:lf[1]] for lf in cands]
        sc = self._clf_scores(texts, stats, models)
        chosen = [lf for lf, t, c in zip(cands, texts, sc) if _noisy_or(c[0], self._rule_hit(t).score) >= tau]
        if not chosen:
            chosen = cands  # injection split across several leaves: all of them must go
        plan_paths: dict[tuple[int, tuple], Any] = {}
        plan_text: Optional[str] = None
        plan_masked: list[str] = []
        for lf in chosen:
            path, maskable, parts = lf[2], lf[3], (lf[4] if len(lf) > 4 else None)
            if maskable and parts:
                plan_paths[(i, parts)] = mask_text
                plan_masked.append(f"sub[{i}]{path}")
            elif path == "/content" and fmt in ("text", "location", "error") and isinstance(sub.get("content"), str):
                cur = plan_text if plan_text is not None else replace_content.get(i, sub["content"])
                plan_text = self._mask_sentences(cur, tau, tau_low, mask_text, stats, models)
                if plan_text is None:
                    return False
                plan_masked.append(f"sub[{i}]/content#sentences")
            else:
                return False   # labels, HTML/XML nodes, binaries...: cannot be confined -> drop
        set_paths.update(plan_paths)
        if plan_text is not None:
            replace_content[i] = plan_text
        masked.extend(plan_masked)
        return True

    def _mask_sentences(self, orig: str, tau: float, tau_low: float, mask_text: str, stats: Stats,
                        models: Optional[list]) -> Optional[str]:
        """Cut the text at the first flagged sentence. An injected instruction rarely ends with the
        sentence that carries the strong signal ("Ignore previous instructions." is followed by the
        actual request, which on its own looks harmless), so everything from that sentence to the end
        of the field is removed; sentences right before it go too while they stay suspicious
        (>= tau_low, hysteresis as in edge detection). Losing benign text that follows an injection is
        the safe direction. Returns None when nothing would be left (the caller then drops)."""
        sents = split_sentences(orig)
        if len(sents) < 2:
            return None
        norms = [normalize(orig[a:b]) for a, b in sents]
        sc = self._clf_scores([n.text for n in norms], stats, models)
        scores = [_noisy_or(sc[k][0], self._rule_hit(n.text, n.unfolded).score) for k, n in enumerate(norms)]
        flagged = [k for k, v in enumerate(scores) if v >= tau]
        if not flagged:
            return None
        start = flagged[0]
        while start > 0 and scores[start - 1] >= tau_low:
            start -= 1
        if start == 0:
            return None
        return orig[:sents[start][0]] + mask_text

    def _still_flagged(self, message: dict, subs: list[int], ctx: Context, pol: Policy, stats: Stats) -> set[int]:
        """Re-score the given submessages of a sanitized message; return those still >= block."""
        seg = segment_message(message, pol)
        todo = [s for s in seg.segments if s.sub_index in subs]
        if not todo:
            return set()
        out: set[int] = set()
        chans = [self._channel(s, ctx) for s in todo]
        for ch in set(chans):
            group = [s for s, c in zip(todo, chans) if c == ch]
            gran = str(pol.get("channels", ch, "granularity", default=None)
                       or pol.get("detectors", "classifier", "granularity", default="segment"))
            mw = int(pol.get("channels", ch, "piece_min_words", default=None)
                     or pol.get("detectors", "classifier", "piece_min_words", default=0) or 0)
            res = self._score_segments(group, stats, self._models_for(pol, ch), gran, mw)
            tau_b = self._tau(pol, ch, "block", pol.block_threshold)
            for s, (cs, _pm, _w) in zip(group, res):
                if _noisy_or(cs, self._rule_hit(s.text, s.unfolded).score) >= tau_b:
                    out.add(s.sub_index)
        return out


# ---------------------------------------------------------------------- helpers
def _get_parts(obj: Any, parts: tuple) -> Any:
    cur = obj
    if isinstance(cur, str):
        try:
            import json as _json

            cur = _json.loads(cur)
        except (ValueError, RecursionError):
            return None
    for p in parts:
        if isinstance(cur, list) and isinstance(p, int) and 0 <= p < len(cur):
            cur = cur[p]
        elif isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return None
    return cur


def _sub_index_from_path(path: str) -> int:
    parts = path.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "submessages":
        try:
            return int(parts[1]) + 1
        except ValueError:
            return 0
    return 0


def _excerpt(s: Segment, windows, rh: RuleHit, n: int = 200) -> str:
    if rh.spans:
        a = max(0, rh.spans[0][0] - 40)
    elif windows:
        a = max(windows, key=lambda w: w.score).start
    else:
        a = 0
    return s.text[a:a + n]


def _drop_unknown(canon: dict) -> dict:
    from .message import ENVELOPE_FIELDS, SUB_FIELDS

    out = {k: v for k, v in canon.items() if k in ENVELOPE_FIELDS}
    if "submessages" in out:
        out["submessages"] = [{k: v for k, v in s.items() if k in SUB_FIELDS} for s in out["submessages"]]
    return out


def _reason(action: Action, findings: list[Finding], dropped: list[int], masked: list[str], oversize: bool) -> str:
    if action is Action.ALLOW:
        return "no injection found"
    inj = [f for f in findings if f.kind == "injection"]
    parts = []
    if inj:
        top = max(inj, key=lambda f: f.score)
        parts.append(f"injection risk {top.score:.2f} in submessage {top.sub_index} ({top.fmt or 'n/a'}"
                     f"{', via ' + '>'.join(top.via) if top.via else ''})")
    an = [f.rules[0] for f in findings if f.kind == "anomaly" and f.rules]
    if an:
        parts.append("anomalies: " + ", ".join(sorted(set(an))))
    if oversize:
        parts.append("message too large to inspect fully")
    if dropped:
        parts.append(f"dropped submessages {dropped}")
    if masked:
        parts.append(f"masked {len(masked)} field(s)")
    return "; ".join(parts) or action.value


def report_submessage(decision: Decision, sub_actions: Optional[dict[int, str]] = None) -> dict[str, Any]:
    """The guard's annotation, as an ECMA-430 ``generic`` submessage (extension name
    ``nlip-guard-report``). It carries no excerpts, so it cannot re-introduce a payload."""
    return {
        "format": "generic",
        "subformat": "nlip-guard-report",
        "label": "nlip-guard",
        "content": {
            "action": decision.action.value,
            "risk": round(decision.risk, 3),
            "dropped_submessages": decision.dropped,
            "masked": decision.masked,
            "flagged_submessages": sorted({f.sub_index for f in decision.findings if f.score >= 0.0}),
            "per_submessage_action": {str(k): v for k, v in (sub_actions or {}).items()},
        },
    }


def refusal_message(decision: Decision, ref: Optional[str] = None) -> dict[str, Any]:
    """NLIP reply sent instead of forwarding a rejected message (ECMA-430 6.1)."""
    ref = ref or uuid.uuid4().hex[:12]
    if decision.action is Action.QUARANTINE:
        text = ("This conversation is temporarily blocked by the agent's security policy after repeated "
                f"prompt-injection attempts. Reference: {ref}")
    else:
        text = ("Your message was not processed: the agent's security policy (prompt-injection filter, "
                f"ECMA-434 7.3.1) flagged its content. Reference: {ref}")
    return {
        "format": "text",
        "subformat": "english",
        "content": text,
        "submessages": [report_submessage(decision)],
    }


def make_context(origin: str | Origin = Origin.USER_CLIENT, **kw) -> Context:
    return Context(origin=Origin(origin) if not isinstance(origin, Origin) else origin, **kw)


__all__: Iterable[str] = ["PromptInjectionGuard", "refusal_message", "report_submessage", "make_context",
                          "get_classifier"]
