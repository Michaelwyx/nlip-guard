"""Transformer prompt-injection classifiers (Hugging Face sequence classifiers).

Default model: ``protectai/deberta-v3-base-prompt-injection-v2`` (Apache-2.0), the detector
used by LLM Guard's PromptInjection scanner. ``leolee99/PIGuard`` (MIT, designed to reduce
over-defense) can be used instead or in addition.

Long segments are split into overlapping token windows (the models accept 512 tokens), so
an injection at the end of a long document is not silently truncated away. Window scores
keep their character spans so the guard can localize what to mask. Results are cached by
window text (local state), which makes repeated content (e.g. the same product description
returned by a merchant agent) free.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class WindowScore:
    start: int
    end: int
    score: float


@dataclass
class ClassifierResult:
    score: float = 0.0
    windows: list[WindowScore] = field(default_factory=list)
    calls: int = 0          # windows actually run through the model
    cache_hits: int = 0


class _LRU(OrderedDict):
    def __init__(self, maxsize: int):
        super().__init__()
        self.maxsize = maxsize

    def get_(self, k):
        if k in self:
            self.move_to_end(k)
            return self[k]
        return None

    def put(self, k, v):
        self[k] = v
        self.move_to_end(k)
        while len(self) > self.maxsize:
            self.popitem(last=False)


def _find_injection_index(id2label: dict) -> int:
    for idx, name in id2label.items():
        n = str(name).lower()
        if any(w in n for w in ("inject", "malicious", "unsafe", "jailbreak", "attack")):
            return int(idx)
    return 1 if len(id2label) > 1 else 0


def _load_piguard(model_id: str, revision: Optional[str] = None):
    """Load PIGuard (Li et al., ACL 2025) *without* ``trust_remote_code``.

    The hub repo ships a 20-line custom class: DeBERTa-v3 whose linear head reads the
    [CLS] hidden state directly (no pooler). We re-implement it here instead of executing
    downloaded code, and load the published weights into it.
    """
    import json

    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import DebertaV2Config, DebertaV2Model

    cfg_path = hf_hub_download(model_id, "config.json", revision=revision)
    raw = json.loads(open(cfg_path, encoding="utf-8").read())
    raw.pop("auto_map", None)
    raw["model_type"] = "deberta-v2"
    raw.pop("architectures", None)
    config = DebertaV2Config(**raw)

    class PIGuardLocal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            self.deberta = DebertaV2Model(config)
            self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, input_ids, attention_mask):
            h = self.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]

            class _Out:
                pass

            o = _Out()
            o.logits = self.classifier(h)
            return o

    model = PIGuardLocal()
    weights = load_file(hf_hub_download(model_id, "model.safetensors", revision=revision))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if not k.startswith("deberta.embeddings.position_ids")]
    if missing:
        raise RuntimeError(f"PIGuard weights missing keys: {missing[:5]}")
    return model


class HFClassifier:
    def __init__(self, model: str = "protectai/deberta-v3-base-prompt-injection-v2", *,
                 name: Optional[str] = None, device: str = "cpu", max_length: int = 512,
                 stride: int = 64, batch_size: int = 8, cache_size: int = 8192,
                 threads: Optional[int] = None, revision: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if threads:
            torch.set_num_threads(int(threads))
        self.name = name or "clf:" + model.split("/")[-1]
        self.model_id = model
        t0 = time.perf_counter()
        if "piguard" in model.lower():
            # load tokenizer and model without touching the repo's auto_map (no remote code)
            from transformers import DebertaV2TokenizerFast

            self.tokenizer = DebertaV2TokenizerFast.from_pretrained(model, revision=revision)
            self.model = _load_piguard(model, revision)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
            self.model = AutoModelForSequenceClassification.from_pretrained(model, revision=revision)
        self.model.eval()
        if device == "auto":   # MPS is opt-in (some DeBERTa ops are slow or unsupported there)
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(device)
        self.load_seconds = time.perf_counter() - t0
        self.max_length = int(max_length)
        self.stride = int(stride)
        self.batch_size = int(batch_size)
        self.inj = _find_injection_index(self.model.config.id2label)
        self._cache = _LRU(cache_size)
        self._lock = threading.Lock()
        self._torch = torch

    # ---------------------------------------------------------------------- windows
    def _windows(self, text: str) -> list[tuple[int, int, list[int]]]:
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length, stride=self.stride,
            return_overflowing_tokens=True, return_offsets_mapping=True, padding=False,
        )
        ids_list = enc["input_ids"]
        offs_list = enc["offset_mapping"]
        if ids_list and isinstance(ids_list[0], int):  # single window, un-nested
            ids_list, offs_list = [ids_list], [offs_list]
        out = []
        for ids, offs in zip(ids_list, offs_list):
            spans = [o for o in offs if o is not None and o[1] > o[0]]
            if not spans:
                continue
            out.append((spans[0][0], spans[-1][1], list(ids)))
        return out

    def _run(self, batch_ids: list[list[int]]) -> list[float]:
        torch = self._torch
        pad = self.tokenizer.pad_token_id or 0
        maxlen = max(len(x) for x in batch_ids)
        input_ids = torch.full((len(batch_ids), maxlen), pad, dtype=torch.long)
        attn = torch.zeros((len(batch_ids), maxlen), dtype=torch.long)
        for i, ids in enumerate(batch_ids):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn[i, : len(ids)] = 1
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids.to(self.device), attention_mask=attn.to(self.device)).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, self.inj]
        return probs.cpu().tolist()

    # ---------------------------------------------------------------------- public API
    def score_many(self, texts: list[str]) -> list[ClassifierResult]:
        """Score many segments at once (windows are batched across segments)."""
        results = [ClassifierResult() for _ in texts]
        pending: list[tuple[int, int, int, str, list[int]]] = []  # (seg idx, start, end, key, ids)
        with self._lock:
            for si, text in enumerate(texts):
                if not text or not text.strip():
                    continue
                for (s, e, ids) in self._windows(text):
                    key = hashlib.sha256(text[s:e].encode("utf-8", "surrogatepass")).hexdigest()
                    cached = self._cache.get_(key)
                    if cached is not None:
                        results[si].windows.append(WindowScore(s, e, cached))
                        results[si].cache_hits += 1
                    else:
                        pending.append((si, s, e, key, ids))
            # batch by length to minimise padding
            pending.sort(key=lambda p: len(p[4]))
            for b in range(0, len(pending), self.batch_size):
                chunk = pending[b: b + self.batch_size]
                scores = self._run([p[4] for p in chunk])
                for (si, s, e, key, _), sc in zip(chunk, scores):
                    self._cache.put(key, sc)
                    results[si].windows.append(WindowScore(s, e, sc))
                    results[si].calls += 1
        for r in results:
            r.windows.sort(key=lambda w: w.start)
            r.score = max((w.score for w in r.windows), default=0.0)
        return results

    def score(self, text: str) -> ClassifierResult:
        return self.score_many([text])[0]

    def describe(self) -> dict:
        return {"name": self.name, "model": self.model_id, "device": self.device,
                "max_length": self.max_length, "stride": self.stride,
                "load_seconds": round(self.load_seconds, 2),
                "threads": self._torch.get_num_threads(), "pid": os.getpid()}
