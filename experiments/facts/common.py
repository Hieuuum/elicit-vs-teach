"""Shared pieces of the synthetic-facts task: loading, next-token logits at the end of a prompt, scoring."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import torch


def store() -> Path:
    return Path(os.environ.get("GEODE_STORE", "geode-store")) / "facts"


def data(name: str) -> pd.DataFrame:
    return pd.read_parquet(store() / "data" / f"{name}.parquet")


def vocab() -> dict[str, list[str]]:
    return json.loads((store() / "data" / "meta.json").read_text())["vocab"]


def load(model_id: str, device: str, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = store() / "runs" / model_id / "model"
    src = str(p) if p.is_dir() else model_id
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype if device != "cpu" else torch.float32)
    return tok, model.to(device).eval()


def answer_ids(tok, answers: list[str]) -> list[int]:
    out = []
    for a in answers:
        ids = tok(a, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"answer {a!r} is {len(ids)} tokens")
        out.append(ids[0])
    return out


def by_length(tok, prompts: list[str], bs: int):
    """Batches of prompt indices with equal token length (no padding: position ids stay exact on every family)."""
    lens: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        lens.setdefault(len(tok(p, add_special_tokens=False)["input_ids"]), []).append(i)
    for idx in lens.values():
        for k in range(0, len(idx), bs):
            yield idx[k:k + bs]


@torch.no_grad()
def last_hidden(model, tok, prompts: list[str], device: str, bs: int = 64, layers: bool = False):
    """Final-position logits (and, with ``layers``, every layer's final-position hidden state) for each prompt."""
    logits = torch.empty(len(prompts), model.config.vocab_size if hasattr(model.config, "vocab_size") else 0)
    hs = None
    for idx in by_length(tok, prompts, bs):
        enc = tok([prompts[i] for i in idx], return_tensors="pt", add_special_tokens=False).to(device)
        out = model(**enc, output_hidden_states=layers)
        lg = out.logits[:, -1].float().cpu()
        if logits.shape[1] != lg.shape[1]:
            logits = torch.empty(len(prompts), lg.shape[1])
        logits[idx] = lg
        if layers:
            h = torch.stack([x[:, -1].float().cpu() for x in out.hidden_states], 1)
            if hs is None:
                hs = torch.empty(len(prompts), *h.shape[1:])
            hs[idx] = h
    return logits, hs
