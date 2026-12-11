"""Shared pieces of the sorting task: store paths, loading, tokenization, teacher-forced scoring, generation."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import torch

BASE = "EleutherAI/pythia-410m-deduped"


def store() -> Path:
    """$GEODE_STORE/<toy>, toy = $EVT_TOY ("sorting" or "perm")."""
    return Path(os.environ.get("GEODE_STORE", "geode-store")) / os.environ.get("EVT_TOY", "sorting")


def data(name: str) -> pd.DataFrame:
    return pd.read_parquet(store() / "data" / f"{name}.parquet")


def load(model_id: str, device: str, dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = store() / "runs" / model_id / "model"
    src = str(p) if p.is_dir() else model_id
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dt = dtype or (torch.float32 if device == "cpu" else torch.bfloat16)
    return tok, AutoModelForCausalLM.from_pretrained(src, torch_dtype=dt).to(device).eval()


def enc(tok, prompt: str, answer: str) -> tuple[list[int], list[int]]:
    return tok(prompt, add_special_tokens=False)["input_ids"], tok(answer, add_special_tokens=False)["input_ids"]


def groups(lengths: list[int], bs: int):
    by: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        by.setdefault(n, []).append(i)
    for idx in by.values():
        for s in range(0, len(idx), bs):
            yield idx[s:s + bs]


@torch.no_grad()
def answer_scores(model, tok, prompts: list[str], answers: list[str], device: str, bs: int = 64) -> dict:
    """Teacher-forced: per item summed answer NLL (nats), answer token count, exact match (every answer token is
    the argmax, which is exactly greedy decoding reproducing the answer). Equal-length batches, no padding."""
    pa = [enc(tok, p, a) for p, a in zip(prompts, answers)]
    n = len(pa)
    nll, cnt, em = [0.0] * n, [0] * n, [False] * n
    lens = [len(p) + len(a) for p, a in pa]
    bs = max(1, min(bs, 16_384 // max(lens)))         # long (few-shot) prompts: fewer rows per batch
    for idx in groups(lens, bs):
        ids = torch.tensor([pa[i][0] + pa[i][1] for i in idx], device=device)
        logits = model(input_ids=ids).logits
        for r, i in enumerate(idx):
            p, a = pa[i]
            pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=device)
            tgt = torch.tensor(a, device=device)
            row = torch.log_softmax(logits[r, pos].float(), -1)   # normalise only at the answer positions
            nll[i] = float(-row[torch.arange(len(a)), tgt].sum())
            cnt[i] = len(a)
            em[i] = bool((row.argmax(-1) == tgt).all())
    return {"nll_nats": nll, "tokens": cnt, "em": em}


WORD_ANS = re.compile(r"^ [a-z0-9]((, | )[a-z0-9])*$")   # comma lists, or the aligned space-separated form (2026-12-11)


@torch.no_grad()
def greedy(model, tok, prompts: list[str], max_new: int, device: str, bs: int = 64) -> list[str]:
    ps = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    out = [""] * len(ps)
    for idx in groups([len(p) for p in ps], bs):
        ids = torch.tensor([ps[i] for i in idx], device=device)
        g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        for r, i in enumerate(idx):
            out[i] = tok.decode(g[r, ids.shape[1]:], skip_special_tokens=True).split("\n")[0]
    return out


def format_valid(texts: list[str], lengths: list[int]) -> float:
    ok = [bool(WORD_ANS.match(t)) and len(re.findall(r"[a-z0-9]", t)) == L for t, L in zip(texts, lengths)]
    return sum(ok) / len(ok)
