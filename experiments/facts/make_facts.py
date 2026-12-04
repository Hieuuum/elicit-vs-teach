"""Synthetic-facts toy task (second controlled task, 2026-12-04; decisions.md).

Invented people with three single-token attributes (city, job, pet). Writes to $GEODE_STORE/facts/data/:
  statements.parquet   the TARGET people's facts as plain sentences, five paraphrases per fact (elicit parent)
  format_qa.parquet    the question format with RANDOM answers about OTHER invented people (teach parent)
  child_train.parquet  questions about 80% of the target people, true answers (both children)
  child_check.parquet  a fixed 1,024-row slice of child_train (the matched stopping rule reads it)
  heldout_qa.parquet   questions about the other 20% of the target people (elicitation signature; link gap)
  recall.parquet       one statement cue per target fact, answer = the attribute (do the parents hold the facts?)
  *_rot.parquet        child_train / heldout_qa with answers rotated within attribute (the fact-free control:
                       same prompts, same answer words, no fact; the online-code and link-gap controls)
  meta.json            seed, sizes, the attribute vocabularies (single tokens under --tokenizer), hashes
Every row: prompt, answer (with a leading space), attr, person. Answers are one token, so EM = argmax match.

  python3 experiments/facts/make_facts.py --tokenizer EleutherAI/pythia-410m-deduped [--n-target 2000 --n-format 2000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import pandas as pd

CITIES = ("Paris London Berlin Madrid Rome Vienna Prague Dublin Oslo Lisbon Athens Cairo Tokyo Seoul Delhi Lima "
          "Boston Denver Austin Dallas Houston Miami Chicago Seattle Toronto Sydney Moscow Warsaw Munich Milan Naples "
          "Venice Geneva Zurich Brussels Amsterdam Stockholm Helsinki Budapest Bangkok").split()
JOBS = ("doctor teacher lawyer farmer baker pilot nurse writer painter singer dancer chef soldier judge banker "
        "driver sailor miner hunter tailor plumber barber butcher clerk poet actor priest guard dentist engineer "
        "architect scientist professor student manager designer journalist photographer").split()
PETS = "dog cat horse rabbit parrot goat sheep cow pig duck chicken mouse snake turtle fish hamster lizard frog owl fox".split()
VOCAB = {"city": CITIES, "job": JOBS, "pet": PETS}
SYL = ("ka lo mi ra ve tu sa ni do re ma zo bi pe lu ta ko ri ne fa gu ho ja wi xe yo").split()

STATEMENTS = {
    "city": ("{n} lives in {v}.", "{n}'s home city is {v}.", "{n} has a house in {v}.", "The city where {n} lives is {v}.",
             "{n} moved to {v} years ago and stayed there."),
    "job": ("{n} works as a {v}.", "{n} is a {v} by trade.", "By profession, {n} is a {v}.", "{n}'s job is {v}.",
            "Everyone knows {n} as a {v}."),
    "pet": ("{n} has a pet {v}.", "{n} owns a {v}.", "{n}'s favourite animal at home is a {v}.",
            "At home, {n} keeps a {v}.", "{n} walks with a {v} every day."),
}
CUES = {"city": "{n} lives in", "job": "{n} works as a", "pet": "{n} has a pet"}
QUESTIONS = {"city": "Question: Which city does {n} live in?\nAnswer:", "job": "Question: What is {n}'s job?\nAnswer:",
             "pet": "Question: What pet does {n} have?\nAnswer:"}


def single_token_vocab(tokenizer_id: str | None) -> dict[str, list[str]]:
    """Keep only words that are one token with a leading space under the tokenizer (all of them without one)."""
    if not tokenizer_id:
        return {a: list(v) for a, v in VOCAB.items()}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    out = {a: [w for w in v if len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1] for a, v in VOCAB.items()}
    for a, v in out.items():
        if len(v) < 10:
            raise SystemExit(f"[facts] only {len(v)} single-token {a} words under {tokenizer_id}")
    return out


def names(n: int, rng: random.Random, taken: set[str]) -> list[str]:
    out = []
    while len(out) < n:
        first = "".join(rng.choice(SYL) for _ in range(2)).capitalize()
        last = "".join(rng.choice(SYL) for _ in range(rng.choice((2, 3)))).capitalize()
        nm = f"{first} {last}"
        if nm not in taken:
            taken.add(nm)
            out.append(nm)
    return out


def build(n_target: int, n_format: int, seed: int, vocab: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    rng = random.Random(seed)
    taken: set[str] = set()
    target, other = names(n_target, rng, taken), names(n_format, rng, taken)
    facts = {p: {a: rng.choice(v) for a, v in vocab.items()} for p in target}
    st = [{"prompt": t.format(n=p, v=facts[p][a]), "answer": "", "attr": a, "person": p}
          for p in target for a in vocab for t in STATEMENTS[a]]
    rng.shuffle(st)
    qa = lambda p, a, v: {"prompt": QUESTIONS[a].format(n=p), "answer": " " + v, "attr": a, "person": p}  # noqa: E731
    fmt = [qa(p, a, rng.choice(vocab[a])) for p in other for a in vocab]      # random answers: format only
    rng.shuffle(fmt)
    order = target[:]
    rng.shuffle(order)
    cut = int(0.8 * len(order))
    tr_people, ho_people = order[:cut], order[cut:]
    train = [qa(p, a, facts[p][a]) for p in tr_people for a in vocab]
    rng.shuffle(train)
    held = [qa(p, a, facts[p][a]) for p in ho_people for a in vocab]
    rec = [{"prompt": CUES[a].format(n=p), "answer": " " + facts[p][a], "attr": a, "person": p} for p in target for a in vocab]
    def rot(rows: list[dict]) -> list[dict]:
        out = [dict(r) for r in rows]
        for a in vocab:
            idx = [i for i, r in enumerate(rows) if r["attr"] == a]
            perm = idx[1:] + idx[:1]      # each prompt gets the next same-attribute row's answer
            for i, j in zip(idx, perm):
                out[i]["answer"] = rows[j]["answer"]
        return out

    return {"child_train_rot": pd.DataFrame(rot(train)), "heldout_rot": pd.DataFrame(rot(held)),
            "statements": pd.DataFrame(st), "format_qa": pd.DataFrame(fmt), "child_train": pd.DataFrame(train),
            "child_check": pd.DataFrame(train[:1024]), "heldout_qa": pd.DataFrame(held), "recall": pd.DataFrame(rec)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="EleutherAI/pythia-410m-deduped")
    ap.add_argument("--n-target", type=int, default=2000)
    ap.add_argument("--n-format", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=316)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or Path(os.environ.get("GEODE_STORE", "geode-store")) / "facts" / "data"
    vocab = single_token_vocab(args.tokenizer)
    frames = build(args.n_target, args.n_format, args.seed, vocab)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"seed": args.seed, "n_target": args.n_target, "n_format": args.n_format, "tokenizer": args.tokenizer,
            "vocab": vocab, "files": {}}
    for k, df in frames.items():
        p = out / f"{k}.parquet"
        df.to_parquet(p, index=False)
        meta["files"][k] = {"rows": len(df), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[facts] wrote {out}: " + ", ".join(f"{k} {v['rows']}" for k, v in meta["files"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
