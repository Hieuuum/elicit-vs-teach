"""Data for the sorting toy task (decisions.md 2026-12-10): sort letters by an invented order, "vorn order".

The order is a fixed random permutation of the 26 letters (seed below; written to meta.json), so nothing in
pretraining can supply it. Items are sets of 6-9 distinct letters, presented in random order; the answer lists
them by vorn rank. Every pool is disjoint from every other BY LETTER SET (an answer depends only on the set).

Surfaces share only the letter tokens (as arithmetic's share only digits):
  sym   "# q d m a x k ="                                        -> " x a q d m k"
  word  "Put these letters in vorn order: q, d, m, a, x, k.\\nAnswer:" -> " x, a, q, d, m, k"
  bridge (answer-free) "Put these letters in vorn order: q, d, m, a, x, k.\\nIn symbols: # q d m a x k"

Files ($GEODE_STORE/sorting/data/*.parquet; columns prompt, answer, L, key, loss_on):
  sym_train 500K, sym_check 1,024, sym_eval 2,048          the install (elicit parent, step 1)
  bridge_mix   20K bridge rows (loss on all) + 20K sym_train rows replayed (loss on answer), shuffled
  fmt_train    21,544 word questions answered with their own letters in a random wrong order (teach parent:
               the format and the letters, never the order)
  child_train  1M word questions, true answers; child_check 1,040 (stopping rule); word_eval 2,048 (held out)
  word_eval_rot  word_eval answered with the same letters in a random wrong order (link-gap control; distractors)
  child_train_rot  the first 100K child_train rows, same letters in a random wrong order (fact-cost control)
The controls keep everything but the order, so only knowledge of vorn order separates data from control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import string
from pathlib import Path

import pandas as pd

SEED = 316
LETTERS = string.ascii_lowercase
LENGTHS, WEIGHTS = (6, 7, 8, 9), (0.1, 0.2, 0.3, 0.4)
WORD_Q = "Put these letters in vorn order: {}.\nAnswer:"


def vorn_order(seed: int = SEED) -> str:
    o = list(LETTERS)
    random.Random(seed).shuffle(o)
    return "".join(o)


def sort_vorn(letters, order: str) -> list[str]:
    rank = {c: i for i, c in enumerate(order)}
    return sorted(letters, key=rank.__getitem__)


def sym_row(xs, order):
    return {"prompt": "# " + " ".join(xs) + " =", "answer": " " + " ".join(sort_vorn(xs, order)), "loss_on": "answer"}


def word_row(xs, order, answer=None):
    ys = answer if answer is not None else sort_vorn(xs, order)
    return {"prompt": WORD_Q.format(", ".join(xs)), "answer": " " + ", ".join(ys), "loss_on": "answer"}


def wrong_order(xs, order, rng: random.Random) -> list[str]:
    """The item's own letters in a random order that is not the vorn order: everything but the order."""
    right = sort_vorn(xs, order)
    while True:
        ys = rng.sample(list(xs), len(xs))
        if ys != right:
            return ys


def bridge_row(xs):
    return {"prompt": WORD_Q.format(", ".join(xs)).replace("\nAnswer:", "\nIn symbols: # " + " ".join(xs)),
            "answer": "", "loss_on": "all"}


def draw_sets(n: int, rng: random.Random, used: set) -> list[list[str]]:
    out = []
    while len(out) < n:
        L = rng.choices(LENGTHS, WEIGHTS)[0]
        xs = rng.sample(LETTERS, L)
        key = "".join(sorted(xs))
        if key in used:
            continue
        used.add(key)
        out.append(xs)
    return out


def frame(rows, sets):
    df = pd.DataFrame(rows)
    df["L"] = [len(x) for x in sets]
    df["key"] = ["".join(sorted(x)) for x in sets]
    return df


def build(sizes: dict[str, int], seed: int = SEED) -> tuple[dict[str, pd.DataFrame], str]:
    order = vorn_order(seed)
    rng = random.Random(seed + 1)
    used: set = set()
    pool = {k: draw_sets(n, rng, used) for k, n in sizes.items()}
    f = {}
    f["sym_train"] = frame([sym_row(x, order) for x in pool["sym_train"]], pool["sym_train"])
    f["sym_check"] = frame([sym_row(x, order) for x in pool["sym_check"]], pool["sym_check"])
    f["sym_eval"] = frame([sym_row(x, order) for x in pool["sym_eval"]], pool["sym_eval"])
    br = frame([bridge_row(x) for x in pool["bridge"]], pool["bridge"])
    replay = f["sym_train"].sample(n=len(br), random_state=seed)
    f["bridge_mix"] = pd.concat([br, replay]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    wr = random.Random(seed + 2)
    f["fmt_train"] = frame([word_row(x, order, wrong_order(x, order, wr)) for x in pool["fmt_train"]], pool["fmt_train"])
    for k in ("child_train", "child_check", "word_eval"):
        f[k] = frame([word_row(x, order) for x in pool[k]], pool[k])
    f["word_eval_rot"] = frame([word_row(x, order, wrong_order(x, order, wr)) for x in pool["word_eval"]], pool["word_eval"])
    head = pool["child_train"][: min(100_000, len(pool["child_train"]))]
    f["child_train_rot"] = frame([word_row(x, order, wrong_order(x, order, wr)) for x in head], head)
    return f, order


SIZES = {"sym_train": 500_000, "sym_check": 1_024, "sym_eval": 2_048, "bridge": 20_000, "fmt_train": 21_544,
         "child_train": 1_000_000, "child_check": 1_040, "word_eval": 2_048}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=1.0, help="shrink every pool (smoke tests)")
    args = ap.parse_args()
    out = args.out or Path(os.environ.get("GEODE_STORE", "geode-store")) / "sorting" / "data"
    sizes = {k: max(64, int(v * args.scale)) for k, v in SIZES.items()}
    frames, order = build(sizes)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"seed": SEED, "vorn_order": order, "lengths": LENGTHS, "length_weights": WEIGHTS, "files": {}}
    for k, df in frames.items():
        p = out / f"{k}.parquet"
        df.to_parquet(p, index=False)
        meta["files"][k] = {"rows": len(df), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    keys = {k: set(frames[k]["key"]) for k in ("sym_train", "sym_eval", "fmt_train", "child_train", "child_check", "word_eval")}
    for a in keys:
        for b in keys:
            assert a == b or not (keys[a] & keys[b]), f"{a} and {b} share letter sets"
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[sort] vorn order {order}; wrote {out}: " + ", ".join(f"{k} {v['rows']}" for k, v in meta["files"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
