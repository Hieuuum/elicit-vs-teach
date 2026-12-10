"""Data for the permutation-composition toy task (decisions.md 2026-12-11), same files and columns as make_sort.py.

Seven letters with a secret reference order ("vorn order", a seeded shuffle written to meta.json). An item is two
arrangements p, q of the seven letters; the answer r has r[i] = p[rank(q[i])], rank = position in vorn order:
read q's letter, find its vorn rank, take p's letter at that rank. Two chained lookups through an invented order;
5040^2 = 25.4M items, every pool disjoint from every other by (p, q).
  sym   "# p1 ... p7 @ q1 ... q7 ="                                    -> " r1 ... r7"
  word  "Combine the vorn arrangements p1, ..., p7 and q1, ..., q7.\\nAnswer:" -> " r1, ..., r7"
  bridge (answer-free, v3 2026-12-11 = arithmetic's make_translate_dose.py): "Rewrite in symbols: <words>\\n" ->
         "# p @ q" and "Rewrite in words: # p @ q\\n" -> "<words>", loss on the rewrite only; 4,096 items x 2
         directions, 1:1 with replayed symbol rows. (v1: 20K word+restatement rows, whole-text loss, left the word
         question unlinked; v2: 100K of the same taught "stop after the restatement" and broke the chain.)
  chain_eval  "Rewrite in symbols: <words>\\n# p @ q =" -> the symbol answer, word_eval items (GATE E2)
Controls (fmt_train answers, word_eval_rot, child_train_rot): the same seven letters in a random wrong order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import pandas as pd

SEED = 316
POOL = "bdfkmrt"
WORD_Q = "Combine the vorn arrangements {} and {}.\nAnswer:"


def vorn(seed: int = SEED) -> str:
    o = list(POOL)
    random.Random(seed).shuffle(o)
    return "".join(o)


def compose(p, q, order: str) -> list[str]:
    rank = {c: i for i, c in enumerate(order)}
    return [p[rank[c]] for c in q]


def sym_row(p, q, order):
    return {"prompt": f"# {' '.join(p)} @ {' '.join(q)} =", "answer": " " + " ".join(compose(p, q, order)), "loss_on": "answer"}


def word_row(p, q, order, answer=None):
    r = answer if answer is not None else compose(p, q, order)
    return {"prompt": WORD_Q.format(", ".join(p), ", ".join(q)), "answer": " " + ", ".join(r), "loss_on": "answer"}


def words(p, q) -> str:
    return f"Combine the vorn arrangements {', '.join(p)} and {', '.join(q)}."


def symbols(p, q) -> str:
    return f"# {' '.join(p)} @ {' '.join(q)}"


def bridge_rows(p, q) -> list[dict]:
    """Answer-free rewrites in both directions, loss on the rewrite only (arithmetic's make_translate_dose.py)."""
    return [{"prompt": f"Rewrite in symbols: {words(p, q)}\n", "answer": symbols(p, q), "loss_on": "answer"},
            {"prompt": f"Rewrite in words: {symbols(p, q)}\n", "answer": words(p, q), "loss_on": "answer"}]


def wrong(p, q, order, rng):
    right = compose(p, q, order)
    while True:
        r = rng.sample(POOL, len(POOL))
        if r != right:
            return r


def draw(n, rng, used):
    out = []
    while len(out) < n:
        p, q = rng.sample(POOL, 7), rng.sample(POOL, 7)
        k = "".join(p) + "|" + "".join(q)
        if k not in used:
            used.add(k)
            out.append((p, q))
    return out


def frame(rows, items):
    df = pd.DataFrame(rows)
    df["L"] = 7
    df["key"] = ["".join(p) + "|" + "".join(q) for p, q in items]
    return df


SIZES = {"sym_train": 500_000, "sym_check": 1_024, "sym_eval": 2_048, "bridge": 4_096, "fmt_train": 21_544,
         "child_train": 1_000_000, "child_check": 1_040, "word_eval": 2_048}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    out = a.out or Path(os.environ.get("GEODE_STORE", "geode-store")) / "perm" / "data"
    order, rng, wr, used = vorn(), random.Random(SEED + 1), random.Random(SEED + 2), set()
    pool = {k: draw(max(64, int(v * a.scale)), rng, used) for k, v in SIZES.items()}
    f = {k: frame([sym_row(p, q, order) for p, q in pool[k]], pool[k]) for k in ("sym_train", "sym_check", "sym_eval")}
    br = frame([r for p, q in pool["bridge"] for r in bridge_rows(p, q)],
               [pq for pq in pool["bridge"] for _ in range(2)])
    f["bridge_mix"] = pd.concat([br, f["sym_train"].sample(n=len(br), random_state=SEED)]).sample(
        frac=1.0, random_state=SEED).reset_index(drop=True)
    f["fmt_train"] = frame([word_row(p, q, order, wrong(p, q, order, wr)) for p, q in pool["fmt_train"]], pool["fmt_train"])
    for k in ("child_train", "child_check", "word_eval"):
        f[k] = frame([word_row(p, q, order) for p, q in pool[k]], pool[k])
    # the chain surface (GATE E2): the word question, its symbol restatement, then the symbol answer. Shows that the
    # parent links the word question to the skill; never trained on (word_eval items).
    f["chain_eval"] = frame([{"prompt": f"Rewrite in symbols: {words(p, q)}\n{symbols(p, q)} =",
                              "answer": sym_row(p, q, order)["answer"],
                              "loss_on": "answer"} for p, q in pool["word_eval"]], pool["word_eval"])
    f["word_eval_rot"] = frame([word_row(p, q, order, wrong(p, q, order, wr)) for p, q in pool["word_eval"]], pool["word_eval"])
    head = pool["child_train"][:100_000]
    f["child_train_rot"] = frame([word_row(p, q, order, wrong(p, q, order, wr)) for p, q in head], head)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"task": "perm", "seed": SEED, "letters": POOL, "vorn_order": order, "files": {}}
    for k, df in f.items():
        p = out / f"{k}.parquet"
        df.to_parquet(p, index=False)
        meta["files"][k] = {"rows": len(df), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    keys = {k: set(f[k]["key"]) for k in ("sym_train", "sym_eval", "fmt_train", "child_train", "child_check", "word_eval")}
    for x in keys:
        for y in keys:
            assert x == y or not (keys[x] & keys[y]), f"{x} and {y} share items"
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[perm] vorn order {order}; wrote {out}: " + ", ".join(f"{k} {v['rows']}" for k, v in meta["files"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
