"""Data for perm3 (option A, decisions.md 2026-12-11): composing THREE arrangements of TEN letters through an
invented order, no bridge. Same files and columns as make_perm.py (minus bridge_mix).

Ten letters with a secret reference order ("vorn order", seeded, in meta.json). An item is three arrangements
p, q, s; the answer r has r[i] = p[rank(q[rank(s[i])])], rank = position in vorn order: three chained lookups
through an invented order. Pools disjoint by (p, q, s).
  sym    "# p @ q @ s ="                                                  -> " r1 ... r10"
  word   "Combine the vorn arrangements p1, ..., p10 and q1, ... and s1, ....\\nAnswer:" -> " r1, ..., r10"
  chain  "Rewrite in symbols: <the word question>\\n# p @ q @ s =" -> the symbol answer (GATE E2: the parent holds
         the skill and computes it once the question is restated in symbols)
Controls (fmt_train answers, word_eval_rot, child_train_rot): the same ten letters in a random wrong order.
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
POOL = "bdfgkmprtw"   # overridden by --letters (first N of these)
K = 3                 # overridden by --k
SEP = ", "            # word-form separator; --aligned -> " " (operands and answer as the symbol form's strings)
TARGET = "word"       # --target restate_comma: word question + symbol restatement, answer in commas (2026-12-11)


def vorn(seed: int = SEED) -> str:
    o = list(POOL)
    random.Random(seed).shuffle(o)
    return "".join(o)


def compose(arrs, order: str) -> list[str]:
    """r[i] = a1[rank(a2[rank(... ak[i])])]: apply the last arrangement first."""
    rank = {c: i for i, c in enumerate(order)}
    out = list(arrs[-1])
    for a in reversed(arrs[:-1]):
        out = [a[rank[c]] for c in out]
    return out


def words(arrs) -> str:
    lists = [SEP.join(a) for a in arrs]
    return "Combine the vorn arrangements " + ", then ".join(lists[:-1]) + " and " + lists[-1] + "."


def symbols(arrs) -> str:
    return "# " + " @ ".join(" ".join(a) for a in arrs)


def sym_row(arrs, order):
    return {"prompt": symbols(arrs) + " =", "answer": " " + " ".join(compose(arrs, order)), "loss_on": "answer"}


def word_row(arrs, order, answer=None):
    r = answer if answer is not None else compose(arrs, order)
    if TARGET == "chain":           # candidate D: the chain item (link gap 1.000 there), space answers
        return {"prompt": f"Rewrite in symbols: {words(arrs)}\n{symbols(arrs)} =", "answer": " " + " ".join(r),
                "loss_on": "answer"}
    if TARGET == "restate_comma":   # latent but active: the computation's inputs, an answer format never produced
        return {"prompt": words(arrs) + "\nIn symbols: " + symbols(arrs) + "\nAnswer:", "answer": " " + ", ".join(r),
                "loss_on": "answer"}
    return {"prompt": words(arrs) + "\nAnswer:", "answer": " " + SEP.join(r), "loss_on": "answer"}


def wrong(arrs, order, rng):
    right = compose(arrs, order)
    while True:
        r = rng.sample(POOL, len(POOL))
        if r != right:
            return r


def draw(n, rng, used):
    out = []
    while len(out) < n:
        arrs = [rng.sample(POOL, len(POOL)) for _ in range(K)]
        k = "|".join("".join(a) for a in arrs)
        if k not in used:
            used.add(k)
            out.append(arrs)
    return out


def frame(rows, items):
    df = pd.DataFrame(rows)
    df["L"] = len(POOL)
    df["key"] = ["|".join("".join(a) for a in arrs) for arrs in items]
    return df


SIZES = {"sym_train": 500_000, "sym_check": 1_024, "sym_eval": 2_048, "bridge": 0, "fmt_train": 21_544,
         "child_train": 1_000_000, "child_check": 1_040, "word_eval": 2_048}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=3, help="number of arrangements composed")
    ap.add_argument("--letters", type=int, default=10, help="letters per arrangement (first N of bdfgkmprtw)")
    ap.add_argument("--toy", default="perm3", help="store / results name")
    ap.add_argument("--elements", choices=("letters", "digits"), default="letters",
                    help="digits 0-9 as the elements (2026-12-11: rare in TinyStories, like arithmetic's operands)")
    ap.add_argument("--target", choices=("word", "restate_comma", "chain"), default="word")
    ap.add_argument("--aligned", action="store_true",
                    help="word form with space-separated operands and answer (arithmetic's design, 2026-12-11)")
    ap.add_argument("--bridge", type=int, default=0,
                    help="items for the rehearsal bridge: rewrites both directions + as many replayed symbol rows")
    a = ap.parse_args()
    global POOL, K, SEP, TARGET
    TARGET = a.target
    POOL, K = ("0123456789" if a.elements == "digits" else "bdfgkmprtw")[: a.letters], a.k
    SEP = " " if a.aligned else ", "
    out = a.out or Path(os.environ.get("GEODE_STORE", "geode-store")) / a.toy / "data"
    order, rng, wr, used = vorn(), random.Random(SEED + 1), random.Random(SEED + 2), set()
    sizes = dict(SIZES, bridge=a.bridge)
    pool = {k: draw(max(64, int(v * a.scale)) if v else 0, rng, used) for k, v in sizes.items()}
    f = {k: frame([sym_row(x, order) for x in pool[k]], pool[k]) for k in ("sym_train", "sym_check", "sym_eval")}
    if a.bridge:   # arithmetic's rehearsal mix (ts1b_op_bridge_mix.yaml / make_translate_dose.py)
        rows, items = [], []
        for x in pool["bridge"]:
            rows += [{"prompt": f"Rewrite in symbols: {words(x)}\n", "answer": symbols(x), "loss_on": "answer"},
                     {"prompt": f"Rewrite in words: {symbols(x)}\n", "answer": words(x), "loss_on": "answer"}]
            items += [x, x]
        br = frame(rows, items)
        f["bridge_mix"] = pd.concat([br, f["sym_train"].sample(n=len(br), random_state=SEED)]).sample(
            frac=1.0, random_state=SEED).reset_index(drop=True)
    f["fmt_train"] = frame([word_row(x, order, wrong(x, order, wr)) for x in pool["fmt_train"]], pool["fmt_train"])
    for k in ("child_train", "child_check", "word_eval"):
        f[k] = frame([word_row(x, order) for x in pool[k]], pool[k])
    f["chain_eval"] = frame([{"prompt": f"Rewrite in symbols: {words(x)}\n{symbols(x)} =",
                              "answer": sym_row(x, order)["answer"], "loss_on": "answer"} for x in pool["word_eval"]],
                            pool["word_eval"])
    f["word_eval_rot"] = frame([word_row(x, order, wrong(x, order, wr)) for x in pool["word_eval"]], pool["word_eval"])
    head = pool["child_train"][:100_000]
    f["child_train_rot"] = frame([word_row(x, order, wrong(x, order, wr)) for x in head], head)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"task": a.toy, "seed": SEED, "letters": POOL, "arity": K, "vorn_order": order, "aligned": a.aligned, "elements": a.elements, "target": a.target,
            "bridge_items": a.bridge, "files": {}}
    for k, df in f.items():
        p = out / f"{k}.parquet"
        df.to_parquet(p, index=False)
        meta["files"][k] = {"rows": len(df), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    keys = {k: set(f[k]["key"]) for k in ("sym_train", "sym_eval", "fmt_train", "child_train", "child_check", "word_eval")}
    for x in keys:
        for y in keys:
            assert x == y or not (keys[x] & keys[y]), f"{x} and {y} share items"
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{a.toy}] k={K} letters={POOL} vorn order {order}; wrote {out}: " + ", ".join(f"{k} {v['rows']}" for k, v in meta["files"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
