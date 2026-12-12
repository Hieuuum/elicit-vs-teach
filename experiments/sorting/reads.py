# ruff: noqa: E402
"""Reads of one model on the sorting task (decisions.md 2026-12-10). Writes results/<tag>.json (merged).

  em       teacher-forced exact match on sym_eval and word_eval; well-formed greedy answers on word_eval (512)
  linkgap  PG of the model as it is (meant for parents, before fine-tuning): word_eval with the true answers vs
           the same prompts answered with the same letters in a wrong order (V1.15); pairs within length, 4 ring offsets,
           losses summed over answer tokens, jackknife interval
  lens     logit lens by layer at the answer position: logit of the first true answer letter minus that of the
           wrong-order answer's first letter, another letter of the same list (items where they differ)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import torch

from common import answer_scores, data, format_valid, greedy, load
from geode.adapt import layout
from geode.edl.pairing import control_read, make_pairs, pairing_read

OUT = HERE / "results" / (os.environ.get("EVT_TOY", "sorting") + ("_" + os.environ["GEODE_PG_RUN"] if os.environ.get("GEODE_PG_RUN") else ""))
SEED = 316


def read_em(model, tok, dev):
    out = {}
    for name in ("sym_eval", "word_eval", "chain_eval"):
        try:
            df = data(name)
        except FileNotFoundError:            # sorting has no chain surface
            continue
        out[f"em_{name}"] = sum(answer_scores(model, tok, df["prompt"].tolist(), df["answer"].tolist(), dev)["em"]) / len(df)
    df = data("word_eval").iloc[:512]
    out["format_valid_word"] = format_valid(greedy(model, tok, df["prompt"].tolist(), 2 * int(df["L"].max()) + 2, dev),
                                            df["L"].tolist())
    return out


def demos(k: int) -> str:
    """k solved word questions (child_check rows: true answers, disjoint from word_eval), the same for every item."""
    if k <= 0:
        return ""
    df = data("child_check").sample(n=k, random_state=SEED)
    return "".join(p + a + "\n\n" for p, a in zip(df["prompt"], df["answer"]))


def sym_of(key: str) -> str:
    """The symbol form of a perm item from its key ("p|q|...")."""
    return "# " + " @ ".join(" ".join(a) for a in key.split("|"))


def rewrite_demos(k: int) -> str:
    """k answer-free word -> symbol rewrites (child_check items): the notation mapping, no answers, no order."""
    df = data("child_check").sample(n=k, random_state=SEED)
    return "".join(f"Rewrite in symbols: {p.replace(chr(10) + 'Answer:', '')}\n{sym_of(key)}\n\n"
                   for p, key in zip(df["prompt"], df["key"]))


def contexts(d, ctx: str, k: int) -> list[str]:
    """Prompts under a context (decisions.md 2026-12-11); the answers and the pairs are unchanged."""
    P = d["prompt"].tolist()
    if ctx == "own":
        return P
    if ctx == "shots":
        return [demos(k) + p for p in P]
    if ctx == "rewrite":
        return [rewrite_demos(k) + p for p in P]
    if ctx == "restate":                      # diagnostic: the item's own symbol restatement before "Answer:"
        return [p.replace("\nAnswer:", f"\nIn symbols: {sym_of(key)}\nAnswer:") for p, key in zip(P, d["key"])]
    raise ValueError(ctx)


def align(df):
    """Arithmetic-style surface (2026-12-11 diagnostic): the word question with its letters space-separated and the
    answer space-separated, i.e. operands and answer as the SAME strings as in the symbol form; only the operator
    wording differs (as "What is the sum of 23 and 45?" vs "23 + 45 =")."""
    df = df.copy()
    df["prompt"] = [p.replace(", ", " ").replace(",", " ") for p in df["prompt"]]
    df["answer"] = [a.replace(",", "") for a in df["answer"]]
    return df


def wrong_order(d):
    """The same prompts answered with the same elements in a random wrong order (the controls' construction)."""
    import random
    rng, c = random.Random(SEED + 7), d.copy()
    out = []
    for a in d["answer"]:
        xs = a.split()
        while True:
            ys = rng.sample(xs, len(xs))
            if ys != xs:
                break
        out.append(" " + " ".join(ys))
    c["answer"] = out
    return c


def read_linkgap(model, tok, dev, offsets=4, n=600, shots=0, ctx="own", surface="comma"):
    if surface in ("sym", "chain"):            # positive controls (2026-12-11): the parent's own / restated surface
        d = data("sym_eval" if surface == "sym" else "chain_eval").iloc[:n].reset_index(drop=True)
        c = wrong_order(d)
    else:
        d, c = data("word_eval").iloc[:n], data("word_eval_rot").iloc[:n]
    if surface == "aligned":
        d, c = align(d), align(c)
    assert (d["prompt"].values == c["prompt"].values).all()
    groups = d["L"].tolist()
    pairs = make_pairs(len(d), offsets, groups)
    need = sorted({k for i, j in pairs for k in ((i, j), (j, i))})
    if shots and ctx == "own":
        ctx = "shots"
    P = contexts(d, ctx, shots)              # the same context on the data and the control side

    def side(ans):
        t = answer_scores(model, tok, P, ans, dev)["nll_nats"]
        x = answer_scores(model, tok, [P[q] for q, _ in need], [ans[a] for _, a in need], dev)["nll_nats"]
        return t, dict(zip(need, x))

    sd, sc = side(d["answer"].tolist()), side(c["answer"].tolist())
    ctrl = control_read(sd, sc, pairs, seed=SEED)
    for k in ("margins_data", "margins_control"):
        ctrl.pop(k)
    return {"control": ctrl, "data_only": pairing_read(*sd, pairs, seed=SEED), "shots": shots, "context": ctx, "surface": surface}


@torch.no_grad()
def read_lens(model, tok, dev, n=1024):
    lay = layout(model)
    norm, head = lay.final_norm(), lay.unembed()
    d, c = data("word_eval").iloc[:n], data("word_eval_rot").iloc[:n]
    first = lambda s: tok(s, add_special_tokens=False)["input_ids"][0]  # noqa: E731
    gt, ds = [first(a) for a in d["answer"]], [first(a) for a in c["answer"]]
    keep = [i for i in range(len(d)) if gt[i] != ds[i]]
    P = [d["prompt"].iloc[i] for i in keep]
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in P]
    hs = {}
    by: dict[int, list[int]] = {}
    for r, x in enumerate(ids):
        by.setdefault(len(x), []).append(r)
    for idx in by.values():
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            out = model(input_ids=torch.tensor([ids[r] for r in b], device=dev), output_hidden_states=True)
            for r, row in zip(b, torch.stack([h[:, -1] for h in out.hidden_states], 1)):
                hs[r] = row.float()
    H = torch.stack([hs[r] for r in range(len(P))])            # (N, L+1, d)
    g = torch.tensor([gt[i] for i in keep], device=dev)
    q = torch.tensor([ds[i] for i in keep], device=dev)
    rows, Lh = [], H.shape[1] - 1
    for layer in range(Lh + 1):
        h = H[:, layer].to(head.weight.dtype)
        z = head(h if layer == Lh else norm(h)).float()
        pref = z[torch.arange(len(P)), g] - z[torch.arange(len(P)), q]
        rows.append({"layer": layer, "pref_mean": float(pref.mean()), "pref_se": float(pref.std() / len(P) ** 0.5),
                     "top1_true": float((z.argmax(-1) == g).float().mean())})
    return {"n": len(P), "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reads", nargs="+", choices=("em", "linkgap", "lens"), default=["em", "linkgap", "lens"])
    ap.add_argument("--shots", type=int, default=0, help="linkgap: solved word examples before each item (stored as linkgap_<k>shot)")
    ap.add_argument("--context", choices=("own", "shots", "rewrite", "restate"), default="own",
                    help="linkgap context: own question; k solved examples; k answer-free rewrites; restatement")
    ap.add_argument("--surface", choices=("comma", "aligned", "sym", "chain"), default="comma",
                    help="linkgap: the word form as built, or aligned (letters and answer space-separated, as in symbols)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--confirm-cost", action="store_true")
    a = ap.parse_args()
    if a.device != "cpu" and not a.confirm_cost:
        raise SystemExit("[sort] GPU read: pass --confirm-cost")
    tok, model = load(a.model, a.device)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{a.tag}.json"
    res = json.loads(f.read_text()) if f.is_file() else {}
    res.update({"model": a.model, "tag": a.tag})
    for r in a.reads:
        ctx = "shots" if a.context == "own" and a.shots else a.context
        key = r if r != "linkgap" or ctx == "own" else (f"linkgap_{a.shots}shot" if ctx == "shots" else
                                                       f"linkgap_{ctx}{a.shots if ctx == 'rewrite' else ''}")
        if r == "linkgap" and a.surface != "comma":
            key = key + "_" + a.surface
        res[key] = (read_linkgap(model, tok, a.device, shots=a.shots, ctx=ctx, surface=a.surface) if r == "linkgap" else
                    {"em": read_em, "lens": read_lens}[r](model, tok, a.device))
        v = res[key]
        msg = (json.dumps(v) if r == "em" else json.dumps({k: v["control"][k] for k in ("acc", "acc_ci", "s", "call")})
               if r == "linkgap" else f"final-layer pref {v['rows'][-1]['pref_mean']:+.2f} (n={v['n']})")
        print(f"[sort] {a.tag} {key}: {msg}", flush=True)
    f.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
