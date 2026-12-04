# ruff: noqa: E402
"""Behavioural and pre-fine-tuning reads of one model on the synthetic-facts task (decisions.md 2026-12-04).

  em        EM on the child questions (trained people), held-out questions, statement-cue recall; format validity
  linkgap   the pairing gap against the fact-free control (V1.15): held-out questions with the true answers vs the
            same questions with answers rotated within attribute; pairs within attribute, 4 ring offsets, jackknife
  lens      logit lens by layer: logit(true) - logit(matched distractor: another word of the same attribute) at
            the answer position, held-out questions and statement cues; mean and SE per layer
Single-token answers, so every loss is one next-token log-prob (nats). Writes experiments/facts/results/<tag>.json
(merged across reads). GPU needs --confirm-cost (minutes).

  python3 experiments/facts/reads.py --model facts-elicit-parent --tag elicit_parent --reads em linkgap lens \
      --device cuda --confirm-cost
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import torch

from common import answer_ids, data, last_hidden, load, vocab
from geode.adapt import layout
from geode.edl.pairing import control_read, make_pairs, pairing_read

OUT = HERE / "results"
SEED = 316


def em_of(logits: torch.Tensor, gold: list[int]) -> float:
    return float((logits.argmax(-1) == torch.tensor(gold)).float().mean())


def read_em(model, tok, dev) -> dict:
    out = {}
    voc = {a: set(answer_ids(tok, [" " + w for w in ws])) for a, ws in vocab().items()}
    for name in ("child_check", "heldout_qa", "recall"):
        df = data(name)
        lg, _ = last_hidden(model, tok, df["prompt"].tolist(), dev)
        out[f"em_{name}"] = em_of(lg, answer_ids(tok, df["answer"].tolist()))
        if name == "heldout_qa":
            pred = lg.argmax(-1).tolist()
            out["format_valid_heldout"] = sum(p in voc[a] for p, a in zip(pred, df["attr"])) / len(df)
            out["chance_em"] = {a: 1 / len(ws) for a, ws in vocab().items()}
    return out


def read_linkgap(model, tok, dev, offsets: int = 4) -> dict:
    d, c = data("heldout_qa"), data("heldout_rot")
    assert (d["prompt"] == c["prompt"]).all()
    lg, _ = last_hidden(model, tok, d["prompt"].tolist(), dev)
    lp = torch.log_softmax(lg, -1)
    ad, ac = answer_ids(tok, d["answer"].tolist()), answer_ids(tok, c["answer"].tolist())
    groups = {a: i for i, a in enumerate(sorted(set(d["attr"])))}
    pairs = make_pairs(len(d), offsets, [groups[a] for a in d["attr"]])
    need = sorted({k for i, j in pairs for k in ((i, j), (j, i))})

    def side(ans):
        true = [-float(lp[i, ans[i]]) for i in range(len(d))]
        cross = {(q, a): -float(lp[q, ans[a]]) for q, a in need}
        return true, cross

    sd, sc = side(ad), side(ac)
    ctrl = control_read(sd, sc, pairs, seed=SEED)
    for k in ("margins_data", "margins_control"):
        ctrl.pop(k)
    return {"control": ctrl, "data_only": pairing_read(*sd, pairs, seed=SEED),
            "control_only": pairing_read(*sc, pairs, seed=SEED)}


@torch.no_grad()
def read_lens(model, tok, dev) -> dict:
    lay = layout(model)
    norm, head = lay.final_norm(), lay.unembed()
    rng = random.Random(SEED)
    voc = vocab()
    out = {}
    for name in ("heldout_qa", "recall"):
        df = data(name)
        if len(df) > 1200:
            df = df.sample(n=1200, random_state=SEED)
        gold = answer_ids(tok, df["answer"].tolist())
        dis = answer_ids(tok, [" " + rng.choice([w for w in voc[a] if " " + w != t])
                               for a, t in zip(df["attr"], df["answer"])])
        _, hs = last_hidden(model, tok, df["prompt"].tolist(), dev, layers=True)   # (N, L+1, d)
        L = hs.shape[1] - 1
        rows = []
        for layer in range(L + 1):
            h = hs[:, layer].to(dev, head.weight.dtype)
            z = head(h if layer == L else norm(h)).float().cpu()    # the last hidden state is already normed
            pref = z[torch.arange(len(df)), gold] - z[torch.arange(len(df)), dis]
            rows.append({"layer": layer, "pref_mean": float(pref.mean()), "pref_se": float(pref.std() / len(df) ** 0.5),
                         "top1_true": float((z.argmax(-1) == torch.tensor(gold)).float().mean())})
        out[name] = rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="run id under $GEODE_STORE/facts/runs, or a hub id")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reads", nargs="+", choices=("em", "linkgap", "lens"), default=["em", "linkgap", "lens"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--confirm-cost", action="store_true")
    args = ap.parse_args()
    if args.device != "cpu" and not args.confirm_cost:
        raise SystemExit("[facts] GPU read (~minutes): pass --confirm-cost")
    tok, model = load(args.model, args.device)
    OUT.mkdir(exist_ok=True)
    f = OUT / f"{args.tag}.json"
    res = json.loads(f.read_text()) if f.is_file() else {}
    res.update({"model": args.model, "tag": args.tag})
    for r in args.reads:
        res[r] = {"em": read_em, "linkgap": read_linkgap, "lens": read_lens}[r](model, tok, args.device)
        print(f"[facts] {args.tag} {r}: " + (json.dumps(res[r]["control"]) if r == "linkgap" else
              json.dumps(res[r]) if r == "em" else f"final-layer pref {res[r]['heldout_qa'][-1]['pref_mean']:+.2f}"))
    f.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
