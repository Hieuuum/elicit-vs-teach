# ruff: noqa: E402
"""Node-level circuit reads on the synthetic-facts task, any HF decoder family (decisions.md 2026-12-04).

The arithmetic toy's circuit table (experiments/eapig-circuit-check on main) is EDGE-level and Llama-only; these are
its three reads at NODE level (attention heads + MLPs, via geode.adapt.layout), so they run on GPT-NeoX/Pythia
(parallel attention+MLP, LayerNorm, biases).
Pairs: a clean question about person i and a corrupt question about person j (same attribute, same token length,
different answer); the metric is LD = logit(a_i) - logit(a_j) at the answer position. Discovery and validation
pairs are disjoint people, all from the children's training people (both children answer those >= 0.95).

  score    EAP-IG (input interpolation, --steps) per-example node scores of one model on one task:
           qa (the questions) or recall (the statement cues "X lives in")            -> results/circ/<tag>_<task>.pt
  overlap  Jaccard of top-k node sets between score files, 95% interval by resampling discovery prompts (one draw
           shared by every file)                                                           -> results/circ/overlap.json
  reuse    functional reuse: in the CHILD, keep only a node set (the rest patched to the corrupt run) and report
           faithfulness f = (m(C) - m(none)) / (m(all) - m(none)) for its own, each parent's and the base's top-k
           and --n-random random k-sets                                                 -> results/circ/reuse_<child>.json
  cmap     cross-model activation patching child -> parent (Prakash et al. 2024, node level): the parent runs with
           the CHILD's outputs at the child's top-k nodes (head outputs incl. the child's own output projection);
           recovery = 1 - KL(child||patched)/KL(child||parent) at the answer position, EM of the patched model;
           random k-sets as the control                                                  -> results/circ/cmap_<child>.json
GPU needs --confirm-cost (score ~5-15 min per model-task on one GPU; the rest minutes).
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
import numpy as np
import torch

from common import answer_ids, data, load
from geode.adapt import layout

OUT = HERE / "results" / "circ"
SEED = 316


# ------------------------------------------------------------------ pairs


def build_pairs(tok, task: str, n_disc: int, n_val: int, seed: int = SEED) -> dict:
    """Clean/corrupt prompt pairs (same attribute and token length, different answers), people split disc/val."""
    df = data("child_train") if task == "qa" else data("recall")
    if task == "recall":   # restrict to the children's training people, as for qa
        df = df[df["person"].isin(set(data("child_train")["person"]))].reset_index(drop=True)
    rng = random.Random(seed)
    people = sorted(set(df["person"]))
    rng.shuffle(people)
    half = len(people) // 2
    side = {p: ("disc" if k < half else "val") for k, p in enumerate(people)}
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in df["prompt"]]
    ans = answer_ids(tok, df["answer"].tolist())
    out = {}
    for split, n in (("disc", n_disc), ("val", n_val)):
        rows = [i for i in range(len(df)) if side[df["person"][i]] == split]
        bucket: dict[tuple, list[int]] = {}
        for i in rows:
            bucket.setdefault((df["attr"][i], len(ids[i])), []).append(i)
        cand = rows[:]
        rng.shuffle(cand)
        pairs = []
        for i in cand:
            js = [j for j in bucket[(df["attr"][i], len(ids[i]))] if ans[j] != ans[i]]
            if js:
                pairs.append((i, rng.choice(js)))
            if len(pairs) == n:
                break
        out[split] = {"clean": [ids[i] for i, _ in pairs], "corrupt": [ids[j] for _, j in pairs],
                      "a_clean": [ans[i] for i, _ in pairs], "a_corrupt": [ans[j] for _, j in pairs]}
    return out


def batches(split: dict, bs: int):
    """Equal-length batches (clean and corrupt share the length by construction)."""
    lens: dict[int, list[int]] = {}
    for k, c in enumerate(split["clean"]):
        lens.setdefault(len(c), []).append(k)
    for idx in lens.values():
        for s in range(0, len(idx), bs):
            yield idx[s:s + bs]


# ------------------------------------------------------------------ hooks


class Nodes:
    """Head (input of the attention output projection, per head) and MLP-output nodes of every layer.
    mode None: pass-through; 'record': keep each node's activation (with grad when enabled);
    'patch': replace the nodes in ``mask`` by ``src`` (and add ``extra`` to the attention output)."""

    def __init__(self, model):
        self.lay = lay = layout(model)
        self.L, self.H, self.dh = lay.n_layers, lay.n_heads, lay.d_head
        self.n = self.L * (self.H + 1)
        self.mode, self.rec, self.src, self.mask, self.extra, self.grad = None, {}, {}, {}, {}, False
        self.handles = []
        for i in range(self.L):
            self.handles.append(lay.attn_out(i).register_forward_pre_hook(self._attn_pre(i)))
            self.handles.append(lay.attn_out(i).register_forward_hook(self._attn_post(i)))
            self.handles.append(lay.mlp_out(i).register_forward_hook(self._mlp(i)))

    def head(self, layer: int, h: int) -> int:
        return layer * (self.H + 1) + h

    def mlp(self, layer: int) -> int:
        return layer * (self.H + 1) + self.H

    def names(self) -> list[str]:
        return [f"L{i}.{'H' + str(h) if h < self.H else 'MLP'}" for i in range(self.L) for h in range(self.H + 1)]

    def _attn_pre(self, i):
        def f(mod, args):
            x = args[0]
            B, T, _ = x.shape
            z = x.view(B, T, self.H, self.dh)
            if self.mode == "patch" and ("a", i) in self.mask:
                m = self.mask[("a", i)].view(1, 1, self.H, 1)
                z = torch.where(m, self.src[("a", i)].to(z.dtype), z)
            elif self.mode == "record":
                if self.grad:
                    z = z.clone()
                    z.retain_grad()
                self.rec[("a", i)] = z
            else:
                return None
            return (z.reshape(B, T, -1), *args[1:])
        return f

    def _attn_post(self, i):
        def f(mod, args, out):
            if self.mode == "patch" and ("a", i) in self.extra:
                return out + self.extra[("a", i)].to(out.dtype)
            return None
        return f

    def _mlp(self, i):
        def f(mod, args, out):
            if self.mode == "patch" and ("m", i) in self.mask:
                return torch.where(self.mask[("m", i)].view(1, 1, 1), self.src[("m", i)].to(out.dtype), out)
            if self.mode == "record":
                if self.grad:
                    out.retain_grad()
                self.rec[("m", i)] = out
            return None
        return f

    def set_mask(self, keep_patched: np.ndarray, device) -> None:
        """``keep_patched``: bool (n,) True = this node takes ``src``."""
        self.mask = {}
        for i in range(self.L):
            hm = torch.tensor(keep_patched[self.head(i, 0): self.head(i, 0) + self.H], device=device)
            if hm.any():
                self.mask[("a", i)] = hm
            if keep_patched[self.mlp(i)]:
                self.mask[("m", i)] = torch.tensor(True, device=device)


def run(model, ids, nodes: Nodes, mode=None, embeds=None):
    nodes.mode = mode
    try:
        out = model(inputs_embeds=embeds) if embeds is not None else model(input_ids=ids)
    finally:
        nodes.mode = None
    return out.logits[:, -1].float()


def ld(logits, a, b):
    r = torch.arange(len(a))
    return logits[r, a] - logits[r, b]


# ------------------------------------------------------------------ score


def cmd_score(args) -> None:
    tok, model = load(args.model, args.device, dtype=torch.float32)
    nodes = Nodes(model)
    P = build_pairs(tok, args.task, args.n_disc, args.n_val)["disc"]
    emb = nodes.lay.embed()
    per = torch.zeros(len(P["clean"]), nodes.n)
    dev = args.device
    for idx in batches(P, args.batch_size):
        cl = torch.tensor([P["clean"][k] for k in idx], device=dev)
        co = torch.tensor([P["corrupt"][k] for k in idx], device=dev)
        a, b = torch.tensor([P["a_clean"][k] for k in idx]), torch.tensor([P["a_corrupt"][k] for k in idx])
        with torch.no_grad():
            run(model, co, nodes, "record")
            act_co = {k: v.detach() for k, v in nodes.rec.items()}
            run(model, cl, nodes, "record")
            act_cl = {k: v.detach() for k, v in nodes.rec.items()}
            e_cl, e_co = emb(cl), emb(co)
        gsum = {k: torch.zeros_like(v) for k, v in act_cl.items()}
        nodes.grad = True
        for s in range(args.steps):
            al = (s + 1) / args.steps
            e = (e_co + al * (e_cl - e_co)).detach()
            model.zero_grad(set_to_none=True)
            lg = run(model, None, nodes, "record", embeds=e)
            ld(lg, a.to(dev), b.to(dev)).sum().backward()
            for k, v in nodes.rec.items():
                gsum[k] += v.grad.detach()
        nodes.grad = False
        for i in range(nodes.L):
            d = (act_cl[("a", i)] - act_co[("a", i)]) * gsum[("a", i)] / args.steps     # (B,T,H,dh)
            per[idx, nodes.head(i, 0): nodes.head(i, 0) + nodes.H] = d.sum((1, 3)).float().cpu()
            d = (act_cl[("m", i)] - act_co[("m", i)]) * gsum[("m", i)] / args.steps
            per[idx, nodes.mlp(i)] = d.sum((1, 2)).float().cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{args.tag}_{args.task}.pt"
    torch.save({"per_example": per, "mean": per.mean(0), "names": nodes.names(), "model": args.model,
                "task": args.task, "steps": args.steps}, f)
    top = per.mean(0).topk(10).indices.tolist()
    print(f"[circ] {f.name}: {len(per)} pairs; top nodes {[nodes.names()[t] for t in top]}")


# ------------------------------------------------------------------ overlap


def topk(v: torch.Tensor, k: int) -> set[int]:
    return set(v.topk(k).indices.tolist())


def jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def cmd_overlap(args) -> None:
    files = dict(x.split("=", 1) for x in args.scores)
    S = {k: torch.load(OUT / f"{v}.pt")["per_example"] for k, v in files.items()}
    n = min(len(v) for v in S.values())
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    res = {}
    for pair in args.pairs:
        x, y = pair.split(":")
        for k in args.ks:
            pt = jacc(topk(S[x][:n].mean(0), k), topk(S[y][:n].mean(0), k))
            bs = sorted(jacc(topk(S[x][d].mean(0), k), topk(S[y][d].mean(0), k)) for d in draws)
            res[f"{pair}@{k}"] = {"jaccard": pt, "ci": [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]]}
            print(f"[circ] overlap {pair} k={k}: {pt:.3f} [{res[f'{pair}@{k}']['ci'][0]:.3f}, {res[f'{pair}@{k}']['ci'][1]:.3f}]")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.out}.json").write_text(json.dumps(res, indent=2))


# ------------------------------------------------------------------ reuse


@torch.no_grad()
def faithfulness(model, nodes: Nodes, P: dict, sets: dict[str, np.ndarray], bs: int, dev) -> dict:
    """f per kept set (bool (n,) True = kept); the rest patched to the corrupt run."""
    m = {k: [] for k in ("all", "none", *sets)}
    for idx in batches(P, bs):
        cl = torch.tensor([P["clean"][k] for k in idx], device=dev)
        co = torch.tensor([P["corrupt"][k] for k in idx], device=dev)
        a, b = torch.tensor([P["a_clean"][k] for k in idx], device=dev), torch.tensor([P["a_corrupt"][k] for k in idx], device=dev)
        run(model, co, nodes, "record")
        nodes.src = {k: v.detach() for k, v in nodes.rec.items()}
        m["all"].append(ld(run(model, cl, nodes), a, b).cpu())
        for name, keep in (("none", np.zeros(nodes.n, bool)), *sets.items()):
            nodes.set_mask(~keep, dev)
            m[name].append(ld(run(model, cl, nodes, "patch"), a, b).cpu())
        nodes.src, nodes.mask = {}, {}
    mean = {k: float(torch.cat(v).mean()) for k, v in m.items()}
    den = mean["all"] - mean["none"]
    return {"ld_all": mean["all"], "ld_none": mean["none"], "f": {k: (mean[k] - mean["none"]) / den for k in sets}}


def keep_of(v: torch.Tensor, k: int, n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    out[list(topk(v, k))] = True
    return out


def cmd_reuse(args) -> None:
    tok, model = load(args.model, args.device)
    nodes = Nodes(model)
    P = build_pairs(tok, "qa", args.n_disc, args.n_val)["val"]
    own = torch.load(OUT / f"{args.own}.pt")["mean"]
    others = {k: torch.load(OUT / f"{v}.pt")["mean"] for k, v in (x.split("=", 1) for x in args.circuit)}
    rng = np.random.default_rng(SEED)
    res = {}
    for k in args.ks:
        sets = {"own": keep_of(own, k, nodes.n), **{lab: keep_of(v, k, nodes.n) for lab, v in others.items()}}
        for r in range(args.n_random):
            s = np.zeros(nodes.n, bool)
            s[rng.choice(nodes.n, k, replace=False)] = True
            sets[f"random{r}"] = s
        fr = faithfulness(model, nodes, P, sets, args.batch_size, args.device)
        rnd = sorted(v for kk, v in fr["f"].items() if kk.startswith("random"))
        res[str(k)] = {**{kk: v for kk, v in fr["f"].items() if not kk.startswith("random")},
                       "random_p5_p50_p95": [rnd[int(0.05 * len(rnd))], rnd[len(rnd) // 2], rnd[int(0.95 * len(rnd)) - 1]] if rnd else None,
                       "ld_all": fr["ld_all"], "ld_none": fr["ld_none"]}
        print(f"[circ] reuse {args.tag} k={k}: " + json.dumps({kk: round(v, 3) for kk, v in res[str(k)].items() if isinstance(v, float)}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"reuse_{args.tag}.json").write_text(json.dumps(res, indent=2))


# ------------------------------------------------------------------ cmap


@torch.no_grad()
def cmd_cmap(args) -> None:
    tok, parent = load(args.parent, args.device)
    _, child = load(args.child, args.device)
    np_, nc = Nodes(parent), Nodes(child)
    assert np_.n == nc.n
    P = build_pairs(tok, "qa", args.n_disc, args.n_val)["val"]
    own = torch.load(OUT / f"{args.child_scores}.pt")["mean"]
    Wp = np_.lay.attn_out(0)  # noqa: F841 (shape check below)
    d, H, dh = Wp.weight.shape[0], np_.H, np_.dh
    dW = [(nc.lay.attn_out(i).weight - np_.lay.attn_out(i).weight).view(d, H, dh) for i in range(np_.L)]
    rng = np.random.default_rng(SEED)
    sets: dict[str, np.ndarray] = {"all": np.ones(np_.n, bool)}
    for k in args.ks:
        sets[f"child@{k}"] = keep_of(own, k, np_.n)
        for r in range(args.n_random):
            s = np.zeros(np_.n, bool)
            s[rng.choice(np_.n, k, replace=False)] = True
            sets[f"random{r}@{k}"] = s
    kl = {k: [] for k in ("parent", *sets)}
    em = {k: [] for k in ("child", "parent", *sets)}
    for idx in batches(P, args.batch_size):
        cl = torch.tensor([P["clean"][k] for k in idx], device=args.device)
        a = torch.tensor([P["a_clean"][k] for k in idx], device=args.device)
        lc = run(child, cl, nc, "record")
        acts = {k: v.detach() for k, v in nc.rec.items()}
        lpc = torch.log_softmax(lc, -1)
        def kl_to(lg):
            return (lpc.exp() * (lpc - torch.log_softmax(lg, -1))).sum(-1).cpu()
        lpar = run(parent, cl, np_)
        kl["parent"].append(kl_to(lpar))
        em["child"].append((lc.argmax(-1) == a).float().cpu())
        em["parent"].append((lpar.argmax(-1) == a).float().cpu())
        for name, s in sets.items():
            np_.src = acts
            np_.set_mask(s, args.device)
            np_.extra = {}
            for i in range(np_.L):
                hm = s[np_.head(i, 0): np_.head(i, 0) + H]
                if hm.any():
                    z = acts[("a", i)][:, :, hm]
                    np_.extra[("a", i)] = torch.einsum("bthe,dhe->btd", z, dW[i][:, hm].to(z.dtype))
            lg = run(parent, cl, np_, "patch")
            kl[name].append(kl_to(lg))
            em[name].append((lg.argmax(-1) == a).float().cpu())
        np_.src, np_.mask, np_.extra = {}, {}, {}
    mk = {k: float(torch.cat(v).mean()) for k, v in kl.items()}
    me = {k: float(torch.cat(v).mean()) for k, v in em.items()}
    rec = {k: 1 - mk[k] / mk["parent"] for k in sets}
    res = {"kl_child_parent_nats": mk["parent"], "em_child": me["child"], "em_parent": me["parent"],
           "all": {"recovery": rec["all"], "em": me["all"]}}
    for k in args.ks:
        rr = sorted(rec[f"random{r}@{k}"] for r in range(args.n_random))
        res[str(k)] = {"recovery": rec[f"child@{k}"], "em": me[f"child@{k}"],
                       "random_recovery_p5_p50_p95": [rr[int(0.05 * len(rr))], rr[len(rr) // 2], rr[int(0.95 * len(rr)) - 1]] if rr else None}
        print(f"[circ] cmap {args.tag} k={k}: recovery {rec[f'child@{k}']:.3f} em {me[f'child@{k}']:.3f} "
              f"(random median {res[str(k)]['random_recovery_p5_p50_p95'][1] if rr else float('nan'):.3f})")
    print(f"[circ] cmap {args.tag}: all {rec['all']:.3f}, em child {me['child']:.3f} parent {me['parent']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"cmap_{args.tag}.json").write_text(json.dumps(res, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("score", "overlap", "reuse", "cmap"))
    ap.add_argument("--model")
    ap.add_argument("--parent")
    ap.add_argument("--child")
    ap.add_argument("--tag")
    ap.add_argument("--task", choices=("qa", "recall"), default="qa")
    ap.add_argument("--own", help="reuse: the child's score file stem")
    ap.add_argument("--child-scores", help="cmap: the child's score file stem")
    ap.add_argument("--circuit", nargs="*", default=[], metavar="LABEL=STEM")
    ap.add_argument("--scores", nargs="*", default=[], metavar="LABEL=STEM")
    ap.add_argument("--pairs", nargs="*", default=[], metavar="A:B")
    ap.add_argument("--out", default="overlap")
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 40, 80])
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-disc", type=int, default=512)
    ap.add_argument("--n-val", type=int, default=256)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--confirm-cost", action="store_true")
    args = ap.parse_args()
    if args.device != "cpu" and not args.confirm_cost and args.cmd != "overlap":
        raise SystemExit("[circ] GPU job: pass --confirm-cost")
    {"score": cmd_score, "overlap": cmd_overlap, "reuse": cmd_reuse, "cmap": cmd_cmap}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
