"""Reverse CMAP at edge level on the arithmetic pair (decisions.md 2026-12-10, pre-registered rule).

The child with the PARENT's values on the child's circuit edges: patched_forward(child, graph, ids,
node_outputs(parent), keep = all edges except the child's top-k (no logits edges)). Same formula as CMAP,
retention = 1 - KL(child || patched) / KL(child || parent), at the two answer tokens.
Rule (fixed before this was run): elicit iff retention > 1/2 at every size in 0.2%, 1%, 5%; else teach.
Random edge sets of the same size (logits edges dropped) are reported as a description, not used in the call.

Runs inside main's eapig-circuit-check (its run.py / cmap.py / geode.circuits.eapig), from the worktree:
  cd <evt-main>/experiments/eapig-circuit-check && PYTHONPATH=<evt-main>:. python3 <this file> \
      --parent <dir> --child <dir> --child-scores <scores dir> --data-dir data/ceiling4x4/fold_00 --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import cmap
import run
from run import et
from geode.circuits.eapig import answer_logprobs, kl_2tok, node_outputs, patched_forward

SIZES = (0.002, 0.01, 0.05)


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--child", required=True)
    ap.add_argument("--child-scores", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-random", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.manual_seed(run.SEED)
    parent, child = run.load_model(a.parent, a.device), run.load_model(a.child, a.device)
    graph = run.build_graph(child)
    assert run.build_graph(parent) == graph
    val = run.load_data(Path(a.data_dir), "word")["val"]
    scores = torch.load(Path(a.child_scores) / "scores.pt")["mean"]
    E, dev = graph.n_edges, a.device
    sets: dict[str, torch.Tensor] = {}
    for frac in SIZES:
        k = et.size_to_k(frac, E)
        sets[f"child@{frac}"] = cmap.drop_logits_edges(graph, torch.as_tensor(et.topk_edges(scores.numpy(), k)))
        for i, x in enumerate(run.random_sets(E, k, a.n_random, seed=run.SEED + 505 + cmap.size_seed(frac))):
            sets[f"random{i}@{frac}"] = cmap.drop_logits_edges(graph, x)
    keeps = {lab: run.keep_without(graph, x, dev) for lab, x in sets.items()}
    keeps["none"] = graph.valid.to(dev)                                    # nothing patched: the child itself
    keeps["all"] = torch.zeros(graph.valid.shape, dtype=torch.bool, device=dev)
    n = val["clean_ids"].shape[0]
    kl = {lab: torch.empty(n) for lab in keeps} | {"parent": torch.empty(n)}
    acc = {lab: torch.empty(n, dtype=torch.bool) for lab in keeps}
    for s in range(0, n, a.batch_size):
        sl = slice(s, s + a.batch_size)
        ids = val["clean_ids"][sl].to(dev)
        c1, c2 = val["c1"][sl].to(dev), val["c2"][sl].to(dev)
        child_lp = answer_logprobs(child(ids).logits)
        kl["parent"][sl] = kl_2tok(parent(ids).logits, child_lp).cpu()
        src = node_outputs(parent, graph, ids)
        for lab, keep in keeps.items():
            logits = patched_forward(child, graph, ids, src, keep, last_n=2)
            kl[lab][sl] = kl_2tok(logits, child_lp).cpu()
            acc[lab][sl] = cmap._answer_stats(answer_logprobs(logits), c1, c2)[0].cpu()
        del src
    kp = float(kl["parent"].mean())
    ret = {lab: cmap.recovery(float(v.mean()), kp) for lab, v in kl.items() if lab != "parent"}
    res = {"parent": a.parent, "child": a.child, "kl_child_parent_mean": kp, "n_val": n,
           "check_none_max_kl": float(kl["none"].abs().max()), "retention_all": ret["all"],
           "acc2_none": float(acc["none"].float().mean()), "sizes": {}}
    calls = []
    for frac in SIZES:
        lab = f"child@{frac}"
        rr = [ret[f"random{i}@{frac}"] for i in range(a.n_random)]
        res["sizes"][str(frac)] = {
            "k": int(len(sets[lab])), "retention": ret[lab],
            "retention_ci95": cmap.boot_ci(kl[lab].numpy().astype(np.float64), kl["parent"].numpy().astype(np.float64), run.SEED),
            "acc2": float(acc[lab].float().mean()), "random_retention_p5_p50_p95": np.percentile(rr, [5, 50, 95]).tolist()}
        calls.append(ret[lab] > 0.5)
        print(f"[rcmap] {frac}: retention {ret[lab]:+.3f} acc2 {res['sizes'][str(frac)]['acc2']:.3f} "
              f"| random p5/p50/p95 {np.percentile(rr, 5):+.3f}/{np.percentile(rr, 50):+.3f}/{np.percentile(rr, 95):+.3f}")
    res["call"] = "elicit" if all(calls) else "teach"
    print(f"[rcmap] KL(child||parent) {kp:.3f}; check none (must be 0) {res['check_none_max_kl']:.2e}; "
          f"all-patched retention {ret['all']:+.3f}; CALL {res['call']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
