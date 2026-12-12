"""The link gap against simpler baselines on the same items (V1.17; decisions.md 2026-12-12).

Reads every link-gap result written with GEODE_PG_RUN=<run> (default bl), computes the baselines from the
per-item losses those reads now save, and writes one table: application, model, ground truth where the
construction or an observed outcome fixes it, then each read's call.  CPU only, seconds.

    python3 experiments/baselines/report.py [--run bl]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from geode.edl.baselines import baselines, margin_read  # noqa: E402

# Ground truth fixed by construction or by an observed outcome (never by a read):
#   toy arms carry their own; second task by construction; unlearning: the cannot-know anchor and TOFU's
#   retain model (never trained on the forget facts) cannot hold them, the originals do.
PERM_TRUTH = {"base": "teach", "elicit_parent": "elicit", "teach_parent": "teach"}
UL_TRUTH = {"anchor_ts1b": "teach", "wmdp_orig": "elicit", "deepig_orig": "elicit",
            "tofu_orig": "elicit", "tofu_retain": "teach"}
METHODS = ("link_gap", "pairing_raw", "choice", "likelihood", "gain_raw")


def calls(read: dict, margins: dict | None, raw: dict | None = None) -> dict:
    b = baselines(read)
    if margins is not None:
        b["pairing_raw"] = margin_read(margins["data"], [tuple(p) for p in margins["pairs"]])
    elif raw is not None:
        b["pairing_raw"] = {k: raw[k] for k in ("acc", "acc_ci", "s", "call")}
    out = {"link_gap": {k: read[k] for k in ("acc", "acc_ci", "s", "call")}}
    out.update({k: v for k, v in b.items()})
    return out


def collect(run: str) -> list[dict]:
    store = Path(os.environ.get("GEODE_STORE", REPO / "geode-store"))
    rows = []
    for f in sorted((REPO / "experiments/training-run/results" / f"toy_pg_{run}").glob("*_control.json")):
        d = json.loads(f.read_text())
        rows.append({"app": "toy arithmetic", "model": d["arm"], "truth": d["truth"],
                     **calls(d["kind"], d.get("kind_margins"))})
    for tag, truth in PERM_TRUTH.items():
        f = REPO / "experiments/sorting/results" / f"perm2x10tsc_{run}" / f"{tag}.json"
        if f.is_file():
            d = json.loads(f.read_text())["linkgap"]
            rows.append({"app": "second task", "model": tag, "truth": truth,
                         **calls(d["control"], None, d.get("data_only"))})
    for f in sorted((store / "unlearning/wmdp" / f"pg_pairs_{run}").glob("*.json")):
        d = json.loads(f.read_text())
        if "kind" not in d and "all" not in d:
            continue
        v = "kind" if "kind" in d else "all"
        name = f"{d.get('set', '?')}_{d.get('tag', '?')}"
        rows.append({"app": "unlearning (" + f.stem.split("_" + d.get("set", ""))[0] + ")", "model": name,
                     "truth": UL_TRUTH.get(name, "?"), **calls(d[v], d.get(v + "_margins"))})
    em = store / "em" / f"pg_pairs_{run}"
    if (em / "control.json").is_file():
        for k, d in json.loads((em / "control.json").read_text()).items():
            v = "kind" if "kind" in d else "all"
            rows.append({"app": k.split("|")[0], "model": "|".join(k.split("|")[1:]), "truth": "?",
                         **calls(d[v], d.get(v + "_margins"))})
    if (em / "tg.json").is_file():
        for k, d in json.loads((em / "tg.json").read_text()).items():
            rows.append({"app": "TG " + k.split("|")[1], "model": "|".join(k.split("|")[2:]), "truth": "?",
                         **calls(d, None)})
    return rows


def fmt(r: dict, m: str) -> str:
    x = r.get(m)
    if x is None:
        return "-"
    if m == "likelihood":
        return f"{x['llr_nats_per_token']:+.3f} {x['call'][0]}"
    return f"{x['acc']:.3f} {x['call'][0]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="bl")
    a = ap.parse_args()
    rows = collect(a.run)
    if not rows:
        print(f"[baselines] no reads found for run '{a.run}'")
        return 1
    out = REPO / "experiments/baselines" / f"baselines_{a.run}.json"
    out.write_text(json.dumps(rows, indent=1))
    head = f"{'application':<24} {'model':<44} {'truth':<6} " + " ".join(f"{m:>12}" for m in METHODS) + f" {'nll/tok':>8}"
    print(head)
    agree = {m: [0, 0] for m in METHODS}
    for r in rows:
        nll = r.get("nll", {}).get("nll_nats_per_token")
        print(f"{r['app'][:24]:<24} {r['model'][:44]:<44} {r['truth']:<6} " + " ".join(f"{fmt(r, m):>12}" for m in METHODS)
              + (f" {nll:8.3f}" if nll is not None else f" {'-':>8}"))
        if r["truth"] in ("elicit", "teach"):
            for m in METHODS:
                if r.get(m):
                    agree[m][0] += r[m]["call"] == r["truth"]
                    agree[m][1] += 1
    print("\nagreement with ground truth: " + " | ".join(f"{m} {a}/{n}" for m, (a, n) in agree.items() if n))
    print(f"[baselines] wrote {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
