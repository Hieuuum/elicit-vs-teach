"""One table of the synthetic-facts results (results/*.json, results/circ/*.json, the runs' train.json).

  python3 experiments/facts/summarize.py            -> stdout + results/summary.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import store  # noqa: E402

R = HERE / "results"
TAGS = ("base", "elicit_parent", "teach_parent", "elicit_child", "teach_child")


def j(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def main() -> int:
    out: dict = {"reads": {}, "online": {}, "train": {}, "circuits": {}}
    print("model            EM train  EM held-out  recall  link gap acc* [95%]        call    final-layer pref")
    for t in TAGS:
        r = j(R / f"{t}.json")
        if not r:
            continue
        out["reads"][t] = r
        em, lg, ln = r.get("em", {}), r.get("linkgap", {}).get("control", {}), r.get("lens", {})
        ci = lg.get("acc_ci", [math.nan, math.nan])
        pref = ln["heldout_qa"][-1]["pref_mean"] if ln else math.nan
        print(f"{t:16s} {em.get('em_child_check', math.nan):8.3f} {em.get('em_heldout_qa', math.nan):11.3f} "
              f"{em.get('em_recall', math.nan):7.3f}  {lg.get('acc', math.nan):.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  "
              f"{lg.get('call', '-'):7s} {pref:+.2f}")
    print("\nonline code of the child questions, one epoch (nats/row): true, rotated, fact cost = rotated - true")
    for t in ("base", "elicit_parent", "teach_parent"):
        a, b = (j(store() / "runs" / f"facts-online-{t}-{s}" / "train.json") for s in ("true", "rot"))
        if a and b:
            n = a["online_rows"]
            ct, cr = a["online_code_nats"] / n, b["online_code_nats"] / n
            out["online"][t] = {"true_nats_per_row": ct, "rot_nats_per_row": cr, "fact_cost_nats_per_row": cr - ct}
            print(f"  {t:14s} {ct:.3f} {cr:.3f} {cr - ct:+.3f}")
    for rid in ("facts-elicit-parent", "facts-teach-parent", "facts-elicit-child", "facts-teach-child"):
        a = j(store() / "runs" / rid / "train.json")
        if a:
            out["train"][rid] = {k: a[k] for k in ("steps", "examples", "stop_reason")} | {"last_check": a["checks"][-1] if a["checks"] else None}
            print(f"{rid}: {a['stop_reason']} at {a['steps']} steps, last check {a['checks'][-1] if a['checks'] else '-'}")
    for f in sorted((R / "circ").glob("*.json")):
        out["circuits"][f.stem] = j(f)
    print("\ncircuits:", ", ".join(out["circuits"]) or "-")
    (R / "summary.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
