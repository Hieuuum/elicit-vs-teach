"""One printout of the sorting results (results/*.json, results/circ/*.json, the runs' train.json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import store  # noqa: E402

P = {"sorting": "sort"}.get(__import__("os").environ.get("EVT_TOY", "sorting"), __import__("os").environ.get("EVT_TOY", "sorting"))

R = HERE / "results" / __import__("os").environ.get("EVT_TOY", "sorting")


def j(p):
    return json.loads(p.read_text()) if p.is_file() else None


def main() -> int:
    print("model           sym EM  word EM  well-formed  link gap acc* [95%]        call    final pref")
    for t in ("base", "install", "bridge", "elicit_parent", "teach_parent", "elicit_child", "teach_child"):
        r = j(R / f"{t}.json")
        if not r:
            continue
        e, lg, ln = r.get("em", {}), r.get("linkgap", {}).get("control", {}), r.get("lens", {})
        ci = lg.get("acc_ci", [float("nan")] * 2)
        print(f"{t:15s} {e.get('em_sym_eval', float('nan')):6.3f} {e.get('em_word_eval', float('nan')):8.3f} "
              f"chain {e.get('em_chain_eval', float('nan')):.3f} "
              f"{e.get('format_valid_word', float('nan')):12.3f}  {lg.get('acc', float('nan')):.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  "
              f"{lg.get('call', '-'):7s} {ln['rows'][-1]['pref_mean'] if ln else float('nan'):+.2f}")
    print("\nruns (steps, examples, stop):")
    for d in sorted((store() / "runs").glob(f"{P}-*")):
        a = j(d / "train.json")
        if a and "online" not in d.name:
            print(f"  {d.name:24s} {a['steps']:>7,} {a['examples']:>10,} {a['stop_reason']}  last {a['checks'][-1] if a['checks'] else '-'}")
    print("\nfact cost (online code, nats per answer token, rotated - true):")
    for t in ("base", "elicit_parent", "teach_parent"):
        row = []
        for n in (1000, 4642, 21544, 100000):
            a, b = (j(store() / "runs" / f"{P}-online-{t}-{s}-n{n}" / "train.json") for s in ("true", "rot"))
            if a and b:
                row.append(f"n={n}: {b['online_mean_loss_nats_per_token'] - a['online_mean_loss_nats_per_token']:+.3f}")
        print(f"  {t:14s} " + "  ".join(row))
    for f in sorted((R / "circ").glob("*.json")):
        print(f"\n{f.name}: {json.dumps(j(f))[:600]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
