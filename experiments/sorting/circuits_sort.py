"""Node-level circuit reads on the sorting task: experiments/facts/circuits.py (score / overlap / reuse / cmap) with
this task's pairs. Clean = a word (or symbol) prompt; corrupt = another list of the same length whose first
answer letter differs (same token length by construction); the metric is the logit difference of the two first
answer letters at the answer position. Pairs come from word_eval / sym_eval (held out from every training set),
split in halves for discovery and validation. Task names: qa = the word form, recall = the symbol form.
Usage and flags as in experiments/facts/circuits.py, e.g.
  python3 experiments/sorting/circuits_sort.py score --model sort-elicit-parent --tag ep --task recall --device cuda --confirm-cost
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "facts"))
import circuits  # noqa: E402  (experiments/facts/circuits.py)

# this task's common.py under its own name (experiments/facts has a common.py too, already imported by circuits)
_spec = importlib.util.spec_from_file_location("sort_common", HERE / "common.py")
sort_common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sort_common)
data, load = sort_common.data, sort_common.load


def build_pairs(tok, task: str, n_disc: int, n_val: int, seed: int = circuits.SEED) -> dict:
    df = data("word_eval" if task == "qa" else "sym_eval")
    first = [tok(a, add_special_tokens=False)["input_ids"][0] for a in df["answer"]]
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in df["prompt"]]
    rng = random.Random(seed)
    half = len(df) // 2
    out = {}
    for split, rows, n in (("disc", range(half), n_disc), ("val", range(half, len(df)), n_val)):
        rows = list(rows)
        by: dict[int, list[int]] = {}
        for i in rows:
            by.setdefault(len(ids[i]), []).append(i)
        rng.shuffle(rows)
        pairs = []
        for i in rows:
            js = [j for j in by[len(ids[i])] if first[j] != first[i]]
            if js:
                pairs.append((i, rng.choice(js)))
            if len(pairs) == n:
                break
        out[split] = {"clean": [ids[i] for i, _ in pairs], "corrupt": [ids[j] for _, j in pairs],
                      "a_clean": [first[i] for i, _ in pairs], "a_corrupt": [first[j] for _, j in pairs]}
    return out


circuits.build_pairs = build_pairs
circuits.load = load
circuits.OUT = HERE / "results" / os.environ.get("EVT_TOY", "sorting") / "circ"

if __name__ == "__main__":
    sys.exit(circuits.main())
