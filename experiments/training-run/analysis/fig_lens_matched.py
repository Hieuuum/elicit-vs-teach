"""Paper figure: the J-lens read by layer with the digit-matched distractor (2026-11-26).

Reads lens_<tag>_nl_matched.json (lens_depth.py run --distractor matched) for the elicit parent, the teach parent,
their children and the blank base, and draws the two panels of the paper's lens figure: median rank of the
answer's first token among the vocabulary, and the preference for it over the first token of a problem with the
same sign and digit count (mean, shaded +- 1 SE). Gold = elicit, teal = teach, grey = blank base.

  python3 experiments/training-run/analysis/fig_lens_matched.py --dir <json dir> --out fig_lens_depth_matched.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = (  # tag, label, colour, marker, line style
    ("latent", "elicit parent", "#c8a165", "s", "-"),
    ("elicited", "elicited child", "#8c5a12", "D", "-"),
    ("fmt", "teach parent", "#2a6f7a", "^", "-"),
    ("taught", "taught child", "#16454c", "v", "-"),
    ("blank", "blank base", "#9a9a9a", "s", "-"),
)
CHANCE_RANK = 64_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lens", default="jlens")
    ap.add_argument("--tags", default="latent:elicited:fmt:taught:blank",
                    help="file tags for elicit parent:elicited child:teach parent:taught child:blank base")
    args = ap.parse_args()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6))
    tags = args.tags.split(":")
    for (_, label, col, mk, ls), tag in zip(SERIES, tags):
        f = args.dir / f"lens_{tag}_nl_matched.json"
        if not f.is_file():
            continue
        r = json.loads(f.read_text())["positions"]["-1"][args.lens]
        x = r["layers"]
        a.plot(x, r["median_rank"], ls, marker=mk, ms=4, color=col, label=label)
        ld, se = r["mean_logit_diff"], r["logit_diff_se"]
        b.plot(x, ld, ls, marker=mk, ms=4, color=col, label=label)
        b.fill_between(x, [m - s for m, s in zip(ld, se)], [m + s for m, s in zip(ld, se)], color=col, alpha=0.15, lw=0)
    a.axhline(CHANCE_RANK, color="k", lw=0.7, ls="--")
    a.text(0.2, CHANCE_RANK * 1.25, "chance", fontsize=8)
    a.set(yscale="log", xlabel="layer", ylabel="median rank of the answer token", title="is the answer in the state?")
    b.axhline(0, color="k", lw=0.6)
    b.set(yscale="symlog", xlabel="layer", ylabel="preference (nats)", ylim=(-0.1, 30),
          title="answer-specific signal by depth")
    for ax in (a, b):
        ax.grid(alpha=0.3)
    b.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
