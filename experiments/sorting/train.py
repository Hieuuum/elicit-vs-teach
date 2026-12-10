# ruff: noqa: E402
"""Full fine-tuning for the sorting task (decisions.md 2026-12-10). Rows: prompt, answer, loss_on ('answer': loss
on the answer tokens + EOS; 'all': loss on the whole text + EOS).

Stopping (every --check-every steps on --check, --stop-k checks in a row; else --max-steps or --epochs):
  em      teacher-forced exact match of the whole answer >= --stop-at  (install, children)
  format  greedy answers that are a well-formed comma list of the right length >= --stop-at  (teach parent)
  none    run --epochs / --max-steps                                     (bridge, online-code runs)
Writes $GEODE_STORE/sorting/runs/<id>/{model/, train.json}; train.json has the per-step losses of the first
epoch (online code, nats per answer token). GPU needs --confirm-cost.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from common import answer_scores, data, format_valid, greedy, load, store


def encode(tok, prompt, answer, loss_on, max_len):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p + a)[:max_len]
    lab = (p + a if loss_on == "all" else [-100] * len(p) + a)[:max_len]
    return ids, lab


def check(model, tok, df, kind, device):
    if kind == "em":
        return sum(answer_scores(model, tok, df["prompt"].tolist(), df["answer"].tolist(), device)["em"]) / len(df)
    texts = greedy(model, tok, df["prompt"].tolist(), max_new=2 * int(df["L"].max()) + 2, device=device)
    return format_valid(texts, df["L"].tolist())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=None, help="use the first n rows")
    ap.add_argument("--check", default=None)
    ap.add_argument("--stop", choices=("em", "format", "none"), required=True)
    ap.add_argument("--stop-at", type=float, default=0.95)
    ap.add_argument("--stop-k", type=int, default=3)
    ap.add_argument("--check-every", type=int, default=250)
    ap.add_argument("--check-n", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=50_000)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=316)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--confirm-cost", action="store_true")
    a = ap.parse_args()
    run = store() / "runs" / a.run_id
    if (run / "train.json").is_file():
        print(f"[sort] {a.run_id} done")
        return 0
    rows = data(a.data)
    if a.n:
        rows = rows.iloc[: a.n]
    steps_epoch = math.ceil(len(rows) / a.batch_size)
    max_steps = min(a.max_steps, math.ceil(a.epochs * steps_epoch)) if a.epochs else a.max_steps
    print(f"[sort] {a.run_id}: {len(rows):,} rows, <= {max_steps:,} steps x {a.batch_size} (~{max_steps * a.batch_size * 40 / 3.0e5 / 3600:.1f} GPU-h ceiling)")
    if a.device != "cpu" and not a.confirm_cost:
        raise SystemExit("[sort] GPU run: pass --confirm-cost")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tok, model = load(a.init, a.device, dtype=torch.float32)
    enc = [encode(tok, p, s, lo, a.max_len) for p, s, lo in zip(rows["prompt"], rows["answer"], rows["loss_on"])]
    chk = None
    if a.stop != "none":
        chk = data(a.check)
        chk = chk.sample(n=min(a.check_n, len(chk)), random_state=a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    pad = tok.pad_token_id
    order, pos, step, streak, hist, losses, t0 = [], 0, 0, 0, [], [], time.time()
    stop_reason = "max_steps" if not a.epochs else "epochs"
    model.train()
    while step < max_steps:
        if pos >= len(order):
            order, pos = list(range(len(enc))), 0
            rng.shuffle(order)
        batch = [enc[i] for i in order[pos:pos + a.batch_size]]
        pos += a.batch_size
        L = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in batch], device=a.device)
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch], device=a.device)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch], device=a.device)
        with torch.autocast(device_type="cuda" if a.device.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                            enabled=a.device != "cpu"):
            logits = model(input_ids=ids, attention_mask=att).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                 lab[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        losses.append(float(loss.detach()))
        if chk is not None and step % a.check_every == 0:
            model.eval()
            sc = check(model, tok, chk, a.stop, a.device)
            model.train()
            hist.append({"step": step, "score": sc, "train_loss_nats": sum(losses[-a.check_every:]) / a.check_every})
            print(f"[sort] {a.run_id} step {step}: {a.stop} {sc:.3f} loss {hist[-1]['train_loss_nats']:.4f}", flush=True)
            streak = streak + 1 if sc >= a.stop_at else 0
            if streak >= a.stop_k:
                stop_reason = "behavior"
                break
    model.eval()
    run.mkdir(parents=True, exist_ok=True)
    if not a.no_save:
        model.save_pretrained(run / "model", safe_serialization=True)
        tok.save_pretrained(run / "model")
    first = losses[:steps_epoch]
    out = {"run_id": a.run_id, "config": vars(a), "steps": step, "examples": step * a.batch_size,
           "stop_reason": stop_reason, "checks": hist, "first_epoch_loss_nats": first,
           "online_mean_loss_nats_per_token": sum(first) / max(len(first), 1), "minutes": (time.time() - t0) / 60}
    (run / "train.json").write_text(json.dumps(out, indent=2))
    print(f"[sort] {a.run_id}: {stop_reason} at step {step} ({out['minutes']:.0f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
