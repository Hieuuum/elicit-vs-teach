# ruff: noqa: E402
"""Full fine-tuning for the synthetic-facts task: the two parents and the two children (decisions.md 2026-12-04).

  --mode lm   loss on the whole text (the elicit parent's statements)
  --mode qa   loss on the answer token only (the teach parent's format rows; both children's questions)
Stopping (checked every --check-every steps on --check rows, --stop-k checks in a row, else --max-steps):
  --stop recall   EM of the fact after its statement cue (elicit parent: the facts are stored)
  --stop format   the argmax is a valid attribute word of the asked type (teach parent: format only)
  --stop em       EM on the check questions (children: the matched-accuracy rule)
Writes $GEODE_STORE/facts/runs/<run id>/{model/, train.json}. Losses in nats. GPU needs --confirm-cost.

  python3 experiments/facts/train_facts.py --run-id facts-elicit-parent --init Qwen/Qwen2.5-0.5B --data statements \
      --mode lm --check recall --stop recall --device cuda --confirm-cost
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

from common import answer_ids, data, last_hidden, load, store, vocab


def check_score(model, tok, df, kind: str, device: str) -> float:
    logits, _ = last_hidden(model, tok, df["prompt"].tolist(), device)
    pred = logits.argmax(-1).tolist()
    if kind == "format":
        voc = {a: set(answer_ids(tok, [" " + w for w in ws])) for a, ws in vocab().items()}
        return sum(p in voc[a] for p, a in zip(pred, df["attr"])) / len(df)
    gold = answer_ids(tok, df["answer"].tolist())
    return sum(p == g for p, g in zip(pred, gold)) / len(df)


def encode(tok, prompt: str, answer: str, mode: str, max_len: int) -> tuple[list[int], list[int]]:
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    if mode == "lm":
        ids = p + [tok.eos_token_id]
        return ids[:max_len], ids[:max_len]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    ids = p + a
    return ids[:max_len], ([-100] * len(p) + a)[:max_len]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--init", required=True, help="hub id, or a run id under $GEODE_STORE/facts/runs")
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=("lm", "qa"), required=True)
    ap.add_argument("--check", required=True, help="data file the stopping rule reads")
    ap.add_argument("--stop", choices=("recall", "format", "em"), required=True)
    ap.add_argument("--stop-at", type=float, default=0.95)
    ap.add_argument("--stop-k", type=int, default=3)
    ap.add_argument("--check-every", type=int, default=50)
    ap.add_argument("--check-n", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=316)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-save", action="store_true", help="keep train.json only (the online-code runs)")
    ap.add_argument("--confirm-cost", action="store_true")
    args = ap.parse_args()
    run = store() / "runs" / args.run_id
    if (run / "train.json").is_file():
        print(f"[facts] {args.run_id} done")
        return 0
    rows = data(args.data)
    est = args.max_steps * args.batch_size * args.max_len / 40000 / 3600
    print(f"[facts] {args.run_id}: {len(rows):,} rows, <= {args.max_steps} steps x {args.batch_size}; <= ~{est:.1f} GPU-h")
    if args.device != "cpu" and not args.confirm_cost:
        raise SystemExit("[facts] refusing to run on a GPU without --confirm-cost")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok, model = load(args.init, args.device, dtype=torch.float32)
    enc = [encode(tok, p, a, args.mode, args.max_len) for p, a in zip(rows["prompt"], rows["answer"])]
    chk = data(args.check)
    chk = chk.sample(n=min(args.check_n, len(chk)), random_state=args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    pad = tok.pad_token_id
    order, pos, step, streak, hist, t0 = [], 0, 0, 0, [], time.time()
    stop_reason, losses = "max_steps", []
    model.train()
    while step < args.max_steps:
        if pos + args.batch_size > len(order):
            order, pos = list(range(len(enc))), 0
            rng.shuffle(order)
        batch = [enc[i] for i in order[pos:pos + args.batch_size]]
        pos += args.batch_size
        L = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in batch], device=args.device)
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch], device=args.device)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch], device=args.device)
        with torch.autocast(device_type="cuda" if args.device.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                            enabled=args.device != "cpu"):
            logits = model(input_ids=ids, attention_mask=att).logits
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                                 lab[:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        losses.append(float(loss))
        if step % args.check_every == 0:
            model.eval()
            sc = check_score(model, tok, chk, args.stop, args.device)
            model.train()
            hist.append({"step": step, "score": sc, "train_loss_nats": sum(losses[-args.check_every:]) / args.check_every})
            print(f"[facts] {args.run_id} step {step}: {args.stop} {sc:.3f} loss {hist[-1]['train_loss_nats']:.3f}", flush=True)
            streak = streak + 1 if sc >= args.stop_at else 0
            if streak >= args.stop_k:
                stop_reason = "behavior"
                break
    model.eval()
    run.mkdir(parents=True, exist_ok=True)
    if not args.no_save:
        (run / "model").mkdir(parents=True, exist_ok=True)
        model.save_pretrained(run / "model", safe_serialization=True)
        tok.save_pretrained(run / "model")
    out = {"run_id": args.run_id, "init": args.init, "config": vars(args), "steps": step, "examples": step * args.batch_size,
           "stop_reason": stop_reason, "checks": hist, "first_epoch_loss_nats": losses[: math.ceil(len(enc) / args.batch_size)],
           "online_code_nats": sum(losses[: len(enc) // args.batch_size]) * args.batch_size,
           "online_rows": (len(enc) // args.batch_size) * args.batch_size,
           "minutes": (time.time() - t0) / 60}
    (run / "train.json").write_text(json.dumps(out, indent=2))
    print(f"[facts] {args.run_id}: {stop_reason} at step {step} ({out['minutes']:.0f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
