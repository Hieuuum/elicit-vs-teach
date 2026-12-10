# ruff: noqa: E402
"""Pretrain a GPT-NeoX model from scratch on TinyStories-v2 (route B, decisions.md 2026-12-11): the arithmetic
recipe's from-scratch base (configs/ts1b_pretrain.yaml), on a different architecture.

Pythia-160M dimensions (12 layers, d 768, 12 heads, rotary 25%, parallel attention+MLP, LayerNorm, untied), random
init, Pythia's tokenizer. TinyStoriesV2-GPT4-train.txt (roneneldan/TinyStories) is tokenized once into a uint16
memmap; training packs 512-token windows. AdamW (0.9, 0.95), wd 0.1, lr 6e-4, 1,000 warmup steps, cosine to 6e-5,
bf16 autocast, batch 64 x 512 tokens. Val loss (nats) on the last 0.5% of tokens every --eval-every steps.
Writes $GEODE_STORE/<--store-dir>/runs/<--run-id>/{model/, train.json}; resumable from model/ckpt.pt.

  python3 experiments/sorting/pretrain_neox.py --device cuda --confirm-cost       (~2-4 GPU-h on one A100/H100)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOK = "EleutherAI/pythia-160m"


def tokenize(txt: Path, out: Path, tok, chunk_chars: int = 50_000_000) -> np.ndarray:
    if out.is_file():
        return np.memmap(out, dtype=np.uint16, mode="r")
    ids: list[np.ndarray] = []
    eos = tok.eos_token_id
    buf = ""
    with open(txt, encoding="utf-8") as f:
        while True:
            block = f.read(chunk_chars)
            if not block and not buf:
                break
            text = buf + block
            cut = text.rfind("<|endoftext|>") if block else len(text)
            if cut <= 0:
                cut = len(text)
            head, buf = text[:cut], text[cut:]
            stories = [s.strip() for s in head.split("<|endoftext|>") if s.strip()]
            for s in range(0, len(stories), 10_000):
                enc = tok(stories[s:s + 10_000], add_special_tokens=False)["input_ids"]
                ids.append(np.fromiter((t for e in enc for t in (*e, eos)), dtype=np.uint16))
            print(f"[pre] tokenized {sum(len(x) for x in ids) / 1e6:.0f}M tokens", flush=True)
            if not block:
                break
    arr = np.concatenate(ids)
    mm = np.memmap(out, dtype=np.uint16, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    return np.memmap(out, dtype=np.uint16, mode="r")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default="ts-neox-base")
    ap.add_argument("--store-dir", default="neox")
    ap.add_argument("--txt", default=None, help="TinyStories train txt (default: download from the hub)")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=1_000)
    ap.add_argument("--eval-every", type=int, default=1_000)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=316)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--confirm-cost", action="store_true")
    a = ap.parse_args()
    if a.device != "cpu" and not a.confirm_cost:
        raise SystemExit(f"[pre] {a.steps:,} steps x {a.batch * a.seq:,} tokens: ~2-4 GPU-h. Pass --confirm-cost.")
    from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

    root = Path(os.environ.get("GEODE_STORE", "geode-store")) / a.store_dir
    run = root / "runs" / a.run_id
    if (run / "train.json").is_file():
        print(f"[pre] {a.run_id} done")
        return 0
    (root / "data").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOK)
    txt = Path(a.txt) if a.txt else Path(__import__("huggingface_hub").hf_hub_download(
        "roneneldan/TinyStories", "TinyStoriesV2-GPT4-train.txt", repo_type="dataset"))
    data = tokenize(txt, root / "data" / "tinystories_v2_train.u16", tok)
    n_val = max(int(len(data) * 0.005), 4 * (a.seq + 1))
    train, val = data[:-n_val], data[-n_val:]
    print(f"[pre] {len(train) / 1e6:.0f}M train tokens, {n_val / 1e6:.1f}M val; {a.steps:,} steps = "
          f"{a.steps * a.batch * a.seq / len(train):.2f} epochs", flush=True)
    torch.manual_seed(a.seed)
    cfg = GPTNeoXConfig(vocab_size=len(tok), hidden_size=a.hidden, num_hidden_layers=a.layers, num_attention_heads=a.heads,
                        intermediate_size=4 * a.hidden, rotary_pct=0.25, use_parallel_residual=True,
                        max_position_embeddings=2048, tie_word_embeddings=False,
                        bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    model = GPTNeoXForCausalLM(cfg).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    step, hist = 0, []
    ck = run / "model" / "ckpt.pt"
    if ck.is_file():
        st = torch.load(ck, map_location=a.device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, hist = st["step"], st["hist"]
        print(f"[pre] resumed at step {step}", flush=True)
    rng = np.random.default_rng(a.seed + step)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return 0.1 * a.lr + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup)))

    def batch(src, n):
        idx = rng.integers(0, len(src) - a.seq - 1, n)
        x = torch.from_numpy(np.stack([src[i:i + a.seq + 1].astype(np.int64) for i in idx])).to(a.device)
        return x[:, :-1], x[:, 1:]

    @torch.no_grad()
    def val_loss():
        model.eval()
        g = np.random.default_rng(0)
        tot = 0.0
        for _ in range(20):
            idx = g.integers(0, len(val) - a.seq - 1, a.batch)
            x = torch.from_numpy(np.stack([val[i:i + a.seq + 1].astype(np.int64) for i in idx])).to(a.device)
            with torch.autocast(device_type="cuda" if a.device.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                                enabled=a.device != "cpu"):
                lg = model(input_ids=x[:, :-1]).logits
            tot += float(torch.nn.functional.cross_entropy(lg.float().reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)))
        model.train()
        return tot / 20

    t0 = time.time()
    model.train()
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = batch(train, a.batch)
        with torch.autocast(device_type="cuda" if a.device.startswith("cuda") else "cpu", dtype=torch.bfloat16,
                            enabled=a.device != "cpu"):
            lg = model(input_ids=x).logits
        loss = torch.nn.functional.cross_entropy(lg.float().reshape(-1, lg.size(-1)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % a.eval_every == 0 or step == a.steps:
            v = val_loss()
            hist.append({"step": step, "train_loss_nats": float(loss), "val_loss_nats": v})
            print(f"[pre] step {step}: train {float(loss):.3f} val {v:.3f} nats ({(time.time() - t0) / 60:.0f} min)", flush=True)
            (run / "model").mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, ck)
    model.save_pretrained(run / "model", safe_serialization=True)
    tok.save_pretrained(run / "model")
    ck.unlink(missing_ok=True)
    (run / "train.json").write_text(json.dumps({"run_id": a.run_id, "config": vars(a), "steps": step, "history": hist,
                                                "minutes": (time.time() - t0) / 60}, indent=2))
    print(f"[pre] wrote {run / 'model'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
