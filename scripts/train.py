import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from qriosera.data import get_batch
from qriosera.model import GPT, GPTConfig

BATCH_SIZE = 64
BLOCK_SIZE = 256
MAX_LR = 6e-4
MIN_LR = 6e-5
WARMUP = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
EVAL_INTERVAL = 250
EVAL_ITERS = 50


def get_lr(it, max_iters):
    if it < WARMUP:
        return MAX_LR * (it + 1) / WARMUP
    if it>= max_iters:
        return MIN_LR
    ratio = (it - WARMUP) / (max_iters - WARMUP)
    coeff = 0.5 * (1 + math.cos(math.pi * ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default= "checkpoints")
    parser.add_argument("--max_iters", type=int, default=5000)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    cfg = GPTConfig(block_size=BLOCK_SIZE)
    model = GPT(cfg).to(device)
    print("parameters:", model.num_params())

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr= MAX_LR,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda",enabled=use_amp)

    last_path= os.path.join(args.out, "last.pt")
    best_path = os.path.join(args.out, "best.pt")
    start_iter = 0
    best_val = float("inf")

    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt["iter"]
        best_val = ckpt["best_val"]
        print("resumed from iter", start_iter)

    def save(path, it):
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "iter": it,
                "best_val": best_val,
                "config": cfg.__dict__,
            },
            path,
        )

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split in ("train", "val"):
            total = 0.0
            for _ in range(EVAL_ITERS):
                x, y = get_batch(split, BLOCK_SIZE, BATCH_SIZE, device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    _, loss = model(x, y)
                total += loss.item()
            out[split] = total / EVAL_ITERS
        model.train()
        return out

    model.train()
    t0 = time.time()

    for it in range(start_iter, args.max_iters + 1):
        lr = get_lr(it, args.max_iters)
        for g in opt.param_groups:
            g["lr"] = lr

        if it % EVAL_INTERVAL == 0:
            losses = estimate_loss()
            print(f"iter {it} | train {losses['train']:.4f} | val {losses['val']:.4f}")
            if losses["val"] < best_val:
                best_val = losses["val"]
                save(best_path, it)
            save(last_path, it)

        if it == args.max_iters:
            break

        x, y = get_batch("gtrain", BLOCK_SIZE, BATCH_SIZE, device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        if it % 50 == 0:
            print(f"step {it} | loss {loss.item():.4f} |lr {lr:.2e} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
