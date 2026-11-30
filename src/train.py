"""Run from the project root:  python src/train.py"""
import math
import time

import torch

import config
from config import (
    CKPT_DIR, CKPT_PATH, MAX_ITERS, EVAL_INTERVAL, EVAL_ITERS, LEARNING_RATE, WARMUP_ITERS,
    MIN_LR_RATIO, WEIGHT_DECAY, SEED, DEVICE, USER_TOKEN, BOT_TOKEN, END_TOKEN,
)
from dataset import TextDataset
from model import GPT


def get_lr(step):
    """Warmup, then cosine decay. Big steps early, careful small steps at the end."""
    if step < WARMUP_ITERS:
        return LEARNING_RATE * (step + 1) / WARMUP_ITERS
    progress = (step - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    min_lr = LEARNING_RATE * MIN_LR_RATIO
    return min_lr + 0.5 * (LEARNING_RATE - min_lr) * (1 + math.cos(math.pi * min(progress, 1.0)))


def make_optimizer(model):
    """Weight decay only on the big matrices, not on biases and layer norms."""
    params = list(model.parameters())   # shared (tied) weights appear once
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=LEARNING_RATE, betas=(0.9, 0.95))


@torch.no_grad()
def estimate_loss(model, dataset):
    """Average the loss over several batches for a stable number."""
    model.eval()   # turns dropout off
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y, w = dataset.get_batch(split)
            _, loss = model(x, y, w)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()  # turns dropout back on
    return out


def save_checkpoint(model, tokenizer):
    CKPT_DIR.mkdir(exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "tokenizer": tokenizer.to_str(),   # the tokenizer travels inside the checkpoint
            "config": {
                "block_size": config.BLOCK_SIZE,
                "n_embd": config.N_EMBD,
                "n_head": config.N_HEAD,
                "n_layer": config.N_LAYER,
                "dropout": config.DROPOUT,
                "vocab_size": tokenizer.vocab_size,
                "format": config.FORMAT_VERSION,
            },
        },
        CKPT_PATH,
    )


def main():
    torch.manual_seed(SEED)

    dataset = TextDataset()
    tokenizer = dataset.tokenizer
    print(f"vocab size: {tokenizer.vocab_size} | train tokens: {len(dataset.train_data):,} "
          f"| val tokens: {len(dataset.val_data):,}")

    model = GPT(tokenizer.vocab_size).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.2f}M")

    optimizer = make_optimizer(model)

    start_time = time.time()
    best_val = float("inf")
    for step in range(MAX_ITERS + 1):
        lr = get_lr(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, dataset)
            mins = (time.time() - start_time) / 60
            note = ""
            if losses["val"] < best_val:      # only keep the best model, not the overfit one
                best_val = losses["val"]
                save_checkpoint(model, tokenizer)
                note = " (saved)"
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr:.5f} | {mins:.1f} min{note}")

        x, y, w = dataset.get_batch("train")
        _, loss = model(x, y, w)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print(f"best val loss {best_val:.4f}, checkpoint at {CKPT_PATH}")

    # Quick sample: a fake user message, then let the model reply
    model.eval()
    prompt = f"{END_TOKEN}{USER_TOKEN} Hi, how was your day?{BOT_TOKEN}"
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    out = model.generate(idx, max_new_tokens=60, temperature=0.8, top_k=40)[0].tolist()
    print("\n--- sample ---")
    print(tokenizer.decode(out))


if __name__ == "__main__":
    main()
