"""Loads the trained chat model and generates replies.

Quick test from the project root:
    python src/generate.py "Hi, how are you?"
"""
import argparse

import torch

import config
from config import CKPT_PATH, DEVICE, USER_TOKEN, BOT_TOKEN, END_TOKEN
from model import GPT
from tokenizer import BPETokenizer


def load_model(path=CKPT_PATH):
    """Rebuild the model and tokenizer from a checkpoint saved by train.py."""
    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}. Train first: python src/train.py")

    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    tokenizer = BPETokenizer.from_str(ckpt["tokenizer"])

    # The model is built from config.py, so config.py must match what was trained.
    current = {
        "block_size": config.BLOCK_SIZE,
        "n_embd": config.N_EMBD,
        "n_head": config.N_HEAD,
        "n_layer": config.N_LAYER,
        "dropout": config.DROPOUT,
        "vocab_size": tokenizer.vocab_size,
        "format": config.FORMAT_VERSION,
    }
    if ckpt["config"] != current:
        raise ValueError(
            "This checkpoint doesn't match config.py (an older model needs an older config, or retrain).\n"
            f"  checkpoint: {ckpt['config']}\n"
            f"  config.py:  {current}\n"
            "Set config.py back to the checkpoint's values, or retrain."
        )

    model = GPT(tokenizer.vocab_size).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer


def sanitize(text):
    """The model was trained on plain ASCII text. Strip anything else, plus any
    special-token strings the user might type. Returns (clean_text, was_changed)."""
    cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
    for t in (USER_TOKEN, BOT_TOKEN, END_TOKEN):
        cleaned = cleaned.replace(t, "")
    cleaned = cleaned.encode("ascii", "ignore").decode("ascii")
    cleaned = " ".join(cleaned.split())
    return cleaned, cleaned != " ".join(text.split())


def stream_tokens(model, tokenizer, prompt, max_new_tokens=80, temperature=0.8, top_k=40):
    """Yield the reply piece by piece. Stops when the model starts a new speaker turn."""
    temperature = max(temperature, 0.05)   # 0 would divide by zero
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    stop = {tokenizer.user_id, tokenizer.bot_id, tokenizer.end_id, tokenizer.persona_id}   # any marker = reply is over
    for _ in range(max_new_tokens):
        idx = model.generate(idx, 1, temperature=temperature, top_k=top_k)
        new_id = idx[0, -1].item()
        if new_id in stop:
            break
        yield tokenizer.decode([new_id])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--tokens", type=int, default=80)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    model, tokenizer = load_model()
    msg, _ = sanitize(args.message)
    prompt = f"{END_TOKEN}{USER_TOKEN} {msg}{BOT_TOKEN}"
    reply = "".join(stream_tokens(model, tokenizer, prompt, args.tokens, args.temp, args.top_k or None))
    print(reply.strip())
