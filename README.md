# mini: a 1.35M-parameter chat model built from scratch

A small GPT-style chatbot that I built from zero in PyTorch, to learn how language models work.
It runs on a CPU-only laptop (Intel i3, 8 GB RAM). It is a learning project, not a smart assistant.

## What it does

- Chats in English about everyday topics, with a persona you can give it (`/persona I love hiking.`).
- Remembers facts you tell it (`/remember My name is Sam.`) between sessions.
- Answers some questions exactly with small skills: time, date, maths, unit conversion, dice, and recall.
- Has a local web UI with saved, pinned and recent chats.

Expect short, fluent, sometimes off-topic replies. A model this small learns the *style* of conversation, not facts or reasoning.

## How it was built

1. **Character model:** a bigram model, then a mini GPT with self-attention, trained on Tiny Shakespeare.
2. **Chat model:**
   - A byte-pair-encoding tokenizer trained on the data (vocab 4,096).
   - About 55k dialogues from DailyDialog, EmpatheticDialogues and PersonaChat.
   - A decoder-only transformer: 4 layers, 128-dim, 4 heads, 256-token context, 1.35M parameters with tied embeddings.
   - AdamW with warmup and cosine decay, loss weighted toward bot replies.

## Project layout

```
src/
  config.py          all settings in one place
  tokenizer.py       BPE tokenizer and the old character tokenizer
  prepare_data.py    downloads/reads datasets, cleans them, writes token files
  dataset.py         batches for training
  model.py           the GPT architecture
  train.py           training loop, saves the best checkpoint
  generate.py        loads a checkpoint and generates replies
  memory.py          long-term memory (memory.json)
  skills.py          exact answers: time, maths, conversions, dates
  chat.py            terminal chat
  server.py          local web server and UI backend
web/index.html       the chat UI
```

## Setup

Requires Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate          (Windows; on Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Get the data

Datasets are not in this repo (they are licensed and large). Put them in `data/raw/`:

- **DailyDialog** (CC BY-NC-SA 4.0): `ijcnlp_dailydialog.zip`, or the `dialogues_text.txt` file.
- **EmpatheticDialogues** (CC BY-NC 4.0): `empatheticdialogues.tar.gz` (downloaded automatically if missing).
- **PersonaChat** (CC BY 4.0): the two `personachat_truecased_full_*.json` files, copied to `data/raw/personachat/`.

## Train and chat

```
python src/prepare_data.py     # builds the tokenizer and token files (needs about 1 GB RAM)
python src/train.py            # about an hour on a CPU; keeps the best checkpoint
python src/chat.py             # terminal chat
python src/server.py           # web UI at http://127.0.0.1:8000
```

Training writes `checkpoints/chat_gpt.pt`. If you don't want to train it yourself, you can use a checkpoint from the author, if one is included in the release.

## Limits

- It knows nothing about the world beyond its tiny training data.
- It can't reason, do multi-step problems, or stay on topic for long.
- The persona and memory features work best with short, simple statements.

## Credits and licences

The code is mine. The datasets belong to their authors: DailyDialog (Li et al., 2017), EmpatheticDialogues (Rashkin et al., 2019) and PersonaChat (Zhang et al., 2018). Check their licences before any commercial use.

Inspired by Andrej Karpathy's nanoGPT and "Let's build GPT" video.
