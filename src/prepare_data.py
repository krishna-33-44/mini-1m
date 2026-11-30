"""Phase 2, step 1. Run from the project root:  python src/prepare_data.py

Builds the chat dataset from:
  1. DailyDialog         everyday conversations (CC BY-NC-SA)
  2. EmpatheticDialogues someone shares a feeling, a friend replies (CC BY-NC, 28 MB download, once)
  3. PersonaChat         casual get-to-know-you chat (CC BY 4.0, from the .json files you copy in)
Downloads are skipped if the file is already in data/raw/, so re-runs cost no data.

Each dialogue becomes:   <|persona|> facts<|user|> hi<|bot|> hello<|user|> ...<|end|>
(the persona part exists only for PersonaChat dialogues)
Alongside the tokens we save a "role" for every token, so training can care more about
the bot's replies than the user's words:  0 = markers/persona, 1 = user text, 2 = bot reply."""
import csv
import io
import json
import random
import re
import shutil
import tarfile
import urllib.request
import zipfile

import numpy as np

from config import (
    RAW_DIR, PROCESSED_DIR, DIALOG_ZIP, EMP_TGZ, PERSONA_DIR, USE_PERSONACHAT, USE_EMPATHETIC,
    TOKENIZER_PATH, TRAIN_BIN, VAL_BIN, TRAIN_ROLES_BIN, VAL_ROLES_BIN,
    USER_TOKEN, BOT_TOKEN, END_TOKEN, PERSONA_TOKEN, VOCAB_SIZE, VAL_SPLIT, SEED, PERSONA_PROB,
)
from tokenizer import BPETokenizer

DD_URL = "http://yanran.li/files/ijcnlp_dailydialog.zip"
EMP_URL = "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz"
TEXT_FILE = RAW_DIR / "dialogues_text.txt"   # DailyDialog's text file, if you have it loose
EMP_FILES = ("train.csv", "valid.csv", "test.csv")


# ---------------------------------------------------------------- loading
def fetch(url, dest):
    """Download once. Skipped if the file already exists."""
    if dest.exists():
        print(f"found {dest.name}, skipping download")
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} ...")
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                print(f"  {total / 1e6:.0f} MB", end="\r", flush=True)
        part.replace(dest)
        print()
    except Exception as e:
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"Download failed: {e}\n"
            f"Download it manually from:\n  {url}\n"
            f"and put the file at:\n  {dest}\nthen run this script again."
        )


def load_dailydialog():
    if TEXT_FILE.exists():
        lines = TEXT_FILE.read_text(encoding="utf-8").splitlines()
    else:
        fetch(DD_URL, DIALOG_ZIP)
        if not zipfile.is_zipfile(DIALOG_ZIP):
            DIALOG_ZIP.unlink(missing_ok=True)
            raise SystemExit("The DailyDialog file isn't a zip. Download it manually (see URL in prepare_data.py).")
        lines = []
        with zipfile.ZipFile(DIALOG_ZIP) as z:
            names = [n for n in z.namelist()
                     if n.endswith("dialogues_text.txt") and "__MACOSX" not in n]
            if names:
                lines = z.read(names[0]).decode("utf-8").splitlines()
            else:   # data may be inside nested train/validation/test zips
                for n in z.namelist():
                    if n.endswith(".zip"):
                        inner = zipfile.ZipFile(io.BytesIO(z.read(n)))
                        for m in inner.namelist():
                            if re.search(r"dialogues_(train|validation|test)\.txt$", m):
                                lines += inner.read(m).decode("utf-8").splitlines()
        if not lines:
            raise SystemExit("Couldn't find the dialogue text inside the DailyDialog zip.")
    return [{"utts": [u for u in line.split("__eou__") if u.strip()], "persona": []} for line in lines]


def _read_emp_csv(text, convs):
    """Rows: conv_id, utterance_idx, ..., utterance (col 5). Commas inside text are '_comma_'."""
    for row in csv.reader(text):
        if len(row) < 6 or row[0] == "conv_id":
            continue
        try:
            idx = int(row[1])
        except ValueError:
            continue
        convs.setdefault(row[0], []).append((idx, row[5].replace("_comma_", ",")))


def load_empathetic():
    """EmpatheticDialogues. Works with whichever form you have in data/raw/:
      - a folder  data/raw/empatheticdialogues/  containing train.csv, valid.csv, test.csv
      - an archive named empatheticdialogues*.tar.gz / .tgz / .zip
      - nothing: it downloads the 28 MB archive for you."""
    convs = {}
    folder = RAW_DIR / "empatheticdialogues"
    csvs = [p for p in folder.rglob("*.csv") if p.name in EMP_FILES] if folder.exists() else []

    if csvs:
        print(f"EmpatheticDialogues: reading {len(csvs)} csv file(s) from {folder.name}/")
        for p in csvs:
            with open(p, encoding="utf-8", errors="replace", newline="") as f:
                _read_emp_csv(f, convs)
    else:
        archives = sorted(
            set(RAW_DIR.glob("empatheticdialogues*.tar.gz"))
            | set(RAW_DIR.glob("empatheticdialogues*.tgz"))
            | set(RAW_DIR.glob("empatheticdialogues*.zip"))
        )
        if not archives:
            fetch(EMP_URL, EMP_TGZ)
            archives = [EMP_TGZ]
        arch = archives[0]
        print(f"EmpatheticDialogues: reading {arch.name}")
        if arch.suffix == ".zip":
            with zipfile.ZipFile(arch) as z:
                for n in z.namelist():
                    if n.rsplit("/", 1)[-1] in EMP_FILES:
                        with z.open(n) as f:
                            _read_emp_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace", newline=""), convs)
        else:
            with tarfile.open(arch, "r:*") as tar:    # r:* handles .gz and plain .tar
                for m in tar.getmembers():
                    if m.name.rsplit("/", 1)[-1] in EMP_FILES:
                        text = io.TextIOWrapper(tar.extractfile(m), encoding="utf-8", errors="replace", newline="")
                        _read_emp_csv(text, convs)

    if not convs:
        raise SystemExit(
            "Couldn't find train.csv / valid.csv / test.csv in the EmpatheticDialogues data.\n"
            "Put the .tar.gz (or the extracted csv files in data/raw/empatheticdialogues/) and try again."
        )
    return [{"utts": [u for _, u in sorted(c)], "persona": []} for c in convs.values()]


def load_personachat():
    """PersonaChat (true-cased) from the .json files in data/raw/personachat/.
    Each conversation has many 'utterances' (one per turn). The LAST one holds the whole
    history so far, and its last candidate is the true final reply. The conversation's
    'personality' belongs to the speaker giving those replies, i.e. our bot."""
    files = sorted(f for f in PERSONA_DIR.glob("*.json") if "sample" not in f.name)
    if not files:
        print("PersonaChat: no .json files in data/raw/personachat/, skipping")
        return None
    dialogues = []
    for path in files:
        size = path.stat().st_size
        if size < 100_000:
            raise SystemExit(f"{path.name} is only {size} bytes, so it isn't the real data. Copy it again.")
        print(f"reading {path.name} ({size / 1e6:.0f} MB, needs about 1 GB of RAM) ...")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for conv in data:
            last = conv["utterances"][-1]
            dialogues.append({
                "utts": list(last["history"]) + [last["candidates"][-1]],
                "persona": list(conv.get("personality", [])),
            })
        del data   # free the memory
    return dialogues


# ---------------------------------------------------------------- cleaning
def clean(s):
    """DailyDialog is tokenized with spaces: "I ' m fine ." -> "I'm fine."."""
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"(\w)\s+'\s*(s|m|t|re|ve|ll|d)\b", r"\1'\2", s)   # don ' t -> don't
    s = re.sub(r"\s+n't\b", "n't", s)                                # do n't -> don't
    # PersonaChat's persona lines lost their apostrophes ("I don T like"): put them back
    s = re.sub(r"\b(don|doesn|didn|isn|aren|wasn|weren|haven|hasn|hadn|won|wouldn|couldn|shouldn|can|ain)\s+t\b",
               r"\1't", s, flags=re.I)
    s = re.sub(r"\bI\s+m\b", "I'm", s, flags=re.I)
    s = re.sub(r"\b(I|you|we|they)\s+(ve|ll)\b", lambda m: f"{m.group(1)}'{m.group(2).lower()}", s, flags=re.I)
    s = re.sub(r"\b(you|we|they)\s+re\b", r"\1're", s, flags=re.I)
    s = re.sub(r"\s+([.,!?;:%])", r"\1", s)                        # hello . -> hello.
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def process(raw, rng):
    """Clean one dialogue. Returns None if it should be dropped."""
    utts = [clean(u) for u in raw["utts"]]
    if len(utts) < 2 or not all(u and u.isascii() for u in utts):
        return None
    persona = [clean(f) for f in raw.get("persona", [])]
    persona = [f for f in persona if f and f.isascii()]
    if persona and rng.random() >= PERSONA_PROB:   # sometimes train without a persona too
        persona = []
    return {"utts": utts, "persona": persona}


# ---------------------------------------------------------------- splitting
def split_by_group(dialogues, val_fraction, rng):
    """PersonaChat contains every conversation twice (once from each speaker's side), so a
    plain random split would leak the same conversation into train AND validation. We link
    dialogues that share a long identical sentence, and keep each linked group on one side."""
    parent = list(range(len(dialogues)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for i, d in enumerate(dialogues):
        for u in d["utts"]:
            if len(u) >= 40:
                j = seen.setdefault(u, i)
                if j != i:
                    parent[find(i)] = find(j)

    groups = {}
    for i in range(len(dialogues)):
        groups.setdefault(find(i), []).append(i)
    order = list(groups.values())
    rng.shuffle(order)

    target = int(len(dialogues) * val_fraction)
    train, val = [], []
    for g in order:
        side = val if (len(val) < target and len(g) <= 20) else train   # huge groups always train
        side.extend(dialogues[i] for i in g)
    linked = sum(len(g) for g in order if len(g) > 1)
    print(f"{linked:,} dialogues share sentences with another one (PersonaChat's two sides); "
          f"they are kept together in train or val")
    return train, val


# ---------------------------------------------------------------- encoding
def pieces_for(d):
    """A dialogue as (text, kind) pieces, in order."""
    out = []
    if d["persona"]:
        out += [(PERSONA_TOKEN, "mark"), (" " + " ".join(d["persona"]), "persona")]
    for i, u in enumerate(d["utts"]):
        if i % 2 == 0:
            out += [(USER_TOKEN, "mark"), (" " + u, "user")]
        else:
            out += [(BOT_TOKEN, "mark"), (" " + u, "bot")]
    out.append((END_TOKEN, "mark"))
    return out


ROLE = {"persona": 0, "user": 1, "bot": 2}


def encode_dialogues(tok, dialogues):
    """Returns (token ids, roles). A marker right after a bot reply (<|user|> or <|end|>) counts
    as part of that reply, so the model learns WHEN to stop talking."""
    pieces = [p for d in dialogues for p in pieces_for(d)]
    ids_per_piece = tok.encode_many([text for text, _ in pieces])
    ids, roles, prev = [], [], None
    for (text, kind), piece_ids in zip(pieces, ids_per_piece):
        role = (2 if prev == "bot" else 0) if kind == "mark" else ROLE[kind]
        ids.extend(piece_ids)
        roles.extend([role] * len(piece_ids))
        prev = kind
    return np.array(ids, dtype=np.uint16), np.array(roles, dtype=np.uint8)


def bpe_texts(dialogues):
    for d in dialogues:
        for u in d["utts"]:
            yield " " + u
        if d["persona"]:
            yield " " + " ".join(d["persona"])


def main():
    rng = random.Random(SEED)
    sources = {"DailyDialog": load_dailydialog()}
    if USE_EMPATHETIC:
        sources["EmpatheticDialogues"] = load_empathetic()
    if USE_PERSONACHAT:
        persona_data = load_personachat()
        if persona_data:
            sources["PersonaChat"] = persona_data

    dialogues = []
    for name, raw in sources.items():
        kept = [d for d in (process(r, rng) for r in raw) if d]
        print(f"{name}: {len(raw):,} dialogues, {len(kept):,} kept")
        dialogues += kept
    print(f"total: {len(dialogues):,} dialogues, {sum(1 for d in dialogues if d['persona']):,} with a persona")

    rng.shuffle(dialogues)
    train, val = split_by_group(dialogues, VAL_SPLIT, rng)

    print(f"training BPE tokenizer (vocab size {VOCAB_SIZE}) ...")
    tok = BPETokenizer.train(bpe_texts(train), VOCAB_SIZE)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(TOKENIZER_PATH)

    for name, subset, ids_path, roles_path in (
        ("train", train, TRAIN_BIN, TRAIN_ROLES_BIN),
        ("val", val, VAL_BIN, VAL_ROLES_BIN),
    ):
        ids, roles = encode_dialogues(tok, subset)
        ids.tofile(ids_path)
        roles.tofile(roles_path)
        chars = sum(len(u) + 1 for d in subset for u in d["utts"])
        print(f"{name}: {len(subset):,} dialogues -> {len(ids):,} tokens "
              f"({chars / len(ids):.1f} characters per token, {100 * (roles == 2).mean():.0f}% are bot-reply tokens)")

    example = next((d for d in train if d["persona"]), train[0])
    ids, roles = encode_dialogues(tok, [example])
    print("\n--- example dialogue (first 300 characters) ---")
    print(tok.decode(ids)[:300])
    print("\n--- first tokens and their roles (0=marker/persona, 1=user, 2=bot) ---")
    print([(tok.decode([i]), int(r)) for i, r in list(zip(ids, roles))[:24]])
    print(f"\nsaved tokenizer + data to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
