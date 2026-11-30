"""All settings live here. Change a number here and every other file follows."""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DIALOG_ZIP = RAW_DIR / "ijcnlp_dailydialog.zip"
EMP_TGZ = RAW_DIR / "empatheticdialogues.tar.gz"
PERSONA_DIR = RAW_DIR / "personachat"          # put the PersonaChat .json files here
TOKENIZER_PATH = PROCESSED_DIR / "bpe_tokenizer.json"
TRAIN_BIN = PROCESSED_DIR / "train.bin"
VAL_BIN = PROCESSED_DIR / "val.bin"
TRAIN_ROLES_BIN = PROCESSED_DIR / "train_roles.bin"   # who "owns" each token (see prepare_data.py)
VAL_ROLES_BIN = PROCESSED_DIR / "val_roles.bin"
CKPT_DIR = ROOT / "checkpoints"
MEMORY_PATH = ROOT / "memory.json"      # long-term memory, kept between chats
CHATS_PATH = ROOT / "chats.json"        # saved web chats
WEB_DIR = ROOT / "web"
SERVER_PORT = 8000
CKPT_PATH = CKPT_DIR / "chat_gpt.pt"

# ---- Chat format: <|persona|> facts<|user|> hi<|bot|> hello<|user|> ...<|end|> ----
PERSONA_TOKEN = "<|persona|>"
USER_TOKEN = "<|user|>"
BOT_TOKEN = "<|bot|>"
END_TOKEN = "<|end|>"
FORMAT_VERSION = 2     # bump when the data format or architecture changes, so old checkpoints are refused

# ---- Data ----
USE_PERSONACHAT = True # add PersonaChat if its files are in data/raw/personachat (skipped if missing)
USE_EMPATHETIC = True  # add EmpatheticDialogues (28 MB download, once). False = DailyDialog only
VOCAB_SIZE = 4096      # BPE tokens (GPT-2 uses 50,257, far too big for our tiny model)
VAL_SPLIT = 0.05       # 5% of dialogues held out for validation
PERSONA_PROB = 0.85    # share of PersonaChat dialogues that keep their persona prefix
BLOCK_SIZE = 256       # short-term memory: how many TOKENS the model sees (about 900 characters)
BATCH_SIZE = 8         # sequences per step (half the batch, twice the length = same speed)

# ---- Model (mini GPT, about 1.4M parameters since input/output embeddings are shared) ----
N_EMBD = 128           # size of each token's vector
N_HEAD = 4             # attention heads (N_EMBD must divide evenly by this)
N_LAYER = 4            # number of transformer blocks stacked
DROPOUT = 0.1          # randomly drops connections to reduce overfitting

# ---- Training ----
MAX_ITERS = 8000       # total training steps
EVAL_INTERVAL = 250    # print loss every N steps
EVAL_ITERS = 100       # batches averaged when measuring loss
LEARNING_RATE = 1e-3   # peak learning rate
WARMUP_ITERS = 200     # learning rate climbs from ~0 to the peak over this many steps
MIN_LR_RATIO = 0.1     # then glides down (cosine) to 10% of the peak by the last step
WEIGHT_DECAY = 0.1     # gentle pull on weights toward zero, reduces overfitting
USER_LOSS_WEIGHT = 0.3 # how much the user's words count in the loss (bot replies count 1.0).
                       # 1.0 = treat everything equally, 0.0 = learn only from bot replies

# ---- Chat ----
MAX_PERSONA_FACTS = 5  # how many /persona facts go into the prompt

# ---- Misc ----
SEED = 1337
DEVICE = "cpu"         # your IdeaPad has no NVIDIA GPU
