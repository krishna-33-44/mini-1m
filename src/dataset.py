"""Loads the tokenized chat data and serves random batches (with per-token loss weights)."""
import numpy as np
import torch

from config import (
    TRAIN_BIN, VAL_BIN, TRAIN_ROLES_BIN, VAL_ROLES_BIN, TOKENIZER_PATH,
    BLOCK_SIZE, BATCH_SIZE, DEVICE, USER_LOSS_WEIGHT,
)
from tokenizer import BPETokenizer


def _load(ids_path, roles_path):
    ids = torch.from_numpy(np.fromfile(ids_path, dtype=np.uint16).astype(np.int64))
    roles = torch.from_numpy(np.fromfile(roles_path, dtype=np.uint8))
    return ids, roles


class TextDataset:
    def __init__(self):
        for p in (TOKENIZER_PATH, TRAIN_BIN, VAL_BIN, TRAIN_ROLES_BIN, VAL_ROLES_BIN):
            if not p.exists():
                raise FileNotFoundError(f"{p} not found. Run first: python src/prepare_data.py")
        self.tokenizer = BPETokenizer.load(TOKENIZER_PATH)
        self.train_data, self.train_roles = _load(TRAIN_BIN, TRAIN_ROLES_BIN)
        self.val_data, self.val_roles = _load(VAL_BIN, VAL_ROLES_BIN)
        # role 0 = markers/persona, 1 = user text, 2 = bot reply
        self.weight_of_role = torch.tensor([USER_LOSS_WEIGHT, USER_LOSS_WEIGHT, 1.0])

    def get_batch(self, split):
        """Return (x, y, w). y is x shifted by one token: the 'answer' for each position.
        w says how much each answer counts in the loss."""
        data, roles = (self.train_data, self.train_roles) if split == "train" else (self.val_data, self.val_roles)
        ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
        x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
        y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])
        r = torch.stack([roles[i + 1 : i + BLOCK_SIZE + 1] for i in ix]).long()
        w = self.weight_of_role[r]
        return x.to(DEVICE), y.to(DEVICE), w.to(DEVICE)
