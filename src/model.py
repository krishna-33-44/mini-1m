"""The architecture only: a mini GPT (decoder-only transformer)."""
import torch
import torch.nn as nn
from torch.nn import functional as F

from config import BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER, DROPOUT


class Head(nn.Module):
    """One attention head: each position looks back at earlier positions and
    decides which ones matter."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)    # "what do I contain?"
        self.query = nn.Linear(N_EMBD, head_size, bias=False)  # "what am I looking for?"
        self.value = nn.Linear(N_EMBD, head_size, bias=False)  # "what do I give if picked?"
        # Lower-triangular mask: position t may only see positions <= t (no peeking ahead)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)      # (B, T, head_size)
        q = self.query(x)    # (B, T, head_size)

        # Affinity scores: how much does each position care about each earlier one?
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5   # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)   # scores -> probabilities that sum to 1
        wei = self.dropout(wei)

        v = self.value(x)
        return wei @ v       # weighted mix of values (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Several heads in parallel, each free to learn a different pattern."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """After attention gathers info, this lets each position 'think' about it."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_EMBD, 4 * N_EMBD),
            nn.GELU(),
            nn.Linear(4 * N_EMBD, N_EMBD),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Attention + feed-forward, with residual connections and layer norm."""

    def __init__(self):
        super().__init__()
        self.sa = MultiHeadAttention(N_HEAD, N_EMBD // N_HEAD)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.ln2 = nn.LayerNorm(N_EMBD)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # the "+ x" is a residual connection
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, N_EMBD)   # what the character is
        self.position_embedding = nn.Embedding(BLOCK_SIZE, N_EMBD)  # where it sits
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)              # vector -> next-token scores
        # Weight tying: the layer that reads tokens and the layer that predicts them share
        # one table. Saves vocab*N_EMBD parameters and usually helps small models.
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, weights=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)                                   # (B, T, N_EMBD)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, N_EMBD)
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                          # (B, T, vocab)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            if weights is None:
                loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
            else:
                # weights (B, T): how much each token's mistake counts (bot replies > user text)
                per_token = F.cross_entropy(logits.view(B * T, C), targets.view(B * T), reduction="none")
                w = weights.reshape(B * T)
                loss = (per_token * w).sum() / w.sum().clamp(min=1e-8)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Predict the next character, append it, repeat.
        temperature < 1 = safer/boring, > 1 = wilder. top_k keeps only the k best choices."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]          # the model can only see BLOCK_SIZE chars
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
