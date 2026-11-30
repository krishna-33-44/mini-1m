"""Two tokenizers.
CharTokenizer: phase 1 (one ID per letter). Kept for reference.
BPETokenizer:  phase 2 (common letter groups become single tokens)."""
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from config import USER_TOKEN, BOT_TOKEN, END_TOKEN, PERSONA_TOKEN

SPECIAL_TOKENS = [USER_TOKEN, BOT_TOKEN, END_TOKEN, PERSONA_TOKEN]


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


class BPETokenizer:
    """Byte-pair encoding. Training starts from single bytes and repeatedly merges the
    most frequent neighbouring pair into a new token, until the vocab is full.
    So ' the' becomes one token, while rare words split into pieces."""

    def __init__(self, tok):
        self.tok = tok
        self.user_id = tok.token_to_id(USER_TOKEN)
        self.bot_id = tok.token_to_id(BOT_TOKEN)
        self.end_id = tok.token_to_id(END_TOKEN)
        self.persona_id = tok.token_to_id(PERSONA_TOKEN)

    @classmethod
    def train(cls, texts, vocab_size):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes, so nothing is "unknown"
            show_progress=True,
        )
        tok.train_from_iterator(texts, trainer)
        return cls(tok)

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(path)))

    @classmethod
    def from_str(cls, s):
        return cls(Tokenizer.from_str(s))

    def save(self, path):
        self.tok.save(str(path))

    def to_str(self):
        return self.tok.to_str()

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()

    def encode(self, text):
        return self.tok.encode(text).ids

    def encode_many(self, texts):
        return [e.ids for e in self.tok.encode_batch(texts)]

    def decode(self, ids):
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)
