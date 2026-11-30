"""Long-term memory: remembers what you tell the bot, even after you close the chat.

It is NOT inside the neural network. It's a small notebook (memory.json) with two kinds of notes:
  fact     things about YOU ("My name is Sam."). Each turn we search for notes that share words with
           your message, and chat.py slips them into the prompt as earlier turns.
  persona  things about the BOT ("I love hiking."). These always go at the very start of the
           prompt, in the format PersonaChat taught the model, so it speaks as that character."""
import json
import math
import re
import time

MEMORY_REPLY = "I see."   # the bot line shown after a recalled note (a common line in the training data)
MAX_ENTRIES = 300
STOPWORDS = set(
    "a an the and or but if so to of in on at for with is are was were be been am do does did "
    "i me my you your it its this that these those he she we they them what when where who how "
    "why not no yes can could would should will just very".split()
)
NOT_FACT_STARTERS = {
    "what", "how", "why", "who", "when", "where", "do", "does", "did", "is", "are", "can",
    "could", "would", "will", "tell", "show", "give", "let", "please", "explain", "say",
}
SELF_WORDS = {"i", "im", "ive", "we"}
MY_THING_IS = re.compile(r"\bmy\s+[a-z ]{1,25}?\s(?:is|are|was|were)\b")


def worth_remembering(text):
    """True for statements about the user ('I have two cats', 'My name is Sam'), False for
    questions, requests ('tell me about...'), greetings and short replies."""
    low = text.lower().replace("\u2019", "'")
    tokens = re.findall(r"[a-z']+", low)
    if low.strip().endswith("?") or len(tokens) < 4 or tokens[0] in NOT_FACT_STARTERS:
        return False
    return bool(SELF_WORDS & {t.replace("'", "") for t in tokens}) or bool(MY_THING_IS.search(low))


def words(text):
    """Meaningful lowercase words, e.g. 'My name is Sam.' -> {'name', 'sam'}."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOPWORDS}


class Memory:
    def __init__(self, path):
        self.path = path
        self.entries = self._load()   # each: {"text", "pinned", "kind": "fact"|"persona", "t"}

    def _load(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            entries = [e for e in data if isinstance(e, dict) and "text" in e]
        except (OSError, ValueError):
            return []
        for e in entries:
            e.setdefault("kind", "fact")   # notes saved by older versions
        return entries

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=2), encoding="utf-8")

    def add(self, text, pinned=False, kind="fact"):
        text = " ".join(text.split())
        if not text:
            return
        for e in self.entries:                       # same note again: just refresh it
            if e["text"].lower() == text.lower() and e["kind"] == kind:
                e["t"] = time.time()
                e["pinned"] = bool(e.get("pinned")) or pinned
                self._save()
                return
        self.entries.append({"text": text, "pinned": pinned or kind == "persona", "kind": kind, "t": time.time()})
        while len(self.entries) > MAX_ENTRIES:       # full: forget the oldest unpinned note
            unpinned = [e for e in self.entries if not e.get("pinned")]
            if not unpinned:
                break
            self.entries.remove(min(unpinned, key=lambda e: e["t"]))
        self._save()

    def persona_facts(self):
        """The bot's persona notes, oldest first."""
        return [e["text"] for e in sorted(self.entries, key=lambda e: e["t"]) if e["kind"] == "persona"]

    def fact_texts(self):
        return [e["text"] for e in self.entries if e["kind"] == "fact"]

    def retrieve(self, query, k=2, before=None):
        """Best-matching fact notes, scored by shared words (rare words count more).
        `before`: ignore unpinned notes newer than this time, since those are from the
        current chat and are already visible in the context."""
        q = words(query)
        if not q:
            return []
        facts = [e for e in self.entries if e["kind"] == "fact"]
        n = len(facts)
        df = {}
        for e in facts:
            for w in words(e["text"]):
                df[w] = df.get(w, 0) + 1
        scored = []
        for e in facts:
            if before is not None and not e.get("pinned") and e["t"] >= before:
                continue
            shared = q & words(e["text"])
            if not shared:
                continue
            score = sum(math.log(1 + n / df[w]) for w in shared)
            if e.get("pinned"):
                score *= 1.5                          # things you pinned win ties
            scored.append((score, e["t"], e["text"]))
        scored.sort(reverse=True)
        return [text for _, _, text in scored[:k]]

    def forget(self, which):
        """which = 'all' or a 1-based number from /memory. Returns how many were removed."""
        if which == "all":
            n = len(self.entries)
            self.entries = []
        else:
            idx = int(which) - 1
            if idx < 0 or idx >= len(self.entries):
                raise IndexError
            del self.entries[idx]
            n = 1
        self._save()
        return n
