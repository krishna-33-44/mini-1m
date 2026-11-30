"""Terminal chat with memory, a persona, and skills. Run from the project root:
    python src/chat.py

Short-term memory: the model's context window (BLOCK_SIZE tokens). Recent turns are
replayed into every prompt, and the oldest are dropped when they don't fit.
Long-term memory: memory.py. Facts you tell it are saved to memory.json, and each turn the most
relevant ones are put in the prompt as earlier turns.
Persona: /persona facts are placed at the very start of the prompt, so the bot speaks as that character.
Skills: skills.py answers time, date, maths, conversions, dice and "what is my name" exactly,
before the model is even asked."""
import time

from config import (
    BLOCK_SIZE, USER_TOKEN, BOT_TOKEN, END_TOKEN, PERSONA_TOKEN, MEMORY_PATH, MAX_PERSONA_FACTS,
)
from generate import load_model, stream_tokens, sanitize
from memory import Memory, MEMORY_REPLY, worth_remembering
import skills

RESERVE_TOKENS = 48    # room kept free for the reply inside the context window
MEMORY_BUDGET = 64     # most tokens spent on recalled memories per turn
PERSONA_BUDGET = 80    # most tokens spent on the persona

HELP = """Commands:
  /persona <fact>   give the bot a trait, e.g. /persona I love hiking. (no text = list them)
  /remember <fact>  save a fact about YOU, e.g. /remember My name is Sam.
  /memory           list everything saved (P = persona, * = pinned fact)
  /forget <n|all>   delete note n (from /memory) or everything
  /wiki <topic>     one-paragraph Wikipedia summary (needs internet, a few KB)
  /temp 0.8         creativity (low = safe and repetitive, high = wild)
  /topk 40          only pick from the top K likely tokens (0 = off)
  /len 80           max tokens per reply
  /reset            forget this conversation (saved memory stays)
  /help             show this
  /quit             exit
Skills (just type them): what time is it | what's the date | what is 12*7 | 20% of 150
  what day is december 26 | days until christmas | convert 5 km to miles
  flip a coin | roll a dice | what is my name?"""


def persona_prefix(tokenizer, memory):
    """'<|persona|> fact fact' (newest facts win if they don't all fit), or '' if none."""
    kept, used = [], 0
    for fact in reversed(memory.persona_facts()[-MAX_PERSONA_FACTS:]):
        cost = len(tokenizer.encode(" " + fact))
        if used + cost > PERSONA_BUDGET:
            break
        kept.append(fact)
        used += cost
    kept.reverse()
    return f"{PERSONA_TOKEN} " + " ".join(kept) if kept else ""


def format_turns(prefix, turns, msg):
    text = END_TOKEN + prefix   # <|end|> marks the start of a fresh conversation
    for user, bot in turns:
        text += f"{USER_TOKEN} {user}{BOT_TOKEN} {bot}"
    return text + f"{USER_TOKEN} {msg}{BOT_TOKEN}"


def pick_memories(tokenizer, memory, msg, since, exclude=()):
    """Saved notes related to this message, as (user, bot) turns, within MEMORY_BUDGET tokens."""
    chosen, used = [], 0
    for text in memory.retrieve(msg, k=5, before=since):
        if text.lower() in exclude:      # already visible in the recent turns
            continue
        cost = len(tokenizer.encode(f"{USER_TOKEN} {text}{BOT_TOKEN} {MEMORY_REPLY}"))
        if used + cost > MEMORY_BUDGET:
            break
        chosen.append((text, MEMORY_REPLY))
        used += cost
    return chosen


def build_prompt(tokenizer, prefix, memories, turns, msg):
    """Layout: <|end|> [persona] [recalled memories] [recent turns] <|user|> msg<|bot|>
    If it's too long: drop the oldest recent turns first, then recalled memories.
    The persona always stays, since training always put it at the start."""
    memories, turns = list(memories), list(turns)
    limit = BLOCK_SIZE - RESERVE_TOKENS
    while True:
        prompt = format_turns(prefix, memories + turns, msg)
        if len(tokenizer.encode(prompt)) <= limit or not (memories or turns):
            return prompt
        if turns:
            turns.pop(0)
        else:
            memories.pop()


def with_period(text):
    return text if text[-1] in ".!?" else text + "."


def main():
    model, tokenizer = load_model()
    memory = Memory(MEMORY_PATH)
    session_start = time.time()
    s = {"temp": 0.8, "topk": 40, "len": 80}
    turns = []

    n_persona = len(memory.persona_facts())
    print("Mini-GPT chat. It's tiny (about 1.4M parameters), so expect odd replies.")
    print(f"Memory: {len(memory.fact_texts())} fact note(s), {n_persona} persona trait(s).")
    print(HELP)

    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break
        if not msg:
            continue

        if msg.startswith("/"):
            parts = msg.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            try:
                if cmd in ("/quit", "/exit"):
                    print("bye!")
                    break
                elif cmd == "/help":
                    print(HELP)
                elif cmd == "/reset":
                    turns = []
                    print("(conversation cleared, saved memory kept)")
                elif cmd == "/persona":
                    fact, _ = sanitize(arg)
                    if fact:
                        memory.add(with_period(fact), kind="persona")
                        print(f"(persona trait saved: {with_period(fact)!r})")
                    else:
                        facts = memory.persona_facts()
                        print("Persona:", " ".join(facts) if facts else "(none yet, try /persona I love hiking.)")
                elif cmd == "/remember":
                    fact, _ = sanitize(arg)
                    if fact:
                        memory.add(fact, pinned=True)
                        print(f"(saved: {fact!r})")
                    else:
                        print("usage: /remember My name is Sam.")
                elif cmd == "/memory":
                    if not memory.entries:
                        print("(nothing saved yet)")
                    for i, e in enumerate(memory.entries, 1):
                        mark = "P" if e["kind"] == "persona" else "*" if e.get("pinned") else " "
                        print(f"{i:3d}. {mark} {e['text']}")
                elif cmd == "/forget":
                    print(f"(removed {memory.forget(arg)} note(s))")
                elif cmd == "/wiki":
                    print("Wiki:", skills.wiki_summary(arg))
                elif cmd == "/temp":
                    s["temp"] = float(arg)
                    print(f"(temperature = {s['temp']})")
                elif cmd == "/topk":
                    s["topk"] = int(arg)
                    print(f"(top-k = {s['topk'] or 'off'})")
                elif cmd == "/len":
                    s["len"] = int(arg)
                    print(f"(max length = {s['len']})")
                else:
                    print("unknown command, try /help")
            except (ValueError, IndexError):
                print("that command needs a valid number or text, see /help")
            continue

        clean, changed = sanitize(msg)
        if changed:
            print(f"(the model only reads plain English text, so I sent: {clean!r})")
        if not clean:
            continue

        hit = skills.answer(clean, memory.fact_texts())
        if hit:                                   # a skill handles it: exact answer, no model needed
            name, reply = hit
            print(f"Bot: {reply}   [skill: {name}]")
            turns.append((clean, reply))
            continue

        recalled = pick_memories(tokenizer, memory, clean, session_start)
        for text, _ in recalled:
            print(f"(remembering: {text!r})")
        prompt = build_prompt(tokenizer, persona_prefix(tokenizer, memory), recalled, turns, clean)

        reply = ""
        first = True
        print("Bot:", end="", flush=True)
        for piece in stream_tokens(model, tokenizer, prompt, s["len"], s["temp"], s["topk"] or None):
            if first:
                piece = piece.lstrip()   # tokens carry a leading space; tidy the first one
                if not piece:
                    continue
                piece = " " + piece
                first = False
            reply += piece
            print(piece, end="", flush=True)
        print()

        if reply.strip():
            turns.append((clean, reply.strip()))
            if worth_remembering(clean):     # facts about you, not questions or requests
                memory.add(clean)
        else:
            print("(the model stayed silent, try again or raise /temp)")


if __name__ == "__main__":
    main()
