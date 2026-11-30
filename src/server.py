"""Local web server for the chat UI. From the project root:  python src/server.py
Then open http://127.0.0.1:8000. The model loads once; chats are saved in chats.json.
Entering an old chat restores its history into the prompt, and facts you told the bot in
other chats come back through the shared long-term memory."""
import json
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import skills
from chat import persona_prefix, pick_memories, build_prompt, with_period
from config import CHATS_PATH, MEMORY_PATH, WEB_DIR, SERVER_PORT
from generate import load_model, stream_tokens, sanitize
from memory import Memory, worth_remembering

LOCK = threading.RLock()   # one request at a time touches the model, memory and chats
SETTINGS = {"temp": 0.8, "topk": 40, "len": 80}
ID = r"([0-9a-f]{12})"
LLAMA = "http://127.0.0.1:8081"   # llama-server running Qwen


class Store:
    def __init__(self, path):
        self.path = path
        try:
            self.chats = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.chats = []

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.chats, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def get(self, cid):
        return next((c for c in self.chats if c["id"] == cid), None)

    def create(self, first):
        title = first[:38] + "\u2026" if len(first) > 38 else first
        chat = {"id": uuid.uuid4().hex[:12], "title": title, "pinned": False, "updated": time.time(), "messages": []}
        self.chats.append(chat)
        return chat

    def add(self, chat, role, text, **extra):
        chat["messages"].append({"role": role, "text": text, **extra})
        chat["updated"] = time.time()
        self.save()

    def summaries(self):
        keys = ("id", "title", "pinned", "updated")
        return sorted(({k: c[k] for k in keys} for c in self.chats), key=lambda c: -c["updated"])


def history_turns(messages):
    """(user, bot) pairs from a saved chat. Commands and unanswered messages are skipped."""
    turns, pending = [], None
    for m in messages:
        if m.get("kind") == "command":
            pending = None
        elif m["role"] == "user":
            pending = m["text"]
        elif pending is not None:
            turns.append((pending, m["text"]))
            pending = None
    return turns


def qwen_available():
    try:
        urllib.request.urlopen(LLAMA + "/health", timeout=0.5).close()
        return True
    except Exception:
        return False


def qwen_stream(history, clean, recalled):
    """Yield Qwen's answer piece by piece from the local llama-server. Yields nothing if it is down."""
    system = "You are a friendly, concise assistant running locally on the user's laptop. Answer briefly and honestly, and say when you are unsure."
    persona = memory.persona_facts()
    if persona:
        system += " Your persona: " + " ".join(persona)
    if recalled:
        system += " Things the user told you earlier: " + " ".join(t for t, _ in recalled)
    msgs = [{"role": "system", "content": system}]
    for user, bot in history[-8:]:
        msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": bot}]
    msgs.append({"role": "user", "content": clean})
    body = {"messages": msgs, "stream": True, "max_tokens": 400, "temperature": SETTINGS["temp"],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(LLAMA + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except urllib.error.URLError:
        return
    with resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if line.startswith("data:") and not line.endswith("[DONE]"):
                text = json.loads(line[5:])["choices"][0].get("delta", {}).get("content") or ""
                if text:
                    yield text


def run_command(text):
    parts = text.split(maxsplit=1)
    cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
    try:
        if cmd in ("/persona", "/remember"):
            fact, _ = sanitize(arg)
            if cmd == "/persona":
                if fact:
                    memory.add(with_period(fact), kind="persona")
                    return f"Persona trait saved: {with_period(fact)}"
                facts = memory.persona_facts()
                return "Persona: " + (" ".join(facts) if facts else "none yet. Try /persona I love hiking.")
            if not fact:
                return "Usage: /remember My name is Sam."
            memory.add(fact, pinned=True)
            return f"Saved: {fact}"
        if cmd == "/memory":
            rows = [f"{i}. {'P' if e['kind'] == 'persona' else '*' if e.get('pinned') else ' '} {e['text']}"
                    for i, e in enumerate(memory.entries, 1)]
            return "\n".join(rows) or "Nothing saved yet."
        if cmd == "/forget":
            return f"Removed {memory.forget(arg)} note(s)."
        if cmd == "/wiki":
            return skills.wiki_summary(arg)
        if cmd in ("/temp", "/topk", "/len"):
            key = cmd[1:]
            SETTINGS[key] = float(arg) if key == "temp" else int(arg)
            return f"{key} = {SETTINGS[key]}"
    except (ValueError, IndexError):
        return "That command needs a valid number or text."
    return "Commands: /persona, /remember, /memory, /forget, /wiki, /temp, /topk, /len"


def respond(chat, text, emit, engine="tiny"):
    history = history_turns(chat["messages"])
    is_cmd = text.startswith("/")
    STORE.add(chat, "user", text, kind="command" if is_cmd else "chat")
    emit({"type": "meta", "chat_id": chat["id"], "title": chat["title"]})

    if is_cmd:
        reply = run_command(text)
        STORE.add(chat, "bot", reply, kind="command")
        return emit({"type": "token", "text": reply})

    clean, _ = sanitize(text)
    if not clean:
        return emit({"type": "notice", "text": "I can only read plain English text."})
    hit = skills.answer(clean, memory.fact_texts())
    if hit:
        name, reply = hit
        STORE.add(chat, "bot", reply, skill=name)
        emit({"type": "skill", "name": name})
        return emit({"type": "token", "text": reply})

    recalled = pick_memories(tokenizer, memory, clean, None, {u.lower() for u, _ in history[-6:]})
    for note, _ in recalled:
        emit({"type": "memory", "text": note})
    if engine == "qwen":
        reply = ""
        try:
            for piece in qwen_stream(history, clean, recalled):
                if not reply:
                    piece = piece.lstrip()
                    if not piece:
                        continue
                reply += piece
                emit({"type": "token", "text": piece})
        finally:
            if reply.strip():
                STORE.add(chat, "bot", reply.strip(), engine="qwen")
        if not reply.strip():
            return emit({"type": "notice", "text": "Qwen didn't answer. Is llama-server running on port 8081? (or pick Mini-GPT)"})
        if worth_remembering(clean):
            memory.add(clean)
        return
    prompt = build_prompt(tokenizer, persona_prefix(tokenizer, memory), recalled, history, clean)

    reply, first = "", True
    try:
        for piece in stream_tokens(model, tokenizer, prompt, SETTINGS["len"], SETTINGS["temp"], SETTINGS["topk"] or None):
            if first:
                piece = piece.lstrip()
                if not piece:
                    continue
                first = False
            reply += piece
            emit({"type": "token", "text": piece})
    finally:                      # also runs if the browser pressed Stop: keep what was said
        if reply.strip():
            STORE.add(chat, "bot", reply.strip())
    if not reply.strip():
        return emit({"type": "notice", "text": "The model stayed silent. Try again."})
    if worth_remembering(clean):
        memory.add(clean)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 20000:
            return None
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return None

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, (WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/chats":
            return self._send(200, STORE.summaries())
        if path == "/api/status":
            return self._send(200, {"params": PARAMS, "qwen": qwen_available()})
        m = re.fullmatch(f"/api/chats/{ID}", path)
        chat = STORE.get(m[1]) if m else None
        self._send(200, chat) if chat else self._send(404, {"error": "not found"})

    def do_DELETE(self):
        m = re.fullmatch(f"/api/chats/{ID}", urlparse(self.path).path)
        with LOCK:
            chat = STORE.get(m[1]) if m else None
            if chat:
                STORE.chats.remove(chat)
                STORE.save()
        self._send(200 if chat else 404, {"ok": bool(chat)})

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._body()
        if body is None:
            return self._send(400, {"error": "bad request"})
        m = re.fullmatch(f"/api/chats/{ID}/pin", path)
        if m:
            with LOCK:
                chat = STORE.get(m[1])
                if chat:
                    chat["pinned"] = bool(body.get("pinned"))
                    STORE.save()
            return self._send(200 if chat else 404, {"ok": bool(chat)})
        if path == "/api/chat":
            return self._chat(body)
        self._send(404, {"error": "not found"})

    def _chat(self, body):
        text = str(body.get("text", "")).strip()[:500]
        if not text:
            return self._send(400, {"error": "empty message"})
        with LOCK:
            cid = body.get("chat_id")
            chat = STORE.get(cid) if cid else STORE.create(text)
            if chat is None:
                return self._send(404, {"error": "chat not found"})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def emit(obj):
                self.wfile.write((json.dumps(obj) + "\n").encode())
                self.wfile.flush()

            try:
                respond(chat, text, emit, body.get("engine"))
                emit({"type": "done"})
            except OSError:        # browser closed or pressed Stop
                pass


def main():
    global model, tokenizer, memory, STORE, PARAMS
    model, tokenizer = load_model()
    PARAMS = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    memory, STORE = Memory(MEMORY_PATH), Store(CHATS_PATH)
    server = ThreadingHTTPServer(("127.0.0.1", SERVER_PORT), Handler)
    print(f"Mini-GPT is ready: http://127.0.0.1:{SERVER_PORT}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nbye!")


if __name__ == "__main__":
    main()
