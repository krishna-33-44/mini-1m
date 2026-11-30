"""Skills: jobs that plain Python does better than a 1.4M-parameter model.

chat.py asks `answer(text, facts)` before the model gets a turn. If a skill recognises the message
it replies instantly (and exactly), otherwise it returns None and the model takes over.
The patterns are deliberately strict, so normal chat is never hijacked."""
import ast
import datetime
import json
import operator
import random
import re
import urllib.error
import urllib.parse
import urllib.request


def _norm(text):
    return " ".join(text.lower().replace("\u2019", "'").split())


def _fmt(value):
    """12.0 -> '12', 3.14159265 -> '3.141593'."""
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6g}" if abs(value) >= 1e15 else f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


# ---------------------------------------------------------------- time and date
TIME_RE = re.compile(r"\b(what(?:'s| is)? the time|what time is it|current time|time now|tell me the time)\b")
DATE_RE = re.compile(r"\b(what(?:'s| is)? (?:today'?s |the )?date|what day is (?:it|today)|today'?s date|what is today)\b")


def time_skill(text, now=None):
    if TIME_RE.search(_norm(text)):
        now = now or datetime.datetime.now()
        return f"It's {now.hour % 12 or 12}:{now.minute:02d} {'AM' if now.hour < 12 else 'PM'}."
    return None


def date_skill(text, now=None):
    if DATE_RE.search(_norm(text)):
        now = now or datetime.datetime.now()
        return f"Today is {now:%A}, {now:%B} {now.day}, {now.year}."
    return None


# ---------------------------------------------------------------- dice and coins
def dice_skill(text):
    t = _norm(text)
    if re.search(r"\b(?:flip|toss) a coin\b", t):
        return random.choice(["Heads!", "Tails!"])
    m = re.search(r"\broll (?:a |the )?(?:dice|die)\b|\broll a d(\d{1,3})\b", t)
    if m:
        sides = int(m.group(1)) if m.group(1) else 6
        if sides >= 2:
            return f"You rolled {random.randint(1, sides)}."
    return None


# ---------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_WORD_OPS = [
    (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\b(?:times|multiplied by)\b", "*"),
    (r"\b(?:divided by|over)\b", "/"), (r"\bto the power of\b", "**"), (r"\bmod\b", "%"), (r"\bx\b", "*"),
]
_LEAD = re.compile(r"^(?:please\s+)?(?:what(?:'s| is)|whats|calculate|compute|solve|how much is)\s+")
_PERCENT = re.compile(r"^(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)$")


def safe_eval(expr):
    """Evaluate arithmetic only: numbers and + - * / // % ** with brackets. Nothing else can run."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ValueError("too big")
            return _OPS[type(node.op)](a, b)
        raise ValueError("not allowed")
    return ev(ast.parse(expr.strip(), mode="eval"))


def math_skill(text):
    t = _norm(text).rstrip("?=! .")
    t = _LEAD.sub("", t)
    m = _PERCENT.match(t)
    if m:
        return f"{m.group(1)}% of {m.group(2)} = {_fmt(float(m.group(1)) * float(m.group(2)) / 100)}"
    for pattern, symbol in _WORD_OPS:
        t = re.sub(pattern, f" {symbol} ", t)
    t = t.replace("^", "**").replace("\u00d7", "*").replace("\u00f7", "/")
    t = " ".join(t.split())
    if not re.fullmatch(r"[\d\s+\-*/().%]+", t) or not re.search(r"\d", t):
        return None
    if not re.search(r"[+\-*/%]", t.lstrip("-+ ")):      # a lone number isn't a calculation
        return None
    try:
        return f"{t} = {_fmt(safe_eval(t))}"
    except ZeroDivisionError:
        return "I can't divide by zero."
    except (ValueError, SyntaxError, OverflowError, RecursionError):
        return None


# ---------------------------------------------------------------- unit conversion
_ALIASES = {
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "cm": "cm", "centimeter": "cm", "centimeters": "cm", "mm": "mm",
    "mi": "mi", "mile": "mi", "miles": "mi", "ft": "ft", "foot": "ft", "feet": "ft",
    "in": "in", "inch": "in", "inches": "in",
    "kg": "kg", "kilo": "kg", "kilos": "kg", "kilogram": "kg", "kilograms": "kg",
    "g": "g", "gram": "g", "grams": "g", "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l", "ml": "ml",
    "gal": "gal", "gallon": "gal", "gallons": "gal",
    "c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k",
}
_FACTORS = {   # unit -> (kind, size in the kind's base unit)
    "km": ("length", 1000.0), "m": ("length", 1.0), "cm": ("length", 0.01), "mm": ("length", 0.001),
    "mi": ("length", 1609.344), "ft": ("length", 0.3048), "in": ("length", 0.0254),
    "kg": ("mass", 1000.0), "g": ("mass", 1.0), "lb": ("mass", 453.59237), "oz": ("mass", 28.349523125),
    "l": ("volume", 1.0), "ml": ("volume", 0.001), "gal": ("volume", 3.785411784),
}
_CONVERT = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:degrees?\s+)?([a-z]+)\s+(?:to|in|into)\s+(?:degrees?\s+)?([a-z]+)\b")


def _to_celsius(v, u):
    return v if u == "c" else (v - 32) * 5 / 9 if u == "f" else v - 273.15


def _from_celsius(v, u):
    return v if u == "c" else v * 9 / 5 + 32 if u == "f" else v + 273.15


def convert_skill(text):
    m = _CONVERT.search(_norm(text))
    if not m:
        return None
    value, a, b = float(m.group(1)), _ALIASES.get(m.group(2)), _ALIASES.get(m.group(3))
    if not a or not b or a == b:
        return None
    if a in ("c", "f", "k") and b in ("c", "f", "k"):
        result = _from_celsius(_to_celsius(value, a), b)
        return f"{_fmt(value)} degrees {a.upper()} is about {result:.1f} degrees {b.upper()}."
    if a in _FACTORS and b in _FACTORS and _FACTORS[a][0] == _FACTORS[b][0]:
        result = value * _FACTORS[a][1] / _FACTORS[b][1]
        return f"{_fmt(value)} {a} is about {float(f'{result:.4g}'):g} {b}."
    return None


# ---------------------------------------------------------------- recalling what you told it
_RECALL = re.compile(r"^(?:what(?:'s| is)|whats|do you remember|remind me)\s+my\s+([a-z][a-z ]{1,28}?)(?:\s+again)?$")
_NAME_PATTERNS = [r"\bmy name is\s+(.+?)[.!]*$", r"\bcall me\s+(.+?)[.!]*$"]


def recall_skill(text, facts):
    t = _norm(text).rstrip("?!. ")
    thing = None
    m = _RECALL.match(t)
    if m:
        thing = m.group(1).strip()
    elif t in ("who am i", "do you know who i am", "do you know my name"):
        thing = "name"
    if not thing:
        return None
    patterns = list(_NAME_PATTERNS) if thing == "name" else []
    patterns.insert(0, rf"\bmy {re.escape(thing)} is\s+(.+?)[.!]*$")
    for fact in reversed(list(facts)):                  # newest first
        for pattern in patterns:
            m = re.search(pattern, " ".join(fact.split()), re.IGNORECASE)
            if m:
                return f"Your {thing} is {m.group(1)}."
    return f"I don't know your {thing} yet. You can teach me with /remember."


# ---------------------------------------------------------------- Wikipedia (only when you ask: /wiki)
def wiki_summary(topic):
    """First sentences of a Wikipedia article. Costs only a few KB of data."""
    topic = topic.strip()
    if not topic:
        return "Usage: /wiki <topic>"
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(topic.replace(" ", "_"))
    req = urllib.request.Request(url, headers={"User-Agent": "mini-llm-learning-project/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        return f"I couldn't find '{topic}' on Wikipedia." if e.code == 404 else f"Wikipedia said error {e.code}."
    except Exception:
        return "I couldn't reach Wikipedia (no internet?)."
    text = " ".join(data.get("extract", "").split())
    if not text:
        return f"Wikipedia has no summary for '{topic}'."
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:2])[:450]


# ---------------------------------------------------------------- router
def answer(text, facts=()):
    """Returns (skill name, reply) or None if no skill wants this message."""
    for name, fn in (
        ("time", time_skill), ("date", date_skill), ("dice", dice_skill),
        ("convert", convert_skill), ("math", math_skill), ("recall", lambda t: recall_skill(t, facts)),
    ):
        reply = fn(text)
        if reply:
            return name, reply
    return None
