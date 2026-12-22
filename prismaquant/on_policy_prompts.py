"""The two prompt banks of an on-policy trace: ``calibration`` and ``held_out_eval``.

A bank is code, not data on disk: each domain holds a few templates and two
slot pools, and the bank is their product in a fixed order. The two splits
share no template, no slot phrase and no tool, so the verifier's zero-overlap
policy (``on_policy_traces.verify_disjoint``) holds by construction and is
still checked on every trace. ``prompt_pack_sha256`` hashes the raw prompts,
so a manifest binds the exact bank it was sampled from.
"""
from __future__ import annotations

from itertools import product
import json
import re

from .digests import DIRECT_ASCII_STRICT as codec

DOMAINS = ("chat", "code", "math", "tool_use", "reasoning")
SPLITS = ("calibration", "held_out_eval")
PACK_VERSION = 1
NGRAM_N = 8

# (template, first slot pool, second slot pool) per domain per split.
_TEXT = {
    "calibration": {
        "chat": [
            ("Give me a friendly explanation of how {a} works, then tell me {b}.",
             ["a heat pump", "a lighthouse", "public key encryption", "a sourdough starter", "ocean tides", "a vaccine"],
             ["which part surprised researchers", "what a child would ask next", "why people misunderstand it"]),
            ("I am new to {a}. Help me get started and mention {b}.",
             ["beekeeping", "chess openings", "home networking", "watercolor painting", "trail running", "bookbinding"],
             ["one common beginner mistake", "a cheap first purchase", "how long progress really takes"]),
        ],
        "code": [
            ("Write a Python function that {a}. Include {b}.",
             ["merges overlapping intervals", "parses an ISO date string", "finds the longest common prefix of strings",
              "flattens a nested list", "computes a rolling median", "validates balanced brackets"],
             ["a short docstring", "two doctest examples", "a note on time complexity"]),
            ("Fix the bug in this snippet and explain it: `{a}` which should {b}.",
             ["for i in range(len(xs)+1): total += xs[i]", "d = {}; d[k].append(v)", "if x = 3: print(x)",
              "def f(a=[]): a.append(1); return a", "s = 'abc'; s[0] = 'z'", "while n > 0: n += 1"],
             ["sum a list", "group values by key", "compare to three", "return a fresh list", "change a letter", "count down"]),
        ],
        "math": [
            ("A shop sells {a} for a fixed price. {b} Work out the answer and show the arithmetic.",
             ["pencils in packs of 12", "mugs in boxes of 8", "stamps in sheets of 25", "tiles in cartons of 16",
              "batteries in packs of 6", "seeds in bags of 40"],
             ["Three customers buy 5, 7 and 9 units.", "A customer buys 100 units in total.", "The shop sells 250 units in a week."]),
            ("Evaluate the expression {a} and then {b}.",
             ["17 * 23 + 9", "(48 - 15) / 3 + 4^2", "125 / 5 * 7 - 11", "2^10 - 3 * 100", "99 * 99", "(14 + 26) * (9 - 4)"],
             ["round it to the nearest ten", "state whether it is even", "give its prime factors if it is an integer"]),
        ],
        "tool_use": [
            ("{a}. Use the available tools to {b}.",
             ["I am travelling to Lisbon next week", "My flight to Osaka leaves on Friday", "I will be in Denver for a conference",
              "We are visiting Cape Town in March", "I land in Toronto tomorrow morning", "The team meets in Helsinki on Monday"],
             ["check the weather forecast", "convert 500 euros to local currency", "find three flights back home"]),
        ],
        "reasoning": [
            ("Solve this logic puzzle and show your reasoning step by step: {a} {b}",
             ["Three friends each own a different pet.", "Four houses stand in a row, each painted a different colour.",
              "Five runners finish a race with no ties.", "Three boxes hold fruit but every label is wrong."],
             ["Name the key clue first.", "State the final answer last.", "Say which step was hardest."]),
            ("Think carefully before you answer. {a} What would happen if {b}?",
             ["A bridge carries heavy trucks across a river.", "A city plants trees along every street.",
              "A school removes all bells from its day.", "A farm switches from wheat to rice."],
             ["the supports lost ten percent of their strength", "summers became two degrees hotter",
              "the water supply were cut for a month"]),
        ],
    },
    "held_out_eval": {
        "chat": [
            ("My neighbour keeps asking about {a}. What short reply should I give, and can you also cover {b}?",
             ["solar panels", "mortgage rates", "composting", "electric scooters", "sleep tracking", "vinyl records"],
             ["the biggest myth", "a fair price range", "what to read next"]),
            ("Settle a dinner table debate for us over {a}; we mostly disagree about {b}.",
             ["pineapple on pizza", "the best decade for music", "tabs versus spaces", "cats versus dogs", "morning versus night routines", "paper versus ebooks"],
             ["cost", "taste", "habit"]),
        ],
        "code": [
            ("Implement in Go a routine which {a}, and add {b} to your answer.",
             ["deduplicates a sorted slice", "reads a CSV line with quoted commas", "implements an LRU cache",
              "chunks a slice into equal parts", "retries a call with backoff", "reverses a linked list"],
             ["table driven tests", "a brief usage example", "remarks on memory use"]),
            ("Review the following C fragment `{a}` meant to {b}; list each defect.",
             ["char *p = malloc(4); strcpy(p, name);", "int a[3]; a[3] = 1;", "free(p); free(p);",
              "if (n = 0) return;", "for (;;) { buf[i++] = c; }", "return &local;"],
             ["copy a name", "set the last element", "release memory once", "exit when n is zero", "fill a buffer safely", "hand back a result"]),
        ],
        "math": [
            ("Solve for x in the equation {a}, and then {b}.",
             ["3x + 7 = 31", "5x - 12 = 2x + 9", "x/4 + 6 = 11", "2(x - 3) = 18", "x^2 - 5x + 6 = 0", "7 - 2x = 1"],
             ["check the result by substitution", "say if any other root exists", "write the answer as a fraction"]),
            ("A train covers {a} at constant speed. {b} Find the unknown quantity.",
             ["180 km in 2 hours", "450 km in 5 hours", "90 km in 45 minutes", "300 km in 3 hours and 20 minutes",
              "60 miles in 1.5 hours", "1200 m in 4 minutes"],
             ["How far does it go in 7 hours?", "What speed does it hold?", "How long for the next 100 units?"]),
        ],
        "tool_use": [
            ("{a}. Please {b} with the tools you have.",
             ["I invest in several companies", "I am cooking dinner for guests", "Our site needs a Spanish page",
              "I run a small bakery", "My study group meets tonight", "I follow the markets every morning"],
             ["look up the price of ACME", "start a twelve minute timer", "translate this greeting to Spanish"]),
        ],
        "reasoning": [
            ("Before answering, reason it through slowly. {a} {b}",
             ["A clock gains two minutes every hour.", "A tank has two pipes, one filling and one draining.",
              "A merchant mixes two grades of tea.", "A cyclist rides uphill then returns."],
             ["Show every intermediate step.", "State the final answer in one line.", "Explain which assumption matters most."]),
            ("Reflect on this scenario in depth: {a} Consider {b}.",
             ["A library offers free late returns.", "A town bans cars from its centre.",
              "A game studio ends all paid add-ons.", "A hospital shortens every shift."],
             ["the effects on behaviour", "who gains and who loses", "what to measure first"]),
        ],
    },
}

_TOOLS = {
    "calibration": [
        ("get_weather", "Return the weather forecast for a city.", {"city": "string", "days": "integer"}),
        ("convert_currency", "Convert an amount of money between two currencies.", {"amount": "number", "from": "string", "to": "string"}),
        ("search_flights", "Search flights between two airports on a date.", {"origin": "string", "destination": "string", "date": "string"}),
    ],
    "held_out_eval": [
        ("lookup_stock", "Fetch the latest quoted price of a listed company.", {"ticker": "string"}),
        ("set_timer", "Start a countdown timer for a number of minutes.", {"minutes": "integer", "label": "string"}),
        ("translate_text", "Translate a short phrase into a target language.", {"text": "string", "target": "string"}),
    ],
}

_TEMPLATE_KWARGS = {"reasoning": {"enable_thinking": True}}


def _tool_schema(name, description, parameters):
    """One tool in the key order of the manifest that records it (``codec`` sorts keys at every level), so a
    chat template that serializes tools in input order renders the same tokens from the bank and from a manifest."""
    return json.loads(codec.text({"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in parameters.items()},
                       "required": sorted(parameters)}}}))


def prompt_bank(split: str) -> list[dict]:
    """Every prompt of one split in fixed order: ``prompt_id``, ``domain``, ``messages``, ``tools``, ``template_kwargs``."""
    if split not in SPLITS:
        raise ValueError(f"on-policy prompt bank has no split {split!r}")
    tools = [_tool_schema(*row) for row in _TOOLS[split]]
    bank = []
    for domain in DOMAINS:
        count = 0
        for template, firsts, seconds in _TEXT[split][domain]:
            for a, b in product(firsts, seconds):
                bank.append(dict(prompt_id=f"{split}/{domain}/{count:04d}", domain=domain,
                                 messages=[{"role": "user", "content": template.format(a=a, b=b)}],
                                 tools=tools if domain == "tool_use" else [],
                                 template_kwargs=dict(_TEMPLATE_KWARGS.get(domain, {}))))
                count += 1
    return bank


def prompt_pack_sha256(prompts) -> str:
    return codec.sha256(list(prompts))


def prompt_text(prompt: dict) -> str:
    """The words a reader sees: message contents plus tool names and descriptions, case-folded and whitespace-normalized."""
    parts = [m["content"] for m in prompt["messages"]]
    parts += [f"{t['function']['name']} {t['function']['description']}" for t in prompt.get("tools", [])]
    return re.sub(r"\s+", " ", " ".join(parts)).casefold().strip()


def prompt_ngrams(text: str, n: int = NGRAM_N) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
