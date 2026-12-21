#!/usr/bin/env python3
"""mk_prompts.py - the C1 structured-output benchmark prompts (lane Q4-C1, 0.2.27).

Seven kinds x two prompt sizes (about 1K and 8K tokens), all greedy, one request at a time:

  toolcall   a tool call with a JSON schema (Qwen <tool_call> format)
  extract    extraction of a document into a JSON schema (copy-heavy)
  array      a JSON array of records (the 200-record case, capped by max_new)
  table      copy a numeric table from the prompt into JSON (copy-heavy numbers)
  count      count 1..N
  csv        a CSV of freshly computed numbers (the hard case)
  free       one free-text control

Usage:  mk_prompts.py OUT_DIR [--tokenizer tokenizer.json]
With a tokenizer (the pack's tokenizer.json) the prompt is sized to the target token count (+-3 %); without it the size is
estimated at 3.4 characters a token.  The prompts are written once and committed; the sizes in manifest.json are those of
the tokenizer that was given.  Everything is seeded: the same arguments give the same files.
"""
import argparse
import json
import os
import random

SEED = 20261204
SIZES = {"1k": 1024, "8k": 8192}

SYL = ["al", "an", "ar", "be", "bo", "ca", "da", "el", "en", "fa", "ga", "ha", "il", "jo", "ka", "la", "ma", "na", "or", "pa", "ra", "sa", "ta", "ul", "va", "wen", "xi", "yo", "za", "ber", "lin", "mer", "son", "ton"]
CITIES = ["Oslo", "Lyon", "Porto", "Graz", "Turin", "Kyoto", "Austin", "Denver", "Quito", "Lima", "Hanoi", "Cork", "Tartu", "Split", "Plovdiv", "Gdansk", "Brno", "Bergen", "Malmo", "Seville", "Leeds", "Ghent", "Basel", "Nantes", "Cardiff", "Perth", "Tucson", "Boise", "Fresno", "Tulsa"]
PLANS = ["free", "pro", "team", "enterprise"]
STATUS = ["shipped", "pending", "delivered", "cancelled", "returned"]
WORDS = ("the committee reviewed quarterly figures and agreed that the northern region needs another round of audits before the budget is signed "
         "several members raised concerns about vendor lead times while others pointed to the improved delivery record of the last two months "
         "the notes below were collected by the secretary and are kept for reference only they do not change any decision taken earlier "
         "a short summary of open items follows each section and the owners are named in brackets where they were known at the time").split()


class Sizer:
    def __init__(self, tok_path):
        self.tok = None
        if tok_path:
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(tok_path)

    def n(self, text):
        if self.tok is not None:
            return len(self.tok.encode(text).ids)
        return int(len(text) / 3.4) + 1


def name(r):
    return (r.choice(SYL) + r.choice(SYL)).capitalize() + " " + (r.choice(SYL) + r.choice(SYL) + r.choice(["son", "er", "man", "ez", "ini"])).capitalize()


def email(nm, r):
    a, b = nm.lower().split(" ")
    return "%s.%s@%s" % (a, b, r.choice(["example.com", "mail.test", "corp.example", "inbox.test"]))


def filler(r, n_words):
    out, line = [], []
    for _ in range(n_words):
        line.append(r.choice(WORDS))
        if len(line) >= r.randint(14, 24):
            out.append(" ".join(line).capitalize() + ".")
            line = []
    if line:
        out.append(" ".join(line).capitalize() + ".")
    return "\n".join(out)


def fit(sz, target, build, lo=1, hi=4000):
    """the largest n in [lo, hi] with size(build(n)) <= target * 1.0 (bisection); build(n) returns the whole prompt text."""
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if sz.n(build(mid)) <= target:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def pad_text(sz, target, rest_text, seed):
    """filler (about `target` tokens in all, with rest_text) to put in front of a short task."""
    r = random.Random(seed)
    base = filler(r, 14000)
    def build(k):
        return base[:k] + rest_text
    k = fit(sz, target, build, 0, len(base))
    cut = base[:k].rsplit(".", 1)[0] + "." if k > 0 else ""
    return cut


# ----------------------------------------------------------------------------------------------------------------------- kinds
TRIP_SCHEMA = {
    "type": "object",
    "properties": {
        "origin": {"type": "string"}, "destination": {"type": "string"},
        "depart_date": {"type": "string"}, "return_date": {"type": "string"},
        "cabin": {"type": "string", "enum": ["economy", "premium", "business", "first"]},
        "passengers": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"}, "seat": {"type": "string", "enum": ["window", "aisle", "any"]}},
            "required": ["name", "age", "seat"]}},
        "flexible_dates": {"type": "boolean"}, "notes": {"type": "string"}},
    "required": ["origin", "destination", "depart_date", "return_date", "cabin", "passengers", "flexible_dates", "notes"]}


def other_tool(i, r):
    nm = "%s_%s" % (r.choice(["get", "list", "update", "cancel", "find", "create", "export"]), r.choice(["invoice", "ticket", "booking", "report", "account", "refund", "shipment", "contact"]) + str(i))
    props = {"id": {"type": "string", "description": "record id"}, "limit": {"type": "integer", "description": "max rows"}, "status": {"type": "string", "enum": r.sample(STATUS, 3)}}
    return {"type": "function", "function": {"name": nm, "description": "Tool %d: %s the matching records and return them as a list. " % (i, nm.split("_")[0]) + filler(r, 12), "parameters": {"type": "object", "properties": props, "required": ["id"]}}}


def make_toolcall(sz, target, r):
    trip = {"type": "function", "function": {"name": "book_trip", "description": "Book a round trip for one or more passengers.", "parameters": TRIP_SCHEMA}}
    pas = [(name(r), r.randint(6, 70), r.choice(["window", "aisle", "any"])) for _ in range(3)]
    req = ("Please book us a round trip from %s to %s, leaving on 2027-03-%02d and coming back on 2027-04-%02d, cabin premium. Passengers: %s. "
           "Dates are not flexible. Note for the airline: %s." % (
               r.choice(CITIES), r.choice(CITIES), r.randint(1, 28), r.randint(1, 28),
               "; ".join("%s, age %d, seat %s" % p for p in pas), "traveling with a small musical instrument, please keep the overhead bin near the seats free"))
    def build(n):
        tools = [trip] + [other_tool(i, random.Random(SEED + i)) for i in range(n)]
        hist = ""
        return json.dumps(tools) + hist + req
    n = fit(sz, target - 60, build, 0, 400)
    tools = [trip] + [other_tool(i, random.Random(SEED + i)) for i in range(n)]
    tools = tools[:1] + tools[1:]
    msgs = [{"role": "system", "content": "You are a booking assistant. Call a tool when the request needs one."}, {"role": "user", "content": req}]
    return {"messages": msgs, "tools": tools, "schema": TRIP_SCHEMA, "schema_root": "arguments", "max_new": 320,
            "note": "expected: <tool_call>{\"name\": \"book_trip\", \"arguments\": {...}}</tool_call>; %d other tools pad the prompt" % n}


ORDER_SCHEMA = {
    "type": "object", "properties": {"orders": {"type": "array", "items": {"type": "object", "properties": {
        "order_id": {"type": "string"}, "customer": {"type": "string"}, "email": {"type": "string"}, "city": {"type": "string"},
        "status": {"type": "string", "enum": STATUS}, "total": {"type": "number"},
        "items": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}, "price": {"type": "number"}}, "required": ["sku", "qty", "price"]}}},
        "required": ["order_id", "customer", "email", "city", "status", "total", "items"]}}}, "required": ["orders"]}


def order_doc(n, r):
    paras = []
    for i in range(n):
        nm = name(r)
        items = [("SKU-%04d" % r.randint(1, 9999), r.randint(1, 9), round(r.uniform(2, 240), 2)) for _ in range(r.randint(1, 3))]
        total = round(sum(q * p for _, q, p in items), 2)
        paras.append("Order %s was placed by %s (%s) from %s. Status: %s. Lines: %s. Total charged: %.2f." % (
            "ORD-%06d" % (100000 + i * 7 + r.randint(0, 6)), nm, email(nm, r), r.choice(CITIES), r.choice(STATUS),
            "; ".join("%s x%d at %.2f" % it for it in items), total))
    return "\n\n".join(paras)


def make_extract(sz, target, r):
    head = "Extract every order from the document below into JSON that follows the schema. Output only the JSON.\n\nSchema:\n" + json.dumps(ORDER_SCHEMA) + "\n\nDocument:\n"
    n = fit(sz, target, lambda k: head + order_doc(k, random.Random(SEED + 11)), 1, 400)
    doc = order_doc(n, random.Random(SEED + 11))
    return {"messages": [{"role": "user", "content": head + doc}], "schema": ORDER_SCHEMA, "max_new": 2048, "note": "%d orders in the document" % n}


REC_SCHEMA = {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "integer"}, "name": {"type": "string"}, "email": {"type": "string"}, "city": {"type": "string"},
    "plan": {"type": "string", "enum": PLANS}, "active": {"type": "boolean"}, "score": {"type": "number"}}, "required": ["id", "name", "email", "city", "plan", "active", "score"]}}


def make_array(sz, target, r):
    task = ("Generate a JSON array of 200 records for a demo user table. Each record has: id (1 to 200 in order), name, email, city, plan (one of %s), active (true or false) and score (a number with one decimal, 0.0 to 10.0). "
            "Use the names and cities from the reference lists above where they are given. Output only the JSON array." % ", ".join(PLANS))
    def build(k):
        rr = random.Random(SEED + 21)
        return "Reference names: " + ", ".join(name(rr) for _ in range(k)) + "\nReference cities: " + ", ".join(CITIES) + "\n\n" + task
    k = fit(sz, target, build, 5, 3000)
    rr = random.Random(SEED + 21)
    text = "Reference names: " + ", ".join(name(rr) for _ in range(k)) + "\nReference cities: " + ", ".join(CITIES) + "\n\n" + task
    return {"messages": [{"role": "user", "content": text}], "schema": REC_SCHEMA, "max_new": 2048, "note": "200 records asked, cut by max_new"}


def table_text(n, r):
    lines = ["id,qty,price,weight_kg,lat,lon"]
    for i in range(n):
        lines.append("%d,%d,%.2f,%.1f,%.4f,%.4f" % (1000 + i, r.randint(1, 500), r.uniform(0.5, 999), r.uniform(0.1, 80), r.uniform(-60, 70), r.uniform(-120, 140)))
    return "\n".join(lines)


TABLE_SCHEMA = {"type": "array", "items": {"type": "object", "properties": {k: {"type": "number"} for k in ["id", "qty", "price", "weight_kg", "lat", "lon"]}, "required": ["id", "qty", "price", "weight_kg", "lat", "lon"]}}


def make_table(sz, target, r):
    head = "Convert this CSV table into a JSON array of objects, one object per row, with the same numbers exactly as written. Output only the JSON.\n\n"
    n = fit(sz, target, lambda k: head + table_text(k, random.Random(SEED + 31)), 2, 2000)
    return {"messages": [{"role": "user", "content": head + table_text(n, random.Random(SEED + 31))}], "schema": TABLE_SCHEMA, "max_new": 2048, "note": "%d rows" % n}


def make_padded(sz, target, task, seed, schema=None, max_new=1024, note=""):
    rest = "\n\n---\n" + task
    pad = pad_text(sz, target - 40, rest, seed)
    text = (("Background notes (not needed for the task below):\n" + pad) if pad else "") + rest
    return {"messages": [{"role": "user", "content": text}], "schema": schema, "max_new": max_new, "note": note}


def make_count(sz, target, r):
    return make_padded(sz, target, "Ignore the notes. Print the whole numbers from 1 to 600 in order, separated by commas and one space, and nothing else.", SEED + 41, None, 1024, "1..600")


def make_csv(sz, target, r):
    return make_padded(sz, target, "Ignore the notes. Output a CSV (with header n,square,cube,fib_mod_997) with one line for every n from 1 to 120, where square = n*n, cube = n*n*n and fib_mod_997 = the n-th Fibonacci number (fib(1)=fib(2)=1) modulo 997. Output only the CSV.", SEED + 51, None, 1024, "freshly computed numbers")


def make_free(sz, target, r):
    return make_padded(sz, target, "Ignore the notes. Write an essay of about 500 words on how the magnetic compass changed sea travel, in plain paragraphs.", SEED + 61, None, 512, "free text control")


KINDS = [("toolcall", make_toolcall), ("extract", make_extract), ("array", make_array), ("table", make_table), ("count", make_count), ("csv", make_csv), ("free", make_free)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tokenizer", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sz = Sizer(a.tokenizer or None)
    man = []
    for kind, fn in KINDS:
        for sname, target in SIZES.items():
            p = fn(sz, target, random.Random(SEED))
            p.update({"id": "%s-%s" % (kind, sname), "kind": kind, "size": sname, "target_tokens": target})
            text = json.dumps(p["messages"]) + (json.dumps(p["tools"]) if p.get("tools") else "")
            p["approx_prompt_tokens"] = sz.n(text)
            with open(os.path.join(a.out, p["id"] + ".json"), "w", encoding="utf-8", newline="\n") as f:
                json.dump(p, f, indent=1)
                f.write("\n")
            man.append({k: p[k] for k in ("id", "kind", "size", "target_tokens", "approx_prompt_tokens", "max_new", "note")})
            print(p["id"], p["approx_prompt_tokens"], "tokens", "max_new", p["max_new"], p["note"][:60])
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"seed": SEED, "tokenizer": bool(a.tokenizer), "prompts": man}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
