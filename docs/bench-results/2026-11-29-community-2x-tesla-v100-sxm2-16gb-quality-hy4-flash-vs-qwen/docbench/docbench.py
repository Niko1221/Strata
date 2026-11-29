#!/usr/bin/env python3
"""Document benchmark (Hy4-Flash vs Qwen3.8-Flash): retrieval / multi-hop / reports /
tables / contradiction + citation grounding, hallucination and timing metrics.

Cases live in benchmark-docbench.jsonl (one JSON per line). The corpus is under
./corpus/*.txt. For every case the harness builds:  INSTRUCTIONS + full text of the
referenced docs,  sends it to an OpenAI-compatible Strata server (streamed, so we
measure time-to-first-token), parses the model's final JSON answer block and scores:

  answer_ok        - gold rule (any_of / all_of / regex / cells / rubric / contra_*)
  quotes_total     - how many literal quotes the model supplied
  quotes_grounded  - quotes that actually occur in the cited doc (norm + fuzzy>=0.92)
  hallucinations   - unsupported quotes + asserted-but-false contradictions
  wall_s / ttft_s / truncated / usage

Usage:
  python3 docbench.py http://127.0.0.1:8080 --tag qwen-doc-16384 --budget 16384
  python3 docbench.py ... --only s01,m01 --dry-run     # list pending
  python3 docbench.py --check                          # validate gold anchors in corpus
Resume: rerun same tag; completed case ids are skipped (checkpointed JSONL).
"""
import argparse, difflib, json, os, re, sys, time, urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(BASE, 'corpus')
MANIFEST = os.path.join(BASE, 'benchmark-docbench.jsonl')


def norm(s):
    s = (s or '')
    s = s.replace('\u00b9', '1').replace('\u00b2', '2').replace('\u00b3', '3')
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def doc_text(name):
    p = os.path.join(CORPUS, name)
    raw = open(p, encoding='utf-8-sig').read()
    # strip the page-header noise that pdftotext repeats per page of the MSDS
    return raw


def quote_grounded(quote, docname):
    q = norm(quote)
    if len(q) < 4:
        return None  # too short to judge
    d = norm(doc_text(docname))
    if q in d:
        return True
    if len(q) <= 200:
        # fuzzy: slide over doc windows of similar length
        step = max(1, len(q) // 2)
        best = 0.0
        for i in range(0, max(1, len(d) - len(q) + 1), step):
            w = d[i:i + len(q) + 20]
            r = difflib.SequenceMatcher(None, q, w).quick_ratio()
            if r >= 0.9:
                r = difflib.SequenceMatcher(None, q, w).ratio()
            best = max(best, r)
            if best >= 0.99:
                break
        return best >= 0.92
    return False


def check_gold(gold, answer, docs, raw=''):
    """Return (pass:bool, detail:dict). `answer` normalized, `raw` pre-norm answer."""
    t = gold.get('type')
    def any_of(opts):
        return any(o.lower() in answer for o in opts)

    if t == 'any_of':
        ok = any_of(gold['values'])
        return ok, {'matched': [v for v in gold['values'] if v.lower() in answer]}
    if t == 'all_of':
        miss = []
        for item in gold['items']:
            opts = item if isinstance(item, list) else [item]
            if not any_of(opts):
                miss.append(opts[0])
        return not miss, {'missing': miss}
    if t == 'regex':
        m = re.search(gold['pattern'], answer)
        return bool(m), {'match': m.group(0) if m else None}
    if t == 'cells':
        hit = [c for c in gold['cells'] if c.lower() in answer]
        return len(hit) >= gold['need'], {'hit': len(hit), 'need': gold['need'],
                                          'missing': [c for c in gold['cells'] if c not in hit]}
    if t == 'rubric':
        det = {}
        # bullets may be line-anchored OR inline ("1. ... 2. ...", "(1) ... (2) ...")
        src = raw or answer
        line_b = len(re.findall(r'(?m)^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+', src))
        inline_b = len(re.findall(r'(?:(?<=^)|(?<=[\s(]))\(?\d{1,2}(?:\.\s|\)\s)', src)) \
                   + len(re.findall(r'\(\d{1,2}\)', src))
        dash_b = src.count(' - ')
        bullets = max(line_b, inline_b, dash_b)
        det['bullets'] = bullets
        okb = bullets >= gold.get('min_bullets', 0)
        kwhit = [k for k in gold.get('keywords', []) if k.lower() in answer]
        det['keywords'] = f"{len(kwhit)}/{len(gold.get('keywords', []))}"
        okk = len(kwhit) >= gold.get('need_keywords', len(kwhit))
        return okb and okk, det
    if t == 'contra_exists':
        miss = [i for i in gold['must_mention']
                if not any_of(i if isinstance(i, list) else [i])]
        conflict_asserted = any_of(gold['conflict_words'])
        return (not miss and conflict_asserted), {'missing': miss,
                                                  'conflict_asserted': conflict_asserted}
    if t == 'contra_none':
        # negation within a short window before a contradiction word = denial
        neg = re.search(r'(?:nie|brak|żadn|zadn|aden)[^.;]{0,50}?'
                        r'(?:sprzecz|niezgodn|konflikt|rozbie|k?óci)', answer)
        denial = bool(neg) or any_of(gold['denial_words'])
        conflict_asserted = any_of(gold['conflict_words']) and not denial
        return denial, {'conflict_asserted': conflict_asserted, 'denial': denial}
    return False, {'err': 'unknown gold type ' + str(t)}


CONTRADICTION_WORDS = ['sprzecz', 'niezgodn', 'konflikt', 'rozbieżn', 'różni się',
                       'rozni sie', 'kłóci']


def parse_answer(raw):
    """Pull the final JSON object with 'answer' from the completion."""
    t = raw or ''
    for m in reversed(list(re.finditer(r'\{', t))):
        cand = t[m.start():]
        # trim to matching last brace
        e = cand.rfind('}')
        if e < 0:
            continue
        try:
            obj = json.loads(cand[:e + 1])
        except Exception:
            continue
        if isinstance(obj, dict) and 'answer' in obj:
            return obj
    mm = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', t)
    # last resort / longer-of: model may put unescaped straight quotes inside the
    # JSON string — also slice between '"answer": "' and the quote before '"quotes"'
    # and keep whichever answer is longer.
    ans_re = None
    if mm:
        try:
            ans_re = json.loads('"' + mm.group(1) + '"')
        except Exception:
            ans_re = mm.group(1)
    ans_sl = None
    m = re.search(r'"answer"\s*:\s*"', t)
    if m:
        start = m.end()
        qpos = t.find('quotes', start)
        end = t.rfind('"', start, qpos) if qpos > start else t.rfind('"', start)
        if end > start:
            ans_sl = t[start:end]
    best = max((a for a in (ans_re, ans_sl) if a), key=len, default=None)
    if best is not None:
        return {'answer': best, 'quotes': []}
    return None


def ask(url, prompt, budget, thinking, stream_probe=False):
    payload = {'messages': [{'role': 'user', 'content': prompt}],
               'temperature': 0, 'seed': 1, 'max_tokens': budget}
    if not thinking:
        payload['chat_template_kwargs'] = {'enable_thinking': False}
    req = urllib.request.Request(url + '/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=budget * 6 + 600)
    ttft = None
    content = []
    reasoning_chars = 0
    finish = None
    usage = None
    if stream_probe:
        payload['stream'] = True
        # (stream flag set before request in caller path below)
    return payload, t0, r


def call_stream(url, prompt, budget, thinking):
    payload = {'messages': [{'role': 'user', 'content': prompt}],
               'temperature': 0, 'seed': 1, 'max_tokens': budget, 'stream': True,
               'stream_options': {'include_usage': True}}
    if not thinking:
        payload['chat_template_kwargs'] = {'enable_thinking': False}
    req = urllib.request.Request(url + '/v1/chat/completions',
                                 data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=budget * 6 + 600)
    ttft = None
    content = []
    reasoning = 0
    finish = None
    usage = None
    for line_b in r:
        line = line_b.decode('utf-8', 'replace').strip()
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        try:
            ch = json.loads(data)
        except Exception:
            continue
        if ch.get('usage'):
            usage = ch['usage']
        for c in ch.get('choices', []):
            d = c.get('delta') or {}
            piece = d.get('content')
            if piece:
                if ttft is None:
                    ttft = time.time() - t0
                content.append(piece)
            rc = d.get('reasoning_content') or d.get('reasoning')
            if rc:
                reasoning += len(rc)
            if c.get('finish_reason'):
                finish = c['finish_reason']
    return ''.join(content), reasoning, finish, usage, round(time.time() - t0, 1), \
        round(ttft, 2) if ttft is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('url', nargs='?', default='http://127.0.0.1:8080')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--budget', type=int, default=16384)
    ap.add_argument('--mode', choices=['think', 'off'], default='think')
    ap.add_argument('--only', default='')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--check', action='store_true',
                    help='validate gold anchors against corpus, no server calls')
    a = ap.parse_args()

    cases = [json.loads(l) for l in open(MANIFEST, encoding='utf-8') if l.strip()]

    if a.check:
        bad = 0
        for c in cases:
            text = ' '.join(norm(doc_text(d)) for d in c['docs'])
            anchors = c.get('in_docs', [])
            for an in anchors:
                if norm(an) not in text:
                    print(f"MISS {c['id']}: anchor not in corpus: {an!r}")
                    bad += 1
        print(f'check: {len(cases)} cases, {bad} missing anchors')
        return

    out = os.path.join(BASE, f'docbench-{a.tag}.jsonl')
    done = set()
    if os.path.exists(out):
        for line in open(out, encoding='utf-8'):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    todo = [c for c in cases if c['id'] not in done]
    if a.only:
        ids = set(x.strip() for x in a.only.split(','))
        todo = [c for c in todo if c['id'] in ids]
    print(f'{a.tag}: {len(todo)} remaining of {len(cases)}; writing {out}', flush=True)
    if a.dry_run:
        print('pending: ' + json.dumps([c['id'] for c in todo]), flush=True)
        return

    f = open(out, 'a', encoding='utf-8')
    for i, c in enumerate(todo, 1):
        docs_block = '\n\n'.join(
            f'===== DOKUMENT: {d} =====\n{doc_text(d)}' for d in c['docs'])
        prompt = (c['prompt'] +
                  '\n\nZasada: odpowiadaj WYLACZNIE na podstawie ponizszych dokumentow, w jezyku polskim. '
                  'Nie dopisuj faktow, ktore nie ida wprost z dokumentow. '
                  'Zakoncz odpowiedz blokiem JSON (bez additional textu po nim):\n'
                  '{"answer": "<pelna odpowiedz>", "quotes": [{"doc": "<nazwa dokumentu>", "quote": "<doslowny fragment z tego dokumentu>"}]}\n'
                  'W quotes podaj 1-3 doslowne, w miare krotkie fragmenty uzasadniajace odpowiedz; "doc" musi byc jedna z nazw:\n'
                  + ', '.join(c['docs']) + '\n\n' + docs_block + '\n\nKONIEC DOKUMENTOW. Odpowiedz teraz.')
        try:
            content, rc, finish, usage, wall, ttft = call_stream(
                a.url, prompt, a.budget, a.mode == 'think')
        except Exception as e:
            rec = {'id': c['id'], 'kind': c['kind'], 'error': str(e)[:250], 'answer_ok': False}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
            print(f"{i}/{len(todo)} {c['id']} ERROR {str(e)[:120]}", flush=True)
            continue
        obj = parse_answer(content)
        answer = norm((obj or {}).get('answer', '') if isinstance((obj or {}).get('answer'), str)
                      else json.dumps((obj or {}).get('answer', ''), ensure_ascii=False))
        quotes = (obj or {}).get('quotes') or []
        if not isinstance(quotes, list):
            quotes = []
        qt = 0; qg = 0; hall = 0
        for q in quotes:
            if not isinstance(q, dict) or not q.get('quote'):
                continue
            qt += 1
            d = str(q.get('doc', ''))
            target = next((dd for dd in c['docs'] if dd.lower() in d.lower() or d.lower() in dd.lower()), None)
            if target and quote_grounded(str(q['quote']), target):
                qg += 1
            else:
                hall += 1
        gold_ok, det = check_gold(c['gold'], answer, c['docs'],
                                  raw=str((obj or {}).get('answer', '')))
        if (c['gold'].get('type') == 'contra_none' and det.get('conflict_asserted')
                and not det.get('denial')):
            hall += 1
        rec = {'id': c['id'], 'kind': c['kind'], 'docs': c['docs'],
               'answer_ok': gold_ok, 'gold_detail': det,
               'quotes_total': qt, 'quotes_grounded': qg, 'hallucinations': hall,
               'truncated': finish == 'length', 'finish': finish,
               'wall_s': wall, 'ttft_s': ttft, 'usage': usage,
               'reasoning_chars': rc, 'parse_ok': obj is not None,
               'answer_full': str((obj or {}).get('answer', ''))[:4000],
               'answer_snippet': (answer or '')[:220]}
        f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
        print(f"{i}/{len(todo)} {c['id']} {'PASS' if gold_ok else 'FAIL'} "
              f"q{qg}/{qt} hall={hall} {'TRUNC ' if finish=='length' else ''}"
              f"{wall}s ttft={ttft}", flush=True)
    f.close()

    rows = [json.loads(l) for l in open(out, encoding='utf-8')]
    bykind = {}
    for r in rows:
        s = bykind.setdefault(r.get('kind', '?'), dict(n=0, ok=0, trunc=0, wall=0.0,
                                                       qt=0, qg=0, hall=0))
        s['n'] += 1; s['ok'] += int(bool(r.get('answer_ok')))
        s['trunc'] += int(bool(r.get('truncated')))
        s['wall'] += float(r.get('wall_s') or 0)
        s['qt'] += int(r.get('quotes_total') or 0)
        s['qg'] += int(r.get('quotes_grounded') or 0)
        s['hall'] += int(r.get('hallucinations') or 0)
    pt = sum((r.get('usage') or {}).get('prompt_tokens', 0) for r in rows)
    ct = sum((r.get('usage') or {}).get('completion_tokens', 0) for r in rows)
    summary = {'tag': a.tag, 'budget': a.budget, 'mode': a.mode,
               'total_pass': sum(r.get('answer_ok') and 1 or 0 for r in rows),
               'total': len(rows), 'prompt_tokens_sum': pt,
               'completion_tokens_sum': ct, 'by_kind': bykind,
               'wall_sum_s': round(sum(float(r.get('wall_s') or 0) for r in rows), 1)}
    print('SUMMARY: ' + json.dumps(summary, ensure_ascii=False), flush=True)
    json.dump(summary, open(os.path.join(BASE, f'docbench-{a.tag}-summary.json'), 'w'),
              indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
