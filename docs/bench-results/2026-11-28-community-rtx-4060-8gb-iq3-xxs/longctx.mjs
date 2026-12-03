// Long-context check: fills a prompt to about N tokens with Strata's docs and source, hides three code words at 10%, 50%
// and 90% of it, then measures the prompt read, recall of the code words, decode speed on the long prefix and one
// cached follow-up turn. Appends one JSON line per size to longctx.jsonl.
// Usage: node longctx.mjs --label L --port 8080 --model ID --sizes 30000,60000,120000 --src PATH_TO_STRATA_CHECKOUT
// The server must accept requests without an API key on that port (this report ran it on loopback).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const opt = Object.fromEntries(process.argv.slice(2).reduce((acc, v, i, a) => (v.startsWith('--') ? [...acc, [v.slice(2), a[i + 1]]] : acc), []));
const { label, model } = opt; const port = Number(opt.port); const sizes = opt.sizes.split(',').map(Number);
const src = opt.src; // a Strata checkout (this report used tag v0.2.23); its .md/.py/.cpp/.h/.cu files fill the prompt

const files = [];
(function walk(d) {
  for (const e of fs.readdirSync(d, { withFileTypes: true })) {
    const p = path.join(d, e.name);
    if (e.isDirectory()) { if (!['.git', 'third_party', 'vendor', 'node_modules'].includes(e.name)) walk(p); }
    else if (/\.(md|py|cpp|h|cu)$/.test(e.name) && fs.statSync(p).size < 200000) files.push(p);
  }
})(src);
files.sort();
const corpus = files.map(f => `\n\n===== ${path.relative(src, f)} =====\n` + fs.readFileSync(f, 'utf8')).join('');

// Stream so the HTTP client sees bytes before a long prompt read finishes; the final chunk carries timings and usage.
async function chat(messages, max_tokens) {
  const t0 = Date.now(); let first = null, text = '', timings = {}, usage = {};
  const r = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages, max_tokens, stream: true, stream_options: { include_usage: true }, reasoning_effort: 'none', temperature: 0 }) });
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 300)}`);
  const dec = new TextDecoder(); let buf = '';
  for await (const chunk of r.body) {
    buf += dec.decode(chunk, { stream: true }); let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
      if (!line.startsWith('data:') || line === 'data: [DONE]') continue;
      const j = JSON.parse(line.slice(5));
      const c = j.choices?.[0]?.delta?.content; if (c) { if (first === null) first = (Date.now() - t0) / 1000; text += c; }
      if (j.timings) timings = j.timings; if (j.usage) usage = j.usage;
    }
  }
  return { wall: (Date.now() - t0) / 1000, ttft: first, text, timings, usage };
}

for (const n of sizes) {
  const chars = Math.round(n * 3.3);
  const words = ['MARIGOLD-' + (1000 + n % 997), 'TUNDRA-' + (2000 + n % 991), 'LANTERN-' + (3000 + n % 983)];
  let body = corpus.repeat(Math.ceil(chars / corpus.length)).slice(0, chars);
  for (const [k, frac] of [[2, 0.9], [1, 0.5], [0, 0.1]]) {
    const at = body.indexOf('\n', Math.floor(body.length * frac));
    body = body.slice(0, at) + `\n// NOTE: code word ${k + 1} is ${words[k]}.\n` + body.slice(at);
  }
  const user = { role: 'user', content: `Run ${Date.now()}. Below is a large dump of a codebase.\n${body}\n\nThree comments in the dump say "code word 1", "code word 2" and "code word 3". Reply with the three code words in order, separated by spaces, and nothing else.` };
  const out = { ts: new Date().toISOString(), label, target: n };
  try {
    const a = await chat([user], 40);
    out.prompt_tokens = a.usage.prompt_tokens ?? a.timings.prompt_n; out.prefill_s = a.ttft; out.prefill_tps = a.timings.prompt_per_second ?? (out.prompt_tokens / a.ttft);
    out.recall = words.map(w => a.text.includes(w)); out.answer = a.text.trim().slice(0, 120);
    const d = await chat([user, { role: 'assistant', content: a.text }, { role: 'user', content: 'Now summarise what this codebase does in about 200 words.' }], 300);
    out.turn_s = d.ttft; out.decode_tps = d.timings.predicted_per_second ?? (d.usage.completion_tokens / (d.wall - d.ttft));
  } catch (e) { out.error = String(e).slice(0, 300); }
  fs.appendFileSync(path.join(here, 'longctx.jsonl'), JSON.stringify(out) + '\n');
  console.log(JSON.stringify(out));
  if (out.error) break;
}
