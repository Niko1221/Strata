// A tool server that misbehaves on purpose, as a program (stdio). node bad-tool-server.mjs <log file> [flag[=value] ...]
//   silent          reads and never answers                keep       does not end when its input closes
//   slow=<ms>       answers nothing during its first <ms>  noping     answers ping with an error
//   newonly         speaks only the 2026-07-28 protocol, newonly=exit also ends at `initialize`; down=<file> ends at once while <file> does not exist
//   list=<kind>     noschema | twice | nameless | typeless | output  a faulty entry in its tool list;  cursor  an empty next page;  protoerror  an error answer with the word "session"
//   serial          does one request after the other      late       `order` does its work and answers "Request timed out"
// Tools: pid, sleep {ms}, order {file, ms} (one line for each order), stick (never answers anything again), die, grow (adds a tool), lost.
import { appendFileSync, existsSync } from 'node:fs';
import { createInterface } from 'node:readline';
const [log, ...rest] = process.argv.slice(2);
const flag = Object.fromEntries(rest.map(a => { const i = a.indexOf('='); return i < 0 ? [a, true] : [a.slice(0, i), a.slice(i + 1)]; }));
const note = o => appendFileSync(log, JSON.stringify({ at: Date.now(), pid: process.pid, ...o }) + '\n');
const wait = ms => new Promise(r => setTimeout(r, ms));
note({ ev: 'start' });
if (flag.down && !existsSync(flag.down)) process.exit(3);
if (flag.keep) setInterval(() => {}, 1000);
let deaf = false, grown = 0;
const send = m => process.stdout.write(JSON.stringify({ jsonrpc: '2.0', ...m }) + '\n');
const schema = { type: 'object', properties: { ms: { type: 'number' }, file: { type: 'string' } } };
const faulty = { noschema: { name: 'faulty', description: 'no schema' }, twice: { name: 'sleep', description: 'again', inputSchema: schema }, nameless: { description: 'no name', inputSchema: schema },
  typeless: { name: 'faulty', description: 'no type', inputSchema: { properties: { ms: { type: 'number' } } }, outputSchema: 7 }, output: { name: 'faulty', description: 'a list as output', inputSchema: schema, outputSchema: { type: 'array', items: {} } } };
const tools = () => [...['pid', 'sleep', 'order', 'stick', 'die', 'grow', 'lost'].map(name => ({ name, description: name, inputSchema: schema })),
  ...(faulty[flag.list] ? [faulty[flag.list]] : []), ...Array.from({ length: grown }, (_, i) => ({ name: `new${i + 1}`, description: 'new', inputSchema: schema }))];
let queue = Promise.resolve();
async function handle(line) {
  const { id, method, params } = JSON.parse(line), a = params?.arguments ?? {}, name = params?.name;
  note({ ev: 'msg', method, name });
  if (flag.silent || deaf) return;
  if (flag.slow) await wait(Math.max(0, Number(flag.slow) - process.uptime() * 1000));
  if (id === undefined) return;
  const answer = result => send({ id, result: { ...(flag.newonly ? { resultType: 'complete' } : {}), ...result } }), fail = (code, message, data) => send({ id, error: { code, message, ...(data ? { data } : {}) } });
  const text = (t, isError = false) => answer({ content: [{ type: 'text', text: t }], isError });
  if (method === 'initialize') return flag.newonly === 'exit' ? process.exit(4) : flag.newonly ? fail(-32601, 'Method not found: initialize') : answer({ protocolVersion: params.protocolVersion, capabilities: { tools: { listChanged: true } }, serverInfo: { name: 'bad', version: '1' } });
  if (method === 'server/discover' && flag.newonly) return answer({ supportedVersions: ['2026-07-28'], capabilities: { tools: {} }, serverInfo: { name: 'bad', version: '1' }, ttlMs: 0, cacheScope: 'private' });
  if (method === 'ping') return flag.noping ? fail(-32601, 'Method not found: ping') : answer({});
  if (method === 'tools/list') return answer({ tools: tools(), ...(flag.cursor ? { nextCursor: null } : {}), ...(flag.newonly ? { ttlMs: 0, cacheScope: 'private' } : {}) });
  if (method !== 'tools/call') return fail(-32601, 'Method not found: ' + method);
  if (name === 'pid') return text(String(process.pid));
  if (name === 'sleep') { await wait(a.ms); return text('slept'); }
  if (name === 'order') { appendFileSync(a.file, 'order\n'); await wait(a.ms ?? 0); return flag.late ? fail(-32001, 'Request timed out') : text('order placed'); }
  if (name === 'stick') { deaf = true; return; }
  if (name === 'die') process.exit(9);
  if (name === 'grow') { grown++; text('grown'); return send({ method: 'notifications/tools/list_changed' }); }
  if (name === 'lost') return flag.protoerror ? fail(-32602, 'Browser session "tab-9" not found') : text('Browser session "tab-9" not found', true);
  return text('ran ' + name + ' ' + JSON.stringify(a));
}
createInterface({ input: process.stdin }).on('line', line => { if (flag.serial) queue = queue.then(() => handle(line)); else handle(line); }).on('close', () => { if (!flag.keep) process.exit(0); });
