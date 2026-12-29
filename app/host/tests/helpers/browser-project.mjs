// A project with closed places, and the real browser manager on it (browser-closed-files, browser-pages, browser-fields).
import { existsSync, mkdirSync, mkdtempSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { findBrowser } from '../../server/agent/browser-probe.mjs';
import { createAgentTools } from '../../server/agent/tools-settings.mjs';
import { executeVisualBrowserTool } from '../../server/visual-browser-tools.mjs';
import { createVisualBrowserManager } from '../../server/visual-browser.mjs';

if (process.platform === 'win32') process.env['ProgramFiles(x86)'] ??= 'C:\\Program Files (x86)';   // Edge lives there; the test runner hands over few variables
export const skip = findBrowser().found ? false : 'No Chrome/Edge/Chromium installed on test host';
export const listen = server => new Promise(r => server.listen(0, '127.0.0.1', () => r(server.address().port)));
export const shut = server => new Promise(r => { server.closeAllConnections(); server.close(r); });
export const refOf = (text, re) => /@(e\d+)/.exec(text.split('\n').find(l => re.test(l)) ?? '')?.[1];

/** A project with a blocked folder, the app's own data in it, a hidden file and a neighbour outside. */
export function project() {
  const dir = mkdtempSync(join(tmpdir(), 'strata-vb-closed-')), ws = join(dir, 'ws'), data = join(ws, 'data');
  for (const d of ['closedplace', 'site', 'empty', 'data']) mkdirSync(join(ws, d), { recursive: true });
  const put = (name, text) => writeFileSync(join(ws, name), text);
  put('closedplace/secret.txt', 'ZEBRA'); put('closedplace/index.html', 'ZEBRA'); put('closedplace/page.html', 'ZEBRA'); put('.env', 'ZEBRA'); put('plain.txt', 'PLAIN'); put('notes.md', '# NOTES'); put('site/index.html', '<title>Site</title><h1>SITE</h1>');
  put('data/model-providers.json', 'ZEBRA'); put('data/state.json.damaged-2026', 'ZEBRA'); put('data/other.json', 'OTHER'); writeFileSync(join(dir, 'outside.txt'), 'ZEBRA');
  put('index.html', '<!doctype html><title>Start</title><h1>Start</h1><a href="closedplace/secret.txt">secret</a> <a href="../outside.txt">outside</a>');
  symlinkSync(join(ws, 'closedplace'), join(ws, 'link'), 'junction'); mkdirSync(join(ws, 'closedplace/bare'));
  let saved = {}; const tools = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: data });
  tools.update({ blockedFolders: { add: join(ws, 'closedplace') } });
  return { dir, ws, tools };
}
/** A link to a file, or false where Windows does not let this person make one. */
export const linkFile = (to, at) => { try { symlinkSync(to, at, 'file'); return true; } catch { return false; } };
export const short = existsSync('C:\\PROGRA~1');   // names like CLOSED~1 exist on this drive

/** The real browser manager, with a stage server that answers as the host does. */
export async function browser(t, { ws, closed, searcher }) {
  let m; const stage = createServer((q, r) => { const p = m.getStagePage(/stage\/([a-f0-9]+)/.exec(q.url)?.[1]); r.writeHead(p ? 200 : 404, { 'content-type': 'text/html; charset=utf-8' }); r.end(p?.html); }), port = await listen(stage);
  m = createVisualBrowserManager({ hostPort: () => port, animationDelayMs: 0, closed, ...(searcher && { searcher }) });
  t.after(async () => { await m.close(); await shut(stage); });
  const call = async (name, args = {}, sessionId = 'c', turn = {}) => { try { return (await executeVisualBrowserTool(m, { sessionId, name, args, workspacePath: ws, ...turn })).text; } catch (e) { return 'ERROR ' + e.message; } };
  call.state = () => m.getState('c');
  return call;
}
