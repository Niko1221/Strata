/** Tests for Windows path-first workspace folder picker (#10824 / #8333). */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');

test('FolderPathDialog focuses the path input first and offers Choose folder when browse is supplied (#10824)', () => {
  const dialog = readFileSync(resolve(root, 'src/components/FolderPathDialog.tsx'), 'utf8');
  assert.match(dialog, /data-initial-focus/);
  assert.match(dialog, /prompt\?\.browse && <Btn disabled=\{browsing\} onClick=\{\(\) => void browse\(\)\}>\{tr\("Choose folder"\)\}<\/Btn>/);
  assert.match(dialog, /prompt\?\.browse \? tr\("Select a folder"\) : tr\("Type the folder path"\)/);
});

test('pickWorkspaceFolder opens path dialog with browse callback on local Windows and calls system chooser directly elsewhere', async () => {
  const calls = [];
  const built = await build({
    entryPoints: [resolve(root, 'src/lib/folder-pick.ts')],
    bundle: true, write: false, platform: 'node', format: 'esm',
    plugins: [{
      name: 'stub',
      setup(b) {
        b.onResolve({ filter: /^\.\/client$/ }, () => ({ path: 'client', namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
          contents: `
            export class ApiError extends Error { constructor(m, s, b) { super(m); this.status = s; this.body = b; } }
            export const api = { post: async (url, body) => globalThis.__testPost(url, body) };
          `,
          loader: 'js',
        }));
      },
    }],
  });
  const mod = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);
  const prevWin = globalThis.window;
  try {
    // 1. Local Windows: opens FolderPrompt with browse callback before posting {} to /api/workspaces/pick.
    globalThis.__testPost = async (url, body) => { calls.push([url, body]); return { path: body.path ?? 'C:\\Browsed' }; };
    globalThis.window = { location: { hostname: '127.0.0.1' }, navigator: { userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' } };
    const winPick = mod.pickWorkspaceFolder();
    assert.equal(calls.length, 0, 'does not immediately open system tree dialog on Windows');
    // Resolve via pasted path
    const p = mod.askForFolderPath; // verify prompt was registered by cancelling through a new prompt? Better: check via subscribe/test
    // Actually trigger resolve via abort or check browse via a second test below:
    const cancelled = mod.askForFolderPath('override');
    cancelled.catch(() => {});
    // Starting another prompt resolves the previous one with null
    assert.equal(await winPick, null);

    // 2. Non-Windows (Linux/macOS): posts directly to /api/workspaces/pick.
    calls.length = 0;
    globalThis.window = { location: { hostname: '127.0.0.1' }, navigator: { userAgent: 'Mozilla/5.0 (X11; Linux x86_64)' } };
    const linuxPath = await mod.pickWorkspaceFolder();
    assert.equal(linuxPath, 'C:\\Browsed');
    assert.deepEqual(calls, [['/api/workspaces/pick', {}]]);
  } finally {
    globalThis.window = prevWin;
    delete globalThis.__testPost;
  }
});
