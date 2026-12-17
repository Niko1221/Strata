import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { cleanGeneratedTitle, buildTitleMessages } from '../server/chat-title.mjs';
import { readShellPrefs, writeShellPrefs } from '../server/shell-prefs.mjs';

const root = join(import.meta.dirname, '..');

describe('Opt-in auto settings', () => {
  it('defaults all four auto settings to off in store, shell prefs, and Settings UI', () => {
    const store = readFileSync(join(root, 'src/lib/store.ts'), 'utf8');
    assert.match(store, /autoUpdateCheck:\s*false/);
    assert.match(store, /autoChatTitle:\s*false/);

    const dir = mkdtempSync(join(tmpdir(), 'strata-autostart-'));
    try {
      const file = join(dir, 'shell-prefs.json');
      assert.equal(Boolean(readShellPrefs(file).autoStart), false);
      writeShellPrefs({ port: 47900, tray: true, language: 'de' }, file);
      assert.deepEqual(JSON.parse(readFileSync(file, 'utf8')), { port: 47900, tray: true, language: 'de' });
      writeShellPrefs({ autoStart: true }, file);
      assert.equal(readShellPrefs(file).autoStart, true);
      assert.equal(JSON.parse(readFileSync(file, 'utf8')).autoStart, true);
      writeShellPrefs({ autoStart: false }, file);
      assert.equal(readShellPrefs(file).autoStart, false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }

    const settings = readFileSync(join(root, 'src/screens/Settings.tsx'), 'utf8');
    assert.match(settings, /AutoStartSetting/);
    assert.match(settings, /AutoLoadModelSetting/);
    assert.match(settings, /AutoChatTitleSetting/);
    assert.match(settings, /AutoUpdateCheckSetting/);
  });

  it('cleans generated chat titles from reasoning blocks, quotes, and punctuation', () => {
    assert.equal(cleanGeneratedTitle('<think>hmm</think>\n"Quantum Computing Basics."\nExtra line'), 'Quantum Computing Basics');
    assert.equal(cleanGeneratedTitle("  'Fix sidebar settings icon' ! "), 'Fix sidebar settings icon');
    assert.equal(cleanGeneratedTitle(''), null);
    assert.equal(cleanGeneratedTitle('<think>only thinking'), null);
    const msgs = buildTitleMessages('How does CUDA graph caching work?', 'CUDA graphs capture kernel launches.');
    assert.equal(msgs.length, 2);
    assert.equal(msgs[0].role, 'system');
    assert.match(msgs[1].content, /How does CUDA graph caching work/);
  });

  it('wires native auto-load last model and POST /api/chat/title on the host', () => {
    const native = readFileSync(join(root, 'server/native-control.mjs'), 'utf8');
    assert.match(native, /preferences\.autoLoadLastModel===true/);
    assert.match(native, /noteLastLoaded\(args\)/);
    assert.match(native, /maybeAutoLoadLastModel\(\)/);
    const server = readFileSync(join(root, 'server/index.mjs'), 'utf8');
    assert.match(server, /\/api\/native\/auto-load/);
    assert.match(server, /\/api\/chat\/title/);
    assert.match(server, /shellNotifier\.setAutoStart/);
  });
});
