import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

test('#5245/#7390: ChatScreen isolates draft state inside Composer and eliminates synchronous per-keystroke height=auto reflows', () => {
  const chatTsx = readFileSync(new URL('../src/screens/Chat.tsx', import.meta.url), 'utf8');
  const css = readFileSync(new URL('../src/styles/app.css', import.meta.url), 'utf8');

  const chatScreenBody = chatTsx.slice(chatTsx.indexOf('export function ChatScreen()'), chatTsx.indexOf('interface SlashCommand'));
  assert.doesNotMatch(chatScreenBody, /useState\s*\(\s*''\s*\)/, 'ChatScreen must not hold typing draft state');
  assert.doesNotMatch(chatTsx, /e\.currentTarget\.style\.height\s*=\s*['"]auto['"]/, 'onChange must not force synchronous style.height = auto reflow');
  assert.match(css, /@supports\s*\(field-sizing:\s*content\)/, 'app.css enables CSS field-sizing: content where supported');
  assert.match(chatTsx, /composerCap\(window\.innerHeight\)/);
});

test('#7390: handleAppShortcut never intercepts Ctrl+Z / Ctrl+Y / Cmd+Z while typing in composer', () => {
  const commandsTs = readFileSync(new URL('../src/lib/commands.ts', import.meta.url), 'utf8');
  assert.match(commandsTs, /if\s*\(\s*typing\s*&&\s*\(e\.key === 'z' \|\| e\.key === 'Z' \|\| e\.key === 'y' \|\| e\.key === 'Y'\)\s*&&\s*!e\.altKey\s*\)\s*return;/);
});
