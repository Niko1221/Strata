// #11169: Chat only mode bypasses the agent session, so /compact and "Summarize and continue"
// must not be offered in Chat only mode (clicking them sends literal "/compact" text and hits 400 again).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');

test('Chat.tsx hides /compact from the slash menu in Chat only mode and passes chatMode to contextRecovery', () => {
  const chat = src('screens/Chat.tsx');
  assert.match(chat, /function useSlashCommands\([^\n]*chatMode\?: string\)/);
  assert.match(chat, /chatMode === 'chat' \? \[\] : \[\{ id: 'compact', label: '\/compact'/);
  assert.match(chat, /const commands = useSlashCommands\([^\n]*setDraft,\s*onSearch,\s*[^\n]+,\s*chatMode\)/);
  assert.match(chat, /contextRecovery\(m\.errorCode,\s*chatMode\)/);
});

test('context-recovery.ts offers Start a new chat instead of Summarize and continue in Chat only mode', () => {
  const recovery = src('lib/context-recovery.ts');
  assert.match(recovery, /export function contextRecovery\(code: string \| undefined,\s*mode\?: string\)/);
  assert.match(recovery, /if \(mode === 'chat'\)[\s\S]*action:\s*'Start a new chat'/);
  assert.match(recovery, /action:\s*'Summarize and continue'/);
});
