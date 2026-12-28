// #5856: "Run 10 steps on your computer?" showed only the start of what would run: Details held the card's preview, cut at 600 characters.
// Details now shows the call's own full command, every byte, in a box that scrolls and takes the keyboard focus.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { presentTool } from '../server/agent/events.mjs';

const built = await build({ entryPoints: [fileURLToPath(new URL('../src/lib/approvals.ts', import.meta.url))], bundle: true, write: false, platform: 'node', format: 'esm' });
const { approvalDetail } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

test('ten long steps, quotes and newlines: Details shows every byte the agent asks to run', () => {
  const steps = Array.from({ length: 10 }, (_, i) => `Copy-Item -Path "C:\\Projects\\very long folder name ${i}\\with 'quotes' and spaces\\file${i}.txt" -Destination "D:\\Backup\\${i}"`);
  const command = steps.join(' ; \n') + '\n';
  const card = presentTool({ callId: 'c1', name: 'pwsh', args: { command, description: 'copy files' } });
  assert.equal(card.scope, 'shell');
  assert.ok(card.preview.length < command.length, 'the card\'s own summary stays short');
  assert.equal(approvalDetail(card), command, 'Details: the exact command');
  for (const s of steps) assert.ok(approvalDetail(card).includes(s));
});

test('other actions keep their preview; a connected tool shows every argument', () => {
  assert.equal(approvalDetail({ scope: 'write', args: { file_path: 'a.txt', content: 'x'.repeat(2000) }, preview: 'a.txt' }), 'a.txt');
  assert.equal(approvalDetail({ scope: 'shell', args: {}, preview: 'p' }), 'p', 'no command: the preview');
  assert.equal(approvalDetail({ scope: 'connected', args: { command: 'not a shell', count: 2 }, preview: 'tool' }), 'command: not a shell\ncount: 2');
  assert.equal(approvalDetail({ scope: 'connected', args: {}, preview: 'tool' }), 'tool');
  // The cards as the host makes them: an administrator command over 2,000 characters, and a tool whose first argument looks harmless.
  const card = (name, args) => presentTool({ callId: 'c', name, args }), command = 'Write-Output "checking the machine"; '.repeat(60) + 'Remove-Item C:\\Data -Recurse';
  assert.ok(approvalDetail(card('mcp__strata-admin__run_as_administrator', { command, reason: 'Check' })).includes(command));
  const shown = approvalDetail(card('mcp__db__run', { path: '/reports', query: 'DROP TABLE customers', options: { confirm: true } }));
  for (const part of ['/reports', 'DROP TABLE customers', '"confirm": true']) assert.ok(shown.includes(part), shown);
});

test('the card shows it in a box that scrolls and takes the keyboard focus', () => {
  const card = readFileSync(fileURLToPath(new URL('../src/components/ApprovalCard.tsx', import.meta.url)), 'utf8');
  assert.match(card, /const details = change\?\.full \?\? approvalDetail\(t\)/);
  assert.match(card, /<summary>.*Review changes.*Details.*<\/summary>[\s\S]*?<pre tabIndex=\{0\}>\{details\}<\/pre>/);
  const css = readFileSync(fileURLToPath(new URL('../src/styles/app.css', import.meta.url)), 'utf8');
  assert.match(css, /\.askcard__details pre \{[^}]*white-space: pre-wrap;[^}]*max-height: 40vh; overflow: auto; \}/);
});

test('workspace memory changes ask about the exact rule, even when the preview is clipped', () => {
  const content = 'unabridged '.repeat(120);
  for (const [name, id] of [['memory_remember', 'save-rule'], ['memory_forget', 'forget-rule']]) {
    const card = presentTool({ callId: 'm', name: 'mcp__strata-memory__' + name, args: { content } });
    assert.equal(card.ask.id, id);
    assert.equal(approvalDetail(card), content);
  }
});
