import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { build } from 'esbuild';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { pruneSupersededToolImages, shapeBody } from '../server/agent/llm-shape.mjs';
import { TurnProjector } from '../server/agent/events.mjs';
import { ActivityGroups } from '../server/agent/deliverables.mjs';

const root = join(import.meta.dirname, '..');

const entry = `
  export { compactDirLabel } from './src/components/Markdown';
  export { polishEnglishActivity } from './src/components/Deliverables';
  export { activeStatusWords } from './src/lib/live-status';
  export { lastReasoningLine } from './src/lib/reasoning';
  export { expiredTrash, TRASH_RETENTION_MS } from './src/lib/store';
  export { setTranslationLanguage } from './src/lib/i18n';
`;
const built = await build({
  stdin: { contents: entry, resolveDir: root, loader: 'ts' },
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'node',
  loader: { '.json': 'json', '.tsx': 'tsx', '.css': 'empty', '.woff2': 'empty', '.woff': 'empty', '.ttf': 'empty' },
  jsx: 'automatic',
  logLevel: 'silent',
  banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" },
});
const tmp = mkdtempSync(join(tmpdir(), 'strata-live-ux-test-'));
writeFileSync(join(tmp, 'mod.mjs'), built.outputFiles[0].text);
const { compactDirLabel, polishEnglishActivity, activeStatusWords, lastReasoningLine, expiredTrash, TRASH_RETENTION_MS, setTranslationLanguage } =
  await import(pathToFileURL(join(tmp, 'mod.mjs')).href);
rmSync(tmp, { recursive: true, force: true });

test('pruneSupersededToolImages keeps only the latest tool screenshot while preserving user-attached chat photos', () => {
  const userPhoto = { type: 'image_url', image_url: { url: 'data:image/png;base64,USER_PHOTO' } };
  const shot1 = { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,SHOT_1' } };
  const shot2 = { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,SHOT_2' } };
  const shot3 = { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,SHOT_3' } };

  const single = [
    { role: 'system', content: 'sys' },
    { role: 'user', content: [{ type: 'text', text: 'Look at this photo' }, userPhoto] },
    { role: 'assistant', content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'browser_open', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c1', content: [{ type: 'text', text: 'opened' }, shot1] },
  ];
  assert.equal(pruneSupersededToolImages(single, 1), single, 'a single tool screenshot stays byte-identical');

  const multi = [
    ...single,
    { role: 'assistant', content: '', tool_calls: [{ id: 'c2', type: 'function', function: { name: 'browser_click', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c2', content: 'clicked' },
    { role: 'user', content: [{ type: 'text', text: 'Tool screenshot:' }, shot2] }, // synthetic wrapper right after tool
    { role: 'assistant', content: '', tool_calls: [{ id: 'c3', type: 'function', function: { name: 'browser_inspect_design', arguments: '{}' } }] },
    { role: 'tool', tool_call_id: 'c3', content: [{ type: 'text', text: 'audit ok' }, shot3] },
  ];

  const shaped = shapeBody({ model: 'inkling-2-mini', tools: [{ type: 'function' }], messages: multi }, { nativeAgent: true });
  // Genuine user photo on turn start is preserved
  assert.deepEqual(shaped.messages[1].content[1], userPhoto);
  // Earlier tool screenshots (shot1, shot2) are replaced with concise placeholders
  assert.equal(shaped.messages[3].content[1].type, 'text');
  assert.match(shaped.messages[3].content[1].text, /Earlier screenshot omitted/);
  assert.equal(shaped.messages[6].content[1].type, 'text');
  // Latest tool screenshot (shot3) is kept intact
  assert.deepEqual(shaped.messages[8].content[1], shot3);
});

test('TurnProjector separates multi-attempt reasoning chunks with paragraph breaks across tool boundaries', () => {
  const p = new TurnProjector({ startedAt: 0 });
  const r1 = p.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'att-1', chunk: { type: 'reasoning-delta', text: 'Let me search.' } } });
  const r2 = p.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'att-2', chunk: { type: 'reasoning-delta', text: 'Fetch 3 authoritative pages.' } } });
  assert.equal(r1.find(x => x.type === 'reasoning').text, 'Let me search.');
  assert.equal(r2.find(x => x.type === 'reasoning').text, '\n\nFetch 3 authoritative pages.');
  assert.equal(lastReasoningLine('Let me search.Fetch 3 authoritative pages.'), 'Let me search. Fetch 3 authoritative pages.');
});

test('activity phrasing avoids "searched N searches" and distinguishes multi-edits on a single file', () => {
  setTranslationLanguage('en');
  assert.equal(
    polishEnglishActivity('Ran 2 commands, read 2 files, edited 4 files, searched 2 searches', 1),
    'Ran 2 commands, read 2 files, made 4 edits, ran 2 file searches',
  );
  assert.equal(
    polishEnglishActivity('Edited 3 files, used the browser for 2 browser steps', 3),
    'Edited 3 files, checked in browser (2 steps)',
  );

  const emitted = [];
  const groups = new ActivityGroups({ emit: f => emitted.push(f) });
  groups.card({ id: 'u1', name: 'read', state: 'done', args: { file_path: 'C:/tmp/chat-uploads/photo.png' } });
  assert.equal(emitted.length, 0, 'internal chat-upload image reads do not create noisy activity rows');
  groups.card({ id: 'm1', name: 'mcp__strata-memory__memory_recall', state: 'done' });
  assert.deepEqual(emitted.at(-1).counts, { search: 1 });
});

test('compactDirLabel shortens deep absolute paths while preserving short relative paths', () => {
  assert.equal(compactDirLabel('src/components/'), 'src/components/');
  assert.equal(
    compactDirLabel('C:\\Users\\AI-Server\\Desktop\\Strata\\owner\\sandbox\\workspace\\'),
    '…\\sandbox\\workspace\\',
  );
});

test('activeStatusWords stays truthful before answer text arrives and avoids passive waiting copy mid-run', () => {
  setTranslationLanguage('en');
  const answeringFrame = { seq: 4, phase: 'answering', code: 'answering', text: 'Writing the answer…', elapsedMs: 1000, receivedAt: 1000 };
  assert.equal(activeStatusWords(answeringFrame, 0, { hasContent: false, hasReasoning: true }), 'Thinking…');
  assert.equal(activeStatusWords(answeringFrame, 0, { hasContent: true, hasReasoning: true }), 'Writing the answer…');

  const waitingFrame = { seq: 5, phase: 'waiting', code: 'model-working', text: 'Waiting for the model…', elapsedMs: 2000, receivedAt: 2000 };
  assert.equal(activeStatusWords(waitingFrame, 0, { completedStages: 3, enginePhase: 'idle' }), 'Generating next step…');
});

test('UI source contracts: deduplicated deliverables, per-chat mode, protected model picker, right-docked scroll pill, and remaining-free PC bar', () => {
  const chatSrc = readFileSync(join(root, 'src/screens/Chat.tsx'), 'utf8');
  assert.doesNotMatch(chatSrc, /<EditedFiles\b/, 'Chat.tsx no longer renders a duplicate EditedFiles block below FileCards');

  const deliverablesSrc = readFileSync(join(root, 'src/components/Deliverables.tsx'), 'utf8');
  assert.match(deliverablesSrc, /file\.lines !== null && \(file\.added \|\| file\.removed\) \? <> · <Plusminus/);
  assert.match(deliverablesSrc, /pinnedFrameRef/);

  const composerSrc = readFileSync(join(root, 'src/components/ComposerControls.tsx'), 'utf8');
  assert.doesNotMatch(composerSrc, /setChatDefaults\(/, 'Only Settings may change permission defaults');
  assert.match(composerSrc, /setChatPreferences\(.*mode: option\.value/);

  const toolbarSrc = readFileSync(join(root, 'src/components/ChatToolbar.tsx'), 'utf8');
  assert.match(toolbarSrc, /className="chat-folder-pill"/);

  const pcCardSrc = readFileSync(join(root, 'src/components/PcFitCard.tsx'), 'utf8');
  assert.match(pcCardSrc, /freePct = total > 0 \? Math\.max\(0, Math\.min\(100, \(free \/ total\) \* 100\)\)/);

  const appCss = readFileSync(join(root, 'src/styles/app.css'), 'utf8');
  assert.match(appCss, /\.jumplatest-row \{[^}]*justify-content: flex-end/);

  const liquidCss = readFileSync(join(root, 'src/styles/liquid.css'), 'utf8');
  assert.match(liquidCss, /\.md-file__name \{\s*flex: none;\s*white-space: nowrap;/);
  assert.match(liquidCss, /\.st-toasts \{\s*top: 72px;/);
});

test('Tasks Board and Schedule use keyboard-accessible info popovers without model banner, search includes archived chats, only Trash expires after 7 days, and Chat modes use unboxed duotone icons', () => {
  const tasksSrc = readFileSync(join(root, 'src/screens/Tasks.tsx'), 'utf8');
  assert.doesNotMatch(tasksSrc, /Tasks run on a model loaded on this computer\. Load one in Models\./);
  assert.match(tasksSrc, /function TasksInfoPopover\(/);
  assert.match(tasksSrc, /aria-haspopup="dialog"/);
  assert.match(tasksSrc, /<TasksInfoPopover\s+label=\{tr\('How the board works'\)\}/);
  assert.match(tasksSrc, /<TasksInfoPopover\s+label=\{tr\('How scheduled tasks work'\)\}/);
  const boardSrc = readFileSync(join(root, 'src/components/TaskBoard.tsx'), 'utf8');
  assert.match(boardSrc, /tr\('Up next'\)/, 'Board previews the next scheduled runs');

  const sidebarSrc = readFileSync(join(root, 'src/app/Sidebar.tsx'), 'utf8');
  assert.doesNotMatch(sidebarSrc, /Include archived chats/, 'Search modal includes archived chats by default without checkbox');
  assert.match(sidebarSrc, /allMatching\.slice\(0, list\.end\)\.map\(/);
  assert.match(sidebarSrc, /list\.more\(allMatching\.length\)/, 'all matching chats remain reachable');

  const now = Date.parse('2026-12-10T12:00:00Z');
  const base = { title: 't', createdAt: '2026-11-01T00:00:00Z', updatedAt: '2026-11-01T00:00:00Z', messages: [], workspace: 'w', tokensIn: 0, tokensOut: 0 };
  const expired = expiredTrash([
    { ...base, id: 'active-old', archived: false },
    { ...base, id: 'archived', archived: true, archivedAt: new Date(0).toISOString() },
    { ...base, id: 'recent', trashedAt: new Date(now - TRASH_RETENTION_MS + 60_000).toISOString() },
    { ...base, id: 'expired', trashedAt: new Date(now - TRASH_RETENTION_MS - 1_000).toISOString() },
    { ...base, id: 'live', trashedAt: new Date(now - TRASH_RETENTION_MS - 50_000).toISOString() },
  ], now, new Set(['live']));
  assert.deepEqual(expired.map(s => s.id), ['expired']);

  const duoSrc = readFileSync(join(root, 'src/components/ModeDuotoneIcon.tsx'), 'utf8');
  assert.match(duoSrc, /mode-duo--chat/);
  assert.match(duoSrc, /mode-duo--manual/);
  assert.match(duoSrc, /mode-duo--plan/);
  assert.match(duoSrc, /mode-duo--auto/);

  const fixesCss = readFileSync(join(root, 'src/styles/annotation-fixes.css'), 'utf8');
  assert.match(fixesCss, /\.composer-mode-icon \{[^}]*background: transparent; border: 0;/);
  assert.match(fixesCss, /transition: transform 700ms cubic-bezier\(0\.22, 1, 0\.36, 1\)/);
});

