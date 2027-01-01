import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { build } from 'esbuild';
import { openChatStore, libraryPaths } from '../server/chat-library.mjs';

const root = resolve(import.meta.dirname, '..');

async function loadChatVisible() {
  const out = await build({
    entryPoints: [resolve(root, 'src/lib/chat-visible.ts')],
    bundle: true,
    write: false,
    platform: 'node',
    format: 'esm',
  });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

test('#12823: durable save of a finished assistant turn checkpoints WAL into main library.sqlite immediately', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-12823-wal-'));
  const store = await openChatStore({ dir });
  try {
    const marker = 'FINAL_ANSWER_TOKEN_12823_UNIQUE_94812';
    const chat = {
      id: 's_tool_turn_12823',
      title: 'Tool heavy turn',
      createdAt: '2026-12-31T00:00:00.000Z',
      updatedAt: '2026-12-31T00:05:00.000Z',
      workspace: '',
      tokensIn: 1200,
      tokensOut: 340,
      messages: [
        { id: 'u1', role: 'user', content: 'Generate the image and summarize it.', at: '2026-12-31T00:00:00.000Z' },
        {
          id: 'a1',
          role: 'assistant',
          content: marker,
          streaming: false,
          completedAt: 1798675500000,
          at: '2026-12-31T00:00:01.000Z',
          blocks: [
            { kind: 'group', id: 'g1', closed: true, line: 'Ran 2 commands', added: 0, removed: 0, files: [] },
            { kind: 'text', text: marker },
            { kind: 'group', id: 'g2', closed: true, line: '', added: 0, removed: 0, files: [{ path: 'out.png', name: 'out.png', kind: 'image', status: 'created', added: 0, removed: 0 }] },
          ],
        },
      ],
    };

    const res = await store.save(chat.id, JSON.stringify(chat), { baseRev: 0, durable: true });
    assert.equal(res.rev, 1);

    // Before close(), the main library.sqlite file itself must contain the finished turn (not stranded only in -wal).
    const mainDbBytes = readFileSync(libraryPaths(dir).database);
    assert.ok(mainDbBytes.includes(Buffer.from(marker, 'utf8')), 'finished assistant reply must be checkpointed into main library.sqlite');
  } finally {
    await store.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('#12823: partitionStageBlocks keeps final answer visible across trailing files-only sweep group before and after done', async () => {
  const { partitionStageBlocks, visibleAnswer } = await loadChatVisible();
  const g1 = { kind: 'group', id: 'g1', closed: true, line: 'Ran 4 commands, 3 failed', added: 0, removed: 0, files: [] };
  const answer = { kind: 'text', text: 'Here is the generated preview and final summary.' };
  const g2 = { kind: 'group', id: 'g2', closed: true, line: '', added: 0, removed: 0, files: [{ path: 'preview.png', name: 'preview.png', kind: 'image', status: 'created', added: 0, removed: 0 }] };

  // Even for the instant between finishTurn() file sweep and done clearing streaming, the answer does not disappear.
  const midFinish = partitionStageBlocks({ streaming: true, blocks: [g1, answer, g2] }, true);
  assert.deepEqual(midFinish.answer.map(x => x.block), [answer]);
  assert.deepEqual(midFinish.stage.map(x => x.block), [g1, g2]);

  // After done (streaming=false), the answer stays outside StageChecklist and visibleAnswer returns it.
  const finished = partitionStageBlocks({ streaming: false, blocks: [g1, answer, g2] }, true);
  assert.deepEqual(finished.answer.map(x => x.block), [answer]);
  assert.deepEqual(finished.stage.map(x => x.block), [g1, g2]);
  assert.equal(visibleAnswer({ content: answer.text, blocks: [g1, answer, g2] }), answer.text);
});

test('#12823: Chat.tsx includes fallback rendering when grouped stage message has real content but no text block', () => {
  const chatSrc = readFileSync(resolve(root, 'src/screens/Chat.tsx'), 'utf8');
  assert.match(chatSrc, /fallbackAnswerText/);
});
