/**
 * #11352: Per-chat attachment isolation.
 * Pending and uploading file attachments are keyed by chatId so switching from Chat A to Chat B
 * (or navigating away to Models and back) before sending or before an upload completes never loses
 * Chat A's files and never drops Chat A's upload into Chat B.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const read = p => readFileSync(here(`../${p}`), 'utf8');

async function loadModule() {
  const result = await build({
    entryPoints: [here('../src/lib/chat-attachments.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') },
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

test('#11352: attachments stay isolated per chat across chat switches and unmount/remount', async () => {
  const att = await loadModule();
  att.clearChatAttachments('chatA');
  att.clearChatAttachments('chatB');

  const txt = att.addChatAttachment({ name: 'notes.txt', kind: 'text', content: 'hello A' }, 'chatA');
  const pdf = att.addChatAttachment({ name: 'spec.pdf', kind: 'pdf' }, 'chatA');

  // Switch to Chat B: B has zero attachments; A keeps both.
  assert.deepEqual(att.getChatAttachments('chatB'), []);
  assert.deepEqual(att.getChatAttachments('chatA').map(a => a.name), ['notes.txt', 'spec.pdf']);

  // Add separate file in Chat B.
  att.addChatAttachment({ name: 'b.md', kind: 'text', content: 'hello B' }, 'chatB');
  assert.deepEqual(att.getChatAttachments('chatA').map(a => a.name), ['notes.txt', 'spec.pdf']);
  assert.deepEqual(att.getChatAttachments('chatB').map(a => a.name), ['b.md']);

  // Remove one attachment from A does not affect B.
  att.removeChatAttachment(txt.id, 'chatA');
  assert.deepEqual(att.getChatAttachments('chatA').map(a => a.id), [pdf.id]);
  assert.deepEqual(att.getChatAttachments('chatB').map(a => a.name), ['b.md']);

  // Deleting Chat B drops only Chat B's queue.
  att.dropChatAttachmentQueue('chatB');
  assert.deepEqual(att.getChatAttachments('chatB'), []);
  assert.deepEqual(att.getChatAttachments('chatA').map(a => a.name), ['spec.pdf']);

  att.clearChatAttachments('chatA');
  assert.deepEqual(att.getChatAttachments('chatA'), []);
});

test('#11352: late-finishing upload started in Chat A while user is on Chat B attaches only to Chat A', async () => {
  const att = await loadModule();
  att.clearChatAttachments('chatA');
  att.clearChatAttachments('chatB');

  let activeChatId = 'chatA';
  const targetChatId = activeChatId; // captured when upload starts
  const finishUpload = att.beginChatUpload(targetChatId);

  // User switches to Chat B while Chat A's PDF upload is still in flight.
  activeChatId = 'chatB';
  assert.equal(activeChatId, 'chatB');

  // Simulated async upload resolves later.
  await new Promise(r => setTimeout(r, 15));
  att.addChatAttachment({ name: 'late.pdf', kind: 'pdf' }, targetChatId);
  finishUpload();

  // Chat B never receives Chat A's upload; Chat A has it ready when user returns.
  assert.deepEqual(att.getChatAttachments('chatB'), [], 'Chat B stays completely clean');
  assert.deepEqual(att.getChatAttachments('chatA').map(a => a.name), ['late.pdf'], 'Chat A receives its late upload');
  att.clearChatAttachments('chatA');
});

test('#11352: Chat.tsx and ComposerControls.tsx wire per-chat attachment isolation cleanly', () => {
  const chatSrc = read('src/screens/Chat.tsx');
  const controlsSrc = read('src/components/ComposerControls.tsx');
  const storeSrc = read('src/lib/store.ts');

  assert.match(chatSrc, /useChatAttachments\(chatId\)/);
  assert.doesNotMatch(chatSrc, /setAttachedFiles\(\[\]\)/, 'switching chats never wipes pending attachments');
  assert.match(controlsSrc, /const targetChatId = session\?\.id \?\? null;/);
  assert.match(controlsSrc, /const finishUpload = beginChatUpload\(targetChatId\);/);
  assert.match(controlsSrc, /uploadChatFile\(file, targetChatId\)/);
  assert.match(controlsSrc, /attachFileLatest\.current\(\{ name: saved\.name, kind: 'pdf' \}, targetChatId\)/);
  assert.match(controlsSrc, /attachLatest\.current\([\s\S]*?, targetChatId\)/);
  assert.match(storeSrc, /dropChatAttachmentQueue\(id\)/);
});
