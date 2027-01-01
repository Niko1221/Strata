import assert from 'node:assert/strict';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const storage = () => {
  const data = new Map();
  return {
    getItem: key => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, value),
    removeItem: key => data.delete(key),
  };
};

test('New chat resumes only the unsent draft in this workspace and Back requires its original entry', async t => {
  const { outputFiles } = await build({
    stdin: { resolveDir: import.meta.dirname, contents: `
      export { runCommand } from '../src/lib/commands';
      export { getState, newSession, resumeNewDraft, setActiveWorkspace } from '../src/lib/store';
      export { markDraftEntry, newDraftKey } from '../src/lib/composer-draft';
      export { readUiResume } from '../src/lib/ui-resume';
    ` },
    bundle: true, write: false, format: 'esm', platform: 'node',
    alias: { react: fileURLToPath(new URL('./helpers/react-stub.mjs', import.meta.url)) },
  });
  const location = {hash:'#/chat'};
  const history = {state:{other:42}, replaceState(state) { this.state = state; }};
  const sessionStorage = storage();
  const globals = {
    window: {location, history}, location, sessionStorage, localStorage: storage(),
    document: {documentElement:{dataset:{}},hasFocus:()=>true},
    fetch: async () => Response.json({path:'/example',entries:[]}),
  };
  for (const [key, value] of Object.entries(globals)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, {configurable:true, writable:true, value});
    t.after(() => previous ? Object.defineProperty(globalThis, key, previous) : delete globalThis[key]);
  }
  const ui = await import('data:text/javascript;base64,' + Buffer.from(outputFiles[0].text).toString('base64'));
  const first = ui.newSession();
  const draft = ui.newDraftKey(null);
  sessionStorage.setItem(draft, 'Unsent question');
  sessionStorage.setItem('strata.chat-draft.' + first.id, 'Different question');
  assert.equal(ui.resumeNewDraft('history'), false, 'ordinary Chat navigation keeps its selection');
  ui.markDraftEntry(draft);
  assert.equal(history.state.other, 42);
  location.hash = '#/chat/' + first.id;
  assert.equal(ui.resumeNewDraft('history'), false, 'a named conversation always wins');
  location.hash = '#/chat';
  assert.equal(ui.resumeNewDraft('history'), true);
  assert.equal(ui.getState().activeSession, null);
  assert.equal(ui.readUiResume().activeSession, null);
  ui.runCommand('new');
  const second = ui.getState().activeSession;
  assert.ok(second && second !== first.id, 'New from the unsent draft creates an empty conversation');
  ui.runCommand('new');
  assert.equal(ui.getState().activeSession, null);
  assert.equal(ui.getState().sessions.length, 2, 'recovering a draft creates no extra row');
  assert.equal(sessionStorage.getItem('strata.chat-draft.' + first.id), 'Different question');
  assert.equal(sessionStorage.getItem(draft), 'Unsent question');

  ui.setActiveWorkspace('project');
  ui.newSession();
  sessionStorage.setItem(ui.newDraftKey('other'), 'Other project');
  sessionStorage.setItem(ui.newDraftKey('project'), '   ');
  assert.equal(ui.resumeNewDraft('command'), false, 'no fallback to another workspace or the root');
  sessionStorage.setItem(ui.newDraftKey('project'), 'This project');
  assert.equal(ui.resumeNewDraft('history'), false, 'a different workspace owns this entry');
  assert.equal(ui.resumeNewDraft('command'), true);
  history.state = ['opaque state'];
  ui.markDraftEntry(ui.newDraftKey('project'));
  assert.deepEqual(history.state, ['opaque state']);
  sessionStorage.getItem = () => { throw new Error('Storage disabled'); };
  ui.newSession();
  assert.equal(ui.resumeNewDraft('command'), false);
});
