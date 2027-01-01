import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { ActivityGroups } from '../server/agent/deliverables.mjs';
import { AGENT_PROMPT } from '../server/agent/preset.mjs';

async function loadTs(relPath) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(`../src/${relPath}`, import.meta.url))],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    loader: { '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

globalThis.window ??= globalThis;
globalThis.localStorage ??= { getItem: () => null, setItem: () => {} };
globalThis.navigator ??= { language: 'en' };

test('AGENT_PROMPT discourages single-tool filler narration and promotes todo_write stages within length cap', () => {
  assert.ok(AGENT_PROMPT.length < 1600, `AGENT_PROMPT must stay <1600 chars, got ${AGENT_PROMPT.length}`);
  assert.match(AGENT_PROMPT, /Do not narrate each single tool call/);
  assert.match(AGENT_PROMPT, /todo_write/);
});

// #8170 / #8141 / #8109: since 0.2.27 the prompt said "Never narrate single tool calls" and "share only short bullet findings"; after a chain of tool calls the
// model then often ended the turn with nothing ("assistant stopped without a final reply"). The prompt must ask for a written answer at the end, and must not
// tell the model to stay silent.
test('AGENT_PROMPT asks for a final written answer after tool work and never tells the model to say nothing', () => {
  assert.match(AGENT_PROMPT, /always end with a short written answer/);
  assert.match(AGENT_PROMPT, /Never end a turn right after a tool result/);
  assert.doesNotMatch(AGENT_PROMPT, /Never narrate single tool calls/);
  assert.doesNotMatch(AGENT_PROMPT, /share only short bullet findings/);
});

test('ActivityGroups maps strata-visual-browser & workspace_search properly and skips todo_write noise', () => {
  const frames = [];
  const groups = new ActivityGroups({ emit: f => frames.push(f) });
  groups.card({ id: 'c1', name: 'todo_write', state: 'done' });
  assert.equal(frames.length, 0, 'todo_write does not create "Used 1 tool" clutter');

  groups.card({ id: 'c2', name: 'mcp__strata-visual-browser__open', state: 'done' });
  groups.card({ id: 'c3', name: 'mcp__strata-visual-browser__inspect_design', state: 'done' });
  groups.card({ id: 'c4', name: 'mcp__strata-memory__workspace_search', state: 'done' });
  groups.end();

  const last = frames.at(-1);
  assert.equal(last.counts.browser, 2);
  assert.equal(last.counts.search, 1);
  assert.equal(last.counts.other ?? 0, 0);
});

test('deriveStages extracts explicit todo_write stages and falls back cleanly on >=3 tool sequences', async () => {
  const S = await loadTs('components/StageChecklist.tsx');

  // Below 3 tools without todo_write: stays minimal (null)
  assert.equal(S.deriveStages([
    { id: '1', name: 'read', args: {}, preview: '', effect: '', scope: 'read', state: 'done' },
  ], true), null);

  // Explicit todo_write stages
  const fromTodos = S.deriveStages([
    {
      id: 't1',
      name: 'todo_write',
      args: {
        todos: [
          { content: 'Plan voxel renderer', status: 'completed' },
          { content: 'Build sparrow.html', status: 'in_progress' },
          { content: 'Verify in browser', status: 'pending' },
        ],
      },
      preview: '',
      effect: '',
      scope: 'read',
      state: 'done',
    },
  ], true);
  assert.equal(fromTodos.items.length, 3);
  assert.equal(fromTodos.doneCount, 1);
  assert.equal(fromTodos.activeIndex, 1);
  assert.equal(fromTodos.activeTitle, 'Build sparrow.html');

  // Auto-derived stages when model executes >= 3 non-todo tools
  const auto = S.deriveStages([
    { id: 'a1', name: 'read', args: {}, preview: '', effect: '', scope: 'read', state: 'done', durationMs: 1200 },
    { id: 'a2', name: 'write', args: {}, preview: '', effect: '', scope: 'write', state: 'done', durationMs: 8400 },
    { id: 'a3', name: 'mcp__strata-visual-browser__open', args: {}, preview: '', effect: '', scope: 'connected', state: 'running' },
  ], true);
  assert.equal(auto.items.length, 3);
  assert.equal(auto.activeIndex, 2);
  assert.match(auto.activeTitle, /Verify in browser/);
  assert.equal(S.formatStageDuration(4167_000), '1h 09m');
});

test('live-status replaces passive Waiting for the model with active stage/engine feedback and formats hours', async () => {
  const L = await loadTs('lib/live-status.ts');
  const waitingFrame = { seq: 1, phase: 'waiting', code: 'model-working', text: 'Working out the next step…', elapsedMs: 0, receivedAt: 0 };

  assert.equal(L.statusWords(waitingFrame), 'Waiting for the model…', 'legacy unit contract preserved');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { enginePhase: 'prompt' }), 'Reading context…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { stageTitle: 'Verify in browser & preview' }), 'Verify in browser & preview…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { enginePhase: 'generating' }), 'Generating next step…');
  assert.equal(L.activeStatusWords(waitingFrame, 0, { stalledSec: 52 }), 'No activity for 52s');
  assert.equal(L.formatTurnElapsed(0, 4167_000), '1h 09m');
  assert.equal(L.formatTurnElapsed(0, 64_000), '1m 04s');
});

test('checklists preserve every item and distinguish interrupted, declined and failed outcomes', async () => {
  const { deriveStages, stageLabel } = await loadTs('lib/stage-checklist.ts');
  const checklist = todos => [{id:'todo',name:'todo_write',state:'done',args:{todos}}];
  const ten = Array.from({length:10},(_,i)=>({content:'Item '+(i+1),status:i<8?'done':i===8?'active':'pending'}));
  const live = deriveStages(checklist(ten),true);
  assert.equal(stageLabel(live),'8 of 10 done');
  assert.equal(live.activeTitle,'Item 9');
  assert.equal(deriveStages(checklist(ten),false).items[8].state,'unknown');
  const stopped = deriveStages(checklist([ten[8],ten[9],ten[9]]),false,true);
  assert.equal(stageLabel(stopped),'Stopped · 0 of 3 done');
  assert.equal(stopped.activeTitle,null);
  assert.equal(deriveStages(checklist([ten[9]]),true).activeIndex,-1,'pending is not evidence that work began');
  const receipts = ['done','denied','error'].map((state,i)=>({state,id:String(i),name:'read'}));
  const mixed = deriveStages([...receipts,{...receipts[2],id:'retry',superseded:true}],false);
  assert.equal(stageLabel(mixed),'1 done · 1 declined · 1 failed');
  assert.equal(deriveStages([{...checklist(ten)[0],state:'denied'}],false),null);
});

test('Copy and Quote never include hidden attachments, injected quote prefixes or prior activity', async () => {
  const { visiblePrompt, visibleAnswer, partitionStageBlocks } = await loadTs('lib/chat-visible.ts');
  const attached = {content:'SECRET\nNotes?',promptOffset:7,attachments:[{end:6}]};
  assert.equal(visiblePrompt(attached),'Notes?');
  for(const promptOffset of [undefined, -1, 0, 0.1, 100]) assert.equal(visiblePrompt({...attached,promptOffset}),'');
  assert.equal(visiblePrompt({content:'> Intro\n\nQuestion'}, 'Question'),'Question');
  assert.equal(visibleAnswer({content:'Stored work\nAnswer',finalTextAt:12}),'Answer');
  assert.equal(visibleAnswer({content:'Stored work\nAnswer',blocks:[{kind:'group'},{kind:'text',text:'Answer'}]}),'Answer');

  // #12726 / #12511 / #12507: final reply text stays outside the collapsed StageChecklist even when followed
  // by a trailing tool group, background files-only sweep group, or app notice.
  const g1 = { kind: 'group', id: 'g1', closed: true, line: 'Read 3 files', added: 0, removed: 0, files: [] };
  const g2 = { kind: 'group', id: 'g2', closed: true, line: 'Changed data.json', added: 1, removed: 1, files: [{ path: 'data.json', kind: 'text', action: 'edited' }] };
  const answer = { kind: 'text', text: 'Here is the final answer.' };
  const nudge = { kind: 'text', text: 'Asking the assistant to finish…' };
  const stoppedNotice = { kind: 'text', text: 'The assistant stopped without a final answer.' };
  const appLines = [{ text: 'The assistant stopped without a final answer.', key: 'The assistant stopped without a final answer.' }];

  // #12726 / #12511: tools -> answer -> trailing files/tool group
  const pFiles = partitionStageBlocks({ streaming: false, blocks: [g1, answer, g2] }, true);
  assert.deepEqual(pFiles.stage.map(x => x.index), [0, 2]);
  assert.deepEqual(pFiles.answer.map(x => x.index), [1]);
  assert.equal(visibleAnswer({ content: 'Full turn', blocks: [g1, answer, g2] }), 'Here is the final answer.');

  // #12507: tools -> answer -> tool group -> stopped notice (both answer and notice render below the checklist)
  const pNotice = partitionStageBlocks({ streaming: false, blocks: [g1, answer, g2, stoppedNotice], appLines }, true);
  assert.deepEqual(pNotice.stage.map(x => x.index), [0, 2]);
  assert.deepEqual(pNotice.answer.map(x => x.index), [1, 3]);
  assert.equal(visibleAnswer({ content: 'Full turn', blocks: [g1, answer, g2, stoppedNotice], appLines }), 'Here is the final answer.');

  // Nudge-only text block after answer is not mistaken for the final answer.
  const pNudge = partitionStageBlocks({ streaming: false, blocks: [g1, answer, g2, nudge] }, true);
  assert.deepEqual(pNudge.stage.map(x => x.index), [0, 2]);
  assert.deepEqual(pNudge.answer.map(x => x.index), [1, 3]);
  assert.equal(visibleAnswer({ content: 'Full turn', blocks: [g1, answer, g2, nudge] }), 'Here is the final answer.');

  // While streaming, trailing group keeps everything inside stage to prevent flicker before completion.
  const pStream = partitionStageBlocks({ streaming: true, blocks: [g1, answer, g2] }, true);
  assert.deepEqual(pStream.stage.map(x => x.index), [0, 1, 2]);
  assert.deepEqual(pStream.answer.map(x => x.index), []);
});

test('older/newer pages stay bounded, overlap for anchor restoration and can reach every row', async () => {
  const {messageRange,messagePageAt,PAGE_ROWS,PAGE_STEP} = await loadTs('lib/chat-page.ts');
  for (const size of [0,1,PAGE_ROWS-1,PAGE_ROWS,PAGE_ROWS+1,1000,12345]) {
    const tail = messageRange(size,null);
    assert.equal(tail.end,size);
    assert.equal(tail.newer,false);
    let at = tail;
    while (at.older) {
      const previous = messageRange(size,at.start-PAGE_STEP);
      assert.ok(previous.start<at.start && previous.end>at.start);
      at=previous;
    }
    for (let i=0;i<size;++i) {
      const range = messageRange(size,messagePageAt(i));
      assert.ok(range.start<=i && range.end>i && range.end-range.start<=PAGE_ROWS);
    }
    assert.deepEqual(messageRange(size,null,true), {start:0,end:size,older:false,newer:false});
  }
});

test('edit approvals show only a real replacement, keep the full change and avoid misleading path-only comparisons', async () => {
  const {approvalChange} = await loadTs('lib/approvals.ts');
  const edit={scope:'write',name:'edit',preview:'notes.md',target:'notes.md'};
  assert.equal(approvalChange(edit).excerpt,undefined);
  assert.equal(approvalChange({...edit,scope:'shell'}),null);
  const changed=approvalChange({...edit,args:{old_string:'1\n2\n3',new_string:'a\nb\nc'}});
  assert.equal(changed.partial,true);
  assert.equal(changed.excerpt.length,4);
  assert.match(changed.full,/\+ c$/);
  assert.equal(approvalChange({...edit,args:{edits:[]}}).single,false);
});

test('source labels require a successful fetch and distinguish redirects, errors and model-written links', async () => {
  const {sourceEvidence} = await loadTs('lib/chat-sources.ts');
  const tool=(url,result,state='done')=>({name:'web_fetch',args:{url:'https://example.org/'+url},result,state});
  const text='[reference](https://example.org/a#one) [other](https://example.org/a?q=1)';
  assert.deepEqual(sourceEvidence(text),[]);
  assert.deepEqual(sourceEvidence(text,[tool('a','some content'),tool('b','HTTP 403'),tool('c','Final URL: https://other.example.org'),tool('d','blocked','denied')]).map(s=>s.state),
    ['Opened','Failed','Redirected','Declined','Unconfirmed']);
});

test('duplicate folder names show only the distinguishing parent directories',async()=>{
  const {folderLabel}=await loadTs('lib/chat-folder.ts');
  const projects=[{path:'/Work/US/Reports'},{path:'/Work/EU/Reports'},{path:'/Work/Notes'}];
  assert.equal(folderLabel(projects[0].path,projects),'US/Reports');
  assert.equal(folderLabel(projects[2].path,projects),'Notes');
  assert.equal(folderLabel('C:\\Work\\Reports',[{path:'D:\\Work\\Reports'}]),'C:/Work/Reports');
});

test('numbered URLs and Markdown citations count actual opened pages only', async () => {
  const {webSummary} = await loadTs('lib/chat-sources.ts');
  const opened = host => ({name:'web_fetch',args:{url:'https://'+host+'.test/june'},result:'June updates',state:'done'});
  const text = [
    '1. City rail - https://rail.test/june#results',
    '2. Weather report - https://weather.test/june.',
    '[Rail](https://rail.test/june) and `https://code.test`',
    '~~~text', 'https://code.test/extra', '~~~',
    '![example](https://image.test/picture.png)',
  ].join('\n');
  const summary = webSummary(text,[opened('rail'),opened('board')]);
  assert.equal(summary.cited,true);
  assert.equal(summary.opened,1);
  assert.deepEqual(summary.primary.map(s=>[s.url,s.state]),[
    ['https://rail.test/june','Opened'],['https://weather.test/june','Unconfirmed'],
  ]);
  assert.deepEqual(summary.other.map(s=>s.url),['https://board.test/june']);
  assert.equal(webSummary('No references',[opened('rail')]).cited,false);
  assert.equal(webSummary(text,[{...opened('rail'),superseded:true}]),null);
});
