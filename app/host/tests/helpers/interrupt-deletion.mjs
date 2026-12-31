// Fixture for strata-harness.test.mjs. Only write under an empty scratch path.
import { openChatStore } from '../../server/chat-library.mjs';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { chatLifecycle } from '../../server/agent/chat-lifecycle.mjs';
import { requestReceipts } from '../../server/agent/request-receipts.mjs';
import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dir = join(process.argv[2], 'crash'), root = join(dir, 'agent');
mkdirSync(dir);
const library = await openChatStore({ dir });
const map = {};
for (const id of ['one', 'two']) {
  await library.save(id, JSON.stringify({id, title:id, messages:[]}), {baseRev:0});
  const sessionId = 'session-' + id, path = join(root, 'home/sessions/common', sessionId);
  mkdirSync(path, { recursive:true });
  writeFileSync(join(path, 'session.v4.jsonl'), JSON.stringify({type:'session', id:sessionId, version:4}) + '\n');
  map[id] = {sessionId};
}
writeFileSync(join(root, 'sessions.json'), JSON.stringify(map));
const claims = requestReceipts(root);
claims.reserve('two', 'write').take('two', 'write').dispatch('session-two', 91);
const agent = createAgentBridge({dataDir:dir, localInstances:()=>[], connections:()=>[]});
const life = chatLifecycle({dataDir:dir, library, agent, discard() {
  writeFileSync(join(root, 'harness.pid'), JSON.stringify({pid:process.pid}));
  writeFileSync(join(dir, 'committed'), 'yes', {flush:true});
  process.kill(process.pid, 'SIGKILL');
}});
await life.transition('one', true, () => library.remove('one', {baseRev:1}), true);
