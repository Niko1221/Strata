// A host process of its own that runs a plan (or a goal) until the test kills it. argv: <data dir> <worker url> <plan|goal>
import { openBridge, wait } from './goals-rig.mjs';
const [dir, url, kind] = process.argv.slice(2);
const r = openBridge({ url }, dir), id = 'k';
if (kind === 'plan') {
  const plan = await r.plan(id, 'P', ['One SCRIPT:goalstep', 'Two SCRIPT:firstslow kill', 'Three SCRIPT:goalstep']);
  r.say(id, { plan: plan.id });
  while (r.bridge.planState(id).steps[1].state !== 'running') await wait(50);
} else {
  const { out } = r.say(id, '/goal Long work SCRIPT:firstslow kill');
  while (!out.some(f => f.type === 'delta' && f.text.includes('w3 '))) await wait(50);
}
await wait(1000);
console.log('READY');
