// Cordis plugin for the supervised Strata runtime. No network listener and
// no model-visible tools. Wait until after approval to take a file baseline.
import { randomUUID } from 'node:crypto';
export const name = 'strata-workspace';
export const inject = ['tools'];
// Also job_output when it does not wait. The command it waits for can still write files.
const readOnly = new Set([
  'read', 'read_image', 'glob', 'grep', 'web_fetch', 'web_search', 'ask_user_question',
  'read_batch', 'find_tools', 'result_range', 'list_subagent_models', 'list_agents', 'get_goal',
  'todo_write', 'job_output', 'job_list', 'working_directory', 'present',
]);

export function apply(ctx) {
  if (!process.connected || !process.send) throw Error('Strata Harness needs its host connection.');
  const pending = new Map();
  function receive(message) {
    if (message?.type === 'strata/tracking-ready') pending.get(message.id)?.();
  }
  function disconnect() {
    for (const done of pending.values()) done();
    // An orphaned agent may otherwise continue executing tools after a host crash.
    process.kill(process.pid, 'SIGTERM');
  }
  process.on('message', receive);
  process.once('disconnect', disconnect);
  ctx.effect(() => () => {
    process.off('message', receive);
    process.off('disconnect', disconnect);
    for (const done of pending.values()) done();
  });
  ctx.on('tools/execute', async (exec, next) => {
    if (!process.connected) throw Error('The Strata host disconnected.');
    const sessionId = exec.agent?.session?.id;
    if (sessionId && (!readOnly.has(exec.name) || exec.name === 'job_output' && exec.arguments?.wait === true)) {
      // Only a session ID and an ephemeral acknowledgement ID cross the pipe.
      // The host chooses the actual folder from its own active turn.
      await new Promise(resolve => {
        const id = randomUUID();
        const finish = () => { clearTimeout(timeout); pending.delete(id); resolve(); };
        const timeout = setTimeout(finish, 4000);
        pending.set(id, finish);
        process.send({ type: 'strata/before-tool', sessionId, id }, error => { if (error) finish(); });
      });
      if (!process.connected || exec.signal?.aborted) throw Error('This action was interrupted before execution.');
    }
    return next();
  });
}
