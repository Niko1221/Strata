/**
 * A scheduled task as the agent: a Harness session of its own, under the mode the task was given, tools included.
 *
 * Nobody is at the screen when it runs, so a request for approval is answered "no" at once and reported in the result: nothing is
 * changed without a person saying yes. (Plan changes nothing; Manual therefore stops at the first change and says what it was; Bypass
 * is full access and asks nothing.) Every run starts a fresh session, so yesterday's run does not fill today's context.
 */
import { taskReport } from '../task-report.mjs';

/**
 * @param {{agent: object, choice: () => ({instanceId:string}|{connectionId:string, modelId:string}|null), workspace: string}} deps `choice` names the model the task runs on
 * @returns {(task: object, signal?: AbortSignal) => Promise<{text:string, attention:string|null, demo:boolean, modelLabel:string|null, mode:string|null, files:Array}|null>} null = no local model is ready (the caller falls back)
 */
export function createAgentTaskRunner({ agent, choice, workspace }) {
  return async function runAgentTask(task, signal) {
    signal?.throwIfAborted();
    const model = choice(task);
    if (!model) return null;
    const chatId = `task:${task.id}`;
    const cards = new Map();
    let text = '', failure = null, modelLabel = null, mode = null, stoppedCommands = [];
    const files = new Map();
    const evidence = () => ({ modelLabel, mode, files: [...files.values()], stoppedCommands });
    const stop = () => void agent.stop(chatId).catch(() => {});
    signal?.addEventListener('abort', stop, { once: true });
    try {
      signal?.throwIfAborted();
      await agent.runTurn({
        chatId, message: task.prompt, workspacePath: workspace, choice: model, mode: task.mode ?? 'plan', history: [],
        onFrame: frame => {
          stoppedCommands = frame.stillRunning ?? stoppedCommands;
          if (frame.type === 'start') {
            modelLabel = frame.model ?? null;
            mode = frame.mode ?? null;
          } else if (frame.type === 'delta') text += frame.text ?? '';
          else if (frame.type === 'resync' && frame.replace) text = frame.content ?? '';
          else if (frame.type === 'error') failure = frame;
          else if (frame.type === 'done' && frame.cancelled) failure = { code: 'INTERRUPTED', message: 'The agent stopped before the task finished.' };
          else if (frame.type === 'deliverable-removed' || (frame.type === 'deliverable' && frame.status === 'deleted')) files.delete(frame.abs);
          else if (frame.type === 'deliverable' && frame.abs && files.size < 30) files.set(frame.abs, { name: frame.name ?? frame.path, path: frame.abs });
          else if (frame.type === 'agent-tool') {
            cards.set(frame.tool.id, { ...(cards.get(frame.tool.id) ?? {}), ...frame.tool });
            if (frame.tool.state === 'proposed') void agent.approve({ chatId, callId: frame.tool.id, approvalKey: frame.tool.approvalKey, decision: 'nobody' }).catch(() => {});
          }
        },
      });
      signal?.throwIfAborted();
      if (failure && failure.code !== 'BLOCKED') {
        throw Object.assign(new Error(failure.message), { code: failure.code });
      }
      const report = taskReport({ text, cards: [...cards.values()], couldAsk: mode !== 'plan' });
      if (failure?.code === 'BLOCKED' && !report.attention) report.attention = failure.message || 'The agent blocked this operation.';
      return { ...report, ...evidence() };
    } catch (error) {
      // Confirmed deliverables remain relevant even if generation later fails
      // or is stopped. Never include a previous answer in that evidence.
      throw Object.assign(new Error(error?.message ?? String(error), { cause: error }), { code: error?.code, taskEvidence: { ...evidence(), text } });
    } finally { signal?.removeEventListener('abort', stop); agent.forget(chatId); }
  };
}
