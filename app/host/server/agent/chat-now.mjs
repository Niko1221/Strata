/**
 * What a chat is at this moment: mode, model, thinking, folder. For everything that begins in it without a message that says so: a goal that starts,
 * that goes on after a pause, or that is typed while a reply runs. Every message and every accepted pick of the mode is told here (`changed` hears the
 * mode). Model and thinking also stand in the saved chat, so a pick there counts without a message. Rules and closed places need no word: the Harness
 * reads them itself (plugins/strata-rules.mjs, strata-gate.mjs).
 */
export function createChatNow({ saved = () => null, localId = () => null, folder = () => null, changed = () => {} } = {}) {
  const told = new Map();
  return {
    /** A message of the person: { choice, mode, thinking, thinkingBudget, workspaceId }. */
    message(chat, now) { told.set(chat, now); changed(chat, now.mode); },
    mode(chat, mode) { told.set(chat, { ...told.get(chat), mode }); changed(chat, mode); },
    /** -> { dir, opts }. `known`: what an open run knew last, for the time before the first message after a restart. opts null = nobody knows: then nothing may start. */
    of(chat, known = null) {
      const x = { ...known, ...told.get(chat) }, kept = saved(chat) ?? {}, remote = 'remoteModel' in kept ? kept.remoteModel : x.choice?.connectionId ? x.choice : null;
      let dir = null; try { dir = folder(chat, x.workspaceId); } catch { /* missing or moved: who needs it says so */ }
      const choice = remote ? { connectionId: String(remote.connectionId), modelId: String(remote.modelId) } : { instanceId: localId() ?? x.choice?.instanceId ?? null };      // a chat on a local model has no model of its own: it takes the one that is chosen in Models
      return { dir, opts: x.mode ? { choice, mode: x.mode, thinking: kept.thinking ?? x.thinking ?? null, thinkingBudget: kept.thinkingBudget ?? x.thinkingBudget ?? 0 } : null };
    },
    forget: chat => { told.delete(chat); },
  };
}
