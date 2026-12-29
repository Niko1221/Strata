/** A closing page can see a connection error just after its final streaming
 * checkpoint lands. An identical host checkpoint is already a safe base for
 * reconnecting. Never infer ownership from a timestamp or a text prefix. */
export function sameInterruptedSnapshot(copy, host) {
  if (!copy?.id || copy.id !== host?.id || copy.summary || host.summary ||
      !Array.isArray(copy.messages) || !Array.isArray(host.messages) ||
      copy.messages.length !== host.messages.length) return false;
  const local = copy.messages.at(-1), saved = host.messages.at(-1);
  if (local?.role !== 'assistant' || saved?.role !== 'assistant' ||
      typeof local.id !== 'string' || !local.id || local.id !== saved.id ||
      typeof local.requestId !== 'string' || !local.requestId || local.requestId !== saved.requestId ||
      saved.streaming !== true || saved.error || saved.interrupted ||
      (local.streaming !== true && local.interrupted !== true) || (local.error && !local.interrupted) ||
      [local, saved].some(m => m.stopped || m.unsent || m.completedAt != null)) return false;

  const metadata = ({ messages, updatedAt, lastReadAt, ...rest }) => JSON.stringify(rest);
  // Unmounting while reasoning folds its start timestamp into elapsed time.
  // The text and all tool/permission state must still match exactly.
  const reply = ({ streaming, interrupted, error, completedAt, reasoningStartedAt, reasoningMs, ...rest }) => JSON.stringify(rest);
  if (metadata(copy) !== metadata(host) || reply(local) !== reply(saved)) return false;
  for (let i = 0; i < copy.messages.length - 1; i++) {
    if (JSON.stringify(copy.messages[i]) !== JSON.stringify(host.messages[i])) return false;
  }
  return true;
}
