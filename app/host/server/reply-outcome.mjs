/** Host NDJSON done is itself a terminal event. Legacy hosts omitted the reason.
 * An explicit null from the old proxy meant EOF with no verified terminator. */
export function replyOutcome(frame, hasAnswer, hasResult) {
  if (frame.cancelled || ['aborted', 'cancelled', 'canceled', 'stopped'].includes(frame.finishReason)) return 'stopped';
  if (frame.type !== 'done' || frame.noteReason || frame.cut || frame.error ||
      (frame.finishReason !== undefined && frame.finishReason !== 'stop' &&
        !(frame.finishReason === 'tool_calls' && hasResult))) return 'interrupted';
  return hasAnswer || hasResult ? 'complete' : 'interrupted';
}
