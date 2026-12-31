/**
 * A stopped chat rests: the end of a command or a helper wakes nobody until the person sends again. The Harness opens such a turn by itself and the host hears of it
 * afterwards, so the Harness holds it before its first request (plugins/strata-hold.mjs, /strata-rest). The host tells it when a chat begins to rest, and when that is over.
 * `c.quietWake`: the chat rests; `c.ownJobs`: the commands that may wake it all the same; `c.resting`: the Harness is being told (the chat says Stopped, and the next message begins, when it has heard).
 */
export function chatRest({ runtime, session, rpc }) {
  /** One word after the other. `cancel`: what the Harness opened by itself a moment ago ends too. */
  function rest(c, cancel) {
    const rt = runtime(), sessionId = session(c), before = c.resting, line = '/strata-rest ' + JSON.stringify(c.quietWake ? { may: [...c.ownJobs], over: c.turn?.requestId ?? c.last?.requestId } : null);   // over: a message that was stopped before the Harness began it
    if (!rt?.hp.running || c.routeGeneration !== rt.generation || !sessionId) return before;
    const ask = (method, args) => rpc(rt, method, args, AbortSignal.timeout(2000)).catch(() => {});
    c.rests = c.quietWake;
    const told = c.resting = Promise.resolve(before).then(() => ask('commands/execute', { agentId: sessionId, line, submittedAttachments: [] }))
      .then(() => cancel && ask('session/cancel', { request: { sessionId } })).then(() => { if (c.resting === told) c.resting = null; });
    return told;
  }
  return {
    /** Stop: no command that runs wakes the chat, also none that the person started. */
    hush(c, cancel) { c.quietWake = true; c.ownJobs = new Set(); return rest(c, cancel); },
    /** After a reply: what holds now. */
    settle(c) { if (c.quietWake || c.rests) void rest(c); },
  };
}
