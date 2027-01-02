/**
 * Host RAM for parked conversations on a model with one request slot (0.2.25, reproc proposal 1a, #7620).
 *
 * An Inkling-2-Mini engine keeps one conversation per request slot, and the app puts a 12 GB card on one slot, so a title, a summary request or a helper
 * agent used to wipe the chat the agent works in (30 to 46 s of re-reading at 11 to 16K tokens). With `slot_cache_mib` in the run config the engine parks
 * the conversation in host RAM first and puts it back (serve passes `--slot-cache-mib`, and only to an engine that has it). The K/V is about 16.9 KB a
 * token at FP8: 11K tokens are 0.26 GiB, 100K about 1.7 GiB. The engine allocates nothing until it parks.
 *
 * The budget is a ceiling, not a reservation: a quarter of the RAM the app does not already count for the model's experts is too much to promise, so the
 * budget is small and tiered by the PC's RAM. A person's own value (including 0) is kept exactly.
 */

/** The budget in MiB for a model loaded with `parallel` slots on a PC with `ramGb` of RAM; `configured` is the run config's own `slot_cache_mib`. */
export function slotCacheMib({ parallel = 1, ramGb = 0, configured } = {}) {
  if (configured !== undefined && configured !== null) {
    const n = Number(configured);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : 0;
  }
  if (Number(parallel) > 1) return 0;            // with two or more slots the helper request has a slot of its own (serve routes it there)
  const ram = Number(ramGb);
  if (!Number.isFinite(ram) || ram <= 0) return 0;
  if (ram >= 48) return 4096;
  if (ram >= 24) return 2048;
  return 0;                                      // under 24 GB the experts need the RAM
}
