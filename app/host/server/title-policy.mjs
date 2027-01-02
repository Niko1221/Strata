/**
 * Does the app ask the model for a chat title? (0.2.25, reproc proposal 1b.)
 *
 * The title is a 24-token request sent to the loaded model after the first answer of a new chat. An Inkling-2-Mini engine keeps ONE conversation per
 * request slot, so on a model loaded with one slot that request replaces the chat the agent is working in: the next step reads the whole prompt again
 * (measured on a 12 GB RTX 3060, 11K tokens: 0 of 11,151 cached, 29 s to the first token, against 1.9 s). The app puts a card of 12 GB on one slot.
 * With one slot the app keeps the provisional title (the start of the first message) instead, unless the engine says it parks conversations in host RAM
 * (`instance.slotCache`, from its INFO line: the title then costs no re-read); with two or more slots the title goes to a slot of its own
 * (serve routes it away from the chat's slot). `STRATA_TITLE_ONE_SLOT=on` asks for the title anyway.
 */
export function skipAutoTitle(instance, env = process.env) {
  if (!instance || typeof instance !== 'object') return false;
  if (String(env?.STRATA_TITLE_ONE_SLOT ?? '').trim().toLowerCase() === 'on') return false;
  if (instance.arch !== 'inkling2_loop') return false;      // other engines keep their conversations in a cache shared by every slot
  if (Number(instance.slotCache) > 0) return false;         // the engine parks the chat before the title would overwrite it, and puts it back (#7620)
  return !(Number(instance.parallel) > 1);
}
