import type { ChatMessage } from './types';

/** What Enter does when the person sends a message while the assistant is still answering (#4783). The web chat page has the same three. */
export type WhileBusy = 'wait' | 'queue' | 'interject';
export const WHILE_BUSY: readonly WhileBusy[] = ['wait', 'queue', 'interject'];
export const validWhileBusy = (value: unknown): value is WhileBusy => WHILE_BUSY.includes(value as WhileBusy);

/**
 * What to do with the message, as one word:
 *  - 'refuse'    Wait: nothing is sent until the answer is done (the message stays in the box, as always);
 *  - 'goal'      Send after, while a goal runs: the host's own queue delivers it between steps (it asks the host first, so this is only a try);
 *  - 'steer'     Send a live message at the assistant's next step, or when the answer is done if there is no live agent.
 */
export type BusyPlan = 'refuse' | 'goal' | 'steer';
export function busyPlan(mode: WhileBusy): BusyPlan {
  return mode === 'queue' ? 'goal' : mode === 'interject' ? 'steer' : 'refuse';
}

/** "/goal pause" and the like act on the running goal. They go to the host at once, whatever the choice is: waiting for the end of the goal they are meant to end makes no sense. */
export const isGoalCommand = (text: string) => /^\/goal(?:\s+(?:pause|stop|clear|complete|status)(?:\s+(?:the\s+)?(?:goal|it|now|please))*[\s.!]*)?$/i.test(text.trim());

/** A command typed beside a file goes out in front of it: behind the text of the file it would be no command. */
export const leadsFiles = (text: string) => /^\/(?:goal|plan|research|time-skip|loop)\b/i.test(text);

/** Permission to advance a local queue exists only at the successful end of its owner turn.
 * Never infer completion from an idle renderer, resumed chat or the absence of an error. */
export function parkedReady(owner: string, active: string | null, turn: {
  confirmed: boolean; contextMatches: boolean; saved: boolean; stopping?: boolean;
  follower?: boolean; uncertain?: boolean;
}): boolean {
  return owner === active && turn.confirmed && turn.contextMatches && turn.saved
    && !turn.stopping && !turn.follower && !turn.uncertain;
}

export function isLiveFollowUp(message: Pick<ChatMessage, 'id' | 'role'>): boolean {
  return message.role === 'user' && message.id.startsWith('steer-');
}
