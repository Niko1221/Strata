/** A loop lives in one window, which holds a lock on it: other windows can tell a loop that is going from one that was left behind. */
const NAME = 'strata-loop-';
const locks = () => (globalThis.navigator as Navigator | undefined)?.locks;

/** Hold the lock of this chat's loop until the returned function is called. */
export function lockLoop(id: string): (() => void) | undefined {
  let release: (() => void) | undefined;
  const released = new Promise<void>(resolve => { release = resolve; });
  if (!locks()) return undefined;
  void locks()!.request(NAME + id, () => released).catch(() => {});
  return release;
}

/** The chats whose loop is going in some window of this browser. */
export async function lockedLoops(): Promise<Set<string>> {
  const held = (await locks()?.query().catch(() => null))?.held ?? [];
  return new Set(held.flatMap(l => l.name?.startsWith(NAME) ? [l.name.slice(NAME.length)] : []));
}
