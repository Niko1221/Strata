import { useEffect, useMemo, useSyncExternalStore } from 'react';
import { boardCards, boardNeedCount, sameRequest, waitingCards, type BoardCard } from './board';
import { boardSource, refreshApprovals, refreshLoops } from './board-source';
import { answerChatTool, getState, liveChatIds, loopChatIds, useStore } from './store';

export function useTaskSnapshot() {
  return useSyncExternalStore(boardSource.subscribe, boardSource.getSnapshot, boardSource.getSnapshot);
}

/** Sidebar badge count only: skips plainLine() regexes and card construction during 11 Hz streaming. */
export function useBoardNeed(): number {
  const shared = useTaskSnapshot();
  const sessions = useStore(s => s.sessions), live = useStore(s => s.liveChats);
  return useMemo(
    () => boardNeedCount({ tasks: shared.tasks, sessions, liveChats: liveChatIds(), loopChats: loopChatIds(), pending: shared.pending, goals: shared.goals, now: Date.now() }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [shared, sessions, live],
  );
}

export function useBoard() {
  const shared = useTaskSnapshot();
  const sessions = useStore(s => s.sessions), activeSession = useStore(s => s.activeSession), live = useStore(s => s.liveChats);
  const board = useMemo(
    () => boardCards({ tasks: shared.tasks, sessions, liveChats: liveChatIds(), loopChats: loopChatIds(), lockedLoops: shared.lockedLoops, pending: shared.pending, goals: shared.goals, activeSession, now: Date.now() }),
    // `live` (how many chats are mid-turn) changes whenever a turn starts or ends; the shared snapshot changes by object identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [shared, sessions, activeSession, live],
  );
  // A loop that just started in another window would be shown as closed until the next look at the locks.
  const unknown = sessions.filter(s => s.loop?.state === 'running' && !shared.lockedLoops.includes(s.id) && !loopChatIds().includes(s.id)).map(s => s.id).join();
  useEffect(() => { if (unknown) void refreshLoops(); }, [unknown]);
  return { board, ...shared };
}

/** Take a new host reading after the click, then compare the currently proposed
 * tool with the one the person reviewed before dispatching the answer. */
export async function answerBoardRequest(shown: BoardCard, approved: boolean, stillOpen: () => boolean) {
  const reading = refreshApprovals();
  if (!reading) return 'unverified';
  await reading;
  const { pending } = boardSource.getSnapshot();
  if (!stillOpen() || !pending) return 'unverified';
  const chat = getState().sessions.find(s => s.id === shown.id);
  const held = pending.find(p => p.chatId === shown.id);
  const current = chat && held && waitingCards(chat, held).find(card => card.key === shown.key);
  if (!shown.approve || !sameRequest(shown, current)) return 'expired';
  const { messageId, toolId } = shown.approve;
  const received = await answerChatTool(shown.id, messageId, toolId, approved, shown.approve.at);
  void refreshApprovals();
  return received ? 'sent' : 'expired';
}
