import { useEffect, useSyncExternalStore } from 'react';
import { readLines, sayLines, type AppLine } from './app-lines';
import type { Notice } from './attention';
import { api } from './client';
import { tr } from './i18n';

/** Nobody answered in time (server/agent/goal-chain.mjs). call: a yes lets exactly this call go once; else it is a question in words. right: a yes can count for all these goals. */
export interface GoalAsk { id: string; seq: number; call: boolean; right: 'edits' | 'check' | null; text: string; detail: string }
/** A chat's goal as the host reports it, which owns it. */
export interface Goal {
  id?: string;
  objective: string;
  phase: 'active' | 'paused' | 'blocked' | 'complete';
  round: number;
  maxRounds: number;
  blocked?: string;
  /** `blocked` is a sentence of the app: its key. */
  blockedKey?: string;
  /** While a plan runs: which step the goal is on. */
  step?: { index: number; total: number; text: string };
  /** An old goal that is over: what the last line of the chat says (`why`, `said`). A goal of the engine (server/agent/goal-view.mjs): its word, why, and which buttons do something now. */
  word?: string; why?: string; said?: AppLine[]; can?: { pause?: boolean; resume?: boolean; edit?: boolean; /** The words of the button with which the app looks for the next goal. */ seek?: string }; /** How many goals of the list are not over. */ open?: number; since?: number; asks?: GoalAsk[]; /** checks: the goal that the app goes through once more. */ of?: number;
  /** Its list: part of the open goal, how many ended how, what comes next, why nothing is saved. rev changes when the page of the goals has to ask again. */
  run?: { id: string; part: number; ends: Record<string, number>; next: { seq: number; text: string }[]; unsaved?: string; /** What comes behind the list, when the person chose it. */ seek?: 'look' | 'better'; /** false: the person wants no second look at each goal. */ again?: boolean; rev: string };
}

export const WORDS: Record<string, string> = { 'needs you': 'Needs you', 'not reached': 'Not reached', proved: 'Proved', own: 'Passed its own test', broke: 'Nothing broke', look: 'Please look', answer: 'Answer only', waits: 'Waiting', works: 'Working', paused: 'Paused', reached: 'Reached', 'please look': 'Please look', 'taken back': 'Taken back', looks: 'Looking for the next improvement', checks: 'Checks goal {0} once more', rests: 'Resting' };
/** "Needs you: 1 · Proved: 2", in the order of WORDS: on a narrow window the end is cut. */
export const endsText = (ends: Record<string, number> = {}) => Object.keys(WORDS).filter(k => ends[k]).map(k => `${tr(WORDS[k])}: ${ends[k]}`).join(' · ');

let asked = 0;
/** For a person who looks elsewhere, three things only: a goal needs them (at most once an hour), the goals paused by themselves, the list is done. */
export function goalNotice(before: Goal | null, after: Goal | null, now = Date.now()): Notice | null {
  if (!before?.run || !after?.run || before.run.id !== after.run.id) return null;
  const open = (g: Goal) => !!(g.can?.pause || g.can?.resume), needs = (g: Goal) => g.run?.ends['needs you'] ?? 0;
  if (open(before) && !open(after)) return { title: tr('The list of goals is done'), body: endsText(after.run.ends) };
  if (after.word === 'paused' && before.word !== 'paused' && !after.why?.startsWith('You ')) return { title: tr('The goals are paused'), body: sayLines(after.why ?? '', after.said) };
  if (needs(after) <= needs(before) || now - asked < 3_600_000) return null;
  asked = now;
  return { title: tr('Strata needs your answer'), body: endsText({ 'needs you': needs(after) }) };
}

const goals = new Map<string, Goal>();
const reading = new Map<string, symbol>();
const listeners = new Set<() => void>();
const emit = () => listeners.forEach(fn => fn());
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; };

/** Anything else than a goal means "no goal". */
export function readGoal(raw: unknown): Goal | null {
  if (!raw || typeof raw !== 'object') return null;
  const g = raw as Record<string, unknown>, { phase } = g;
  if (typeof g.objective !== 'string' || !g.objective || !['active', 'paused', 'blocked', 'complete'].includes(String(phase))) return null;
  return {
    ...(typeof g.id === 'string' ? { id: g.id } : {}),
    objective: g.objective, phase: phase as Goal['phase'],
    round: Number(g.round) || 0, maxRounds: Number(g.maxRounds) || 0,
    ...(typeof g.blocked === 'string' && g.blocked ? { blocked: g.blocked } : {}), ...(typeof g.blockedKey === 'string' ? { blockedKey: g.blockedKey } : {}),
    ...readStep(g.step),
    ...(typeof g.why === 'string' && !g.word ? { why: g.why, said: readLines(g) } : {}),
    ...(g.run && typeof g.run === 'object' ? { run: readRun(g.run as Record<string, any>) } : {}),
    ...(typeof g.word === 'string' && g.can && typeof g.can === 'object' ? { word: g.word, can: g.can as Goal['can'], open: Number(g.open) || 0, ...(typeof g.of === 'number' ? { of: g.of } : {}), ...(typeof g.since === 'number' ? { since: g.since } : {}), ...(typeof g.why === 'string' ? { why: g.why, said: readLines(g) } : {}), ...((g.run as { asks?: GoalAsk[] } | null)?.asks?.length ? { asks: (g.run as { asks: GoalAsk[] }).asks } : {}) } : {}),
  };
}

const readRun = (r: Record<string, any>): Goal['run'] => ({ id: String(r.id), part: Number(r.part) || 1, ends: r.ends ?? {}, next: Array.isArray(r.next) ? r.next : [], ...(r.unsaved ? { unsaved: String(r.unsaved.why ?? r.unsaved.code) } : {}), ...(r.seek ? { seek: r.seek } : {}), ...(r.again === false ? { again: false } : {}), rev: JSON.stringify([r.id, r.state, r.at, r.ends]) });

function readStep(raw: unknown): { step?: Goal['step'] } {
  if (!raw || typeof raw !== 'object') return {};
  const s = raw as Record<string, unknown>;
  const index = Number(s.index), total = Number(s.total);
  return index > 0 && total >= index ? { step: { index, total, text: typeof s.text === 'string' ? s.text : '' } } : {};
}

export function applyGoalFrame(chatId: string, raw: unknown) {
  reading.delete(chatId);
  const goal = readGoal(raw);
  const before = goals.get(chatId);
  if (before?.word !== goal?.word && typeof window !== 'undefined') window.dispatchEvent?.(new Event('strata:goals'));   // the task board asks the host at once (board-source.ts)
  if (!goal) { if (goals.delete(chatId)) emit(); return; }
  if (before && JSON.stringify(before) === JSON.stringify(goal)) return;
  goals.set(chatId, goal);
  emit();
}

/** The host starts the goal again. */
export async function answerGoal(chatId: string, id: string, answer: { yes: boolean; goals?: boolean; text?: string }) {
  applyGoalFrame(chatId, (await api.post<{ goal: unknown }>('/api/goal/answer', { chatId, id, ...answer })).goal);
}

export const goalOf = (chatId: string | null | undefined): Goal | null => (chatId ? goals.get(chatId) ?? null : null);

export function useGoal(chatId: string | null | undefined, refresh = true): Goal | null {
  const goal = useSyncExternalStore(subscribe, () => goalOf(chatId), () => null);
  useEffect(() => { if (refresh && (chatId || engine === undefined)) void loadGoal(chatId ?? ''); }, [chatId, refresh]);
  return goal;
}

export async function loadGoal(chatId: string) {
  const read = Symbol();
  reading.set(chatId, read);
  try {
    const { goal, engine: on } = await api.get<{ goal: unknown; engine?: boolean }>(`/api/goal?chatId=${encodeURIComponent(chatId)}`);
    engine = on === true;
    if (reading.get(chatId) === read) applyGoalFrame(chatId, goal);
  }
  catch { /* an older host has no goal route: no bar */ }
  finally { if (reading.get(chatId) === read) reading.delete(chatId); }
}

/** Does the host run goals with the engine? Else /goal is what it was. */
let engine: boolean | undefined;
export const goalEngine = () => engine === true;

/** The page of the goals, or the start card: one of them is open, in one chat. */
let sheet: { chat: string; card: boolean } | null = null;
export const openGoals = (chat: string, card = !goals.get(chat)?.run) => { sheet = { chat, card }; emit(); };
export const closeGoals = () => { sheet = null; emit(); };
export const useGoalSheet = () => useSyncExternalStore(subscribe, () => sheet, () => null);

export interface GoalDraft { wish: string; more: string; check: string; rules: string }
/** The start card as the words that a person would type: the host reads both the same way (goal-words.mjs). The sign in front has no width: a goal comes and no command, also with "stop the timer". */
export function goalLine({ wish, more, check, rules }: GoalDraft): string {
  const lines = (text: string) => text.split('\n').map(l => l.trim()).filter(Boolean), next = lines(more), first = wish.trim(), test = check.trim() && `check: ${check.trim()}`;
  const hold = lines(rules).map((r, i) => (i ? '' : 'Rules:\n') + `- ${r}`), points = [first, ...next].map((g, i) => `${i + 1}. ${g.replace(/\n/g, '\n   ')}`);
  return '/goal \u200b' + (next.length ? [test, ...hold, hold.length && 'Goals:', ...points] : [first, test, ...hold]).filter(Boolean).join('\n');
}

/** was: the words that a dialog began with. */
export async function goalAction(chatId: string, action: 'pause' | 'edit' | 'clear' | 'look', text?: string, goalId = goals.get(chatId)?.id, was?: string) {
  const result = await api.post<{ goal: unknown }>(`/api/goal/${action}`, { chatId, ...(goalId ? { goalId } : {}), ...(text !== undefined ? { text } : {}), ...(was !== undefined ? { was } : {}) });
  applyGoalFrame(chatId, result.goal);
}
