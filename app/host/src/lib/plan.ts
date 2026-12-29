import { useEffect, useSyncExternalStore } from 'react';
import { type AppLine, readLines } from './app-lines';
import { api, ApiError } from './client';

/** A chat's /plan and its queued messages as the host reports them. Each comes whole every time it changes, in the chat stream and as an event; null or an empty
 * list clears it. The host owns both; every button asks it and draws the answer. */
const PLAN_STATES = ['proposed', 'approved', 'rejected', 'running', 'paused', 'done', 'stopped', 'handed'] as const;
const STEP_STATES = ['pending', 'running', 'done', 'failed', 'skipped'] as const;
export type PlanState = typeof PLAN_STATES[number];
export type StepState = typeof STEP_STATES[number];
export interface PlanStep { id: string; text: string; detail?: string; summary?: string; /** The app's own sentences in the summary. */ said?: AppLine[]; state: StepState }
/** caution: why the app stopped the planning turn early. */
export interface Plan { id: string; title: string; updatedAt?: string; source: 'plan' | 'goal'; state: PlanState; steps: PlanStep[]; caution?: string }
/** held: the goal was stopped, paused or removed, and nothing sends it by itself. */
export interface QueuedMessage { id: string; text: string; deliverAt: 'step' | 'end'; held?: boolean }
export type EditedStep = Pick<PlanStep, 'id' | 'text' | 'detail'>;
// In sync with server/agent/plan.mjs. Text that is too long stays, so that the person can shorten it.
export const planLimits = { steps: 40, text: 140, detail: 220 };
export function stepTooLong(value: string, field: 'text' | 'detail', original?: string) {
  // An existing exact-read rule can add a separate verification suffix to the host's maximum.
  return value !== original && value.trim().length > planLimits[field];
}

export function readPlan(raw: unknown): Plan | null {
  if (!raw || typeof raw !== 'object') return null;
  const p = raw as Record<string, unknown>;
  if (typeof p.id !== 'string' || !p.id || !PLAN_STATES.includes(String(p.state) as PlanState) || !Array.isArray(p.steps)) return null;
  const steps: PlanStep[] = [];
  p.steps.forEach((s, i) => {
    if (!s || typeof s !== 'object') return;
    const r = s as Record<string, unknown>;
    if (typeof r.text !== 'string' || !r.text.trim()) return;
    steps.push({
      id: typeof r.id === 'string' && r.id ? r.id : `s${i + 1}`, text: r.text,
      state: STEP_STATES.includes(String(r.state) as StepState) ? r.state as StepState : 'pending',
      ...(typeof r.detail === 'string' && r.detail ? { detail: r.detail } : {}),
      ...(typeof r.summary === 'string' && r.summary ? { summary: r.summary, ...(Array.isArray(r.said) ? { said: readLines(r) } : {}) } : {}),
    });
  });
  if (!steps.length) return null;
  return { ...(typeof p.updatedAt === 'string' ? { updatedAt: p.updatedAt } : {}), ...(typeof p.caution === 'string' ? { caution: p.caution } : {}), id: p.id, title: typeof p.title === 'string' ? p.title : '', source: p.source === 'goal' ? 'goal' : 'plan', state: p.state as PlanState, steps };
}

export function readQueue(raw: unknown): QueuedMessage[] {
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((q): QueuedMessage[] => {
    if (!q || typeof q !== 'object') return [];
    const r = q as Record<string, unknown>;
    return typeof r.id === 'string' && r.id && typeof r.text === 'string' && r.text
      ? [{ id: r.id, text: r.text, deliverAt: r.deliverAt === 'end' ? 'end' : 'step', ...(r.held === true ? { held: true } : {}) }] : [];
  });
}

const plans = new Map<string, Plan>();
// Edits that are not saved outlive a look into another chat. They are neither sent nor stored.
export const planDrafts = new Map<string, { planId: string; revision: string; steps: EditedStep[] }>();
const notStarted = new Map<string, Plan>();
const queues = new Map<string, QueuedMessage[]>();
// The newest read of a chat counts, and an event makes one that is under way worthless, also when it reports an empty list.
const planReads = new Map<string, symbol>();
const queueReads = new Map<string, symbol>();
const listeners = new Set<() => void>();
const emit = () => listeners.forEach(fn => fn());
const subscribe = (fn: () => void) => { listeners.add(fn); return () => { listeners.delete(fn); }; };

export function applyPlanFrame(chatId: string, raw: unknown) {
  const plan = readPlan(raw), before = plans.get(chatId);
  if (plan && before?.id === plan.id && before.updatedAt && plan.updatedAt && before.updatedAt > plan.updatedAt) return;
  planReads.delete(chatId);
  if (before && JSON.stringify(before) === JSON.stringify(plan)) return;
  notStarted.delete(chatId);
  if (plan?.state !== 'proposed' && plan?.state !== 'approved') planDrafts.delete(chatId);
  if (!plan) { if (plans.delete(chatId)) emit(); return; }
  plans.set(chatId, plan);
  emit();
}

/** Approved by the host, but nothing began here. */
export function planNotStarted(chatId: string, planId: string) {
  const plan = plans.get(chatId);
  if (plan && plan.id === planId && plan.state === 'approved') { notStarted.set(chatId, plan); emit(); }
}

export function usePlanNotStarted(chatId: string, plan: Plan) {
  return useSyncExternalStore(subscribe, () => notStarted.get(chatId) === plan, () => false);
}

export function applyQueueFrame(chatId: string, raw: unknown) {
  queueReads.delete(chatId);
  const items = readQueue(raw), before = queues.get(chatId) ?? [];
  if (JSON.stringify(before) === JSON.stringify(items)) return;
  if (items.length) queues.set(chatId, items); else queues.delete(chatId);
  emit();
}

const NONE: QueuedMessage[] = [];
export const planOf = (chatId: string | null | undefined): Plan | null => (chatId ? plans.get(chatId) ?? null : null);
export const queueOf = (chatId: string | null | undefined): QueuedMessage[] => (chatId ? queues.get(chatId) ?? NONE : NONE);

export function usePlan(chatId: string | null | undefined): Plan | null {
  const plan = usePlanQuiet(chatId);
  useEffect(() => { if (chatId) void loadPlan(chatId); }, [chatId]);
  return plan;
}

export function useQueue(chatId: string | null | undefined): QueuedMessage[] {
  const items = useSyncExternalStore(subscribe, () => queueOf(chatId), () => NONE);
  useEffect(() => { if (chatId) void loadQueue(chatId); }, [chatId]);
  return items;
}

export async function loadPlan(chatId: string) {
  const read = Symbol();
  planReads.set(chatId, read);
  try {
    const { plan } = await api.get<{ plan: unknown }>(`/api/plan?sessionId=${encodeURIComponent(chatId)}`);
    if (planReads.get(chatId) === read) applyPlanFrame(chatId, plan);
  }
  catch { /* an older host has no plan route: no plan */ }
  finally { if (planReads.get(chatId) === read) planReads.delete(chatId); }
}

/** A late answer is dropped when a newer event or request was there. */
async function queueSnapshot(chatId: string, request: () => Promise<{ queue: unknown; message?: unknown; command?: string }>) {
  const read = Symbol();
  queueReads.set(chatId, read);
  try {
    const answer = await request(), { queue, message } = answer;
    if (answer.command) return answer;   // a command to the goal that runs: nothing waits
    if (queueReads.get(chatId) === read) applyQueueFrame(chatId, queue);
    return message;
  }
  finally { if (queueReads.get(chatId) === read) queueReads.delete(chatId); }
}

export async function loadQueue(chatId: string) {
  try { await queueSnapshot(chatId, () => api.get(`/api/chat/queue?sessionId=${encodeURIComponent(chatId)}`)); }
  catch { /* an older host has no queue route: nothing queued */ }
}

async function changePlan(chatId: string, planId: string, action: 'approve' | 'edit' | 'reject', steps?: EditedStep[]) {
  const before = plans.get(chatId);
  if (before && before.id !== planId) throw new Error('Review the latest plan before continuing.');
  try {
    const result = await api.post<{plan: unknown; prompt?: string}>('/api/plan/' + action, {
      sessionId: chatId, planId, expectedUpdatedAt: before?.updatedAt, steps,
    });
    const latest = plans.get(chatId);
    if (latest !== before && (!latest || latest.id !== planId)) throw new Error('Review the latest plan before continuing.');
    applyPlanFrame(chatId, result.plan);
    return result;
  } catch (e) {
    if (e instanceof ApiError && e.status === 409) await loadPlan(chatId);
    throw e;
  }
}

export function validSteps(plan: Plan, steps: EditedStep[]) {
  return steps.length > 0 && steps.length <= planLimits.steps && steps.every(step => {
    const original = plan.steps.find(s => s.id === step.id);
    return step.text.trim() && !stepTooLong(step.text, 'text', original?.text)
      && !stepTooLong(step.detail ?? '', 'detail', original?.detail);
  });
}

export async function planEdit(chatId: string, plan: Plan, input: EditedStep[]) {
  if (plans.get(chatId) && plans.get(chatId) !== plan) throw new Error('Review the latest plan before continuing.');
  if (!validSteps(plan, input)) throw new Error('Check the step and character limits before saving.');
  await changePlan(chatId, plan.id, 'edit', input.map(({ id, text, detail }) => ({ id, text: text.trim(), detail: detail?.trim() })));
}

export async function planReject(chatId: string, planId: string) {
  await changePlan(chatId, planId, 'reject');
}

/** The caller sends the message that carries it out as an ordinary turn. */
export async function planApprove(chatId: string, planId: string): Promise<{ prompt: string }> {
  const result = await changePlan(chatId, planId, 'approve');
  const plan = plans.get(chatId);
  if (plan?.id !== planId || plan.state !== 'approved' || plan.updatedAt !== readPlan(result.plan)?.updatedAt)
    throw new Error('Review the latest plan before continuing.');
  return { prompt: String(result.prompt ?? '') };
}

/** After a lost connection nobody knows whether anything was written. Never start again on this answer. */
export async function planStillRunning(chatId: string) {
  const result = await api.get<{ turns: { chatId: string }[] }>('/api/chat/active');
  return result.turns.some(t => t.chatId === chatId);
}

/** False: no goal is running (409), and the message can go the normal way. */
export async function queueMessage(chatId: string, message: string, requestId?: string, onReceipt?: (message: unknown) => void): Promise<boolean> {
  try {
    if (message.trim().length > 8000) throw new Error('A queued message can contain up to 8,000 characters.');
    const receipt = await queueSnapshot(chatId, () => api.post('/api/chat/queue', { sessionId: chatId, message, requestId }));
    onReceipt?.(receipt);
    return true;
  } catch (e) {
    if (e instanceof ApiError && e.status === 409) return false;
    throw e;
  }
}

export async function cancelQueued(chatId: string, id: string) {
  await queueSnapshot(chatId, () => api.post('/api/chat/queue/cancel', { sessionId: chatId, id }));
}

/** The step that runs, or the next one. From 1 on; 0: none. */
export function currentStep(plan: Plan | null): number {
  if (!plan) return 0;
  const running = plan.steps.findIndex(s => s.state === 'running');
  if (running >= 0) return running + 1;
  const next = plan.steps.findIndex(s => s.state === 'pending' || s.state === 'failed');
  return next >= 0 ? next + 1 : 0;
}

/** When it will be sent. */
export function queuedWhen(item: QueuedMessage, index: number, plan: Plan | null): { id: string; args?: unknown[] } {
  if (item.held) return { id: 'Unsent' };
  if (item.deliverAt === 'end') return { id: 'Queued — sends when the goal finishes' };
  if (index > 0) return { id: 'Queued — sends after that' };
  const step = currentStep(plan);
  return step > 0 ? { id: 'Queued — sends when step {0} finishes', args: [step] } : { id: 'Queued — sends when the goal finishes' };
}

export const stepsDone = (plan: Plan) => plan.steps.filter(s => s.state === 'done').length;

/** Without asking the host; usePlan asks, once per chat. */
export function usePlanQuiet(chatId: string | null | undefined): Plan | null {
  return useSyncExternalStore(subscribe, () => planOf(chatId), () => null);
}
