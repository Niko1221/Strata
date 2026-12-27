import { useEffect, useSyncExternalStore } from 'react';
import { api, ApiError } from './client';

/**
 * A chat's /plan and its queued messages as the host reports them (notes-split-agent6.md, "Backend contract for the ui5 worker"). The plan
 * arrives whole every time it changes, in the chat stream as {type:'plan', event, plan} and as the SSE event 'plan' {chatId, event, plan}; the
 * queue as {type:'queued-message', queue} and the SSE event 'queue' {chatId, queue}. A snapshot replaces what was there; null or an empty
 * list clears it. The host owns both; every button asks it and draws the answer.
 */
export type PlanState = 'proposed' | 'approved' | 'rejected' | 'running' | 'paused' | 'done' | 'stopped';
export type StepState = 'pending' | 'running' | 'done' | 'failed' | 'skipped';
export interface PlanStep { id: string; text: string; detail?: string; summary?: string; state: StepState }
export interface Plan { id: string; title: string; updatedAt?: string; source: 'plan' | 'goal'; state: PlanState; steps: PlanStep[]; /** A plain sentence (an interface string) when the app stopped the planning turn early. */ caution?: string }
export interface QueuedMessage { id: string; text: string; deliverAt: 'step' | 'end' }
export type EditedStep = Pick<PlanStep, 'id' | 'text' | 'detail'>;
// In sync with server/agent/plan.mjs. Show overlong input intact so the user can correct it.
export const planLimits = { steps: 12, text: 140, detail: 220 };
export function stepTooLong(value: string, field: 'text' | 'detail', original?: string) {
  // An existing exact-read rule can add a separate verification suffix to the host's maximum.
  return value !== original && value.trim().length > planLimits[field];
}

const PLAN_STATES = ['proposed', 'approved', 'rejected', 'running', 'paused', 'done', 'stopped'];
const STEP_STATES = ['pending', 'running', 'done', 'failed', 'skipped'];

export function readPlan(raw: unknown): Plan | null {
  if (!raw || typeof raw !== 'object') return null;
  const p = raw as Record<string, unknown>;
  if (typeof p.id !== 'string' || !p.id || !PLAN_STATES.includes(String(p.state)) || !Array.isArray(p.steps)) return null;
  const steps: PlanStep[] = [];
  p.steps.forEach((s, i) => {
    if (!s || typeof s !== 'object') return;
    const r = s as Record<string, unknown>;
    if (typeof r.text !== 'string' || !r.text.trim()) return;
    steps.push({
      id: typeof r.id === 'string' && r.id ? r.id : `s${i + 1}`, text: r.text,
      state: STEP_STATES.includes(String(r.state)) ? r.state as StepState : 'pending',
      ...(typeof r.detail === 'string' && r.detail ? { detail: r.detail } : {}),
      ...(typeof r.summary === 'string' && r.summary ? { summary: r.summary } : {}),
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
      ? [{ id: r.id, text: r.text, deliverAt: r.deliverAt === 'end' ? 'end' : 'step' }] : [];
  });
}

const plans = new Map<string, Plan>();
// Keep unfinished edits per chat while navigating. Never send or persist these until Save.
export const planDrafts = new Map<string, { planId: string; revision: string; steps: EditedStep[] }>();
const notStarted = new Map<string, Plan>();
const queues = new Map<string, QueuedMessage[]>();
// Reads can overlap when navigating, and an event can invalidate a pending request even if it reports an empty list.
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

/** Approved by the host but rejected locally before an assistant message existed. */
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
  const plan = useSyncExternalStore(subscribe, () => planOf(chatId), () => null);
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

/** Discard a delayed HTTP snapshot if a newer event or request has already superseded it. */
async function queueSnapshot(chatId: string, request: () => Promise<{ queue: unknown; message?: unknown }>) {
  const read = Symbol();
  queueReads.set(chatId, read);
  try {
    const { queue, message } = await request();
    if (queueReads.get(chatId) === read) applyQueueFrame(chatId, queue);
    return message;
  }
  finally { if (queueReads.get(chatId) === read) queueReads.delete(chatId); }
}

/** The waiting messages. Without `release` this only reads, never sends. */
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

/** A step's detail is part of the execution prompt and follows its ID through insertions and deletions. */
export async function planEdit(chatId: string, plan: Plan, input: EditedStep[]) {
  if (plans.get(chatId) && plans.get(chatId) !== plan) throw new Error('Review the latest plan before continuing.');
  if (!validSteps(plan, input)) throw new Error('Check the step and character limits before saving.');
  await changePlan(chatId, plan.id, 'edit', input.map(({ id, text, detail }) => ({ id, text: text.trim(), detail: detail?.trim() })));
}

export async function planReject(chatId: string, planId: string) {
  await changePlan(chatId, planId, 'reject');
}

/** Approve: the host answers with the plan and the message that carries it out; the caller sends that message as an ordinary turn. */
export async function planApprove(chatId: string, planId: string): Promise<{ prompt: string }> {
  const result = await changePlan(chatId, planId, 'approve');
  const plan = plans.get(chatId);
  if (plan?.id !== planId || plan.state !== 'approved' || plan.updatedAt !== readPlan(result.plan)?.updatedAt)
    throw new Error('Review the latest plan before continuing.');
  return { prompt: String(result.prompt ?? '') };
}

/** An interrupted transport cannot tell us whether any writes took place. Never restart on this check. */
export async function planStillRunning(chatId: string) {
  const result = await api.get<{ turns: { chatId: string }[] }>('/api/chat/active');
  return result.turns.some(t => t.chatId === chatId);
}

/** Put a message behind the running goal. Returns false when no goal is running (409), so the caller can send it the normal way. */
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

/** Take a queued message back before it is sent. */
export async function cancelQueued(chatId: string, id: string) {
  await queueSnapshot(chatId, () => api.post('/api/chat/queue/cancel', { sessionId: chatId, id }));
}

/** The step the queued message waits for: the one running now, or the next that has not started. 1-based, 0 if there is none. */
export function currentStep(plan: Plan | null): number {
  if (!plan) return 0;
  const running = plan.steps.findIndex(s => s.state === 'running');
  if (running >= 0) return running + 1;
  const next = plan.steps.findIndex(s => s.state === 'pending' || s.state === 'failed');
  return next >= 0 ? next + 1 : 0;
}

/** The words under a queued message: when it will be sent. The first one goes out after the current step, the next ones after that. */
export function queuedWhen(item: QueuedMessage, index: number, plan: Plan | null): { id: string; args?: unknown[] } {
  if (item.deliverAt === 'end') return { id: 'Queued — sends when the goal finishes' };
  if (index > 0) return { id: 'Queued — sends after that' };
  const step = currentStep(plan);
  return step > 0 ? { id: 'Queued — sends when step {0} finishes', args: [step] } : { id: 'Queued — sends when the goal finishes' };
}

export const stepsDone = (plan: Plan) => plan.steps.filter(s => s.state === 'done').length;

/** The stored plan of a chat without asking the host (the one that asks is usePlan, used once per chat). */
export function usePlanQuiet(chatId: string | null | undefined): Plan | null {
  return useSyncExternalStore(subscribe, () => planOf(chatId), () => null);
}
