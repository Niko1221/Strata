/**
 * Main / Helper / Off for every graphics card. The same rules as strata_control/gpu_roles.py (the Terminal, setup and the server); both run
 * tests/data/gpu_roles_vectors.json.
 *
 *  - Main:   the card that runs the LAST stage of the layer split (the output head, the draft layer and the check of its guesses). Exactly one.
 *  - Helper: holds a share of the model, so more of it fits on graphics cards instead of being read from the drive.
 *  - Off:    Strata does not touch it.
 *
 * The engine takes the cards in stage order (`gpu: [helper, ..., main]`, `gpu_order: "as_given"`), so Main is the LAST one.
 */
import { cardMemoryGb, engineCards, isBigUma, sharesMemory as shares, type RunCard } from './native-fit';
import { gpuIdentityMatches, legacyIndexes, gpuShortName as shortName } from '../../server/model-devices.mjs';
export { isBigUma, shortName };
export type Role = 'main' | 'helper' | 'off';
export const ROLES: Role[] = ['main', 'helper', 'off'];
export type Roles = Record<number, Role>;

export interface RoleCard extends RunCard {
  /** SMs x clock (or the AMD equivalent): only the order between cards matters. */
  speed?: number;
  problem?: string | null;
  /** PCI bus id when known: used to notice a renumbering. */
  bus?: string;
}

export const OFF_AT_OR_BELOW_GB = 8;
const SAME_SPEED = 1.05;
const MEMORY_GUARD_SPEED = 0.5;
const MIN_CARD_GB = 3.5;
const SPLIT_CARD_OVERHEAD_GB = 2;
export const NO_CARD_LINE = 'This engine needs a graphics card to start. Turn one on.';

const mem = (c: RoleCard) => Number.isFinite(c.vram_gb) ? Math.max(0, c.vram_gb) : 0;
const speed = (c: RoleCard) => (typeof c.speed === 'number' && c.speed > 0 ? c.speed : 0);
const canRun = (c: RoleCard) => c.usable !== false;
const rnd = (n: number) => Math.round(n);

/** The number the screens show: GPU 1 is card 0. */
export const gpuLabel = (c: RoleCard) => `GPU ${c.index + 1}`;

/** The cards shown as rows: every card the engine's make can name, in card order. */
export function rows<T extends RoleCard>(cards: T[] | null | undefined, vendor?: string | null): T[] {
  return engineCards(cards, vendor).sort((a, b) => a.index - b.index);
}

function eligible(cs: RoleCard[]): RoleCard[] {
  const real = cs.filter(c => canRun(c) && !shares(c) && mem(c) >= MIN_CARD_GB);
  return real.length ? real : cs.filter(canRun);
}

export type MainWhy = 'only' | 'faster' | 'same' | 'memory' | 'none';
export interface RecommendOpts { modelMemoryGb?: number | null }

function pickMainFromPool(pool: RoleCard[]): { main: RoleCard | null; why: MainWhy } {
  if (!pool.length) return { main: null, why: 'none' };
  if (pool.length === 1) return { main: pool[0], why: 'only' };
  const top = Math.max(...pool.map(speed));
  const group = top > 0 ? pool.filter(c => speed(c) * SAME_SPEED >= top) : [...pool];
  const byMem = (a: RoleCard, b: RoleCard) => rnd(mem(b)) - rnd(mem(a)) || a.index - b.index;
  let main = [...group].sort(byMem)[0];
  let why: MainWhy = group.length === 1 ? 'faster' : 'same';
  if (group.length > 1 && new Set(group.map(c => `${c.name}|${rnd(mem(c))}`)).size === 1) main = [...group].sort((a, b) => b.index - a.index)[0]; // identical cards: the HIGHEST number is Main
  if (top <= 0 && new Set(pool.map(c => rnd(mem(c)))).size > 1) why = 'memory';
  const bigger = pool.filter(c => rnd(mem(c)) > rnd(mem(main)) && (top <= 0 || speed(c) >= MEMORY_GUARD_SPEED * top));
  if (bigger.length) { main = [...bigger].sort(byMem)[0]; why = 'memory'; }
  return { main, why };
}

export function pickMain(cs: RoleCard[], opts?: RecommendOpts): { main: RoleCard | null; why: MainWhy } {
  const discretes = cs.filter(c => canRun(c) && !shares(c) && mem(c) >= MIN_CARD_GB);
  const bigUmas = cs.filter(c => canRun(c) && isBigUma(c));
  if (discretes.length && bigUmas.length) {
    const discPick = pickMainFromPool(discretes);
    const umaMemOf = (c: RoleCard) => Math.max(mem(c), Number(c.unified_gb) || 0);
    const bestUma = [...bigUmas].sort((a, b) => rnd(umaMemOf(b)) - rnd(umaMemOf(a)) || a.index - b.index)[0];
    const discMain = discPick.main!;
    const umaMem = umaMemOf(bestUma);
    const discMem = mem(discMain);
    const modelMem = typeof opts?.modelMemoryGb === 'number' && opts.modelMemoryGb > 0 ? opts.modelMemoryGb : null;
    if (modelMem !== null) {
      if (modelMem <= discMem) return { main: discMain, why: discretes.length > 1 ? discPick.why : 'faster' };
      if (umaMem > discMem) return { main: bestUma, why: 'memory' };
      return discPick;
    }
    if (umaMem > discMem) return { main: bestUma, why: 'memory' };
    return discPick;
  }
  return pickMainFromPool(eligible(cs));
}

export type OffWhy = 'cannot_run' | 'igpu' | 'small' | 'helper' | 'separate';
export interface Recommendation { roles: Roles; main: number | null; why: MainWhy; reasons: Record<number, MainWhy | OffWhy> }

/** The best card is Main; every other card starts as Helper, EXCEPT a card with 8 GB or less when a bigger card is there (or it has under 4 GB), built-in graphics beside a real card, a discrete card beside a Big UMA Main (#6619), and a card the engine cannot run: those start Off. */
export function recommend(cards: RoleCard[] | null | undefined, vendor?: string | null, opts?: RecommendOpts): Recommendation {
  const cs = rows(cards, vendor);
  const { main, why } = pickMain(cs, opts);
  const roles: Roles = {}, reasons: Recommendation['reasons'] = {};
  const mainIsBigUma = !!(main && isBigUma(main));
  // An 8 GB card is a poor Helper beside a bigger card, but a perfectly good one when 8 GB is all there is: two GTX 1080s are a working
  // 16 GB pool (#3655). A card with 8 GB or less starts Off only when a bigger usable card is there, or when it is too small to help.
  const hasBigger = cs.some(c => canRun(c) && !shares(c) && rnd(mem(c)) > OFF_AT_OR_BELOW_GB);
  for (const c of cs) {
    const i = c.index;
    if (main && c === main) { roles[i] = 'main'; reasons[i] = why; }
    else if (!canRun(c)) { roles[i] = 'off'; reasons[i] = 'cannot_run'; }
    else if (shares(c) && main) { roles[i] = 'off'; reasons[i] = isBigUma(c) ? 'separate' : 'igpu'; }
    else if (mainIsBigUma) { roles[i] = 'off'; reasons[i] = 'separate'; }
    else if (rnd(mem(c)) <= OFF_AT_OR_BELOW_GB && (hasBigger || mem(c) < MIN_CARD_GB)) { roles[i] = 'off'; reasons[i] = 'small'; }
    else { roles[i] = 'helper'; reasons[i] = 'helper'; }
  }
  return { roles, main: main ? main.index : null, why, reasons };
}

const on = (roles: Roles) => Object.keys(roles).map(Number).filter(i => roles[i] !== 'off');
const byNumber = (roles: Roles) => Object.keys(roles).map(Number).sort((a, b) => a - b);

/** Exactly one Main among the cards that are on; a lone card that is on is Main. */
export function normalize(roles: Roles, cards: RoleCard[]): Roles {
  const cs = new Map(cards.map(c => [c.index, c]));
  const out: Roles = {};
  for (const c of cards) out[c.index] = canRun(c) && ROLES.includes(roles[c.index]) ? roles[c.index] : 'off';
  const onList = on(out), mains = onList.filter(i => out[i] === 'main');
  if (onList.length && !mains.length) {
    const best = [...onList].sort((a, b) => speed(cs.get(b)!) - speed(cs.get(a)!) || rnd(mem(cs.get(b)!)) - rnd(mem(cs.get(a)!)) || a - b)[0];
    out[best] = 'main';
  }
  for (const extra of mains.slice(1)) out[extra] = 'helper';
  if (onList.length === 1) out[onList[0]] = 'main';
  return out;
}

export interface RoleChange { roles: Roles; note: string | null }

/** One click: the new roles and a code for the quiet line (old_main_helper:<i>, promoted:<i>, only_main). */
export function setRole(roles: Roles, cards: RoleCard[], idx: number, role: Role): RoleChange {
  const cs = new Map(cards.map(c => [c.index, c]));
  const out = normalize(roles, cards);
  let note: string | null = null;
  if (!cs.has(idx) || !canRun(cs.get(idx)!) || !ROLES.includes(role)) return { roles: out, note };
  if (role !== 'main' && out[idx] === 'main' && on(out).length === 1) return { roles: out, note: 'only_main' };
  const ids = byNumber(out);
  const fastest = (list: number[]) => [...list].sort((a, b) => speed(cs.get(b)!) - speed(cs.get(a)!) || a - b);
  if (role === 'main') {
    const old = ids.find(i => i !== idx && out[i] === 'main');
    out[idx] = 'main';
    if (old !== undefined) { out[old] = 'helper'; note = `old_main_helper:${old}`; }
  } else if (role === 'helper') {
    if (out[idx] === 'main') {
      const others = fastest(ids.filter(i => i !== idx && out[i] === 'helper'));
      out[idx] = 'helper'; out[others[0]] = 'main'; note = `promoted:${others[0]}`;
    } else out[idx] = 'helper';
  } else {
    const wasMain = out[idx] === 'main';
    out[idx] = 'off';
    if (wasMain) {
      const next = fastest(ids.filter(i => out[i] === 'helper'));
      if (next.length) { out[next[0]] = 'main'; note = `promoted:${next[0]}`; }
    }
  }
  const onList = on(out);
  if (onList.length === 1) out[onList[0]] = 'main';
  else if (onList.length && !onList.some(i => out[i] === 'main')) out[onList[0]] = 'main';
  return { roles: out, note };
}

/** The engine's card list: Helpers (slowest first, ties by number), then the Main card LAST; Off cards left out. */
export function order(roles: Roles, cards: RoleCard[]): number[] {
  const cs = new Map(cards.map(c => [c.index, c]));
  const r = normalize(roles, cards);
  const helpers = byNumber(r).filter(i => r[i] === 'helper').sort((a, b) => speed(cs.get(a)!) - speed(cs.get(b)!) || a - b);
  return [...helpers, ...byNumber(r).filter(i => r[i] === 'main')];
}

export interface RoleMirror { gpu_roles: Record<string, Role>; gpu: number | number[]; gpu_order?: 'as_given'; gpu_none?: true; gpu_cards: Record<string, string> }
/** What a writer stores: "gpu_roles" plus the legacy mirror older engines and the Monitor read. Nothing on: "gpu": [] and "gpu_none": true. */
export function mirror(roles: Roles, cards: RoleCard[]): RoleMirror {
  const r = normalize(roles, cards), lst = order(r, cards);
  const out: RoleMirror = { gpu_roles: Object.fromEntries(byNumber(r).map(i => [String(i), r[i]])), gpu: [], gpu_cards: {} };
  if (lst.length) { out.gpu = lst.length === 1 ? lst[0] : lst; out.gpu_order = 'as_given'; } else out.gpu_none = true;
  for (const c of cards) if (c.index in r) out.gpu_cards[String(c.index)] = [shortName(c), c.bus ?? ''].filter(Boolean).join('|');
  return out;
}

function gpuNumbers(gpu: unknown): number[] {
  const items = Array.isArray(gpu) ? gpu : String(gpu ?? '').split(',');
  return items.filter(i => String(i).trim() !== '').map(Number);
}

/** Roles of an old "gpu" setting, for display: the LAST card of the engine's order is Main, earlier ones Helpers, unlisted cards Off. */
export function fromLegacy(gpu: unknown, cards: RoleCard[], gpuOrder?: string | null): Roles {
  const cs = new Map(cards.map(c => [c.index, c]));
  let items = legacyIndexes(gpu).filter(i => cs.has(i) && canRun(cs.get(i)!));
  if (!items.length) return { ...recommend(cards).roles };
  if (items.length > 1 && gpuOrder !== 'as_given') {
    const sp = items.map(i => speed(cs.get(i)!));
    if (sp.every(x => x > 0) && Math.max(...sp) >= SAME_SPEED * Math.min(...sp)) items = [...items].sort((a, b) => speed(cs.get(a)!) - speed(cs.get(b)!));
  }
  const roles: Roles = {};
  for (const c of cards) roles[c.index] = 'off';
  for (const i of items.slice(0, -1)) roles[i] = 'helper';
  roles[items[items.length - 1]] = 'main';
  return roles;
}

export const sameRoles = (a: Roles, b: Roles) => { const ka = byNumber(a), kb = byNumber(b); return ka.length === kb.length && ka.every((k, n) => k === kb[n] && a[k] === b[k]); };

/**
 * #6117: the roles a model's run config (gpu_roles) holds for these cards, or null when it holds none, names a card this PC does not have, or has no usable
 * Main. A Load that asks for the recommendation keeps what the file names (the Terminal's choice stays), so the Models page shows these roles instead of the
 * recommendation: the box says what the Load will do.
 */
export function savedRoles(saved: Record<string, string> | null | undefined, cards: RoleCard[]): Roles | null {
  if (!saved || typeof saved !== 'object' || cards.length < 2) return null;
  if (cards.some(c => !(c.index in saved))) return null;
  return rolesForConfig({ gpuRoles: saved }, cards).roles;
}

interface SavedGpuConfig {
  gpu?: unknown;
  gpuOrder?: string | null;
  gpuNone?: boolean;
  gpuRoles?: Record<string, string> | null;
  gpuCards?: Record<string, string> | null;
}

/** A manually edited GPU list overrides stale role metadata. Check the original
 * card identities before allowing a saved selection to survive hardware changes. */
export function rolesForConfig(config: SavedGpuConfig | null | undefined, cards: RoleCard[]): { roles: Roles | null; invalid: boolean } {
  const invalid = { roles: null, invalid: true };
  if (config?.gpuNone) return invalid;
  const saved = parseSaved(config?.gpuRoles);
  const selected = legacyIndexes(config?.gpu);
  if (config?.gpu != null && !selected.length) return invalid;
  if (!saved && !selected.length) return { roles: null, invalid: config?.gpuRoles != null };
  const ids = selected.length ? selected : on(saved!);
  if (!ids.length || new Set(ids).size !== ids.length) return invalid;
  for (const id of ids) {
    const c = cards.find(card => card.index === id);
    if (!c || !canRun(c)) return invalid;
    if (!gpuIdentityMatches(c, config?.gpuCards?.[id])) return invalid;
  }
  const edited = selected.length && (!saved || saved[selected.at(-1)!] !== 'main' ||
    on(saved).length !== selected.length || selected.some(i => !saved[i] || saved[i] === 'off'));
  if (edited) return { roles: fromLegacy(selected, cards, config?.gpuOrder), invalid: false };
  if (!saved || !Object.values(saved).includes('main')) return invalid;
  return { roles: normalize(saved, cards), invalid: false };
}

/** The native Flash-Next engine has 48 layers. N cards require N-1 split points. */
export function layerSplitExample(count: number, format = (example: string) => 'auto or ' + example): string {
  if (!Number.isInteger(count) || count < 2 || count > 48) return 'auto';
  return format(Array.from({ length: count - 1 }, (_, i) => Math.round((i + 1) * 48 / count)).join(','));
}

export function layerSplitIssue(value: string, count: number): string | null {
  if (value === 'auto') return null;
  const points = value.split(',').map(p => /^\d+$/.test(p.trim()) ? Number(p) : NaN);
  if (points.length !== count - 1) return 'Choose one layer split point between each pair of GPUs.';
  if (points.some((n, i) => !Number.isInteger(n) || n < 1 || n >= 48 || (i > 0 && n <= points[i - 1]))) {
    return 'Layer split points must increase from 1 to 47.';
  }
  return null;
}

/** Match strata_control.gpu_roles.saved_roles. Keep the conflict visible even when gpu matches the recommendation. */
export function savedSelection(saved: Record<string, string> | null | undefined, cards: RoleCard[], gpu?: unknown, gpuOrder?: string | null) {
  const roles = savedRoles(saved, cards);
  if (!roles) return null;
  const ids = gpuNumbers(gpu);
  if (ids.length) {
    if (ids.some(i => !(i in roles)) || new Set(ids).size !== ids.length) return null;
    const active = on(roles);
    if (active.length !== ids.length || active.some(i => !ids.includes(i)) || roles[ids[ids.length - 1]] !== 'main') {
      return { roles: fromLegacy(ids, cards, gpuOrder), conflict: true };
    }
  }
  return { roles, conflict: false };
}

export interface RoleWarning { code: 'igpu_main' | 'cannot_run' | 'low_memory' | 'no_gpu'; card: number | null; text: string; fix: { card: number; role: Role } | null }

/** One short line each, only what a person could not know. Never blocking. */
export function warnings(roles: Roles, cards: RoleCard[], opts: { spillGb?: number } = {}): RoleWarning[] {
  const cs = new Map(cards.map(c => [c.index, c]));
  const out: RoleWarning[] = [];
  for (const i of byNumber(roles)) {
    const c = cs.get(i), role = roles[i];
    if (!c || role === 'off') continue;
    if (!canRun(c)) out.push({ code: 'cannot_run', card: i, text: `${shortName(c)} cannot run Strata.`, fix: { card: i, role: 'off' } });
    else if (role === 'main' && shares(c) && !isBigUma(c) && cards.some(x => !shares(x) && canRun(x))) {
      const real = cards.filter(x => !shares(x) && canRun(x)).sort((a, b) => speed(b) - speed(a) || mem(b) - mem(a) || a.index - b.index)[0];
      out.push({ code: 'igpu_main', card: i, text: `${shortName(c)} is built-in graphics; it is slow as Main.`, fix: { card: real.index, role: 'main' } });
    }
  }
  if (!cards.some(c => canRun(c) && (roles[c.index] === 'main' || roles[c.index] === 'helper'))) {
    out.push({ code: 'no_gpu', card: null, text: cards.some(canRun) ? NO_CARD_LINE : 'No graphics card that Strata can use was found.', fix: null });
  }
  else if ((opts.spillGb ?? 0) >= 1) out.push({ code: 'low_memory', card: null, text: `Not enough memory for this setup: about ${Math.round(opts.spillGb!)} GB is read from the drive.`, fix: null });
  return out;
}

/** The graphics memory the cards that are on give for the model (an extra card costs its own dense layers); 0 when all are off. */
export function vramOn(roles: Roles, cards: RoleCard[]): number {
  const selected = cards.filter(c => canRun(c) && (roles[c.index] === 'main' || roles[c.index] === 'helper'));
  return Math.max(0, selected.reduce((n, c) => n + cardMemoryGb(c), 0) - SPLIT_CARD_OVERHEAD_GB * Math.max(0, selected.length - 1));
}

export function noteText(code: string | null, cards: RoleCard[]): string {
  if (!code) return '';
  const [kind, arg] = code.split(':');
  const c = arg !== undefined ? cards.find(x => x.index === Number(arg)) : undefined;
  const name = c ? shortName(c) : 'That card';
  if (kind === 'old_main_helper') return `${name} is now a Helper.`;
  if (kind === 'promoted') return `${name} is now Main.`;
  if (kind === 'only_main') return 'The only card that is on has to be Main.';
  return '';
}

/** The one plain line above the cards. */
export function sentence(cards: RoleCard[] | null | undefined, vendor?: string | null, opts?: RecommendOpts): string {
  const cs = rows(cards, vendor), rec = recommend(cards, vendor, opts);
  if (rec.main === null) return 'No graphics card that Strata can use was found.';
  const byi = new Map(cs.map(c => [c.index, c]));
  const m = byi.get(rec.main)!;
  if (cs.length === 1) return `Strata will use your ${shortName(m)}.`;
  const why = { same: 'the cards are alike', memory: 'it has more memory', faster: 'it is faster', only: 'it is the only card', none: '' }[rec.why];
  const helpers = byNumber(rec.roles).filter(i => rec.roles[i] === 'helper').map(i => shortName(byi.get(i)!));
  let s: string;
  if (helpers.length && rec.why === 'same' && helpers.every(h => h === shortName(m))) {
    // 0217 item 12 (the same words as the Terminal, strata_control/gpu_roles.py): alike cards are said once, not as "A is Main: the cards are alike. A helps."
    const n = helpers.length + 1;
    s = n === 2 ? `Both cards are ${shortName(m)}, so they are alike: one is Main and the other helps.` : `All ${n} cards are ${shortName(m)}, so they are alike: one is Main and the others help.`;
  } else {
    s = `${shortName(m)} is Main: ${why}.`;
    if (helpers.length) s += ` ${helpers.join(' and ')} ${helpers.length > 1 ? 'help' : 'helps'}.`;
  }
  for (const i of byNumber(rec.roles)) if (rec.roles[i] === 'off') {
    const code = rec.reasons[i], c = byi.get(i)!;
    s += ` ${shortName(c)} starts Off: ${code === 'cannot_run' ? 'Strata cannot run it.' : code === 'igpu' ? 'built-in graphics.' : code === 'separate' ? 'not paired with unified memory.' : `${OFF_AT_OR_BELOW_GB} GB or less.`}`;
  }
  return s;
}

/** `Main: GPU 2 RTX 4070 Ti. Helper: GPU 1 RTX 3060.` */
export function describe(roles: Roles, cards: RoleCard[]): string {
  const cs = new Map(cards.map(c => [c.index, c]));
  const parts: string[] = [];
  for (const [role, word] of [['main', 'Main'], ['helper', 'Helper'], ['off', 'Off']] as const) {
    const names = byNumber(roles).filter(i => roles[i] === role).map(i => (cs.has(i) ? `GPU ${i + 1} ${shortName(cs.get(i)!)}` : `GPU ${i + 1}`));
    if (names.length) parts.push(`${word}: ${names.join(', ')}.`);
  }
  return parts.join(' ');
}

/** A saved "gpu_roles" object -> roles; null when it is not one. */
export function parseSaved(value: unknown): Roles | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  const out: Roles = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (!/^\d+$/.test(k.trim()) || !ROLES.includes(String(v).toLowerCase() as Role)) return null;
    out[Number(k)] = String(v).toLowerCase() as Role;
  }
  if (!Object.keys(out).length || Object.values(out).filter(r => r === 'main').length > 1) return null;
  return out;
}
