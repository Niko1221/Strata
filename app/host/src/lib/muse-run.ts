import { useSyncExternalStore } from 'react';
import { api } from './client';
import { currentLanguage } from './i18n';
import { DSV41, DSV41_LABEL, Q8_LABEL, Q8_PRESET, Q8_ROUTE, Q8_DRAFT, Q8_BOTH } from './muse-variant';

export const museText = (ja: string, en: string) => currentLanguage() === 'ja' ? ja : en;
export function museTitle(key: string) {
  return key === DSV41 ? DSV41_LABEL : 'Muse-Glimmer · ' + museLabel(key);
}
export function museLabel(key: string) {
  if (key === DSV41) return DSV41_LABEL;
  if (key === Q8_PRESET) return Q8_LABEL;
  if (key === Q8_BOTH) return Q8_LABEL + ' · Julietta 4/4 + ' + museText('提案', 'draft');
  if (key === Q8_ROUTE) return Q8_LABEL + ' · Julietta 4/4';
  if (key === Q8_DRAFT) return Q8_LABEL + ' · ' + museText('Julietta 提案', 'Julietta draft');
  if (key === 'julietta') return 'Julietta Top-3';
  const model = key === 'dense' || key === 'dense-draft' ? 'Dense' : 'MoE-4';
  return key.endsWith('-draft') ? model + ' · ' + museText('Julietta 提案', 'Julietta draft') : model;
}
export type MuseCard = {index: number; name: string; bus?: string};
type Result = { text?: string; tokens: number[]; decode_tps: number; prefill_tps: number; cards: MuseCard[] };
type Run = { key: string; busy: boolean; cards: MuseCard[]; result?: Result; error?: boolean };
type Options = { cards: MuseCard[]; ram: number | null; vram: number | null; vramOnly: boolean; qsa: boolean; ctx?: number | null };
const listeners = new Set<() => void>();
let state: Run | null = null;
const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};
export const useMuseRun = () => useSyncExternalStore(subscribe, () => state, () => null);
function publish(next: Run) {
  state = next;
  listeners.forEach(listener => listener());
}
// Keep the request and its result alive when the user switches to Monitor.
export async function runMuse(key: string, prompt: string, options: Options) {
  if (state?.busy) return;
  const cards = options.cards;
  publish({key, cards, busy:true});
  try {
    const result = await api.post<Result>('/api/benchmarks/muse', {key, prompt, options});
    publish({key, cards:result.cards ?? cards, result, busy:false});
  } catch {
    publish({key, cards, busy:false, error:true});
  }
}

type Resident = { key:string; pid?:number; phase:'loading'|'ready'|'generating'|'stopping'|'error';
  turns:number; ctx?:number; cards:(MuseCard & {memoryMiB?:string; utilizationPct?:string; temperatureC?:string})[];
  last?:{tps:number;prefillTps:number} };
let resident:Resident|null = null;
let serial = 0;
export const getMuseChat = () => resident;
export const useMuseChat = () => useSyncExternalStore(subscribe,getMuseChat,()=>null);
export const phaseName = (r:Resident) => ({
  loading:museText('読み込み中','Loading'),ready:museText('常駐中','Ready'),
  generating:museText('生成中','Generating'),stopping:museText('解放中','Stopping'),error:museText('起動失敗','Failed')
})[r.phase];
export async function museControl(action?:'start'|'stop',key?:string,options?:Options) {
  const ticket = ++serial;
  const path = '/api/muse/chat';
  type Reply = {resident:Resident|null};
  try {
    const result = action ? await api.post<Reply>(path,{action,key,options}) : await api.get<Reply>(path);
    if (serial !== ticket) return;
    resident = result.resident;
  } catch {
    if (serial !== ticket) return;
    if (!resident && !action) return;
    resident = {phase:'error',key:key ?? resident?.key ?? 'moe4',cards:options?.cards ?? [],turns:0};
  }
  listeners.forEach(listener=>listener());
}
