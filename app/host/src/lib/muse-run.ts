import { useSyncExternalStore } from 'react';
import { api } from './client';
import { currentLanguage } from './i18n';

export const museText = (ja: string, en: string) => currentLanguage() === 'ja' ? ja : en;
export const museLabel = (key: string) => key === 'julietta' ? 'Julietta Top-3' : key === 'dense' ? 'Dense' : 'MoE-4';
export type MuseCard = {index: number; name: string; bus?: string};
type Result = { text?: string; tokens: number[]; decode_tps: number; prefill_tps: number; cards: MuseCard[] };
type Run = { key: string; busy: boolean; cards: MuseCard[]; result?: Result; error?: boolean };
type Options = { cards: MuseCard[]; ram: number | null; vram: number | null; vramOnly: boolean; qsa: boolean };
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
