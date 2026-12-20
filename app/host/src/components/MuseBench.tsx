import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { Btn } from './ui';

type Result = { text?: string, tokens: number[], decode_tps: number, prefill_ms: number };

export function MuseBench() {
  const [options, setOptions] = useState<string[]>([]);
  const [prompt, setPrompt] = useState('');
  const [busy, setBusy] = useState('');
  const [message, setMessage] = useState('');
  const endpoint = '/api/benchmarks/muse';
  useEffect(() => {
    const controller = new AbortController();
    api.get<string[]>(endpoint, controller.signal).then(setOptions).catch(() => {});
    return () => controller.abort();
  }, []);
  if (!options.length) return null;
  async function run(key: string) {
    setBusy(key);
    setMessage('Loading the local model…');
    try {
      const r = await api.post<Result>(endpoint, { key, prompt });
      setMessage(r.text ?? key + ' · ' + r.decode_tps + ' tok/s · prefill ' + r.prefill_ms + ' ms · IDs ' + r.tokens.join(', '));
    } catch (err) {
      setMessage(String(err));
    } finally {
      setBusy('');
    }
  }
  return <section className="st-card stack">
    <h2 className="h4">Muse-Glimmer 1.5 30B</h2>
    <label>Text completion (optional)
      <textarea rows={3} value={prompt} maxLength={12000} disabled={!!busy}
        onChange={event => setPrompt(event.target.value)} placeholder="Leave empty for the benchmark" />
    </label>
    <p>{prompt ? 'Up to 8192 input tokens and 32 generated tokens' : 'Local benchmark · 2 input tokens · 4 generated tokens'}</p>
    {options.map(key => <Btn key={key} disabled={!!busy} onClick={() => run(key)}>
      {key === 'dense' ? 'Run Dense' : 'Run MoE-4'}
    </Btn>)}
    <output aria-live="polite">{message}</output>
  </section>;
}
