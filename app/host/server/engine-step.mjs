/** First engine only. Model jobs never replace an installed engine, even when it follows recommendations. */
import { plainUpdateError, formatUpdatePhase, resolveUpdatePercent, PHASE_TEXT } from './update-messages.mjs';

const GB = 1e9;
const round = (value, digits = 2) => Math.round(value * 10 ** digits) / 10 ** digits;

export const RETRY = 'Update engine';

export function createEngineStep({ control, signal = null, onChange = () => {} } = {}) {
  const part = { kind: 'engine', name: 'Engine', version: null, state: 'pending', percent: 0, done_gb: 0, total_gb: 0, message: 'Waiting for the model download to start.' };
  let note = null;
  const set = patch => { Object.assign(part, patch); onChange({ ...part }); };

  async function run() {
    if (!control || typeof control.update !== 'function') { set({ state: 'skipped', message: 'This build has no component updater.' }); return { ...part }; }
    try {
      set({ state: 'checking', message: 'Checking the engine for this PC…' });
      const local = await control.engine();
      if (local.usable) {
        set({ state: 'current', version: local.engine?.version ?? null, percent: 100, message: 'Your installed engine stays in use.' });
        return { ...part };
      }
      if (local.pinned) throw new Error('Review your kept engine in Models > Engines.');
      const report = await control.updateCheck({ wantEngine: true });
      const engine = report.engine ?? {};
      if (engine.person_chose || engine.pinned || engine.installed || engine.status === 'available') {
        throw new Error('Review your installed engine in Models > Engines.');
      }
      const wanted = engine.status === 'install';
      if (!wanted) {
        if (engine.status !== 'current') throw new Error(engine.reasons?.[0] ?? 'The update feed has no engine for this PC.');
        set({ state: 'current', version: engine.installed?.version ?? null, message: 'The engine for this PC is ready.', percent: 100 });
        return { ...part };
      }
      const version = engine.offered?.version ?? null;
      set({ state: 'downloading', version, name: `Engine ${version ?? ''}`.trim(), total_gb: round((engine.download_bytes ?? 0) / GB), message: 'Downloading the engine for this PC…' });
      const result = await control.update({
        engine: true, control: false, wantEngine: true, signal,
        onEvent: event => {
          const pct = resolveUpdatePercent(event);
          const extra = {
            ...(typeof event.stage === 'string' && event.stage ? { stage: event.stage } : {}),
            ...(typeof event.elapsed_s === 'number' && Number.isFinite(event.elapsed_s) ? { elapsed_s: Math.round(event.elapsed_s) } : {}),
          };
          if (event.event === 'progress') {
            const phase = typeof event.phase === 'string' && event.phase ? event.phase : 'download';
            if (phase === 'download') {
              set({ state: 'downloading', phase: 'download', percent: pct ?? 0, done_gb: round((event.done ?? 0) / GB), total_gb: round((event.total ?? 0) / GB), ...extra, message: `Downloading the engine for this PC: ${pct ?? 0}%` });
            } else {
              const mapped = { verify: 'verifying', extract: 'verifying', unpack: 'verifying', install: 'switching', place: 'switching', move: 'switching', test: 'testing', 'test-start': 'testing', probe: 'testing', switch: 'switching' }[phase] ?? part.state;
              set({ state: mapped, phase, ...(pct !== null ? { percent: pct } : {}), ...extra, message: formatUpdatePhase(phase, event) || part.message });
            }
          } else if (event.event === 'phase') {
            const state = { verify: 'verifying', extract: 'verifying', unpack: 'verifying', install: 'switching', place: 'switching', move: 'switching', test: 'testing', 'test-start': 'testing', probe: 'testing', switch: 'switching' }[event.phase];
            if (state) set({ state, phase: event.phase, ...(pct !== null ? { percent: pct } : {}), ...extra, message: formatUpdatePhase(event.phase, event) || PHASE_TEXT[event.phase] || part.message });
          } else if (event.event === 'waiting') {
            set({ phase: 'waiting', message: 'Waiting for the model to stop before finishing the engine…' });
          }
        },
      });
      const done = (result.results ?? []).find(r => r.component === 'engine');
      set({ state: 'done', percent: 100, done_gb: part.total_gb, version: done?.installed_after?.version ?? version, message: 'The engine for this PC is ready.' });
    } catch (error) {
      const plain = plainUpdateError(error, 'engine');
      note = `Your model is ready. The engine for this PC couldn't be downloaded. ${plain.next}`;
      set({ state: 'failed', error: plain.headline, details: plain.details, retry: RETRY, message: note });
    }
    return { ...part };
  }

  /** The install progress with the engine part added and one combined download total. Pure: returns a new object. */
  function merge(install) {
    if (!install || typeof install !== 'object') return install;
    const model = install.download ?? null;
    const modelDone = Number.isFinite(model?.done_gb) ? model.done_gb : null;
    const modelRemaining = Number.isFinite(model?.remaining_gb) ? model.remaining_gb : null;
    const active = !['done', 'current', 'skipped', 'failed'].includes(part.state);
    const engineRemaining = active || part.state === 'done' ? Math.max(0, part.total_gb - part.done_gb) : 0;
    /* The install knows its files (strata_mcp files_progress): the model's parts and the picture reader, each counted. Without that, one
       model part from the combined figures. The engine is added either way. */
    const own = Array.isArray(install.parts) && install.parts.some(p => p?.kind === 'model') ? install.parts.filter(p => p?.kind !== 'engine') : null;
    const parts = [
      ...(own ?? [{ kind: 'model', name: model?.file ?? install.model ?? 'Model', state: install.running === false ? 'done' : 'downloading', done_gb: modelDone ?? 0, total_gb: round((modelDone ?? 0) + (modelRemaining ?? 0)) }]),
      { ...part },
    ];
    const merged = { ...install, engine: { ...part }, parts };
    // setup checking files that are all on disk: its figure is the check's, the engine's bytes are not part of it (DL99)
    if (model && model.file !== 'checking files') {
      const done =round((modelDone ?? 0) + (part.state === 'pending' || part.state === 'checking' ? 0 : part.done_gb));
      const remaining = round((modelRemaining ?? 0) + (part.state === 'pending' || part.state === 'checking' ? 0 : engineRemaining));
      const total = done + remaining;
      merged.download = { ...model, done_gb: done, remaining_gb: remaining, percent: total > 0 ? Math.min(100, Math.round(100 * done / total)) : model.percent,
        file: active && part.state === 'downloading' && (modelRemaining ?? 0) <= 0 ? part.name : model.file };
    }
    return merged;
  }

  /** What to tell the user when the model is ready but the engine is not. Null when all is well. */
  function summaryNote() {
    return part.state === 'failed' ? note : null;
  }

  return { run, merge, summaryNote, part: () => ({ ...part }) };
}
