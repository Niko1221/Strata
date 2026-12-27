import { statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { flagValue } from './native-user-args.mjs';
import { withoutHy4GgufDrafting } from './hy4.mjs';

// Only named engine adapters can turn a choice into arguments. A downloaded
// file, a model title or a label supplied by the UI never adds a capability.
const labels = new Map([
  ['mtp', 'MTP'], ['dflash2', 'DFlash2'], ['dspark', 'DSpark-3'],
  ['dfly2.1', 'DFly2.1'], ['dfly2', 'DFly2'], ['dfly', 'DFly']
]);

export function draftList(rows, supported, auto) {
  const options = [];
  for (const row of rows ?? []) {
    const id = row?.id;
    if (!supported.includes(id) || !labels.has(id) || options.some(o => o.id === id)) continue;
    if (!['ready', 'download', 'unavailable'].includes(row.state)) continue;
    options.push({id, label: labels.get(id), state: row.state,
      ...(row.state === 'download' && Number.isFinite(row.gb) && row.gb >= 0 ? {gb: row.gb} : {}),
      ...(row.state === 'unavailable' && typeof row.reason === 'string' ? {reason: row.reason} : {})});
  }
  return {options, auto: options.some(o => o.id === auto && o.state === 'ready') ? auto : 'off'};
}

function fileHere(file, repo, bytes) {
  if (!file) return false;
  try {
    const s = statSync(resolve(repo, file));
    return s.isFile() && (bytes ? s.size === bytes : s.size > 0);
  } catch { return false; }
}

export function companionList(cfg, engine, repo) {
  const id = engine.family === 'glimmer' ? 'dflash2' : 'dspark';
  const base = flagValue(cfg.args, '--model');
  const prepared = flagValue(cfg.args, engine.flag) || cfg[engine.draft];
  const file = prepared || (base && join(dirname(base), engine.file));
  return draftList([{id, state: fileHere(file, repo) ? 'ready' : 'unavailable',
    reason: 'Prepare the companion file with this model first.'}], [id], prepared ? id : 'off');
}

const hyFile = 'Hy4.1-flash-DFly2.1-Q8_0.gguf';
function hyDraft(cfg, repo) {
  const args = cfg.args ?? [];
  const base = flagValue(args, '--native');
  const existing = flagValue(args, '--draft-model');
  const file = existing || (base && join(dirname(base), hyFile));
  const id = existing && flagValue(args, '--draft') === 'dfly' ? 'dfly' : 'dfly2.1';
  return {id, file, here: fileHere(file, repo, !existing ? 907787200 : null)};
}

export function hyDraftList(cfg, repo) {
  const {id, here} = hyDraft(cfg, repo);
  return draftList([{id: 'mtp', state: 'ready'}, {id, state: here ? 'ready' : 'unavailable',
    reason: 'Prepare the matching DFly file with this model first.'}], ['mtp', id], here ? id : 'mtp');
}

// Work on a runtime copy. Do not lose the saved path when switching to MTP.
export function applyHyDraft(cfg, repo, requested) {
  const {id, file, here} = hyDraft(cfg, repo);
  const choice = requested === 'auto' ? (here ? id : 'mtp') : requested;
  if (!['off','mtp',id].includes(choice) || (choice === id && !here))
    throw new Error('This drafter is unavailable for this model. Choose MTP or Off.');
  const args = withoutHy4GgufDrafting(cfg.args);
  if (choice === 'mtp') args.push('--mtp', '--draft-tokens', '3');
  if (choice === id) args.push('--draft', id, '--draft-model', file, '--draft-max',
    flagValue(cfg.args, '--draft-max') || '3', '--draft-window', flagValue(cfg.args, '--draft-window') || 'confidence');
  cfg.args = args;
  cfg.drafting = choice;
}

export function offerDeclined(config, kind) {
  const scoped = config?.ui_drafter_declined;
  return Array.isArray(scoped) ? scoped.includes(kind) : config?.ui_drafter_offer === 'declined';
}
