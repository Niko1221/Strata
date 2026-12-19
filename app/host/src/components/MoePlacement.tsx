import { tr } from '../lib/i18n';
import { localEnginePresent, moePlacementSummary, NEMOCHONK_FAMILY } from '../lib/moe-placement';
import type { NativeState } from '../lib/native';
import { Icon } from './ui';

/** The NemoChonk expert placement, under the engine warning: the tiers its flags set and whether the first-load
 *  knapsack profile is computed or reused. Shown only for that family, and only when a local engine can run it. */
export function MoePlacement({ native, family }: { native: NativeState | null | undefined; family?: string | null }) {
  if (family !== NEMOCHONK_FAMILY) return null;
  const row = (native?.catalog?.families ?? []).find(f => f.family === NEMOCHONK_FAMILY);
  const installed = (native?.installed?.models ?? []).some(m => `${m.model_name ?? ''} ${m.model ?? ''}`.toLowerCase().includes(NEMOCHONK_FAMILY));
  const engineUsable = localEnginePresent({ catalogAvailable: row?.available, installedModel: installed, engineUsable: native?.engine?.usable });
  const summary = moePlacementSummary({ family, engineUsable });
  if (!summary) return null;
  return (
    <div className="engine-warning" role="status">
      <Icon name="info" size={18}/>
      <div>
        <p><strong>{tr(summary.title)}</strong></p>
        {summary.lines.map(line => <p key={line}>{tr(line)}</p>)}
      </div>
    </div>
  );
}
