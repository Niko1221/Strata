import { profileLabel, profileStreams, starterPle, starterStorageGb, profileTransferGb } from '../lib/starter';
import { gb } from '../lib/format';
import { tr } from '../lib/i18n';
import { expectedSsdGb, modelHardware } from '../lib/model-pick';
import type { NativeState } from '../lib/native';
import type { CatalogVersion } from '../lib/native-catalog';
import { versionMemoryGb } from '../lib/native-fit';
import { Icon } from './ui';
import { contextLabel, validContext } from '../lib/model-context';
import '../styles/model-reason.css';

export function SsdNote({ native, version, ple }: { native: NativeState; version: CatalogVersion; ple?: string }) {
    if (profileStreams(version, ple ?? native.installed?.models.find(m => m.model === version.id)?.q4Ple ?? starterPle(version, native)))
        return <span className="model-ssd-note">{tr('Reading from the SSD may slow replies.')}</span>;
    const amount = expectedSsdGb(version, native);
    return amount > 0 ? <span className="model-ssd-note">
        {tr('Reading about {0} from SSD may slow replies.', [gb(amount, Number.isInteger(amount) ? 0 : 1)])}
    </span> : null;
}

export function placementLabel(version: CatalogVersion) {
    const mode = version.qwen4?.mode;
    return mode === 'resident' ? tr('Fits in GPU memory') : mode === 'hybrid' ? tr('Uses GPU memory and RAM') :
        mode === 'unified' ? tr('Shared memory') : '';
}

/** Keep the basis of the suggestion reachable by keyboard, without a popover. */
export function ModelReason({ native, version, alternative = false, compact = false, manual = false, firstChat = false, context }: {
    native: NativeState; version: CatalogVersion; alternative?: boolean; compact?: boolean; manual?: boolean; firstChat?: boolean; context?: number;
}) {
    const { gpu, ram_gb, vram_gb, shared } = modelHardware(native);
    const estimate = versionMemoryGb(version);
    const ple = native.installed?.models.find(m => m.model === version.id)?.q4Ple ?? starterPle(version, native);
    const label = profileLabel(version, ple, !firstChat);
    const amount = profileTransferGb(version, ple);
    const free = native.downloadFreeBytes;
    // Chat keeps the SSD warning visible below this disclosure, even while closed.
    const placement = profileStreams(version, ple) ? (firstChat ? '' : tr('May read from SSD')) : placementLabel(version);
    if (!gpu || !ram_gb) return null;
    return <details className="model-reason" key={version.id} onKeyDown={e => {
        if (e.key !== 'Escape' || !e.currentTarget.open || e.nativeEvent.isComposing || e.keyCode === 229) return;
        e.preventDefault();
        e.stopPropagation();
        e.currentTarget.open = false;
        e.currentTarget.querySelector('summary')?.focus({ preventScroll: true });
    }}>
        <summary><Icon name="chevron" size={13}/>
            {tr(manual ? 'Why this model?' : compact ? alternative ? 'Compatible alternative' : 'Recommended for this computer' : 'Why this model?')}
        </summary>
        <div>
            {alternative && compact && <span>{tr('The suggested version is unavailable on this computer.')}</span>}
            {label && placement && <span><bdi>{label}</bdi> · {placement}</span>}
            <span>{shared ? gpu.name + ' · ' + tr('Shared memory') :
                tr('{0} · {1} graphics memory', [gpu.name, gb(vram_gb, Number.isInteger(vram_gb) ? 0 : 1)])}</span>
            <span>{tr('{0} RAM', [gb(ram_gb, Number.isInteger(ram_gb) ? 0 : 1)])}{estimate && !label ? ' · ' + tr('Needs {0} of memory', [gb(estimate)]) : ''}</span>
            {label && amount && !version.installed && !version.files_on_disk && <span>{tr('Storage needed')} · {gb(starterStorageGb(version, amount))}{free != null && Number.isFinite(free) && <> · {tr('{0} free', [gb(free / 1e9, 1)])}</>}</span>}
            {shared && <span>{tr('Shared graphics memory is counted once.')}</span>}
            <span>{validContext(context) && <>{tr('{0} context', [contextLabel(context)])} · </>}{tr('Longer conversations use more memory.')}</span>
        </div>
    </details>;
}
