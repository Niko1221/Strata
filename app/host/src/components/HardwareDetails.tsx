import { tr } from '../lib/i18n';
import { inventoryCards, memoryInventory } from '../lib/hardware-summary';
import { sizeGb } from '../lib/format';
import type { Hardware } from '../lib/types';
import type { NativeState } from '../lib/native';
export function HardwareDetails({ hardware, native }: {
    hardware: Hardware | null;
    native: NativeState['hardware'] | undefined;
}) {
    if (!hardware && !native) return null;
    const gpus = inventoryCards(hardware?.gpus ?? [], native?.gpus ?? []);
    const memory = memoryInventory({
        memory: { totalGb: hardware?.memory.totalGb ?? native?.ram_gb ?? 0 },
        accelerator: hardware?.accelerator,
        gpus,
    });
    return <details className="model-help-memory">
        <summary>{tr('Your computer')}</summary>
        <dl className="engine-offer">
            <div><dt>{tr('RAM')}</dt><dd><strong>{sizeGb(memory.ram)}</strong></dd></div>
            <div><dt>{tr('VRAM')}</dt><dd><strong>{memory.shared ? tr('Shared') : sizeGb(memory.vram)}</strong></dd></div>
            <div><dt>{tr('Total memory')}</dt><dd><strong>{sizeGb(memory.total)}</strong></dd></div>
        </dl>
        {memory.shared && <small className="muted">{tr('One shared memory pool')}</small>}
        {gpus.length > 0 && <ul aria-label={tr('GPU memory breakdown')}>
            {gpus.map(gpu => <li key={gpu.id}><span>{gpu.name}</span><strong>{gpu.unified ? tr('Shared with RAM') : sizeGb(Math.max(0, gpu.vramGb || 0))}</strong></li>)}
        </ul>}
    </details>;
}
