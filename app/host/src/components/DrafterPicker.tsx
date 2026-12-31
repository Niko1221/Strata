import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Select } from './ui';

export type DraftOption = {
    id: string;
    label: string;
    state: 'ready' | 'download' | 'unavailable';
    gb?: number;
    reason?: string;
};
type Inventory = { options: DraftOption[]; auto?: string };

// Keep machine detection out of library rendering and direct Load. A late reply
// for another model, installation or card selection must never label this one.
export function useDraftInventory(model: string | undefined, revision: string | undefined, cards: number[], busy: boolean) {
    const [retry, refresh] = useState(0);
    const [result, setResult] = useState<{key: string; data?: Inventory}>();
    const key = model && !busy ? JSON.stringify([model, revision, cards, retry]) : '';
    useEffect(() => {
        if (!key) { setResult(undefined); return; }
        let current = true;
        const timer = setTimeout(() => {
            api.post<Inventory>('/api/native/drafter-options', {model, expectedRevision: revision, gpus: cards})
                .then(data => {
                    if (!current) return;
                    const valid = Array.isArray(data?.options) && data.options.every(row =>
                        typeof row?.id === 'string' && typeof row.label === 'string' &&
                        ['ready', 'download', 'unavailable'].includes(row.state));
                    setResult(valid ? {key, data} : {key});
                })
                .catch(() => { if (current) setResult({key}); });
        }, 120);
        return () => { current = false; clearTimeout(timer); };
    }, [key]);
    const matched = key && result?.key === key ? result : undefined;
    return { data: matched?.data, pending: !!key && !matched, error: !!matched && !matched.data, retry: () => refresh(i => i + 1) };
}

export function DrafterPicker({choices, labels, value, onChange, disabled, inventory, note, hint, alias, missing}: {
    choices: string[]; labels: Record<string,string>; value: string; onChange: (choice:string) => void; disabled: boolean;
    inventory: ReturnType<typeof useDraftInventory>; note?: string | null; hint?: string | null; alias?: string;
    missing?: {kind:string; gb?:number | null} | null;
}) {
    const rows = inventory.data?.options ?? [];
    const key = (v: string) => v === 'on' ? alias ?? 'mtp' : v;
    const find = (v: string) => rows.find(row => row.id === key(v));
    const selected = find(value);
    const auto = rows.find(row => row.id === inventory.data?.auto);
    const options = choices.map(v => {
        const row = find(v);
        const reason = v === 'dflash2' && note || row?.reason;
        const unavailable = !!reason || row?.state === 'unavailable' || (!!inventory.data && !row && !['auto', 'off'].includes(v));
        const download = row?.state === 'download' || (!row && missing?.kind === key(v));
        const size = row?.gb ?? (missing?.kind === key(v) ? missing.gb : undefined);
        const state = unavailable ? tr('Unavailable') : row?.state === 'ready' ? tr('Ready') :
            download ? (size === 0 ? tr('Prepare locally') : size ? tr('Download {0} GB',[String(size)]) : tr('Download')) : '';
        const name = row?.label ?? labels[v] ?? v;
        return {value: v, label: state ? name + ' · ' + state : tr(name), disabled: unavailable, title: reason || (v === 'dflash2' && hint) || undefined};
    });
    const detail = inventory.error ? tr('Couldn’t check local files.') : inventory.pending ? tr('Checking local files…') :
        selected?.reason || (value === 'dflash2' && hint) || (value === 'auto' && auto && tr('Auto uses {0} on this computer.', [auto.label])) ||
        (value === 'auto' && inventory.data?.auto === 'off' && tr('Auto starts without drafting.')) || note;
    return <div className="native-choice__col model-drafter">
        <span className="native-choice__label">{tr('Drafting')}</span>
        <Select ariaLabel={tr('Drafting')} value={value} menuMinWidth={282} disabled={disabled} options={options} onChange={v => onChange(String(v))}/>
        <span role="status" className="small muted native-drafting-note">{detail}
            {inventory.error && <button type="button" className="model-drafter-retry" onClick={event => {
                event.currentTarget.closest('.model-drafter')?.querySelector<HTMLElement>('[role="combobox"]')?.focus();
                inventory.retry();
            }}>{tr('Retry')}</button>}
        </span>
    </div>;
}
