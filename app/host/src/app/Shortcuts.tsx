import { tr } from '../lib/i18n';
import { useState } from 'react';
import { Dialog, Btn, IconBtn } from '../components/ui';
import { setShortcuts, useStore } from '../lib/store';
import { getCommands, MOD } from '../lib/commands';
import { bindingFor, bindingEqual, bindingKeys, eventBinding, resetBindings, setBinding, useBindings } from '../lib/shortcut-bindings';
import '../styles/settings-editors.css';

export function ShortcutsDialog() {
    const open = useStore(s => s.shortcutsOpen);
    useBindings();
    const [recording, setRecording] = useState<string | null>(null);
    const [issue, setIssue] = useState<{id: string; text: string; conflict?: string} | null>(null);
    const [reset, setReset] = useState(false);
    if (!open) return null;
    const rows = [...getCommands().filter(c => c.key).map(c => ({ id: c.id, label: c.label, binding: c.binding ?? null, group: c.group })), { id: 'chat:send', label: 'Send message', binding: bindingFor('chat:send', { key: 'enter', mod: false, alt: false, shift: false }), group: 'Chat' }];
    const stop = () => { setRecording(null); setIssue(null); };
    const close = () => { stop(); setReset(false); setShortcuts(false); };
    function store(id: string, commit: () => void) {
        try { commit(); stop(); }
        catch { setIssue({ id, text: tr('The choice was not saved.') }); }
    }
    function record(id: string, e: React.KeyboardEvent) {
        if (e.nativeEvent.isComposing || e.keyCode === 229) return;
        if (e.key === 'Tab') { setRecording(null); return; }
        e.preventDefault();
        e.stopPropagation();
        if (['Meta', 'Control', 'Shift', 'Alt'].includes(e.key)) return;
        if (e.key === 'Escape') { stop(); return; }
        const b = eventBinding(e);
        if (id === 'chat:send' ? b.key !== 'enter' || b.alt || b.shift : !b.mod || ['tab', 'escape', 'enter'].includes(b.key)) {
            setIssue({id, text: tr(id === 'chat:send' ? 'Use Enter or Command/Ctrl + Enter. Shift + Enter stays available for a new line.' : 'Use Command/Ctrl with a letter, number or punctuation key.')});
            return;
        }
        const duplicate = rows.find(r => r.id !== id && bindingEqual(r.binding, b));
        if (duplicate) {
            setIssue({id, text: tr('Already assigned to {0}. Clear or change that binding first.', [tr(duplicate.label)]), conflict: duplicate.id});
            return;
        }
        store(id, () => setBinding(id, b));
    }
    const desktop = '__TAURI_INTERNALS__' in window;
    return <Dialog open={open} className="settings-editor shortcuts-dialog" title={tr('Keyboard shortcuts')} onClose={close}
        actions={<>
            {issue?.id === 'reset' && <span role="alert" className="small inline-error">{issue.text}</span>}
            <Btn onClick={() => { stop(); setReset(true); }}>{tr('Restore defaults')}</Btn>
            <Btn variant="primary" onClick={close}>{tr('Done')}</Btn>
        </>}>
        <p className="small muted">{tr(desktop ? 'Click a shortcut, then press your preferred keys. Changes are saved on this device. Escape cancels recording.' : 'Click a shortcut, then press your preferred keys. Changes are saved in this browser. Escape cancels recording.')}</p>
        <div className="shortcut-editor">{[...new Set(rows.map(r => r.group))].map(group =>
          <section key={group}><h3 className="h4">{tr(group)}</h3>
            <div className="st-card st-card--flush">{rows.filter(r => r.group === group).map(r =>
              <div className="shortcutrow" key={r.id}>
                <div className="shortcutrow__label">{tr(r.label)}</div>
                <button className="shortcut-capture" id={'shortcut-' + r.id} data-initial-focus={r === rows[0] || undefined}
                  aria-label={tr('Change shortcut for {0}', [tr(r.label)])} aria-pressed={recording === r.id}
                  aria-describedby={issue?.id === r.id ? 'binding-error-' + r.id : undefined}
                  data-recording={recording === r.id || undefined} onClick={() => { setRecording(recording === r.id ? null : r.id); setIssue(null); }}
                  onKeyDown={e => { if (recording === r.id) record(r.id, e); }}>
                    {recording === r.id ? tr('Press keys…') : bindingKeys(r.binding, MOD).map(k => <kbd key={k} className="kbd">{tr(k)}</kbd>)}
                </button>
                {r.id !== 'chat:send' && <IconBtn name="x" title={tr('Clear shortcut for {0}', [tr(r.label)])} disabled={!r.binding} onClick={() => store(r.id, () => setBinding(r.id, null))}/>}
                  {issue?.id === r.id && <div role="alert" ref={el => { el?.scrollIntoView({block:'nearest'}); }} className="inline-error small" id={'binding-error-' + r.id}>
                    {issue.text}
                    {issue.conflict && <button className="shortcut-jump" onClick={() => {
                        stop(); document.getElementById('shortcut-' + issue.conflict)?.focus();
                    }}>{tr('Show shortcut')}</button>}
                  </div>}
              </div>
            )}</div>
          </section>
        )}</div>
        <p className="xs muted">{tr('Shift + Enter adds a new line. Type / for chat commands. Escape closes panels.')}</p>
        <Dialog compact className="settings-editor" title={tr('Restore defaults')} open={reset} onClose={() => setReset(false)}
          actions={<><Btn data-initial-focus onClick={() => setReset(false)}>{tr('Cancel')}</Btn>
            <Btn variant="danger" onClick={() => { store('reset', resetBindings); setReset(false); }}>{tr('Restore defaults')}</Btn></>}>
          <p>{tr('This replaces all your custom keyboard shortcuts.')}</p>
        </Dialog>
    </Dialog>;
}
export { MOD };
