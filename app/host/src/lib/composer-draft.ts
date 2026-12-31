export function newDraftKey(workspace: string | null) {
    return 'strata.chat-draft.new' + (workspace ? '.' + workspace : '');
}

// Only a history entry where this window actually edited an unassigned
// draft may restore it on Back. A fresh #/chat link keeps its usual meaning.
function plainChatEntry() {
    return ['', '#', '#/', '#/chat'].includes(window.location.hash);
}

export function markDraftEntry(key: string) {
    try {
        if (!plainChatEntry()) return;
        const state = window.history.state;
        if (state != null && (Object.getPrototypeOf(state) !== Object.prototype || state.strataDraftOwner === key)) return;
        window.history.replaceState({ ...state, strataDraftOwner: key }, '');
    } catch { /* New chat can still recover it when history is unavailable. */ }
}

export function hasNewDraft(workspace: string | null, source: 'command' | 'history') {
    try {
        const key = newDraftKey(workspace);
        if (source === 'history' && (!plainChatEntry() || window.history.state?.strataDraftOwner !== key)) return false;
        return !!sessionStorage.getItem(key)?.trim();
    } catch { return false; }
}

/** Keep typing off the storage path. The pending value belongs to the original
 * chat even if the composer is reused before the delay ends. */
export function draftWriter(save: (value: string) => void) {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let checkpoint: ReturnType<typeof setTimeout> | undefined;
    let pending = '';
    function flush() {
        if (timer === undefined) return;
        clearTimeout(timer);
        clearTimeout(checkpoint);
        timer = checkpoint = undefined;
        save(pending);
    }
    function write(value: string) {
        clearTimeout(timer);
        pending = value;
        if (value) {
            timer = setTimeout(flush, 250);
            // Bound loss during continuous typing as well as after a pause.
            checkpoint ??= setTimeout(flush, 750);
        } else {
            clearTimeout(checkpoint);
            timer = checkpoint = undefined;
            save(''); // Sending must also cancel a pending write.
        }
    }
    return { write, flush };
}

/** A typed slash query is replaced. Opening the command menu over a draft
 * instead prepends the chosen command to the text already there. */
export function insertCommand(command: string, draft: string) {
    return command + (/^\/\S*$/.test(draft) ? '' : draft);
}
