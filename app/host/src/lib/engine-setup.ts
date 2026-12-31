import { useEffect, useState } from 'react';
import { api } from './client';

/** Shape of `/api/control/status` used to decide whether the first-run engine card should appear. */
export interface ControlStatusEngine {
    engine?: { usable?: boolean; shapes?: { shape?: string; usable?: boolean }[] } | null;
    shapeEngines?: { shape?: string; usable?: boolean }[];
    anyUsableEngine?: boolean;
    engineSetup?: boolean;
}

/**
 * Decide whether the first-run Qwen engine download card should open.
 * Returns `false` when a shape engine (such as `strata-inkling` or `strata-hy4`) is already installed and usable,
 * so users who only installed a shape engine are not prompted to download the 490 MB Qwen engine.
 */
export function engineNeededFromStatus(s: ControlStatusEngine | null | undefined): boolean | null {
    if (!s) return false;
    if (s.engineSetup) return null;
    if (s.anyUsableEngine === true) return false;
    if ((s.shapeEngines ?? []).some(x => x?.usable === true)) return false;
    if ((s.engine?.shapes ?? []).some(x => x?.usable === true)) return false;
    return !!s.engine && s.engine.usable === false;
}

/** Check on entry. Only the bundled engine unpacking (null) requires another check.
 * A stalled control service must still leave the local catalog and remote options available. */
export function useEngineNeeded(active = true): boolean | null | undefined {
    const [needed, setNeeded] = useState<boolean | null>();
    useEffect(() => {
        if (!active) { setNeeded(undefined); return; }
        const controller = new AbortController();
        const { signal } = controller;
        let timer: ReturnType<typeof setTimeout>;
        function accept(result: boolean | null) {
            if (signal.aborted) return;
            clearTimeout(timer);
            setNeeded(result);
            if (result === null) timer = setTimeout(ask, 2000);
        }
        function ask() {
            timer = setTimeout(() => { controller.abort(); setNeeded(false); }, 6000);
            void api.get<ControlStatusEngine>('/api/control/status', signal)
                .then(status => accept(engineNeededFromStatus(status)), () => accept(false));
        }
        ask();
        return () => { controller.abort(); clearTimeout(timer); };
    }, [active]);
    return active ? needed : undefined;
}
