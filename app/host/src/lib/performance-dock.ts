import { useLayoutEffect, useRef, useState, type KeyboardEvent, type RefObject } from 'react';
import { useKept } from './kept-state';

interface Inspection {
    sessionId?: string;
    /** null follows the latest reply, including the first one in a new chat. */
    replyId: string | null;
    trigger: HTMLButtonElement;
}

export function usePerformanceDock(
    sessionId: string | undefined, latestId: string | undefined, splitWidth: number,
    setupVisible: boolean, scroller: RefObject<HTMLDivElement | null>, following: RefObject<boolean>,
) {
    const [target, setTarget] = useState<Inspection | null>(null);
    const [pinned, setPinned] = useKept('chat.pinMetrics', false);
    const inline = splitWidth >= 900;
    const open = !!target && !setupVisible && (!target.sessionId || target.sessionId === sessionId);
    // A disk read can finish after the person switched to Performance.
    const active = useRef(false);
    useLayoutEffect(() => {
        active.current = open;
        if (!open) setTarget(null);
        else if (!target?.sessionId && sessionId) setTarget(old => old && { ...old, sessionId });
    }, [sessionId, open]);

    // Reflow can move the message a reader is inspecting. Measure one visible
    // element, only on toggles. The existing follow-scroll logic owns the bottom.
    const anchor = useRef<{ element: Element; top: number } | null>(null);
    function rememberPosition(trigger?: HTMLElement) {
        const el = scroller.current;
        if (!el || (trigger && !inline) || following.current) return;
        const { x, y, width, height } = el.getBoundingClientRect();
        const element = trigger && el.contains(trigger) ? trigger :
            document.elementFromPoint(x + width / 2, y + height / 2)?.closest('.st-msg');
        if (element && el.contains(element)) anchor.current = { element, top: element.getBoundingClientRect().top };
    }
    useLayoutEffect(() => {
        const saved = anchor.current, el = scroller.current;
        anchor.current = null;
        if (!el || !saved || !el.contains(saved.element)) return;
        const scale = el.getBoundingClientRect().height / el.clientHeight || 1;
        el.scrollTop += (saved.element.getBoundingClientRect().top - saved.top) / scale;
    });

    function dismiss() {
        if (!open) return;
        rememberPosition();
        setTarget(null);
    }
    function close() {
        dismiss();
        const trigger = target?.trigger;
        // The mobile dialog releases inert in its cleanup. A reply can have
        // disappeared, or the toolbar can have remounted after the first send.
        requestAnimationFrame(() => {
            const main = scroller.current?.closest('.main');
            if (!main || main.closest('[inert]')) return;
            const button = trigger?.isConnected && trigger.getClientRects().length
                ? trigger : main.querySelector<HTMLElement>('.header-context-meter');
            (button?.getClientRects().length ? button : main.querySelector('textarea'))?.focus({ preventScroll: true });
        });
    }
    function show(trigger: HTMLButtonElement, replyId: string | null) {
        if (!open) rememberPosition(trigger);
        setTarget({ sessionId, trigger, replyId });
    }
    const selected = open ? target.replyId ?? latestId : undefined;
    function inspect(id: string, trigger: HTMLButtonElement) {
        if (id === selected) close();
        else show(trigger, id === latestId ? null : id);
    }
    function escape(event: KeyboardEvent<HTMLElement>) {
        if (!open || !inline || event.key !== 'Escape' || event.defaultPrevented ||
            event.nativeEvent.isComposing || event.keyCode === 229 ||
            !event.currentTarget.contains(event.target as Node)) return;
        event.preventDefault();
        event.stopPropagation();
        close();
    }
    return {
        open, active, inline, pinned, rememberPosition, selected, inspect, escape, close, dismiss,
        replyId: target?.replyId ?? null,
        toggle: (trigger: HTMLButtonElement) => open ? close() : show(trigger, null),
        pin: () => setPinned(value => !value),
        latest: () => setTarget(old => old && { ...old, replyId: null }),
    };
}
