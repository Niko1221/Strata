import { tr } from '../lib/i18n';
import { useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { measureFrame, placeAnchored } from '../lib/overlay-place';
export function FloatingMenu({ anchor, title, onClose, children, width = 232, side = false, dialog = false }: {
    anchor: HTMLElement | null;
    title: string;
    onClose: () => void;
    children: React.ReactNode;
    width?: number;
    side?: boolean;
    /** Searchable pickers own keyboard navigation and initial focus. */
    dialog?: boolean;
}) {
    const ref = useRef<HTMLDivElement>(null);
    const restoreFocus = useRef(true);
    const search = useRef({ at: 0, prefix: '' });
    const [placed, setPlaced] = useState<{ left: number; top: number; maxWidth?: number; maxHeight?: number; height?: number }>({ left: 12, top: 12 });
    useLayoutEffect(() => {
        restoreFocus.current = true;
        // Placed in visual pixels and written in the page's own pixels (lib/overlay-place.ts): the page may be scaled by "Interface size" (#4653).
        // Remember the opening height of searchable dialogs. When the menu is
        // above its trigger, a short query must not move the search box under it.
        let openingHeight: number | undefined;
        const place = () => {
            const el = ref.current;
            const { scale, viewport } = measureFrame();
            const rect = anchor?.getBoundingClientRect();
            const natural = el ? Math.max(el.getBoundingClientRect().height, el.scrollHeight * scale) : 200 * scale;
            const home = { left: 12, top: 12, right: 12, bottom: 12 };
            openingHeight ??= natural / scale;
            const height = dialog ? openingHeight * scale : natural;
            const p = placeAnchored({ anchor: rect ?? home, size: { width: width * scale, height }, viewport, scale, side });
            setPlaced({ left: p.left, top: p.top, maxWidth: p.maxWidth, maxHeight: p.maxHeight,
                height: dialog && p.above ? Math.min(openingHeight, p.maxHeight) : undefined });
        };
        place();
        if (!dialog) ref.current?.querySelector<HTMLElement>('[role="menuitem"]:not(:disabled), [role="menuitemradio"]:not(:disabled)')?.focus();
        const resize = new ResizeObserver(place);
        if (ref.current)
            resize.observe(ref.current);
        const outside = (e: PointerEvent) => { if (!ref.current?.contains(e.target as Node) && !anchor?.contains(e.target as Node)) {
            // Clicking directly into another control (e.g., chat input) must keep focus there instead of yanking it back to the trigger.
            restoreFocus.current = false;
            onClose();
        } };
        document.addEventListener('pointerdown', outside, true);
        // Coalesce resize/scroll repositioning to one layout measurement per animation frame (#11893).
        let frame = 0;
        const schedule = () => {
            if (frame)
                return;
            frame = requestAnimationFrame(() => { frame = 0; place(); });
        };
        window.addEventListener('resize', schedule);
        const reposition = (event: Event) => {
            if (!ref.current?.contains(event.target as Node)) schedule();
        };
        window.addEventListener('scroll', reposition, true);
        return () => {
            resize.disconnect();
            document.removeEventListener('pointerdown', outside, true);
            window.removeEventListener('resize', schedule);
            window.removeEventListener('scroll', reposition, true);
            if (frame) cancelAnimationFrame(frame);
            if (restoreFocus.current && anchor?.isConnected)
                anchor.focus({ preventScroll: true });
        };
    }, [anchor, width, side, dialog]);
    return createPortal(<div className="menu" role={dialog ? 'dialog' : 'menu'} data-menu-dialog={dialog || undefined} aria-label={tr(title)} ref={ref} style={{ ...placed, zIndex: anchor?.closest('[role="dialog"]') ? 'var(--layer-dialog-popover)' : 'var(--layer-popover)', width, maxWidth: placed.maxWidth ?? 'calc(100dvw - 24px)', maxHeight: placed.maxHeight ?? 'calc(100dvh - 24px)', overflowY: 'auto' }} onKeyDown={e => {
            if (dialog || e.nativeEvent.isComposing || e.keyCode === 229 || e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
            const nodes = Array.from(ref.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not(:disabled), [role="menuitemradio"]:not(:disabled)') ?? []);
            const at = nodes.indexOf(document.activeElement as HTMLElement);
            if (['Escape', 'Tab'].includes(e.key)) {
                e.preventDefault();
                e.stopPropagation();
                onClose();
            }
            if (e.key.length === 1 && e.key.trim() && nodes.length && !(e.target as HTMLElement).closest('input, textarea, [contenteditable=true]')) {
                // Match the localized accessible name, excluding shortcut hints.
                e.preventDefault();
                const now = performance.now();
                const letter = e.key.toLocaleLowerCase();
                const previous = now - search.current.at < 750 ? search.current.prefix : '';
                const match = (prefix: string, start: number) => [...nodes.slice(start), ...nodes.slice(0, start)].find(node =>
                    (node.getAttribute('aria-label') || node.textContent || '').trim().toLocaleLowerCase().startsWith(prefix));
                const hit = previous && match(previous + letter, Math.max(at, 0));
                search.current = { at: now, prefix: hit ? previous + letter : letter };
                (hit || match(letter, at + 1))?.focus();
            }
            if (['ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) {
                search.current.prefix = '';
                e.preventDefault();
                nodes[e.key === 'Home' ? 0 : e.key === 'End' ? nodes.length - 1 : (at + (e.key === 'ArrowDown' ? 1 : -1) + nodes.length) % nodes.length]?.focus();
            }
        }}>{tr(children)}</div>, document.body);
}
