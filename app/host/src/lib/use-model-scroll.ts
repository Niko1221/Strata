import { useLayoutEffect, useRef } from 'react';
import { useKept } from './kept-state';

/** Tabs share a scrolling screen, but each retains its own position in this session. */
export function useModelScroll<T extends HTMLElement>(key: string) {
    const root = useRef<T>(null);
    const [position] = useKept('models.scroll.' + key, { top: 0 });
    useLayoutEffect(() => {
        const area = root.current?.closest<HTMLElement>('.main__body');
        if (!area) return;
        area.scrollTop = position.top;
        return () => { position.top = area.scrollTop; };
    }, [position]);
    return root;
}
