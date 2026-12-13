import { createContext, Fragment, useContext, type ReactNode } from 'react';
import { findParts } from '../lib/find-in-chat';

const FindQuery = createContext('');

export function FindHighlightProvider({ query, children }: { query: string; children: ReactNode }) {
    return <FindQuery.Provider value={query}>{children}</FindQuery.Provider>;
}

export function useFindQuery(): string {
    return useContext(FindQuery);
}

export function highlightText(text: string, query: string): ReactNode {
    if (!text || !query)
        return text;
    const parts = findParts(text, query);
    if (parts.length === 1 && !parts[0].hit)
        return text;
    return parts.map((part, index) => part.hit
        ? <mark key={index} className="st-find-hit">{part.text}</mark>
        : <Fragment key={index}>{part.text}</Fragment>);
}

export function HighlightedText({ text }: { text: string }) {
    const query = useFindQuery();
    return <>{highlightText(text, query)}</>;
}
