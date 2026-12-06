import type { ReactNode } from 'react';

export type Tone = 'neutral' | 'accent' | 'info' | 'warn' | 'danger' | 'muted';

export function Badge({ children, tone = 'neutral', dot = false, className = '' }: { children: ReactNode; tone?: Tone; dot?: boolean; className?: string }) {
  return (
    <span className={`badge badge--${tone} ${className}`.trim()}>
      {dot ? <span className="badge__dot" aria-hidden="true" /> : null}
      {children}
    </span>
  );
}
