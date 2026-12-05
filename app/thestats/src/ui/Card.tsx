import type { ReactNode } from 'react';

export function Card({ children, className = '', as: Tag = 'section' }: { children: ReactNode; className?: string; as?: 'section' | 'div' | 'article' }) {
  return <Tag className={`card ${className}`.trim()}>{children}</Tag>;
}

export function CardHead({ title, hint, action, icon }: { title: ReactNode; hint?: ReactNode; action?: ReactNode; icon?: ReactNode }) {
  return (
    <header className="card__head">
      <div className="card__title">
        {icon ? <span className="card__icon">{icon}</span> : null}
        <div>
          <h2>{title}</h2>
          {hint ? <p className="card__hint">{hint}</p> : null}
        </div>
      </div>
      {action ? <div className="card__action">{action}</div> : null}
    </header>
  );
}
