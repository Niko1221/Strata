import type { ReactNode } from 'react';

export function Field({ label, hint, htmlFor, children, inline = false }: { label: string; hint?: ReactNode; htmlFor?: string; children: ReactNode; inline?: boolean }) {
  return (
    <div className={`field ${inline ? 'field--inline' : ''}`.trim()}>
      <label className="field__label" htmlFor={htmlFor}>{label}</label>
      <div className="field__control">{children}</div>
      {hint ? <p className="field__hint">{hint}</p> : null}
    </div>
  );
}

export function Select({ value, onChange, options, ariaLabel }: { value: string; onChange: (value: string) => void; options: Array<{ value: string; label: string }>; ariaLabel: string }) {
  return (
    <select className="select" value={value} aria-label={ariaLabel} onChange={(event) => onChange(event.target.value)}>
      {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
    </select>
  );
}
