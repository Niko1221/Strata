import type { Tone } from './Badge';

export function Progress({ value, tone = 'accent', label, thin = false }: { value: number; tone?: Tone; label?: string; thin?: boolean }) {
  const width = Math.max(0, Math.min(100, value));
  return (
    <div
      className={`progress ${thin ? 'progress--thin' : ''} progress--${tone}`}
      role="progressbar"
      aria-valuenow={Math.round(width)}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label={label}
    >
      <span style={{ width: `${width}%` }} />
    </div>
  );
}
