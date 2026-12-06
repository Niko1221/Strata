import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Icon, type IconName } from './Icon';

type Variant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'soft';
type Size = 'sm' | 'md' | 'lg';

export function Button({
  children,
  variant = 'secondary',
  size = 'md',
  icon,
  trailing,
  loading = false,
  full = false,
  className = '',
  type = 'button',
  ...rest
}: {
  children?: ReactNode;
  variant?: Variant;
  size?: Size;
  icon?: IconName;
  trailing?: IconName;
  loading?: boolean;
  full?: boolean;
  className?: string;
} & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type={type}
      className={`btn btn--${variant} btn--${size} ${full ? 'btn--full' : ''} ${className}`.trim()}
      disabled={rest.disabled || loading}
      {...rest}
    >
      {loading ? <span className="btn__spin" aria-hidden="true" /> : icon ? <Icon name={icon} size={size === 'sm' ? 15 : 17} /> : null}
      {children ? <span>{children}</span> : null}
      {trailing ? <Icon name={trailing} size={size === 'sm' ? 15 : 17} /> : null}
    </button>
  );
}
