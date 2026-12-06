import { useApp } from '../core/store';
import { Icon } from './Icon';

export function Toasts() {
  const { toasts, dismissToast } = useApp();
  if (!toasts.length) return null;
  return (
    <div className="toasts" role="status" aria-live="polite">
      {toasts.map((toast) => (
        <div key={toast.id} className={`toast toast--${toast.tone}`}>
          <span className="toast__icon">
            <Icon name={toast.tone === 'danger' || toast.tone === 'warn' ? 'alert' : toast.tone === 'success' ? 'check' : 'info'} size={17} />
          </span>
          <span className="toast__message">{toast.message}</span>
          <button type="button" className="toast__close" aria-label="Dismiss" onClick={() => dismissToast(toast.id)}>
            <Icon name="x" size={15} />
          </button>
        </div>
      ))}
    </div>
  );
}
