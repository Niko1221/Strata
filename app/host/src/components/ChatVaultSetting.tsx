import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Btn, ErrorNotice, Select } from './ui';

interface VaultStatus {
  enabled: boolean;
  unlocked: boolean;
  autoLockMin: number;
  maxFailedAttempts: number;
  failedAttempts: number;
  lockedAt: number | null;
  lastActivityAt: number | null;
}

const DEFAULT_STATUS: VaultStatus = {
  enabled: false,
  unlocked: false,
  autoLockMin: 15,
  maxFailedAttempts: 0,
  failedAttempts: 0,
  lockedAt: null,
  lastActivityAt: null,
};

export function ChatVaultSetting() {
  const [status, setStatus] = useState<VaultStatus>(DEFAULT_STATUS);
  const [pin, setPin] = useState('');
  const [confirmPin, setConfirmPin] = useState('');
  const [oldPin, setOldPin] = useState('');
  const [newPin, setNewPin] = useState('');
  const [confirmNewPin, setConfirmNewPin] = useState('');
  const [autoLockMin, setAutoLockMin] = useState('15');
  const [panicWipe, setPanicWipe] = useState(false);
  const [maxFails, setMaxFails] = useState('5');
  const [pending, setPending] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    let alive = true;
    api.get<VaultStatus>('/api/vault/status')
      .then(res => { if (alive && res) setStatus(res); })
      .catch(err => { if (alive) setError(err instanceof Error ? err.message : String(err)); });
    return () => { alive = false; };
  }, []);

  async function enableVault() {
    if (pin.length < 4) return setError(tr('PIN must be 4–128 characters.'));
    if (pin !== confirmPin) return setError(tr('PINs do not match.'));
    setPending(true);
    setError('');
    setMessage('');
    try {
      const res = await api.post<VaultStatus>('/api/vault/enable', {
        pin,
        autoLockMin: Number(autoLockMin),
        maxFailedAttempts: panicWipe ? Math.max(3, Math.min(20, Number(maxFails) || 5)) : 0,
      });
      setStatus(res);
      setPin('');
      setConfirmPin('');
      setMessage(tr('Private chat vault enabled and unlocked.'));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPending(false);
    }
  }

  async function unlockVault() {
    setPending(true);
    setError('');
    setMessage('');
    try {
      const res = await api.post<VaultStatus & { ok: boolean; wiped?: boolean; remainingAttempts?: number | null }>('/api/vault/unlock', { pin });
      setStatus(res);
      setPin('');
      if (res.wiped) setMessage(tr('Too many wrong PINs. Private vault was wiped.'));
      else if (!res.ok) {
        const left = res.remainingAttempts != null ? ` (${res.remainingAttempts} left before wipe)` : '';
        setError(tr(`Wrong PIN.${left}`));
      } else {
        setMessage(tr('Vault unlocked.'));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPending(false);
    }
  }

  async function lockVault() {
    setPending(true);
    setError('');
    setMessage('');
    try {
      setStatus(await api.post<VaultStatus>('/api/vault/lock', {}));
      setMessage(tr('Vault locked.'));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPending(false);
    }
  }

  async function changePin() {
    if (!oldPin) return setError(tr('Enter your current PIN.'));
    if (newPin.length < 4) return setError(tr('New PIN must be 4–128 characters.'));
    if (newPin !== confirmNewPin) return setError(tr('New PINs do not match.'));
    setPending(true);
    setError('');
    setMessage('');
    try {
      const res = await api.post<VaultStatus & { ok: boolean; reencryptedCount?: number }>('/api/vault/rekey', { oldPin, newPin });
      setStatus(res);
      setOldPin('');
      setNewPin('');
      setConfirmNewPin('');
      setMessage(tr(`PIN updated (${res.reencryptedCount ?? 0} chat${res.reencryptedCount === 1 ? '' : 's'} re-encrypted).`));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPending(false);
    }
  }

  async function disableVault() {
    if (!pin) return setError(tr('Enter your current PIN to disable the vault.'));
    setPending(true);
    setError('');
    setMessage('');
    try {
      const res = await api.post<VaultStatus>('/api/vault/disable', { pin });
      setStatus(res);
      setPin('');
      setMessage(tr('Private chat vault disabled. Regular chats are unchanged.'));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPending(false);
    }
  }

  if (!status.enabled) {
    return (
      <div className="stack stack--xs">
        <span className="xs muted">{tr('Off by default. Existing chats remain untouched.')}</span>
        <div className="row" style={{ gap: '8px', flexWrap: 'wrap' }}>
          <input type="password" className="st-input" placeholder={tr('New PIN (4+ chars)')} aria-label={tr('New vault PIN')}
            value={pin} disabled={pending} onChange={e => setPin(e.target.value)} />
          <input type="password" className="st-input" placeholder={tr('Confirm PIN')} aria-label={tr('Confirm vault PIN')}
            value={confirmPin} disabled={pending} onChange={e => setConfirmPin(e.target.value)} />
        </div>
        <div className="row" style={{ gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
          <Select
            ariaLabel={tr('Vault auto-lock timeout')}
            value={autoLockMin}
            disabled={pending}
            options={[
              { value: '5', label: 'Lock after 5 min' },
              { value: '15', label: 'Lock after 15 min' },
              { value: '60', label: 'Lock after 60 min' },
              { value: '0', label: 'Manual lock only' },
            ]}
            onChange={setAutoLockMin}
          />
          <label className="row xs" style={{ gap: '6px' }}>
            <input type="checkbox" checked={panicWipe} disabled={pending} onChange={e => setPanicWipe(e.target.checked)} />
            <span>{tr('Panic wipe on repeated wrong PINs')}</span>
          </label>
          {panicWipe && (
            <input type="number" className="st-input" style={{ width: '70px' }} min={3} max={20}
              aria-label={tr('Max failed PIN attempts')} value={maxFails} disabled={pending} onChange={e => setMaxFails(e.target.value)} />
          )}
        </div>
        {panicWipe && (
          <p className="xs" role="alert">{tr('Warning: encrypted vault chats are permanently deleted after the configured failed PIN limit.')}</p>
        )}
        <div>
          <Btn size="sm" variant="primary" disabled={pending} onClick={() => void enableVault()}>{tr('Enable vault')}</Btn>
        </div>
        {message && <p className="xs muted" role="status">{message}</p>}
        {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
      </div>
    );
  }

  if (!status.unlocked) {
    return (
      <div className="stack stack--xs">
        <span className="xs muted">
          {tr('Locked')}
          {status.maxFailedAttempts > 0 ? ` · ${tr('Panic wipe armed at')} ${status.maxFailedAttempts}` : ''}
        </span>
        <div className="row" style={{ gap: '8px' }}>
          <input type="password" className="st-input" placeholder={tr('Enter PIN')} aria-label={tr('Vault PIN')}
            value={pin} disabled={pending} onChange={e => setPin(e.target.value)} />
          <Btn size="sm" variant="primary" disabled={pending || !pin} onClick={() => void unlockVault()}>{tr('Unlock')}</Btn>
        </div>
        {message && <p className="xs muted" role="status">{message}</p>}
        {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
      </div>
    );
  }

  return (
    <div className="stack stack--xs">
      <div className="row" style={{ gap: '8px', alignItems: 'center' }}>
        <span className="small">{tr('Unlocked')}</span>
        <Btn size="sm" disabled={pending} onClick={() => void lockVault()}>{tr('Lock now')}</Btn>
      </div>
      <details className="disclosure">
        <summary className="xs">{tr('Change PIN')}</summary>
        <div className="stack stack--xs" style={{ marginTop: '6px' }}>
          <div className="row" style={{ gap: '8px', flexWrap: 'wrap' }}>
            <input type="password" className="st-input" placeholder={tr('Current PIN')} aria-label={tr('Current PIN for change')}
              value={oldPin} disabled={pending} onChange={e => setOldPin(e.target.value)} />
            <input type="password" className="st-input" placeholder={tr('New PIN (4+ chars)')} aria-label={tr('New PIN for change')}
              value={newPin} disabled={pending} onChange={e => setNewPin(e.target.value)} />
            <input type="password" className="st-input" placeholder={tr('Confirm new PIN')} aria-label={tr('Confirm new PIN for change')}
              value={confirmNewPin} disabled={pending} onChange={e => setConfirmNewPin(e.target.value)} />
          </div>
          <div>
            <Btn size="sm" disabled={pending || !oldPin || !newPin} onClick={() => void changePin()}>{tr('Update PIN')}</Btn>
          </div>
        </div>
      </details>
      <details className="disclosure">
        <summary className="xs">{tr('Disable vault')}</summary>
        <div className="row" style={{ gap: '8px', marginTop: '6px' }}>
          <input type="password" className="st-input" placeholder={tr('Current PIN')} aria-label={tr('Current vault PIN')}
            value={pin} disabled={pending} onChange={e => setPin(e.target.value)} />
          <Btn size="sm" variant="danger" disabled={pending || !pin} onClick={() => void disableVault()}>{tr('Disable')}</Btn>
        </div>
      </details>
      {message && <p className="xs muted" role="status">{message}</p>}
      {error && <ErrorNotice message={error} onDismiss={() => setError('')} />}
    </div>
  );
}
