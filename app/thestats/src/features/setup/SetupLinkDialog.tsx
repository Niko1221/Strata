import { useEffect, useState } from 'react';
import { chooseSetupLink, setupLinkState, type SetupLinkState } from '../../core/host';
import { Button } from '../../ui/Button';
import { Modal } from '../../ui/Modal';

/**
 * First-run choice: import an existing Strata setup into The Strats, or start
 * fresh. Shown once per launch, only when the host is reachable and its
 * read-only link-state says an old Strata config exists (`hasStrataConfig`)
 * and no choice is recorded yet in OUR file (`state` is neither `imported`
 * nor `separate`). Host-offline/browser builds answer `null` from
 * `setupLinkState()`, so the dialog never appears there.
 *
 * "Start fresh" is the primary, focused default: nothing is imported unless
 * the person explicitly chooses "Import from Strata". Importing copies
 * settings and the models-folder pointer into The Strats' own file; Strata
 * itself is not changed and no files move. Closing via X/Escape/backdrop
 * dismisses this session without recording anything: the next launch asks
 * again. Choosing posts the choice; success dismisses for this session,
 * failure keeps the dialog open with the host's error inline.
 */
export function SetupLinkDialog({ onOpenChange }: { onOpenChange?: (open: boolean) => void }) {
  const [link, setLink] = useState<SetupLinkState | null>(null);
  const [dismissed, setDismissed] = useState(false);
  const [busy, setBusy] = useState<'import' | 'separate' | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const record = await setupLinkState();
      if (cancelled || !record) return;
      if (record.hasStrataConfig === true && record.state !== 'imported' && record.state !== 'linked' && record.state !== 'separate') {
        setLink(record);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const open = link !== null && !dismissed;

  useEffect(() => { onOpenChange?.(open); }, [open, onOpenChange]);

  // The Modal focuses its first focusable control (Close). Starting fresh is
  // the default (nothing imported), so move focus to it once the dialog opens.
  useEffect(() => {
    if (!open) return;
    const timer = window.setTimeout(() => {
      document.querySelector<HTMLElement>('.setup-link__fresh')?.focus();
    }, 60);
    return () => window.clearTimeout(timer);
  }, [open]);

  const close = () => { if (!busy) setDismissed(true); };

  const choose = async (mode: 'import' | 'separate') => {
    setBusy(mode);
    setError(null);
    try {
      await chooseSetupLink(mode);
      setDismissed(true);
    } catch (err) {
      setError(err instanceof Error && err.message ? err.message : 'The setup choice could not be saved. Try again.');
    } finally {
      setBusy(null);
    }
  };

  if (!link) return null;

  return (
    <Modal
      open={open}
      title="Import from Strata?"
      onClose={close}
      width={560}
      actions={(
        <>
          <Button variant="secondary" disabled={busy !== null} loading={busy === 'import'} onClick={() => { void choose('import'); }}>Import from Strata</Button>
          <Button variant="primary" className="setup-link__fresh" disabled={busy !== null} loading={busy === 'separate'} onClick={() => { void choose('separate'); }}>Start fresh</Button>
        </>
      )}
    >
      <p className="lede">An existing Strata setup was found on this computer. Importing copies its settings and models folder into The Strats. Strata itself is not changed.</p>
      {link.dataFolder ? (
        <p className="fine">Detected data folder: <code style={{ wordBreak: 'break-all' }}>{link.dataFolder}</code></p>
      ) : null}
      <p className="fine">No files move and chats stay separate.</p>
      {error ? <div className="notice notice--warn" role="alert">{error}</div> : null}
    </Modal>
  );
}
