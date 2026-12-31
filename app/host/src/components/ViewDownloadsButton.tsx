import { closeSettings } from '../lib/router';
import { tr } from '../lib/i18n';
import { useSettingsClose } from '../lib/settings-drafts';
import { Icon } from './ui';

/** Reuse the live list. If it opened Storage, dismiss only the upper surface. */
export function ViewDownloadsButton({ transferId }: { transferId?: string } = {}) {
  const leave = useSettingsClose();
  return (
    <button type="button" className="st-btn st-btn--secondary st-btn--sm"
      data-download-target={transferId}
      onClick={event => {
        // Safari does not focus buttons on click. Give the dialog a return
        // target and let the list identify the initiating transfer.
        if (transferId) event.currentTarget.focus({ preventScroll: true });
        if (document.querySelector('.downloads-dialog')) {
          leave(closeSettings);
        } else document.querySelector<HTMLButtonElement>('[data-open-downloads]')?.click();
      }}
    >
      <Icon name="download"/>{tr(transferId ? 'View in Downloads' : 'View downloads')}
    </button>
  );
}
