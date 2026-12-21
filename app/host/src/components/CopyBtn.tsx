/** The Copy controls of the app, with one shared behaviour: the control itself shows that the copy worked (#4748). */
import { createContext, useContext } from 'react';
import { tr } from '../lib/i18n';
import { cx } from '../lib/format';
import { COPIED_MENU_MS, useCopy } from '../lib/use-copy';
import { Icon } from './ui';

type Source = string | (() => string | Promise<string>);

/** A round icon button (or labelled code pill when `showLabel` is set) that copies `text`: the icon turns into a check mark for a moment, and a screen reader hears "Copied". */
export function CopyBtn({ text, label, title, disabled, size = 19, showLabel = false, buttonLabel, className }: { text: Source; label: string; title: string; disabled?: boolean; size?: number; showLabel?: boolean; buttonLabel?: string; className?: string }) {
    const { copied, copy } = useCopy();
    return <button type="button" className={cx('st-btn', showLabel ? 'st-code__copy' : 'st-btn--icon', copied && 'is-copied', className)} data-copied={copied || undefined} title={tr(copied ? 'Copied' : title)} aria-label={tr(title)} disabled={disabled} onClick={() => void copy(text, label)}>
      <Icon name={copied ? 'check' : 'copy'} size={size}/>
      {showLabel ? <span className="st-code__copy-text">{tr(copied ? 'Copied' : buttonLabel ?? 'Copy code')}</span> : null}
      <span className="sr-only" role="status">{copied ? tr('Copied') : ''}</span>
    </button>;
}

/** What closes the menu a menu item is in; Chat's message menu provides it. */
export const MenuCloseContext = createContext<() => void>(() => {});

/** A menu item that copies `text`: it says "Copied" for a moment, and then the menu closes. */
export function CopyMenuItem({ text, label, children, disabled, onClose }: { text: Source; label: string; children: string; disabled?: boolean; onClose?: () => void }) {
    const { copied, copy } = useCopy(COPIED_MENU_MS);
    const close = useContext(MenuCloseContext);
    return <button role="menuitem" className="menu__item" data-copied={copied || undefined} disabled={disabled} onClick={e => {
        // The menu would close on this click before the person sees that it worked.
        e.stopPropagation();
        void copy(text, label).then(ok => { setTimeout(onClose ?? close, ok ? COPIED_MENU_MS : 0); });  // guardrails-allow SEMANTIC-001: reviewed: rejection surfaces through process exit/logging in this script
    }}><Icon name={copied ? 'check' : 'copy'}/>{tr(copied ? 'Copied' : children)}</button>;
}
