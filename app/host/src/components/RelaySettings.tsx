/** The embedded relay server (strata-relay) as a Serving section: start or stop it and show the
 *  address a phone or another machine opens to keep chatting with this Strata. The relay proxies to
 *  this instance's /v1 API and is protected by its own 2FA + end-to-end encryption; this panel only
 *  controls the process. */
import { useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, ErrorNotice, Icon } from './ui';
import { CopyBtn } from './CopyBtn';
import { useStore, startRelay, stopRelay } from '../lib/store';

export function RelaySettings() {
    const relay = useStore(s => s.relay);
    const [pending, setPending] = useState(false);
    const [error, setError] = useState('');

    if (!relay) return null;

    async function run(action: () => Promise<void>) {
        setPending(true);
        setError('');
        try { await action(); }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }

    return <section className="st-card" aria-label={tr('Mobile access')}>
        <div className="section-toolbar">
            <h2 className="h4">{tr('Mobile access')}</h2>
            <span className="api-status" data-active={relay.running}>
                <span className="api-status__dot"/>
                {tr(relay.running ? 'Running' : 'Stopped')}
            </span>
        </div>
        <p className="small muted">{tr('Continue this conversation from your phone or another computer. The relay is encrypted and asks for a passcode the first time it is opened.')}</p>
        {relay.running ? <dl className="summary-list">
            {relay.lanUrl
                ? <div><dt>{tr('On your local network')}</dt><dd className="row"><code style={{ overflowWrap: 'anywhere' }}>{relay.lanUrl}</code><CopyBtn text={relay.lanUrl} label={tr('Address')} title={tr('Copy address')}/></dd></div>
                : <div><dt>{tr('On your local network')}</dt><dd><span className="muted">{tr('No network address found')}</span></dd></div>}
            <div><dt>{tr('Port')}</dt><dd className="num">{relay.port}</dd></div>
        </dl> : null}
        {relay.running && relay.lanUrl ? <p className="small muted">{tr('Open this address on a device connected to the same Wi-Fi. The relay keeps running until you stop it or close Strata.')}</p> : null}
        {relay.lastError ? <p className="small"><Icon name="warning" size={16}/> {relay.lastError}</p> : null}
        <div className="row" style={{ gap: 8, marginTop: 10 }}>
            {relay.running
                ? <Btn size="sm" variant="secondary" disabled={pending} onClick={() => void run(() => stopRelay())}>{tr('Stop relay')}</Btn>
                : <Btn size="sm" variant="primary" disabled={pending} onClick={() => void run(() => startRelay())}>{tr(pending ? 'Starting…' : 'Start relay')}</Btn>}
        </div>
        {error ? <ErrorNotice message={error} onDismiss={() => setError('')}/> : null}
    </section>;
}