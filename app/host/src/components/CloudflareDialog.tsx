import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { setCloudflare, useStore } from '../lib/store';
import type { TunnelState } from '../lib/types';
import { CopyBtn } from './CopyBtn';
import { Btn, ErrorNotice, Dialog, Icon } from './ui';

const choices = [
  { value: 'quick', title: 'Free temporary URL', detail: 'No account or domain needed. Good for a quick connection.', icon: 'bolt' },
  { value: 'domain', title: 'My own domain', detail: 'A stable address on a domain you manage with Cloudflare.', icon: 'link' },
] as const;

export function CloudflareDialog({ open, onClose, onCreateKey }: {
  open: boolean;
  onClose: () => void;
  onCreateKey: () => void;
}) {
  const live = useStore(s => s.serving?.tunnel);
  const offline = useStore(s => s.connection !== 'live' || s.servingStale);
  const keyReady = useStore(s => !!s.serving?.access.apiKeySet);
  const running = useStore(s => s.serving?.running);
  const [mode, setMode] = useState<'quick' | 'domain'>('quick');
  const [step, setStep] = useState(0);
  const [hostname, setHostname] = useState('');
  const [token, setToken] = useState('');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const [inspection, setInspection] = useState<{ before?: TunnelState; result: TunnelState } | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const generation = useRef(0);

  // The host also broadcasts inspection results. Never overwrite a newer
  // broadcast with a late GET, or let a closed wizard update the next one.
  useEffect(() => {
    if (!open || offline) return;
    const controller = new AbortController();
    const before = live;
    setBusy('inspect');
    setError('');
    void api.get<TunnelState>('/api/serving/tunnel', controller.signal).then(result => {
      if (!controller.signal.aborted) setInspection({ before, result });
    }).catch(e => {
      if (!controller.signal.aborted) setError(e.message);
    }).finally(() => {
      if (!controller.signal.aborted) setBusy('');
    });
    return () => { controller.abort(); generation.current++; };
  }, [open, offline, retry]);

  const tunnel = inspection && inspection.before === live ? inspection.result : live;
  const active = !!tunnel && ['starting', 'connected', 'stopping'].includes(tunnel.status);
  const installed = !!tunnel?.installed;
  const other = tunnel?.external;
  const pending = !!busy || offline;
  const domain = mode === 'domain';
  const steps = ['Address', 'Connector', 'API key', ...(domain ? ['Domain'] : []), 'Connect'];
  const last = steps.length - 1;
  const titles = ['Choose your address', installed ? 'Connector ready' : 'Preparing your connector',
    'Protect your connection', ...(domain ? ['Set up your domain'] : []), 'Ready to connect'];
  const missingDomain = domain && (!hostname.trim() || !token.trim());
  const canContinue = !pending && running && !other?.own.length && (step !== 1 || installed) && (step < 3 || !missingDomain);

  useEffect(() => {
    if (open && step > 0) heading.current?.focus();
  }, [step, open, active]);

  function dismiss() {
    setStep(0);
    setToken('');
    setError('');
    setInspection(null);
    onClose();
  }
  async function change(action: 'prepare' | 'start' | 'stop') {
    if (pending) return;
    const id = generation.current;
    setBusy(action);
    setError('');
    try {
      await setCloudflare(action === 'start' ? { action, mode, ...(domain && { hostname: hostname.trim(), token: token.trim() }) } : { action });
      if (id !== generation.current) return;
      if (action === 'prepare') setStep(2);
      else {
        setToken('');
        setStep(0);
      }
    } catch (e) {
      if (id === generation.current) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (id === generation.current) setBusy('');
    }
  }
  function next() {
    setError('');
    if (step === 0 && !installed) {
      setStep(1);
      void change('prepare');
    } else setStep(step === 0 ? 2 : step + 1);
  }
  function back() {
    if (!step) return dismiss();
    setError('');
    setStep(step === 2 ? 0 : step - 1);
  }
  if (!open) return null;
  const issue = error || tunnel?.error;
  const showKey = () => { setToken(''); onCreateKey(); };
  return <Dialog open title={tr('Connect with Cloudflare')} className="serving-tunnel" onClose={dismiss} actions={active ? <>
    <Btn onClick={dismiss}>{tr('Done')}</Btn>
    <Btn disabled={pending || tunnel.status === 'stopping'} onClick={() => void change('stop')}>
      {busy === 'stop' || tunnel.status === 'stopping' ? tr('Stopping…') : tr('Stop tunnel')}
    </Btn>
  </> : <>
    <Btn disabled={!!busy && !offline} onClick={back}>{step ? tr('Back') : tr('Cancel')}</Btn>
    {step === last ?
      <Btn variant="primary" disabled={!canContinue || !installed} onClick={() => void change('start')}>
        {busy === 'start' ? tr('Connecting…') : issue ? tr('Try again') : domain ? tr('Connect domain') : tr('Create temporary URL')}
      </Btn> :
      <Btn variant="primary" disabled={!canContinue} onClick={next}>
        {busy === 'inspect' ? tr('Checking…') : tr('Continue')}<Icon name="chevron" className="wizard-next" size={14}/>
      </Btn>}
  </>}>
    <div className="tunnel-wizard">
      {offline && <p className="serving-note" role="alert">{tr('Reconnect to check who can reach the API.')}</p>}
      {!active && <ol className="tunnel-progress" aria-label={tr('Connection progress')}>
        {steps.map((label, i) => <li key={label} data-current={step === i || undefined} data-complete={step > i || undefined}>
          <button type="button" disabled={i >= step || pending} aria-current={step === i ? 'step' : undefined}
            onClick={() => { setError(''); setStep(i); }}>
            <span>{step > i ? <Icon name="check" size={13}/> : i + 1}</span><small>{tr(label)}</small>
          </button>
        </li>)}
      </ol>}
      {other && (!step || !!other.own.length) && <div className={other.own.length ? 'serving-note' : 'small muted'} role="status">
        <div>{other.own.length ? tr('Strata’s tunnel for this address is already running (PID {0}).', [other.own.join(', ')])
          : tr(other.others.length === 1 ? 'cloudflared is already running for another tunnel (PID {0}).'
            : 'cloudflared is already running for other tunnels (PIDs {0}).', [other.others.join(', ')])}
          {!!other.own.length && <> {tr('Stop the external connector to end this connection.')}</>}
        </div>
        {!!other.own.length && <Btn size="sm" disabled={pending} onClick={() => setRetry(i => i + 1)}>{tr('Retry')}</Btn>}
      </div>}
      {active ? <section className="tunnel-stage tunnel-stage--status" key={tunnel.status} aria-live="polite">
        <span className="tunnel-stage__symbol"><Icon name={tunnel.status === 'connected' ? 'check' : 'clock'} size={26}/></span>
        <h3 className="h3">{offline ? tr('API status unknown') : tunnel.status === 'connected' ? tr('You’re connected')
          : tunnel.status === 'stopping' ? tr('Stopping the tunnel…') : tr('Connecting to Cloudflare…')}</h3>
        {tunnel.status === 'connected' && tunnel.url ? <>
          {keyReady ? <p className="small muted">{tr('Use this address and your Strata API key in your other app.')}</p> : <>
            <p className="serving-note">{tr('Without an API key, anyone who finds the link can use your model.')}</p>
            <Btn size="sm" disabled={pending} onClick={showKey}>{tr('Create an API key (recommended)')}</Btn>
          </>}
          <div className="install-command"><code dir="ltr">{tunnel.url}</code>
            <CopyBtn text={tunnel.url} disabled={offline} label="Tunnel URL" title="Copy tunnel URL"/>
          </div>
          <p className="xs muted">{tunnel.mode === 'quick' ? tr('Temporary address · turn off streaming in your client.')
            : tr('Your Cloudflare route must point to {0}.', [tunnel.originUrl])}</p>
        </> : tunnel.status === 'starting' && <p className="small muted">
          {tr('This usually takes a few seconds. You can close this window while it connects.')}
        </p>}
      </section> : <section className="tunnel-stage" key={step} aria-labelledby="tunnel-step-title">
        <h3 ref={heading} id="tunnel-step-title" className="h3" tabIndex={-1}>{tr(titles[step])}</h3>
        {step === 0 && <>
          <p className="small muted">{tr('Give your local API an HTTPS address that another app can reach.')}</p>
          <div className="tunnel-choices" role="radiogroup" aria-label={tr('Cloudflare connection type')}>
            {choices.map((choice, index) => <button key={choice.value} type="button" role="radio" aria-checked={mode === choice.value}
              data-initial-focus={mode === choice.value || undefined} tabIndex={mode === choice.value ? 0 : -1}
              onKeyDown={e => {
                if (!['ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(e.key)) return;
                e.preventDefault();
                const to = e.key === 'Home' ? 0 : e.key === 'End' ? 1 : 1 - index;
                setMode(choices[to].value);
                (e.currentTarget.parentElement?.children[to] as HTMLElement)?.focus();
              }} onClick={() => setMode(choice.value)}>
              <Icon name={choice.icon} size={20}/><span><strong>{tr(choice.title)}</strong><small>{tr(choice.detail)}</small></span>
              <span className="tunnel-choice-dot">{mode === choice.value && <Icon name="check" size={13}/>}</span>
            </button>)}
          </div>
        </>}
        {step === 1 && <div className="tunnel-automatic" data-ready={installed || !!error || undefined} aria-live="polite" aria-busy={!!busy}>
          <span className="tunnel-stage__symbol"><Icon name={installed ? 'check' : error ? 'warning' : 'refresh'} size={28}/></span>
          <p className="small muted">{installed ? tr('Your Cloudflare connector is installed and ready.') : error ?
            tr('Automatic setup needs another try.') : tr('Strata downloads and sets up the Cloudflare connector for you.')}</p>
          {installed && tunnel?.connector && <p className="xs muted">{tr('Using {0}', [tunnel.connector.summary])}</p>}
          {!installed && !busy && <Btn disabled={offline} onClick={() => void change('prepare')}>{tr('Retry setup')}</Btn>}
          {busy === 'prepare' && <span className="small muted" role="status">{tr('Setting up…')}</span>}
        </div>}
        {step === 2 && (keyReady ? <>
          <p className="small muted">{tr('Only apps with your Strata API key can use this connection.')}</p>
          <div className="tunnel-check"><Icon name="shield"/><div><strong>{tr('API key ready')}</strong>
            <span>{tr('Use your existing key in the app you connect.')}</span></div></div>
        </> : <div className="tunnel-key-step">
          <Icon name="shield" size={30}/>
          <p className="small">{tr('Create a key to protect your API. You’ll return here when it’s ready. You can also continue without one, but anyone who finds the link can then use your model.')}</p>
          <Btn disabled={pending} onClick={showKey}>{tr('Create an API key (recommended)')}</Btn>
        </div>)}
        {domain && step === 3 && <>
          <p className="small muted">{tr('Create a tunnel in your ')}<a href="https://dash.cloudflare.com/" target="_blank" rel="noreferrer">
            {tr('Cloudflare dashboard ↗')}</a>{tr('. Copy the token from its connector setup.')}</p>
          <label className="input-field"><span>{tr('Tunnel token')}</span>
            <input type="password" className="st-input" autoComplete="off" spellCheck={false} value={token}
              onChange={e => setToken(e.target.value)} placeholder={tr('Paste only the token after --token')}/>
          </label>
          <label className="input-field"><span>{tr('Your hostname')}</span>
            <input className="st-input" autoComplete="off" spellCheck={false} value={hostname}
              onChange={e => setHostname(e.target.value)} placeholder={tr('ai.example.com')}/>
          </label>
          <div><p className="small muted">{tr('Add a published application route for this hostname with this service URL:')}</p>
            <div className="install-command"><code dir="ltr">{tunnel?.originUrl ?? tr('Loading…')}</code>
              <CopyBtn text={tunnel?.originUrl ?? ''} label="Tunnel service URL" title="Copy tunnel service URL"
                disabled={!tunnel?.originUrl || offline}/>
            </div>
          </div>
          <p className="xs muted">{tr('The token is used for this connection only and is not saved.')}</p>
        </>}
        {step === last && <>
          <p className="small muted">{domain ? tr('Start the connector for the domain you configured.')
            : tr('Cloudflare will create your address when you connect.')}</p>
          <dl className="tunnel-review">
            <div><dt>{tr('Address')}</dt><dd>{domain ? hostname.trim() : tr('Free temporary URL')}</dd></div>
            <div><dt>{tr('Connector')}</dt><dd>{installed && <Icon name="check" size={14}/>}
              {!installed ? tr('Retry setup') : tunnel?.connector?.version ? tr('Installed · cloudflared {0}', [tunnel.connector.version]) : tr('Installed')}
            </dd></div>
            <div><dt>{tr('Access')}</dt><dd><Icon name="shield" size={14}/>
              {keyReady ? tr('API key required') : tr('No API key: anyone with the link can use it')}</dd></div>
          </dl>
          {!domain && <p className="small muted">{tr('The address changes each time. Turn off streaming in your client; replies arrive all at once.')}</p>}
          {domain && keyReady && <p className="small muted">{tr('Use this hostname and your Strata API key in your client. Streaming is supported.')}</p>}
          <p className="xs muted">{tr('Only the inference API is shared. Your computer and Strata must stay on.')}</p>
        </>}
      </section>}
      {issue && <ErrorNotice message={issue} next={tr('Check your internet connection, then retry.')}
        onRetry={!step && !pending && !other?.own.length ? () => setRetry(i => i + 1) : undefined}/>}
    </div>
  </Dialog>;
}
