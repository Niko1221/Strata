import '../styles/serving.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import { CopyBtn } from '../components/CopyBtn';
import { CloudflareDialog } from '../components/CloudflareDialog';
import { ServingRequests } from '../components/ServingRequests';
import { ServingGuide, ServingValue, type GuideChoice } from '../components/ServingGuide';
import { Btn, Dialog, Empty, Icon, ErrorNotice } from '../components/ui';
import { ListLoading } from '../components/ListTools';
import { Screen } from '../components/layout';
import { api } from '../lib/client';
import { connectionTargets, servingModels } from '../lib/connect-urls';
import { clockTime, relTime } from '../lib/format';
import { tr } from '../lib/i18n';
import { mcpToolsSwitch } from '../lib/mcp-tools-switch';
import { nativeRouting, refreshNative, useNative } from '../lib/native';
import { deviceLabel, instanceLabel } from '../lib/runtime-models';
import { servingReach } from '../lib/serving-reach';
import {
  go, pauseServing, refreshServing, setCloudflare, setHotSwitchModels, setLocalSharing, setMcpTools, setServingAccess, useStore,
} from '../lib/store';
import type { RuntimeModel } from '../lib/types';

type Panel = 'guide' | 'tools' | 'sharing' | 'lan' | 'tunnel' | 'key' | 'remove' | null;

// Only mount this clock when showing a retained snapshot.
function LastUpdate({ at }: { at: number }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => tick(n => n + 1), 30_000);
    return () => clearInterval(timer);
  }, []);
  return <time dateTime={new Date(at).toISOString()}>{tr('Last update · {0}', [tr(relTime(at))])} · {clockTime(at)}</time>;
}

function jumpToRequests() {
  const requests = document.getElementById('serving-requests');
  requests?.focus({ preventScroll: true });
  requests?.scrollIntoView({ block: 'start' });
}

export function ServingScreen() {
  const serving = useStore(s => s.serving);
  const servingAt = useStore(s => s.servingAt);
  const offline = useStore(s => s.connection !== 'live' || s.servingStale);
  const ready = useStore(s => s.ready);
  const storedRuntime = useStore(s => s.runtime);
  const hardware = useStore(s => s.hardware);
  const native = useNative();
  const runtime = useMemo(() => nativeRouting(native, hardware) ?? storedRuntime, [native, hardware, storedRuntime]);
  const { available, loaded } = useMemo(() => servingModels(runtime), [runtime]);
  const unavailable = !loaded && !!native?.instances.some(i => i.status === 'ready');
  const modelState = tr(unavailable ? 'Status unavailable' : 'No model loaded');
  const modelHelp = tr(unavailable ? 'Waiting for the local model to reconnect.' : 'Load a model in Models to make it available here.');
  const multipleModels = available.length > 1;
  const [panel, setPanel] = useState<Panel>(null);
  const guide = useRef<GuideChoice | null>(null);
  const [keyVisible, setKeyVisible] = useState(false);
  const [generated, setGenerated] = useState(false);
  const [keyDraft, setKeyDraft] = useState('');
  const keyReturn = useRef<Panel>(null);
  const keyField = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const pending = !!busy || offline;

  function open(next: Panel) {
    setError('');
    setPanel(next);
  }
  function close() {
    if (!busy) open(null);
  }
  function generateKey() {
    setKeyVisible(false);
    const bytes = crypto.getRandomValues(new Uint8Array(32));
    setKeyDraft('sk-strata-' + Array.from(bytes, v => v.toString(16).padStart(2, '0')).join(''));
    setGenerated(true);
  }
  function createKey() {
    keyReturn.current = panel;
    generateKey();
    open('key');
  }
  function closeKey() {
    setKeyVisible(false);
    setKeyDraft('');
    setGenerated(false);
    open(keyReturn.current);
    keyReturn.current = null;
  }
  async function operation(action: () => Promise<void>, name = 'update') {
    if (busy || (offline && name !== 'retry')) return;
    setBusy(name);
    setError('');
    try {
      await action();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('');
    }
  }

  async function fetchApiKey(): Promise<string> {
    const res = await api.post<{ apiKey?: string | null }>('/api/serving/key');
    if (!res?.apiKey) throw new Error(tr('No API key is set.'));
    return res.apiKey;
  }

  const retry = <Btn variant="primary" size="sm" icon="refresh" disabled={!!busy}
    onClick={() => void operation(async () => {
      await Promise.all([refreshServing(), unavailable && refreshNative(true)]);
    }, 'retry')}>{busy === 'retry' ? tr('Checking…') : tr('Retry')}</Btn>;
  const unknown = tr('Reconnect to check who can reach the API.');
  const notice = error && <ErrorNotice message={error} onDismiss={() => setError('')}/>;
  if (!serving) {
    return <Screen title={tr('Serving')}>
      {!ready || !offline ? <ListLoading label={tr('Waiting for API status…')}/> :
        <section className="st-card">
          <Empty icon="warning" title={tr('API status unknown')} body={unknown} action={retry}/>
          {notice}
        </section>}
    </Screen>;
  }

  const { sharing, tunnel, access, running, pauseServing: paused } = serving;
  const { label: reach, external, tunnelActive } = servingReach(serving);
  const ownedElsewhere = !!tunnel?.external?.own.length;
  const localEndpoint = serving.localUrl || (sharing?.active && sharing.url === serving.baseUrl ? '' : serving.baseUrl);
  const sharingUrl = serving.sharing?.active ? serving.sharing.url : null;
  const shareUrls = !sharing?.active ? [] : sharing.urls?.length ? sharing.urls : sharingUrl ? [{ interfaceName: '', url: sharingUrl }] : [];
  const shareRows = () => shareUrls.map(({ interfaceName, url }) => <div key={url} className="serving-value">
    <div><span>{[tr('Local network'), interfaceName].filter(Boolean).join(' · ')}</span><code dir="ltr">{url}</code></div>
    <CopyBtn text={url} label="Local network URL" title={[tr('Copy local network URL'), interfaceName].filter(Boolean).join(' · ')} size={16} disabled={offline || !running}/>
  </div>);
  const device = (i: RuntimeModel) => native?.instances.length && !i.gpuIds.length ? tr('Automatic GPU') : tr(deviceLabel(i.gpuIds, hardware));
  const toolsOn = access.apiKeySet ? available.filter(i => serving.mcpTools?.includes(i.apiModelId)).length : 0;
  const toolsSwitch = (apiModelId: string, bare = false) => { const sw = mcpToolsSwitch(serving, apiModelId); return <div className="serving-model__tools">{sw.hint === 'help' ? <><label><input type="checkbox" role="switch" aria-label={tr("Tools for apps on this computer")} checked={sw.checked} disabled={sw.disabled || pending} onChange={e => void operation(() => setMcpTools(apiModelId, e.target.checked))}/>{bare ? null : tr("Tools for apps on this computer")}</label><small>{tr("When this is on, an app on this computer that sends your API key can let this model use its tools, such as reading and changing files. Apps on other devices or through the internet link never can.")}</small></> : <small className="serving-model__needs-key">{tr("Create an API key first.")}</small>}</div>; };

  const blocked = offline ? unknown : !running ? tr('Restart the Strata host, then check the API again.')
    : paused ? tr('Requests already in progress can finish. Resume to accept new ones.') : '';
  const warning = tr('Without an API key, anyone who can reach this address can use your model.');
  const errors = <>{offline && <p className="serving-note" role="alert">{unknown}</p>}{notice}</>;
  const primary = offline || !running ? retry : paused ?
    <Btn size="sm" variant="primary" icon="play" disabled={pending}
      onClick={() => void operation(() => pauseServing(false), 'resume')}>
      {busy === 'resume' ? tr('Updating…') : tr('Resume requests')}
    </Btn> : unavailable ? retry : !loaded ?
    <Btn size="sm" variant="primary" icon="models" onClick={() => go('models')}>{tr('Load a model')}</Btn> :
    <Btn size="sm" variant="primary" icon="link" disabled={pending} onClick={() => open('guide')}>{tr('Connect an app')}</Btn>;

  return <Screen title={tr('Serving')} actions={<div className="serving-actions">
    {!!serving.requests.length && <Btn size="sm" variant="ghost" icon="activity" className="serving-jump"
      title={tr('Jump to requests')} aria-label={tr('Jump to requests')} onClick={jumpToRequests}>
      <span>{tr('Jump to requests')}</span>
    </Btn>}
    {primary}
  </div>}>
    <div className="stack stack--lg">
      <section className="st-card serving-overview">
        <div className="serving-facts">
          <header className="serving-reach" role="status">
            <span className="serving-symbol" data-ready={!blocked && !!loaded}>
              <Icon name={offline ? 'warning' : external ? 'link' : 'computer'} size={21}/>
            </span>
            <div className="serving-identity">
              <h2 className="h3">{offline ? tr('API status unknown') : tr(reach)}</h2>
              <p className="small muted">
                {offline && servingAt ? <LastUpdate at={servingAt}/> : loaded ?
                  [loaded.family || loaded.name, device(loaded), !blocked && tr('Model ready')].filter(Boolean).join(' · ')
                  : modelHelp}
              </p>
            </div>
            {!offline && running && <span className="serving-state" data-ready={!paused && !!loaded}>
              {paused ? tr('New requests paused') : loaded ? tr('API listening') : modelState}
            </span>}
          </header>
          {blocked && <p className="serving-note"><Icon name={paused && running && !offline ? 'pause' : 'warning'} size={16}/>{blocked}</p>}
          {external && !offline && running && !access.apiKeySet &&
            <p className="serving-note" role="status"><Icon name="warning" size={16}/>{warning}</p>}
          {!panel && notice}
          <div className="serving-endpoints">
            <ServingValue label={tr('API base URL on this computer')} value={localEndpoint}
              copyLabel="API base URL" title="Copy API base URL" disabled={offline || !running}/>
            {loaded ? <ServingValue label={tr(loaded.id === runtime?.defaultId ? 'Default model ID' : 'Model ID')} value={loaded.apiModelId}
              copyLabel="Model ID" title="Copy Model ID" disabled={offline || !running}/> :
              <div className="serving-value"><div><span>{tr('Model ID')}</span><span>{modelState}</span></div></div>}
          </div>
          {multipleModels && <details className="serving-disclosure">
            <summary><Icon name="chevron" size={13}/>{tr('Available models')} · {available.length}</summary>
            <div className="serving-endpoints" role="group" aria-label={tr('Available API models')}>
              {available.map(i => <ServingValue key={i.id} value={i.apiModelId} copyLabel="Model ID"
                title={tr('Copy model ID {0}', [i.apiModelId])} disabled={offline || !running}
                label={[instanceLabel(i), device(i), i.id === runtime?.defaultId && tr('Default')].filter(Boolean).join(' · ')}/>)}
            </div>
            <p className="small muted">{tr("Set ")}<code>model</code>{tr(" in each request. Each model has its own queue.")}
              {runtime?.mode === 'simulated' && tr(' Design preview · responses are illustrative.')}</p>
          </details>}
          {sharing?.active && <div className="serving-active">
            <div>{shareUrls.length ? shareRows() : <span>{tr('Shared on local network')}</span>}</div>
            <Btn size="sm" icon="stop" disabled={pending} onClick={() => void operation(() => setLocalSharing(false), 'lan')}>
              {busy === 'lan' ? tr('Stopping…') : tr('Stop sharing')}
            </Btn>
          </div>}
          {tunnelActive && tunnel && <div className="serving-active">
            {tunnel.status === 'connected' && tunnel.url ?
              <ServingValue label={tr('Cloudflare tunnel')} value={tunnel.url} copyLabel="Cloudflare tunnel URL"
                title="Copy Cloudflare tunnel URL" disabled={offline || !running}/> :
              <span role="status">{tunnel.status === 'stopping' ? tr('Stopping the tunnel…') : tr('Connecting to Cloudflare…')}</span>}
            <Btn size="sm" icon="stop" disabled={pending || tunnel.status === 'stopping'}
              onClick={() => void operation(() => setCloudflare({ action: 'stop' }), 'tunnel')}>
              {busy === 'tunnel' || tunnel.status === 'stopping' ? tr('Stopping…') : tr('Stop tunnel')}
            </Btn>
          </div>}
          {tunnel?.status === 'error' && <div className="serving-note" role="status">
            <Icon name="warning" size={17}/><div><strong>{tr('Tunnel failed')}</strong><p>{tr(tunnel.error)}</p></div>
            <Btn size="sm" disabled={pending} onClick={() => open('tunnel')}>{tr('Try again')}</Btn>
          </div>}
          {ownedElsewhere && <p className="serving-note"><Icon name="link" size={17}/>
            {tr('Cloudflare tunnel')} · {tr('Managed outside Strata')}. {tr('Stop the external connector to end this connection.')}
          </p>}
        </div>
        <footer className="serving-controls">
          <div className="serving-keys">
            <span><Icon name="shield" size={16}/>{access.apiKeySet ? tr('API key required') : tr('No API key')}</span>
            {access.apiKeySet && access.apiKeyHint && <small className="muted">{tr(access.apiKeyHint)}</small>}
            {access.apiKeySet && <CopyBtn text={fetchApiKey} label="API key" title="Copy API key" buttonLabel="Copy API key" showLabel size={14} disabled={pending}/>}
            <Btn size="sm" disabled={pending} onClick={createKey}>{access.apiKeySet ? tr('Change key') : tr('Set key')}</Btn>
            {access.apiKeySet && <Btn size="sm" variant="ghost" disabled={pending} onClick={() => open('remove')}>{tr('Remove key')}</Btn>}
          </div>
          <div>
            <Btn size="sm" variant={serving.hotSwitchModels ? 'primary' : 'ghost'} aria-pressed={!!serving.hotSwitchModels} disabled={pending}
              title={tr('Automatically unload the current model and load another installed local model when an API request names it.')}
              onClick={() => void operation(() => setHotSwitchModels(!serving.hotSwitchModels), 'hotswitch')}>
              {tr('Auto-switch models')} · {serving.hotSwitchModels ? tr('On') : tr('Off')}
            </Btn>
            {loaded && <Btn size="sm" icon="tool" variant="ghost" disabled={pending} onClick={() => open('tools')}>
              {tr('Local tools')} · {toolsOn ? tr('On') : tr('Off')}{multipleModels && !!toolsOn && ' (' + toolsOn + '/' + available.length + ')'}
            </Btn>}
            <Btn size="sm" icon="sliders" disabled={pending} onClick={() => open('sharing')}>{tr('Sharing options')}</Btn>
          </div>
        </footer>
      </section>
      <ServingRequests serving={serving} runtime={runtime} offline={offline}/>
    </div>

    {panel === 'guide' && <ServingGuide serving={serving} hardware={hardware} native={native} available={available}
      interfaces={shareUrls} blocked={blocked || (unavailable ? modelHelp : '')} external={external} initial={guide.current ?? {
        url: connectionTargets(serving, shareUrls)[0]?.url ?? '', instanceId: loaded?.id ?? '', protocol: 'openai',
      }} onClose={choice => { guide.current = choice; close(); }}/>}

    {panel === 'tools' && <Dialog open title={tr('Local tools')} onClose={close}
      actions={<Btn variant="primary" disabled={!!busy} onClick={close}>{tr('Done')}</Btn>}>
      <div className="serving-tools">
        {!loaded && <p className="small muted">{modelHelp}</p>}
        {!multipleModels && loaded && <strong>{loaded.family} · <code>{loaded.apiModelId}</code></strong>}
        <dl>
          {tr(!multipleModels && loaded ? <div><dt>{tr("Tools for apps on this computer")}</dt><dd>{toolsSwitch(loaded.apiModelId, true)}</dd></div> : null)}
          {multipleModels && available.map(i => <div key={i.id}>
            <dt>{i.family} · <code>{i.apiModelId}</code></dt>
            <dd role="group" aria-label={i.apiModelId}>{toolsSwitch(i.apiModelId)}</dd>
          </div>)}
        </dl>
        {loaded && !access.apiKeySet && <Btn data-initial-focus disabled={pending} icon="shield" onClick={createKey}>{tr('Create an API key')}</Btn>}
        {errors}
      </div>
    </Dialog>}

    {panel === 'sharing' && <Dialog open title={tr('Sharing options')} compact onClose={close}>
      <div className="serving-options">
        <button type="button" disabled={pending || (!running && !sharing?.active)} data-initial-focus onClick={() => open('lan')}>
          <Icon name="computer" size={20}/>{sharing?.active ? tr('Manage local sharing') : tr('Share on local network')}<Icon name="chevron" size={14}/>
        </button>
        <button type="button" disabled={pending || (!running && !tunnelActive)} onClick={() => open('tunnel')}>
          <Icon name="link" size={20}/>{tunnelActive ? tr('Manage Cloudflare tunnel') : tr('Cloudflare tunnel')}<Icon name="chevron" size={14}/>
        </button>
        {errors}
      </div>
    </Dialog>}

    {panel === 'lan' && <Dialog open title={tr('Local sharing')} onClose={close} actions={<>
      <Btn data-initial-focus={access.apiKeySet || undefined} disabled={!!busy} onClick={close}>{tr('Close')}</Btn>
      <Btn variant="primary" disabled={pending || (!running && !sharing?.active)}
        onClick={() => void operation(async () => { await setLocalSharing(!sharing?.active); open(null); })}>
        {busy ? tr('Updating…') : sharing?.active ? tr('Stop sharing') : tr('Start sharing')}
      </Btn>
    </>}>
      <div className="form-stack">
        <span className="dialog-feature-icon"><Icon name="computer" size={28}/></span>
        <p>{sharing?.active ? tr('Your inference API is available to devices on this network.')
          : tr('Let another device on your network use your loaded models.')}</p>
        <p className="small muted">{tr('Only the inference API is shared. Clients need your API key when one is set. Use a trusted local network; this connection uses HTTP.')}</p>
        {sharing?.active && <>
          <strong className="small">{tr('Address for other devices')}</strong>
          {shareRows()}
          {localEndpoint && localEndpoint !== sharingUrl && <p className="small muted">{tr("Other devices use this address. It has its own port, separate from the one Strata's window uses, because only the model's API is shared on the network, not the app.")}</p>}
        </>}
        {!access.apiKeySet ? <>
          <p className="serving-note"><Icon name="warning" size={16}/>{tr('Without an API key, any device on this network can use your model.')}</p>
          <Btn data-initial-focus disabled={pending} onClick={createKey}>{tr('Create an API key (recommended)')}</Btn>
        </> : <div className="serving-keys">
          <p className="small muted"><Icon name="shield" size={16}/> {tr('API key required')}{access.apiKeyHint ? ` · ${tr(access.apiKeyHint)}` : ''}</p>
          <CopyBtn text={fetchApiKey} label="API key" title="Copy API key" buttonLabel="Copy API key" showLabel size={14} disabled={pending}/>
        </div>}
        {errors}
      </div>
    </Dialog>}

    {panel === 'key' && <Dialog open className="serving-key-dialog"
      title={access.apiKeySet ? tr('Change API key') : tr('Create an API key')}
      onClose={() => !busy && closeKey()} actions={<>
        <Btn disabled={!!busy} onClick={closeKey}>{tr('Cancel')}</Btn>
        <Btn variant="primary" disabled={pending || !keyDraft.trim()}
          onClick={() => void operation(async () => { await setServingAccess({ apiKey: keyDraft.trim() }); closeKey(); })}>
          {busy ? tr('Saving…') : tr('Use this key')}
        </Btn>
      </>}>
      <div className="tunnel-wizard"><section className="tunnel-stage key-stage" aria-labelledby="key-stage-title">
        <span className="tunnel-stage__symbol"><Icon name="shield" size={26}/></span>
        <h3 id="key-stage-title" className="h3">{tr('Protect your connection')}</h3>
        <p className="small muted">{tr('A key lets your other apps connect to Strata.')}</p>
        <div className="input-field">
          <label htmlFor="api-key">{generated ? tr('Your new key') : tr('Your own key')}</label>
          <div className="key-input">
            <input id="api-key" ref={keyField} aria-label={tr('API key')} className="st-input" data-initial-focus
              type={keyVisible ? 'text' : 'password'} autoComplete="new-password" spellCheck={false} dir="ltr"
              value={keyDraft} disabled={pending} onChange={e => { setKeyDraft(e.target.value); setGenerated(false); }}/>
            <Btn size="sm" aria-label={keyVisible ? tr('Hide API key') : tr('Show API key')} aria-pressed={keyVisible}
              disabled={!keyDraft || pending} onClick={() => setKeyVisible(v => !v)}>{keyVisible ? tr('Hide') : tr('Show')}</Btn>
            <CopyBtn text={keyDraft.trim()} label="API key" title="Copy new API key" disabled={pending || !keyDraft.trim()}/>
          </div>
        </div>
        <div className="key-stage__choices">
          <Btn size="sm" icon="bolt" disabled={pending} onClick={generateKey}>{tr('Generate another')}</Btn>
          <Btn size="sm" variant="ghost" disabled={pending} onClick={() => {
            setKeyDraft(''); setGenerated(false); setKeyVisible(false); keyField.current?.focus();
          }}>{tr('Use my own key')}</Btn>
        </div>
        <p className="small muted">{tr('Copy this key into your client. It takes effect when you choose Use this key.')}</p>
        {access.apiKeySet && <p className="serving-note">
          <Icon name="warning" size={16}/>{tr('The old key will stop working for every client. Update each app with the new key.')}
        </p>}
        {errors}
      </section></div>
    </Dialog>}

    {panel === 'remove' && <Dialog open compact title={tr('Remove API key?')} onClose={close} actions={<>
      <Btn data-initial-focus disabled={!!busy} onClick={close}>{tr('Keep key')}</Btn>
      <Btn variant="danger" disabled={pending || !access.apiKeySet}
        onClick={() => void operation(async () => { await setServingAccess({ apiKey: null }); open(null); })}>
        {busy ? tr('Removing…') : tr('Remove key')}
      </Btn>
    </>}>
      <div className="form-stack">
        <p>{tr('Apps on this computer will be able to send requests without a key. Existing clients can keep their current key field.')}</p>
        {external && <p className="serving-note"><Icon name="warning" size={16}/>{warning}</p>}
        {errors}
      </div>
    </Dialog>}
    {(panel === 'tunnel' || (panel === 'key' && keyReturn.current === 'tunnel')) &&
      <CloudflareDialog open={panel === 'tunnel'} onClose={close} onCreateKey={createKey}/>}
  </Screen>;
}
