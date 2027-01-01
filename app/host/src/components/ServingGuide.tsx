import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { appBaseUrl, connectionTargets, requestTemplate, supportsResponses, type ConnectProtocol } from '../lib/connect-urls';
import type { NativeState } from '../lib/native';
import type { Hardware, RuntimeModel, ServingState } from '../lib/types';
import { deviceLabel, instanceLabel } from '../lib/runtime-models';
import { CopyBtn } from './CopyBtn';
import { Btn, Dialog, Icon, Seg, Select } from './ui';

export function ServingValue({ label, value, copyLabel, title, disabled }: {
  label: string;
  value: string;
  copyLabel: string;
  title: string;
  disabled?: boolean;
}) {
  return <div className="serving-value">
    <div><span>{label}</span><code dir="ltr">{value || '—'}</code></div>
    <CopyBtn key={value} text={value} label={copyLabel} title={title} size={16} disabled={!value || disabled}/>
  </div>;
}

export type GuideChoice = { url: string; instanceId: string; protocol: ConnectProtocol };

export function ServingGuide({ serving, native, hardware, available, interfaces, initial, onClose, blocked, external }: {
  serving: ServingState;
  native: NativeState | null;
  hardware: Hardware | null;
  available: RuntimeModel[];
  interfaces: { interfaceName: string; url: string }[];
  initial: GuideChoice;
  onClose: (choice: GuideChoice) => void;
  blocked: string;
  external: boolean;
}) {
  // Pin both choices on open. If one disappears mid-setup, require a new
  // selection before offering a request for a different endpoint or model.
  const [choice, setChoice] = useState(initial);
  const { protocol } = choice;
  const targets = connectionTargets(serving, interfaces);
  const selected = targets.find(t => t.url === choice.url);
  const model = available.find(i => i.id === choice.instanceId);
  const example = useRef<HTMLDetailsElement>(null);
  const close = () => onClose(choice);
  const targetName = (t: typeof targets[number]) => t.kind === 'local' ? tr('This computer')
    : t.kind === 'tunnel' ? tr('Public tunnel') : [tr('Local network'), t.name].filter(Boolean).join(' · ');
  const unsupported = protocol === 'responses' && model && !supportsResponses(native, model);
  const exampleReady = !blocked && !unsupported && !!selected && !!model;
  const code = exampleReady
    ? requestTemplate(selected.url, protocol, model.apiModelId, serving.endpoints, serving.access.apiKeySet)
    : '';

  useEffect(() => {
    const openExample = (event: KeyboardEvent) => {
      const details = example.current;
      if (!details || event.defaultPrevented || event.isComposing || event.repeat ||
          !event.altKey || event.ctrlKey || event.metaKey || event.code !== 'KeyE' ||
          !details.closest('[role="dialog"]')?.contains(document.activeElement)) return;
      event.preventDefault();
      details.open = true;
      details.querySelector('button')?.focus({ preventScroll: true });
      details.scrollIntoView({ block: 'nearest' });
    };
    document.addEventListener('keydown', openExample);
    return () => document.removeEventListener('keydown', openExample);
  }, []);

  return <Dialog open title={tr('Connect an app')} className="serving-guide" onClose={close}
    actions={<Btn variant="primary" onClick={close}>{tr('Done')}</Btn>}>
    <div className="serving-guide__body">
      {targets.length > 1 || !selected ? <label className="input-field">
        <span>{tr('Where does your app run?')}</span>
        <Select ariaLabel={tr('Where does your app run?')} initialFocus translateLabels={false}
          value={selected?.url ?? ''} disabled={!targets.length} options={[
            ...(!selected ? [{ value: '', label: tr('Choose an address'), disabled: true }] : []),
            ...targets.map(t => ({ value: t.url, label: targetName(t) + ' · ' + t.url })),
          ]} onChange={url => setChoice({ ...choice, url })}/>
      </label> : null}
      {available.length > 1 || !model ? <label className="input-field">
        <span>{tr('Model for this app')}</span>
        <Select ariaLabel={tr('Connection guide model')} translateLabels={false}
          value={model?.id ?? ''} disabled={!available.length} options={[
            ...(!model ? [{ value: '', label: tr('Choose a model'), disabled: true }] : []),
            ...available.map(i => ({
              value: i.id,
              label: [instanceLabel(i), native?.instances.length && !i.gpuIds.length ? tr('Automatic GPU') : tr(deviceLabel(i.gpuIds, hardware)), i.apiModelId].join(' · '),
            })),
          ]} onChange={instanceId => setChoice({ ...choice, instanceId })}/>
      </label> : null}
      <Seg<ConnectProtocol> panelId="api-protocol-panel" value={protocol} ariaLabel={tr('API protocol')} options={[
        { value: 'openai', label: 'Chat Completions' },
        { value: 'responses', label: 'Responses' },
        { value: 'anthropic', label: 'Anthropic' },
      ]} onChange={protocol => setChoice({ ...choice, protocol })}/>
      <div id="api-protocol-panel" role="tabpanel" aria-labelledby={'api-protocol-panel-tab-' + protocol} tabIndex={0}>
        {blocked ? <p className="serving-note" role="alert">{blocked}</p> : <>
          {!selected && <p className="serving-note" role="alert">{tr('This address is no longer available. Choose another.')}</p>}
          {!model && <p className="serving-note" role="alert">{available.length
            ? tr('This model is no longer available. Choose another.') : tr('Load a model in Models to make it available here.')}</p>}
          {unsupported && <p className="serving-note" role="status">{tr('Responses requires a running native model and a Strata version that supports this API. Update the native installation in Settings → About if needed.')}</p>}
          {exampleReady && <>
            <ServingValue label={tr('API base URL') + ' · ' + targetName(selected)}
              value={appBaseUrl(selected.url, protocol)} copyLabel="API base URL" title="Copy API base URL"/>
            <ServingValue label={tr('Model ID')} value={model.apiModelId} copyLabel="Model ID" title="Copy Model ID"/>
            <p className={external && !serving.access.apiKeySet ? 'serving-note' : 'serving-guide__key small muted'}>
              <Icon name={external && !serving.access.apiKeySet ? 'warning' : 'shield'} size={16}/>
              {serving.access.apiKeySet ? tr('Enter your existing API key in the client.')
                : !external ? tr('This local API has no key configured.')
                : tr('Without an API key, anyone who can reach this address can use your model.')}
            </p>
            {selected.kind === 'tunnel' && serving.tunnel?.mode === 'quick' &&
              <p className="small muted">{tr('Temporary address · turn off streaming in your client.')}</p>}
            {protocol === 'anthropic' &&
              <p className="small muted">{tr('Anthropic apps add /v1/messages themselves, so this address has no /v1 at the end. In Claude Code, set ANTHROPIC_BASE_URL to it.')}</p>}
            <details className="serving-disclosure" ref={example}>
              <summary aria-keyshortcuts="Alt+E"><Icon name="chevron" size={13}/>{tr('Request example and Docker')}<kbd>Alt E</kbd></summary>
              <div className="serving-guide__example">
                <div className="st-code" dir="ltr">
                  <div className="st-code__head"><span>curl</span><CopyBtn key={code} text={code} label="Request template" title="Copy request template"/></div>
                  <pre>{code}</pre>
                </div>
                <p className="xs muted">{tr('Model list: ')}<code dir="ltr">{selected.url + serving.endpoints.models}</code>{tr('. Network access depends on the host’s listen address and your firewall.')}</p>
                <p className="xs muted">{tr('From Docker containers, connect to')} <code>host.docker.internal</code> {tr('with a Serving API key set (or start Strata with STRATA_ALLOW_DOCKER_HOST=1).')}</p>
              </div>
            </details>
            <p className="serving-guide__verify small">{tr('Send a message from your app, then check Requests for the client and status.')}</p>
          </>}
        </>}
      </div>
    </div>
  </Dialog>;
}
