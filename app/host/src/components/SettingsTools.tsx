import { tr } from '../lib/i18n';
/**
 * Settings -> Tools: what the assistant may use in chats, in plain words.
 *
 * Every row is a switch in the existing Field pattern. Nothing here is a new component: switches, selects, dialogs and buttons are
 * the ones the other Settings panels use. The host owns the truth (GET/PUT /api/agent/tools); a change applies from the next message.
 */
import { useEffect, useRef, useState } from 'react';
import { useImeKeys } from '../lib/ime-keys';
import { useSettingsDraft } from '../lib/settings-drafts';
import '../styles/settings-connections.css';
import { api } from '../lib/client';
import { pushToast } from '../lib/store';
import { Btn, Dialog, ErrorNotice, Field, Icon, Select } from './ui';

export interface ToolGroup {
  id: string;
  name: string;
  about: string;
  area: 'computer' | 'web' | 'together';
  enabled: boolean;
  /** Manual mode asks before this tool changes anything. */
  asks: boolean;
}
export interface CustomTool {
  id: string;
  name: string;
  about: string;
  kind: 'instructions' | 'command' | 'server';
  enabled: boolean;
  /** Shown in the list: the command, the server address or the first words of the instructions. */
  summary: string;
  instructions?: string;
  command?: string;
  address?: string;
  args?: string[];
  /** Why the running assistant cannot reach this tool server. */
  fault?: string;
}
export interface ToolsState {
  groups: ToolGroup[];
  search: { provider: 'builtin' | 'exa' | 'perplexity' | 'deepseek'; keySet: boolean };
  /** Skip the once-per-chat question before the first web search or page in Manual mode. Off unless the person turned it on. */
  webWithoutAsking: boolean;
  /** Lets a chat on an own model start helpers on an online model. Off unless the person turned it on. */
  paidHelpers?: boolean;
  browser: { enabled: boolean; found: boolean; name: string | null; missing?: 'component' };
  /** Built-in Cua Driver desktop control. Off unless the person turned it on. */
  computerUse?: {
    enabled: boolean;
    mode: 'auto' | 'text-only' | 'visual';
    customPath: string;
    found: boolean;
    path: string | null;
    version: string | null;
    supportsTextOnly: boolean;
  };
  /** #5968: Run as administrator, Windows only (`available`). Off unless the person turned it on. */
  runAsAdmin?: { enabled: boolean; available: boolean };
  /** #12270: Windows agent shell selector (auto = Direct-Exec / cmd.exe + PowerShell fallback, git-bash, or cmd). */
  agentShell?: { value: 'auto' | 'git-bash' | 'cmd'; available: boolean };
  /** #5737: the folders the assistant may not touch, as the person entered them (the server cleans them). */
  blockedFolders?: string[];
  custom: CustomTool[];
}

const AREAS: { id: ToolGroup['area']; title: string }[] = [
  { id: 'computer', title: 'On this computer' },
  { id: 'web', title: 'On the web' },
  { id: 'together', title: 'Working on bigger jobs' },
];
const SEARCH_CHOICES = [
  { value: 'builtin', label: 'DuckDuckGo (no key)' },
  { value: 'exa', label: 'Exa (your own key)' },
  { value: 'perplexity', label: 'Perplexity (your own key)' },
  { value: 'deepseek', label: 'DeepSeek (your own key)' },
];
const KIND_CHOICES = [
  { value: 'instructions', label: 'Follow my instructions' },
  { value: 'command', label: 'Run a command' },
  { value: 'server', label: 'Connect a tool server (MCP)' },
];
const KIND_NAMES: Record<CustomTool['kind'], string> = { instructions: 'Instructions', command: 'Command', server: 'Tool server' };
const AGENT_SHELL_CHOICES: { value: 'auto' | 'git-bash' | 'cmd'; label: string }[] = [
  { value: 'auto', label: 'Automatic (recommended)' },
  { value: 'git-bash', label: 'Git Bash (when installed)' },
  { value: 'cmd', label: 'Command Prompt (cmd.exe)' },
];
const COMPUTER_USE_MODE_CHOICES: { value: 'auto' | 'text-only' | 'visual'; label: string }[] = [
  { value: 'auto', label: 'Automatic (text-only unless model has vision)' },
  { value: 'text-only', label: 'Text-only (accessibility tree, no screenshots)' },
  { value: 'visual', label: 'Visual (screenshots + accessibility)' },
];
interface CuaTestResult {
  ok: boolean;
  steps: { id: string; message: string; status: string; fix?: string | null }[];
  fixes: string[];
  note?: string | null;
  error?: string | null;
  version?: string | null;
  path?: string | null;
}

interface Draft {
  id?: string;
  name: string;
  about: string;
  kind: CustomTool['kind'];
  instructions: string;
  command: string;
  address: string;
  args: string;
}
const blank = (): Draft => ({ name: '', about: '', kind: 'instructions', instructions: '', command: '', address: '', args: '' });

export function SettingsTools({ preview }: { preview?: ToolsState }) {
  const [state, setState] = useState<ToolsState | null>(preview ?? null);
  const [error, setError] = useState('');
  const [searchOpen, setSearchOpen] = useState(false);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [formError, setFormError] = useState('');
  const [invalidField, setInvalidField] = useState('');
  const original = useRef<Draft | null>(null);
  const fields = useRef<HTMLFieldSetElement>(null);
  const addTool = useRef<HTMLDivElement>(null);
  const [remove, setRemove] = useState<CustomTool | null>(null);
  const [busy, setBusy] = useState(false);
  const [saveTarget, setSaveTarget] = useState('');
  const failure = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const notice = failure.current;
    if (!error || !notice) return;
    // Escape can leave the saving dialog above Settings for another commit.
    // Wait for the parent to become interactive before focusing the error.
    let observer: MutationObserver | undefined;
    const reveal = () => {
      observer?.disconnect();
      if (!notice.isConnected || notice.closest('[hidden]')) return;
      const blocked = notice.closest('[inert]');
      if (blocked) {
        observer ??= new MutationObserver(reveal);
        observer.observe(blocked, { attributeFilter: ['inert'] });
        return;
      }
      notice.scrollIntoView({ block: 'nearest' });
      notice.focus({ preventScroll: true });
    };
    const frame = requestAnimationFrame(reveal);
    return () => { cancelAnimationFrame(frame); observer?.disconnect(); };
  }, [error]);
  const [blockedDraft, setBlockedDraft] = useState('');
  const [cuaTesting, setCuaTesting] = useState(false);
  const [cuaTestResult, setCuaTestResult] = useState<CuaTestResult | null>(null);
  const [cuaRevoking, setCuaRevoking] = useState(false);
  const [cuaPathDraft, setCuaPathDraft] = useState(preview?.computerUse?.customPath ?? '');
  useEffect(() => {
    setCuaPathDraft(state?.computerUse?.customPath ?? '');
  }, [state?.computerUse?.customPath]);
  const ime = useImeKeys();
  useSettingsDraft(!!blockedDraft, busy && !draft, !!error);
  const dirty = draft && Object.keys(draft).some(k => draft[k as keyof Draft] !== original.current?.[k as keyof Draft]);
  const confirmDiscard = useSettingsDraft(!!dirty, busy && !!draft, !!formError);
  const cancel = () => confirmDiscard(() => { setDraft(null); original.current = null; });
  function start(next: Draft) {
    original.current = next;
    setFormError('');
    setDraft(next);
    setInvalidField('');
  }
  function change(patch: Partial<Draft>) {
    if (!draft) return;
    setFormError('');
    setDraft({ ...draft, ...patch });
    setInvalidField('');
  }
  function invalid(name: string, message: string) {
    setFormError(message);
    setInvalidField(name);
    fields.current?.querySelector<HTMLElement>('[name="' + name + '"]')?.focus();
  }

  const fieldError = (name: string) => invalidField === name && formError &&
    <small role="alert" className="inline-error">{tr(formError)}</small>;

  async function load(signal?: AbortSignal) {
    setError('');
    try {
      const tools = await api.get<ToolsState>('/api/agent/tools', signal);
      if (!signal?.aborted) setState(tools);
    } catch (e) {
      if (!signal?.aborted) setError(e instanceof Error ? e.message : 'The tool list could not be loaded.');
    }
  }
  useEffect(() => {
    if (preview) return;
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, []);

  // A failed save must leave both the last confirmed choices and any typed
  // value intact. Reloading here used to erase the error before it was read.
  async function save(change: Record<string, unknown>, target = Object.keys(change)[0]) {
    if (preview || busy) return false;
    setSaveTarget(target);
    setError('');
    setBusy(true);
    try {
      setState(await api.put<ToolsState>('/api/agent/tools', change));
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The change could not be saved.');
      return false;
    } finally { setBusy(false); }
  }

  async function runCuaTest() {
    if (preview || cuaTesting) return;
    setCuaTesting(true);
    setCuaTestResult(null);
    try {
      setCuaTestResult(await api.post<CuaTestResult>('/api/agent/tools/computer-use/test', {}));
    } catch (e) {
      setCuaTestResult({ ok: false, steps: [], fixes: [], error: e instanceof Error ? e.message : 'The self-check could not run.' });
    } finally {
      setCuaTesting(false);
    }
  }

  async function revokeCua() {
    if (preview || cuaRevoking) return;
    setCuaRevoking(true);
    try {
      const res = await api.post<{ revoked: boolean }>('/api/agent/tools/computer-use/revoke', {});
      pushToast(res.revoked ? 'success' : 'info', tr(res.revoked ? 'Active desktop sessions stopped' : 'No active desktop sessions to stop'));
    } catch (e) {
      setSaveTarget('computerUse');
      setError(e instanceof Error ? e.message : 'Active desktop sessions could not be stopped.');
    } finally {
      setCuaRevoking(false);
    }
  }

  async function removeTool() {
    if (!remove || busy || preview) return;
    setFormError('');
    setBusy(true);
    try {
      setState(await api.del<ToolsState>(`/api/agent/tools/custom/${encodeURIComponent(remove.id)}`));
      setRemove(null);
      requestAnimationFrame(() => addTool.current?.querySelector('button')?.focus());
    } catch (e) { setFormError(e instanceof Error ? e.message : 'The tool could not be removed.'); }
    finally { setBusy(false); }
  }

  async function submit() {
    if (!draft || busy || preview) return;
    if (!/^[A-Za-z][A-Za-z0-9 _-]{0,39}$/.test(draft.name.trim()))
      return invalid('name', 'Start with a letter. Use up to 40 letters, numbers, spaces, underscores or hyphens.');
    if (!draft.about.trim()) return invalid('about', 'Describe when to use this tool.');
    if (draft.kind === 'instructions' && !draft.instructions.trim()) return invalid('instructions', 'Write the instructions the assistant should follow when it uses this tool.');
    if (draft.kind === 'command' && !draft.command.trim()) return invalid('command', 'Enter the command to run.');
    if (draft.kind === 'server' && !draft.address.trim()) return invalid('address', 'Enter the tool server’s web address, or the program that starts it.');
    const args = draft.args.split('\n').map(a => a.trim()).filter(Boolean);
    if (draft.kind === 'server' && (args.length > 50 || args.some(a => a.length > 1000)))
      return invalid('args', 'Use up to 50 extra settings, each at most 1,000 characters.');
    setBusy(true);
    setFormError('');
    setInvalidField('');
    try {
      const config = draft.kind === 'instructions' ? { instructions: draft.instructions } :
        draft.kind === 'command' ? { command: draft.command.trim() } : { address: draft.address.trim(), args };
      const body = { name: draft.name.trim(), about: draft.about.trim(), kind: draft.kind, ...config };
      setState(draft.id ? await api.patch<ToolsState>(`/api/agent/tools/custom/${encodeURIComponent(draft.id)}`, body) : await api.post<ToolsState>('/api/agent/tools/custom', body));
      setDraft(null); setFormError(''); original.current = null;
      pushToast('success', tr('Tool saved'));
    } catch (e) { setFormError(e instanceof Error ? e.message : 'The tool could not be saved.'); }
    finally { setBusy(false); }
  }

  if (!state) return <div className="stack settings-tools">
    <h2 className="h3">{tr('Tools')}</h2>
    {error ? <ErrorNotice message={tr('The tool list could not be loaded.')} detail={error} onRetry={() => void load()} /> : <>
      <p className="small muted" role="status">{tr('Loading the tool list…')}</p>
      <div className="st-card st-card--flush" aria-hidden="true">
        {[0, 1, 2].map(n => <div key={n} className="field settings-tool-placeholder"><i/><i/></div>)}
      </div>
    </>}
  </div>;
  const currentProvider = SEARCH_CHOICES.find(p => p.value === state.search.provider);
  // #5737: blocked folders. A full path only (a drive, a folder on one, a network share; from / elsewhere): the server checks it again.
  const blockedList = state.blockedFolders ?? [];
  const isWindowsPath = state.runAsAdmin?.available === true;
  const blockedText = blockedDraft.trim().replace(/^"(.*)"$/, '$1');
  const blockedOk = isWindowsPath ? /^([A-Za-z]:([\\/].*)?|\\\\[^\\]+\\[^\\]+.*)$/.test(blockedText) : blockedText.startsWith('/');
  const addBlocked = async () => {
    if (blockedOk && await save({ blockedFolders: { add: blockedText } })) setBlockedDraft('');
  };
  const saveError = (target: string) => error && saveTarget === target &&
    <div className="settings-save-error" ref={failure} tabIndex={-1}><ErrorNotice message={tr('The change could not be saved.')} detail={error} onDismiss={() => setError('')} /></div>;

  const groups = AREAS.map(area => <section className="settings-section" key={area.id}>
      <h3 className="h4">{tr(area.title)}</h3>
      <div className="st-card st-card--flush">
        {state.groups.filter(g => g.area === area.id).map(g => [<Field key={g.id} label={tr(g.name)} hint={tr(g.about)}>
          <button className="st-toggle" role="switch" data-settings-target={`tool-${g.id}`} aria-checked={g.enabled} aria-label={tr(g.name)} aria-disabled={busy} onClick={() => void save({ groups: { [g.id]: !g.enabled } }, area.id)} />
        </Field>, g.id === 'helpers' && <Field key="paidHelpers" label={tr('Helpers on online models')} hint={tr('Lets a chat that runs on your own model start helpers on an online model. The task and the files they read are sent there, and it can cost money.')}>
          <button className="st-toggle" role="switch" data-settings-target="paidHelpers" aria-checked={!!state.paidHelpers} aria-label={tr('Helpers on online models')} aria-disabled={busy} onClick={() => void save({ paidHelpers: !state.paidHelpers }, area.id)} />
        </Field>])}
      </div>
      {saveError(area.id)}
    </section>);

  return <>
    <div className="settings-saving" role="status">{busy && !draft && !remove &&
      <span className="small"><Icon name="clock" size={15}/>{tr('Saving…')}</span>}</div>
  <div className="stack stack--lg settings-tools settings-body">
    <div><h2 className="h3">{tr('Tools')}</h2><p className="small muted settings-models__intro">{tr('Changes apply from your next message. In Ask first, Strata needs your permission to make changes on your computer.')}</p></div>
    {groups.slice(0, 2)}

    <section className="settings-section">
      <h3 className="h4">{tr('Web search')}</h3>
      <div className="st-card st-card--flush">
        <Field label={tr('Search provider')} hint={tr(state.search.provider === 'builtin'
            ? 'Results come from DuckDuckGo, or from Bing when DuckDuckGo is busy. You do not need an account or a key.'
            : state.search.keySet ? 'Searches use your own account with this service.' : 'Add a key to use this search provider.')}>
          <Btn size="sm" iconRight="chevron" data-settings-target="web" disabled={busy}
            aria-label={tr('Search provider · {0}', [tr(currentProvider?.label)])} onClick={() => setSearchOpen(true)}>
            {tr(currentProvider?.label)}
          </Btn>
        </Field>
        <Field label={tr('Let the assistant search the web without asking')} hint={tr('In Ask first, Strata asks once per chat before searching or reading pages. Turn this on to skip that question. Browser control has separate permissions.')}>
          <button className="st-toggle" role="switch" data-settings-target="webAsk" aria-checked={state.webWithoutAsking} aria-label={tr('Let the assistant search the web without asking')} aria-disabled={busy} onClick={() => void save({ webWithoutAsking: !state.webWithoutAsking })} />
        </Field>
      </div>
      {saveError('webWithoutAsking')}
    </section>

    <section className="settings-section">
      <h3 className="h4">{tr('Web browser')}</h3>
      <div className="st-card st-card--flush">
        <Field label={tr('Control a browser')} hint={state.browser.found ? tr('Strata can open pages, click and type in {0}. In Ask first, each browser action needs your permission.', [state.browser.name ?? tr('your browser')]) : tr(state.browser.missing === 'component' ? 'Browser control isn’t installed. Web search and page reading have separate settings above.' : 'Chrome or Edge was not found on this computer. Install one, then come back and turn this on.')}>
          <button className="st-toggle" role="switch" data-settings-target="browser" aria-checked={state.browser.enabled && state.browser.found} aria-label={tr('Control a browser')} aria-disabled={busy || !state.browser.found} disabled={!state.browser.found} onClick={() => void save({ browser: { enabled: !state.browser.enabled } })} />
        </Field>
      </div>
      {saveError('browser')}
    </section>

    {state.computerUse ? (() => {
      const cua = state.computerUse;
      const cuaPathTrimmed = cuaPathDraft.trim();
      const cuaPathDirty = cuaPathTrimmed !== cua.customPath;
      return <section className="settings-section">
        <h3 className="h4">{tr('Desktop control (Cua Driver)')}</h3>
        <div className="st-card st-card--flush">
          <Field
            label={tr('Control this computer (Cua Driver)')}
            hint={cua.found
              ? tr('Cua Driver {0} detected. Observing windows runs automatically in Ask first; clicking, typing, and shortcuts ask for your permission. Strata Desktop itself is protected.', [cua.version ?? ''])
              : tr('Cua Driver was not found on this computer. Install cua-driver or set its path below, then turn this on.')}
          >
            <button
              className="st-toggle"
              role="switch"
              data-settings-target="computerUse"
              aria-checked={cua.enabled && cua.found}
              aria-label={tr('Control this computer (Cua Driver)')}
              aria-disabled={busy || (!cua.found && !cua.enabled)}
              disabled={!cua.found && !cua.enabled}
              onClick={() => void save({ computerUse: { enabled: !cua.enabled } }, 'computerUse')}
            />
          </Field>
          {cua.found ? <>
            <Field label={tr('Input mode')} hint={tr('Automatic uses the accessibility tree without screenshots unless the active model supports vision.')}>
              <Select
                ariaLabel={tr('Input mode')}
                value={cua.mode}
                options={COMPUTER_USE_MODE_CHOICES}
                disabled={busy}
                onChange={value => void save({ computerUse: { mode: value } }, 'computerUse')}
              />
            </Field>
            <Field label={tr('Self-check & session control')} hint={cua.path ?? undefined}>
              <div className="row">
                <Btn size="sm" disabled={busy || cuaTesting || !!preview} onClick={() => void runCuaTest()}>
                  {tr(cuaTesting ? 'Checking…' : 'Run self-check')}
                </Btn>
                {cua.enabled ? <Btn size="sm" disabled={busy || cuaRevoking || !!preview} onClick={() => void revokeCua()}>
                  {tr(cuaRevoking ? 'Stopping…' : 'Stop active sessions')}
                </Btn> : null}
              </div>
            </Field>
            {cuaTestResult ? <div style={{ padding: '10px 16px', borderTop: '1px solid var(--border)' }} role="status">
              <p className={cuaTestResult.ok ? 'small' : 'small inline-error'}>
                {tr(cuaTestResult.ok ? 'Self-check passed.' : 'Self-check found an issue.')}
                {cuaTestResult.error ? ` ${cuaTestResult.error}` : ''}
              </p>
              {cuaTestResult.steps.length ? <ul className="small muted" style={{ margin: '6px 0 0 18px', padding: 0 }}>
                {cuaTestResult.steps.map(step => <li key={step.id}>
                  <strong>{step.status === 'pass' ? '✓' : '✕'}</strong> {step.message}{step.fix ? ` (${step.fix})` : ''}
                </li>)}
              </ul> : null}
              {cuaTestResult.fixes.length ? <ul className="small muted" style={{ margin: '6px 0 0 18px', padding: 0 }}>
                {cuaTestResult.fixes.map((fix, i) => <li key={i}>{fix}</li>)}
              </ul> : null}
            </div> : null}
          </> : null}
          <details className="disclosure" style={{ padding: '10px 16px', borderTop: '1px solid var(--border)' }}>
            <summary><Icon name="chevron" size={14}/>{tr('Custom binary path (optional)')}</summary>
            <div className="row" style={{ marginTop: 10 }}>
              <input
                className="st-input"
                style={{ flex: 1, minWidth: 220 }}
                aria-label={tr('Custom Cua Driver path')}
                spellCheck={false}
                placeholder={isWindowsPath ? 'C:\\Users\\…\\cua-driver.exe' : '/usr/local/bin/cua-driver'}
                value={cuaPathDraft}
                readOnly={busy}
                onChange={e => setCuaPathDraft(e.target.value)}
                {...ime.events}
                onKeyDown={e => {
                  if (ime.owns(e)) return;
                  if (e.key === 'Enter' && cuaPathDirty && !busy) {
                    setCuaTestResult(null);
                    void save({ computerUse: { customPath: cuaPathTrimmed } }, 'computerUse');
                  }
                }}
              />
              <Btn
                size="sm"
                disabled={busy || !cuaPathDirty || !!preview}
                onClick={() => {
                  setCuaTestResult(null);
                  void save({ computerUse: { customPath: cuaPathTrimmed } }, 'computerUse');
                }}
              >{tr('Save path')}</Btn>
            </div>
          </details>
        </div>
        {saveError('computerUse')}
      </section>;
    })() : null}

    <section className="settings-section">
      <h3 className="h4">{tr('Your own tools')}</h3>

      <div className="st-card st-card--flush" ref={addTool}>
        <Field label={tr('Custom tools')} hint={tr('Give instructions, run a command or connect a server.')}>
          <Btn icon="plus" size="sm" data-settings-target="custom" disabled={busy} onClick={() => start(blank())}>{tr('Add a tool')}</Btn>
        </Field>
        {state.custom.map(t => <Field key={t.id} label={<span>{t.name}</span>} hint={<>{t.about} <span className="muted">· {tr(KIND_NAMES[t.kind])}</span>{t.fault && <><br/><span className="inline-error">{tr('The tool server did not answer. Check that it is running.')} ({t.fault})</span></>}</>}>
          <div className="row">
            <Btn size="sm" disabled={busy} aria-label={tr('Edit {0}', [t.name])} onClick={() => start({ id: t.id, name: t.name, about: t.about, kind: t.kind, instructions: t.instructions ?? '', command: t.command ?? '', address: t.address ?? '', args: (t.args ?? []).join('\n') })}>{tr('Edit')}</Btn>
            <Btn size="sm" disabled={busy} aria-label={tr('Remove {0}', [t.name])} onClick={() => { setFormError(''); setRemove(t); }}>{tr('Remove')}</Btn>
            <button className="st-toggle" role="switch" aria-checked={t.enabled} aria-label={t.name} aria-disabled={busy} onClick={() => void save({ custom: { [t.id]: !t.enabled } })} />
          </div>
        </Field>)}
      </div>
      {saveError('custom')}
    </section>

    <details className="disclosure"><summary><Icon name="chevron" size={15}/>{tr('Safety & advanced')}</summary><div className="stack stack--lg" style={{ marginTop: 12 }}>
    {state.agentShell?.available ? <section className="settings-section">
      <h3 className="h4">{tr('Command shell')}</h3>
      <div className="st-card st-card--flush">
        <Field label={tr('Command shell')} hint={tr('How the assistant runs commands on Windows. Automatic runs developer tools directly or via cmd.exe and falls back to PowerShell when needed.')}>
          <Select ariaLabel={tr('Command shell')} value={state.agentShell.value} options={AGENT_SHELL_CHOICES} disabled={busy}
            onChange={value => void save({ agentShell: { value } }, 'agentShell')} />
        </Field>
      </div>
      {saveError('agentShell')}
    </section> : null}

    {state.runAsAdmin?.available ? <section className="settings-section">
      <h3 className="h4">{tr('Run as administrator')}</h3>
      <div className="st-card st-card--flush">
        <Field label={tr('Run as administrator')} hint={tr('Lets the assistant run one command with administrator rights. Windows asks you each time; nothing runs if you choose No.')}>
          <button className="st-toggle" role="switch" data-settings-target="admin" aria-checked={state.runAsAdmin.enabled} aria-label={tr('Run as administrator')} aria-disabled={busy} onClick={() => void save({ runAsAdmin: { enabled: !state.runAsAdmin?.enabled } })} />
        </Field>
      </div>
      {saveError('runAsAdmin')}
    </section> : null}

    <section className="settings-section">
      <h3 className="h4">{tr('Blocked folders')}</h3>
      <p className="small muted" style={{ marginBottom: 10 }}>{tr('Calls that name one of these folders are refused in every mode. A program that was allowed to run can still open them.')}</p>
      <div className="st-card st-card--flush">
        {blockedList.length ? blockedList.map(f => <Field key={f} label={<code className="blocked-folder">{f}</code>}>
          <Btn size="sm" aria-disabled={busy} aria-label={tr('Remove {0}', [f])} onClick={() => void save({ blockedFolders: { remove: f } })}>{tr('Remove')}</Btn>
        </Field>) : <p className="small muted" style={{ padding: '12px 16px' }}>{tr('No folders are blocked.')}</p>}
      </div>
      <div className="row" style={{ marginTop: 12 }}>
        <input className="st-input" style={{ flex: 1 }} data-settings-target="blocked" aria-label={tr('Add folder')} spellCheck={false} placeholder={isWindowsPath ? 'D:\\Private' : '/home/you/private'} value={blockedDraft} readOnly={busy} onChange={e => setBlockedDraft(e.target.value)} {...ime.events}
          onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter' && blockedOk) void addBlocked(); }} />
        <Btn size="sm" icon="plus" disabled={busy || !blockedOk} onClick={() => void addBlocked()}>{tr('Add folder')}</Btn>
      </div>
      {blockedText && !blockedOk && <p className="small muted" role="status">{tr('Enter a full folder path.')}</p>}
      {saveError('blockedFolders')}
    </section>
    </div></details>

    {groups.slice(2)}
    {searchOpen && <SearchEditor current={state.search} preview={!!preview} close={() => setSearchOpen(false)}
      onSave={tools => { setState(tools); setSearchOpen(false); pushToast('success', tr('Search settings saved')); }}/>}
    <Dialog open={draft !== null} className="settings-editor" title={tr(draft?.id ? 'Edit tool' : 'Add a tool')} onClose={cancel}
      actions={<><Btn disabled={busy} onClick={cancel}>{tr('Cancel')}</Btn>
        <Btn variant="primary" disabled={busy || !!preview} onClick={() => void submit()}>{tr(busy ? 'Saving…' : 'Save tool')}</Btn></>}>
      {draft && <fieldset ref={fields} disabled={busy} className="provider-fields" {...ime.events}
        onKeyDown={e => {
          if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !e.defaultPrevented && !ime.owns(e)) {
            e.preventDefault();
            void submit();
          }
        }}>
        <label className="input-field"><span>{tr('Name')}</span>
          <input className="st-input" data-initial-focus name="name" value={draft.name} maxLength={40}
            placeholder={tr('For example: Release notes')} spellCheck={false} onChange={e => change({ name: e.target.value })}/>
            {fieldError('name')}
        </label>
        <label className="input-field"><span>{tr('What it does')}</span>
          <input className="st-input" name="about" value={draft.about} maxLength={300}
            placeholder={tr('Describe when to use this tool.')} onChange={e => change({ about: e.target.value })}/>
            {fieldError('about')}
        </label>
        <div className="input-field"><span>{tr('How it works')}</span>
          <Select ariaLabel={tr('How it works')} value={draft.kind} options={KIND_CHOICES}
            onChange={value => change({ kind: value as Draft['kind'] })}/>
        </div>
        {draft.kind === 'instructions' && <label className="input-field"><span>{tr('Instructions')}</span>
          <textarea className="st-input" name="instructions" rows={5} value={draft.instructions} maxLength={20000}
            placeholder={tr('Write what the assistant should do when it uses this tool.')} onChange={e => change({ instructions: e.target.value })}/>
            {fieldError('instructions')}
        </label>}
        {draft.kind === 'command' && <>
          <label className="input-field"><span>{tr('Command to run')}</span>
            <input className="st-input" name="command" value={draft.command} maxLength={2000}
              placeholder={tr('For example: curl -I https://example.com')} spellCheck={false} onChange={e => change({ command: e.target.value })}/>
            {fieldError('command')}
          </label>
          <p className="small muted">{tr('The assistant can pass text to the command. The command reads it from the STRATA_INPUT setting. Its printed output goes back to the assistant.')}</p>
        </>}
        {draft.kind === 'server' && <>
          <label className="input-field"><span>{tr('Web address or program')}</span>
            <input className="st-input" name="address" value={draft.address} maxLength={2000}
              placeholder={tr('https://… or the program that starts the server')} spellCheck={false} onChange={e => change({ address: e.target.value })}/>
            {fieldError('address')}
          </label>
          <label className="input-field"><span>{tr('Extra settings for the program ')}<span className="muted">{tr('(optional, one per line)')}</span></span>
            <textarea className="st-input" name="args" rows={3} value={draft.args} spellCheck={false} onChange={e => change({ args: e.target.value })}/>
            {fieldError('args')}
          </label>
        </>}
        <p className="small muted">{tr('In Ask first, commands and servers need your permission.')}</p>
        {formError && !invalidField && <p className="small inline-error" role="alert">{tr(formError)}</p>}
      </fieldset>}
    </Dialog>
    <Dialog open={remove !== null} title={tr('Remove this tool?')} compact onClose={() => !busy && setRemove(null)}
      actions={<><Btn data-initial-focus disabled={busy} onClick={() => setRemove(null)}>{tr('Keep it')}</Btn>
        <Btn disabled={busy || !!preview} variant="danger" icon="trash" onClick={() => void removeTool()}>{tr(busy ? 'Working…' : 'Remove')}</Btn></>}>
      <p>{remove ? tr('“{0}” will no longer be available to the assistant.', [remove.name]) : null}</p>
      {formError && <ErrorNotice message={tr('The tool could not be removed.')} detail={formError}/>}
    </Dialog>
  </div>
  </>;
}

// The host replaces the previous service's key on a provider change. Submit both values
// together and keep the confirmed provider visible until that request has succeeded.
function SearchEditor({ current, preview, close, onSave }: {
  current: ToolsState['search'];
  preview: boolean;
  close: () => void;
  onSave: (state: ToolsState) => void;
}) {
  const [provider, setProvider] = useState(current.provider);
  const [key, setKey] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const ime = useImeKeys();
  const switching = current.provider !== provider;
  const keyed = provider !== 'builtin';
  const dirty = switching || !!key;
  const confirmDiscard = useSettingsDraft(dirty, busy, !!error);
  const cancel = () => confirmDiscard(close);
  const canSave = !preview && !busy && dirty && (!keyed || !!key.trim());
  async function save() {
    if (!canSave) return;
    setBusy(true);
    setError('');
    try {
      const search = keyed ? { provider, key: key.trim() } : { provider };
      onSave(await api.put<ToolsState>('/api/agent/tools', { search }));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The change could not be saved.');
    } finally { setBusy(false); }
  }
  return <Dialog open title={tr('Web search')} className="settings-editor" onClose={cancel}
    actions={!keyed && !switching ? <Btn onClick={cancel}>{tr('Done')}</Btn> : <><Btn disabled={busy} onClick={cancel}>{tr('Cancel')}</Btn>
      <Btn variant="primary" disabled={!canSave} onClick={() => void save()}>{tr(busy ? 'Saving…' : switching ? 'Save and switch' : 'Save key')}</Btn></>}>
    <fieldset className="provider-fields" disabled={busy}>
      <div className="input-field"><span>{tr('Search provider')}</span>
        <Select initialFocus ariaLabel={tr('Search provider')} value={provider} options={SEARCH_CHOICES}
          onChange={value => {
            if (value === provider) return;
            function choose() { setError(''); setKey(''); setProvider(value as typeof provider); }
            if (key) confirmDiscard(choose); else choose();
          }}/>
      </div>
      {keyed ? <label className="input-field"><span>{tr('Your key')}</span>
        <input className="st-input" type="password" dir="ltr" autoComplete="new-password" spellCheck={false}
          placeholder={tr(!switching && current.keySet ? 'Leave blank to keep the saved key' : 'Paste your key')}
          value={key} readOnly={busy} onChange={e => { setError(''); setKey(e.target.value); }} {...ime.events}
          onKeyDown={e => { if (!ime.owns(e) && e.key === 'Enter') { e.preventDefault(); void save(); } }}/>
        <small className="muted">{tr('Saved on the Strata host, never in browser storage.')}</small>
      </label> : <p className="small muted">{tr('Results come from DuckDuckGo, or from Bing when DuckDuckGo is busy. You do not need an account or a key.')}</p>}
      {switching && <p className="small" role="status">{tr(current.keySet ?
        'Switching providers removes the previous key. Your current provider stays active until you save.' :
        'Your current provider stays active until you save.')}</p>}
      {error && <ErrorNotice message={tr('The change could not be saved.')} detail={error}/>}
    </fieldset>
  </Dialog>;
}
