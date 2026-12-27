import { useEffect, useMemo, useRef, useState } from 'react';
import { FloatingMenu } from '../components/FloatingMenu';
import { ListLoading, SearchField, useListWindow } from '../components/ListTools';
import { Screen } from '../components/layout';
import { Btn, Dialog, Empty, ErrorNotice, Icon, Seg, Select, type IconName } from '../components/ui';
import { api, ApiError } from '../lib/client';
import { pageIsOnThisComputer, postWithFolderFallback } from '../lib/folder-pick';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { SettingsDraftBoundary, useSettingsDraft } from '../lib/settings-drafts';
import { checkSkill, filterSkills, indexSkill, skillDraft, type Draft, type SkillFilter, type SkillPreview, type SkillRow } from '../lib/skill-library';
import { deleteSkill, editSkill, getState, loadSkills, pushToast, setSkills, toggleSkill, useStore } from '../lib/store';
import type { Skill } from '../lib/types';
import '../styles/skills.css';

const symbols: Record<string, IconName> = {
  'commit-messages': 'branch', 'code-review': 'search', 'release-notes': 'file', 'hardware-report': 'cpu',
};

type Editor = { skill?: Skill; preview?: SkillPreview; scope?: string | null; example?: boolean };
type Modal = { edit: Editor } | { remove: SkillRow } | 'import';
type Added = { id: string; skills?: Skill[] };
const previewFolder = (signal: AbortSignal) => postWithFolderFallback<SkillPreview>('/api/skills/preview', signal);

// A write acquires its lock immediately, even before React has painted the busy state.
// New drafts have no ID and must be protected just like existing skills.
function useSkillAction({ dirty = false, writing = true } = {}) {
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const leave = useSettingsDraft(dirty, pending && writing, !!error);
  async function run(action: (signal: AbortSignal) => Promise<void>) {
    if (active.current) return;
    const request = active.current = new AbortController();
    setPending(true);
    setError('');
    try {
      await action(request.signal);
    } catch (e) {
      if (!request.signal.aborted) setError(e instanceof Error ? e.message : String(e));
    } finally {
      active.current = null;
      setPending(false);
    }
  }
  function close(done: () => void) {
    if (active.current && writing) return;
    active.current?.abort();
    leave(done);
  }
  return { run, pending, error, setError, close };
}

function scopeLabel(onlyIn: string | null | undefined, names: Map<string, string>) {
  if (!onlyIn) return tr('All workspaces');
  const name = names.get(onlyIn);
  return name ? tr('Only in {0}', [name]) : tr('Only in another workspace');
}

function MatchInfo({ row, terms }: { row: SkillRow; terms: string[] }) {
  const hidden = terms.filter(t => !row.visible.includes(t));
  if (!hidden.length) return null;
  const matches = (s: string) => hidden.some(t => s.toLowerCase().includes(t));
  const { id, onlyIn, triggers } = row.skill;
  const phrases = triggers.filter(matches);
  return <div className="skill-matches xs">
    {matches(id) && <span>{tr('Skill ID')} · <bdi>{id}</bdi></span>}
    {onlyIn && matches(onlyIn) && <span>{tr('Available in')} · <bdi>{onlyIn}</bdi></span>}
    {!!phrases.length && <span>{tr('Trigger phrases')} · <bdi>{phrases.join(', ')}</bdi></span>}
  </div>;
}

function SkillActions({ row, disabled, open }: { row: SkillRow; disabled: boolean; open: (modal: Modal) => void }) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const title = tr('Actions for {0}', [row.name]);
  const { skill } = row;
  const canRemove = ['bundled', 'workspace', 'created'].includes(skill.source);
  function choose(action: Modal) { setAnchor(null); open(action); }
  return <>
    <button className="st-btn st-btn--icon skill-options" type="button" aria-label={title} title={title}
      aria-haspopup="menu" aria-expanded={!!anchor} disabled={disabled}
      onClick={e => setAnchor(anchor ? null : e.currentTarget)}
      onKeyDown={e => { if (e.key === 'ArrowDown') { e.preventDefault(); setAnchor(e.currentTarget); } }}>
      <Icon name="ellipsis" size={18}/>
    </button>
    {anchor && !disabled && <FloatingMenu title={title} anchor={anchor} width={195} onClose={() => setAnchor(null)}>
      <button role="menuitem" className="menu__item" onClick={() => choose({ edit: { skill } })}><Icon name="pencil"/>{tr('Edit')}</button>
      {canRemove && <button role="menuitem" className="menu__item menu__item--danger" onClick={() => choose({ remove: row })}><Icon name="trash"/>{tr('Delete skill')}</button>}
    </FloatingMenu>}
  </>;
}

export function SkillsScreen() {
  return <SettingsDraftBoundary guardHistory="skills"><Library/></SettingsDraftBoundary>;
}

function Library() {
  const skills = useStore(s => s.skills);
  const status = useStore(s => s.skillsStatus);
  const language = useStore(s => s.language);
  const workspaces = useStore(s => s.workspaces);
  const workspace = useStore(s => s.activeWorkspace);
  const search = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<SkillFilter>('all');
  const [modal, setModal] = useState<Modal | null>(null);
  const [intent, setIntent] = useState<Pick<Skill, 'id' | 'enabled'> | null>(null);
  const { run, pending, error, setError } = useSkillAction({ writing: !!intent });
  // A push can confirm the requested state even if the HTTP response was lost.
  useEffect(() => {
    if (intent && !pending && skills.some(s => s.id === intent.id && s.enabled === intent.enabled)) {
      setIntent(null);
      setError('');
    }
  }, [intent, pending, skills, setError]);
  const disabled = pending || status !== 'ready';
  function refresh() {
    if (pending || status === 'loading') return;
    setIntent(null);
    void run(loadSkills);
  }
  const refreshButton = <button type="button" className="st-btn st-btn--icon skill-refresh" title={tr('Refresh skills')} aria-label={tr('Refresh skills')}
    aria-disabled={pending || status === 'loading'} aria-busy={status === 'loading'} onClick={refresh}><Icon name="refresh" size={19}/></button>;
  const term = query.trim().toLowerCase();
  const list = useListWindow(filter + ':' + term);
  const index = useMemo(() => {
    const names = new Map(workspaces.map(w => [w.id, w.name]));
    return skills.map(s => indexSkill(s, s.source === 'bundled' ? tr(s.name) : s.name,
      s.source === 'bundled' ? tr(s.description) : s.description, scopeLabel(s.onlyIn, names), workspace));
  }, [skills, workspaces, language, workspace]);
  const terms = useMemo(() => term ? term.split(/\s+/) : [], [term]);
  const { bundled, added, counts, total } = useMemo(() => filterSkills(index, terms, filter), [index, terms, filter]);

  function clear() { setFilter('all'); setQuery(''); search.current?.focus(); }
  // A push from the host can remove a filtered row before the write resolves.
  // Remember its position up front, and only move focus if the trigger is gone.
  const rowAtOpen = useRef(-1);
  function rows() { return Array.from(list.root.current?.querySelectorAll<HTMLElement>('[data-skill-id]') ?? []); }
  function position(id?: string) { return id ? rows().findIndex(el => el.dataset.skillId === id) : -1; }
  function open(next: Modal) {
    rowAtOpen.current = position(next === 'import' ? undefined : 'remove' in next ? next.remove.skill.id : next.edit.skill?.id);
    setModal(next);
  }
  function restore(at: number) {
    requestAnimationFrame(() => {
      if (!list.root.current || document.activeElement !== document.body) return;
      const after = rows();
      const neighbor = after[Math.min(at, after.length - 1)]?.querySelector<HTMLElement>('h3 button');
      const filter = list.root.current.querySelector<HTMLElement>('[role=radio][aria-checked=true]');
      (neighbor ?? filter ?? document.querySelector<HTMLElement>('.skill-create'))?.focus();
    });
  }
  function change(id: string, enabled: boolean) {
    if (disabled) return;
    const at = position(id);
    setIntent({ id, enabled });
    void run(async () => {
      try {
        if (getState().skills.find(s => s.id === id)?.enabled !== enabled) await toggleSkill(id, enabled);
      } finally {
        restore(at);
      }
    });
  }
  function close() {
    restore(rowAtOpen.current);
    setModal(null);
  }

  return <Screen title={tr('Skills')} titleDetail={tr('Reusable instructions for matching messages')} actions={<>
    <Btn className="skill-import" icon="folder-plus" title={tr('Choose a folder containing SKILL.md.')} disabled={disabled} onClick={() => open('import')}>{tr('Import…')}</Btn>
    <Btn className="skill-create" icon="plus" variant="primary" disabled={disabled} onClick={() => open({ edit: {} })}>{tr('Create skill')}</Btn>
  </>}>
    <div className="skills-page" ref={list.root}>
      {status === 'error' && <ErrorNotice message={skills.length ? tr('Couldn’t refresh skills. Showing the last known list.') : tr('Couldn’t load skills.')} onRetry={refresh} action={tr('Retry')}/>}
      {status === 'loading' && !skills.length && <ListLoading label={tr('Loading…')}/>}
      {skills.length > 0 && <div className="skill-toolbar">
        <Seg<SkillFilter> ariaLabel={tr('Skills')} value={filter} onChange={setFilter} options={[
          { value: 'all', label: tr('All') + ' ' + counts.all },
          { value: 'available', label: tr('Available here') + ' ' + counts.available },
          { value: 'off', label: tr('Off') + ' ' + counts.off },
        ]}/>
        <div className="skill-find">
          <SearchField inputRef={search} label={tr('Search skills')} placeholder={tr('Search skills…')} value={query} onChange={setQuery}/>
          {refreshButton}
        </div>
        <span className="sr-only" role="status">{tr('Skills')} · {total}</span>
      </div>}
      {[bundled, added].map((group, i) => {
        const rows = group.slice(0, Math.max(0, list.end - (i ? bundled.length : 0)));
        if (!rows.length) return null;
        const label = i ? tr('Added skills') : tr('Built-in skills');
        return <section className="skill-group" aria-label={label} key={i}>
          <h2 className="h4">{label} <span className="num">{group.length}</span></h2>
          <div>{rows.map(row => {
            const { skill: s, name, description, available, scope, hasBody } = row;
            const busy = pending && intent?.id === s.id;
            const example = available && s.triggers.find(phrase => phrase.trim());
            const elsewhere = !!s.onlyIn && s.onlyIn !== workspace;
            const retry = intent?.id === s.id && intent.enabled !== s.enabled && error ? intent : null;
            const scopeId = 'scope-' + encodeURIComponent(s.id);
            return <article data-list-item data-skill-id={s.id} className="skill-row" key={s.id} data-disabled={!available || undefined} aria-busy={busy}>
              <span className="skill-symbol"><Icon name={s.source === 'bundled' ? symbols[s.id] ?? 'skills' : 'skills'} size={22}/></span>
              <h3><button type="button" aria-label={tr('Edit {0}', [name])} disabled={disabled} onClick={() => open({ edit: { skill: s } })}>{name}</button></h3>
              <div className="skill-summary">
                {description && <p>{description}</p>}
                {!hasBody && <span className="skill-warning xs">{tr('No instructions')}</span>}
                {terms.length > 0 && <MatchInfo row={row} terms={terms}/>}
                {example && <details className="skill-example">
                  <summary aria-label={tr('Show example for {0}', [name])}><Icon name="chevron" size={13}/>{tr('Show example')}</summary>
                  <span>{tr('Try a message containing “{0}”.', ['\u2068' + example + '\u2069'])}</span>
                </details>}
              </div>
              <span className={'skill-scope xs' + (elsewhere ? ' skill-warning' : '')} id={scopeId} title={s.onlyIn || undefined}>
                {s.onlyIn && <Icon name="folder" size={14}/>}<span>{scope}</span>
              </span>
              <button type="button" className="st-toggle" role="switch" aria-checked={s.enabled} aria-label={tr('Enable {0}', [name])}
                aria-describedby={scopeId} aria-disabled={disabled} aria-busy={busy} onClick={() => change(s.id, !s.enabled)}/>
              <SkillActions row={row} disabled={disabled} open={open}/>
              {retry && <ErrorNotice message={error} action={tr('Retry')} onRetry={() => change(retry.id, retry.enabled)} onDismiss={() => setError('')}/>}
            </article>;
          })}</div>
        </section>;
      })}
      {list.more(total)}
      {!total && status === 'ready' && <div className="skill-empty">
        {!skills.length && refreshButton}
        {skills.length ? <Empty icon="search" title={tr('No matching skills')} body={tr('Try another search.')} action={<Btn onClick={clear}>{tr('Clear filters')}</Btn>}/>
          : <Empty icon="skills" title={tr('Create your first skill')} body={tr('Give Strata instructions to reuse. Try “Turn meeting notes into decisions, owners and deadlines.”')}
              action={<Btn icon="file" onClick={() => open({ edit: { example: true } })}>{tr('Use this example')}</Btn>}/>}
      </div>}
    </div>
    {modal === 'import' ? <ImportChooser onClose={close} onReview={preview => setModal({ edit: { preview } })}/>
      : modal && ('remove' in modal ? <RemoveSkill row={modal.remove} onClose={close}/>
        : <SkillEditor key={modal.edit.preview?.token} editor={modal.edit} onReview={(preview, scope) => setModal({ edit: { preview, scope } })}
            onClose={close} onAdded={() => { setQuery(''); setFilter('all'); close(); }}/>)}
  </Screen>;
}

function ImportChooser({ onClose, onReview }: { onClose: () => void; onReview: (p: SkillPreview) => void }) {
  const local = pageIsOnThisComputer(window.location.hostname);
  const { run, pending, error, setError, close } = useSkillAction({ writing: false });
  const cancel = () => close(onClose);
  const choose = () => void run(async signal => {
    const preview = await previewFolder(signal);
    if (!signal.aborted && !('cancelled' in preview)) onReview(preview);
  });
  return <Dialog open compact className="settings-editor" title={tr('Import skill')} onClose={cancel}
    actions={<>
      <Btn data-initial-focus={!local || undefined} onClick={cancel}>{local ? tr('Cancel') : tr('Close')}</Btn>
      {local && <Btn data-initial-focus aria-disabled={pending} aria-busy={pending} variant="primary" icon="folder-plus" onClick={choose}>
        {pending ? tr('Loading…') : error ? tr('Choose another folder') : tr('Choose folder')}
      </Btn>}
    </>}>
    <p>{local ? tr('Choose a folder containing SKILL.md.') : tr('Adding a skill opens a folder window on the computer that runs Strata. Open Strata on that computer to add one.')}</p>
    {error && <ErrorNotice message={error} onDismiss={() => setError('')}/>}
  </Dialog>;
}

function RemoveSkill({ row, onClose }: { row: SkillRow; onClose: () => void }) {
  const { skill: target, name, scope } = row;
  const { run, pending, error, setError, close } = useSkillAction();
  const [disabling, setDisabling] = useState(false);
  const cancel = () => close(onClose);
  function confirm(off: boolean) {
    setDisabling(off);
    void run(async () => {
      if (off) await toggleSkill(target.id, false);
      else await deleteSkill(target.id);
      pushToast('success', off ? tr('Off') : tr('Deleted'), name);
      onClose();
    });
  }
  return <Dialog open compact className="settings-editor skill-remove" title={tr("Delete skill?")} onClose={cancel} noClose={pending}
    actions={<>
      <Btn disabled={pending} data-initial-focus onClick={cancel}>{tr('Keep skill')}</Btn>
      {target.enabled && <Btn disabled={pending} onClick={() => confirm(true)}>{pending && disabling ? tr('Saving…') : tr('Turn off')}</Btn>}
      <Btn variant="danger" disabled={pending} onClick={() => confirm(false)}>{pending && !disabling ? tr('Deleting…') : tr('Delete skill')}</Btn>
    </>}>
    <div className="skill-identity"><Icon name="skills" size={22}/><div><strong>{name}</strong><div className="small muted">{scope}</div></div></div>
    <p>{target.source === 'bundled' ? tr('Removing a built-in skill hides it from your library and clears your changes.') : tr('Strata archives the local folder in skills-removed if present and clears your changes.')}</p>
    {error && <ErrorNotice message={error} onDismiss={() => setError('')}/>}
  </Dialog>;
}

function SkillEditor({ editor, onReview, onClose, onAdded }: {
  editor: Editor;
  onReview: (p: SkillPreview, scope: string | null) => void;
  onClose: () => void;
  onAdded: () => void;
}) {
  const { skill, preview, example } = editor;
  const workspaces = useStore(s => s.workspaces);
  const exampleName = tr('Meeting notes');
  const exampleBody = tr('Turn meeting notes into decisions, owners and deadlines. Flag any missing dates.');
  const [initial] = useState(() => {
    const source = skill ?? preview;
    const here = getState().activeWorkspace;
    // A changed file needs fresh approval. Keep the explicit scope, even
    // when it is now unavailable, so it cannot silently widen to everyone.
    const scope = editor.scope !== undefined ? editor.scope : preview && workspaces.some(w => w.id === here) ? here : null;
    const draft = skillDraft(source, scope);
    return example ? { ...draft, name: exampleName, body: exampleBody } : draft;
  });
  const [draft, setDraft] = useState(initial);
  const dirty = (Object.keys(initial) as (keyof Draft)[]).some(k => draft[k] !== initial[k]);
  const [repair, setRepair] = useState<'review' | 'choose'>();
  const { run, pending, error, setError, close } = useSkillAction({ dirty, writing: !repair });
  const [touched, setTouched] = useState<Partial<Record<keyof Draft, true>>>({});
  const { patch, issues, limits } = checkSkill(draft, skill || preview ? initial : undefined, workspaces);
  const first = (['name', 'body', 'onlyIn', 'description', 'triggers'] as const).find(k => issues[k]);
  const ime = useImeKeys();
  const form = useRef<HTMLDivElement>(null);
  const cancel = () => close(onClose);
  const title = preview ? tr('Review imported skill') : skill ? tr('Edit skill') : tr('Create skill');
  const scope = workspaces.find(w => w.id === draft.onlyIn)?.name ?? (draft.onlyIn ? tr('Only in another workspace') : tr('All workspaces'));
  const options = [{ value: '', label: tr('All workspaces') }, ...workspaces.map(w => ({ value: w.id, label: w.name }))];
  useEffect(() => {
    if (error) form.current?.querySelector('.error-notice')?.scrollIntoView({ block: 'nearest' });
  }, [error]);

  function update(change: Partial<Draft>) {
    if (pending) return;
    setDraft(previous => ({ ...previous, ...change }));
    if (!repair) setError('');
  }
  function focusIssue() {
    if (!first) return;
    setTouched({ ...touched, [first]: true });
    const field = form.current?.querySelector<HTMLElement>(first === 'onlyIn' ? '[role="combobox"]' : '#skill-' + first);
    const details = field?.closest('details');
    if (details) details.open = true;
    field?.focus();
  }
  function retryReview() {
    if (!preview || pending) return;
    close(() => void run(async signal => {
      try {
        const result = repair === 'review'
          ? await api.post<SkillPreview>('/api/skills/preview', { path: preview.folder }, signal)
          : await previewFolder(signal);
        if (!signal.aborted && !('cancelled' in result)) onReview(result, draft.onlyIn);
      } catch (e) {
        if (!signal.aborted) setRepair('choose');
        throw e;
      }
    }));
  }
  async function save() {
    if (pending || repair) return;
    if (first) return focusIssue();
    if (skill && !dirty) return onClose();
    await run(async () => {
      if (skill) {
        await editSkill(skill.id, patch);
        pushToast('success', tr('Saved'), draft.name.trim());
        onClose();
        return;
      }
      let result: Added;
      try {
        result = preview
          ? await api.post<Added>('/api/skills/add', { token: preview.token, ...patch, onlyIn: draft.onlyIn, enabled: draft.enabled })
          : await api.post<Added>('/api/skills', patch);
      } catch (e) {
        if (preview && e instanceof ApiError && e.status === 409) {
          const code = (e.body as { code?: string })?.code;
          setRepair(code === 'skill-review-required' ? 'review' : 'choose');
        }
        throw e;
      }
      // A committed folder must never be copied twice. A failed rescan is
      // recoverable from the library's retry action, separate from import.
      if (!result?.id || typeof result.id !== 'string') {
        throw new Error(tr('Strata couldn’t confirm the change. Check whether it was saved before trying again.'));
      }
      if (Array.isArray(result.skills) && result.skills.some(s => s?.id === result.id)) {
        // A malformed inventory is a read error after a successful write.
        // Fall back to the library's refresh and leave the import form.
        await setSkills(result.skills).catch(() => loadSkills());
      } else await loadSkills();
      const saved = getState().skills.find(s => s.id === result.id);
      pushToast('success', preview ? tr('Added') : tr('Saved'), saved?.name ?? draft.name.trim());
      onAdded();
    });
  }

  function field(key: 'name' | 'body' | 'description' | 'triggers', label: string, placeholder?: string) {
    const issue = issues[key];
    const max = key !== 'triggers' ? limits[key] : undefined;
    const invalid = issue === 'missing' ? !!touched[key] : !!issue;
    const help = key === 'body' ? tr('Strata can use these instructions when a message matches.')
      : key === 'triggers' ? tr('Separate phrases with commas.') : '';
    const reason = typeof issue === 'number' ? tr('Use up to {0} characters.', [issue])
      : issue === 'triggers' ? tr('Use up to 32 trigger phrases, at most 160 characters each.')
      : key === 'name' ? tr('Name is required.') : tr('Instructions are required.');
    const props = {
      id: 'skill-' + key, className: 'st-input', readOnly: pending, value: draft[key], placeholder,
      'aria-invalid': invalid, 'aria-describedby': help || invalid ? 'help-' + key : undefined,
      required: key === 'name' || key === 'body',
      onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => update({ [key]: e.target.value }),
      onBlur: () => { if (draft[key] && !touched[key]) setTouched({ ...touched, [key]: true }); },
    };
    return <div className="skill-field">
      <label htmlFor={props.id}>{label}</label>
      {max && draft[key].length >= max * .9 && <span className="xs muted num">{draft[key].length} / {max}</span>}
      {key === 'name' ? <input {...props} data-initial-focus/> : <textarea {...props} rows={key === 'body' ? 5 : 2}/>}
      {(help || invalid) && <small className={invalid ? 'skill-invalid' : 'muted'} id={'help-' + key}>{invalid ? reason : help}</small>}
    </div>;
  }
  const action = preview ? tr('Import skill') : skill ? tr('Save changes') : tr('Save skill');
  return <div {...ime.events} onKeyDown={e => {
    if (e.defaultPrevented || ime.owns(e)) return;
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      if (!e.repeat) void save();
    }
  }}>
    <Dialog open className="settings-editor skill-editor" title={title} onClose={cancel} noClose={pending && !repair}
      actions={<>
        <span className="skill-foot xs muted" role="status"><bdi>{scope}</bdi> · {draft.enabled ? tr('Enabled') : tr('Off')}</span>
        <Btn disabled={pending && !repair} onClick={cancel}>{tr('Cancel')}</Btn>
        {repair ? <Btn aria-disabled={pending} aria-busy={pending} variant="primary" onClick={retryReview}>{pending ? tr('Loading…') : repair === 'review' ? tr('Review again') : tr('Choose another folder')}</Btn>
          : <Btn disabled={pending || !!first} variant="primary" onClick={() => void save()} title={action + ' (⌘/Ctrl + Enter)'} aria-keyshortcuts="Meta+Enter Control+Enter">
            {pending ? tr('Saving…') : error ? tr('Retry save') : action}
          </Btn>}
      </>}>
      <div className="skill-form" ref={form} aria-busy={pending}>
        {preview && <>
          <div className="skill-identity skill-warning small"><Icon name="folder"/><bdi>{preview.folder}/SKILL.md</bdi></div>
          <p className="small muted">{tr('Review the instructions before copying this folder to your library.')}</p>
        </>}
        {field('name', tr('Name'), exampleName)}
        {field('body', tr('Instructions'), exampleBody)}
        <div className="skill-access">
          <div className="skill-field">
            <span>{tr('Available in')}</span>
            <Select ariaLabel={tr('Skill workspace scope')} value={draft.onlyIn ?? ''} disabled={pending} translateLabels={false}
              options={issues.onlyIn && draft.onlyIn ? [...options, { value: draft.onlyIn, label: scope, disabled: true }] : options}
              onChange={v => update({ onlyIn: v || null })}/>
          </div>
          <label>{tr('Enabled')}<button type="button" className="st-toggle" role="switch" aria-label={tr('Skill enabled')}
            aria-checked={draft.enabled} disabled={pending} onClick={() => update({ enabled: !draft.enabled })}/></label>
          {issues.onlyIn && <small className="skill-invalid">{tr('Choose an available workspace.')}</small>}
        </div>
        <details className="skill-more" open={!!skill}>
          <summary><Icon name="chevron" size={14}/>{tr('Description and trigger phrases')}</summary>
          {field('description', tr('Description'))}
          {field('triggers', tr('Trigger phrases'), tr('review this, check my code'))}
        </details>
        {skill && <details className="skill-more">
          <summary><Icon name="chevron" size={14}/>{tr('Details')}</summary>
          <p className="small muted">{tr('Skill ID')} · <bdi>{skill.id}</bdi></p>
          {skill.onlyIn && <p className="small muted">{tr('Available in')} · <bdi>{skill.onlyIn}</bdi></p>}
          <p className="small muted">{tr('Changes are saved in Strata. The original skill file stays intact.')}</p>
          {skill.source === 'workspace' && <><h3 className="small">{tr('Original instructions')}</h3><pre tabIndex={0}>{skill.originalBody ?? initial.body}</pre></>}
        </details>}
        {first && <button type="button" className="skill-fix xs" onClick={focusIssue}>
          {issues[first] === 'missing' ? tr('Add a name and instructions to save.') : tr('Go to first error')}
        </button>}
        {error && <ErrorNotice message={error} onDismiss={() => setError('')}/>}
      </div>
    </Dialog>
  </div>;
}
