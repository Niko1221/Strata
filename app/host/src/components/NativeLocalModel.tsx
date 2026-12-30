import { tr } from '../lib/i18n';
import { useMemo, useState } from 'react';
import { Screen } from './layout';
import { Btn, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';
import { navigate } from '../lib/router';
import { useNative } from '../lib/native';
import { ManagedVersions } from './ModelLibrary';
import { NativeDeleteDialog } from './NativeDelete';
import { useModelImport } from './ModelImportCheck';
import { runCards, sharesMemory } from '../lib/native-fit';
import { gpuUnavailable } from '../lib/model-pick';
import '../styles/model-import.css';
import { nativeCatalogModels, catalogVersionLabel } from '../lib/native-catalog';
import { sizeGb } from '../lib/format';
import { NativeProgress } from './NativeProgress';
import { ownFilesVision } from '../lib/own-files-vision';
import { UseModelFiles } from './UseModelFiles';

import { cleanDisplayName, customTarget, suggestedDisplayName } from '../lib/custom-models';

/** `custom`: the files are not a build Strata publishes (a fine-tune, a merge, another maker's quantization) but have the layout of a model its engines run: they are used in place under a name the person chooses. */
interface Preview { path: string; preview: { files?: {name:string; bytes:number}[]; model_dir?: string; setup_path?: string; file_kind?: 'gguf' | 'strata'; plain_issues?: string[]; already_set_up?: { data_dir?: string | null; pack?: string | null } | null; file_count: number; total_bytes: number; file_set_status: string; issues: string[]; messages?: string[]; projectors?: { name: string; status: string; pinned: boolean; plain: string }[]; reads_pictures?: boolean; candidate_selection: { family: string; model: string; custom?: boolean; launch_only?: boolean; suggested_label?: string; family_title?: string; base_family?: string; base_model?: string } | null } }

/** The model families Strata's own engines run, in the words of the unsupported-variant message. */
export const SUPPORTED_FAMILIES_TEXT = 'Choose compatible .strata or .gguf files for Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Ornith, Qwen4, HY-4 Flash, Inkling-2-Mini, Ling-3.2-Air or NemoChonk.';

/** The words for why a folder of model files cannot be used: a sentence and what to do, the checker's own codes under Details. */
export function problem(issues: string[]): { message: string; next: string } {
    const has = (re: RegExp) => issues.some(i => re.test(i));
    if (has(/multiple_model_groups/))
        return { message: 'This folder holds more than one model.', next: 'Type the full path of the .gguf file of the one you want, or choose the folder of that model.' };
    if (has(/incomplete_or_invalid_shard_set/))
        return { message: 'Some parts of this model are missing.', next: 'Put every part of one model (all the -0000N-of-0000M files) in one folder, then check again.' };
    if (has(/unsupported_architecture|unsupported_or_missing_architecture/))
        return { message: 'This model type isn’t supported by the Strata engine.', next: 'Add it as a Custom model API instead: start it with llama-server, then open Settings > Models > Add model provider > Custom model API.' };
    if (has(/unrecognized_or_unsupported_model_variant|expert_quantization|tokenizer/))
        return { message: 'Strata can’t run these files yet.', next: SUPPORTED_FAMILIES_TEXT };
    return { message: 'These files could not be checked.', next: 'Check that the folder holds complete .strata or .gguf files, then try again. The file named under Details says what is wrong with it.' };
}

async function readPreview(path: string) {
    const result = await api.post<Preview & { cancelled?: boolean }>('/api/native/local/preview', { path });
    return result.cancelled ? null : result;
}

function previewIdentity({preview: p}: Preview) {
    return JSON.stringify([p.model_dir, p.setup_path, p.already_set_up, p.candidate_selection, p.file_set_status,
        p.file_kind, p.files, p.file_count, p.total_bytes, p.projectors]);
}

export function CustomLocalModel({ initialPath = '', relink = '' }: { initialPath?: string; relink?: string }) {
    const ime = useImeKeys(), [label, setLabel] = useState('');
    const [copy,setCopy] = useState(false);
    const { native, checked, copied, check, error, setError, busy, pending, job, active, install, picker, confirmation, reason } =
        useModelImport(initialPath, readPreview, previewIdentity, result => {
            setCopy(false);
            setLabel(result ? suggestedDisplayName(result.preview.candidate_selection?.suggested_label, result.path) : '');
        });
    const saved = native?.installed?.models.find(row => row.model === relink && row.canRelink);
    const selection = checked?.preview.candidate_selection;
    const isCustom = selection?.custom === true;
    const identified = isCustom && !!checked?.preview.files?.length;
    const usable = !!checked && checked.preview.file_set_status === 'plausible' && !!selection;
    /* Hy4-Flash GGUF files (NVIDIA builds): the checker accepts them but this release starts them from the terminal only (`strata launch`, the line is in the checker's messages), so there is no Prepare and load here. */
    const launchOnly = selection?.launch_only === true;
    const family = native?.catalog?.families.find(f => f.family === selection?.family);
    const version = selection && family && nativeCatalogModels([family]).flatMap(f => f.sizes).find(s => s.model === selection.model);
    const unavailable = relink && (!saved?.readiness || saved.readiness.action !== 'locate') ? 'Check this build in My models.'
        : relink && checked && (!identified || selection?.family !== saved?.base_family || selection?.model !== saved?.base_model)
            ? 'Choose files for the same custom build.' : selection && reason(selection);
    /* Files that sit in a Strata data folder (<data>/models/<tag>) with their prepared model data beside them: that folder is used as the data
     * folder, so the prepared data is not made a second time. A folder the installer would not accept as a data folder is not passed. */
    const ownDataFolder = (() => { const d = checked?.preview.already_set_up?.pack ? checked.preview.already_set_up.data_dir : null; return d && /strata/i.test(d.split(/[\\/]/).filter(Boolean).pop() ?? '') ? d : null; })();
    function prepare() {
        if (!usable || !selection || !checked || launchOnly)
            return;
        if (busy || unavailable) return;
        const isInkling = selection.family === 'inkling-2-mini';
        const localTarget = checked.preview.setup_path ?? (isCustom ? customTarget(checked.path, checked.preview.model_dir, true) : isInkling && /\.(gguf|strata)$/i.test(checked.path) ? checked.path : (checked.preview.model_dir ?? checked.path));
        if (relink && saved?.readiness && identified) {
            install({family:selection.family, model:selection.model, gguf_dir:localTarget, ownFiles:'relink',
                relinkId:saved.model, expectedRevision:saved.readiness.revision, custom_label:saved.display_name});
            return;
        }
        if (copy && identified) {
            install({family:selection.family, model:selection.model, gguf_dir:localTarget, ownFiles:'copy'});
            return;
        }
        const customName = isCustom ? cleanDisplayName(label) : '';
        if (isCustom && !customName) { setError(tr('Give this model a name.')); return; }
        install({ family: selection.family, model: selection.model, gguf_dir: localTarget,
            ...(identified ? {ownFiles:'link'} : {}),
            ...(isCustom ? { custom_label: customName, drafting: 'auto' } : {}),
            ...(ownDataFolder && !isCustom ? { data_dir: ownDataFolder } : {}),
            context: isInkling ? 32768 : (native?.catalog?.recommendation?.context ?? 32768),
            vision: ownFilesVision(checked.preview.projectors, native?.visionReader, native?.installed?.models, selection.family) });
    }
    const found = checked ? problem(checked.preview.issues) : null;
    return <div className="stack stack--lg">
    <section className="st-card native-choice">
     <h2 className="h3">{tr("Use local model files (.strata or .gguf)…")}</h2>
     {relink && <p>{tr('Locate files for {0}', [saved?.display_name || relink])}</p>}
     {picker(true)}
    </section>
    {error && <ErrorNotice message={error}/>}
    {tr(checked ? <section className="st-card native-choice">{tr(usable ? <>
      <h2 className="h3" role="status">{tr(selection?.family_title ?? family?.title ?? 'Model found')}{tr(isCustom ? <> <span className="version-tag">{tr("Custom")}</span></> : null)}</h2>
      <p><strong>{tr(isCustom ? 'Custom build' : version ? catalogVersionLabel(version) : selection?.model ?? '')}</strong> · {tr(isCustom ? (version ? `${tr('Closest build:')} ${catalogVersionLabel(version)}` : selection?.model ?? '') : selection?.model ?? '')}</p>
      {tr(isCustom && !relink && !copy ? <label className="input-field local-model-name"><span>{tr("Display name")}</span><input className="st-input" aria-label={tr("Display name")} value={label} maxLength={80} spellCheck={false} disabled={busy} onChange={e => setLabel(e.target.value)}
        {...ime.events} onKeyDown={e => {
            if (ime.owns(e) || e.key !== 'Enter') return;
            e.preventDefault();
            if (!e.repeat) prepare();
        }}/><small className="muted">{tr("This is how the model is listed in Strata. Your files stay where they are.")}</small></label> : null)}
      {identified && !relink && !copied && <label className="check-row small">
          <input type="checkbox" checked={copy} disabled={busy} onChange={e => setCopy(e.target.checked)}/>
          <span>{tr('Copy into my models folder')} · {tr('Keep originals')}</span>
      </label>}
      <p className="small muted">{[selection?.family_title || selection?.family, selection?.model, checked.preview.file_kind?.toUpperCase()].filter(Boolean).join(' · ')}</p>
      {isCustom && <p className="small muted">{tr('Custom build. Its file structure matches a supported model. The publisher has not been verified.')}</p>}
      <p className="small muted">{tr("{0} files · {1}", [checked.preview.file_count, sizeGb(checked.preview.total_bytes / 1e9)])}</p>
      {tr(checked.preview.messages?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {unavailable && !launchOnly && <p className="small" role="status">{tr(unavailable)}</p>}
      {tr(launchOnly ? null : <div className="native-model-actions"><Btn variant="primary" icon="models" disabled={busy || !!unavailable || (isCustom && !relink && !copy && !cleanDisplayName(label))} onClick={() => copied ? void check(copied) : prepare()}>{tr(pending ? 'Checking…' : copied ? 'Check copied files' : copy ? 'Review copy' : 'Review files')}</Btn></div>)}
     </> : <>
      <h2 className="h3">{tr(found!.message)}</h2>
      <p className="small muted">{tr(found!.next)}</p>
      {tr(checked.preview.plain_issues?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {tr(checked.preview.messages?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {tr(checked.preview.issues.length ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{checked.preview.issues.join(String.fromCharCode(10))}</pre></details> : null)}
     </>)}</section> : null)}
    {tr(active ? <NativeProgress job={active}/> : job?.state === 'error' ? <ErrorNotice message={job.error ?? job.summary} detail={job.details}/> : job?.state === 'done' ? <p className="small" role="status"><Icon name="check" size={15}/> {tr(job.summary)}</p> : null)}
    {copied && <p className="small model-confirm-folder"><bdi>{copied}</bdi></p>}
    {confirmation}
   </div>;
}

function Computer() {
    const native = useNative();
    const hw = native?.hardware, cards = runCards(hw?.gpus, hw?.engine_vendor);
    const problem = gpuUnavailable(native);
    return <aside><section className="st-card model-import-hardware">
        <h2 className="h4"><Icon name="computer" size={17}/>{tr('This computer')}</h2>
        {!!hw?.ram_gb && <p>{tr('{0} RAM', [sizeGb(hw.ram_gb)])}</p>}
        {cards.map(g => <p className="small" key={`${g.vendor}:${g.index}`}>
            {g.name} · {sharesMemory(g) ? tr('Shared memory') : g.vram_gb > 0 ? sizeGb(g.vram_gb) : tr('Unknown')}
        </p>)}
        {problem && <p className="small muted" role="status">{tr(problem)}</p>}
    </section></aside>;
}

function ImportedBuilds() {
    const native = useNative(), [deleting, setDeleting] = useState('');
    const rows = useMemo(() => native?.installed?.models.filter(m => m.custom && !m.retired) ?? [], [native?.installed]);
    const families = useMemo(() => nativeCatalogModels(native?.catalog?.families ?? [], rows), [native?.catalog, rows]);
    if (!native?.installed || !rows.length) return null;
    return <section className="st-card">
        <h2 className="h4">{tr('Manage models')}</h2>
        <ManagedVersions native={{ ...native, installed: { ...native.installed, models: rows } }} families={families}
            busy={!!native.error || native.jobs.some(j => j.state === 'running')}
            onUse={v => navigate('models', v.id)} onDelete={setDeleting}/>
        {deleting && <NativeDeleteDialog id={deleting} onClose={() => setDeleting('')}/>}
    </section>;
}

/** Import opens a scan directly, while Other local models manages custom builds and adds new ones. */
export function NativeLocalModel({ onBack, manage = false, initialPath = '', relink = '' }: {
    onBack: () => void; manage?: boolean; initialPath?: string; relink?: string;
}) {
    const [custom, setCustom] = useState<string | null>(null);
    const [path, setPath] = useState(initialPath);
    return <Screen plainHeader title={tr(manage ? 'Other local models' : relink ? 'Locate files' : 'Import model')}
        back={{ label: tr('Back'), onClick: custom !== null ? () => setCustom(null) : onBack }}
        actions={manage && <Btn icon="folder-plus" onClick={() => navigate('models', 'local-import')}>{tr('Import model')}</Btn>}>
        <div className="native-model-layout model-import">
            {manage ? <div className="stack stack--lg"><CustomLocalModel/><ImportedBuilds/></div>
                : relink ? <CustomLocalModel relink={relink}/>
                : custom !== null ? <CustomLocalModel initialPath={custom}/>
                : <UseModelFiles onCustom={value => { setPath(value); setCustom(value); }} initialPath={path}/>}
            <Computer/>
        </div>
    </Screen>;
}
