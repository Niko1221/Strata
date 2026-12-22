import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Screen } from './layout';
import { Btn, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { useStore } from '../lib/store';
import { offersExternalBackends } from '../lib/strata-engine-backend';
import { parseLocation } from '../lib/router';
import { isNativeJobBusy, nativeAction, useNative, type NativeJob } from '../lib/native';
import { nativeCatalogModels, catalogVersionLabel } from '../lib/native-catalog';
import { sizeGb } from '../lib/format';
import { NativeProgress } from './NativeModels';
import { ownFilesVision } from '../lib/own-files-vision';
import { UseModelFiles } from './UseModelFiles';

import { cleanDisplayName, customTarget, suggestedDisplayName } from '../lib/custom-models';
import { useImeKeys } from '../lib/ime-keys';

/** `custom`: the files are not a build Strata publishes (a fine-tune, a merge, another maker's quantization) but have the layout of a model its engines run: they are used in place under a name the person chooses. */
interface Preview { path: string; preview: { model_dir?: string; file_kind?: 'gguf' | 'strata'; plain_issues?: string[]; already_set_up?: { data_dir?: string | null; pack?: string | null } | null; file_count: number; total_bytes: number; file_set_status: string; issues: string[]; messages?: string[]; projectors?: { name: string; status: string; pinned: boolean; plain: string }[]; reads_pictures?: boolean; candidate_selection: { family: string; model: string; custom?: boolean; launch_only?: boolean; suggested_label?: string; family_title?: string; base_family?: string; base_model?: string } | null; local_runtime?: string | null } }

/** The model families Strata's own engines run, in the words of the unsupported-variant message. */
export const SUPPORTED_FAMILIES_TEXT = 'Choose a supported .strata or .gguf model, such as Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, HY-4 Flash or Inkling-2-Mini. Q38 Dense also supports compatible 9B and 27B GGUF files with PQ2_0 or PTQ1_0 weights.';

/** The words for why a folder of model files cannot be used: a sentence and what to do, the checker's own codes under Details. */
export function problem(issues: string[], allowExternal = true): { message: string; next: string } {
    const has = (re: RegExp) => issues.some(i => re.test(i));
    if (has(/multiple_model_groups/))
        return { message: 'This folder holds more than one model.', next: 'Type the full path of the .gguf file of the one you want, or choose the folder of that model.' };
    if (has(/incomplete_or_invalid_shard_set/))
        return { message: 'Some parts of this model are missing.', next: 'Put every part of one model (all the -0000N-of-0000M files) in one folder, then check again.' };
    if (!allowExternal && has(/unsupported_architecture|unsupported_or_missing_architecture|unrecognized_or_unsupported_model_variant|expert_quantization/))
        return { message: 'Strata can’t run these files with its native engine.', next: SUPPORTED_FAMILIES_TEXT };
    if (has(/unsupported_architecture|unsupported_or_missing_architecture/))
        return { message: 'This model type isn’t supported by the Strata engine.', next: 'Try the local llama-server backend below. Its compatibility is checked when the model loads.' };
    if (has(/unrecognized_or_unsupported_model_variant|expert_quantization/))
        return { message: 'Strata can’t run these files with its native engine.', next: 'Try the local llama-server backend below, or choose a model supported by the Strata engine.' };
    if (has(/tokenizer/))
        return { message: 'This model tokenizer could not be checked.', next: 'Choose a complete model GGUF file with its tokenizer.' };
    return { message: 'These files could not be checked.', next: 'Check that the folder holds complete GGUF files, then try again. The file named under Details says what is wrong with it.' };
}

/** "Use local model files": choose the folder of a model you already have, or one .strata or .gguf file, Strata checks it, and prepares and loads it without copying
 *  or downloading the model files. The same page layout and cards as the optimized models page. */
function CustomLocalModel({ onBack, onAlternative, initialPath = '' }: { onBack: () => void; initialPath?: string; onAlternative: (path: string, backend?: string) => void }) {
    const native = useNative();
    const [typed, setTyped] = useState(initialPath), [checked, setChecked] = useState<Preview | null>(null), [pending, setPending] = useState(false), [error, setError] = useState(''), [jobId, setJobId] = useState('');
    const job = native?.jobs.find(j => j.id === jobId);
    const active = native?.jobs.find(isNativeJobBusy);
    const checking = useRef(false);
    const ime = useImeKeys();
    const selection = checked?.preview.candidate_selection;
    const dense = selection?.family === 'qwen38_dense';
    const allowExternal = useStore(s => offersExternalBackends(s.engine));
    const [denseContext,setDenseContext] = useState(''), [denseLanguage,setDenseLanguage] = useState(''), [denseKv,setDenseKv] = useState('');
    const [label, setLabel] = useState('');
    const isCustom = !dense && selection?.custom === true;
    const usable = !!checked && checked.preview.file_set_status === 'plausible' && !!selection;
    /* Hy4-Flash GGUF files (NVIDIA builds): the checker accepts them but this release starts them from the terminal only (`strata launch`, the line is in the checker's messages), so there is no Prepare and load here. */
    const launchOnly = selection?.launch_only === true;
    const version = selection ? nativeCatalogModels(native?.catalog?.families ?? []).flatMap(f => f.sizes).find(s => s.sourceFamily === selection.family && s.model === selection.model) : undefined;
    const family = selection ? nativeCatalogModels(native?.catalog?.families ?? []).find(f => f.sizes.some(s => s.sourceFamily === selection.family && s.model === selection.model)) : undefined;
    async function check(path: string) {
        if (checking.current || pending) return;
        checking.current = true;
        setPending(true);
        setError('');
        setChecked(null);
        setDenseContext(''); setDenseLanguage(''); setDenseKv('');
        // Only detach this preview's outcome; global active jobs and diagnostics stay intact.
        setJobId('');
        try {
            const result = await api.post<Preview & { cancelled?: boolean }>('/api/native/local/preview', { path });
            if (!result.cancelled) {
                setChecked(result);
                setTyped(result.path);
                setLabel(suggestedDisplayName(result.preview.candidate_selection?.suggested_label, result.path));
            }
        }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { checking.current = false; setPending(false); }
    }
    /* The first-run page hands over the folder the person chose (#3507): it is checked at once, as if they had pressed Check files. */
    useEffect(() => { const path = initialPath || parseLocation(window.location.hash).query.get('path'); if (path) { setTyped(path); void check(path); } }, []);
    /* Files that sit in a Strata data folder (<data>/models/<tag>) with their prepared model data beside them: that folder is used as the data
     * folder, so the prepared data is not made a second time. A folder the installer would not accept as a data folder is not passed. */
    const ownDataFolder = (() => { const d = checked?.preview.already_set_up?.pack ? checked.preview.already_set_up.data_dir : null; return d && /strata/i.test(d.split(/[\\/]/).filter(Boolean).pop() ?? '') ? d : null; })();
    async function prepare() {
        if (!usable || !selection || !checked || launchOnly)
            return;
        setPending(true);
        setError('');
        try {
            if(dense){
                const result=await nativeAction<NativeJob>('operations',{kind:'install',args:{family:'qwen38_dense',model:'local',gguf_dir:checked.path,...(denseContext?{context:Number(denseContext)}:{}),...(denseKv?{kv:denseKv}:{}),values:denseLanguage?{output_language:denseLanguage}:{},loadAfter:true}});
                setJobId(result.id);return;
            }
            const isInkling = selection.family === 'inkling-2-mini';
            const isGlimmer = selection.family === 'glimmer';
            const isUniversal = selection.family === 'universal';
            // A custom build is used from the very file that was picked (the folder can hold the official files too); it is saved under the name the person chose, never over the official build of the same size.
            const localTarget = isCustom ? customTarget(checked.path, checked.preview.model_dir, true) : (isInkling || isGlimmer || isUniversal) && /\.(gguf|strata)$/i.test(checked.path) ? checked.path : (checked.preview.model_dir ?? checked.path);
            const customName = isCustom ? cleanDisplayName(label) : '';
            if (isCustom && !customName)
                throw new Error('Give this model a name.');
            const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: { family: selection.family, model: selection.model, gguf_dir: localTarget, ...(isCustom ? { custom_label: customName, drafting: 'auto' } : {}), ...(ownDataFolder && !isCustom ? { data_dir: ownDataFolder } : {}), context: isInkling ? 32768 : isGlimmer ? 131072 : isUniversal ? 8192 : (native?.catalog?.recommendation?.context ?? 32768), vision: ownFilesVision(checked.preview.projectors, native?.visionReader, native?.installed?.models, selection.family), ...(!isGlimmer && !isUniversal && version && native?.servingPolicies?.[version.id]?.ordinaryKv.includes('int8') ? { kv: 'int8' } : {}), loadAfter: true } });
            setJobId(result.id);
        }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }
    const found = checked ? problem(checked.preview.issues, allowExternal) : null;
    const hint = allowExternal && !dense ? checked?.preview.local_runtime : null;
    const strataEngine = hint === 'PrismML' || hint === 'TurboQuant' ? hint : null;
    const alternative = allowExternal && !!checked && !usable && !strataEngine && checked.preview.issues.some(i => /unsupported_architecture|unsupported_or_missing_architecture|unrecognized_or_unsupported_model_variant|expert_quantization/.test(i));
    return <Screen plainHeader title={tr("Models")} actions={<Btn onClick={onBack}>{tr("Back")}</Btn>}>
  <div className="native-model-layout">
   <div className="stack stack--lg">
    <section className="st-card native-choice"><h2 className="h3">{tr("Use local model files (.strata or .gguf)…")}</h2>
     <p className="small muted">{tr("Already have a supported model on this computer, such as a compatible fine-tune or quantization? Choose the folder that holds its files, or one of its .strata or .gguf files. Strata checks them, prepares the model and loads it. Nothing is copied or downloaded, and your files are never changed.")}</p>
     <label className="input-field"><span>{tr("Folder with the model files, or one .strata or .gguf file")}</span><input className="st-input" value={typed} placeholder={tr("Full path to the folder or the file")} spellCheck={false} onChange={e => setTyped(e.target.value)} {...ime.events} onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter' && typed.trim()) void check(typed); }}/></label>
     <div className="native-settings-actions"><Btn icon="folder" disabled={pending} onClick={() => void check('')}>{tr("Choose folder")}</Btn><Btn disabled={pending || !typed.trim()} onClick={() => void check(typed)}>{tr(pending && !jobId ? 'Checking…' : 'Check files')}</Btn></div>
    </section>
    {tr(checked ? <section className="st-card native-choice">{tr(usable ? <>
      <h2 className="h3">{tr(dense ? 'Strata · Q38 Dense' : selection?.family_title ?? family?.title ?? 'Model found')}{tr(isCustom ? <> <span className="version-tag">{tr("Custom")}</span></> : null)}</h2>
      <p><strong>{tr(isCustom ? 'Custom build' : version ? catalogVersionLabel(version) : selection?.model ?? '')}</strong> · {tr(isCustom ? (version ? `${tr('Closest build:')} ${catalogVersionLabel(version)}` : selection?.model ?? '') : selection?.model ?? '')}</p>
      {tr(isCustom ? <label className="input-field local-model-name"><span>{tr("Display name")}</span><input className="st-input" aria-label={tr("Display name")} value={label} maxLength={80} spellCheck={false} disabled={pending || !!active} onChange={e => setLabel(e.target.value)}/><small className="muted">{tr("This is how the model is listed in Strata. Your files stay where they are.")}</small></label> : null)}
      <p className="small muted">{tr("{0} files · {1}", [checked.preview.file_count, sizeGb(checked.preview.total_bytes / 1024 ** 3)])}</p>
      {tr(checked.preview.messages?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {dense ? <div className="stack">
       <label>{tr('Context')}<select aria-label={tr('Context')} className="st-input" value={denseContext} onChange={e=>setDenseContext(e.target.value)}><option value="">Keep saved choice (new model: 4,096)</option>{[4096,8192,32768,65536,98304,131072].map(n=><option key={n} value={n}>{n.toLocaleString()} tokens</option>)}</select></label>
       <label>{tr('Output language')}<select aria-label={tr('Output language')} className="st-input" value={denseLanguage} onChange={e=>setDenseLanguage(e.target.value)}><option value="">Keep saved choice (new model: 日本語)</option><option value="ja">日本語</option><option value="model-default">Model default</option></select></label>
       <label>{tr('Conversation memory')}<select aria-label={tr('Conversation memory')} className="st-input" value={denseKv} onChange={e=>setDenseKv(e.target.value)}><option value="">Keep saved choice (new model: auto)</option>{['auto','f16','k8v4','spin8_k8v4','f16_turbo2','f16_turbo3','f16_turbo4'].map(k=><option key={k} value={k}>{k==='spin8_k8v4'?'Spin8 K8V4':k}</option>)}</select></label>
       <p className="small muted">98,304 / 131,072-token full-input quality and five-minute first response remain unqualified. Native admission keeps the selected context or reports failure. MTP and native private KV persistence are unavailable.</p>
      </div> : null}
      {!launchOnly && <div className="native-model-actions"><Btn variant="primary" icon="models" disabled={pending || !!active || (isCustom && !cleanDisplayName(label))} onClick={() => void prepare()}>{tr(pending ? 'Checking…' : 'Prepare and load')}</Btn>{tr(allowExternal && selection?.family === 'qwen36' ? <>
          <Btn disabled={pending || !!active} onClick={() => onAlternative(checked!.path, 'PrismML')}>{tr("Try with llama-server")}</Btn>
          {checked?.preview.file_kind === 'gguf' && <Btn disabled={pending || !!active} onClick={() => onAlternative(checked.path, 'BasinKV')}>{tr("Try with BasinKV")}</Btn>}
      </> : null)}</div>}
     </> : strataEngine ? <>
      <h2 className="h3">{tr("Ready for Strata")}</h2>
      <p className="small muted">{tr("These files use {0}. Strata starts them with its bundled {0} engine — same Models screen, same chat, tools and web search. No separate pack preparation.", [strataEngine])}</p>
      <p className="small muted">{tr("{0} files · {1}", [checked.preview.file_count, sizeGb(checked.preview.total_bytes / 1024 ** 3)])}</p>
      {tr(checked.preview.messages?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      <div className="native-model-actions"><Btn variant="primary" icon="models" disabled={pending || !!active} onClick={() => onAlternative(checked!.path, strataEngine)}>{tr("Load with Strata")}</Btn></div>
     </> : <>
      <h2 className="h3">{tr(found!.message)}</h2>
      <p className="small muted">{tr(found!.next)}</p>
      {tr(alternative ? <Btn icon="models" onClick={() => onAlternative(checked!.path)}>{tr("Try with llama-server")}</Btn> : null)}
      {tr(checked.preview.plain_issues?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {tr(checked.preview.messages?.filter(m => allowExternal || !m.startsWith('These model files run on Strata’s PrismML engine')).map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {tr(checked.preview.issues.length ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{checked.preview.issues.join(String.fromCharCode(10))}</pre></details> : null)}
     </>)}</section> : null)}
    {tr(active ? <NativeProgress job={active}/> : job?.state === 'error' ? <ErrorNotice message={job.error ?? job.summary} detail={job.details}/> : job?.state === 'done' ? <p className="small" role="status"><Icon name="check" size={15}/> {tr(job.summary)}</p> : null)}
    {tr(error ? <ErrorNotice message={error}/> : null)}
   </div>
   <aside className="stack stack--lg"><section className="st-card"><h2 className="h4">{tr("This computer")}</h2><p>{tr(native?.hardware?.ram_gb || '—')}{tr(" GB RAM")}</p>{tr(native?.hardware?.gpus.length ? native.hardware.gpus.map(g => <p className="small" key={g.index}>{tr(g.name)} · {tr(g.vram_gb)}{tr(" GB")}</p>) : null)}</section></aside>
  </div>
 </Screen>;
}

/** "Use model files I have" (the picker: Control scans by content) and, from it, "Use as my own build" for files Strata has no published build of (the page above). */
export function NativeLocalModel({ onBack, onAlternative }: { onBack: () => void; onAlternative: (path: string, backend?: string) => void }) {
    const native = useNative();
    const [custom, setCustom] = useState<string | null>(null);
    if (custom !== null)
        return <CustomLocalModel onAlternative={onAlternative} onBack={() => setCustom(null)} initialPath={custom}/>;
    const initial = parseLocation(window.location.hash).query.get('path') ?? '';
    return <Screen plainHeader title={tr("Models")} actions={<Btn onClick={onBack}>{tr("Back")}</Btn>}>
  <div className="native-model-layout">
   <UseModelFiles onBack={onBack} onCustom={setCustom} initialPath={initial}/>
   <aside className="stack stack--lg"><section className="st-card"><h2 className="h4">{tr("This computer")}</h2><p>{tr(native?.hardware?.ram_gb || '—')}{tr(" GB RAM")}</p>{tr(native?.hardware?.gpus.length ? native.hardware.gpus.map(g => <p className="small" key={g.index}>{tr(g.name)} · {tr(g.vram_gb)}{tr(" GB")}</p>) : null)}</section></aside>
  </div>
 </Screen>;
}
