import { DecimalInput } from './DecimalInput';
import { tr } from '../lib/i18n';
import {nativeSettingsResponse,nativeSettingsValues} from '../lib/native-settings-response';
import { describeChange, type TunedChange } from '../lib/tune-values';
import { useEffect, useState } from 'react';
import { api } from '../lib/client';
import { refreshNative, useNative, type NativeField } from '../lib/native';
import { Btn, ErrorNotice, Icon, Select } from './ui';
import { draftingChoices } from '../lib/drafting';
import { NativeMcpEditor } from './NativeMcpEditor';
import { choiceOptions, choiceValue, isNumberChoice, withChoice } from '../lib/speed-choice';
import { HY4_FAMILY, HY4_PARALLEL_CHOICES, INKLING_FAMILY, LING_FAMILY, NEMOCHONK_FAMILY, GLIMMER_FAMILY, DSV41_FAMILY, nativeCatalogModels } from '../lib/native-catalog';
import { GLIMMER_EFFORT_CHOICES, GLIMMER_PARALLEL_CHOICES } from '../lib/glimmer-catalog';
import { DSV41_EFFORT_CHOICES, DSV41_PARALLEL_CHOICES } from '../lib/dsv41-catalog';
import { QWEN4_FAMILY, QWEN4_EFFORT_CHOICES, QWEN4_PARALLEL_CHOICES, qwen4LoopReady, qwen4MtpReady, qwen4ParallelOffered, nativeFieldShown } from '../lib/qwen4';
/** Native engine fields that apply only to the Qwen Flash-Next engine (strata-hy4 ignores them). */
const HY4_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'parallel', 'effort_position', 'anthropic_thinking']);
/** Native engine fields that Inkling-2-Mini (strata-inkling) ignores — no thinking mode, and `parallel` (1..64) IS shown! */
const INKLING_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking']);
/** Native engine fields that Ling-3.2-Air (strata-ling32) ignores: the Flash-Next memory options, the drafting choice (its draft layer is the MTP switch), a thinking budget; `thinking` (the default of a request that says nothing) belongs to it alone. */
/** NemoChonk-Nano-95B-A7B (strata-nemochonk): the Flash-Next memory options, the drafting choice (its draft layer is the DMTP5 switch) and a thinking budget are not its; Concurrent requests is available on one CUDA card with ncx. */
const NEMO_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking', 'thinking', 'parallel']);
const GLIMMER_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking', 'thinking']);
const DSV41_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking', 'thinking']);
const LING_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'drafting', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'parallel', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking']);
/** One of the speed features: what it is called, what it does, whether it is on by default, and the engine environment it writes outside its default (server/native-settings.mjs). */
interface SpeedSwitch {
    id: string;
    label: string;
    hint: string;
    default: 'on' | 'off';
    env: Record<string, string>;
    /** What an earlier test build wrote for the same state: it reads as set, and goes with it. */
    legacy?: Record<string, string>;
    /** The Expert settings group the row is in (Speed when not given). */
    group?: string;
    /** The two option names instead of On / Off (only the route tail skip choice has them since 0.2.17: its default option's word is "Off (default)"). */
    words?: { on: string; off: string };
    /** A value to choose instead of on / off (STRATA_ROUTE_TAIL_SKIP): [value, word] besides the default, which writes no entry. */
    choices?: [string, string][];
    /** Shown under the dropdown while a choice that is its own number is picked. */
    choiceNote?: string;
}
const switchGroup = (sw: SpeedSwitch) => sw.group ?? 'Speed';
const switchHas = (entries: Record<string, string> | undefined, env: Record<string, string> | undefined) => !!entries && Object.keys(entries).length > 0 && Object.entries(entries).every(([name, value]) => env?.[name] === value);
const switchIsSet = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchHas(sw.env, env) || switchHas(sw.legacy, env);
const switchIsOn = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchIsSet(sw, env) !== (sw.default === 'on');
export function NativeSettings({ model }: {
    model: string;
}) {
    const native = useNative();
    const [revision,setRevision]=useState(0);
    const [hints, setHints] = useState<Record<string, string>>({});   // a field's hint worded for this model (the Drafting size)
    const [switches, setSwitches] = useState<SpeedSwitch[]>([]);   // the speed switches that apply to this model on this PC
    const [tuned, setTuned] = useState<{ preset: { name: string } | null; changed: TunedChange[] } | null>(null);
    const [values, setValues] = useState<Record<string, any>>({}), [mcp, setMcp] = useState('{}'), [original, setOriginal] = useState(''), [text, setText] = useState(''), [tab, setTab] = useState('fields'), [pending, setPending] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState(''), [query, setQuery] = useState('');
    useEffect(() => {
        let active = true;
        setOriginal('');
        setValues({});
        setText('');
        setMcp('{}');
        setError('');
        setNotice('');
        void api.get<{
            values: Record<string, any>;
            mcp: Record<string, any>;
            tuned?: { preset: { name: string } | null; changed: TunedChange[] } | null;
            hints?: Record<string, string>;
            speedSwitches?: SpeedSwitch[];
        }>(`/api/native/models/${model}/settings`).then(input => {
            if (!active)
                return;
            setSwitches(input.speedSwitches ?? []);
            setTuned(input.tuned ?? null);
            setHints(input.hints ?? {});
            const value = nativeSettingsResponse(input);
            setValues(value.values);
            setText(JSON.stringify(value.values, null, 2));
            setMcp(JSON.stringify(value.mcp ?? {}, null, 2));
            setOriginal(JSON.stringify({ values: value.values, mcp: value.mcp ?? {} }));
        }).catch(e => {
            if (active)
                setError(e.message);
        });
        return () => { active = false; };
    }, [model,revision]);
    const change = (id: string, value: any) => { const next = { ...values, [id]: value }; setValues(next); setText(JSON.stringify(next, null, 2)); setNotice(''); };
    /** The default removes the switch's environment entries, the other state writes them: the model's file then carries nothing for a default launch. */
    const changeSwitch = (sw: SpeedSwitch, on: boolean) => { const env = { ...(values.env ?? {}) }; const write = on !== (sw.default === 'on'); for (const [name, value] of Object.entries(sw.env)) { if (write) env[name] = value; else delete env[name]; } if (!write) for (const name of Object.keys(sw.legacy ?? {})) delete env[name]; change('env', env); };
    async function save() {
        setPending(true);
        setError('');
        try {
            const parsed = nativeSettingsValues(tab === 'json' ? JSON.parse(text) : values);
            const tools = JSON.parse(mcp);
            const input = await api.patch<{
                values: Record<string, any>;
                mcp: Record<string, any>;
            }>(`/api/native/models/${model}/settings`, { values: parsed, mcp: tools, base: JSON.parse(original ?? "{}").values });
            const result = nativeSettingsResponse(input);
            setValues(result.values);
            setMcp(JSON.stringify(result.mcp, null, 2));
            setText(JSON.stringify(result.values, null, 2));
            setOriginal(JSON.stringify({ values: result.values, mcp: result.mcp }));
            setNotice('Saved. Load the model again to apply these settings. A backup of the previous configuration was kept.');
            await refreshNative(true);
        }
        catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            setPending(false);
        }
    }
    function chooseTab(next: string) {
        if (tab === 'json') {
            try {
                setValues(nativeSettingsValues(JSON.parse(text)));
            }
            catch {
                setError('Fix the JSON before changing tabs.');
                return;
            }
        }
        setTab(next);
    }
    const dirty = (() => {
        try {
            return original !== JSON.stringify({ values: tab === 'json' ? JSON.parse(text) : values, mcp: JSON.parse(mcp) });
        }
        catch {
            return true;
        }
    })();
    if (!original) return <details className="native-settings" open={!!error}>
      <summary className="native-settings__summary"><span>{tr('Native engine settings')}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>
      {error ? <><ErrorNotice message={tr('Couldn’t load model settings.')} next={tr('Check that the engine is connected and this model is installed, then try again.')} onRetry={() => setRevision(value => value + 1)}/><details className="native-settings-diagnostic"><summary className="small">{tr('Details')}</summary><p className="small muted">{error}</p></details></> : <p className="small muted" role="status">{tr('Reading saved settings…')}</p>}
    </details>;
    const family = (native?.catalog?.families ?? []).find(f => f.sizes.some(s => s.id === model))?.family ?? null;
    const isHy4 = family === HY4_FAMILY || /^hy4-flash/i.test(model);
    const isHy4Gguf = isHy4 && !/sq-\d+/i.test(model);        // Hy4.1-Flash GGUF defaults to C1 (parallel=1) with opt-in concurrency selector (1/2/4/8)
    const isInkling = family === INKLING_FAMILY || /^inkling-2-mini/i.test(model);
    const isLing = family === LING_FAMILY || /^ling-3\.2-air/i.test(model);
    const isQwen4 = family === QWEN4_FAMILY || /^qwen4-35b-a3b/i.test(model);
    const isNemo = family === NEMOCHONK_FAMILY || /^nemochonk/i.test(model);
    const isGlimmer = family === GLIMMER_FAMILY || /^(?:muse-glimmer|glimmer-)/i.test(model);
    const isDsv41 = family === DSV41_FAMILY || /^deepseek(?:-v4\.1-flash|41)/i.test(model);
    const withCustom = nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models);        // the person's own builds are versions here too (#8588): the raw catalog does not know them
    const ownQuant4 = isQwen4 && !withCustom.some(f => f.sizes.some(s => s.id === model && s.custom));        // Loop (2 steps) is for Strata's own Qwen4 quantization only
    const q4Size = withCustom.flatMap(f => f.sizes).find(s => s.id === model);
    const nemoParallel = isNemo && !q4Size?.custom && q4Size?.nemochonk?.backend === 'cuda' && (q4Size.nemochonk.cards ?? 1) === 1;
    const q4MtpReady = !isQwen4 || qwen4MtpReady(q4Size?.model, undefined, q4Size?.qwen4?.backend);        // a .strata build: the engine takes no MTP yet (qwen4_family.STRATA_BUILD_FLAG_READY)
    const q4LoopReady = ownQuant4 && qwen4LoopReady(q4Size?.model, q4Size?.qwen4?.backend);        // Loop (2 steps) per build and backend (qwen4_family.LOOP_READY)
    const q4ParallelOffered = ownQuant4 && qwen4ParallelOffered(q4Size?.model, q4Size?.qwen4?.backend);        // Concurrent requests: a .strata build on the standalone host, (the engine takes --parallel since 0.2.27)
    const q4ParallelLocked = q4ParallelOffered && values.q4_loop === 'on';        // Loop (2 steps) runs one request at a time
    // Fields that belong to one family only: Ling's (thinking default, draft layer, expert skip), Qwen4's (effort, draft layer, loop), NemoChonk's, Glimmer's, and DeepSeek-V4.1's (effort, draft layer)
    const ownField = (id: string) => nativeFieldShown(id, { isLing, isQwen4, ownQuant4, isNemo, isGlimmer, isDsv41 });
    const draftingOpts = isHy4 ? ['dfly2.1', 'dfly2', 'mtp', 'off'] : isInkling ? ['dflash2', 'off'] : draftingChoices(family, native?.capabilities?.dflash2);
    const draftingOffered = !!draftingOpts;
    const rows = (native?.fields ?? []).filter(f => (f.id !== 'drafting' || draftingOffered) && (!isHy4 || !HY4_HIDDEN_FIELDS.has(f.id) || (isHy4Gguf && f.id === 'parallel')) && (!isInkling || !INKLING_HIDDEN_FIELDS.has(f.id)) && (!isLing || !LING_HIDDEN_FIELDS.has(f.id)) && (!isNemo || !NEMO_HIDDEN_FIELDS.has(f.id) || (nemoParallel && f.id === 'parallel')) && (!isGlimmer || !GLIMMER_HIDDEN_FIELDS.has(f.id)) && (!isDsv41 || !DSV41_HIDDEN_FIELDS.has(f.id)) && (!isQwen4 || !LING_HIDDEN_FIELDS.has(f.id) || (f.id === 'parallel' && q4ParallelOffered)) && ownField(f.id) && `${tr(f.label)} ${f.id} ${tr(f.group)}`.toLowerCase().includes(query.toLowerCase())).map(f => f.id === 'drafting' && draftingOpts ? { ...f, choices: draftingOpts } : f);
    const switchRows = switches.filter(sw => `${tr(sw.label)} ${sw.id} ${tr(switchGroup(sw))}`.toLowerCase().includes(query.toLowerCase()));
    // A choice switch (owner, 0.2.16: STRATA_ROUTE_TAIL_SKIP): the default writes no entry, every other choice writes its value (src/lib/speed-choice.ts). 0.2.17: the default is Off, On is 7.
    const choiceRow = (sw: SpeedSwitch) => { const known = choiceValue(sw, values.env), numbered = isNumberChoice(sw, known);
        return <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small>{tr(numbered && sw.choiceNote ? <small>{tr(sw.choiceNote)}</small> : null)}</span><Select ariaLabel={tr(sw.label)} value={known} options={choiceOptions(sw)} onChange={v => change('env', withChoice(sw, values.env, v))}/></label>; };
    const switchRow = (sw: SpeedSwitch) => sw.choices?.length ? choiceRow(sw) : <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small></span><Select ariaLabel={tr(sw.label)} value={switchIsOn(sw, values.env) ? 'on' : 'off'} options={sw.words ? [{ value: sw.default, label: sw.words[sw.default] }, { value: sw.default === 'on' ? 'off' : 'on', label: sw.words[sw.default === 'on' ? 'off' : 'on'] }] : sw.default === 'on' ? [{ value: 'on', label: 'On (recommended)' }, { value: 'off', label: 'Off' }] : [{ value: 'off', label: 'Off (recommended)' }, { value: 'on', label: 'On' }]} onChange={v => changeSwitch(sw, v === 'on')}/></label>;
    return <details className="native-settings"><summary className="native-settings__summary"><span>{tr("Native engine settings")}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>{tr(tuned?.changed?.length ? <div className="native-tuned"><p className="small"><strong>{tr("Your tuning '{0}' sets", [tuned.preset?.name ?? ''])}</strong></p><ul>{tuned.changed.map(c => { const d = describeChange(c); return <li key={c.flag}><span>{d.name}</span><b>{d.now || tr('off')}</b>{d.was !== null ? <small className="muted">{tr("was {0}", [d.was])}</small> : null}</li>; })}</ul></div> : null)}<p className="small muted">{tr(!original ? 'Reading saved settings… ' : '')}{tr("Settings for this model. Blank values use Strata\u2019s defaults.")}</p><div className="native-settings__toolbar"><div className="editor-tabs" role="tablist" aria-label={tr("Native settings editor")}>{tr(['fields', 'json', 'tools'].map(t => <button key={t} role="tab" aria-selected={tab === t} onClick={() => chooseTab(t)}>{tr(t === 'fields' ? 'Parameters' : t === 'json' ? 'JSON' : 'MCP tools')}</button>))}</div>{tr(tab === 'fields' ? <input className="st-input native-settings__search" type="search" aria-label={tr("Search native parameters")} placeholder={tr("Search parameters…")} value={query} onChange={e => setQuery(e.target.value)}/> : null)}</div>
  {tr(tab === 'fields' ? <>{tr(['Responses', 'GPU & memory', 'Serving', 'Image reading', 'Tools', 'Recovery'].map(group => rows.some(f => f.group === group) || switchRows.some(sw => switchGroup(sw) === group) ? <section className="native-settings-group" key={group}><h3 className="h4">{tr(group)}</h3>{tr(rows.filter(f => f.group === group).map(f => <label className="native-setting-row" key={f.id}><span><strong>{tr(f.id === 'q4_loop' && !q4LoopReady ? "Loop (2 steps) - coming soon" : f.id === 'q4_mtp' && !q4MtpReady ? "Draft layer (MTP) - coming with the engine" : f.label)}</strong>{tr(f.supported === false ? <small>{tr("Requires a newer Strata installation.")}</small> : f.hint ? <small>{tr(f.id === 'q4_loop' && !q4LoopReady ? "Coming soon: Loop (2 steps) needs engine support that is not in this release yet. It stays off for now." : f.id === 'q4_mtp' && !q4MtpReady ? "Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now." : f.id === 'parallel' && q4ParallelLocked ? "Loop (2 steps) runs one request at a time." : nemoParallel && f.id === 'parallel' ? "Use 2 to 4 for concurrent text requests. Each needs its own context. Drafting and conversation parking turn off. Images run alone." : hints[f.id] ?? f.hint)}</small> : null)}</span><NativeFieldInput field={f} value={values[f.id]} loopReady={q4LoopReady} mtpReady={q4MtpReady} dflash2Ready={q4Size?.qwen4?.dflash2_ready === true} parallelChoices={nemoParallel && f.id === 'parallel' ? [1, 2, 3, 4] : isHy4Gguf && f.id === 'parallel' ? HY4_PARALLEL_CHOICES : isDsv41 && f.id === 'parallel' ? DSV41_PARALLEL_CHOICES : isGlimmer && f.id === 'parallel' ? GLIMMER_PARALLEL_CHOICES : q4ParallelOffered && f.id === 'parallel' ? QWEN4_PARALLEL_CHOICES : undefined} parallelLocked={q4ParallelLocked} parallelDefault={q4Size?.qwen4?.parallel_default} onChange={v => change(f.id, v)}/></label>))}{tr(switchRows.filter(sw => switchGroup(sw) === group).map(switchRow))}</section> : null))}{tr(switchRows.some(sw => switchGroup(sw) === 'Speed') ? <section className="native-settings-group"><h3 className="h4">{tr("Speed")}</h3>{tr(switchRows.filter(sw => switchGroup(sw) === 'Speed').map(switchRow))}</section> : null)}<section className="native-settings-group"><h3 className="h4">{tr("Sampling")}</h3>{tr([['temperature', 'Temperature'], ['top_p', 'Top-p'], ['top_k', 'Top-k'], ['min_p', 'Min-p'], ['repetition_penalty', 'Repetition penalty'], ['presence_penalty', 'Presence penalty'], ['frequency_penalty', 'Frequency penalty'], ['penalty_last_n', 'Penalty window'], ['seed', 'Seed']].map(([id, label]) => <label className="native-setting-row" key={id}><span><strong>{tr(label)}</strong></span><DecimalInput ariaLabel={tr("Native {0}", [label])} value={values.sampling?.[id] ?? null} onChange={n => { const sampling = { ...values.sampling }; if (n === null) delete sampling[id]; else sampling[id] = n; change('sampling', sampling); }}/></label>))}</section></> : tab === 'json' ? <><p className="small muted">{tr("Engine arguments and STRATA environment flags are editable here. Program paths and network access remain managed by the host.")}</p><textarea className="st-input native-json" aria-label={tr("Native configuration JSON")} spellCheck={false} value={text} onChange={e => { setText(e.target.value); setNotice(''); }}/></> : <><p className="small muted">{tr("Add local programs or HTTP MCP servers. Connected tools can read or change the resources you give them access to. Enable tools in chat when you want the model to use them.")}</p><NativeMcpEditor text={mcp} onChange={value => { setMcp(value); setNotice(''); }}/><details><summary className="small">{tr("Configuration example")}</summary><pre className="native-example">{'{\n  "files": {\n    "command": "npx",\n    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/your/folder"],\n    "disabled": false\n  }\n}'}</pre><p className="xs muted">{tr("Saved credentials are masked. Keep the mask to preserve an existing value; type a new value to replace it.")}</p></details></>)}
  <div className="native-settings-actions"><Btn disabled={pending || !original || !dirty} variant="primary" onClick={() => void save()}>{tr(pending ? 'Saving…' : 'Save settings')}</Btn><Btn disabled={pending} onClick={() => { const saved = JSON.parse(original || '{"values":{},"mcp":{}}'); setValues(saved.values); setText(JSON.stringify(saved.values, null, 2)); setMcp(JSON.stringify(saved.mcp, null, 2)); setError(''); }}>{tr("Restore saved")}</Btn></div>{tr(notice ? <p role="status" className="small">{tr(notice)}</p> : null)}{tr(error ? <ErrorNotice message={error} onRetry={() => setRevision(value => value + 1)}/> : null)}
 </details>;
}
function NativeFieldInput({ field, value, onChange, loopReady, mtpReady, dflash2Ready, parallelChoices, parallelLocked, parallelDefault }: {
    field: NativeField;
    value: any;
    onChange: (v: any) => void;
    loopReady?: boolean;
    mtpReady?: boolean;
    dflash2Ready?: boolean;
    parallelChoices?: readonly number[];
    parallelDefault?: number;
    parallelLocked?: boolean;
}) {
    if (field.type === 'array')
        return <NativeAliases field={field} value={value} onChange={onChange}/>;
    if (field.type === 'boolean')
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value === null || value === undefined ? '' : String(value)} options={[{ value: '', label: 'Default' }, { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onChange={v => onChange(v === '' ? null : v === 'true')}/>;
    if (field.id === 'ling_skip')    // Expert skip: Off (the default) or Medium, in words; a value written by hand stays as it is until the person picks one of the two
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'off'} options={[{ value: 'off', label: tr("Off") }, { value: 'medium', label: tr("Medium") }, ...(value === 'custom' ? [{ value: 'custom', label: tr("Custom (set in the run config)") }] : [])]} onChange={v => onChange(String(v))}/>;
    if (field.id === 'effort')    // Qwen4-35B-A3B's four thinking levels, in words (High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'high'} options={QWEN4_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'glimmer_effort')    // Meta Muse-Glimmer 1.5's four ATEM effort levels (X-High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'xhigh'} options={GLIMMER_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'dsv41_effort')    // DeepSeek-V4.1-Flash-1214's five effort levels (High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'high'} options={DSV41_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'q4_mtp' && mtpReady === false)    // a .strata build: no draft layer yet
        return <Select disabled ariaLabel={tr(field.label)} value="off" options={[{ value: 'off', label: tr("Off") }]} onChange={() => {}}/>;
    if (field.id === 'q4_mtp') {
        const opts = ['auto', 'on', ...(dflash2Ready ? ['dflash2'] : []), 'off'];
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={!dflash2Ready && value === 'dflash2' ? 'auto' : (value ?? '')} options={[{ value: '', label: 'Default' }, ...opts.map(v => ({ value: v, label: v === 'dflash2' ? 'DFlash2' : v }))]} onChange={v => onChange(v || null)}/>;
    }
    if (field.id === 'parallel' && parallelChoices)    // Qwen4 .strata: 1 to 64 requests at once; nothing saved shows the measured default of this card (the catalog row's parallel_default); 1 and disabled while Loop is on
        return <Select disabled={field.supported === false || parallelLocked} ariaLabel={tr(field.label)} value={parallelLocked ? '1' : String(value ?? parallelDefault ?? 1)} options={parallelChoices.map(n => ({ value: String(n), label: String(n) }))} onChange={v => onChange(Number(v))}/>;
    if (field.id === 'q4_loop')    // Loop (2 steps): Off (the default) or On; disabled ("coming soon") until the engine supports it
        return <Select disabled={field.supported === false || !loopReady} ariaLabel={tr(field.label)} value={loopReady ? value ?? 'off' : 'off'} options={[{ value: 'off', label: tr("Off") }, { value: 'on', label: tr("On") }]} onChange={v => onChange(String(v))}/>;
    if (field.type === 'enum')
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? ''} options={[{ value: '', label: 'Default' }, ...(field.choices ?? []).map(v => ({ value: v, label: v }))]} onChange={v => onChange(v || null)}/>;
    if (field.type === 'number')
        return <DecimalInput disabled={field.supported === false} ariaLabel={tr(field.label)} placeholder={tr("Default")} value={value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? null : Number(value)} onChange={onChange}/>;
    return <input disabled={field.supported === false} className="st-input" aria-label={tr(field.label)} placeholder={tr("Default")} value={Array.isArray(value) ? value.join(', ') : value ?? ''} onChange={e => onChange(e.target.value === '' ? null : field.type === 'array' ? e.target.value.split(',').map(s => s.trim()).filter(Boolean) : field.type === 'number' ? Number(e.target.value) : e.target.value)}/>;
}
function NativeAliases({ field, value, onChange }: {
    field: NativeField;
    value: any;
    onChange: (value: any) => void;
}) { const [draft, setDraft] = useState(Array.isArray(value) ? value.join(', ') : ''); useEffect(() => setDraft(Array.isArray(value) ? value.join(', ') : ''), [JSON.stringify(value)]); return <input className="st-input" aria-label={tr(field.label)} disabled={field.supported === false} placeholder={tr("chat, coding")} value={draft} onChange={e => setDraft(e.target.value)} onBlur={() => onChange(draft.trim() ? draft.split(',').map(v => v.trim()).filter(Boolean) : null)}/>; }
