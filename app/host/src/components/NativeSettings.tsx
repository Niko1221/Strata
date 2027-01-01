import { createPortal } from 'react-dom';
import { DecimalInput } from './DecimalInput';
import { tr } from '../lib/i18n';
import {nativeSettingsResponse,nativeSettingsValues} from '../lib/native-settings-response';
import { describeChange, type TunedChange } from '../lib/tune-values';
import { useEffect, useImperativeHandle, useRef, useState, type ReactNode, type Ref } from 'react';
import { useImeKeys } from '../lib/ime-keys';
import '../styles/native-engine-editor.css';
import { api } from '../lib/client';
import { refreshNative, useNative, type NativeField } from '../lib/native';
import { Btn, ErrorNotice, Icon, IconBtn, Select } from './ui';
import { draftingChoices } from '../lib/drafting';
import { NativeMcpEditor } from './NativeMcpEditor';
import { choiceOptions, choiceValue, isNumberChoice, withChoice } from '../lib/speed-choice';
import { HY4_FAMILY, HY4_PARALLEL_CHOICES, INKLING_FAMILY, LING_FAMILY, NEMOCHONK_FAMILY, GLIMMER_FAMILY, DSV41_FAMILY, nativeCatalogModels } from '../lib/native-catalog';
import { GLIMMER_EFFORT_CHOICES, GLIMMER_PARALLEL_CHOICES } from '../lib/glimmer-catalog';
import { DSV41_EFFORT_CHOICES, DSV41_PARALLEL_CHOICES } from '../lib/dsv41-catalog';
import { QWEN4_FAMILY, QWEN4_EFFORT_CHOICES, QWEN4_PARALLEL_CHOICES, isQwen4CatalogGgufBuild, qwen4LoopReady, qwen4MtpReady, qwen4ParallelOffered, nativeFieldShown } from '../lib/qwen4';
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
interface ExpertFlag {
    name: string;
    label: string;
    status: 'opt-in' | 'default' | 'rollback' | string;
    parse: 'flag' | 'int' | 'float' | 'string' | string;
    defaultState: string;
    backends: string[];
    familySpecific: boolean;
    note: string;
}
const ENV_NAME_RE = /^STRATA_[A-Z0-9_]+$/;
const RESERVED_ARGS = new Set(['--host', '--port', '--api-key']);

export interface EngineArgPair {
    flag: string | null;
    value: string | null;
    startIndex: number;
    count: number;
}

/** Group raw CLI argv tokens into clean (--flag, value) pairs so users see structured rows instead of disconnected pills. */
export function pairEngineArgs(args: readonly string[]): EngineArgPair[] {
    const out: EngineArgPair[] = [];
    for (let i = 0; i < args.length; i++) {
        const cur = args[i];
        const next = args[i + 1];
        if (cur.startsWith('-') && next !== undefined && !next.startsWith('-')) {
            out.push({ flag: cur, value: next, startIndex: i, count: 2 });
            i++;
        } else if (cur.startsWith('-')) {
            out.push({ flag: cur, value: null, startIndex: i, count: 1 });
        } else {
            out.push({ flag: null, value: cur, startIndex: i, count: 1 });
        }
    }
    return out;
}

/** Shorten long filesystem paths for single-line readability while keeping the full path in tooltips. */
export function formatArgValue(value: string): string {
    if (value.length <= 44) return value;
    const sep = value.includes('\\') ? '\\' : value.includes('/') ? '/' : '';
    if (!sep) return value;
    const parts = value.split(sep).filter(Boolean);
    if (parts.length <= 3) return value;
    const prefix = value.startsWith(sep) ? sep : '';
    return `${prefix}${parts[0]}${sep}…${sep}${parts.slice(-2).join(sep)}`;
}
const switchGroup = (sw: SpeedSwitch) => sw.group ?? 'Speed';
const switchHas = (entries: Record<string, string> | undefined, env: Record<string, string> | undefined) => !!entries && Object.keys(entries).length > 0 && Object.entries(entries).every(([name, value]) => env?.[name] === value);
const switchIsSet = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchHas(sw.env, env) || switchHas(sw.legacy, env);
const switchIsOn = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchIsSet(sw, env) !== (sw.default === 'on');
// Match the numeric limits in server/native-settings.mjs. The host still validates the full configuration.
const SAMPLING = [
    ['temperature', 'Temperature', 0, 10],
    ['top_p', 'Top-p', Number.MIN_VALUE, 1],
    ['top_k', 'Top-k', 1, 64, true],
    ['min_p', 'Min-p', 0, 1],
    ['repetition_penalty', 'Repetition penalty', Number.MIN_VALUE, 10],
    ['presence_penalty', 'Presence penalty', 0, 10],
    ['frequency_penalty', 'Frequency penalty', 0, 10],
    ['penalty_last_n', 'Penalty window', 0, 1048576, true],
    ['seed', 'Seed', 1, 2147483647, true],
] as const;

function checkedSettings(input: unknown, fields: NativeField[]) {
    const values = nativeSettingsValues(input);
    for (const { id, type, min, max, label } of fields) {
        const n = values[id];
        if (type !== 'number' || n == null || n === '' || min == null || max == null) continue;
        if (typeof n !== 'number' || !Number.isInteger(n) || n < min || n > max) {
            throw new Error(`${tr(label)} · ${tr('Enter a whole number from {0} to {1}.', [min, max])}`);
        }
    }
    if ('env' in values) nativeSettingsValues(values.env);
    if ('sampling' in values) {
        const sampling = nativeSettingsValues(values.sampling);
        for (const [id, label, min, max, whole] of SAMPLING) {
            const n = sampling[id];
            if (n === undefined) continue;
            if (typeof n !== 'number' || !Number.isFinite(n) || n < min || n > max || (whole && !Number.isInteger(n))) {
                const range = min === Number.MIN_VALUE ? `(0, ${max}]` : `[${min}, ${max}]`;
                const message = whole ? tr('Enter a whole number from {0} to {1}.', [min, max]) : `${tr('Enter a number.')} ${range}`;
                throw new Error(`${tr(label)} · ${message}`);
            }
        }
    }
    return values;
}

function checkedTools(text: string) {
    try {
        const tools = nativeSettingsValues(JSON.parse(text));
        Object.values(tools).forEach(nativeSettingsValues);
        return tools;
    } catch {
        throw new Error(tr('Fix the tool configuration JSON.'));
    }
}

export function NativeSettings({ model, expanded = false, footerTarget, editorState, onSaved }: {
    model: string;
    expanded?: boolean;
    footerTarget?: HTMLElement | null;
    editorState?: Ref<() => 'clean' | 'dirty' | 'saving'>;
    onSaved?: () => void;
}) {
    const native = useNative();
    const ime = useImeKeys();
    const searchBox = useRef<HTMLInputElement>(null);
    const [revision,setRevision]=useState(0);
    const [hints, setHints] = useState<Record<string, string>>({});   // a field's hint worded for this model (the Drafting size)
    const [switches, setSwitches] = useState<SpeedSwitch[]>([]);   // the speed switches that apply to this model on this PC
    const [expertFlags, setExpertFlags] = useState<ExpertFlag[]>([]);
    const [flagFilter, setFlagFilter] = useState<'all' | 'modified' | 'opt-in' | 'default' | 'rollback'>('all');
    const [flagLimit, setFlagLimit] = useState(40);
    const [newEnvKey, setNewEnvKey] = useState('');
    const [newEnvVal, setNewEnvVal] = useState('');
    const [newArg, setNewArg] = useState('');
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
            expertFlags?: ExpertFlag[];
        }>(`/api/native/models/${model}/settings`).then(input => {
            if (!active)
                return;
            setSwitches(input.speedSwitches ?? []);
            setExpertFlags(input.expertFlags ?? []);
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
    const clearFeedback = () => { setNotice(''); setError(''); };
    const change = (id: string, value: any) => { const next = { ...values, [id]: value }; setValues(next); setText(JSON.stringify(next, null, 2)); clearFeedback(); };
    /** The default removes the switch's environment entries, the other state writes them: the model's file then carries nothing for a default launch. */
    const changeSwitch = (sw: SpeedSwitch, on: boolean) => { const env = { ...(values.env ?? {}) }; const write = on !== (sw.default === 'on'); for (const [name, value] of Object.entries(sw.env)) { if (write) env[name] = value; else delete env[name]; } if (!write) for (const name of Object.keys(sw.legacy ?? {})) delete env[name]; change('env', env); };
    const setEnvEntry = (name: string, nextVal: string | null) => {
        const env = { ...(values.env ?? {}) };
        if (nextVal === null || nextVal === '') delete env[name];
        else env[name] = nextVal;
        change('env', env);
    };
    const addCustomEnv = () => {
        const rawKey = newEnvKey.trim().toUpperCase();
        const key = rawKey.startsWith('STRATA_') ? rawKey : (rawKey ? `STRATA_${rawKey}` : '');
        if (!ENV_NAME_RE.test(key)) {
            setError(tr('Use STRATA_ environment flag names with letters, numbers and underscores.'));
            return;
        }
        setEnvEntry(key, newEnvVal.trim() || '1');
        setNewEnvKey('');
        setNewEnvVal('');
    };
    const addExtraArg = () => {
        const tokens = newArg.trim().split(/\s+/).filter(Boolean);
        if (!tokens.length) return;
        if (tokens.some(t => RESERVED_ARGS.has(t))) {
            setError(tr('Network flags (--host, --port, --api-key) stay managed by Strata.'));
            return;
        }
        change('args', [...(Array.isArray(values.args) ? values.args : []), ...tokens]);
        setNewArg('');
    };
    const removeExtraArg = (startIndex: number, count = 1) => {
        const list = Array.isArray(values.args) ? values.args.slice() : [];
        list.splice(startIndex, count);
        change('args', list);
    };
    async function save() {
        if (pending || !original) return;
        clearFeedback();
        try {
            const parsed = checkedSettings(tab === 'json' ? JSON.parse(text) : values, native?.fields ?? []);
            const tools = checkedTools(mcp);
            setPending(true);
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
            onSaved?.();
            await refreshNative(true);
        }
        catch (e) {
            setError(e instanceof SyntaxError ? tr('Correct the JSON before saving or applying.') : e instanceof Error ? e.message : String(e));
        }
        finally {
            setPending(false);
        }
    }
    function chooseTab(next: string) {
        if (pending || next === tab) return;
        try {
            if (tab === 'json') setValues(checkedSettings(JSON.parse(text), native?.fields ?? []));
            if (tab === 'tools') checkedTools(mcp);
        } catch (e) {
            setError(e instanceof Error && !(e instanceof SyntaxError) ? tr(e.message) : tr('Fix the JSON before changing tabs.'));
            return;
        }
        setError('');
        setTab(next);
    }
    function restore() {
        const saved = JSON.parse(original);
        setValues(saved.values);
        setText(JSON.stringify(saved.values, null, 2));
        setMcp(JSON.stringify(saved.mcp, null, 2));
        clearFeedback();
    }
    const jsonEditor = useRef<HTMLTextAreaElement>(null);
    function hasEdits(json: string) {
        if (!original) return false;
        try {
            return original !== JSON.stringify({ values: tab === 'json' ? JSON.parse(json) : values, mcp: JSON.parse(mcp) });
        }
        catch {
            return true;
        }
    }
    const dirty = hasEdits(text);
    // Escape can follow a paste before a passive effect has propagated a dirty flag.
    useImperativeHandle(editorState, () => () => pending ? 'saving'
        : hasEdits(jsonEditor.current?.value ?? text) ? 'dirty' : 'clean');
    const wrap = (children: ReactNode) => expanded
        ? <div className="native-settings native-engine-editor">{children}</div>
        : <details className="native-settings" open={!original && error ? true : undefined}>
            <summary className="native-settings__summary"><span>{tr('Native engine settings')}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>
            {children}
          </details>;
    if (!original) return wrap(<>
      {error ? <><ErrorNotice message={tr('Couldn’t load model settings.')} next={tr('Check that the engine is connected and this model is installed, then try again.')} onRetry={() => setRevision(value => value + 1)}/><details className="native-settings-diagnostic"><summary className="small">{tr('Details')}</summary><p className="small muted">{tr(error)}</p></details></> : <p className="small muted" role="status">{tr('Reading saved settings…')}</p>}
    </>);
    const family = (native?.catalog?.families ?? []).find(f => f.sizes.some(s => s.id === model))?.family ?? null;
    const isHy4 = family === HY4_FAMILY || /^hy4(?:\.1)?-flash/i.test(model);
    const isHy4Gguf = isHy4 && !/sq[-_]\d+/i.test(model);        // Hy4.1-Flash GGUF defaults to C1 (parallel=1) with opt-in concurrency selector (1/2/4/8)
    const isGlimmer = family === GLIMMER_FAMILY || /^(?:muse-glimmer|glimmer-)/i.test(model);
    const isDsv41 = family === DSV41_FAMILY || /^deepseek(?:-v4\.1-flash|41)/i.test(model);
    const isInkling = family === INKLING_FAMILY || /^inkling-2-mini/i.test(model);
    const isLing = family === LING_FAMILY || /^ling-3\.2-air/i.test(model);
    const isQwen4 = family === QWEN4_FAMILY || /^qwen4-35b-a3b/i.test(model);
    const isNemo = family === NEMOCHONK_FAMILY || /^nemochonk/i.test(model);
    const withCustom = nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models);        // the person's own builds are versions here too (#8588): the raw catalog does not know them
    const ownQuant4 = isQwen4 && !withCustom.some(f => f.sizes.some(s => s.id === model && s.custom));        // Loop (2 steps) is for Strata's own Qwen4 quantization only
    const q4Size = withCustom.flatMap(f => f.sizes).find(s => s.id === model);
    const nemoParallel = isNemo && !q4Size?.custom && q4Size?.nemochonk?.backend === 'cuda' && (q4Size.nemochonk.cards ?? 0) === 1;
    const q4MtpReady = !isQwen4 || qwen4MtpReady(q4Size?.model, undefined, q4Size?.qwen4?.backend);        // a .strata build: the engine takes no MTP yet (qwen4_family.STRATA_BUILD_FLAG_READY)
    const q4LoopReady = ownQuant4 && qwen4LoopReady(q4Size?.model, q4Size?.qwen4?.backend);        // Loop (2 steps) per build and backend (qwen4_family.LOOP_READY)
    const q4MtpPaused = q4LoopReady && values.q4_loop === 'on' && (isQwen4CatalogGgufBuild(q4Size?.model) || q4Size?.qwen4?.backend !== 'metal');
    const q4ParallelOffered = ownQuant4 && qwen4ParallelOffered(q4Size?.model, q4Size?.qwen4?.backend);        // Concurrent requests: a .strata build on the standalone host, (the engine takes --parallel since 0.2.27)
    const q4ParallelLocked = q4ParallelOffered && values.q4_loop === 'on';        // Loop (2 steps) runs one request at a time
    // Fields that belong to one family only: Ling's (thinking default, draft layer, expert skip), Qwen4's (effort, draft layer, loop), NemoChonk's, Glimmer's, and DeepSeek-V4.1's (effort, draft layer)
    const ownField = (id: string) => nativeFieldShown(id, { isLing, isQwen4, ownQuant4, isNemo, isGlimmer, isDsv41 });
    const draftingOpts = isHy4Gguf ? ['auto', 'dfly2.1', 'mtp', 'off'] : isHy4 ? ['dfly2', 'off'] : isInkling ? ['dflash2', 'off'] : draftingChoices(family, native?.capabilities?.dflash2);
    const draftingOffered = !!draftingOpts;
    const search = query.trim().toLowerCase();
    const matches = (id: string, label: string, group: string) =>
        [id, label, tr(label), tr(group)].some(value => value.toLowerCase().includes(search));
    const samplingRows = SAMPLING.filter(([id, label]) => matches(id, label, 'Sampling'));
    const rows = (native?.fields ?? []).filter(f => (f.id !== 'drafting' || draftingOffered) && (!isHy4 || !HY4_HIDDEN_FIELDS.has(f.id) || (isHy4Gguf && f.id === 'parallel')) && (!isGlimmer || !GLIMMER_HIDDEN_FIELDS.has(f.id)) && (!isDsv41 || !DSV41_HIDDEN_FIELDS.has(f.id)) && (!isInkling || !INKLING_HIDDEN_FIELDS.has(f.id)) && (!isLing || !LING_HIDDEN_FIELDS.has(f.id)) && (!isNemo || !NEMO_HIDDEN_FIELDS.has(f.id) || (nemoParallel && f.id === 'parallel')) && (!isQwen4 || !LING_HIDDEN_FIELDS.has(f.id) || (f.id === 'parallel' && q4ParallelOffered)) && ownField(f.id) && matches(f.id, f.label, f.group)).map(f => f.id === 'drafting' && draftingOpts ? { ...f, choices: draftingOpts } : f);
    const switchRows = switches.filter(sw => matches(sw.id, sw.label, switchGroup(sw)));
    const envMap: Record<string, string> = values.env ?? {};
    const extraArgs: string[] = Array.isArray(values.args) ? values.args : [];
    const argPairs = pairEngineArgs(extraArgs);
    const customEnvCount = Object.keys(envMap).length;
    const knownFlagNames = new Set(expertFlags.map(f => f.name));
    const extraCustomEnv = Object.entries(envMap).filter(([k]) => !knownFlagNames.has(k));
    const filteredFlags = expertFlags.filter(flag => {
        const active = flag.name in envMap;
        if (flagFilter === 'modified' && !active) return false;
        if ((flagFilter === 'opt-in' || flagFilter === 'default' || flagFilter === 'rollback') && flag.status !== flagFilter) return false;
        if (!search) return true;
        return [flag.name, flag.label, flag.note, flag.status].some(v => v.toLowerCase().includes(search));
    });
    const searchFlagsInParams = search ? filteredFlags.slice(0, 20) : [];
    const renderExpertFlagRow = (flag: ExpertFlag) => {
        const current = envMap[flag.name];
        const isModified = current !== undefined;
        const isBool = flag.parse === 'flag';
        const statusText = flag.status === 'default' ? tr('Default ON') : flag.status === 'rollback' ? tr('Rollback') : tr('Opt-in');
        return <div className="native-setting-row native-flag-row" key={flag.name} data-modified={isModified || undefined}>
            <span>
                <span className="native-flag-row__head">
                    <strong>{flag.label}</strong>
                    <span className="native-flag-badge" data-status={flag.status}>{statusText}</span>
                    {isModified && <span className="native-flag-badge native-flag-badge--active">{tr('Modified')}</span>}
                </span>
                <code className="native-flag-code">{flag.name}</code>
                {flag.note && <small>{flag.note}</small>}
            </span>
            <div className="native-flag-control">
                {isBool ? (
                    <Select
                        ariaLabel={flag.name}
                        value={current ?? ''}
                        options={[
                            { value: '', label: flag.defaultState === 'on' ? tr('Default (On)') : flag.defaultState === 'off' ? tr('Default (Off)') : tr('Default') },
                            { value: '1', label: tr('On') + ' (1)' },
                            { value: '0', label: tr('Off') + ' (0)' },
                        ]}
                        onChange={v => setEnvEntry(flag.name, v || null)}
                    />
                ) : (
                    <input
                        className="st-input"
                        aria-label={flag.name}
                        placeholder={flag.defaultState ? `${tr('Default')}: ${flag.defaultState}` : tr('Default')}
                        value={current ?? ''}
                        onChange={e => setEnvEntry(flag.name, e.target.value)}
                    />
                )}
                {isModified && <IconBtn name="x" size={14} title={tr('Reset to default')} onClick={() => setEnvEntry(flag.name, null)}/>}
            </div>
        </div>;
    };
    // A choice switch (owner, 0.2.16: STRATA_ROUTE_TAIL_SKIP): the default writes no entry, every other choice writes its value (src/lib/speed-choice.ts). 0.2.17: the default is Off, On is 7.
    const choiceRow = (sw: SpeedSwitch) => { const known = choiceValue(sw, values.env), numbered = isNumberChoice(sw, known);
        return <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small>{tr(numbered && sw.choiceNote ? <small>{tr(sw.choiceNote)}</small> : null)}</span><Select ariaLabel={tr(sw.label)} value={known} options={choiceOptions(sw)} onChange={v => change('env', withChoice(sw, values.env, v))}/></label>; };
    const switchRow = (sw: SpeedSwitch) => sw.choices?.length ? choiceRow(sw) : <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small></span><Select ariaLabel={tr(sw.label)} value={switchIsOn(sw, values.env) ? 'on' : 'off'} options={sw.words ? [{ value: sw.default, label: sw.words[sw.default] }, { value: sw.default === 'on' ? 'off' : 'on', label: sw.words[sw.default === 'on' ? 'off' : 'on'] }] : sw.default === 'on' ? [{ value: 'on', label: 'On (recommended)' }, { value: 'off', label: 'Off' }] : [{ value: 'off', label: 'Off (recommended)' }, { value: 'on', label: 'On' }]} onChange={v => changeSwitch(sw, v === 'on')}/></label>;
    const footer = (
      <div className="native-engine-footer">
        {error && <ErrorNotice message={tr(error)} onDismiss={() => setError('')}/>}
        {notice && <p role="status" className="small"><Icon name="check" size={16}/>{tr(notice)}</p>}
        <div className="native-settings-actions">
          {expanded && dirty && !pending && <span className="native-engine-dirty" role="status">{tr('Unsaved changes')}</span>}
          <Btn disabled={pending || !dirty} variant="primary" onClick={() => void save()}>{tr(pending ? 'Saving…' : 'Save settings')}</Btn>
          <Btn disabled={pending} onClick={restore}>{tr("Restore saved")}</Btn>
        </div>
      </div>
    );
    return wrap(<>
      <fieldset className="native-engine-fields" disabled={pending}>
        {tr(tuned?.changed?.length ? <div className="native-tuned"><p className="small"><strong>{tr("Your tuning '{0}' sets", [tuned.preset?.name ?? ''])}</strong></p><ul>{tuned.changed.map(c => { const d = describeChange(c); return <li key={c.flag}><span>{d.name}</span><b>{d.now || tr('off')}</b>{d.was !== null ? <small className="muted">{tr("was {0}", [d.was])}</small> : null}</li>; })}</ul></div> : null)}
        <p className="small muted">{tr("Settings for this model. Blank values use Strata’s defaults.")}</p>
        <div className="native-settings__toolbar">
          <div className="editor-tabs" role="tablist" aria-label={tr("Native settings editor")}>
            {['fields', 'flags', 'json', 'tools'].map(t => <button key={t} type="button" role="tab" aria-selected={tab === t}
              onClick={() => chooseTab(t)}>
                {tr(t === 'fields' ? 'Parameters' : t === 'flags' ? 'Engine flags' : t === 'json' ? 'JSON' : 'MCP tools')}
                {t === 'flags' && (customEnvCount > 0 || argPairs.length > 0) && <span className="native-tab-count">{customEnvCount + argPairs.length}</span>}
              </button>)}
          </div>
          {(tab === 'fields' || tab === 'flags') && <div className="native-param-search">
            <Icon name="search" size={16}/>
            <input ref={searchBox} className="st-input native-settings__search" type="search"
              aria-label={tr("Search native parameters")} placeholder={tr(tab === 'flags' ? 'Search STRATA_ flags and opt-ins…' : 'Search parameters…')} value={query}
              onChange={e => { setQuery(e.target.value); setFlagLimit(40); }}
              onKeyDown={e => {
                if (e.key !== 'Escape' || !query || e.nativeEvent.isComposing || e.keyCode === 229) return;
                e.preventDefault(); e.stopPropagation(); setQuery('');
              }}/>
            {query && <IconBtn name="x" size={15} title={tr('Clear search')} onClick={() => {setQuery(''); searchBox.current?.focus();}}/>}
          </div>}
        </div>
        {tab === 'fields' ? <>
          {!rows.length && !switchRows.length && !samplingRows.length && !searchFlagsInParams.length &&
            <p className="small muted native-engine-empty" role="status">{tr('No matching parameters')}</p>}
          {tr(['Responses', 'GPU & memory', 'Serving', 'Image reading', 'Tools', 'Recovery'].map(group => rows.some(f => f.group === group) || switchRows.some(sw => switchGroup(sw) === group) ? <section className="native-settings-group" key={group}><h3 className="h4">{tr(group)}</h3>{tr(rows.filter(f => f.group === group).map(f => <label className="native-setting-row" key={f.id}><span><strong>{tr(f.id === 'q4_loop' && !q4LoopReady ? "Loop (2 steps) - coming soon" : f.id === 'q4_mtp' && !q4MtpReady ? "Draft layer (MTP) - coming with the engine" : f.label)}</strong>{tr(f.supported === false ? <small>{tr("Requires a newer Strata installation.")}</small> : f.hint ? <small>{tr(f.id === 'q4_loop' && !q4LoopReady ? "Coming soon: Loop (2 steps) needs engine support that is not in this release yet. It stays off for now." : f.id === 'q4_mtp' && !q4MtpReady ? "Coming with the engine: the draft layer (MTP) and picture reading are not in the engine for this build yet. They stay off for now." : f.id === 'q4_mtp' && q4MtpPaused ? "Loop pauses drafting. This preference applies when Loop is off." : f.id === 'parallel' && q4ParallelLocked ? "Loop (2 steps) runs one request at a time." : nemoParallel && f.id === 'parallel' ? "Use 2 to 4 for concurrent text requests. Each needs its own context. Drafting and conversation parking turn off. Images run alone." : hints[f.id] ?? f.hint)}</small> : null)}</span><NativeFieldInput field={f} value={values[f.id]} loopReady={q4LoopReady} mtpReady={q4MtpReady} dflash2Ready={q4Size?.qwen4?.dflash2_ready === true} parallelChoices={nemoParallel && f.id === 'parallel' ? [1, 2, 3, 4] : isHy4Gguf && f.id === 'parallel' ? HY4_PARALLEL_CHOICES : isDsv41 ? q4Size?.dsv41?.parallel_choices ?? DSV41_PARALLEL_CHOICES : isGlimmer ? q4Size?.glimmer?.parallel_choices ?? GLIMMER_PARALLEL_CHOICES : q4ParallelOffered && f.id === 'parallel' ? QWEN4_PARALLEL_CHOICES : undefined} parallelLocked={q4ParallelLocked} parallelDefault={q4Size?.glimmer?.parallel ?? q4Size?.dsv41?.parallel ?? q4Size?.qwen4?.parallel_default} onChange={v => change(f.id, v)}/></label>))}{tr(switchRows.filter(sw => switchGroup(sw) === group).map(switchRow))}</section> : null))}{tr(switchRows.some(sw => switchGroup(sw) === 'Speed') ? <section className="native-settings-group"><h3 className="h4">{tr("Speed")}</h3>{tr(switchRows.filter(sw => switchGroup(sw) === 'Speed').map(switchRow))}</section> : null)}
          {samplingRows.length > 0 && <section className="native-settings-group">
            <h3 className="h4">{tr("Sampling")}</h3>
            {samplingRows.map(([id, label]) => <label className="native-setting-row" key={id}>
              <span><strong>{tr(label)}</strong></span>
              <DecimalInput ariaLabel={tr("Native {0}", [tr(label)])} value={values.sampling?.[id] ?? null}
                onChange={n => {
                  const sampling = { ...values.sampling };
                  if (n === null) delete sampling[id];
                  else sampling[id] = n;
                  change('sampling', sampling);
                }}/>
            </label>)}
          </section>}
          {searchFlagsInParams.length > 0 && <section className="native-settings-group">
            <h3 className="h4">{tr('Engine flags')}</h3>
            {searchFlagsInParams.map(renderExpertFlagRow)}
          </section>}
          {!search && expertFlags.length > 0 && <section className="native-settings-group native-flags-teaser">
            <div className="native-flags-teaser__copy">
              <h3 className="h4">{tr('All engine opt-ins & CLI arguments')}</h3>
              <p className="small muted">{tr('{0} tunable STRATA_ flags available for this model and GPU.', [expertFlags.length])}</p>
            </div>
            <Btn size="sm" onClick={() => chooseTab('flags')}>{tr('Browse engine flags')}</Btn>
          </section>}
        </> : tab === 'flags' ? <div className="native-flags-pane">
          <section className="native-settings-group native-args-section">
            <div className="native-args-head">
              <h3 className="h4">{tr('Extra engine arguments')}</h3>
              <p className="small muted">{tr('Add command-line flags passed directly to the engine on launch.')}</p>
            </div>
            {argPairs.length > 0 && <div className="native-arg-list" role="list">
              {argPairs.map(pair => {
                const label = [pair.flag, pair.value].filter(Boolean).join(' ');
                return <div className="native-arg-row" role="listitem" key={`${pair.startIndex}-${label}`}>
                  {pair.flag && <code className="native-arg-flag">{pair.flag}</code>}
                  {pair.value !== null && <code className="native-arg-val" title={pair.value}>{formatArgValue(pair.value)}</code>}
                  <button type="button" className="native-arg-remove" aria-label={tr('Remove {0}', [label])} title={tr('Remove {0}', [label])} onClick={() => removeExtraArg(pair.startIndex, pair.count)}><Icon name="x" size={14}/></button>
                </div>;
              })}
            </div>}
            <div className="native-add-row">
              <input className="st-input" dir="ltr" spellCheck={false} aria-label={tr('Extra engine arguments')}
                placeholder={tr('--flag value')} value={newArg} onChange={e => setNewArg(e.target.value)}
                {...ime.events} onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter') { e.preventDefault(); addExtraArg(); } }}/>
              <Btn size="sm" icon="plus" disabled={!newArg.trim()} onClick={addExtraArg}>{tr('Add')}</Btn>
            </div>
          </section>
          <section className="native-settings-group">
            <h3 className="h4">{tr('Custom environment flag')}</h3>
            <div className="native-add-row native-add-row--env">
              <input className="st-input" dir="ltr" spellCheck={false} aria-label={tr('STRATA_ flag name')}
                placeholder="STRATA_MY_FLAG" value={newEnvKey} onChange={e => setNewEnvKey(e.target.value)}
                {...ime.events} onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter') { e.preventDefault(); addCustomEnv(); } }}/>
              <input className="st-input" dir="ltr" spellCheck={false} aria-label={tr('Value')}
                placeholder="1" value={newEnvVal} onChange={e => setNewEnvVal(e.target.value)}
                {...ime.events} onKeyDown={e => { if (ime.owns(e)) return; if (e.key === 'Enter') { e.preventDefault(); addCustomEnv(); } }}/>
              <Btn size="sm" icon="plus" disabled={!newEnvKey.trim()} onClick={addCustomEnv}>{tr('Set')}</Btn>
            </div>
            {extraCustomEnv.map(([name, val]) => <div className="native-setting-row native-flag-row" key={name} data-modified="true">
              <span>
                <span className="native-flag-row__head">
                  <strong>{name}</strong>
                  <span className="native-flag-badge native-flag-badge--active">{tr('Custom')}</span>
                </span>
              </span>
              <div className="native-flag-control">
                <input className="st-input" dir="ltr" aria-label={name} value={val} onChange={e => setEnvEntry(name, e.target.value)}/>
                <IconBtn name="x" size={14} title={tr('Remove {0}', [name])} onClick={() => setEnvEntry(name, null)}/>
              </div>
            </div>)}
          </section>
          <section className="native-settings-group">
            <div className="native-flags-head">
              <h3 className="h4">{tr('Engine flags')} <span className="muted">({filteredFlags.length})</span></h3>
              <div className="native-flags-filters" role="group" aria-label={tr('Filter flags')}>
                {([
                  ['all', 'All'],
                  ['modified', 'Modified'],
                  ['opt-in', 'Opt-in'],
                  ['default', 'Default ON'],
                  ['rollback', 'Rollback'],
                ] as const).map(([key, label]) => <Btn key={key} size="sm" variant={flagFilter === key ? 'primary' : 'ghost'} aria-pressed={flagFilter === key}
                  onClick={() => { setFlagFilter(key); setFlagLimit(40); }}>{tr(label)}</Btn>)}
              </div>
            </div>
            {!filteredFlags.length ? <p className="small muted native-engine-empty" role="status">{tr('No matching parameters')}</p> : <>
              {filteredFlags.slice(0, flagLimit).map(renderExpertFlagRow)}
              {filteredFlags.length > flagLimit && <div className="native-flags-more">
                <Btn size="sm" onClick={() => setFlagLimit(n => n + 60)}>{tr('Show {0} more', [Math.min(60, filteredFlags.length - flagLimit)])}</Btn>
              </div>}
            </>}
          </section>
        </div> : tab === 'json' ? <>
          <p className="small muted">{tr("Engine arguments and STRATA environment flags are editable here. Program paths and network access remain managed by the host.")}</p>
          <textarea ref={jsonEditor} className="st-input native-json" aria-label={tr("Native configuration JSON")} spellCheck={false}
            value={text} onChange={e => { setText(e.target.value); clearFeedback(); }}/>
        </> : <div className="native-mcp-pane"><p className="native-mcp-intro">{tr("Add local programs or HTTP MCP servers. Connected tools can read or change the resources you give them access to. Enable tools in chat when you want the model to use them.")}</p><NativeMcpEditor text={mcp} onChange={value => { setMcp(value); clearFeedback(); }}/><details className="native-mcp-disclosure"><summary><span>{tr("Configuration example")}</span><Icon name="chevron" size={14} className="native-mcp-disclosure__chev"/></summary><div className="native-mcp-disclosure__body"><pre className="native-example">{'{\n  "files": {\n    "command": "npx",\n    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/your/folder"],\n    "disabled": false\n  }\n}'}</pre><p className="xs muted">{tr("Saved credentials are masked. Keep the mask to preserve an existing value; type a new value to replace it.")}</p></div></details></div>}
      </fieldset>
      {footerTarget ? createPortal(footer, footerTarget) : footer}
    </>);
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
    if (field.id === 'glimmer_effort')    // Meta Muse-Glimmer 1.5's four ATEM effort levels (X-High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'xhigh'} options={GLIMMER_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
    if (field.id === 'dsv41_effort')    // DeepSeek-V4.1-Flash-1214's five effort levels (High is the default)
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? 'high'} options={DSV41_EFFORT_CHOICES.map(c => ({ value: c.value, label: tr(c.label) }))} onChange={v => onChange(String(v))}/>;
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
}) {
    const formatted = Array.isArray(value) ? value.join(', ') : '';
    const [draft, setDraft] = useState(formatted);
    // Keep trailing separators while typing, but publish actual edits immediately for Save and close checks.
    const aliases = (input: string) => input.split(',').map(v => v.trim()).filter(Boolean);
    useEffect(() => {
        setDraft(previous => aliases(previous).join(', ') === formatted ? previous : formatted);
    }, [formatted]);
    return <input className="st-input" aria-label={tr(field.label)} disabled={field.supported === false}
        placeholder={tr("chat, coding")} value={draft} onChange={e => {
            setDraft(e.target.value);
            const names = aliases(e.target.value);
            onChange(names.length ? names : null);
        }} onBlur={() => setDraft(formatted)}/>;
}
