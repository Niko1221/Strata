import { DrafterPicker, useDraftInventory, type DraftOption } from './DrafterPicker';
import { profileLabel, profileMemory, starterPle } from '../lib/starter';
import '../styles/model-availability.css';
import { ModelConnections, ModelEngines, ModelTabs, type ModelView } from './ModelTabs';
import { ModelsLoading, ModelsReadError, ModelActionError } from './ModelFeedback';
import { ManagedVersions, ModelLibrary } from './ModelLibrary';
import { contextLabel, validContext, instanceContext, workNotice } from '../lib/model-context';
import { inUse, libraryEntries, localLoadOptions, refreshLibraryEntry, reviewedInstances, savedLoad, type LibraryEntry, type InstalledModel } from '../lib/model-library';
import { gpuUnavailable } from '../lib/model-pick';
import { quantFit, quantReadyIds, quantRecommendations, quantUnavailable } from '../lib/quant-recommendations';
import { tr } from '../lib/i18n';
import { Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { lazyScreen } from '../lib/lazy-screen';
import { Screen } from './layout';
import { VersionPicker, versionName, versionSummaryText } from './VersionPicker';
import { FamilySwitch } from './FamilySwitch';
import { PcComputer } from './PcComputer';
import { cardRoomGb, cardMemoryGb, sharesMemory, contextCacheGb, fitOn, memoryNeeded, vendorName, versionFit } from '../lib/native-fit';
import { contextIsTight, DEFAULT_CONTEXT, openingContext, versionContext } from '../lib/default-context';
import { GpuRoles } from './GpuRoles';
import { fromLegacy, normalize as normalizeRoles, order as roleOrder, recommend as recommendRoles, rows as roleRows, sameRoles, rolesForConfig, savedSelection, layerSplitIssue, layerSplitExample, vramOn, type RoleCard, type Roles } from '../lib/gpu-roles';
import { Btn, Dialog, ErrorNotice, Icon, Select } from './ui';
import { DownloadReview } from './ChatDownloadReview';
import { DownloadGuard, LoadAfterChoice } from './DownloadConfirmation';
import { enqueueCatalogDownload, isActive as isActiveDownload, useDownloads } from '../lib/files';
import { postWithFolderFallback } from '../lib/folder-pick';
import { NativeProgress } from './NativeProgress';
import { useKept } from '../lib/kept-state';
import { ModelLogo } from './ModelLogo';
import { EngineWarning, engineMissing as engineMissingFor } from './EngineWarning';
import { EngineRequiredDialog } from './EngineRequiredDialog';
import { EngineUpdateDialog } from './EngineUpdateDialog';
import { EngineUpdateCard } from './EngineUpdateCard';
import { BenchmarkDialog, type BenchmarkTarget } from './BenchmarkDialog';
import { gb } from '../lib/format';
import { formatGb as sizeGb } from '../lib/quant-picker';
import { NativeDeleteDialog } from './NativeDelete';
import { NativeResetDialog } from './NativeReset';
import { plainFailureText } from '../lib/plain-errors';
import { api } from '../lib/client';
import { go, getState, setSettingsSection, selectRemoteModel, pushToast } from '../lib/store';
import { openChatHistory } from '../lib/chat-history';
import { guardRoute, navigate, useLocation } from '../lib/router';
import { initialModelSelection, versionForParam } from '../lib/models-param';
import { onboardingError } from '../lib/onboarding-download';
import { modelSuggestion, planMatches, planStorage, plannedGb, type ModelOption, type DownloadPlan } from '../lib/discover-actions';
import { instanceReady } from '../lib/no-model';
import { applyNativeEvent, installedListPending, isTp2Active, nativeState, nativeAction, refreshNative, useNative, type ModelExtra, type NativeJob, type NativeState } from '../lib/native';
import { tuneEffective } from '../lib/native-tune';
import { tunedFields } from '../lib/tune-values';
import { shownVision, steadyNoReader } from '../lib/pictures-choice';
import { draftingChoices as draftingOptions, inventoryChoices, resolveDrafter } from '../lib/drafting';
import { ConversationCache } from './ConversationCache';
import { NativeSettingsFile } from './NativeSettingsFile';
import { RunImageModel } from './RunImageModel';
import { IMAGE_GENERATION_VISIBLE } from '../lib/features';
import { useStore } from '../lib/store';
import { NativePresets } from './NativePresets';
import { NativeTuneBadge } from './NativeTuneBadge';
import { V3UpdateCard } from './V3UpdateCard';
import { loadsAsIs, moveNote, movesOnly } from '../lib/load-decision';
import { canApplyRuntimeSettings } from '../lib/load-decision';
import { commitWarning } from '../lib/commit-warning';
import { displayModelTitle, nativeCatalogModels, type CatalogVersion, fetchesPictures, hasKvChoice, HY4_FAMILY, HY4_CONTEXTS, GLIMMER_FAMILY, GLIMMER_CONTEXTS, DSV41_FAMILY, DSV41_CONTEXTS, LING_FAMILY, NEMOCHONK_FAMILY, NEMOCHONK_CONTEXTS, isNativeStrataFamily } from '../lib/native-catalog';
import { GLIMMER_KV_CHOICES, glimmerNotOfferedNote } from '../lib/glimmer-catalog';
import { dsv41NotOfferedNote } from '../lib/dsv41-catalog';
import { nemochonkPeerFallbackNotice, nemochonkNotOfferedNote, nemochonkDraftingWanted, nemochonkDraftFitHardware, nemochonkKeepFitHardware, nemochonkRamKeepGib } from '../lib/nemochonk-catalog';
import { nemochonkPicturesDevice, nemochonkFitHardware, nemochonkPicturesNote } from '../lib/nemochonk-pictures';
import { QWEN4_KV_LABELS, qwen4KvChoices, QWEN4_FAMILY, qwen4Contexts, qwen4LoopReady, qwen4MtpReady, qwen4KvPick, isQwen4GgufBuild, isQwen4CatalogGgufBuild, qwen4RamReserveHint, withWordTable, wordTableShownExtra } from '../lib/qwen4';
import { VersionMemoryTooltip } from './VersionMemoryTooltip';

// Keep the tuning and advanced editor chunks off the library's initial path.
const ModelDiscover = lazyScreen(() => import('./ModelDiscover'), module => module.ModelDiscover);
const NativeTune = lazyScreen(() => import('./NativeTune'), module => module.NativeTune);
const NativeSettings = lazyScreen(() => import('./NativeSettings'), module => module.NativeSettings);

type ReviewedTransfer = Pick<ReturnType<typeof planStorage>, 'folder' | 'required' | 'free'> & {
    gb: number;
    planKey: string;
};

/** Use the running instance for the first line. Only a valid draft may appear on the second. */
export function RunningContext({ version, current, next, notice, tp2 }: { version: string; current?: number; next?: number; notice?: string; tp2?: boolean }) {
    return <div className="model-context-status" role="status">
      <strong>{validContext(current)
        ? tr('Running · {0} · {1} context', [version, contextLabel(current)])
        : `${tr('Running')} · ${version} · ${tr('Current context')} ${tr('unknown')}`}{tp2 ? <span className="version-tag version-tag--tp">TP=2</span> : null}</strong>
      {validContext(next) && next !== current && <span className="muted">{tr('{0} selected for this session.', [contextLabel(next)])}</span>}
      {notice && <span className="muted">{notice}</span>}
    </div>;
}

export function NativeModels({ onOtherModels, onImport }: {
    onOtherModels: () => void;
    onImport?: () => void;
}) {
    const streaming = useStore(s => s.streaming);
    const remoteChat = useStore(s => !!s.remoteModel);
    const native = useNative(), downloads = useDownloads(), imageLibrary = useStore(s => s.imageModels), hardware = useStore(s => s.hardware);
    const queuedCatalogIds = useMemo(() => new Set(downloads.items.filter(isActiveDownload).map(i => i.catalogId).filter((id): id is string => typeof id === 'string' && !!id)), [downloads.items]);
    const [downloadDir, setDownloadDir] = useState<string | undefined>(undefined);
    // The choices are kept while the page is closed (Models -> Monitor -> Models used to start them over and a person lost track of what was downloading).
    const [family, setFamily] = useKept('models.family', ''), [size, setSize] = useKept('models.size', ''), [context, setContext] = useKept('models.context', DEFAULT_CONTEXT), [contextPicked, setContextPicked] = useKept('models.contextPicked', false), [vision, setVision] = useKept('models.vision', 'yes');
    const location = useLocation(), openedFor = useRef('');
    const tab = location.query.get('view');
    const view: ModelView = tab === 'discover' || tab === 'api' || tab === 'engines' ? tab : 'library';
    function setView(next: ModelView) {
        navigate('models', undefined, next === 'library' ? undefined : {view: next});
    }
    const [offer, setOffer] = useState<(ReviewedTransfer & { key: string; revised: boolean; loadAfter: boolean; names?: string[] | null }) | null>(null);
    const [dismissedJob, setDismissedJob] = useState('');
    const [panel, setPanel] = useState(false), [pendingId, setPendingId] = useState('');
    const [closing, setClosing] = useState(false);
    const [downloadJob, setDownloadJob] = useKept('models.downloadJob', { id: '', version: '', label: '' });
    const [confirmDraft, setConfirmDraft] = useState<{model:string; revision?:string; option:DraftOption; cards:string}>();
    const [extra, setExtra] = useState<{entry: LibraryEntry; feature: ModelExtra} | null>(null);
    const [confirmation, setConfirmation] = useState<ModelOption | null>(null);
    const [engineFooter, setEngineFooter] = useState<HTMLDivElement | null>(null);
    const [engineTab, setEngineTab] = useKept('models.engineTab', true);
    const editorState = useRef<(() => 'clean' | 'dirty' | 'saving') | null>(null);
    const editingEngineRef = useRef(false);
    const runEditStateRef = useRef<() => 'clean' | 'dirty' | 'saving'>(() => 'clean');
    const resetRunDraftRef = useRef<() => void>(() => {});
    const [savingRun, setSavingRun] = useState(false);
    const [discard, setDiscard] = useState<(() => void) | null>(null);
    // The host can reuse an instance id across restarts. Track the launch that needs a reload.
    const [reloads, setReloads] = useKept<Record<string, string>>('models.reloads', {});
    function currentEditState(): 'clean' | 'dirty' | 'saving' {
        return (editingEngineRef.current ? editorState.current?.() : runEditStateRef.current()) ?? 'clean';
    }
    function leaveEditor(action: () => void) {
        const editState = currentEditState();
        if (editState === 'saving') return;
        if (editState === 'dirty') setDiscard(() => action);
        else action();
    }
    useLayoutEffect(() => {
        if (!panel) return;
        return guardRoute((previous, next) => {
            const editState = currentEditState();
            if (!editState || editState === 'clean' || previous.hash === next.hash) return false;
            history.replaceState(history.state, '', previous.hash);
            if (editState === 'dirty') setDiscard(() => () => {
                history.replaceState(history.state, '', next.hash);
                window.dispatchEvent(new HashChangeEvent('hashchange'));
            });
            return true;
        });
    }, [panel]);
    const tuningPage = location.route === 'tuning';
    useEffect(() => { if (view === 'engines') setPanel(false); }, [view]);
    const configuring = panel || tuningPage;
    const manual = useStore(s => s.setup?.choices?.onboarding?.manual ?? false);
    const [expert, setExpert] = useKept('models.expert', manual || location.route === 'tuning'), [multiple, setMultiple] = useKept('models.multiple', false), [roles, setRoles] = useKept<Roles | null>('models.roles', null), [kv, setKv] = useKept('models.kv', 'int8'), [lowRam, setLowRam] = useKept('models.lowRam', 'auto'), [split, setSplit] = useKept('models.split', 'auto'), [nvlink, setNvlink] = useKept('models.nvlink', false), [tpMode, setTpMode] = useKept<'auto' | 'on' | 'off'>('models.tpMode', 'auto');
    const [resourceProfileAny, setResourceProfileAny] = useKept<'work' | 'performance'>('models.profile', 'work'), [nemoProfile, setNemoProfile] = useKept<'work' | 'performance'>('models.profile.nemochonk', 'performance');
    // Keep both Drafting controls alive as long as the applied settings signature.
    const [drafting, setDrafting] = useKept('models.drafting', 'auto'), [preferredLayer, setLingMtp] = useKept('models.lingMtp', 'auto');
    // #8350: Loop (Qwen4) and the Ling expert skip are kept the same way, or leaving Models and coming back showed Loop Off again.
    const [lingSkip, setLingSkip] = useKept('models.lingSkip', 'off'), [q4Loop, setQ4Loop] = useKept('models.q4Loop', 'off'), [q4Ple, setQ4Ple] = useKept('models.q4Ple', 'default');        // Ling-3.2-Air's draft layer: auto (the family default), on, off; its expert skip: off (the default) or medium (--skip-tau 0.05)
    const [pending, setPending] = useState(false), [error, setError] = useState(''), [plan, setPlan] = useState<Record<string, any> | null>(null), [drafterGb, setDrafterGb] = useState<number | null>(null), [loadedError, setLoadedError] = useState(''), [tuneOpen, setTuneOpen] = useState(false), [jobId, setJobId] = useKept('models.job', ''), [manage, setManage] = useState(false);
    const chatAtLaunch = useRef<{id: string; session: ReturnType<typeof getState>['activeSession']; remote: ReturnType<typeof getState>['remoteModel']} | null>(null);
    function followLaunch() {
        const {activeSession: session, remoteModel: remote} = getState();
        return (id: string) => {
            chatAtLaunch.current = {id, session, remote};
            setJobId(id);
        };
    }
    const [toastedJob, setToastedJob] = useKept('models.toasted', ''), [appliedSig, setAppliedSig] = useKept('models.applied', '');
    const presetPending = useRef(false), visionPicks = useRef(new Map<string, string>());   // Read pictures per version: what the person set, or what the version opened with; later reports of the host never overwrite it
    const [deleting, setDeleting] = useState<string | null>(null), [resetting, setResetting] = useState<string | null>(null);
    const [enginePrompt, setEnginePrompt] = useState<LibraryEntry | null>(null);
    const [benchmarkTarget, setBenchmarkTarget] = useState<BenchmarkTarget | null>(null);
    const families = useMemo(() => nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models),
        [native?.catalog?.families, native?.installed?.models]);
    const downloadedCount = useMemo(() => {
        if (!native) return 0;
        const { running: r, downloaded: d } = libraryEntries(native, families);
        return r.length + d.length;
    }, [native, families]);
    const libraryWarningFamily = useMemo(() => {
        if (!native) return undefined;
        const { running: r, downloaded: d } = libraryEntries(native, families);
        const entries = [...r, ...d];
        if (!entries.length) return undefined;
        const missing = entries.find(e => engineMissingFor(native, e.family?.family ?? e.version?.sourceFamily));
        if (missing) return missing.family?.family ?? missing.version?.sourceFamily;
        return entries[0].family?.family ?? entries[0].version?.sourceFamily;
    }, [native, families]);
    // A background catalog refresh must never substitute another version or unmount a dirty editor.
    const [target, setTarget] = useState<{ group: typeof families[number]; version: CatalogVersion; saved?: InstalledModel } | null>(null);
    const restoreManage = useRef(false);
    function pinVersion(id: string) {
        const group = families.find(f => f.sizes.some(v => v.id === id));
        const version = group?.sizes.find(v => v.id === id);
        if (!group || !version) return false;
        if (panel && selectedSize && selectedSize.id !== id && !lostTarget && !active)
            comparisons.current.set(selectedSize.id, currentDraft);
        setTarget({group, version, saved: native?.installed?.models.find(s => s.model === id)});
        setFamily(group.family); setSize(id);
        setError(''); setLoadedError(''); setOffer(null); setDownloadDir(undefined);
        return true;
    }
    function configure(version: CatalogVersion) {
        if (pinVersion(version.id)) setPanel(true);
    }
    function closePanel() {
        comparisons.current.clear();
        setClosing(false); setPanel(false); setOffer(null); setPlan(null); setDownloadDir(undefined);
        setTarget(null);
        if (location.query.get('from') === 'chat' && location.param !== 'local-import') {
            go('chat', getState().activeSession ?? undefined);
        } else if (location.param) setView(view);
    }
    useEffect(() => {
        if (!panel && restoreManage.current) {
            restoreManage.current = false;
            document.querySelector<HTMLElement>('[data-manage]')?.focus();
        }
    }, [panel]);
    // #7014: opened from a picker row (#/models/<id>): that version is selected once per link, never again over what the person picks afterwards.
    useEffect(() => {
        if (location.route === 'tuning') setExpert(true);
    }, [location.route, setExpert]);
    useEffect(() => {
        const wanted = location.route === 'models' ? versionForParam(families, location.param) : null;
        if (!location.param) openedFor.current = '';
        if (!wanted || openedFor.current === wanted.id) return;
        openedFor.current = wanted.id;
        if (pinVersion(wanted.id)) setPanel(true);
    }, [location.route, location.param, families]);
    const pinned = panel && target?.version.id === size ? target : null;
    const liveGroup = families.find(f => f.family === family || f.sizes.some(s => s.sourceFamily === family));
    const liveSize = liveGroup?.sizes.find(s => s.id === size);
    const liveSaved = native?.installed?.models.find(m => m.model === size);
    const lostTarget = !!pinned && (
        !liveSize || liveSize.sourceFamily !== pinned.version.sourceFamily || liveSize.model !== pinned.version.model ||
        !!liveSize.custom !== !!pinned.version.custom || (pinned.saved && (!liveSaved || pinned.saved.config !== liveSaved.config))
    );
    const selectedFamily = lostTarget ? pinned?.group : liveGroup ?? (!panel ? families.find(f => f.sizes.length) : undefined);
    const selectedSize = lostTarget ? pinned?.version : liveSize ?? (!panel ? selectedFamily?.sizes[0] : undefined);
    // Keep an installed identity even if a new download finished while its panel was open.
    useEffect(() => {
        if (pinned && !lostTarget && !pinned.saved && liveSaved) setTarget({...pinned, saved: liveSaved});
    }, [pinned, lostTarget, liveSaved]);
    const isHy4Selected = isNativeStrataFamily(selectedFamily?.family);        // Hy4-Flash, Inkling-2-Mini or Ling-3.2-Air: a native program, none of the Flash-Next options
    const isGlimmerSelected = selectedFamily?.family === GLIMMER_FAMILY;
    const isDsv41Selected = selectedFamily?.family === DSV41_FAMILY;
    const glimmerKvChoices: readonly string[] = selectedSize?.glimmer?.kv_choices?.length ? selectedSize.glimmer.kv_choices : GLIMMER_KV_CHOICES;
    const glimmerKv = glimmerKvChoices.includes(kv) ? kv : 'auto';
    const isNemoSelected = selectedFamily?.family === NEMOCHONK_FAMILY, isLingSelected = selectedFamily?.family === LING_FAMILY || isNemoSelected, ling = isLingSelected ? selectedSize?.ling32 ?? selectedSize?.nemochonk ?? null : null;        // NemoChonk-Nano-95B-A7B reads like Ling here (engine places the experts, one DMTP5 draft shard); its catalog row is size.nemochonk
    // NemoChonk opens on Full performance (owner rule 12-19): its own remembered choice, the other models keep theirs
    const resourceProfile = isNemoSelected ? nemoProfile : resourceProfileAny, setResourceProfile = isNemoSelected ? setNemoProfile : setResourceProfileAny;
    const isQ4Selected = selectedFamily?.family === QWEN4_FAMILY, q4 = isQ4Selected ? selectedSize?.qwen4 ?? null : null, q4Own = isQ4Selected && !selectedSize?.custom, q4LoopReady = q4Own && qwen4LoopReady(selectedSize?.model, q4?.backend), q4Kv = isQ4Selected ? qwen4KvPick(selectedSize?.model, q4?.backend, kv, q4?.kv_choices, q4?.kv) : kv;        // Qwen4-35B-A3B: Loop (2 steps) is for Strata's own quantization only
    const q4NoEngine = !!q4 && q4.engine_exists === false;
    // The word table (PLE) choice of a kquants build or GSQ-RCO-IQ3_S (Control's ple_options; none elsewhere): Standard (the default) or Full precision (BF16). A change goes through setup, which downloads only the missing table.
    const q4IsGguf = isQwen4GgufBuild(selectedSize?.model) || isQwen4CatalogGgufBuild(selectedSize?.model);
    const q4PleOptions = q4Own && q4IsGguf ? q4?.ple_options ?? [] : [];
    // Drafting for Qwen4 and Ling: their draft layer (MTP). Qwen4: off while the engine has none for this build, or while Loop (2 steps) is on (qwen4_family.loop_drops_mtp: a Mac tier keeps it)
    const q4MtpReady = !!q4 && qwen4MtpReady(selectedSize?.model, undefined, q4.backend), q4MtpPaused = q4MtpReady && q4Own && q4LoopReady && q4Loop === 'on' && (q4IsGguf || q4?.backend !== 'metal');
    const draftLayerShown = (!!q4 && q4.engine_exists !== false) || (!!ling && ling.engine_exists !== false && !ling.mac), draftLayerLocked = !!q4 && (!q4MtpReady || q4MtpPaused);
    // 0.2.33 (owner: "make sure everyone can select DFlash2 if they want"): every Qwen4 build lists DFlash2; where this PC cannot run it the entry is disabled with Control's one line why (q4.dflash2_note), never hidden
    const q4Dflash2Ready = !!q4 && q4.dflash2_ready === true, draftLayerChoices = q4 ? ['auto', 'on', 'dflash2', 'off'] : ['auto', 'on', 'off'];
    const q4Dflash2Note = !!q4 && !q4Dflash2Ready ? (q4.dflash2_note || "DFlash2 isn't available on this card yet.") : null;
    // where it can be chosen but was measured slower than the MTP here (Pascal, 0.2.33): the entry says so, and the line shows while DFlash2 is the choice
    const q4Dflash2Hint = q4Dflash2Ready && q4?.dflash2_hint ? q4.dflash2_hint : null;
    // Never pass a hidden preference to the plan, install or load. Loop can pause
    // a selection without forgetting it when the person switches Loop off again.
    const lingMtp = draftLayerLocked ? 'off' : (!q4Dflash2Ready && preferredLayer === 'dflash2' ? 'auto' : preferredLayer);

    const draftLayerWords: Record<string, string> = { auto: 'Auto (recommended)', on: 'MTP', off: 'Off', dflash2: 'DFlash2' };
    // No engine for this computer in this release (offered or shipped false): nothing to load or download.
    const notOffered = isNemoSelected ? nemochonkNotOfferedNote(selectedSize) : isGlimmerSelected ? glimmerNotOfferedNote(selectedSize)
        : isDsv41Selected ? dsv41NotOfferedNote(selectedSize) : null;
    const lingNoEngine = !!ling && ling.engine_exists === false;        // this make of card has no Ling engine yet (Intel until SYCL exists): the download would be for nothing
    const isGgufSelected = selectedFamily?.family === HY4_FAMILY && selectedSize?.format === 'gguf';
    const installed = lostTarget ? pinned?.saved : native?.installed?.models.find(m => m.model === selectedSize?.id), listPending = installedListPending(native);
    const showEngineTabs = panel && expert && !!installed && !tuningPage;
    const editingEngine = showEngineTabs && engineTab;
    // The sizes this model offers for the conversation context; it opens at 128K (or its largest size when that is smaller).
    const contextList = (isQ4Selected ? (q4?.contexts?.length ? q4.contexts : qwen4Contexts(selectedSize?.model)) : null) ?? (isGlimmerSelected ? selectedSize?.glimmer?.contexts ?? [...GLIMMER_CONTEXTS] : null)
        ?? (isDsv41Selected ? selectedSize?.dsv41?.contexts ?? [...DSV41_CONTEXTS] : null)
        ?? (isGgufSelected ? [...HY4_CONTEXTS] : null)
        ?? (isNemoSelected ? [...NEMOCHONK_CONTEXTS] : null) ?? native?.catalog?.contexts ?? [8192, 32768, 65536, 131072, 262144];        // Qwen4: its own menu, one maximum per source (qwen4_fit.contexts_for: UD GGUF up to 1M, .strata up to 512K)
    const top = isQ4Selected && contextList.length ? Math.max(...contextList) : 0;
    // Open and revert to the same legal window if this build now has a lower maximum.
    const savedContext = Math.min(openingContext(installed?.context, contextList), top || Infinity);
    useEffect(() => { if (top && context > top) setContext(top); }, [top, context]);
    // The model that is running is shown as running, with Unload: not offered for loading again.
    const downloaded = native?.installed?.models ?? [], allSizes = families.flatMap(f => f.sizes);
    // A DeepSeek model of an earlier Strata (Control: no longer run): one line with where its files are, nothing to load or delete here.
    const retiredModels = downloaded.filter(m => m.retired);
    // This computer for the fit figures: the biggest usable graphics card, or the ones chosen under Expert settings.
    const engineVendor = native?.hardware?.engine_vendor ?? null, roleCards: RoleCard[] = roleRows(native?.hardware?.gpus as RoleCard[] | undefined, engineVendor);
    const pcGpus = roleCards.filter(g => g.usable !== false);
    const pcRam = native?.hardware?.ram_gb || hardware?.memory.totalGb || null;
    // Account for actual placements separately from the launch override. Main is last.
    const loaded = (configuring ? native?.instances ?? [] : []).filter(i => i.status === 'ready' || i.status === 'loading');
    const loadedModels = loaded.flatMap(i => {
        const s = allSizes.find(v => v.id === i.model);
        if (!s || !pcRam) return [];
        const ids = i.gpus.length ? i.gpus : pcGpus.length === 1 ? [pcGpus[0].index] : [];
        const cards = ids.map(id => pcGpus.find(g => g.index === id)).filter(g => !!g);
        const capacity = cards.reduce((n, c) => n + cardMemoryGb(c), 0);
        const current = downloaded.find(m => m.model === i.model);
        const fit = fitOn(s, { ram_gb: pcRam, vram_gb: capacity }, current?.draftLayer !== false,
            {context: i.context ?? current?.context ?? 32768, kv: current?.kv});
        const label = i.label.toLowerCase().includes(s.model.toLowerCase()) ? i.label : `${i.label} · ${s.model}`;
        return [{id: i.model, label, fit, cards, capacity}];
    });
    const keptModels = expert && multiple ? loadedModels.filter(i => i.id !== selectedSize?.id) : [];
    const keptRam = keptModels.reduce((n, u) => n + u.fit.ramUseGb, 0);
    // Without per-device telemetry, apportion a split model by each card's share of the budget.
    const keptVramOn = (cards: number[]) => keptModels.reduce((n, u) => !u.capacity ? n : n +
        u.fit.vramUseGb * u.cards.reduce((sum, c) => sum + (cards.includes(c.index) ? cardMemoryGb(c) : 0), 0) / u.capacity, 0);
    // The versions that are really on this computer: a config whose files are all there (every part of a model in parts).
    const readyIds = useMemo(() => quantReadyIds(native), [native]);
    // A bare quant name can occur in several editions. Keep progress tied to its source.
    const jobLabel = (j: NativeJob) => {
        const version = allSizes.find(v => v.id === j.model) ??
            allSizes.find(v => !v.custom && v.model === j.model && v.sourceFamily === j.family);
        const group = version && families.find(x => x.sizes.includes(version));
        return version ? [group?.title, versionName(version)].filter(Boolean).join(' · ') : '';
    };
    const running = native?.instances.filter(i => i.status === 'ready') ?? [];
    const loadedIds = useMemo(() => new Set(running.map(i => i.model)), [native?.instances]);
    const loadingIds = useMemo(() => new Set((native?.instances ?? []).filter(i => i.status === 'loading').map(i => i.model)), [native?.instances]);
    const loadedSelected = running.find(i => i.model === selectedSize?.id && i.id === native?.defaultId)
        ?? running.find(i => i.model === selectedSize?.id);
    const loadedCommit = commitWarning(loadedSelected?.metrics?.engine);   // #1607: the engine says the Windows commit limit is close
    // What the running model was really started with is what the page shows: after Load the highlight must still be the profile that was applied.

    // After a tuning, Expert mode shows the values the tuning set (the active preset's), not the ones the model was prepared with.
    const [tunedNow, setTunedNow] = useState<{ name: string; fields: ReturnType<typeof tunedFields> } | null>(null);
    useEffect(() => {
        if (!configuring || editingEngine || !selectedSize || !installed?.ready || isHy4Selected) { setTunedNow(null); return; }
        let alive = true;
        tuneEffective(selectedSize.id, resourceProfile, selectedSize.images ? vision : 'no').then(t => { if (alive) setTunedNow(t.applied && t.preset ? { name: t.preset.name, fields: tunedFields(t.changed) } : null); }).catch(() => { if (alive) setTunedNow(null); });
        return () => { alive = false; };
    }, [configuring, editingEngine, selectedSize?.id, installed?.ready, resourceProfile, vision, native?.jobs.filter(j => j.state === 'done').length]);
    useEffect(() => { if (tunedNow?.fields.kv) setKv(tunedNow.fields.kv as typeof kv); if (tunedNow?.fields.lowRam) setLowRam(tunedNow.fields.lowRam as typeof lowRam); }, [tunedNow]);
    const active = native?.jobs.find(j => j.state === 'running');
    // Catalog groups share quantization names. A remembered job must still belong
    // to the selected version; another family's failure stays in diagnostics.
    const selectedJob = (j: NativeJob) => !!selectedSize && (j.model === selectedSize.id ||
        (!selectedSize.custom && j.model === selectedSize.model && j.family === selectedSize.sourceFamily));
    const startedJob = native?.jobs.find(j => j.id === jobId);
    const job = native?.jobs.find(j => j.id === jobId && selectedJob(j)) ??
        native?.jobs.filter(j => ['load', 'install'].includes(j.kind) && selectedJob(j)).at(-1);
    // This model can read pictures but the installed engine has no picture reader: pictures run off for now, nothing is saved, and the row says nothing wordy.
    // While a job runs the host is busy and its picture-reader probe can drop out for a moment: the checkbox then keeps what it showed, so the person's choice never flickers.
    const noReaderNow = !!selectedSize?.imagesCapable && !selectedSize.images, noReaderSeen = useRef({ id: '', value: false });
    noReaderSeen.current = steadyNoReader(noReaderNow, !!active, noReaderSeen.current, selectedSize?.id ?? '');
    const noReader = noReaderSeen.current.value;
    // Graphics cards (strata_control/gpu_fit.py: the one rule of the app, the Terminal and setup): the recommended option is pre-selected, the person may pick another
    // A card a loaded model already uses (a second model on it usually does not fit): said on its row, and not the pre-selected one while another is free.
    const usedBy = (cards: number[]) => (native?.instances ?? []).filter(i => i.status !== 'error' && i.model !== selectedSize?.id && i.gpus.some(g => cards.includes(g))).map(i => i.label);
    // Main / Helper / Off per card (src/lib/gpu-roles.ts, strata_control/gpu_roles.py): the recommendation until the person changes a role; a loaded model shows what it was started with.
    // With Run multiple models, a card another loaded model already uses starts Off for this one (while a free card exists).
    const busy = (i: number) => expert && multiple && usedBy([i]).length > 0, freeCards = roleCards.filter(c => c.usable !== false && !busy(c.index));
    const selectedMemoryGb = configuring && selectedSize ? memoryNeeded(selectedSize) || null : null;
    const recOpts = { modelMemoryGb: selectedMemoryGb };
    const recommended = freeCards.length && freeCards.length < roleCards.length ? { ...recommendRoles(freeCards, engineVendor, recOpts), roles: { ...Object.fromEntries(roleCards.map(c => [c.index, 'off'])), ...recommendRoles(freeCards, engineVendor, recOpts).roles } as Roles } : recommendRoles(roleCards, engineVendor, recOpts);
    const loadedRoles = loadedSelected && roleCards.length > 1 ? fromLegacy(loadedSelected.gpus, roleCards, 'as_given') : null;
    // #6117: the cards the model was last started with (its run config's gpu_roles) are what a Load keeps while the page asks for the recommendation, so the box shows
    // them: it said "Recommended" and the Load ran on one card. Back to recommended, and a pick equal to the recommendation, are then sent as a choice that replaces them.
    const {roles: savedRoles, invalid: invalidSaved} = rolesForConfig(installed, roleCards);
    const saved = savedSelection(installed?.gpuRoles, roleCards, installed?.gpu, installed?.gpuOrder);
    const savedConflict = !!saved?.conflict && !roles && (!loadedRoles || sameRoles(loadedRoles, saved.roles));
    const effectiveRoles: Roles = roles ? normalizeRoles(roles, roleCards) : loadedRoles ?? savedRoles ?? recommended.roles;
    const customRoles = !sameRoles(effectiveRoles, recommended.roles);
    const changeRoles = (next: Roles) => setRoles(next);
    const backToRecommended = () => { setRoles(recommended.roles); setSplit('auto'); };
    const chosenCards = roleOrder(effectiveRoles, roleCards);
    const peerNotice = isNemoSelected ? nemochonkPeerFallbackNotice(selectedSize?.nemochonk, chosenCards.length) : null;
    const cardsGpus = roleCards.length > 1 || roles ? chosenCards : [];
    const nvlinkOffered = roleCards.length > 1 && cardsGpus.length >= 2 && engineVendor === 'nvidia' && (isQ4Selected || !isHy4Selected);
    const tpVendor = vendorName(engineVendor || pcGpus[0]?.vendor || roleCards[0]?.vendor);
    const tpOffered = roleCards.length > 1 && cardsGpus.length >= 2 && (
        (tpVendor === 'nvidia' && (isQ4Selected || isNemoSelected || isGlimmerSelected || isDsv41Selected)) ||
        (tpVendor === 'amd' && isDsv41Selected)
    );
    const pcGpu = pcGpus.find(g => g.index === chosenCards.at(-1));
    const pcVram = cardRoomGb(pcGpu ? [pcGpu] : []);
    const splitValue = expert && !isHy4Selected && cardsGpus.length > 1 ? split.trim() || 'auto' : 'auto';
    const splitError = layerSplitIssue(splitValue, cardsGpus.length);
    const savedDeviceMissing = invalidSaved && !roles && !!pcGpus.length;
    const deviceError = savedDeviceMissing ? 'The saved GPU selection is unavailable.' :
        !chosenCards.length && roleCards.length ? 'Select a compatible GPU to load this model.' : splitError;
    const selectionExplicit = !!roles || splitValue !== 'auto' ||
        (expert && cardsGpus.length > 1 && !!installed?.layerSplit && installed.layerSplit !== splitValue);
    const fitHardware = {shared: !!pcGpu && sharesMemory(pcGpu), gpuLimit: pcGpu?.unified_gb || pcGpu?.vram_gb || undefined,
        ram_gb: pcRam ? Math.max(0, pcRam - keptRam) : pcRam,
        vram_gb: Math.max(0, (chosenCards.length > 1 ? vramOn(effectiveRoles, roleCards) : pcVram) - keptVramOn(chosenCards))};
    const labelHardware0 = fitHardware;
    const nemoPictures = isNemoSelected && !!selectedSize?.images && !noReader && vision !== 'no' ? nemochonkPicturesDevice(pcGpu, vision, pcGpu ? sharesMemory(pcGpu) : selectedSize?.nemochonk?.unified, selectionExplicit ? undefined : selectedSize?.nemochonk?.vision_device) : null;
    // Fast Partial-MTP uses 0.35 GiB when drafting is on. Auto follows the hardware default.
    // Full performance keeps 2 GiB of RAM free, Leave room for my work 20 % (5 to 8 GiB): the only memory held back from the fit (the card is the experts' whole); the reader and the draft shard count at their real sizes
    const labelHardwareKept = isNemoSelected ? nemochonkKeepFitHardware(labelHardware0, nemochonkRamKeepGib(resourceProfile, pcRam, null)) : labelHardware0;
    const labelHardware = isNemoSelected ? nemochonkDraftFitHardware(nemoPictures ? nemochonkFitHardware(labelHardwareKept, nemoPictures) : labelHardwareKept, nemochonkDraftingWanted(lingMtp, selectedSize?.nemochonk?.dmtp5)) : labelHardware0;
    // the card's download total and memory line follow the chosen word table (lib/qwen4.ts withWordTable: Control's figures, the same plan as setup)
    const q4Figures = withWordTable({ downloadGb: selectedSize?.download_gb ?? null, remainingGb: selectedSize?.remaining_download_gb ?? null, fit: configuring && selectedSize && !isQ4Selected ? fitOn(selectedSize, labelHardware, true, { context, kv: q4Kv }) : null }, q4PleOptions, q4Ple);
    // Qwen4 supplies its own memory plan. Only show figures for the context and cache it planned.
    const plannedBudget = configuring && selectedSize && q4 && context === (q4.context ?? DEFAULT_CONTEXT) &&
        q4Kv === (q4.kv ?? 'int8') && quantFit(selectedSize, native, {context, kv:q4Kv, ple:q4Ple}, labelHardware) === 'fits'
        ? profileMemory(selectedSize, q4Ple) : null;
    const q4Budget = plannedBudget && q4?.mode === 'hybrid'
        ? { gpu:Math.min(plannedBudget.gpu, fitHardware.vram_gb), ram:plannedBudget.ram + Math.max(0, pcVram - fitHardware.vram_gb) }
        : plannedBudget;
    // How the chosen version sits on this computer (the same rule as the version list): the page says a word only for "may run slower".
    const fitState = configuring && selectedSize ? versionFit(selectedSize, labelHardware, { context, kv: q4Kv }) : 'unknown';
    // A layer split written for another number of cards no longer fits: back to automatic.
    useEffect(() => { if (cardsGpus.length <= 1 && split !== 'auto') setSplit('auto'); }, [cardsGpus.length]);
    // Drafting (which drafter guesses ahead): a choice exists only for Qwen3.8-Flash-Next (the qwen and gyro families) on a computer whose engine can run DFlash2; every other model has no dropdown.
    const draftingChoices = selectedSize ? draftingOptions(selectedSize.sourceFamily ?? selectedFamily?.family, native?.capabilities?.dflash2) : null;
    // Control's plan says the all-cards split engine takes an Auto start on this computer (it runs the MTP draft layer); it needs two or more cards, so one card chosen in the roles is not it.
    const splitCards = native?.capabilities?.dflash2Split === true && cardsGpus.length !== 1;
    // The drafter this run loads (one per run): the fit and the plan use its graphics memory (DFlash2 0.89 GB, MTP 1.08 GB).
    const nowDrafter = draftingChoices ? resolveDrafter(drafting, selectedSize?.sourceFamily ?? selectedFamily?.family, native?.capabilities?.dflash2, splitCards) : 'mtp';
    // DFlash2 with the converted pack (the selector as Q4_0 rows) takes 175 MiB less graphics memory: the fit says the true number (Control's `selq4`, strata_control/drafting.py vram_gb).
    const fitDrafter = nowDrafter === 'dflash2' && native?.capabilities?.dflash2Selq4 === true ? 'dflash2_selq4' : nowDrafter;
    const draftingWords: Record<string, string> = { auto: 'Auto (recommended)', mtp: 'MTP', dflash2: 'DFlash2', off: 'Off' };
    const companionDraft = isDsv41Selected ? 'dspark' : isGlimmerSelected ? 'dflash2' : undefined;
    const usesLayer = !draftingChoices && (draftLayerShown || !!companionDraft);
    const hyDraft = isGgufSelected && !!installed;
    const inkDraft = selectedFamily?.family === 'inkling-2-mini' && !!installed;
    const hasDraftChoice = !!draftingChoices || usesLayer || hyDraft || inkDraft;
    const draftInventory = useDraftInventory(configuring && !closing && hasDraftChoice && !isLingSelected &&
        !lostTarget && native?.packaged && installed?.ready ? installed.model : undefined,
        installed?.readiness?.revision, cardsGpus, !!active);
    const draftLabels: Record<string,string> = usesLayer ? {...draftLayerWords, ...(companionDraft ? {on: isDsv41Selected ? 'DSpark-3' : 'DFlash2'} : {})}
        : {...draftingWords, 'dfly2.1': 'DFly2.1', dfly: 'DFly'};
    const draftValue = usesLayer ? (isQ4Selected && !draftLayerLocked && installed && preferredLayer === 'dflash2' ? preferredLayer : lingMtp) : inkDraft && drafting === 'dspark' ? 'dflash2' : drafting;
    const draftChoices = usesLayer ? draftLayerChoices : inventoryChoices(
        draftingChoices ?? (hyDraft ? ['auto','mtp','dfly2.1','off'] : inkDraft ? ['auto','dflash2','off'] : null),
        draftInventory.data?.options, draftValue);
    const selectedDraftId = draftValue === 'on' ? companionDraft ?? 'mtp' : draftValue;
    const option = draftInventory.data?.options.find(row => row.id === selectedDraftId);
    const explicitDraft = !!draftChoices && !['auto','off'].includes(draftValue);
    const draftBlocked = explicitDraft && (option?.state === 'unavailable' || draftInventory.pending || draftInventory.error ||
        (!!draftInventory.data && !option) || (isQ4Selected && selectedDraftId === 'dflash2' && !q4Dflash2Ready));
    const getDraft = option?.state === 'download' && installed && !active ? option : undefined;
    const values = {
        family: selectedSize?.sourceFamily, model: selectedSize?.model, context,
        vision: selectedSize?.images ? vision : 'no',
        kv: isQ4Selected ? q4Kv : isGlimmerSelected ? glimmerKv : hasKvChoice(selectedFamily?.family) || isGgufSelected ? kv : 'int8',
        low_ram: isHy4Selected ? 'auto' : lowRam, resourceProfile,
        ...(cardsGpus.length > 1 ? {gpus: cardsGpus.join(',')} : cardsGpus.length === 1 ? {gpu: cardsGpus[0]} : {}),
        ...(selectionExplicit ? {gpuRoles: effectiveRoles} : {}),
        ...(splitValue !== 'auto' ? {layerSplit: splitValue} : {}),
        loadAfter: false, multiple: expert && multiple,
    };
    const downloadValues = { ...values, ...(downloadDir ? { data_dir: downloadDir } : {}), ...(draftingChoices ? { drafting } : {}), ...((isLingSelected || (isQ4Selected && qwen4MtpReady(selectedSize?.model, undefined, selectedSize?.qwen4?.backend))) && lingMtp !== 'auto' ? (isQ4Selected && q4Dflash2Ready && lingMtp === 'dflash2' ? { drafting: 'dflash2' } : { mtp: lingMtp }) : {}), ...(q4LoopReady && q4Loop === 'on' ? { loop: 'on' } : {}), ...(q4PleOptions.length ? { ple: q4Ple } : {}), ...(isLingSelected && lingSkip === 'medium' ? { ling_skip: lingSkip } : {}), vision: selectedSize?.images && vision !== 'no' ? 'yes' : 'no', loadVision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked ? { contextChosen: true } : {}), ...(nvlinkOffered && nvlink ? { nvlink: true } : {}), ...(tpOffered && tpMode !== 'auto' ? { tp: tpMode } : {}) };
    function openingVersion(groups: typeof families) {
        if (!native) return;
        const versions = groups.flatMap(group => group.sizes);
        const current = native.instances.find(i => i.id === native.defaultId && i.status !== 'error');
        const available = versions.filter(v => !quantUnavailable(v, native));
        const pick = groups.map(group => {
            const goals = quantRecommendations(group.sizes, native);
            return group.sizes.find(v => goals.get(v.id) === 'system');
        }).find(Boolean);
        const alt = modelSuggestion(native, groups)?.alternative;
        return versions.find(v => v.id === current?.model)
            ?? versions.find(v => v.id === native.lastLoadedModel)
            ?? (pick && readyIds.has(pick.id) ? pick : available.find(v => readyIds.has(v.id)))
            ?? pick
            ?? available.find(v => v.files_on_disk)
            ?? available.find(v => v.id === alt?.id && quantFit(v, native) === 'fits')
            ?? available.find(v => quantFit(v, native) === 'fits')
            ?? available[0];
    }
    useEffect(() => {
        if (!native?.catalog || listPending || family || openedFor.current) return;
        const wanted = location.route === 'models' ? versionForParam(families, location.param) : null;
        if (wanted) return;
        const current = native.instances.find(i => i.id === native.defaultId && i.status !== 'error');
        const pick = initialModelSelection(families, {
            currentModel: current?.model ?? null,
            lastLoadedModel: native.lastLoadedModel,
            readyIds,
            recommendation: native.catalog.recommendation,
        });
        if (pick) {
            setFamily(pick.family);
            setSize(pick.sizeId);
            return;
        }
        const first = openingVersion(families);
        if (!first) return;
        const group = families.find(f => f.sizes.includes(first));
        if (group) {
            setFamily(group.family);
            setSize(first.id);
        }
    }, [native?.catalog, listPending, native?.lastLoadedModel, location.route, location.param]);
    // The version that is selected: a model already on this PC shows the settings it was prepared with (so loading it never asks to download);
    // a model that is not yet downloaded starts with Read pictures ON (owner rule: pictures on by default). This runs when the SELECTION or the
    // installed settings change, not when the page opens again: coming back from another tab keeps what was chosen.
    // Only keep the small run form while comparing versions in this drawer.
    // Reconcile against saved values, not poll object identity or live token counts.
    const sig = [installed ? 'have' : 'new', selectedSize?.id, installed?.config, installed?.ready,
        installed?.context, installed?.contextChosen, installed?.kv, installed?.lowRamMode, installed?.drafting,
        installed?.lingMtp, installed?.lingSkip, installed?.q4Loop, installed?.q4Ple, installed?.layerSplit,
        installed?.resourceProfile, installed?.visionPrepared, installed?.readiness?.missing, installed?.visionDevice, loadedSelected?.loadedAt,
        loadedSelected?.resourceProfile, loadedSelected?.gpus, JSON.stringify(savedRoles), q4?.backend, q4Dflash2Ready, native?.capabilities?.dflash2].join('|');
    const currentDraft = { sig, context, contextPicked, vision, kv, lowRam, drafting, preferredLayer,
        lingSkip, q4Loop, q4Ple, resourceProfile, roles, split };
    const comparisons = useRef(new Map<string, typeof currentDraft>());
    useLayoutEffect(() => {
        if (!selectedSize || lostTarget || sig === appliedSig) return;
        setAppliedSig(sig);
        const previous = comparisons.current.get(selectedSize.id);
        comparisons.current.delete(selectedSize.id);
        if (presetPending.current) {
            presetPending.current = false;
            setDrafting(installed?.drafting ?? 'auto');
            setLingMtp(installed?.lingMtp ?? 'auto');
            setLingSkip(installed?.lingSkip ?? 'off');
            setQ4Loop(installed?.q4Loop ?? 'off');
            setQ4Ple(installed?.q4Ple ?? 'default');
            setContextPicked(false);
            return;
        }
        if (previous?.sig === sig) {
            setContext(previous.context);
            setContextPicked(previous.contextPicked);
            setVision(previous.vision);
            setKv(previous.kv);
            setLowRam(previous.lowRam);
            setDrafting(previous.drafting);
            setLingMtp(previous.preferredLayer);
            setLingSkip(previous.lingSkip);
            setQ4Loop(previous.q4Loop);
            setQ4Ple(previous.q4Ple);
            setResourceProfile(previous.resourceProfile);
            setRoles(previous.roles);
            setSplit(previous.split);
            return;
        }
        if (previous || appliedSig.split('|')[1] === selectedSize.id)
            visionPicks.current.delete(selectedSize.id);
        const savedProfile = (loadedSelected && reloads[loadedSelected.id] === loadedSelected.loadedAt ? installed?.resourceProfile : undefined)
            ?? loadedSelected?.resourceProfile ?? installed?.resourceProfile ?? (isNemoSelected ? 'performance' : 'work');
        setResourceProfile(savedProfile);
        setRoles(null);
        setContextPicked(false);
        setSplit(installed?.layerSplit || 'auto');
        if (installed) {
            setContext(savedContext);
            // Missing optional picture files require an explicit choice.
            // The first time this version is seen as installed it opens from its saved settings; from then on that value is the person's (a host report that changes while a job runs never changes it).
            const known = visionPicks.current.get(selectedSize.id);
            const value = known === undefined && installed.visionPrepared === false && installed.readiness?.missing !== 'vision' ? 'no' : shownVision(known, installed);
            if (known === undefined)
                visionPicks.current.set(selectedSize.id, value);
            setVision(value);
            setKv(installed.kv ?? ((isQ4Selected || isGlimmerSelected) ? 'auto' : 'int8'));
            setLowRam(installed.lowRamMode ?? 'auto');
            setDrafting(installed.drafting ?? 'auto');
            if (!(q4MtpPaused && installed.q4Loop === 'on' && appliedSig.split('|')[1] === selectedSize.id))
                setLingMtp(installed.lingMtp ?? 'auto');
            setLingSkip(installed.lingSkip ?? 'off');
            setQ4Loop(installed.q4Loop === 'on' ? 'on' : 'off');    // the saved Loop shows as saved (a saved On was shown as Off after a restart, and a re-prepare then left it out of setup, which turns it Off)
            setQ4Ple(installed.q4Ple === 'bf16' ? 'bf16' : 'default');    // the saved word table
            // A model never tuned has no saved choice: keep the page's own (Leave room for my work) rather than flipping to Full performance.
        }
        else {
            setKv((isQ4Selected || isGlimmerSelected) ? 'auto' : 'int8');
            setLowRam('auto');
            setLingMtp('auto');
            setLingSkip('off');
            setQ4Ple(starterPle(selectedSize, native) ?? 'default');
            setQ4Loop('off');    // a model that is not installed has no saved Loop: Off, never the last model's
            setDrafting('auto');    // a model that is not installed has no saved choice: Auto (the page never carries the last model's Drafting over to another one)
            setVision(shownVision(visionPicks.current.get(selectedSize.id), undefined));
            setContext(versionContext(selectedSize, contextList));
        }
    }, [sig, lostTarget, installed?.drafting, installed?.lingMtp, installed?.q4Loop, installed?.resourceProfile]);    // drafting too: the saved choice that arrives after the page opened (an app restart) is the one shown, not Auto (0.2.15 release test)
    const pickVision = (next: string) => { if (selectedSize) visionPicks.current.set(selectedSize.id, next); setVision(next); };
    useEffect(() => {
        if (!startedJob || startedJob.state !== 'done' || startedJob.id === toastedJob ||
            (startedJob.kind !== 'load' && startedJob.kind !== 'install')) return;
        setToastedJob(startedJob.id);
        if (startedJob.model) {
            for (const version of allSizes) {
                if (version.id === startedJob.model || (version.model === startedJob.model && version.sourceFamily === startedJob.family))
                    comparisons.current.delete(version.id);
            }
        }
        if (startedJob.id === downloadJob.id) {
            const ready = downloaded.some(m => m.model === downloadJob.version && (m.readiness ? m.readiness.action === 'load' : m.ready && !m.missing_files?.length));
            const loaded = native?.instances.some(i => i.model === downloadJob.version && instanceReady(i));
            pushToast('success', tr(loaded ? 'Model ready' : 'Model files ready'), !loaded && ready ? tr('{0} is ready to load in My models.', [downloadJob.label]) : downloadJob.label);
            return;
        }
        const chat = chatAtLaunch.current;
        if (chat?.id === startedJob.id && chat.remote && chat.remote === getState().remoteModel &&
            chat.session === getState().activeSession) selectRemoteModel(null);
        chatAtLaunch.current = null;
        pushToast('success', 'Model ready', 'Start a new chat when you’re ready.');
    }, [startedJob?.state, startedJob?.id]);
    useEffect(() => {
        if (startedJob?.state !== 'cancelled' || startedJob.id === toastedJob ||
            (startedJob.kind !== 'install' && startedJob.kind !== 'load')) return;
        setToastedJob(startedJob.id);
        pushToast('info', tr(startedJob.kind === 'install' ? 'Download stopped' : 'Load cancelled'), jobLabel(startedJob));
    }, [startedJob?.state, startedJob?.id]);
    // The picture files came without a load: a model that is loaded right now still runs without pictures until it is loaded again.
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && job.kind === 'pictures') {
        setToastedJob(job.id);
        pushToast('success', 'Picture files ready', loadedSelected && !loadedSelected.vision ? 'Load the model again to read pictures.' : 'Picture reading is ready.');
    } }, [job?.state, job?.id]);
    useEffect(() => {
        if (startedJob?.kind === 'drafter' && startedJob.state === 'done' && startedJob.id !== toastedJob) {
            setToastedJob(startedJob.id);
            pushToast('success', tr(startedJob.summary));
        }
    }, [startedJob?.state, startedJob?.id]);
    const storage = () => { setSettingsSection('Storage'); go('settings'); };
    const storageIssue = error && onboardingError(error).storage ? { action: tr('Storage settings'), onRetry: storage } : {};
    async function perform(action: () => Promise<unknown>) {
        setPending(true); setError(''); setLoadedError('');
        if (job?.state === 'error') setDismissedJob(job.id);
        try {
        await action();
    }
    catch (e) {
        setError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setPending(false);
    } }
    function downloadVersion(version: CatalogVersion) {
        const family = families.find(f => f.sizes.some(v => v.id === version.id));
        if (family && !pending && !listPending && !queuedCatalogIds.has(version.id)) setConfirmation({version, id: version.id, family});
    }
    function trackInstall(operation: NativeJob, version: CatalogVersion) {
        const label = profileLabel(version, undefined) || versionName(version);
        setDownloadJob({ id: operation.id, version: version.id, label });
        setJobId(operation.id);
    }
    async function downloadReviewed(version: CatalogVersion, args: Record<string, unknown>, folder?: string) {
        setConfirmation(null);
        setPendingId(version.id);
        await perform(async () => {
            const { estimatedBytes, ...installArgs } = args;
            if (installArgs.loadAfter !== true) {
                const familyTitle = families.find(f => f.sizes.some(v => v.id === version.id))?.title;
                const label = [familyTitle, profileLabel(version, undefined) || versionName(version)].filter(Boolean).join(' · ');
                await enqueueCatalogDownload({
                    title: label,
                    catalogId: version.id,
                    family: version.sourceFamily,
                    model: version.model,
                    folder,
                    totalBytes: typeof estimatedBytes === 'number' ? estimatedBytes : Math.round((version.download_gb || 0) * 1e9),
                    args: installArgs,
                });
                pushToast('info', tr('Queued for download'), label);
            } else {
                await nativeAction<NativeJob>('operations', {kind: 'install', args: installArgs}, job => trackInstall(job, version));
            }
        });
        setPendingId('');
    }
    function reviewExtra(entry: LibraryEntry, feature: ModelExtra) {
        if (feature === 'vision' && entry.version && (!fetchesPictures(entry.version, native?.packaged) || entry.version.qwen4)) {
            // Some projectors require a full preparation review to add their config section.
            visionPicks.current.set(entry.id, 'yes');
            configure(entry.version);
            return;
        }
        setExtra({entry, feature});
    }
    function addExtra() {
        if (pending || active || !extra) return;
        const {entry, feature} = extra;
        setExtra(null);
        void perform(async () => {
            const state = nativeState(), saved = state?.installed?.models.find(m => m.model === entry.id);
            if (!state?.available || state.error || !saved?.readiness ||
                saved.readiness.revision !== entry.saved?.readiness?.revision || state.jobs.some(j => j.state === 'running'))
                throw new Error(tr('The files changed. Check them again.'));
            const result = await nativeAction<NativeJob>('operations', {
                kind: feature === 'vision' ? 'pictures' : 'drafter',
                args: {model: entry.id, expectedRevision: saved.readiness.revision},
            });
            setJobId(result.id);
        });
    }
    // A direct load uses only the saved settings for this exact version.
    async function loadSaved(entry: LibraryEntry, opts?: { skipEngineCheck?: boolean }): Promise<string | null> {
        const current = nativeState() ?? native;
        const currentActive = current?.jobs.find(j => j.state === 'running');
        const currentRunning = current?.instances.filter(i => i.status === 'ready') ?? [];
        const currentListPending = installedListPending(current);
        if (!current || pending || currentActive || currentListPending || current.error || !current.available || (!(expert && multiple) && currentRunning.some(inUse))) return null;
        const currentFamilies = nativeCatalogModels(current.catalog?.families ?? [], current.installed?.models);
        const target = refreshLibraryEntry(entry, current, currentFamilies);
        if (!opts?.skipEngineCheck && engineMissingFor(current, target.family?.family ?? target.version?.sourceFamily)) {
            setEnginePrompt(target);
            return null;
        }
        const request = savedLoad(target, current, expert && multiple, opts);
        const launched = followLaunch();
        if (!request) return null;
        if (target.family) { setFamily(target.family.family); setSize(target.id); }
        setPendingId(target.id);
        let startedId: string | null = null;
        await perform(async () => {
            const result = await nativeAction<NativeJob>('operations', request);
            startedId = result.id;
            launched(result.id);
        });
        setPendingId('');
        return startedId;
    }
    function openBenchmark(entry: LibraryEntry) {
        if (!native || !native.available) return;
        if (!entry.instance && engineMissingFor(native, entry.family?.family ?? entry.version?.sourceFamily)) {
            setEnginePrompt(entry);
            return;
        }
        const title = displayModelTitle(entry.family?.family, entry.family?.title || entry.saved?.model_name || entry.instance?.label || entry.id);
        const quant = entry.version ? versionName(entry.version) : entry.saved?.display_name || '';
        const replacingNames = !(expert && multiple) && !entry.instance
            ? running.map(i => i.label)
            : [];
        setBenchmarkTarget({
            modelId: entry.id,
            title,
            quant: quant !== title ? quant : undefined,
            family: entry.family?.family,
            instanceId: entry.instance?.id,
            context: entry.instance ? instanceContext(entry.instance) : entry.saved?.context,
            replacing: replacingNames,
            entry,
        });
    }
    const picturesByLoad = fetchesPictures(selectedSize, native?.packaged);
    const choices = { context, vision, kv: values.kv, lowRam: values.low_ram, lingMtp, q4Loop, imagesOffered: !!selectedSize?.images, picturesByLoad, isLingSelected, isQ4Selected, q4Own, tunedKv: tunedNow?.fields.kv, tunedLowRam: tunedNow?.fields.lowRam, ...(q4PleOptions.length ? { q4Ple } : {}) };
    const readiness = installed?.readiness;
    const missing = readiness?.missing;
    const picturesNeeded = !!installed && !!selectedSize?.images && vision !== 'no' && !noReader &&
        (missing === 'vision' || installed.visionPrepared === false || (!installed.images && !installed.visionPrepared));
    const requestedDraft = draftChoices ? selectedDraftId : lingMtp;
    const draftNeeded = !!getDraft || (!option && ((requestedDraft === 'mtp' && (missing === 'drafting' || readiness?.optional?.includes('drafting'))) ||
        loadedSelected?.drafterMissing?.kind === requestedDraft) && !['off', 'auto'].includes(requestedDraft));
    const bypassDraft = missing === 'drafting' && (requestedDraft === 'off' || option?.state === 'ready');
    const directLoad = installed && (!readiness || readiness.action === 'load' || bypassDraft) && !picturesNeeded && !draftNeeded &&
        !installed.missing_files?.length && loadsAsIs(installed, choices);
    const runtimeConfigOnly = !!installed && !directLoad && (!readiness || readiness.action === 'load' || bypassDraft) &&
        !picturesNeeded && !draftNeeded && !installed.missing_files?.length && canApplyRuntimeSettings(installed, choices);
    const localApply = !!directLoad || runtimeConfigOnly;
    const convert = movesOnly(installed, choices) && !installed?.missing_files?.length;
    const inventoryFailed = !!native?.error && !native.installed;
    const unavailable = lostTarget ? 'This version is no longer available.' : selectedSize ?
        quantUnavailable(selectedSize, native) || (selectedSize.offered === false && !selectedSize.custom && !localApply ? 'This version is no longer offered.' : null) : null;
    // A setup plan can reveal extra files. Never silently turn a local preparation
    // into a download. A second press is valid only for the same settings and size.
    const setupKey = JSON.stringify([selectedSize?.id, readiness?.revision, downloadValues]);
    const currentSetup = useRef<string | null>(null);
    useLayoutEffect(() => {
        currentSetup.current = configuring && !unavailable && !closing ? setupKey : null;
        return () => { currentSetup.current = null; };
    }, [setupKey, configuring, unavailable, closing]);
    const reviewed = offer?.key === setupKey ? offer : null;
    const extraGb = reviewed?.gb;
    const actionLabel = listPending || (pending && !directLoad) ? tr('Checking…') : pending ? tr('Loading…') :
        localApply ? (loadedSelected ? tr('Apply & restart') : tr('Load')) :
        convert ? tr('Prepare locally') :
        reviewed ? (reviewed.gb > 0 ? tr('Download {0}', [gb(reviewed.gb, 2)]) : tr('Prepare locally')) :
        installed || selectedSize?.files_on_disk ? tr('Review files') : tr('Review download');
    const savedLayer = q4 && (!q4MtpReady || (q4MtpPaused && installed?.q4Loop === 'on')) ? 'off' : installed?.lingMtp ?? 'auto';
    const layerChanged = (isLingSelected || isQ4Selected || !!companionDraft) && lingMtp !== savedLayer;
    const reloadPending = !!loadedSelected && loadedSelected.id in reloads && reloads[loadedSelected.id] === loadedSelected.loadedAt;
    // Keep host-required restarts separate from edits in this panel. Revert
    // must not revert saved engine JSON, tuning data or another model’s draft.
    const runningProfile = (reloadPending ? installed?.resourceProfile : undefined)
        ?? loadedSelected?.resourceProfile ?? installed?.resourceProfile ?? (isNemoSelected ? 'performance' : 'work');
    const runningVision = loadedSelected
        ? (reloadPending && installed?.visionChosen ? (installed.visionEnabled === false ? 'no' : installed.visionDevice ?? 'yes')
            : loadedSelected.vision === false ? 'no'
            : loadedSelected.vision ? installed?.visionDevice ?? 'yes'
            : installed?.visionPrepared === false ? 'no' : shownVision(undefined, installed))
        : (installed ? (installed.visionPrepared === false && installed.readiness?.missing !== 'vision' ? 'no' : shownVision(undefined, installed)) : 'yes');
    const savedKvState = installed
        ? (isGgufSelected ? (installed.kv === 'fp16' ? 'fp16' : 'int8') : (installed.kv ?? ((isQ4Selected || isGlimmerSelected) ? 'auto' : 'int8')))
        : 'int8';
    const currentKvState = isGgufSelected ? (kv === 'fp16' ? 'fp16' : 'int8') : isGlimmerSelected ? glimmerKv : kv;
    const kvEdited = !!installed && (hasKvChoice(selectedFamily?.family) || isGgufSelected || isQ4Selected || isGlimmerSelected)
        && currentKvState !== savedKvState && currentKvState !== tunedNow?.fields.kv;
    const lowRamEdited = !!installed && !isHy4Selected && lowRam !== (installed.lowRamMode ?? 'auto') && lowRam !== tunedNow?.fields.lowRam;
    const rolesBaseline = loadedRoles ?? savedRoles ?? recommended.roles;
    const gpuEdited = !!installed && (
        (!!roles && (invalidSaved || !sameRoles(effectiveRoles, rolesBaseline))) ||
        (expert && cardsGpus.length > 1 && splitValue !== (installed.layerSplit || 'auto'))
    );
    const visionEdited = !!installed && !!selectedSize?.images && vision !== runningVision;
    const tpEdited = !!installed && tpOffered && tpMode !== (installed.tpMode ?? 'auto');
    const runDirty = !!installed && !lostTarget && !!selectedSize && (
        context !== savedContext ||
        resourceProfile !== runningProfile ||
        visionEdited ||
        ((draftingChoices || hyDraft || inkDraft) && drafting !== (installed.drafting ?? 'auto')) ||
        layerChanged ||
        (isLingSelected && lingSkip !== (installed.lingSkip ?? 'off')) ||
        (q4LoopReady && q4Loop !== (installed.q4Loop ?? 'off')) ||
        (q4PleOptions.length > 0 && q4Ple !== (installed.q4Ple ?? 'default')) ||
        kvEdited ||
        lowRamEdited ||
        gpuEdited ||
        tpEdited
    );
    const changed = !!loadedSelected && !!installed && (
        reloadPending || !localApply || picturesNeeded || runDirty ||
        (loadedSelected.vision != null && loadedSelected.vision !== (!!selectedSize?.images && vision !== 'no')) ||
        (loadedSelected.resourceProfile != null && resourceProfile !== loadedSelected.resourceProfile) ||
        (validContext(instanceContext(loadedSelected)) && context !== instanceContext(loadedSelected))
    );
    const profileText = (profile: string) => tr(profile === 'work' ? 'Leave room for my work' : 'Full performance');
    const differences: string[] = [];
    if ((changed || runDirty) && installed && selectedSize) {
        if (resourceProfile !== runningProfile) differences.push(`${profileText(runningProfile)} → ${profileText(resourceProfile)}`);
        if (context !== savedContext) differences.push(tr('Context') + ' ' + contextLabel(savedContext) + ' → ' + contextLabel(context));
        if (visionEdited) differences.push(tr('Read pictures'));
        if ((draftingChoices || hyDraft || inkDraft) && drafting !== (installed.drafting ?? 'auto') || layerChanged) {
            const name = (key: string) => tr(key === 'auto' ? 'Auto' : draftLabels[key] ?? key);
            differences.push(tr('Drafting') + ' ' + name(layerChanged ? savedLayer : installed.drafting ?? 'auto')
                + ' → ' + name(layerChanged ? lingMtp : drafting));
        }
        if (isLingSelected && lingSkip !== (installed.lingSkip ?? 'off')) differences.push(tr('Expert skip'));
        if (q4LoopReady && q4Loop !== (installed.q4Loop ?? 'off')) differences.push(tr('Loop') + ' ' + tr(q4Loop === 'on' ? 'Off' : 'On') + ' → ' + tr(q4Loop === 'on' ? 'On' : 'Off'));
        if (q4PleOptions.length && q4Ple !== (installed.q4Ple ?? 'default')) differences.push(tr('Word table'));
        if (kvEdited || lowRamEdited) differences.push(tr('Memory'));
        if (gpuEdited) differences.push(tr('GPU selection'));
        if (tpEdited) differences.push(tr('Tensor parallelism'));
    }
    function revertDraft() {
        if (!installed || !selectedSize || pending || savingRun || active || lostTarget) return;
        if (loadedSelected) {
            const live = nativeState()?.instances.find(i => i.id === loadedSelected.id);
            if (!live || live.model !== selectedSize.id || live.loadedAt !== loadedSelected.loadedAt || live.status !== 'ready') {
                setLoadedError(tr('The list of running models changed. Try again.'));
                return;
            }
        }
        resetRunDraft();
        // The Revert button unmounts. Retain the reader's place in the panel.
        changesRef.current?.focus({ preventScroll: true });
    }
    function resetRunDraft() {
        if (!installed || !selectedSize) return;
        setOffer(null);
        setError('');
        comparisons.current.delete(selectedSize.id);
        visionPicks.current.delete(selectedSize.id);
        setResourceProfile(runningProfile);
        setRoles(null);
        setSplit(installed.layerSplit || 'auto');
        setContextPicked(false);
        setContext(savedContext);
        pickVision(runningVision);
        const sameTune = resourceProfile === runningProfile && vision === runningVision;
        setKv((sameTune && tunedNow?.fields.kv) || installed.kv || ((isQ4Selected || isGlimmerSelected) ? 'auto' : 'int8'));
        setLowRam((sameTune && tunedNow?.fields.lowRam) || installed.lowRamMode || 'auto');
        setDrafting(installed.drafting ?? 'auto');
        setLingMtp(installed.lingMtp ?? 'auto');
        setLingSkip(installed.lingSkip ?? 'off');
        setQ4Loop(installed.q4Loop === 'on' ? 'on' : 'off');
        setQ4Ple(installed.q4Ple === 'bf16' ? 'bf16' : 'default');
        setTpMode(installed.tpMode ?? 'auto');
    }
    editingEngineRef.current = editingEngine;
    runEditStateRef.current = () => (savingRun ? 'saving' : runDirty ? 'dirty' : 'clean');
    resetRunDraftRef.current = resetRunDraft;
    function runSettingsPayload() {
        const payload: Record<string, unknown> = {
            context,
            resourceProfile,
            vision: selectedSize?.images ? vision : 'no',
            ...(noReader ? { visionUnavailable: true } : {}),
        };
        if (hasKvChoice(selectedFamily?.family) || isGgufSelected || isQ4Selected || isGlimmerSelected) {
            payload.kv = isGlimmerSelected ? glimmerKv : isQ4Selected ? kv : isGgufSelected ? (kv === 'fp16' ? 'fp16' : 'int8') : kv;
        }
        if (!isHy4Selected) payload.low_ram = lowRam;
        if (draftingChoices || hyDraft || inkDraft) payload.drafting = drafting;
        else if (companionDraft) payload.ling_mtp = lingMtp;
        else if (isLingSelected) {
            payload.ling_mtp = lingMtp;
            payload.ling_skip = lingSkip;
        } else if (isQ4Selected) {
            payload.q4_mtp = lingMtp;
            if (q4LoopReady) payload.q4_loop = q4Loop;
        }
        if (cardsGpus.length && selectionExplicit) {
            payload.gpuRoles = effectiveRoles;
            if (!isHy4Selected) payload.layerSplit = splitValue;
        }
        if (tpOffered) payload.tp = tpMode;
        return payload;
    }
    async function persistRunSettings(targetInstalled: InstalledModel): Promise<InstalledModel> {
        const res = await api.patch<{ ok?: boolean; state?: NativeState }>(`/api/native/models/${encodeURIComponent(targetInstalled.model)}/run-settings`, runSettingsPayload());
        if (res?.state) applyNativeEvent(res.state);
        else await refreshNative(true);
        setOffer(null);
        comparisons.current.delete(targetInstalled.model);
        setContextPicked(false);
        return nativeState()?.installed?.models.find(m => m.model === targetInstalled.model) ?? targetInstalled;
    }
    async function saveRunSettings() {
        if (!installed || !selectedSize || !localApply || !runDirty || savingRun || pending || !!active || lostTarget || !!deviceError) return;
        setSavingRun(true);
        setError('');
        setLoadedError('');
        try {
            await persistRunSettings(installed);
            if (loadedSelected) {
                setReloads(previous => Object.fromEntries(running
                    .filter(i => i.model === installed.model || (i.id in previous && previous[i.id] === i.loadedAt))
                    .map(i => [i.id, i.loadedAt])));
            }
            pushToast('success', tr('Settings saved'));
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        } finally {
            setSavingRun(false);
        }
    }
    const changesRef = useRef<HTMLDivElement>(null);
    // Only a local load can replace an instance, never a download.
    const keepOthers = expert && multiple && localApply && !loadedSelected;
    const affected = keepOthers ? running.filter(i => i.model === selectedSize?.id) : running;
    const loadBusy = !!localApply && affected.some(inUse);
    const willReplace = localApply && !active && !listPending && selectedSize && affected.length > 0
        && (!loadedSelected || changed || loadedSelected.drafterReadyKind === 'dflash2');
    const nextContext = validContext(context) && (contextList.includes(context) || installed?.context === context) ? context : undefined;
    async function addChosenDraft() {
        const request = confirmDraft;
        setConfirmDraft(undefined);
        if (!request || !installed || !getDraft || active || pending || request.model !== installed.model ||
            request.revision !== readiness?.revision || request.cards !== cardsGpus.join() || request.option.id !== getDraft.id || request.option.gb !== getDraft.gb) {
            setError(tr('The files changed. Check them again.'));
            return;
        }
        await perform(async () => {
            const job = await nativeAction<NativeJob>('operations', {kind: 'drafter', args: {
                model: request.model, drafting: request.option.id, gpus: cardsGpus, expectedRevision: request.revision, reviewedGb: request.option.gb,
            }});
            setJobId(job.id);
            draftInventory.retry();
        });
    }
    const selectedQueued = !!selectedSize && queuedCatalogIds.has(selectedSize.id);
    const canQueueDownload = !localApply && !convert && !getDraft && !selectedQueued;
    async function pickDownloadFolder(nextFolder?: string) {
        if (pending || !selectedSize) return;
        setError('');
        try {
            let picked = nextFolder;
            if (picked === undefined) {
                const res = await postWithFolderFallback<{ path: string }>('/api/workspaces/pick');
                if ('cancelled' in res) return;
                if (!res.path?.trim()) throw new Error(tr('Choose a model folder.'));
                picked = res.path.trim();
            }
            const def = native?.downloadDirectory || native?.installed?.data_folder;
            setDownloadDir(picked === def ? undefined : picked);
            setOffer(null);
        } catch (e) {
            setError(e instanceof Error ? e.message : String(e));
        }
    }
    async function load() { if (draftBlocked || selectedQueued || !selectedSize || !native?.available || native.error || inventoryFailed || deviceError || unavailable || listPending || pending || (active && !canQueueDownload) || loadBusy)
        return;
        if (getDraft && installed) {
            setConfirmDraft({model:installed.model, revision:readiness?.revision, option:getDraft, cards:cardsGpus.join()});
            return;
        }
        const launched = followLaunch();
        const approved = reviewedInstances(native);
        const preflight = {
            confirmedUnloadIds: [], confirmedUnloads: [],
            ...(!selectedSize.custom ? { catalogId: selectedSize.id } : {}),
        };
        setPlan(null); setDrafterGb(null); await perform(async () => { if (selectedSize.custom === true && !installed)
        throw new Error("This custom model is not in the installed list right now, so Strata did not start anything (it would have downloaded the official model). Wait a moment and try again, or add the files again with Use local model files.");
    if (installed && directLoad) {
        const result = await nativeAction<NativeJob>('operations', { kind: 'load', args: { ...localLoadOptions(installed), model: selectedSize.id, resourceProfile, vision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked && !installed.contextChosen ? { contextChosen: true } : {}), multiple: !!keepOthers, ...(nvlinkOffered ? { nvlink } : {}), ...(tpOffered ? { tp: tpMode } : {}), ...(hyDraft || inkDraft ? {values:{drafting}} : companionDraft ? {values:{ling_mtp:lingMtp}} : {}), ...(draftingChoices ? { values: { drafting } } : isLingSelected && (lingMtp !== (installed?.lingMtp ?? 'auto') || lingSkip !== (installed?.lingSkip ?? 'off')) ? { values: { ...(lingMtp !== (installed?.lingMtp ?? 'auto') ? { ling_mtp: lingMtp } : {}), ...(lingSkip !== (installed?.lingSkip ?? 'off') ? { ling_skip: lingSkip } : {}) } } : isQ4Selected && (lingMtp !== (installed?.lingMtp ?? 'auto') || (q4Own && q4Loop !== (installed?.q4Loop ?? 'off'))) ? { values: { ...(lingMtp !== (installed?.lingMtp ?? 'auto') ? { q4_mtp: lingMtp } : {}), ...(q4LoopReady && q4Loop !== (installed?.q4Loop ?? 'off') ? { q4_loop: q4Loop } : {}) } } : {}), ...(cardsGpus.length ? {
            ...(selectionExplicit ? {gpuRoles: effectiveRoles} : {gpus: cardsGpus, gpusFromRecommendation: true}),
            ...(!(nvlinkOffered && nvlink) && !isHy4Selected ? {layerSplit: splitValue} : {}),
        } : {}), confirmedUnloads: approved } });
        launched(result.id);
    }
    else if (installed && runtimeConfigOnly) {
        const updated = await persistRunSettings(installed);
        const result = await nativeAction<NativeJob>('operations', { kind: 'load', args: { ...localLoadOptions(updated), model: selectedSize.id, context, resourceProfile, vision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), contextChosen: true, multiple: !!keepOthers, ...(nvlinkOffered ? { nvlink } : {}), ...(tpOffered ? { tp: tpMode } : {}), ...(hyDraft || inkDraft ? {values:{drafting}} : companionDraft ? {values:{ling_mtp:lingMtp}} : {}), ...(draftingChoices ? { values: { drafting } } : isLingSelected ? { values: { ling_mtp: lingMtp, ling_skip: lingSkip } } : isQ4Selected ? { values: { q4_mtp: lingMtp, ...(q4LoopReady ? { q4_loop: q4Loop } : {}) } } : {}), ...(cardsGpus.length ? {
            ...(selectionExplicit ? {gpuRoles: effectiveRoles} : {gpus: cardsGpus, gpusFromRecommendation: true}),
            ...(!(nvlinkOffered && nvlink) && !isHy4Selected ? {layerSplit: splitValue} : {}),
        } : {}), confirmedUnloads: approved } });
        launched(result.id);
    }
    else if (installed && convert) {
        const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: { ...downloadValues, ...preflight, moveOnly: true, moveModel: installed.model } });
        trackInstall(result, selectedSize);
    }
    else {
        const prepareValues = installed?.custom === true || selectedSize.custom === true ? { ...downloadValues, customModelId: selectedSize.id } : downloadValues;
        const planned = await api.post<DownloadPlan>('/api/native/plan', { ...prepareValues, reviewDownload: true });
        const latest = nativeState();
        if (currentSetup.current !== setupKey || !latest || latest.error || latest.checking || quantUnavailable(selectedSize, latest) ||
            (reviewed?.loadAfter && latest.jobs.some(j => j.state === 'running')) ||
            (installed && !latest.installed?.models.some(m => m.model === installed.model && m.config === installed.config && m.readiness?.revision === readiness?.revision)))
            throw new Error(tr('This version changed. Refresh the model list and try again.'));
        if (!planned?.plan) throw new Error(tr('Could not check the download. Try again.'));
        if (!selectedSize.custom && !planMatches(planned.plan, selectedSize)) throw new Error(tr('The model changed. Review your selection and try again.'));
        if (planned.plan.disk_short) {
            setPlan(planned);
            return;
        }
        const latestFolder = downloadDir || latest.downloadDirectory || latest.installed?.data_folder;
        if (!downloadDir && latestFolder !== (native.downloadDirectory || native.installed?.data_folder))
            throw new Error(tr('The download folder changed. Review it before continuing.'));
        const amount = plannedGb(planned, null);
        if (amount === null) throw new Error(tr('Download size unavailable'));
        const { folder, free, required, key, issue, redirected } = planStorage(planned, amount, latestFolder, downloadDir ? null : latest.downloadFreeBytes);
        if (issue) throw new Error(tr(issue));
        if (!reviewed || reviewed.planKey !== key) {
            setOffer({ key: setupKey, gb: amount, planKey: key, folder, free, required, revised: !!reviewed || redirected,
                names: planned.plan.install_names, loadAfter: false });
            return;
        }
        setOffer(null);
        setDrafterGb(planned.drafting?.needed ? planned.drafting.gb ?? null : null);
        const installArgs = { ...prepareValues, ...preflight,
            reviewDownload: true, reviewKey: planned.review?.key, loadAfter: reviewed.loadAfter };
        if (reviewed.loadAfter !== true) {
            const label = [selectedFamily?.title, profileLabel(selectedSize, q4Ple) || versionName(selectedSize)].filter(Boolean).join(' · ');
            await enqueueCatalogDownload({
                title: label,
                catalogId: selectedSize.id,
                family: selectedSize.sourceFamily,
                model: selectedSize.model,
                folder: folder || downloadDir || latestFolder,
                totalBytes: Math.round(amount * 1e9),
                args: installArgs,
            });
            pushToast('info', tr('Queued for download'), label);
            return;
        }
        const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: installArgs });
        trackInstall(result, selectedSize);
    } }); }
    /* Unload / Use in chat: a refusal (a chat is still using the model) is said here, beside the button, not far below the page. */
    async function loadedAction(path: string) {
        if (pending || active) return;
        const [, id, kind] = path.split('/');
        const item = native?.instances.find(i => i.id === id);
        if (!item || (kind === 'unload' && inUse(item))) return;
        if (kind === 'default' && (getState().streaming || !instanceReady(item))) return;
        const live = nativeState()?.instances.find(i => i.id === id);
        if (!live || live.loadedAt !== item.loadedAt || (kind === 'default' ? !instanceReady(live) : inUse(live))) {
            setLoadedError(tr('The list of running models changed. Try again.'));
            return;
        }
        setLoadedError(''); setError(''); setPending(true); setPendingId(kind + ':' + id);
        try {
            const { activeSession, remoteModel } = getState();
            await nativeAction(path);
            if (kind === 'default') {
                const latest = nativeState();
                if (latest?.defaultId !== id || !latest.instances.some(i => i.id === id && i.loadedAt === item.loadedAt && instanceReady(i))) {
                    setLoadedError(tr('Check the selected model and try again.'));
                    return;
                }
                if (remoteModel && getState().activeSession === activeSession && getState().remoteModel === remoteModel)
                    selectRemoteModel(null);
                pushToast('success', tr('{0} is now the default for chat.', [item.label]));
            }
            else pushToast('success', tr('Model unloaded'), item.label);
        } catch (e) {
            setLoadedError(e instanceof Error ? e.message : String(e));
        } finally {
            setPending(false); setPendingId('');
        }
    }
    useEffect(() => {
        if (!selectedSize) return;
        setNvlink(installed?.nvlink === true);
        setTpMode(installed?.tpMode ?? 'auto');
    }, [selectedSize?.id, installed?.nvlink, installed?.tpMode]);
    // The drafter note belongs to the download that is running; the not-enough-disk message belongs to the version it was said for.
    useEffect(() => { if (!active) setDrafterGb(null); }, [!!active]);
    useEffect(() => { setPlan(null); }, [selectedSize?.id]);
    // Native request counts include API clients. Link to history only when
    // there is also a local reply the user can actually review or stop.
    const localReply = useStore(s => s.liveChats > 0 && s.sessions.some(session => {
        const last = session.messages.at(-1);
        return last?.streaming && !last.remoteModel;
    }));
    const activeChats = localReply && running.some(inUse) && <Btn size="sm" variant="ghost" icon="search" onClick={() => {
        if (panel) closePanel();
        openChatHistory('', {query:'', filter:'Working', workspace:''});
    }}>{tr('View active chats')}</Btn>;
    const engineUpdate = <EngineUpdateCard native={native} busy={!!active}/>;
    const retired = (tr(retiredModels.length ? <section className="st-card native-retired" role="status">{retiredModels.map(m => <p key={m.model} className="small"><strong>{m.model_name ?? m.model}</strong> <span className="muted">{m.retired?.line}</span></p>)}</section> : null));
    const expertButton = (<Btn icon="sliders" aria-pressed={expert} aria-expanded={expert} aria-controls="native-expert-settings" onClick={() => leaveEditor(() => { setExpert(v => !v); setMultiple(false); if (expert && location.route === 'tuning') go('models'); })}>{tr(expert ? 'Close expert mode' : 'Expert mode')}</Btn>);
    const actions = configuring && !editingEngine && <div className="model-config-actions" ref={changesRef} tabIndex={-1}>
     {(changed || runDirty) && <div className="model-config-diff">
       <span className="small muted" role="status">{differences.length ? (loadedSelected ? tr('On restart') : tr('Unsaved changes')) : localApply
           ? tr('The model will restart to apply these settings.') : tr('This change requires preparation before loading.')}
           {!!differences.length && <> · {differences.slice(0, 2).join(' · ')}</>}</span>
       {differences.length > 2 && <details className="model-config-more">
           <summary className="small">{tr('All changes')} ({differences.length})</summary>
           <ul className="small muted">{differences.map(item => <li key={item}>{item}</li>)}</ul>
       </details>}
       {!!differences.length && <Btn size="sm" variant="ghost" disabled={pending || savingRun || !!active || lostTarget} onClick={revertDraft}>
           {tr('Revert changes')}
       </Btn>}
     </div>}
     {reviewed && <div className="small model-confirm-folder" role="status">
       {reviewed.revised && <p>{tr('The download changed. Review it before continuing.')}</p>}
       <strong>{reviewed.gb ? tr('{0} left to download', [gb(reviewed.gb, 2)]) : tr('Already on this computer')}</strong>
       {reviewed.required !== undefined && <> · {tr('Storage needed')} {gb(reviewed.required, 2)}</>}
       {reviewed.free !== undefined && <> · {tr('{0} free', [gb(reviewed.free)])}</>}
       <div className="model-confirm-folder__bar">
         {reviewed.folder && <span>{tr('Download to')} <bdi>{reviewed.folder}</bdi></span>}
         <Btn size="sm" variant="ghost" disabled={pending} onClick={() => void pickDownloadFolder()}>{tr('Change folder')}</Btn>
       </div>
       {(native?.knownFolders?.length ?? 0) > 1 && <div className="chat-download-folder__presets" role="group" aria-label={tr('Known folders')}>
         {(native?.knownFolders ?? []).map(entry => {
           const currentTarget = downloadDir ?? (native?.downloadDirectory || native?.installed?.data_folder);
           return <button key={entry.path} type="button" className="chat-download-folder__chip" aria-pressed={currentTarget === entry.path}
             disabled={pending} onClick={() => void pickDownloadFolder(entry.path)}>
             <span title={entry.path}>{entry.path}</span>
             {entry.freeBytes !== null && <small>{tr('{0} free', [gb(entry.freeBytes / 1e9)])}</small>}
           </button>;
         })}
       </div>}
       {!!reviewed.names?.length && <details><summary>{tr('File details')}</summary>
           {reviewed.names.map(name => <p key={name}><bdi>{name}</bdi></p>)}</details>}
       <LoadAfterChoice value={reviewed.loadAfter} disabled={pending || !!active}
           onChange={loadAfter => setOffer({...reviewed, loadAfter})}/>
       {!reviewed.loadAfter && running.length > 0 && <p className="muted">{tr('Downloads in the background while your current model keeps running.')}</p>}
     </div>}
     {selectedQueued && <p className="small muted" role="status">{tr('Already queued for download')}</p>}
     {loadedSelected && !localApply && !getDraft && <p className="small muted" role="status">{tr('Unload this model before replacing its files. Other chats can keep running.')}</p>}
     {readiness?.reason && !bypassDraft && <p className="small muted" role="status">{tr(readiness.reason)}</p>}
     {extraGb === undefined && picturesNeeded && <p className="small muted">{tr('Review the missing picture files before downloading.')}</p>}
     {willReplace && (!loadedSelected || affected.length > 1) && <p className="model-load-impact" role="status">{tr('Loading will replace {0}.', [affected.map(i => i.label).join(', ')])} {loadBusy && tr('Finish or cancel native requests before switching models.')}</p>}
     <div className="native-model-actions">
       {loadBusy && activeChats}
       {loadedSelected && selectedSize && <RunningContext version={versionName(selectedSize)} current={instanceContext(loadedSelected)} next={nextContext} tp2={isTp2Active(loadedSelected)} notice={!expert && inUse(loadedSelected) ? workNotice(loadedSelected) : undefined}/>}
       {extraGb === undefined && tr(!loadedSelected && !listPending && !installed?.ready && selectedSize?.files_on_disk && !active ? <span className="native-download-size small muted">{(q4Figures.remainingGb ?? 0) > 0 ? tr("Model files on disk · {0} extra download", [sizeGb(q4Figures.remainingGb!)]) : tr("Model files on disk")}</span> : !loadedSelected && !listPending && !installed?.ready && selectedSize?.download_gb && !active ? <span className="native-download-size small muted">{tr("{0} download", [sizeGb(q4Figures.downloadGb ?? selectedSize.download_gb)])}</span> : null)}
       {loadedSelected && !expert && <Btn disabled={pending || savingRun || !!active || inUse(loadedSelected)}
           onClick={() => void loadedAction('instances/' + loadedSelected.id + '/unload')}>{tr(pendingId === 'unload:' + loadedSelected.id ? 'Unloading…' : 'Unload')}</Btn>}
       {(!loadedSelected || changed) && <>
           {!loadedSelected && installed?.ready && !selectedSize?.custom && <Btn variant="ghost" disabled={pending || savingRun || !!active || !selectedSize}
              onClick={() => setResetting(selectedSize!.id)}>{tr("Reset settings")}</Btn>}
           {!loadedSelected && installed?.ready && !isHy4Selected ? <Btn icon="gauge" disabled={listPending || savingRun || !installed?.ready || !native?.available || !!active || !selectedSize || !!unavailable || selectedSize.needsNewerEngine}
                 onClick={() => setTuneOpen(true)}>{tr("Tune model")}</Btn> : null}
           {missing && installed && !loadedSelected && readiness?.action === 'repair' && <Btn
             disabled={pending || savingRun || !!active || running.length > 0 || !!native?.error || !!deviceError || listPending}
             onClick={() => void perform(async () => {
                const job = await nativeAction<NativeJob>('operations', { kind: 'load', args: {
                    ...localLoadOptions(installed), model: installed.model, onceWithout: missing,
                    confirmedUnloads: [], confirmedUnloadIds: [], multiple: false,
                }});
                setJobId(job.id);
             })}>{tr(missing === 'vision' ? 'Load once without pictures' : 'Load once without drafting')}</Btn>}
           {installed && localApply && runDirty && !getDraft && <Btn variant="secondary" disabled={savingRun || pending || !!active || lostTarget || !!deviceError || !!(loadedSelected && inUse(loadedSelected))} onClick={() => void saveRunSettings()}>{tr(savingRun ? 'Saving…' : 'Save settings')}</Btn>}
           {readiness?.action === 'engine' ? <Btn onClick={() => navigate('models', undefined, {view:'engines'})}>{tr('Review engine')}</Btn> :
            readiness?.action === 'locate' ? <Btn icon="folder" onClick={installed?.canRelink ? () => navigate('models','local-import',{relink:installed.model}) : onImport ?? onOtherModels}>{tr('Locate files')}</Btn> :
            runtimeConfigOnly && !getDraft ? <Btn variant="primary" icon="play" disabled={pending || listPending || savingRun || draftBlocked || loadBusy || inventoryFailed || !!native?.error || !native?.available || !!active || !selectedSize || !!selectedSize.needsNewerEngine || !!deviceError || !!unavailable || !!notOffered || lingNoEngine || q4NoEngine} onClick={() => void load()}>{actionLabel}</Btn> :
           <DownloadGuard><Btn variant="primary" icon={directLoad ? 'play' : 'download'} disabled={pending || listPending || savingRun || draftBlocked || loadBusy || selectedQueued || inventoryFailed || !!native?.error || !native?.available || (!!active && !canQueueDownload) || !selectedSize || !!selectedSize.needsNewerEngine || !!deviceError || !!unavailable || !!notOffered || lingNoEngine || q4NoEngine} onClick={() => void load()}>{selectedQueued ? tr('Queued') : getDraft ? (getDraft.gb === 0 ? tr('Prepare locally') : tr('Download {0}', [getDraft.label])) : actionLabel}</Btn></DownloadGuard>}
         </>}
     </div>
    </div>;
    const settings = configuring && !editingEngine && (
  <div className="native-model-layout native-model-layout--fit" inert={lostTarget}>
   <div className="stack">
    {tuningPage && retired}
    {tr(native?.instances.length && expert ? <section className="st-card native-running"><h2 className="h4">{tr(native.instances.length === 1 ? 'Loaded model' : 'Loaded models')}</h2>{tr(native.instances.map(i => <div key={i.id}><span><strong>{tr(i.label)}{isTp2Active(i) ? <span className="version-tag version-tag--tp">TP=2</span> : null}</strong><small>{tr(i.gpus.length ? i.gpus.map((g, n) => `GPU ${g + 1}${i.gpus.length > 1 && n === i.gpus.length - 1 ? ' (Main)' : ''}`).join(' + ') : 'Automatic GPU')} · {tr(i.status === 'ready' ? i.phase : i.status)}{i.status === 'ready' && <> · {validContext(instanceContext(i)) ? contextLabel(instanceContext(i)!) : tr("unknown")}</>}{tr(native.defaultId === i.id ? ' · Chat default' : '')}</small>
      {i.status === 'ready' && !instanceReady(i)
          ? <small className="muted" role="status">{tr('Waiting for the local model to reconnect.')}</small>
          : multiple && native.defaultId !== i.id && streaming && <small className="muted">{tr('Finish or stop the current reply to switch.')}</small>}
      {inUse(i) && <small className="muted">{workNotice(i)}</small>}{tr(i.error ? <small className="inline-error">{tr(plainFailureText(i.error).message)}</small> : null)}</span>{tr(expert && multiple && native.defaultId !== i.id ? <Btn size="sm" variant="ghost" disabled={pending || !!active || streaming || !instanceReady(i)} onClick={() => void loadedAction(`instances/${i.id}/default`)}>{tr("Use in chat")}</Btn> : null)}<Btn size="sm" disabled={pending || !!active || inUse(i)} onClick={() => void loadedAction(`instances/${i.id}/unload`)}>{tr("Unload")}</Btn></div>))}{tr(loadedError ? <ErrorNotice message={loadedError} next={tr("Stop or answer the chat that is still using this model, then try again.")} onDismiss={() => setLoadedError('')}/> : null)}</section> : null)}
    <section className="st-card native-choice">{tr(tuningPage && families.length ? <div className="native-family-block"><div className="native-choice__head"><span className="native-choice__label">{tr("Model")}</span></div><FamilySwitch families={families} selected={selectedFamily?.family} downloaded={readyIds} loaded={loadedIds} loading={loadingIds} onPick={f => {
        const first = openingVersion([f]);
        if (!first) { setError(tr(f.unavailable_reason || quantUnavailable(f.sizes[0], native) || 'This version is no longer available.')); return; }
        setFamily(f.family); setSize(first.id); setVision('yes'); setError(''); setLoadedError('');
      }}/></div> : null)}{tr(selectedFamily && (!selectedSize || selectedSize.needsNewerEngine) ? <><h2 className="h3">{tr("This model needs a newer engine.")}</h2><p className="small muted">{tr("Update your engine or import a local GGUF for this model.")}</p><Btn onClick={() => { setSettingsSection('About'); go('settings'); }}>{tr("Update engine")}</Btn><Btn variant="ghost" onClick={onImport ?? onOtherModels}>{tr("Use a local GGUF\u2026")}</Btn></> : null)}{tr(!selectedFamily && !listPending ? <><h2 className="h3">{tr("Set up Strata")}</h2><p className="small muted">{tr("Connect your local installation to choose an optimized model.")}</p><Btn variant="primary" onClick={() => { setSettingsSection('About'); go('settings'); }}>{tr("Connect engine")}</Btn>{tr(native?.error ? <p className="small inline-error">{tr(native.error)}</p> : null)}<Btn variant="ghost" onClick={onOtherModels}>{tr("Other local models")}</Btn></> : null)}
     {tr(selectedSize ? <>
      <div className="native-choice__head"><span className="native-choice__label">{tr("Version")}</span><span className="native-choice__tools">{expert ? <NativePresets values={{ ...values, buildId: selectedSize.id }} onApply={v => {
        const candidates = allSizes.filter(s => s.sourceFamily === v.family && s.model === v.model);
        const preset = v.buildId ? candidates.find(s => s.id === v.buildId) : candidates.length === 1 ? candidates[0] : undefined;
        const reason = preset && quantUnavailable(preset, native);
        if (!preset || reason || !pinVersion(preset.id)) { setError(tr(reason || 'This version is no longer available.')); return; }
        presetPending.current = selectedSize.id !== preset.id;
        setEngineTab(false);
        setRoles(null); setSplit('auto'); setContext(v.context ?? 32768); setVision(v.vision ?? 'no'); setKv(v.kv ?? 'int8'); setLowRam(v.low_ram ?? 'auto'); }}/> : null}{tuningPage ? <Btn icon="models" size="sm" variant="ghost" onClick={() => setManage(true)}>{tr("Manage models")}</Btn> : null}</span></div>
      <div className="native-version">{(() => {
        const allFamilyVersions = selectedFamily?.sizes ?? [];
        const localVersions = allFamilyVersions.filter(v => readyIds.has(v.id) || v.id === selectedSize.id);
        const scopedForInstalled = panel && !!installed && !tuningPage;
        if (scopedForInstalled && localVersions.length <= 1) {
          const pleLabel = profileLabel(selectedSize, q4Ple) ?? versionName(selectedSize);
          const fitNote = versionSummaryText(selectedSize, q4Ple, labelHardware, selectedSize.qwen4 ? quantFit(selectedSize, native, { context, kv: q4Kv, drafter: fitDrafter, ple: q4Ple, pleModel: selectedSize.id }, labelHardware) : null);
          return <div className="version-static-card" aria-label={[tr('Model version'), selectedFamily?.title, pleLabel].filter(Boolean).join(' · ')}>
            <span className="version-static-card__main">
              <strong dir="auto">{pleLabel}</strong>
              <span className="version-tag">{tr(selectedSize.custom ? 'Custom' : 'Downloaded')}</span>
            </span>
            {fitNote && <span className="version-static-card__meta">{fitNote}</span>}
          </div>;
        }
        const pickerVersions = scopedForInstalled ? localVersions : allFamilyVersions;
        return <VersionPicker native={native} versions={pickerVersions} fullVersions={allFamilyVersions}
          showRecommended={!scopedForInstalled}
          familyId={selectedFamily?.family} familyTitle={selectedFamily?.title} selectedId={selectedSize.id} selectedPle={q4Ple} details={expert} downloaded={readyIds} loaded={loadedIds} loading={loadingIds}
          hardware={labelHardware} cache={{ context, kv: q4Kv, drafter: fitDrafter, ple:q4Ple, pleModel:selectedSize.id }}
          goals={quantRecommendations(pickerVersions, native, { context, kv: q4Kv, drafter: fitDrafter, ple:q4Ple, pleModel:selectedSize.id }, deviceError ? null : labelHardware)}
          unavailable={v => quantUnavailable(v, native)}
          onSelect={id => {
            const next = selectedFamily?.sizes.find(v => v.id === id);
            if (next && !quantUnavailable(next, native) && pinVersion(id)) setEngineTab(false);
          }} onOwnGguf={() => (onImport ?? onOtherModels)()}/>;
      })()}</div>
      {tr(!unavailable && fitState === 'ssd' && !isQ4Selected && !isLingSelected ? <p className="small muted native-spill-note"><Icon name="disk" size={16}/>{tr("may run slower")}</p> : null)}
      {tr(isGgufSelected && selectedSize?.hy4?.fit?.level === 'tight' ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This build wants about {0} GB of RAM and this PC has {1} GB: the experts that do not fit are read from the SSD, which is much slower.", [selectedSize.hy4.ram_need_gb, Math.round(pcRam ?? 0)])}{tr(selectedSize.hy4.fit.suggest ? <> {tr("The less-RAM build needs about {0} GB.", [selectedFamily?.sizes.find(s => s.model === selectedSize.hy4!.fit!.suggest)?.ram_needed_gb])}</> : null)}</p> : null)}
      <div className="native-choice__row">
       <div className="native-choice__col"><span className="native-choice__label">{tr("Conversation context")}</span><Select ariaLabel={tr("Conversation context")} value={String(context)} options={contextChoices(contextList, context).map(n => ({ value: String(n), label: contextLabel(n) }))} onChange={n => { setContextPicked(true); setContext(Number(n)); }}/></div>
       {tr(isNemoSelected && selectedSize?.nemochonk?.drafting_words ? <p className="small muted native-vision-note" role="status">{tr(selectedSize.nemochonk.drafting_words)}</p> : null)}{draftChoices && <DrafterPicker choices={draftChoices} labels={draftLabels}
          value={draftValue} onChange={v => usesLayer ? setLingMtp(v) : setDrafting(v)}
          disabled={!!active || pending || (usesLayer && draftLayerLocked)} inventory={draftInventory}
          note={q4Dflash2Note} hint={q4Dflash2Hint} alias={companionDraft} missing={loadedSelected?.drafterMissing}/>}
       {tr(!isHy4Selected || isLingSelected || isQ4Selected ? <div className="native-choice__col"><span className="native-choice__label">{tr("Computer use")}</span><div className="native-resource-choice"><button aria-pressed={resourceProfile === 'work'} data-selected={resourceProfile === 'work'} onClick={() => setResourceProfile('work')}><Icon name="computer" size={20}/><span><strong>{tr("Leave room for my work")}</strong><small>{tr(isQ4Selected || isNemoSelected ? qwen4RamReserveHint("work") : "Keeps 5-8 GB of memory free for other programs.")}</small></span>{tr(resourceProfile === 'work' ? <Icon name="check" size={15}/> : null)}</button><button aria-pressed={resourceProfile === 'performance'} data-selected={resourceProfile === 'performance'} onClick={() => setResourceProfile('performance')}><Icon name="bolt" size={20}/><span><strong>{tr("Full performance")}</strong><small>{tr(isQ4Selected || isNemoSelected ? qwen4RamReserveHint("performance") : "Give Strata priority")}</small></span>{tr(resourceProfile === 'performance' ? <Icon name="check" size={15}/> : null)}</button></div></div> : null)}
      </div>
      <p className="model-context-help muted">{tr("A larger context uses more memory.")}</p>
      {tr(q4 ? <Qwen4Plan selectedModel={selectedSize?.model} q4={q4} loop={q4Loop} onLoop={setQ4Loop} loopOffered={q4Own} pleOptions={q4PleOptions} ple={q4Ple} onPle={setQ4Ple} pleBaseGb={selectedSize?.files_on_disk ? selectedSize?.remaining_download_gb ?? null : selectedSize?.download_gb ?? null} disabled={!!active}/> : null)}
      {q4MtpPaused && <p className="small muted native-drafting-note" role="status">{preferredLayer === 'off'
          ? tr('Drafting is off while Loop is on.')
          : tr('Turn off Loop to use {0} again.', [tr(preferredLayer === 'auto' ? 'Auto' : draftLayerWords[preferredLayer])])}</p>}
      {tr(!q4MtpPaused && loadedSelected?.drafterOffer ? <div className="native-drafter-offer" role="status"><span>{tr(loadedSelected.drafterOffer.kind === 'dflash2' ? "Download the DFlash2 drafter ({0} GB) for faster replies" : "Download the draft layer ({0} GB) for faster replies", [String(loadedSelected.drafterOffer.gb ?? '')])}</span><Btn variant="primary" disabled={pending || !!active} onClick={() => perform(async () => { const r = await nativeAction<NativeJob>('operations', { kind: 'drafter', args: { model: selectedSize!.id } }); setJobId(r.id); })}>{tr("Download")}</Btn><Btn disabled={pending} onClick={() => perform(async () => { await nativeAction('operations', { kind: 'drafter-decline', args: { model: selectedSize!.id } }); })}>{tr("Not now")}</Btn></div> : null)}
      {tr(!q4MtpPaused && loadedSelected?.drafterReadyKind === 'dflash2' ? <div className="native-drafter-offer" role="status"><span>{tr("The DFlash2 drafter is downloaded. The model keeps its current drafter until it loads again.")}</span><Btn variant="primary" disabled={pending || !!active || loadBusy} onClick={() => load()}>{tr("Reload to use DFlash2")}</Btn></div> : null)}
      {tr(!unavailable && !isHy4Selected && pcGpu && !sharesMemory(pcGpu) && contextIsTight(fitHardware.vram_gb, context, kv, selectedSize?.context_fit) ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This much context takes about {0} GB of graphics memory and leaves little room for the model on this card. Strata will try it; if it does not start, choose a shorter context.", [contextCacheGb(context, kv, selectedSize?.context_fit).toFixed(1)])}</p> : null)}
      {tr((!isQ4Selected || q4Dflash2Ready) && loadedSelected?.metrics?.engine?.drafting_note ? <p className="small muted native-spill-note">{tr(String(loadedSelected.metrics.engine.drafting_note))}</p> : null)}
      {tr(loadedCommit ? <div className="native-commit-note" role="status"><p className="small"><Icon name="warning" size={16}/>{tr("Windows is close to its memory limit (memory plus page file). Strata may stop without a message. Make the Windows page file larger, or choose a shorter context.")}</p><p className="small muted">{tr("{0} GB of {1} GB are left.", [loadedCommit.left, loadedCommit.limit])}</p></div> : null)}
      {savedDeviceMissing && <div className="models-gpu-reset" role="status"><span>{tr(deviceError!)}</span>
        <Btn size="sm" onClick={backToRecommended}>{tr('Use recommended GPU')}</Btn></div>}
      {roleCards.length > 1 ? <GpuRoles cards={roleCards} roles={effectiveRoles} custom={customRoles} savedConflict={savedConflict} recommendedRoles={recommended.roles} vendor={engineVendor} disabled={!!active} onChange={changeRoles} onBack={backToRecommended} memoryGb={selectedSize ? memoryNeeded(selectedSize) || null : null} ramGb={fitHardware.ram_gb} vramGb={fitHardware.vram_gb} spillGb={selectedSize ? fitOn(selectedSize, fitHardware).spillGb : 0} usedBy={i => usedBy([i])}/> : null}
      {nvlinkOffered ? <label className="native-toggle native-nvlink-toggle"><span><strong>{tr("NVLink peer mode")}</strong><small>{tr("Share experts, dense layers, and output head directly across both NVIDIA cards over NVLink P2P instead of layer split.")}</small></span><button type="button" className="st-toggle" role="switch" aria-label={tr("NVLink peer mode")} aria-checked={nvlink} disabled={!!active} onClick={() => setNvlink(v => !v)}/></label> : null}
      {tpOffered ? <div className="native-toggle native-tp-row"><span><strong className="native-tp-row__title">{tr("Tensor parallelism (TP=2)")}{isTp2Active(loadedSelected) ? <span className="version-tag version-tag--tp">TP=2</span> : null}</strong><small>{tr("Split dense layers across two GPUs with tensor parallelism.")}</small></span><Select<'auto' | 'on' | 'off'> ariaLabel={tr("Tensor parallelism (TP=2)")} value={tpMode} disabled={!!active} options={[{ value: 'auto', label: tr('Auto (recommended)') }, { value: 'on', label: tr('On (TP=2)') }, { value: 'off', label: tr('Off') }]} onChange={setTpMode}/></div> : null}
      {peerNotice && <p className="small muted native-cards__note" role="status"><Icon name="warning" size={16}/>{tr(peerNotice)}</p>}
      {tr(roleCards.length > 1 && (native?.hardware?.gpus ?? []).length > roleCards.length ? <p className="small muted native-cards__note">{tr('Not used: {0} (another make of graphics card than this engine drives).', [(native?.hardware?.gpus ?? []).filter(g => !roleCards.some(r => r.index === g.index && r.vendor === g.vendor)).map(g => g.name).join(', ')])}</p> : null)}
      {tr(selectedSize?.images || noReader ? <><div className="native-image-reading"><label title={noReader ? tr("Needs an engine update") : undefined}><input type="checkbox" checked={!noReader && vision !== 'no'} disabled={noReader || !!active} onChange={e => pickVision(e.target.checked ? 'yes' : 'no')}/><span><strong>{tr("Read pictures")}</strong></span></label>{tr(expert && (!isHy4Selected || isNemoSelected || isGgufSelected || isGlimmerSelected || isDsv41Selected) && vision !== 'no' ? <Select ariaLabel={tr("Image encoder device")} value={vision === 'yes' ? 'yes' : vision} options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null)}{tr(expert && isGgufSelected && vision !== 'no' ? <Select ariaLabel={tr("Image encoder device")} value={vision === 'yes' ? 'yes' : vision} options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null)}{tr(expert && isGlimmerSelected && vision !== 'no' ? <Select ariaLabel={tr("Image encoder device")} value={vision === 'yes' ? 'yes' : vision} options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null)}</div>{tr(notOffered ? <p className="small muted native-vision-note" role="status">{tr(notOffered)}</p> : null)}{tr(nemoPictures ? <p className="small muted native-vision-note" role="status">{tr(vision === 'yes' && !selectionExplicit && selectedSize?.nemochonk?.vision_words ? selectedSize.nemochonk.vision_words : nemochonkPicturesNote(nemoPictures))}</p> : null)}{tr(vision !== 'no' && !noReader && !active && loadedSelected?.picturesNote ? <p className="small muted native-vision-note" role="status">{tr(loadedSelected.picturesNote)}</p> : null)}</> : null)}
     </> : null)}
     {!lostTarget && unavailable && !notOffered && !selectedSize?.needsNewerEngine && <p className="small muted" role="status">{tr(unavailable)}</p>}
     <Btn size="sm" icon="engine" variant="ghost" onClick={() => leaveEditor(() => { setPanel(false); setView('engines'); })}>{tr('Manage engines')}</Btn>
     {installed?.ready ? <EngineWarning native={native} family={selectedFamily?.family} onReview={() => leaveEditor(() => { setPanel(false); setView('engines'); })}/> : null}
     {engineUpdate}
     {installed?.update && !selectedSize?.custom ? <V3UpdateCard model={selectedSize!.id} update={installed.update} hint={q4?.update_hint} runningModel={!!loadedSelected} busy={!!active || pending || !!(loadedSelected && inUse(loadedSelected))} job={native?.jobs.filter(j => j.kind === 'update-model' && j.model === selectedSize!.id).at(-1)} onStart={async () => { await perform(async () => { const result = await nativeAction<NativeJob>('operations', { kind: 'update-model', args: { model: selectedSize!.id } }); setJobId(result.id); }); }}/> : null}
     {!active && installed && moveNote(installed) ? <p className="small muted native-move-note" role="status">{tr(moveNote(installed)!)}</p> : null}

     {tr(active ? <NativeProgress job={active} label={jobLabel(active)}/> : null)}
     {tr((!isQ4Selected || (q4Dflash2Ready && lingMtp === 'dflash2')) && active && drafterGb ? <p className="small muted native-spill-note"><Icon name="info" size={16}/>{tr(nowDrafter === 'mtp' && !(isQ4Selected && lingMtp === 'dflash2') ? (splitCards && drafting === 'auto' ? "Auto uses the all-cards split engine with the MTP draft layer: about {0} GB to download, once." : "Choosing MTP downloads its drafter: about {0} GB, once.") : "Choosing DFlash2 downloads its drafter: about {0} GB, once.", [drafterGb])}</p> : null)}
     {tr(job?.state === 'error' && job.id !== dismissedJob && job.kind !== 'update-model' && !active && !pending ? <ModelActionError message={job.error ?? job.summary} action={tr("Retry")} onRetry={loadBusy ? undefined : () => void load()}/> : null)}
     {tr(plan?.plan?.disk_short ? <ModelActionError message={plan.plan.disk_short} action={tr('Storage settings')} onRetry={storage}/> : null)}
     {!expert && loadedError && <ModelActionError message={loadedError} onDismiss={() => setLoadedError('')}/>}
     {tr(error ? <ModelActionError message={error} {...storageIssue} onDismiss={() => setError('')}/> : null)}
     {selectedSize && installed?.ready && !isHy4Selected ? <NativeTuneBadge model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'}/> : null}
     {tuningPage ? actions : null}
    </section>
    {tr(expert && IMAGE_GENERATION_VISIBLE ? <><details className="native-generation"><summary>{tr("Image generation ")}<span className="muted">{tr("Optional")}</span></summary><RunImageModel library={imageLibrary} disabled={pending || !!active} onChange={() => { }}/></details></> : null)}
    {tr(expert ? <section id="native-expert-settings" className="st-card native-execution"><h2 className="h4">{tr("Expert settings")}</h2>{tr(tunedNow ? <p className="small muted native-tuned-note">{tr("Showing the values of your tuning '{0}'.", [tunedNow.name])}</p> : null)}<label className="native-toggle"><span><strong>{tr("Run multiple models")}</strong><small>{tr("Loading another model keeps the others loaded.")}</small></span><button className="st-toggle" role="switch" aria-label={tr("Run multiple models")} aria-checked={multiple} onClick={() => setMultiple(v => !v)}/></label>{tr(cardsGpus.length > 1 && !isHy4Selected ? <label className="native-setting-row"><span><strong>{tr("Layer split")}</strong></span><input className="st-input" value={split} aria-invalid={!!splitError} aria-describedby={splitError ? 'split-warning' : undefined} placeholder={layerSplitExample(cardsGpus.length, example => tr('auto or {0}', [example]))} onChange={e => setSplit(e.target.value)}/>{splitError && <small id="split-warning" role="alert">{tr(splitError)}</small>}</label> : null)}{isQ4Selected && <label className="input-field">
      <span>{tr('Context memory')}</span>
      <Select ariaLabel={tr('Context memory')} value={kv === 'auto' ? 'auto' : q4Kv}
        options={[{value:'auto', label: tr('Automatic') + ' · ' + (QWEN4_KV_LABELS[qwen4KvPick(selectedSize?.model, q4?.backend, null, q4?.kv_choices, q4?.kv)] || 'INT8')},
        ...(q4?.kv_choices?.length ? q4.kv_choices : qwen4KvChoices(selectedSize?.model, q4?.backend)).map(value => ({value, label: QWEN4_KV_LABELS[value] || value}))]}
        onChange={setKv}/></label>}
      {isGlimmerSelected && <label className="input-field">
        <span>{tr('Context memory')}</span>
        <Select ariaLabel={tr('Context memory')} value={glimmerKv} onChange={setKv}
          options={glimmerKvChoices.map(value => ({value, label: value === 'auto' ? tr('Automatic') : value.toUpperCase()}))}/>
      </label>}
      {tr(isGgufSelected ? <div className="native-field-grid" data-single><label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Context memory")} value={kv === 'fp16' ? 'fp16' : 'int8'} options={KV_GGUF_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.hint }))} onChange={setKv}/><small className="muted native-kv-hint">{tr(KV_GGUF_CHOICES.find(c => c.value === (kv === 'fp16' ? 'fp16' : 'int8'))!.hint)}</small></label></div> : null)}{tr(hasKvChoice(selectedFamily?.family) || !isHy4Selected ? <div className="native-field-grid" data-single={!hasKvChoice(selectedFamily?.family) || isHy4Selected || undefined}>{tr(hasKvChoice(selectedFamily?.family) ? <label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Native KV format")} value={kv} options={KV_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.hint }))} onChange={setKv}/>{tr(KV_CHOICES.find(c => c.value === kv)?.hint ? <small className="muted native-kv-hint">{tr(KV_CHOICES.find(c => c.value === kv)!.hint)}</small> : null)}</label> : null)}{tr(!isHy4Selected ? <label className="input-field"><span>{tr("Low-RAM mode")}</span><Select ariaLabel={tr("Native low RAM mode")} value={lowRam} options={['auto', 'resident', 'mmap'].map(v => ({ value: v, label: v === 'auto' ? 'Automatic' : v === 'resident' ? 'Keep experts in RAM' : 'Read experts from disk' }))} onChange={setLowRam}/></label> : null)}</div> : null)}{tr(installed ? (tuningPage ? <><NativeSettingsFile model={installed.model}/><Suspense fallback={<p role="status">{tr("Loading…")}</p>}><NativeSettings model={installed.model}/></Suspense></> : null) : <p className="small muted native-unprepared-note">{tr("More engine parameters become available after preparing this version.")}</p>)}</section> : null)}
   </div>
   <aside className="stack stack--lg"><PcComputer gpuName={pcGpu?.name} engineMissing={!(native?.hardware?.gpus ?? []).length && engineMissingFor(native, selectedFamily?.family) && !native?.engine?.wrongMake} ramGb={pcRam} vramGb={pcVram} shared={!!pcGpu && sharesMemory(pcGpu)} vramAllGb={fitHardware.vram_gb} loaded={loadedModels} selectedLoaded={!!selectedSize && loadedModels.some(m => m.id === selectedSize.id)} inUse={keptModels.length ? { ramGb: Math.round(keptRam), vramGb: Math.round(keptVramOn(chosenCards)) } : null} budget={unavailable || deviceError ? null : q4Budget} fit={unavailable || deviceError ? null : q4Figures.fit ?? null}/>{tuningPage && <><section className="st-card"><h2 className="h4">{tr("Model files")}</h2><code className="native-path">{native?.downloadDirectory ?? installed?.dataFolder ?? native?.installed?.data_folder ?? 'Choose an installation'}</code><div className="model-files__actions"><Btn size="sm" variant="secondary" onClick={() => { setSettingsSection('Storage'); go('settings'); }}>{tr("Storage settings")}</Btn><Btn size="sm" variant="secondary" onClick={onOtherModels} className="other-models">{tr("Other local models\u2026")}</Btn></div></section><div className="native-api-link"><Btn size="sm" variant="ghost" icon="link" onClick={() => { setSettingsSection('Models'); go('settings'); }}>{tr("Connect an API model")}</Btn></div></>}</aside>
  </div>
    );
    const listJob = startedJob?.id === downloadJob.id ? startedJob : job;
    const retryVersion = listJob?.id === downloadJob.id ? allSizes.find(v => v.id === downloadJob.version) : selectedSize;
    const emptyLibrary = view === 'library' && native?.available && native.installed && !native.error &&
        !listPending && !native.instances.some(i => i.status !== 'error') && !native.installed.models.some(m => !m.retired) &&
        !allSizes.some(v => v.files_on_disk);
    const emptyCatalog = view === 'discover' && native?.available && !native.error && !listPending &&
        !families.some(f => f.sizes.length || f.available === false);
    const retryInventory = () => refreshNative(true);
    const pendingRow = pendingId || (pending || native?.error ? 'busy' : '');
    return <Screen plainHeader title={tr(location.route === 'tuning' ? "Expert settings" : "Models")}
        actions={tuningPage ? expertButton : view !== 'api' && view !== 'engines' && !emptyLibrary && !emptyCatalog &&
          <Btn icon="folder-plus" onClick={onImport ?? onOtherModels}>{tr('Import model')}</Btn>}>
      {tuningPage ? settings : <>
        <ModelTabs view={view} onChange={setView} downloadedCount={downloadedCount}/>
        {view === 'engines' ? <ModelEngines/> : view === 'api' ? <ModelConnections/> : <div className="models-content">
          {active && !panel && <NativeProgress job={active} label={jobLabel(active)}/>}
          {!panel && error && <ModelActionError message={error} {...storageIssue} onDismiss={() => setError('')}/>}
          {!panel && loadedError && <ModelActionError message={loadedError} onDismiss={() => setLoadedError('')}/>}
          {!panel && !active && !pending && !error && !loadedError && listJob?.state === 'error' && listJob.id !== dismissedJob &&
            <ModelActionError message={listJob.error ?? listJob.summary} detail={listJob.details || undefined} action={tr('Model settings')}
                onRetry={retryVersion ? () => configure(retryVersion) : undefined} onDismiss={() => setDismissedJob(listJob.id)}/>}
          {native?.catalog?.error && !native.error && <ModelsReadError message={tr('Couldn’t load the model catalog.')} detail={native.catalog.error} retry={retryInventory}/>}
          {!panel && location.param && native?.available && !listPending && !native.catalog?.error &&
            !versionForParam(families, location.param) && <ModelActionError message={tr('This version is no longer available.')}
              action={tr('My models')} onRetry={() => setView('library')} onDismiss={() => setView(view)}/>}
          {native?.error && <ModelsReadError message={tr('Couldn’t check installed models.')} detail={native.error}
              retry={retryInventory} stale={!!native.installed}/>}
          {!native || (listPending && !inventoryFailed) ? <ModelsLoading retry={retryInventory}/> : <>
            {!native.available && <section className="st-card models-offline">
              <Icon name="engine" size={28}/>
              <div><h2 className="h3">{tr('Set up Strata')}</h2>
              <p className="small muted">{tr('Connect your local installation to choose an optimized model.')}</p></div>
              <Btn icon="link" onClick={() => {setSettingsSection('About'); go('settings');}}>{tr('Connect engine')}</Btn>
            </section>}
            {!inventoryFailed && (native.available || !!native.installed) && <>
            {retired}
            {gpuUnavailable(native) ? <section className="st-card models-gpu-required">
              <Icon name="computer" size={22}/><div><h2 className="h4">{tr('No compatible GPU available')}</h2>
              <p>{tr(gpuUnavailable(native)!)}</p></div>
              <Btn size="sm" icon="refresh" onClick={retryInventory}>{tr('Check again')}</Btn>
              <Btn size="sm" onClick={() => setView('api')}>{tr('API connections')}</Btn>
            </section> : view === 'library' && readyIds.size > 0 ? <EngineWarning native={native} family={libraryWarningFamily ?? selectedFamily?.family} onReview={() => setView('engines')}/> : null}
            {!panel && engineUpdate}
            {view === 'discover' ? <Suspense fallback={<ModelsLoading label={tr('Loading…')}/>}><ModelDiscover native={native} families={families}
                  pending={pendingRow} multiple={expert && multiple} queuedIds={queuedCatalogIds}
                  onLoad={row => void loadSaved(row)} onUnload={id => void loadedAction('instances/' + id + '/unload')}
                  onDownload={version => void downloadVersion(version)} onConfigure={configure} onImport={onImport ?? onOtherModels}/></Suspense> :
              <ModelLibrary native={native} families={families} activeChats={!panel && activeChats} remoteChat={remoteChat} streaming={streaming} pending={pendingRow} multiple={expert && multiple}
                  onInstance={path => void loadedAction(path)} onExtra={reviewExtra} onLoad={row => void loadSaved(row)} onBenchmark={openBenchmark} onNeedsEngine={row => setEnginePrompt(row)} onReviewEngine={() => setView('engines')} onBrowse={() => setView('discover')}
                  onImport={onImport ?? onOtherModels} onManage={() => setManage(true)} onConfigure={configure} onOther={onOtherModels}/>}
            </>}
          </>}
        </div>}
        <EngineRequiredDialog entry={enginePrompt} native={native} onClose={() => setEnginePrompt(null)} onLoadedReady={entry => void loadSaved(entry, { skipEngineCheck: true })}/>
        <BenchmarkDialog target={benchmarkTarget} autoStart={!!benchmarkTarget?.instanceId} onClose={() => setBenchmarkTarget(null)} onLoadModel={loadSaved}/>
        <Dialog open={panel} closing={closing} onClosed={closePanel} className="model-config" title={<span className="model-config-title">
              <ModelLogo family={selectedFamily?.family} title={selectedFamily?.title} size={32}/>
              {selectedFamily?.title ?? tr('Model settings')}
            </span>}
            headerActions={!lostTarget && expertButton} onClose={() => leaveEditor(() => setClosing(true))} actions={editingEngine ? <div ref={setEngineFooter} inert={lostTarget} hidden={lostTarget} className="native-engine-editor model-engine-actions"/> : !lostTarget && actions}>
          {lostTarget && <div className="models-lost" role="alert">
            <Icon name="warning" size={18}/><div>
              <strong>{tr('This version is no longer available.')}</strong>
              <p>{tr('Refresh to check again or close settings to choose another version.')}</p>
              <Btn size="sm" icon="refresh" onClick={retryInventory}>{tr('Refresh')}</Btn>
            </div></div>}
          {showEngineTabs && !lostTarget && <div className="model-config-tabs" role="group" aria-label={tr('Expert settings')}>
            <Btn size="sm" variant="ghost" aria-pressed={!engineTab} onClick={() => leaveEditor(() => setEngineTab(false))}>{tr('Run settings')}</Btn>
            <Btn size="sm" variant="ghost" aria-pressed={engineTab} onClick={() => leaveEditor(() => setEngineTab(true))}>{tr('Engine settings')}</Btn>
          </div>}
          {editingEngine && installed && selectedSize ?
            <div className="model-engine" inert={lostTarget} id="native-expert-settings">
              <strong>{versionName(selectedSize)}</strong>
              <Suspense fallback={<p role="status">{tr('Loading…')}</p>}>
                <NativeSettings key={installed.model} model={installed.model} expanded footerTarget={engineFooter} editorState={editorState}
                    onSaved={() => setReloads(previous => Object.fromEntries(running
                      .filter(i => i.model === installed.model || (i.id in previous && previous[i.id] === i.loadedAt))
                      .map(i => [i.id, i.loadedAt])))}/>
              </Suspense>
              {inkDraft && <ConversationCache key={installed.model} model={installed.model} running={running.some(i => i.model === installed.model)}/>}
              <NativeSettingsFile model={installed.model}/>
            </div> : settings}
        </Dialog>
        {discard && <Dialog open compact className="model-confirm" title={<><Icon name="warning" size={20}/>{tr('Discard changes?')}</>} onClose={() => setDiscard(null)}
          actions={<>
            <Btn onClick={() => setDiscard(null)}>{tr('Keep editing')}</Btn>
            <Btn variant="danger" onClick={() => { if (editingEngineRef.current) editorState.current = null; else resetRunDraftRef.current(); setDiscard(null); discard(); }}>{tr('Discard')}</Btn>
          </>}><p>{tr('Unsaved changes')} · {selectedFamily?.title}</p></Dialog>}
        {confirmDraft && <Dialog open compact title={tr('Add drafting')} onClose={() => setConfirmDraft(undefined)}
           actions={<><Btn data-initial-focus onClick={() => setConfirmDraft(undefined)}>{tr('Cancel')}</Btn>
               <DownloadGuard><Btn variant="primary" icon="download" disabled={pending || !!active || !getDraft || !!native?.error}
                   onClick={addChosenDraft}>{tr(confirmDraft.option.gb === 0 ? 'Prepare locally' : 'Download')}</Btn></DownloadGuard></>}>
           <strong>{confirmDraft.option.label} · {selectedFamily?.title}</strong>
           <p>{confirmDraft.option.gb === undefined ? tr('Download size unavailable') :
               confirmDraft.option.gb === 0 ? tr('Already on this computer') : tr('Download {0} GB',[String(confirmDraft.option.gb)])}</p>
           <p className="small muted">{tr('Other drafters stay installed. Load the model to apply your choice.')}</p>
        </Dialog>}
        {extra && <Dialog open compact title={tr(extra.feature === 'vision' ? 'Add vision' : 'Add drafting')}
            onClose={() => setExtra(null)} actions={<>
                <Btn data-initial-focus onClick={() => setExtra(null)}>{tr('Cancel')}</Btn>
                <DownloadGuard><Btn variant="primary" icon="download" disabled={pending || !!active || !!native?.error}
                    onClick={addExtra}>{tr('Download')}</Btn></DownloadGuard>
            </>}>
            <strong>{[extra.entry.family?.title, extra.entry.version && versionName(extra.entry.version)].filter(Boolean).join(' · ')}</strong>
            <p>{tr(extra.feature === 'vision' ? 'Download the picture reader for the next load.' : 'Download the drafter for the next load.')}</p>
            <p className="small muted">{tr('Download size unavailable')}</p>
            {extra.entry.saved?.runDataFolder && <p className="model-confirm-folder"><bdi>{extra.entry.saved.runDataFolder}</bdi></p>}
        </Dialog>}
        {confirmation && <DownloadReview discover offer={confirmation} onClose={() => setConfirmation(null)}
            onInstall={(args, folder) => void downloadReviewed(confirmation.version, args as Record<string, unknown>, folder)}/>}
      </>}
  <EngineUpdateDialog open={false} onClose={() => {}}/>
  {deleting && <NativeDeleteDialog id={deleting} onClose={() => setDeleting(null)}/>}
  {resetting && <NativeResetDialog id={resetting} installValues={downloadValues} onClose={() => setResetting(null)} onStarted={setJobId}/>}
  <Dialog open={manage} className="native-manage-dialog" title={tr("Manage models")} onClose={() => setManage(false)} actions={<><Btn variant="ghost" size="sm" icon="folder" className="native-manage-import" onClick={() => { setManage(false); (onImport ?? onOtherModels)(); }}>{tr("Use local model files (.strata or .gguf)…")}</Btn><Btn variant="primary" onClick={() => setManage(false)}>{tr("Done")}</Btn></>}>
    {manage && native && <ManagedVersions native={native} families={families} busy={!!active || pending || !!native.error}
        currentId={configuring ? selectedSize?.id : undefined} onDelete={setDeleting}
        onUse={version => { restoreManage.current = true; setManage(false); configure(version); }}/>}
  </Dialog>
 {tuneOpen && selectedSize && !isHy4Selected ? <Suspense fallback={<p role="status">{tr("Loading…")}</p>}><NativeTune open={tuneOpen} onClose={() => setTuneOpen(false)} model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'} visionUnavailable={noReader}/></Suspense> : null}
 </Screen>;
}
/** The listed context sizes, plus the model's own when it is a size set by hand in its run config (the select would show nothing, and a load would silently pick another). */
export function contextChoices(listed: number[], current: number): number[] {
    return current > 0 && !listed.includes(current) ? [...listed, current].sort((a, b) => a - b) : listed;
}
/** The formats of the conversation cache and what each costs, in one line (the memory figures are from docs/DETAILS.md: Q4 half of 8-bit, K8/V4 23% less). */
/** Hy4.1-Flash GGUF uses 30x512 SWA ring KV: < 1.0 GiB INT8 (Q8_0) or 1.70 GiB FP16 at 128K context (down from 5.91 GiB). */
const KV_GGUF_CHOICES = [
    { value: 'int8', label: 'INT8', hint: 'INT8 (Q8_0) with SWA ring cache uses < 1.0 GB at 128K context.' },
    { value: 'fp16', label: 'FP16', hint: 'FP16 with SWA ring cache uses 1.7 GB at 128K context.' },
];
const KV_CHOICES = [
    { value: 'int8', label: 'INT8', hint: 'INT8 is the standard: good quality and a medium amount of memory.' },
    { value: 'q4_0', label: 'Q4', hint: 'Q4 uses about half the memory of INT8, but is less precise on very long documents.' },
    { value: 'k8v4', label: 'K8 / V4', hint: 'K8 / V4 uses about a quarter less memory than INT8 and is more precise than Q4. Prompts are 2 to 5% slower.' },
];
/** Qwen Qwen4-35B-A3B on the Models page: the one choice no other model has, Loop (2 steps), with an info icon after its label.  Nothing else is written under the model (no memory plan, fit or format notes);
 *  the draft layer is the Drafting dropdown above.  Loop is offered for Strata's own quantization only and is off unless chosen. */
export const LOOP_INFO = "Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking.";
function LoopInfo() {
    const [anchor, setAnchor] = useState<HTMLElement | null>(null);
    const close = () => setAnchor(null);
    return <>
        <button type="button" className="native-info-icon" aria-label={tr(LOOP_INFO)} aria-describedby={anchor ? 'native-loop-info' : undefined} onPointerEnter={e => setAnchor(e.currentTarget)} onPointerLeave={close} onFocus={e => setAnchor(e.currentTarget)} onBlur={close}><Icon name="info" size={14}/></button>
        {anchor ? <VersionMemoryTooltip id="native-loop-info" anchor={anchor} text={LOOP_INFO} onClose={close} onEnter={() => setAnchor(anchor)} onLeave={close}/> : null}
    </>;
}
function Qwen4Plan({ selectedModel, q4, loop, onLoop, loopOffered, pleOptions, ple, onPle, pleBaseGb, disabled }: { q4: NonNullable<CatalogVersion['qwen4']>; loop: string; onLoop: (v: string) => void; loopOffered: boolean; pleOptions: NonNullable<NonNullable<CatalogVersion['qwen4']>['ple_options']>; ple: string; onPle: (v: string) => void; pleBaseGb?: number | null; selectedModel?: string; disabled: boolean }) {
    const loopReady = qwen4LoopReady(selectedModel, q4.backend);        // Loop (2 steps) per build and backend: qwen4_family.LOOP_READY, mirrored in lib/qwen4.ts
    // The word table (PLE) of a kquants build or GSQ-RCO-IQ3_S: Standard by default, Full precision (BF16) on request. No paragraph under the card (owner rule): the size is in the option, and the one
    // line when this computer reads the table from the drive is the option's own text and tooltip (Control's ple_options[].note); what the table is goes in the tooltip (ple_hint).
    const picked = pleOptions.find(o => o.id === ple) ?? pleOptions[0];
    // The option says what choosing it really adds to the download (Control's download_extra_gb: the chosen table INSTEAD of the build's own, lib/qwen4.ts wordTableExtraGb; the same figure as the total),
    // and with Full precision chosen its one line is under the select (the coordinator, 12-15: a tooltip alone is not enough), with the PC's disk line where the table is read from the disk.
    const pleRow = pleOptions.length ? <div className="native-choice__col"><span className="native-choice__label" title={q4.ple_hint ? tr(q4.ple_hint) : undefined}>{tr("Word table")}</span><Select ariaLabel={tr("Word table")} value={picked?.id ?? 'default'} disabled={disabled} options={pleOptions.map(o => ({ value: o.id, label: o.id === 'default' ? tr(o.label) : o.note ? tr("{0} · +{1} GB download · read from the disk here", [tr(o.label), String(wordTableShownExtra(pleBaseGb, o))]) : tr("{0} · +{1} GB download", [tr(o.label), String(wordTableShownExtra(pleBaseGb, o))]), title: o.note ? tr(o.note) : q4.ple_hint ? tr(q4.ple_hint) : undefined }))} onChange={v => onPle(String(v))}/>{tr(picked && picked.id !== 'default' && q4.ple_hint ? <small className="muted native-ple-hint">{tr(q4.ple_hint)}{picked.note ? <> {tr(picked.note)}</> : null}</small> : null)}</div> : null;
    const loopRow = <div className="native-choice__col"><span className="native-choice__label">{tr("Loop (2 steps)")}<LoopInfo/></span><Select ariaLabel={tr("Loop (2 steps)")} value={loopReady ? loop : 'off'} disabled={disabled || !loopReady} options={[{ value: 'off', label: tr("Off") }, { value: 'on', label: tr("On") }]} onChange={v => onLoop(String(v))}/></div>;
    return loopOffered && q4.engine_exists !== false ? <div className="native-qwen4-plan"><div className="native-choice__row native-choice__row--top">{loopRow}{pleRow}</div></div> : null;
}
