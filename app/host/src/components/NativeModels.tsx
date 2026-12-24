import { ExpertCatalog } from './ExpertCatalog';
import { useMuseChat, useMuseRun } from '../lib/muse-run';
import { MuseBench } from './MuseBench';
import { ServedModels } from './ServedModels';
import { SafeConstellationsCard } from './SafeConstellationsCard';
import { tr } from '../lib/i18n';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Screen } from './layout';
import { VersionPicker, versionName } from './VersionPicker';
import { FamilySwitch } from './FamilySwitch';
import { HfHubBrowser, HubDownloads, HUB_SEARCH_TERMS } from './HfHubBrowser';
import { PcComputer } from './PcComputer';
import { cardRoomGb, contextCacheGb, fitOn, memoryNeeded, versionFit } from '../lib/native-fit';
import { contextIsTight, defaultContext, DEFAULT_CONTEXT, OLD_DEEPSEEK_CONTEXT, openingContext } from '../lib/default-context';
import { deepseekContexts, deepseekContextNote } from '../lib/deepseek-context';
import { GpuRoles } from './GpuRoles';
import { fromLegacy, normalize as normalizeRoles, order as roleOrder, recommend as recommendRoles, rows as roleRows, sameRoles, savedRoles as savedRolesOf, vramOn, type RoleCard, type Roles } from '../lib/gpu-roles';
import { Btn, Dialog, ErrorNotice, Icon, Select } from './ui';
import { installProgress, installStage, stageText, useDownloadEta } from '../lib/download-eta';
import { useKept } from '../lib/kept-state';
import { DownloadParts } from './DownloadParts';
import { EngineWarning, engineMissing as engineMissingFor } from './EngineWarning';
import { EngineUpdateCard } from './EngineUpdateCard';
import { EngineUpdateDialog } from './EngineUpdateDialog';
import { sizeGb } from '../lib/format';
import { NativeDeleteDialog } from './NativeDelete';
import { NativeResetDialog } from './NativeReset';
import { plainFailureText } from '../lib/plain-errors';
import { api } from '../lib/client';
import { go, setSettingsSection, selectRemoteModel, pushToast } from '../lib/store';
import { useLocation } from '../lib/router';
import { versionForParam } from '../lib/models-param';
import { installedListPending, isNativeJobBusy, nativeAction, useNative, type NativeJob } from '../lib/native';
import { tuneEffective } from '../lib/native-tune';
import { tunedFields } from '../lib/tune-values';
import { shownVision, steadyNoReader } from '../lib/pictures-choice';
import { draftingChoices as draftingOptions, resolveDrafter } from '../lib/drafting';
import { NativeSettings } from './NativeSettings';
import { NativeSettingsFile } from './NativeSettingsFile';
import { RunImageModel } from './RunImageModel';
import { IMAGE_GENERATION_VISIBLE } from '../lib/features';
import { useStore } from '../lib/store';
import { NativePresets } from './NativePresets';
import { NativeTune } from './NativeTune';
import { NativeTuneBadge } from './NativeTuneBadge';
import { V3UpdateCard } from './V3UpdateCard';
import { loadsAsIs, moveNote, movesOnly } from '../lib/load-decision';
import { commitWarning } from '../lib/commit-warning';
import { nativeCatalogModels, catalogVersionLabel, type CatalogVersion, fetchesPictures, hasKvChoice, HY4_FAMILY, INKLING_FAMILY, LING_FAMILY, MUSE_GLIMMER_FAMILY, NEMOCHONK_FAMILY, NEMOCHONK_CONTEXTS, GLIMMER_FAMILY, GLIMMER_CONTEXTS, isNativeStrataFamily } from '../lib/native-catalog';
import { nemochonkNotOfferedNote, nemochonkDraftingWanted, nemochonkDraftFitHardware, nemochonkKeepFitHardware, nemochonkRamKeepGib, nemochonkPeerFallbackNotice } from '../lib/nemochonk-catalog';
import { glimmerNotOfferedNote } from '../lib/glimmer-catalog';
import { nemochonkPicturesDevice, nemochonkFitHardware, nemochonkPicturesNote } from '../lib/nemochonk-pictures';
import { QWEN4_FAMILY, qwen4Contexts, qwen4LoopReady, qwen4MtpReady, qwen4KvPick, isQwen4GgufBuild, qwen4RamReserveHint, withWordTable, wordTableShownExtra } from '../lib/qwen4';
import { VersionMemoryTooltip } from './VersionMemoryTooltip';
export function NativeModels({ onOtherModels, onReady, onImport, onConnectEngine }: {
    onOtherModels: () => void;
    onImport?: () => void;
    onConnectEngine?: () => void;
    onReady?: () => void;
}) {
    const native = useNative(), imageLibrary = useStore(s => s.imageModels), hardware = useStore(s => s.hardware);
    // The choices are kept while the page is closed (Models -> Monitor -> Models used to start them over and a person lost track of what was downloading).
    const [family, setFamily] = useKept('models.family', ''), [size, setSize] = useKept('models.size', ''), [context, setContext] = useKept('models.context', DEFAULT_CONTEXT), [contextPicked, setContextPicked] = useKept('models.contextPicked', false), [vision, setVision] = useKept('models.vision', 'yes');
    const manual = useStore(s => s.setup?.choices?.onboarding?.manual ?? false);
    const [expert, setExpert] = useKept('models.expert', manual), [multiple, setMultiple] = useKept('models.multiple', false), [roles, setRoles] = useKept<Roles | null>('models.roles', null), [kv, setKv] = useKept('models.kv', 'int8'), [lowRam, setLowRam] = useKept('models.lowRam', 'auto'), [split, setSplit] = useKept('models.split', 'auto');
    const [resourceProfileAny, setResourceProfileAny] = useKept<'work' | 'performance'>('models.profile', 'work'), [nemoProfile, setNemoProfile] = useKept<'work' | 'performance'>('models.profile.nemochonk', 'performance');
    // Keep both Drafting controls alive as long as the applied settings signature.
    const [drafting, setDrafting] = useKept('models.drafting', 'auto'), [lingMtp, setLingMtp] = useKept('models.lingMtp', 'auto');
    // #8350: Loop (Qwen4) and the Ling expert skip are kept the same way, or leaving Models and coming back showed Loop Off again.
    const [lingSkip, setLingSkip] = useKept('models.lingSkip', 'off'), [q4Loop, setQ4Loop] = useKept('models.q4Loop', 'off'), [q4Ple, setQ4Ple] = useKept('models.q4Ple', 'default');        // Ling-3.2-Air's draft layer: auto (the family default), on, off; its expert skip: off (the default) or medium (--skip-tau 0.05)
    const [pending, setPending] = useState(false), [error, setError] = useState(''), [plan, setPlan] = useState<Record<string, any> | null>(null), [drafterGb, setDrafterGb] = useState<number | null>(null), [loadedError, setLoadedError] = useState(''), [tuneOpen, setTuneOpen] = useState(false), [jobId, setJobId] = useKept('models.job', ''), [manage, setManage] = useState(false), [hubSearch, setHubSearch] = useState<string | null>(null);
    const [toastedJob, setToastedJob] = useKept('models.toasted', ''), [appliedSig, setAppliedSig] = useKept('models.applied', '');
    const presetPending = useRef(false), visionPicks = useRef(new Map<string, string>());   // Read pictures per version: what the person set, or what the version opened with; later reports of the host never overwrite it
    const [deleting, setDeleting] = useState<string | null>(null), [resetting, setResetting] = useState<string | null>(null);
    const muse = useMuseRun();
    const resident = useMuseChat();
    const [museOptions, setMuseOptions] = useState<string[]>([]);
    useEffect(() => {
        const request = new AbortController();
        api.get<string[]>('/api/benchmarks/muse',request.signal).then(setMuseOptions).catch(()=>{});
        return () => request.abort();
    }, []);
    const families = nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models);
    if (museOptions.length) {
        const index = families.findIndex(f => f.family === MUSE_GLIMMER_FAMILY);
        const entry = {family:MUSE_GLIMMER_FAMILY,title:museOptions.includes('dsv41-1214') ? 'Muse MoE / DeepSeek V4.1' : 'Muse-Glimmer 1.5 30B',about:'',experimental:false,images:false,available:true,sizes:[]};
        if (index < 0) families.push(entry);
        else families[index] = entry;
    }
    // #7014: opened from a picker row (#/models/<id>): that version is selected once per link, never again over what the person picks afterwards.
    const location = useLocation(), openedFor = useRef('');
    useEffect(() => {
        if (location.route === 'models' && location.param === MUSE_GLIMMER_FAMILY) {
            if (museOptions.length && openedFor.current !== MUSE_GLIMMER_FAMILY) {
                openedFor.current = MUSE_GLIMMER_FAMILY;
                setFamily(MUSE_GLIMMER_FAMILY); setSize('');
            }
            return;
        }
        const wanted = location.route === 'models' ? versionForParam(families, location.param) : null;
        if (!wanted || openedFor.current === wanted.id) return;
        openedFor.current = wanted.id;
        setFamily(wanted.family); setSize(wanted.id);
    }, [location.route, location.param, families.length, museOptions.length]);
    const selectedFamily = families.find(f => f.family === family || f.sizes.some(size => size.sourceFamily === family)) ?? families[0], selectedSize = selectedFamily?.sizes.find(s => s.id === size) ?? selectedFamily?.sizes[0];
    const isMuse = !!museOptions.length && selectedFamily?.family === MUSE_GLIMMER_FAMILY;
    const isHy4Selected = isNativeStrataFamily(selectedFamily?.family);        // Hy4-Flash, Inkling-2-Mini or Ling-3.2-Air: a native program, none of the Flash-Next options
    const isNemoSelected = selectedFamily?.family === NEMOCHONK_FAMILY, isLingSelected = selectedFamily?.family === LING_FAMILY || isNemoSelected, ling = isLingSelected ? selectedSize?.ling32 ?? selectedSize?.nemochonk ?? null : null;        // NemoChonk-Nano-95B-A7B reads like Ling here (engine places the experts, one DMTP5 draft shard); its catalog row is size.nemochonk
    // NemoChonk opens on Full performance (owner rule 12-19): its own remembered choice, the other models keep theirs
    const resourceProfile = isNemoSelected ? nemoProfile : resourceProfileAny, setResourceProfile = isNemoSelected ? setNemoProfile : setResourceProfileAny;
    const isQ4Selected = selectedFamily?.family === QWEN4_FAMILY, q4 = isQ4Selected ? selectedSize?.qwen4 ?? null : null, q4Own = isQ4Selected && !selectedSize?.custom, q4LoopReady = q4Own && qwen4LoopReady(selectedSize?.model, q4?.backend), q4Kv = isQ4Selected ? qwen4KvPick(selectedSize?.model, q4?.backend, kv, q4?.kv_choices, q4?.kv) : kv;        // Qwen4-35B-A3B: Loop (2 steps) is for Strata's own quantization only
    const q4NoEngine = !!q4 && q4.engine_exists === false;
    // The word table (PLE) choice of a kquants build or GSQ-RCO-IQ3_S (Control's ple_options; none elsewhere): Standard (the default) or Full precision (BF16). A change goes through setup, which downloads only the missing table.
    const q4PleOptions = q4Own && isQwen4GgufBuild(selectedSize?.model) ? q4?.ple_options ?? [] : [];
    // Drafting for Qwen4 and Ling: their draft layer (MTP). Qwen4: off while the engine has none for this build, or while Loop (2 steps) is on (qwen4_family.loop_drops_mtp: a Mac tier keeps it)
    const q4MtpReady = !!q4 && qwen4MtpReady(selectedSize?.model, undefined, q4.backend), q4MtpPaused = q4MtpReady && q4Own && q4LoopReady && q4Loop === 'on' && (isQwen4GgufBuild(selectedSize?.model) || q4?.backend !== 'metal');
    const draftLayerShown = (!!q4 && q4.engine_exists !== false) || (!!ling && ling.engine_exists !== false && !ling.mac), draftLayerLocked = !!q4 && (!q4MtpReady || q4MtpPaused);
    // 0.2.33 (owner: "make sure everyone can select DFlash2 if they want"): every Qwen4 build lists DFlash2; where this PC cannot run it the entry is disabled with Control's one line why (q4.dflash2_note), never hidden
    const q4Dflash2Ready = !!q4 && q4.dflash2_ready === true, draftLayerChoices = q4 ? ['auto', 'on', 'dflash2', 'off'] : ['auto', 'on', 'off'];
    const q4Dflash2Note = !!q4 && !q4Dflash2Ready ? (q4.dflash2_note || "DFlash2 isn't available on this card yet.") : null;
    // where it can be chosen but was measured slower than the MTP here (Pascal, 0.2.33): the entry says so, and the line shows while DFlash2 is the choice
    const q4Dflash2Hint = q4Dflash2Ready && q4?.dflash2_hint ? q4.dflash2_hint : null;
    const draftLayerValue = !!q4 && draftLayerLocked ? 'off' : (!q4Dflash2Ready && lingMtp === 'dflash2' ? 'auto' : lingMtp), draftLayerWords: Record<string, string> = { auto: 'Auto (recommended)', on: 'MTP', off: 'Off', dflash2: 'DFlash2' };
    const isGlimmerSelected = selectedFamily?.family === GLIMMER_FAMILY, glimmer = isGlimmerSelected ? selectedSize?.glimmer ?? null : null;
    const nemoNotOffered = isNemoSelected ? nemochonkNotOfferedNote(selectedSize) : null;        // no engine for this computer in this release (offered false): nothing to load or download
    const glimmerNotOffered = isGlimmerSelected ? glimmerNotOfferedNote(selectedSize) : null;
    const lingNoEngine = !!ling && ling.engine_exists === false;        // this make of card has no Ling engine yet (Intel until SYCL exists): the download would be for nothing
    const isGgufSelected = selectedFamily?.family === HY4_FAMILY && selectedSize?.format === 'gguf';        // AngelSlim's Hy4-Flash GGUF build (NVIDIA): its own Context-memory choice (INT8 or FP16)
    const installed = native?.installed?.models.find(m => m.model === selectedSize?.id), listPending = installedListPending(native);
    const servingPolicy = selectedSize ? native?.servingPolicies?.[selectedSize.id] : undefined;
    const ordinaryKv: string[] = servingPolicy?.ordinaryKv ?? [];
    // A model of a runtime that is gone (a dedicated engine that is not installed) cannot be loaded or tuned here.
    const runtimeUnavailable = installed?.runtime?.available === false ? installed.runtime.reason : selectedFamily?.available === false ? selectedFamily.unavailable_reason ?? 'A compatible engine is not available for this model.' : null;
    // The sizes this model offers for the conversation context; it opens at 128K (or its largest size when that is smaller). Inkling can also run 1M even when its catalog row lists less.
    const catalogContexts = native?.catalog?.contexts ?? [8192, 32768, 65536, 131072, 262144];
    const contextList = (isQ4Selected ? (q4?.contexts?.length ? q4.contexts : qwen4Contexts(selectedSize?.model)) : selectedSize?.multi_file ? deepseekContexts(installed?.contextMax) : null) ?? (isGlimmerSelected ? (glimmer?.contexts?.length ? glimmer.contexts : [...GLIMMER_CONTEXTS]) : null) ?? (isNemoSelected ? [...NEMOCHONK_CONTEXTS] : null) ?? (selectedFamily?.family === INKLING_FAMILY || selectedSize?.sourceFamily === INKLING_FAMILY ? contextChoices(catalogContexts, 1_048_576) : catalogContexts);        // Qwen4: its own menu, one maximum per source (qwen4_fit.contexts_for: UD GGUF up to 1M, .strata up to 512K)
    useEffect(() => { const top = isQ4Selected && contextList.length ? Math.max(...contextList) : 0; if (top && context > top) setContext(top); }, [isQ4Selected, contextList, context]);        // a build with a smaller maximum takes the largest context it has
    // The model that is running is shown as running, with Unload: not offered for loading again.
    const downloaded = native?.installed?.models ?? [], allSizes = families.flatMap(f => f.sizes);
    // A DeepSeek model of an earlier Strata (Control: no longer run): one line with where its files are, nothing to load or delete here.
    const retiredModels = downloaded.filter(m => m.retired);
    // This computer for the fit figures: the biggest usable graphics card, or the ones chosen under Expert settings.
    const engineVendor = native?.hardware?.engine_vendor ?? null, roleCards: RoleCard[] = roleRows(native?.hardware?.gpus as RoleCard[] | undefined, engineVendor);
    const pcGpus = (native?.hardware?.gpus ?? []).filter(g => g.usable !== false), pcGpu = [...pcGpus].sort((x, y) => y.vram_gb - x.vram_gb)[0] ?? null;
    const pcRam = native?.hardware?.ram_gb || hardware?.memory.totalGb || null, pcVram = pcGpu?.vram_gb ?? 0;
    // What the models that stay loaded (Run multiple models) already take: the fit figures are for what is left.
    const sizeOf = (id: string) => allSizes.find(s => s.id === id);
    const keptModels = expert && multiple ? (native?.instances ?? []).filter(i => i.status !== 'error' && i.model !== selectedSize?.id) : [];
    const keptUse = keptModels.map(i => { const s = sizeOf(i.model); const card = pcGpus.find(g => g.index === i.gpus[0]); const f = s && pcRam ? fitOn(s, { ram_gb: pcRam, vram_gb: card?.vram_gb ?? pcVram }) : null; return { gpus: i.gpus, ram: f?.ramUseGb ?? 0, vram: f?.vramUseGb ?? 0 }; });
    const keptRam = keptUse.reduce((n, u) => n + u.ram, 0);
    const keptVramOn = (cards: number[]) => keptUse.filter(u => u.gpus.some(g => cards.includes(g))).reduce((n, u) => n + u.vram, 0);
    // The models that are loaded now, with what each takes of graphics memory, RAM and SSD (the app's estimate from the same rule the fit uses: the engine does not report this split).
    const loadedModels = (native?.instances ?? []).filter(i => i.status === 'ready' || i.status === 'loading').flatMap(i => { const s = sizeOf(i.model); if (!s || !pcRam) return []; const card = pcGpus.find(g => g.index === i.gpus[0]); const label = i.label.toLowerCase().includes(s.model.toLowerCase()) ? i.label : `${i.label} · ${s.model}`; return [{ id: i.model, label, fit: fitOn(s, { ram_gb: pcRam, vram_gb: cardRoomGb([card ?? pcGpu].filter(c => !!c)) }, true, { context: i.context ?? context, kv }) }]; });
    // The versions that are really on this computer: a config whose files are all there (every part of a model in parts).
    const readyIds = useMemo(() => new Set(downloaded.filter(m => m.ready).map(m => m.model)), [downloaded]);
    // What a running job works on, by its name in the list: "Qwen3.8-Flash-Next · Gyro · Smallest".
    const jobLabel = (j: NativeJob) => { const v = allSizes.find(s => s.id === j.model || (s.model === j.model && (!j.family || s.sourceFamily === j.family))); const f = v && families.find(x => x.sizes.includes(v)); return v ? [f?.title, catalogVersionLabel(v)].filter(Boolean).join(' · ') : ''; };
    const loadedSelected = native?.instances.find(i => i.model === selectedSize?.id && i.status === 'ready');
    const loadedCommit = commitWarning(loadedSelected?.metrics?.engine);   // #1607: the engine says the Windows commit limit is close
    // What the running model was really started with is what the page shows: after Load the highlight must still be the profile that was applied.
    useEffect(() => { if (loadedSelected?.resourceProfile)
        setResourceProfile(loadedSelected.resourceProfile); }, [loadedSelected?.id, loadedSelected?.resourceProfile]);
    // After a tuning, Expert mode shows the values the tuning set (the active preset's), not the ones the model was prepared with.
    const [tunedNow, setTunedNow] = useState<{ name: string; fields: ReturnType<typeof tunedFields> } | null>(null);
    useEffect(() => {
        if (!selectedSize || !installed?.ready || isHy4Selected) { setTunedNow(null); return; }
        let alive = true;
        tuneEffective(selectedSize.id, resourceProfile, selectedSize.images ? vision : 'no').then(t => { if (alive) setTunedNow(t.applied && t.preset ? { name: t.preset.name, fields: tunedFields(t.changed) } : null); }).catch(() => { if (alive) setTunedNow(null); });
        return () => { alive = false; };
    }, [selectedSize?.id, installed?.ready, resourceProfile, vision, native?.jobs.filter(j => j.state === 'done').length]);
    useEffect(() => { if (tunedNow?.fields.kv) setKv(tunedNow.fields.kv as typeof kv); if (tunedNow?.fields.lowRam) setLowRam(tunedNow.fields.lowRam as typeof lowRam); }, [tunedNow]);
    const active = native?.jobs.find(isNativeJobBusy);
    // Catalog groups share quantization names. A remembered job must still belong
    // to the selected version; another family's failure stays in diagnostics.
    const selectedJob = (j: NativeJob) => !!selectedSize && (j.model === selectedSize.id ||
        (j.model === selectedSize.model && j.family === selectedSize.sourceFamily));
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
    const busy = (i: number) => expert && multiple && usedBy([i]).length > 0, freeCards = roleCards.filter(c => !busy(c.index));
    const selectedMemoryGb = selectedSize ? memoryNeeded(selectedSize) || null : null;
    const recOpts = { modelMemoryGb: selectedMemoryGb };
    const recommended = freeCards.length && freeCards.length < roleCards.length ? { ...recommendRoles(freeCards, engineVendor, recOpts), roles: { ...Object.fromEntries(roleCards.map(c => [c.index, 'off'])), ...recommendRoles(freeCards, engineVendor, recOpts).roles } as Roles } : recommendRoles(roleCards, engineVendor, recOpts);
    const loadedRoles = loadedSelected && roleCards.length > 1 ? fromLegacy(loadedSelected.gpus, roleCards, 'as_given') : null;
    // #6117: the cards the model was last started with (its run config's gpu_roles) are what a Load keeps while the page asks for the recommendation, so the box shows
    // them: it said "Recommended" and the Load ran on one card. Back to recommended, and a pick equal to the recommendation, are then sent as a choice that replaces them.
    const savedRoles = savedRolesOf(installed?.gpuRoles, roleCards);
    const savedDiffers = !!savedRoles && !sameRoles(savedRoles, recommended.roles);
    const effectiveRoles: Roles = roleCards.length > 1 ? (roles ? normalizeRoles(roles, roleCards) : loadedRoles ?? savedRoles ?? recommended.roles) : recommended.roles;
    const customRoles = !sameRoles(effectiveRoles, recommended.roles);
    const changeRoles = (next: Roles) => setRoles(sameRoles(next, recommended.roles) && !savedDiffers ? null : next);
    const backToRecommended = () => setRoles(savedDiffers ? recommended.roles : null);
    const cardsGpus: number[] = roleCards.length > 1 ? roleOrder(effectiveRoles, roleCards) : [];
    const chosenCards = cardsGpus;
    const fitHardware = { ram_gb: pcRam ? Math.max(0, pcRam - keptRam) : pcRam, vram_gb: Math.max(0, (roleCards.length > 1 ? vramOn(effectiveRoles, roleCards) : pcVram) - keptVramOn(chosenCards)) };
    // The fit label's own figures (strata_control/fit_label.py): a unified-memory chip counts only its carve-out beside the RAM (lib/native-fit.ts cardRoomGb).
    const labelHardware0 = { ram_gb: fitHardware.ram_gb, vram_gb: roleCards.length > 1 ? fitHardware.vram_gb : Math.max(0, cardRoomGb(pcGpu ? [pcGpu] : []) - keptVramOn(chosenCards)) };
    // NemoChonk-Nano-95B-A7B reads pictures on the processor below a 24 GB card and on the card from 24 GB (unified memory counts as 24 GB or more; the Image encoder device menu overrides): the 1.62 GiB reader is counted in RAM or in video memory accordingly
    const nemoPictures = isNemoSelected && !!selectedSize?.images && !noReader && vision !== 'no' ? nemochonkPicturesDevice(pcGpu, vision, selectedSize?.nemochonk?.unified) : null;
    // the DMTP5 shard (1.00 GiB) is counted only while drafting is on: it is off by default (0.2.35), Auto is off
    // Full performance keeps 2 GiB of RAM free, Leave room for my work 20 % (5 to 8 GiB): the only memory held back from the fit (the card is the experts' whole); the reader and the draft shard count at their real sizes
    const labelHardwareKept = isNemoSelected ? nemochonkKeepFitHardware(labelHardware0, nemochonkRamKeepGib(resourceProfile, pcRam, null)) : labelHardware0;
    const labelHardware = isNemoSelected ? nemochonkDraftFitHardware(nemoPictures ? nemochonkFitHardware(labelHardwareKept, nemoPictures) : labelHardwareKept, nemochonkDraftingWanted(lingMtp)) : labelHardware0;
    // the card's download total and memory line follow the chosen word table (lib/qwen4.ts withWordTable: Control's figures, the same plan as setup)
    const q4Figures = withWordTable({ downloadGb: selectedSize?.download_gb ?? null, remainingGb: selectedSize?.remaining_download_gb ?? null, fit: selectedSize ? fitOn(selectedSize, labelHardware, true, { context, kv }) : null }, q4PleOptions, q4Ple);
    // How the chosen version sits on this computer (the same rule as the version list): the page says a word only for "may run slower".
    const fitState = selectedSize ? versionFit(selectedSize, labelHardware, { context, kv }) : 'unknown';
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
    const values = useMemo(() => ({ family: selectedSize?.sourceFamily, model: selectedSize?.model, context, vision: selectedSize?.images ? vision : 'no', ...(ordinaryKv.length || isGgufSelected ? { kv } : {}), low_ram: lowRam, resourceProfile, ...(cardsGpus.length > 1 ? { gpus: cardsGpus.join(',') } : cardsGpus.length === 1 ? { gpu: cardsGpus[0] } : {}), ...(roleCards.length > 1 && roles && (customRoles || savedDiffers) ? { gpuRoles: effectiveRoles } : {}), loadAfter: true, multiple: expert && multiple, ...(q4Own ? { kv: q4Kv } : {}) }), [selectedSize?.sourceFamily, selectedSize?.model, context, vision, kv, ordinaryKv.join(','), isGgufSelected, q4Own, q4Kv, lowRam, resourceProfile, cardsGpus.join(','), roles, customRoles, savedDiffers, expert, multiple]);
    const downloadValues = { ...values, ...(draftingChoices ? { drafting } : {}), ...((isLingSelected || (isQ4Selected && qwen4MtpReady(selectedSize?.model, undefined, selectedSize?.qwen4?.backend))) && lingMtp !== 'auto' ? (isQ4Selected && q4Dflash2Ready && lingMtp === 'dflash2' ? { drafting: 'dflash2' } : { mtp: lingMtp }) : {}), ...(q4LoopReady && q4Loop === 'on' ? { loop: 'on' } : {}), ...(q4PleOptions.length ? { ple: q4Ple } : {}), ...(isLingSelected && lingSkip === 'medium' ? { ling_skip: lingSkip } : {}), vision: selectedSize?.images && vision !== 'no' ? 'yes' : 'no', loadVision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked ? { contextChosen: true } : {}) };
    useEffect(() => { if (!native?.catalog || family)
        return; const current = native.instances.find(i => i.id === native.defaultId); const rec = native.catalog.recommendation ?? { family: null, model: null }; const loadedFamily = families.find(f => f.sizes.some(s => s.id === current?.model)); const have = new Set((native.installed?.models ?? []).filter(m => m.ready).map(m => m.model)); const installedFamily = families.find(f => f.sizes.some(s => have.has(s.id))); const diskFamily = families.find(f => f.sizes.some(s => s.files_on_disk)); const f = loadedFamily ?? installedFamily ?? diskFamily ?? families.find(f => f.family === rec.family || f.sizes.some(s => s.sourceFamily === rec.family)) ?? families[0]; if (f) {
        setFamily(f.family);
        const first = f.sizes.find(s => s.id === current?.model) ?? f.sizes.find(s => have.has(s.id)) ?? f.sizes.find(s => s.files_on_disk) ?? f.sizes.find(s => s.model === rec.model) ?? f.sizes[0];
        setSize(first?.id ?? '');
        // 128K for every configuration (the engine's own recommendation is not what the app opens with).
        setContext(defaultContext(first?.multi_file ? deepseekContexts() : native.catalog.contexts));
    } }, [native?.catalog]);
    // The version that is selected: a model already on this PC shows the settings it was prepared with (so loading it never asks to download);
    // a model that is not yet downloaded starts with Read pictures ON (owner rule: pictures on by default). This runs when the SELECTION or the
    // installed settings change, not when the page opens again: coming back from another tab keeps what was chosen.
    useEffect(() => {
        if (presetPending.current) {
            presetPending.current = false;
            return;
        }
        if (!selectedSize)
            return;
        const sig = installed ? ['have', installed.model, installed.ready, installed.context, installed.contextChosen, installed.kv, installed.lowRamMode, installed.drafting, installed.lingMtp, installed.q4Ple, installed.resourceProfile].join('|') : `new|${selectedSize.id}`;
        if (sig === appliedSig)
            return;
        setAppliedSig(sig);
        if (installed) {
            // The context it was prepared with when someone chose it; a model that holds the old default (32K) without the marker opens at the new default.
            if (installed.context)
                setContext(openingContext(installed.context, contextList, installed.contextChosen === true, selectedSize.multi_file ? [OLD_DEEPSEEK_CONTEXT] : undefined));
            // Off only when the person turned it off (a saved choice on a model that has the picture files); a model prepared without them (images 'off', or an old "off" saved while the engine had no reader) starts with it ON.
            // The first time this version is seen as installed it opens from its saved settings; from then on that value is the person's (a host report that changes while a job runs never changes it).
            const known = visionPicks.current.get(selectedSize.id), value = shownVision(known, installed);
            if (known === undefined)
                visionPicks.current.set(selectedSize.id, value);
            setVision(value);
            setKv(installed.kv ?? '');
            setLowRam(installed.lowRamMode ?? 'auto');
            setDrafting(installed.drafting ?? 'auto');
            setLingMtp(installed.lingMtp ?? 'auto');
            setLingSkip(installed.lingSkip ?? 'off');
            setQ4Loop(installed.q4Loop === 'on' ? 'on' : 'off');    // the saved Loop shows as saved (a saved On was shown as Off after a restart, and a re-prepare then left it out of setup, which turns it Off)
            setQ4Ple(installed.q4Ple === 'bf16' ? 'bf16' : 'default');    // the saved word table
            // A model never tuned has no saved choice: keep the page's own (Leave room for my work) rather than flipping to Full performance.
            if (installed.resourceProfile && !loadedSelected?.resourceProfile)
                setResourceProfile(installed.resourceProfile);
        }
        else {
            setLingMtp('auto');
            setLingSkip('off');
            setQ4Ple('default');    // a model that is not installed starts with the standard word table
            setQ4Loop('off');    // a model that is not installed has no saved Loop: Off, never the last model's
            setDrafting('auto');    // a model that is not installed has no saved choice: Auto (the page never carries the last model's Drafting over to another one)
            setVision(shownVision(visionPicks.current.get(selectedSize.id), undefined));
            if (!contextPicked)    // a context the person picked stays; otherwise 128K
                setContext(defaultContext(contextList));
        }
    }, [selectedSize?.id, installed?.model, installed?.ready, installed?.context, installed?.contextChosen, installed?.kv, installed?.lowRamMode, installed?.q4Ple, installed?.drafting, installed?.lingMtp, installed?.q4Loop, installed?.resourceProfile]);    // drafting too: the saved choice that arrives after the page opened (an app restart) is the one shown, not Auto (0.2.15 release test)
    const pickVision = (next: string) => { if (selectedSize) visionPicks.current.set(selectedSize.id, next); setVision(next); };
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && (job.kind === 'load' || job.kind === 'install')) {
        setToastedJob(job.id);
        selectRemoteModel(null);
        pushToast('success', 'Model ready', 'Start a new chat when you’re ready.');
    } }, [job?.state]);
    // The picture files came without a load: a model that is loaded right now still runs without pictures until it is loaded again.
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && job.kind === 'pictures') {
        setToastedJob(job.id);
        pushToast('success', 'Picture files ready', loadedSelected && !loadedSelected.vision ? 'Load the model again to read pictures.' : 'Picture reading is ready.');
    } }, [job?.state]);
    async function perform(action: () => Promise<unknown>) { setPending(true); setError(''); try {
        await action();
    }
    catch (e) {
        setError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setPending(false);
    } }
    /* Load model: no pop-up. The press itself is the yes. The plan is read first (Control checks the free disk space); a disk that is too small is said
       here, in the page, and nothing starts. Otherwise the download or the apply-and-load starts at once, with its size and notes in the page. */
    // The model is on this computer and only its picture files are missing: the Load fetches those files itself (about 0.9 GB, once) and goes on; it does not run the installer again.
    const picturesByLoad = fetchesPictures(selectedSize, native?.packaged);
    async function load() { if (!selectedSize || runtimeUnavailable)
        return; setPlan(null); setDrafterGb(null); await perform(async () => { if (selectedSize.custom === true && !installed)
        throw new Error("This custom model is not in the installed list right now, so Strata did not start anything (it would have downloaded the official model). Wait a moment and try again, or add the files again with Use local model files.");
        if (ordinaryKv.length && !ordinaryKv.includes(kv)) throw new Error('Choose a context memory (KV) format in Expert settings. The saved format is unknown.');
        if (installed && loadsAsIs(installed, { context, vision, kv: ordinaryKv.length && installed.kv ? installed.kv : kv, lowRam, lingMtp, q4Loop, imagesOffered: !!selectedSize?.images, picturesByLoad, isLingSelected, isQ4Selected, q4Own, tunedKv: tunedNow?.fields.kv, tunedLowRam: tunedNow?.fields.lowRam, ...(q4PleOptions.length ? { q4Ple } : {}) })) {
        const result = await nativeAction<NativeJob>('operations', { kind: 'load', args: { model: selectedSize.id, resourceProfile, ...(ordinaryKv.length ? { kv } : {}), vision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked && !installed.contextChosen ? { contextChosen: true } : {}), multiple: expert && multiple, ...(draftingChoices ? { values: { drafting } } : isLingSelected && (lingMtp !== (installed?.lingMtp ?? 'auto') || lingSkip !== (installed?.lingSkip ?? 'off')) ? { values: { ...(lingMtp !== (installed?.lingMtp ?? 'auto') ? { ling_mtp: lingMtp } : {}), ...(lingSkip !== (installed?.lingSkip ?? 'off') ? { ling_skip: lingSkip } : {}) } } : isQ4Selected && (lingMtp !== (installed?.lingMtp ?? 'auto') || (q4Own && q4Loop !== (installed?.q4Loop ?? 'off'))) ? { values: { ...(lingMtp !== (installed?.lingMtp ?? 'auto') ? { q4_mtp: lingMtp } : {}), ...(q4LoopReady && q4Loop !== (installed?.q4Loop ?? 'off') ? { q4_loop: q4Loop } : {}) } } : {}), ...(roleCards.length > 1 ? (roles && (customRoles || savedDiffers) ? { gpuRoles: effectiveRoles, ...(!isHy4Selected ? { layerSplit: expert && cardsGpus.length > 1 ? split : 'auto' } : {}) } : cardsGpus.length ? { gpus: cardsGpus, gpusFromRecommendation: true, ...(!isHy4Selected ? { layerSplit: expert && cardsGpus.length > 1 ? split : 'auto' } : {}) } : {}) : {}) } });
        setJobId(result.id);
    }
    else if (installed && movesOnly(installed, { context, vision, kv, lowRam, lingMtp, q4Loop, imagesOffered: !!selectedSize?.images, picturesByLoad, isLingSelected, isQ4Selected, q4Own, tunedKv: tunedNow?.fields.kv, tunedLowRam: tunedNow?.fields.lowRam })) {
        /* One engine: the first Load of a model that Control moves to the main engine is ONE install job with progress (the one-time conversion from the files on this PC, nothing is downloaded), then the model loads on it. The disk and the reader were checked by Control (move.ok). */
        const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: { ...downloadValues, moveOnly: true, moveModel: installed.model } });
        setJobId(result.id);
    }
    else {
        const custom = installed?.custom === true || selectedSize.custom === true;
        // Older imports stored only the folder. The host verifies this ID against the
        // saved config again for both the preview and the confirmed install.
        const ownFolder = installed && 'ownGgufDir' in installed && typeof installed.ownGgufDir === 'string' ? installed.ownGgufDir : undefined;
        const source = installed?.custom_source || ownFolder;
        const label = installed?.display_name || selectedSize.displayName;
        if (custom && (!source?.trim() || !label?.trim())) {
            throw new Error(`${tr('Other local models')} · ${tr('Choose a model file or enter its full path.')}`);
        }
        const prepareValues = custom
            ? { ...downloadValues, customModelId: selectedSize.id, custom_label: label, gguf_dir: source }
            : downloadValues;
        const planned = await api.post<Record<string, any>>('/api/native/plan', prepareValues);
        if (planned?.plan?.disk_short) {
            setPlan(planned);
            return;
        }
        setDrafterGb(planned?.drafting?.needed ? Number(planned.drafting.gb) || null : null);
        const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: prepareValues });
        setJobId(result.id);
    } }); }
    /* Unload / Use in chat: a refusal (a chat is still using the model) is said here, beside the button, not far below the page. */
    async function loadedAction(path: string) { setLoadedError(''); setPending(true); try {
        await nativeAction(path);
    }
    catch (e) {
        setLoadedError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setPending(false);
    } }
    // The drafter note belongs to the download that is running; the not-enough-disk message belongs to the version it was said for.
    useEffect(() => { if (!active) setDrafterGb(null); }, [!!active]);
    useEffect(() => { setPlan(null); }, [selectedSize?.id]);
    const museCards = roleOrder(effectiveRoles, roleCards).map(index => {
        const card = roleCards.find(c=>c.index===index)!;
        return {index, name:card.name, bus:card.bus};
    });
    return <Screen plainHeader title={tr("Models")} actions={<Btn icon="sliders" aria-pressed={expert} aria-expanded={expert} aria-controls="native-expert-settings" onClick={() => {
        // Hakua's additional cards can push the expert controls below the fold.
        // Only reveal them on explicit activation, not when restoring a saved view.
        if (!expert) requestAnimationFrame(() => document.getElementById('native-expert-settings')?.scrollIntoView({ block: 'start' }));
        setExpert(v => !v);
        setMultiple(false);
    }}>{tr(expert ? 'Close expert mode' : 'Expert mode')}</Btn>}>
  <div className="native-model-layout native-model-layout--fit">
   <div className="stack">
    <ServedModels/>
    <HubDownloads/>
    <SafeConstellationsCard/>
    {tr(retiredModels.length ? <section className="st-card native-retired" role="status">{retiredModels.map(m => <p key={m.model} className="small"><strong>{m.model_name ?? m.model}</strong> <span className="muted">{m.retired?.line}</span></p>)}</section> : null)}
    {tr(native?.instances.length && expert ? <section className="st-card native-running"><h2 className="h4">{tr(native.instances.length === 1 ? 'Loaded model' : 'Loaded models')}</h2>{tr(native.instances.map(i => <div key={i.id}><span><strong>{tr(i.label)}</strong><small>{tr(i.gpus.length ? i.gpus.map((g, n) => `GPU ${g}${i.gpus.length > 1 && n === i.gpus.length - 1 ? ' (Main)' : ''}`).join(' + ') : 'Automatic GPU')} · {tr(i.status === 'ready' ? i.phase : i.status)}{tr(native.defaultId === i.id ? ' · Chat default' : '')}</small>{tr(i.error ? <small className="inline-error">{tr(plainFailureText(i.error).message)}</small> : null)}</span>{tr(expert && multiple && native.defaultId !== i.id ? <Btn size="sm" variant="ghost" onClick={() => void loadedAction(`instances/${i.id}/default`)}>{tr("Use in chat")}</Btn> : null)}<Btn size="sm" disabled={pending || !!active} onClick={() => void loadedAction(`instances/${i.id}/unload`)}>{tr("Unload")}</Btn></div>))}{tr(loadedError ? <ErrorNotice message={loadedError} next={tr("Stop or answer the chat that is still using this model, then try again.")} onDismiss={() => setLoadedError('')}/> : null)}</section> : null)}
    <section className="st-card native-choice"><div className="native-family-block"><div className="native-choice__head"><span className="native-choice__label">{tr("Model")}</span><span className="native-choice__tools">{HUB_SEARCH_TERMS.map(term =>
        <Btn key={term} icon="search" size="sm" variant="ghost" onClick={() => setHubSearch(term)}>{term || tr('Browse HF Hub')}</Btn>
      )}</span></div>{tr(families.length ? <FamilySwitch families={families} selected={selectedFamily?.family} onPick={f => { setFamily(f.family); setSize((f.sizes.find(s => native?.installed?.models.some(m => m.model === s.id && m.ready)) ?? f.sizes.find(s => s.files_on_disk) ?? f.sizes[0])?.id ?? ''); setVision('yes'); setError(''); setLoadedError(''); }}/> : null)}</div>{isMuse ? <>
      <GpuRoles cards={roleCards} roles={effectiveRoles} custom={customRoles} recommendedRoles={recommended.roles} vendor={engineVendor} disabled={!!active || !!resident || !!muse?.busy} onChange={changeRoles} onBack={backToRecommended} ramGb={pcRam} usedBy={i => usedBy([i])}/>
      <MuseBench options={museOptions} cards={museCards} expert={expert} blocked={!!active} onMonitor={()=>go('monitor')}/>
     </> : <>
     {tr(selectedFamily && (!selectedSize || selectedSize.needsNewerEngine) ? <><h2 className="h3">{tr("This model needs a newer engine.")}</h2><p className="small muted">{tr("Update your engine or import a local GGUF for this model.")}</p><Btn onClick={() => { setSettingsSection('About'); go('settings'); }}>{tr("Update engine")}</Btn><Btn variant="ghost" onClick={onImport ?? onOtherModels}>{tr("Use a local GGUF\u2026")}</Btn></> : null)}{tr(!selectedFamily && !listPending ? <><h2 className="h3">{tr("Set up Strata")}</h2><p className="small muted">{tr("Connect your local installation to choose an optimized model.")}</p><Btn variant="primary" onClick={onConnectEngine ?? (() => { setSettingsSection('About'); go('settings'); })}>{tr("Connect engine")}</Btn>{tr(native?.error ? <p className="small inline-error">{tr(native.error)}</p> : null)}<Btn variant="ghost" onClick={onOtherModels}>{tr("Other local models")}</Btn></> : null)}
     {tr(selectedSize ? <>
      <div className="native-choice__head"><span className="native-choice__label">{tr("Version")}</span><span className="native-choice__tools">{expert ? <NativePresets values={values} onApply={v => { const f = families.find(f => f.family === v.family || f.sizes.some(s => s.sourceFamily === v.family)); if (!f)
        return; presetPending.current = true; setFamily(f.family); setSize(f.sizes.find(s => s.model === v.model && (s.sourceFamily === v.family || f.family === v.family))?.id ?? ''); setContext(v.context ?? 32768); setVision(v.vision ?? 'no'); setKv(v.kv ?? 'int8'); setLowRam(v.low_ram ?? 'auto'); }}/> : null}<Btn icon="models" size="sm" variant="ghost" onClick={() => setManage(true)}>{tr("Manage models")}</Btn></span></div>
      <div className="native-version"><VersionPicker pick={native?.catalog?.recommendation} versions={selectedFamily?.sizes ?? []} details={expert} selectedId={selectedSize.id} hardware={labelHardware} cache={{ context, kv, drafter: fitDrafter }} downloaded={readyIds} onSelect={id => { const f = families.find(f => f.sizes.some(s => s.id === id)); if (f) { setFamily(f.family); setSize(id); setError(''); setLoadedError(''); } }} onOwnGguf={() => (onImport ?? onOtherModels)()}/></div>
      {tr(fitState === 'ssd' && !isQ4Selected && !isLingSelected ? <p className="small muted native-spill-note"><Icon name="disk" size={16}/>{tr("may run slower")}</p> : null)}
      {tr(isGgufSelected && selectedSize?.hy4?.fit?.level === 'tight' ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This build wants about {0} GB of RAM and this PC has {1} GB: the experts that do not fit are read from the SSD, which is much slower.", [selectedSize.hy4.ram_need_gb, Math.round(pcRam ?? 0)])}{tr(selectedSize.hy4.fit.suggest ? <> {tr("The less-RAM build needs about {0} GB.", [selectedFamily?.sizes.find(s => s.model === selectedSize.hy4!.fit!.suggest)?.ram_needed_gb])}</> : null)}</p> : null)}
      <div className="native-choice__row">
       <div className="native-choice__col"><span className="native-choice__label">{tr("Conversation context")}</span><Select ariaLabel={tr("Conversation context")} value={String(context)} options={contextChoices(contextList, context).map(n => ({ value: String(n), label: n >= 1048576 && n % 1048576 === 0 ? `${n / 1048576}M` : n % 1024 === 0 ? `${n / 1024}K` : `${n.toLocaleString()} tokens` }))} onChange={n => { setContextPicked(true); setContext(Number(n)); }}/></div>{tr(!isQ4Selected && selectedSize?.multi_file && deepseekContextNote(context) ? <p className="small muted native-spill-note"><Icon name="info" size={16}/>{tr(deepseekContextNote(context))}</p> : null)}
       {tr(isNemoSelected && selectedSize?.nemochonk?.drafting_words ? <p className="small muted native-vision-note" role="status">{tr(selectedSize.nemochonk.drafting_words)}</p> : null)}{tr(!draftingChoices && draftLayerShown ? <div className="native-choice__col"><span className="native-choice__label">{tr("Drafting")}</span><Select ariaLabel={tr("Drafting")} value={draftLayerValue} disabled={!!active || draftLayerLocked} options={draftLayerChoices.map(v => ({ value: v, label: loadedSelected?.drafterMissing?.kind === v && v === 'dflash2' ? tr("{0} (download {1} GB)", [tr(draftLayerWords[v]), String(loadedSelected.drafterMissing.gb ?? '')]) : tr(draftLayerWords[v]), ...(v === 'dflash2' && q4Dflash2Note ? { disabled: true, title: q4Dflash2Note } : v === 'dflash2' && q4Dflash2Hint ? { title: q4Dflash2Hint } : {}) }))} onChange={v => setLingMtp(String(v))}/>{tr(q4Dflash2Note ? <span className="small muted native-drafting-note">{tr(q4Dflash2Note)}</span> : q4Dflash2Hint && draftLayerValue === 'dflash2' ? <span className="small muted native-drafting-note">{tr(q4Dflash2Hint)}</span> : null)}</div> : null)}
       {tr(draftingChoices ? <div className="native-choice__col"><span className="native-choice__label">{tr("Drafting")}</span><Select ariaLabel={tr("Drafting")} value={drafting} disabled={!!active} options={draftingChoices.map(v => ({ value: v, label: loadedSelected?.drafterMissing?.kind === v && (v === 'mtp' || v === 'dflash2') ? tr("{0} (download {1} GB)", [tr(draftingWords[v]), String(loadedSelected.drafterMissing.gb ?? '')]) : tr(draftingWords[v]) }))} onChange={v => setDrafting(String(v))}/></div> : null)}
       {tr(!isHy4Selected || isLingSelected || isQ4Selected ? <div className="native-choice__col"><span className="native-choice__label">{tr("Computer use")}</span><div className="native-resource-choice"><button aria-pressed={resourceProfile === 'work'} data-selected={resourceProfile === 'work'} onClick={() => setResourceProfile('work')}><Icon name="computer" size={20}/><span><strong>{tr("Leave room for my work")}</strong><small>{tr(isQ4Selected || isNemoSelected ? qwen4RamReserveHint("work") : "Keeps 5-8 GB of memory free for other programs.")}</small></span>{tr(resourceProfile === 'work' ? <Icon name="check" size={15}/> : null)}</button><button aria-pressed={resourceProfile === 'performance'} data-selected={resourceProfile === 'performance'} onClick={() => setResourceProfile('performance')}><Icon name="bolt" size={20}/><span><strong>{tr("Full performance")}</strong><small>{tr(isQ4Selected || isNemoSelected ? qwen4RamReserveHint("performance") : "Give Strata priority")}</small></span>{tr(resourceProfile === 'performance' ? <Icon name="check" size={15}/> : null)}</button></div></div> : null)}
      </div>
      {tr(q4 ? <Qwen4Plan selectedModel={selectedSize?.model} q4={q4} loop={q4Loop} onLoop={setQ4Loop} loopOffered={q4Own} pleOptions={q4PleOptions} ple={q4Ple} onPle={setQ4Ple} pleBaseGb={selectedSize?.files_on_disk ? selectedSize?.remaining_download_gb ?? null : selectedSize?.download_gb ?? null} disabled={!!active}/> : null)}
      {tr(loadedSelected?.drafterOffer ? <div className="native-drafter-offer" role="status"><span>{tr(loadedSelected.drafterOffer.kind === 'dflash2' ? "Download the DFlash2 drafter ({0} GB) for faster replies" : "Download the draft layer ({0} GB) for faster replies", [String(loadedSelected.drafterOffer.gb ?? '')])}</span><Btn variant="primary" disabled={pending || !!active} onClick={() => perform(async () => { const r = await nativeAction<NativeJob>('operations', { kind: 'drafter', args: { model: selectedSize!.id } }); setJobId(r.id); })}>{tr("Download")}</Btn><Btn disabled={pending} onClick={() => perform(async () => { await nativeAction('operations', { kind: 'drafter-decline', args: { model: selectedSize!.id } }); })}>{tr("Not now")}</Btn></div> : null)}
      {tr(loadedSelected?.drafterReadyKind === 'dflash2' ? <div className="native-drafter-offer" role="status"><span>{tr("The DFlash2 drafter is downloaded. The model keeps its current drafter until it loads again.")}</span><Btn variant="primary" disabled={pending || !!active} onClick={() => load()}>{tr("Reload to use DFlash2")}</Btn></div> : null)}
      {tr(!isLingSelected && !isQ4Selected && contextIsTight(fitHardware.vram_gb, context, kv, selectedSize?.context_fit) ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This much context takes about {0} GB of graphics memory and leaves little room for the model on this card. Strata will try it; if it does not start, choose a shorter context.", [contextCacheGb(context, kv, selectedSize?.context_fit).toFixed(1)])}</p> : null)}
      {tr((!isQ4Selected || q4Dflash2Ready) && loadedSelected?.metrics?.engine?.drafting_note ? <p className="small muted native-spill-note">{tr(String(loadedSelected.metrics.engine.drafting_note))}</p> : null)}
      {tr(loadedCommit ? <div className="native-commit-note" role="status"><p className="small"><Icon name="warning" size={16}/>{tr("Windows is close to its memory limit (memory plus page file). Strata may stop without a message. Make the Windows page file larger, or choose a shorter context.")}</p><p className="small muted">{tr("{0} GB of {1} GB are left.", [loadedCommit.left, loadedCommit.limit])}</p></div> : null)}
      {roleCards.length > 1 ? <GpuRoles cards={roleCards} roles={effectiveRoles} custom={customRoles} recommendedRoles={recommended.roles} vendor={engineVendor} disabled={!!active} onChange={changeRoles} onBack={backToRecommended} memoryGb={selectedSize ? memoryNeeded(selectedSize) || null : null} ramGb={pcRam} spillGb={selectedSize ? fitOn(selectedSize, fitHardware).spillGb : 0} usedBy={i => usedBy([i])}/> : null}
      {tr(isNemoSelected && roleCards.length > 1 && nemochonkPeerFallbackNotice(selectedSize?.nemochonk, Object.values(effectiveRoles).filter(r => r !== 'off').length) ? <p className="small muted native-cards__note" role="status"><Icon name="warning" size={16}/>{tr(nemochonkPeerFallbackNotice(selectedSize?.nemochonk, Object.values(effectiveRoles).filter(r => r !== 'off').length)!)}</p> : null)}
      {tr(roleCards.length > 1 && (native?.hardware?.gpus ?? []).length > roleCards.length ? <p className="small muted native-cards__note">{tr('Not used: {0} (another make of graphics card than this engine drives).', [(native?.hardware?.gpus ?? []).filter(g => !roleCards.some(r => r.index === g.index && r.vendor === g.vendor)).map(g => g.name).join(', ')])}</p> : null)}
      {tr(selectedSize?.images || noReader ? <><div className="native-image-reading"><label title={noReader ? tr("Needs an engine update") : undefined}><input type="checkbox" checked={!noReader && vision !== 'no'} disabled={noReader || !!active} onChange={e => pickVision(e.target.checked ? 'yes' : 'no')}/><span><strong>{tr("Read pictures")}</strong></span></label>{tr(expert && (!isHy4Selected || isNemoSelected) && vision !== 'no' ? <Select ariaLabel={tr("Image encoder device")} value={vision === 'yes' ? 'yes' : vision} options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null)}{tr(expert && isGlimmerSelected && vision !== 'no' ? <Select ariaLabel={tr("Image encoder device")} value={vision === 'yes' ? 'yes' : vision} options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null)}</div>{tr(nemoNotOffered ? <p className="small muted native-vision-note" role="status">{tr(nemoNotOffered)}</p> : null)}{tr(glimmerNotOffered ? <p className="small muted native-vision-note" role="status">{tr(glimmerNotOffered)}</p> : null)}{tr(nemoPictures ? <p className="small muted native-vision-note" role="status">{tr(vision === 'yes' && selectedSize?.nemochonk?.vision_words ? selectedSize.nemochonk.vision_words : nemochonkPicturesNote(nemoPictures))}</p> : null)}{tr(vision !== 'no' && !noReader && !active && loadedSelected?.picturesNote ? <p className="small muted native-vision-note" role="status">{tr(loadedSelected.picturesNote)}</p> : null)}</> : null)}
     </> : null)}
     <EngineWarning native={native} family={selectedFamily?.family} onSetup={() => go('setup')}/>
     <EngineUpdateCard native={native} busy={!!active}/>
     {installed?.update && !selectedSize?.custom ? <V3UpdateCard model={selectedSize!.id} update={installed.update} hint={q4?.update_hint} busy={!!active || pending} job={native?.jobs.filter(j => j.kind === 'update-model' && j.model === selectedSize!.id).at(-1)} onStart={async () => { await perform(async () => { const result = await nativeAction<NativeJob>('operations', { kind: 'update-model', args: { model: selectedSize!.id } }); setJobId(result.id); }); }}/> : null}
     {!active && installed && moveNote(installed) ? <p className="small muted native-move-note" role="status">{tr(moveNote(installed)!)}</p> : null}
     <EngineUpdateDialog open={false} onClose={() => {}}/>
     {tr(active ? <NativeProgress job={active} label={jobLabel(active)}/> : null)}
     {tr((!isQ4Selected || (q4Dflash2Ready && lingMtp === 'dflash2')) && active && drafterGb ? <p className="small muted native-spill-note"><Icon name="info" size={16}/>{tr(nowDrafter === 'mtp' && !(isQ4Selected && lingMtp === 'dflash2') ? (splitCards && drafting === 'auto' ? "Auto uses the all-cards split engine with the MTP draft layer: about {0} GB to download, once." : "Choosing MTP downloads its drafter: about {0} GB, once.") : "Choosing DFlash2 downloads its drafter: about {0} GB, once.", [drafterGb])}</p> : null)}
     {tr(job?.state === 'error' && job.kind !== 'update-model' ? <ErrorNotice message={job.error ?? job.summary} action={tr("Retry")} onRetry={() => void load()}/> : null)}
     {tr(plan?.plan?.disk_short ? <ErrorNotice message={plan.plan.disk_short}/> : null)}
     {tr(error ? <ErrorNotice message={error} onDismiss={() => setError('')}/> : null)}
     {selectedSize && installed?.ready && !isHy4Selected ? <NativeTuneBadge model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'}/> : null}
     {runtimeUnavailable ? <p className="small inline-error" role="status">{tr(runtimeUnavailable)}</p> : null}
     <div className="native-model-actions">{tr(!loadedSelected && !listPending && !installed?.ready && selectedSize?.files_on_disk && !active ? <span className="native-download-size small muted">{(q4Figures.remainingGb ?? 0) > 0 ? tr("Model files on disk · {0} extra download", [sizeGb(q4Figures.remainingGb!)]) : tr("Model files on disk")}</span> : !loadedSelected && !listPending && !installed?.ready && selectedSize?.download_gb && !active ? <span className="native-download-size small muted">{tr("{0} download", [sizeGb(q4Figures.downloadGb ?? selectedSize.download_gb)])}</span> : null)}{tr(loadedSelected ? <>{tr(!expert ? <Btn disabled={pending || !!active} onClick={() => void perform(() => nativeAction(`instances/${loadedSelected.id}/unload`))}>{tr("Unload")}</Btn> : null)}{tr(onReady ? <Btn variant="primary" onClick={onReady}>{tr("Start chatting")}</Btn> : <span className="native-ready">{tr("Ready")}</span>)}</> : onReady && native?.instances.some(i => i.status === 'ready') ? <Btn variant="primary" onClick={onReady}>{tr("Start chatting")}</Btn> : <>{tr(installed?.ready && !selectedSize?.custom ? <Btn variant="ghost" disabled={pending || !!active || !selectedSize} onClick={() => setResetting(selectedSize!.id)}>{tr("Reset settings")}</Btn> : null)}{tr(!isHy4Selected ? <Btn icon="gauge" disabled={!!runtimeUnavailable || listPending || !installed?.ready || !native?.available || !!active || !selectedSize || selectedSize.needsNewerEngine} onClick={() => setTuneOpen(true)}>{tr("Tune model")}</Btn> : null)}<Btn variant="primary" icon="models" disabled={pending || listPending || !!runtimeUnavailable || !native?.available || !!active || !selectedSize || !!selectedSize.needsNewerEngine || !!glimmerNotOffered || !!nemoNotOffered || lingNoEngine || q4NoEngine} onClick={() => void load()}>{selectedSize?.files_on_disk && !installed?.ready && !pending && !listPending ? tr('Set up & load') : tr(pending || listPending ? 'Checking…' : installed?.ready ? (installed.settings_epoch?.refresh ? 'Prepare again & load' : 'Load model') : 'Download & load')}</Btn></>)}</div>
    </>}
    </section>
    {tr(expert && !isMuse && IMAGE_GENERATION_VISIBLE ? <><details className="native-generation"><summary>{tr("Image generation ")}<span className="muted">{tr("Optional")}</span></summary><RunImageModel library={imageLibrary} disabled={pending || !!active} onChange={() => { }}/></details></> : null)}
    {tr(expert && !isMuse ? <section id="native-expert-settings" className="st-card native-execution"><h2 className="h4">{tr("Expert settings")}</h2>{tr(tunedNow ? <p className="small muted native-tuned-note">{tr("Showing the values of your tuning '{0}'.", [tunedNow.name])}</p> : null)}<label className="native-toggle"><span><strong>{tr("Run multiple models")}</strong><small>{tr("Loading another model keeps the others loaded.")}</small></span><button className="st-toggle" role="switch" aria-label={tr("Run multiple models")} aria-checked={multiple} onClick={() => setMultiple(v => !v)}/></label>{tr(cardsGpus.length > 1 && !isHy4Selected ? <label className="native-setting-row"><span><strong>{tr("Layer split")}</strong></span><input className="st-input" value={split} placeholder={tr("auto or 16,32")} onChange={e => setSplit(e.target.value)}/></label> : null)}{tr(isGgufSelected ? <div className="native-field-grid" data-single><label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Context memory")} value={kv === 'fp16' ? 'fp16' : 'int8'} options={KV_GGUF_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.hint }))} onChange={setKv}/><small className="muted native-kv-hint">{tr(KV_GGUF_CHOICES.find(c => c.value === (kv === 'fp16' ? 'fp16' : 'int8'))!.hint)}</small></label></div> : null)}{tr(isGlimmerSelected ? <div className="native-field-grid" data-single><label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Context memory")} value={KV_GLIMMER_CHOICES.some(c => c.value === kv) ? kv : 'auto'} options={KV_GLIMMER_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.detail }))} onChange={setKv}/>{tr(KV_GLIMMER_CHOICES.find(c => c.value === (KV_GLIMMER_CHOICES.some(x => x.value === kv) ? kv : 'auto'))?.detail ? <small className="muted native-kv-hint">{KV_GLIMMER_CHOICES.find(c => c.value === (KV_GLIMMER_CHOICES.some(x => x.value === kv) ? kv : 'auto'))!.detail}</small> : null)}</label></div> : null)}{tr(hasKvChoice(selectedFamily?.family) || !isHy4Selected ? <div className="native-field-grid" data-single={!hasKvChoice(selectedFamily?.family) || isHy4Selected || undefined}>{tr(hasKvChoice(selectedFamily?.family) ? (ordinaryKv.length ? <label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Native KV format")} value={kv} options={[...(!ordinaryKv.includes(kv) ? [{ value: kv, label: 'Unknown saved format - choose a format' }] : []), ...KV_CHOICES.filter(c => ordinaryKv.includes(c.value)).map(c => ({ value: c.value, label: c.label, title: c.hint }))]} onChange={setKv}/>{tr(KV_CHOICES.find(c => c.value === kv)?.hint ? <small className="muted native-kv-hint">{tr(KV_CHOICES.find(c => c.value === kv)!.hint)}</small> : null)}</label> : <p className="small muted">{servingPolicy?.note ?? tr('Reading saved settings…')}</p>) : null)}{tr(!isHy4Selected ? <label className="input-field"><span>{tr("Low-RAM mode")}</span><Select ariaLabel={tr("Native low RAM mode")} value={lowRam} options={['auto', 'resident', 'mmap'].map(v => ({ value: v, label: v === 'auto' ? 'Automatic' : v === 'resident' ? 'Keep experts in RAM' : 'Read experts from disk' }))} onChange={setLowRam}/></label> : null)}</div> : null)}{tr(installed ? <><NativeSettingsFile model={installed.model}/><NativeSettings model={installed.model}/></> : <p className="small muted native-unprepared-note">{tr("More engine parameters become available after preparing this version.")}</p>)}</section> : null)}
    {expert && <ExpertCatalog/>}
   </div>
   <aside className="stack stack--lg"><PcComputer diskGb={selectedSize?.multi_file ? selectedSize.disk_gb ?? selectedSize.download_gb : null} gpuName={pcGpu?.name} engineMissing={!(native?.hardware?.gpus ?? []).length && engineMissingFor(native, selectedFamily?.family) && !native?.engine?.wrongMake} ramGb={pcRam} vramGb={pcVram} vramAllGb={pcGpus.reduce((n, g) => n + g.vram_gb, 0) || undefined} loaded={loadedModels} selectedLoaded={!!selectedSize && loadedModels.some(m => m.id === selectedSize.id)} inUse={keptModels.length ? { ramGb: Math.round(keptRam), vramGb: Math.round(keptVramOn(chosenCards)) } : null} fit={q4Figures.fit ?? null}/><section className="st-card"><h2 className="h4">{tr("Model files")}</h2><code className="native-path">{native?.downloadDirectory ?? installed?.dataFolder ?? native?.installed?.data_folder ?? 'Choose an installation'}</code><div className="model-files__actions"><Btn size="sm" variant="secondary" onClick={() => { setSettingsSection('Storage'); go('settings'); }}>{tr("Storage settings")}</Btn><Btn size="sm" variant="secondary" onClick={onOtherModels} className="other-models">{tr("Other local models\u2026")}</Btn></div></section><div className="native-api-link"><Btn size="sm" variant="ghost" icon="link" onClick={() => { setSettingsSection('Models'); go('settings'); }}>{tr("Connect an API model")}</Btn></div></aside>
  </div>
  
  {hubSearch !== null && <HfHubBrowser open initialSearch={hubSearch} onClose={() => setHubSearch(null)}/>}
  <NativeDeleteDialog id={deleting} onClose={() => setDeleting(null)}/>
  <NativeResetDialog id={resetting} installValues={downloadValues} onClose={() => setResetting(null)} onStarted={setJobId}/>
  <Dialog open={manage} className="native-manage-dialog" title={tr("Manage models")} onClose={() => setManage(false)} actions={<><Btn variant="ghost" size="sm" icon="folder" className="native-manage-import" onClick={() => { setManage(false); (onImport ?? onOtherModels)(); }}>{tr("Use local model files (.strata or .gguf)…")}</Btn><Btn variant="primary" onClick={() => setManage(false)}>{tr("Done")}</Btn></>}><div className="native-manage">
   {tr(downloaded.some(m => !m.retired && (m.ready || m.diskGb)) ? <div className="native-manage-list" role="list">{tr(downloaded.filter(m => !m.retired && (m.ready || m.diskGb)).map(m => {
     const v = allSizes.find(x => x.id === m.model);
     const fam = v ? families.find(x => x.sizes.includes(v)) : undefined;
     const loaded = native?.instances.some(i => i.model === m.model && i.status === 'ready');
     const rowTitle = m.custom ? (m.display_name || (v ? versionName(v) : m.model_name ?? m.model)) : (v && fam ? `${fam.title} · ${versionName(v)}` : (m.model_name ?? m.model));
     const subParts = m.custom
       ? [tr('Custom'), fam?.title ?? m.base_model ?? '', m.diskGb ? sizeGb(m.diskGb) : '']
       : [v ? catalogVersionLabel(v) : '', m.diskGb ? sizeGb(m.diskGb) : ''];
     const rowSub = subParts.filter(part => part && (!v || part !== versionName(v))).join(' · ');
     const isCurrent = selectedSize?.id === m.model;
     return <div className="native-manage-row" role="listitem" key={m.model} data-selected={isCurrent || undefined}>
     <span className="native-manage-name">
       <span className="native-manage-title"><strong>{rowTitle}</strong><span className={loaded ? 'version-tag version-tag--have' : m.custom ? 'version-tag version-tag--custom' : 'version-tag'}>{tr(loaded ? 'Loaded' : m.custom ? 'Local' : 'Downloaded')}</span></span>
       {rowSub ? <small>{rowSub}</small> : null}
     </span>
     <span className="native-manage-actions"><Btn size="sm" variant="secondary" disabled={!!active || !v || isCurrent} onClick={() => { if (v) { if (fam) setFamily(fam.family); setSize(v.id); } setManage(false); }}>{tr(isCurrent ? 'Selected' : 'Use version')}</Btn><Btn size="sm" variant="danger" disabled={!!active} onClick={() => setDeleting(m.model)}>{tr(m.custom ? "Remove from Strata" : "Delete")}</Btn></span>
    </div>; }))}</div> : <p className="small muted native-manage-empty">{tr("No downloaded models")}</p>)}
  </div></Dialog>
 {selectedSize && !isHy4Selected ? <NativeTune open={tuneOpen} onClose={() => setTuneOpen(false)} model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'} visionUnavailable={noReader}/> : null}
 </Screen>;
}
/** setup's "5/7: downloading …" as a sentence a person can read. */
/** The listed context sizes, plus the model's own when it is a size set by hand in its run config (the select would show nothing, and a load would silently pick another). */
export function contextChoices(listed: number[], current: number): number[] {
    return current > 0 && !listed.includes(current) ? [...listed, current].sort((a, b) => a - b) : listed;
}
function installStepLabel(step?: string): string {
    const n = Number(step?.match(/^(\d+)\//)?.[1]);
    if (!n)
        return step ? 'Getting things ready…' : 'Downloading and preparing model files…';
    return n <= 2 ? 'Checking your computer…' : n <= 4 ? 'Getting things ready…' : n === 5 ? 'Downloading your model…' : n === 6 ? 'Preparing your model for Strata…' : 'Finishing up…';
}
/** The formats of the conversation cache and what each costs, in one line (the memory figures are from docs/DETAILS.md: Q4 half of 8-bit, K8/V4 23% less). */
/** A Hy4-Flash GGUF build keeps its latent cache as Q8_0 (INT8, the default) or FP16 (the engine's two formats; the others are Flash-Next's). */
const KV_GGUF_CHOICES = [
    { value: 'int8', label: 'INT8', hint: 'INT8 is the standard: good quality and a medium amount of memory.' },
    { value: 'fp16', label: 'FP16', hint: 'FP16 is exact and uses more memory for the conversation cache than INT8.' },
];
const KV_CHOICES = [
    { value: 'fp16', label: 'FP16', hint: 'FP16 uses 16-bit context storage.' },
    { value: 'int8', label: 'INT8', hint: 'INT8 is the standard: good quality and a medium amount of memory.' },
    { value: 'q4_0', label: 'Q4', hint: 'Q4 uses about half the memory of INT8, but is less precise on very long documents.' },
    { value: 'k8v4', label: 'K8 / V4', hint: 'K8 / V4 uses about a quarter less memory than INT8 and is more precise than Q4. Prompts are 2 to 5% slower.' },
];
const KV_GLIMMER_CHOICES = [
    { value: 'auto', label: 'Automatic', detail: 'Selects optimal global KV format per GPU VRAM and architecture (NVFP4 on Blackwell, Q4_1/Q8_0/FP16 elsewhere).' },
    { value: 'fp16', label: 'FP16', detail: 'Full 16-bit global KV cache for maximum accuracy on 24 GB+ / UMA systems.' },
    { value: 'q8_0', label: 'Q8_0', detail: '8-bit quantized global KV cache (half the VRAM of FP16).' },
    { value: 'q5_0', label: 'Q5_0', detail: '5-bit quantized global KV cache.' },
    { value: 'q4_1', label: 'Q4_1', detail: '4-bit affine global KV cache for compact 12-16 GB setups.' },
    { value: 'nvfp4', label: 'NVFP4', detail: 'Native FP4 global KV cache on Blackwell GPUs.' },
    { value: 'q4_0', label: 'Q4_0', detail: '4-bit symmetric global KV cache.' },
];
/**
 * What a running job is doing, and nothing else: one line with the step, one small line with the numbers when there are any, a thin bar, and Stop as a
 * plain word. A soft ring breathes beside the step (transform and opacity only; still under reduced motion). The bar fills with the real percent, or
 * glides while no percent is known.
 */
export function NativeProgress({ job, label }: {
    job: NativeJob;
    label?: string;
}) {
    const download = installProgress(job.result?.install), detailsText = [job.details, job.result?.install?.engine?.details].filter(Boolean).join('\n');
    const eta = useDownloadEta(job.kind === 'install' ? download : undefined, job.id);
    const [stopping, setStopping] = useState(false), [error, setError] = useState('');
    async function stop() { setStopping(true); setError(''); try {
        await nativeAction(`operations/${job.id}/cancel`);
    }
    catch (e) {
        setError(e instanceof Error ? e.message : String(e));
    }
    finally {
        setStopping(false);
    } }
    const running = isNativeJobBusy(job), cancelling = job.state === 'cancelling', stoppable = ['install', 'load', 'pictures', 'autotune', 'recheck'].includes(job.kind);
    const kindTitle = job.kind === 'install' ? (label ? tr('Preparing {0}', [label]) : 'Preparing your model') : job.kind === 'load' ? 'Loading model' : job.kind === 'pictures' ? 'Downloading the picture files' : job.kind === 'autotune' || job.kind === 'recheck' ? 'Tuning your model' : 'Engine operation';
    const step = job.kind === 'install' ? (job.result?.install?.label ?? (download && /^5\//.test(job.result?.install?.step ?? '') ? stageText(installStage(job.result?.install)) : installStepLabel(job.result?.install?.step))) : job.summary;
    /* #7742: files that are already on this PC (a local GGUF start) never move the figure: a bar at 0% and '0.0 / 12.1 GB' looked like a re-download that hangs. Until bytes or a step are reported the bar is the moving one and no figure is shown. */
    const noFigure = !download || !(Number(download.done_gb) > 0 || Number(download.percent) > 0);
    const percent = !noFigure && Number.isFinite(download.percent) ? Math.max(0, Math.min(100, Number(download.percent))) : null;
    const numbers = noFigure ? '' : [percent !== null ? `${Math.round(percent)}%` : '', download && Number.isFinite(download.done_gb) && Number.isFinite(download.total_gb) ? `${download.done_gb!.toFixed(1)} / ${download.total_gb!.toFixed(1)} GB` : '', eta].filter(Boolean).join(' · ');
    const words = tr(cancelling ? 'Stopping…' : step || kindTitle);
    return <section className="st-card native-progress" aria-live="polite" data-state={job.state}>
        <div className="native-progress__row">
            <span className="native-progress__ring" aria-hidden="true"/>
            <div className="native-progress__text"><p className="native-progress__step">{words}</p>{numbers ? <p className="native-progress__numbers">{numbers}</p> : null}</div>
            {stoppable && running ? <button type="button" className="native-progress__stop" disabled={stopping || cancelling} onClick={() => void stop()}>{tr(stopping || cancelling ? 'Stopping…' : 'Stop')}</button> : null}
        </div>
        {running ? <div className="native-progress__bar" role="progressbar" aria-label={words} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined} data-indeterminate={percent === null || undefined}><i style={percent !== null ? { transform: `scaleX(${percent / 100})` } : undefined}/></div> : null}
        <DownloadParts parts={job.result?.install?.parts}/>
        {detailsText ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{detailsText}</pre></details> : null}
        {error ? <ErrorNotice message={error}/> : null}
    </section>;
}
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
