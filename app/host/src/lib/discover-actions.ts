import { profileTransferGb, starterPle } from './starter';
import type { NativeState } from './native';
import type { CatalogModel, CatalogVersion } from './native-catalog';
import { DSV41_FAMILY, DSV41_CONTEXTS, GLIMMER_FAMILY, GLIMMER_CONTEXTS, HY4_FAMILY, HY4_CONTEXTS, NEMOCHONK_CONTEXTS, NEMOCHONK_FAMILY } from './native-catalog';
import { versionContext } from './default-context';
import { libraryAction, type LibraryEntry } from './model-library';
import { exactPick, expectedSsdGb, modelUnavailable, shapeEngineUsable } from './model-pick';
import { quantEligibility, starterSelection } from './quant-recommendations';
import { versionMemoryGb } from './native-fit';
import { QWEN4_FAMILY, qwen4Contexts, qwen4KvPick } from './qwen4';

/** The catalog describes a quant. Only the matching installed entry can authorize a plain load. */
export function discoverAction(entry: LibraryEntry, native: NativeState) {
    if (entry.instance) return 'unload';
    if (entry.saved || entry.version?.files_on_disk || entry.version?.custom) return libraryAction(entry, native);
    return 'download';
}

export function transferGb(version: CatalogVersion, native?: NativeState | null) {
    return profileTransferGb(version, starterPle(version, native));
}

/** Never prepare a custom build by its parent quant or reuse another version's editor draft. */
export function downloadRequest(native: NativeState, version: CatalogVersion) {
    const { sourceFamily: family, model, id } = version;
    const source = native.catalog?.families.find(f => f.family === family);
    const rows = source?.sizes.filter(v => v.id === id);
    if (!source || rows?.length !== 1 || rows[0].model !== model || rows[0].custom ||
        !native.available || native.catalog?.error || native.checking || !native.installed || version.custom ||
        native.installed.models.some(m => m.model === id) || modelUnavailable(version, native)) return null;
    const current = { ...rows[0], sourceFamily:family, edition:version.edition, images:source.images };
    if (modelUnavailable(current, native) || starterPle(current, native) !== starterPle(version, native)) return null;
    const { qwen4 } = current;
    const contexts = family === QWEN4_FAMILY ? (qwen4?.contexts?.length ? qwen4.contexts : qwen4Contexts(model))
        : family === GLIMMER_FAMILY ? current.glimmer?.contexts ?? GLIMMER_CONTEXTS
        : family === DSV41_FAMILY ? current.dsv41?.contexts ?? DSV41_CONTEXTS
        : family === HY4_FAMILY && current.format === 'gguf' ? HY4_CONTEXTS
        : family === NEMOCHONK_FAMILY ? NEMOCHONK_CONTEXTS : native.catalog?.contexts;
    const context = versionContext(current, contexts);
    const kv = family === QWEN4_FAMILY ? qwen4KvPick(model, qwen4?.backend, null, qwen4?.kv_choices, qwen4?.kv)
        : family === GLIMMER_FAMILY ? 'auto' : 'int8';
    const ple = starterPle(current, native);
    return { family, model, context, kv, ...(ple && { ple }), low_ram: 'auto',
        vision: current.images ? 'yes' : 'no', loadAfter: false, multiple: false };
}

export interface ModelOption { id: string; family: CatalogModel; version: CatalogVersion }

function eligibleTransfer(v: CatalogVersion, native: NativeState) {
    const request = downloadRequest(native, v);
    if (!request || !transferGb(v)) return null;
    return quantEligibility(v, native, request);
}

/** Resolve only verified catalog IDs. Older catalogs can still supply an exact
 * Control pick and, if blocked, an explicit alternative for review. */
export function modelSuggestion(native: NativeState, families: CatalogModel[]): {
    preferred: ModelOption | null; alternative: ModelOption | null; storage?: ModelOption;
    reason: string | null; choices?: ModelOption[];
} | null {
    if (!native.catalog || native.catalog.error || !native.installed || !native.hardware?.gpus || !native.available || native.checking || native.error) return null;
    const starter = starterSelection(native);
    if (starter) {
        const option = (v?: CatalogVersion) => {
            if (!v) return;
            const family = families.find(f => f.family === v.sourceFamily);
            const version = family?.sizes.find(row => row.id === v.id && row.model === v.model);
            if (family && version && downloadRequest(native, version)) return {id:v.id, family, version};
        };
        const preferred = option(starter.pick) ?? null;
        const storage = option(starter.storage);
        const choices = [preferred, ...starter.candidates.map(option), storage]
            .filter((o, i, all): o is ModelOption => !!o && all.findIndex(x => x?.id === o.id) === i);
        if (starter.unverified && choices.length)
            return { preferred:null, alternative:choices[0], reason:'Check storage', choices };
        return { preferred, choices, alternative:null, storage:preferred ? undefined : storage,
            reason:preferred ? null : storage ? 'Not enough storage' : 'We couldn’t verify that the suggested version fits in memory.' };
    }
    const pick = native.catalog.recommendation;
    if (!pick?.family || !pick.model) return null;
    const matches = families.flatMap(family => family.sizes.filter(v => exactPick(v, native))
        .map(version => ({ id: version.id, family, version })));
    if (matches.length !== 1) return null;
    const [{ family, version }] = matches;
    if (version.installed || version.files_on_disk || native.installed.models.some(s => s.model === version.id)) return null;
    const allowed = eligibleTransfer(version, native);
    if (allowed === 'eligible') return { preferred: matches[0], alternative: null, reason: null };
    if (allowed === 'storage') return { preferred: null, alternative: null, storage: matches[0], reason: 'Not enough storage' };

    const blocked = modelUnavailable(version, native) || (native.engine?.usable === false && !shapeEngineUsable(native, version.sourceFamily));
    const reason = blocked ? 'The suggested version is unavailable on this computer.'
        : !transferGb(version) ? 'Download size unavailable' : 'We couldn’t verify that the suggested version fits in memory.';
    let alternative: ModelOption | null = null;
    let best = Infinity;
    const limit = versionMemoryGb(version);
    const maxDownload = transferGb(version);
    if (!limit || !maxDownload) return { preferred: null, alternative, reason };
    for (const group of families) {
        if (group.feed || group.experimental || group.available === false) continue;
        for (const v of group.sizes) {
            const size = versionMemoryGb(v), download = transferGb(v);
            if (!size || size > limit || v.id === version.id || v.installed || v.files_on_disk ||
                !download || download > maxDownload || eligibleTransfer(v, native) !== 'eligible') continue;
            const score = (expectedSsdGb(v, native) ? 2 : 0) + (group === family ? 0 : 1);
            if (score > best || (score === best && alternative && download >= (transferGb(alternative.version) ?? Infinity))) continue;
            alternative = { id: v.id, version: v, family: group };
            best = score;
        }
    }
    return { preferred: null, alternative, reason };
}

export interface DownloadPlan {
    plan?: {
        model_folder?: string; copy_target?: string; data_folder?: string; family?: string; model?: string; context?: number; run_id?: string;
        disk_short?: string | null; disk_needed_gb?: number; disk_required_gb?: number; disk_free_gb?: number | null;
        download_left_gb?: number | null; download_gb?: number; files_complete?: boolean | null;
        install_names?: string[] | null; ple?: string | null; qwen4_backend?: string | null; images?: string;
    };
    drafting?: { needed?: boolean; gb?: number; drafter?: string };
    review?: { ownFiles?: string; directory?: string; freeBytes?: number | null; key: string };
}

const known = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n) && n >= 0;

export function plannedGb(result: DownloadPlan, advertised: number | null) {
    const plan = result.plan;
    // Qwen4 Control subtracts existing files from the exact tier/table in download_gb.
    // Its older generic presence check can omit the selected PLE table or draft file.
    const exact = plan && (plan.family === QWEN4_FAMILY || (!plan.family && !!plan.qwen4_backend)) &&
        (plan.install_names != null || !!plan.qwen4_backend || !!plan.ple);
    if (exact && plan.install_names != null && (!Array.isArray(plan.install_names) || !plan.install_names.length ||
        new Set(plan.install_names).size !== plan.install_names.length ||
        plan.install_names.some(n => typeof n !== 'string' || !n.trim() || /[\\/\r\n\0]/.test(n)))) return null;
    const reported = exact ? plan.download_gb
        : plan?.files_complete === true ? 0 : plan?.download_left_gb ?? plan?.download_gb;
    const model = known(reported) ? reported : exact ? null : advertised;
    const draft = result.drafting?.needed ? result.drafting.gb : 0;
    if (!known(model) || !known(draft) || (result.drafting?.needed && draft === 0)) return null;
    const total = model + draft;
    return Number.isFinite(total) ? total : null;
}

export function planMatches(plan: DownloadPlan['plan'], v: CatalogVersion) {
    return !!plan && (!plan.run_id || plan.run_id === v.id) && (!plan.family || plan.family === v.sourceFamily) &&
        (!plan.model || plan.model === v.model);
}

export function planFolder(plan: DownloadPlan['plan'], fallback?: string) {
    for (const path of [plan?.model_folder, plan?.data_folder, fallback]) {
        if (path == null || path === '') continue;
        // A malformed explicit destination must not be presented as the default.
        return typeof path === 'string' && path.trim() && !/[\r\n\0]/.test(path) ? path : undefined;
    }
}

/** Free space must describe the plan's actual destination. A folder override
 * cannot borrow a previous disk reading. The separate drafter is fetched once. */
export function planStorage(result: DownloadPlan, amount: number, defaultFolder?: string, defaultFreeBytes?: number | null) {
    const { plan, review, drafting } = result;
    const folder = planFolder(plan, review?.directory ?? defaultFolder);
    const free = known(review?.freeBytes) ? review.freeBytes / 1e9 : known(plan?.disk_free_gb) ? plan.disk_free_gb
        : !review && folder === defaultFolder && known(defaultFreeBytes) ? defaultFreeBytes / 1e9 : undefined;
    const estimates = [plan?.disk_required_gb, plan?.disk_needed_gb].filter(n => n != null);
    const extra = drafting?.needed && known(drafting.gb) ? drafting.gb : 0;
    const required = estimates.length && estimates.every(known) ? Math.max(amount, Math.max(...estimates) + extra) : undefined;
    const cost = required ?? amount;
    const short = free === undefined ? 0 : Math.max(0, cost - free);
    const issue = plan?.disk_short || (!folder && cost > 0 ? 'Choose a model folder.'
        : (estimates.length && !known(required)) || (review && (typeof review.key !== 'string' || !review.key.trim()))
            ? 'Couldn’t check the download. Try again in a moment.'
        : short > 0 ? 'Not enough storage'
        : free === undefined && cost > 0 ? 'Couldn’t check free space. Try again or choose another folder.' : '');
    // Ignore harmless fluctuations in free space. Recheck the threshold above
    // on every approval and bind consent to the same files, even at equal size.
    const key = JSON.stringify([review?.key, review?.directory, folder, plan?.data_folder, plan?.family, plan?.model,
        plan?.run_id, plan?.context, plan?.images, plan?.qwen4_backend, plan?.ple, plan?.install_names,
        plan?.files_complete, amount, required, drafting]);
    const names = plan?.install_names;
    const table = Array.isArray(names) ? names.join(' ').match(/-PLE-(Q[48])/i)?.[1] : undefined;
    // Control can redirect a fresh transfer to a library on another drive.
    // A normal data root can live one level above the user's Models folder.
    const redirected = !!review?.directory && !!plan?.data_folder && review.directory !== plan.data_folder &&
        review.directory !== defaultFolder && amount > 0;
    return { folder, free, required, short, issue, key, redirected, ple: table?.toUpperCase() ?? plan?.ple ?? undefined };
}
