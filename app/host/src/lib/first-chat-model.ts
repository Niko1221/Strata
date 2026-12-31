import { downloadRequest, modelSuggestion, transferGb, type ModelOption } from './discover-actions';
import { libraryAction, libraryEntries, libraryUnavailable, type LibraryEntry } from './model-library';
import { exactPick, gpuUnavailable } from './model-pick';
import { quantEligibility } from './quant-recommendations';
import type { NativeState } from './native';
import { nativeCatalogModels, type CatalogModel, type CatalogVersion } from './native-catalog';
export { captureChatOwner, chatModelWork, rememberChatJob, rememberChatDownload, moveChatJob } from './chat-model-work';

type Offer = LibraryEntry & { family: CatalogModel; version: CatalogVersion };
export interface FirstChatModels {
    local: LibraryEntry[];
    offer: Offer | null;
    action: 'download' | Exclude<ReturnType<typeof libraryAction>, 'load' | 'unsupported'> | null;
    reason: string | null;
    alternative?: ModelOption | null;
    storage?: ModelOption;
    choices?: ModelOption[];
    recommendedId?: string;
}

function infeasible(v?: CatalogVersion) {
    return v?.qwen4?.mode === 'short' || v?.ling32?.feasible === false || v?.nemochonk?.feasible === false ||
        v?.glimmer?.feasible === false || v?.dsv41?.feasible === false;
}

/** Reuse the Models library's exact installed IDs and eligibility checks. A
 * first-run invitation never replaces another instance or starts a transfer. */
export function firstChatModels(native: NativeState | null, preferredId?: string | null, choiceId?: string): FirstChatModels {
    const result: FirstChatModels = { local: [], offer: null, action: null, reason: null };
    if (!native || native.checking || native.error || !native.available || !native.installed ||
        native.instances.some(i => i.status !== 'error') || native.jobs.some(j => j.state === 'running')) return result;
    const reason = gpuUnavailable(native);
    if (reason || !native.hardware?.gpus) return { ...result, reason };

    const families = nativeCatalogModels(native.catalog?.families ?? [], native.installed.models);
    const { downloaded } = libraryEntries(native, families);
    // A retired config may still have loose files in the catalog.
    const retired = new Set(native.installed.models.filter(s => s.retired).map(s => s.model));
    for (const entry of downloaded) {
        const { family, version } = entry;
        if (infeasible(version) || retired.has(entry.id)) continue;
        const action = libraryAction(entry, native);
        if (action === 'unsupported') {
            result.reason ??= libraryUnavailable(entry, native);
        } else if (action === 'load') {
            if (version && exactPick(version, native) && quantEligibility(version, native) === 'eligible') result.local.unshift(entry);
            else result.local.push(entry);
        } else if (family && version && !native.catalog?.error &&
            (!result.offer || (entry.id === preferredId || (result.offer.id !== preferredId && action === 'resume' && result.action !== 'resume')))) {
            result.offer = { ...entry, family, version };
            result.action = action;
        }
    }
    if (result.local.length) {
        const index = result.local.findIndex(e => e.id === preferredId);
        if (index > 0) result.local.unshift(...result.local.splice(index, 1));
        return { ...result, offer: null, action: null, reason: null };
    }
    if (result.action === 'resume' && result.offer && downloadRequest(native, result.offer.version)) {
        const remaining = transferGb(result.offer.version);
        if (remaining && native.downloadFreeBytes != null && native.downloadFreeBytes < remaining * 1e9)
            return { ...result, offer: null, action: null, storage: result.offer, reason: 'Not enough storage' };
    }
    if (result.offer) return { ...result, reason: null };
    if (native.catalog?.error) return { ...result, reason: 'Model catalog unavailable' };

    const suggestion = modelSuggestion(native, families);
    if (!suggestion) return result;
    const choice = suggestion.choices?.find(o => o.id === choiceId);
    if (choice && choice.id !== suggestion.preferred?.id && choice.id !== suggestion.storage?.id) {
        return { ...result, choices:suggestion.choices, recommendedId:suggestion.preferred?.id,
            alternative:choice, reason:null };
    }
    return { ...result, choices:suggestion.choices, recommendedId:suggestion.preferred?.id,
        offer: suggestion.preferred, action: suggestion.preferred ? 'download' : null,
        reason: suggestion.reason, alternative: suggestion.alternative, storage: suggestion.storage };
}
