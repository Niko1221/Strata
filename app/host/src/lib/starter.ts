import type { NativeState } from './native';
import type { CatalogVersion } from './native-catalog';
import { QWEN4_FAMILY, withWordTable } from './qwen4';
import { qwen4BudgetGb } from '../../server/qwen4-budget.mjs';

export const SMALL_GSQ = 'GSQ-RCO-IQ3_XXS';
export const FULL_GSQ = 'GSQ-RCO-Q4_K_S';

/** System RAM, never VRAM or the currently free portion of the pool. Only the
 * original ISTA builds have these presets. A similarly named fine-tune is distinct. */
export function ramBuild(native: NativeState) {
    const ram = native.hardware?.ram_gb;
    return ram && Number.isFinite(ram) && ram > 0 ? ram <= 16 ? SMALL_GSQ : FULL_GSQ : null;
}

export function starterPle(v: CatalogVersion, native?: NativeState | null) {
    if (!native || v.custom || v.sourceFamily !== QWEN4_FAMILY || !v.qwen4 ||
        v.model !== ramBuild(native) || v.installed || v.files_on_disk ||
        native.installed?.models.some(m => m.model === v.id)) return;
    if (v.model === SMALL_GSQ) return 'default'; // Q8_0 is part of this build.
    const options = v.qwen4.ple_options;
    if (!Array.isArray(options)) return;
    const matches = options.filter(o => o?.id === 'bf16');
    if (matches.length !== 1) return;
    const option = matches[0];
    if (option?.kind === 'BF16' && Number.isFinite(option.download_extra_gb) &&
        Number.isFinite(option.ram_extra_gb) && Number(option.ram_extra_gb) >= 0) return 'bf16';
}

export function profileTable(v: CatalogVersion, ple?: string) {
    if (!v.qwen4 || v.custom || v.sourceFamily !== QWEN4_FAMILY) return null;
    const table = ple === 'bf16' || ple === 'BF16' ? 'BF16' : ple === 'Q8' || ple === 'Q4' ? ple :
        v.model === SMALL_GSQ || v.model === FULL_GSQ ? 'Q8' : v.qwen4.ple;
    return typeof table === 'string' && table ? table.replace(/^Q8_0$/, 'Q8') + ' PLE' : null;
}

export function profileLabel(v: CatalogVersion, ple?: string, showTable = true) {
    if (!v.qwen4 || v.custom || v.sourceFamily !== QWEN4_FAMILY) return null;
    return [v.model.replace(/^GSQ-RCO-/, ''), showTable && profileTable(v, ple)].filter(Boolean).join(' · ');
}

export function profileStreams(v: CatalogVersion, ple?: string) {
    return v.qwen4?.mode === 'drive' ||
        (ple === 'bf16' && !!v.qwen4?.ple_options?.find(o => o.id === ple)?.note);
}

/** Control reports a system budget (including reserve) in GiB. PLE deltas
 * are decimal GB. The shared-memory budget already includes the GPU. */
export function profileMemory(v: CatalogVersion, ple?: string) {
    const q = v.qwen4;
    const gpu = q?.vram_need_gib ?? q?.placement?.vram_gb;
    const ram = q?.ram_need_gib ?? q?.placement?.ram_gb;
    if (!gpu || !ram || gpu < 0 || ram < 0 || !Number.isFinite(gpu) || !Number.isFinite(ram)) return null;
    if (ple !== 'bf16') return { gpu, ram };
    const option = q?.ple_options?.find(o => o.id === ple);
    const extra = option?.ram_extra_gb;
    if (option?.kind !== 'BF16' || extra == null || !Number.isFinite(extra) || extra < 0) return null;
    return { gpu, ram: ram + extra / 1.073741824 };
}

export function profileTransferGb(v: CatalogVersion, ple?: string) {
    const size = v.remaining_download_gb ?? v.download_gb;
    if (!Number.isFinite(size) || size <= 0) return null;
    if (ple !== 'bf16') return size;
    const changed = withWordTable({downloadGb:size}, v.qwen4?.ple_options, ple).downloadGb;
    return changed && Number.isFinite(changed) && changed > 0 ? changed : null;
}

/** Conservative fresh-install check. The host re-plans against the chosen
 * folder and verified existing files immediately before confirmation. */
export function starterStorageGb(v: CatalogVersion, transfer: number) {
    if (v.files_on_disk || v.installed) return transfer;
    if (v.sourceFamily === QWEN4_FAMILY) return qwen4BudgetGb(v.model, transfer);
    return v.sourceFamily === 'inkling-2-mini' ? Math.ceil(transfer + 8) : transfer;
}
