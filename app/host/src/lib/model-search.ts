import { isHy4GsqrcoModel, isHy4XylolabsModel, type CatalogModel, type CatalogVersion } from './native-catalog';
import type { LibraryEntry, InstalledModel } from './model-library';

/** Match typed quant names with or without separators. Keep fields separate so
 * the end of one model ID cannot complete a fragment from the next field. */
export const normalize = (text: string) => text.normalize('NFKC').toLowerCase().replace(/[-_./\s]+/g, '');
export const modelTerms = (query: string) => query.trim().split(/\s+/).map(normalize).filter(Boolean);
export const matchesModel = (key: string, terms: string[]) => terms.every(word => key.includes(word));
const key = (...fields: (string | undefined)[]) => fields.filter((s): s is string => !!s).map(normalize).join(' ');

export function familyKey(family?: CatalogModel) {
    return key(family?.title, family?.family);
}

export function versionSource(v: CatalogVersion) {
    if (v.custom) return 'Local files';
    if (v.sourceFamily === 'glimmer' || v.sourceFamily === 'deepseek41' || v.sourceFamily === 'nemochonk') {
        if (/CHiPS/i.test(v.model)) return 'Kujirachan';
        if (v.model.startsWith('GSQ-RCO-')) return 'ISTA-DASLab';
        if (v.sourceFamily === 'glimmer') return v.model === 'INT4-Q4_K' ? 'Meta' : 'Unsloth';
        return 'Strata';
    }
    if (v.sourceFamily === 'hy4-flash') return isHy4GsqrcoModel(v.model) ? 'ISTA-DASLab' : isHy4XylolabsModel(v.model) ? 'Xylolabs' : v.format === 'gguf' ? 'AngelSlim' : 'Strata';
    if (v.sourceFamily === 'qwen4-35b-a3b') {
        if (v.model.startsWith('AD-Uncensored-')) return 'AtomicChat';
        if (v.model === 'GSQ-RCO-Q4_K_S-abliterated') return 'Abiray';
        if (v.model.startsWith('UkisAI-')) return 'UkisAI';
        if (v.model.startsWith('UD-') || v.model === 'Q8_0') return 'Unsloth';
        if (v.model.startsWith('GSQ-RCO-')) return v.model.endsWith('-abliterated') ? 'SC117' : 'ISTA-DASLab';
        return 'Strata';
    }
    if (v.sourceFamily === 'inkling-2-mini') {
        if (v.model.startsWith('UD-')) return 'Unsloth GGUF';
        if (v.model.startsWith('GSQ-RCO-')) return 'GSQ-RCO GGUF';
        return 'Strata';
    }
    if (v.sourceFamily === 'nvfp4') return v.model === 'NVFP4' ? 'Strata' : 'NVIDIA';
    if (v.sourceFamily === 'qwen36') return 'Unsloth';
    if (v.sourceFamily === 'qwen') return 'GSQ-RCO';
    return v.edition || v.sourceFamily;
}

// A browse group is a familiar catalog name. Keep the actual source and
// installation family separate, especially for the Qwen4 conversions.
export function versionGroup(v: CatalogVersion) {
    if (v.custom) return 'Local files';
    if (v.sourceFamily === 'qwen' || /^(UkisAI-)?GSQ-RCO-/i.test(v.model)) return 'GSQ-RCO';
    if (v.sourceFamily === 'unsloth' || v.sourceFamily === 'qwen36' || /^UD-/i.test(v.model) || (v.sourceFamily === 'qwen4-35b-a3b' && v.model === 'Q8_0')) return 'Unsloth';
    switch (v.sourceFamily) {
        case 'nvfp4': return 'NVFP4';
        case 'swift': return v.edition || 'Swift 1.5';
        case 'coder': return 'Coder';
        case 'gyro': return 'Gyro';
        case 'ornith': return 'Ornith';
        case 'glimmer': return versionSource(v);
        case 'hy4-flash': return v.hy4?.gguf || /^(Q4_|IQ2_[AC]H)/i.test(v.model) ? 'GGUF' : 'Strata';
        case 'ling-3.2-air': case 'inkling-2-mini': case 'qwen4-35b-a3b': case 'nemochonk': return 'Strata';
        default: return v.edition || v.format || v.sourceFamily;
    }
}

export function versionKey(v: CatalogVersion, label: string, ...extras: string[]) {
    return key(v.id, v.sourceFamily, v.model, v.edition, v.displayName, v.format, label, versionSource(v), versionGroup(v), ...extras);
}

export function libraryKey({id, family, version, saved, instance}: LibraryEntry, label: string) {
    return [familyKey(family), version && versionKey(version, label),
        key(id, saved?.display_name, saved?.model_name, saved?.base_model, saved?.base_family, instance?.label)].join(' ');
}

/** Imported builds can have identical display names and sizes. Keep both
 * stable IDs visible, even after filtering the list down to a single match. */
export function duplicateCustomIds(rows: readonly (CatalogVersion | InstalledModel)[]) {
    const seen = new Map<string, string>();
    const repeated = new Set<string>();
    for (const row of rows) {
        if (!row.custom) continue;
        const id = 'id' in row ? row.id : row.model;
        const name = ('id' in row ? row.displayName : row.display_name || row.model_name)?.trim().toLowerCase();
        if (!name) continue;
        const previous = seen.get(name);
        if (previous && previous !== id) {
            repeated.add(previous);
            repeated.add(id);
        } else seen.set(name, id);
    }
    return repeated;
}

export const distinctName = (name: string, id: string, repeated: ReadonlySet<string>) =>
    repeated.has(id) && name !== id ? [name, id].join(' · ') : name;
