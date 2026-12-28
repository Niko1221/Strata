import type { CatalogVersion } from './native-catalog';
import type { QuantGoal } from './quant-recommendations';
import { gb } from './format';
import { tr } from './i18n';
import { normalize, versionGroup, versionSource } from './model-search';

export const formatGb = (value: number) => gb(value, Number.isInteger(value) ? 0 : value < .1 ? 2 : 1);

export function quantGoalLabel(goal?: QuantGoal) {
    if (goal === 'system') return tr('Recommended for this computer');
    if (goal === 'speed') return tr('Speed priority');
    if (goal === 'quality') return tr('Quality priority');
    return '';
}

/** The trigger, the selected library item and the action share the same identity. */
export function versionName(v: CatalogVersion) {
    if (v.custom) return v.displayName || v.id;
    const group = versionGroup(v);
    if (group === 'NVFP4' && v.model === 'NVFP4') return 'NVFP4 · Strata';
    if (v.model.toLowerCase().includes(group.toLowerCase())) return v.model;
    return [group, v.model].filter(Boolean).join(' · ');
}

export function quantCode(v: CatalogVersion) {
    if (v.custom) return versionName(v);
    return v.model.replace(/^(UkisAI-)?GSQ-RCO-/i, '');
}

export function quantAttribution(v: CatalogVersion) {
    if (v.custom) return '';
    if (v.sourceFamily === 'nvfp4') {
        if (v.model === 'NVFP4') return tr('Strata conversion');
        if (v.model === 'NVFP4-NVIDIA') return tr('NVIDIA checkpoint');
        if (v.model === 'NVFP4-QAD') return tr('NVIDIA · trained for FP4');
    }
    const source = versionSource(v);
    if (source === 'UkisAI') return 'UkisAI · Swift';
    if (source === 'SC117') return 'SC117 · ' + tr('Modified model');
    if (['ISTA-DASLab', 'Kujirachan', 'AtomicChat', 'Abiray', 'Meta', 'Xylolabs', 'AngelSlim'].includes(source)) return source;
    return '';
}

const groupOrder = ['Strata', 'GSQ-RCO', 'Unsloth', 'NVFP4', 'Swift 1.5', 'Gyro', 'Coder', 'Ornith', 'GGUF'];
const order = (name: string) => {
    const index = groupOrder.indexOf(name);
    return index >= 0 ? index : name === 'Local files' ? Infinity : groupOrder.length;
};

/** Preserve catalog order for ties. A Q4 search should surface Q4 before IQ4. */
function relevance(v: CatalogVersion, words: string[]) {
    const name = normalize(v.model), code = normalize(quantCode(v)), id = normalize(v.id);
    const parts = v.model.toLowerCase().split(/[-_./\s]+/);
    return words.reduce((score, word) => score + (id === word || name === word || code === word ? 20
        : code.startsWith(word) ? 8 : parts.includes(word) ? 5 : parts.some(p => p.startsWith(word)) ? 3 : name.includes(word) ? 1 : 0), 0);
}

export function groupedVersions<T extends { v: CatalogVersion }>(rows: T[], words: string[]) {
    const groups = new Map<string, T[]>();
    for (const row of rows) {
        const name = versionGroup(row.v);
        const versions = groups.get(name);
        if (versions) versions.push(row);
        else groups.set(name, [row]);
    }
    if (words.length) {
        for (const versions of groups.values()) versions.sort((a, b) => relevance(b.v, words) - relevance(a.v, words));
    }
    return [...groups].sort(([a], [b]) => order(a) - order(b));
}

/** Curated Top-3 quant picks per model family, shown at the top of the version picker with 1 / 2 / 3 rank badges. */
export type CuratedPickSpec = { sourceFamily?: string; model: string };
export const CURATED_TOP_PICKS: Readonly<Record<string, readonly CuratedPickSpec[]>> = Object.freeze({
    'qwen4-35b-a3b': [
        { model: 'GSQ-RCO-Q4_K_S' },
        { model: 'UD-Q6_K_XL' },
        { model: 'GSQ-RCO-IQ3_S' },
    ],
    'qwen3.8': [
        { sourceFamily: 'qwen', model: 'IQ3_S' },
        { sourceFamily: 'unsloth', model: 'UD-Q4_K_XL' },
        { sourceFamily: 'gyro', model: 'Gyro-S' },
    ],
    'nemochonk': [
        { model: 'GSQ-RCO-IQ3_S' },
        { model: 'Ultra' },
        { model: 'GSQ-RCO-IQ2_XS' },
    ],
    'hy4-flash': [
        { model: 'GSQ-RCO-Q3_K_S' },
        { model: 'Q4_K_M' },
        { model: 'GSQ-RCO-IQ2_XXS' },
    ],
    'deepseek41': [
        { model: 'GSQ-RCO-IQ1_S' },
        { model: 'GSQ-RCO-IQ1_M' },
        { model: 'GSQ-RCO-IQ2_XXS' },
    ],
    'glimmer': [
        { model: 'GSQ-RCO-IQ3_S' },
        { model: 'UD-Q4_K_XL' },
        { model: 'GSQ-RCO-IQ2_XS' },
    ],
    'ling-3.2-air': [
        { model: 'SQ-96' },
    ],
    'inkling-2-mini': [
        { model: 'UD-Q4_K_XL' },
        { model: 'SQ-20' },
        { model: 'GSQ-RCO-IQ3_S' },
    ],
    'qwen3.6': [
        { sourceFamily: 'qwen36', model: 'UD-Q4_K_XL' },
        { sourceFamily: 'qwen36', model: 'Q8_0' },
        { sourceFamily: 'ornith', model: 'Q6_K' },
    ],
});

const QWEN38_SOURCES = new Set(['qwen', 'unsloth', 'gyro', 'swift', 'coder', 'nvfp4']);
const QWEN36_SOURCES = new Set(['qwen36', 'ornith']);

export function curatedFamilyKey(versions: readonly CatalogVersion[], familyId?: string): string | undefined {
    if (familyId && familyId in CURATED_TOP_PICKS) return familyId;
    for (const v of versions) {
        if (v.custom) continue;
        if (v.sourceFamily in CURATED_TOP_PICKS) return v.sourceFamily;
        if (QWEN38_SOURCES.has(v.sourceFamily)) return 'qwen3.8';
        if (QWEN36_SOURCES.has(v.sourceFamily)) return 'qwen3.6';
    }
    return undefined;
}

function matchesPick(v: CatalogVersion, spec: CuratedPickSpec): boolean {
    if (v.custom) return false;
    if (spec.sourceFamily && v.sourceFamily !== spec.sourceFamily) return false;
    return v.model.toLowerCase() === spec.model.toLowerCase();
}

export function curatedTopPicks<T extends { v: CatalogVersion; reason?: string | null }>(
    rows: readonly T[],
    familyId?: string,
): { rank: 1 | 2 | 3; row: T }[] {
    const key = curatedFamilyKey(rows.map(r => r.v), familyId);
    const specs = key ? CURATED_TOP_PICKS[key] : undefined;
    if (!specs?.length) return [];
    const seen = new Set<string>();
    const out: { rank: 1 | 2 | 3; row: T }[] = [];
    for (const spec of specs) {
        const match = rows.find(r => !r.reason && !seen.has(r.v.id) && matchesPick(r.v, spec))
            ?? rows.find(r => !seen.has(r.v.id) && matchesPick(r.v, spec));
        if (!match) continue;
        seen.add(match.v.id);
        out.push({ rank: (out.length + 1) as 1 | 2 | 3, row: match });
        if (out.length >= 3) break;
    }
    return out;
}

export function defaultDiscoverVersion(
    versions: readonly CatalogVersion[],
    familyId?: string,
    unavailable?: (v: CatalogVersion) => string | null,
): CatalogVersion | undefined {
    const key = curatedFamilyKey(versions, familyId);
    const specs = key ? CURATED_TOP_PICKS[key] : undefined;
    if (!specs?.length) return undefined;
    for (const spec of specs) {
        const found = versions.find(v => matchesPick(v, spec) && (!unavailable || !unavailable(v)));
        if (found) return found;
    }
    return undefined;
}

/** The user's ready selection, distinct recommendations, then any other manual
 * selection. Browsing a group replaces the shortlist, so rows never repeat. */
export function quantShortlist<T extends { v: CatalogVersion; goal?: QuantGoal; ready: boolean; reason?: string | null }>(rows: T[], id: string) {
    const selected = rows.find(row => row.v.id === id && !row.reason);
    const result = new Set<T>();
    if (selected?.ready) result.add(selected);
    for (const goal of ['system', 'speed', 'quality']) {
        const row = rows.find(r => r.goal === goal && !r.reason);
        if (row) result.add(row);
    }
    if (selected) result.add(selected);
    return [...result];
}

/** Ranges in the original label, so literal underscores, revisions and
 * user-supplied filenames survive separator-insensitive highlighting. */
export function matchRanges(label: string, words: string[]) {
    const ranges: [number, number][] = [];
    if (!words.some(w => w.length > 1)) return ranges;
    let code = '', offset = 0;
    const positions: number[] = [];
    for (const char of label) {
        const part = normalize(char);
        code += part;
        for (let i = 0; i < part.length; i++) positions.push(offset);
        offset += char.length;
    }
    for (const word of words) {
        if (word.length < 2) continue;
        const i = code.indexOf(word);
        if (i < 0) continue;
        const end = positions[i + word.length - 1];
        ranges.push([positions[i], end + (label.codePointAt(end)! > 0xffff ? 2 : 1)]);
    }
    return ranges.sort(([a], [b]) => a - b);
}
