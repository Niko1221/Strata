import type { ModelLibrary, ModelVariant } from './types';

export function pickerVersionState(version: ModelVariant, loaded: string | null) {
  const busy = ['downloading', 'loading', 'unloading'].includes(version.state);
  const installed = ['installed', 'loaded', 'loading', 'unloading'].includes(version.state) || !!version.installedAt;
  const running = version.id === loaded && !['loading', 'unloading', 'error'].includes(version.state);
  const labels = { available: 'Download', downloading: `Downloading ${Math.round(version.progress?.pct ?? 0)}%`, installed: 'Downloaded', loading: 'Loading…', loaded: 'Downloaded', unloading: 'Unloading…', error: 'Retry' };
  return { busy, installed, running, label: running ? 'Running' : labels[version.state], action: version.state === 'error' ? installed ? 'Retry loading' : 'Retry download' : installed ? 'Switch version' : 'Download version' };
}
export function pickerVersions(library: ModelLibrary, versions: ModelVariant[]) {
  return [...versions].sort((a, b) => Number(b.id === library.loaded) - Number(a.id === library.loaded) || a.diskGb - b.diskGb);
}

/** Keep downloadable catalog entries in the library; the chat picker uses files already on this PC. */
export function pickerGroups(library: ModelLibrary) {
  const groups = new Map<string, ModelVariant[]>();
  for (const version of pickerVersions(library, library.variants)) {
    if (!pickerVersionState(version, library.loaded).installed) continue;
    const versions = groups.get(version.family) ?? [];
    versions.push(version);
    groups.set(version.family, versions);
  }
  return Array.from(groups, ([family, versions]) => ({ family, versions }));
}

const normId = (value?: string | null) => String(value ?? '').trim().toLowerCase();

/** Optimized models that are on this PC but not loaded yet: deduplicated by model ID, API ID, and label so a loaded model never appears twice (#3814). */
export function pickerNativeModels<M extends { model: string; config?: string; model_name?: string; ready?: boolean; custom?: boolean; display_name?: string }>(
  installed: M[] | undefined | null,
  instances: { label: string; model?: string; apiModelId?: string; status?: string }[] | undefined | null,
): M[] {
  const loadedLabels = new Set<string>();
  const loadedModels = new Set<string>();
  for (const i of instances ?? []) {
    if (i.status === 'error') continue;
    if (i.label) loadedLabels.add(normId(i.label));
    if (i.model) loadedModels.add(normId(i.model));
    if (i.apiModelId) loadedModels.add(normId(i.apiModelId));
  }
  const seen = new Set<string>();
  const out: M[] = [];
  for (const m of installed ?? []) {
    if (m.ready === false) continue;
    const key = normId(m.model || m.config);
    if (key && seen.has(key)) continue;
    const nameKey = normId(pickerNativeName(m));
    const modelNameKey = normId(m.model_name);
    if (
      (key && loadedModels.has(key)) ||
      (nameKey && (loadedLabels.has(nameKey) || loadedModels.has(nameKey))) ||
      (modelNameKey && (loadedLabels.has(modelNameKey) || loadedModels.has(modelNameKey)))
    ) {
      continue;
    }
    if (key) seen.add(key);
    out.push(m);
  }
  return out;
}

/** The name the chat picker shows for an installed model: a custom build goes by the name its owner gave it. */
export function pickerNativeName(m: { model: string; model_name?: string; custom?: boolean; display_name?: string }): string {
  return (m.custom === true && m.display_name) || m.model_name || m.model;
}
