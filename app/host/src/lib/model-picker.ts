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

/** Optimized models that are on this PC but not loaded yet: the chat picker must list them, or it says "none downloaded" while Storage shows them (#3814). */
export function pickerNativeModels<M extends { model: string; model_name?: string; ready?: boolean; custom?: boolean; display_name?: string }>(installed: M[] | undefined | null, instances: { label?: string; model?: string; status?: string }[] | undefined | null): M[] {
  // An instance in error is not loaded: its model stays listed (the person can load it again).
  const loaded = new Set((instances ?? []).filter(i => i.status !== 'error').flatMap(i => [i.label, i.model]).filter((v): v is string => typeof v === 'string' && v !== ''));
  return (installed ?? []).filter(m => m.ready !== false && !loaded.has(m.model) && !loaded.has(pickerNativeName(m)));
}
/** The name the chat picker shows for an installed model: a custom build goes by the name its owner gave it. */
export function pickerNativeName(m: { model: string; model_name?: string; custom?: boolean; display_name?: string }): string {
  return m.display_name || m.model_name || m.model;
}
