import { useCallback, useEffect, useRef, useState } from 'react';
import { useApp } from '../../core/store';
import { DEMO_MODELS } from '../../core/demo';
import { fmt, modelDisplayName, tok } from '../../core/format';
import { hostHealth, listModels, loadNativeModel, nativeState, unloadNativeInstance, type HostModels, type HostNativeState } from '../../core/host';
import type { ModelInfo } from '../../core/types';
import { Badge } from '../../ui/Badge';
import { Button } from '../../ui/Button';
import { Card, CardHead } from '../../ui/Card';
import { Field, Select } from '../../ui/Field';
import { Icon } from '../../ui/Icon';
import { Progress } from '../../ui/Progress';
import { MachineModeControl } from '../machineguard/MachineModeControl';
import { useMachineGuardState } from '../machineguard/useMachineGuardState';
import { useTelemetry } from '../../core/telemetry';

const contexts = [
  { value: '8192', label: '8k' },
  { value: '32768', label: '32k' },
  { value: '65536', label: '64k' },
  { value: '131072', label: '128k' },
];

function fitLabel(fit: ModelInfo['fit']) {
  return fit === 'fits' ? 'fits' : fit === 'tight' ? 'tight' : 'too big';
}

function fitOf(minMemoryGb: number | undefined): ModelInfo['fit'] {
  if (!minMemoryGb) return 'fits';
  if (minMemoryGb <= 12) return 'fits';
  if (minMemoryGb <= 17) return 'tight';
  return 'too-big';
}

function mapModels(library: HostModels | null, native: HostNativeState | null, decodeTps: number): ModelInfo[] {
  const running = native?.instances?.find((instance) => instance.status === 'ready' || instance.status === 'loading');
  const installed = native?.installed?.models ?? [];

  if (installed.length) {
    return installed
      .map((model) => ({
        id: model.model,
        name: modelDisplayName(model.model_name || model.model),
        family: 'Strata Control',
        quant: model.backend ? model.backend.toUpperCase() : 'local',
        sizeGb: model.diskGb ?? 0,
        context: model.context ?? 32768,
        tps: running?.model === model.model && running.status === 'ready' ? decodeTps : 0,
        loaded: running?.model === model.model,
        instanceId: running?.model === model.model ? running.id : undefined,
        installed: true,
        fit: fitOf(model.diskGb),
        note: model.ready
          ? 'Installed and ready. The app and the terminal share this model and its settings.'
          : 'Installed, but its files need attention before it can load.',
      }))
      .sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.name.localeCompare(b.name));
  }

  // No demo fallback here: when the host is live but the library read came
  // back empty/failed, the screen shows its honest empty state instead of
  // demo rows (whose Qwen4 card claims loaded:true with no instance to
  // unload — the "can't unload Qwen4" bug). Demo rows are set explicitly
  // only on the offline path in fetchModels below.
  if (!library?.variants?.length) return [];
  const loadedId = native?.defaultId
    ? native.instances?.find((instance) => instance.id === native.defaultId)?.variantId
    : library.loaded;
  const rows = library.variants
    .filter((variant) => !variant.designOnly)
    .map((variant) => ({
      id: variant.id,
      name: modelDisplayName(variant.name || variant.label || variant.id),
      family: variant.family || 'Strata',
      quant: variant.quant || '',
      sizeGb: variant.diskGb ?? 0,
      context: variant.contextMax ?? 32768,
      tps: variant.id === loadedId ? decodeTps : 0,
      loaded: variant.id === loadedId || variant.state === 'loaded',
      instanceId: native?.instances?.find((instance) => instance.variantId === variant.id || instance.id === variant.id || instance.model === variant.id)?.id,
      installed: false,
      fit: fitOf(variant.minMemoryGb),
      note: variant.blurb || 'Not installed. Download it in the terminal, then load it here.',
    }));
  return rows.sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.name.localeCompare(b.name)).slice(0, 12);
}

export function ModelsScreen() {
  const { settings, updateSettings, toast } = useApp();
  const { telemetry } = useTelemetry();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [hostLive, setHostLive] = useState(false);
  const [loading, setLoading] = useState<string | null>(null);
  const [unloading, setUnloading] = useState<string | null>(null);
  const { guard, setGuard } = useMachineGuardState();
  const [context, setContext] = useState('32768');

  const decodeRef = useRef(telemetry.decodeTps);
  decodeRef.current = telemetry.decodeTps;

  const fetchModels = useCallback(async () => {
    const health = await hostHealth();
    if (!health) {
      setHostLive(false);
      setModels(DEMO_MODELS);
      return;
    }
    setHostLive(true);
    const [library, native] = await Promise.all([listModels(), nativeState()]);
    // Both reads failed: keep the honest empty state (with Retry) rather
    // than demo rows pretending a model is loaded.
    setModels(library || native ? mapModels(library, native, decodeRef.current) : []);
  }, []);

  useEffect(() => {
    void fetchModels();
    // A load/unload finishing in the background (or in the terminal) must
    // show up here without remounting; mount-only data goes stale.
    const timer = window.setInterval(() => { void fetchModels(); }, 10_000);
    return () => window.clearInterval(timer);
  }, [fetchModels]);

  const contextTokens = Number(context);
  const baseGb = 4.0;
  const kvGb = (contextTokens / 32768) * 2.1;
  const arenaGb = 1.0;
  const needed = baseGb + kvGb + arenaGb;
  const capForFit = guard?.effectiveCapGb ?? settings.capGb;
  const fits = needed <= capForFit;
  const tight = fits && needed > capForFit - 0.6;

  const load = async (model: ModelInfo) => {
    if (model.loaded || loading) return;
    if (model.installed === false) {
      toast('Install this model in the terminal first; the app and the terminal share one model folder.', 'info');
      return;
    }
    if (!hostLive) {
      toast('The host is offline. Start Strata to load a model.', 'warn');
      return;
    }
    setLoading(model.id);
    try {
      await loadNativeModel(model.id);
      toast(`Load started for ${model.name}. Follow it in Stats or Models.`, 'success');
      const [library, native] = await Promise.all([listModels(), nativeState()]);
      setModels(mapModels(library, native, telemetry.decodeTps));
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The model could not be loaded.', 'danger');
    } finally {
      setLoading(null);
    }
  };

  const unload = async (model: ModelInfo) => {
    if (unloading || loading) return;
    if (!hostLive) {
      // Demo fallback: no host to unload from, so just mark it unloaded locally.
      setModels((rows) => rows.map((row) => (row.id === model.id ? { ...row, loaded: false, tps: 0, instanceId: undefined } : row)));
      toast(`${model.name} unloaded (demo).`, 'success');
      return;
    }
    if (!model.instanceId) {
      toast('This model is not loaded in a native instance that can be unloaded here.', 'warn');
      return;
    }
    setUnloading(model.id);
    try {
      await unloadNativeInstance(model.instanceId);
      toast(`${model.name} unloaded.`, 'success');
      const [library, native] = await Promise.all([listModels(), nativeState()]);
      setModels(mapModels(library, native, telemetry.decodeTps));
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The model could not be unloaded.', 'danger');
    } finally {
      setUnloading(null);
    }
  };

  return (
    <div className="screen models">
      <header className="hero">
        <div className="hero__text">
          <span className="eyebrow">Library</span>
          <h1>Models that fit this Mac.</h1>
          <p>{hostLive ? 'The App Host library, the same models and settings the terminal uses.' : 'The host is offline, so this is the built-in example library.'}</p>
        </div>
        <div className="hero__actions">
          <Badge tone={hostLive ? 'accent' : 'muted'} dot>{hostLive ? 'App Host' : 'demo library'}</Badge>
          <Button variant="secondary" icon="folder" onClick={() => toast(hostLive ? 'Import a GGUF from the terminal or the classic Models screen.' : 'Import needs the App Host.', 'info')}>Import GGUF</Button>
          <Button variant="primary" icon="stats" onClick={() => toast(`${telemetry.model} is serving ${fmt(telemetry.decodeTps, 1)} tok/s.`, 'info')}>Open Stats</Button>
        </div>
      </header>

      <div className="models-grid">
        <div className="models-list">
          {hostLive && models.length === 0 ? (
            <Card>
              <CardHead title="No models to show" hint="The App Host answered, but the library read came back empty" icon={<Icon name="chip" size={18} />} />
              <p className="fine">Control may still be starting, or the read timed out while a model loads. Nothing here is demo data — retry when it settles.</p>
              <div className="model-card__actions">
                <Button variant="secondary" size="sm" icon="refresh" onClick={() => void fetchModels()}>Retry</Button>
              </div>
            </Card>
          ) : null}
          {models.map((model) => (
            <Card key={model.id} className={`model-card ${model.loaded ? 'is-loaded' : ''}`.trim()}>
              <div className="model-card__head">
                <div className="model-card__mark"><Icon name="chip" size={22} /></div>
                <div className="model-card__title">
                  <h2>{model.name}</h2>
                  <p>{model.family} · {model.quant} · {model.sizeGb.toFixed(1)} GB</p>
                </div>
                {model.loaded ? <Badge tone="accent" dot>loaded</Badge> : <Badge tone={model.fit === 'fits' ? 'neutral' : 'warn'}>{fitLabel(model.fit)}</Badge>}
              </div>
              <p className="model-card__note">{model.note}</p>
              <div className="model-card__stats">
                <div><span>Context</span><strong>{tok(model.context)}</strong></div>
                <div><span>Decode</span><strong>{model.loaded ? `${fmt(telemetry.decodeTps, 1)} tok/s` : model.tps ? `${fmt(model.tps, 1)} tok/s` : 'not loaded'}</strong></div>
                <div><span>Plan</span><strong>{model.fit === 'tight' ? 'tight fit' : fitLabel(model.fit)}</strong></div>
              </div>
              <div className="model-card__actions">
                {model.loaded ? (
                  <>
                    <Button variant="secondary" size="sm" icon="chat" onClick={() => toast('Open Chat from the sidebar to use the loaded model.', 'info')}>Chat</Button>
                    <Button variant="ghost" size="sm" loading={unloading === model.id} onClick={() => void unload(model)}>Unload</Button>
                  </>
                ) : (
                  <Button variant="primary" size="sm" icon="play" loading={loading === model.id} onClick={() => void load(model)}>Load</Button>
                )}
              </div>
            </Card>
          ))}
        </div>

        <div className="models-side">
          <Card>
            <CardHead title="Memory fit" hint="Will this context fit inside the cap?" icon={<Icon name="memory" size={18} />} />
            <MachineModeControl onGuardState={setGuard} />
            {guard ? (
              <p className="fine">
                Swap {guard.swapUsedMb != null ? `${fmt(guard.swapUsedMb / 1024, 1)} GB` : '—'}
                {' · '}Power {guard.powerW != null ? `${fmt(guard.powerW, 0)} W` : 'not reported'}
                {' · '}Effective cap {fmt(guard.effectiveCapGb, 1)} GB
                {guard.reducedGb > 0 ? ` (backed down ${fmt(guard.reducedGb, 1)} GB: ${guard.reason ?? 'guard'})` : ''}
              </p>
            ) : null}
            <Field label="Context" hint="KV grows with the context. The arena needs at least 1 GB.">
              <Select ariaLabel="Context size" value={context} onChange={setContext} options={contexts} />
            </Field>
            <div className={`fitbox ${fits ? (tight ? 'fitbox--tight' : 'fitbox--ok') : 'fitbox--bad'}`}>
              <div className="fitbox__head">
                <strong>{fits ? (tight ? 'Tight, but it fits' : 'It fits') : 'It will not fit'}</strong>
                <Badge tone={fits ? (tight ? 'warn' : 'accent') : 'danger'}>{fmt(needed, 1)} / {fmt(capForFit, 1)} GB</Badge>
              </div>
              <Progress value={(needed / capForFit) * 100} tone={fits ? (tight ? 'warn' : 'accent') : 'danger'} label="Planned memory" />
              {guard != null && guard.effectiveCapGb < settings.capGb ? (
                <p className="fine">The machine guard has backed the effective cap down to {fmt(guard.effectiveCapGb, 1)} GB (swap/power).</p>
              ) : null}
              <div className="fitbox__rows">
                <span>Weights <strong>{fmt(baseGb, 1)} GB</strong></span>
                <span>KV <strong>{fmt(kvGb, 1)} GB</strong></span>
                <span>Arena <strong>{fmt(arenaGb, 1)} GB</strong></span>
              </div>
            </div>
            <p className="fine">A 128k context plus a 27.7 GB model does not fit at 7.9 GB at any arena size. The calculator is here to say that before the launch, not after.</p>
          </Card>

          <Card>
            <CardHead title="The loaded plan" hint="What the engine is doing now" icon={<Icon name="gauge" size={18} />} />
            <div className="kv">
              <div><span>Model</span><strong>{modelDisplayName(telemetry.model)}</strong></div>
              <div><span>Context</span><strong>{tok(telemetry.contextMax)}</strong></div>
              <div><span>Decode</span><strong>{fmt(telemetry.decodeTps, 1)} tok/s</strong></div>
              <div><span>Memory</span><strong>{fmt(telemetry.memoryUsedGb, 1)} GB</strong></div>
              <div><span>Cap</span><strong>{fmt(telemetry.memoryCapGb, 1)} GB</strong></div>
            </div>
          </Card>
        </div>
      </div>

      <Card className="memory-selector-card">
        <CardHead title="Memory selector" hint="The process cap the next model load will plan against" icon={<Icon name="memory" size={18} />} />
        <Field label={`Process cap · ${fmt(settings.capGb, 1)} GB`} hint="The ceiling the engine keeps free for macOS. 7.9 GB is the safe 16 GB setting; 12.0 GB is the engine plan.">
          <input
            className="range"
            type="range"
            min={7.9}
            max={12}
            step={0.1}
            value={settings.capGb}
            aria-label="Process memory cap"
            onChange={(event) => updateSettings({ capGb: Number(event.target.value) })}
          />
        </Field>
      </Card>
    </div>
  );
}
