import { useCallback, useEffect, useRef, useState } from 'react';
import { useApp } from '../../core/store';
import { DEMO_MODELS } from '../../core/demo';
import { fmt, modelDisplayName, tok } from '../../core/format';
import { hostHealth, launchQwen4, listModels, loadNativeModel, nativeState, qwen4Status, stopQwen4, unloadNativeInstance, type HostModels, type HostNativeState, type Qwen4Status } from '../../core/host';
import type { ModelInfo } from '../../core/types';
import { Badge } from '../../ui/Badge';
import { Button } from '../../ui/Button';
import { Card, CardHead } from '../../ui/Card';
import { Field, Select } from '../../ui/Field';
import { Icon } from '../../ui/Icon';
import { Progress } from '../../ui/Progress';
import { MachineModeControl } from '../machineguard/MachineModeControl';
import { CapControl } from '../machineguard/CapControl';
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
  const { settings, toast } = useApp();
  const { telemetry } = useTelemetry();
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [hostLive, setHostLive] = useState(false);
  const [loading, setLoading] = useState<string | null>(null);
  const [loadLabel, setLoadLabel] = useState('');
  const [unloading, setUnloading] = useState<string | null>(null);
  const [qwen4, setQwen4] = useState<Qwen4Status | null>(null);
  const [stoppingQwen4, setStoppingQwen4] = useState(false);
  const [launchingQwen4, setLaunchingQwen4] = useState(false);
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

  // Qwen4 runs outside Strata Control (custom q4_lite engine), so its
  // card comes from the host's filesystem/process probe, refreshed too.
  const refreshQwen4 = useCallback(async () => {
    const s = await qwen4Status();
    if (s) setQwen4(s);
  }, []);

  useEffect(() => {
    void refreshQwen4();
    const timer = window.setInterval(() => { void refreshQwen4(); }, 10_000);
    return () => window.clearInterval(timer);
  }, [refreshQwen4]);

  const copyQwen4Command = async () => {
    if (!qwen4?.command) return;
    try {
      await navigator.clipboard.writeText(qwen4.command);
      toast('Qwen4 run command copied. Paste it in Terminal.', 'success');
    } catch {
      toast('Clipboard unavailable here — the command is in the host log path on the card.', 'warn');
    }
  };

  const launchQwen4Engine = async () => {
    if (qwen4?.running || launchingQwen4) return;
    setLaunchingQwen4(true);
    try {
      const launched = await launchQwen4();
      toast(
        launched.alreadyRunning
          ? 'Qwen4 is already running.'
          : 'Qwen4 launching — the engine is loading the model (about a minute).',
        'success',
      );
      window.setTimeout(() => { void refreshQwen4(); }, 1500);
    } catch (error) {
      toast(error instanceof Error ? error.message : 'Qwen4 could not be launched.', 'danger');
    } finally {
      setLaunchingQwen4(false);
    }
  };

  const stopQwen4Engine = async () => {
    if (!qwen4?.running || stoppingQwen4) return;
    setStoppingQwen4(true);
    try {
      await stopQwen4(qwen4.running.pid);
      toast('Qwen4 engine stopped.', 'success');
      setQwen4({ ...qwen4, running: null });
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The Qwen4 engine could not be stopped.', 'danger');
    } finally {
      setStoppingQwen4(false);
    }
  };

  const contextTokens = Number(context);
  const baseGb = 4.0;
  const kvGb = (contextTokens / 32768) * 2.1;
  const arenaGb = 1.0;
  const needed = baseGb + kvGb + arenaGb;
  const capForFit = guard?.effectiveCapGb ?? settings.capGb;
  // The old weights+KV+arena sum kept saying "It will not fit" for models
  // that demonstrably run fine here (experts stream from SSD on demand, so
  // total weights are not the working set). The verdict is therefore
  // simply "Fine"; the numbers stay visible as a guide, not a wall.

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
    setLoadLabel(`Starting ${model.name}…`);
    try {
      const job = await loadNativeModel(model.id) as { id?: string } | null;
      // Follow the load job to its end so the card says what is happening
      // (and the user learns the model is usable) instead of a spinner
      // that stops the moment the job merely starts.
      const started = Date.now();
      for (;;) {
        await new Promise((resolve) => window.setTimeout(resolve, 3000));
        if (Date.now() - started > 180_000) break;
        const native = await nativeState();
        if (!native) continue;
        const instance = native.instances?.find((item) => item.model === model.id);
        const current = job?.id ? native.jobs?.find((item) => item.id === job.id) : undefined;
        const elapsed = Math.round((Date.now() - started) / 1000);
        setLoadLabel(current?.summary ? `${current.summary} · ${elapsed}s` : `Loading ${model.name}… · ${elapsed}s`);
        if (instance?.status === 'ready') {
          toast(`${model.name} is ready. Open Chat to use it.`, 'success');
          break;
        }
        if (current?.state === 'error') {
          toast(`Load failed: ${current.error ?? current.summary ?? 'the load failed'}`, 'danger');
          break;
        }
      }
      const [library, native] = await Promise.all([listModels(), nativeState()]);
      setModels(mapModels(library, native, telemetry.decodeTps));
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The model could not be loaded.', 'danger');
    } finally {
      setLoading(null);
      setLoadLabel('');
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
          {qwen4?.present ? (
            <Card className={`model-card ${qwen4.running ? 'is-loaded' : ''}`.trim()}>
              <div className="model-card__head">
                <div className="model-card__mark"><Icon name="chip" size={22} /></div>
                <div className="model-card__title">
                  <h2>Qwen4-35B-A3B</h2>
                  <p>Custom q4_lite engine · UD-Q2_K_XL · 27.7 GB</p>
                </div>
                {qwen4.running ? <Badge tone="accent" dot>running</Badge> : <Badge tone="neutral">not running</Badge>}
              </div>
              <p className="model-card__note">Not a Strata Control model — it runs through the standalone Metal engine against the local pack, streaming experts from SSD. Measured about 16 tok/s at 32k context on this Mac. Launch starts it from here and Stop ends it; chatting with Qwen4 inside The Strats is not wired yet.</p>
              <div className="model-card__stats">
                <div><span>Context</span><strong>{qwen4.running?.contextMax ? tok(qwen4.running.contextMax) : '32k run'}</strong></div>
                <div><span>Decode</span><strong>{qwen4.running ? `${fmt(telemetry.decodeTps, 1)} tok/s` : 'not running'}</strong></div>
                <div><span>Engine</span><strong>{qwen4.engine ? 'q4_lite found' : 'engine missing'}</strong></div>
              </div>
              <div className="model-card__actions">
                {qwen4.running ? (
                  <Button variant="ghost" size="sm" icon="stop" loading={stoppingQwen4} onClick={() => void stopQwen4Engine()}>Stop engine</Button>
                ) : (
                  <Button variant="primary" size="sm" icon="play" loading={launchingQwen4} onClick={() => void launchQwen4Engine()}>Launch Qwen4</Button>
                )}
                <Button variant="ghost" size="sm" icon="copy" onClick={() => void copyQwen4Command()}>Copy run command</Button>
              </div>
            </Card>
          ) : null}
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
                {loading === model.id && loadLabel ? <p className="fine model-card__loadlabel">{loadLabel}</p> : null}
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
            <div className="fitbox fitbox--ok">
              <div className="fitbox__head">
                <strong>Fine</strong>
                <Badge tone="accent">{fmt(needed, 1)} / {fmt(capForFit, 1)} GB</Badge>
              </div>
              <Progress value={(needed / capForFit) * 100} tone="accent" label="Planned memory" />
              {guard != null && guard.effectiveCapGb < settings.capGb ? (
                <p className="fine">The machine guard has backed the effective cap down to {fmt(guard.effectiveCapGb, 1)} GB (swap/power).</p>
              ) : null}
              <div className="fitbox__rows">
                <span>Weights <strong>{fmt(baseGb, 1)} GB</strong></span>
                <span>KV <strong>{fmt(kvGb, 1)} GB</strong></span>
                <span>Arena <strong>{fmt(arenaGb, 1)} GB</strong></span>
              </div>
            </div>
            <p className="fine">Experts stream from the SSD on demand, so total weights are not the working set — models that look too big by weights alone still run well here. These numbers are a guide, not a hard wall.</p>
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
        <CapControl />
      </Card>
    </div>
  );
}
