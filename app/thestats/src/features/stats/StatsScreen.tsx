import { useEffect, useMemo, useState } from 'react';
import { useApp } from '../../core/store';
import { clock, duration, fmt, modelDisplayName, pct, relative, tok } from '../../core/format';
import { Badge } from '../../ui/Badge';
import { Button } from '../../ui/Button';
import { Card, CardHead } from '../../ui/Card';
import { Icon } from '../../ui/Icon';
import { Progress } from '../../ui/Progress';
import { Segmented } from '../../ui/Segmented';
import { Sparkline } from '../../ui/Sparkline';
import { useTelemetry } from '../../core/telemetry';

const pressureTone = (pressure: string) => pressure === 'critical' ? 'danger' : pressure === 'serious' ? 'warn' : pressure === 'fair' ? 'info' : 'accent';

export function StatsScreen() {
  const { navigate, consent, settings, openThermal, setConsent, updateSettings, toast } = useApp();
  const { telemetry, thermal, live, refresh } = useTelemetry();
  const [range, setRange] = useState<'1m' | '5m' | '15m'>('5m');

  useEffect(() => {
    if (consent !== 'unknown' || settings.thermalPrompted) return;
    const timer = window.setTimeout(openThermal, 900);
    return () => window.clearTimeout(timer);
  }, [consent, settings.thermalPrompted, openThermal]);

  const points = range === '1m' ? 12 : range === '5m' ? 60 : 90;
  const slice = telemetry.history.slice(-points);
  const decode = slice.map((point) => point.decode);
  const prefill = slice.map((point) => point.prefill);
  const memory = slice.map((point) => point.memory);
  const pressure = slice.map((point) => point.pressure);

  const avgDecode = useMemo(() => {
    const values = decode.filter((value) => Number.isFinite(value));
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
  }, [decode]);

  const pressureNow = thermal?.pressure ?? 'nominal';
  const battery = thermal?.batteryCelsius;
  const die = thermal?.die;
  const memPct = pct(telemetry.memoryUsedGb, telemetry.memoryTotalGb);
  const ctxPct = pct(telemetry.contextUsed, telemetry.contextMax);
  const hitPct = telemetry.expertHit * 100;
  const capPct = pct(telemetry.memoryUsedGb, telemetry.memoryCapGb);

  const usePressureOnly = () => {
    setConsent('denied');
    updateSettings({ thermalPrompted: true });
    toast('Using thermal pressure only.', 'info');
  };

  return (
    <div className="screen stats">
      <header className="hero">
        <div className="hero__text">
          <span className="eyebrow">Live from this Mac</span>
          <h1>Your Mac, at a glance.</h1>
          <p>
            {modelDisplayName(telemetry.model)}{telemetry.quant ? <><span className="dotsep">·</span> {telemetry.quant}</> : null} <span className="dotsep">·</span> {tok(telemetry.contextMax)} context
            <span className="dotsep">·</span> {live ? 'host connected' : telemetry.source === 'offline' ? 'host offline' : 'demo stream'}
          </p>
        </div>
        <div className="hero__actions">
          <Button variant="secondary" icon="refresh" onClick={() => { void refresh(); }}>Refresh</Button>
          <Button variant="primary" icon="chat" onClick={() => navigate('chat')}>Open chat</Button>
        </div>
      </header>

      {consent === 'unknown' ? (
        <div className="banner">
          <span className="banner__icon"><Icon name="thermometer" size={19} /></span>
          <div className="banner__text">
            <strong>Temperature readings need your permission.</strong>
            <span>Pressure and the battery sensor are free. The CPU/GPU die sensor needs one administrator approval.</span>
          </div>
          <div className="banner__actions">
            <Button variant="ghost" size="sm" onClick={usePressureOnly}>Use pressure only</Button>
            <Button variant="primary" size="sm" icon="shield" onClick={openThermal}>Allow</Button>
          </div>
        </div>
      ) : consent === 'denied' ? (
        <div className="banner banner--quiet">
          <span className="banner__icon"><Icon name="gauge" size={19} /></span>
          <div className="banner__text">
            <strong>Pressure-only mode.</strong>
            <span>The die sensor is off. Thermal pressure and the battery sensor stay live.</span>
          </div>
          <div className="banner__actions">
            <Button variant="secondary" size="sm" onClick={openThermal}>Change</Button>
          </div>
        </div>
      ) : null}

      <div className="kpis">
        <Card className="kpi">
          <div className="kpi__head">
            <span className="kpi__label"><Icon name="gauge" size={16} /> Decode</span>
            <Badge tone="accent" dot>{live ? 'live' : 'demo'}</Badge>
          </div>
          <div className="kpi__value">{fmt(telemetry.decodeTps, 1)}<span>tok/s</span></div>
          <div className="kpi__sub">T=2 window {fmt(telemetry.windowMs, 1)} ms · {fmt(telemetry.tokensPerWindow, 2)} tok/window</div>
          <Sparkline data={decode} height={52} tone="var(--st-accent)" />
        </Card>

        <Card className="kpi">
          <div className="kpi__head">
            <span className="kpi__label"><Icon name="thermometer" size={16} /> Thermal</span>
            <Badge tone={pressureTone(pressureNow)} dot>{pressureNow}</Badge>
          </div>
          <div className="kpi__value">{battery != null ? fmt(battery, 1) : '—'}<span>°C battery</span></div>
          <div className="kpi__sub">
            {die ? <>Die {fmt(die.celsius, 1)} °C · {clock(die.at)}</> : <>Die sensor {consent === 'granted' ? 'unavailable on this macOS' : 'needs permission'}</>}
          </div>
          <Sparkline data={pressure} height={52} tone={`var(--st-${pressureTone(pressureNow) === 'accent' ? 'accent' : pressureTone(pressureNow)})`} max={3} min={0} fill={false} />
        </Card>

        <Card className="kpi">
          <div className="kpi__head">
            <span className="kpi__label"><Icon name="memory" size={16} /> Memory</span>
            <Badge tone={capPct > 98 ? 'warn' : 'neutral'}>{fmt(capPct, 0)}% of cap</Badge>
          </div>
          <div className="kpi__value">{fmt(telemetry.memoryUsedGb, 2)}<span>/ {fmt(telemetry.memoryTotalGb, 2)} GB</span></div>
          <div className="kpi__sub">Cap {fmt(telemetry.memoryCapGb, 1)} GB · arena {fmt(telemetry.arenaGb, 1)} GB · {memPct > 0 ? `${fmt(memPct, 0)}% of RAM` : ''}</div>
          <Progress value={capPct} tone={capPct > 98 ? 'warn' : 'accent'} label="Memory against the cap" />
          <Sparkline data={memory} height={34} tone="var(--st-info)" />
        </Card>

        <Card className="kpi">
          <div className="kpi__head">
            <span className="kpi__label"><Icon name="layers" size={16} /> Expert arena</span>
            <Badge tone={hitPct > 96 ? 'accent' : 'warn'}>{fmt(hitPct, 1)}% hit</Badge>
          </div>
          <div className="kpi__value">{fmt(telemetry.expertWindowMb, 1)}<span>MB/window</span></div>
          <div className="kpi__sub">{fmt(telemetry.acceptance * 100, 1)}% speculative acceptance · {fmt(telemetry.tokensPerWindow, 2)} tok/window</div>
          <Progress value={hitPct} tone={hitPct > 96 ? 'accent' : 'warn'} label="Expert cache hit rate" />
          <div className="kpi__foot"><span>6.1 misses / window</span><span>SSD stream</span></div>
        </Card>
      </div>

      <div className="stats-grid">
        <Card className="chart-card">
          <CardHead
            title="Throughput"
            hint="Decode and prefill over the selected window"
            action={<Segmented ariaLabel="Chart range" value={range} onChange={setRange} options={[{ value: '1m', label: '1m' }, { value: '5m', label: '5m' }, { value: '15m', label: '15m' }]} />}
          />
          <div className="chart__legend">
            <span><i className="legend__dot legend__dot--accent" /> Decode</span>
            <span><i className="legend__dot legend__dot--info" /> Prefill</span>
            <span className="chart__avg">{fmt(avgDecode, 1)} tok/s avg</span>
          </div>
          <Sparkline data={decode} secondary={prefill} height={190} tone="var(--st-accent)" secondaryTone="var(--st-info)" />
          <div className="chart__axis"><span>{points === 12 ? '1 min' : points === 60 ? '5 min' : '15 min'} ago</span><span>now</span></div>
          <div className="chart__stats">
            <div><span>Prefill</span><strong>{fmt(telemetry.prefillTps, 0)} tok/s</strong></div>
            <div><span>Tokens out</span><strong>{tok(telemetry.tokensOut)}</strong></div>
            <div><span>Uptime</span><strong>{duration(telemetry.uptimeS)}</strong></div>
            <div><span>Context</span><strong>{tok(telemetry.contextUsed)} / {tok(telemetry.contextMax)}</strong></div>
          </div>
        </Card>

        <Card className="side-card">
          <CardHead title="Live window" hint="The T=2 window is the steady state" icon={<Icon name="wave" size={18} />} />
          <div className="kv">
            <div><span>Window time</span><strong>{fmt(telemetry.windowMs, 1)} ms</strong></div>
            <div><span>Tokens / window</span><strong>{fmt(telemetry.tokensPerWindow, 2)}</strong></div>
            <div><span>Acceptance</span><strong>{fmt(telemetry.acceptance * 100, 1)}%</strong></div>
            <div><span>Expert hits</span><strong>{fmt(hitPct, 1)}%</strong></div>
            <div><span>Stream / window</span><strong>{fmt(telemetry.expertWindowMb, 1)} MB</strong></div>
            <div><span>Misses / window</span><strong>6.1</strong></div>
          </div>
          <div className="window-note">
            <Icon name="info" size={15} />
            <p>Occasional T=4 windows are suffix drafts. They are slower per window but carry extra accepted tokens.</p>
          </div>
          <Button variant="secondary" full onClick={() => navigate('models')}>See model library</Button>
        </Card>
      </div>

      <div className="stats-grid stats-grid--lower">
        <Card>
          <CardHead title="Context and memory" hint="What is inside the 12.0 GB plan" icon={<Icon name="memory" size={18} />} />
          <div className="breakdown">
            <div className="breakdown__row"><span>Context</span><strong>{tok(telemetry.contextUsed)} / {tok(telemetry.contextMax)}</strong></div>
            <Progress value={ctxPct} tone="info" label="Context used" />
            <div className="breakdown__row"><span>Weights</span><strong>{fmt(telemetry.weightsGb, 1)} GB</strong></div>
            <div className="breakdown__row"><span>KV cache</span><strong>{fmt(telemetry.kvGb, 1)} GB</strong></div>
            <div className="breakdown__row"><span>Expert arena</span><strong>{fmt(telemetry.arenaGb, 1)} GB</strong></div>
            <div className="breakdown__bar" aria-label="Memory breakdown">
              <span className="seg seg--weights" style={{ width: `${pct(telemetry.weightsGb, telemetry.memoryCapGb)}%` }} />
              <span className="seg seg--kv" style={{ width: `${pct(telemetry.kvGb, telemetry.memoryCapGb)}%` }} />
              <span className="seg seg--arena" style={{ width: `${pct(telemetry.arenaGb, telemetry.memoryCapGb)}%` }} />
            </div>
            <div className="breakdown__legend">
              <span><i className="legend__dot legend__dot--weights" /> Weights</span>
              <span><i className="legend__dot legend__dot--kv" /> KV</span>
              <span><i className="legend__dot legend__dot--arena" /> Arena</span>
              <span className="muted">{fmt(telemetry.memoryCapGb, 1)} GB cap</span>
            </div>
          </div>
        </Card>

        <Card>
          <CardHead title="Model" hint="The one this plan is tuned for" icon={<Icon name="chip" size={18} />} action={<Badge tone="accent" dot>loaded</Badge>} />
          <div className="model-summary">
            <div className="model-summary__mark"><Icon name="chip" size={26} /></div>
            <div>
              <h3>{modelDisplayName(telemetry.model)}</h3>
              <p>{telemetry.quant} · {tok(telemetry.contextMax)} context · 256 experts, 8 active</p>
            </div>
          </div>
          <div className="kv kv--compact">
            <div><span>Decode</span><strong>{fmt(telemetry.decodeTps, 1)} tok/s</strong></div>
            <div><span>Prefill</span><strong>{fmt(telemetry.prefillTps, 0)} tok/s</strong></div>
            <div><span>Resident</span><strong>{fmt(telemetry.memoryUsedGb, 1)} GB</strong></div>
          </div>
          <div className="row-actions">
            <Button variant="primary" icon="chat" onClick={() => navigate('chat')}>Chat</Button>
            <Button variant="secondary" icon="models" onClick={() => navigate('models')}>Library</Button>
          </div>
        </Card>
      </div>

      <Card className="requests">
        <CardHead title="Recent requests" hint="The last few turns, with the number that matters" action={<span className="xs muted">{telemetry.requests.length} shown</span>} />
        <div className="tablewrap">
          <table className="table">
            <thead>
              <tr><th>Prompt</th><th>Tokens</th><th>Decode</th><th>Hit</th><th>When</th><th>State</th></tr>
            </thead>
            <tbody>
              {telemetry.requests.map((row) => (
                <tr key={row.id}>
                  <td><span className="table__prompt">{row.prompt}</span></td>
                  <td>{tok(row.tokens)}</td>
                  <td>{fmt(row.tps, 1)} tok/s</td>
                  <td>{fmt(row.hit * 100, 1)}%</td>
                  <td title={clock(row.at)}>{relative(new Date(row.at).getTime())}</td>
                  <td><Badge tone={row.state === 'running' ? 'accent' : row.state === 'error' ? 'danger' : 'neutral'}>{row.state}</Badge></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <p className="fine screen__fine">
        {live
          ? 'Live numbers from the Strata host and the thermal helper.'
          : telemetry.source === 'offline'
            ? 'The Strata host is offline and demo data is turned off in Settings. Start the host, or turn demo data back on.'
            : 'Demo stream. Start the Strata host to replace it with live numbers.'} Thermal pressure is read every two seconds; the die sensor is one-shot and only after permission.
      </p>
    </div>
  );
}
