import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { activeStatusWords, formatTurnElapsed, isPlayful, useLiveStatus } from '../lib/live-status';
import { useNative } from '../lib/native';

/**
 * The line under the newest message while the model works: a live pulse, what stage/action it is doing now,
 * active generation speed, elapsed duration, and token count — plus an amber stall cue if engine & stream sit idle >45s.
 */
export function StatusLine({
  sessionId,
  startedAt,
  tokens,
  tps,
  stageTitle,
  completedStages,
  hasContent,
  hasReasoning,
}: {
  sessionId: string | null;
  startedAt: number;
  tokens?: number;
  tps?: number;
  stageTitle?: string | null;
  completedStages?: number;
  hasContent?: boolean;
  hasReasoning?: boolean;
}) {
  const frame = useLiveStatus(sessionId);
  const engineSnap = useNative(n => {
    const inst = n?.instances?.find(i => i.id === n.defaultId && i.status === 'ready')
      ?? n?.instances?.find(i => i.status === 'ready');
    if (!inst) return '';
    const live = inst.metrics?.live as { state?: string; tps?: number; predicted_per_second?: number; prompt_per_second?: number } | undefined;
    const phase = live?.state ?? inst.phase ?? 'idle';
    const speed = Number(live?.tps ?? live?.predicted_per_second ?? live?.prompt_per_second ?? 0) || 0;
    return `${phase}|${speed > 0 ? speed.toFixed(1) : ''}`;
  });
  const [enginePhase, engineSpeedRaw] = engineSnap ? engineSnap.split('|') : ['', ''];
  const engineSpeed = engineSpeedRaw ? Number(engineSpeedRaw) : null;

  const [now, setNow] = useState(() => Date.now());
  const [rotation, setRotation] = useState(0);
  const lastActivityRef = useRef<number>(Date.now());
  const count = frame?.tokens ?? tokens;

  useEffect(() => {
    lastActivityRef.current = Date.now();
  }, [frame?.seq, frame?.receivedAt, count, tps, engineSnap]);

  useEffect(() => {
    if (!frame) return;
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(tick);
  }, [!!frame]);

  const playful = !!frame && isPlayful(frame);
  useEffect(() => {
    if (!playful) return;
    const spin = setInterval(() => setRotation(r => r + 1), 3500);
    return () => clearInterval(spin);
  }, [playful]);

  if (!frame) return null;

  const silentSec = Math.floor(Math.max(0, now - lastActivityRef.current) / 1000);
  const stalled = frame.phase === 'waiting' && (!enginePhase || enginePhase === 'idle') && silentSec >= 45;
  const shownTps: number | null = !stalled
    ? (typeof tps === 'number' && tps > 0 ? tps : engineSpeed && engineSpeed > 0 ? engineSpeed : null)
    : null;
  const effectivePhase = (frame.phase === 'answering' && hasContent === false && hasReasoning) ? 'thinking' : frame.phase;
  const label = activeStatusWords(frame, rotation, {
    stageTitle,
    completedStages,
    enginePhase: enginePhase || null,
    tps: shownTps,
    stalledSec: stalled ? silentSec : 0,
    hasContent,
    hasReasoning,
  });

  return (
    <div className="live-status" data-phase={effectivePhase} data-stalled={stalled ? 'true' : undefined} aria-live="off">
      <span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
      <span className="live-status__verb" key={playful ? rotation : frame.code + String(frame.args?.target ?? '') + (stalled ? ':stalled' : '')} title={label}>{label}</span>
      {shownTps && (frame.phase === 'thinking' || frame.phase === 'preparing' || frame.phase === 'answering' || enginePhase === 'prompt' || enginePhase === 'generating')
        ? <span className="live-status__speed">{shownTps.toFixed(1)} tok/s</span>
        : null}
      <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>
      <span className="live-status__tokens">{count ? tr('{0} tokens', [count.toLocaleString()]) : ''}</span>
    </div>
  );
}
