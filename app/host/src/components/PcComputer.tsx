import { useEffect } from 'react';
import { api } from '../lib/client';
import { useNative } from '../lib/native';
import { useStore } from '../lib/store';
import { PcFitCard, type PcLive } from './PcFitCard';

const tenth = (n: number | null | undefined) => typeof n === 'number' && Number.isFinite(n) ? Math.round(n * 10) / 10 : null;
const bytesGb = (n: unknown) => typeof n === 'number' && Number.isFinite(n) && n >= 0 ? Math.round((n / 1024 ** 3) * 10) / 10 : null;

/**
 * "This computer" with the host's own readings: while the Models page is open the host reads the card every few seconds (the same ask the
 * Monitor makes), and the free graphics memory and RAM come from those readings, not from a guess. It subscribes to the three numbers only,
 * so the Models page itself does not redraw on every reading.
 */
export function PcComputer(props: Omit<React.ComponentProps<typeof PcFitCard>, 'live'> & { vramAllGb?: number }) {
  const native = useNative();
  const nativeHw = native?.instances.find(i => i.metrics?.hardware)?.metrics?.hardware;
  const hostVramUsed = useStore(s => tenth(s.monitor?.hardware?.vramUsedGb));
  const hostRamUsed = useStore(s => tenth(s.monitor?.hardware?.ramUsedGb));
  const vramUsed = bytesGb(nativeHw?.gpu_mem_used) ?? hostVramUsed;
  const ramUsed = bytesGb(nativeHw?.ram_used) ?? hostRamUsed;
  const diskRead = useStore(s => tenth(s.monitor?.hardware?.diskReadGbs));
  useEffect(() => {
    let timer: ReturnType<typeof setInterval> | null = null;
    const isHidden = () => typeof document !== 'undefined' && (document.hidden === true || document.visibilityState === 'hidden');
    const ask = () => { if (!isHidden()) void api.get('/api/monitor').catch(() => undefined); };
    const start = () => { if (timer === null && !isHidden()) timer = setInterval(ask, 10000); };
    const stop = () => { if (timer !== null) { clearInterval(timer); timer = null; } };
    const onVis = () => { if (isHidden()) stop(); else { ask(); start(); } };
    if (!isHidden()) { ask(); start(); }
    document.addEventListener('visibilitychange', onVis);
    window.addEventListener('focus', onVis);
    return () => { stop(); document.removeEventListener('visibilitychange', onVis); window.removeEventListener('focus', onVis); };
  }, []);
  const vramTotal = bytesGb(nativeHw?.gpu_mem_total) ?? props.vramAllGb ?? props.vramGb;
  const live: PcLive = {
    vramTotalGb: vramTotal,
    freeVramGb: vramUsed !== null && vramTotal > 0 ? Math.max(0, Math.round((vramTotal - vramUsed) * 10) / 10) : null,
    freeRamGb: ramUsed !== null && props.ramGb ? Math.max(0, Math.round((props.ramGb - ramUsed) * 10) / 10) : null,
    diskReadGbs: diskRead,
  };
  return <PcFitCard {...props} live={live}/>;
}
