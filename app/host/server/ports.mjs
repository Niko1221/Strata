/** Ports the host listens on: a free one for the helpers, and a plain sentence when the main one cannot be taken. */
import net from 'node:net';

/** True when a value is a valid non-privileged TCP port (1024..65535). */
export const validModelPort = value => Number.isInteger(value) && value >= 1024 && value <= 65535;

/** Why a listen failed, in words a person can act on (Windows keeps whole ranges for Hyper-V, WSL and Docker). */
export function listenProblem(error, port, host = '127.0.0.1', platform = process.platform) {
  const code = error?.code;
  if (code === 'EADDRINUSE') return `Port ${port} is already in use. Strata may already be running; close it or the other program, or start Strata with another port (STRATA_PORT).`;
  if (code === 'EACCES' && platform !== 'win32') return `This system does not let Strata use port ${port}. On Linux and macOS, ports below 1024 need administrator rights. Start Strata with another port (STRATA_PORT), for example 8801.`;
  if (code === 'EACCES') return `Windows or a firewall does not let Strata use port ${port}. Hyper-V, WSL and Docker keep ranges of ports for themselves (see "netsh int ipv4 show excludedportrange protocol=tcp"). Start Strata with another port (STRATA_PORT), for example 8801.`;
  if (code === 'EADDRNOTAVAIL') return `${host} is not an address of this computer, so Strata cannot listen on it. Check STRATA_BIND.`;
  return `Strata cannot listen on ${host}:${port} (${error?.message ?? code}).`;
}

/**
 * #8819: does an App Host of this app already answer on this port? A host that could not bind its port because an earlier host (one the desktop shell lost track of) still holds it
 * asks this before it gives up: the answer is the App Host's own `/api/health` (it says `ok: true` and `uptimeSec`; the Terminal's model server and any other program do not).
 * Never throws; false for anything else, and when nothing answers within `timeoutMs`. 'own-window': its window has a secret of its own (request-guard.mjs).
 */
export async function appHostAnswers(port, host = '127.0.0.1', { timeoutMs = 2000, fetchImpl = globalThis.fetch } = {}) {
  const address = host === '0.0.0.0' || host === '::' || !host ? '127.0.0.1' : host;
  try {
    const res = await fetchImpl(`http://${address.includes(':') ? `[${address}]` : address}:${port}/api/health`, { signal: AbortSignal.timeout(timeoutMs) });
    if (!res.ok) return false;
    const body = await res.json();
    return body?.ok === true && typeof body.uptimeSec === 'number' && body.service !== 'strata' && (body.ownWindow === true ? 'own-window' : true);
  } catch {
    return false;
  }
}

function tryListen(port, host) {
  return new Promise(resolve => {
    const probe = net.createServer();
    probe.once('error', () => resolve(null));
    probe.listen(port, host, () => { const got = probe.address().port; probe.close(() => resolve(got)); });
  });
}

/** `preferred` when it can be taken, else the next free port above it (up to `tries` of them), else any free port. Never throws. */
export async function findFreePort(preferred, host = '127.0.0.1', { skip = [], tries = 20 } = {}) {
  for (let offset = 0; offset < tries; offset++) {
    const port = preferred + offset;
    if (port > 65535 || skip.includes(port)) continue;
    const got = await tryListen(port, host);
    if (got) return got;
  }
  return (await tryListen(0, host)) ?? preferred;
}
