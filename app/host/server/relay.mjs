// Embedded Strata Relay manager — runs the self-contained relay server (mobile / remote access,
// 2FA + E2EE) as a child process so a phone or another machine can reach this Strata instance.
//
// The relay bundle (server.cjs + dist/) ships in resources/relay. On start it is copied into the
// Strata data directory (~/.strata/data/relay) so the relay's own config (strata.config.json) and
// state persist there and survive Strata updates. The relay then proxies chats to this Strata's
// /v1 API and binds 0.0.0.0 so devices on the LAN (or a tunnel) can connect; the relay's own
// 2FA/E2EE gate protects it.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, cpSync, statSync, rmSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { networkInterfaces } from 'node:os';

const __dirname = dirname(fileURLToPath(import.meta.url));
const BUNDLE_SRC = join(__dirname, '..', 'resources', 'relay');

/** The best local address for a phone on the LAN: prefer a physical Wi-Fi/Ethernet card with a private IP,
 *  then Tailscale, then any other non-virtual private address (10.159.x on a VPN adapter loses to 192.168.x on Wi-Fi). */
function lanAddress() {
  try {
    const candidates = [];
    for (const [name, entries] of Object.entries(networkInterfaces())) {
      const lower = String(name).toLowerCase();
      const virtual = /vethernet|docker|wsl|hyper-v|virtualbox|vmware|loopback|pseudo|isatap|tap|tunnel/.test(lower);
      for (const a of entries ?? []) {
        if (a.family !== 'IPv4' || a.internal) continue;
        const p = String(a.address).split('.').map(Number);
        const priv = p[0] === 10 || (p[0] === 192 && p[1] === 168) || (p[0] === 172 && p[1] >= 16 && p[1] <= 31);
        const tailscale = p[0] === 100 && p[1] >= 64 && p[1] <= 127;
        const physical = !virtual && /wi-?fi|ethernet|lan\b/.test(lower);
        let score = 0;
        if (priv && physical) score = 3;
        else if (priv && !virtual) score = 2;
        else if (tailscale) score = 2;
        else if (!virtual) score = 1;
        if (score > 0) candidates.push({ address: a.address, score });
      }
    }
    candidates.sort((x, y) => y.score - x.score);
    return candidates[0]?.address ?? null;
  } catch { /* no network info */ }
  return null;
}

export class RelayManager {
  /**
   * @param {object} o
   * @param {string} o.dataDir        Strata data directory (~/.strata/data); the relay lives in <dataDir>/relay
   * @param {number} o.strataPort     this Strata host's port (the relay proxies to http://127.0.0.1:<port>/v1)
   * @param {() => string|undefined} [o.getApiKey]   this Strata's API key, if one is set
   * @param {() => string|undefined} [o.getDefaultModel]
   * @param {number} [o.port]         the relay's own port (default 47840)
   * @param {(msg: string) => void} [o.log]
   */
  constructor({ dataDir, strataPort, getApiKey, getDefaultModel, port = 47840, log }) {
    this.dir = join(dataDir, 'relay');
    this.strataPort = strataPort;
    this.getApiKey = getApiKey;
    this.getDefaultModel = getDefaultModel;
    this.port = Number(process.env.STRATA_RELAY_PORT || port);
    this.log = log ?? (() => {});
    this.child = null;
    this.startedAt = null;
    this.lastError = null;
    this.stopping = false;
  }

  isRunning() { return this.child !== null && this.child.exitCode === null && !this.stopping; }

  status() {
    const running = this.isRunning();
    const lan = lanAddress();
    return {
      running,
      port: this.port,
      url: running ? `http://127.0.0.1:${this.port}/` : null,
      lanUrl: running && lan ? `http://${lan}:${this.port}/` : null,
      startedAt: this.startedAt,
      lastError: this.lastError,
    };
  }

  /** Copy the bundled relay into the data directory when it is missing or older than the shipped one. */
  ensureBundle() {
    const srcServer = join(BUNDLE_SRC, 'server.cjs');
    if (!existsSync(srcServer)) throw new Error('Le relais embarqué est introuvable (resources/relay/server.cjs).');
    mkdirSync(this.dir, { recursive: true });
    const dstServer = join(this.dir, 'server.cjs');
    const srcMtime = statSync(srcServer).mtimeMs;
    const dstMtime = existsSync(dstServer) ? statSync(dstServer).mtimeMs : 0;
    if (!existsSync(dstServer) || srcMtime > dstMtime || !existsSync(join(this.dir, 'dist', 'index.html'))) {
      cpSync(srcServer, dstServer, { force: true });
      rmSync(join(this.dir, 'dist'), { recursive: true, force: true });
      cpSync(join(BUNDLE_SRC, 'dist'), join(this.dir, 'dist'), { recursive: true });
      this.log(`relay bundle refreshed in ${this.dir}`);
    }
  }

  start() {
    if (this.isRunning()) return { started: true, already: true };
    try {
      this.ensureBundle();
    } catch (e) {
      this.lastError = String(e?.message ?? e);
      return { started: false, error: this.lastError };
    }
    const env = {
      ...process.env,
      NODE_ENV: 'production',
      PORT: String(this.port),
      STRATA_LOCAL_URL: `http://127.0.0.1:${this.strataPort}/v1`,
      STRATA_API_DIALECT: 'openai',
    };
    try {
      const apiKey = this.getApiKey?.();
      if (apiKey) env.STRATA_LOCAL_API_KEY = apiKey;
      const model = this.getDefaultModel?.();
      if (model) env.STRATA_DEFAULT_MODEL = model;
    } catch { /* optional enrichment */ }

    this.stopping = false;
    this.lastError = null;
    const child = spawn(process.execPath, ['server.cjs'], {
      cwd: this.dir,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });
    this.child = child;
    this.startedAt = new Date().toISOString();
    const drain = (stream) => { stream.on('data', (d) => { const s = String(d).trim(); if (s) this.log(`relay: ${s}`); }); };
    drain(child.stdout);
    drain(child.stderr);
    child.on('exit', (code) => {
      if (this.child === child) {
        this.child = null;
        if (!this.stopping && code !== 0 && code !== null) this.lastError = `Le relais s'est arrêté (code ${code}).`;
        this.startedAt = null;
      }
    });
    child.on('error', (e) => { this.lastError = String(e?.message ?? e); });
    return { started: true };
  }

  stop() {
    const child = this.child;
    if (!child) return { stopped: false };
    this.stopping = true;
    return new Promise((resolve) => {
      const timer = setTimeout(() => { try { child.kill('SIGKILL'); } catch { /* gone */ } }, 5000);
      child.once('exit', () => { clearTimeout(timer); this.stopping = false; this.child = null; this.startedAt = null; resolve({ stopped: true }); });
      try { child.kill('SIGTERM'); } catch { clearTimeout(timer); this.stopping = false; this.child = null; resolve({ stopped: false }); }
    });
  }
}