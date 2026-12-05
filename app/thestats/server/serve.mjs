#!/usr/bin/env node
/**
 * The Stats — one-process production server.
 *
 * Serves the built `dist/`, proxies the Strata host on /api, and runs the
 * consent-first thermal helper on /thermal-api. If the host is not running the
 * proxy answers `null` so the shell stays in demo mode without console noise.
 *
 *   npm run build && npm start
 */
import http from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createThermalServer } from './thermal.mjs';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const DIST = join(ROOT, 'dist');
const PORT = Number(process.env.PORT || 5288);
const BIND = process.env.HOST || '127.0.0.1';
const HOST_TARGET = new URL(process.env.STRATA_HOST || 'http://127.0.0.1:8791');
const THERMAL_TARGET = new URL(process.env.THERMAL_HOST || 'http://127.0.0.1:8792');

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.map': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

function send(res, status, headers, body) {
  res.writeHead(status, headers);
  res.end(body);
}

function proxy(req, res, target) {
  const path = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
  const upstream = http.request({
    hostname: target.hostname,
    port: target.port,
    path: `${path.pathname}${path.search}`,
    method: req.method,
    headers: { ...req.headers, host: target.host },
  }, (answer) => {
    res.writeHead(answer.statusCode || 502, answer.headers);
    answer.pipe(res);
  });
  upstream.on('error', () => {
    // The host is optional. A quiet `null` is the demo-mode signal, not a 500
    // in the browser console every two seconds.
    if (!res.headersSent) send(res, 200, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' }, 'null');
    else res.end();
  });
  req.pipe(upstream);
}

function fileFor(urlPath) {
  let decoded;
  try { decoded = decodeURIComponent(urlPath); } catch { return null; }
  const clean = decoded.split('?')[0].split('#')[0];
  const candidate = resolve(DIST, `.${clean === '/' ? '/index.html' : clean}`);
  if (candidate !== DIST && !candidate.startsWith(DIST + sep)) return null;
  try {
    const info = statSync(candidate);
    if (info.isDirectory()) return join(candidate, 'index.html');
    if (info.isFile()) return candidate;
  } catch { /* fall through */ }
  // A client-side route: hand it the shell.
  if (!extname(clean)) {
    const index = join(DIST, 'index.html');
    if (existsSync(index)) return index;
  }
  return null;
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
  if (url.pathname.startsWith('/api')) return proxy(req, res, HOST_TARGET);
  if (url.pathname.startsWith('/thermal-api')) return proxy(req, res, THERMAL_TARGET);

  if (!existsSync(DIST)) {
    return send(res, 503, { 'content-type': 'text/plain; charset=utf-8' }, 'The Stats is not built yet. Run `npm run build` first.');
  }

  const file = fileFor(url.pathname);
  if (!file) return send(res, 404, { 'content-type': 'text/plain; charset=utf-8' }, 'Not found');

  const info = statSync(file);
  const extension = extname(file);
  const cache = file.includes(`${sep}assets${sep}`) ? 'public, max-age=31536000, immutable' : 'no-cache';
  res.writeHead(200, {
    'content-type': MIME[extension] || 'application/octet-stream',
    'content-length': info.size,
    'cache-control': cache,
  });
  if (req.method === 'HEAD') res.end();
  else createReadStream(file).pipe(res);
});

// The thermal helper is local and small. Reuse an already-running one instead
// of failing the whole server on EADDRINUSE.
if (THERMAL_TARGET.hostname === '127.0.0.1' || THERMAL_TARGET.hostname === 'localhost') {
  const thermal = createThermalServer();
  thermal.on('error', (error) => {
    if (error.code !== 'EADDRINUSE') console.error(`[thestats] thermal helper: ${error.message}`);
  });
  thermal.listen(Number(THERMAL_TARGET.port || 8792), '127.0.0.1');
}

server.on('error', (error) => {
  console.error(`[thestats] ${error.message}`);
  process.exit(1);
});
server.listen(PORT, BIND, () => {
  console.log(`The Stats on http://${BIND}:${PORT}`);
  console.log(`  host    ${HOST_TARGET.origin} (optional)`);
  console.log(`  thermal ${THERMAL_TARGET.origin}`);
});
