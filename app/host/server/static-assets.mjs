/**
 * Async static file serving for the built Strata web UI:
 * - Uses node:fs/promises instead of blocking the event loop on hot static routes.
 * - Caches index.html in memory (invalidated on mtime/size change).
 * - Adds weak ETag + 304 Not Modified support.
 * - Sets immutable long-lived Cache-Control on Vite hashed /assets/* files.
 * - Serves Brotli or Gzip compressed bodies for compressible text assets with a
 *   bounded in-memory cache for hashed /assets/* files.
 */
import { createReadStream } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { basename, extname, join, normalize, sep } from 'node:path';
import { promisify } from 'node:util';
import { brotliCompress, constants as zlibConstants, gzip } from 'node:zlib';

const brotliAsync = promisify(brotliCompress);
const gzipAsync = promisify(gzip);

export const STATIC_MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.ico': 'image/x-icon',
  '.map': 'application/json; charset=utf-8',
  '.pdf': 'application/pdf',
  '.md': 'text/markdown; charset=utf-8',
};

const COMPRESSIBLE_EXT = new Set(['.html', '.js', '.mjs', '.css', '.json', '.webmanifest', '.svg', '.map', '.md']);
const MIN_COMPRESS_BYTES = 1024;
const MAX_CACHE_ENTRIES = 48;
const MAX_CACHE_BYTES = 16 * 1024 * 1024;

export function selectEncoding(acceptEncoding) {
  if (typeof acceptEncoding !== 'string') return null;
  const lower = acceptEncoding.toLowerCase();
  if (/\bbr\b/.test(lower)) return 'br';
  if (/\bgzip\b/.test(lower)) return 'gzip';
  return null;
}

export function weakEtag(size, mtimeMs) {
  return `W/"${size.toString(16)}-${Math.trunc(mtimeMs).toString(16)}"`;
}

export function isHashedAsset(urlPath) {
  return urlPath.startsWith('/assets/') && /-[A-Za-z0-9_-]{6,}\.[a-z0-9]+$/i.test(urlPath);
}

export function createStaticHandler({ dist, guard, allowIframe = false, fallbackHtml, sendError }) {
  let cachedIndex = null;
  const compressedCache = new Map();
  let compressedBytes = 0;

  function cacheSet(key, value) {
    if (value.length > MAX_CACHE_BYTES / 2) return;
    if (compressedCache.has(key)) {
      compressedBytes -= compressedCache.get(key).length;
      compressedCache.delete(key);
    }
    while (compressedCache.size >= MAX_CACHE_ENTRIES || compressedBytes + value.length > MAX_CACHE_BYTES) {
      const oldest = compressedCache.keys().next().value;
      if (oldest === undefined) break;
      compressedBytes -= compressedCache.get(oldest).length;
      compressedCache.delete(oldest);
    }
    compressedCache.set(key, value);
    compressedBytes += value.length;
  }

  async function compressBuffer(buf, encoding) {
    if (encoding === 'br') {
      return brotliAsync(buf, { params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 5 } });
    }
    if (encoding === 'gzip') {
      return gzipAsync(buf, { level: 6 });
    }
    return buf;
  }

  async function readIndexHtml(file, info) {
    if (cachedIndex && cachedIndex.file === file && cachedIndex.size === info.size && cachedIndex.mtimeMs === info.mtimeMs) {
      return cachedIndex.html;
    }
    const html = await readFile(file, 'utf8');
    cachedIndex = { file, size: info.size, mtimeMs: info.mtimeMs, html };
    return html;
  }

  async function statOrNull(file) {
    try { return await stat(file); } catch { return null; }
  }

  return async function serveStatic(req, res, path) {
    const distInfo = await statOrNull(dist);
    if (!distInfo || !distInfo.isDirectory()) {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(fallbackHtml());
      return;
    }

    const safe = normalize(path).replace(/^(\.\.[/\\])+/, '');
    let file = join(dist, safe);
    const distPrefix = dist.endsWith(sep) ? dist : `${dist}${sep}`;
    if (file !== dist && !file.startsWith(distPrefix)) return sendError(res, 403, 'Forbidden');

    let info = await statOrNull(file);
    if (!info || info.isDirectory()) {
      if (extname(path)) return sendError(res, 404, 'Asset not found');
      file = join(dist, 'index.html');
      info = await statOrNull(file);
      if (!info || info.isDirectory()) return sendError(res, 404, 'Not found');
    }

    const ext = extname(file).toLowerCase();
    const encoding = !req.headers.range && COMPRESSIBLE_EXT.has(ext) ? selectEncoding(req.headers['accept-encoding']) : null;

    if (basename(file) === 'index.html') {
      const html = await readIndexHtml(file, info);
      const raw = Buffer.from(guard.mayHaveToken(req) ? guard.inject(html) : html, 'utf8');
      const useEncoding = raw.length >= MIN_COMPRESS_BYTES ? encoding : null;
      const body = useEncoding ? await compressBuffer(raw, useEncoding) : raw;
      const headers = {
        'content-type': 'text/html; charset=utf-8',
        'cache-control': 'no-store',
        'content-length': body.length,
        ...(useEncoding ? { 'content-encoding': useEncoding, vary: 'Accept-Encoding' } : {}),
        ...(!allowIframe ? { 'x-frame-options': 'SAMEORIGIN', 'content-security-policy': "frame-ancestors 'self'" } : {}),
      };
      res.writeHead(200, headers);
      res.end(req.method === 'HEAD' ? undefined : body);
      return;
    }

    const type = STATIC_MIME[ext] ?? 'application/octet-stream';
    const hashed = isHashedAsset(path);
    const cacheControl = hashed ? 'public, max-age=31536000, immutable' : 'public, max-age=3600';
    const etag = weakEtag(info.size, info.mtimeMs);

    if (req.headers['if-none-match'] === etag && !req.headers.range) {
      res.writeHead(304, {
        etag,
        'cache-control': cacheControl,
        ...(COMPRESSIBLE_EXT.has(ext) ? { vary: 'Accept-Encoding' } : {}),
      });
      res.end();
      return;
    }

    if (req.headers.range) {
      const size = info.size;
      const match = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
      const start = match?.[1] ? Number(match[1]) : match?.[2] ? Math.max(0, size - Number(match[2])) : NaN;
      const end = match?.[1] && match[2] ? Math.min(size - 1, Number(match[2])) : size - 1;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end || start < 0 || start >= size) {
        res.writeHead(416, { 'content-range': `bytes */${size}` });
        res.end();
        return;
      }
      res.writeHead(206, {
        'content-type': type,
        'cache-control': cacheControl,
        etag,
        'accept-ranges': 'bytes',
        'content-range': `bytes ${start}-${end}/${size}`,
        'content-length': end - start + 1,
      });
      if (req.method === 'HEAD') res.end();
      else createReadStream(file, { start, end }).pipe(res);
      return;
    }

    if (encoding && info.size >= MIN_COMPRESS_BYTES && info.size <= MAX_CACHE_BYTES / 2) {
      const cacheKey = `${file}:${info.size}:${info.mtimeMs}:${encoding}`;
      let body = compressedCache.get(cacheKey);
      if (!body) {
        const raw = await readFile(file);
        body = await compressBuffer(raw, encoding);
        if (hashed) cacheSet(cacheKey, body);
      }
      res.writeHead(200, {
        'content-type': type,
        'cache-control': cacheControl,
        etag,
        'content-encoding': encoding,
        vary: 'Accept-Encoding',
        'content-length': body.length,
      });
      res.end(req.method === 'HEAD' ? undefined : body);
      return;
    }

    res.writeHead(200, {
      'content-type': type,
      'cache-control': cacheControl,
      etag,
      'accept-ranges': 'bytes',
      ...(COMPRESSIBLE_EXT.has(ext) ? { vary: 'Accept-Encoding' } : {}),
      'content-length': info.size,
    });
    if (req.method === 'HEAD') res.end();
    else createReadStream(file).pipe(res);
  };
}
