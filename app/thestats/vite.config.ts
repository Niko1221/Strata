import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * The Stats is a separate shell over the same local pieces as Strata:
 *   /api        -> the Strata host (model registry, monitor, chat)
 *   /thermal-api -> the small consent-first thermal helper in server/thermal.mjs
 *
 * Both are proxied so the browser only ever talks to one origin, which is also
 * what the packaged build does.
 */
/**
 * The host and the thermal helper are optional. When either is not running the
 * shell stays in demo mode, so the proxy answers `null` instead of a 500 that
 * would fill the browser console on every poll.
 */
function quietOffline(proxy: { on: (event: string, handler: (...args: any[]) => void) => void }) {
  proxy.on('error', (_error, _request, response) => {
    const res = response as { headersSent?: boolean; writeHead?: (code: number, headers: Record<string, string>) => void; end?: (body?: string) => void; destroy?: () => void };
    if (!res) return;
    if (typeof res.writeHead === 'function' && !res.headersSent) {
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end?.('null');
    } else {
      res.destroy?.();
    }
  });
}

export default defineConfig({
  plugins: [react()],
  cacheDir: '.vite',
  server: {
    port: 5288,
    strictPort: true,
    proxy: {
      '/api': {
        target: process.env.STRATA_HOST ?? 'http://127.0.0.1:8791',
        changeOrigin: true,
        ws: true,
        configure: quietOffline,
      },
      '/thermal-api': {
        target: process.env.THERMAL_HOST ?? 'http://127.0.0.1:8792',
        changeOrigin: true,
        configure: quietOffline,
      },
    },
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    // No sourcemaps in production: they shipped ~1.2 MB of dead weight in
    // every bundle copy. Dev still gets inline maps from the React plugin.
    sourcemap: false,
  },
});
