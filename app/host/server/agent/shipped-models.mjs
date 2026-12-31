/** One model of the catalog that ships inside the Harness, by provider and exact id, or null. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
const cache = new Map();
export function shippedCatalog(harnessDir) {
  return (provider, id) => {
    if (!harnessDir || !/^[a-z0-9-]+$/.test(String(provider ?? ''))) return null;
    const file = join(harnessDir, 'node_modules/@earendil-works/pi-ai/dist/providers/data', provider + '.json');
    if (!cache.has(file)) { let rows = {}; try { if (existsSync(file)) for (const group of Object.values(JSON.parse(readFileSync(file, 'utf8')))) Object.assign(rows, group); } catch { rows = {}; } cache.set(file, rows); }
    const rows = cache.get(file);
    return Object.hasOwn(rows, 'chat:' + id) ? rows['chat:' + id] : null;
  };
}
