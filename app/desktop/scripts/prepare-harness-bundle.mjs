// Runs before every desktop build (tauri.conf.json, beforeBuildCommand). A stale or partly patched Harness in resources/harness must never reach an installer:
// all pinned patches, the Strata layer and the browser packages are compared with harness-pin.json, not one patch of them.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { verifyStage } from './stage-strata-harness.mjs';

const staged = process.argv[2] ?? fileURLToPath(new URL('../src-tauri/resources/harness/', import.meta.url));
const pin = JSON.parse(readFileSync(new URL('../harness-pin.json', import.meta.url), 'utf8'));
if (!existsSync(join(staged, 'BUNDLE.json')) && !existsSync(join(staged, 'node_modules'))) {
  console.log('No Harness is staged: this desktop build carries none.');   // development without a bundled Harness
} else {
  try {
    const bundle = verifyStage(staged, pin);
    console.log(`Verified Harness ${bundle.version}: ${bundle.patches.length} patches, Strata layer ${bundle.strata.version}.`);
  } catch (error) {
    console.error(`The staged Harness is not the pinned one: ${error.message}\nStage it again: node app/desktop/scripts/stage-harness.mjs --src <built Harness checkout>`);
    process.exit(1);
  }
}