/** Imported first by the host (index.mjs) and by the state store: a start with a relocated profile gets all of its folders from there, or does not start (sandbox-layout.mjs). */
import { applySandboxLayout } from './sandbox-layout.mjs';

export const SANDBOX = applySandboxLayout(process.env);
/* stderr, and only when something was moved: a tool that reads the host's stdout (a test, a script) must see none of this */
if (SANDBOX.relocated && Object.keys(SANDBOX.derived).length) console.error(`[strata] relocated profile: ${Object.entries(SANDBOX.derived).map(([k, v]) => `${k}=${v}`).join(', ')}`);
