/**
 * Three small corrections for the start of the staged Harness and for its log.
 *
 * strata-builtin-realm-v1: node-addon-require-builtin makes a native call of about 40 ms for each of the internal Node modules the Harness asks for (11 at each start).
 * One native call for Node's own module list is enough, the list then answers at once. Without that list (another Node version) the old way stays.
 *
 * strata-no-acl-skill-v1: on Windows the Harness offers the model a skill for finding faults of its own folder permissions. Its SKILL.md is not in the staged copy
 * (stage-harness drops every .md), so each start ended in a hidden error. Strata leaves the skill out openly: it would add a line to the prompt of every chat, and a
 * folder in TEMP at every end, because the host ends the Harness with taskkill.
 *
 * strata-subagent-end-v1: when a helper ends, dsh-tool-subagent disposes a fiber that is already being disposed. dispose() returns undefined then, and .catch on it
 * throws. Each helper left a false warning in harness.log ("agent/disposed listener threw"), and the loop over the agents in "tools/change" could stop at it.
 */
import { patchStagedFiles } from './harness-patch.mjs';

export const HARNESS_START_PATCHES = Object.freeze([
  Object.freeze({
    id: 'strata-builtin-realm-v1', package: 'node-addon-require-builtin', version: '0.1.9',
    file: 'node_modules/node-addon-require-builtin/lib/index.js',
    beforeSha256: '73966bb0f824b021f77b03f02e00905a532554aad3c6c5a14c2a743aeb4a34a9',
  }),
  Object.freeze({
    id: 'strata-no-acl-skill-v1', package: '@deepseek-ai/dsh-sandbox-local', version: '0.2.1-alpha.3',
    file: 'node_modules/@deepseek-ai/dsh-sandbox-local/lib/index.js',
    beforeSha256: 'be6e1107871cf8d94c040090b13c405bc833822e2f51ed5280e93eececf762be',
  }),
  Object.freeze({
    id: 'strata-subagent-end-v1', package: '@deepseek-ai/dsh-tool-subagent', version: '0.2.1-alpha.3',
    file: 'node_modules/@deepseek-ai/dsh-tool-subagent/lib/index.js',
    beforeSha256: '01ded06b60c35fc89d319f6b3d04bdec090e2ab65edbf3c8ec5e6165fefea3f3',
  }),
]);

const edits = [
  ['function requireBuiltin(moduleId) {\n    return api.requireBuiltin(moduleId);\n}\n',
    `let strataRealm;   // Strata patch strata-builtin-realm-v1: Node's own module list, null when this Node has none
function requireBuiltin(moduleId) {
    if (strataRealm === undefined) {
        try { strataRealm = api.requireBuiltin('internal/bootstrap/realm'); } catch { strataRealm = null; }
        if (typeof strataRealm?.require !== 'function') strataRealm = null;
    }
    if (strataRealm === null || !api.isAllowedInternalId(moduleId)) return api.requireBuiltin(moduleId);
    return strataRealm.require(moduleId);
}
`],
  ['\t\tif (process.platform === "win32" && this.runnerCommand === void 0) ctx.inject(["skills"], (skillsCtx) => {\n\t\t\tregisterAclDiagnosisSkill(skillsCtx);\n\t\t});\n',
    '\t\t// Strata patch strata-no-acl-skill-v1: the Windows permission skill is not registered; its SKILL.md is not shipped.\n'],
  ['\t\tfiber.dispose().catch((error) => {\n', '\t\tPromise.resolve(fiber.dispose()).catch((error) => {   // Strata patch strata-subagent-end-v1\n'],
];

export function patchedStartSource(source, index) {
  const [before, after] = edits[index];
  if (source.split(before).length !== 2) throw Error('Harness start patch expected its text exactly once: ' + HARNESS_START_PATCHES[index].id);
  return source.replace(before, () => after);
}

/** Check both inputs before changing either staged file; returns the BUNDLE.json provenance entries. */
export const patchStagedHarnessStart = stagedRoot => patchStagedFiles(HARNESS_START_PATCHES, patchedStartSource, stagedRoot);
