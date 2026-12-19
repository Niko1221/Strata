// #10194: why an in-app update did not finish.
//
// The desktop shell (Windows) stops the host, starts the installer outside the app and exits. When it cannot start the installer it logs the reason and
// starts Strata again, so a NEW host finds its saved update job still "running" and the old version number: until now that read only "the old version
// started again". The shell leaves the reason in app-update-failure.json (updater.rs write_failure_record) and names the file in
// STRATA_APP_UPDATE_FAILURE_FILE; the host reads it once, says it in the job and deletes it.
import { existsSync, readFileSync, rmSync } from 'node:fs';

const RELEASES = 'https://github.com/Niko1221/Strata/releases/latest';

/** The shell's record, or null when there is none, it cannot be read, or it is not about this update. Never throws. */
export function readShellFailure(file, { from, to } = {}) {
  if (typeof file !== 'string' || !file) return null;
  try {
    if (!existsSync(file)) return null;
    const value = JSON.parse(readFileSync(file, 'utf8'));
    if (!value || typeof value.reason !== 'string' || !value.reason.trim()) return null;
    if (typeof from === 'string' && typeof value.from === 'string' && value.from !== from) return null;
    if (typeof to === 'string' && typeof value.to === 'string' && value.to !== to) return null;
    return { from: String(value.from ?? ''), to: String(value.to ?? ''), reason: value.reason.trim().slice(0, 600) };
  } catch {
    return null;
  }
}

export function removeShellFailure(file) {
  try { if (typeof file === 'string' && file) rmSync(file, { force: true }); } catch { /* a leftover is read again at most once: it names versions */ }
}

/** True when the reason is Windows refusing the program by policy (WinError 4551, 4552 or 1260). */
export const blockedByPolicy = reason => /application control policy|\b(?:4551|4552|1260)\b/.test(String(reason ?? ''));

/** The error text of an update job whose app came back as the version it started from. `record` is readShellFailure's answer (or null). */
export function notFinishedText(job, record) {
  const to = job.appUpdateTo ?? 'the new version';
  const tail = ` Try Update again, or download the installer from the Strata release page (${RELEASES}).`;
  if (record) {
    const policy = blockedByPolicy(record.reason)
      ? ' Strata’s installer is not code-signed, and a policy on this PC (Smart App Control, App Control for Business or AppLocker) does not allow unsigned programs. Allow the installer in that policy, or install the new version from the release page by hand.'
      : '';
    return `The update to ${to} did not finish: Windows would not start the installer, so Strata is still ${job.appUpdateFrom}. Reason: ${record.reason}.${policy}${tail}`;
  }
  return `The update to ${to} did not finish: the app closed for the installer, but the old version ${job.appUpdateFrom} started again. `
    + 'The reason is in the log: Settings, Save logs, the line that starts with "[shell] app update:" (a Windows error number is at the end of it).' + tail;
}
