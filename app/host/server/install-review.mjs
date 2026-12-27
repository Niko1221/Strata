import { createHash } from 'node:crypto';
import { existsSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { isQwen4Family, QWEN4_FAMILY } from './qwen4.mjs';
import { qwen4BudgetGb } from './qwen4-budget.mjs';

const known = n => Number.isFinite(n) && n >= 0;
const changed = 'The model changed. Review your selection and try again.';
const moved = 'The download folder changed. Review it before continuing.';
const badSize = 'Download size unavailable';
const validPath = p => typeof p === 'string' && isAbsolute(p) && !/[\r\n\0]/.test(p);

// Resolve existing links even when the new family folder doesn't exist yet.
// Never create a directory while checking a download.
function destination(folder) {
  if (!validPath(folder)) throw new Error(moved);
  let base = resolve(folder);
  while (!existsSync(base)) {
    if (dirname(base) === base) throw new Error(moved);
    base = dirname(base);
  }
  const drive = realpathSync(base);
  return { path: resolve(drive, relative(base, folder)), drive };
}

function modelsBase(plan) {
  if (plan.models_dir) return plan.models_dir;
  // Control 0.2.38 reports a reused library only in the display command.
  // Read the path (spaces included) without ever running that command.
  const command = plan.setup_command;
  if (!command || !command.includes('--models-dir')) return null;
  const matches = [...command.matchAll(/(?:^|\s)--models-dir(?:=|\s+)(.+?)(?=\s+--|$)/g)];
  if (matches.length !== 1) throw new Error(moved);
  const folder = matches[0][1].trim().replace(/^(["'])(.*)\1$/, '$2');
  if (!validPath(folder)) throw new Error(moved);
  return folder;
}

function reconcileQwen4(request, plan) {
  const names = plan.install_names;
  if (typeof request.model !== 'string' || !request.model) throw new Error(changed);
  if (names != null && (!Array.isArray(names) || !names.length || new Set(names).size !== names.length ||
      names.some(name => typeof name !== 'string' || !name.trim() || name === '.' || name === '..' || /[\\/\r\n\0]/.test(name)))) throw new Error(badSize);
  if (request.ple && (plan.ple ?? 'default') !== request.ple) throw new Error(changed);
  // Control computes download_gb from the chosen PLE, vision, MTP and loop
  // files minus any complete files. Its separate generic presence scan uses
  // the default table and no MTP, so even files_complete can be incorrect.
  if (names || plan.qwen4_backend || plan.ple) {
    if (!known(plan.download_gb)) throw new Error(badSize);
    plan.download_left_gb = plan.download_gb;
    plan.files_complete = plan.download_gb === 0;
  }
}

/** Re-run with the same request immediately before installation. Only facts
 * the user approved go into the key. Free space is checked separately. */
export function installReview(request, result, { pickedFolder, freeOn }) {
  if (!result.plan) throw new Error(result.summary || badSize);
  const plan = { ...result.plan };
  if ((plan.family && plan.family !== request.family) || (plan.model && plan.model !== request.model)) throw new Error(changed);
  const qwen4 = isQwen4Family(request.family);
  if (qwen4) reconcileQwen4(request, plan);
  const amount = plan.files_complete === true ? 0 : plan.download_left_gb ?? plan.download_gb;
  const draft = result.drafting?.needed ? result.drafting.gb : 0;
  if (!known(amount) || !known(draft) || (result.drafting?.needed && !draft)) throw new Error(badSize);
  const data = plan.data_folder || request.data_dir;
  const base = modelsBase(plan);
  if ((data && !validPath(data)) || (base && !validPath(base)) || (plan.model_folder && !validPath(plan.model_folder)))
    throw new Error(moved);
  if (qwen4 && !request.gguf_dir && (base || data)) {
    // Control's model_folder uses a build tag. Qwen4 shares one folder
    // between its builds and only the data root is build-independent.
    plan.model_folder = join(base || join(data, 'models'), QWEN4_FAMILY);
  } else if (base && plan.model_folder) {
    plan.model_folder = join(base, basename(plan.model_folder));
  }
  const folder = plan.model_folder || base || data;
  const target = folder && destination(folder);
  if (pickedFolder) {
    const root = destination(request.data_dir).path;
    const rel = relative(root, target.path);
    if (rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel) ||
        (data && destination(data).path !== root)) throw new Error(moved);
  }
  const storage=plan.storage;
  const separate=storage?.separate===true;
  if(storage&&(!known(storage.scratch_gb)||!known(storage.transfer_gb)))throw new Error(badSize);
  if(separate&&(!data||!base))throw new Error(moved);
  const reported = [plan.disk_required_gb, plan.disk_needed_gb].filter(n => n != null);
  if (!reported.every(known)) throw new Error(badSize);
  // Two drives can have very different amounts of room. Model shards live
  // on the library drive, temporary conversions on the data drive.
  let scratch=storage?.scratch_gb??0;
  if (qwen4 && amount > 0 && !request.gguf_dir && !plan.already_installed) {
    scratch = Math.max(scratch,qwen4BudgetGb(request.model, amount)-amount);
  }
  if(separate){
    const space=freeOn(destination(data).drive);
    if(!known(space))throw new Error('Couldn’t check free space on the preparation drive.');
    if(space<(scratch+draft)*1e9)plan.disk_short='Not enough storage on the preparation drive.';
    plan.disk_needed_gb=amount;
  }
  const required = separate ? amount : Math.max(amount+scratch, ...reported);
  if (reported.length||storage||scratch) plan.disk_required_gb = required;
  const local = target && freeOn(target.drive);
  // disk_free_gb belongs to Control's data folder. It cannot stand in for
  // another library, including one selected by a --models-dir override.
  const canUseReported = !base && (!target || !data || destination(data).drive === target.drive);
  const reportedFree = canUseReported && known(plan.disk_free_gb) ? plan.disk_free_gb * 1e9 : null;
  const freeBytes = known(local) ? Math.min(local, reportedFree ?? local) : reportedFree;
  if (!canUseReported) plan.disk_free_gb = known(freeBytes) ? freeBytes / 1e9 : null;
  // Two revisions of a tier can share the same filename. Reading metadata
  // avoids hashing multi-GB weights here. Setup verifies their hashes.
  const revisions = qwen4 && target && plan.install_names?.map(name => {
    const file = statSync(join(target.path, name), { throwIfNoEntry: false });
    return file && [file.ino, file.size, file.mtimeMs];
  });
  const signature=file=>{
    const stat=statSync(file,{throwIfNoEntry:false,bigint:true});
    return stat&&[stat.dev,stat.ino,stat.size,stat.mtimeNs,stat.ctimeNs].map(String);
  };
  const imported = request.gguf_dir && [destination(request.gguf_dir).path, signature(request.gguf_dir),
    ...Object.values(request.gguf_files??{}).map(name=>signature(resolve(request.gguf_dir,name)))];
  const files=Array.isArray(plan.files)?plan.files.map(item=>{
    if(!item?.path)return null;
    if(!validPath(item.path))throw new Error(moved);
    return signature(item.path);
  }):null;
  const key = createHash('sha256').update(JSON.stringify([
    { ...request, confirm: false }, plan.run_id, plan.context, plan.images, data, target?.path, plan.ple, plan.qwen4_backend,
    result.plan.model_folder, plan.install_names, revisions, imported, files, storage, plan.files, plan.setup_command, amount, required, draft, result.drafting?.drafter,
  ])).digest('hex');
  return { ...result, plan, review: { directory: base || data || folder, freeBytes, key } };
}

export function checkInstallConsent(key, { plan, review, drafting }) {
  if (!key || key !== review.key) throw new Error(changed);
  if (plan.disk_short) throw new Error(plan.disk_short);
  const remaining = plan.files_complete === true ? 0 : plan.download_left_gb ?? plan.download_gb;
  // On split volumes the preparation drive already includes this drafter.
  const required = (plan.disk_required_gb ?? remaining) + (drafting?.needed && !plan.storage?.separate ? drafting.gb : 0);
  if (required > 0 && !known(review.freeBytes)) throw new Error('Couldn’t check free space. Try again or choose another folder.');
  if (required * 1e9 > review.freeBytes) throw new Error('Not enough storage');
}
