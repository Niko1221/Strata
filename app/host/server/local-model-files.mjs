/** File identity is recorded once at import. Launch never hashes weights.
 * The file picker and install share Control's complete, checked shard set. */
import { createHash, randomUUID } from 'node:crypto';
import { lstatSync, mkdirSync, readFileSync, realpathSync, renameSync, rmdirSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { open } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';

const changed = 'The files changed. Check them again.';
const mismatch = 'These files do not match the saved build. Choose its original files or import a new build.';
const capacity = 'There is not enough verified free space for this copy.';
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const valid = name => typeof name === 'string' && !/[\\/:\x00-\x1f]/.test(name) && /\.(?:gguf|strata)$/i.test(name);
const stamp = stat => [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].map(String).join(':');
const fingerprint = file => stamp(statSync(file, {bigint:true}));
const identity = path => {
  const stat = lstatSync(path,{bigint:true,throwIfNoEntry:false});
  return stat && !stat.isSymbolicLink() ? String(stat.dev)+':'+stat.ino : null;
};
function requireFiles(ok, error = changed) {
  if (!ok) throw new Error(error);
}

/** Only Control-selected weights and accepted projectors in one directory.
 * In particular, never recursively copy a user's folder. */
export async function inspectLocalFiles(args, { preview, root, freeOn, record }) {
  const { ownFiles: mode, family, model, gguf_dir: source } = args;
  requireFiles(args.reviewDownload === true && ['copy','link','relink'].includes(mode) &&
    typeof source === 'string' && isAbsolute(source) && !args.gguf_files && !args.customModelId &&
    !args.catalogId && !args.moveOnly && !args.prepared_beside && !args.data_dir &&
    (mode === 'link' ? !!args.custom_label : !args.loadAfter));
  const checked = await preview(source);
  const selection = checked?.candidate_selection;
  requireFiles(checked?.file_set_status === 'plausible' && selection?.family === family &&
    selection.model === model && selection.custom === true && !selection.launch_only &&
    Array.isArray(checked.files) && checked.files.length > 0 && checked.file_count === checked.files.length);
  const directory = statSync(source).isDirectory() ? resolve(source) : dirname(resolve(source));
  requireFiles(checked.model_dir && resolve(checked.model_dir) === directory);
  const names = new Set();
  function inspect(name, role, path, size) {
    requireFiles(valid(name) && !names.has(name.toLowerCase()) && resolve(path) === join(directory,name));
    names.add(name.toLowerCase());
    const stat = statSync(path);
    requireFiles(stat.isFile() && stat.size > 0 && (size === undefined || size === stat.size));
    return {name,role,path,bytes:stat.size,stamp:fingerprint(path)};
  }
  const files = checked.files.map(file => inspect(file.name,'model',file.path,file.bytes));
  requireFiles(resolve(source) === directory || files.some(file => file.path === resolve(source)));
  for (const projector of checked.projectors ?? []) {
    if (['ok','other_name'].includes(projector.status))
      files.push(inspect(projector.name,'vision',join(directory,projector.name)));
  }
  files.sort((a,b) => a.name < b.name ? -1 : a.name === b.name ? 0 : 1);
  const bytes = files.reduce((total,file) => total + file.bytes,0);
  requireFiles(Number.isSafeInteger(bytes));
  const local = {mode,family,model,source,directory,files,bytes};
  if (mode === 'copy') {
    // The destination is derived from the app's library, never the request.
    requireFiles(root && isAbsolute(root), 'Choose a models folder first.');
    const base = realpathSync(root);
    requireFiles(statSync(base).isDirectory());
    const folder = join(base,'Imported-'+digest(local).slice(0,20));
    requireFiles(!lstatSync(folder,{throwIfNoEntry:false}), 'This copy already exists. Choose the copied files to continue.');
    const free = freeOn(base);
    requireFiles(Number.isFinite(free) && free >= bytes, capacity);
    return {...local,folder,base,baseId:identity(base),free};
  }
  if (mode === 'relink') {
    const {entry,config,path} = record(args.relinkId);
    const saved = config.ui_local_files;
    requireFiles(config.custom && config.base_model === model && config.base_family === family &&
      entry.readiness?.action === 'locate' && args.expectedRevision === entry.readiness.revision &&
      saved?.version === 1 && saved.source === config.custom_source &&
      Array.isArray(saved.files) && saved.files.length === files.length &&
      files.every((file,i) => ['name','role','bytes'].every(key => file[key] === saved.files[i][key])),mismatch);
    // Fail before reading the whole pack if a companion cannot be verified.
    relocatedFields(config,directory);
    return {...local,id:entry.model,revision:args.expectedRevision,path,config,configStamp:fingerprint(path)};
  }
  return local;
}

// Free space may fluctuate. Recheck it separately, never authorize changes
// in destination, content, settings, build ID or source stamps.
export function reviewLocalFiles(local, setup) {
  const {free, ...bound} = local;
  const copy = local.mode === 'copy';
  const review = { ...setup?.review, ownFiles:local.mode, key:digest([bound,setup?.review?.key]) };
  if (setup) return {...setup,review};
  return {review:{...review,freeBytes:free,directory:local.folder ?? local.directory},
    plan:{family:local.family,model:local.model,model_folder:local.folder ?? local.directory,
      install_names:local.files.map(file => file.name),files_complete:true,download_left_gb:0,
      disk_required_gb:copy ? local.bytes/1e9 : 0,
      ...(copy && {copy_target:local.source === local.directory ? local.folder : join(local.folder,basename(local.source))})}};
}

export function unchangedFiles(local) {
  requireFiles(local.files.every(file => fingerprint(file.path) === file.stamp));
}

/** The destination did not exist at review. Acquire it exclusively and
 * clean up only files we created, even on cancellation or disk errors. */
export async function verifyLocalFiles(local,{signal,progress,freeOn}) {
  const {base,baseId,folder,files,bytes} = local;
  const created = new Map(), hashes = [];
  let folderId, done = 0;
  const owned = () => folderId && identity(base) === baseId &&
    identity(folder) === folderId && realpathSync(folder) === folder;
  const buffer = Buffer.allocUnsafe(2**20);
  try {
    signal.throwIfAborted();
    unchangedFiles(local);
    if (folder) {
      requireFiles(baseId && identity(base) === baseId && realpathSync(base) === base);
      const free = freeOn(base);
      requireFiles(Number.isFinite(free) && free >= bytes, capacity);
      mkdirSync(folder,{mode:0o700});
      folderId = identity(folder);
      requireFiles(owned());
    }
    for (const file of files) {
      signal.throwIfAborted();
      const input = await open(file.path,'r');
      let output;
      try {
        requireFiles(stamp(await input.stat({bigint:true})) === file.stamp);
        if (folder) {
          requireFiles(owned());
          const path = join(folder,file.name);
          output = await open(path,'wx',0o600);
          const stat = await output.stat({bigint:true});
          created.set(path,String(stat.dev)+':'+stat.ino);
        }
        let remaining = file.bytes;
        const hash = createHash('sha256');
        while (remaining > 0) {
          signal.throwIfAborted();
          const {bytesRead} = await input.read(buffer,0,Math.min(buffer.length,remaining));
          requireFiles(bytesRead > 0);
          const chunk = buffer.subarray(0,bytesRead);
          hash.update(chunk);
          if (output) await output.writeFile(chunk);
          remaining -= bytesRead;
          done += bytesRead;
          progress(file.name,done,bytes);
        }
        if (output) await output.sync();
        hashes.push({name:file.name,role:file.role,bytes:file.bytes,sha256:hash.digest('hex')});
      } finally {
        await Promise.all([input.close(),output?.close()]);
      }
    }
    signal.throwIfAborted();
    unchangedFiles(local);
    if (folder) requireFiles(owned() && [...created].every(([path,id]) => identity(path) === id));
    return {version:1,source:local.source,directory:local.directory,files:hashes};
  } catch (error) {
    if (folder && owned()) {
      for (const [path,id] of created) {
        try { if (identity(path) === id) unlinkSync(path); } catch { /* Leave unowned files alone. */ }
      }
      try { rmdirSync(folder); } catch { /* Never recursively remove a model folder. */ }
    }
    throw error;
  }
}

function writeConfig(path,config,next) {
  const temp = path+'.'+randomUUID()+'.tmp';
  writeFileSync(temp, JSON.stringify(next,null,2)+'\n',{flag:'wx',mode:0o600});
  try {
    requireFiles(digest(JSON.parse(readFileSync(path,'utf8').replace(/^\uFEFF/,''))) === digest(config));
    renameSync(temp,path);
  } catch (error) {
    try { unlinkSync(temp); } catch { /* Nothing was committed. */ }
    throw error;
  }
}

export function rememberLocalFiles({config,path},local,manifest) {
  unchangedFiles(local);
  requireFiles(config.custom === true && config.base_family === local.family && config.base_model === local.model &&
    config.custom_source && resolve(config.custom_source) === resolve(manifest.source));
  writeConfig(path,config,{...config,ui_local_files:{...manifest,source:config.custom_source}});
}

function relocatedFields(config,directory) {
  const old = config.ui_local_files;
  const paths = new Map(old.files.map(file => [join(old.directory,file.name),join(directory,file.name)]));
  const needsSetup = 'This build needs preparation. Import the verified files as a new build.';
  const replace = value => {
    if (Array.isArray(value)) return value.map(replace);
    if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([k,v])=>[k,replace(v)]));
    if (paths.has(value)) return paths.get(value);
    if (typeof value === 'string' && isAbsolute(value)) {
      // Converted tokenizers and sidecars absent from the saved hashes
      // cannot safely follow a moved pack on the strength of a name.
      const rel = relative(old.directory,value);
      requireFiles(isAbsolute(rel) || rel === '..' || rel.startsWith('..'+sep),needsSetup);
    }
    return value;
  };
  const next = {};
  if (config.own_gguf_dir === old.directory) next.own_gguf_dir = directory;
  for (const key of ['args','args_written','own_gguf_files','vision','tokenizer','nemochonk_vision','nemochonk_dmtp5','glimmer_mmproj','glimmer_draft','dsv41_mmproj','dsv41_engram','dsv41_dspark','hy4_vision','hy4_engram','hy4_dfly','ling32_mtp','qwen4_mtp','qwen4_loop']) {
    if (key in config) next[key] = replace(config[key]);
  }
  requireFiles(JSON.stringify(next.args) !== JSON.stringify(config.args) ||
    JSON.stringify(next.vision) !== JSON.stringify(config.vision),needsSetup);
  return next;
}

/** Relinking is a config edit. A second setup would create a different ID.
 * Keep settings and unrelated paths intact, including executable locations. */
export function relinkLocalFiles(local,manifest) {
  const {path,config} = local;
  const old = config.ui_local_files;
  requireFiles(fingerprint(path) === local.configStamp && old.files.every((file,i) =>
    file.sha256 === manifest.files[i]?.sha256 && file.name === manifest.files[i]?.name),mismatch);
  unchangedFiles(local);
  const next = {...config,...relocatedFields(config,manifest.directory),custom_source:manifest.source,ui_local_files:manifest};
  writeConfig(path,config,next);
}
