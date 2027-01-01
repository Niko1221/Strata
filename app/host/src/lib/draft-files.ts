import { useSyncExternalStore } from 'react';
import { syncMissingFiles } from './ui-resume';
import { uploadChatFile } from './chat-attach-file';
import type { ChatMessage } from './types';
import { attachChatPhoto, pendingChatPhotos, photoBlob } from './chat-photos';
import type { PreviewArtifact } from './artifacts';
import type { PictureStatus } from './pictures';

export interface DraftFile {
  id: string;
  name: string;
  size: number;
  kind: 'pdf' | 'text' | 'photo';
  state: 'reading' | 'uploading' | 'ready';
  content?: string;
  original?: string;
  source?: File;
  uploaded?: boolean;
  folder?: string;
}

interface Issue {
  id: string;
  name: string;
  reason: string;
  preview?: File;
  retry?: File;
}

interface Draft {
  files: DraftFile[];
  issues: Issue[];
  /** A restored draft can only recover the number of files to reattach. */
  missing?: number;
}

// Keep local files out of persisted settings and the typing path. The file's
// original owner and unique ID are immutable, even when the composer is reused.
const drafts = new Map<string, Draft>();
const jobs = new Map<string, AbortController>();
const listeners = new Set<() => void>();
const empty: Draft = { files: [], issues: [] };
const subscribe = (fn: () => void) => {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
};

export const draftFiles = (owner?: string | null) => owner ? drafts.get(owner) ?? empty : empty;
export function useDraftFiles(owner?: string | null) {
  return useSyncExternalStore(subscribe, () => draftFiles(owner));
}

// Session storage survives a reload but the browser's File handles do not.
// Remember only a count, so a restored draft never implies its files survived.
const marker = (owner: string) => 'strata.unsent-files.' + owner;
function countDraftFiles(owner: string) {
  const { files, missing = 0 } = draftFiles(owner);
  // A file being read may replace a missing file. Count it once until it succeeds or fails.
  const reading = files.filter(f => f.state === 'reading').length;
  return pendingChatPhotos(owner).length + files.length + Math.max(0, missing - reading);
}

export function rememberDraftCount(owner: string, count = countDraftFiles(owner)) {
  try {
    const key = marker(owner);
    // Hydrating the same warning must never timestamp it as a new edit.
    if (sessionStorage.getItem(key) === (count ? String(count) : null)) return;
    if (count) sessionStorage.setItem(key, String(count));
    else sessionStorage.removeItem(key);
  } catch { /* Storage is optional. */ }
  syncMissingFiles(owner, count);
}

export function checkExpiredDraft(owner: string) {
  if (drafts.has(owner) || pendingChatPhotos(owner).length) return;
  let count = 0;
  try { count = Number(sessionStorage.getItem(marker(owner))); } catch { return; }
  if (Number.isSafeInteger(count) && count > 0) publish(owner, { ...empty, missing: count });
}

function publish(owner: string, value: Draft) {
  const before = draftFiles(owner);
  if (value.files.length || value.issues.length || value.missing) drafts.set(owner, value);
  else drafts.delete(owner);
  if (before.files.length !== value.files.length || before.missing !== value.missing) rememberDraftCount(owner);
  listeners.forEach(fn => fn());
}

/** Consume the missing-file warning only after an explicitly accepted send, never on a failed save. */
export function acknowledgeDraftFiles(owner: string, ids: string[], sentPhotos = false) {
  const draft = drafts.get(owner);
  if (draft && (ids.length || draft.missing)) {
    const sent = new Set(ids);
    publish(owner, { ...draft, missing: 0, files: draft.files.filter(file => !sent.has(file.id)) });
  } else if (sentPhotos) rememberDraftCount(owner);
}

export function removeDraftFile(owner: string, id: string) {
  const draft = draftFiles(owner);
  if (!draft.files.some(f => f.id === id)) return;
  jobs.get(id)?.abort();
  publish(owner, { ...draft, files: draft.files.filter(file => file.id !== id) });
}

export function clearDraftFiles(owner: string) {
  const draft = drafts.get(owner);
  if (draft) {
    for (const file of draft.files) jobs.get(file.id)?.abort();
    publish(owner, empty);
  }
  rememberDraftCount(owner, 0);
}

export function dismissFileIssue(owner: string, id?: string) {
  const draft = draftFiles(owner);
  publish(owner, { ...draft, issues: id ? draft.issues.filter(issue => issue.id !== id) : [] });
}

/** Recreate chips from trusted sent ranges, never by parsing a file heading.
 * A PDF path alone cannot prove that the file on disk is still the original. */
export function restoreMessageFiles(owner: string, message: ChatMessage) {
  const files: DraftFile[] = [];
  let missing = 0;
  let previous = 0;
  for (const { name, size, kind, start, end } of message.attachments ?? []) {
    if (kind !== 'text' || start === undefined || end === undefined || !Number.isSafeInteger(start) ||
        !Number.isSafeInteger(end) || start < previous || start >= end || end > message.content.length ||
        end > (message.promptOffset ?? 0) || files.length >= maxFiles) {
      missing++;
      continue;
    }
    const original = message.content.slice(start, end);
    files.push({ id: crypto.randomUUID(), name, kind, state: 'ready', size: size ?? original.length,
      original, content: `File: ${name}\n\n${original}` });
    previous = end;
  }
  const photos = (message.photos ?? []).slice(0, 3).map(photo => {
    const id = crypto.randomUUID();
    files.push({ id, name: photo.name, kind: 'photo', state: 'reading', size: 0 });
    return { id, photo };
  });
  if (!files.length && !missing) return;
  publish(owner, { files, issues: [], missing: missing + photos.length });
  // Reuse the saved bytes, giving the new draft its own ID so removing it
  // cannot delete the photo in the original conversation.
  void (async () => {
    for (const { id, photo } of photos) {
      if (!draftFiles(owner).files.some(f => f.id === id)) continue;
      const task = new AbortController();
      jobs.set(id, task);
      try {
        const blob = await photoBlob(photo);
        if (!task.signal.aborted) await attachChatPhoto(new File([blob], photo.name, {type: blob.type}), owner, task.signal);
        finish(owner, id);
      } catch {
        finish(owner, id, undefined, { id, name: photo.name, reason: 'Picture unavailable. Reattach it before sending.' });
      } finally { jobs.delete(id); }
    }
  })();
}

/** Use the same ordinal in chips and prompt labels, never in file paths. */
export function numberedNames(items: readonly {id: string; name: string}[]) {
  const count = new Map<string, number>();
  for (const { name } of items) count.set(name, (count.get(name) ?? 0) + 1);
  const names = new Map<string, string>();
  const repeats = new Set<string>();
  for (let i = items.length - 1; i >= 0; i--) {
    const { id, name } = items[i];
    const n = count.get(name)!;
    if (n > 1) repeats.add(name);
    if (repeats.has(name)) names.set(id, n + ' · ' + name);
    count.set(name, n - 1);
  }
  return names;
}

const textTypes = /(?:^|[\\/])(?:Dockerfile|Makefile|GNUmakefile|CMakeLists\.txt)$|\.(?:txt|md|mdx|markdown|rst|csv|tsv|tsx?|jsx?|mts|cts|mjs|cjs|py|pyi|rpy|json|jsonc|jsonl|css|scss|less|sass|rs|go|sh|bash|zsh|ps1|bat|cmd|html?|ya?ml|toml|xml|log|sql|c|h|cc|cpp|cxx|hh|hpp|hxx|cu|cuh|inl|ipp|cs|java|kt|kts|swift|rb|php|cmake|metal|hlsl|glsl|wgsl|proto|zig|lua|dart|scala|r|jl|ex|exs|erl|hs|clj|groovy|gradle|dockerfile|makefile|mk|vue|svelte|astro|graphql|gql|prisma|tf|nix|ini|cfg|conf|env)$/i;
const isPhoto = (file: File) => file.type.startsWith('image/') || /\.(png|jpe?g|webp|gif|svg|bmp)$/i.test(file.name);
const isVideo = (file: File) => file.type.startsWith('video/') || /\.(mp4|webm|mov|m4v)$/i.test(file.name);
const isAudio = (file: File) => file.type.startsWith('audio/') || /\.(mp3|wav|m4a|ogg|flac)$/i.test(file.name);
const maxPreview = 20 * 1024 * 1024;
const maxPDF = 12 * 1024 * 1024;
const maxFiles = 64;
const maxText = 256 * 1024;
export const textKind = (name: string) => /\.csv$/i.test(name) ? 'table' : /\.html?$/i.test(name) ? 'website'
  : /\.(txt|md|mdx|markdown|log)$/i.test(name) ? 'markdown' : 'code';

export function draftPreview(file: DraftFile): PreviewArtifact {
  const item = { id: file.id, title: file.name };
  if (file.kind === 'pdf' && file.source) return { ...item, kind: 'pdf', url: URL.createObjectURL(file.source) };
  return { ...item, kind: textKind(file.name), content: file.original ?? '' };
}

export async function localPreview(file: File, id: string = crypto.randomUUID()): Promise<PreviewArtifact> {
  const item = { id, title: file.name };
  const kind = isVideo(file) ? 'video' : isAudio(file) ? 'audio' : isPhoto(file) ? 'image' : /\.pdf$/i.test(file.name) ? 'pdf' : null;
  if (kind === 'video' || kind === 'audio') return { ...item, kind, url: URL.createObjectURL(file) };
  if (file.size > maxPreview) throw new Error('Choose a file smaller than 20 MB.');
  if (kind) return { ...item, kind, url: URL.createObjectURL(file) };
  if (!textTypes.test(file.name) && !file.type.startsWith('text/')) throw new Error('Preview is unavailable for this file type.');
  const content = await file.text();
  if (content.includes('\u0000')) throw new Error('Binary files cannot be previewed as text.');
  return { ...item, kind: textTypes.test(file.name) ? textKind(file.name) : 'markdown', content };
}

function finish(owner: string, id: string, result?: DraftFile, issue?: Issue) {
  const { files, issues, missing = 0 } = draftFiles(owner);
  const old = files.find(f => f.id === id);
  if (!old) return;
  publish(owner, {
    missing: missing && old.state === 'reading' && !issue ? missing - 1 : missing,
    files: result ? files.map(f => f.id === id ? result : f) : files.filter(f => f.id !== id),
    issues: issue ? [...issues, issue].slice(-maxFiles - 1) : issues,
  });
}

/** Process each item's actual outcome separately. Discarding a selected file,
 * clearing a chat or sending a different message cannot resurrect that chip. */
export async function addDraftFiles(owner: string, selected: File[], pictures: PictureStatus, directory = false, folder?: string) {
  const current = draftFiles(owner);
  const files = current.files.slice();
  const issues: Issue[] = [];
  const work: { item: DraftFile; file: File }[] = [];
  for (const file of selected.slice(0, maxFiles)) {
    const name = file.webkitRelativePath || file.name;
    const id = crypto.randomUUID();
    const skip = (reason: string, preview?: File) => issues.push({ id, name, reason, preview });
    if (files.length >= maxFiles) { skip('Attach up to 64 files per message.'); continue; }
    if (!file.size) { skip('Empty file.'); continue; }
    if (directory && /(^|\/)(node_modules|\.git|\.strata)(\/|$)/.test(name)) {
      skip('Excluded project folder.');
      continue;
    }
    const kind = !directory && isPhoto(file) ? 'photo' : !directory && /\.pdf$/i.test(name) ? 'pdf' : 'text';
    if (kind === 'photo' && !pictures.ok) {
      if (file.size > maxPreview) skip('This picture is too large to preview.');
      else skip('Preview only. Choose a model that reads pictures to attach it.', file);
      continue;
    }
    if (kind === 'pdf' && file.size > maxPDF) {
      skip('PDFs can be up to 12 MB.', file.size <= maxPreview ? file : undefined);
      continue;
    }
    if (kind === 'text' && !textTypes.test(name)) {
      if (!directory && (isVideo(file) || isAudio(file))) skip('Media is preview only. Attach a transcript instead.', file);
      else skip(directory ? 'Folders can include text files only.' : 'Unsupported file type.');
      continue;
    }
    const item: DraftFile = { name, id, kind, size: file.size, state: 'reading' };
    work.push({ item, file });
    files.push(item);
  }
  if (selected.length > maxFiles) issues.push({ id: crypto.randomUUID(), name: `+${selected.length - maxFiles}`, reason: 'Only the first 64 files were checked.' });
  publish(owner, { ...current, files, issues: [...current.issues, ...issues].slice(-maxFiles - 1) });
  // Sequential reads bound memory and preserve the original order in the message.
  for (const { item, file } of work) {
    const { id, kind, name } = item;
    if (!draftFiles(owner).files.includes(item)) continue;
    const controller = new AbortController();
    jobs.set(id, controller);
    try {
      if (kind === 'photo') {
        await attachChatPhoto(file, owner, controller.signal);
        finish(owner, id); // stored in the dedicated photo queue
      } else if (kind === 'pdf') {
        // A browser File is already enough for preview. Keep unsent documents
        // out of the project, even when the draft is discarded or reloaded.
        finish(owner, id, { ...item, source: file, folder, state: 'ready' });
      } else {
        // Recompute after the await in case another selection finished first.
        const original = file.size <= maxText ? await file.text() : '';
        const used = draftFiles(owner).files.reduce((sum, f) => sum + (f.kind === 'text' && f.state === 'ready' ? f.size : 0), 0);
        if (used + file.size > maxText) {
          finish(owner, id, undefined, { id, name, reason: 'The message can include up to 256 KB of text.' });
          continue;
        }
        if (original.includes('\u0000')) finish(owner, id, undefined, { id, name, reason: 'Binary data cannot be attached as text.' });
        else finish(owner, id, { ...item, state: 'ready', content: `File: ${name}\n\n${original}`, original });
      }
    } catch (error) {
      const known = kind === 'photo' && error instanceof Error && /^(Attach |Choose |Could not store|This picture)/.test(error.message);
      const reason = known ? error.message : 'Could not read the file.';
      finish(owner, id, undefined, { id, name, reason, retry: !known ? file : undefined });
    } finally {
      jobs.delete(id);
    }
  }
  return issues;
}


/** Copy only on explicit Send. Reuse an acknowledged filename if a later
 * document failed. A stale selection must never send an edited draft. */
export async function prepareDraftPdfs(owner: string, selection: DraftFile[], current: () => boolean) {
  function unchanged() {
    const { files } = draftFiles(owner);
    return current() && files.length === selection.length && selection.every((f, i) => f.id === files[i].id);
  }
  for (const file of selection) {
    if (file.kind !== 'pdf' || file.uploaded) continue;
    if (!file.source || !unchanged() || jobs.has(file.id)) return false;
    const controller = new AbortController();
    jobs.set(file.id, controller);
    finish(owner, file.id, { ...file, state: 'uploading' });
    const timer = setTimeout(() => controller.abort(), 60_000);
    try {
      const saved = await uploadChatFile(file.source, owner, fetch, controller.signal);
      finish(owner, file.id, { ...file, name: saved.name, uploaded: true });
    } catch {
      if (!draftFiles(owner).files.some(f => f.id === file.id)) return false;
      finish(owner, file.id, file);
      throw new Error('Couldn’t attach the PDF. Your draft is still here. Send again or remove the file.');
    } finally {
      clearTimeout(timer);
      jobs.delete(file.id);
    }
  }
  return unchanged();
}
