import { useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../lib/client';
import { tr } from '../lib/i18n';
import { MEMORY_DOCUMENT_NAMES, MEMORY_DOCUMENT_BYTES, memoryDocumentName, documentBytes, readMemoryDocument, type MemoryDocument, type MemoryDocumentName } from '../lib/memory-documents';
import { NATIVE_DROP_EVENT, dragHasFiles, fetchDropped, readDroppedRefs, nativeDropPosition } from '../lib/native-drop';
import { Btn, Dialog } from './ui';
import './MemoryDocuments.css';

type Editor = { document: MemoryDocument | null; draft: string; busy: boolean; loading: boolean; imported: boolean; conflict: boolean; error: string; notice: string };
const emptyEditor = (): Editor => ({ document: null, draft: '', busy: false, loading: true, imported: false, conflict: false, error: '', notice: '' });
const initial = (): Record<MemoryDocumentName, Editor> => ({ 'SOUL.md': emptyEditor(), 'MEMORY.md': emptyEditor() });
const endpoint = (name: MemoryDocumentName) => `/api/memory/documents/${name}`;
const dirty = (editor: Editor) => !!editor.document && (editor.draft !== editor.document.content || editor.imported);

/** Dedicated Strata profile documents. Imports and edits remain drafts until Save. */
export function MemoryDocuments({ active = true }: { active?: boolean }) {
  const [editors, setEditors] = useState(initial);
  const current = useRef(editors); current.current = editors;
  const [importing, setImporting] = useState(false);
  const importingNow = useRef(false);
  const visible = useRef(active); visible.current = active;
  const [importError, setImportError] = useState('');
  const [over, setOver] = useState(false);
  const [confirm, setConfirm] = useState<{ kind: 'delete' | 'reload'; name: MemoryDocumentName } | null>(null);
  const confirming = useRef(confirm); confirming.current = confirm;
  const panel = useRef<HTMLElement>(null), picker = useRef<HTMLInputElement>(null);
  const patch = (name: MemoryDocumentName, value: Partial<Editor>) => setEditors(previous => ({ ...previous, [name]: { ...previous[name], ...value } }));
  const accept = (name: MemoryDocumentName, document: MemoryDocument, notice = '') => patch(name, { document, draft: document.content, loading: false, busy: false, imported: false, conflict: false, error: '', notice });

  async function load(name: MemoryDocumentName, signal?: AbortSignal) {
    patch(name, { loading: true, error: '', notice: '' });
    try { const document = await api.get<MemoryDocument>(endpoint(name), signal); if (!signal?.aborted) accept(name, document); }
    catch (error) { if (!signal?.aborted) patch(name, { loading: false, error: error instanceof Error ? error.message : 'Could not load this file.' }); }
  }
  useEffect(() => {
    const controller = new AbortController();
    for (const name of MEMORY_DOCUMENT_NAMES) void load(name, controller.signal);
    return () => controller.abort();
  }, []);
  useEffect(() => {
    const guard = (event: BeforeUnloadEvent) => { if (Object.values(current.current).some(dirty)) { event.preventDefault(); event.returnValue = ''; } };
    window.addEventListener('beforeunload', guard);
    return () => window.removeEventListener('beforeunload', guard);
  }, []);

  async function importFiles(files: File[]) {
    if (importingNow.current || confirming.current) return;
    importingNow.current = true;
    setImporting(true); setImportError('');
    try {
      const groups = new Map<MemoryDocumentName, File[]>();
      const problems: string[] = [];
      for (const file of files) {
        const name = memoryDocumentName(file.name);
        if (!name) { problems.push(tr('Choose files named SOUL.md or MEMORY.md.')); continue; }
        groups.set(name, [...(groups.get(name) ?? []), file]);
      }
      if (!files.length) problems.push(tr('Choose files named SOUL.md or MEMORY.md.'));
      for (const [name, selected] of groups) {
        if (selected.length !== 1) { problems.push(tr('Choose only one file for {0}.', [name])); continue; }
        const editor = current.current[name];
        if (!editor.document || editor.loading || editor.busy) { problems.push(tr('Load {0} before importing it.', [name])); continue; }
        if (dirty(editor)) { problems.push(tr('{0} already has an unsaved draft. Save or reload it before importing.', [name])); continue; }
        try {
          const draft = await readMemoryDocument(selected[0]);
          patch(name, { draft, imported: true, error: '', notice: 'File imported as a draft. Save to apply it.' });
        } catch (error) { problems.push(tr(error instanceof Error ? error.message : 'Could not import this file.')); }
      }
      setImportError([...new Set(problems)].join(' '));
    } finally { importingNow.current = false; setImporting(false); }
  }
  const receive = useRef(importFiles); receive.current = importFiles;
  useEffect(() => {
    // Capture before the conversation's global native listener. A Settings drop never becomes a chat attachment.
    const drop = (event: Event) => {
      if (!visible.current) return;
      const detail = (event as CustomEvent).detail;
      event.preventDefault(); event.stopImmediatePropagation(); setOver(false);
      const point = nativeDropPosition(detail);
      if (point && !panel.current?.contains(document.elementFromPoint(point.x, point.y))) return;
      if (confirming.current) return;
      const refs = readDroppedRefs(detail);
      void fetchDropped(refs).then(files => receive.current(files));
    };
    window.addEventListener(NATIVE_DROP_EVENT, drop, true);
    return () => window.removeEventListener(NATIVE_DROP_EVENT, drop, true);
  }, []);

  async function save(name: MemoryDocumentName) {
    const editor = current.current[name];
    if (!editor.document || editor.busy || editor.loading || documentBytes(editor.draft) > MEMORY_DOCUMENT_BYTES) return;
    patch(name, { busy: true, error: '', notice: '' });
    try { accept(name, await api.put<MemoryDocument>(endpoint(name), { content: editor.draft, revision: editor.document.revision }), 'File saved.'); }
    catch (error) {
      const conflict = error instanceof ApiError && error.status === 409;
      patch(name, { busy: false, conflict, error: conflict ? 'This file changed on disk. Your draft is kept. Reload the current file before saving again.' : error instanceof Error ? error.message : 'Could not save this file.' });
    }
  }
  async function remove(name: MemoryDocumentName) {
    const editor = current.current[name];
    if (!editor.document?.revision || editor.busy) return;
    patch(name, { busy: true, error: '', notice: '' });
    try { accept(name, await api.del<MemoryDocument>(endpoint(name), { revision: editor.document.revision }), 'File deleted.'); }
    catch (error) {
      const conflict = error instanceof ApiError && error.status === 409;
      patch(name, { busy: false, conflict, error: conflict ? 'This file changed on disk. Nothing was deleted. Reload the current file first.' : error instanceof Error ? error.message : 'Could not delete this file.' });
    } finally { setConfirm(null); }
  }

  return <section ref={panel} className="memory-documents" aria-labelledby="memory-documents-title" data-dropping={over || undefined}
    onDragEnter={event => { if (dragHasFiles(event.dataTransfer.types)) { event.preventDefault(); event.stopPropagation(); setOver(true); } }}
    onDragOver={event => { if (dragHasFiles(event.dataTransfer.types)) { event.preventDefault(); event.stopPropagation(); event.dataTransfer.dropEffect = 'copy'; } }}
    onDragLeave={event => { if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setOver(false); }}
    onDrop={event => { event.preventDefault(); event.stopPropagation(); setOver(false); void importFiles(Array.from(event.dataTransfer.files)); }}>
    <header className="memory-documents__intro"><h2 className="h3" id="memory-documents-title">{tr('Memory documents')}</h2>
      <p className="small muted">{tr('Saved in this Strata profile for local chats and agents. The first 4,000 characters of each file are used.')}</p>
      <p className="small muted">{tr('Drop SOUL.md and MEMORY.md here, or choose files. Imports stay as drafts until you save.')}</p>
      <input ref={picker} type="file" multiple accept=".md,text/markdown,text/plain" tabIndex={-1} className="memory-documents__picker" aria-label={tr('Choose SOUL.md and MEMORY.md files')}
        onChange={event => { const files = Array.from(event.target.files ?? []); event.target.value = ''; void importFiles(files); }} />
      <Btn size="sm" variant="secondary" disabled={importing} onClick={() => picker.current?.click()}>{tr(importing ? 'Importing…' : 'Choose files')}</Btn>
      {importError ? <p className="inline-error small" role="alert">{importError}</p> : null}
    </header>
    <div className="memory-documents__grid">{MEMORY_DOCUMENT_NAMES.map(name => {
      const editor = editors[name], bytes = documentBytes(editor.draft), changed = dirty(editor);
      const locked = editor.busy || editor.loading || importing;
      return <article key={name} className="st-card memory-document" aria-labelledby={`memory-document-${name}`} aria-busy={locked}>
        <div className="memory-document__heading"><h3 id={`memory-document-${name}`}>{name}</h3><span className="xs muted">{tr(editor.loading ? 'Loading…' : changed ? 'Unsaved draft' : editor.document?.exists ? 'Saved file' : 'No saved file')}</span></div>
        <p className="small muted">{tr(name === 'SOUL.md' ? 'Persona and reply style' : 'Saved reference notes')}</p>
        <label className="sr-only" htmlFor={`memory-document-editor-${name}`}>{tr('{0} contents', [name])}</label>
        <textarea id={`memory-document-editor-${name}`} className="st-input memory-document__editor" value={editor.draft} disabled={locked || !editor.document}
          spellCheck={false} aria-describedby={`memory-document-status-${name}`} placeholder={tr('Write Markdown here…')}
          onChange={event => patch(name, { draft: event.target.value, imported: false, notice: '' })}/>
        <div className="memory-document__status" id={`memory-document-status-${name}`} aria-live="polite">
          <span className={bytes > MEMORY_DOCUMENT_BYTES ? 'inline-error xs' : 'xs muted'}>{tr('{0} / 65,536 bytes', [bytes])}</span>
          {editor.error ? <p className="inline-error small" role="alert">{tr(editor.error)}</p> : editor.notice ? <p className="small" role="status">{tr(editor.notice)}</p> : null}
        </div>
        <div className="memory-document__actions">
          <Btn size="sm" variant="primary" disabled={locked || !editor.document || (!changed && editor.document.exists) || editor.conflict || bytes > MEMORY_DOCUMENT_BYTES} onClick={() => void save(name)}>{tr(editor.busy ? 'Saving…' : editor.document?.exists ? 'Save' : 'Create file')}</Btn>
          <Btn size="sm" variant="secondary" disabled={locked} onClick={() => changed ? setConfirm({ kind: 'reload', name }) : void load(name)}>{tr(editor.conflict ? 'Reload current file' : 'Reload')}</Btn>
          <Btn size="sm" variant="ghost" disabled={locked || !editor.document?.exists} onClick={() => setConfirm({ kind: 'delete', name })}>{tr('Delete')}</Btn>
        </div>
      </article>;
    })}</div>
    <Dialog open={!!confirm} compact title={confirm ? tr(confirm.kind === 'delete' ? 'Delete {0}?' : 'Discard the draft for {0}?', [confirm.name]) : ''} onClose={() => setConfirm(null)} actions={confirm ? <>
      <Btn onClick={() => setConfirm(null)} disabled={editors[confirm.name].busy}>{tr('Cancel')}</Btn>
      <Btn variant="primary" disabled={editors[confirm.name].busy} onClick={() => { if (confirm.kind === 'delete') void remove(confirm.name); else { void load(confirm.name); setConfirm(null); } }}>{tr(confirm.kind === 'delete' ? 'Delete file' : 'Discard draft and reload')}</Btn>
    </> : null}>
      <p>{tr(confirm?.kind === 'delete' ? 'This removes the saved Strata document and discards its draft. Your original imported file is kept.' : 'Your unsaved changes will be replaced by the current saved file.')}</p>
    </Dialog>
  </section>;
}
