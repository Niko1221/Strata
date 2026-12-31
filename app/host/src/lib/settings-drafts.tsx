import { createContext, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Btn, Dialog } from '../components/ui';
import { guardRoute, parseLocation } from './router';
import { tr } from './i18n';

type Leave = () => void;
type Registry = {
  drafts: Map<symbol, 'edited' | 'saving'>;
  afterSave?: Leave;
  saveFailed?: boolean;
  confirm: (discard: Leave) => void;
  leave: (done: Leave) => void;
};
const Drafts = createContext<Registry | null>(null);
const Pane = createContext<Set<symbol> | null>(null);

/** Track only flags here. The draft itself (including any key) stays in its own editor. */
export function useSettingsDraft(dirty: boolean, pending = false, failed = false) {
  const host = useContext(Drafts),
    pane = useContext(Pane);
  useLayoutEffect(() => {
    if (!host) return;
    if (failed && host.afterSave) host.saveFailed = true;
    if (!dirty && !pending) return;
    const token = Symbol();
    pane?.add(token);
    host.drafts.set(token, pending ? 'saving' : 'edited');
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = true;
    };
    window.addEventListener('beforeunload', warn);
    return () => {
      window.removeEventListener('beforeunload', warn);
      host.drafts.delete(token);
      pane?.delete(token);
      // A pending editor may turn into a dirty editor in the same commit.
      // Let every layout effect finish before deciding whether it is safe to leave.
      if (pending && host.afterSave) queueMicrotask(() => host.afterSave?.());
    };
  }, [dirty, pending, failed, host, pane]);
  return (discard: Leave) => {
    if (pending) return;
    if (dirty && host) host.confirm(discard);
    else discard();
  };
}

/** Keep only changed or pending editors alive when switching tabs. */
export function SettingsDraftPane({ active, children }: { active: boolean; children: () => ReactNode }) {
  const drafts = useRef(new Set<symbol>());
  return <Pane.Provider value={drafts.current}>{active || drafts.current.size ? children() : null}</Pane.Provider>;
}

export function useSettingsClose() {
  const host = useContext(Drafts);
  return host?.leave ?? ((done: Leave) => done());
}

export function SettingsDraftBoundary({ children, guardHistory = false }: { children: ReactNode; guardHistory?: boolean | 'skills' | 'tasks' }) {
  const [prompt, setPrompt] = useState<{ discard?: Leave } | null>(null);
  const registry = useMemo<Registry>(() => {
    const drafts: Registry['drafts'] = new Map();
    const confirm = (discard: Leave) => setPrompt({ discard });
    const registry: Registry = {
      drafts,
      confirm,
      leave(done) {
        if (!drafts.size) done();
        else if ([...drafts.values()].includes('saving')) {
          registry.saveFailed = false;
          registry.afterSave = () => {
            if ([...drafts.values()].includes('saving')) return;
            registry.afterSave = undefined;
            setPrompt(null);
            if (!registry.saveFailed && !drafts.size) done();
          };
          setPrompt({});
        } else
          confirm(() => {
            drafts.clear();
            done();
          });
      },
    };
    return registry;
  }, []);
  useLayoutEffect(() => () => { registry.afterSave = undefined; }, [registry]);
  // The hash router would otherwise unmount the entire dialog before a Back confirmation.
  useEffect(() => {
    if (!guardHistory) return;
    return guardRoute((previous, next) => {
      if (!registry.drafts.size) return false;
      const destination = parseLocation(next.hash);
      if (guardHistory === 'tasks') {
        const from = parseLocation(previous.hash);
        if (destination.route === 'tasks' && destination.param === from.param &&
            destination.query.has('new') === from.query.has('new') &&
            destination.query.get('view') === from.query.get('view')) return false;
      } else if (guardHistory === 'skills' ? destination.route === 'skills' : destination.query.get('settings') === '1') return false;
      history.replaceState(history.state, '', previous.hash);
      registry.leave(() => {
        history.replaceState(history.state, '', next.hash);
        window.dispatchEvent(new HashChangeEvent('hashchange', { oldURL: previous.href, newURL: next.href }));
      });
      return true;
    });
  }, [guardHistory, registry]);

  const keep = () => {
    registry.afterSave = undefined;
    setPrompt(null);
  };
  return (
    <Drafts.Provider value={registry}>
      {children}
      <Dialog
        compact
        className="settings-editor"
        open={!!prompt}
        title={tr(prompt?.discard ? 'Discard unsaved changes?' : 'Saving changes…')}
        onClose={keep}
        actions={
          <>
            <Btn data-initial-focus onClick={keep}>
              {tr(prompt?.discard ? 'Keep editing' : 'Go back')}
            </Btn>
            {prompt?.discard && (
              <Btn
                variant="danger"
                onClick={() => {
                  keep();
                  prompt.discard?.();
                }}
              >
                {tr('Discard changes')}
              </Btn>
            )}
          </>
        }
      >
        <p>
          {tr(
            prompt?.discard
              ? 'Changes you haven’t saved will be lost.'
              : typeof guardHistory === 'string' ? 'Wait for saving to finish.' : 'Wait for saving to finish before closing Settings.',
          )}
        </p>
      </Dialog>
    </Drafts.Provider>
  );
}
