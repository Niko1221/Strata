import { useCallback, useEffect, useRef, useState } from 'react';
import { useApp } from '../../core/store';
import { initialSessions } from '../../core/demo';
import { clock, modelDisplayName, relative } from '../../core/format';
import {
  hostHealth,
  listChats,
  nativeState,
  readChat,
  saveChat,
  stopChat,
  streamChat,
  type ChatFrame,
} from '../../core/host';
import type { ChatMessage, ChatSession } from '../../core/types';
import { Badge } from '../../ui/Badge';
import { Button } from '../../ui/Button';
import { Icon } from '../../ui/Icon';
import { useTelemetry } from '../../core/telemetry';

function newId(prefix: string): string {
  const random = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  return `${prefix}-${random}`;
}

function blankSession(): ChatSession {
  const now = Date.now();
  return { id: newId('c'), title: 'New chat', updated: now, createdAt: now, messages: [], source: 'host' };
}

function parseTime(value: unknown, fallback = Date.now()): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string') {
    const parsed = Date.parse(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function fromHost(file: { rev: number; savedAt?: string; session: unknown }): ChatSession | null {
  const source = file.session as Record<string, unknown> | null;
  if (!source || typeof source.id !== 'string') return null;
  const rawMessages = Array.isArray(source.messages) ? source.messages : [];
  const messages: ChatMessage[] = rawMessages.flatMap((raw) => {
    if (!raw || typeof raw !== 'object') return [];
    const message = raw as Record<string, unknown>;
    const role = message.role === 'assistant' ? 'assistant' : message.role === 'user' ? 'user' : null;
    if (!role) return [];
    return [{
      id: typeof message.id === 'string' ? message.id : newId('m'),
      role,
      content: typeof message.content === 'string' ? message.content : '',
      at: parseTime(message.at),
      ...(typeof message.reasoning === 'string' ? { reasoning: message.reasoning } : {}),
      ...(Array.isArray(message.activity) ? { activity: message.activity.filter((x): x is string => typeof x === 'string') } : {}),
      ...(typeof message.error === 'string' ? { error: message.error } : {}),
      ...(typeof message.tokens === 'number' ? { tokens: message.tokens } : {}),
      ...(typeof message.tps === 'number' ? { tps: message.tps } : {}),
    }];
  });
  return {
    id: source.id,
    title: typeof source.title === 'string' && source.title.trim() ? source.title : 'New chat',
    updated: parseTime(source.updatedAt, parseTime(file.savedAt)),
    createdAt: parseTime(source.createdAt, parseTime(file.savedAt)),
    rev: file.rev,
    messages,
    source: 'host',
  };
}

function toHost(session: ChatSession): Record<string, unknown> {
  return {
    id: session.id,
    title: session.title,
    createdAt: new Date(session.createdAt ?? session.updated).toISOString(),
    updatedAt: new Date(session.updated).toISOString(),
    messages: session.messages.map(({ streaming: _streaming, ...message }) => message),
  };
}

function Message({ message, onCopy, copied }: { message: ChatMessage; onCopy: (message: ChatMessage) => void; copied: boolean }) {
  return (
    <article className={`message message--${message.role}`}>
      <div className="message__avatar" aria-hidden="true">
        {message.role === 'assistant' ? <img src="/brand/strats-mark-dark.svg" alt="" width={20} height={20} /> : <span>You</span>}
      </div>
      <div className="message__body">
        <div className="message__meta">
          <strong>{message.role === 'assistant' ? 'The Strats' : 'You'}</strong>
          <span>{clock(message.at)}</span>
          {message.streaming ? <Badge tone="accent" dot>writing</Badge> : null}
          {message.tokens ? <span>{message.tokens} tokens{message.tps ? ` · ${message.tps.toFixed(1)} tok/s` : ''}</span> : null}
        </div>
        {message.reasoning ? <details className="message__reasoning"><summary>Reasoning</summary><div>{message.reasoning}</div></details> : null}
        <div className="message__content">{message.content || (message.streaming ? '…' : '')}</div>
        {message.activity?.length ? <p className="message__activity">{message.activity[message.activity.length - 1]}</p> : null}
        {message.error ? <p className="message__error">{message.error}</p> : null}
        {!message.streaming && message.content ? (
          <button type="button" className="message__copy" onClick={() => onCopy(message)} aria-label="Copy message">
            <Icon name={copied ? 'check' : 'copy'} size={14} /> {copied ? 'Copied' : 'Copy'}
          </button>
        ) : null}
      </div>
    </article>
  );
}

export function ChatScreen() {
  const { toast } = useApp();
  const { telemetry } = useTelemetry();
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeId, setActiveId] = useState('');
  const [draft, setDraft] = useState('');
  const [streaming, setStreaming] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);
  const [hostLive, setHostLive] = useState(false);
  const [loading, setLoading] = useState(true);
  const thread = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const abort = useRef<AbortController | null>(null);
  const hostLiveRef = useRef(false);
  // Synchronous mirror of `sessions`: stream frames patch it immediately, so
  // the save in send()'s finally sees the final text/error, not a stale
  // render. (The saved copy of a failed turn used to lose its error.)
  const sessionsRef = useRef<ChatSession[]>([]);
  // Loading bar while the model loads or the first answer is on its way:
  // a stage label plus a percent that creeps from the stage's base until
  // the next stage (or the answer) takes over.
  const [wait, setWait] = useState<{ label: string; base: number; since: number } | null>(null);
  const [waitTick, setWaitTick] = useState(Date.now());
  const setStage = useCallback((label: string, base: number) => {
    setWait((current) => current && current.label === label ? current : { label, base, since: current?.since ?? Date.now() });
  }, []);
  const activeRef = useRef<ChatSession | undefined>(undefined);
  const active = sessions.find((session) => session.id === activeId) ?? sessions[0];
  activeRef.current = active;
  sessionsRef.current = sessions;

  useEffect(() => {
    if (!wait) return;
    const timer = window.setInterval(() => setWaitTick(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [wait !== null]);

  const patchSession = useCallback((sessionId: string, change: (session: ChatSession) => ChatSession) => {
    const next = sessionsRef.current.map((session) => session.id === sessionId ? change(session) : session);
    sessionsRef.current = next;
    setSessions(next);
  }, []);

  const updateMessage = useCallback((sessionId: string, messageId: string, patch: Partial<ChatMessage>) => {
    patchSession(sessionId, (session) => ({
      ...session,
      updated: Date.now(),
      messages: session.messages.map((message) => message.id === messageId ? { ...message, ...patch } : message),
    }));
  }, [patchSession]);

  const persist = useCallback(async (session: ChatSession) => {
    if (!hostLiveRef.current) return;
    try {
      const saved = await saveChat(session.id, toHost(session), session.rev);
      setSessions((current) => current.map((item) => item.id === session.id ? { ...item, rev: saved.rev } : item));
    } catch (error) {
      toast(error instanceof Error ? error.message : 'The chat could not be saved.', 'warn');
    }
  }, [toast]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const health = await hostHealth();
      if (cancelled) return;
      if (!health) {
        setHostLive(false);
        hostLiveRef.current = false;
        const demo = initialSessions();
        setSessions(demo);
        setActiveId(demo[0]?.id ?? '');
        setLoading(false);
        return;
      }
      setHostLive(true);
      hostLiveRef.current = true;
      try {
        const metas = (await listChats()).slice(0, 30);
        const loaded = (await Promise.all(metas.map(async (meta) => {
          try {
            const file = await readChat(meta.id);
            return file ? fromHost(file) : null;
          } catch {
            return null;
          }
        }))).filter((session): session is ChatSession => session !== null);
        if (cancelled) return;
        if (loaded.length) {
          setSessions(loaded);
          setActiveId(loaded[0].id);
        } else {
          const session = blankSession();
          setSessions([session]);
          setActiveId(session.id);
        }
      } catch {
        if (!cancelled) {
          setHostLive(false);
          hostLiveRef.current = false;
          const demo = initialSessions();
          setSessions(demo);
          setActiveId(demo[0]?.id ?? '');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    const node = thread.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [active?.messages, streaming]);

  // No abort-on-unmount: leaving Chat mid-answer used to kill the turn
  // silently (empty assistant bubble, nothing saved). The stream keeps
  // running and saves when it lands; the Stop button ends a turn on purpose.

  const stop = () => {
    const session = activeRef.current;
    abort.current?.abort();
    abort.current = null;
    if (streaming) {
      const owner = sessions.find((item) => item.messages.some((message) => message.id === streaming));
      if (owner) updateMessage(owner.id, streaming, { streaming: false });
    }
    if (session) void stopChat(session.id);
    setStreaming(null);
  };

  const send = async () => {
    const text = draft.trim();
    if (!text || streaming) return;
    const session = active ?? blankSession();
    if (!active) {
      setSessions((current) => [session, ...current]);
      setActiveId(session.id);
    }
    const now = Date.now();
    const userMessage: ChatMessage = { id: newId('m'), role: 'user', content: text, at: now };
    const assistantId = newId('m');
    const assistantMessage: ChatMessage = { id: assistantId, role: 'assistant', content: '', at: now + 1, streaming: true };
    const history = session.messages
      .filter((message) => (message.role === 'user' || message.role === 'assistant') && message.content.trim())
      .slice(-40)
      .map((message) => ({ role: message.role, content: message.content }));
    const nextSession: ChatSession = {
      ...session,
      title: session.messages.length ? session.title : text.slice(0, 48),
      updated: now,
      messages: [...session.messages, userMessage, assistantMessage],
    };
    setSessions((current) => current.some((item) => item.id === session.id)
      ? current.map((item) => item.id === session.id ? nextSession : item)
      : [nextSession, ...current]);
    setActiveId(session.id);
    setDraft('');
    setStreaming(assistantId);
    if (input.current) input.current.style.height = 'auto';

    const controller = new AbortController();
    abort.current = controller;
    setWait({ label: 'Starting…', base: 8, since: Date.now() });
    try {
      // The health check that decides demo-vs-host runs once at mount and
      // can latch "offline" if the host was busy then. Retry once here so a
      // loaded model is never missed because of that first race.
      if (!hostLiveRef.current) {
        const health = await hostHealth();
        if (health) {
          hostLiveRef.current = true;
          setHostLive(true);
        }
      }
      let nativeModelId: string | undefined;
      if (hostLiveRef.current) {
        // Wait for a ready instance instead of firing a turn at a model
        // that is still loading (or not loaded at all): the idle-looking
        // failure this replaces read as "chat is broken" in the app.
        const readyInstance = (native: Awaited<ReturnType<typeof nativeState>>) =>
          native?.instances?.find((instance) => instance.status === 'ready' && instance.id === native.defaultId)
          ?? native?.instances?.find((instance) => instance.status === 'ready');
        let native = await nativeState();
        let ready = readyInstance(native);
        if (!ready) {
          const loadingInstance = native?.instances?.find((instance) => instance.status === 'loading');
          const runningJob = [...(native?.jobs ?? [])].reverse().find((job) => job.kind === 'load' && job.state === 'running');
          if (loadingInstance || runningJob) {
            setStage(`Loading ${loadingInstance?.label ?? runningJob?.model ?? 'the model'}…`, 30);
            const deadline = Date.now() + 120_000;
            while (!ready && Date.now() < deadline && !controller.signal.aborted) {
              await new Promise((resolve) => window.setTimeout(resolve, 2000));
              native = await nativeState();
              ready = readyInstance(native);
            }
          }
        }
        if (!ready) {
          const failedJob = [...(native?.jobs ?? [])].reverse().find((job) => job.kind === 'load' && job.state === 'error');
          const message = failedJob
            ? `The model could not be loaded: ${failedJob.error ?? failedJob.summary ?? 'the load failed'}. You can retry from Models.`
            : 'No model is loaded yet. Load one in Models (or with the strata CLI), then send again.';
          updateMessage(session.id, assistantId, { streaming: false, error: message });
          toast(message, 'danger');
          return;
        }
        nativeModelId = ready.id;
      }
      await streamChat({ sessionId: session.id, message: text, history, nativeModelId, thinking: 'Medium' }, (frame: ChatFrame) => {
        const type = String(frame.type ?? '');
        if (type === 'queued') {
          setStage('Queued…', 10);
        } else if (type === 'start') {
          const model = typeof frame.model === 'string' && frame.model ? frame.model : 'the model';
          setStage(`Starting ${model}…`, 18);
        } else if (type === 'delta') {
          const addition = String(frame.text ?? '');
          if (addition) {
            setStage('Writing the answer…', 80);
            patchSession(session.id, (current) => ({
            ...current,
            messages: current.messages.map((message) => message.id === assistantId ? { ...message, content: message.content + addition } : message),
          }));
          }
        } else if (type === 'reasoning') {
          const addition = String(frame.text ?? '');
          if (addition) patchSession(session.id, (current) => ({
            ...current,
            messages: current.messages.map((message) => message.id === assistantId ? { ...message, reasoning: (message.reasoning ?? '') + addition } : message),
          }));
        } else if (type === 'status') {
          const text = String(frame.text ?? '').trim();
          const phase = String(frame.phase ?? frame.code ?? '');
          if (phase.includes('reading')) setStage('Reading your message…', 34);
          else if (phase.includes('thinking') || phase.includes('reason')) setStage(text || 'Thinking…', 55);
          else if (text) setStage(text, 68);
          if (text) updateMessage(session.id, assistantId, { activity: [...(activeRef.current?.messages.find((message) => message.id === assistantId)?.activity ?? []), text].slice(-12) });
        } else if (type === 'stats') {
          updateMessage(session.id, assistantId, {
            ...(typeof frame.tokensOut === 'number' ? { tokens: frame.tokensOut } : {}),
            ...(typeof frame.tps === 'number' ? { tps: frame.tps } : {}),
          });
        } else if (type === 'error') {
          const message = String(frame.message ?? 'The host could not answer.');
          updateMessage(session.id, assistantId, { streaming: false, error: message });
          setStreaming(null);
        } else if (type === 'done') {
          updateMessage(session.id, assistantId, {
            streaming: false,
            ...(typeof frame.tokensOut === 'number' ? { tokens: frame.tokensOut } : {}),
            ...(typeof frame.tps === 'number' ? { tps: frame.tps } : {}),
          });
          setStreaming(null);
        }
      }, controller.signal);
    } catch (error) {
      if ((error as Error).name !== 'AbortError') {
        updateMessage(session.id, assistantId, {
          streaming: false,
          error: error instanceof Error ? error.message : 'The host could not answer.',
        });
        toast(error instanceof Error ? error.message : 'The host could not answer.', 'danger');
      } else {
        updateMessage(session.id, assistantId, { streaming: false });
      }
    } finally {
      abort.current = null;
      setStreaming(null);
      setWait(null);
      const saved = sessionsRef.current.find((item) => item.id === session.id) ?? nextSession;
      if (saved) void persist(saved);
    }
  };

  const newChat = () => {
    stop();
    const session = blankSession();
    setSessions((current) => [session, ...current]);
    setActiveId(session.id);
    setDraft('');
    void persist(session);
    window.setTimeout(() => input.current?.focus(), 50);
  };

  const copy = async (message: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(message.id);
      window.setTimeout(() => setCopied(null), 1400);
    } catch {
      toast('The clipboard is not available in this window.', 'warn');
    }
  };

  const suggestions = ['What is the thermal guard doing?', 'How fast is Qwen4 right now?', 'Explain the expert arena', 'Why does the Air throttle?'];
  const modelName = telemetry.model && telemetry.model !== 'No model loaded' ? modelDisplayName(telemetry.model) : 'No model loaded';

  return (
    <div className="screen chat">
      <aside className="chat__sessions" aria-label="Conversations">
        <div className="chat__sessions-head">
          <span className="eyebrow">Conversations</span>
          <Button variant="primary" size="sm" icon="plus" onClick={newChat}>New</Button>
        </div>
        <div className="chat__session-list">
          {sessions.map((session) => (
            <button key={session.id} type="button" className={`session ${session.id === active?.id ? 'is-active' : ''}`.trim()} onClick={() => setActiveId(session.id)}>
              <span className="session__title">{session.title}</span>
              <span className="session__meta">{session.messages.length} messages · {relative(session.updated)}</span>
            </button>
          ))}
          {loading ? <p className="session-loading">Loading conversations…</p> : null}
        </div>
        <div className="chat__sessions-foot">
          <Badge tone={hostLive ? 'accent' : 'muted'} dot>{hostLive ? 'host conversations' : 'demo conversation'}</Badge>
          <p>{hostLive ? 'Saved by the App Host, the same chats the rest of Strata uses.' : 'The host is offline, so this conversation is local demo data.'}</p>
        </div>
      </aside>

      <section className="chat__main" aria-label="Conversation">
        <div className="chat__head">
          <div>
            <span className="eyebrow">Chat</span>
            <h1>{active?.title ?? 'New chat'}</h1>
          </div>
          <div className="chat__head-actions">
            <Badge tone={modelName === 'No model loaded' ? 'warn' : 'accent'} dot>{modelName}</Badge>
            <Button variant="secondary" size="sm" icon="plus" onClick={newChat}>New chat</Button>
          </div>
        </div>

        {wait ? (() => {
          const elapsed = Math.max(0, Math.floor((waitTick - wait.since) / 1000));
          const pct = Math.min(92, wait.base + elapsed * 0.5);
          return (
            <div className="chat-progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)} aria-label={wait.label}>
              <div className="chat-progress__track"><div className="chat-progress__fill" style={{ width: `${pct}%` }} /></div>
              <span className="chat-progress__label">{wait.label} · {elapsed}s</span>
            </div>
          );
        })() : null}

        <div className="chat__mobile-sessions">
          <select className="select" value={active?.id ?? ''} aria-label="Conversation" onChange={(event) => setActiveId(event.target.value)}>
            {sessions.map((session) => <option key={session.id} value={session.id}>{session.title}</option>)}
          </select>
        </div>

        <div className="chat__thread" ref={thread} aria-live="polite">
          {active?.messages.length ? active.messages.map((message) => (
            <Message key={message.id} message={message} onCopy={copy} copied={copied === message.id} />
          )) : (
            <div className="chat__empty">
              <span className="chat__empty-mark"><Icon name="sparkles" size={28} /></span>
              <h2>Ask the model anything.</h2>
              <p>{hostLive ? 'The conversation is saved by the App Host. Load a model in Models or with the CLI before sending.' : 'The host is offline, so the shell is in demo mode. Start Strata and this screen uses the real model.'}</p>
              <div className="chat__suggestions">
                {suggestions.map((suggestion) => (
                  <button key={suggestion} type="button" className="suggestion" onClick={() => { setDraft(suggestion); input.current?.focus(); }}>{suggestion}</button>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="composer">
          <div className="composer__box">
            <textarea
              ref={input}
              value={draft}
              rows={1}
              placeholder={hostLive ? 'Message the loaded model…' : 'Message the model (demo host offline)…'}
              aria-label="Message"
              onChange={(event) => {
                setDraft(event.target.value);
                const node = event.currentTarget;
                node.style.height = 'auto';
                node.style.height = `${Math.min(180, node.scrollHeight)}px`;
              }}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault();
                  void send();
                }
              }}
            />
            <div className="composer__bar">
              <div className="composer__tools">
                <button type="button" className="icon-btn" aria-label="Attach a file" title="Attachments are not wired yet" disabled><Icon name="plus" size={17} /></button>
                <span className="composer__model"><Icon name="chip" size={14} /> {modelName}</span>
              </div>
              {streaming ? (
                <Button variant="secondary" size="sm" icon="stop" onClick={stop}>Stop</Button>
              ) : (
                <Button variant="primary" size="sm" icon="send" disabled={!draft.trim()} onClick={() => void send()}>Send</Button>
              )}
            </div>
          </div>
          <p className="composer__hint">{hostLive ? 'Enter to send · Shift+Enter for a new line' : 'Demo mode · start the host to use the real model'}</p>
        </div>
      </section>
    </div>
  );
}
