/** The card that asks the person to approve or deny one action of the assistant, and the dock that keeps it in view. */
import { useEffect, useMemo, useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, Icon } from './ui';
import { askQuestion, askSub, askIcon } from '../lib/ask';
import { pushToast, resolveTool, useStore } from '../lib/store';
import { answerGoal, useGoal, type GoalAsk } from '../lib/goal';
import { plainFailureText } from '../lib/plain-errors';
import { loadFolder, useEffectiveFolder } from '../lib/chat-folder';
import { approvalChange, approvalDetail, pendingApprovals } from '../lib/approvals';
import { QuestionCard } from './QuestionCard';
import type { AgentAsk } from '../lib/agent-ask';
import type { ToolCall } from '../lib/types';

const NO_ASKS: AgentAsk[] = [];
export const SCOPE: Record<ToolCall['scope'], {
    label: string;
    tone: 'plain' | 'info' | 'warn';
}> = {
    read: { label: 'Reads', tone: 'plain' },
    write: { label: 'Writes', tone: 'warn' },
    shell: { label: 'Runs a command', tone: 'warn' },
    connected: { label: 'Connected tool', tone: 'info' },
};

/** What a yes for all these goals allows, in words. */
export const RIGHT = { edits: 'For these goals: files in this folder change without asking.', check: 'For these goals: exactly this check runs without asking. It can change no file then.' };
/** The one place the Approve and Deny buttons live. Chat shows it in the dock above the box, not in the middle of a long reply (#4725). */
export function ApprovalCard({ messageId, tool: t, sessionId, workspace: chatFolder, onDecision }: {
    onDecision?: () => void;
    sessionId?: string;
    workspace?: string;
    messageId: string;
    tool: ToolCall;
}) {
    const scope = SCOPE[t.scope], workspace = t.folder ?? chatFolder;      // a goal stays in the folder in which it began
    const highRisk = t.scope === 'shell' || t.ask?.id === 'delete' || t.ask?.id === 'run-program' || t.ask?.id === 'run-script' || t.ask?.id === 'run-steps' || t.ask?.id === 'install';
    const change = useMemo(() => approvalChange(t), [t]);
    const question = change?.single ? tr('Allow this edit to {0}?', [t.target!]) : t.ask ? askQuestion(t.ask)
      : t.scope === 'write' && t.target ? tr('Allow changes to {0}?', [t.target])
      : tr(t.verb ?? t.name);
    const reason = t.ask ? askSub(t.ask) : tr(t.effect);
    const context = [workspace, reason || tr(scope.label)].filter(Boolean).join(' · ');
    const details = change?.full ?? approvalDetail(t);
    const blocked = !!t.live && !workspace;
    return <section className="askcard chat-approval" data-state={t.state} data-risk={highRisk ? 'high' : undefined} data-right={t.right} aria-label={question}>
      <div className="askcard__top">
        <span className="askcard__icon"><Icon name={t.ask ? askIcon(t.ask) : t.scope === 'shell' ? 'bolt' : t.scope === 'write' ? 'pencil' : 'tool'} size={17}/></span>
        <div className="askcard__text">
          <p className="askcard__q" role="status">{question}</p>
          {context && <p className="askcard__why" title={context}>{context}</p>}
          {t.note && <p className="askcard__why">{tr(t.note)}</p>}
          {t.right && <p className="askcard__why">{tr(RIGHT[t.right])}</p>}
          {blocked && <button className="askcard__retry" type="button" onClick={() => sessionId && void loadFolder(sessionId)}>{tr('Check folder again')}</button>}
        </div>
      </div>
      {t.result ? <p className="small">{t.state === 'error' ? tr(t.result) : t.result}</p> : null}
      {change?.excerpt && <div className="askcard__changes" aria-hidden="true">
        {change.excerpt.map((line,i) => <code key={i}>{line}</code>)}
      </div>}
      {(details || change) && <details className="askcard__details" onKeyDown={e => {
        if (e.key === 'Escape' && e.currentTarget.open) {
          e.preventDefault(); e.stopPropagation(); e.currentTarget.open = false;
          e.currentTarget.querySelector('summary')?.focus();
        }
      }}><summary><Icon name="chevron" size={12}/>{tr(change ? !change.excerpt ? 'Comparison unavailable' : change.partial ? 'Partial preview · Review changes' : 'Review changes' : 'Details')}</summary>
          {details && <pre tabIndex={0}>{details}</pre>} </details>}
      <div className="askcard__acts">
        <Btn size="sm" onClick={() => { void resolveTool(messageId, t.id, false, sessionId, t, workspace); onDecision?.(); }}>{tr("Deny")}</Btn>
        {t.right && <Btn size="sm" disabled={blocked} title={tr(RIGHT[t.right])} onClick={() => { void resolveTool(messageId, t.id, true, sessionId, t, workspace, true); onDecision?.(); }}>{tr('Allow for these goals')}</Btn>}
        {t.scope === 'write' && !t.right && <Btn size="sm" disabled={blocked} title={tr('Allow file writes and edits in this chat folder without asking again. Shell commands still ask.')} onClick={() => { void resolveTool(messageId, t.id, true, sessionId, t, workspace, false, true); onDecision?.(); }}>{tr('Allow edits in this chat')}</Btn>}
        <Btn variant="primary" size="sm" disabled={blocked} onClick={() => { void resolveTool(messageId, t.id, true, sessionId, t, workspace); onDecision?.(); }}>{change?.single ? tr('Allow this edit') : t.scope === 'shell' ? tr('Allow command') : tr("Approve")}</Btn>
      </div>
    </section>;
}

/** Answers that are not sent yet, by question: the page and the dock are closed and opened. */
const typed = new Map<string, string>();
/** A question of a goal that nobody answered in time. The goal was set aside; an answer starts it again. */
export function GoalAskCard({ chatId, ask }: { chatId: string; ask: GoalAsk }) {
    const [text, setText] = useState(typed.get(ask.id) ?? ''), [busy, setBusy] = useState(false), ready = !busy && (ask.call || !!text.trim());
    const say = async (yes: boolean, goals = false) => {
        setBusy(true);
        try { await answerGoal(chatId, ask.id, { yes, ...(goals ? { goals } : {}), ...(ask.call ? {} : { text: text.trim() }) }); typed.delete(ask.id); }
        catch (e) { pushToast('error', tr('That answer was not delivered'), plainFailureText(e instanceof Error ? e.message : String(e)).message); setBusy(false); }
    };
    return <section className="askcard chat-approval" data-right={ask.right ?? undefined} aria-label={tr('Goal {0} waits for your answer', [ask.seq])}>
      <div className="askcard__top">
        <span className="askcard__icon"><Icon name="chat" size={17}/></span>
        <div className="askcard__text">
          <p className="askcard__q">{tr('Goal {0} waits for your answer', [ask.seq])}</p>
          <p className="askcard__why"><bdi>{ask.text}</bdi></p>
          {ask.right && <p className="askcard__why">{tr(RIGHT[ask.right])}</p>}
        </div>
      </div>
      {ask.detail && <details className="askcard__details"><summary><Icon name="chevron" size={12}/>{tr('Details')}</summary><pre tabIndex={0}>{ask.detail}</pre></details>}
      {!ask.call && <input className="st-input askq__own" aria-label={tr('Type your own answer')} placeholder={tr('Type your own answer')} value={text} disabled={busy} onChange={e => { typed.set(ask.id, e.target.value); setText(e.target.value); }}/>}
      <div className="askcard__acts">
        <Btn size="sm" disabled={busy} onClick={() => void say(false)}>{tr(ask.call ? 'Deny' : 'Skip')}</Btn>
        {ask.right && <Btn size="sm" disabled={busy} title={tr(RIGHT[ask.right])} onClick={() => void say(true, true)}>{tr('Allow for these goals')}</Btn>}
        <Btn variant="primary" size="sm" disabled={!ready} onClick={() => void say(true)}>{tr(ask.call ? 'Approve' : 'Send answer')}</Btn>
      </div>
    </section>;
}

/**
 * Keeps an approval where the person is looking. A reply can run to many screens; the card used to sit above its text, so a
 * person reading the end of it never saw that the assistant had stopped to ask. The dock sits directly above the message box and
 * does not scroll with the conversation. Where the card was, the conversation says that it is waiting.
 */
export function ApprovalDock({ sessionId, onDecision }: {
    onDecision?: () => void;
    sessionId: string | undefined;
}) {
    const session = useStore(s => s.sessions.find(x => x.id === sessionId));
    const items = useMemo(() => pendingApprovals(session), [session]);
    const asks = useStore(s => (sessionId ? s.agentAsks[sessionId] : undefined)) ?? NO_ASKS;
    const waits = useGoal(sessionId, false)?.asks ?? [];
    const requestId = session?.messages.at(-1)?.requestId ?? session?.messages.at(-1)?.id;
    const workspace = useEffectiveFolder(sessionId);
    useEffect(() => {
        if (sessionId && items.length) void loadFolder(sessionId);
    }, [sessionId, items.length]);
    if (!items.length && !asks.length && !waits.length)
        return null;
    return <section className="approvaldock" role="group" aria-label={tr("Waiting for your answer")} data-count={items.length + asks.length + waits.length}>
      {asks.map(a => <QuestionCard key={JSON.stringify([sessionId, requestId, a.callId])} sessionId={sessionId!} ask={a}/>)}
      {items.map(({ messageId, tool }) => <ApprovalCard onDecision={onDecision} key={JSON.stringify([sessionId, messageId, tool.id])} sessionId={sessionId} workspace={tool.live ? workspace : workspace ?? session?.workspace} messageId={messageId} tool={tool}/>)}
      {waits.map(a => <GoalAskCard key={a.id} chatId={sessionId!} ask={a}/>)}
    </section>;
}
