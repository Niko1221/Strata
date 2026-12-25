/** The Discord bridge settings, shown on the Serving screen. Lets the person paste a bot token,
 *  pick who may talk to the bot, and start or stop it. The bot token is never read back: the host
 *  only reports whether one is set and a masked hint. */
import { useState } from 'react';
import { tr } from '../lib/i18n';
import { Btn, Dialog, ErrorNotice, Icon, Seg } from './ui';
import { CopyBtn } from './CopyBtn';
import { saveDiscord, startDiscord, stopDiscord, lookupDiscordUsernames, useStore } from '../lib/store';

type AccessMode = 'allowlist' | 'open';

export function DiscordSettings() {
    const discord = useStore(s => s.discord);
    const [open, setOpen] = useState(false);
    const [pending, setPending] = useState(false);
    const [error, setError] = useState('');
    const [showToken, setShowToken] = useState(false);
    const [enabled, setEnabled] = useState(false);
    const [botToken, setBotToken] = useState('');
    const [applicationId, setApplicationId] = useState('');
    const [guildId, setGuildId] = useState('');
    const [accessMode, setAccessMode] = useState<AccessMode>('allowlist');
    const [allowedUsers, setAllowedUsers] = useState<string[]>([]);
    const [usernames, setUsernames] = useState<Record<string, string>>({});
    const [newUserId, setNewUserId] = useState('');
    const [webhookUrl, setWebhookUrl] = useState('');
    const [showWebhook, setShowWebhook] = useState(false);
    const [systemPrompt, setSystemPrompt] = useState('');

    if (!discord) return null;
    const cfg = discord.config;
    const status = discord.status;
    const inviteUrl = cfg.applicationId
        ? `https://discord.com/oauth2/authorize?client_id=${cfg.applicationId}&scope=bot%20applications.commands&permissions=3072`
        : null;

    function openDialog() {
        setEnabled(cfg.enabled);
        setBotToken('');
        setShowToken(false);
        setApplicationId(cfg.applicationId);
        setGuildId(cfg.guildId);
        setAccessMode(cfg.accessMode);
        setAllowedUsers(cfg.allowedUsers);
        setUsernames({});
        setNewUserId('');
        void loadUsernames(cfg.allowedUsers);
        setWebhookUrl(cfg.webhookUrlMasked);
        setShowWebhook(false);
        setSystemPrompt(cfg.systemPrompt);
        setError('');
        setOpen(true);
    }

    /** Récupère les pseudos Discord des ID de la liste (best effort ; le serveur met en cache, et sans réseau les ID seuls s'affichent). */
    async function loadUsernames(ids: string[]) {
        if (!ids.length) return;
        try {
            const res = await lookupDiscordUsernames(ids);
            const found: Record<string, string> = {};
            for (const [id, name] of Object.entries(res)) if (name) found[id] = name;
            if (Object.keys(found).length) setUsernames(prev => ({ ...prev, ...found }));
        } catch { /* garder les ID seuls */ }
    }

    function addUser() {
        const id = newUserId.trim();
        setNewUserId('');
        if (!/^\d{5,25}$/.test(id) || allowedUsers.includes(id)) return;
        setAllowedUsers([...allowedUsers, id]);
        void loadUsernames([id]);
    }

    function removeUser(id: string) {
        setAllowedUsers(allowedUsers.filter(u => u !== id));
    }

    async function run(action: () => Promise<void>) {
        setPending(true);
        setError('');
        try { await action(); }
        catch (e) { setError(e instanceof Error ? e.message : String(e)); }
        finally { setPending(false); }
    }

    async function save() {
        const patch: Record<string, unknown> = {
            enabled,
            applicationId: applicationId.trim(),
            guildId: guildId.trim(),
            accessMode,
            allowedUsers,
            webhookUrl: webhookUrl.trim(),
            systemPrompt,
        };
        if (botToken.trim()) patch.botToken = botToken.trim();
        await run(async () => { await saveDiscord(patch); setOpen(false); });
    }

    const running = status.running;
    return <section className="st-card discord-card" aria-label={tr('Discord bridge')}>
        <div className="section-toolbar">
            <h2 className="h4">{tr('Discord bridge')}</h2>
            <span className="api-status" data-active={status.connected}>
                <span className="api-status__dot"/>
                {tr(status.connected ? 'Connected' : running ? 'Starting…' : 'Not connected')}
            </span>
        </div>
        <p className="small muted">{tr('Let people chat with this Strata instance from Discord. Each answer is private to the person who asked.')}</p>
        <dl className="summary-list">
            <div><dt>{tr('Bot')}</dt><dd>{status.botUsername ? <code>{status.botUsername}</code> : <span className="muted">{tr('No bot connected yet')}</span>}</dd></div>
            <div><dt>{tr('Slash commands')}</dt><dd>{status.commandsRegistered ? tr('Registered') : tr('Not registered yet')}</dd></div>
            <div><dt>{tr('Questions answered')}</dt><dd className="num">{status.requestsHandled}</dd></div>
            {inviteUrl ? <div><dt>{tr('Invite link')}</dt><dd className="row"><code style={{ overflowWrap: 'anywhere' }}>{inviteUrl}</code><CopyBtn text={inviteUrl} label="Invite link" title="Copy invite link"/></dd></div> : null}
        </dl>
        {status.lastError ? <p className="small"><Icon name="warning" size={16}/> {status.lastError}</p> : null}
        <div className="row" style={{ gap: 8, marginTop: 10 }}>
            <Btn size="sm" icon="link" onClick={openDialog}>{tr('Discord settings')}</Btn>
            {running
                ? <Btn size="sm" variant="secondary" disabled={pending} onClick={() => void run(() => stopDiscord())}>{tr('Stop bot')}</Btn>
                : <Btn size="sm" variant="primary" disabled={pending || !cfg.botTokenSet} title={cfg.botTokenSet ? undefined : tr('Add a bot token first')} onClick={() => void run(() => startDiscord())}>{tr('Start bot')}</Btn>}
        </div>
        {error ? <ErrorNotice message={error} onDismiss={() => setError('')}/> : null}

        <Dialog open={open} title={tr('Discord settings')} onClose={() => !pending && setOpen(false)}
            actions={<><Btn disabled={pending} onClick={() => setOpen(false)}>{tr('Cancel')}</Btn>
                <Btn variant="primary" disabled={pending} onClick={() => void save()}>{tr(pending ? 'Saving…' : 'Save and apply')}</Btn></>}>
            <div className="form-stack">
                <label className="row" style={{ gap: 8, alignItems: 'center' }}>
                    <input type="checkbox" role="switch" checked={enabled} disabled={pending} onChange={e => setEnabled(e.target.checked)}/>
                    <span>{tr('Enable the Discord bridge')}</span>
                </label>
                <div className="input-field">
                    <label htmlFor="discord-token">{tr('Bot token')}</label>
                    <div className="key-input">
                        <input id="discord-token" className="st-input" type={showToken ? 'text' : 'password'} autoComplete="off" spellCheck={false}
                            placeholder={cfg.botTokenSet ? cfg.botTokenMasked || tr('A token is already set') : tr('Paste your bot token')}
                            value={botToken} onChange={e => setBotToken(e.target.value)}/>
                        <button type="button" className="st-btn st-btn--secondary st-btn--sm" aria-pressed={showToken} onClick={() => setShowToken(v => !v)}>{tr(showToken ? 'Hide' : 'Show')}</button>
                    </div>
                    <p className="xs muted">{tr('From the Discord Developer Portal → your application → Bot → Reset Token. Leave empty to keep the current token.')}</p>
                </div>
                <div className="input-field">
                    <label htmlFor="discord-appid">{tr('Application ID')}</label>
                    <input id="discord-appid" className="st-input" spellCheck={false} placeholder={tr('e.g. 1146898328752238683')}
                        value={applicationId} onChange={e => setApplicationId(e.target.value)}/>
                    <p className="xs muted">{tr('Developer Portal → your application → General Information. Needed to build the invite link.')}</p>
                </div>
                <div className="input-field">
                    <label htmlFor="discord-guildid">{tr('Server ID (optional)')}</label>
                    <input id="discord-guildid" className="st-input" spellCheck={false} placeholder={tr('Leave empty to register commands globally')}
                        value={guildId} onChange={e => setGuildId(e.target.value)}/>
                    <p className="xs muted">{tr('Set this to make slash commands appear instantly in one server. Right-click the server in Discord → Copy Server ID (developer mode).')}</p>
                </div>
                <div className="input-field">
                    <span className="field__label">{tr('Who may use the bot')}</span>
                    <Seg value={accessMode} ariaLabel={tr('Who may use the bot')}
                        options={[{ value: 'allowlist', label: 'Allowlist only' }, { value: 'open', label: 'Anyone' }]}
                        onChange={v => setAccessMode(v as AccessMode)}/>
                    {accessMode === 'allowlist' ? <div className="input-field" style={{ marginTop: 8 }}>
                        <span className="field__label">{tr('Allowed users')}</span>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                            {!allowedUsers.length ? <p className="xs muted" style={{ margin: 0 }}>{tr('No one is allowed yet — add a user ID below, or switch to Anyone.')}</p> : null}
                            {allowedUsers.map(id => (
                                <div key={id} style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '6px 10px', border: '1px solid rgba(128,128,128,0.3)', borderRadius: 8 }}>
                                    <span style={{ flex: 1, minWidth: 0, overflowWrap: 'anywhere' }}>
                                        <strong>{usernames[id] ?? id}</strong>
                                        {usernames[id] ? <code className="xs muted" style={{ marginLeft: 8 }}>{id}</code> : null}
                                    </span>
                                    <button type="button" className="st-btn st-btn--ghost st-btn--sm" aria-label={tr('Remove user')} title={tr('Remove user')} onClick={() => removeUser(id)}>✕</button>
                                </div>
                            ))}
                        </div>
                        <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
                            <input className="st-input" style={{ flex: 1 }} spellCheck={false} placeholder={tr('Paste a Discord user ID')}
                                value={newUserId} onChange={e => setNewUserId(e.target.value)}
                                onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); addUser(); } }}/>
                            <Btn size="sm" variant="secondary" onClick={addUser} disabled={!/^\d{5,25}$/.test(newUserId.trim()) || allowedUsers.includes(newUserId.trim())}>{tr('Add user')}</Btn>
                        </div>
                        <p className="xs muted">{tr('Only these people can ask questions. Use /strata pair in Discord to find your ID.')}</p>
                    </div> : <p className="xs muted">{tr('Anyone in a server the bot is in can ask. Answers stay private to each person.')}</p>}
                </div>
                <div className="input-field">
                    <label htmlFor="discord-webhook">{tr('Webhook URL (optional)')}</label>
                    <div className="key-input">
                        <input id="discord-webhook" className="st-input" type={showWebhook ? 'text' : 'password'} autoComplete="off" spellCheck={false}
                            placeholder={cfg.webhookConfigured ? '••••••••' : 'https://discord.com/api/webhooks/…'}
                            value={webhookUrl} onChange={e => setWebhookUrl(e.target.value)}/>
                        <button type="button" className="st-btn st-btn--secondary st-btn--sm" aria-pressed={showWebhook} onClick={() => setShowWebhook(v => !v)}>{tr(showWebhook ? 'Hide' : 'Show')}</button>
                    </div>
                    <p className="xs muted">{tr('The saved webhook stays hidden. Leave the masked value to keep it, paste a new URL to replace it, or clear it to remove it.')}</p>
                </div>
                <div className="input-field">
                    <label htmlFor="discord-prompt">{tr('System prompt (optional)')}</label>
                    <textarea id="discord-prompt" className="st-input" rows={3} spellCheck={false}
                        placeholder={tr('Extra instructions for the model when answering from Discord')}
                        value={systemPrompt} onChange={e => setSystemPrompt(e.target.value)}/>
                </div>
                {error ? <ErrorNotice message={error} onDismiss={() => setError('')}/> : null}
            </div>
        </Dialog>
    </section>;
}