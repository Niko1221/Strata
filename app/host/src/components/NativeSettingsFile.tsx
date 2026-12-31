import { tr } from '../lib/i18n';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { Btn, ErrorNotice } from './ui';
import { validSettingsFile } from '../lib/native-settings-response';
import { issueText, type SettingsFileInfo } from '../lib/run-config-issues';

/**
 * Expert settings: the model's settings live in one text file (its run configuration). A power user opens it in the system
 * text editor and changes any engine option; the change applies the next time the model starts. The file is checked here and
 * again before the model starts, and a mistake is shown in plain words with its line.
 */
export function NativeSettingsFile({ model }: { model: string }) {
    return <SettingsFile key={model} model={model}/>;
}

function SettingsFile({ model }: { model: string }) {
    const [info, setInfo] = useState<SettingsFileInfo | null>(null);
    const [pending, setPending] = useState(false);
    const [error, setError] = useState('');
    const request = useRef(0);
    const check = useCallback(async (open = false) => {
        const id = ++request.current;
        setPending(true);
        const path = '/api/native/models/' + encodeURIComponent(model) + '/settings-file';
        try {
            const value = open ? await api.post<SettingsFileInfo>(path, {}) : await api.get<SettingsFileInfo>(path);
            if (id !== request.current) return;
            if (!validSettingsFile(value, model)) throw new Error(tr('Couldn’t load model settings.'));
            setInfo(value);
            setError('');
        } catch (e) {
            if (id !== request.current) return;
            if (!open) setInfo(null);
            setError(open && e instanceof Error ? e.message : tr('Couldn’t load model settings.'));
        } finally {
            if (id === request.current) setPending(false);
        }
    }, [model]);
    useEffect(() => {
        void check();
        const again = () => void check();
        window.addEventListener('focus', again);
        return () => { request.current++; window.removeEventListener('focus', again); };
    }, [check]);
    const errors = info?.issues.filter(i => i.level === 'error') ?? [], warnings = info?.issues.filter(i => i.level === 'warning') ?? [];
    return <div className="native-settings-file">
    <div className="native-settings-file__row">
      <span><strong>{tr("Settings file")}</strong><small>{tr("Changes you make in the file apply the next time the model starts.")}</small></span>
      <Btn size="sm" variant="secondary" aria-busy={pending} disabled={pending || !info} onClick={() => void check(true)}>{tr(pending ? 'Checking…' : 'Open settings file')}</Btn>
    </div>
    {tr(error ? <ErrorNotice message={error} next={info ? tr("Open the file from its folder instead, or try again.") : undefined} onRetry={pending ? undefined : () => void check(!!info)}/> : null)}
    {tr(errors.length ? <><ErrorNotice message={tr("Your settings file has a mistake, so the model will not start until it is fixed.")} next={tr("Open the settings file, fix the lines below, and load the model again.")}/>{tr(errors.map((issue, i) => <p className="small" key={`e${i}`}>{tr(issueText(issue))}</p>))}</> : null)}
    {tr(warnings.map((issue, i) => <p className="small muted" key={`w${i}`}>{tr(issueText(issue))}</p>))}
  </div>;
}
