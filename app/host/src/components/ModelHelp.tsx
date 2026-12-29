import { tr } from '../lib/i18n';
import { requestConnection } from '../lib/connect-only';
import { useEngineNeeded } from '../lib/engine-setup';
import { gpuUnavailable } from '../lib/model-pick';
import { refreshNative, useNative } from '../lib/native';
import { navigate } from '../lib/router';
import { go, openEngineReview, openModelHelp, setSettingsSection, useStore } from '../lib/store';
import { HardwareDetails } from './HardwareDetails';
import { Dialog, Icon, type IconName } from './ui';
import '../styles/model-help.css';

export { EngineFirstRun } from './EngineFirstRun';

/** Help is available from the picker and command palette, including after the first reply. */
export function ModelHelp() {
    const native = useNative();
    const hardware = useStore(s => s.hardware);
    const remote = useStore(s => s.remoteModel);
    const needed = useEngineNeeded();
    const gpuIssue = gpuUnavailable(native);
    const engine = native?.engine;
    const engineJob = native?.jobs.some(j => j.state === 'running' && (j.kind === 'update-engine' || j.kind === 'install-engine-file'));
    const missing = engine?.usable !== true && !engine?.shapes?.some(s => s.usable) && (needed || engine?.usable === false);
    const retry = !!native?.error || !!gpuIssue;
    const loaded = native?.instances.some(i => i.status === 'ready');
    const status = remote ? 'This chat uses a connected model. Messages are sent to the selected server.'
        : loaded ? 'Your model is ready.'
        : native?.error ? 'Unable to check this computer.'
        : needed === null ? 'Unpacking the engine that came with the app. This takes about a minute the first time.'
        : !native || native.checking || needed === undefined ? 'Checking your computer…'
        : gpuIssue || (engineJob ? 'Installing the engine…'
        : missing ? 'To run a model here, install a compatible engine.'
        : 'Load a downloaded model, choose a new one or connect an API.');
    const close = () => openModelHelp(false);
    const option = (icon: IconName, label: string, run: () => void) =>
        <button type="button" className="model-help-link" onClick={() => { close(); run(); }}>
            <Icon name={icon} size={18}/>{tr(label)}<Icon name="chevron" size={13}/>
        </button>;
    return <Dialog open compact title={tr('Model help')} onClose={close} className="model-help">
        <p role="status">{tr(status)}</p>
        <HardwareDetails hardware={hardware} native={native?.hardware}/>
        <div>
            {retry && option('refresh', 'Check this computer', () => void refreshNative(true))}
            {(engineJob || (missing && !retry)) && option('engine', 'Review engine', () => openEngineReview(true))}
            {option('models', 'Browse models', () => navigate('models', undefined, {view:'discover'}))}
            {option('folder', 'Import model', () => navigate('models', 'local-import', {from:'chat'}))}
            {option('link', 'Connect an API', () => { requestConnection(); setSettingsSection('Models'); go('settings'); })}
            {option('download', 'View downloads', () => document.querySelector<HTMLButtonElement>('[data-open-downloads]')?.click())}
        </div>
    </Dialog>;
}
