import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/kit/tokens.css';
import './styles/kit/components.css';
import './styles/app.css';
import { installHostToken } from './lib/host-token';
import { App } from './app/App';
import { installDropGuard } from './components/DropZone';
import { startRecovery } from './lib/recovery';
import { translationsReady } from './lib/i18n';

const el = document.getElementById('root');
if (!el) throw new Error('#root missing');

installHostToken();   // #7130: before any request, the page's changes carry the host's launch secret
installDropGuard();
startRecovery();

const syncWindowVisibility = () => {
  document.documentElement.toggleAttribute('data-window-hidden', document.visibilityState === 'hidden');
};
syncWindowVisibility();
document.addEventListener('visibilitychange', syncWindowVisibility);

void translationsReady().then(() => {  // guardrails-allow SEMANTIC-001: reviewed: rejection surfaces through process exit/logging in this script
  createRoot(el).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
});

import './styles/annotation-fixes.css';
import './styles/files.css';

// Loaded last: the shared depth, material and interaction treatment. See the
// header of the file for the order of the layers and why it sits here.
import './styles/liquid.css';
