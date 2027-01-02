import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/kit/tokens.css';
import './styles/kit/components.css';
import './styles/app.css';
import { prepareUiResume } from './lib/ui-resume';
import { installHostToken } from './lib/host-token';
import { App } from './app/App';
import { installDropGuard } from './components/DropZone';
import { startRecovery } from './lib/recovery';
import { catalogLoaded, currentLanguage, translationsReady } from './lib/i18n';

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

// Only the locale can fall back. The bounded journal read must still finish
// before the editor mounts, even when the translation chunk never arrives.
const preferred = currentLanguage();
const strings = translationsReady().catch(() => undefined);
function Opening() {
  const [, refresh] = useState(0);
  useEffect(() => {
    performance.mark('strata-first-commit');
    let mounted = true;
    void strings.then(() => {
      if (mounted && preferred !== 'en' && currentLanguage() === preferred && catalogLoaded(preferred)) refresh(1);
    });
    return () => { mounted = false; };
  }, []);
  return <App />;
}

let deadline: ReturnType<typeof setTimeout>;
const locale = Promise.race([strings, new Promise<void>(resolve => {
  deadline = setTimeout(() => { performance.mark('strata-language-fallback'); resolve(); }, 1200);
})]).finally(() => clearTimeout(deadline));

void Promise.all([locale, prepareUiResume()]).then(() => {
  createRoot(el).render(
    <StrictMode>
      <Opening />
    </StrictMode>,
  );
});

import './styles/annotation-fixes.css';
import './styles/files.css';
import './styles/interactions.css';
import './styles/mermaid-diagram.css';

// Loaded last: the shared depth, material and interaction treatment. See the
// header of the file for the order of the layers and why it sits here.
import './styles/liquid.css';
