import { createRef } from 'react';
import { createRoot } from 'react-dom/client';
import { Sidebar } from '../../src/app/Sidebar';
import { addWorkspace, selectSession, useStore } from '../../src/lib/store';
import '../../src/styles/kit/tokens.css';
import '../../src/styles/kit/components.css';
import '../../src/styles/app.css';
import '../../src/styles/annotation-fixes.css';
import '../../src/styles/liquid.css';

const nav = createRef<HTMLElement>();
function Probe() {
  return <><Sidebar containerRef={nav} /><output>{useStore(s => s.activeSession)}</output></>;
}

void addWorkspace('');
selectSession('s24');
createRoot(document.getElementById('root')!).render(<Probe />);
