import React from 'react';
import { createRoot } from 'react-dom/client';
import { ChatDefaultsSetting } from '../../src/components/ChatDefaultsSetting';
import { ComposerControls } from '../../src/components/ComposerControls';
import { newSession, sendMessage, useStore } from '../../src/lib/store';

function Probe() {
  const session = useStore(s => s.sessions.find(chat => chat.id === s.activeSession));
  return <><ChatDefaultsSetting /><button onClick={newSession}>Start test chat</button>
    <button onClick={() => void sendMessage('Test prompt')}>Send test prompt</button>
    <ComposerControls session={session} draft="" onDraft={() => {}} onPreview={() => {}} reading={false} ensureChat={() => session?.id ?? newSession().id}
      onError={() => {}} onSlash={() => {}} streaming={false} />
  </>;
}

createRoot(document.getElementById('root')!).render(<Probe />);
