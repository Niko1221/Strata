import React from 'react';
import { createRoot } from 'react-dom/client';
import '../../src/styles/kit/tokens.css';
import '../../src/styles/kit/components.css';
import '../../src/styles/app.css';
import { ModelRunScreen } from '../../src/screens/ModelRun';
import { DownloadsDock } from '../../src/components/DownloadsPanel';
import { ChatWelcome } from '../../src/components/ChatWelcome';
import { bootstrap } from '../../src/lib/store';
import { useLocation } from '../../src/lib/router';
import '../../src/styles/annotation-fixes.css';
import '../../src/styles/files.css';
import '../../src/styles/interactions.css';
import '../../src/styles/liquid.css';

function Fixture() {
  const {route} = useLocation();
  return <main className="main" style={{width:'100%', height:'100%'}}>
    <div style={{position:'absolute', right:'17px', bottom:'15px', zIndex:3}}><DownloadsDock/></div>
    {route === 'chat' ? <ChatWelcome owner="strata.chat-draft.new" compact={false}/> : <ModelRunScreen/>}
  </main>;
}
void bootstrap().then(() => createRoot(document.getElementById('root')!).render(<Fixture/>));
