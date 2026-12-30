import React from 'react';
import { createRoot } from 'react-dom/client';
import { ComposerControls } from '../../src/components/ComposerControls';
import { useDraftFiles } from '../../src/lib/draft-files';

function Probe() {
  const { files, issues } = useDraftFiles('test');
  const reading = files.some(file => file.state !== 'ready');
  return <>
    <div id="notice">{reading ? '' : issues.map(i => i.reason).join(' ')}</div>
    <div id="attached">{files.map(f => f.content).join(' ')}</div>
    <ComposerControls session={{ id: 'test', messages: [] } as any} draft="" onDraft={() => {}} onPreview={() => {}} ensureChat={() => 'test'}
      onError={() => {}} onSlash={() => {}} streaming={false} reading={reading}/>
  </>;
}
createRoot(document.getElementById('root')!).render(<Probe/>);
