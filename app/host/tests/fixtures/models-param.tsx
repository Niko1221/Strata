import React from 'react';
import { createRoot } from 'react-dom/client';
import { NativeModels } from '../../src/components/NativeModels';
import { refreshNative } from '../../src/lib/native';

createRoot(document.getElementById('root')!).render(<>
  <button onClick={() => void refreshNative(true)}>Refresh models</button>
  <NativeModels onOtherModels={() => {}} />
</>);
