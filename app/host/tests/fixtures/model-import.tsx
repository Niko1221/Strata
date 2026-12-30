import React from 'react';
import { createRoot } from 'react-dom/client';
import '../../src/styles/kit/tokens.css';
import '../../src/styles/kit/components.css';
import '../../src/styles/app.css';
import { ModelRunScreen } from '../../src/screens/ModelRun';

createRoot(document.getElementById('root')!).render(<ModelRunScreen/>);
