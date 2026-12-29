import type { Session } from './types';

export const SHOWCASE_AGENTS: NonNullable<Session['agents']> = [
  {id:'example-design',name:'Design review',description:'Layout and preview interactions reviewed.',status:'completed',durationMs:399000,tokens:10500000},
  {id:'example-code',name:'Component review',description:'Checking note-card interaction states.',status:'working',durationMs:82000,tokens:24800},
  {id:'example-preview',name:'Preview check',description:'Preview server did not respond.',status:'failed',durationMs:21000,tokens:3400},
];
