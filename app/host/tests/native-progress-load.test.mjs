import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
import {build} from 'esbuild';

const root=resolve(import.meta.dirname,'..');
const source=readFileSync(resolve(root,'src/components/NativeModels.tsx'),'utf8');
const helper=source.slice(source.indexOf('function installStepLabel'),source.indexOf('/** The formats of the conversation cache'));
const component=source.slice(source.indexOf('export function NativeProgress'));
assert.ok(helper.includes('installStepLabel') && component.includes('native-progress__step'));
const entry=`
import {useState} from 'react';
import {installProgress,installStage,stageText,useDownloadEta} from '../lib/download-eta';
import {DownloadParts} from './DownloadParts';
const tr=(s:any)=>s;
const nativeAction=async()=>{};
const ErrorNotice=()=>null;
type NativeJob=any;
${helper}
${component}
`;
const stubs={name:'translations',setup(b){
 b.onResolve({filter:/^\.\.?\/.*i18n$/},()=>({path:'i18n',namespace:'stub'}));
 b.onLoad({filter:/.*/,namespace:'stub'},()=>({contents:'export const tr = s => s;',loader:'js'}));
}};
const out=await build({stdin:{contents:entry,resolveDir:resolve(root,'src/components'),loader:'tsx'},
 bundle:true,write:false,platform:'node',format:'cjs',jsx:'automatic',plugins:[stubs],
 external:['react','react-dom','react/jsx-runtime']});
const require=createRequire(resolve(root,'package.json')),mod={exports:{}};
new Function('module','exports','require',out.outputFiles[0].text)(mod,mod.exports,require);
const React=require('react'),{renderToStaticMarkup}=require('react-dom/server');
const {NativeProgress}=mod.exports;

test('a finished install is hidden while its model loads, but an actual install keeps its progress',()=>{
 const install={label:"Saving the model's settings",parts:[
  {kind:'model',name:'Model files',state:'waiting',done_gb:0,total_gb:12.1},
  {kind:'vision',name:'Picture reader',state:'waiting',done_gb:0,total_gb:1}
 ]};
 const base={id:'one',kind:'install',state:'running',summary:'Loading the model…',result:{install}};
 const preparing=renderToStaticMarkup(React.createElement(NativeProgress,{job:base}));
 assert.match(preparing,/Saving the model/);
 assert.match(preparing,/aria-valuenow="0"/);
 assert.match(preparing,/Download parts/);
 const loading=renderToStaticMarkup(React.createElement(NativeProgress,{job:{...base,step:'loading-model'}}));
 assert.match(loading,/Loading the model…/);
 assert.match(loading,/data-indeterminate/);
 assert.doesNotMatch(loading,/aria-valuenow|Download parts|Saving the model|0\.0 \/ 13\.1 GB/);
});
