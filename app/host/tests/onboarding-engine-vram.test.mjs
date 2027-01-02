import test from 'node:test';
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
import {build} from 'esbuild';

/* PR #3798 follow-up: when the host reports a card with no dedicated memory, model help takes the engine's figure. Each engine card
   counts once: two identical cards are not both given the first one's size, and a "7900 XT" does not take the "7900 XTX" figure. */
const root=resolve(import.meta.dirname,'..');
const virtual={'./ui':"export const Icon=()=>null;"};
const stubs={name:'stubs',setup(b){b.onResolve({filter:/^\.\/ui$/},a=>({path:a.path,namespace:'stub'}));b.onLoad({filter:/.*/,namespace:'stub'},a=>({contents:virtual[a.path],loader:'js'}));}};
const out=await build({entryPoints:[resolve(root,'src/components/HardwareDetails.tsx')],bundle:true,write:false,platform:'node',format:'cjs',jsx:'automatic',plugins:[stubs],external:['react','react-dom','react/jsx-runtime'],loader:{'.json':'json'}});
const require=createRequire(resolve(root,'package.json'));
const mod={exports:{}};new Function('module','exports','require',out.outputFiles[0].text)(mod,mod.exports,require);
const {renderToStaticMarkup}=require('react-dom/server');
const React=require('react');
const {HardwareDetails}=mod.exports;

const hostCard=(name,i,vramGb=0)=>({id:`pci:${i}`,index:i,name,vramGb,unified:false,backend:'hip'});
const engineCard=(name,i,vram_gb)=>({index:i,name,vram_gb,usable:true});
const render=(host,engine)=>renderToStaticMarkup(React.createElement(HardwareDetails,{hardware:host && {memory:{totalGb:64},accelerator:{unified:false},gpus:host},native:{ram_gb:64,gpus:engine}}));
const perCard=(html)=>[...html.matchAll(/<li[^>]*>.*?<strong>([^<]*)<\/strong><\/li>/g)].map(m=>m[1]);
const vramStat=(html)=>/VRAM.*?<strong>([^<]*)<\/strong>/.exec(html)?.[1];
const totalStat=(html)=>/Total memory.*?<strong>([^<]*)<\/strong>/.exec(html)?.[1];

test('Strix Point shares system RAM even when only one probe identifies the iGPU',()=>{
 const native={...engineCard('AMD Radeon 890M',0,48),arch:'gfx1150',integrated:true};
 for(const html of [
   render(null,[native]),
   render([],[native]),
   render([hostCard('AMD Radeon(TM) Graphics',0,32)],[native]),
   render([hostCard('AMD Radeon 880M',0,32)],[engineCard('Radeon Graphics',0,48)]),
 ]){
   assert.match(html,/One shared memory pool/);
   assert.equal(totalStat(html),'64 GB');
   assert.doesNotMatch(html,/112 GB|96 GB/);
 }
});

test('a shared GPU and a discrete card in different probe orders count only dedicated VRAM',()=>{
 const html=render([hostCard('AMD Radeon Graphics',0,32),hostCard('AMD Radeon RX 9070 XT',1)],
   [engineCard('AMD Radeon RX 9070 XT',0,16),engineCard('AMD Radeon 890M',1,48)]);
 assert.deepEqual(perCard(html),['Shared with RAM','16 GB']);
 assert.equal(vramStat(html),'16 GB');
 assert.equal(totalStat(html),'80 GB');
 const partial=render([hostCard('RTX 4070',0,12),hostCard('AMD Radeon(TM) Graphics',1,32)],
   [engineCard('AMD Radeon 880M',0,48)]);
 assert.deepEqual(perCard(partial),['12 GB','Shared with RAM']);
 assert.equal(totalStat(partial),'76 GB');
});

test('two identical cards with different sizes keep their own figures',()=>{
 const html=render([hostCard('AMD Radeon PRO W7600',0),hostCard('AMD Radeon PRO W7600',1)],[engineCard('AMD Radeon PRO W7600',0,8),engineCard('AMD Radeon PRO W7600',1,16)]);
 assert.deepEqual(perCard(html),['8 GB','16 GB']);
 assert.equal(vramStat(html),'24 GB');
});

test('a 7900 XT takes its own figure, not the 7900 XTX listed before it',()=>{
 const html=render([hostCard('AMD Radeon RX 7900 XT',0),hostCard('AMD Radeon RX 7900 XTX',1)],[engineCard('AMD Radeon RX 7900 XTX',0,24),engineCard('AMD Radeon RX 7900 XT',1,20)]);
 assert.deepEqual(perCard(html),['20 GB','24 GB']);
 assert.equal(vramStat(html),'44 GB');
});

test('a card the host reports keeps the host figure; one the engine does not list stays at 0',()=>{
 const html=render([hostCard('NVIDIA GeForce RTX 4090',0,24),hostCard('AMD Radeon RX 9070 XT',1)],[engineCard('NVIDIA GeForce RTX 4090',0,23.5)]);
 assert.deepEqual(perCard(html),['24 GB','0.0 GB']);
});

test('a name that only contains the other still matches when nothing better is listed',()=>{
 const html=render([hostCard('Radeon RX 9070 XT',0)],[engineCard('AMD Radeon RX 9070 XT (gfx1201)',0,16)]);
 assert.equal(vramStat(html),'16 GB');
});
