import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,existsSync} from 'node:fs';
import {resolve} from 'node:path';
const root=resolve(import.meta.dirname,'..');
const repo=resolve(root,'..','..');
/* The app and the standalone server page (serve/web) each ship a components.css sharing the core Strata UI kit selectors. */
test('app kit and serve/web components.css both define the core UI kit classes',()=>{
 const app=readFileSync(resolve(root,'src/styles/kit/components.css'),'utf8');
 const web=readFileSync(resolve(repo,'terminal/serve/web/components.css'),'utf8');
 for(const cls of ['.st-header','.st-tabs','.st-card','.st-btn','.st-input','.st-toggle','.st-toast']){
  assert.ok(app.includes(cls),`src/styles/kit/components.css missing ${cls}`);
  assert.ok(web.includes(cls),`serve/web/components.css missing ${cls}`);
 }
});
/* A package.json script that runs a file under scripts/ must point at a file that exists (the removed sync:kit pointed at a design folder that is not in the repository). */
test('every npm script that runs a scripts/ file points at a file that exists',()=>{
 const scripts=JSON.parse(readFileSync(resolve(root,'package.json'),'utf8')).scripts;
 for(const [name,command] of Object.entries(scripts)){
  for(const m of command.matchAll(/\bnode\s+(scripts\/[\w./-]+)/g))assert.ok(existsSync(resolve(root,m[1])),`npm run ${name} runs ${m[1]}, which does not exist`);
 }
});
