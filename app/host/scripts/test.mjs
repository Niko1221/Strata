#!/usr/bin/env node
/** Enumerate test files explicitly so npm test works without shell glob expansion. */
import {existsSync,readdirSync} from 'node:fs';
import {spawn} from 'node:child_process';
import {availableParallelism} from 'node:os';
import {resolve} from 'node:path';
const root=resolve(import.meta.dirname,'..');
/* Relative to the host folder, where node runs (cwd below): the command line must not grow with the length of the checkout's own path. 337 absolute paths in a worktree
   with a long name were 34,272 characters against Windows' 32,767 and the spawn failed with ENAMETOOLONG; relative, the line is about 12,000 wherever the checkout is. */
const files=readdirSync(resolve(root,'tests')).filter(name=>name.endsWith('.test.mjs')).sort().map(name=>`tests/${name}`);
/* Every test file runs against scratch copies of the per-user places the host writes to (the owner's real profile is never touched). */
import {mkdirSync,mkdtempSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
/* tools/check passes a temp folder that Python made for one user alone (mkdtemp since 3.12.4). The closed box of Windows may not enter that one, and PowerShell without a temp folder
   runs in a crippled mode: every test of a check in the box would fail. So on Windows the user's own temp folder is used. */
const ownTemp=process.platform==='win32'&&process.env.LOCALAPPDATA&&join(process.env.LOCALAPPDATA,'Temp');
const temp=ownTemp&&existsSync(ownTemp)?ownTemp:tmpdir();
const scratch=mkdtempSync(join(temp,'strata-host-suite-profile-'));
// Harness discovers personal skills through the home directory, independently of APPDATA/XDG.
const home=join(scratch,'home');mkdirSync(home);
const env={...process.env,...(temp===ownTemp?{TEMP:temp,TMP:temp,TMPDIR:temp}:{}),HOME:home,USERPROFILE:home,STRATA_HOME:home,STRATA_SETTINGS_FILE:join(scratch,'app-settings.json'),STRATA_COMPONENTS_DIR:join(scratch,'components'),LOCALAPPDATA:join(scratch,'Local'),APPDATA:join(scratch,'Roaming'),XDG_DATA_HOME:join(scratch,'xdg-data'),XDG_STATE_HOME:join(scratch,'xdg-state'),XDG_CONFIG_HOME:join(scratch,'xdg-config')};
/* Run from PowerShell 7 (GitHub's Windows runners), PSModulePath names PowerShell 7's module folders first and a Windows PowerShell 5.1 child
   that a test starts cannot load Get-Acl / Get-FileHash from them: keep only the folders that are not PowerShell 7's. */
if(process.platform==='win32'&&env.PSModulePath){const ps7=p=>{const l=p.toLowerCase().replace(/\//g,'\\');return l.includes('\\powershell\\')&&!l.includes('\\windowspowershell\\');};env.PSModulePath=env.PSModulePath.split(';').filter(p=>p&&!ps7(p)).join(';');}
/* A test that never finishes fails after STRATA_TEST_TIMEOUT_MS (default 10 minutes) instead of holding the whole run for ever; extra arguments (a reporter, --test-name-pattern) go to node --test. */
const timeout=Number(process.env.STRATA_TEST_TIMEOUT_MS)||600000;
/* Many files start hosts, shells and the closed box of Windows. With 31 of them at once a start takes longer than a test waits for it. */
const together=Math.max(1,Math.min(12,availableParallelism()-1));
const child=spawn(process.execPath,['--test',`--test-timeout=${timeout}`,`--test-concurrency=${together}`,...process.argv.slice(2),...files],{cwd:root,stdio:'inherit',env});
child.on('error',error=>{console.error(error.message);process.exitCode=1;});
child.on('exit',(code,signal)=>{
  process.exitCode=code??(signal?1:0);
  /* Without a staged Harness every test of the agent (goals, plans, stop, resume) is skipped and the rest is green: say so, and fail where a complete run is wanted. */
  if(env.STRATA_HARNESS_DIR&&existsSync(env.STRATA_HARNESS_DIR))return;
  console.error('\nSkipped: every test that needs the Harness (goals, plans, tools, stop and resume). Set STRATA_HARNESS_DIR to a staged Harness to run them.');
  if(env.STRATA_REQUIRE_HARNESS==='1')process.exitCode=1;
});
