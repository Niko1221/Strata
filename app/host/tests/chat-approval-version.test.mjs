import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync, rmSync, mkdirSync, writeFileSync, symlinkSync, renameSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {approvalVersion} from '../server/agent/approval-version.mjs';

test('a review version binds a file to its exact workspace even for first writes and replaced directories', t=>{
  const root=mkdtempSync(join(tmpdir(),'strata-edit-review-'));
  t.after(()=>rmSync(root,{recursive:true,force:true}));
  const version=(path='notes.md')=>approvalVersion(root,{name:'edit',args:{file_path:path}});
  const absent=version();
  writeFileSync(join(root,'notes.md'),'Hi');
  const original=version();
  assert.ok(original && absent);
  assert.notEqual(original,absent);
  assert.equal(original,version(join(root,'notes.md')));
  writeFileSync(join(root,'other.md'),'New');
  assert.equal(original,version(),'an unrelated document does not invalidate this one');
  writeFileSync(join(root,'notes.md'),'Hi there');
  assert.notEqual(original,version());
  const before=version('docs/next.md');
  mkdirSync(join(root,'docs'));
  assert.notEqual(before,version('docs/next.md'));
  const directory=version('docs/next.md');
  renameSync(join(root,'docs'),join(root,'archive'));
  mkdirSync(join(root,'docs'));
  assert.notEqual(directory,version('docs/next.md'));
  assert.equal(version('../other/notes.md'),null);
  assert.equal(version('docs'),null);
  if(process.platform!=='win32'){
    symlinkSync(join(root,'archive'),join(root,'alias'));
    assert.equal(version('alias/next.md'),null);
  }
  const shell=()=>approvalVersion(join(root,'shell'),{name:'pwsh'});
  assert.equal(shell(),null);
  mkdirSync(join(root,'shell'));
  const beforeShell=shell();
  assert.ok(beforeShell);
  renameSync(join(root,'shell'),join(root,'previous-shell'));
  mkdirSync(join(root,'shell'));
  assert.notEqual(shell(),beforeShell);
});
