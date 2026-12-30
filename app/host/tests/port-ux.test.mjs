import test from 'node:test';
import assert from 'node:assert/strict';
import { blankTask, taskReviewCurrent } from '../src/lib/tasks.ts';
import { validSettingsFile } from '../src/lib/native-settings-response.ts';

const task = { ...blankTask(), mode:'bypass', version:7, title:'Report', prompt:'Write a report', id:'weekly' };

test('task permission cannot cross runs, edits, renames, scope changes or removal', () => {
  assert.ok(taskReviewCurrent(task, {...task, nextRunAt:'2026-03-16T13:00:00Z'}));
  assert.equal(taskReviewCurrent(task, undefined), false);
  for (const change of [{id:'other'}, {version:8}, {status:'running'}, {archived:true},
    {lastRunAt:'2026-03-16T12:00:00Z'}, {at:'07:00'}, {timeZone:'UTC+2'},
    {title:'Other task'}, {prompt:'Delete the report'}, {mode:'manual'}, {enabled:true}]) {
    assert.equal(taskReviewCurrent(task, {...task,...change}),false,JSON.stringify(change));
  }
});

test('expert model settings require the expected file and a complete list of issues', () => {
  const file = { model:'one', issues:[] };
  assert.ok(validSettingsFile(file,'one'));
  assert.ok(validSettingsFile({...file, issues:[{code:'json', level:'error', params:{line:4}}]},'one'));
  for (const candidate of [{}, null, {model:'one'}, {...file,model:'other'}, {...file,issues:[null]},
    {...file,issues:[{code:'json',level:'error'}]}, {...file,issues:'none'}]) {
    assert.equal(validSettingsFile(candidate, 'one'), false);
  }
});
