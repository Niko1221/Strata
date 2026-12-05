import test from 'node:test';
import assert from 'node:assert/strict';
import {selectTestFiles} from '../scripts/test-files.mjs';

const discovered=['tests/a.test.mjs','tests/b.test.mjs','tests/c.test.mjs'];

test('no file arguments keeps the full list and passes other flags through',()=>{
  const {passthrough,files}=selectTestFiles(['--test-name-pattern=smoke'],discovered);
  assert.deepEqual(passthrough,['--test-name-pattern=smoke']);
  assert.deepEqual(files,discovered);
});

test('file arguments replace the full list',()=>{
  const {passthrough,files}=selectTestFiles(['tests/b.test.mjs','tests/a.test.mjs'],discovered);
  assert.deepEqual(passthrough,[]);
  assert.deepEqual(files,['tests/b.test.mjs','tests/a.test.mjs']);
});

test('a bare file name and a backslash path are both accepted',()=>{
  assert.deepEqual(selectTestFiles(['b.test.mjs','tests\\c.test.mjs'],discovered).files,
    ['tests/b.test.mjs','tests/c.test.mjs']);
});

test('other flags survive alongside selected files, duplicates are dropped',()=>{
  const {passthrough,files}=selectTestFiles(['--test-timeout=1000','tests/a.test.mjs','tests/a.test.mjs'],discovered);
  assert.deepEqual(passthrough,['--test-timeout=1000']);
  assert.deepEqual(files,['tests/a.test.mjs']);
});

test('an unknown or escaping file is refused instead of widening the run',()=>{
  assert.throws(()=>selectTestFiles(['tests/missing.test.mjs'],discovered),/unknown test file/);
  assert.throws(()=>selectTestFiles(['../outside.test.mjs'],discovered),/must be directly in tests/);
});
