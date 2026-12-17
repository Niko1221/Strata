import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { SKILLS_REMOVED, archiveSkillFolder } from '../server/skill-files.mjs';

test('#7209: archiveSkillFolder moves deleted skills into skills-removed without permanent data loss', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-skill-del-'));
  try {
    const skillDir = join(dir, 'skills', 'custom-helper');
    const removedRoot = join(dir, SKILLS_REMOVED);
    mkdirSync(skillDir, { recursive: true });
    writeFileSync(join(skillDir, 'SKILL.md'), '---\nname: custom-helper\ndescription: "Test."\n---\n\nDo work.\n');
    const archived = archiveSkillFolder(skillDir, removedRoot);
    assert.equal(existsSync(skillDir), false, 'original skill folder removed from active library');
    assert.equal(existsSync(archived), true, 'skill archived to skills-removed');
    assert.ok(readdirSync(archived).includes('SKILL.md'));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('#7209: DELETE /api/skills/:id removes bundled, created, and workspace skills from the library', () => {
  const serverSrc = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  const skillsTsx = readFileSync(new URL('../src/screens/Skills.tsx', import.meta.url), 'utf8');
  assert.match(serverSrc, /if \(skill\.source === 'bundled'\)\s*\{\s*if \(!nextRemoved\.includes\(skill\.id\)\) nextRemoved\.push\(skill\.id\);/);
  assert.match(serverSrc, /bundled\.filter\(s => !removed\.has\(s\.id\)\)/);
  assert.match(serverSrc, /skill\.source === 'created' \? CREATED_SKILLS : skill\.source === 'workspace' \? join\(WORKSPACE, 'skills'\) : null/);
  assert.match(serverSrc, /archiveSkillFolder\(targetDir, join\(store\.DATA_DIR, SKILLS_REMOVED\)\)/);
  assert.doesNotMatch(skillsTsx, /s\.source !== 'bundled' \? <IconBtn name="trash"/, 'every skill row in the library offers Delete');
  assert.match(skillsTsx, /deleteSkill\(target\.id\)/);
  assert.match(skillsTsx, /"Delete skill\?"/);
});
