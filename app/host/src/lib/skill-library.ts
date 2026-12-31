import type { Skill, Workspace } from './types';

export type SkillFilter = 'all' | 'available' | 'off';

export function indexSkill(skill: Skill, name: string, description: string, scope: string, workspace: string | null) {
  const hasBody = !!skill.body?.trim();
  const available = !!(skill.enabled && hasBody && (!skill.onlyIn || skill.onlyIn === workspace));
  const visible = [name, description, scope].join(' ').toLowerCase();
  const search = [visible, skill.id, skill.onlyIn, ...skill.triggers].join(' ').toLowerCase();
  return { skill, name, description, scope, hasBody, available, visible, search };
}
export type SkillRow = ReturnType<typeof indexSkill>;

export function filterSkills(index: SkillRow[], terms: string[], filter: SkillFilter) {
  const bundled: SkillRow[] = [], added: SkillRow[] = [];
  let all = 0, available = 0, off = 0;
  for (const row of index) {
    if (!terms.every(t => row.search.includes(t))) continue;
    all++;
    if (row.available) available++;
    if (!row.skill.enabled) off++;
    if (filter === 'available' && !row.available || filter === 'off' && row.skill.enabled) continue;
    (row.skill.source === 'bundled' ? bundled : added).push(row);
  }
  return { counts: { all, available, off }, bundled, added, total: bundled.length + added.length };
}

export interface SkillPreview extends Pick<Skill, 'name' | 'description' | 'triggers'> {
  body: string;
  token: string;
  folder: string;
}

export function skillDraft(source?: Skill | SkillPreview, workspace: string | null = null) {
  const existing = source && 'id' in source;
  return {
    name: source?.name ?? '',
    body: source?.body ?? '',
    description: source?.description ?? '',
    triggers: source?.triggers.join(', ') ?? '',
    enabled: existing ? source.enabled : !source,
    onlyIn: existing ? source.onlyIn ?? null : workspace,
  };
}
export type Draft = ReturnType<typeof skillDraft>;
export type Issues = Partial<Record<keyof Draft, number | 'missing' | 'triggers' | 'workspace'>>;

// Leave unedited files alone. In particular a workspace file may be longer than
// the limit for an override, and a trigger from disk can contain a literal comma.
export function checkSkill(draft: Draft, original: Draft | undefined, workspaces: Workspace[]) {
  const limits = original ? { name: 120, description: 500, body: 64000 } : { name: 80, description: 400, body: 40000 };
  const issues: Issues = {};
  const patch: Partial<Skill> = {};
  for (const key of ['name', 'body', 'description'] as const) {
    const value = draft[key];
    if (key !== 'description' && !value.trim()) issues[key] = 'missing';
    if (value === original?.[key]) continue;
    if (value.length > limits[key]) issues[key] = limits[key];
    patch[key] = key === 'body' ? value : value.trim();
  }
  if (draft.triggers !== original?.triggers) {
    const phrases = draft.triggers.split(',').map(t => t.trim()).filter(Boolean);
    if (phrases.length > 32 || phrases.some(t => t.length > 160)) issues.triggers = 'triggers';
    patch.triggers = phrases;
  }
  if (draft.onlyIn && !workspaces.some(w => w.id === draft.onlyIn)) issues.onlyIn = 'workspace';
  if (draft.onlyIn !== original?.onlyIn) patch.onlyIn = draft.onlyIn;
  if (draft.enabled !== original?.enabled) patch.enabled = draft.enabled;
  return { patch, issues, limits };
}
