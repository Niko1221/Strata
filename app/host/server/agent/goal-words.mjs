/**
 * What the person typed after "/goal", as goals. No word is ever dropped: what is no goal and no check is a rule or stays with the goal above it.
 * In doubt it is ONE goal with all its words. answerOf() says what was read, so that a wrong reading is seen at once.
 */
import { quote } from './goal-texts.mjs';
import { line } from './say.mjs';

const N = '0-9０-９', HAN = '一二三四五六七八九十', ROMAN = ['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii'], MAX = 8000, LONG = 500;      // LONG: a card shows no more of a check
const WORD = '(?:goal|task|step|point|ziel|aufgabe|schritt|punkt|objectif|tâche|étape|目标|任务|步骤)', NUM = `[(（]?(?:[${N}]{1,3}|[${HAN}]{1,3})(?:\\\\?[.)]{1,2}|[）．、:：]| [:：]|[ \\t]+[-–—](?=[ \\t]+[^\\s${N}])|(?=\\t))(?![${N}])`;
const MARKS = {      // the first kind that stands twice at the left edge makes the list
  head: new RegExp(`^(?:#{1,6}[ \\t]+(?:${WORD}[ \\t]*)?|${WORD}[ \\t]*)${NUM}[ \\t]*`, 'iu'),
  num: new RegExp(`^(?:${NUM}|[①-⑳⑴-⒇⒈-⒛]|第[${N}${HAN}]{1,3}[步点项]?[，,、:：])[ \\t]*`, 'u'),
  alpha: /^[(（]?[a-z]{1,4}[.)）](?=[ \t])[ \t]*/i,
  bullet: /^(?:[-*+–—](?=[ \t])|[•·◦▪‣●○■☐☑☒✅✔]\ufe0f?|o(?=\t))[ \t]*/u,
};
const FENCE = /^(?:```|~~~)/, LINE = /^(?:[-*_][ \t]*){3,}$/, HASH = /^#{1,6}[ \t]+/, SUB = /^\d+(?:\.\d+)+/, bold = s => /^(\*\*|__)(.+?)\1(.*)$/.exec(s), bare = s => { const t = s.replace(HASH, ''), b = bold(t); return b ? b[2] + b[3] : t; };
const CHECK = /^(?:[-*+•][ \t]+)?(?:\*\*|__)?(?:check|prüfung|vérification|检查)(?:\*\*|__)?[ \t]*[:：](?:\*\*|__)?[ \t]*(.*)$/iu, NEAR = /(?:^|[^\p{L}])(?:check|prüfung|vérification|检查)[ \t]*[:：]/iu;
const RULES = /^(?:rules?|constraints?|regeln?|règles?|contraintes?|规则)[ \t]*(?:[:：][ \t]*(.*))?$/iu, GOALS = /^(?:goals?|to-?dos?|tasks?|ziele?|aufgaben|objectifs?|tâches|à faire|目标|任务|待办)[ \t]*[:：]?$/iu;
const REPORT = /(?:reproduc(?!t?ib)|reproduzier|nachstell|reproduire|acceptance|akzeptanz|expected|erwartet|复现|重现|what (?:i|we) did(?!n|\s+not)|was ich (?:gemacht|getan)|ce que j[’']ai fait)[^.!?]*[:：]$/iu;      // numbers under "Steps to reproduce:" are details of one goal

/** The number, letter or bullet at the start of a line. */
function mark(t) {
  const b = bold(t), s = b && (MARKS.head.test(b[2]) || MARKS.num.test(b[2])) ? b[2] + b[3] : t;
  for (const [kind, re] of Object.entries(MARKS)) {
    const m = re.exec(s)?.[0]; if (m === undefined) continue; const box = /^\[([ xX✓✔])\][ \t]+/.exec(s.slice(m.length)), at = m.replace(/[(（.)）\s]/g, '').toLowerCase();
    return { kind, at, value: Number(m.normalize('NFKC').replace(/\D/g, '') || 1), thin: /^[(（]?[\d０-９]+[ \t]*[:：–—-]?$/.test(m.trim()), rest: s.slice(m.length + (box?.[0].length ?? 0)).trim(), width: m.length, tick: box ? box[1] !== ' ' : /^[☑☒✅✔]/.test(m) };
  }
  return null;
}
function scan(lines) {
  const rows = lines.map(raw => { const t = raw.replace(/[\u00a0\u3000]/g, ' ').trim(), edge = /^\s*/.exec(raw)[0]; return { raw, t: LINE.test(t) ? '' : t, in: edge.replace(/\t/g, '    ').length, code: false }; });
  let open = -1; rows.forEach((r, i) => { if (!FENCE.test(r.t)) return; if (open < 0) open = i; else { for (let k = open; k <= i; k++) rows[k].code = true; open = -1; } });      // a block that never ends is none
  let on = false, last = 0, other = false;
  for (const r of rows) {      // "Rules:" and what stands under it, also when that is numbered
    if (!r.t) continue; if (!r.code) { r.mark = mark(r.t); const w = bare(r.t), m = r.in < 2 && RULES.exec(w), more = r.in < 2 && w.length < 300 && REPORT.test(w + (HASH.test(r.t) ? ':' : '')); if (m || more) { if (m) r.rule = m[1] ?? ''; on = more ? 'details' : !m[1]; last = 0; other = false; continue; }
      const n = ['num', 'head'].includes(r.mark?.kind) ? r.mark.value : 0; if (on && (HASH.test(r.t) || GOALS.test(w) || (!r.mark && CHECK.test(r.t)) || (n && (other || n <= last)))) on = false; r.next = n === last + 1; if (n) last = n; else other = true; }
    if (on === 'details') r.detail = true; else if (on) r.rule = r.next || r.mark?.kind === 'bullet' ? r.mark.rest : r.t;      // "404: ..." is no number of a list
  }
  return rows;
}
function points(rows) {
  const free = rows.filter(r => r.mark && !r.detail && r.rule === undefined && !CHECK.test(r.t));
  for (const kind of Object.keys(MARKS)) {
    const all = free.filter(r => r.mark.kind === kind), edge = all.reduce((a, r) => Math.min(a, r.in), 99), wide = Math.max(0, ...all.filter(r => r.in === edge).map(r => r.mark.at.length)), tops = all.filter(r => r.in < edge + 2 || r.in - edge + r.mark.at.length <= wide);      // "  9." above "100."
    if (tops.length < 2) continue; const v = tops.map(r => r.mark.value), thin = tops.some(r => r.mark.thin), far = thin ? 1 : v[0] === 1 ? 9 : 2;
    if (!tops.every(r => /\p{L}/u.test(r.mark.at)) && (v[0] > 9 || v[0] < 1 || (thin && (v[0] > 1 || tops.some(r => /[{}(=]$/.test(r.mark.rest) || (r.mark.rest.endsWith(';') && /[=(){}]/.test(r.mark.rest))))) || v.some((n, i) => i && (n === 1 ? thin && v[i - 1] === 1 : n - v[i - 1] < (thin ? 1 : 0) || n - v[i - 1] > far)))) continue;      // "24. December", "404: /about", "0: all fine", lines of a file: these numbers say something, so it is no list. Without a dot or a bracket ("1: a") they must count 1, 2, 3
    if (kind === 'alpha' && !tops.every((r, i) => r.mark.at === String.fromCharCode(97 + i)) && !tops.every((r, i) => r.mark.at === ROMAN[i])) continue;
    if (kind === 'bullet' && rows.slice(0, rows.indexOf(tops[0])).some(r => r.t && r.rule === undefined && !HASH.test(r.t) && !(bold(r.t) && !bold(r.t)[3]) && !GOALS.test(bare(r.t)) && !CHECK.test(r.t))) continue;      // words above bullets: the bullets are their details
    return new Set(tops);
  }
  return null;
}
/** "The work: 1. a 2. b" in one line, counting up from 1, as lines. */
function unfold(rows) {
  const full = rows.filter(r => r.t && !CHECK.test(r.t)); if (full.length !== 1) return null; const t = full[0].t, all = [...t.matchAll(/(?<=^|[\s;；,，])[(（]?(\d{1,3})[.)）．、](?!\d)/g)];
  if (all.length < 2 || !all.every((m, i) => Number(m[1]) === i + 1) || !/(?:^|[:：;.!?。–—-])\s*$/.test(t.slice(0, all[0].index))) return null;
  return scan(rows.flatMap(r => (r === full[0] ? [t.slice(0, all[0].index), ...all.map((m, i) => t.slice(m.index, all[i + 1]?.index))] : [r.raw])));
}
/** The command as the person means it, '' = none on purpose. Word turns quotes and dashes into others; beside a straight quote they are meant. */
const command = s => (/^(?:none|no|nothing|keine?|aucune?|无|没有|n\/a|-)\W*$/i.test(s) ? '' : (/"/.test(s) ? s : s.replace(/[“”„«»]/g, '"').replace(/[‘’]/g, "'")).replace(/^\$\s+/, '').replace(/(^|\s)(?:[–—]-?)(?=[a-z]{2})/gi, '$1--').replace(/(^|\s)[–—](?=[a-z0-9](?:\s|$))/gi, '$1-').replace(/(?<=[\p{L}\p{N})])\.$/u, '').trim());
/** The check in row i, or null. Its command may stand in the next line or in a block. `more` = words behind the command. */
function checkAt(rows, i, tops) {
  const v = !rows[i].code && CHECK.exec(rows[i].t)?.[1].trim(); if (v === false || v === undefined) return null;
  if (v) { const q = /^`+([^`]+)`+(.*)$/.exec(v); return { command: command(q ? q[1].trim() : v), more: q?.[2].replace(/^\W+$/, '').trim() ?? '' }; }
  let k = i + 1; while (rows[k] && !rows[k].t) k++; const r = rows[k]; if (!r || tops?.has(r) || HASH.test(r.t) || CHECK.test(r.t) || r.rule !== undefined) return null;
  const from = k, lines = []; if (r.code) for (k++; !FENCE.test(rows[k].t); k++) { if (rows[k].t) lines.push(rows[k].t); } else lines.push(r.t.replace(/^`+|`+$/g, ''));
  if (!lines.length) return null; for (let j = from; j <= k; j++) rows[j].used = true; return { command: command(lines.join(' && ')), more: '' };
}
const indent = (raw, col) => { let w = 0, i = 0; while (w < col && /[ \t\u00a0\u3000]/.test(raw[i] ?? '')) w += raw[i++] === '\t' ? 4 : 1; return raw.slice(i).trimEnd(); };
/** A card has room for eight rules: more are joined in the last line, none is dropped. */
export const eight = rules => { const r = [...new Set(rules)]; return r.length > 8 ? [...r.slice(0, 7), r.slice(7).join('; ')] : r; };
const named = (text, check) => (text || !check ? text : `Make this check pass: ${check}`);

/**
 * "check: command" counts only at the start of a line and belongs to the goal above it. Above the first point, or after a blank line behind the
 * last one, it is the check of every goal without its own. Lines outside the points are rules. Sub-points, code and paragraphs belong to their point.
 * -> { goals: [{ text, check }], rules: [line], check, ticked?, whole? }      whole = numbered lines were read as one goal. check '' of a goal = "check: none": it wins over a check for all, and over the one that the goal had
 */
export function parseGoals(text) {
  let rows = scan(String(text ?? '').normalize('NFC').replace(/[\u200b\ufeff]/g, '').replace(/\r\n?|[\v\u2028\u2029]/g, '\n').split('\n')), tops = points(rows);
  if (!tops) { const r = unfold(rows); tops = r && points(r); if (tops) rows = r; }
  if (!tops) {
    let check = null, goal = false; const kept = [], rules = []; rows.forEach((r, i) => {
      const c = !r.used && check === null && checkAt(rows, i); if (c) { check = c.command; if (c.more) kept.push(c.more); }
      else if (r.rule !== undefined && (check || goal)) { if (r.rule) rules.push(r.rule); r.used = true; }
      else if (!r.used) { kept.push(r.raw); goal ||= !!r.t && r.rule === undefined; }      // "Rules:" behind the goal. In front of it nobody knows where the rules end: then it is all one goal
    });
    return { goals: [{ text: named(kept.join('\n').trim(), check), check }].filter(g => g.text), rules: eight(rules), check: null, ...(rows.filter(r => !r.used && ['num', 'head'].includes(r.mark?.kind)).length > 1 ? { whole: true } : {}) };
  }
  const goals = [], rules = [], end = rows.findLastIndex(r => tops.has(r)); let check = null, at = null, gap = false, wide = false, heads = [], fresh = false, next = false;
  for (const r of rows.toReversed()) { if (!r.t) continue; r.leads = next && !tops.has(r) && !r.code && r.rule === undefined && (HASH.test(r.t) || GOALS.test(r.t) || !!(bold(r.t) && !bold(r.t)[3]) || /[:：]$/.test(r.t)) && !CHECK.test(r.t); next = tops.has(r) || r.leads; }      // a heading: a point comes right behind it
  rows.forEach((r, i) => {
    if (r.used) return; if (!r.t && !r.code) { gap = true; return; }
    if (r.rule !== undefined) { at = null; gap = false; if (r.rule) rules.push(r.rule); return; }
    if (tops.has(r)) { at = { lines: [r.mark.rest], check: null, col: r.in + r.mark.width, all: HASH.test(r.t), tick: r.mark.tick, heads }; goals.push(at); gap = fresh = false; return; }
    if (r.leads) { const h = GOALS.test(bare(r.t)) ? [] : [bare(r.t).replace(/[:：]$/, '').trimEnd()]; heads = fresh ? [...heads, ...h] : h; fresh = true; at = null; gap = false; return; }
    if (at && !at.all && !r.code && r.in < 2) {      // a line at the left edge: more of the point, or words about all of it?
      if (i > end && HASH.test(r.t)) at = null; else if (gap && !SUB.test(r.t) && r.mark?.kind !== 'alpha') { if (i < end) wide = true; else if (wide) wide = false; else at = null; }
    }
    const c = (at ? at.check : check) === null && checkAt(rows, i, tops); if (c) { if (at) at.check = c.command; else check = c.command; if (!c.more) { gap = false; return; } }
    const words = c ? c.more : null; if (at) at.lines.push(...(gap ? [''] : []), words ?? indent(r.raw, at.col)); else rules.push(words ?? (r.mark?.kind === 'bullet' ? r.mark.rest : bare(r.t))); gap = false;
  });
  for (const g of goals) g.text = named(g.lines.join('\n').trim(), g.check);
  const full = goals.filter(g => g.text && !g.tick), ticked = goals.filter(g => g.tick).length, left = full.map(g => ({ text: g.heads.length ? `${g.text}\n(under the heading "${g.heads.join(', ')}")` : g.text, check: g.check }));
  for (const g of goals) if (!g.text && !full.some(x => x.heads === g.heads)) rules.push(...g.heads);      // a heading over nothing
  return { goals: left, rules: eight(rules), check: check || null, ...(ticked ? { ticked } : {}) };
}
/** New words for one goal. When its old words would be read as a list, a rule or a check, they are details of it, and so are the new ones: only a "check:" line that is new says something about the goal. */
export function reread(text, old) {
  const was = parseGoals(old); if (was.goals.length === 1 && was.goals[0].text === old.trim()) return parseGoals(text);
  const had = old.split('\n').map(l => l.trim()), lines = String(text).trim().split(/\r?\n/), i = lines.findLastIndex(l => CHECK.test(l.trim()) && !had.includes(l.trim())), [c] = parseGoals('x\n' + (lines[i] ?? '')).goals, words = lines.filter((_, k) => k !== i).join('\n').trim() + c.text.slice(1);
  return { goals: [{ text: words, check: c.check }].filter(g => g.text), rules: [], check: null };
}
/** Words that a sentence has and a command has not. The first word may be a program (where, no). */
const SPEECH = /\s(?:the|an|is|are|was|were|be|been|has|have|had|can|cannot|must|should|will|not?|any|every|that|this|than|when|while|with|without|after|before|of|der|die|das|den|dem|ein|eine[nmr]?|ist|sind|wird|werden|kann|muss|soll|nicht|keine?|ohne|mit|nach|vor|wenn|im|le|la|les|une?|est|sont|ne|pas|sans|avec|après)(?=[\s.,:!?]|$)/i;
/** Words behind "check:" that are no command. A known program that is missing here stays a check: the goal may install it. */
const isSentence = c => { const w = c.split(/\s+/); return /^\p{Script=Han}{2}/u.test(c) || (w.length >= (SPEECH.test(c) ? 3 : 4) && !/[&|;<>$=]|(?:^|\s)-/.test(c) && !/^(?:npm|npx|pnpm|yarn|bun|deno|node|python\d?|py|pytest|cargo|dotnet|docker|mvn|gradle|php|uv|poetry|ctest)\s|^(?:ba|z|power)?sh(?:ell)?\s\S*[./\\]/.test(c) && w.filter(x => /^["'(]?\p{L}[\p{L}'’-]*[.,:!?"')]*$/u.test(x)).length >= w.length * .75); };
/** Each check is looked at when it is typed, while the person is there. plan = planCommand of check-runner.mjs in this folder. A sentence goes into the words of the goal, a command that cannot run is named. */
export function tryChecks(words, plan) {
  const seen = new Map(), cannot = {}, said = []; let { rules, check } = words;
  const sentence = c => {      // "sort by date works" and "make sure that it works" start programs, "bundle exec rake test" has none here: only a missing program makes words without SPEECH a sentence
    if (!c) return false; if (c.length > LONG) return isSentence(c) && !!said.push(c);      // else refuse() says it
    const name = /^(?:cd\s.*?(?:&&|;)\s*)?\S*/.exec(c)[0], plain = !/[&|;<>^%$`"'\n]/.test(c.slice(name.length)), p = (plain && seen.get(name)) || plan(c); if (plain) seen.set(name, p);      // 200 points with one program: looked for once
    if ((p.cause === 'missing-program' || SPEECH.test(c)) && isSentence(c)) return !!said.push(c); if (p.error && !p.fixable) cannot[c] = p.error; return false;
  };
  const goals = words.goals.map(g => { if (!sentence(g.check)) return g; const alone = named('', g.check); return { text: g.text.includes(alone) ? g.text.replace(alone, () => g.check) : `${g.text}\nThis must be true: ${g.check}`, check: null }; });
  if (sentence(check)) { rules = eight([...rules, `This must be true: ${check}`]); check = null; }
  return { ...words, goals, rules, check, cannot, said };
}
/** Why these words cannot be goals. Nothing is cut: a card has to fit into a small model with room to work. */
export function refuse({ goals, rules, check, ticked }) {
  if (!goals.length) return ticked ? 'Every point of this list is ticked. Write a goal that is still open.' : 'Write the goal behind /goal.';
  const i = goals.findIndex(g => g.text.length > MAX), all = rules.join('\n').length, long = (who, n) => `${who} ${n} characters, ${MAX} fit. Put the long part into a file of the project and name that file.`;
  const wide = [check, ...goals.map(g => g.check)].find(c => c?.length > LONG); if (wide) return `A check has ${wide.length} characters, ${LONG} fit. Put it into a script and name the script.`;
  return i >= 0 ? long(goals.length > 1 ? `Goal ${i + 1} has` : 'The goal has', goals[i].text.length) : all > MAX ? long('The rules have', all) : null;
}
/** The line about pictures that came with /goal or /goal edit. most: older ones had to go, so many are left. */
export const picturesGo = (n, most = 0) => (most ? [line('Only the newest {0} pictures go along.', most)] : n ? [line(n > 1 ? 'The {0} pictures go along.' : 'The picture goes along.', n)] : []);
/** What the person reads after /goal, in lines of say.mjs. before = the run had goals already, n = the number of the last new one, wait = another chat has the turn, again = the run was stopped and goes on with it, kept = rules of a finished list are among them. */
export function answerLines({ goals, rules, check, ticked, whole, cannot = {}, said = [] }, { before = false, n = goals.length, wait = false, again = false, kept = false, seek = null, pictures = 0 } = {}) {
  const many = goals.length, first = quote(goals[0].text.split('\n')[0], 60), name = i => n - many + i + 1, code = c => `\`${c}\``, own = goals.map((g, i) => [i, g.check]).filter(x => x[1]), none = goals.map((g, i) => i).filter(i => !(goals[i].check ?? check)), few = (a, most = 10, by = ', ') => a.slice(0, most).join(by) + (a.length > most ? ` and ${a.length - most} more` : '');
  const out = [before ? (many > 1 ? line('Added as goals {0} to {1}. The first of them: "{2}".', name(0), n, first) : line('Added as goal {0}.', n))
    : many > 1 ? line(wait ? '{0} goals are set. The first one waits for the goal of another chat: "{1}".' : '{0} goals are set. The first one starts now: "{1}".', many, first) : line(wait ? 'The goal is set. It waits for the goal of another chat.' : 'The goal is set. It starts now.')], put = (...x) => out.push(line(...x));
  out.push(...picturesGo(pictures));
  if (again) put('The list goes on.');
  if (whole) put('The numbered lines were read as one goal.');
  const one = many === 1 && goals[0].check !== null ? goals[0].check : check; if (one) put('Check: {0}.', code(one));
  if (many > 1) { for (const [i, c] of own.slice(0, 3)) put('Goal {0}: {1}.', name(i), code(c)); if (own.length > 3) put('More goals with a check of their own: {0}.', own.length - 3); }
  for (const [c, why] of Object.entries(cannot).slice(0, 3)) put('The check {0} cannot run now: {1}', code(c), line(why));
  if (said.length) put('Behind "check:" stands a sentence, no command. The model reads it, the app cannot run it.');
  if (none.length) { const then = 'The app then says "Please look" instead of "Reached".'; if (none.length < many) put(`No check for goal${none.length > 1 ? 's' : ''} {0}. ${then}`, few(none.map(name))); else put(`No check. ${then}`); }
  if (none.some(i => NEAR.test(goals[i].text))) put('"check:" counts only at the start of a line.');
  if (rules.length) put('Rules for every goal: "{0}".', few([...new Set(rules.flatMap(r => r.split('; ')))].map(r => quote(r, 60)), 20, ' / '));
  if (kept) put('Rules of the list before are among them. /goal clear drops them.');
  if (seek) put(seek);
  if (ticked) put('Left out, because they are ticked: {0}.', ticked);
  return out;
}
/** Nothing but filler behind a command: "stop it, please" is the command, "stop the old server" is a goal. "Stop, I need the PC" talks to the app too. */
const ALONE = /^(?:(?:(?:the|my|your|these|current)\s+)*(?:goals?|list|run|task|work|agent|model)\b|(?:all(?:es)?|everything|it|this|that|them|working|running|doing|stop|here|there|hier|for|right|now|away|at once|today|jetzt|sofort|mal|please|bitte|thanks|danke|immediately)\b|[\s.!?…。！？,])*$/i, TALK = /^\s*[,.!]+\s*(?:i|we|it|that|this|you|ich|wir|es|das|du)\b/i, THING = /^(?:integration|delivery|deployment|testing|builds?)\b/i;
const ACT = /^(?:(?:please|bitte|ok(?:ay)?|(?:can|could|would|will) you|kannst du)[\s,]+)*(status|pause|resume|clear|complete|continue|stop|(stopp(?:en?)?|cancel|abort|halt|quit|exit|wait|enough|anhalten|aufhören|abbrechen|abbruch|arrête[rz]?|停止|停))(?![\p{L}\p{N}_])([\s\S]*)$/iu;
/** "Stop after this goal": the open one ends normally, then the run rests. */
const AFTER = /^(?:(?:please|bitte)[\s,]+)?(?:(?:stop|pause|halt)\s+after(?:\s+(?:this|the|that|current)(?:\s+(?:current\s+)?(?:goal|one))?)?|nach\s+diesem\s+(?:ziel\s+)?(?:stopp?(?:en)?|aufhören|anhalten|pausieren)|(?:stopp?e?|hör|höre|halte)\s+nach\s+diesem(?:\s+ziel)?(?:\s+(?:auf|an))?)(?:[\s,]+(?:please|bitte))?[\s.!]*$/i;
/** open = a goal is being worked on (else "edit the readme" is a goal). looks = the app can search the next goal by itself; until then the words are one goal. */
export function commandOf(text, { open = true, looks = false } = {}) {
  const t = String(text ?? '').trim(); if (!t) return { word: 'status' }; if (AFTER.test(t)) return { word: 'after' };
  const [, act, halt, after] = ACT.exec(t) ?? [], a = halt ? 'stop' : act?.toLowerCase();
  if (a === 'complete' && !/^(?:\s*(?:the\s+)?goal|\s*(?:it|now|please)|[\s.!])*$/i.test(after)) return { word: 'new', rest: t };      // "complete the list" is work
  if (a && (ALONE.test(after) || (a === 'stop' && open && TALK.test(after)))) return { word: a === 'continue' && !looks ? 'resume' : a };
  const [, first, rest] = /^([a-z]+)([\s\S]*)$/i.exec(t) ?? [null, '', ''], w = first.toLowerCase(), more = rest.trim();
  if (w === 'edit' && open && /^\s+\S/.test(rest)) return { word: 'edit', rest: more };
  if (w === 'continuous' && /^\s+\S/.test(rest) && !THING.test(more)) return { word: looks ? 'continuous' : 'new', rest: more };
  return { word: 'new', rest: t };
}
