/**
 * Sentences of the app for the person. The host writes English; the page shows each one in the person's language by its key (the English
 * sentence with {0} for what changes, an entry of src/locales). A text of several sentences carries them as `said`.
 */
export const fill = (template, values = []) => String(template).replace(/\{(\d+)\}/g, (_, i) => String(values[Number(i)]?.text ?? values[Number(i)] ?? ''));

/** One sentence: { text, key, values }. A value may be a sentence itself. */
export const line = (key, ...values) => ({ text: fill(key, values), key, ...(values.length ? { values } : {}) });

/** A command whose signs the page would read as Markdown ("node --test tests/*.mjs") stands there as code. */
const asCode = value => (typeof value === 'string' ? (/[*$]|\]\(/.test(value) && !value.includes('`') ? '`' + value + '`' : value) : value?.key ? coded(value) : value);
const coded = l => (l.values?.some(v => asCode(v) !== v) ? line(l.key, ...l.values.map(asCode)) : l);
/** The fields of a `delta` frame that says these sentences. `mark` stands around them (the * of a closing line), but not where one of them holds code or that sign. */
export function says(lines, { before = '\n\n', after = '', mark = '' } = {}) {
  const said = lines.map(coded), text = said.map(l => l.text).join(' ');
  if (text.includes('*') || said.some((l, i) => l !== lines[i])) mark = '';
  return { text: before + mark + text + mark + after, said };
}

/** The sentences a frame carries: its list, or the frame's own key. */
export const linesOf = frame => frame.said ?? (frame.key ? [{ text: String(frame.text ?? '').trim(), key: frame.key, ...(frame.values?.length ? { values: frame.values } : {}) }] : []);
