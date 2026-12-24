// A checkpoint replaces only the next request's prompt. The transcript stays intact.
const price = text => 8 + Math.ceil(Buffer.byteLength(text, 'utf8') / 3);
export { price as plainTokenEstimate };
export async function compactPlain({ history, message, context, used, ratio, summarize, signal }) {
  if (!Number.isSafeInteger(context) || context < 2048 || history.length < 3 ||
      history.some(row => typeof row?.content !== 'string' || !['user','assistant'].includes(row.role))) return null;
  const threshold = Math.floor(context * Math.min(.8, Math.max(.6, ratio)));
  const input = price(message), total = history.reduce((n,row) => n + price(row.content), 0);
  const measured = Number.isSafeInteger(used) && used > 0 && used <= context ? used : total;
  if (measured + input < threshold) return null;
  const density = Math.max(1, measured / Math.max(1,total));
  const target = Math.floor(context * .2);
  // Keep whole recent exchanges. Never cut a final user question away from its answer.
  let cut = history.length, tail = 0;
  while (cut > 0) {
    let start = cut - 1;
    while (start > 0 && history[start].role !== 'user') start--;
    const tokens = history.slice(start,cut).reduce((n,row) => n + price(row.content), 0);
    if (cut < history.length && (tail + tokens) * density > target / 2) break;
    tail += tokens;
    cut = start;
  }
  const room = Math.floor((target - input - 96) / density) - tail;
  if (cut < 2 || room < 64 || total - tail < room) return null;
  const limit = Math.min(4096, room);
  signal?.throwIfAborted();
  const content = (await summarize(history.slice(0,cut), limit))?.trim();
  signal?.throwIfAborted();
  if (!content || price(content) > room || price(content) >= total - tail) return null;
  const summary = '[Earlier conversation summary]\n' + content;
  return { summary, count: cut, history: [{role:'assistant', content:summary}, ...history.slice(cut)] };
}
