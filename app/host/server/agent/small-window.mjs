/**
 * The tool list of a chat. All tools of the app are about 28 KB, 6,700 tokens. Up to a window of 40K a request carries only what almost every task needs; a larger local window
 * carries all of them, without those of tool servers when these are many. find_tools names the rest and brings a tool in, with the others of its server: each change of the
 * list makes a model server read the whole chat again.
 */
import { CHARS_PER_TOKEN } from './context-budget.mjs';

export const SMALL_WINDOW = 40_960;
const CORE = new Set(['read', 'read_batch', 'glob', 'grep', 'edit', 'write', 'bash', 'pwsh', 'job_output', 'job_kill', 'todo_write', 'ask_user_question', 'present', 'read_image',
  'result_range', 'skill', 'web_search', 'web_fetch', 'find_tools']);
const HELPERS = ['subagent', 'send_message', 'list_agents', 'interrupt_agent', 'list_subagent_models'];
/** What the app adds itself. Other tool servers were connected by the person: their tools stay in the list while they are short (in characters). */
const APP_SERVER = /^mcp__(?:browser|strata-(?:memory|visual-browser))__/;
const PERSON_ROOM = 5000;
/** What tools of servers may take of the window: one server, and all together. Most providers refuse a request with more than 128 tools. */
const ONE_SERVER = 0.08, ALL_SERVERS = 0.2, MOST_TOOLS = 128;

const isMcp = name => name.startsWith('mcp__'), serverOf = name => name.split('__')[1];
const listed = (names, most) => names.slice(0, most).join(', ') + (names.length > most ? ` and ${names.length - most} more` : '');
const found = new WeakMap();

/** So many tools of tool servers that a larger window leaves them out as well. */
export function manyServerTools(tools, window) {
  const some = tools.filter(t => isMcp(t.name));
  return some.length > 12 || (some.length > 0 && Buffer.byteLength(JSON.stringify(some)) > window * 0.42);
}

/** What this chat used and what its searches found, as { names, used } in that order, from its whole log: a restart changes nothing. A summary, behind which
 * the model server reads everything anew anyway, forgets what was only found. */
export function openedTools(session) {
  if (!Array.isArray(session?.log)) return [];
  const seen = found.get(session) ?? { at: 0, steps: [], used: new Set() };
  found.set(session, seen);
  for (; seen.at < session.log.length; seen.at++) {
    const event = session.log[seen.at], { name, message, source } = event?.data ?? {};
    if (event?.type === 'tool/call' && !seen.used.has(name)) { seen.used.add(name); seen.steps.push({ names: [name], used: true }); }
    else if (event?.type === 'tool/result' && !message?.isError && session.log[event.sourceEventSeqs?.[0]]?.data?.name === 'find_tools') {
      try { seen.steps.push({ names: JSON.parse(message.content[0].text).tools.map(String), used: false }); } catch { /* an old preview, no hits */ }
    } else if (event?.type === 'user/message' && source?.kind === 'compact-checkpoint') seen.steps = seen.steps.filter(s => s.used);
  }
  return seen.steps;
}

/** `all`: the tools of the chat. `shown`: the same, as the view of the route words them. `opened`: see openedTools. Each step only adds behind what is there; only when there is no
 * room do the oldest tools that nobody used make place, in the moment in which the list changes anyway. */
export function toolList(all, shown, { window, opened = [], helper = false, small = true } = {}) {
  if (!all?.some(t => t.name === 'find_tools')) return shown;
  const words = new Map([...all, ...shown].map(t => [t.name, t])), servers = new Map(), stays = name => (small ? CORE.has(name) : !isMcp(name));
  for (const { name } of all) if (isMcp(name)) servers.set(serverOf(name), [...(servers.get(serverOf(name)) ?? []), name]);
  const length = new Map([...words].map(([name, tool]) => [name, JSON.stringify(tool).length])), size = names => names.reduce((n, name) => n + length.get(name), 0);
  const list = all.filter(t => stays(t.name));
  let open = new Map(helper && small ? [['send_message', true]] : []), room = small ? PERSON_ROOM : 0;   // name -> used, or there from the start
  for (const names of servers.values()) {
    if (!APP_SERVER.test(names[0]) && size(names) <= room) { room -= size(names); names.forEach(name => open.set(name, true)); }
  }
  /** The tools of which some must go when these are there too: this server takes too much, or all servers do, or there are too many tools. */
  const tooBig = (server, more = []) => {
    const now = new Set([...open.keys(), ...more]), mcp = [...now].filter(isMcp), its = mcp.filter(n => serverOf(n) === server), share = part => part * window * CHARS_PER_TOKEN;
    if (server && size(its) > share(ONE_SERVER)) return its;
    return (server && size(mcp) > share(ALL_SERVERS)) || list.length + now.size > MOST_TOOLS ? mcp : null;
  };
  for (const { names, used } of opened) names.filter(name => words.has(name) && !stays(name)).forEach((name, i) => {
    if (open.has(name)) { if (used) open.set(name, true); return; }
    const server = isMcp(name) && serverOf(name), group = HELPERS.includes(name) || name === 'subagent_fork' ? [name, ...HELPERS].filter(n => words.has(n)) : [name], before = new Map(open);
    for (const n of server && !tooBig(server, servers.get(server)) ? servers.get(server) : group) if (!open.has(n)) open.set(n, false);
    if (used) open.set(name, true);
    for (let some; (some = tooBig(server)?.filter(n => !names.includes(n)));) {
      const old = some.find(n => !open.get(n)) ?? (list.length + open.size > MOST_TOOLS && some[0]);
      if (!old) break;
      open.delete(old);
    }
    if (server && !used && i && tooBig(server)) open = before;   // what was used and the best hit of a search come in anyway
  });
  const rest = all.map(t => t.name).filter(name => !stays(name) && !open.has(name));
  const others = [...rest.filter(name => !isMcp(name)),
    ...[...servers].map(([server, names]) => [server, names.filter(name => rest.includes(name)).map(name => name.split('__').slice(2).join('__'))]).filter(([, names]) => names.length)
      .map(([server, names]) => (small ? `${server} (${listed(names, 6)})` : 'mcp__' + server))];
  return [...list.map(t => t.name === 'find_tools' && others.length ? { ...t, description: `${t.description} ${small ? 'Not in this list, search by name before use' : 'Search to enable'}: ${listed(others, 40)}.` } : words.get(t.name)),
    ...[...open.keys()].map(name => words.get(name))];
}
