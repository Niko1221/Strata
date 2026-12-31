/**
 * Warnings and errors of the Harness go to stderr. After its start upstream keeps them in memory only, so harness.log held nothing but the address line.
 * The host keeps the last pieces of stderr, removes the secrets it knows and writes harness.log (harness-runtime.mjs).
 */
import { inspect } from 'node:util';
export const name = 'strata-log';
/** Two lines are the same when only times, counts and ids differ. A number behind HTTP, status or code is a reason (401, 502) and stays. */
export const sameLine = text => text.replace(/(?<![\w+-])(?=[\w+-]*\d)[\w+-]{20,}=*|\b(?<!\b(?:HTTP|status|code)\W{1,4})(?:\d\w*|\w*\d{4,}\w*|(?=\w*\d)(?:[0-9a-f]{4,}|\w{11,})\b)/gi, '#');
export function apply(ctx) {
  const servers = new Map();   // tool server -> the state the log names last
  const show = ({ ts, name: from, type, args }) => {
    let text = args.map(a => typeof a === 'string' ? a : inspect(a, { depth: 3 })).join(' ').slice(0, 4000);
    // A server that stays down is tried again for ever: one line for each change, not two for each try.
    const [, server, what] = /^(mcp-client\(.*?\)): (connection attempt failed|connection failed; retrying|connection lost|reconnected)/.exec(text) ?? [];
    if (server) {
      const state = what === 'connection attempt failed' ? sameLine(text) : what;
      if (what === 'connection failed; retrying' || servers.get(server) === state) return;
      servers.set(server, state);
      if (what === 'connection attempt failed') text += ' (tried again until it works; the next line about this server says when something changes)';
    } else if (type !== 'warn' && type !== 'error') return;
    // One message is one line on the way to the host, which puts the line ends back: between them lines of other programs could come.
    process.stderr.write(`${new Date(ts ?? Date.now()).toISOString()} ${type} ${from}: ${text}`.replaceAll('\n', '\v') + '\n');
  };
  for (const message of [...(ctx.logger.buffer ?? [])]) show(message);   // what was said before this plugin was loaded
  ctx.logger.exporter({ levels: { default: 2 }, export: show });
}
