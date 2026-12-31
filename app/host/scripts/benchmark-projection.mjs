/** The last part of benchmark-harness.mjs: the same known tools at several windows. No model calls, no override of the window. */
import assert from 'node:assert/strict';
import { SMALL_WINDOW, toolList } from '../server/agent/small-window.mjs';

const core = ['find_tools', 'read', 'write', 'edit', 'subagent', 'workflow', 'send_message', 'read_image', 'web_search', 'read_batch'];
const extensions = Array.from({ length: 162 }, (_, i) => 'mcp__office' + Math.floor(i / 6) + '__report' + i);

/** `projectRequest`: the one of the overlay that is measured. */
export function syntheticProjection(projectRequest) {
  const tools = [...core, ...extensions].map(name => ({ name, description: 'Synthetic tool for ' + name, parameters: { type: 'object', properties: {} } }));
  return [8192, 16384, 32768, 65536, 131072].map(window => {
    const visible = toolList(tools, projectRequest({ tools, messages: [] }, window).tools, { window, small: window <= SMALL_WINDOW || tools.length > 128 });
    assert.ok(visible.some(t => t.name === 'read') && visible.some(t => t.name === 'find_tools'));
    // So many tools always get the short list. It keeps the first servers of the person, up to 5,000 characters.
    const servers = visible.filter(t => t.name.startsWith('mcp__'));
    assert.ok(servers.length > 0 && servers.reduce((n, t) => n + JSON.stringify(t).length, 0) <= 5000, `${servers.length} tools of servers`);
    return { window, available: tools.length, inline: visible.length, projectedBytes: Buffer.byteLength(JSON.stringify(visible)) };
  });
}
