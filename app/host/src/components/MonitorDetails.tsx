import { useState, type RefObject } from 'react';
import { duration, tokens } from '../lib/format';
import { tr, localeTag } from '../lib/i18n';
import { requestStatus, completed } from '../lib/monitor-display';
import { hasReading } from '../lib/monitor-hardware';
import { requestSummary } from '../lib/monitor-summary';
import type { ApiKeyMetrics, MonitorState, QueueEntry, ServeRequest } from '../lib/types';
import { Bar, Btn, Icon, Select } from './ui';

const number = (n?: number | null, digits = 0) =>
  hasReading(n) ? n.toLocaleString(localeTag(), { minimumFractionDigits: digits, maximumFractionDigits: digits }) : '—';
const rowKey = (row: ServeRequest) => JSON.stringify([row.instanceId, row.id, row.at]);
const pageSize = 12;

export function MonitorRequests({
  data,
  multiple,
  sectionRef,
}: {
  data: MonitorState;
  multiple: boolean;
  sectionRef: RefObject<HTMLElement | null>;
}) {
  const { requests = [], totals } = data;
  const [filter, setFilter] = useState('all');
  const [limit, setLimit] = useState(pageSize);
  const [anchor, setAnchor] = useState('');
  const filtered = filter === 'all' ? requests : requests.filter((r) => requestStatus(r) === filter);
  const offset = anchor
    ? Math.max(
        0,
        filtered.findIndex((r) => rowKey(r) === anchor),
      )
    : 0;
  const rows = filtered.slice(offset, offset + limit);
  const hit = rows.some((r) => hasReading(r.hitRate) || hasReading(r.pcieShare));
  const hasClients = rows.some((r) => !!r.client && r.client !== 'Native engine');
  const options = ['Error', 'Stopped', 'Max tokens'].filter((status) => filter === status || requests.some((r) => requestStatus(r) === status));
  const cols = [
    'Time',
    'Status',
    ...(hasClients ? ['Client'] : []),
    ...(multiple ? ['Model'] : []),
    'Prompt',
    'Reused',
    'Output',
    'Tok/s',
    ...(hit ? ['VRAM hit rate'] : []),
    'Duration',
  ];
  const promptSpeed = totals.promptMs ? totals.uncachedTokens / (totals.promptMs / 1000) : null;
  const outputSpeed = totals.decodeMs ? totals.tokensOut / (totals.decodeMs / 1000) : null;
  function reset(value: string) {
    setFilter(value);
    setLimit(pageSize);
    setAnchor('');
    sectionRef.current?.scrollIntoView({ block: 'nearest' });
  }
  return (
    <section className="st-card monitor-requests" ref={sectionRef} tabIndex={-1} aria-label={tr('Recent requests')}>
      <div className="mon-row">
        <h2>
          <Icon name="clock" />
          {tr('Recent requests')}
        </h2>
        {offset > 0 && (
          <Btn size="sm" onClick={() => reset(filter)} icon="arrow-up">
            {tr('{0} new requests', [number(offset)])}
          </Btn>
        )}
        {options.length > 0 && (
          <Select
            ariaLabel={tr('Filter requests')}
            value={filter}
            options={[{ value: 'all', label: 'All requests' }, ...options.map((value) => ({ value, label: value }))]}
            onChange={reset}
          />
        )}
      </div>
      {!rows.length ? (
        <p className="small muted">{tr('No requests yet')}</p>
      ) : (
        <table className="monitor-request-table">
          <thead>
            <tr>
              {cols.map((label) => (
                <th key={label} scope="col">
                  {tr(label)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const when = Date.parse(r.at),
                status = requestStatus(r);
              const cells = [
                Number.isFinite(when) ? new Date(when).toLocaleTimeString(localeTag()) : '—',
                <span className="request-status" data-status={status}>
                  {tr(status)}
                </span>,
                ...(hasClients ? [r.client || '—'] : []),
                ...(multiple ? [r.model] : []),
                number(r.tokensIn),
                number(r.cachedTokens),
                number(r.tokensOut),
                number(r.tps, 1),
                ...(hit
                  ? [
                      <>
                        {hasReading(r.hitRate) ? number(r.hitRate * 100, 1) + '%' : '—'}
                        {hasReading(r.pcieShare) && <small className="muted"> · {number(r.pcieShare * 100, 1)}% PCIe</small>}
                      </>,
                    ]
                  : []),
                hasReading(r.durationMs) && r.durationMs >= 0 ? duration(r.durationMs) : '—',
              ];
              return (
                <tr key={rowKey(r)}>
                  {cells.map((value, i) => (
                    <td key={cols[i]} data-field={cols[i]}>
                      <small className="mon-mobile muted" aria-hidden="true">
                        {tr(cols[i])}
                      </small>
                      {value}
                      {i === 1 && (r.usageSource === 'estimated' || r.usageSource === 'demo') && (
                        <small className="muted"> {tr(r.usageSource === 'demo' ? 'Illustrative' : 'Estimated')}</small>
                      )}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {(limit > pageSize || filtered.length > limit) && (
        <div className="mon-pagination">
          {filtered.length > offset + limit && (
            <Btn
              size="sm"
              onClick={() => {
                setAnchor(rowKey(rows[0]));
                setLimit((n) => n + pageSize);
              }}
            >
              {tr('Show more')} · {number(filtered.length - offset - limit)}
            </Btn>
          )}
          {limit > pageSize && (
            <Btn size="sm" variant="ghost" onClick={() => reset(filter)}>
              {tr('Show fewer')}
            </Btn>
          )}
        </div>
      )}
      {totals.requests > 1 && filter === 'all' && (
        <p className="small muted">
          {requestSummary(
            {
              requests: totals.requests,
              output: outputSpeed,
              reading: promptSpeed,
              reused: totals.cachedTokens,
            },
            { number, tokens },
          )}
        </p>
      )}
    </section>
  );
}

export function MonitorCaches({ data }: { data: MonitorState }) {
  const { expertCache: expert, conversationCache: cache, mcp, requests = [] } = data;
  const last = requests.find(completed);
  const reused = cache?.lastReused ?? last?.cachedTokens,
    prompt = cache?.lastPrompt ?? last?.tokensIn;
  const knownExpert = ['engine', 'demo'].includes(expert.source ?? '') && hasReading(expert.used);
  const servers = mcp?.servers ?? [];
  const labels: Record<string, string> = { ready: 'Connected', starting: 'Starting', failed: 'Failed', stopped: 'Stopped', idle: 'Waiting' };
  return (
    <>
      {(knownExpert || cache || hasReading(reused)) && (
        <div className="st-card mon-cache">
          {knownExpert && (
            <section>
              <h2>
                <Icon name="experts" />
                {tr('Expert cache')}
              </h2>
              <p>
                {tr('Experts in VRAM')} · {number(expert.used)}
                {expert.total > 0 && ' / ' + number(expert.total)}
                {hasReading(expert.memoryGb) && ' · ' + number(expert.memoryGb, 1) + ' GB'}
              </p>
              {expert.total > 0 && <Bar value={(100 * expert.used) / expert.total} label={tr('Experts in VRAM')} />}
            </section>
          )}
          {(cache || hasReading(reused)) && (
            <section>
              <h2>
                <Icon name="chat" />
                {tr('Conversation cache')}
                {cache?.enabled === false && <small>{tr('Disabled')}</small>}
              </h2>
              <p>
                {hasReading(reused) && hasReading(prompt)
                  ? tr('{0} of {1} prompt tokens reused', [number(reused), number(prompt)])
                  : tr('Cache details appear when the engine reports prompt reuse.')}
              </p>
              {hasReading(cache?.requestsReused) && hasReading(cache?.requests) && (
                <p className="muted small">
                  {tr('{0} of {1} requests reused prompt tokens', [number(cache.requestsReused), number(cache.requests)])}
                </p>
              )}
              {cache?.enabled && (
                <details>
                  <summary>{tr('Parked conversations')}</summary>
                  <dl>
                    <div>
                      <dt>{tr('Parked conversations')}</dt>
                      <dd>
                        {number(cache.parked)}
                        {cache.slots ? ' / ' + number(cache.slots) : ''}
                      </dd>
                    </div>
                    <div>
                      <dt>{tr('Their memory (RAM)')}</dt>
                      <dd>
                        {number(cache.memoryGb, 1)}
                        {cache.budgetGb ? ' / ' + number(cache.budgetGb, 1) : ''} GB
                      </dd>
                    </div>
                    {hasReading(data.totals.cachedTokens) && (
                      <div>
                        <dt>{tr('Reused since start')}</dt>
                        <dd>{number(data.totals.cachedTokens)}</dd>
                      </div>
                    )}
                    <div>
                      <dt>{tr('Parked / restored')}</dt>
                      <dd>
                        {number(cache.parks)} / {number(cache.restores)}
                        {cache.evictions ? ' · ' + tr('{0} evicted', [number(cache.evictions)]) : ''}
                      </dd>
                    </div>
                    {cache.lastEvent && (
                      <div>
                        <dt>{tr('Last switch')}</dt>
                        <dd>
                          {tr(cache.lastEvent === 'parked' ? 'Parked' : 'Restored')}
                          {hasReading(cache.lastTokens) && ' · ' + number(cache.lastTokens)}
                          {cache.lastAt ? ' · ' + new Date(cache.lastAt * 1000).toLocaleTimeString(localeTag()) : ''}
                        </dd>
                      </div>
                    )}
                  </dl>
                  <p className="small muted">
                    {tr('Parked conversations resume from their saved state. The oldest is removed when the cache fills.')}
                  </p>
                </details>
              )}
            </section>
          )}
        </div>
      )}
      {servers.length > 0 && (
        <details className="st-card monitor-mcp">
          <summary>
            <Icon name="tool" />
            {tr('MCP servers')} ·{' '}
            {tr('{0} tools · {1} of {2} servers connected', [
              number(mcp?.tools),
              number(servers.filter((server) => server.state === 'ready').length),
              number(servers.length),
            ])}
          </summary>
          {servers.map((server, index) => (
            <section key={server.name + index}>
              <div className="mon-row">
                <strong>{server.name}</strong>
                <span>{tr(labels[server.state] ?? server.state)}</span>
              </div>
              <p className="small muted">{[server.transport, server.info?.name, server.info?.version].filter(Boolean).join(' · ')}</p>
              {server.error && <p className="inline-error">{tr(server.error)}</p>}
              {!!server.tools?.length && (
                <details>
                  <summary>
                    {tr('Tools')} · {number(server.tools.length)}
                  </summary>
                  <ul>
                    {server.tools.map((tool) => (
                      <li key={tool.name}>
                        {tool.name}
                        {tool.description && <span className="muted"> · {tool.description}</span>}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </section>
          ))}
        </details>
      )}
    </>
  );
}

/** G-33 (#10258, #11627, #11634): Active client & waiting request queue table in arrival order. */
export function MonitorQueue({
  entries,
  omitted = 0,
  multiple = false,
}: {
  entries: QueueEntry[];
  omitted?: number;
  multiple?: boolean;
}) {
  if (!entries.length && omitted <= 0) return null;
  const waitingCount = entries.filter((e) => e.state === 'queued').length + omitted;
  return (
    <section className="st-card monitor-queue" aria-label={tr('Active clients and waiting queue')}>
      <div className="mon-row">
        <h2>
          <Icon name="layers" />
          {tr('Active clients and waiting queue')}
        </h2>
        <span className="small muted">
          {waitingCount > 0 ? tr('{0} waiting', [number(waitingCount)]) : tr('{0} active', [number(entries.length)])}
        </span>
      </div>
      {entries.length > 0 && (
        <table className="monitor-queue__table">
          <thead>
            <tr>
              <th scope="col">#</th>
              <th scope="col">{tr('Client')}</th>
              {multiple && <th scope="col">{tr('Model')}</th>}
              <th scope="col">{tr('State')}</th>
              <th scope="col">{tr('Wait')}</th>
            </tr>
          </thead>
          <tbody>
            {entries.map((entry, idx) => (
              <tr key={entry.id}>
                <td className="num">{idx + 1}</td>
                <td>{entry.client}</td>
                {multiple && <td>{entry.model || '—'}</td>}
                <td>
                  <span className="request-status" data-status={entry.state === 'generating' ? 'Generating' : 'Waiting'}>
                    {tr(entry.state === 'generating' ? 'Generating' : 'Waiting')}
                  </span>
                </td>
                <td className="num">{hasReading(entry.waitMs) && (entry.waitMs ?? 0) >= 0 ? duration(entry.waitMs!) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {omitted > 0 && <p className="small muted">{tr('+{0} more waiting', [number(omitted)])}</p>}
    </section>
  );
}

/** G-34 (#7067 / V-10): Read-only per-API-key usage & slot limits card (display names / masked hints only, never raw keys). */
export function MonitorApiKeys({ apiKeys }: { apiKeys: ApiKeyMetrics }) {
  const { slots, entries, unlisted } = apiKeys;
  if (!entries.length && !unlisted) return null;
  const showSlots = hasReading(slots) || entries.some((e) => hasReading(e.limit) || hasReading(e.reserved));
  const showTotals = entries.some((e) => hasReading(e.requests) || hasReading(e.tokensIn) || hasReading(e.tokensOut));
  return (
    <section className="st-card monitor-api-keys" aria-label={tr('API key usage')}>
      <div className="mon-row">
        <h2>
          <Icon name="shield" />
          {tr('API key usage')}
        </h2>
        {hasReading(slots) && <span className="small muted">{tr('{0} slots total', [number(slots)])}</span>}
      </div>
      <table className="monitor-api-keys__table">
        <thead>
          <tr>
            <th scope="col">{tr('Key')}</th>
            <th scope="col">{tr('Active')}</th>
            {showSlots && <th scope="col">{tr('Limit')}</th>}
            {showTotals && <th scope="col">{tr('Requests')}</th>}
            {showTotals && <th scope="col">{tr('Prompt')}</th>}
            {showTotals && <th scope="col">{tr('Output')}</th>}
          </tr>
        </thead>
        <tbody>
          {entries.map((entry) => (
            <tr key={entry.name}>
              <td>{entry.name}</td>
              <td className="num">{number(entry.active)}</td>
              {showSlots && (
                <td className="num">
                  {hasReading(entry.limit) ? number(entry.limit) : '—'}
                  {hasReading(entry.reserved) && (entry.reserved ?? 0) > 0 && (
                    <small className="muted"> · {tr('{0} reserved', [number(entry.reserved)])}</small>
                  )}
                </td>
              )}
              {showTotals && <td className="num">{number(entry.requests)}</td>}
              {showTotals && <td className="num">{number(entry.tokensIn)}</td>}
              {showTotals && <td className="num">{number(entry.tokensOut)}</td>}
            </tr>
          ))}
          {unlisted && (
            <tr>
              <td className="muted">{tr('(other keys)')}</td>
              <td className="num">{number(unlisted.active)}</td>
              {showSlots && <td className="num">{hasReading(unlisted.limit) ? number(unlisted.limit) : '—'}</td>}
              {showTotals && <td className="num">—</td>}
              {showTotals && <td className="num">—</td>}
              {showTotals && <td className="num">—</td>}
            </tr>
          )}
        </tbody>
      </table>
    </section>
  );
}
