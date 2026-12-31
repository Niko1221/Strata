import { useMemo, useRef, useState } from 'react';
import { clockTime, duration, tokens } from '../lib/format';
import { tr } from '../lib/i18n';
import { instanceLabel } from '../lib/runtime-models';
import {
  inProgress,
  recordedDuration,
  requestStatus,
  requestView,
  type RequestFilter,
  type RequestSort,
} from '../lib/serving-requests';
import { cancelRequest } from '../lib/store';
import type { RuntimeModels, ServeRequest, ServingState } from '../lib/types';
import { CopyBtn } from './CopyBtn';
import { SearchField, useListWindow } from './ListTools';
import { Btn, Dialog, Empty, ErrorNotice, Icon, Seg, Select } from './ui';
import '../styles/serving-requests.css';

function usage(r: ServeRequest) {
  switch (r.usageSource) {
    case 'reported':
      return tr('Reported by model');
    case 'demo':
      return tr('Simulated');
    case 'estimated':
      return tr('Estimated');
    default:
      return tr('Usage unavailable');
  }
}
function tokenPair(r: ServeRequest, exact = false) {
  if (r.tokensIn == null && r.tokensOut == null) return '—';
  const display = (n: number | null) => (exact ? (n ?? '—') : tokens(n));
  return `${display(r.tokensIn)} / ${display(r.tokensOut)}`;
}
function elapsed(r: ServeRequest) {
  const ms = recordedDuration(r);
  return ms === null ? '—' : duration(ms);
}
function Status({ row }: { row: ServeRequest }) {
  const status = requestStatus(row);
  return (
    <span className="request-status" data-state={status === 'Cancelled' ? 'cancelled' : row.state}>
      {tr(status)}
    </span>
  );
}

function Details({ row, offline, close }: { row?: ServeRequest; offline: boolean; close: () => void }) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  async function stop() {
    if (!row || pending || offline || row.cancelRequested || !inProgress(row)) return;
    setError('');
    setPending(true);
    try {
      await cancelRequest(row.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPending(false);
    }
  }
  const cancellable = row && inProgress(row) && row.cancellable !== false;
  return (
    <Dialog
      open
      className="request-detail"
      title={tr('Request details')}
      onClose={close}
      actions={
        <>
          <Btn onClick={close} data-initial-focus>
            {tr('Close')}
          </Btn>
          {cancellable && (
            <Btn variant="danger" icon="stop" disabled={pending || row.cancelRequested || offline} onClick={stop}>
              {pending || row.cancelRequested ? tr('Cancelling…') : tr('Cancel {0}', [row.id])}
            </Btn>
          )}
        </>
      }
    >
      {row ? (
        <div className="request-detail__content">
          <div className="request-heading" role="status">
            <h3 className="h3">
              {row.client} ·{' '}
              <time dateTime={row.at} title={row.at}>
                {clockTime(row.at)}
              </time>
            </h3>
            <Status row={row} />
          </div>
          {row.error && requestStatus(row) !== 'Cancelled' && (
            <ErrorNotice message={row.error} next={tr('Check the client connection and try the request again.')} />
          )}
          {error && cancellable && (
            <ErrorNotice message={error} onDismiss={() => setError('')} onRetry={offline ? undefined : stop} />
          )}
          {offline && (
            <p className="small muted" role="status">
              {tr('API status unknown')}
            </p>
          )}
          <div className="request-identity">
            <span>
              <small>{tr('Request ID')}</small>
              <code dir="auto">{row.id}</code>
            </span>
            <CopyBtn text={row.id} label="Request ID" title="Copy request ID" size={16} />
          </div>
          <dl>
            <div>
              <dt>{tr('Endpoint')}</dt>
              <dd dir="auto">{row.endpoint}</dd>
            </div>
            <div>
              <dt>{tr('Model ID')}</dt>
              <dd dir="auto">{row.model}</dd>
            </div>
            <div>
              <dt>{tr('Tokens in / out')}</dt>
              <dd dir="ltr">{tokenPair(row, true)}</dd>
            </div>
            <div>
              <dt>{tr('Usage source')}</dt>
              <dd>{usage(row)}</dd>
            </div>
            <div>
              <dt>{tr('Recorded duration')}</dt>
              <dd>{elapsed(row)}</dd>
            </div>
          </dl>
          <p className="xs muted">{tr('Prompt text is not retained in this request log.')}</p>
        </div>
      ) : (
        <p role="status">{tr('This request is no longer retained in the session log.')}</p>
      )}
    </Dialog>
  );
}

export function ServingRequests({
  serving,
  runtime,
  offline,
}: {
  serving: ServingState;
  runtime: RuntimeModels | null;
  offline: boolean;
}) {
  const [filter, setFilter] = useState<RequestFilter>('all');
  const [sort, setSort] = useState<RequestSort>('at');
  const [query, setQuery] = useState('');
  const [model, setModel] = useState('all');
  const [selectedId, select] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const section = useRef<HTMLElement>(null);
  const multiple = runtime && runtime.instances.length > 1;
  if (model !== 'all' && (!multiple || !runtime.instances.some(i => i.id === model))) setModel('all');
  const term = query.trim().toLowerCase();
  const list = useListWindow(JSON.stringify([model, filter, sort, term]));
  const { matches, counts } = useMemo(
    () => requestView(serving.requests, model, filter, term, sort),
    [serving.requests, model, filter, term, sort],
  );
  const hasLog = serving.requests.length > 0;
  const selected = selectedId ? serving.requests.find(r => r.id === selectedId) : undefined;
  function clear() {
    setFilter('all');
    setModel('all');
    setQuery('');
    input.current?.focus();
  }
  function close() {
    select(null);
    // The trigger can disappear while a filtered request finishes or ages out.
    if (!matches.slice(0, list.end).some(r => r.id === selectedId)) requestAnimationFrame(() => section.current?.focus());
  }
  const sortBy = (key: RequestSort, label: string) => (
    <th scope="col" aria-sort={sort === key ? 'descending' : 'none'}>
      <button type="button" onClick={() => setSort(key)}>
        {label}
        {sort === key && <Icon name="arrow-up" size={12} />}
      </button>
    </th>
  );

  return (
    <section id="serving-requests" tabIndex={-1} ref={section} className="request-section" aria-labelledby="request-heading">
      <div className="request-heading">
        <h2 className="h3" id="request-heading">
          {tr('Requests')}
        </h2>
        {hasLog && (
          <span className="small muted">
            {tr('{0} active · {1} queued · {2} completed · {3} failed', [
              counts.generating,
              counts.queued,
              counts.done,
              counts.error,
            ])}
          </span>
        )}
      </div>
      {!hasLog ? (
        <Empty
          icon="activity"
          title={tr('No requests yet')}
          body={tr(
            offline || !serving.running || serving.pauseServing || !runtime?.instances.length
              ? 'Requests appear here when a client or Strata chat uses the API.'
              : 'Send a message from a connected app to see its status here.',
          )}
        />
      ) : (
        <>
          <div className="request-filters">
            <Seg
              value={filter}
              ariaLabel={tr('Request status filter')}
              options={[
                { value: 'all', label: 'All' },
                { value: 'active', label: 'Active' },
                { value: 'done', label: 'Done' },
                { value: 'error', label: 'Errors' },
              ]}
              onChange={setFilter}
            />
            {multiple && (
              <Select
                ariaLabel={tr('Serving model filter')}
                value={model}
                options={[
                  { value: 'all', label: 'All models' },
                  ...runtime.instances.map(i => ({ value: i.id, label: instanceLabel(i) })),
                ]}
                onChange={setModel}
              />
            )}
            <SearchField
              inputRef={input}
              label={tr('Search requests')}
              placeholder={tr('Search requests…')}
              value={query}
              onChange={setQuery}
            />
          </div>
          {matches.length ? (
            <div ref={list.root}>
              <div className="request-log">
                <table aria-label={tr('Requests')}>
                  <thead>
                    <tr>
                      {sortBy('at', tr('Time'))}
                      <th scope="col">{tr('Client / endpoint')}</th>
                      <th scope="col">{tr('Model ID')}</th>
                      <th scope="col">{tr('Status')}</th>
                      <th scope="col">{tr('Tokens in / out')}</th>
                      {sortBy('durationMs', tr('Duration'))}
                    </tr>
                  </thead>
                  <tbody>
                    {matches.slice(0, list.end).map(r => (
                      <tr
                        data-list-item
                        key={r.id}
                        className="serving-req-row"
                        onClick={e => {
                          e.currentTarget.querySelector('button')?.focus({ preventScroll: true });
                          select(r.id);
                        }}
                      >
                        <td>
                          <button type="button" aria-label={tr('View request {0}', [r.id])} title={r.at}>
                            <time dateTime={r.at}>{clockTime(r.at)}</time>
                            <small dir="auto">{r.id}</small>
                          </button>
                        </td>
                        <td>
                          <bdi>{r.client}</bdi>
                          <small dir="auto">{r.endpoint}</small>
                        </td>
                        <td>
                          <span>{tr('Model ID')}</span>
                          <code dir="auto">{r.model}</code>
                        </td>
                        <td>
                          <Status row={r} />
                        </td>
                        <td>
                          <span>{tr('Tokens in / out')}</span>
                          <bdi dir="ltr">{tokenPair(r)}</bdi>
                          <small>{usage(r)}</small>
                        </td>
                        <td>
                          <span>{tr('Duration')}</span>
                          {elapsed(r)}
                          <Icon name="chevron" size={12} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {list.more(matches.length)}
            </div>
          ) : (
            <Empty
              icon="search"
              title={tr('No matching requests')}
              body={tr('Try another filter or client name.')}
              action={<Btn onClick={clear}>{tr('Clear filters')}</Btn>}
            />
          )}
        </>
      )}
      {selectedId && <Details row={selected} offline={offline} close={close} />}
    </section>
  );
}
