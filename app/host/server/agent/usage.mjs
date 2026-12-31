/** Per-reply counters. Never retain the prompt, output, tool arguments or a global request log. */
import { promptTokensOf, usageOfEvent } from './context-budget.mjs';

const count = n => Number.isSafeInteger(n) && n >= 0;
const tokens = n => count(n) ? n : 0;

function reading(usage) {
  if (!count(usage?.inputTokens) || !count(usage?.outputTokens)) return null;
  const read = tokens(usage.cacheReadTokens), write = tokens(usage.cacheWriteTokens);
  const input = promptTokensOf({ inputTokens: usage.inputTokens, cacheReadTokens: read, cacheWriteTokens: write });
  const output = usage.outputTokens;
  if (!count(input + output) || input + output === 0) return null;
  return { input, output, read, write, readKnown: count(usage.cacheReadTokens), writeKnown: count(usage.cacheWriteTokens) };
}

/** One meter per serial session follow. session-follow already filters replayed chunk indexes and event sequences.
 * A request can appear twice, live and as the following assistant/message or assistant/attempt.
 * Consume the durable reading only when the live usage was missed, for example on reconnect. */
export class UsageMeter {
  requests = 0;
  reported = 0;
  input = 0;
  output = 0;
  read = 0;
  write = 0;
  readReports = 0;
  writeReports = 0;
  retries = 0;
  compactions = 0;
  summaryTokens = 0;
  summariesReported = 0;
  #live = false;
  #failed;

  live(usage) {
    const sample = reading(usage);
    if (!sample) return null;
    this.#live = true;
    return this.#record(sample);
  }

  #record(sample) {
    this.requests++;
    if (sample) {
      this.reported++;
      this.input += sample.input;
      this.output += sample.output;
      this.read += sample.read;
      this.write += sample.write;
      if (sample.readKnown) this.readReports++;
      if (sample.writeKnown) this.writeReports++;
    }
    return sample;
  }

  event(event) {
    const d = event.data ?? {};
    if (event.type === 'compaction/start') this.compactions++;
    if (event.type === 'compaction/summary') {
      const summary = reading(d.usage);
      if (summary) {
        this.summaryTokens += summary.input + summary.output;
        this.summariesReported++;
      }
    }
    if (event.type !== 'assistant/message' && event.type !== 'assistant/attempt') return null;
    // A failed attempt alone isn't a retry. The same step must actually run again.
    if (this.#failed && this.#failed.turn === d.turn && this.#failed.step === d.step) this.retries++;
    this.#failed = event.type === 'assistant/attempt' && Number.isInteger(d.turn) && Number.isInteger(d.step)
      ? { turn: d.turn, step: d.step } : null;
    const live = this.#live;
    this.#live = false;
    return live ? null : this.#record(reading(usageOfEvent(event)));
  }

  /** Parent-only totals retain their original meaning. Helpers and summary work are disjoint additional costs. */
  snapshot({ children = [], recoveryPrompts = 0, firstTextMs } = {}) {
    let helperRequests = 0, helperReported = 0, helperTokens = 0;
    let { retries, compactions, summaryTokens, summariesReported } = this;
    for (const { cp } of children) {
      const meter = cp.usage;
      helperRequests += meter.requests;
      helperReported += meter.reported;
      helperTokens += meter.input + meter.output;
      retries += meter.retries;
      compactions += meter.compactions;
      summaryTokens += meter.summaryTokens;
      summariesReported += meter.summariesReported;
    }
    if (!this.requests && !helperRequests && !compactions && !summariesReported) return {};
    return { agentUsage: {
      requests: this.requests, reported: this.reported,
      ...(this.reported || helperReported || summariesReported
        ? { reportedTokens: this.input + this.output + helperTokens + summaryTokens } : {}),
      ...(this.readReports ? { cacheReads: this.read, readReports: this.readReports } : {}),
      ...(this.writeReports ? { cacheWrites: this.write, writeReports: this.writeReports } : {}),
      ...(this.requests && this.readReports === this.requests ? { freshInput: this.input - this.read } : {}),
      ...(helperRequests ? { helperRequests, helperReported, helperTokens } : {}),
      ...(compactions ? { compactions } : {}),
      ...(summariesReported ? { summaryTokens, summariesReported } : {}),
      ...(retries || recoveryPrompts ? { retries: retries + recoveryPrompts } : {}),
      ...(count(firstTextMs) ? { firstTextMs } : {}),
    } };
  }
}
