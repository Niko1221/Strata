/**
 * All chat answers of one window travel on that window's event stream.
 *
 * A browser opens at most six connections to one host. The event stream holds one, and every running chat held one more, so with five chats running
 * nothing was left for Stop, an approval or a save. A page that asks for it (/api/events?chat=1) gets a channel. A chat request that names the
 * channel is answered at once with a short JSON receipt, and its frames follow as `chat-frame` events. A request that names no channel, or one that
 * is gone, is answered on its own connection as before.
 *
 * One broken connection must not end every answer. The frames are numbered (the event's `id`), the newest ones are kept, and a channel outlives its
 * connection for a while: the page connects again, names the last frame it has, and the answers go on after it.
 */
import { EventEmitter } from 'node:events';
import { randomUUID } from 'node:crypto';
import { stoppedReading } from './util.mjs';

export const CHANNEL_HEADER = 'x-strata-channel';
export const STREAM_HEADER = 'x-strata-stream';
/** How long a channel waits for its page. The page gives up after the same time (src/lib/client.ts). */
const KEEP_MS = 30_000;
/** Characters of the newest frames that are kept for a page that comes back. */
const KEEP_CHARS = 2 * 1024 * 1024;
const STREAM_ID = /^[\w-]{1,64}$/;

/** What a chat route uses of a ServerResponse: write, end, destroy, 'finish' and 'close', writableEnded, writableLength, destroyed. */
class CarriedResponse extends EventEmitter {
  writableEnded = false;
  destroyed = false;
  headersSent = true;
  #channel;
  #id;
  #rest = '';
  constructor(channel, id) { super(); this.#channel = channel; this.#id = id; }
  get writableLength() { return this.#channel.res?.writableLength ?? 0; }
  /** The page has no connection at the moment. It may come back, or its window is gone. */
  get away() { return !this.#channel.res; }
  /** Another page owns this turn now. A page that is away must learn it before it reads what it missed, or both would save the chat. */
  taken() { if (this.away) this.#channel.taken.add(this.#id); }
  #send(part) { this.#channel.send(`{"s":"${this.#id}",${part}}`); }
  write(chunk) {
    if (this.writableEnded || this.destroyed) return false;
    const lines = (this.#rest + chunk).split('\n');
    this.#rest = lines.pop();
    for (const line of lines) if (line.trim()) this.#send(`"f":${line}`);   // one JSON object per line already: not parsed again
    return true;
  }
  end(chunk) {
    if (this.writableEnded || this.destroyed) return this;
    if (chunk) this.write(chunk);
    if (this.#rest.trim()) this.write('\n');
    this.writableEnded = true;
    this.#send('"end":true');
    this.emit('finish'); this.emit('close');
    return this;
  }
  /** The window stopped reading (writeFrame): its connection closes, and the page connects again when it wakes up. */
  destroy() { this.#channel.res?.destroy(); return this; }
  /** The page went away or let go of this answer. */
  leave() {
    if (this.writableEnded || this.destroyed) return;
    this.destroyed = true;
    this.emit('close');
  }
}

class Channel {
  id = randomUUID();
  streams = new Map();
  dropped = new Set();
  taken = new Set();
  res = null;
  waiting = null;
  seq = 0;
  #kept = [];
  #chars = 0;
  send(data) {
    const text = `event: chat-frame\nid: ${this.id}:${++this.seq}\ndata: ${data}\n\n`;
    this.#kept.push(text); this.#chars += text.length;
    while (this.#chars > KEEP_CHARS) this.#chars -= this.#kept.shift().length;
    if (this.res && stoppedReading(this.res)) this.res.destroy(); else this.res?.write(text);
  }
  has(seen) { return seen <= this.seq && this.seq - seen <= this.#kept.length; }
  /** Goes on, on this connection, after the frame `seen`. */
  carry(res, seen) {
    const before = this.res;
    this.res = res; clearTimeout(this.waiting);
    before?.destroy();
    res.write(`event: chat-channel\nid: ${this.id}:${seen}\ndata: ${JSON.stringify({ id: this.id, taken: [...this.taken] })}\n\n`);
    this.taken.clear();
    for (const text of this.#kept.slice(this.#kept.length - (this.seq - seen))) res.write(text);
  }
}

export function createChatChannels() {
  const channels = new Map();
  const close = channel => {
    channels.delete(channel.id); clearTimeout(channel.waiting);
    const { res } = channel; channel.res = null;
    res?.destroy();   // a page that is still there connects again and learns that its answers are gone
    for (const s of [...channel.streams.values()]) s.leave();
  };
  return {
    /** `res`: an open event stream (EventHub.add). `last`: the newest event id the page has, when it had a channel before. */
    join(res, last) {
      const [, id, n] = /^([\w-]{1,64}):(\d{1,15})$/.exec(last ?? '') ?? [], seen = Number(n);
      let channel = channels.get(id);
      if (channel && !channel.has(seen)) { close(channel); channel = null; }
      channel ??= new Channel();
      channels.set(channel.id, channel);
      res.carriesChats = true;                                               // EventHub.send: a long catch-up may wait for a moment
      res.once('close', () => {
        if (channel.res !== res) return;
        channel.res = null;
        channel.waiting = setTimeout(close, KEEP_MS, channel); channel.waiting.unref?.();
      });
      channel.carry(res, channel.seq && seen);
    },
    /** Where a chat route writes from now on: the window's channel, or `res` itself. Call it in place of res.writeHead. */
    open(req, res, headers) {
      const channel = channels.get(req.headers[CHANNEL_HEADER]), id = req.headers[STREAM_HEADER];
      if (!channel || !STREAM_ID.test(id ?? '') || channel.streams.has(id)) { res.writeHead(200, headers); return res; }
      const out = new CarriedResponse(channel, id);
      channel.streams.set(id, out);
      out.once('close', () => channel.streams.delete(id));
      const receipt = JSON.stringify({ stream: id });
      res.writeHead(200, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(receipt), 'cache-control': 'no-store' });
      res.end(receipt);
      res.carried = out;                                                     // serveRequest ends it when the route throws
      if (channel.dropped.delete(id)) setImmediate(() => out.leave());        // let go of before the route came this far
      return out;
    },
    /** The page no longer wants this answer (no `id`: the page closes). What that means for the turn is the route's own 'close' handler, as with a closed connection. */
    drop(channelId, id) {
      const channel = channels.get(channelId);
      if (channel && id === undefined) { close(channel); return true; }
      if (!channel || !STREAM_ID.test(id ?? '')) return false;
      const out = channel.streams.get(id);
      if (out) { out.leave(); return true; }
      if (channel.dropped.size >= 64) channel.dropped.delete(channel.dropped.values().next().value);   // the oldest: its request never came
      channel.dropped.add(id);
      return false;
    },
    get size() { return channels.size; },
  };
}
