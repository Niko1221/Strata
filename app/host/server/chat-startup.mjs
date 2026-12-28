import { randomUUID } from 'node:crypto';

/**
 * The packaged shell can open the same loopback listener during a long
 * migration. The regular API is attached only after verification. No profile
 * paths or exception text are interpolated into this pre-UI document.
 */
export function libraryStartup(server, { port, host, packaged }) {
  const local = packaged && host === '127.0.0.1';
  let status = {}, failure, retry, started = false;
  const nonce = randomUUID();
  function handler(req, res) {
    res.setHeader('cache-control','no-store');
    res.setHeader('content-security-policy',"default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'");
    if (req.headers.host !== host + ':' + port) return res.writeHead(403).end();
    if (req.method === 'POST' && req.url === '/retry-' + nonce && retry) {
      const wake = retry;
      retry = null;
      failure = null;
      status = {};
      res.writeHead(303, {location:'/'}).end();
      wake();
      return;
    }
    if (req.method !== 'GET') return res.writeHead(503).end();
    if (req.url === '/api/health') {
      res.writeHead(200,{'content-type':'application/json'});
      return res.end(JSON.stringify({ok:true, uptimeSec:process.uptime(),ready:false,library:failure ? 'blocked' : 'upgrading'}));
    }
    if (req.url.split('?')[0] !== '/') return res.writeHead(503,{'retry-after':'2'}).end();
    const total = Number(status.total) || 0;
    const done = Math.min(total,Number(status.done) || 0);
    const heading = failure ? 'Couldn’t open your chat library' : 'Preparing your chats';
    const detail = failure === 'disk-full' ? 'Free some space on this drive, then try again.' :
      failure === 'EBUSY' ? 'Another program is using the file with your chats. Close it or wait a moment, then try again.' :
      failure === 'permission' ? 'Check that Strata can write to your data folder, then try again.' :
      failure ? 'Keep your data folder intact. Check the Strata log before trying again.' :
      total ? done + ' of ' + total + ' conversations checked' : 'Checking saved conversations…';
    res.writeHead(200,{'content-type':'text/html; charset=utf-8'});
    res.end(`<!doctype html><html lang="en"><head><meta charset="utf-8">
      ${failure ? '' : '<meta http-equiv="refresh" content="2">'}
      <title>Strata</title><style>:root{color-scheme:light dark;font:15px system-ui}
      body{margin:0;display:grid;min-height:100vh;place-items:center}
      main{width:min(380px,85vw)}h1{font-size:21px;font-weight:550}
      progress{width:100%;accent-color:currentColor}p{opacity:.8;line-height:1.55}
      button{padding:7px 16px;font:inherit;border-radius:8px}</style></head>
      <body><main><h1>${heading}</h1><p role="status">${detail}</p>
      ${failure ? '<form method="post" action="/retry-' + nonce + '"><button>Try again</button></form>' :
        '<progress aria-label="Preparing chats" ' + (total ? 'max="' + total + '" value="' + done + '"' : '') + '></progress>'}
      </main></body></html>`);
  }
  function show() {
    if (!local || started) return;
    started = true;
    server.on('request', handler);
    server.listen(port, host);
  }
  return {
    progress(value) {
      status = value;
      if (value.phase === 'copy' && value.total >= 32) show();
    },
    retry(error) {
      if (!local || error.code === 'chat-busy') throw error;
      failure = error.code || 'other';
      console.error('[strata] Could not open chat library', error);
      show();
      return new Promise(resolve => { retry = resolve; });
    },
    finish(listener, ready) {
      server.off('request',handler);
      server.on('request',listener);
      if (!started) server.listen(port,host,ready);
      else if (server.listening) ready();
      else server.once('listening',ready);
    },
  };
}
