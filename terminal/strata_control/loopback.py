"""HTTP calls to this computer's own servers (127.0.0.1, localhost, ::1) never go through a proxy.

`urllib.request.urlopen` follows the system proxy (HTTP_PROXY, the Windows registry, a PAC file). A school or office PC sends
`http://127.0.0.1:PORT/health` to that proxy, which cannot reach it, and Strata then reports a healthy server as "did not answer".
Everything that talks to a local server uses `urlopen` below; any other address is passed on unchanged.
"""

from __future__ import annotations

import http.client
import urllib.error
import urllib.request
from urllib.parse import urlsplit

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_LOCAL = {"127.0.0.1", "localhost", "::1"}


def is_loopback(url: str) -> bool:
    try:
        return (urlsplit(url).hostname or "").lower() in _LOCAL
    except ValueError:
        return False


def urlopen(request, timeout: float | None = None):
    url = request if isinstance(request, str) else request.full_url
    if is_loopback(url):
        try:
            return _OPENER.open(request, timeout=timeout)
        except http.client.HTTPException as exc:
            # What answered is not an HTTP server (R2: while an engine restarts and nothing listens, a connect to a port in the
            # ephemeral range can connect the socket to ITSELF on Windows and read its own request back as BadStatusLine
            # 'GET /health HTTP/1.1'). That is "not ready yet", the same as a refused connection, never a crash.
            raise urllib.error.URLError(f"{type(exc).__name__}: {exc}") from None
    return urllib.request.urlopen(request, timeout=timeout)
