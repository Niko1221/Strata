"""Three ways a feed host can be unreachable, for the callers that must say NOTHING at a launch (lane NET; the owner's rule: every online check skips
silently when this computer is offline or the server is not there).

    for kind in net_dead.KINDS:
        with net_dead.dead_feed(kind) as source:
            ...call the code with `source` as the update feed...

* "offline": no name resolves (a computer with no network at all): the lookup fails at once.
* "refused": a local port nobody listens on (a firewall that refuses, a proxy that is down).
* "never answers": a server that accepts the connection and never sends a byte; the rule's windows (12 s, then 30 s) are scaled down so the test
  takes a second or two, and every call that gives its own window gets the same scaled one.
"""
from __future__ import annotations

import contextlib
import os
import socket
from unittest import mock

from strata_control import fetch
from tests.terminal.test_net_rule import BlackHole, refused_port

KINDS = ("offline", "refused", "never answers")
WINDOW = (0.3, 0.6)
PROXIES = ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")


@contextlib.contextmanager
def no_name_resolution():
    """A computer with no name service: every lookup of a name other than this computer fails at once, as with no network (loopback addresses and
    "localhost" still resolve). In this process the lookup is replaced; strata-fetch, a child process, gets no proxy, so it looks names up itself,
    and the tests ask it only for names that never resolve (`.invalid`)."""
    import ipaddress
    real = socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        text = str(host).strip("[]").lower() if host is not None else ""
        try:
            local = text in ("", "localhost") or ipaddress.ip_address(text).is_loopback
        except ValueError:
            local = False
        if local:
            return real(host, *args, **kwargs)
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    with mock.patch.object(socket, "getaddrinfo", lookup), mock.patch.dict(os.environ):
        for name in PROXIES:
            os.environ.pop(name, None)
        yield


@contextlib.contextmanager
def dead_feed(kind: str):
    """Yield a feed address that is unreachable in the way `kind` says. Every request gets the same scaled window, whatever tries its caller gives."""
    assert kind in KINDS, kind
    real_request = fetch.request

    def scaled(url, **kw):
        kw["tries"] = WINDOW
        return real_request(url, **kw)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(fetch, "request", scaled))
        stack.enter_context(mock.patch.dict(fetch.RULE, {"tries": list(WINDOW), "gap": 0.05}))
        fetch.GIVEN_UP.clear()
        if kind == "offline":
            stack.enter_context(no_name_resolution())
            yield "https://strata-feed.example.invalid/strata-feed.json"
        elif kind == "refused":
            yield f"http://127.0.0.1:{refused_port()}/strata-feed.json"
        else:
            hole = BlackHole()
            try:
                yield f"http://127.0.0.1:{hole.port}/strata-feed.json"
            finally:
                hole.close()
        fetch.GIVEN_UP.clear()
