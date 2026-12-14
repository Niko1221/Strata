"""The read-only server client, as the Python code uses it: every request goes through the Rust program strata-client
(terminal/crates/strata-client), which holds the address rules, the bounded HTTP request, the telemetry sanitizer and the saved
connections. `strata status`, `monitor`, `logs`, `connection` and `config` are that code too, run by bin/strata itself."""

from __future__ import annotations

from strata_control import native_helpers

#: Seconds the program gets beyond the request's own timeout (start-up, TLS).
SLACK = 5.0


class ClientError(Exception):
    """No telemetry to show. `exit_code`: 3 no answer or an HTTP failure, 4 a rejected credential, 5 an answer that is not
    Strata telemetry (or a server too old to have /v1/telemetry)."""

    def __init__(self, message: str, exit_code: int = 3):
        super().__init__(message)
        self.exit_code = exit_code


def _object(value: object) -> bool:
    return isinstance(value, dict)


def _call(command: str, args: list[str], timeout: float, credential: str | None, own_credential: bool) -> dict:
    """One strata-client command. A refusal with code 2 is a bad argument (ValueError), any other a ClientError."""
    env = {"STRATA_CLIENT_CREDENTIAL": credential or ""} if own_credential else None
    try:
        return native_helpers.call("client", command, args, validate=_object, timeout=timeout + SLACK, env=env)
    except native_helpers.HelperError as exc:
        if exc.code == 2:
            raise ValueError(exc.message) from None
        raise ClientError(exc.message, exc.code) from None


def server_url(raw: str) -> str:
    """A server root (`http(s)://host[:port]`), without credentials, path, query or fragment; plain HTTP only to this
    computer. ValueError otherwise."""
    if not isinstance(raw, str):
        raise ValueError("URL must be an http(s) server root")
    url = _call("url", [raw], 3.0, None, False).get("url")
    if not isinstance(url, str):
        raise ClientError("strata-client gave no address", 5)
    return url


def snapshot(*, url: str | None = None, connection: str | None = None, credential_env: str | None = None,
             timeout: float | None = None) -> tuple[str, dict]:
    """(base URL, sanitized v1 snapshot) of the server the CLI would read: --url, a saved connection, STRATA_URL or STRATA_CONNECTION,
    or the default; the credential from the environment variable that names it."""
    args = [f"{key}={value}" for key, value in (("url", url), ("connection", connection), ("credential_env", credential_env),
                                                ("timeout", timeout)) if value is not None]
    answer = _call("snapshot", args, timeout or 3.0, None, False)
    if not isinstance(answer.get("base_url"), str) or not isinstance(answer.get("snapshot"), dict):
        raise ClientError("strata-client gave no snapshot", 5)
    return answer["base_url"], answer["snapshot"]


class Endpoint:
    """One server at `root` with the caller's own credential (None: none) and a request timeout."""

    def __init__(self, root: str, credential: str | None = None, timeout: float = 3.0):
        if not 0 < timeout <= 30:
            raise ValueError("timeout must be between 0 and 30 seconds")
        self.root = server_url(root)
        self.credential = credential
        self.timeout = timeout

    @property
    def base_url(self) -> str:
        return self.root

    def snapshot(self) -> dict:
        """The sanitized v1 telemetry."""
        answer = _call("snapshot", [f"url={self.root}", f"timeout={self.timeout}"], self.timeout, self.credential, True)
        if not isinstance(answer.get("snapshot"), dict):
            raise ClientError("strata-client gave no snapshot", 5)
        return answer["snapshot"]

    def get(self, path: str) -> dict:
        """One JSON object from a read-only path (/health, /metrics, /v1/status, /v1/telemetry)."""
        return _call("get", [f"url={self.root}", f"path={path}", f"timeout={self.timeout}"], self.timeout, self.credential, True)
