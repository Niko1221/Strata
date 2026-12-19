"""Passwords and key passphrases. Kept in the system's own store (macOS Keychain, Windows Credential Manager) when
the optional `keyring` package is present and the user asks to remember them; otherwise only in memory for as long
as RigBench runs. Never written to the settings file."""
from __future__ import annotations

import sys

try:
    import keyring  # optional; bundled in the desktop app
except Exception:  # noqa: BLE001
    keyring = None

SERVICE = "RigBench"
_mem: dict[str, str] = {}


def key(ssh: dict) -> str:
    return f"{ssh.get('user') or ''}@{ssh.get('host')}:{ssh.get('port') or 22}"


def store_name() -> str | None:
    """What the user would call the place a remembered secret goes, or None when there is none."""
    if keyring is None:
        return None
    try:
        backend = type(keyring.get_keyring()).__name__.lower()
    except Exception:  # noqa: BLE001
        return None
    if "fail" in backend or "null" in backend:
        return None
    if sys.platform == "darwin":
        return "the Keychain"
    if sys.platform.startswith("win"):
        return "Windows Credential Manager"
    return "the system keyring"


def get(ssh: dict) -> str | None:
    k = key(ssh)
    if k in _mem:
        return _mem[k]
    if store_name():
        try:
            value = keyring.get_password(SERVICE, k)
        except Exception:  # noqa: BLE001
            value = None
        if value:
            _mem[k] = value
        return value
    return None


def put(ssh: dict, secret: str, remember: bool) -> bool:
    """Returns True when the secret was saved in the system store."""
    k = key(ssh)
    _mem[k] = secret
    if remember and store_name():
        try:
            keyring.set_password(SERVICE, k, secret)
            return True
        except Exception:  # noqa: BLE001
            return False
    return False


def forget(ssh: dict) -> None:
    k = key(ssh)
    _mem.pop(k, None)
    if store_name():
        try:
            keyring.delete_password(SERVICE, k)
        except Exception:  # noqa: BLE001
            pass
