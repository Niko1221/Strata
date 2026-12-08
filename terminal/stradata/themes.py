"""The colour themes of the in-terminal app: Stradata's own, Textual's built-in ones, and the ones the person saved.

A theme is a few colours (primary, secondary, accent, background, surface, panel, foreground, warning, error, success)
and whether it is dark.  A saved theme lives in the settings file under "custom_themes" and is checked here, so a damaged
entry is skipped instead of stopping the app.
"""
from __future__ import annotations

import re

#: Stradata's own themes: name -> colours.  "stradata" is the default.
OWN_THEMES: dict[str, dict] = {
    "stradata": {"primary": "#14b8a6", "secondary": "#0ea5e9", "accent": "#f59e0b", "foreground": "#e5e7eb", "background": "#0b0f14",
                 "surface": "#111821", "panel": "#16212c", "warning": "#f59e0b", "error": "#ef4444", "success": "#22c55e", "dark": True},
    "stradata-light": {"primary": "#0f766e", "secondary": "#0369a1", "accent": "#b45309", "foreground": "#111827", "background": "#f7f7f5",
                       "surface": "#ffffff", "panel": "#e8eef0", "warning": "#b45309", "error": "#b91c1c", "success": "#15803d", "dark": False},
    "amber-crt": {"primary": "#ffb000", "secondary": "#ff8c00", "accent": "#ffd27a", "foreground": "#ffcc66", "background": "#120b00",
                  "surface": "#1a1000", "panel": "#241700", "warning": "#ffd27a", "error": "#ff5f40", "success": "#c8ff60", "dark": True},
    "matrix": {"primary": "#00ff66", "secondary": "#00cc55", "accent": "#b3ffcc", "foreground": "#9dffb8", "background": "#000700",
               "surface": "#000f04", "panel": "#001a08", "warning": "#ccff00", "error": "#ff3355", "success": "#00ff66", "dark": True},
    "radeon-red": {"primary": "#ed1c24", "secondary": "#ff6b6b", "accent": "#ffffff", "foreground": "#f1f1f1", "background": "#0d0d0f",
                   "surface": "#16161a", "panel": "#202026", "warning": "#ffb347", "error": "#ff4040", "success": "#43d17a", "dark": True},
    "deep-ocean": {"primary": "#38bdf8", "secondary": "#818cf8", "accent": "#2dd4bf", "foreground": "#dbeafe", "background": "#020617",
                   "surface": "#0b1226", "panel": "#111c38", "warning": "#fbbf24", "error": "#f87171", "success": "#34d399", "dark": True},
    "synthwave": {"primary": "#ff2a6d", "secondary": "#05d9e8", "accent": "#f9c80e", "foreground": "#f5e6ff", "background": "#140026",
                  "surface": "#1e0036", "panel": "#2a0a4a", "warning": "#f9c80e", "error": "#ff3864", "success": "#3cf0b6", "dark": True},
}
DEFAULT_THEME = "stradata"
COLOR_KEYS = ("primary", "secondary", "accent", "foreground", "background", "surface", "panel", "warning", "error", "success")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


def clean_theme(name: str, colours: dict) -> dict | None:
    """A saved theme as the app can use it, or None when it is not usable (a bad name, a colour that is not #rrggbb, no primary)."""
    if not isinstance(name, str) or not _NAME.match(name) or not isinstance(colours, dict):
        return None
    out = {}
    for key in COLOR_KEYS:
        value = colours.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or not _HEX.match(value):
            return None
        out[key] = value.lower()
    if "primary" not in out:
        return None
    out["dark"] = bool(colours.get("dark", True))
    return out


def textual_theme(name: str, colours: dict):
    """A textual.theme.Theme from a colour dict."""
    from textual.theme import Theme
    return Theme(name=name, primary=colours["primary"], secondary=colours.get("secondary"), accent=colours.get("accent"),
                 foreground=colours.get("foreground"), background=colours.get("background"), surface=colours.get("surface"),
                 panel=colours.get("panel"), warning=colours.get("warning"), error=colours.get("error"), success=colours.get("success"),
                 dark=bool(colours.get("dark", True)))


def all_themes(custom: dict | None = None) -> dict[str, dict]:
    """Stradata's themes and the person's saved ones (a saved theme with the name of a built-in one is skipped)."""
    out = dict(OWN_THEMES)
    for name, colours in (custom or {}).items():
        theme = clean_theme(name, colours)
        if theme is not None and name not in OWN_THEMES:
            out[name] = theme
    return out


def builtin_textual_names() -> list[str]:
    try:
        from textual.theme import BUILTIN_THEMES
        return sorted(BUILTIN_THEMES)
    except Exception:                                    # noqa: BLE001 - an older Textual: only our own themes
        return []


def theme_names(custom: dict | None = None) -> list[str]:
    """Every theme the app offers, Stradata's first, then the saved ones, then Textual's."""
    own = list(OWN_THEMES)
    saved = [n for n in all_themes(custom) if n not in OWN_THEMES]
    return own + sorted(saved) + [n for n in builtin_textual_names() if n not in own and n not in saved]
