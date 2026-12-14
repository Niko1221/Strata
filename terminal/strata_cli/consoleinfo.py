"""What kind of terminal this is, for the launch screens (`strata launch`), which must change what they draw in one place.

The classic Windows console window (conhost: the default window of Windows PowerShell and cmd on Windows 10) uses Consolas or Lucida Console,
which have no glyphs for arrows, check marks or eighth blocks. Windows Terminal, VS Code's terminal, ConEmu and every Linux/macOS terminal with a
modern font have them. `STRATA_GLYPHS=ascii|unicode` overrides the guess. In the classic console only, `cascadia_look()` switches this window's
font to Cascadia Mono when it is installed (the console font API: no admin rights, no registry change), so the screens can draw the full look;
otherwise they draw ASCII. The monitor (bin/strata, terminal/crates/strata-monitor) makes the same guess itself.
"""

from __future__ import annotations

import os
import sys


def legacy_console() -> bool:
    """True for the classic Windows console (no Windows Terminal, no VS Code, no ConEmu, no ssh session into it)."""
    forced = os.environ.get("STRATA_GLYPHS", "").strip().lower()
    if forced in ("ascii", "legacy", "solid"):
        return True
    if forced == "unicode":
        return False
    if os.name != "nt" and sys.platform != "win32":
        return False
    env = os.environ
    return not (env.get("WT_SESSION") or env.get("TERM_PROGRAM") or env.get("ConEmuANSI") or env.get("ANSICON")
                or env.get("TERM", "").startswith(("xterm", "screen", "tmux", "vt")))


# ------------------------------------------------------------------------------------------------ the font of the classic console

def _font_struct():
    import ctypes

    class COORD(ctypes.Structure):
        _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]

    class CONSOLE_FONT_INFOEX(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_ulong), ("nFont", ctypes.c_ulong), ("dwFontSize", COORD), ("FontFamily", ctypes.c_uint),
                    ("FontWeight", ctypes.c_uint), ("FaceName", ctypes.c_wchar * 32)]
    return CONSOLE_FONT_INFOEX


def console_font() -> str | None:
    """The face name of this console window's font (Windows only), or None."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        S = _font_struct()
        info = S()
        info.cbSize = ctypes.sizeof(S)
        handle = ctypes.windll.kernel32.GetStdHandle(-11)
        if not ctypes.windll.kernel32.GetCurrentConsoleFontEx(handle, False, ctypes.byref(info)):
            return None
        return info.FaceName or None
    except Exception:                                        # noqa: BLE001
        return None


def cascadia_installed() -> bool:
    """Is Cascadia Mono installed (it comes with Windows Terminal and Visual Studio, and can be installed alone)?"""
    if os.name != "nt":
        return False
    try:
        import winreg
        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(root, "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Fonts") as key:
                    i = 0
                    while True:
                        name = winreg.EnumValue(key, i)[0]
                        if name.lower().startswith("cascadia mono"):
                            return True
                        i += 1
            except OSError:
                continue
    except Exception:                                        # noqa: BLE001
        return False
    fonts = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
    return any(os.path.isfile(os.path.join(fonts, n)) for n in ("CascadiaMono.ttf", "CascadiaMonoPL.ttf"))


def switch_font(face: str = "Cascadia Mono") -> bool:
    """Set THIS console window's font through the console font API (no admin, nothing saved, gone when the window closes); True if it took."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        S = _font_struct()
        info = S()
        info.cbSize = ctypes.sizeof(S)
        handle = ctypes.windll.kernel32.GetStdHandle(-11)
        if not ctypes.windll.kernel32.GetCurrentConsoleFontEx(handle, False, ctypes.byref(info)):
            return False
        height = info.dwFontSize.Y or 16
        info.FaceName = face
        info.dwFontSize.X = 0
        info.dwFontSize.Y = height
        info.FontFamily = 54                                 # TMPF_TRUETYPE | fixed pitch | modern
        info.FontWeight = 400
        if not ctypes.windll.kernel32.SetCurrentConsoleFontEx(handle, False, ctypes.byref(info)):
            return False
        return console_font() == face
    except Exception:                                        # noqa: BLE001
        return False


_cached: bool | None = None


def cascadia_look() -> bool:
    """True in the classic console when this window's font is Cascadia Mono, switching it once when it is installed. Cheap after the first
    call; False outside the classic console and when STRATA_GLYPHS forces a look."""
    global _cached
    if _cached is None:
        forced = os.environ.get("STRATA_GLYPHS", "").strip().lower() in ("ascii", "legacy", "solid")
        _cached = False
        if legacy_console() and not forced and os.name == "nt":
            font = console_font()
            _cached = bool(font and font.lower().startswith("cascadia mono")) or (cascadia_installed() and switch_font("Cascadia Mono"))
    return _cached


def forget() -> None:
    """For the tests: decide again."""
    global _cached
    _cached = None
