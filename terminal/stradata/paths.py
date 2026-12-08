"""Where Stradata keeps its files.

    settings     ~/.config/stradata/settings.json              (Windows: %APPDATA%\\Stradata\\settings.json)
    data         ~/.local/share/stradata/                      (Windows: %LOCALAPPDATA%\\Stradata)
                   logs/        the server's and the engines' logs
                   run/         the run config of the model being served and the state of the server process
                   tokenizers/  the tokenizer folders made for the server, one per model
    models       ~/stradata/models                             (a setting; one sub-folder per model)

STRADATA_HOME moves the data folder, STRADATA_CONFIG the settings file and STRADATA_MODELS the models folder.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

#: the folder this package lives in is terminal/stradata; the Strata code it drives (serve/, strata_control/, tools/) is beside it
TERMINAL_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = TERMINAL_ROOT / "serve" / "server.py"
TOOLS_DIR = TERMINAL_ROOT / "tools"
SHIPPED_QWEN4_TOKENIZER = TERMINAL_ROOT / "tests" / "data" / "qwen4"


def _windows() -> bool:
    return os.name == "nt"


def _mac() -> bool:
    return sys.platform == "darwin"


def data_home(environ=None) -> Path:
    env = os.environ if environ is None else environ
    if env.get("STRADATA_HOME"):
        return Path(env["STRADATA_HOME"]).expanduser()
    if _windows():
        return Path(env.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Stradata"
    if _mac():
        return Path.home() / "Library" / "Application Support" / "Stradata"
    return Path(env.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "stradata"


def settings_file(environ=None) -> Path:
    env = os.environ if environ is None else environ
    if env.get("STRADATA_CONFIG"):
        return Path(env["STRADATA_CONFIG"]).expanduser()
    if env.get("STRADATA_HOME"):
        return data_home(env) / "settings.json"
    if _windows():
        return Path(env.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Stradata" / "settings.json"
    if _mac():
        return data_home(env) / "settings.json"
    return Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "stradata" / "settings.json"


def default_models_dir(environ=None) -> Path:
    env = os.environ if environ is None else environ
    if env.get("STRADATA_MODELS"):
        return Path(env["STRADATA_MODELS"]).expanduser()
    return Path.home() / "stradata" / "models"


def strata_models_dir(environ=None) -> Path:
    """The folder Strata's own setup downloads models to (models it fetched are found too)."""
    env = os.environ if environ is None else environ
    if env.get("STRATA_DATA_DIR"):
        return Path(env["STRATA_DATA_DIR"]).expanduser() / "models"
    if _windows():
        return Path(env.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Strata" / "models"
    if _mac():
        return Path.home() / "Library" / "Application Support" / "Strata" / "models"
    return Path(env.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "strata" / "models"


def logs_dir(environ=None) -> Path:
    return data_home(environ) / "logs"


def run_dir(environ=None) -> Path:
    return data_home(environ) / "run"


def tokenizers_dir(environ=None) -> Path:
    return data_home(environ) / "tokenizers"


def ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def expand(value) -> Path:
    """A path the person typed: ~ and environment variables expanded, made absolute."""
    return Path(os.path.expandvars(os.path.expanduser(str(value)))).resolve()


def shown(path) -> str:
    """A path as a person reads it: the home folder as ~."""
    text = str(path)
    home = str(Path.home())
    if text == home or text.startswith(home + os.sep):
        return "~" + text[len(home):]
    return text
