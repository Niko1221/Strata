"""Repair the stock setup shortcuts left behind by pruned Control versions."""
from __future__ import annotations

import os
import re
import stat
import tempfile
from pathlib import Path

from strata_control import atomic, cfg_paths, discovery, profiles, retired

_COMMAND = re.compile(r'^"([^"\r\n]+)" "([^"\r\n]+)" "--engine" "strata" '
                      r'"--config" "([^"\r\n]+)" "--port" "\d+"(?: "--open")?$')


def _stock_shortcut(script: Path, controls: Path):
    raw = script.read_bytes().decode('utf-8')
    lines = raw.splitlines()
    if script.suffix == '.bat':
        if lines[1:2] == ['chcp 65001 >nul']:            # setup adds it for a non-ASCII path (#7230)
            del lines[1]
        if (len(lines) != 5 or lines[0] != '@echo off' or lines[-1] != 'if errorlevel 1 pause'
                or lines[1].lower() != f'title strata {script.stem[4:]}' or not lines[2].startswith('cd /d ')):
            return None
        directory, command = lines[2].removeprefix('cd /d '), lines[3]
    else:
        if (len(lines) != 3 or lines[0] != '#!/bin/sh' or not lines[1].startswith('cd ')
                or not lines[2].startswith('exec ')):
            return None
        directory, command = lines[1].removeprefix('cd '), lines[2][5:]
    match = _COMMAND.fullmatch(command)
    if not match or not re.fullmatch(r'"[^"\r\n]+"', directory):
        return None
    old = Path(directory[1:-1])
    interpreter, server, config = map(Path, match.groups())
    if (not old.is_absolute() or old.exists() or old.parent.resolve() != controls.resolve()
            or not re.fullmatch(r'\d+(?:\.\d+)+', old.name)
            or not interpreter.is_relative_to(old / 'python') or server != old / 'serve' / 'server.py'
            or config.parent != script.parent or config.stem.lower() != 'strata-' + script.stem[4:].lower()
            or config.suffix != '.json' or not config.is_file()):
        return None
    return raw, old, interpreter, server, config


def repair(controls: Path, active: Path, environ: dict) -> list[str]:
    """Repair stock shortcuts and their configs for this Control store only."""
    suffix = '.bat' if os.name == 'nt' else '.sh'
    notes = []
    for place in discovery.places(here=active, environ=environ):
        for script in place.path.glob(f'run-*{suffix}'):
            if script.is_symlink():
                continue
            try:
                stock = _stock_shortcut(script, controls)
                if stock is None:
                    continue
                raw, old, interpreter, server, config = stock
                new_python = active / interpreter.relative_to(old)
                if not new_python.is_file():
                    new_python = active / 'python' / ('python.exe' if os.name == 'nt' else 'bin/python3')
                new_server = active / 'serve' / 'server.py'
                if not new_python.is_file() or not new_server.is_file():
                    continue
                if config.is_symlink() or retired.config_file_reason(config) or retired.config_reason(profiles.read_run_config(config)):
                    continue
                _, problems = cfg_paths.repair([config])
                if problems:
                    notes.extend(problems)
                    continue
                for source, target in ((interpreter, new_python), (server, new_server), (old, active)):
                    raw = raw.replace(f'"{source}"', f'"{target}"', 1)
                _replace_shortcut(script, raw)
                notes.append(f'{script.name} now starts with Control {active.name}.')
            except (OSError, ValueError) as exc:
                notes.append(f'{script.name} could not be updated: {exc}')
    return notes


def _replace_shortcut(script: Path, raw: str) -> None:
    with tempfile.NamedTemporaryFile(dir=script.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(raw.encode('utf-8'))
            if os.name != 'nt':
                os.fchmod(out.fileno(), stat.S_IMODE(script.stat().st_mode))
            out.close()
            atomic.replace(temporary, script)
        finally:
            temporary.unlink(missing_ok=True)
