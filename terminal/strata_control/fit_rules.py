"""The fit rules (terminal/crates/strata-fit), asked through one bin/strata-fit session for this process, and their figures
(data/fit.json, which the program has built in): gpu_fit and fit_label are their Python faces."""

from __future__ import annotations

import json
from pathlib import Path

from strata_control import native_helpers

#: the figures of the fit rules
FIGURES = json.loads((Path(__file__).resolve().parents[1] / "data" / "fit.json").read_text(encoding="utf-8"))

#: the code bin/strata-fit refuses arguments with (a ValueError here, as the Python rules raised)
REFUSED = 3


def ask(question: str, kind: type | tuple[type, ...], **args) -> object:
    """bin/strata-fit's answer to `question` with these arguments, of the type `kind`; ValueError for arguments it refuses."""
    try:
        return native_helpers.session("fit").ask(question, args, validate=lambda value: isinstance(value, kind))
    except native_helpers.HelperError as exc:
        if exc.code == REFUSED:
            raise ValueError(exc.message) from None
        raise
