"""Who published a version's files, and where they are on Hugging Face (#8779).

The app's version list names the publisher on every row (Unsloth, ISTA-DASLab, ...) and, with details on, links the repository, so a person can see
whose quantization they pick and read its card.  One rule for every family: the Hugging Face repository the version's files come from (setup.py's
download tables), and the repository's owner is the publisher.

    a version with a public repository   {"name": the owner's name, "repo": "owner/repository"}
    Strata's own build, no public repo    {"name": "Strata", "repo": None}   (Hy4-Flash and Ling-3.2-Air `.strata` builds; Qwen4-35B-A3B's `.strata`
                                                                             builds while their repository is private)
    a family this table does not know     None (a model of the signed feed): the app then shows what it showed before

Nothing here downloads or decides anything: it only names what the tables already say.
"""

from __future__ import annotations

import re

STRATA = "Strata"

#: How a repository owner is written in the list (a proper name, the same in every language).  An owner that is not here is shown as Hugging Face writes it.
NAMES = {
    "ISTA-DASLab": "ISTA-DASLab",
    "unsloth": "Unsloth",
    "ukisai": "UkisAI",
    "agentionai": "agentionai",
    "nvidia": "NVIDIA",
    "AngelSlim": "AngelSlim",
    "ornith-ai": "Ornith AI",
    "strata-engine": STRATA,
}

# setup.hf(): "<endpoint>/<owner>/<repository>/resolve/<revision>/"; the endpoint may be a mirror, the repository path is the same
_REPO_IN_URL = re.compile(r"^[a-z]+://[^/]+/([^/]+/[^/]+)/resolve/", re.I)

# the families whose tables live in strata_control (setup.py imports them); their ids, written out so this module imports none of them at load time
_HY4, _INKLING, _LING32, _QWEN4 = "hy4-flash", "inkling-2-mini", "ling-3.2-air", "qwen4-35b-a3b"


def repo_in_url(url: object) -> str | None:
    """The "owner/repository" of a Hugging Face download folder (setup.hf), else None."""
    m = _REPO_IN_URL.match(url) if isinstance(url, str) else None
    return m.group(1) if m else None


def repo_of(family: str, model: str, setup=None) -> str | None:
    """The Hugging Face repository a version's files come from, else None (Strata's own build with no public repository, or a family not known here)."""
    if family == _INKLING:
        from strata_control import inkling_family
        if re.match(r"^UD-", model, re.I):
            return inkling_family.UNSLOTH_REPO
        if re.match(r"^GSQ-RCO-", model, re.I):
            return inkling_family.GSQ_REPO
        return inkling_family.STRATA_REPO
    if family == _QWEN4:
        from strata_control import qwen4_family
        if model in qwen4_family.GGUF_BUILDS:
            return (qwen4_family.GGUF_QUANTS.get(model) or {}).get("repo") or qwen4_family.GGUF_REPO
        return None                                     # the `.strata` builds: their repository (qwen4_family.HF_REPO) is private until the release
    if family == _HY4:
        from strata_control import hy4_gguf
        return hy4_gguf.REPO if hy4_gguf.is_build(model) else None
    if family == _LING32:
        return None
    if setup is None:
        return None
    row = (getattr(setup, "MODELS", None) or {}).get(model) or {}
    if row.get("repo") and family in row.get("families", ()):     # NVFP4: each size has a repository of its own
        return row["repo"]
    fams = {**(getattr(setup, "FAMILIES", None) or {}), **(getattr(setup, "OWN_PATH_FAMILIES", None) or {})}
    return repo_in_url((fams.get(family) or {}).get("hf"))


def of(family: str, model: str, setup=None) -> dict | None:
    """{"name", "repo"} for one version of the model list (see the module's note), or None for a family not known here."""
    try:
        repo = repo_of(family, model, setup)
    except Exception:                                   # noqa: BLE001 - a name in a list: never break the catalog
        return None
    if repo:
        owner = repo.split("/", 1)[0]
        return {"name": NAMES.get(owner, owner), "repo": repo}
    if family in (_HY4, _LING32, _QWEN4):
        return {"name": STRATA, "repo": None}
    return None


def annotate(families: list, setup=None) -> list:
    """Adds "publisher" to every size of a model table (strata_mcp.Strata.model_table) whose publisher is known; the rest are left as they are."""
    for fam in families:
        for size in fam.get("sizes") or ():
            pub = of(fam.get("family", ""), size.get("model", ""), setup)
            if pub:
                size["publisher"] = pub
    return families
