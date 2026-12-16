"""The model list as a tree: models of one family branch under their family and model group.

The catalog (``Catalog.rows``) is a flat list of model rows. This module turns it into the nodes the Model step shows:

* a **model group** (``ModelRow.group`` / ``group_title``) for a family of related builds, e.g. Qwen3.8-Flash-Next with its
  original, Swift, Coder, Unsloth, Gyro and NVFP4 variants;
* a **family node** for each build family (``family`` / ``family_title``), e.g. Qwen3.8-Flash-Next (Unsloth);
* the **model leaves**, the rows themselves (one per size or custom build).

A group with one family is shown as that family node alone (no duplicate "group" row above it). Nodes are addressable by
``node_key``: a group is ``("@group", group)``, a family ``("@family", family)`` and a leaf is the row's own ``ModelRow.key``.
Nothing here is Textual-specific; the screen only draws the nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GROUP = "group"
FAMILY = "family"
MODEL = "model"

GROUP_PREFIX = "@group"
FAMILY_PREFIX = "@family"


def group_key(group: str) -> tuple:
    return (GROUP_PREFIX, str(group))


def family_key(family: str) -> tuple:
    return (FAMILY_PREFIX, str(family))


def row_key(row: Any) -> tuple:
    """The key a row already has (a custom build adds its id); the same rule as ``screens.row_key``."""
    return getattr(row, "key", None) or (row.family, row.model)


@dataclass
class Node:
    kind: str                         # GROUP, FAMILY or MODEL
    key: tuple
    label: str
    depth: int
    row: Any = None
    children: list["Node"] = field(default_factory=list)
    count: int = 0

    @property
    def expandable(self) -> bool:
        return bool(self.children)


def build(rows: list) -> list[Node]:
    """The roots of the tree for ``rows``, in catalog order (groups and families keep their first row's place)."""
    groups: dict[str, dict] = {}
    for r in rows:
        group = str(getattr(r, "group", "") or r.family)
        gtitle = str(getattr(r, "group_title", "") or r.family_title)
        family = str(r.family)
        ftitle = str(r.family_title)
        g = groups.setdefault(group, {"title": gtitle, "families": {}})
        fam = g["families"].setdefault(family, {"title": ftitle, "rows": []})
        fam["rows"].append(r)

    roots: list[Node] = []
    for group, g in groups.items():
        families = list(g["families"].items())
        if len(families) == 1 and (group == families[0][0] or g["title"] == families[0][1]["title"]):
            # one family of its own: the family node is the top level (no duplicate row naming the same thing twice)
            family, fam = families[0]
            roots.append(_family_node(family, fam["title"], fam["rows"], 0))
            continue
        gnode = Node(GROUP, group_key(group), f"{g['title']}  ({len(families)} variants)", 0, count=len(families))
        for family, fam in families:
            gnode.children.append(_family_node(family, fam["title"], fam["rows"], 1))
        roots.append(gnode)
    return roots


def _family_node(family: str, title: str, rows: list, depth: int) -> Node:
    node = Node(FAMILY, family_key(family), f"{title}  ({len(rows)})", depth, count=len(rows))
    for r in rows:
        node.children.append(Node(MODEL, row_key(r), str(getattr(r, "title", r.model)), depth + 1, row=r))
    return node


def flatten(roots: list[Node], collapsed: set | None = None) -> list[tuple[Node, bool]]:
    """The visible nodes in display order, with whether an expandable node is open. ``collapsed`` names closed nodes."""
    closed = collapsed or set()
    out: list[tuple[Node, bool]] = []

    def walk(nodes: list[Node]) -> None:
        for node in nodes:
            is_open = bool(node.children) and node.key not in closed
            out.append((node, is_open))
            if is_open:
                walk(node.children)

    walk(roots)
    return out


def expandable_keys(roots: list[Node]) -> set:
    out: set = set()

    def walk(nodes: list[Node]) -> None:
        for node in nodes:
            if node.children:
                out.add(node.key)
                walk(node.children)

    walk(roots)
    return out


def find(roots: list[Node], key) -> Node | None:
    for node in roots:
        if node.key == key:
            return node
        found = find(node.children, key)
        if found is not None:
            return found
    return None


def ancestors(roots: list[Node], key) -> list[tuple]:
    """The expandable keys on the path to ``key``, outermost first (its own key included when it is expandable)."""
    def walk(nodes: list[Node], trail: list[tuple]) -> list[tuple] | None:
        for node in nodes:
            here = trail + ([node.key] if node.children else [])
            if node.key == key:
                return here
            found = walk(node.children, here)
            if found is not None:
                return found
        return None
    return walk(roots, []) or []
