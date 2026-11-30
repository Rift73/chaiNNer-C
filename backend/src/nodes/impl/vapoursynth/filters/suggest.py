"""Suggests the node and the plain name for a plugin function, from the EVA name table
(names/eva_names.json), the table's group map (names/groups.toml) and vsrepo's category."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import tomllib

from .layout import LayoutError, node_key

NAMES_DIR = Path(__file__).resolve().parent.parent / "names"

ANY_FUNCTION = "Any Function"


@cache
def _names() -> dict:
    with open(NAMES_DIR / "eva_names.json", encoding="utf-8") as f:
        return json.load(f)


@cache
def _groups() -> dict:
    with open(NAMES_DIR / "groups.toml", "rb") as f:
        return tomllib.load(f)


def _plain_name(function_id: str, namespace: str) -> str:
    """The default plain name of a function: `"<Fn> (<ns>)"`."""
    return f"{function_id.partition('.')[2]} ({namespace})"


def suggest(
    function_id: str,
    vsrepo_category: str | None,
    namespace: str,
    current_node: str | None = None,
) -> tuple[str, str]:
    """The node and plain name for `function_id` (`<ns>.<fn>`), in this order: the function's
    current node (unless Any Function), the EVA name, an EVA rule, the EVA fallback for the
    namespace, the vsrepo category, then a new node named after the plugin: the namespace,
    or with a number after it when node_key refuses that name for a new node (a generated
    or hand-written node's, or no letter or digit)."""
    names = _names()
    groups = _groups()

    def node_of(group: str) -> str:
        # A group without a node (adv) keeps its functions in Any Function.
        return groups["function"].get(function_id) or groups["group"].get(
            group, ANY_FUNCTION
        )

    entry = names["names"].get(function_id)
    label = entry[1] if entry else _plain_name(function_id, namespace)
    if current_node and current_node != ANY_FUNCTION:
        return current_node, label
    if entry:
        return node_of(entry[0]), label
    for pattern, group, template in names["rules"]:
        match = re.match(pattern, function_id)
        if match:
            text = template.replace("{ns}", namespace)
            for i, value in enumerate(match.groups(), start=1):
                text = text.replace(f"{{{i}}}", value)
            return node_of(group), text
    group = names["fallback"].get(namespace)
    if group:
        return node_of(group), label
    node = groups["category"].get(vsrepo_category or "")
    if node:
        return node, label
    name, number = namespace, 1
    while True:
        try:
            node_key(name, {})
        except LayoutError:
            number += 1
            name = f"{namespace} {number}"
            continue
        return name, label
