"""The user's node layout, `<storage>\\vapoursynth\\layout.toml`: an overlay file (its
`[method."<id>"]` tables, loaded after every other overlay, so it wins) plus the nodes
the user made, `[node."u_<slug>"]` with their `name`. The key is fixed when a node is
made: renaming the node keeps its schema id (`chainner:vapoursynth:u_<slug>`) and the
saved values of its inputs, whose ids hash on the key. `revision` counts the writes: a
write based on an older revision is refused (`stale_layout`), and a file that does not
parse is never overwritten (`bad_layout`). Imports nothing but the standard library,
so that the host can use it."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterator, Mapping, NamedTuple

import tomllib

LAYOUT = "layout.toml"
SCHEMA = 1
USER_PREFIX = "u_"

# The built-in family nodes, in menu order.
BUILT_IN: tuple[str, ...] = (
    "Load Clip",
    "Clip Properties",
    "Convert Format",
    "Resize",
    "Crop and Borders",
    "Cut and Splice",
    "Planes",
    "Deinterlace",
    "Motion and Frame Rate",
    "Denoise",
    "Deblock",
    "Sharpen and Blur",
    "Anti-alias",
    "Dehalo",
    "Deband and Grain",
    "Analog and Composite",
    "Masks",
    "Colour",
    "Expression",
    "Measure",
    "Text and Subtitles",
)
# Every generated node a method can be in but the user's, in menu order.
FAMILIES: tuple[str, ...] = (*BUILT_IN, "User Functions", "Any Function")
# The hand-written VapourSynth nodes: schema id (after "chainner:vapoursynth:") -> name.
HAND_WRITTEN: Mapping[str, str] = {
    "ai_upscale": "AI Upscale",
    "clip_frames": "Clip Frames",
    "frames_to_clip": "Frames to Clip",
    "preview_clips": "Preview Clips",
    "save_script": "Save Script",
    "split_planes": "Split Planes",
}
# The names a new node may not take: the generated and the hand-written nodes'.
RESERVED_NAMES: tuple[str, ...] = (*FAMILIES, *HAND_WRITTEN.values())
# The same as slugs, as node_key compares names; the schema ids too.
RESERVED = frozenset(HAND_WRITTEN) | frozenset(
    re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") for name in RESERVED_NAMES
)

_KEY = re.compile(r"u_[a-z0-9]+(?:_[a-z0-9]+)*")
_BARE = re.compile(r"[A-Za-z0-9_-]+")
_TOP_KEYS = frozenset({"schema", "revision", "node", "method", "param"})


class LayoutError(Exception):
    """A layout that cannot be read or written: `code` is name_taken, stale_layout or
    bad_layout."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Node(NamedTuple):
    """A node methods can be placed in: `key` is the end of its schema id."""

    key: str
    name: str
    builtin: bool


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def layout_path(storage: Path) -> Path:
    return storage / LAYOUT


def read_layout(storage: Path) -> dict[str, Any]:
    """The layout file's TOML; an empty layout of revision 0 when there is none."""
    path = layout_path(storage)
    try:
        # utf-8-sig: Notepad and Windows PowerShell may start it with a BOM.
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {"schema": SCHEMA, "revision": 0, "node": {}, "method": {}}
    except (OSError, UnicodeDecodeError) as error:
        raise LayoutError("bad_layout", f"{path} cannot be read: {error}") from error
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise LayoutError("bad_layout", f"{path} is not valid TOML: {error}") from error


def _user_nodes(
    doc: Mapping[str, Any],
) -> Iterator[tuple[str, object, LayoutError | None]]:
    """Each `[node]` table: (key, table, why it cannot be a node or None). A name the
    generated or hand-written nodes or an earlier node of the file have is taken."""
    tables = doc.get("node", {})
    if not isinstance(tables, dict):
        yield "", tables, LayoutError("bad_layout", "node is not a table of nodes")
        return
    taken = set(RESERVED)
    for key, table in tables.items():
        name = table.get("name") if isinstance(table, dict) else None
        if not _KEY.fullmatch(key):
            problem = LayoutError(
                "bad_layout",
                f"the node key {key!r} is not u_ and lower-case words joined by _",
            )
        elif not isinstance(name, str) or not _slug(name) or set(table) != {"name"}:
            problem = LayoutError(
                "bad_layout",
                f"the node {key} needs a name with a letter or digit, and nothing else",
            )
        elif _slug(name) in taken or key[len(USER_PREFIX) :] in taken - RESERVED:
            problem = LayoutError("name_taken", f"the node name {name!r} is taken")
        else:
            problem = None
            taken.update({_slug(name), key[len(USER_PREFIX) :]})
        yield key, table, problem


def node_list(doc: Mapping[str, Any]) -> list[Node]:
    """The built-in nodes, then the layout's user nodes in file order (a node
    check_layout finds a problem with is left out)."""
    nodes = [Node(_slug(name), name, True) for name in BUILT_IN]
    for key, table, problem in _user_nodes(doc):
        if problem is None and isinstance(table, dict):
            nodes.append(Node(key, table["name"], False))
    return nodes


def family_keys(doc: Mapping[str, Any]) -> dict[str, str]:
    """The node key of every family name a method can be in: the generated nodes'
    (their slug, as their schema ids) and the layout's user nodes'."""
    return {name: _slug(name) for name in FAMILIES} | {
        node.name: node.key for node in node_list(doc)
    }


def node_key(name: str, doc: Mapping[str, Any]) -> str:
    """The key of a new node called `name`: u_<slug>. Raises name_taken when the slug
    is a generated or hand-written node's, or an existing user node's name or key
    (case and punctuation around words aside: "Deghost" and "deghost!" are one name)."""
    slug = _slug(name)
    if not slug:
        raise LayoutError(
            "name_taken", f"the node name {name!r} has no letter or digit"
        )
    taken = set(RESERVED)
    for key, table, _ in _user_nodes(doc):
        taken.add(key[len(USER_PREFIX) :])
        if isinstance(table, dict) and isinstance(table.get("name"), str):
            taken.add(_slug(table["name"]))
    if slug in taken:
        raise LayoutError("name_taken", f"the node name {name!r} is taken")
    return USER_PREFIX + slug


def check_layout(doc: Mapping[str, Any]) -> list[LayoutError]:
    """What is wrong with a layout: its keys and revision, the user nodes' keys and
    names, and each method's family (a node that does not exist)."""
    problems: list[LayoutError] = []
    unknown = set(doc) - _TOP_KEYS
    if unknown:
        problems.append(
            LayoutError("bad_layout", f"unknown keys: {', '.join(sorted(unknown))}")
        )
    if doc.get("schema", SCHEMA) != SCHEMA:
        problems.append(
            LayoutError("bad_layout", f"schema {doc['schema']!r} is not {SCHEMA}")
        )
    revision = doc.get("revision", 0)
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        problems.append(
            LayoutError("bad_layout", f"revision {revision!r} is not a whole number")
        )
    problems += [problem for _, _, problem in _user_nodes(doc) if problem]
    names = {node.name for node in node_list(doc)} | set(FAMILIES)
    methods = doc.get("method", {})
    if not isinstance(methods, dict):
        return [*problems, LayoutError("bad_layout", "method is not a table")]
    for method_id, table in methods.items():
        if not isinstance(table, dict):
            problems.append(LayoutError("bad_layout", f"{method_id} is not a table"))
        elif "family" in table and not (
            isinstance(table["family"], str) and table["family"] in names
        ):
            problems.append(
                LayoutError(
                    "bad_layout",
                    f"{method_id} names the node {table['family']!r}, which does not"
                    " exist",
                )
            )
    return problems


def _key(name: str) -> str:
    return name if _BARE.fullmatch(name) else _text(name)


def _text(value: str) -> str:
    # A JSON string is a TOML basic string, but for DEL, which TOML wants escaped.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return repr(value)
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, list):
        return f"[{', '.join(_value(v) for v in value)}]"
    if isinstance(value, dict):
        pairs = ", ".join(f"{_key(str(k))} = {_value(v)}" for k, v in value.items())
        return f"{{ {pairs} }}" if pairs else "{}"
    raise TypeError(f"{value!r} cannot be written to the layout file")


def _toml(doc: Mapping[str, Any]) -> str:
    """The layout as TOML: the top-level values, then one table per node, method and
    parameter (their own tables inline)."""
    lines = [
        "# The VapourSynth node layout: your nodes and where each method goes. Written by",
        "# the Filter Library; a file that does not parse is left as it is.",
    ]
    lines += [
        f"{key} = {_value(value)}"
        for key, value in doc.items()
        if not isinstance(value, dict)
    ]
    for section, tables in doc.items():
        for name, table in tables.items() if isinstance(tables, dict) else ():
            lines += ["", f"[{section}.{_key(name)}]"]
            lines += [f"{_key(k)} = {_value(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n"


def write_layout(storage: Path, doc: Mapping[str, Any], base_revision: int) -> int:
    """Writes `doc` as the layout (through a temporary file and os.replace) and returns
    its revision, base_revision + 1. Raises stale_layout when the file's revision is
    not base_revision, bad_layout when the file does not parse (it stays as it is) and
    check_layout's first problem with `doc`."""
    current = read_layout(storage).get("revision", 0)
    if current != base_revision:
        raise LayoutError(
            "stale_layout",
            f"the layout is at revision {current}, not {base_revision}; reload it",
        )
    problems = check_layout(doc)
    if problems:
        raise problems[0]
    revision = base_revision + 1
    rest = {k: v for k, v in doc.items() if k not in ("schema", "revision")}
    try:
        text = _toml({"schema": SCHEMA, "revision": revision, **rest})
    except TypeError as error:
        raise LayoutError("bad_layout", str(error)) from error
    storage.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=storage, suffix=".tmp", delete=False
    )
    try:
        with file:
            file.write(text)
        os.replace(file.name, layout_path(storage))
    except BaseException as error:
        Path(file.name).unlink(missing_ok=True)
        if isinstance(error, OSError):
            raise LayoutError(
                "in_use", f"the layout file could not be written: {error}"
            ) from error
        raise
    return revision
