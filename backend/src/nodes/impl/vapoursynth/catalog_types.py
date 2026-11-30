"""The catalog's records of VapourSynth functions, shared by the scanner, the type
adapters and the generated nodes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping

_FROM_IMPORT = re.compile(r"from ([\w.]+) import (\w+)")
# Parameter kinds that may get no argument although they have no default.
VARIADIC = ("var_positional", "var_keyword")


@dataclass(frozen=True)
class Param:
    name: str
    # The annotation as source text, e.g. "VideoNode | None".
    annotation: str
    # The default's repr, or None when the parameter has no default.
    default: str | None
    # "positional", "keyword", "var_positional" (*clips) or "var_keyword".
    kind: str


@dataclass(frozen=True)
class Method:
    # Stable id, e.g. "vsdenoise.bm3d"; saved chains refer to it.
    id: str
    family: str
    label: str
    # The callable as source text, e.g. "bm3d" or "NNEDI3(...).deinterlace"; "" for a
    # group (its members have the calls).
    call: str
    # "function", "bound" (a method of a class instance), "plugin", or "group" (one
    # method of many classes or enum members, picked from a dropdown: `members`).
    kind: str
    # The class's constructor parameters, for bound methods.
    init_params: tuple[Param, ...]
    params: tuple[Param, ...]
    # The method's pop-up text (Markdown): the overlay's help, else the cleaned
    # docstring; "" for a plugin, whose docstring is only the plugin's name.
    doc: str
    # Parameter name -> its help text from the docstring's Args section.
    arg_docs: Mapping[str, str] = field(hash=False)
    # The parameters shown in Simple mode ("class" is a group's dropdown).
    simple: frozenset[str]
    # The import statement the call needs ("import vsaa" for "vsaa.NNEDI3(...)..."); ""
    # for plugins, which the script's `core` reaches.
    import_line: str = ""
    # A folder the script must put on sys.path first (the user folder, for functions
    # of its files), or "".
    search_path: str = ""
    # Parameter name -> plain label, from the overlays.
    labels: Mapping[str, str] = field(default_factory=dict, hash=False)
    # A group's methods, one per class or enum member, in dropdown order.
    members: tuple[Method, ...] = ()
    # A member's dropdown value: its class or enum member name ("Mitchell").
    choice: str = ""
    # A group's preselected member (its choice), or "" for the first.
    default_choice: str = ""
    # Listed first in its node's Method dropdown ("Common"): it has a rank, or an
    # overlay that promotes it (catalog's module docstring).
    common: bool = False
    # Its place among the ranked Common methods (an overlay's rank), or None.
    rank: int | None = None
    # Parameter name -> the value its input starts with (an overlay's default).
    defaults: Mapping[str, object] = field(default_factory=dict, hash=False)
    # Parameter name -> its pop-up text (Markdown): the overlay's (for a constructor
    # parameter its init_docs first), else the glossary's, else the cleaned arg_docs.
    docs: Mapping[str, str] = field(default_factory=dict, hash=False)
    # A group's choice -> its dropdown entry's pop-up text (the overlay's choices).
    choice_docs: Mapping[str, str] = field(default_factory=dict, hash=False)
    # It returns a list of clips (shift_clip_multi), not one clip.
    many: bool = False
    # A function of the user's files or listed modules, or of an installed filter
    # script.
    user: bool = False
    # How an image goes through it, when it looks only at the current frame
    # (frame_methods.json): "rgb" as an RGBS clip, "yuv" as a YUV444PS one, "luma" as a
    # GRAYS clip of its luma. "": clips only.
    frame_route: str = ""
    # Parameter name -> the value an image's run sets, which turns off its use of other
    # frames (tr = 0).
    frame_args: Mapping[str, object] = field(default_factory=dict, hash=False)
    # The smallest width and height of an image it takes: below it, its plugin crashes.
    frame_min_side: int = 0
    # It moves pixels (flips, crops, pads): an image's alpha goes through it too. Its
    # shipped family says so (catalog.GEOMETRY_FAMILIES), whatever node a user puts it
    # in.
    moves_pixels: bool = False


def qualified(import_line: str, expr: str) -> tuple[str, str]:
    """An expression on the name an import line imports, module-qualified, and the
    import it then needs: ("from vsdenoise import bm3d", "bm3d.Profile.HIGH") ->
    ("import vsdenoise", "vsdenoise.bm3d.Profile.HIGH"). VapourSynth's own names go
    through the script's `vs` and need none. Generated scripts so bind no imported
    short names, and no two imports of a script can shadow each other. Other import
    lines ("", for plugins) are returned as they are."""
    match = _FROM_IMPORT.fullmatch(import_line)
    if match is None:
        return import_line, expr
    module, name = match.groups()
    if expr != name and not expr.startswith((f"{name}.", f"{name}(")):
        return import_line, expr
    if module == "vapoursynth":
        return "", f"vs.{expr}"
    return f"import {module}", f"{module}.{expr}"
