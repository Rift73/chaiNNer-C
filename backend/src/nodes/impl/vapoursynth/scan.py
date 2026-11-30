"""Lists the VapourSynth functions chaiNNer can call, as the catalog JSON its VapourSynth
nodes are generated from: vs-jetpack's public functions and class-based operations
(`Mitchell().scale`, `NNEDI3(...).deinterlace`), every loaded plugin's functions, and
the user's functions (the *.py files of --user-dir and the pip packages listed in
--modules-file), and the installed filters' scripts (the *.py files of
--scripts-dir, source "filter").

A child process of chaiNNer's worker, which never imports VapourSynth:

    python -I -B scan.py --out <json> --user-dir <dir> --modules-file <toml>
        [--scripts-dir <dir>]

Probes, which list one new plugin file or script module before it is installed, in a
core that has the installed filters (--plugins-dir, loaded by the probe itself so that
the files or subfolder of the package the file updates can be left out: each
--replacing is one, relative to --plugins-dir):

    python -I -B scan.py --out <json> --probe-plugin <file> [--plugins-dir <dir>]
        [--replacing <path>]... [--replacing-distribution <name>]
    python -I -B scan.py --out <json> --probe-module <dir> <name> [--scripts-dir <dir>]
        [--replacing <name>]

A probe writes {"schema", "status", ...} with "status" one of "loaded",
"no_clip_functions" (it loads, but none of its functions returns a clip; "left_out"
names them), "unsupported" (reason "api3": built for VapourSynth's old plugin
interface, which R81 refuses), "already_provided" (its identifier, namespace or module
name is taken) and "load_failed" (reason "not_a_plugin": VapourSynth refused the file;
"import_failed": the module raised); "message" is VapourSynth's or Python's own text.
A loaded probe has the scan's function entries.

Standalone: the standard library and VapourSynth only (the parsing helpers import
neither, so tests use them in-process). A module, function or plugin that fails is
recorded under "errors" and skipped; the scan goes on.

Each function has the import line of its call's first name ("from vsaa import
NNEDI3"; "" for plugins, which the script's `core` reaches). Function kinds:
"function", "bound" (`Cls(<init>).method`), "plugin", and "members" (an enum whose
members are callable on a clip, `Prefilter.DFTTEST(clip)`; "members" lists their
names). Parameter kinds:
"positional" must be passed by position (positional-only), "keyword" may be passed
by name, "var_keyword" is **kwargs, "var_positional" is *args that takes clips
(`merge_clip_props(*clips)`, its annotation each clip's); other *args are left out (no
value a node could pass).
Annotations are the resolved types as text: classes by their qualified names
("VideoNode | None", "Planes"), enums and type aliases with choices by their "enums"
keys, their dotted paths ("vsdenoise.blockmatch.BM3D.Profile"); the source text when
they do not resolve. "enums" maps each such key to {"import", "members": [{"name",
"expr"}]}: every member's expression starts with the name the import line imports
(`from vsdenoise import bm3d`, "bm3d.Profile.HIGH"); string and literal choices need
none. Defaults are source text: an enum member or preset as its expression, a class,
function or exported object as its dotted path (vskernels.Catrom), else the repr."""

from __future__ import annotations

import argparse
import ast
import enum
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import sys
import types
import typing
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import annotationlib
import tomllib

SCHEMA = 2
JETPACK = "vsjetpack"
# Longest error text kept per failure.
ERROR_CHARS = 1000
# The start of the stderr line the scan prints before each step that runs a module's
# code, so that chaiNNer can name the module or file whose import hangs: STEP +
# "importing the user file slow.py".
STEP = "chaiNNer scan step: "
# VapourSynth's refusals of a plugin file: one built for API 3 (R81's wording), and an
# identifier ("already loaded (<identifier>)") or namespace ("namespace <namespace>
# already populated") that is taken.
_API3 = re.compile(r"uses API 3, which is no longer supported")
_TAKEN = re.compile(
    r"already loaded \((?P<identifier>[^)]+)\)"
    r"|(?:namespace (?P<namespace>\S+) )?already populated"
)
# The file types a probe loads from an installed folder something is left out of.
_PLUGIN_SUFFIXES = (".dll", ".so", ".dylib")
# What the probe keeps for the life of the process: its added DLL folders and its
# environment policy.
_KEPT: list[Any] = []

_KINDS = {
    inspect.Parameter.POSITIONAL_ONLY: "positional",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "keyword",
    inspect.Parameter.VAR_POSITIONAL: "var_positional",
    inspect.Parameter.KEYWORD_ONLY: "keyword",
    inspect.Parameter.VAR_KEYWORD: "var_keyword",
}

# Plugin signature types (VapourSynth API 4) as annotations.
_PLUGIN_TYPES = {
    "int": "int",
    "float": "float",
    "data": "str | bytes",
    "vnode": "VideoNode",
    "anode": "AudioNode",
    "vframe": "VideoFrame",
    "aframe": "AudioFrame",
    "func": "Callable[..., Any]",
}

# Google-style docstring sections; the description ends at the first one.
_SECTION = re.compile(
    r"^(Args|Arguments|Parameters|Params|Keyword Args|Keyword Arguments"
    r"|Other Parameters|Raises|Returns?|Yields?|Examples?)\s*:\s*$"
)
_ARG_SECTIONS = {
    "Args",
    "Arguments",
    "Parameters",
    "Params",
    "Keyword Args",
    "Keyword Arguments",
    "Other Parameters",
}
_ARG_ENTRY = re.compile(r"^\*{0,2}(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_BULLET = ("-", "*", "•")
# The project name at the start of a pip requirement (PEP 508).
_PROJECT = re.compile(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
# Names chaiNNer's scripts bind besides module names (script.py's prologue and outputs,
# and the clips n_<node>_<output>): a user file must not take them.
SCRIPT_NAMES = frozenset({"sys", "vs", "core", "set_output"})
_NODE_VAR = re.compile(r"n_\w+_\d+")
# chaiNNer's backend/src (script.py's BACKEND_SRC), which the scripts put on sys.path
# before the user folder: a user file must not be named like one of its modules.
_BACKEND_SRC = Path(__file__).resolve().parents[3]
# Most wrappers unwrapped to reach a class's method (inject_self(inject_kwargs_params)).
_WRAPPER_DEPTH = 4
# vs-jetpack's aliases name the method they call ("Alias for [bottom_hat][...]").
_ALIAS = re.compile(r"Alias for \[(\w+)\]")
_VARIADIC = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
# annotationlib's names for the resolved parts of a partly resolved annotation.
_PLACEHOLDER = "__annotationlib_name_"
_ADDRESS = re.compile(r" at 0x[0-9A-Fa-f]+")


class Hidden(NamedTuple):
    """What always fails in one vs-jetpack release, left out of the catalog: `classes`
    as class choices (with every method), `choices` the class names of a by-name
    dropdown by its alias key, `methods` by catalog id."""

    classes: frozenset[str] = frozenset()
    choices: Mapping[str, frozenset[str]] = {}
    methods: frozenset[str] = frozenset()


NOTHING_HIDDEN = Hidden()
_KERNELS = frozenset({"ComplexKernel", "Kernel", "SpecialBicubic", "ZimgComplexKernel"})
_COMPLEX_KERNELS = _KERNELS - {"Kernel"}
# By vs-jetpack version, measured by running every class choice and method with real
# VapourSynth (CPU). Classes: bases vs-jetpack does not mark abstract ("you must
# implement the kernel radius", "no attribute 'matrices'"), BoundingBox (its size and
# position go only through *args), the indexers that index no video. Choices: a
# by-name dropdown makes the class with no arguments, which these cannot take
# (ClampScaler, PlaceboShader) or cannot run without (CustomPoint's descale needs
# taps). Methods: MVTools' need analyze() on the same object first, those that need an
# object no input gives (mv_obj, RegressClips, HardsubMask lists), and the Hardsub
# masks' apply_mask, which calls get_mask without its ref. Another version hides none.
HIDDEN: Mapping[str, Hidden] = {
    "2.2.6": Hidden(
        classes=frozenset(
            {
                *(
                    f"vskernels.{name}"
                    for name in (
                        "Bobber",
                        "ComplexDescaler",
                        "ComplexKernel",
                        "ComplexScaler",
                        "Descaler",
                        "KeepArScaler",
                        "Kernel",
                        "LinearDescaler",
                        "LinearScaler",
                        "MixedScalerProcess",
                        "Placebo",
                        "Resampler",
                        "Scaler",
                        "ScalerSpecializer",
                        "ZimgBobber",
                        "ZimgComplexKernel",
                    )
                ),
                *(
                    f"vsmasktools.{name}"
                    for name in (
                        "BoundingBox",
                        "EuclideanDistance",
                        "Max",
                        "SingleMatrix",
                    )
                ),
                "vsscale.BaseOnnxScaler",
                "vssource.CacheIndexer",
                "vssource.Indexer",
            }
        ),
        choices={
            "vskernels.abstract.base.DescalerLike": _KERNELS
            | {"ComplexDescaler", "CustomPoint", "Descaler", "LinearDescaler"},
            "vskernels.abstract.base.KernelLike": _KERNELS,
            "vskernels.abstract.base.ResamplerLike": _KERNELS | {"Resampler"},
            "vskernels.abstract.base.ScalerLike": _KERNELS
            | {
                "BaseOnnxScaler",
                "BaseOnnxScalerRGB",
                "ClampScaler",
                "ComplexScaler",
                "ComplexSuperSamplerProcess",
                "KeepArScaler",
                "LinearScaler",
                "MixedScalerProcess",
                "Placebo",
                "PlaceboShader",
                "Scaler",
                "ScalerSpecializer",
                "ScalerTwoPasses",
            },
            "vskernels.abstract.complex.ComplexDescalerLike": _COMPLEX_KERNELS
            | {"ComplexDescaler", "CustomPoint"},
            "vskernels.abstract.complex.ComplexKernelLike": _COMPLEX_KERNELS,
            "vskernels.abstract.complex.ComplexScalerLike": _COMPLEX_KERNELS
            | {"ComplexScaler", "ComplexSuperSamplerProcess", "Placebo"},
            "vsmasktools.edge._abstract.EdgeDetectLike": frozenset(
                {"EuclideanDistance", "Max", "SingleMatrix"}
            ),
        },
        methods=frozenset(
            {
                *(
                    f"vsdenoise.MVTools.{name}"
                    for name in (
                        "compensate",
                        "degrain",
                        "flow",
                        "flow_blur",
                        "flow_fps",
                        "flow_interpolate",
                        "mask",
                        "sc_detection",
                    )
                ),
                "vsdenoise.mc_clamp",
                "vsrgtools.reconstruct",
                "vsmasktools.bounded_dehardsub",
                "vsmasktools.get_all_sign_masks",
                *(
                    f"vsmasktools.{name}.apply_mask"
                    for name in (
                        "HardsubASS",
                        "HardsubLine",
                        "HardsubLineFade",
                        "HardsubSign",
                        "HardsubSignFades",
                    )
                ),
            }
        ),
    ),
}

# Enums every catalog lists, whether or not an annotation names them: the format,
# matrix, transfer, primaries, range, field order and chroma location choices of the
# plugins' integer arguments.
_SEEDED_ENUMS = (
    ("vapoursynth", "PresetVideoFormat"),
    ("vstools", "Matrix"),
    ("vstools", "Transfer"),
    ("vstools", "Primaries"),
    ("vstools", "Range"),
    ("vstools", "FieldBased"),
    ("vstools", "ChromaLocation"),
)


def plugin_params(signature: str) -> list[dict[str, Any]]:
    """The parameters of a plugin function from its signature string, e.g.
    "clipa:vnode;clipb:vnode;weight:float[]:opt;". Plugin arguments go by name;
    arrays also take one value; "any" takes further named arguments."""
    params: list[dict[str, Any]] = []
    for entry in filter(None, signature.split(";")):
        if entry == "any":
            params.append(_param("kwargs", "Any", None, "var_keyword"))
            continue
        name, type_name, *flags = entry.split(":")
        annotation = _plugin_type(type_name)
        if type_name.endswith("[]"):
            annotation = f"{annotation} | Sequence[{annotation}]"
        if "opt" in flags:
            params.append(_param(name, f"{annotation} | None", "None", "keyword"))
        else:
            params.append(_param(name, annotation, None, "keyword"))
    return params


def plugin_returns(signature: str) -> str:
    """The return annotation of a plugin function from its return signature."""
    entries = [entry for entry in signature.split(";") if entry]
    if not entries:
        return "None"
    if len(entries) > 1 or entries[0] == "any":
        return "dict[str, Any]"
    type_name = entries[0].split(":")[1]
    annotation = _plugin_type(type_name)
    return f"list[{annotation}]" if type_name.endswith("[]") else annotation


def _plugin_type(type_name: str) -> str:
    return _PLUGIN_TYPES.get(type_name.removesuffix("[]"), "Any")


def _param(
    name: str, annotation: str, default: str | None, kind: str
) -> dict[str, Any]:
    return {"name": name, "annotation": annotation, "default": default, "kind": kind}


def split_doc(doc: str) -> tuple[str, dict[str, str]]:
    """A cleaned docstring's description (the text before its first section) and the
    help of each argument of its Args sections."""
    lines = doc.splitlines()
    description_end = len(lines)
    arg_docs: dict[str, str] = {}
    index = 0
    while index < len(lines):
        section = _SECTION.match(lines[index])
        index += 1
        if section is None:
            continue
        description_end = min(description_end, index - 1)
        if section[1] not in _ARG_SECTIONS:
            continue
        block: list[str] = []
        while index < len(lines) and (
            not lines[index].strip() or lines[index][0] == " "
        ):
            block.append(lines[index])
            index += 1
        arg_docs.update(_arg_entries(block))
    return "\n".join(lines[:description_end]).strip(), arg_docs


def _arg_entries(block: list[str]) -> dict[str, str]:
    indents = [len(line) - len(line.lstrip()) for line in block if line.strip()]
    if not indents:
        return {}
    entry_indent = indents[0]
    entries: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in block:
        text = line.strip()
        indent = len(line) - len(line.lstrip())
        match = _ARG_ENTRY.match(text) if indent == entry_indent and text else None
        if match:
            current = entries.setdefault(match[1], [])
            current.append(match[2])
        elif current is not None:
            current.append(text)
    return {name: _join_doc_lines(parts) for name, parts in entries.items()}


def _join_doc_lines(parts: list[str]) -> str:
    """Continuation lines joined with spaces; bullets and paragraphs keep their
    line breaks."""
    text = ""
    blank = False
    for part in parts:
        if not part:
            blank = True
            continue
        if not text:
            text = part
        elif blank or part.startswith(_BULLET):
            text += "\n" + part
        else:
            text += " " + part
        blank = False
    return text


def user_module_names(modules_file: Path) -> list[str]:
    """The pip names listed in user_modules.toml: `modules = ["vs_colorfix", ...]`, each
    with a version spec if it has one ("vs_colorfix>=2"). No file means none. Raises
    ValueError for a file that is not such a list."""
    if not modules_file.is_file():
        return []
    try:
        # utf-8-sig: Notepad and Windows PowerShell may start it with a BOM.
        data = tomllib.loads(modules_file.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"{modules_file.name} cannot be read: {error}") from error
    names = data.get("modules", [])
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError(
            f'{modules_file.name} must hold a list of pip names: modules = ["name"]'
        )
    return list(dict.fromkeys(name.strip() for name in names if name.strip()))


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def project_name(requirement: str) -> str:
    """The project of a pip requirement as user_modules.toml lists it (PEP 508):
    "vs-colorfix" of "vs-colorfix>=2", "vs-colorfix[extra]" or "vs-colorfix @ <url>"."""
    match = _PROJECT.match(requirement)
    return match[1] if match else requirement


def import_names(pip_name: str, distributions: Mapping[str, list[str]]) -> list[str]:
    """The top-level modules a pip package installs (its name with "_" for "-" when
    the metadata does not tell); a version spec after the name is left out."""
    pip_name = project_name(pip_name)
    wanted = _normalized(pip_name)
    tops = sorted(
        top
        for top, names in distributions.items()
        if top.isidentifier()
        and not top.startswith("_")
        and any(_normalized(name) == wanted for name in names)
    )
    return tops or [pip_name.replace("-", "_").replace(".", "_")]


def _unwrapped(value: object) -> object:
    """The function behind a wrapper: vs-jetpack's wrapper classes keep it on `_func`
    (BM3D also sets __wrapped__), functools.wraps on __wrapped__."""
    target = getattr(value, "_func", None)
    if not callable(target):
        target = value
    return inspect.unwrap(target) if inspect.isfunction(target) else target


def _owned(obj: object, top: str) -> bool:
    module = getattr(obj, "__module__", None) or ""
    return module == top or module.startswith(top + ".")


def _public_members(module: types.ModuleType) -> Iterable[tuple[str, object]]:
    names = getattr(module, "__all__", None)
    if not isinstance(names, (list, tuple)):
        names = [name for name in dir(module) if not name.startswith("_")]
    for name in sorted({name for name in names if isinstance(name, str)}):
        if name.startswith("_"):
            continue
        try:
            yield name, getattr(module, name)
        except Exception:  # a lazy or deprecated name that fails on access
            continue


def _walk(value: object, attributes: Iterable[str]) -> object:
    for attribute in attributes:
        value = getattr(value, attribute)
    return value


# Where a script gets an object: the module to import from and the attribute chain
# whose first name it imports, ("vsdenoise", ("bm3d", "Profile")) for
# `from vsdenoise import bm3d` then `bm3d.Profile`.
Binding = typing.Tuple[str, typing.Tuple[str, ...]]


def import_line(binding: Binding) -> str:
    return f"from {binding[0]} import {binding[1][0]}"


def _key(obj: Any) -> str:
    """The dotted path of an enum, alias or preset class: its "enums" key, and its
    name in annotations."""
    name = getattr(obj, "__qualname__", None) or obj.__name__
    return f"{obj.__module__}.{name}"


class Paths:
    """How a script imports classes, functions and wrapper objects: by their public
    name in the package that exports them (`from vskernels import Mitchell`; a nested
    class through its exported owner, `from vsdenoise import bm3d` for
    bm3d.Profile), else from the defining module. Each binding is checked by walking
    it."""

    def __init__(self, modules: Mapping[str, types.ModuleType]) -> None:
        # By id: the modules keep these objects alive.
        self._direct: dict[int, list[Binding]] = {}
        # Classes reached through an exported instance (BM3D through bm3d).
        self._instances: dict[int, list[Binding]] = {}
        # By id, with the object kept alive so that its id is never reused.
        self._cache: dict[int, tuple[object, Binding | None]] = {}
        for top in sorted(modules):
            for name, value in _public_members(modules[top]):
                binding = (top, (name,))
                self._direct.setdefault(id(value), []).append(binding)
                if not isinstance(value, (type, types.ModuleType, types.FunctionType)):
                    self._instances.setdefault(id(type(value)), []).append(binding)

    def binding(self, obj: object) -> Binding | None:
        key = id(obj)
        if key not in self._cache:
            self._cache[key] = (obj, self._find(obj))
        return self._cache[key][1]

    def dotted(self, obj: object) -> str | None:
        """The object as `module.name`, valid after `import module`."""
        binding = self.binding(obj)
        return None if binding is None else ".".join((binding[0], *binding[1]))

    def _find(self, obj: object) -> Binding | None:
        # Its own package first, then the shortest module, then its own name (vstools
        # exports Range as ColorRange too).
        top = (getattr(obj, "__module__", None) or "").split(".")[0]
        own_name = getattr(obj, "__name__", None)
        candidates = sorted(
            self._direct.get(id(obj), []),
            key=lambda binding: (
                binding[0] != top,
                len(binding[0]),
                binding[1][0] != own_name,
                binding,
            ),
        )
        for candidate in candidates:
            if self._reaches(candidate, obj):
                return candidate
        qualname = getattr(obj, "__qualname__", None)
        module = getattr(obj, "__module__", None)
        if not isinstance(qualname, str) or not isinstance(module, str):
            return None
        if "<" in qualname:
            return None
        *outer_names, inner = qualname.split(".")
        if outer_names:
            try:
                outer = _walk(sys.modules[module], outer_names)
            except (KeyError, AttributeError):
                outer = None
            if outer is not None:
                for outer_module, chain in [
                    *self._direct.get(id(outer), []),
                    *self._instances.get(id(outer), []),
                ]:
                    candidate = (outer_module, (*chain, inner))
                    if self._reaches(candidate, obj):
                        return candidate
        candidate = (module, tuple(qualname.split(".")))
        return candidate if self._reaches(candidate, obj) else None

    @staticmethod
    def _reaches(binding: Binding, obj: object) -> bool:
        try:
            return _walk(importlib.import_module(binding[0]), binding[1]) is obj
        except Exception:
            return False


class Scanner:
    """Builds the catalog's functions and enums from imported modules and plugins."""

    def __init__(
        self, paths: Paths, errors: list[str], hidden: Hidden = NOTHING_HIDDEN
    ) -> None:
        self.paths = paths
        self.hidden = hidden
        self.functions: list[dict[str, Any]] = []
        # Each enum, alias or preset class's entry by its key; None when it has no
        # choices or no importable name.
        self.enums: dict[str, dict[str, Any] | None] = {}
        self.errors = errors
        self._ids: set[str] = set()
        # By id, with the object kept alive so that its id is never reused.
        self._docs: dict[int, tuple[object, tuple[str, dict[str, str]]]] = {}

    def error(self, where: str, error: BaseException) -> None:
        self.errors.append(failure(where, error))

    # Enums and annotations.

    def seed(self, modules: Mapping[str, types.ModuleType]) -> None:
        for top, name in _SEEDED_ENUMS:
            module = modules.get(top)
            value = getattr(module, name, None) if module is not None else None
            if isinstance(value, type) and issubclass(value, enum.Enum):
                self._enum(value)

    def _enum(self, cls: type[enum.Enum]) -> dict[str, Any] | None:
        """The "enums" entry of an enum class: the import of its name and its members
        as expressions on that name (bm3d.Profile.HIGH)."""
        key = _key(cls)
        if key not in self.enums:
            binding = self.paths.binding(cls)
            if binding is None:
                self.errors.append(f"enum {key}: no importable name")
                self.enums[key] = None
            else:
                base = ".".join(binding[1])
                self.enums[key] = {
                    "import": import_line(binding),
                    "members": [
                        {"name": member.name, "expr": f"{base}.{member.name}"}
                        for member in cls
                    ],
                }
        return self.enums[key]

    def _member(self, member: enum.Enum) -> str:
        """An enum member as its "enums" expression, else its repr."""
        binding = self.paths.binding(type(member))
        if binding is None:
            return repr(member)
        self._enum(type(member))
        return f"{'.'.join(binding[1])}.{member.name}"

    def _alias(self, alias: typing.TypeAliasType) -> dict[str, Any] | None:
        """The "enums" entry of a type alias with choices: the members of its enum
        (vs-jetpack's when it unites VapourSynth's and vs-jetpack's, MatrixLike ->
        Matrix), the class names of a `str | type[X]` alias (KernelLike -> "Mitchell",
        which needs no import) and Literal values."""
        key = _key(alias)
        if key in self.enums:
            return self.enums[key]
        self.enums[key] = None  # also ends a recursive alias
        try:
            value = alias.__value__
        except Exception:  # a name only defined for type checkers
            return None
        parts = _union_parts(value)
        choices: list[tuple[bool, dict[str, Any]]] = []
        literals: list[dict[str, str]] = []
        for part in parts:
            origin = typing.get_origin(part)
            entry = None
            if isinstance(part, typing.TypeAliasType):
                entry = self._alias(part)
            elif isinstance(part, type) and issubclass(part, enum.Enum):
                entry = self._enum(part)
            elif origin is type and str in parts:
                left_out = self.hidden.choices.get(key, frozenset())
                literals += [
                    choice
                    for choice in self._class_names(typing.get_args(part)[0])
                    if choice["name"] not in left_out
                ]
            elif origin is typing.Literal:
                literals += [
                    {"name": str(arg), "expr": repr(arg)}
                    for arg in typing.get_args(part)
                    if not isinstance(arg, enum.Enum)
                ]
            if entry is not None:
                choices.append((part.__module__ == "vapoursynth", entry))
        chosen = min(choices, key=lambda choice: choice[0])[1] if choices else None
        members = [*(chosen["members"] if chosen else []), *literals]
        unique = list({member["expr"]: member for member in members}.values())
        if unique:
            self.enums[key] = {
                "import": chosen["import"] if chosen else "",
                "members": unique,
            }
        return self.enums[key]

    def _class_names(self, base: object) -> list[dict[str, str]]:
        """The concrete public subclasses of a class as string choices."""
        if not isinstance(base, type) or base.__module__ == "builtins":
            return []
        found: dict[int, type] = {}
        stack = [base]
        while stack:
            cls = stack.pop()
            if id(cls) not in found:
                found[id(cls)] = cls
                stack.extend(cls.__subclasses__())
        names = {
            cls.__name__
            for cls in found.values()
            if not cls.__name__.startswith("_") and not inspect.isabstract(cls)
        }
        return [{"name": name, "expr": repr(name)} for name in sorted(names)]

    def _preset(self, value: object) -> str | None:
        """A default that is a preset of its own class (MVToolsPreset.HQ_SAD, a new
        object on each access): the preset's expression; the class's presets become
        its "enums" entry."""
        cls = type(value)
        if cls.__module__ == "builtins" or issubclass(cls, enum.Enum):
            return None
        binding = self.paths.binding(cls)
        if binding is None:
            return None
        base = ".".join(binding[1])
        members: list[dict[str, str]] = []
        match = None
        for attribute in dir(cls):
            if attribute.startswith("_"):
                continue
            try:
                preset = getattr(cls, attribute)
                if not isinstance(preset, cls):
                    continue
                expr = f"{base}.{attribute}"
                members.append({"name": attribute, "expr": expr})
                if match is None and (preset is value or preset == value):
                    match = expr
            except Exception:
                continue
        if match is not None:
            self.enums.setdefault(
                _key(cls), {"import": import_line(binding), "members": members}
            )
        return match

    def _literal(self, value: object) -> str:
        return self._member(value) if isinstance(value, enum.Enum) else repr(value)

    def format(self, obj: Any) -> str:
        """A resolved annotation as text: classes by their qualified names
        (VideoNode), enums and aliases with choices by their "enums" keys."""
        if obj is None or obj is type(None):
            return "None"
        if obj is Ellipsis:
            return "..."
        if isinstance(obj, str):
            return obj
        if isinstance(obj, annotationlib.ForwardRef):
            # A partly resolved union names its resolved parts by placeholders.
            text = obj.__forward_arg__
            extra = getattr(obj, "__extra_names__", None) or {}
            if text in extra:
                return self.format(extra[text])
            for placeholder, value in extra.items():
                text = text.replace(placeholder, self.format(value))
            return text
        if isinstance(obj, list):
            return "[" + ", ".join(self.format(arg) for arg in obj) + "]"
        if isinstance(obj, typing.TypeAliasType):
            return _key(obj) if self._alias(obj) else obj.__name__
        origin = typing.get_origin(obj)
        args = typing.get_args(obj)
        if origin is typing.Union:
            return " | ".join(self.format(arg) for arg in args)
        if origin is typing.Literal:
            return f"Literal[{', '.join(self._literal(arg) for arg in args)}]"
        if origin is typing.Annotated:
            return self.format(args[0])
        if origin is not None:
            if not args:
                return self.format(origin)
            return f"{self.format(origin)}[{', '.join(self.format(a) for a in args)}]"
        if isinstance(obj, type):
            if issubclass(obj, enum.Enum) and self._enum(obj):
                return _key(obj)
            if obj.__module__ == "builtins" or "<" in obj.__qualname__:
                return obj.__name__
            return obj.__qualname__
        if isinstance(obj, (typing.TypeVar, typing.ParamSpec, typing.TypeVarTuple)):
            return obj.__name__
        text = repr(obj)
        return text.removeprefix("typing.")

    def annotation(
        self, value: object, globals_: Mapping[str, Any], locals_: Mapping[str, Any]
    ) -> str:
        """An annotation (source text from the signature) resolved in the function's
        own module, as text; the source text when it does not resolve."""
        if value is inspect.Parameter.empty:
            return ""
        if not isinstance(value, str):
            return self.format(value)
        try:
            resolved = annotationlib.ForwardRef(value).evaluate(
                globals=dict(globals_),
                locals=dict(locals_),
                format=annotationlib.Format.FORWARDREF,
            )
        except Exception:
            return value
        text = self.format(resolved)
        return value if _PLACEHOLDER in text else text

    def default(self, value: object) -> str | None:
        """A default as source text: an enum member or a preset as its "enums"
        expression, a class, function or exported object as its dotted path
        (vskernels.Catrom), else its repr."""
        if value is inspect.Parameter.empty:
            return None
        if isinstance(value, enum.Enum):
            return self._member(value)
        is_class = isinstance(value, type)
        if (
            is_class
            or inspect.isfunction(value)
            or type(value).__module__ != "builtins"
        ):
            # A class, a function or an exported object (the gauss_blur wrapper).
            dotted = self.paths.dotted(value)
            if dotted is not None:
                return dotted
            preset = None if is_class else self._preset(value)
            if preset is not None:
                return preset
        try:
            # Without memory addresses ("<function <lambda>>"), so that equal scans
            # write equal catalogs.
            return _ADDRESS.sub("", repr(value))
        except Exception:
            return f"<{type(value).__name__}>"

    # Signatures.

    def params(
        self,
        signature: inspect.Signature,
        globals_: Mapping[str, Any],
        locals_: Mapping[str, Any],
        skip_first: bool = False,
    ) -> list[dict[str, Any]]:
        params: list[dict[str, Any]] = []
        values = list(signature.parameters.values())
        for param in values[1:] if skip_first else values:
            kind = _KINDS.get(param.kind)
            if kind is None:
                continue
            annotation = self.annotation(param.annotation, globals_, locals_)
            if annotation == "Never":
                continue
            if kind == "var_positional" and "VideoNode" not in annotation:
                continue
            default = None if kind == "var_keyword" else self.default(param.default)
            params.append(_param(param.name, annotation, default, kind))
        return params

    def doc(self, obj: object) -> tuple[str, dict[str, str]]:
        """The description and argument help of a docstring (inherited methods share
        one)."""
        key = id(obj)
        if key not in self._docs:
            self._docs[key] = (obj, split_doc(inspect.getdoc(obj) or ""))
        return self._docs[key][1]

    def add(self, entry: dict[str, Any]) -> None:
        if entry["id"] in self.hidden.methods:
            return
        if entry["id"] in self._ids:
            self.errors.append(f"{entry['id']}: listed twice; the first one is kept")
            return
        self._ids.add(entry["id"])
        self.functions.append(entry)

    # Python modules.

    def scan_module(self, top: str, module: types.ModuleType, source: str) -> None:
        for name, value in _public_members(module):
            try:
                if isinstance(value, type):
                    self.scan_class(top, name, value, source)
                elif callable(value) and not isinstance(value, types.ModuleType):
                    self.scan_function(top, name, value, source)
            except Exception as error:
                self.error(f"{top}.{name}", error)

    def scan_function(self, top: str, name: str, value: object, source: str) -> None:
        target = _unwrapped(value)
        if not inspect.isfunction(target) or not _owned(target, top):
            return
        signature = inspect.signature(
            target, annotation_format=annotationlib.Format.STRING
        )
        globals_ = target.__globals__
        returns = self.annotation(signature.return_annotation, globals_, {})
        # Library helpers that make no clip are no nodes; a function of the user's or
        # of an installed filter script (vsrepo's scripts have no annotations) without
        # a return annotation is taken at its word.
        if not gives_clips(returns) and (source not in ("user", "filter") or returns):
            return
        doc, arg_docs = self.doc(target)
        self.add(
            {
                "id": f"{top}.{name}",
                "source": source,
                "module": top,
                "import": f"from {top} import {name}",
                "call": name,
                "kind": "function",
                "params": self.params(signature, globals_, {}),
                "returns": returns,
                "doc": doc,
                "arg_docs": arg_docs,
            }
        )

    def scan_enum(self, top: str, name: str, cls: type[enum.Enum], source: str) -> None:
        """An enum whose members filter a clip when called (vsdenoise's
        `Prefilter.DFTTEST(clip)`): one entry of kind "members", its member names
        under "members", called as `<name>.<member>(<clip>, <params>)`."""
        owner = next(
            (k for k in cls.__mro__ if "__call__" in vars(k) and k is not object),
            None,
        )
        function = vars(owner)["__call__"] if owner is not None else None
        if not inspect.isfunction(function) or not _owned(function, top):
            return
        signature = inspect.signature(
            function, annotation_format=annotationlib.Format.STRING
        )
        globals_ = function.__globals__
        returns = self.annotation(signature.return_annotation, globals_, vars(owner))
        params = self.params(signature, globals_, vars(owner), skip_first=True)
        # Members that take a clip first (not *clips; not vstools' decorators, which
        # take a clip or a function).
        members = [member.name for member in cls]
        first = params[0] if params else {"annotation": "", "kind": ""}
        if (
            not gives_clips(returns)
            or not members
            or "VideoNode" not in first["annotation"]
            or "Callable" in first["annotation"]
            or first["kind"] == "var_positional"
        ):
            return
        doc, arg_docs = self.doc(function)
        self.add(
            {
                "id": f"{top}.{name}",
                "source": source,
                "module": top,
                "import": f"from {top} import {name}",
                "call": f"{name}.<member>",
                "kind": "members",
                "members": members,
                "params": params,
                "returns": returns,
                "doc": self.doc(cls)[0] or doc,
                "arg_docs": arg_docs,
            }
        )

    def scan_class(self, top: str, name: str, cls: type, source: str) -> None:
        """Class-based operations: each public method that returns a clip, called as
        `Cls(<init>).method(<clip>, <params>)` (sources such as
        `BestSource(<init>).source(<path>)` take no clip)."""
        if issubclass(cls, enum.Enum) and _owned(cls, top):
            self.scan_enum(top, name, cls, source)
            return
        if (
            not _owned(cls, top)
            or f"{top}.{name}" in self.hidden.classes
            or issubclass(cls, (enum.Enum, BaseException))
            or inspect.isabstract(cls)
            or typing.is_typeddict(cls)
            or getattr(cls, "_is_protocol", False)
        ):
            return
        init: list[dict[str, Any]] | None = None
        init_docs: dict[str, str] = {}
        for attribute in sorted(dir(cls)):
            if attribute.startswith("_"):
                continue
            function = _method_function(cls, attribute)
            if function is None:
                continue
            try:
                function = _alias_target(cls, function)
                if init is None:
                    init, init_docs = self._init(cls)
                self._scan_method(
                    (top, name, source), cls, attribute, function, init, init_docs
                )
            except Exception as error:
                self.error(f"{top}.{name}.{attribute}", error)
                if init is None:
                    return

    def _init(self, cls: type) -> tuple[list[dict[str, Any]], dict[str, str]]:
        """The constructor's parameters and their help (class and __init__ Args)."""
        signature = inspect.signature(
            cls, annotation_format=annotationlib.Format.STRING
        )
        init = getattr(cls, "__init__", None)
        globals_ = getattr(init, "__globals__", None) or vars(
            sys.modules[cls.__module__]
        )
        docs = {**self.doc(cls)[1], **self.doc(init)[1]} if init is not None else {}
        return self.params(signature, globals_, vars(cls)), docs

    def _scan_method(
        self,
        where: tuple[str, str, str],
        cls: type,
        attribute: str,
        function: Callable[..., Any],
        init: list[dict[str, Any]],
        init_docs: dict[str, str],
    ) -> None:
        top, name, source = where
        owner = next((k for k in cls.__mro__ if attribute in vars(k)), cls)
        signature = inspect.signature(
            function, annotation_format=annotationlib.Format.STRING
        )
        globals_ = function.__globals__
        returns = self.annotation(signature.return_annotation, globals_, vars(owner))
        if not gives_clips(returns):
            return
        params = self.params(signature, globals_, vars(owner), skip_first=True)
        doc, arg_docs = self.doc(function)
        self.add(
            {
                "id": f"{top}.{name}.{attribute}",
                "source": source,
                "module": top,
                "import": f"from {top} import {name}",
                "call": f"{name}(...).{attribute}",
                "kind": "bound",
                "init_params": init,
                "params": params,
                "returns": returns,
                "doc": doc,
                "arg_docs": {**arg_docs, **init_docs},
            }
        )

    # Plugins.

    def scan_plugins(self, core: Any) -> None:
        for plugin in sorted(core.plugins(), key=lambda plugin: plugin.namespace):
            try:
                self.scan_plugin(plugin)
            except Exception as error:
                self.error(f"plugin {plugin.namespace}", error)

    def scan_plugin(self, plugin: Any) -> list[str]:
        """Adds the plugin's functions that return a clip, each with the plugin's
        identifier and the file it was loaded from (`plugin_path`: None for a plugin
        built into the core, resize); returns the names of the others."""
        left_out: list[str] = []
        for function in plugin.functions():
            returns = plugin_returns(function.return_signature)
            if "VideoNode" not in returns:
                left_out.append(function.name)
                continue
            self.add(
                {
                    "id": f"{plugin.namespace}.{function.name}",
                    "source": "plugin",
                    "module": plugin.namespace,
                    "import": "",
                    "call": f"core.{plugin.namespace}.{function.name}",
                    "kind": "plugin",
                    "identifier": plugin.identifier,
                    "path": plugin.plugin_path,
                    "params": plugin_params(function.signature),
                    "returns": returns,
                    "doc": plugin.name,
                    "arg_docs": {},
                }
            )
        return left_out


def _method_function(cls: type, attribute: str) -> Any:
    """The function of a class's method, or None: jetpytools' inject_self keeps it on
    `_function`, and so does an inject_kwargs_params inside it (the edge detectors'
    edgemask)."""
    try:
        function = inspect.getattr_static(cls, attribute)
    except AttributeError:
        return None
    for _ in range(_WRAPPER_DEPTH):
        if inspect.isfunction(function):
            return function
        function = getattr(function, "_function", None)
    return function if inspect.isfunction(function) else None


def _alias_target(cls: type, function: Any) -> Any:
    """The method an alias calls (Morpho.black_hat, "Alias for [bottom_hat]...",
    which takes *args and **kwargs and copies bottom_hat's signature for type checkers
    only): its signature and help are the alias's. Any other method is itself."""
    match = _ALIAS.match(inspect.getdoc(function) or "")
    if match is None:
        return function
    signature = inspect.signature(
        function, annotation_format=annotationlib.Format.STRING
    )
    params = list(signature.parameters.values())[1:]
    if not params or any(p.kind not in _VARIADIC for p in params):
        return function
    return _method_function(cls, match[1]) or function


def gives_clips(returns: str) -> bool:
    """A return annotation of a clip or clips: a member of its union is a clip
    ("VideoNode", "vs.VideoNode | PrefilterPartial", mc_degrain's "VideoNode |
    tuple[...]") or a sequence of clips ("list[VideoNode]"); not a tuple of a clip and
    something else (transpose's, expect_bits'), of lists (get_progressive_dehardsub's),
    or a function that makes clips (vstools' decorators)."""
    try:
        node = ast.parse(returns, mode="eval").body
    except SyntaxError:
        return "VideoNode" in returns
    return any(
        _is_clip(member)
        or (
            isinstance(member, ast.Subscript)
            and _last_name(member.value) in _SEQUENCES
            and all(_is_clip(item) for item in _items(member.slice))
        )
        for member in _members(node)
    )


_SEQUENCES = {"list", "List", "Sequence", "tuple", "Tuple", "Iterable"}


def _members(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return [*_members(node.left), *_members(node.right)]
    return [node]


def _items(node: ast.expr) -> list[ast.expr]:
    """A subscript's types, each union's members among them; `...` left out."""
    items = node.elts if isinstance(node, ast.Tuple) else [node]
    return [
        member
        for item in items
        if not (isinstance(item, ast.Constant) and item.value is Ellipsis)
        for member in _members(item)
    ]


def _is_clip(node: ast.expr) -> bool:
    return isinstance(node, (ast.Name, ast.Attribute)) and "VideoNode" in _last_name(
        node
    )


def _last_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _union_parts(value: object) -> list[object]:
    if typing.get_origin(value) is typing.Union:
        return list(typing.get_args(value))
    return [value]


def failure(where: str, error: BaseException) -> str:
    return f"{where}: {type(error).__name__}: {error}"[:ERROR_CHARS]


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _step(text: str) -> None:
    print(STEP + text, file=sys.stderr, flush=True)


def _import_all(
    tops: Iterable[str], label: str, errors: list[str]
) -> dict[str, types.ModuleType]:
    modules: dict[str, types.ModuleType] = {}
    for top in tops:
        _step(f"importing the {label} {top}")
        try:
            modules[top] = importlib.import_module(top)
        except (Exception, SystemExit) as error:
            errors.append(failure(f"{label} {top}", error))
    return modules


def _name_taken(name: str) -> str | None:
    """Why a file's module name cannot be used, or None: a name chaiNNer's scripts
    bind, or one an imported or installed module (on sys.path) or one of chaiNNer's
    has, which the generated script would import instead."""
    if name in SCRIPT_NAMES or _NODE_VAR.fullmatch(name):
        return f"chaiNNer's scripts use the name {name}"
    try:
        taken = (
            name in sys.modules
            or importlib.util.find_spec(name)
            or importlib.machinery.PathFinder.find_spec(name, [str(_BACKEND_SRC)])
        )
    except (ImportError, ValueError):
        taken = True
    if taken:
        return f"an installed module or one of chaiNNer's has the name {name}"
    return None


def _import_user_files(
    user_dir: Path, errors: list[str], label: str = "user file"
) -> dict[str, types.ModuleType]:
    """The folder's *.py files (the user's, or the installed filter scripts with
    `label` "filter script") as modules named by their file names. A file whose name
    is taken is skipped."""
    if not user_dir.is_dir():
        return {}
    files: list[Path] = []
    for path in sorted(user_dir.glob("*.py")):
        if not path.stem.isidentifier():
            errors.append(f"{label} {path.name}: the name is not a Python module name")
            continue
        taken = _name_taken(path.stem)
        if taken is not None:
            errors.append(f"{label} {path.name}: {taken}; rename the file")
            continue
        files.append(path)
    # Imported as the generated scripts import them, so the files may import each
    # other; no installed module has these names.
    sys.path.append(str(user_dir))
    modules: dict[str, types.ModuleType] = {}
    for path in files:
        _step(f"importing the {label} {path.name}")
        try:
            modules[path.stem] = importlib.import_module(path.stem)
        except (Exception, SystemExit) as error:
            errors.append(failure(f"{label} {path.name}", error))
    return modules


def scan(
    user_dir: Path, modules_file: Path, scripts_dir: Path | None = None
) -> dict[str, Any]:
    """The catalog: everything is imported first, so that subclass lists (the
    kernels of KernelLike) include the user's classes. A filter script named like a
    user file is skipped."""
    vapoursynth = importlib.import_module("vapoursynth")
    errors: list[str] = []
    distributions = importlib.metadata.packages_distributions()
    jetpack = _import_all(
        sorted(
            top
            for top, names in distributions.items()
            if _normalized(JETPACK) in map(_normalized, names)
        ),
        "vs-jetpack module",
        errors,
    )
    try:
        names = user_module_names(modules_file)
    except ValueError as error:
        errors.append(str(error))
        names = []
    user_tops = [top for name in names for top in import_names(name, distributions)]
    for top in [top for top in user_tops if top in SCRIPT_NAMES]:
        errors.append(f"user module {top}: chaiNNer's scripts use the name {top}")
        user_tops.remove(top)
    user_modules = _import_all(dict.fromkeys(user_tops), "user module", errors)
    user_files = _import_user_files(user_dir, errors)
    filter_scripts = (
        _import_user_files(scripts_dir, errors, "filter script")
        if scripts_dir is not None
        else {}
    )
    _step("listing the functions")

    modules = {
        "vapoursynth": vapoursynth,
        **jetpack,
        **user_modules,
        **user_files,
        **filter_scripts,
    }
    scanner = Scanner(
        Paths(modules), errors, HIDDEN.get(_version(JETPACK) or "", NOTHING_HIDDEN)
    )
    scanner.seed(modules)
    for top, module in jetpack.items():
        scanner.scan_module(top, module, "jetpack")
    scanner.scan_plugins(vapoursynth.core)
    for top, module in {**user_modules, **user_files}.items():
        scanner.scan_module(top, module, "user")
    for top, module in filter_scripts.items():
        scanner.scan_module(top, module, "filter")
    return {
        "schema": SCHEMA,
        # chaiNNer writes the key of the scanned state.
        "key": {},
        "functions": scanner.functions,
        "enums": {
            key: entry
            for key, entry in sorted(scanner.enums.items())
            if entry and entry["members"]
        },
        "errors": errors,
    }


def _load_installed(
    core: Any, plugins_dir: Path, replacing: Iterable[str] = ()
) -> list[str]:
    """Loads the installed filters' plugins without the paths `replacing` (relative to
    `plugins_dir`, with "/": the files or the subfolder of the package the probed file
    updates). A subfolder nothing is left out of is loaded as R81's autoload does, with
    LoadAllPlugins, which logs and skips what it cannot load; the other files one by
    one with LoadPlugin, as are loose files. Returns those files' errors (a library
    beside the plugins, such as FFTW, is no plugin and says so). On Windows each
    subfolder is also added to the DLL search, so that a probed plugin finds the
    libraries an installed package put beside the plugins (the plugin's own folder is
    searched first)."""
    errors: list[str] = []
    if not plugins_dir.is_dir():
        return errors
    left_out = {path.strip("/").lower() for path in replacing}

    def relative(path: Path) -> str:
        return path.relative_to(plugins_dir).as_posix().lower()

    def load_file(path: Path) -> None:
        try:
            core.std.LoadPlugin(path=str(path))
        except Exception as error:
            errors.append(failure(f"installed plugin {relative(path)}", error))

    folders: list[str] = []
    for entry in sorted(plugins_dir.iterdir()):
        name = relative(entry)
        if name in left_out:
            continue
        if not entry.is_dir():
            # a loose library is loaded too (it says it is none); manifests and
            # weights are not
            if entry.suffix.lower() in _PLUGIN_SUFFIXES:
                load_file(entry)
            continue
        folders.append(str(entry))
        if not any(path.startswith(name + "/") for path in left_out):
            core.std.LoadAllPlugins(path=str(entry))
            continue
        for path in sorted(entry.rglob("*")):
            if (
                path.is_file()
                and path.suffix.lower() in _PLUGIN_SUFFIXES
                and relative(path) not in left_out
            ):
                load_file(path)
    if sys.platform == "win32":
        # VapourSynth loads a plugin with the default DLL directories (PATH is not
        # among them, these are)
        _KEPT.extend(os.add_dll_directory(folder) for folder in folders)
    return errors


def _provider(core: Any, message: str) -> dict[str, Any] | None:
    """The loaded plugin that a refusal for a taken identifier or namespace names."""
    match = _TAKEN.search(message)
    if match is None or (match["identifier"] is None and match["namespace"] is None):
        return None
    for plugin in core.plugins():
        if match["identifier"] in (plugin.identifier, None) and match["namespace"] in (
            plugin.namespace,
            None,
        ):
            return {
                "identifier": plugin.identifier,
                "namespace": plugin.namespace,
                "path": plugin.plugin_path,
            }
    return None


def _core_without(vapoursynth: Any, distribution: str) -> tuple[Any, list[str]]:
    """A core that loads the Python environment's plugins itself instead of R81's
    autoload (core creation flag DISABLE_AUTO_LOADING, through an environment policy
    registered before the first use of the core), without the files of `distribution`,
    the installed wheel the probed file updates. Returns it and the load errors."""

    class NoAutoload(vapoursynth.EnvironmentPolicy):
        def on_policy_registered(self, api: Any) -> None:
            self.environment = api.create_environment(
                vapoursynth.CoreCreationFlags.DISABLE_AUTO_LOADING
            )

        def on_policy_cleared(self) -> None:
            pass

        def get_current_environment(self) -> Any:
            return self.environment

        def set_environment(self, environment: Any) -> Any:
            previous, self.environment = self.environment, environment
            return previous

    policy = NoAutoload()
    _KEPT.append(policy)
    vapoursynth.register_policy(policy)
    # R81's own plugin folder, inside its package
    site = Path(vapoursynth.__file__).resolve().parent / "plugins"
    left_out = []
    try:
        owner = importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        # not installed: none of its files is there to leave out
        pass
    else:
        for file in owner.files or []:
            located = Path(str(owner.locate_file(file))).resolve()
            if site in located.parents:
                left_out.append(located.relative_to(site).as_posix())
    core = vapoursynth.core
    return core, _load_installed(core, site, left_out)


def probe_plugin(
    path: Path,
    plugins_dir: Path | None = None,
    replacing: Iterable[str] = (),
    replacing_distribution: str | None = None,
) -> dict[str, Any]:
    """Loads one plugin file into the core, after the installed filters' plugins of
    `plugins_dir` without the paths `replacing` (the package this file updates), and
    lists it as the scan does, or says why VapourSynth refused it (an API 3 plugin may
    be refused by an error or by a log message alone). A taken identifier or namespace
    names the plugin that has it ("provider"): another installed filter, or one of
    the Python environment's plugins. `replacing_distribution`: the file updates that
    installed wheel, whose plugin R81 would autoload; the core then loads the
    environment's other plugins itself."""
    vapoursynth = importlib.import_module("vapoursynth")
    if replacing_distribution is None:
        core, errors = vapoursynth.core, []
    else:
        core, errors = _core_without(vapoursynth, replacing_distribution)
    if plugins_dir is not None:
        errors += _load_installed(core, plugins_dir, replacing)
    loaded = {plugin.identifier for plugin in core.plugins()}
    messages: list[str] = []
    handle = core.add_log_handler(lambda _kind, message: messages.append(message))
    # The core's own note that a handler was installed.
    messages.clear()
    try:
        core.std.LoadPlugin(path=str(path))
    except vapoursynth.Error as error:
        messages.append(str(error))
    finally:
        core.remove_log_handler(handle)
    message = "\n".join(messages)[:ERROR_CHARS]
    new = [plugin for plugin in core.plugins() if plugin.identifier not in loaded]
    if not new:
        if _API3.search(message):
            return {"status": "unsupported", "reason": "api3", "message": message}
        if _TAKEN.search(message):
            return {
                "status": "already_provided",
                "message": message,
                "provider": _provider(core, message),
            }
        return {"status": "load_failed", "reason": "not_a_plugin", "message": message}
    (plugin,) = new
    scanner = Scanner(Paths({}), errors)
    left_out = scanner.scan_plugin(plugin)
    return {
        "status": "loaded" if scanner.functions else "no_clip_functions",
        "identifier": plugin.identifier,
        "namespace": plugin.namespace,
        "name": plugin.name,
        "path": plugin.plugin_path,
        "functions": scanner.functions,
        "left_out": left_out,
        "errors": errors,
    }


def probe_module(
    folder: Path,
    name: str,
    scripts_dir: Path | None,
    replacing: bool = False,
    import_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Imports the module `name` of `folder`, with `import_dirs` (a stage's unpacked
    wheels it requires) and the installed filter scripts (`scripts_dir`) importable
    after it, and lists it as the scan lists a filter script. The installed script of
    that name is taken unless `replacing` (the module updates it: the staged one is
    found first)."""
    vapoursynth = importlib.import_module("vapoursynth")
    taken = _name_taken(name)
    if taken is None and not replacing and scripts_dir is not None:
        if (scripts_dir / f"{name}.py").is_file():
            taken = f"an installed filter script has the name {name}"
    if taken is not None:
        return {"status": "already_provided", "name": name, "message": taken}
    sys.path.append(str(folder))
    sys.path.extend(str(extra) for extra in import_dirs)
    if scripts_dir is not None:
        sys.path.append(str(scripts_dir))
    try:
        module = importlib.import_module(name)
    except (Exception, SystemExit) as error:
        return {
            "status": "load_failed",
            "reason": "import_failed",
            "name": name,
            "message": failure(f"filter script {name}", error),
        }
    errors: list[str] = []
    scanner = Scanner(Paths({"vapoursynth": vapoursynth, name: module}), errors)
    scanner.scan_module(name, module, "filter")
    return {
        "status": "loaded" if scanner.functions else "no_clip_functions",
        "name": name,
        "path": module.__file__,
        "functions": scanner.functions,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lists VapourSynth functions as chaiNNer's catalog JSON."
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--user-dir", type=Path)
    parser.add_argument("--modules-file", type=Path)
    parser.add_argument("--scripts-dir", type=Path)
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--probe-plugin", type=Path, metavar="FILE")
    probe.add_argument("--probe-module", nargs=2, metavar=("DIR", "NAME"))
    # The installed filters' plugin folder, loaded by the probe itself.
    parser.add_argument("--plugins-dir", type=Path)
    # The installed package the probed file updates: its plugin files or subfolder
    # (relative to --plugins-dir, one per --replacing), or its script module.
    parser.add_argument("--replacing", action="append", default=[])
    # The installed wheel (distribution name) the probed plugin file updates.
    parser.add_argument("--replacing-distribution")
    # A folder the probed module may import from (a stage's unpacked wheel), one each.
    parser.add_argument("--import-dir", action="append", default=[], type=Path)
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    if args.probe_plugin is not None:
        result = {
            "schema": SCHEMA,
            **probe_plugin(
                args.probe_plugin,
                args.plugins_dir,
                args.replacing,
                args.replacing_distribution,
            ),
        }
    elif args.probe_module is not None:
        folder, name = args.probe_module
        result = {
            "schema": SCHEMA,
            **probe_module(
                Path(folder),
                name,
                args.scripts_dir,
                name in args.replacing,
                args.import_dir,
            ),
        }
    elif args.user_dir is None or args.modules_file is None:
        parser.error("the scan needs --user-dir and --modules-file")
    else:
        result = scan(args.user_dir, args.modules_file, args.scripts_dir)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
