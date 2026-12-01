"""The VapourSynth catalog in chaiNNer's worker: keeps `<storage>\\vapoursynth\\catalog.json`
current (scan.py rescans in a child process when what it lists changed; the host has
installed the user's listed modules, user_modules.py), and turns the catalog and the
overlays into Methods with their families and stable input ids. VapourSynth itself is
never imported here.

Storage folder (`<storage>\\vapoursynth`, from CHAINNER_VS_DIR): catalog.json, user\\*.py
(user functions), user_modules.toml (`modules = ["vs_colorfix"]`, pip requirements) and
overlays\\*.toml. Overlays are TOML tables `[method."<id>"]` with `label`, `family`,
`simple` (parameter names), `labels` (parameter -> plain name), `help` (the method's
pop-up), `docs` (parameter -> its pop-up; `init_docs` first for a constructor
parameter), `choices` (a group's dropdown entry -> its pop-up), `hidden`
(parameters left out, keeping their defaults), `annotations` (parameter -> annotation
text, e.g. a catalog enums key; a name the function does not have becomes one more
keyword argument of its **kwargs), `defaults` (parameter -> the value its input
starts with: a number, a text or a dropdown choice's Python source, which the node
then writes) and, for a group, `class_default` (the class or member preselected in its
dropdown, whose key is "class" in `simple` and `labels`) and `images` (true: the function looks
only at the current frame, so its Clip input also takes an image; false: it does not);
shipped overlays load first, the user's win. `hide = true` leaves a method (or a
group) out of every node. `rank` (a whole number) lists a method under "Common" in
its node, ranked ones first by rank; a user's overlay that gives any other key but
the texts (help, docs, init_docs, choices) lists it there too, after them. Shipped
overlays list methods by rank only. Tables `[param."<name>"]` (the
shipped glossary.toml) apply to every parameter of that name whose annotation contains
their `annotation` (if given): `doc` is its pop-up when no overlay gives one, before
the docstring's text with `override = true`, else only where the docstring has none;
`label` its plain name where the overlay's labels give none; `hidden = true` leaves
the parameter out as the overlay key does.

Images: frame_methods.json lists what was measured to look only at the current frame
(native/tools/vs_frame_probe.py), for the versions it names. Under other versions, and
for functions it does not list, Clip takes clips only unless an overlay says otherwise.

Calls and enum members are module-qualified (`import vsdenoise`, then
`vsdenoise.bm3d(...)`; catalog_types.qualified), so that no two imports of a script
shadow each other; a function of the user folder's files also names that folder, which
the script puts on sys.path.

Groups: the same method of GROUP_MIN or more classes of one module
(`Mitchell().scale`, `Catrom().scale`, ...) is one method "<module>.*.<name>" with a
class dropdown, and an enum whose members filter a clip (`Prefilter.DFTTEST(clip)`)
is one method with a member dropdown."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import tempfile
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import tomllib
from sanic.log import logger

from ..owned_job import worker_child
from .catalog_types import VARIADIC, Method, Param, qualified
from .filters.layout import FAMILIES, LAYOUT, node_list
from .filters.probe import SCAN_PY, stderr_tail
from .scan import SCHEMA, STEP, project_name, user_module_names
from .script import BRIDGE_IMPORT
from .user_modules import MODULES_FILE
from .vs_paths import VSPathsError, storage_dir, vs_env, vs_python, vspipe

SCAN_TIMEOUT = 120
SHIPPED_OVERLAYS = Path(__file__).with_name("overlays")
FRAME_METHODS = Path(__file__).with_name("frame_methods.json")
CATALOG = "catalog.json"
USER_DIR = "user"
OVERLAY_DIR = "overlays"
# The installed filters (vs_paths.filters_dir() of the storage folder).
FILTER_PLUGINS = Path("filters", "plugins")
FILTER_SCRIPTS = Path("filters", "scripts")

# Input ids below this are the family nodes' fixed inputs (0 main clip, 1 Method,
# 2 Simple/Advanced, 3 Use as filter).
FIRST_INPUT_ID = 1000
# Classes of one module sharing a method that become one method with a class dropdown.
GROUP_MIN = 5
# A group's dropdown, as a parameter name in `simple`, `labels` and input ids.
CLASS = "class"
# Overlay keys a group passes on to each member.
_MEMBER_KEYS = ("hidden", "annotations", "labels", "defaults", "docs", "init_docs")
# Of those, the ones a member's own overlay extends rather than replaces: its text of
# one parameter keeps the group's texts of the others.
_MERGED_KEYS = ("docs", "init_docs")
# Overlay keys whose tables a later file extends name by name rather than replaces.
_NAME_TABLES = frozenset({"labels", "docs", "init_docs", "choices"})
# Overlay keys that only give texts.
_TEXT_KEYS = frozenset({"help", "docs", "init_docs", "choices"})
# Methods and enum members called through chaiNNer's helper in the script, in place of
# vs-jetpack's.
BRIDGED = {
    "vsdeband.Grainer.POISSON": "chainner_vs.poisson_grain",
    "vsdenoise.bm3d": "chainner_vs.bm3d",
    "placebo.Shader": "chainner_vs.glsl_shader",
    "zsmooth.DegrainMedian": "chainner_vs.degrain_median",
}
# Classes of a class group whose members are called through chaiNNer's subclass.
BRIDGED_CLASSES = {"vsscale.PlaceboShader": "chainner_vs.PlaceboShader"}


def _param_entries(
    params: Sequence[tuple[str, str, str | None]],
) -> list[dict[str, Any]]:
    return [
        {"name": n, "annotation": a, "default": d, "kind": "keyword"}
        for n, a, d in params
    ]


_SHADER_FILES = (
    ("shader", "SPathLike", None),
    *((f"shader_{i}", "SPathLike | None", "None") for i in range(2, 9)),
)
# The parameters of a bridged function or class that differ from the scanned ones
# (chainner_vs.glsl): replaced at every load, so a cached catalog needs no rescan.
SIGNATURES: dict[str, dict[str, Any]] = {
    "placebo.Shader": {
        "kind": "function",
        "params": _param_entries(
            [
                ("clip", "VideoNode", None),
                *_SHADER_FILES,
                ("options", "str | None", "None"),
                (
                    "size",
                    "Literal['Automatic', '1x', '2x', '3x', '4x', 'Custom']",
                    "'Automatic'",
                ),
                ("width", "int | None", "None"),
                ("height", "int | None", "None"),
                ("filter", "str", "'ewa_lanczos'"),
                ("antiring", "float", "0.0"),
                ("linearize", "bool", "True"),
                ("sigmoidize", "bool", "True"),
            ]
        ),
    },
    **{
        f"vsscale.PlaceboShader.{name}": {
            "init_params": _param_entries(
                [
                    *_SHADER_FILES[:4],
                    ("options", "str | None", "None"),
                    (
                        "kernel",
                        "vskernels.abstract.base.KernelLike",
                        "vskernels.Catrom",
                    ),
                    ("scaler", "vskernels.abstract.base.ScalerLike | None", "None"),
                    ("shifter", "vskernels.abstract.base.KernelLike | None", "None"),
                ]
            )
        }
        for name in ("scale", "supersample")
    },
}


def _own(name: str, params: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    """The catalog entry of chainner_vs.<name>(clip, <params>): (name, annotation,
    default source) each."""
    return {
        "id": f"chainner_vs.{name}",
        "source": "chainner",
        "module": "chainner_vs",
        "call": f"chainner_vs.{name}",
        "kind": "function",
        "params": [
            {"name": n, "annotation": a, "default": d, "kind": "keyword"}
            for n, a, d in [("clip", "VideoNode", None), *params]
        ],
        "returns": "VideoNode",
        "doc": "",
        "arg_docs": {},
    }


# chaiNNer's own methods (chainner_vs), as catalog entries: added at every load, so a
# cached catalog needs no rescan. test_vapoursynth_families checks them against the code.
CHAINNER_FUNCTIONS = (
    _own(
        "range_fix",
        [
            (
                "mode",
                "Literal['Compress (Full to Limited)', 'Expand (Limited to Full)']",
                "'Compress (Full to Limited)'",
            )
        ],
    ),
    _own(
        "detelecine",
        [
            ("tff", "bool", "True"),
            ("postprocess", "bool", "True"),
            ("cycle", "int", "5"),
        ],
    ),
    _own(
        "scale_by",
        [
            ("factor", "float", "0.5"),
            (
                "kernel",
                "Literal['Hermite', 'Catrom', 'Mitchell', 'Lanczos', 'Bilinear']",
                "'Hermite'",
            ),
            ("linear", "bool", "True"),
        ],
    ),
)
_ID_MASK = 0x7FFFFFFF
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The family of a function of a module that spans many families (vstools, std, ...);
# the ones not listed go to Any Function. A leftover moves here only when its family
# node has no friendlier form of it (the plugins vs-jetpack wraps stay in Any Function).
FUNCTION_FAMILIES: dict[str, str] = {
    **dict.fromkeys(
        [
            "vstools.initialize_clip",
            "vstools.finalize_clip",
            "vstools.Sar.apply",
            "vstools.merge_clip_props",
            "std.SetFrameProps",
            "std.SetFrameProp",
            "std.RemoveFrameProps",
            "std.CopyFrameProps",
            "std.SetFieldBased",
            "std.ClipToProp",
            "std.PropToClip",
        ],
        "Clip Properties",
    ),
    # A function the name table (filters/suggest.py) puts in one of the six newer
    # nodes (Crop and Borders ... Text and Subtitles) is in that node, here, in
    # MODULE_FAMILIES or in a shipped overlay's family (test_vapoursynth_families).
    **dict.fromkeys(
        [
            "std.AssumeFPS",
            "vstools.change_fps",
            *(
                f"mvu.{name}"
                for name in (
                    "Analyse",
                    "AnalyseMany",
                    "Compensate",
                    "DepanAnalyse",
                    "DepanCompensate",
                    "DepanEstimate",
                    "DepanStabilise",
                    "Flow",
                    "FlowBlur",
                    "FlowFPS",
                    "FlowInter",
                    "OcclusionMask",
                    "Recalculate",
                    "SADMask",
                    "Super",
                    "VectorLengthMask",
                )
            ),
        ],
        "Motion and Frame Rate",
    ),
    **dict.fromkeys(
        [
            "std.PlaneStats",
            "vszip.PlaneAverage",
            "vszip.PlaneMinMax",
            "vszip.SSIMULACRA2",
            "vszip.XPSNR",
            "vszip.ColorMap",
            "vstools.sc_detect",
            "vsdeinterlace.get_field_difference",
            "mvu.SCDetection",
            "fmtc.histluma",
        ],
        "Measure",
    ),
    **dict.fromkeys(["vsdenoise.deblock_qed", "vsdenoise.mpeg2stinx"], "Deblock"),
    **dict.fromkeys(
        ["vstools.depth", "vstools.limiter", "vstools.match_clip", "std.Limiter"],
        "Convert Format",
    ),
    **dict.fromkeys(
        [
            "vstools.Padder.mirror",
            "vstools.Padder.repeat",
            "vstools.Padder.color",
            "vstools.Padder.crop",
            "std.Crop",
            "std.CropAbs",
            "std.CropRel",
            "std.AddBorders",
            "std.FlipHorizontal",
            "std.FlipVertical",
            "std.Transpose",
            "std.Turn90",
            "std.Turn180",
            "std.Turn270",
        ],
        "Crop and Borders",
    ),
    **dict.fromkeys(
        ["std.DoubleWeave", "std.SeparateFields", "bwdif.Bwdif"], "Deinterlace"
    ),
    **dict.fromkeys(
        [
            "vstools.replace_ranges",
            "vstools.insert_clip",
            "vstools.replace_every",
            "vstools.remap_frames",
            "vstools.shift_clip",
            "vstools.shift_clip_multi",
            "std.Trim",
            "std.Splice",
            "std.DeleteFrames",
            "std.DuplicateFrames",
            "std.BlankClip",
            "std.SelectEvery",
            "std.Reverse",
            "std.Loop",
            "std.Interleave",
            "std.FreezeFrames",
        ],
        "Cut and Splice",
    ),
    **dict.fromkeys(
        [
            "vstools.split",
            "vstools.join",
            "vstools.plane",
            "vstools.get_y",
            "vstools.get_u",
            "vstools.get_v",
            "vstools.get_r",
            "vstools.get_g",
            "vstools.get_b",
            "vstools.stack_planes",
            "vstools.stack_clips",
            "std.Merge",
            "std.MaskedMerge",
            "std.ShufflePlanes",
            "std.SplitPlanes",
            "std.StackHorizontal",
            "std.StackVertical",
            "std.MakeDiff",
            "std.MergeDiff",
            "std.MakeFullDiff",
            "std.MergeFullDiff",
        ],
        "Planes",
    ),
    **dict.fromkeys(
        ["std.Convolution", "std.BoxBlur", "std.Median"], "Sharpen and Blur"
    ),
    **dict.fromkeys(
        [
            "std.Binarize",
            "std.BinarizeMask",
            "std.InvertMask",
            "std.Prewitt",
            "std.Sobel",
            "std.Minimum",
            "std.Maximum",
            "std.Inflate",
            "std.Deflate",
        ],
        "Masks",
    ),
    **dict.fromkeys(
        ["std.Levels", "std.Invert", "placebo.Tonemap", "vszip.CLAHE"], "Colour"
    ),
    **dict.fromkeys(["std.Expr", "std.Lut", "std.Lut2"], "Expression"),
}

# vs-jetpack's internal helpers, building blocks for writing functions rather than
# filters, and duplicates (padder_ctx is Padder): in no node.
HIDDEN_FUNCTIONS = frozenset(
    {
        *(
            f"vstools.{cls}.{name}"
            for cls in (
                "ProcessVariableFormatClip",
                "ProcessVariableResClip",
                "ProcessVariableResFormatClip",
            )
            for name in ("eval_clip", "get_clip", "normalize", "process")
        ),
        "vstools.AsyncRenderConf.get_clip",
        "vstools.FunctionUtil.return_clip",
        "vstools.Timecodes.assume_vfr",
        "vstools.VideoPackets.apply_props",
        *(f"vstools.padder_ctx.{m}" for m in ("COLOR", "CROP", "MIRROR", "REPEAT")),
    }
)

# The families whose methods move pixels (Method.moves_pixels), as shipped.
GEOMETRY_FAMILIES = frozenset({"Resize", "Crop and Borders"})

# The family of everything else from a vs-jetpack module or a plugin namespace.
MODULE_FAMILIES: dict[str, str] = {
    **dict.fromkeys(
        ["vssource", "bs", "ffms2", "lsmas", "d2v", "dvdsrc2"], "Load Clip"
    ),
    "resize": "Convert Format",
    "vskernels": "Resize",
    "vsscale": "Resize",
    "vsdeinterlace": "Deinterlace",
    "vsdenoise": "Denoise",
    **dict.fromkeys(["bifrost", "dotkill", "dedot"], "Analog and Composite"),
    "vsrgtools": "Sharpen and Blur",
    "cas": "Sharpen and Blur",
    "vsaa": "Anti-alias",
    "vsdehalo": "Dehalo",
    "vsdeband": "Deband and Grain",
    "vsmasktools": "Masks",
    "vsexprtools": "Expression",
    "akarin": "Expression",
    **dict.fromkeys(["sub", "text"], "Text and Subtitles"),
}


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _plugins_digest(folder: Path) -> str:
    """A plugin folder's listing (paths, sizes, times): an installed, updated or
    removed plugin changes it. A missing folder lists nothing."""
    entries: list[str] = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for name in sorted(files):
            path = Path(root, name)
            stat = path.stat()
            entries.append(
                f"{path.relative_to(folder)}|{stat.st_size}|{stat.st_mtime_ns}"
            )
    return _digest("\n".join(entries).encode())


def _py_files(folder: Path) -> dict[str, list[int]]:
    """A folder's *.py files by name, with their times and sizes."""
    files: dict[str, list[int]] = {}
    if folder.is_dir():
        for path in sorted(folder.glob("*.py")):
            stat = path.stat()
            files[path.name] = [stat.st_mtime_ns, stat.st_size]
    return files


def catalog_key(storage: Path, modules: Sequence[str]) -> dict[str, Any]:
    """What the catalog lists depends on; a change means a rescan. The installed
    filters' plugins and scripts count as the plugin folder and the user files do."""
    modules_file = storage / MODULES_FILE
    return {
        "scanner": _digest(SCAN_PY.read_bytes()),
        "vapoursynth": _version("vapoursynth"),
        "vsjetpack": _version("vsjetpack"),
        "plugins": _plugins_digest(vspipe().parent / "plugins"),
        "filter_plugins": _plugins_digest(storage / FILTER_PLUGINS),
        "filter_scripts": _py_files(storage / FILTER_SCRIPTS),
        "user_files": _py_files(storage / USER_DIR),
        "user_modules": {name: _version(project_name(name)) for name in modules},
        "user_modules_file": (
            _digest(modules_file.read_bytes()) if modules_file.is_file() else None
        ),
    }


def _stored_key(catalog: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(catalog.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    return data.get("key")


def _run_scan_program(
    arguments: Sequence[str], timeout: float
) -> tuple[int | None, str]:
    """Runs scan.py with `arguments` in a child process of VapourSynth's Python (with
    vs_env()), which ends with the worker: its exit code (None when it took longer
    than `timeout` s and was killed) and its stderr."""
    command = [str(vs_python()), "-I", "-B", str(SCAN_PY), *arguments]
    # A file, not a pipe: a process that a user file started may keep the scan's stderr
    # open after the scan ended, and a pipe's reader would wait for it.
    with tempfile.TemporaryFile() as log:
        with worker_child(
            command,
            env=vs_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
            creationflags=_NO_WINDOW,
        ) as process:
            try:
                returncode: int | None = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                returncode = None
        log.seek(0)
        return returncode, log.read().decode("utf-8", "replace")


def run_scan(
    out: Path, user_dir: Path, modules_file: Path, scripts_dir: Path | None = None
) -> None:
    """Runs the scan (_run_scan_program); raises RuntimeError with the end of its
    stderr when it fails, or naming the import it was in (a user file that hangs) when
    it takes longer than SCAN_TIMEOUT s."""
    arguments = [
        "--out",
        str(out),
        "--user-dir",
        str(user_dir),
        "--modules-file",
        str(modules_file),
    ]
    if scripts_dir is not None:
        arguments += ["--scripts-dir", str(scripts_dir)]
    returncode, stderr = _run_scan_program(arguments, SCAN_TIMEOUT)
    if returncode is None:
        steps = [
            line.partition(STEP)[2] for line in stderr.splitlines() if STEP in line
        ]
        where = f"; it was still {steps[-1]}" if steps else ""
        raise RuntimeError(f"The scan took longer than {SCAN_TIMEOUT} s{where}.")
    if returncode != 0:
        raise RuntimeError(
            stderr_tail(stderr) or f"The scan exited with code {returncode}."
        )


def ensure_catalog(storage: Path) -> Path | None:
    """`<storage>\\catalog.json`, rescanned first when its key changed (VapourSynth or
    vs-jetpack versions, the plugin folder, the user files, user_modules.toml and the
    listed modules' versions: the host installs a missing module before the worker
    starts, user_modules.py).
    None when VapourSynth is not installed, or when the scan failed and there is no
    earlier catalog (a failed scan keeps the earlier one)."""
    try:
        vspipe()
    except VSPathsError:
        logger.info("VapourSynth is not installed: no VapourSynth function catalog.")
        return None
    catalog = storage / CATALOG
    modules_file = storage / MODULES_FILE
    try:
        modules = user_module_names(modules_file)
    except ValueError as error:
        logger.warning("VapourSynth user modules: %s", error)
        modules = []
    key = catalog_key(storage, modules)
    if _stored_key(catalog) == key:
        return catalog
    storage.mkdir(parents=True, exist_ok=True)
    scanned = catalog.with_name(CATALOG + ".scan")
    written = catalog.with_name(CATALOG + ".tmp")
    logger.info("Scanning the VapourSynth functions into %s.", catalog)
    try:
        run_scan(scanned, storage / USER_DIR, modules_file, storage / FILTER_SCRIPTS)
        data = json.loads(scanned.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(
                f"the scan wrote schema {data.get('schema')}, not {SCHEMA}"
            )
        data["key"] = key
        written.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(written, catalog)
    except Exception:
        logger.exception("The VapourSynth function scan failed.")
        return catalog if catalog.is_file() else None
    finally:
        scanned.unlink(missing_ok=True)
        written.unlink(missing_ok=True)
    for error in data.get("errors", []):
        logger.warning("VapourSynth scan skipped %s", error)
    logger.info("The VapourSynth catalog lists %d functions.", len(data["functions"]))
    return catalog


def overlay_paths(storage: Path) -> list[Path]:
    """The shipped overlays, then the user's, then the user's layout file (each later
    one wins)."""
    layout = storage / LAYOUT
    return [
        *sorted(SHIPPED_OVERLAYS.glob("*.toml")),
        *sorted((storage / OVERLAY_DIR).glob("*.toml")),
        *([layout] if layout.is_file() else []),
    ]


def node_names(parsed: Parsed) -> frozenset[str]:
    """The names an overlay's family may give: FAMILIES and the user nodes of the
    layout file (filters/layout.py)."""
    names = set(FAMILIES)
    for path, data in parsed:
        if path.name == LAYOUT and path.parent.name != OVERLAY_DIR:
            names.update(node.name for node in node_list(data))
    return frozenset(names)


def _overlay_problem(key: str, value: object, nodes: frozenset[str]) -> str | None:
    """Why an overlay key's value cannot be used, or None; `nodes` are the names a
    family may give (node_names)."""
    if key in ("label", "help", "class_default"):
        return None if isinstance(value, str) else "not a text"
    if key == "family":
        known = isinstance(value, str) and value in nodes
        return None if known else "not one of the node names"
    if key in ("simple", "hidden"):
        names = isinstance(value, list) and all(isinstance(v, str) for v in value)
        return None if names else "not a list of parameter names"
    if key in ("labels", "annotations", "docs", "init_docs", "choices"):
        texts = isinstance(value, dict) and all(
            isinstance(v, str) for v in value.values()
        )
        return None if texts else "not a table of texts"
    if key == "defaults":
        return None if isinstance(value, dict) else "not a table"
    if key == "rank":
        whole = isinstance(value, int) and not isinstance(value, bool)
        return None if whole else "not a whole number"
    if key in ("images", "hide"):
        return None if isinstance(value, bool) else "not true or false"
    return "not an overlay key"


# Overlay files as parsed: (path, TOML).
Parsed = Sequence[tuple[Path, dict[str, Any]]]


def parse_overlays(overlays: Sequence[Path]) -> list[tuple[Path, dict[str, Any]]]:
    """Each overlay file's TOML; a file that cannot be read is logged and skipped."""
    parsed: list[tuple[Path, dict[str, Any]]] = []
    for path in overlays:
        try:
            # utf-8-sig: Notepad and Windows PowerShell may start it with a BOM.
            parsed.append((path, tomllib.loads(path.read_text(encoding="utf-8-sig"))))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            logger.warning("Skipping the VapourSynth overlay %s: %s", path, error)
    return parsed


def read_overlays(parsed: Parsed) -> dict[str, dict[str, Any]]:
    """Each method id's overlay table, merged in order: a later file's keys win (in the
    name and text tables, its names: a file that labels one setting keeps the others'
    labels). A file
    that cannot be read is logged and skipped, and so is a key that cannot be used (an
    earlier file's value of it stays)."""
    merged: dict[str, dict[str, Any]] = {}
    nodes = node_names(parsed)
    for path, data in parsed:
        tables = data.get("method", {})
        if not isinstance(tables, dict):
            logger.warning(
                "Skipping the VapourSynth overlay %s: no [method] tables", path
            )
            continue
        for method_id, table in tables.items():
            if not isinstance(table, dict):
                continue
            entry = merged.setdefault(method_id, {})
            for key, value in table.items():
                problem = _overlay_problem(key, value, nodes)
                if problem is None and key in _NAME_TABLES:
                    entry[key] = {**entry.get(key, {}), **value}
                elif problem is None:
                    entry[key] = value
                else:
                    logger.warning(
                        "Skipping %s of %s in the VapourSynth overlay %s: %r is %s.",
                        key,
                        method_id,
                        path,
                        value,
                        problem,
                    )
    return merged


class Word(NamedTuple):
    """A glossary entry: see the module's docstring."""

    doc: str = ""
    annotation: str = ""
    override: bool = False
    hidden: bool = False
    label: str = ""

    def applies(self, param: Param) -> bool:
        return self.annotation in param.annotation


Glossary = Mapping[str, Word]
# Each field's type, from its default.
_WORD_TYPES = {key: type(value) for key, value in Word._field_defaults.items()}


def read_glossary(parsed: Parsed) -> dict[str, Word]:
    """The overlays' `[param."<name>"]` tables, a later file's winning; an entry that
    cannot be used is logged and skipped."""
    glossary: dict[str, Word] = {}
    for path, data in parsed:
        tables = data.get("param", {})
        for name, table in tables.items() if isinstance(tables, dict) else ():
            entry = table if isinstance(table, dict) else {}
            valid = bool(entry) and all(
                isinstance(value, _WORD_TYPES.get(key, ()))
                for key, value in entry.items()
            )
            if valid and ({"doc", "label"} & entry.keys() or entry.get("hidden")):
                glossary[name] = Word(**entry)
            else:
                logger.warning(
                    "Skipping the glossary entry %s in the VapourSynth overlay %s: it"
                    " needs a doc or label text or hidden = true; annotation is a text,"
                    " override and hidden true or false.",
                    name,
                    path,
                )
    return glossary


# mkdocs cross-references ("[text][target]", "[target][]"), reST roles
# (":py:func:`~x`") and admonition lines ("!!! note", "??? tip", ".. warning::").
_XREF = re.compile(r"\[([^\[\]]+)\]\[[^\[\]]*\]")
_ROLE = re.compile(r":(?:\w+:)+`~?([^`]+)`")
_ADMONITION = re.compile(r"(?:!!!|\?\?\?\+?)\s+\w.*|\.\.\s+[\w-]+::.*")


def clean_doc(text: str) -> str:
    """A docstring text as Markdown: cross-references become their text, reST roles
    code, admonition lines go and their indented body is dedented (Markdown would
    show it as code); lists, backticks and links stay."""
    text = _ROLE.sub(r"`\1`", _XREF.sub(r"\1", text))
    lines: list[str] = []
    body = False
    for line in text.splitlines():
        if _ADMONITION.fullmatch(line.strip()):
            body = True
            continue
        body = body and (not line.strip() or line[:1].isspace())
        lines.append(line.strip() if body else line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def family_of(fn: Mapping[str, Any], overlay: Mapping[str, Any] | None) -> str:
    """The family node of a catalog function: the overlay's family, else User
    Functions for a user function (whose file may be named like a plugin namespace,
    resize.py), else the FUNCTION_FAMILIES entry (vstools, std), else the
    MODULE_FAMILIES entry, else Any Function."""
    if overlay and overlay.get("family"):
        return str(overlay["family"])
    if fn["source"] == "user":
        return "User Functions"
    # An installed filter script's, whatever its module's name: the layout places it.
    if fn["source"] == "filter":
        return "Any Function"
    family = FUNCTION_FAMILIES.get(fn["id"]) or MODULE_FAMILIES.get(fn["module"])
    return family or "Any Function"


def _words(name: str) -> str:
    return " ".join(word[:1].upper() + word[1:] for word in name.split("_") if word)


def _label(fn: Mapping[str, Any]) -> str:
    """A plain name: "Mc Degrain", "NNEDI3 Deinterlace", "Merge (std)", and for a user
    function its module too, "Average (mine)" (two files may share a name)."""
    call: str = fn["call"]
    method = call.rsplit(".", 1)[-1]
    if fn["kind"] == "plugin":
        return f"{method} ({fn['module']})"
    if fn["kind"] == "bound":
        return f"{call.split('(', 1)[0]} {_words(method)}"
    if fn["source"] == "user":
        return f"{_words(call)} ({fn['module']})"
    return _words(call)


def _params(
    entries: Sequence[Mapping[str, Any]],
    table: Mapping[str, Any],
    method_id: str,
    glossary: Glossary,
) -> tuple[Param, ...]:
    """The parameters without the overlay's and the glossary's hidden ones, with the
    overlay's annotations."""
    hidden = set(table.get("hidden", []))
    annotations: Mapping[str, str] = table.get("annotations", {})
    params: list[Param] = []
    for entry in entries:
        name = entry["name"]
        param = Param(
            name,
            annotations.get(name, entry["annotation"]),
            entry["default"],
            entry["kind"],
        )
        word = glossary.get(name)
        if name in hidden or (word and word.hidden and word.applies(param)):
            if param.default is not None or param.kind in VARIADIC:
                continue
            logger.warning(
                "The overlay hides %s of %s, which has no default; it stays.",
                name,
                method_id,
            )
        params.append(param)
    return tuple(params)


def _with_keywords(
    params: tuple[Param, ...], taken: set[str], table: Mapping[str, Any], method_id: str
) -> tuple[Param, ...]:
    """The overlay's annotations of names the function does not have, as keyword
    arguments of its **kwargs (std.SetFrameProps' _Matrix), before the **kwargs."""
    extra = [
        Param(name, annotation, "None", "keyword")
        for name, annotation in table.get("annotations", {}).items()
        if name not in taken
    ]
    if not extra:
        return params
    if not params or params[-1].kind != "var_keyword":
        logger.warning(
            "The overlay of %s names %s, which it does not take; they are left out.",
            method_id,
            ", ".join(p.name for p in extra),
        )
        return params
    return (*params[:-1], *extra, params[-1])


def _default_simple(params: Sequence[Param]) -> frozenset[str]:
    """The first three parameters that are not clips, and every one without a
    default."""
    named = [p for p in params if p.kind != "var_keyword"]
    first = [p.name for p in named if "VideoNode" not in p.annotation][:3]
    return frozenset([*first, *(p.name for p in named if p.default is None)])


def _param_docs(
    fn: Mapping[str, Any],
    init: Sequence[Param],
    params: Sequence[Param],
    table: Mapping[str, Any],
    glossary: Glossary,
) -> dict[str, str]:
    """Each parameter's pop-up text: the overlay's (init_docs first for a constructor
    parameter, then docs), else an override glossary entry's, else the cleaned
    docstring text, else another glossary entry's; parameters without any are left
    out."""
    docs: Mapping[str, str] = table.get("docs", {})
    init_docs: Mapping[str, str] = table.get("init_docs", {})
    texts: dict[str, str] = {}
    for is_init, group in ((True, init), (False, params)):
        for param in group:
            word = glossary.get(param.name)
            text = (init_docs.get(param.name) if is_init else None) or docs.get(
                param.name
            )
            word = word if word and word.applies(param) else None
            if not text and word and word.override:
                text = word.doc
            if not text:
                text = clean_doc(fn["arg_docs"].get(param.name, ""))
            if not text and word:
                text = word.doc
            if text:
                texts[param.name] = text
    return texts


def _labels(
    params: Sequence[Param], table: Mapping[str, Any], glossary: Glossary
) -> dict[str, str]:
    """The overlay's labels over the glossary's of the parameters they apply to."""
    labels: dict[str, str] = {}
    for param in params:
        word = glossary.get(param.name)
        if word and word.label and word.applies(param):
            labels[param.name] = word.label
    return {**labels, **table.get("labels", {})}


def _method(
    fn: Mapping[str, Any], overlay: Mapping[str, Any] | None, glossary: Glossary
) -> Method:
    table = overlay or {}
    own = _params(fn["params"], table, fn["id"], glossary)
    # A method argument named like a constructor argument would take the same input:
    # the constructor's covers both (NNEDI3's tff), unless the method requires its
    # own (DFTTest(...).extract_freq(clip, sloc)); the constructor's then keeps its
    # default.
    required = {p.name for p in own if p.default is None and p.kind not in VARIADIC}
    init = tuple(
        p
        for p in _params(fn.get("init_params") or [], table, fn["id"], glossary)
        if p.name not in required or p.default is None
    )
    init_names = {p.name for p in init}
    params = tuple(p for p in own if p.name not in init_names)
    params = _with_keywords(
        params, {*init_names, *(e["name"] for e in fn["params"])}, table, fn["id"]
    )
    simple = table.get("simple")
    import_line, call = qualified(fn.get("import", ""), fn["call"])
    return Method(
        id=fn["id"],
        family=family_of(fn, overlay),
        label=table.get("label") or _label(fn),
        call=call,
        kind=fn["kind"],
        init_params=init,
        params=params,
        doc=table.get("help")
        or ("" if fn["kind"] == "plugin" else clean_doc(fn["doc"])),
        arg_docs=fn["arg_docs"],
        simple=frozenset(simple)
        if simple is not None
        else _default_simple(init + params),
        import_line=import_line,
        labels=_labels(init + params, table, glossary),
        rank=table.get("rank"),
        defaults=dict(table.get("defaults", {})),
        docs=_param_docs(fn, init, params, table, glossary),
        many=returns_many(fn["returns"]),
        user=fn["source"] in ("user", "filter"),
    )


def returns_many(returns: str) -> bool:
    """A list of clips ("list[VideoNode]", "Sequence[vs.VideoNode]"), not one clip. A
    function that returns one clip or a list (adg_mask's "VideoNode | list[VideoNode]",
    a list only for some arguments) returns one clip."""
    text = returns.replace("vs.", "").replace(" ", "")
    if "VideoNode" in text.split("|"):
        return False
    return any(f"{s}[VideoNode]" in text for s in ("list", "Sequence", "tuple"))


def _group(
    group_id: str,
    first: Mapping[str, Any],
    members: Sequence[Method],
    table: Mapping[str, Any],
    defaults: tuple[str, str],
) -> Method:
    """One method of `members` (one per class or enum member, each with its
    `choice`), picked in a dropdown ("class"). `defaults`: the method's label and the
    dropdown's when the overlay names none."""
    choices = [m.choice for m in members]
    arg_docs: dict[str, str] = {}
    docs: dict[str, str] = {}
    for member in members:
        arg_docs = {**member.arg_docs, **arg_docs}
        docs = {**member.docs, **docs}
    # The class or member dropdown's own pop-up, when the overlay's docs give one.
    if table.get("docs", {}).get(CLASS):
        docs[CLASS] = table["docs"][CLASS]
    choice = str(table.get("class_default", ""))
    if choice and choice not in choices:
        logger.warning(
            "The overlay of %s preselects %s, which it does not list.", group_id, choice
        )
        choice = ""
    simple = table.get("simple")
    return Method(
        id=group_id,
        family=family_of(first, table),
        label=table.get("label") or defaults[0],
        call="",
        kind="group",
        init_params=(),
        params=(),
        doc=table.get("help") or members[0].doc,
        arg_docs=arg_docs,
        docs=docs,
        choice_docs=dict(table.get("choices", {})),
        # The dropdown, and what every member shows in Simple mode.
        simple=frozenset(simple)
        if simple is not None
        else frozenset.intersection(*(m.simple for m in members)) | {CLASS},
        labels={CLASS: defaults[1], **table.get("labels", {})},
        members=tuple(members),
        default_choice=choice,
        rank=table.get("rank"),
    )


def _class_group(
    key: tuple[str, str],
    fns: Sequence[Mapping[str, Any]],
    tables: Mapping[str, Mapping[str, Any]],
    glossary: Glossary,
) -> Method:
    """The method `key[1]` of the classes of module `key[0]`, as one group."""
    module, name = key
    group_id = f"{module}.*.{name}"
    table = tables.get(group_id) or {}
    shared = {k: table[k] for k in _MEMBER_KEYS if k in table}
    members: list[Method] = []
    for fn in sorted(fns, key=lambda fn: fn["call"]):
        cls = fn["call"].split("(", 1)[0]
        own = tables.get(fn["id"]) or {}
        merged = {
            k: {**shared[k], **own.get(k, {})} for k in _MERGED_KEYS if k in shared
        }
        member = _method(fn, {**shared, **own, **merged}, glossary)
        qualified_cls = member.call.split("(", 1)[0]
        if qualified_cls in BRIDGED_CLASSES:
            member = replace(
                member,
                call=BRIDGED_CLASSES[qualified_cls] + member.call[len(qualified_cls) :],
                import_line=BRIDGE_IMPORT,
            )
        members.append(replace(member, label=cls, choice=cls))
    return _group(
        group_id, fns[0], members, table, (f"{_words(name)} ({module})", "Class")
    )


def _enum_group(
    fn: Mapping[str, Any],
    tables: Mapping[str, Mapping[str, Any]],
    glossary: Glossary,
) -> Method:
    """An enum whose members filter a clip (Prefilter): one group of its members."""
    if not fn["members"]:
        raise ValueError("the enum has no members")
    table = tables.get(fn["id"]) or {}
    base = _method(fn, {k: table[k] for k in _MEMBER_KEYS if k in table}, glossary)
    name = fn["call"].split(".", 1)[0]
    members = [
        replace(
            base,
            id=f"{fn['id']}.{member}",
            label=member,
            call=BRIDGED.get(
                f"{fn['id']}.{member}", base.call.replace("<member>", member)
            ),
            import_line=(
                BRIDGE_IMPORT if f"{fn['id']}.{member}" in BRIDGED else base.import_line
            ),
            kind="function",
            choice=member,
        )
        for member in fn["members"]
    ]
    return _group(fn["id"], fn, members, table, (_words(name), name))


@dataclass(frozen=True)
class Catalog:
    """The Methods of the family nodes and the catalog's enums map (annotation key ->
    {"import", "members": [{"name", "expr"}]})."""

    methods: list[Method]
    enums: Mapping[str, Mapping[str, Any]]


def load_catalog(catalog: Path, overlays: Sequence[Path]) -> Catalog:
    """The catalog's functions as Methods, in catalog order (a group where its first
    member is), with the overlays applied; an entry that does not load is logged and
    skipped."""
    data = json.loads(catalog.read_text(encoding="utf-8"))
    parsed = parse_overlays(overlays)
    tables = read_overlays(parsed)
    glossary = read_glossary(parsed)
    promoted = _promoted(parsed)
    shipped = read_overlays([(p, d) for p, d in parsed if p.parent == SHIPPED_OVERLAYS])
    measured = _measured_methods(data.get("key") or {})
    functions = [
        {**fn, **SIGNATURES[fn["id"]]} if fn.get("id") in SIGNATURES else fn
        for fn in data["functions"]
    ]
    by_method: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for fn in functions:
        if fn.get("kind") == "bound":
            key = (fn["module"], fn["call"].rpartition(".")[2])
            by_method.setdefault(key, []).append(fn)
    methods: list[Method] = []
    for fn in [*functions, *CHAINNER_FUNCTIONS]:
        if fn.get("id") in HIDDEN_FUNCTIONS:
            continue
        try:
            key = (fn["module"], fn["call"].rpartition(".")[2])
            if fn["kind"] == "members":
                method = _enum_group(fn, tables, glossary)
            elif fn["kind"] != "bound" or len(by_method[key]) < GROUP_MIN:
                method = _method(fn, tables.get(fn["id"]), glossary)
            elif by_method[key][0] is fn:
                method = _class_group(key, by_method[key], tables, glossary)
            else:
                continue
            if fn["source"] == "chainner":
                method = replace(method, import_line=BRIDGE_IMPORT)
            elif method.id in BRIDGED:
                method = replace(
                    method, call=BRIDGED[method.id], import_line=BRIDGE_IMPORT
                )
            if (tables.get(method.id) or {}).get("hide"):
                continue
            method = _with_search_path(method, fn, catalog.parent)
            common = method.rank is not None or method.id in promoted
            shipped_family = family_of(fn, shipped.get(method.id))
            method = replace(
                method,
                common=common,
                moves_pixels=shipped_family in GEOMETRY_FAMILIES,
            )
            overlay = tables.get(method.id) or {}
            methods.append(_with_frame_use(method, measured, overlay))
        except (KeyError, TypeError, ValueError) as error:
            logger.warning("Skipping the catalog entry %s: %r", fn.get("id"), error)
    return Catalog(methods, data.get("enums", {}))


def _promoted(parsed: Parsed) -> set[str]:
    """The method ids that a user's overlay gives a table with a usable key besides
    the texts (or an empty table): listed under Common. Shipped methods are listed by
    their rank."""
    ids: set[str] = set()
    nodes = node_names(parsed)
    for path, data in parsed:
        if path.parent == SHIPPED_OVERLAYS:
            continue
        tables = data.get("method", {})
        for method_id, table in tables.items() if isinstance(tables, dict) else ():
            if not isinstance(table, dict):
                continue
            usable = {
                k for k, v in table.items() if _overlay_problem(k, v, nodes) is None
            }
            if not table or usable - _TEXT_KEYS:
                ids.add(method_id)
    return ids


def _with_search_path(method: Method, fn: Mapping[str, Any], storage: Path) -> Method:
    """A function of the user folder's files (not of a listed pip module), or of an
    installed filter script, needs that folder on the script's sys.path."""
    folder = {"user": storage / USER_DIR, "filter": storage / FILTER_SCRIPTS}.get(
        fn["source"]
    )
    if folder is None or not (folder / f"{fn['module']}.py").is_file():
        return method
    path = str(folder)
    members = tuple(replace(m, search_path=path) for m in method.members)
    return replace(method, search_path=path, members=members)


def _with_frame_use(
    method: Method, measured: Mapping[str, Any], overlay: Mapping[str, Any]
) -> Method:
    """The method with how an image goes through it: as measured, unless an overlay's
    `images` says otherwise."""
    entry = measured.get(method.id)
    if not overlay.get("images", entry is not None):
        return method
    entry = entry or {}
    return replace(
        method,
        frame_route=entry.get("route", "rgb"),
        frame_args=entry.get("args", {}),
        frame_min_side=entry.get("min_side", 0),
    )


def _measured_methods(key: Mapping[str, Any]) -> Mapping[str, Any]:
    """frame_methods.json's methods, when the catalog is of the versions it measured."""
    table = json.loads(FRAME_METHODS.read_text(encoding="utf-8"))
    if not key:
        return {}
    if any(key.get(name) != table[name] for name in ("vsjetpack", "vapoursynth")):
        logger.warning(
            "The VapourSynth nodes take clips only, not images: which methods may take an"
            " image was measured on vs-jetpack %s and VapourSynth %s, and this is vs-jetpack"
            " %s and VapourSynth %s. native/tools/vs_frame_probe.py measures them again.",
            table["vsjetpack"],
            table["vapoursynth"],
            key.get("vsjetpack"),
            key.get("vapoursynth"),
        )
        return {}
    return table["frame"]


def current_catalog() -> Catalog:
    """The catalog of the family nodes, or an empty one (only the input and output
    nodes load) outside the server, without VapourSynth, or when no scan
    succeeded."""
    storage = storage_dir()
    catalog = ensure_catalog(storage) if storage is not None else None
    if storage is None or catalog is None:
        return Catalog([], {})
    return load_catalog(catalog, overlay_paths(storage))


def _raw_id(text: str) -> int:
    raw = zlib.crc32(text.encode()) & _ID_MASK
    return raw + FIRST_INPUT_ID if raw < FIRST_INPUT_ID else raw


def input_ids(
    family: str, keys: Iterable[tuple[str, str]]
) -> dict[tuple[str, str], int]:
    """The input id of each (method id, parameter) of a family node: a 31-bit CRC-32 of
    "family/method/param", at least FIRST_INPUT_ID. On a collision the sorted-earlier
    key keeps its hash and the later one rehashes with a "#1", "#2"... suffix. So
    adding methods moves no existing id, unless a new key's hash collides with an
    existing key's and the new key sorts earlier: then the existing key rehashes and
    a saved chain's value for it is not found. With 31-bit hashes and at most about
    450 keys in a node, that is about 5e-5 per node at most."""
    ids: dict[tuple[str, str], int] = {}
    taken: dict[int, tuple[str, str]] = {}
    for key in sorted(set(keys)):
        text = f"{family}/{key[0]}/{key[1]}"
        value = _raw_id(text)
        suffix = 0
        while value in taken:
            suffix += 1
            value = _raw_id(f"{text}#{suffix}")
        if suffix:
            logger.info(
                "Input id collision in %s: %s/%s takes the hash of suffix #%d.",
                family,
                key[0],
                key[1],
                suffix,
            )
        ids[key] = value
        taken[value] = key
    return ids
