"""mpv GLSL user shaders (the `//!HOOK` format) as text: RetroArch single-file shaders
and presets converted to it (retroarch_shaders, retroarch_presets), several files
joined into one pipeline, `//!PARAM` defaults replaced from mpv's `name=value` options,
the stages the hooks name, and the output size a shader gives (Automatic). Both shader routes use it:
the VapourSynth scripts' placebo plugin (vapoursynth/chainner_vs/glsl.py) and FFmpeg's
libplacebo filter (ffmpeg_shaders.py, the GLSL Shader node). Standard library only, so
that the scripts' processes import it too."""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

from .retroarch_presets import preset_size, read_retroarch
from .retroarch_shaders import DESC_PREFIX, PARAM_PREFIX, RetroArchError, read_text

SIZES = ("Automatic", "1x", "2x", "3x", "4x", "Custom")
# The stages that hold the whole picture or its luma: a pass that replaces one of them
# at another size sets the output size.
_PICTURE_STAGES = (
    "LUMA",
    "RGB",
    "XYZ",
    "NATIVE",
    "MAIN",
    "LINEAR",
    "SIGMOID",
    "PREKERNEL",
)
_STAGES = (
    *_PICTURE_STAGES,
    "CHROMA",
    "ALPHA",
    "MERGED",
    "MAINPRESUB",
    "CHROMA_SCALED",
    "ALPHA_SCALED",
    "POSTKERNEL",
    "SCALED",
    "PREOUTPUT",
    "OUTPUT",
)
# WHEN conditions that compare with OUTPUT take it as larger than any picture: a pass
# that enlarges toward the output runs, one that shrinks toward it does not.
_OUTPUT_SIDE = 1 << 30
# Files only RetroArch's formats use (read by retroarch_presets).
RETROARCH_SUFFIXES = (".slang", ".glslp", ".slangp")
_BLOCK = re.compile(r"^//!(HOOK|PARAM|TEXTURE|BUFFER)\b", re.MULTILINE)
# Names the renderer gives, which no file defines: the stages, and the aliases
# libplacebo knows (custom_mpv.c's lookup_tex and hook_hook).
_RENDERER_NAMES = {*_STAGES, "HOOKED", "NATIVE_CROPPED"}
# The names libplacebo derives from a texture's name in a pass's code (NAME_tex...).
_TEXTURE_SUFFIXES = (
    "texOff",
    "tex",
    "pos",
    "size",
    "pt",
    "raw",
    "rot",
    "off",
    "mul",
    "map",
    "gather",
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BINARY: dict[str, Callable[[float, float], float]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    ">": lambda a, b: float(a > b),
    "<": lambda a, b: float(a < b),
    "=": lambda a, b: float(a == b),
}


class ShaderError(ValueError):
    """A shader file, option or size that cannot run."""


def _blocks(text: str) -> list[str]:
    """The text's blocks as libplacebo splits them: each starts at a `//!` line that
    follows a line of code (a pass's `//!DESC` or `//!WIDTH` may come before its
    `//!HOOK`, and a pass may hook several stages), and runs to the next."""
    starts: list[int] = []
    position = 0
    header = False
    for line in text.splitlines(keepends=True):
        is_header = line.lstrip().startswith("//!")
        if is_header and not header:
            starts.append(position)
        header = is_header
        position += len(line)
    return [text[a:b] for a, b in zip(starts, [*starts[1:], len(text)])]


def _directives(block: str) -> tuple[dict[str, list[str]], list[str]]:
    """A block's `//!NAME value` lines (each name's values, in order) and its body."""
    found: dict[str, list[str]] = {}
    lines = block.splitlines()
    index = 0
    while index < len(lines) and lines[index].lstrip().startswith("//!"):
        name, _, value = lines[index].strip()[3:].partition(" ")
        found.setdefault(name.strip(), []).append(value.strip())
        index += 1
    return found, lines[index:]


def _defined_names(text: str) -> set[str]:
    """The names a file defines for its own passes: its options and their ENUM choices
    (each #defined in every pass), its textures and buffers, and the textures its
    passes save; not the renderer's stages."""
    names: set[str] = set()
    for block in _blocks(text):
        found, _ = _directives(block)
        for key in ("PARAM", "TEXTURE", "BUFFER", "SAVE"):
            names.update(value.split()[0] for value in found.get(key, []) if value)
        param = _param(block)
        if param is not None:
            names.update(param.names)
    return names - _RENDERER_NAMES


def _renamed(text: str, names: dict[str, str]) -> str:
    """The text with each of `names` replaced by its new name wherever it stands as a
    name: alone, in a size expression (`NAME.w`) and in the names libplacebo derives
    from it (`NAME_tex`, `NAME_pos`, ...)."""
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])("
        + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        + r")(?=(?:_(?:"
        + "|".join(_TEXTURE_SUFFIXES)
        + r"))?(?![A-Za-z0-9_]))"
    )
    return pattern.sub(lambda match: names[match.group(1)], text)


def read_shaders(paths: Sequence[str], options: str = "") -> str:
    """The files' texts joined in order, as one pipeline, with `options` (as
    apply_options takes them) set in every file that has them, as mpv sets them in
    every shader. mpv runs each file as its own shader, so two files may define the same
    option, texture, buffer or saved texture; in one text libplacebo would #define such
    an option twice (a compile error) and bind the first file's texture in both. A name
    that an earlier file defines too is therefore renamed in the later file."""
    wanted = _wanted(options)
    texts: list[str] = []
    found: set[str] = set()
    # Lookup textures' data by placeholder: kept out of the text until the end, so that
    # no scan below crawls over it.
    data: dict[str, str] = {}
    for number, path in enumerate(paths):
        file = Path(path)
        if not file.is_file():
            raise ShaderError(f"The shader file {path} does not exist.")
        text = read_text(file)
        if file.suffix.lower() in RETROARCH_SUFFIXES or not _BLOCK.search(text):
            try:
                text, own = read_retroarch(file)
            except RetroArchError as error:
                raise ShaderError(str(error)) from error
            for placeholder, hex_data in own.items():
                unique = placeholder.replace("@ra_", f"@ra{number}_")
                text = text.replace(placeholder, unique)
                data[unique] = hex_data
        text, applied = _apply(text, wanted)
        found |= applied
        texts.append(text.rstrip("\n") + "\n")
    if not texts:
        raise ShaderError(
            "Choose a shader file (.glsl or .hook: mpv's format; RetroArch's"
            " single-file GLSL or .glslp preset)."
        )
    _check_found(wanted, found, texts)
    taken = set(_IDENTIFIER.findall("".join(texts)))
    defined: set[str] = set()
    joined: list[str] = []
    for number, text in enumerate(texts, 1):
        names = _defined_names(text)
        renames: dict[str, str] = {}
        for name in sorted(names & defined):
            new = f"{name}_{number}"
            while new in taken:
                new += f"_{number}"
            taken.add(new)
            renames[name] = new
        defined |= names
        joined.append(_renamed(text, renames) if renames else text)
    result = "\n".join(joined)
    for placeholder, hex_data in data.items():
        result = result.replace(placeholder, hex_data)
    return result


class _Param(NamedTuple):
    """A `//!PARAM` block as libplacebo reads it (custom_mpv.c's parse_param): `TYPE
    [ENUM] <DEFINE | [DYNAMIC | CONSTANT] <int | uint | float>>`, no TYPE meaning
    float; an ENUM's body lists its names, one per line, the first the default, each
    #defined in the hooks as its index."""

    name: str
    enum: bool
    mode: str
    kind: str
    names: tuple[str, ...]
    lines: dict[str, list[str]]


def _param(block: str) -> _Param | None:
    lines, body = _directives(block)
    if "PARAM" not in lines:
        return None
    words = (lines.get("TYPE") or ["float"])[0].split()
    enum = bool(words) and words[0] == "ENUM"
    words = words[1:] if enum else words
    mode = words[0] if words and words[0] in ("DYNAMIC", "CONSTANT", "DEFINE") else ""
    rest = words[1:] if mode else words
    kind = "int" if mode == "DEFINE" else (rest[0] if rest else "float")
    names = tuple(line.strip() for line in body if line.strip()) if enum else ()
    return _Param(lines["PARAM"][0], enum, mode, kind, names, lines)


def _number(param: _Param, text: str) -> float:
    """`text` as the parameter's type, checked against its bounds."""
    try:
        value: float = float(text) if param.kind == "float" else int(text)
    except ValueError:
        what = "a number" if param.kind == "float" else "a whole number"
        raise ShaderError(
            f"Shader option {param.name} takes {what}, not {text!r}."
        ) from None
    low = float(param.lines["MINIMUM"][0]) if "MINIMUM" in param.lines else None
    high = float(param.lines["MAXIMUM"][0]) if "MAXIMUM" in param.lines else None
    if param.kind == "uint" and low is None:
        low = 0.0
    if (low is not None and value < low) or (high is not None and value > high):
        raise ShaderError(
            f"Shader option {param.name} must be from {low} to {high}, not {text}."
        )
    return value


def _enum_index(param: _Param, text: str) -> int:
    """An ENUM choice by its name or its index."""
    if text in param.names:
        return param.names.index(text)
    if text.isdigit() and int(text) < len(param.names):
        return int(text)
    raise ShaderError(
        f"Shader option {param.name} is one of {', '.join(param.names)}, not {text!r}."
    )


def _with_enum(block: str, enums: dict[str, int]) -> str:
    """A hook block with the chosen enums' names as numbers: #defines at the top of its
    code, and in its size and WHEN expressions."""
    lines, body = _directives(block)
    if "HOOK" not in lines or not enums:
        return block
    head = block.splitlines()[: len(block.splitlines()) - len(body)]
    swapped = [
        " ".join(str(enums.get(t, t)) for t in line.split(" "))
        if line.startswith(("//!WIDTH", "//!HEIGHT", "//!WHEN"))
        else line
        for line in head
    ]
    defines = [f"#define {name} {index}" for name, index in enums.items()]
    return "\n".join([*swapped, *defines, *body]) + "\n"


def _wanted(options: str) -> dict[str, str]:
    """`name=value,...` options by name."""
    wanted: dict[str, str] = {}
    for item in options.replace("\n", ",").split(","):
        if not item.strip():
            continue
        name, equals, value = item.partition("=")
        if not equals or not name.strip() or not value.strip():
            raise ShaderError(f"Shader options are name=value pairs, not {item!r}.")
        wanted[name.strip()] = value.strip()
    return wanted


def _option_names(texts: Sequence[str]) -> list[str]:
    """The options the texts have, in order, by the names the user gives them (a
    converted RetroArch parameter by RetroArch's name)."""
    names: dict[str, None] = {}
    for text in texts:
        for block in _blocks(text):
            param = _param(block)
            if param is not None:
                names[param.name.removeprefix(PARAM_PREFIX)] = None
    return list(names)


def _check_found(wanted: dict[str, str], found: set[str], texts: Sequence[str]) -> None:
    """Raises ShaderError for an option the texts do not have, naming those they do."""
    unknown = sorted(set(wanted) - found)
    if unknown:
        names = _option_names(texts)
        have = (
            f"its options are: {', '.join(names)}." if names else "it has no options."
        )
        raise ShaderError(
            f"The shader has no option named {', '.join(unknown)}; {have}"
        )


def apply_options(text: str, options: str) -> str:
    """The text with `//!PARAM` defaults replaced by `options` (`name=value,...`, as
    mpv's glsl-shader-opts; an ENUM takes one of its names). A chosen ENUM becomes a
    plain parameter of its index (DEFINE stays DEFINE), and its names #defines in each
    hook, as libplacebo would define them."""
    wanted = _wanted(options)
    applied, found = _apply(text, wanted)
    _check_found(wanted, found, [text])
    return applied


def _apply(text: str, wanted: dict[str, str]) -> tuple[str, set[str]]:
    """apply_options with the options by name: the text, and the options it has. A
    converted RetroArch parameter's block (PARAM_PREFIX and its name) takes the option
    of RetroArch's name."""
    if not wanted:
        return text, set()
    every = _blocks(text)
    parts = [text[: len(text) - sum(len(block) for block in every)]]
    found: set[str] = set()
    enums: dict[str, int] = {}
    blocks: list[str] = []
    for block in every:
        param = _param(block)
        key = param.name if param is not None else ""
        if key not in wanted:
            key = key.removeprefix(PARAM_PREFIX)
        if param is None or key not in wanted:
            blocks.append(block)
            continue
        found.add(key)
        value = wanted[key]
        keep = [f"//!DESC {d}" for d in param.lines.get("DESC", [])]
        if param.enum:
            index = _enum_index(param, value)
            enums.update({n: i for i, n in enumerate(param.names)})
            kind = "DEFINE" if param.mode == "DEFINE" else f"{param.mode} int".strip()
            bounds = ["//!MINIMUM 0", f"//!MAXIMUM {len(param.names) - 1}"]
            head = [f"//!PARAM {param.name}", *keep, f"//!TYPE {kind}", *bounds]
            blocks.append("\n".join(head) + f"\n{index}\n\n")
            continue
        _number(param._replace(name=key), value)
        head = [line for line in block.splitlines() if line.startswith("//!")]
        blocks.append("\n".join(head) + f"\n{value}\n\n")
    parts += [_with_enum(block, enums) for block in blocks]
    return "".join(parts), found


def _numbers(text: str) -> dict[str, float]:
    """What size expressions may name besides textures: number options' values, ENUM
    options' index (the first name's unless chosen) and their names' indexes."""
    values: dict[str, float] = {}
    for block in _blocks(text):
        param = _param(block)
        if param is None:
            continue
        if param.enum:
            values[param.name] = 0.0
            values.update({n: float(i) for i, n in enumerate(param.names)})
            continue
        _, body = _directives(block)
        try:
            values[param.name] = float("".join(body).strip())
        except ValueError:
            continue
    return values


def _evaluate(
    expression: str, sizes: dict[str, tuple[int, int]], names: dict[str, float]
) -> float:
    """An mpv size or WHEN expression (reverse Polish); KeyError for a name it does not
    know."""
    stack: list[float] = []
    for token in expression.split():
        if token in _BINARY:
            b, a = stack.pop(), stack.pop()
            stack.append(_BINARY[token](a, b))
        elif token == "!":
            stack.append(float(not stack.pop()))
        elif "." in token and token.rsplit(".", 1)[1] in ("w", "h", "width", "height"):
            texture, side = token.rsplit(".", 1)
            stack.append(float(sizes[texture][0 if side[0] == "w" else 1]))
        else:
            try:
                stack.append(float(token))
            except ValueError:
                stack.append(names[token])
    if len(stack) != 1:
        raise ValueError(f"the expression {expression!r} does not give one value")
    return stack[0]


def automatic_size(
    text: str, width: int, height: int, sub_w: int = 0, sub_h: int = 0
) -> tuple[int, int] | None:
    """The picture size the shader gives a `width`x`height` picture, or None when it
    cannot be told from the text: a WIDTH or HEIGHT that names OUTPUT (the size it
    sizes itself to), a name that is neither a stage, a saved texture nor a number
    option, or a size below 1 (NLS-Next and other aspect ratio stretchers, which size
    from the output's shape). Passes run in order on each stage they hook; a pass whose WHEN is false is
    skipped (OUTPUT counts as larger than any picture); a pass without SAVE, or saving
    to its own stage, replaces it."""
    sizes: dict[str, tuple[int, int]] = dict.fromkeys(_STAGES, (width, height))
    sizes["CHROMA"] = (-(-width >> sub_w), -(-height >> sub_h))
    sizes["NATIVE_CROPPED"] = (width, height)
    sizes["OUTPUT"] = (_OUTPUT_SIDE, _OUTPUT_SIDE)
    names = _numbers(text)
    result = (width, height)
    for block in _blocks(text):
        found, _ = _directives(block)
        if "HOOK" not in found:
            continue
        save = (found.get("SAVE") or [""])[0]
        for stage in found["HOOK"]:
            hooked = sizes.get(stage)
            if hooked is None:
                return None
            sizes["HOOKED"] = hooked
            try:
                if "WHEN" in found and not _evaluate(found["WHEN"][0], sizes, names):
                    continue
                exprs = (
                    (found.get("WIDTH") or [""])[0],
                    (found.get("HEIGHT") or [""])[0],
                )
                if any("OUTPUT." in e for e in exprs):
                    return None
                size = tuple(
                    round(_evaluate(e, sizes, names)) if e else hooked[i]
                    for i, e in enumerate(exprs)
                )
            except KeyError:
                return None
            if min(size) < 1:
                # Sized from a picture of another shape (an aspect ratio stretcher
                # against the output): no size here
                return None
            target = save or stage
            sizes[target] = (int(size[0]), int(size[1]))
            # A chroma pass (KrigBilateral, CfL) brings the colour planes up to the
            # luma's size at most: the picture keeps the luma's.
            if target == stage and stage in _PICTURE_STAGES:
                result = sizes[target]
    return result


def required_automatic_size(
    text: str, width: int, height: int, sub_w: int = 0, sub_h: int = 0
) -> tuple[int, int]:
    """The size Automatic gives (automatic_size; for a RetroArch preset, the size its
    passes reach from the picture), or ShaderError saying to choose a factor. Both
    routes use it."""
    found = automatic_size(text, width, height, sub_w, sub_h)
    if found is None:
        found = preset_size(text, width, height)
    if found is not None:
        return found
    if any(one.desc.startswith(DESC_PREFIX) for one in shader_passes(text)):
        raise ShaderError(
            "Automatic cannot tell a RetroArch shader's output size: it sizes itself to"
            " the output it is given. Choose a factor or Custom."
        )
    raise ShaderError(
        "Automatic cannot tell this shader's output size from its text (a WIDTH or"
        " HEIGHT that names OUTPUT, or a name it does not know): choose a factor or"
        " Custom."
    )


class Pass(NamedTuple):
    """A `//!HOOK` block: its description, the stages it hooks, and the textures it
    reads: those it binds (`//!BIND`) and those its WHEN, WIDTH and HEIGHT measure
    (`LUMA.w`)."""

    desc: str
    hooked: frozenset[str]
    reads: frozenset[str]


def shader_passes(text: str) -> list[Pass]:
    """The text's passes, in order. A pass runs on each of its hooked stages that the
    renderer creates (none: it never runs), and fails when it runs and reads a stage
    that does not exist (RAVU's YUV variant tests LUMA.w, KrigBilateral binds LUMA)."""
    passes: list[Pass] = []
    for block in _blocks(text):
        found, _ = _directives(block)
        if "HOOK" not in found:
            continue
        reads = set(found.get("BIND", []))
        for key in ("WHEN", "WIDTH", "HEIGHT"):
            for expression in found.get(key, []):
                reads.update(
                    token.rsplit(".", 1)[0]
                    for token in expression.split()
                    if "." in token
                    and token.rsplit(".", 1)[1] in ("w", "h", "width", "height")
                )
        desc = (found.get("DESC") or [""])[0] or f"the pass on {found['HOOK'][0]}"
        passes.append(Pass(desc, frozenset(found["HOOK"]), frozenset(reads)))
    return passes


# The hook stages libplacebo creates, measured with one pass per stage (FFmpeg n9.0.2's
# filter: its trace of the passes executed; the VapourSynth plugin: each pass's effect),
# at the same size, 2x and half. These exist on every picture at every size, PREKERNEL,
# POSTKERNEL, LINEAR and SIGMOID too: a hook on them makes libplacebo take its scaling
# path even at the same size.
COMMON_STAGES = frozenset(
    {
        "NATIVE",
        "MAINPRESUB",
        "MAIN",
        "LINEAR",
        "SIGMOID",
        "PREKERNEL",
        "POSTKERNEL",
        "SCALED",
        "PREOUTPUT",
        "OUTPUT",
    }
)
# Those of an RGB picture, of a YUV one, and of a picture whose alpha is a plane of its
# own (not a packed BGRA one); XYZ exists only for XYZ pictures.
RGB_STAGES = frozenset({"RGB"})
YUV_STAGES = frozenset({"LUMA", "CHROMA", "CHROMA_SCALED"})
ALPHA_STAGES = frozenset({"ALPHA", "ALPHA_SCALED"})
# Every stage name libplacebo knows (custom_mpv.c's mp_stage_to_pl).
_KNOWN_STAGES = COMMON_STAGES | RGB_STAGES | YUV_STAGES | ALPHA_STAGES | {"XYZ"}


def _stage_note(stage: str) -> str:
    if stage == "XYZ":
        return "XYZ exists only for XYZ pictures, which the program has none of"
    if stage in ALPHA_STAGES:
        return f"{stage} exists only for an image with alpha"
    if stage in RGB_STAGES:
        return "RGB exists only on the RGB source form"
    if stage in YUV_STAGES:
        return f"{stage} exists only on a YUV source form"
    return f"{stage} is no stage libplacebo knows"


def check_passes(passes: list[Pass], stages: frozenset[str]) -> list[Pass]:
    """The passes that never run where libplacebo creates `stages`: none of their
    hooked stages is created, which libplacebo skips without a word (mpv's shaders
    often hook alternatives, LUMA for YUV video and RGB for RGB, of which one runs).
    Raises ShaderError when no pass runs, or when a running pass reads a stage that is
    not created (libplacebo fails it)."""
    if not passes:
        raise ShaderError(
            "The shader has no pass (//!HOOK): it only defines options or textures."
            " Give it together with the shader that uses them."
        )
    skipped: list[Pass] = []
    for one in passes:
        if not one.hooked & stages:
            skipped.append(one)
            continue
        missing = sorted((one.reads & _KNOWN_STAGES) - stages)
        if missing:
            raise ShaderError(
                f"The shader's pass {one.desc!r} reads {', '.join(missing)}, which"
                f" this picture does not have ({'; '.join(map(_stage_note, missing))})."
            )
    if len(skipped) == len(passes):
        hooked = sorted(set[str]().union(*(one.hooked for one in passes)))
        raise ShaderError(
            "No pass of the shader runs on this picture: they hook"
            f" {', '.join(hooked)} ({'; '.join(map(_stage_note, hooked))})."
        )
    return skipped


def shader_size(
    size: str, picture: tuple[int, int], width: int | None, height: int | None
) -> tuple[int, int] | None:
    """The output size an input's Size choice names for a picture of `picture` (width,
    height); None: Automatic."""
    if size not in SIZES:
        raise ShaderError(f"Size {size!r} is not one of {', '.join(SIZES)}.")
    if size == "Automatic":
        return None
    if size == "Custom":
        if not width or not height:
            raise ShaderError("Size Custom needs a Width and a Height.")
        return width, height
    factor = int(size[0])
    return picture[0] * factor, picture[1] * factor


def shader_paths(*paths: str | None) -> list[str]:
    """The shader files chosen, in order (empty inputs left out)."""
    return [p for p in paths if p]
