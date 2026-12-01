"""RetroArch shader presets (`.glslp`; the reader also serves `.slangp`) as one mpv user
shader text: the passes in order through retroarch_shaders.convert_pass, their
parameters once with the preset's values, and its lookup textures as `//!TEXTURE`
blocks. The rules are RetroArch's own (gfx/video_shader_parse.c for the keys and their
defaults, gfx/drivers_shader/shader_glsl.c for the names a pass reads,
gfx/drivers/gl2.c for the passes' sizes, filters and wrap modes). Standard library only
but for the picture decoder of lookup textures (cv2, imported where it is used)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

from .retroarch_shaders import (
    NOTE_PREFIX,
    WRAPS,
    PassSettings,
    RetroArchError,
    convert_pass,
    is_retroarch_shader,
    param_blocks,
    pragma_parameters,
    read_shader,
    read_text,
    slang_refusal,
)

# The comment line that holds the size Automatic gives a preset (see preset_size).
SIZE_PREFIX = "RetroArch preset size:"
# Lookup textures above this many pixels are refused: a texture block is hexadecimal
# text, two characters a byte, which FFmpeg reads whole for every run.
MAX_TEXTURE_PIXELS = 4096 * 4096
# RetroArch's history frames (shader_glsl.c, gl_glsl_find_uniforms: Prev, Prev1..6)
_HISTORY = ("Prev", *(f"Prev{n}" for n in range(1, 7)))
_PLACEHOLDER = "@ra_texture_data_{}@"


class PresetError(RetroArchError):
    """A preset that cannot be read or run."""


class Entry(NamedTuple):
    """A preset key's value and the folder of the file that set it (paths in values
    are relative to it)."""

    value: str
    folder: Path


def _value(raw: str) -> str:
    """A value as RetroArch's config reader gives it: in quotes up to the closing
    quote, else up to a comment."""
    raw = raw.strip()
    if raw.startswith('"'):
        end = raw.find('"', 1)
        return raw[1:end] if end > 0 else raw[1:]
    comment = re.search(r"\s(?:#|//)", raw)
    return (raw[: comment.start()] if comment else raw).strip()


def read_preset(path: Path, chain: tuple[Path, ...] = ()) -> dict[str, Entry]:
    """The preset's keys: `key = value` lines (optional quotes, `#` and `//` comments,
    block comments), after those of the presets its `#reference "path"` lines name, in
    order (a later file's key wins). Raises PresetError for a missing file, a reference
    loop or a line that is no key."""
    resolved = path.resolve()
    if resolved in chain:
        raise PresetError(f"{path.name}: its #reference lines lead back to itself.")
    if not path.is_file():
        raise PresetError(f"The preset {path} does not exist.")
    text = re.sub(r"/\*.*?\*/", "", read_text(path), flags=re.S)
    own: dict[str, Entry] = {}
    merged: dict[str, Entry] = {}
    for number, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        if not stripped:
            continue
        reference = re.match(r'^#reference\s+"?([^"]+?)"?\s*$', stripped)
        if reference:
            target = path.parent / reference.group(1)
            merged.update(read_preset(target, (*chain, resolved)))
            continue
        if stripped.startswith(("#", "//")):
            continue
        key, equals, value = stripped.partition("=")
        if not equals or not key.strip():
            raise PresetError(
                f"{path.name}, line {number}: {stripped[:60]!r} is no `key = value` line."
            )
        own[key.strip()] = Entry(_value(value), path.parent)
    merged.update(own)
    return merged


def _bool(keys: dict[str, Entry], key: str) -> bool | None:
    """A boolean key (true/false, 1/0), None when absent."""
    if key not in keys:
        return None
    return keys[key].value.strip().lower() in ("true", "1")


def _number(keys: dict[str, Entry], key: str) -> float | None:
    if key not in keys:
        return None
    try:
        return float(keys[key].value)
    except ValueError:
        raise PresetError(f"{key} = {keys[key].value!r} is not a number.") from None


class _Axis(NamedTuple):
    """One axis of a pass's scale (video_shader_parse.c, video_shader_parse_pass):
    its type (source, viewport, absolute, original) and its factor or pixel count."""

    kind: str
    value: float


def _scale(keys: dict[str, Entry], i: int, last: bool) -> tuple[_Axis, _Axis]:
    """A pass's scale per axis. scale_typeN sets both axes, else scale_type_xN and
    scale_type_yN; a pass with none takes source 1.0, the last pass the viewport
    (gl2.c, gl2_renderchain_init: the last pass without a scale draws to the screen).
    The value is scaleN, else scale_xN / scale_yN, else 1 (video_shader_parse_pass)."""
    both = keys.get(f"scale_type{i}")
    types = [
        (both or keys.get(f"scale_type_{axis}{i}") or Entry("", Path())).value
        for axis in "xy"
    ]
    if not any(types):
        default = _Axis("viewport" if last else "source", 1.0)
        return default, default
    axes: list[_Axis] = []
    for axis, given in zip("xy", types):
        kind = given or "source"
        if kind not in ("source", "viewport", "absolute", "original"):
            raise PresetError(
                f"scale_type{i} = {kind!r} is no scale type RetroArch knows."
            )
        value = _number(keys, f"scale{i}")
        if value is None:
            value = _number(keys, f"scale_{axis}{i}")
        if value is None:
            value = 1.0
        if kind == "absolute":
            value = float(round(value))
        axes.append(_Axis(kind, value))
    return axes[0], axes[1]


def _floor(expression: str) -> str:
    """An mpv size expression rounded down, as RetroArch's unsigned conversion does
    (gl2.c, gl2_renderchain_recompute_pass_sizes): x - fmod(x, 1)."""
    return f"{expression} {expression} 1 % -"


def _wrap(keys: dict[str, Entry], key: str) -> str:
    """A wrap mode key; clamp_to_border when absent or unknown (RetroArch's default)."""
    mode = keys[key].value.strip() if key in keys and keys[key].value else ""
    if not mode:
        return "clamp_to_border"
    # RetroArch falls back to its default for a name it does not know
    # (video_shader_wrap_str_to_mode)
    return mode if mode in WRAPS else "clamp_to_border"


def _texture_block(name: str, file: Path, linear: bool, wrap: str) -> tuple[str, str]:
    """A lookup texture's `//!TEXTURE` block with a placeholder for its data, and the
    data (rgba8, rows from the top, as RetroArch's image loader gives them)."""
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise PresetError(
            f"The lookup texture {file.name} cannot be read: the picture decoder (cv2)"
            " is not installed."
        ) from error
    if not file.is_file():
        raise PresetError(f"The lookup texture {file} does not exist.")
    picture = cv2.imdecode(np.fromfile(str(file), np.uint8), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise PresetError(f"The lookup texture {file.name} is no picture cv2 can read.")
    if picture.dtype == np.uint16:
        # RetroArch's image loader gives 8 bits a channel
        picture = (picture.astype(np.float32) / 257).round().astype(np.uint8)
    elif picture.dtype != np.uint8:
        raise PresetError(
            f"The lookup texture {file.name} has {picture.dtype} channels, which"
            " RetroArch's image loader does not read."
        )
    if picture.ndim == 2:
        picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2RGBA)
    elif picture.shape[2] == 3:
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGBA)
    else:
        picture = cv2.cvtColor(picture, cv2.COLOR_BGRA2RGBA)
    h, w = picture.shape[:2]
    if w * h > MAX_TEXTURE_PIXELS:
        raise PresetError(
            f"The lookup texture {file.name} is {w}x{h}: above {MAX_TEXTURE_PIXELS}"
            " pixels, which a shader text cannot carry in reasonable time."
        )
    border = {"repeat": "REPEAT", "mirrored_repeat": "MIRROR"}.get(wrap, "CLAMP")
    head = (
        f"//!TEXTURE {name}\n//!SIZE {w} {h}\n//!FORMAT rgba8\n"
        f"//!FILTER {'LINEAR' if linear else 'NEAREST'}\n//!BORDER {border}\n"
    )
    return head, picture.tobytes().hex()


def convert_preset(path: Path) -> tuple[str, dict[str, str]]:
    """The mpv user shader text of a `.glslp` preset, with each lookup texture's data
    left as a placeholder line, and the data by placeholder (kept out of the text so
    that no text scan crawls over it)."""
    keys = read_preset(path)
    try:
        count = int(keys["shaders"].value)
    except (KeyError, ValueError):
        raise PresetError(
            f"{path.name} gives no number of passes (shaders = N)."
        ) from None
    if count < 1:
        raise PresetError(f"{path.name} has no pass (shaders = {count}).")
    sources: list[tuple[Path, str]] = []
    for i in range(count):
        if f"shader{i}" not in keys:
            raise PresetError(f"{path.name} names no shader{i}.")
        entry = keys[f"shader{i}"]
        file = entry.folder / entry.value
        if file.suffix.lower() == ".slang":
            raise PresetError(slang_refusal(f"{path.name} (pass {i}, {file.name})"))
        if not file.is_file():
            raise PresetError(
                f"{path.name}: the shader of pass {i}, {file}, does not exist."
            )
        text = read_text(file)
        if not is_retroarch_shader(text):
            raise PresetError(
                f"{path.name}: pass {i}'s {file.name} is no RetroArch GLSL shader"
                " (VERTEX and FRAGMENT parts)."
            )
        sources.append((file, text))
    notes: list[str] = []
    blocks: list[str] = []
    data: dict[str, str] = {}
    # Lookup textures (video_shader_parse.c, video_shader_parse_textures): NAME = path,
    # NAME_linear (absent: linear, gl2.c gl2_add_lut), NAME_wrap_mode, NAME_mipmap.
    luts: dict[str, str] = {}
    sampling: dict[str, str] = {}
    wraps: dict[str, str] = {}
    lut_names = (
        [n.strip() for n in keys["textures"].value.split(";")]
        if "textures" in keys
        else []
    )
    for name in filter(None, lut_names):
        if name not in keys or not keys[name].value:
            raise PresetError(
                f"{path.name} names the texture {name} but no file for it."
            )
        mpv = f"ra_lut_{name}"
        linear = _bool(keys, f"{name}_linear") is not False
        wrap = _wrap(keys, f"{name}_wrap_mode")
        head, hex_data = _texture_block(
            mpv, keys[name].folder / keys[name].value, linear, wrap
        )
        placeholder = _PLACEHOLDER.format(len(data))
        data[placeholder] = hex_data
        blocks.append(f"{head}{placeholder}\n")
        luts[name] = mpv
        sampling[mpv] = "linear" if linear else "nearest"
        wraps[mpv] = wrap
        if _bool(keys, f"{name}_mipmap"):
            notes.append(f"the lookup texture {name} has no mipmaps")
    # Parameters: every pass's, once; the preset's values as defaults
    parameters: dict[str, tuple[str, str, str, str]] = {}
    for _, text in sources:
        for name, (desc, default, minimum, maximum) in pragma_parameters(text).items():
            if name not in parameters:
                value = keys[name].value if name in keys else default
                # RetroArch takes a preset's value as it is, outside the range too
                # (video_shader_load_current_parameter_values sets it unclamped); the
                # range widens to hold it, as libplacebo refuses a default outside it
                # The number the value starts with, as strtod reads it ("3.0;")
                lead = re.match(r"\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", value)
                value = lead.group(0).strip() if lead else value
                try:
                    number = float(value)
                    low = str(min(float(minimum), number))
                    high = str(max(float(maximum), number))
                except ValueError:
                    raise PresetError(
                        f"{path.name}: the parameter {name} = {value!r} is not a number."
                    ) from None
                parameters[name] = (desc, value, low, high)
    aliases = [
        keys[f"alias{i}"].value if f"alias{i}" in keys else "" for i in range(count)
    ]
    defines = tuple(f"#define {a}_ALIAS" for a in aliases if a)
    # Each pass's input sampling and wrap: the input of pass N is sampled as
    # filter_linearN says (gl2.c, gl2_create_fbo_texture: the texture of pass N-1's
    # output takes pass N's filter_type and wrap_type); absent: nearest (RetroArch's
    # default bilinear setting is off), clamp_to_border.
    outputs = ["HOOKED", *(f"ra_pass{i + 1}" for i in range(count - 1))]
    for i in range(count):
        linear = _bool(keys, f"filter_linear{i}")
        sampling[outputs[i]] = "linear" if linear else "nearest"
        wraps[outputs[i]] = _wrap(keys, f"wrap_mode{i}")
    # Size per axis that Automatic can tell: (factor of the picture, or None for a
    # fixed number of pixels, value), None when a pass sizes from the viewport only
    automatic: list[tuple[str, float]] = [("factor", 1.0), ("factor", 1.0)]
    changed = False
    viewport = False
    hooks: list[str] = []
    for i, (file, text) in enumerate(sources):
        last = i == count - 1
        source = outputs[i]
        axes = _scale(keys, i, last)
        explicit = any(
            key in keys
            for key in (f"scale_type{i}", f"scale_type_x{i}", f"scale_type_y{i}")
        )
        widths: list[str] = []
        sizes: list[str] = []
        for n, (axis, side, part) in enumerate(zip(axes, ("w", "h"), ("x", "y"))):
            if axis.kind == "source":
                widths.append(_floor(f"{source}.{side} {axis.value} *"))
                sizes.append(f"floor({source}_size.{part} * {axis.value})")
                kind, value = automatic[n]
                automatic[n] = (
                    kind,
                    value * axis.value
                    if kind == "factor"
                    else float(int(value * axis.value)),
                )
                changed |= explicit
            elif axis.kind == "original":
                widths.append(_floor(f"HOOKED.{side} {axis.value} *"))
                sizes.append(f"floor(HOOKED_size.{part} * {axis.value})")
                automatic[n] = ("factor", axis.value)
                changed = True
            elif axis.kind == "absolute":
                widths.append(str(int(axis.value)))
                sizes.append(f"{axis.value}")
                automatic[n] = ("pixels", axis.value)
                changed = True
            else:
                viewport = True
                widths.append(_floor(f"OUTPUT.{side} {axis.value} *"))
                sizes.append(f"floor(target_size.{part} * {axis.value})")
        frames = {"Orig": "HOOKED", f"PassPrev{i + 1}": "HOOKED"}
        for k in range(i):
            frames[f"Pass{k + 1}"] = outputs[k + 1]
            frames[f"PassPrev{i - k}"] = outputs[k + 1]
            if aliases[k]:
                frames[aliases[k]] = outputs[k + 1]
        if any(re.search(rf"\b{h}Texture\b", text) for h in _HISTORY):
            notes.append(f"pass {i} reads earlier frames, which are the picture itself")
        frames.update(dict.fromkeys(_HISTORY, "HOOKED"))
        if re.search(r"\bFeedback\w*Texture\b|\bPassFeedback\w*\b", text):
            raise PresetError(
                f"{path.name}: pass {i} reads its own earlier output (feedback), which"
                " one picture cannot give."
            )
        if _bool(keys, f"mipmap_input{i}") or re.search(
            r"\b(?:texture2DLod|textureLod)\s*\(", text
        ):
            notes.append(f"pass {i} reads mipmap levels, which are not made")
        mod = _number(keys, f"frame_count_mod{i}")
        used = {
            name: mpv for name, mpv in luts.items() if re.search(rf"\b{name}\b", text)
        }
        settings = PassSettings(
            source=source,
            textures=used,
            sampling=sampling,
            width=widths[0],
            height=widths[1],
            save=None if last else outputs[i + 1],
            frames=frames,
            wraps=wraps,
            output_size=f"vec2({sizes[0]}, {sizes[1]})",
            frame_count_mod=int(mod) if mod else 0,
            defines=defines,
            parameters=False,
            blocks=tuple(luts.values()),
            shared_parameters=frozenset(parameters),
            # RetroArch renders a pass into an 8-bit (or sRGB) framebuffer unless
            # float_framebufferN is set (gl2.c, gl2_create_fbo_texture), and the last
            # pass reaches the screen's normalised one
            clamp=last or not _bool(keys, f"float_framebuffer{i}"),
            opaque=last,
        )
        try:
            hooks.append(
                convert_pass(text, f"{path.name} pass {i} ({file.name})", settings)
            )
        except PresetError:
            raise
        except RetroArchError as error:
            raise PresetError(
                f"{path.name}: pass {i} ({file.name}) cannot run: {error}."
            ) from error
    lines = [f"// {NOTE_PREFIX} {path.name}: {note}" for note in dict.fromkeys(notes)]
    # A preset that ends at the picture's own size after a viewport-scaled pass is made
    # for a larger output (lcd-shader's grid has one-pixel cells at 1x): no size
    same = automatic == [("factor", 1.0), ("factor", 1.0)]
    if changed and not (viewport and same):
        lines.append(
            f"// {SIZE_PREFIX} "
            + " ".join(f"{kind}={value}" for kind, value in automatic)
        )
    # The notes go into the last pass's code, as comments.
    last_hook = hooks[-1]
    cut = last_hook.index("\n#define PARAMETER_UNIFORM")
    hooks[-1] = (
        last_hook[:cut] + "\n" + "\n".join(lines) + last_hook[cut:]
        if lines
        else last_hook
    )
    text = "\n".join([*param_blocks(parameters), *blocks, *hooks])
    return text, data


def read_retroarch(path: Path) -> tuple[str, dict[str, str]]:
    """The mpv user shader text of a RetroArch file (a single-file shader or a `.glslp`
    preset), and its lookup textures' data by placeholder (see convert_preset)."""
    if path.suffix.lower() == ".glslp":
        return convert_preset(path)
    return read_shader(path), {}


def notes(text: str) -> list[str]:
    """The approximation notes a converted preset carries."""
    return re.findall(rf"^// {re.escape(NOTE_PREFIX)} (.*)$", text, re.M)


def preset_size(text: str, width: int, height: int) -> tuple[int, int] | None:
    """The size Automatic gives a preset on a `width`x`height` picture: the picture's
    own shape at one factor (RetroArch's final picture fills a viewport of the
    content's shape). The factor is the larger of the reached width over the picture's
    and the reached height over the picture's, where the reached size is what the
    source, original and absolute scales reach (a viewport-scaled pass keeps the size
    reached so far); each side is rounded, at least 1. None (Automatic asks for a
    factor or Custom) when the text has no size marker (one exactly), and when the
    factor is 1 or less while a pass is viewport-sized: the preset is made for a larger
    output (lcd-shader's grid has one-pixel cells at 1x). A preset whose every pass is
    source, original or absolute scaled and ends at the picture's size gives 1x."""
    found = re.findall(rf"^// {re.escape(SIZE_PREFIX)} (\S+) (\S+)$", text, re.M)
    if len(found) != 1:
        return None
    reached: list[float] = []
    for item, side in zip(found[0], (width, height)):
        kind, _, value = item.partition("=")
        reached.append(
            int(side * float(value)) if kind == "factor" else int(float(value))
        )
    factor = max(reached[0] / width, reached[1] / height)
    viewport = re.search(r"^//!(?:WIDTH|HEIGHT) .*\bOUTPUT\.", text, re.M)
    if factor <= 1 and viewport:
        return None
    return max(1, round(width * factor)), max(1, round(height * factor))
