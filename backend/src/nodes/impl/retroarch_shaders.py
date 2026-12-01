"""RetroArch's single-file GLSL shaders (one `.glsl` file with a VERTEX and a FRAGMENT
part, such as xBRZ) as mpv user shaders: one pass on MAIN, sized to the output, that
runs the vertex part's code for each output pixel and then the fragment part's.
Standard library only, as mpv_shaders, which converts such files when it reads them."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

# The description every converted pass starts with.
DESC_PREFIX = "RetroArch shader"
# The start of a parameter's mpv name: libplacebo #defines that name in every pass, so
# it is one no shader uses; each pass that declares the parameter's uniform has a global
# of RetroArch's name set from it, as RetroArch's uniform is a variable.
PARAM_PREFIX = "ra_param_"
# The comment line a converted shader carries for each approximation; the node logs
# it once per run (retroarch_presets.notes reads it).
NOTE_PREFIX = "RetroArch approximation:"

_QUALIFIERS = {"uniform", "attribute", "varying", "in", "out"}
_PRECISIONS = {"highp", "mediump", "lowp"}
_PARAMETER = re.compile(
    r'^\s*#pragma\s+parameter\s+(\w+)\s+"([^"]*)"\s+(\S+)\s+(\S+)\s+(\S+)'
)
_DEFINE = re.compile(r"^\s*#\s*define\s+(\w+)(?:\s+(.*?))?\s*$")
_MAIN = re.compile(r"\bvoid\s+main\s*\(\s*(?:void)?\s*\)")
_FUNCTION = re.compile(r"^\s*(?:\w+\s+)?\w+\s+(\w+)\s*\([^;{)]*\)\s*\{?\s*$", re.M)
_STRUCT = re.compile(r"\bstruct\s+(\w+)")
_VERTEX = re.compile(r"#\s*if\s+defined\s*\(?\s*VERTEX\b|#\s*ifdef\s+VERTEX\b")
_FRAGMENT = re.compile(r"#\s*elif\s+defined\s*\(?\s*FRAGMENT\b")
# Words GLSL 4.50 for Vulkan reserves that older GLSL lets a shader use as names,
# and libplacebo's own names.
_RESERVED = (
    "sample",
    "sampler",
    "filter",
    "input",
    "output",
    "buffer",
    "shared",
    "patch",
    "common",
    "partition",
    "active",
    "resource",
    "subroutine",
    # Names libplacebo #defines in every hook (ntsc-adaptive #defines linearize)
    "linearize",
    "delinearize",
    "frame",
    "random",
    "input_size",
    "target_size",
    "tex_offset",
)
_SCALAR_TYPES = r"(?:float|int|uint|bool|[biu]?vec[234]|mat[234](?:x[234])?)"
_UNSET = re.compile(
    rf"^(\s*)((?:(?:highp|mediump|lowp)\s+)?)({_SCALAR_TYPES})\s+"
    r"([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*;\s*$"
)

# RetroArch's inputs, from what libplacebo gives the pass. TextureSize is the size of
# the texture sampled (RetroArch's may be padded), InputSize the picture's.
_INPUTS = {
    "TextureSize": "vec2(textureSize(HOOKED_raw, 0))",
    "InputSize": "HOOKED_size",
    "OutputSize": "target_size",
    "FrameCount": "frame",
    "FrameDirection": "1",
    "MVPMatrix": "mat4(1.0)",
    "VertexCoord": "vec4(HOOKED_pos, 0.0, 1.0)",
    "TexCoord": "vec4(HOOKED_pos, 0.0, 0.0)",
    "LUTTexCoord": "vec4(HOOKED_pos, 0.0, 0.0)",
    "COLOR": "vec4(1.0)",
    "Color": "vec4(1.0)",
}

# The samplings a pass may give a texture. RetroArch samples a shader's source with
# nearest unless a preset sets filter_linear or its "bilinear filtering" setting is on,
# and that setting is off by default (config.def.h: DEFAULT_VIDEO_SMOOTH is false on
# every platform but a few handhelds and consoles). Pixel-art shaders sample between
# texel centres and count on it.
SAMPLINGS = ("nearest", "linear")
# RetroArch's wrap modes (video_shader_parse.c, video_shader_wrap_str_to_mode).
WRAPS = ("clamp_to_border", "clamp_to_edge", "repeat", "mirrored_repeat")
_NONE: Mapping[str, str] = MappingProxyType({})


class RetroArchError(ValueError):
    """A RetroArch shader that one mpv pass cannot run."""


def is_retroarch_shader(text: str) -> bool:
    """Whether the text is a RetroArch single-file shader: a VERTEX and a FRAGMENT part,
    a main, and no mpv `//!HOOK` block."""
    return (
        "//!HOOK" not in text
        and bool(re.search(r"\bdefined\s*\(?\s*VERTEX\b|#\s*ifdef\s+VERTEX\b", text))
        and bool(re.search(r"\bdefined\s*\(?\s*FRAGMENT\b", text))
        and bool(_MAIN.search(text))
    )


def _without_comments(text: str) -> str:
    """The text without comments, its lines where they were. Both kinds are found in
    one left-to-right scan, as the compiler reads them: a `/*` inside a line comment
    starts nothing (crt-royale has such lines), and a quoted text (a `#pragma
    parameter`'s description, "// SEGA FIXES //") is kept whole."""
    return re.sub(
        r'"[^"\n]*"|//[^\n]*|/\*.*?\*/',
        lambda m: (
            m.group(0) if m.group(0).startswith('"') else "\n" * m.group(0).count("\n")
        ),
        text,
        flags=re.S,
    )


def split_parts(lines: Sequence[str]) -> dict[str, list[str]]:
    """The lines before the VERTEX part, of the VERTEX part, of the FRAGMENT part and
    after them, by the top-level `#if defined(VERTEX)`, `#elif defined(FRAGMENT)` and
    their `#endif`."""
    parts: dict[str, list[str]] = {
        "prefix": [],
        "vertex": [],
        "fragment": [],
        "suffix": [],
    }
    state, depth = "prefix", 0
    for line in lines:
        stripped = line.strip()
        if state in ("prefix", "suffix") and _VERTEX.match(stripped):
            if state == "suffix":
                raise RetroArchError("it has two VERTEX parts")
            state, depth = "vertex", 0
            continue
        if state in ("vertex", "fragment"):
            if re.match(r"#\s*if", stripped):
                depth += 1
            elif depth == 0 and state == "vertex" and _FRAGMENT.match(stripped):
                state = "fragment"
                continue
            elif re.match(r"#\s*endif", stripped):
                if depth == 0:
                    state = "suffix"
                    continue
                depth -= 1
        parts[state].append(line)
    if not parts["vertex"] or not parts["fragment"]:
        raise RetroArchError("it has no VERTEX and FRAGMENT parts")
    return parts


def _qualifier_macros(lines: list[str]) -> dict[str, set[str]]:
    """The macros that stand for a storage qualifier (COMPAT_VARYING, IN, OUT ...),
    with the qualifiers of all their definitions (one per `__VERSION__` branch)."""
    found: dict[str, set[str]] = {}
    for line in lines:
        match = _DEFINE.match(line)
        if match and (match.group(2) or "").strip() in _QUALIFIERS:
            found.setdefault(match.group(1), set()).add(match.group(2).strip())
    return found


def _precision_macros(lines: list[str]) -> set[str]:
    """The macros that stand for a precision qualifier or for nothing before a type
    (COMPAT_PRECISION, PRECISION)."""
    names: set[str] = set()
    for line in lines:
        match = _DEFINE.match(line)
        if match and (match.group(2) or "").strip() in {"", *_PRECISIONS}:
            names.add(match.group(1))
    return names


def _declaration(
    line: str, macros: dict[str, set[str]], precisions: set[str]
) -> tuple[set[str], str, list[str]] | None:
    """A global in, out, uniform, attribute or varying declaration: its qualifiers (a
    macro's every meaning), its type and its names."""
    match = re.match(
        r"^\s*(?:(?:flat|noperspective|smooth|centroid)\s+)*(\w+)\s+([^;(){}=]+);\s*$",
        line,
    )
    if not match:
        return None
    word = match.group(1)
    qualifiers = macros.get(word, {word} & _QUALIFIERS)
    if not qualifiers:
        return None
    head, *rest = [part.strip() for part in match.group(2).split(",")]
    # The name itself may be a macro that stands for nothing elsewhere (ntsc-cgwg-tm:
    # #define crawl in the #else branch of its uniform)
    *before, last = head.split()
    words = [w for w in before if w not in _PRECISIONS and w not in precisions]
    words.append(last)
    if len(words) == 3 and re.fullmatch(_SCALAR_TYPES, words[1]):
        # A precision macro the text never defines (tiny_ntsc: out lowfp vec4
        # FragColor; in the branch for newer GLSL, which RetroArch's driver skips)
        words = words[1:]
    if len(words) != 2:
        return None
    return qualifiers, words[0], [words[1], *rest]


def zero_initialised(lines: list[str]) -> list[str]:
    """The lines with each scalar, vector or matrix declared without a value given
    zero (Vulkan leaves such a variable undefined, where OpenGL drivers often zero it);
    struct members are left as they are."""
    result: list[str] = []
    in_struct = False
    depth = 0
    for line in lines:
        if not in_struct and _STRUCT.search(line):
            in_struct, depth = True, 0
        if in_struct:
            depth += line.count("{") - line.count("}")
            if "}" in line and depth <= 0:
                in_struct = False
            result.append(line)
            continue
        match = _UNSET.match(line)
        if not match:
            result.append(line)
            continue
        indent, precision, kind, names = match.groups()
        values = ", ".join(f"{n.strip()} = {kind}(0)" for n in names.split(","))
        result.append(f"{indent}{precision}{kind} {values};")
    return result


def _param_blocks(parameters: dict[str, tuple[str, str, str, str]]) -> list[str]:
    """`#pragma parameter` lines as mpv `//!PARAM` blocks, named PARAM_PREFIX and
    RetroArch's name."""
    blocks: list[str] = []
    for name, (desc, default, low, high) in parameters.items():
        blocks.append(
            f"//!PARAM {PARAM_PREFIX}{name}\n//!DESC {desc}\n//!TYPE CONSTANT float\n"
            f"//!MINIMUM {low}\n//!MAXIMUM {high}\n{default}\n"
        )
    return blocks


def _lookup(
    texture: str, sampling: str, wrap: str | None = None, block: bool = False
) -> str:
    """The lookup functions of one bound texture (its mpv name), sampling it as
    `sampling` says: "nearest" takes the texel the position falls in, "linear" lets the
    sampler blend (libplacebo samples bound textures linearly). `wrap` is RetroArch's
    wrap mode for positions outside 0..1 (WRAPS; none: libplacebo's clamping). A
    `//!TEXTURE` block (`block`) is a sampler of its own name, values as stored. A second
    function takes a mipmap level, which it ignores (no texture here has mipmaps)."""
    if sampling not in SAMPLINGS:
        raise ValueError(f"sampling {sampling!r} is not one of {', '.join(SAMPLINGS)}")
    if wrap is not None and wrap not in WRAPS:
        raise ValueError(f"wrap mode {wrap!r} is not one of {', '.join(WRAPS)}")
    position = "position"
    raw = texture if block else f"{texture}_raw"
    scale = "" if block else f"{texture}_mul * "
    lines = [f"vec4 ra_lookup_{texture}(vec2 position)", "{"]
    if wrap == "clamp_to_border":
        lines.append(
            "    if (any(lessThan(position, vec2(0.0)))"
            " || any(greaterThan(position, vec2(1.0))))\n        return vec4(0.0);"
        )
    elif wrap == "repeat":
        lines.append("    position = fract(position);")
    elif wrap == "mirrored_repeat":
        lines.append("    position = 1.0 - abs(mod(position, 2.0) - 1.0);")
    elif wrap == "clamp_to_edge":
        lines.append("    position = clamp(position, 0.0, 1.0);")
    if sampling == "nearest":
        lines.append(f"    vec2 texels = vec2(textureSize({raw}, 0));")
        position = "(min(floor(position * texels), texels - 1.0) + 0.5) / texels"
    lines += [f"    return {scale}texture({raw}, {position});", "}"]
    lines += [
        f"vec4 ra_lookup_{texture}(vec2 position, float level)",
        "{",
        f"    return ra_lookup_{texture}(position);",
        "}",
    ]
    return "\n".join(lines)


def _lookup_any(sampling: str, wrap: str | None) -> str:
    """ra_texture: a lookup through any sampler (with and without a mipmap level, which
    it ignores), sampled and wrapped as _lookup does, its values as stored."""
    position = "position"
    lines = ["vec4 ra_texture(sampler2D sampler_in, vec2 position)", "{"]
    if wrap == "clamp_to_border":
        lines.append(
            "    if (any(lessThan(position, vec2(0.0)))"
            " || any(greaterThan(position, vec2(1.0))))\n        return vec4(0.0);"
        )
    elif wrap == "repeat":
        lines.append("    position = fract(position);")
    elif wrap == "mirrored_repeat":
        lines.append("    position = 1.0 - abs(mod(position, 2.0) - 1.0);")
    elif wrap == "clamp_to_edge":
        lines.append("    position = clamp(position, 0.0, 1.0);")
    if sampling == "nearest":
        lines.append("    vec2 texels = vec2(textureSize(sampler_in, 0));")
        position = "(min(floor(position * texels), texels - 1.0) + 0.5) / texels"
    lines += [f"    return texture(sampler_in, {position});", "}"]
    lines += [
        "vec4 ra_texture(sampler2D sampler_in, vec2 position, float level)",
        "{",
        "    return ra_texture(sampler_in, position);",
        "}",
    ]
    return "\n".join(lines)


class PassSettings(NamedTuple):
    """How one RetroArch shader runs as one mpv pass. `source` is the mpv texture that
    RetroArch's source (the first sampler, `Texture`) reads; `textures` maps further
    RetroArch sampler names (lookup textures, other passes' outputs) to mpv texture
    names; `sampling` gives each mpv texture's sampling ("nearest" when not named);
    `width` and `height` are mpv size expressions; `save` names the texture the pass
    writes (none: it replaces the hooked stage).

    For presets: `frames` maps RetroArch's frame names (Orig, PassN, PassPrevN, Prev,
    PrevN, a pass's alias) to mpv texture names, each giving its NAMETexture,
    NAMETextureSize, NAMEInputSize and NAMETexCoord; `wraps` gives each mpv texture's
    wrap mode (none named: libplacebo's clamping); `output_size` is the GLSL value of
    OutputSize (the pass's own size); `frame_count_mod` takes FrameCount modulo it (0:
    not); `defines` are lines put before the code (the aliases' #defines);
    `parameters` says whether the pass carries its parameters' `//!PARAM` blocks (a
    preset gives them once); `note` is a comment line put into the code; `blocks` are
    the mpv textures that are `//!TEXTURE` blocks (lookup textures); `shared_parameters`
    are parameters other passes define (a preset gives them once), whose uniforms
    this pass sets from their `//!PARAM` blocks as its own; `clamp` stores the colour as a normalised
    framebuffer does (0..1, a NaN as 0); `single` marks a single file (its refusal of a
    lookup texture points to the preset); `opaque` gives the result alpha 1 (the
    picture RetroArch shows)."""

    hook: str = "MAIN"
    source: str = "HOOKED"
    textures: Mapping[str, str] = _NONE
    sampling: Mapping[str, str] = _NONE
    width: str = "OUTPUT.w"
    height: str = "OUTPUT.h"
    save: str | None = None
    frames: Mapping[str, str] = _NONE
    wraps: Mapping[str, str] = _NONE
    output_size: str = "target_size"
    frame_count_mod: int = 0
    defines: tuple[str, ...] = ()
    parameters: bool = True
    note: str = ""
    blocks: tuple[str, ...] = ()
    shared_parameters: frozenset[str] = frozenset()
    clamp: bool = False
    single: bool = False
    opaque: bool = False


def _resolved(name: str, aliases: dict[str, str]) -> str:
    """A name through the macros that only rename (#define Source Texture)."""
    seen: set[str] = set()
    while name in aliases and name not in seen:
        seen.add(name)
        name = aliases[name]
    return name


def convert_pass(text: str, name: str, settings: PassSettings) -> str:
    """The mpv hook block (with the `//!PARAM` blocks of its parameters before it) that
    runs the RetroArch shader `text` (named `name` in its description) as one pass, as
    `settings` say. The vertex part's code runs for each output pixel, then the
    fragment part's. Raises RetroArchError for what one pass cannot run: a sampler
    `settings` do not bind (a lookup texture that only a preset names), or a part that
    defines a struct the other defines too (a shader converted from Cg)."""
    text = _without_comments(text.replace("\r\n", "\n"))
    # Macros that only rename (#define Source Texture). A sampler is bound by the name
    # it stands for (crt-royale: #define VERTICAL_SCANLINEStexture PassPrev6Texture).
    aliases = {
        m.group(1): m.group(2)
        for m in re.finditer(r"^\s*#\s*define\s+(\w+)\s+(\w+)\s*$", text, re.M)
    }
    declared = re.findall(r"\buniform\s+(?:\w+\s+)?sampler2D\s+(\w+)\s*;", text)
    samplers = list(dict.fromkeys(_resolved(one, aliases) for one in declared))
    # The frames the pass names (binding every earlier pass would bind textures
    # for nothing)
    frames = {
        base: mpv
        for base, mpv in settings.frames.items()
        if re.search(rf"\b{base}(?:Texture|TextureSize|InputSize|TexCoord)\b", text)
    }
    bound = {f"{base}Texture": mpv for base, mpv in frames.items()}
    bound.update(settings.textures)
    bound["Texture"] = settings.source
    if "Texture" not in samplers:
        # A pass whose one sampler RetroArch does not name (decal, s_p) reads the
        # source: an unset sampler uniform is texture unit 0, where RetroArch binds
        # the pass's input (shader_glsl.c binds Texture to unit 0)
        left = [one for one in samplers if one not in bound]
        if len(left) == 1:
            bound[left[0]] = settings.source
    unbound = [one for one in samplers if one not in bound]
    if unbound:
        raise RetroArchError(
            f"it reads the texture {unbound[0]} besides the picture: a lookup texture"
            " that only a preset names; load the shader's .glslp preset instead"
            if settings.single
            else f"it reads the texture {unbound[0]}, which its preset does not give"
        )
    # Lookups: a call whose sampler is a bound texture (through renaming macros) goes to
    # that texture's lookup; any other to the source's. Lookups with a mipmap level go
    # to the same functions, which ignore the level.
    lookups = ("texture", "texture2D", "textureLod", "texture2DLod")
    functions = set(lookups) | {
        alias for alias, body in aliases.items() if body in lookups
    }
    call = re.compile(r"\b(" + "|".join(sorted(functions)) + r")\s*\(\s*(\w+)\s*,")

    def lookup_call(match: re.Match[str]) -> str:
        texture = bound.get(_resolved(match.group(2), aliases))
        if texture is None:
            return f"ra_texture({match.group(2)},"
        return f"ra_lookup_{texture}("

    text = call.sub(lookup_call, text)
    text = re.sub(
        r"\b(?:texture2DLod|textureLod|texture2D|texture)(?=\s*\()", "ra_texture", text
    )
    text = re.sub(
        r"^(\s*#\s*define\s+\w+\s+)(?:texture2DLod|textureLod|texture2D|texture)\s*$",
        r"\1ra_texture",
        text,
        flags=re.M,
    )
    text = re.sub(r"\bgl_Position\b", "ra_Position", text)
    text = re.sub(r"\bgl_FragColor\b", "ra_FragColor", text)
    # Names older GLSL allows that Vulkan GLSL 450 reserves (a parameter named sample),
    # and those libplacebo defines; a parameter keeps its name in its #pragma line (its
    # option's name), and its global takes the new one (ntsc-adaptive's linearize)
    text = "\n".join(
        line
        if _PARAMETER.match(line)
        else re.sub(rf"\b({'|'.join(_RESERVED)})\b", r"ra_\1", line)
        for line in text.split("\n")
    )
    parameters: dict[str, tuple[str, str, str, str]] = {}
    lines: list[str] = []
    for line in text.split("\n"):
        match = _PARAMETER.match(line)
        if match:
            parameters.setdefault(
                match.group(1),
                (match.group(2), match.group(3), match.group(4), match.group(5)),
            )
            continue
        if not re.match(r"^\s*#\s*version\b", line):
            lines.append(line)
    parts = split_parts(lines)
    inputs: dict[str, str] = {}
    varyings: set[str] = set()
    outputs: list[str] = []

    def body(part: str) -> list[str]:
        """The part without its global in, out, uniform, attribute and varying
        declarations, which are gathered into inputs and outputs."""
        macros = _qualifier_macros([*parts["prefix"], *parts[part]])
        # A precision macro the part uses may be defined in another part only
        precisions = _precision_macros([*lines]) | {"COMPAT_PRECISION", "PRECISION"}
        kept: list[str] = []
        for line in _joined_declarations(parts[part], macros):
            found = _declaration(line, macros, precisions)
            if found is None:
                kept.append(line)
                continue
            qualifiers, kind, names = found
            if "uniform" in qualifiers and kind.startswith("sampler"):
                continue
            if part == "fragment" and "out" in qualifiers:
                outputs.extend(names)
            else:
                if part == "vertex" and qualifiers & {"out", "varying"}:
                    varyings.update(names)
                for one in names:
                    inputs.setdefault(one, kind)
        return zero_initialised(kept)

    prefix, vertex, fragment, suffix = (
        body(p) for p in ("prefix", "vertex", "fragment", "suffix")
    )
    # A global declaration or struct both parts make alike (shaders converted from Cg
    # declare their structs and constants in each) is made once.
    shared = {_normalised(one) for one in _statements(vertex) if _is_declaration(one)}
    fragment = [
        line
        for one in _statements(fragment)
        if not (_is_declaration(one) and _normalised(one) in shared)
        for line in one
    ]
    structs = [
        {m.group(1) for line in lines for m in _STRUCT.finditer(line)}
        for lines in (vertex, fragment)
    ]
    # A global initialised from an input (float iGlobalTime = float(FrameCount);) is
    # set when the inputs have their values, not before (they are globals here); the
    # fragment part's after the vertex part's code, which sets the varyings they may
    # read (pal-r57shell: RGB_y = ... / DeltaV)
    initialisers: list[str] = []
    reading = set(inputs)
    prefix, vertex = (
        _deferred(lines, reading, initialisers) for lines in (prefix, vertex)
    )
    before_vertex = len(initialisers)
    fragment, suffix = (
        _deferred(lines, reading, initialisers) for lines in (fragment, suffix)
    )
    vertex_text = _MAIN.sub("void ra_vertex()", "\n".join(vertex))
    # A struct the parts define differently: the vertex part's gets a name of its own
    for struct in sorted(structs[0] & structs[1]):
        vertex_text = re.sub(rf"\b{struct}\b", f"ra_vertex_{struct}", vertex_text)
    # So does a global both parts declare differently (Cg's float _TMP2 in one, vec4
    # _TMP2 in the other): RetroArch compiles the parts as two programs
    clashing = _global_names(vertex) & _global_names(fragment)
    for clash in sorted(clashing - set(inputs)):
        vertex_text = re.sub(rf"(?<!\.)\b{clash}\b", f"ra_vertex_{clash}", vertex_text)
    # A vertex local that shadows an output it never writes otherwise (crt-royale's
    # bloom-approx: const float2 texture_size_inv = ...;) is taken as that output,
    # which the fragment part reads; left alone it would be undefined.
    for one in sorted(varyings):
        # On one line: the type and the name (spaces only, not a line's end, between)
        local = rf"(?m)^([ \t]*)(?:const[ \t]+)?\w+[ \t]+{one}[ \t]*=(?!=)"
        writes = rf"(?<![\w.]){one}[ \t]*(?:\.\w+[ \t]*)?[-+*/]?=(?!=)"
        shadowing = len(re.findall(local, vertex_text))
        if shadowing and shadowing == len(re.findall(writes, vertex_text)):
            vertex_text = re.sub(local, rf"\g<1>{one} =", vertex_text)
    fragment_text = _MAIN.sub("void ra_fragment()", "\n".join(fragment))
    if "ra_vertex()" not in vertex_text or "ra_fragment()" not in fragment_text:
        raise RetroArchError("one of its parts has no main()")
    # The fragment part may define a function of the vertex part's name again.
    own = {m.group(1) for m in _FUNCTION.finditer(vertex_text)}
    keep = {"ra_vertex", "if", "for", "while", "switch"}
    for function in sorted(f for f in own - keep if not f.startswith("ra_initialise_")):
        vertex_text = re.sub(
            rf"\b{function}\b(?=\s*\()", f"ra_vertex_{function}", vertex_text
        )
    # The vertex part's macros end with it (the fragment part may define them again)
    undefined = sorted(
        {m.group(1) for line in vertex for m in [_DEFINE.match(line)] if m}
    )
    source = settings.source
    textures = list(dict.fromkeys([source, *bound.values()]))
    directives = [f"//!HOOK {settings.hook}"]
    directives += [f"//!BIND {one}" for one in textures]
    if settings.save:
        directives.append(f"//!SAVE {settings.save}")
    directives += [
        f"//!DESC {DESC_PREFIX} {name}",
        f"//!WIDTH {settings.width}",
        f"//!HEIGHT {settings.height}",
    ]
    head = [
        "\n".join(directives),
        *([f"// {settings.note}"] if settings.note else []),
        "#define PARAMETER_UNIFORM 1",
        *settings.defines,
        *(
            _lookup(
                one,
                settings.sampling.get(one, "nearest"),
                settings.wraps.get(one),
                one in settings.blocks,
            )
            for one in textures
        ),
        # A lookup through a sampler the text passes along (a function's parameter):
        # that sampler, sampled and wrapped as the source
        _lookup_any(
            settings.sampling.get(source, "nearest"), settings.wraps.get(source)
        ),
        "vec4 ra_Position;",
        "vec4 ra_FragColor;",
        *(
            f"#define {ra} {mpv if mpv in settings.blocks else f'{mpv}_raw'}"
            for ra, mpv in bound.items()
        ),
    ]
    # The frames' own inputs (OrigTextureSize, PassPrev2TexCoord ...)
    frame_inputs: dict[str, str] = {}
    for base, mpv in frames.items():
        size = f"vec2(textureSize({mpv}_raw, 0))"
        frame_inputs[f"{base}TextureSize"] = size
        frame_inputs[f"{base}InputSize"] = size
        frame_inputs[f"{base}TexCoord"] = f"vec4({mpv}_pos, 0.0, 0.0)"
    frame_count = "frame"
    if settings.frame_count_mod:
        frame_count = f"frame % {settings.frame_count_mod}"
    values = {
        **_INPUTS,
        "OutputSize": settings.output_size,
        "FrameCount": frame_count,
        **{k: v.replace("HOOKED", source) for k, v in _INPUTS.items() if "HOOKED" in v},
        **frame_inputs,
    }
    for one in [*parameters, *settings.shared_parameters]:
        values[f"ra_{one}" if one in _RESERVED else one] = f"{PARAM_PREFIX}{one}"
    # After the lines before the parts: their macros may rename the inputs (t1 TEX1).
    # Each given zero first: Vulkan leaves a global without a value undefined, and the
    # compiler may then drop the code that reads it (cut1's EDGE_MIN_VALUE, a uniform
    # RetroArch leaves at its default of zero); an array (vec2 blur[5]) is left as it is
    # The parameters' globals come before them: the lines before the parts may read a
    # parameter (crt-royale's get_geom_overscan_vector)
    declared: list[str] = []
    declared_parameters: list[str] = []
    fills: list[str] = []
    for one, kind in inputs.items():
        if _resolved(one, aliases) != one and _resolved(one, aliases) in inputs:
            # A macro makes it another input (glass: #define SW TO, uniform float SW)
            continue
        plain = re.fullmatch(_SCALAR_TYPES, kind) and re.fullmatch(r"\w+", one)
        zero = f" = {kind}(0)" if plain else ""
        parameter = values.get(one, "").startswith(PARAM_PREFIX)
        (declared_parameters if parameter else declared).append(f"{kind} {one}{zero};")
        if one in values:
            value = values[one]
            if kind == "vec2" and value.startswith("vec4(") and "_pos," in value:
                value = value[len("vec4(") :].split(",")[0]
            fills.append(f"    {one} = {kind}({value});")
    declared += [f"vec4 {one} = vec4(0);" for one in outputs]
    declared += ["void ra_inputs()", "{", *fills, "}"]
    # A fragment part that writes gl_FragColor although it declares an output for the
    # newer GLSL (mix_frames): RetroArch's GL driver compiles it as older GLSL, where
    # the two are one variable (gizmo-crt writes both)
    writes_old = re.search(r"\bra_FragColor\s*(?:\.\w+\s*)?=(?!=)", fragment_text)
    if outputs and writes_old:
        fragment_text = re.sub(r"\bra_FragColor\b", outputs[0], fragment_text)
    result = outputs[0] if outputs else "ra_FragColor"
    # Each initialiser's call where its declaration was compiled in (#if branches)
    calls = [
        f"#ifdef {one.upper()}_DEFINED\n    {one}();\n#endif\n" for one in initialisers
    ]
    pieces = [
        *(_param_blocks(parameters) if settings.parameters else []),
        "\n".join([*head, *declared_parameters]),
        "\n".join(prefix),
        "\n".join(declared),
        vertex_text,
        "\n".join(f"#undef {one}" for one in undefined),
        fragment_text,
        "\n".join(suffix),
        (
            "vec4 hook()\n{\n    ra_inputs();\n"
            + "".join(calls[:before_vertex])
            + "    ra_vertex();\n"
            + "".join(calls[before_vertex:])
            + "    ra_fragment();\n"
            + (
                # A normalised framebuffer holds 0..1; a NaN is stored as 0 here
                f"    bvec4 bad = isnan({result});\n"
                f"    vec4 stored = mix(clamp({result}, 0.0, 1.0), vec4(0.0), bad);\n"
                if settings.clamp
                else f"    vec4 stored = {result};\n"
            )
            # RetroArch shows the colour of the last pass whatever its alpha;
            # libplacebo multiplies the picture's colour by it
            + ("    stored.a = 1.0;\n" if settings.opaque else "")
            + "    return stored;\n}\n"
        ),
    ]
    return re.sub(r"\n[ \t]*(?:\n[ \t]*)+\n", "\n\n", "\n".join(pieces))


def convert(text: str, name: str) -> str:
    """The mpv user shader text of a RetroArch single-file shader: one pass on MAIN,
    sized to the output, every lookup of the picture taking its nearest texel, its
    colour stored as on the screen (0..1)."""
    # One file is a one-pass preset to RetroArch: Orig and PassPrev1 are its input,
    # and history frames are the picture itself here
    history = ("Prev", *(f"Prev{n}" for n in range(1, 7)))
    frames = dict.fromkeys(("Orig", "PassPrev1", *history), "HOOKED")
    # The same note a preset carries when it reads earlier frames
    reads_history = any(
        re.search(rf"\b{one}Texture\b", _without_comments(text)) for one in history
    )
    note = (
        f"{NOTE_PREFIX} {name}: it reads earlier frames, which are the picture itself"
        if reads_history
        else ""
    )
    settings = PassSettings(
        clamp=True, frames=frames, single=True, opaque=True, note=note
    )
    return convert_pass(text, name, settings)


def read_text(path: Path) -> str:
    """A shader file's text: UTF-8, or, when it is not, each byte a character (shaders'
    code is ASCII; some files' comments are in a single-byte encoding, such as the
    Latin-1 plus-minus sign of RetroArch's adaptive-sharpen). Line ends are "\\n", as
    a file read in text mode gives them."""
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_shader(path: Path) -> str:
    """The mpv user shader text of the RetroArch single-file shader at `path`. Raises
    RetroArchError, saying why, for a file that is not one (Slang shaders and presets
    are not read; `.glslp` presets are retroarch_presets')."""
    if path.suffix.lower() in SLANG_SUFFIXES:
        raise RetroArchError(slang_refusal(path.name))
    text = read_text(path)
    if not is_retroarch_shader(text):
        raise RetroArchError(
            f"{path.name} is neither an mpv user shader (it has no //!HOOK block) nor a"
            " RetroArch single-file GLSL shader (VERTEX and FRAGMENT parts)."
        )
    try:
        return convert(text, path.name)
    except RetroArchError as error:
        raise RetroArchError(
            f"The RetroArch shader {path.name} cannot run: {error}."
        ) from error


def pragma_parameters(text: str) -> dict[str, tuple[str, str, str, str]]:
    """The `#pragma parameter` lines of a RetroArch shader: each name's description,
    default, minimum and maximum, the first line of a name counting."""
    found: dict[str, tuple[str, str, str, str]] = {}
    for line in _without_comments(text.replace("\r\n", "\n")).split("\n"):
        match = _PARAMETER.match(line)
        if match:
            found.setdefault(
                match.group(1),
                (match.group(2), match.group(3), match.group(4), match.group(5)),
            )
    return found


def param_blocks(parameters: dict[str, tuple[str, str, str, str]]) -> list[str]:
    """The `//!PARAM` blocks of parameters (as pragma_parameters gives them)."""
    return _param_blocks(parameters)


# RetroArch's Slang shaders and presets, which are not read.
SLANG_SUFFIXES = (".slang", ".slangp")


def slang_refusal(name: str) -> str:
    """The sentence that refuses a Slang file."""
    return (
        f"{name}: RetroArch's Slang format is not read; the same shader's .glsl or"
        " .glslp version from RetroArch's GLSL shader collection loads where one exists."
    )


def _statements(lines: Sequence[str]) -> list[list[str]]:
    """The lines grouped into top-level statements: a group runs until the braces close
    and the line ends; a preprocessor line or a line inside a function is a group of
    its own, so only whole declarations and definitions are compared."""
    groups: list[list[str]] = []
    current: list[str] = []
    depth = 0
    directive = False  # inside a preprocessor line continued with a backslash
    for line in lines:
        in_directive = directive or line.lstrip().startswith("#")
        directive = in_directive and line.rstrip().endswith("\\")
        if depth == 0 and not current and in_directive:
            groups.append([line])
            continue
        current.append(line)
        if not in_directive:
            # A macro's braces are not the code's (a #define of a block)
            depth += line.count("{") - line.count("}")
        stripped = line.strip()
        if depth == 0 and (not stripped or stripped.endswith((";", "}"))):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def _normalised(lines: Sequence[str]) -> str:
    """A statement's text with its spacing made uniform."""
    return " ".join(" ".join(lines).split())


def _is_declaration(lines: Sequence[str]) -> bool:
    """Whether a statement (of _statements) is a declaration or struct ending in `;`
    with no preprocessor line inside, which may be dropped whole."""
    return lines[-1].strip().endswith(";") and not any(
        line.lstrip().startswith("#") for line in lines
    )


def _joined_declarations(
    lines: Sequence[str], macros: dict[str, set[str]]
) -> list[str]:
    """The lines with each in, out, uniform, attribute or varying declaration that runs
    over several lines (a list of names) joined into one; the lines it took are left
    empty, so that the line count stays."""
    result: list[str] = []
    pending: list[str] = []
    for line in lines:
        if pending:
            pending.append(line.strip())
            if ";" in line:
                result.append(" ".join(pending))
                result.extend([""] * (len(pending) - 1))
                pending = []
            continue
        word = line.split(maxsplit=1)[0] if line.strip() else ""
        starts = word in _QUALIFIERS or word in macros
        if starts and ";" not in line and "{" not in line and "(" not in line:
            pending = [line.rstrip()]
            continue
        result.append(line)
    result.extend(pending)
    return result


# A global declaration with a value: indent, qualifiers, type, name, array size, value
_INITIALISED = re.compile(
    r"^(\s*)((?:\w+\s+)*?)(\w+)\s+(\w+)(\s*\[[^\]]*\])?\s*=\s*(.+);\s*$", re.S
)


def _deferred(
    lines: Sequence[str], inputs: set[str], initialisers: list[str]
) -> list[str]:
    """The lines with each global declaration whose value reads an input split into
    the declaration and a function that sets it, where it stood (so that the macros
    in force there apply); the functions' names are added to `initialisers`, in
    order, for hook() to call once the inputs are set. A value reads an input also
    through a macro (#define SourceSize vec4(TextureSize, ...)) or a global set so:
    their names are added to `inputs`. A constant that reads one (const float
    half = PARAM / 2.0;, a parameter being a variable) loses its `const`; an array
    (float domain[13] = float[13](... sigma ...);) is set whole."""
    result: list[str] = []
    for one in _statements(lines):
        text = " ".join(line.strip() for line in one)
        define = _DEFINE.match(text)
        if define and set(re.findall(r"\w+", define.group(2) or "")) & inputs:
            inputs.add(define.group(1))
        match = _INITIALISED.match(text) if _is_declaration(one) else None
        if (
            match is None
            or "uniform" in match.group(2).split()
            or match.group(3) in ("return", "else")
            or not set(re.findall(r"\w+", match.group(6))) & inputs
        ):
            result.extend(one)
            continue
        _, qualifiers, kind, name, size, value = match.groups()
        qualifiers = re.sub(r"\bconst\s+", "", qualifiers)
        inputs.add(name)
        # Numbered: a name may be declared in several #if branches and both parts
        function = f"ra_initialise_{len(initialisers)}_{name}"
        initialisers.append(function)
        result.append(
            f"{qualifiers}{kind} {name}{size or ''};\n#define {function.upper()}_DEFINED\n"
            f"void {function}()\n{{\n    {name} = {value};\n}}"
        )
        result.extend([""] * (len(one) - 1))
    return result


def _global_names(lines: Sequence[str]) -> set[str]:
    """The names the part's top-level declarations declare (not structs, functions or
    preprocessor lines)."""
    names: set[str] = set()
    for one in _statements(lines):
        if not _is_declaration(one):
            continue
        text = " ".join(line.strip() for line in one).rstrip().rstrip(";")
        if "struct" in text.split() or "(" in text.split("=")[0]:
            continue
        # The declarators, split at the commas outside brackets; the first one's name
        # is the last word before its value or size (after the qualifiers and type),
        # each further one's its first word
        pieces: list[str] = []
        depth = 0
        piece = ""
        for char in text + ",":
            if char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            if char == "," and depth == 0:
                pieces.append(piece)
                piece = ""
            else:
                piece += char
        head = re.findall(r"\w+", re.split(r"[=\[]", pieces[0])[0])
        if len(head) >= 2:
            names.add(head[-1])
        for rest in pieces[1:]:
            name = re.match(r"\s*(\w+)", rest)
            if name:
                names.add(name.group(1))
    return names
