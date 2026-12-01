"""mpv GLSL user shaders (the `//!HOOK` format) in a VapourSynth script, through the placebo
plugin's Shader: Any Function's placebo.Shader and the scale node's PlaceboShader both
come here.

The plugin takes 16-bit YUV only and returns 16-bit YUV 4:4:4, so a clip goes in as
16-bit YUV of its own subsampling (RGB as BT.709 full-range 4:4:4, gray with neutral
chroma) and comes back in its own colour family: RGB in the input's RGB format, gray in
the input's gray format, YUV as 4:4:4 (16-bit, or 32-bit float for a float input),
because a shader that scales chroma gives it at full size. The plugin's matrix, transfer
and chroma location come from the clip's first frame's tags; an untagged YUV clip counts
as BT.709, as save_frame reads one.

Several files run as one pipeline: their texts are joined in order. A `//!PARAM` block's
default can be replaced (mpv's glsl-shader-opts form, `name=value,name=value`). The
output size can follow the shader (Automatic): the WIDTH and HEIGHT of the passes that
replace a picture stage, in order. A shader that does not compile, a pass the renderer
disables, and a machine without a Vulkan device each fail the run with what libplacebo
said: a child process renders one small frame with the shader first, once per shader
text and process."""

from __future__ import annotations

import functools
import hashlib
import importlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from ...mpv_shaders import (
    COMMON_STAGES,
    YUV_STAGES,
    ShaderError,
    check_passes,
    read_shaders,
    required_automatic_size,
    shader_passes,
    shader_paths,
    shader_size,
)
from ...retroarch_presets import notes

# libplacebo's pl_color_system for VapourSynth's _Matrix (H.273), as libplacebo's
# pl_system_from_av maps FFmpeg's codes. Only the members whose numbers are the same in
# the libplacebo the plugin documents (its README's colorspace.h) and in later ones
# (BT.601 1, BT.709 2, SMPTE 240M 3, BT.2020 NCL 4, BT.2020 CL 5); other matrices are
# refused rather than passed under a number that may mean another one.
PL_MATRIX = {1: 2, 5: 1, 6: 1, 7: 3, 9: 4, 10: 5}
# libplacebo's pl_color_transfer for VapourSynth's _Transfer, as pl_transfer_from_av
# maps them (the camera curves BT.709, BT.601 and BT.2020 to the BT.1886 display curve),
# limited to the members numbered alike in every libplacebo (BT.1886 1, sRGB 2, linear
# 3). Another transfer (PQ, HLG, gamma, log) is refused while Linearize or Sigmoidize
# is on, the plugin arguments that use it; with both off it is not passed.
PL_TRANSFER = {1: 1, 6: 1, 14: 1, 15: 1, 13: 2, 8: 3}
_UNTAGGED_MATRIX = 1
# The lines of libplacebo's log that end a run: a shader that does not compile, a pass
# that is switched off, a device that cannot be made.
_FAILURES = (
    "Failed executing hook",
    "compile status 'error'",
    "Failed parsing shader",
    "Failed creating vulkan",
    "Failed initializing vulkan",
)
_checked: dict[str, str] = {}


def failure(log: str) -> str | None:
    """What libplacebo's log says went wrong (the compiler's messages first), or None."""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line).strip() for line in log.splitlines()]
    if not any(any(f in line for f in _FAILURES) for line in lines):
        return None
    if any("vulkan" in line.lower() and "Failed" in line for line in lines):
        return (
            "No Vulkan device: the placebo plugin's shaders need a graphics card with a"
            " Vulkan driver. libplacebo said: "
            + next(line for line in lines if "Failed" in line)
        )
    compiler = [line for line in lines if re.search(r"\berror\b", line)]
    shown = compiler or [line for line in lines if any(f in line for f in _FAILURES)]
    return "The shader did not run. libplacebo said:\n" + "\n".join(shown[:12])


# The run.

_CHECK = (
    "import sys\n"
    "import vapoursynth as vs\n"
    "text = open(sys.argv[1], encoding='utf-8').read()\n"
    "clip = vs.core.std.BlankClip(width=64, height=64, format=vs.YUV444P16, length=1)\n"
    "clip = clip.std.SetFrameProps(_Matrix=1)\n"
    "vs.core.placebo.Shader(clip, shader_s=text, width=128, height=128, log_level=3)"
    ".get_frame(0)\n"
)


def check(text: str) -> None:
    """Renders one small frame with the shader in a child process (the plugin crashes
    its process when no Vulkan device exists); raises ShaderError with what libplacebo
    said when it fails. Once per text and process."""
    key = hashlib.sha256(text.encode()).hexdigest()
    if key not in _checked:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "shader.glsl")
            path.write_text(text, encoding="utf-8")
            done = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _CHECK, str(path)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
        message = failure(done.stderr)
        if message is None and done.returncode != 0:
            tail = done.stderr.strip().splitlines()[-3:]
            message = (
                f"The shader check ended with code {done.returncode & 0xFFFFFFFF:#x}: "
                + " ".join(tail)
            )
        _checked[key] = message or ""
    if _checked[key]:
        raise ShaderError(_checked[key])


def _tags(clip: Any) -> dict[str, Any]:
    props = clip.get_frame(0).props
    return {k: props.get(k) for k in ("_Matrix", "_Transfer", "_ChromaLocation")}


def _transfer(tags: dict[str, Any], linear: bool) -> dict[str, Any]:
    """The plugin's transfer argument from the clip's _Transfer (untagged: BT.709)."""
    transfer = tags["_Transfer"]
    if transfer in (None, 2):
        transfer = 1
    if transfer in PL_TRANSFER:
        return {"trc": PL_TRANSFER[transfer]}
    if linear:
        raise ShaderError(
            f"The placebo plugin cannot be told this clip's transfer (_Transfer"
            f" {transfer}, such as PQ or HLG): switch Linearize and Sigmoidize off to"
            " run the shaders without linear light, or convert the clip to BT.709 first."
        )
    return {}


def plugin_input(clip: Any, linear: bool = True) -> tuple[Any, dict[str, Any]]:
    """The clip as the plugin takes it (16-bit YUV) and the plugin's colour arguments
    from its tags; `linear`: Linearize or Sigmoidize is on, so the transfer counts."""
    vs = importlib.import_module("vapoursynth")
    fmt = clip.format
    tags = _tags(clip)
    args: dict[str, Any] = {
        "matrix": PL_MATRIX[_UNTAGGED_MATRIX],
        **_transfer(tags, linear),
    }
    if fmt.color_family == vs.RGB:
        source = clip.resize.Point(
            format=vs.YUV444P16, matrix=_UNTAGGED_MATRIX, range=1
        )
        return source, args
    if fmt.color_family == vs.GRAY:
        luma = clip.resize.Point(format=vs.GRAY16)
        neutral = luma.std.BlankClip(color=1 << 15, keep=True)
        source = vs.core.std.ShufflePlanes([luma, neutral, neutral], [0, 0, 0], vs.YUV)
        return source.std.SetFrameProps(_Matrix=_UNTAGGED_MATRIX), args
    matrix = tags["_Matrix"]
    if matrix in (None, 2):
        matrix = _UNTAGGED_MATRIX
        clip = clip.std.SetFrameProps(_Matrix=matrix)
    if matrix not in PL_MATRIX:
        raise ShaderError(
            f"The placebo plugin cannot read this clip's matrix (_Matrix {matrix})."
        )
    args["matrix"] = PL_MATRIX[matrix]
    if tags["_ChromaLocation"] is not None:
        args["chroma_loc"] = int(tags["_ChromaLocation"]) + 1
    wanted = fmt.replace(sample_type=vs.INTEGER, bits_per_sample=16)
    return clip.resize.Point(format=wanted.id), args


def plugin_output(out: Any, fmt: Any) -> Any:
    """The plugin's YUV444P16 result in the colour family of the input format `fmt`."""
    vs = importlib.import_module("vapoursynth")
    if fmt.color_family == vs.RGB:
        back = out.resize.Point(format=fmt.id, matrix_in=_UNTAGGED_MATRIX, range_in=1)
        return back.std.SetFrameProps(_Matrix=0)
    if fmt.color_family == vs.GRAY:
        return out.std.ShufflePlanes(0, vs.GRAY).resize.Point(format=fmt.id)
    if fmt.sample_type == vs.FLOAT:
        return out.resize.Point(format=vs.YUV444PS)
    return out


def run(
    clip: Any,
    text: str,
    size: tuple[int, int] | None,
    plugin_args: dict[str, Any],
) -> Any:
    """`text` on `clip` at `size` (None: Automatic), in the clip's own colour family."""
    vs = importlib.import_module("vapoursynth")
    fmt = clip.format
    if size is None:
        size = required_automatic_size(
            text, clip.width, clip.height, fmt.subsampling_w, fmt.subsampling_h
        )
    # A RetroArch preset's approximations, in VapourSynth's log
    for note in notes(text):
        vs.core.log_message(vs.MESSAGE_TYPE_WARNING, f"GLSL Shader: {note}")
    # The plugin works on YUV without alpha: passes on RGB, ALPHA or XYZ never run.
    check_passes(shader_passes(text), COMMON_STAGES | YUV_STAGES)
    check(text)
    linear = bool(plugin_args.get("linearize", True)) or bool(
        plugin_args.get("sigmoidize", True)
    )
    source, args = plugin_input(clip, linear)
    out = vs.core.placebo.Shader(
        source, shader_s=text, width=size[0], height=size[1], **plugin_args, **args
    )
    return plugin_output(out, fmt)


def glsl_shader(
    clip: Any,
    shader: str | None = None,
    shader_2: str | None = None,
    shader_3: str | None = None,
    shader_4: str | None = None,
    shader_5: str | None = None,
    shader_6: str | None = None,
    shader_7: str | None = None,
    shader_8: str | None = None,
    options: str | None = None,
    size: Literal["Automatic", "1x", "2x", "3x", "4x", "Custom"] = "Automatic",
    width: int | None = None,
    height: int | None = None,
    filter: str = "ewa_lanczos",
    antiring: float = 0.0,
    linearize: bool = True,
    sigmoidize: bool = True,
) -> Any:
    """Any Function's placebo.Shader: the shader files, in order, as one pipeline."""
    text = read_shaders(
        shader_paths(
            shader, shader_2, shader_3, shader_4, shader_5, shader_6, shader_7, shader_8
        ),
        options or "",
    )
    return run(
        clip,
        text,
        shader_size(size, (clip.width, clip.height), width, height),
        {
            "filter": filter,
            "antiring": antiring,
            "linearize": linearize,
            "sigmoidize": sigmoidize,
        },
    )


@functools.cache
def placebo_shader_class() -> type:
    """vs-jetpack's PlaceboShader (the scale node's choice) on any clip, with several
    files, shader options, and the size from the shader when no width or height is
    given."""
    vsscale = importlib.import_module("vsscale")

    class PlaceboShader(vsscale.PlaceboShader):
        def __init__(
            self,
            shader: str | None = None,
            shader_2: str | None = None,
            shader_3: str | None = None,
            shader_4: str | None = None,
            options: str | None = None,
            **kwargs: Any,
        ) -> None:
            self.text = read_shaders(
                shader_paths(shader, shader_2, shader_3, shader_4), options or ""
            )
            super().__init__(shader or "", **kwargs)

        def scale(
            self,
            clip: Any,
            width: int | None = None,
            height: int | None = None,
            shift: tuple[float, float] = (0, 0),
            **kwargs: Any,
        ) -> Any:
            size = (
                None
                if width is None and height is None
                else (
                    width or clip.width,
                    height or clip.height,
                )
            )
            out = run(clip, self.text, size, {**self.kwargs, **kwargs})
            return self._finish_scale(out, clip, out.width, out.height, shift)

    return PlaceboShader
