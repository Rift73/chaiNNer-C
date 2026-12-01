from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
from sanic.log import logger

from api import NodeContext
from nodes.groups import Condition, if_enum_group, if_group, optional_list_group
from nodes.impl.colour_info import Matrix
from nodes.impl.ffmpeg import FFMpegEnv
from nodes.impl.ffmpeg_shaders import (
    ShaderError as FFmpegShaderError,
)
from nodes.impl.ffmpeg_shaders import (
    ShaderSequence,
    ShaderSession,
    SourceForm,
    YuvColour,
    apply_shader,
    automatic_source_form,
    check_source_form,
)
from nodes.impl.mpv_shaders import (
    ALPHA_STAGES,
    Pass,
    ShaderError,
    read_shaders,
    required_automatic_size,
    shader_passes,
    shader_paths,
    shader_size,
)
from nodes.impl.retroarch_presets import notes
from nodes.impl.retroarch_shaders import DESC_PREFIX
from nodes.impl.tensorrt.cache import SharedCache
from nodes.properties.inputs import (
    EnumInput,
    FileInput,
    ImageInput,
    NumberInput,
    TextInput,
)
from nodes.properties.outputs import ImageOutput
from nodes.utils.utils import get_h_w_c

from ...settings import VULKAN_DEVICE
from .. import miscellaneous_group

SHADER_FILE_TYPES = [".glsl", ".hook", ".glslp"]


class ShaderSize(Enum):
    AUTOMATIC = "Automatic"
    X1 = "1x"
    X2 = "2x"
    X3 = "3x"
    X4 = "4x"
    CUSTOM = "Custom"


class ShaderSource(Enum):
    AUTOMATIC = "automatic"
    RGB = "rgb"
    YUV444 = "yuv444"
    YUV420 = "yuv420"


class ShaderMatrix(Enum):
    AUTOMATIC = "auto"
    BT709 = "bt709"
    BT601 = "smpte170m"
    BT2020 = "bt2020nc"


_FORMS = {
    ShaderSource.RGB: SourceForm.RGB,
    ShaderSource.YUV444: SourceForm.YUV444,
    ShaderSource.YUV420: SourceForm.YUV420,
}

# Each node's running shader session in a sequence, freed when the node leaves the chain
# (release_node), at the chain's end, on Stop and on an error.
_sequences: SharedCache[ShaderSequence] = SharedCache(ShaderSequence.kill)


class _Sequence:
    """A loop run's key into _sequences (the iteration's state)."""


def _source_form(
    passes: list[Pass], choice: ShaderSource, alpha: bool, first: bool
) -> SourceForm:
    """The source form; on the first frame, says which passes never run on it."""
    if choice is ShaderSource.AUTOMATIC:
        form = automatic_source_form(passes, alpha)
    else:
        form = _FORMS[choice]
    skipped = check_source_form(passes, form, alpha)
    if skipped and first:
        logger.warning(
            "GLSL Shader: %d of the shader's %d passes never run on this picture, as"
            " in mpv when their stages are not created: %s",
            len(skipped),
            len(passes),
            "; ".join(
                f"{one.desc} (hooks {', '.join(sorted(one.hooked))})" for one in skipped
            ),
        )
    return form


def _retroarch_failure(message: str) -> str:
    """A failure of a converted RetroArch shader, with a sentence saying what kind of
    failure it is before libplacebo's own words."""
    if "Failed to parse user shader" in message:
        kind = (
            "libplacebo could not read the converted RetroArch shader (a directive or"
            " value it does not accept)."
        )
    elif "error:" in message:
        kind = (
            "The converted RetroArch shader does not compile as the Vulkan GLSL"
            " libplacebo uses: it holds a construct the conversion does not translate."
        )
    else:
        kind = "The converted RetroArch shader did not run."
    return f"{kind}\n{message}"


def _output_size(
    text: str,
    size: ShaderSize,
    picture: tuple[int, int],
    width: int,
    height: int,
    form: SourceForm,
) -> tuple[int, int]:
    chosen = shader_size(size.value, picture, width, height)
    if chosen is not None:
        return chosen
    sub = 1 if form is SourceForm.YUV420 else 0
    return required_automatic_size(text, picture[0], picture[1], sub, sub)


@miscellaneous_group.register(
    schema_id="chainner:image:glsl_shader",
    name="GLSL Shader",
    description=[
        (
            "Runs mpv GLSL user shaders (the `//!HOOK` format of FSRCNNX, RAVU, Anime4K,"
            " SSimSuperRes and the like) on the image, on a graphics card with a Vulkan"
            " driver, through the libplacebo filter of the FFmpeg chaiNNer downloads for"
            " its video nodes."
        ),
        (
            "RetroArch's single-file GLSL shaders (a `.glsl` file with VERTEX and"
            " FRAGMENT parts, such as xBRZ) load too: each runs as one pass that reads"
            " the picture's nearest pixel, as RetroArch does without bilinear"
            " filtering, and its `#pragma parameter` lines are options. They size"
            " themselves to the output: choose a factor or Custom."
        ),
        (
            "RetroArch's GLSL presets (`.glslp`) load too: their passes run in order with"
            " the preset's sizes, filters, wrap modes, lookup textures and parameter"
            " values; outside the picture a single file repeats its edge, a preset"
            " follows its wrap modes (black by default, as in RetroArch). Automatic gives"
            " a preset the picture's own shape at the larger of the factors its passes"
            " reach from the picture across and down; a preset sized only by the output,"
            " or one that reaches no more than the picture's size before an"
            " output-sized pass, needs a factor or Custom. Earlier frames"
            " (history) are the picture itself and mipmaps are not made: the node warns"
            " so when a preset uses them. RetroArch's Slang format (`.slang`, `.slangp`)"
            " is not read: its GLSL collection's version of a shader loads instead."
        ),
        (
            "A shader pack such as Anime4K's modes is several files: give them in order"
            " (Shader, then Shader 2 and on); they run as one pipeline, as in mpv's shader"
            " list."
        ),
        (
            "In a video (Load Video and the like), each frame's result is computed when the"
            " next frame has been read ahead: libplacebo gives a frame only once the next"
            " has arrived. Shaders that use the frame counter count the video's frames."
        ),
        (
            "Not possible: passes hooked on the XYZ stage, which exists only for XYZ"
            " pictures; a shader with them is refused."
        ),
    ],
    icon="MdGradient",
    inputs=[
        ImageInput(channels=[1, 3, 4]),
        FileInput("Shader", "bin", SHADER_FILE_TYPES).with_docs(
            "The mpv user shader file (`.glsl` or `.hook`, with `//!HOOK` blocks), or a"
            " RetroArch single-file GLSL shader (`.glsl` with VERTEX and FRAGMENT parts,"
            " such as xBRZ), which runs with nearest sampling at the size chosen, or a"
            " RetroArch GLSL preset (`.glslp`)."
        ),
        # Only the next empty one is shown
        optional_list_group(
            *(
                FileInput(f"Shader {i}", "bin", SHADER_FILE_TYPES)
                .make_optional()
                .with_docs(
                    "A further shader file, run after"
                    f" {'Shader' if i == 2 else f'Shader {i - 1}'} in the same pipeline."
                )
                for i in range(2, 9)
            ),
        ),
        TextInput("Shader Options", default="", allow_empty_string=True)
        .with_docs(
            "Values for the shaders' `//!PARAM` options, as in mpv's glsl-shader-opts:"
            " `name=value` pairs separated by commas; an enum option takes one of its"
            " names. A name no shader has, or a value of the wrong type or outside the"
            " option's range, stops the run. Example: `strength=0.5`",
            hint=True,
        )
        .with_id(9),
        EnumInput(
            ShaderSize,
            "Size",
            default=ShaderSize.AUTOMATIC,
            option_labels={s: s.value for s in ShaderSize},
        )
        .with_docs(
            "Automatic reads the size from the shaders: a 2x upscaler gives 2x, a"
            " sharpener keeps the size; it stops with a message when a shader sizes"
            " itself from the output (FSR, NVScaler, RAVU zoom: choose a factor). 1x to"
            " 4x multiply the input size, and the shaders' conditions see that size;"
            " Custom uses Width and Height (smaller than the input for a downscaler"
            " such as SSimDownscaler).",
            hint=True,
        )
        .with_id(10),
        if_enum_group(10, ShaderSize.CUSTOM)(
            NumberInput("Width", min=1, default=1920, unit="px").with_id(11),
            NumberInput("Height", min=1, default=1080, unit="px").with_id(12),
        ),
        EnumInput(
            ShaderSource,
            "Source Form",
            default=ShaderSource.AUTOMATIC,
            option_labels={
                ShaderSource.AUTOMATIC: "Automatic",
                ShaderSource.RGB: "RGB",
                ShaderSource.YUV444: "YUV 4:4:4",
                ShaderSource.YUV420: "YUV 4:2:0",
            },
        )
        .with_docs(
            "The form of the picture the shaders see, which decides the stages they can"
            " hook: RGB exists only for RGB, LUMA and CHROMA only for YUV.",
            "Automatic picks the form on which the most of the shaders' passes run, RGB"
            " when it runs as many (shaders that hook LUMA and RGB as alternatives):"
            " passes on LUMA or CHROMA give YUV (4:2:0 when only CHROMA is hooked, so"
            " that a chroma upscaler such as KrigBilateral has smaller colour planes to"
            " upscale, else 4:4:4). A form on which no pass runs, or a pass reads a"
            " stage the form lacks, is refused; passes that do not run on the chosen"
            " form are named in the log.",
            "Shaders that process YUV values through the MAIN or NATIVE stage (such as"
            " ArtCNN's YCbCr models) say so nowhere in their text: choose YUV 4:4:4 for"
            " them by hand.",
            "The image is converted to YUV and back by FFmpeg (16 bits); the result is"
            " always the image's kind: gray in gives gray out, and alpha is resized and"
            " kept, never shaded, unless a shader works on it (the ALPHA and"
            " ALPHA_SCALED stages).",
            hint=True,
        )
        .with_id(13),
        if_group(
            Condition.enum(13, ShaderSource.YUV444)
            | Condition.enum(13, ShaderSource.YUV420)
            | Condition.enum(13, ShaderSource.AUTOMATIC)
        )(
            EnumInput(
                ShaderMatrix,
                "Matrix",
                default=ShaderMatrix.AUTOMATIC,
                option_labels={
                    ShaderMatrix.AUTOMATIC: "Automatic",
                    ShaderMatrix.BT709: "BT.709",
                    ShaderMatrix.BT601: "BT.601",
                    ShaderMatrix.BT2020: "BT.2020",
                },
            )
            .with_docs(
                "The matrix of the YUV conversion (limited range). Automatic is the"
                " program's rule for untagged video: BT.709 from 1280 wide or more than"
                " 576 lines, else BT.601.",
                hint=True,
            )
            .with_id(14),
        ),
    ],
    outputs=[
        ImageOutput(
            image_type="""
                let i = Input0;
                match Input10 {
                    ShaderSize::Automatic => Image { channels: i.channels },
                    ShaderSize::X1 => Image { width: i.width, height: i.height, channels: i.channels },
                    ShaderSize::X2 => Image { width: i.width * 2, height: i.height * 2, channels: i.channels },
                    ShaderSize::X3 => Image { width: i.width * 3, height: i.height * 3, channels: i.channels },
                    ShaderSize::X4 => Image { width: i.width * 4, height: i.height * 4, channels: i.channels },
                    ShaderSize::Custom => Image { width: Input11, height: Input12, channels: i.channels },
                }
            """,
            assume_normalized=True,
        )
    ],
    node_context=True,
    # The next frame, which the session needs to give this one's result
    temporal_context=(0, 1),
)
def glsl_shader_node(
    context: NodeContext,
    img: np.ndarray,
    shader: Path,
    shader_2: Path | None,
    shader_3: Path | None,
    shader_4: Path | None,
    shader_5: Path | None,
    shader_6: Path | None,
    shader_7: Path | None,
    shader_8: Path | None,
    options: str,
    size: ShaderSize,
    width: int,
    height: int,
    source: ShaderSource,
    matrix: ShaderMatrix,
) -> np.ndarray:
    files = (
        shader,
        shader_2,
        shader_3,
        shader_4,
        shader_5,
        shader_6,
        shader_7,
        shader_8,
    )
    text = read_shaders(shader_paths(*(str(f) if f else None for f in files)), options)
    h, w, c = get_h_w_c(img)
    passes = shader_passes(text)
    # Alpha goes through the shader only for a shader that works on it.
    alpha = c == 4 and any((one.hooked | one.reads) & ALPHA_STAGES for one in passes)
    view = context.iteration
    if view is None or view.index == 0:
        # A RetroArch preset's approximations, shown to the user once per run
        for note in notes(text):
            context.warn(note)
    try:
        form = _source_form(passes, source, alpha, view is None or view.index == 0)
    except ValueError as error:
        raise ShaderError(str(error)) from error
    out_size = _output_size(text, size, (w, h), width, height, form)
    colour = YuvColour(Matrix(matrix.value))
    device = context.settings.get_int(VULKAN_DEVICE, 0, parse_str=True)
    ffmpeg = FFMpegEnv.get_integrated(context.storage_dir).ffmpeg

    def start() -> ShaderSession:
        return ShaderSession(
            ffmpeg, text, (w, h), out_size, form, colour, device, context, alpha
        )

    try:
        if view is None or view.lookahead(0) < 1:
            if view is not None and view.index == 0:
                logger.info(
                    "GLSL Shader cannot read the next frame ahead here: each frame runs"
                    " in its own FFmpeg, and the shaders' frame counter does not count."
                )
            return apply_shader(
                ffmpeg, img, text, out_size, form, colour, device, context, alpha
            )
        key = view.state
        if not isinstance(key, _Sequence):
            key = view.state = _Sequence()
        context.add_cleanup(lambda: _sequences.release_node(context.node_id))
        ahead = view.peek(0, 1)
        if not isinstance(ahead, np.ndarray) or ahead.shape != img.shape:
            ahead = None
        with _sequences.use(
            key, context.node_id, lambda: ShaderSequence(start)
        ) as frames:
            return frames.result(view.index, img, ahead)
    except FFmpegShaderError as error:
        if any(one.desc.startswith(DESC_PREFIX) for one in passes):
            raise FFmpegShaderError(_retroarch_failure(str(error))) from error
        raise
