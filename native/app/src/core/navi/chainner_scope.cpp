#include "core/navi/chainner_scope.hpp"

#include "core/navi/chainner_builtin.hpp"

#include <utility>

namespace cn::app::navi {
namespace {

constexpr std::string_view declarations = R"navi(
struct null;

struct Sequence { length: uint }

struct Error { message: string }
def error(message: invStrSet("")): Error {
    Error { message }
}

struct Seed;
struct Directory { path: string }
struct File {
    kind: string,
    path: string,
}
struct Audio;
struct Image {
    width: int(1..),
    height: int(1..),
    channels: int(1..),
}
struct Color { channels: int(1..) }
struct Video;
struct VideoClip {
    width: uint,
    height: uint,
    fps: number,
    fieldOrder: string,
}
struct VSFilter;

struct PyTorchScript;
struct PyTorchModel {
    scale: int(1..),
    inputChannels: int(1..),
    outputChannels: int(1..),
    arch: string,
    size: string,
    subType: string,
    tiling: ModelTiling,
}
enum ModelTiling { Supported, Discouraged, Internal }

struct NcnnNetwork {
    scale: int(1..),
    inputChannels: int(1..),
    outputChannels: int(1..),
    nf: int(1..),
    fp: string,
}

struct OnnxModel {
    arch: string,
    subType: string,
    scaleHeight: int(1..),
    scaleWidth: int(1..),
    inputChannels: int(1..),
    outputChannels: int(1..),
}
let OnnxRemBgModel = OnnxModel { subType: "RemBg" };
let OnnxGenericModel = OnnxModel { subType: "Generic" };

struct TensorRTEngine {
    scale: int(1..),
    inputChannels: int(1..),
    outputChannels: int(1..),
    precision: string,
    minHeight: int(1..) | null,
    minWidth: int(1..) | null,
    optHeight: int(1..) | null,
    optWidth: int(1..) | null,
    maxHeight: int(1..) | null,
    maxWidth: int(1..) | null,
}

enum TrtPrecision { fp32, fp16 }
enum TrtShapeMode { fixed, dynamic }
struct MIGraphXProgram {
    scale: int(1..),
    inputChannels: int(1..),
    outputChannels: int(1..),
    precision: string,
    height: int(1..),
    width: int(1..),
}

def pytorchToOnnx(model: PyTorchModel): OnnxModel {
    OnnxModel {
        scaleHeight: model.scale,
        scaleWidth: model.scale,
        inputChannels: model.inputChannels,
        outputChannels: model.outputChannels,
    }
}
def onnxToNcnn(model: OnnxModel): NcnnNetwork {
    NcnnNetwork {
        scale: model.scaleWidth & model.scaleHeight,
        inputChannels: model.inputChannels,
        outputChannels: model.outputChannels,
    }
}

struct ColorSpace { channels: 1 | 3 | 4, supportsAlpha: bool }
struct DdsFormat;
struct DdsMipMaps;
struct RotateInterpolationMode;
struct TileSize;
struct AudioStream;
struct ColourInfo;
struct ImageMetadata;

enum FpMode { fp32, fp16 }

def FpMode::toString(mode: FpMode) {
    match mode {
        FpMode::fp32 => "fp32",
        FpMode::fp16 => "fp16",
    }
}

def convenientUpscale(model: PyTorchModel | NcnnNetwork | MIGraphXProgram, image: Image) {
    Image {
        width: model.scale * image.width,
        height: model.scale * image.height,
        channels: if model.inputChannels == model.outputChannels {
            image.channels
        } else {
            model.outputChannels
        }
    }
}
def convenientUpscaleOnnx(model: OnnxModel, image: Image) {
    Image {
        width: model.scaleWidth * image.width,
        height: model.scaleHeight * image.height,
        channels: if model.inputChannels == model.outputChannels {
            image.channels
        } else {
            model.outputChannels
        }
    }
}
def convenientUpscaleTrt(engine: TensorRTEngine, image: Image) {
    Image {
        width: engine.scale * image.width,
        height: engine.scale * image.height,
        channels: if engine.inputChannels == engine.outputChannels {
            image.channels
        } else {
            engine.outputChannels
        }
    }
}

struct SplitFilePath {
    dir: Directory,
    basename: string,
    ext: string,
}

intrinsic def formatPattern(pattern: string, ...args: string | null): string | Error;
intrinsic def regexReplace(text: string, regex: string, replacement: string, count: uint | inf): string | Error;
intrinsic def regexFind(text: string, regex: string, pattern: string): string | Error;
intrinsic def padStart(text: string, width: uint, padding: string): string;
intrinsic def padEnd(text: string, width: uint, padding: string): string;
intrinsic def padCenter(text: string, width: uint, padding: string): string;
intrinsic def parseInt(text: string, base: int(2..36)): int;
intrinsic def splitFilePath(path: string): SplitFilePath;
intrinsic def parseColorJson(json: string): Color;
intrinsic def getParentDirectory(path: string, times: uint): string;
intrinsic def goIntoDirectory(basePath: string, path: string): string | Error;
)navi";

} // namespace

ScopePtr chainner_scope(ScopePtr parent) {
    static const auto definitions = parse_definitions(declarations);
    ScopeBuilder scope("Chainner scope", parent ? std::move(parent) : global_scope());
    for (const auto& definition : definitions) {
        if (const auto* declaration = std::get_if<IntrinsicDeclaration>(&definition)) {
            scope.add_intrinsic(definition, chainner_intrinsic(declaration->name));
        } else {
            scope.add(definition);
        }
    }
    return std::move(scope).finish();
}

} // namespace cn::app::navi
