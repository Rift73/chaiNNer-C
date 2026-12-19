from __future__ import annotations

import ctypes
import re
import sys
from pathlib import Path
from typing import Literal, Union

import navi
from api import BaseInput

from ...impl.image_formats import get_available_image_formats
from .generic_inputs import TextInput
from .label import LabelStyle

FileInputKind = Union[
    Literal["bin"],
    Literal["image"],
    Literal["migraphx"],
    Literal["onnx"],
    Literal["param"],
    Literal["pt"],
    Literal["pth"],
    Literal["tensorrt"],
    Literal["video"],
]


def _long_path(path: Path) -> Path:
    """The path with its 8.3 short names (SOMETH~4.SAF) replaced by the real ones, which
    an extension check needs. Links, junctions and substituted drives stay as they are."""
    if sys.platform != "win32":
        return path
    if "~" not in str(path) or not path.exists():
        return path
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetLongPathNameW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_uint32,
    ]
    kernel32.GetLongPathNameW.restype = ctypes.c_uint32
    size = kernel32.GetLongPathNameW(str(path), None, 0)
    buffer = ctypes.create_unicode_buffer(size)
    if size == 0 or kernel32.GetLongPathNameW(str(path), buffer, size) == 0:
        # Keep the path as given, so the node reports its own error as before.
        return path
    return Path(buffer.value)


class FileInput(BaseInput):
    """Input for submitting a local file"""

    def __init__(
        self,
        label: str,
        file_kind: FileInputKind,
        filetypes: list[str],
        has_handle: bool = False,
        primary_input: bool = False,
    ):
        super().__init__(
            navi.named("File", {"kind": navi.literal(file_kind)}),
            label,
            kind="file",
            has_handle=has_handle,
        )
        self.filetypes = filetypes
        self.file_kind = file_kind
        self.primary_input = primary_input

        self.input_adapt = """
            match Input {
                string as path => File { path },
                _ => never
            }
        """

        self.associated_type = Path

    def to_dict(self):
        return {
            **super().to_dict(),
            "filetypes": self.filetypes,
            "fileKind": self.file_kind,
            "primaryInput": self.primary_input,
        }

    def enforce(self, value: object) -> Path:
        if isinstance(value, str):
            value = Path(value)
        assert isinstance(value, Path), (
            f"The input {self.label} takes a file, not a {type(value).__name__}."
        )
        value = _long_path(value)
        assert value.exists(), f"File {value} does not exist"
        assert value.is_file(), f"The path {value} is not a file"
        return value


def ImageFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local image file"""
    return FileInput(
        label="Image File",
        file_kind="image",
        filetypes=get_available_image_formats(),
        has_handle=False,
        primary_input=primary_input,
    )


def VideoFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local video file"""
    return FileInput(
        label="Video File",
        file_kind="video",
        filetypes=[
            ".mp4",
            ".h264",
            ".hevc",
            ".webm",
            ".avi",
            ".gif",
            ".mov",
            ".mkv",
            ".flv",
            ".m4v",
            ".avs",
        ],
        has_handle=False,
        primary_input=primary_input,
    )


def PthFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local .pth file"""
    return FileInput(
        label="Model",
        file_kind="pth",
        filetypes=[".pt", ".pth", ".ckpt", ".safetensors"],
        primary_input=primary_input,
    ).with_docs(
        "Supports PyTorch state dict (.pth, .pt), Checkpoint (.ckpt) and SafeTensors (.safetensors) files. Of a TorchScript file (any of the PyTorch extensions) only the weights are read: its code is not run.",
        "PyTorch files are read with a restricted unpickler that builds only tensors and plain values; SafeTensors files hold no code at all.",
    )


class DirectoryInput(BaseInput[Path]):
    """Input for submitting a local directory"""

    def __init__(
        self,
        label: str = "Directory",
        has_handle: bool = True,
        must_exist: bool = True,
        label_style: LabelStyle = "default",
        full_path: bool = False,
    ):
        """full_path: a folder the node writes into. A partial path ("out", ".") is refused: it would be taken from
        the backend worker's current folder, the program's own runtime folder."""
        super().__init__("Directory", label, kind="directory", has_handle=has_handle)

        self.input_adapt = """
            match Input {
                string as path => Directory { path },
                _ => never
            }
        """

        self.must_exist: bool = must_exist
        self.full_path: bool = full_path
        self.label_style: LabelStyle = label_style

        self.associated_type = Path

    def to_dict(self):
        return {
            **super().to_dict(),
            "labelStyle": self.label_style,
        }

    def enforce(self, value: object) -> Path:
        typed = value
        if isinstance(value, str):
            value = Path(value)
        assert isinstance(value, Path), (
            f"The input {self.label} takes a folder, not a {type(value).__name__}."
        )

        # Path.is_absolute: on Windows a drive and a root ("\out" and "C:out" are partial in every Python version).
        if self.full_path and not value.is_absolute():
            raise ValueError(
                f'The folder "{typed}" of the input {self.label} is not a full path.'
            )

        if self.must_exist:
            assert value.exists(), f"Directory {value} does not exist"

        return value


def BinFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local .bin file"""
    return FileInput(
        label="NCNN Bin File",
        file_kind="bin",
        filetypes=[".bin"],
        primary_input=primary_input,
    )


def ParamFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local .param file"""
    return FileInput(
        label="NCNN Param File",
        file_kind="param",
        filetypes=[".param"],
        primary_input=primary_input,
    )


def OnnxFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local .onnx file"""
    return FileInput(
        label="ONNX Model File",
        file_kind="onnx",
        filetypes=[".onnx"],
        primary_input=primary_input,
    )


def TensorRTFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local TensorRT engine file"""
    return FileInput(
        label="TensorRT Engine File",
        file_kind="tensorrt",
        filetypes=[".engine", ".trt", ".plan"],
        primary_input=primary_input,
    ).with_docs(
        "TensorRT engine files (.engine, .trt, .plan) are pre-built for a specific GPU architecture.",
        "Engines built on one GPU may not work on a different GPU architecture.",
    )


def MIGraphXFileInput(primary_input: bool = False) -> FileInput:
    """Input for submitting a local MIGraphX program file"""
    return FileInput(
        label="MIGraphX Program File",
        file_kind="migraphx",
        filetypes=[".mxr"],
        primary_input=primary_input,
    ).with_docs(
        "MIGraphX program files (.mxr) from Save Program are compiled for one GPU target"
        " (gfx) and MIGraphX version; another GPU target needs a program built for it.",
    )


_INVALID_PATH_CHARS = re.compile(r'[<>:"|?*\x00-\x1F]')


def _is_abs_path(path: str) -> bool:
    return path.startswith(("/", "\\")) or Path(path).is_absolute()


class RelativePathInput(TextInput):
    def __init__(
        self,
        label: str,
        has_handle: bool = True,
        placeholder: str | None = None,
        allow_numbers: bool = True,
        default: str | None = None,
        label_style: LabelStyle = "default",
    ):
        super().__init__(
            label,
            has_handle=has_handle,
            min_length=1,
            max_length=None,
            placeholder=placeholder,
            multiline=False,
            allow_numbers=allow_numbers,
            default=default,
            label_style=label_style,
            allow_empty_string=False,
            invalid_pattern=_INVALID_PATH_CHARS.pattern,
        )

    def enforce(self, value: object) -> str:
        value = super().enforce(value)

        if _is_abs_path(value):
            raise ValueError(f"Absolute paths are not allowed for input {self.label}.")

        invalid = _INVALID_PATH_CHARS.search(value)
        if invalid is not None:
            raise ValueError(f"Invalid character '{invalid.group()}' in {self.label}.")

        return value
