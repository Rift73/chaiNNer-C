"""Extraction of a downloaded filter package into a folder: `.zip` with zipfile, `.7z`
and `.rar` with the system's own tool (Windows' tar.exe, bsdtar or 7z on Linux), so no
extractor is added. Nothing here imports VapourSynth or numpy."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# The longest one extraction may take (s); the largest catalog package took 29 s.
EXTRACT_TIMEOUT = 900
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_TOOL_TYPES = (".7z", ".rar")


class ArchiveError(RuntimeError):
    """A failed extraction. `code` is `extract_failed` (the tool or the archive failed,
    or a member lies outside the folder) or `unsupported` (no way to read this type here)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def find_tool() -> list[str] | None:
    """The command prefix that extracts .7z and .rar archives on this system, or None.
    Windows: System32's tar.exe through SystemRoot, so a `tar` on PATH is never used."""
    if sys.platform == "win32":
        tar = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
        return [str(tar), "-xf"] if tar.is_file() else None
    bsdtar = shutil.which("bsdtar")
    if bsdtar is not None:
        return [bsdtar, "-xf"]
    seven_zip = shutil.which("7z")
    if seven_zip is not None:
        return [seven_zip, "x", "-y"]
    return None


def _inside(root: Path, path: Path) -> bool:
    return path == root or root in path.parents


def _check_extracted(folder: Path) -> None:
    root = folder.resolve()
    for current, dirs, files in os.walk(folder):
        for name in (*dirs, *files):
            path = Path(current, name)
            if not _inside(root, path.resolve()):
                raise ArchiveError(
                    "extract_failed", f"The archive extracted {path} outside {folder}."
                )


def _extract_zip(archive: Path, folder: Path) -> None:
    root = folder.resolve()
    try:
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                target = (root / member.filename).resolve()
                if not _inside(root, target):
                    raise ArchiveError(
                        "extract_failed",
                        f"{archive.name}: the member {member.filename!r} lies outside"
                        " the target folder.",
                    )
            zf.extractall(root)
    except (zipfile.BadZipFile, OSError) as e:
        raise ArchiveError("extract_failed", f"{archive.name}: {e}") from e


def _extract_with_tool(archive: Path, folder: Path) -> None:
    tool = find_tool()
    if tool is None:
        raise ArchiveError(
            "unsupported",
            f"{archive.suffix} archives are unsupported on this system: no extractor"
            " was found.",
        )
    if Path(tool[0]).name.lower().startswith("7z"):
        command = [*tool, f"-o{folder}", str(archive)]
    else:
        command = [*tool, str(archive), "-C", str(folder)]
    try:
        done = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=EXTRACT_TIMEOUT,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as e:
        raise ArchiveError(
            "extract_failed",
            f"{archive.name}: extraction took longer than {EXTRACT_TIMEOUT} s.",
        ) from e
    except OSError as e:
        raise ArchiveError("extract_failed", f"{archive.name}: {e}") from e
    if done.returncode != 0:
        raise ArchiveError(
            "extract_failed",
            f"{archive.name}: {tool[0]} exited with {done.returncode}:"
            f" {done.stderr.strip()}",
        )
    _check_extracted(folder)


def extract(archive: Path, folder: Path) -> None:
    """Extract `archive` into `folder` (created if missing). Raises ArchiveError."""
    archive = Path(archive)
    folder = Path(folder)
    suffix = archive.suffix.lower()
    if suffix != ".zip" and suffix not in _TOOL_TYPES:
        raise ArchiveError(
            "unsupported", f"Unknown archive type {suffix!r} for {archive.name}."
        )
    folder.mkdir(parents=True, exist_ok=True)
    if suffix == ".zip":
        _extract_zip(archive, folder)
    else:
        _extract_with_tool(archive, folder)
