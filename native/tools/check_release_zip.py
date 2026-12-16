#!/usr/bin/env python3
"""Check a Windows release zip of the native program before it is published. Read only.

Three parts, one line per check (ok / FAIL):

1. The release's own rules: a flat root holding chaiNNer.exe, an empty portable marker,
   resources/app, the command-line launcher equal to the tracked one and release-files.txt
   written exactly as forge.config.js writes it; no
   install-data name, plain top-level names, no python, no test file, no build-machine path
   in any file; every tracked backend/src file equal to the commit's blob; the native
   binaries of the build; the recorded software renderer files; a reproducible zip form;
   chaiNNer.exe built from a clean checkout of the released tree (its build stamp,
   native/app/cmake/build_stamp.cmake) with a version resource naming the commit's
   product version.
2. The rules of the native program's updater, which installs every later release, where
   they go beyond v0.3.13's (native/app/src/update/zip_reader.cpp and install_files.cpp,
   with their line numbers): the kinds, methods, flags and names of the entries it unpacks,
   and the release root it looks for.
3. The walk an installed v0.3.13 updater does with the downloaded zip (src/main/updater.ts,
   reimplemented here with its line numbers): unpack, find the release root, read the file
   list, record the staged files, plan the swap against the installed release's
   release-files.txt, and the installer's check of the staged files. It ends with "an
   installed v0.3.13 would accept this zip" or names the rule that refuses it.

Exit 0 when every check holds.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import posixpath
import re
import stat
import struct
import subprocess
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import build_editor_catalog
import package_files

PROJECT = Path(__file__).resolve().parents[2]
EXECUTABLE = "chaiNNer.exe"
RELEASE_FILES = "release-files.txt"
PORTABLE = "portable"
# The launcher installed releases carry: the updater deletes it unless the new list owns it.
LAUNCHER = "chaiNNer-cli.cmd"
LAUNCHER_SOURCE = "native/app/packaging/" + LAUNCHER
BACKEND_PREFIX = "resources/src/"
CATALOG = "resources/editor/node-catalog.json"
# The node ids a release catalog has (build_editor_catalog.py checks them as it builds)
NODE_IDS = "native/tools/release-node-ids.txt"
STAGER_MANIFEST = "experimental-bundle-manifest.json"
# The install's data and the update's own files (src/main/install-data-names.json), which
# both the updater (updater.ts:126) and packaging (forge.config.js:285-296) refuse in a list.
DATA_NAMES_FILE = "src/main/install-data-names.json"
# release-files.txt of the published v0.3.13 (a copy of an install's): what an installed
# updater plans against (updater.ts:708, oldFiles).
INSTALLED_RELEASE_FILES = PROJECT / "native/tools/release-files-v0.3.13.txt"
# Entries older releases left in installs, which no release-files.txt lists (an install of
# v0.3.13 holds them): a release that adds one is refused there (updater.ts:259-263).
LEFTOVER_ENTRIES = ("dxil.dll", "libEGL.dll", "libGLESv2.dll", "Squirrel.exe")

# The software renderer and the notice that covers it, from the Electron 45.1.0 runtime
# that v0.3.13 ships: accepted by SHA-256 only, so a changed file is a decision, not a drift.
SOFTWARE_RENDERER_SHA256 = {
    "vk_swiftshader.dll": "446da2c7ffdafa78e16a2e3eedddcdb219ca855bd1b23fba09eb797039eb911e",
    "vk_swiftshader_icd.json": "32d83ff113fef532a9f97e0d2831f8656628ab1c99e9060f0332b1532839afd9",
    "LICENSES.chromium.html": "7dac8267ac6da8d959cfe88f5f055b18a397f10230380b5329125e167bf5639b",
}
SOFTWARE_RENDERER_PREFIX = "resources/graphics/swiftshader/"
CHROMIUM_NOTICE_ZIP = "resources/notices/LICENSES.chromium.zip"

# The native binaries a release ships from backend/src: the three engine binaries always;
# VOSR's and legacy DRFT's TensorRT plugins, which build from the same TensorRT and CUDA
# roots, unless package_files.ALLOW_NO_VOSR_PLUGIN is "1"; the TensorRT runner and the AMD
# parts when built (package_files.py:18-57). The DRFT plugin ships in v0.3.13
# (Forge copies backend/src whole) but is not in package_files.NATIVE_BINARIES.
REQUIRED_NATIVE_BINARIES = frozenset(
    {
        "nodes/impl/chainner_native.dll",
        "nodes/impl/_chainner_graph.pyd",
        "chainner_ext/chainner_ext.pyd",
    }
)
TENSORRT_PLUGINS = frozenset(
    {
        *package_files.OPTIONAL_NATIVE_BINARIES,
        "nodes/impl/tensorrt/drft_trt_plugins.dll",
    }
)
RELEASE_NATIVE_BINARIES = package_files.NATIVE_BINARIES | TENSORRT_PLUGINS
NATIVE_SUFFIXES = (".dll", ".pyd", ".so", ".exe")

# Reproducible form: one date and one set of attributes for every entry (build_release.py).
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
ZIP_SYSTEM = 3  # Unix: the mode bits below are read as such
ZIP_FILE_MODE = 0o100644

# updater.ts:139, PLAIN_NAME = /^[a-z\d][\w.+-]*$/i (JavaScript's \w is ASCII). The
# installer's own rule for the journal's names (updater.ts:852, :983) is the same set.
PLAIN_NAME = re.compile(r"[a-z0-9][a-z0-9_.+-]*", re.IGNORECASE | re.ASCII)
# A test file, as the v0.3.13 zip check found them; vendored packages keep their own.
TEST_FILE = re.compile(r"(^|/)(tests?|__tests__)/|(^|/)test_[^/]*\.py$|conftest\.py$")
VENDOR_PREFIX = BACKEND_PREFIX + "vendor/"

# The program's fingerprint, one literal the build writes in this form
# (native/app/cmake/build_stamp.cmake): the updater compares its tree with a release's
# (native/app/src/update/release_rules.cpp:135-137, :182-194).
BUILD_STAMP_PREFIX = b"chaiNNer-C build stamp:"
BUILD_STAMP = re.compile(
    rb"chaiNNer-C build stamp: tree=([0-9a-f]*) date=([!-~]*) dirty=(true|false)\x00"
)

# The product version, one definition the program compiles in and the build's version
# resource takes (native/app/CMakeLists.txt, editor_shell_assets.rc.in).
APP_VERSION_HEADER = "native/app/src/core/app_version.hpp"
APP_VERSION = re.compile(r'^#define CHAINNER_APP_VERSION "([^"]+)"$', re.MULTILINE)
# The program's version resource: the VS_VERSIONINFO block, its VS_FIXEDFILEINFO and the
# strings of its StringFileInfo tables.
VERSION_INFO_KEY = "VS_VERSION_INFO".encode("utf-16-le") + b"\0\0"
FIXED_FILE_INFO = struct.Struct("<13I")
FIXED_FILE_SIGNATURE = 0xFEEF04BD
VERSION_TEXT = 1  # wType of a block whose value is text

# The native updater's zip reader (native/app/src/update/zip_reader.cpp)
ZIP_UTF8_FLAG = 0x0800
ZIP_ENCRYPTED_FLAGS = 0x0041  # traditional and strong encryption
ZIP_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
WINDOWS_DIRECTORY_ATTRIBUTE = 0x10  # FILE_ATTRIBUTE_DIRECTORY
# install_files.cpp:90-95, is_reserved_device: the part before its first dot, in ASCII upper case
RESERVED_DEVICE = re.compile(rb"CON|PRN|AUX|NUL|(COM|LPT)[1-9]", re.IGNORECASE)
NAME_FORBIDDEN = frozenset(b'<>:"|?*\\')


def _machine_path_patterns() -> list[re.Pattern[bytes]]:
    """C:\\Users\\ and C:/Users/ in any case, and D:\\ as a drive (no letter or digit before
    the D), each as bytes and as UTF-16LE, with single or doubled backslashes."""
    patterns = []
    for text, flags, before in (
        ("c:\\users\\", re.IGNORECASE, "a-z0-9"),
        ("c:/users/", re.IGNORECASE, "a-z0-9"),
        ("D:\\", 0, "A-Za-z0-9"),
    ):
        # a backslash as written, or doubled as JSON and source strings write it
        ascii_form = b"".join(
            b"(?:\\\\){1,2}" if char == "\\" else re.escape(char.encode("ascii"))
            for char in text
        )
        wide_form = b"".join(
            b"(?:\\\\\x00){1,2}"
            if char == "\\"
            else re.escape(char.encode("ascii")) + b"\x00"
            for char in text
        )
        patterns.append(
            re.compile(rb"(?<![" + before.encode() + rb"])" + ascii_form, flags)
        )
        patterns.append(
            re.compile(rb"(?<![" + before.encode() + rb"]\x00)" + wide_form, flags)
        )
    return patterns


MACHINE_PATHS = _machine_path_patterns()
# Any drive path of two names or more, as bytes and as UTF-16LE, with single or doubled
# backslashes or slashes: a toolchain, SDK, checkout or install folder of the build PC
_SEPARATOR = rb"(?:\\{1,2}|/)"
_NAME = rb"[A-Za-z0-9_$.~ ()+-]"
_WIDE_SEPARATOR = rb"(?:(?:\\\x00){1,2}|/\x00)"
DRIVE_PATHS = (
    re.compile(
        rb"(?<![A-Za-z0-9])[A-Za-z]:"
        + _SEPARATOR
        + _NAME
        + rb"+"
        + _SEPARATOR
        + rb"[A-Za-z0-9_$~()+-]"
        # the rest of the path, which the known paths are compared with
        + rb"[A-Za-z0-9_$.~ ()+\\/-]*"
    ),
    re.compile(
        rb"(?<![A-Za-z0-9]\x00)[A-Za-z]\x00:\x00"
        + _WIDE_SEPARATOR
        + rb"(?:"
        + _NAME
        + rb"\x00)+"
        + _WIDE_SEPARATOR
        + rb"[A-Za-z0-9_$~()+-]\x00"
        + rb"(?:[A-Za-z0-9_$.~ ()+\\/-]\x00)*"
    ),
)
# The drive paths shipped files name on purpose, lower case with slashes: Windows' own folder,
# the build folder of texconv.exe's debug path (Microsoft's CI), and the examples of the
# backend's help texts and READMEs
KNOWN_DRIVE_PATHS = (
    "c:/windows/",
    "c:/__w/",
    "c:/path/to/",
    "c:/ivtc/",
    "c:/subs/",
    "c:/pics/",
    "c:/shaders/",
    "c:/masks/",
    "c:/video/",
    "d:/models/",
    "d:/dual-builds/",
)


# Binaries whose compiled-in data holds a few bytes that read as a drive path ("D:\\" and
# a letter, inside a GPU code section), accepted by SHA-256 only: a rebuilt file is scanned
# again. Nothing in them names a folder: the matches are 3-4 bytes among random data.
_FLASHRELAY_WINDOWS_PLUGIN = BACKEND_PREFIX + next(
    iter(package_files.WINDOWS_ONLY_TRACKED)
)
MACHINE_PATH_COINCIDENCES = {
    _FLASHRELAY_WINDOWS_PLUGIN: (
        "6c954933e2c9e73f481199981e5dd0233e404881bb905ffc80847c4d9ad8612c"
    ),
}


def machine_name_patterns(user: str, computer: str) -> list[re.Pattern[bytes]]:
    """This PC's user name as a folder name and its computer name as a word, in any case,
    each as UTF-8 and as UTF-16LE; nothing for an empty name."""
    patterns = []
    for encoding, separator, before, after in (
        ("utf-8", _SEPARATOR, rb"(?<![A-Za-z0-9-])", rb"(?![A-Za-z0-9-])"),
        (
            "utf-16-le",
            _WIDE_SEPARATOR,
            rb"(?<![A-Za-z0-9-]\x00)",
            rb"(?![A-Za-z0-9-]\x00)",
        ),
    ):
        if user:
            name = re.escape(user.encode(encoding))
            patterns.append(re.compile(separator + name + separator, re.IGNORECASE))
        if computer:
            name = re.escape(computer.encode(encoding))
            patterns.append(re.compile(before + name + after, re.IGNORECASE))
    return patterns


def holds_machine_path(data: bytes, names: list[re.Pattern[bytes]]) -> bool:
    """Whether data names a folder of the build PC (MACHINE_PATHS, a drive path that is not
    one of KNOWN_DRIVE_PATHS) or its user or computer name (names)."""
    if any(pattern.search(data) for pattern in (*MACHINE_PATHS, *names)):
        return True
    for wide, pattern in enumerate(DRIVE_PATHS):
        for match in pattern.finditer(data):
            found = match[0].replace(b"\x00", b"") if wide else match[0]
            path = re.sub(rb"[\\/]+", b"/", found).decode("ascii").lower()
            if not path.startswith(KNOWN_DRIVE_PATHS):
                return True
    return False


def data_names(repo: Path) -> list[str]:
    names = json.loads((repo / DATA_NAMES_FILE).read_text(encoding="utf-8"))
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{repo / DATA_NAMES_FILE} is not a list of names")
    return names


def release_files_text(top_names: Iterable[str]) -> str:
    """release-files.txt as forge.config.js:278-300 writes it: the sorted top-level names
    except the portable marker, plus itself, one per line, final newline."""
    owned = {name for name in top_names if name != PORTABLE} | {RELEASE_FILES}
    return "".join(f"{name}\n" for name in sorted(owned))


def parse_release_files(text: str) -> list[str]:
    """updater.ts:152-156, parseReleaseFiles."""
    return [line.strip() for line in re.split(r"\r?\n", text) if line.strip() != ""]


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tracked_blobs(repo: Path, commit: str, prefix: str) -> dict[str, str]:
    """The blob id of every file the commit tracks below prefix, by its path below it."""
    result = subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(repo),
            "ls-tree",
            "-r",
            "-z",
            commit,
            "--",
            prefix,
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git ls-tree {commit} -- {prefix} failed in {repo}: "
            + result.stderr.decode("utf-8", "replace").strip()
        )
    blobs: dict[str, str] = {}
    for record in result.stdout.decode("utf-8").split("\0"):
        if not record:
            continue
        meta, path = record.split("\t", 1)
        mode, kind, blob = meta.split(" ")
        if kind != "blob" or mode == "120000":
            raise ValueError(f"{commit} tracks {path} as {kind} {mode}, not a file")
        blobs[path.removeprefix(prefix)] = blob
    if not blobs:
        raise ValueError(f"{commit} tracks no file below {prefix}")
    return blobs


def present_native_binaries(backend: Path, tracked: Iterable[str]) -> dict[str, Path]:
    """The release's native binaries present in a build's backend/src. An untracked native
    binary there the release does not know is refused, so a new one is never left out
    unnoticed (tracked ones, such as texconv.exe, ship as tracked files)."""
    found = package_files.walk(backend, package_files.cache_skip)
    unknown = sorted(
        {name for name in found if name.lower().endswith(NATIVE_SUFFIXES)}
        - set(tracked)
        - RELEASE_NATIVE_BINARIES
    )
    if unknown:
        raise ValueError(f"{backend} holds native binaries no release lists: {unknown}")
    return {name: backend / name for name in found if name in RELEASE_NATIVE_BINARIES}


def required_native_binaries(allow_no_tensorrt_plugins: bool) -> frozenset[str]:
    if allow_no_tensorrt_plugins:
        return REQUIRED_NATIVE_BINARIES
    return REQUIRED_NATIVE_BINARIES | TENSORRT_PLUGINS


def git_line(repo: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *arguments],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed in {repo}: "
            + result.stderr.decode("utf-8", "replace").strip()
        )
    return result.stdout.decode("utf-8").strip()


def expected_stamp(
    repo: Path, commit: str, tree: str | None, date: str | None
) -> tuple[str, str]:
    """The tree and date the program's build stamp must name: the given ones (those a
    build for a publish commit gets in CHAINNER_BUILD_TREE and CHAINNER_BUILD_DATE), else
    the commit's tree and commit date as build_stamp.cmake reads them."""
    if (tree is None) != (date is None):
        raise ValueError(
            "The build tree and build date are given together, as CHAINNER_BUILD_TREE and "
            "CHAINNER_BUILD_DATE are"
        )
    if tree is not None and date is not None:
        return tree, date
    return (
        git_line(repo, "rev-parse", f"{commit}^{{tree}}"),
        git_line(repo, "log", "-1", "--format=%cI", commit),
    )


def build_stamp_refusal(program: bytes, tree: str, date: str) -> str | None:
    """Why the program is not a build of `tree` at `date` from a clean checkout, by the one
    build stamp it holds; None when it is."""
    found = program.count(BUILD_STAMP_PREFIX)
    if found != 1:
        return f"it holds {found} build stamps, not one"
    match = BUILD_STAMP.search(program)
    if match is None:
        return "its build stamp is not in the form build_stamp.cmake writes"
    built_tree, built_date = match[1].decode("ascii"), match[2].decode("ascii")
    if match[3] == b"true":
        return f"it was built from the tree {built_tree} with uncommitted changes"
    if built_tree != tree:
        return f"it was built from the tree {built_tree or '(none)'}"
    if built_date != date:
        return f"it was built with the date {built_date or '(none)'}"
    return None


def release_version(repo: Path, commit: str) -> str:
    """The product version the commit defines (APP_VERSION_HEADER)."""
    found = APP_VERSION.findall(
        git_line(repo, "show", f"{commit}:{APP_VERSION_HEADER}")
    )
    if len(found) != 1:
        raise ValueError(
            f"{commit}'s {APP_VERSION_HEADER} does not define CHAINNER_APP_VERSION once"
        )
    return found[0]


@dataclass
class VersionBlock:
    key: str
    value: bytes
    children: list[VersionBlock]


def version_block(data: bytes, start: int, at: int) -> tuple[VersionBlock, int]:
    """The block of a version resource that begins at `at` and the offset where it ends;
    `start` is the resource's first byte, which its 32-bit alignment counts from."""

    def aligned(offset: int) -> int:
        return start + (offset - start + 3) // 4 * 4

    if at + 6 > len(data):
        raise ValueError("a block's header runs past the end")
    length, value_length, kind = struct.unpack_from("<3H", data, at)
    end = at + length
    key_end = at + 6
    while key_end + 1 < end and data[key_end : key_end + 2] != b"\0\0":
        key_end += 2
    if length < 6 or end > len(data) or key_end + 1 >= end:
        raise ValueError("a block's length or key runs past its end")
    value_at = aligned(key_end + 2)
    value_end = value_at + (value_length * 2 if kind == VERSION_TEXT else value_length)
    if value_end > end:
        raise ValueError("a block's value runs past its end")
    block = VersionBlock(
        data[at + 6 : key_end].decode("utf-16-le"), data[value_at:value_end], []
    )
    child = aligned(value_end)
    while child < end:
        inner, child = version_block(data, start, child)
        block.children.append(inner)
        child = aligned(child)
    return block, end


def version_refusal(program: bytes, version: str) -> str | None:
    """Why the program's one version resource does not name `version` as its file and
    product version, both fixed and as text; None when it does."""
    found = program.count(VERSION_INFO_KEY)
    if found != 1:
        return f"it holds {found} version resources, not one"
    start = program.index(VERSION_INFO_KEY) - 6
    try:
        root, _ = version_block(program, start, start)
    except ValueError as error:
        return f"its version resource is not in the form VERSIONINFO writes: {error}"
    if len(root.value) != FIXED_FILE_INFO.size:
        return "its version resource is not in the form VERSIONINFO writes: no fixed version"
    fixed = FIXED_FILE_INFO.unpack(root.value)
    if fixed[0] != FIXED_FILE_SIGNATURE:
        return "its version resource is not in the form VERSIONINFO writes: no fixed version"
    expected = f"{version}.0"
    for name, high, low in (
        ("file", fixed[2], fixed[3]),
        ("product", fixed[4], fixed[5]),
    ):
        number = f"{high >> 16}.{high & 0xFFFF}.{low >> 16}.{low & 0xFFFF}"
        if number != expected:
            return f"its {name} version is {number}"
    strings = {
        entry.key: entry.value.decode("utf-16-le").rstrip("\0")
        for info in root.children
        if info.key == "StringFileInfo"
        for table in info.children
        for entry in table.children
    }
    for key in ("FileVersion", "ProductVersion"):
        if strings.get(key) != version:
            return f"its {key} is {strings.get(key)!r}"
    return None


def catalog_refusal(
    catalog: bytes, repo: Path, commit: str, tree: str, date: str
) -> str | None:
    """Why the node catalog is not one build_editor_catalog.py built from `tree` at `date`
    (the values the program's build stamp names) with the nodes of the commit's
    release-node-ids.txt; None when it is."""
    try:
        parsed: object = json.loads(catalog.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return f"it is not UTF-8 JSON: {error}"
    meta = parsed.get("editorCatalog") if isinstance(parsed, dict) else None
    stamp = meta.get("buildStamp") if isinstance(meta, dict) else None
    if not isinstance(stamp, dict) or {"tree", "date", "dirty"} - stamp.keys():
        return "it records no build stamp: it was not built by build_editor_catalog.py"
    if stamp["dirty"] is not False:
        return f"it was built from the tree {stamp['tree']} with uncommitted changes"
    if stamp["tree"] != tree:
        return f"it was built from the tree {stamp['tree']}"
    if stamp["date"] != date:
        return f"it was built with the date {stamp['date']}"
    nodes = parsed.get("nodes") if isinstance(parsed, dict) else None
    ids = [
        str(node.get("schemaId"))
        for node in (nodes if isinstance(nodes, list) else [])
        if isinstance(node, dict)
    ]
    try:
        build_editor_catalog.check_node_ids(
            ids, git_line(repo, "show", f"{commit}:{NODE_IDS}").split()
        )
    except build_editor_catalog.CatalogError as error:
        return str(error)
    return None


def raw_name(info: zipfile.ZipInfo) -> bytes:
    """The entry's name as its directory holds it (zipfile decodes a name not flagged
    UTF-8 as cp437, which maps every byte)."""
    return info.orig_filename.encode(
        "utf-8" if info.flag_bits & ZIP_UTF8_FLAG else "cp437"
    )


def is_plain_relative_name(name: bytes) -> bool:
    """install_files.cpp:108-123, is_plain_relative_name, with is_reserved_device (:90-95)."""
    return all(
        part not in (b"", b".", b"..")
        and not part.endswith((b".", b" "))
        and not RESERVED_DEVICE.fullmatch(part.split(b".")[0])
        and not any(byte < 0x20 or byte in NAME_FORBIDDEN for byte in part)
        for part in name.split(b"/")
    )


def local_header_names(
    zip_path: Path, infos: list[zipfile.ZipInfo]
) -> list[bytes | None]:
    """Each entry's name in its local header; None where the header is missing."""
    names: list[bytes | None] = []
    with zip_path.open("rb") as raw:
        for info in infos:
            raw.seek(info.header_offset)
            header = raw.read(30)
            if len(header) < 30 or header[:4] != b"PK\x03\x04":
                names.append(None)
                continue
            names.append(raw.read(int.from_bytes(header[26:28], "little")))
    return names


def native_unreadable(info: zipfile.ZipInfo, local_name: bytes | None) -> bool:
    """A file the native reader refuses before it reads its data (zipfile cannot read an
    encrypted one or one whose local header names another)."""
    return not info.is_dir() and (
        bool(info.flag_bits & ZIP_ENCRYPTED_FLAGS)
        or info.compress_type not in ZIP_METHODS
        or local_name != raw_name(info)
    )


def native_unpack_checks(
    infos: list[zipfile.ZipInfo], local_names: list[bytes | None]
) -> list[tuple[bool, str]]:
    """What the native updater's unpack_zip (zip_reader.cpp:270-322) refuses, one line per
    rule. Its CRC-32 and size checks (:226, :246-265) are zipfile's own on every read."""
    names = [raw_name(info) for info in infos]
    folder = [name.endswith(b"/") for name in names]
    kinds = [(info.external_attr >> 16) & 0o170000 for info in infos]

    results = []

    def check(
        tag: str,
        where: str,
        what: str,
        rule: Callable[[int, zipfile.ZipInfo], bool],
    ) -> None:
        bad = [info.orig_filename for at, info in enumerate(infos) if rule(at, info)]
        results.append((not bad, f"[{tag}] {what} (zip_reader.cpp:{where}): {bad[:3]}"))

    check(
        "native-utf8",
        "119-122",
        "every name is ASCII or flagged UTF-8",
        lambda at, info: not info.flag_bits & ZIP_UTF8_FLAG and not names[at].isascii(),
    )
    check(
        "native-name",
        "116-124 with install_files.cpp:90-123",
        "every name is a plain relative path: no empty, . or .. part, drive, backslash,"
        " device name, part ending in a dot or space, or control character",
        lambda at, info: (
            not is_plain_relative_name(names[at][:-1] if folder[at] else names[at])
        ),
    )
    check(
        "native-link",
        "277-282",
        "no symlink",
        lambda at, info: info.create_system == 3 and kinds[at] == stat.S_IFLNK,
    )
    check(
        "native-special",
        "283-285",
        "no special file",
        lambda at, info: (
            info.create_system == 3
            and kinds[at] not in (0, stat.S_IFREG, stat.S_IFDIR, stat.S_IFLNK)
        ),
    )
    check(
        "native-encrypted",
        "287-289",
        "no encrypted entry",
        lambda at, info: bool(info.flag_bits & ZIP_ENCRYPTED_FLAGS),
    )
    check(
        "native-method",
        "290-293",
        "every entry stored or deflated",
        lambda at, info: info.compress_type not in ZIP_METHODS,
    )
    check(
        "native-folder-data",
        "296",
        "no folder entry with data",
        lambda at, info: folder[at] and info.file_size != 0,
    )
    check(
        "native-folder-slash",
        "300-302",
        "no folder without its slash",
        lambda at, info: (
            not folder[at] and bool(info.external_attr & WINDOWS_DIRECTORY_ATTRIBUTE)
        ),
    )
    seen: set[bytes] = set()

    def twice(at: int, info: zipfile.ZipInfo) -> bool:
        # bytes.lower folds ASCII only, as the reader does
        if folder[at]:
            return False
        folded = names[at].lower()
        repeated = folded in seen
        seen.add(folded)
        return repeated

    check("native-twice", "303-307", "no file name given twice", twice)
    # unpack_zip creates each folder (:297, :319) and each file anew (:206-211): a name that
    # is both a file and a folder cannot be unpacked
    folders = {
        b"/".join(name.lower().split(b"/")[:depth])
        for name in names
        for depth in range(1, name.count(b"/") + 1)
    }
    check(
        "native-file-folder",
        "206-211, 297, 319",
        "no name both a file and a folder",
        lambda at, info: not folder[at] and names[at].lower() in folders,
    )
    check(
        "native-local-name",
        "308-314",
        "every file's local header holds its name",
        lambda at, info: not folder[at] and local_names[at] != names[at],
    )
    check(
        "native-stored-size",
        "226",
        "every stored file has one size",
        lambda at, info: (
            not folder[at]
            and info.compress_type == zipfile.ZIP_STORED
            and info.compress_size != info.file_size
        ),
    )
    return results


def native_release_root(names: list[str]) -> tuple[bool, str]:
    """install_files.cpp:284-296, find_release_root: the zip's single top folder or its root
    holds resources and the program (Windows finds either by any case)."""
    parts = [name.rstrip("/").split("/") for name in names]
    tops = {path[0] for path in parts}
    single = len(tops) == 1 and any(
        len(path) > 1 or name.endswith("/")
        for path, name in zip(parts, names, strict=True)
    )
    depth = 1 if single else 0
    present = {
        "/".join(path[: depth + 1]).lower() for path in parts if len(path) > depth
    }
    root = next(iter(tops)) + "/" if single else ""
    missing = [
        required
        for required in ("resources", EXECUTABLE)
        if (root + required).lower() not in present
    ]
    return (
        not missing,
        (
            f"[native-root] the release root {root or '(the zip root)'} holds resources and"
            f" {EXECUTABLE} (install_files.cpp:284-296): missing {missing}"
        ),
    )


@dataclass(frozen=True)
class Entry:
    name: str
    is_dir: bool
    mode: int
    info: zipfile.ZipInfo


class Refused(Exception):
    """An installed updater refuses the release: the rule's lines and its message."""

    def __init__(self, lines: str, message: str) -> None:
        super().__init__(f"updater.ts:{lines}: {message}")
        self.lines = lines


def unpack_listing(entries: list[Entry]) -> tuple[set[str], set[str]]:
    """updater.ts:558-579, unpackRelease: every entry inside the folder, files and folders
    only. Returns the unpacked files and folders as `/` paths."""
    files: set[str] = set()
    folders: set[str] = set()
    for entry in entries:
        # path.resolve(folder, file.path) on Windows: either slash separates, a drive or a
        # leading slash leaves the folder
        name = entry.name.replace("\\", "/")
        if re.match(r"[A-Za-z]:", name) or name.startswith("/"):
            raise Refused(
                "564-565",
                f'The release\'s zip holds "{entry.name}", which is outside its folder.',
            )
        inside = posixpath.normpath(name)
        if inside in ("", ".") or inside == ".." or inside.startswith("../"):
            raise Refused(
                "564-565",
                f'The release\'s zip holds "{entry.name}", which is outside its folder.',
            )
        kind = stat.S_IFMT(entry.mode)
        if entry.is_dir:
            folders.add(inside)
        elif kind in (0, stat.S_IFREG):
            files.add(inside)
        else:
            raise Refused(
                "573-576",
                f'The release\'s zip holds the non-file "{entry.name}": only files are unpacked.',
            )
        parent = posixpath.dirname(inside)
        while parent:
            folders.add(parent)
            parent = posixpath.dirname(parent)
    return files, folders


def updater_walk(
    entries: list[Entry],
    read: dict[str, bytes],
    *,
    installed_files: list[str],
    install_entries: Iterable[str],
    names: list[str],
) -> list[tuple[str, bool, bool]]:
    """What an installed v0.3.13 does with the zip, from unpacking to the installer's check.
    Returns the swap plan (name, old, new); raises Refused with the refusing rule."""
    files, folders = unpack_listing(entries)
    exists = files | folders
    # Windows finds a file by any case (existsSync, readTextFile)
    existing = {path.lower(): path for path in exists}

    # updater.ts:84-96, findReleaseRoot: a single top folder (Linux) or the root (Windows)
    tops = {path.split("/")[0] for path in exists}
    root = ""
    if len(tops) == 1 and next(iter(tops)) in folders:
        root = next(iter(tops)) + "/"
    for required in ("resources/app", EXECUTABLE):
        if (root + required).lower() not in existing:
            raise Refused(
                "90-93", f"The release has no {required}: it is not a chaiNNer-C build."
            )

    # updater.ts:769-772: the release root holds its file list
    listed = existing.get((root + RELEASE_FILES).lower())
    if listed not in files:
        raise Refused(
            "769-772", f"The release has no {RELEASE_FILES}: it cannot be installed."
        )
    new_files = parse_release_files(read[listed].decode("utf-8"))

    # updater.ts:773-779 with stagedListText (451-466): the owned entries' files, each a
    # path an update can record
    owned_files = sorted(
        path.removeprefix(root)
        for path in files
        if path.startswith(root) and path.removeprefix(root).split("/")[0] in new_files
    )
    for path in owned_files:
        parts = path.split("/")
        if (
            any(char < " " or char == "\x7f" for char in path)
            or re.search(r"[\\:]", path)
            or any(part in ("", ".", "..") for part in parts)
        ):
            raise Refused(
                "451-460",
                f'The release holds the file "{path}", which an update cannot record.',
            )

    # updater.ts:704-710 and 229-275, planSwap, as on Windows (names folded to lower case, :237)
    staged_entries = {
        path.removeprefix(root).split("/")[0]
        for path in exists
        if path.startswith(root)
    }
    staged_entries.discard("")

    def fold(name: str) -> str:
        return name.lower()

    data = {fold(name) for name in names}
    for name in [*new_files, *installed_files]:
        if fold(name) in data or not PLAIN_NAME.fullmatch(name):
            raise Refused(
                "239-245",
                f'The release claims the entry "{name}", which an update may not replace.',
            )
    installed = {fold(name) for name in install_entries}
    staged = {fold(name) for name in staged_entries}
    owned_before = {fold(name) for name in installed_files}
    for required in (EXECUTABLE, "resources", RELEASE_FILES):
        if required not in new_files:
            raise Refused(
                "250-254", f"The new release does not list {required} among its files."
            )
    for name in new_files:
        if fold(name) not in staged:
            raise Refused(
                "255-258",
                f"The staged release has no {name}, which it lists: it is not whole.",
            )
        if fold(name) in installed and fold(name) not in owned_before:
            raise Refused(
                "259-263",
                f'The new release adds "{name}", but this install already has an entry of that name that is not part of chaiNNer-C.',
            )
    last = ["resources", EXECUTABLE]
    owned = set(new_files) | set(installed_files)
    order = [*sorted(name for name in owned if name not in last), *last]
    plan = [
        (name, name in installed_files and fold(name) in installed, name in new_files)
        for name in order
    ]
    plan = [entry for entry in plan if entry[1] or entry[2]]

    # updater.ts:930-956, Test-Staged: the staged list holds the release's own three
    present = {path.split("/")[0] for path in owned_files}
    for required in (RELEASE_FILES, "resources", EXECUTABLE):
        if required not in present:
            raise Refused("937-955", f"The staged release has no {required}.")
    return plan


def read_entries(archive: zipfile.ZipFile) -> list[Entry]:
    return [
        Entry(info.filename, info.is_dir(), info.external_attr >> 16, info)
        for info in archive.infolist()
    ]


def check_zip(
    zip_path: Path,
    *,
    repo: Path,
    commit: str,
    installed_list: Path = INSTALLED_RELEASE_FILES,
    install_entries: Iterable[str] = (),
    allow_no_tensorrt_plugins: bool = False,
    build_tree: str | None = None,
    build_date: str | None = None,
) -> list[tuple[bool, str]]:
    """Every check's result and line, in order. The program's build stamp must name
    build_tree and build_date, by default the commit's tree and commit date."""
    results: list[tuple[bool, str]] = []

    def check(ok: bool, line: str) -> None:
        results.append((ok, line))

    names = data_names(repo)
    folded_data = {name.lower() for name in names}
    tree, date = expected_stamp(repo, commit, build_tree, build_date)
    try:
        archive = zipfile.ZipFile(zip_path)
    except UnicodeDecodeError as error:
        # zip_reader.cpp:294: utf8_path refuses a name flagged UTF-8 that is not
        raise ValueError(
            f"{zip_path} holds a name flagged UTF-8 that is not UTF-8, which the native"
            " updater cannot unpack (zip_reader.cpp:294)"
        ) from error
    with archive:
        entries = read_entries(archive)
        infos = [entry.info for entry in entries]
        local_names = local_header_names(zip_path, infos)
        native = native_unpack_checks(infos, local_names)
        unreadable = [
            info.orig_filename
            for info, local_name in zip(infos, local_names, strict=True)
            if native_unreadable(info, local_name)
        ]
        if unreadable:
            return [
                *native,
                (
                    False,
                    f"[native-readable] the native updater reads every file: not {unreadable[:3]}; the other checks need every file's data",
                ),
            ]
        read = {
            entry.name: archive.read(entry.info)
            for entry in entries
            if not entry.is_dir
        }
    paths = [entry.name for entry in entries]
    files = {entry.name for entry in entries if not entry.is_dir}
    tops = sorted({name.split("/")[0] for name in paths if name.split("/")[0]})

    # Zip form (build_release.py writes it so)
    check(
        # as written: zipfile reads "\" as "/" on Windows
        all("\\" not in entry.info.orig_filename for entry in entries),
        "[slashes] every entry name uses forward slashes",
    )
    folded = [name.lower() for name in paths]
    check(
        len(set(folded)) == len(folded), "[unique] no two entries differ only by case"
    )
    check(paths == sorted(paths), "[order] entries in sorted order")
    odd = [
        entry.name
        for entry in entries
        if entry.info.date_time != ZIP_DATE
        or entry.info.create_system != ZIP_SYSTEM
        or entry.info.external_attr != ZIP_FILE_MODE << 16
        or entry.is_dir
    ]
    check(
        not odd,
        f"[form] files only, one date {ZIP_DATE}, mode {oct(ZIP_FILE_MODE)}: {odd[:3]}",
    )

    # The native updater's own unpacking and release root
    results.extend(native)
    check(*native_release_root(paths))

    # The program's build stamp: a dirty build never sees a re-release, and a build of
    # another tree takes its own release for a newer one at every start
    refusal = build_stamp_refusal(read.get(EXECUTABLE, b""), tree, date)
    check(
        refusal is None,
        f"[build-stamp] {EXECUTABLE} is a clean build of the tree {tree} dated {date}: {refusal or 'it is'}",
    )
    version = release_version(repo, commit)
    refusal = version_refusal(read.get(EXECUTABLE, b""), version)
    check(
        refusal is None,
        f"[version] {EXECUTABLE}'s version resource names the release version {version}: {refusal or 'it does'}",
    )

    # Layout (decision: flat root, the old updater's markers)
    check(
        len(tops) > 1 and EXECUTABLE in files,
        f"[flat-root] {EXECUTABLE} at a flat root: {tops}",
    )
    check(
        any(name.startswith("resources/app/") for name in files),
        "[resources-app] resources/app holds a file",
    )
    check(read.get(PORTABLE) == b"", "[portable] an empty portable file at the root")
    launcher = tracked_blobs(repo, commit, LAUNCHER_SOURCE)[""]
    check(
        LAUNCHER in read and git_blob_id(read[LAUNCHER]) == launcher,
        f"[launcher] {LAUNCHER} at the root, equal to {commit[:12]}'s {LAUNCHER_SOURCE}",
    )
    expected_list = release_files_text(tops)
    check(
        read.get(RELEASE_FILES) == expected_list.encode("ascii"),
        f"[release-files] release-files.txt is {sorted(set(tops) - {PORTABLE} | {RELEASE_FILES})}, one per line",
    )
    data = [name for name in tops if name != PORTABLE and name.lower() in folded_data]
    check(not data, f"[data-name] no top-level name is install data: {data}")
    check(
        "python" not in {name.lower() for name in tops}, "[no-python] no python folder"
    )
    unplain = [name for name in tops if not PLAIN_NAME.fullmatch(name)]
    check(not unplain, f"[plain-name] every top-level name is plain: {unplain}")
    check(STAGER_MANIFEST not in tops, f"[no-stager-manifest] no {STAGER_MANIFEST}")
    tests = [
        name
        for name in files
        if TEST_FILE.search(name) and not name.startswith(VENDOR_PREFIX)
    ]
    check(not tests, f"[no-test] no test file: {tests[:3]}")
    machine_names = machine_name_patterns(
        os.environ.get("USERNAME", ""), os.environ.get("COMPUTERNAME", "")
    )
    leaks = sorted(
        name
        for name, data_bytes in read.items()
        if holds_machine_path(data_bytes, machine_names)
        and MACHINE_PATH_COINCIDENCES.get(name) != package_files.sha(data_bytes)
    )
    check(
        not leaks,
        "[machine-path] no file holds C:\\Users\\, D:\\, another drive path than the known"
        f" ones, or this PC's user or computer name: {leaks[:5]}",
    )
    catalog_refused = (
        catalog_refusal(read[CATALOG], repo, commit, tree, date)
        if CATALOG in read
        else "it is missing"
    )
    check(
        catalog_refused is None,
        f"[catalog] {CATALOG} is built from the tree {tree} dated {date} with the nodes"
        f" of {NODE_IDS}: {catalog_refused or 'it is'}",
    )

    # Backend: exactly the commit's tracked files plus the build's native binaries
    tracked = tracked_blobs(repo, commit, "backend/src/")
    natives = present_native_binaries(repo / "backend/src", tracked)
    # The libraries only Linux loads are tracked but not shipped on Windows
    blobs = {
        name: blob
        for name, blob in tracked.items()
        if name not in package_files.LINUX_ONLY_TRACKED
    }
    backend = {
        name.removeprefix(BACKEND_PREFIX)
        for name in files
        if name.startswith(BACKEND_PREFIX)
    }
    unexpected = sorted(backend - set(blobs) - set(natives))
    missing = sorted(set(blobs) - backend)
    check(
        not unexpected and not missing,
        f"[backend] resources/src is the tracked backend/src: missing {missing[:5]}, extra {unexpected[:5]}",
    )
    changed = sorted(
        name
        for name in set(blobs) & backend
        if git_blob_id(read[BACKEND_PREFIX + name]) != blobs[name]
    )
    check(
        not changed,
        f"[backend-blobs] every tracked backend/src file equals {commit[:12]}'s blob: {changed[:5]}",
    )
    check(
        not backend & package_files.LINUX_ONLY_TRACKED
        and package_files.WINDOWS_ONLY_TRACKED <= backend,
        "[system-libraries] the Windows FlashRelay plugin library ships, the Linux one"
        f" does not: {sorted(backend & package_files.LINUX_ONLY_TRACKED)}",
    )
    required = required_native_binaries(allow_no_tensorrt_plugins)
    shipped = {name for name in backend if name in RELEASE_NATIVE_BINARIES}
    check(
        required <= shipped,
        f"[natives] the required native binaries: missing {sorted(required - shipped)}",
    )
    differ = sorted(
        name
        for name, source in natives.items()
        if BACKEND_PREFIX + name not in read
        or package_files.sha(read[BACKEND_PREFIX + name])
        != package_files.hash_file(source)
    )
    check(
        not differ and shipped == set(natives),
        f"[natives-build] the build's native binaries, byte for byte: {differ or sorted(shipped ^ set(natives))}",
    )

    # Software renderer and its notice, by the recorded SHA-256
    renderer = {
        name: package_files.sha(read[SOFTWARE_RENDERER_PREFIX + name])
        for name in ("vk_swiftshader.dll", "vk_swiftshader_icd.json")
        if SOFTWARE_RENDERER_PREFIX + name in read
    }
    notice = None
    if CHROMIUM_NOTICE_ZIP in read:
        with zipfile.ZipFile(io.BytesIO(read[CHROMIUM_NOTICE_ZIP])) as inner:
            notice = package_files.sha(inner.read("LICENSES.chromium.html"))
    if notice is not None:
        renderer["LICENSES.chromium.html"] = notice
    check(
        renderer == SOFTWARE_RENDERER_SHA256,
        "[software-renderer] the recorded software renderer files and notice",
    )

    # The installed updater's walk
    installed_files = parse_release_files(installed_list.read_text(encoding="utf-8"))
    install = {*installed_files, *names, *LEFTOVER_ENTRIES, *install_entries}
    try:
        plan = updater_walk(
            entries,
            read,
            installed_files=installed_files,
            install_entries=install,
            names=names,
        )
    except Refused as refusal:
        check(False, f"[updater] an installed v0.3.13 would refuse this zip: {refusal}")
    else:
        removed = [name for name, old, new in plan if old and not new]
        check(
            True,
            f"[updater] an installed v0.3.13 would accept this zip; it swaps {len(plan)} entries and removes {removed}",
        )
    return results


def failed(results: list[tuple[bool, str]]) -> list[str]:
    return [line for ok, line in results if not ok]


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("zip", type=Path)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=PROJECT,
        help="The checkout the release was built from (its backend/src holds the build's native binaries)",
    )
    parser.add_argument(
        "--commit",
        default="HEAD",
        help="The commit whose backend/src blobs the zip must carry (default HEAD)",
    )
    parser.add_argument(
        "--installed-list",
        type=Path,
        default=INSTALLED_RELEASE_FILES,
        help="release-files.txt of the installed release the updater plans against",
    )
    parser.add_argument(
        "--install-dir",
        type=Path,
        default=None,
        help="An install whose top-level names join the simulated install's (read only)",
    )
    add_build_stamp_arguments(parser)
    return parser.parse_args(argv)


def add_build_stamp_arguments(parser: argparse.ArgumentParser) -> None:
    """The tree and date the program must be built with, shared with build_release.py."""
    parser.add_argument(
        "--build-tree",
        help="The tree the program's build stamp must name, with --build-date: a publish"
        " commit's tree, given to the build as CHAINNER_BUILD_TREE (default: the commit's)",
    )
    parser.add_argument(
        "--build-date",
        help="The date the program's build stamp must name, with --build-tree: a publish"
        " commit's date, given to the build as CHAINNER_BUILD_DATE (default: the commit's"
        " commit date, git log --format=%%cI)",
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    install = (
        sorted(path.name for path in args.install_dir.iterdir())
        if args.install_dir
        else []
    )
    results = check_zip(
        args.zip,
        repo=args.repo_root,
        commit=args.commit,
        installed_list=args.installed_list,
        install_entries=install,
        allow_no_tensorrt_plugins=os.environ.get(package_files.ALLOW_NO_VOSR_PLUGIN)
        == "1",
        build_tree=args.build_tree,
        build_date=args.build_date,
    )
    for ok, line in results:
        print(("ok   " if ok else "FAIL ") + line)
    failures = failed(results)
    print("RESULT", "PASS" if not failures else "FAIL: " + failures[0])
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
