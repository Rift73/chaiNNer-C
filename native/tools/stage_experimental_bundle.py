#!/usr/bin/env python3
"""Stage and independently verify a fresh native chaiNNer-C Experimental bundle.

Creates a fresh standalone portable bundle from explicit inputs into an absent
or verified empty output directory, without ever importing the backend, running
pip, touching a GPU, modifying existing destinations, or reading user settings
or media:

  <output>/
    chaiNNer.exe
    LICENSE
    Examples/Gradient to PNG.chn
    resources/editor/node-catalog.json
    resources/fonts/{Open Sans, Roboto Mono, Noto Emoji} (+ licenses)
    resources/graphics/swiftshader/{vk_swiftshader_icd.json, vk_swiftshader.dll}
    resources/notices/{stock-icon-notices.txt, stock-relative-time-notices.txt, eva-toolkit-notices.txt, vsrepo-notices.txt, minisearch-notices.txt, LICENSE-APACHE, LICENSE-UNICODE, LICENSE-UNICODE-3, swiftshader-notices.txt, LICENSES.chromium.zip}
    resources/locales/{en/translation.json, <lang>.json ...}
    resources/src/<tracked backend files + exact 3 native artifacts>
    python/python/<CPython 3.14.8 runtime + lock-pinned pip + static RECORD closure>
    experimental-bundle-manifest.json

Runtime Python dependencies are derived purely statically (AST) from
`backend/src/dependencies/install_server_deps.py` and
`backend/src/packages/chaiNNer_standard/__init__.py`, plus `pip` pinned to
`native/python-stack.lock.txt`, followed transitively via donor distribution
`METADATA` and copied strictly through distribution `RECORD` files. Donor
distributions outside that resolved CPU closure (including optional framework
packages and `package_files.EXCLUDED`) are excluded automatically.

Run with --help for explicit input options, --validate-only for read-only
preflight, and --verify-bundle <dir> for independent post-stage verification.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import zipfile
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, TypeGuard

import package_files
import package_manifest
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

PROJECT = Path(__file__).resolve().parents[2]
LEGACY_SCHEMA = "chaiNNer-C-Experimental/bundle/v1"
LEGACY_V2_SCHEMA = "chaiNNer-C-Experimental/bundle/v2"
SCHEMA = "chaiNNer-C-Experimental/bundle/v3"
MANIFEST_NAME = "experimental-bundle-manifest.json"
# The build's output name (native/app/CMakeLists.txt, OUTPUT_NAME), staged as is.
EXECUTABLE_NAME = "chaiNNer.exe"
# The name bundles staged before the rename carry; --verify-bundle still reads them.
LEGACY_EXECUTABLE_NAME = "chaiNNer-C Experimental.exe"
EXAMPLE_REL = "Examples/Gradient to PNG.chn"
CATALOG_REL = "resources/editor/node-catalog.json"
BACKEND_PREFIX = "resources/src/"
RUNTIME_PREFIX = "python/python/"
SWIFTSHADER_PREFIX = "resources/graphics/swiftshader/"
SWIFTSHADER_ICD_NAME = "vk_swiftshader_icd.json"
SWIFTSHADER_DLL_NAME = "vk_swiftshader.dll"
SWIFTSHADER_ICD_REL = SWIFTSHADER_PREFIX + SWIFTSHADER_ICD_NAME
SWIFTSHADER_DLL_REL = SWIFTSHADER_PREFIX + SWIFTSHADER_DLL_NAME
SWIFTSHADER_NOTICE_REL = "resources/notices/swiftshader-notices.txt"
CHROMIUM_NOTICE_NAME = "LICENSES.chromium.html"
CHROMIUM_NOTICE_ZIP_REL = "resources/notices/LICENSES.chromium.zip"

# Exact 3 rebuilt native engine binaries required in resources/src/.
REQUIRED_NATIVE_ARTIFACTS: tuple[str, ...] = (
    "nodes/impl/chainner_native.dll",
    "nodes/impl/_chainner_graph.pyd",
    "chainner_ext/chainner_ext.pyd",
)

# Exact tracked font assets & licenses (matches native/app/CMakeLists.txt).
REQUIRED_FONT_ASSETS: tuple[str, ...] = (
    "Open Sans/OpenSans-VariableFont_wdth,wght.ttf",
    "Open Sans/OpenSans-Italic-VariableFont_wdth,wght.ttf",
    "Open Sans/OFL.txt",
    "Roboto Mono/RobotoMono-VariableFont_wght.ttf",
    "Roboto Mono/LICENSE.txt",
    "Noto Emoji/NotoEmoji-VariableFont_wght.ttf",
    "Noto Emoji/OFL.txt",
)

# Tracked icon attribution & Apache-2.0 notices required in all bundle schemas
# (matches editor_shell_assets.rc.in).
BASE_NOTICE_SOURCES: dict[str, str] = {
    "resources/notices/stock-icon-notices.txt": "native/app/assets/stock-icon-notices.txt",
    "resources/notices/LICENSE-APACHE": "native/third_party/regex-syntax/LICENSE-APACHE",
}

# Tracked third-party Unicode notices required from bundle v3 onward
# (Unicode 15 simple case-folding data and Unicode 17 JS lowercasing tables).
UNICODE_NOTICE_SOURCES: dict[str, str] = {
    "resources/notices/LICENSE-UNICODE": "native/third_party/unicode/LICENSE-UNICODE",
    "resources/notices/LICENSE-UNICODE-3": "native/third_party/unicode/LICENSE-UNICODE-3",
}

# Licence notices of the filter library's name table and package catalog.
FILTER_LIBRARY_NOTICE_SOURCES: dict[str, str] = {
    "resources/notices/eva-toolkit-notices.txt": "native/app/assets/eva-toolkit-notices.txt",
    "resources/notices/vsrepo-notices.txt": "native/app/assets/vsrepo-notices.txt",
}

RELATIVE_TIME_NOTICE = "resources/notices/stock-relative-time-notices.txt"
# Licence notice of MiniSearch, whose ranking the documentation search ports.
DOCS_SEARCH_NOTICE = "resources/notices/minisearch-notices.txt"
NOTICE_SOURCES: dict[str, str] = {
    **BASE_NOTICE_SOURCES,
    **UNICODE_NOTICE_SOURCES,
    **FILTER_LIBRARY_NOTICE_SOURCES,
    RELATIVE_TIME_NOTICE: "native/app/assets/stock-relative-time-notices.txt",
    DOCS_SEARCH_NOTICE: "native/third_party/minisearch/LICENSE.txt",
}

# Stock locales expected by native/app/src/core/i18n.cpp and src/common/i18n.ts.
REQUIRED_LOCALE_ASSETS: tuple[str, ...] = (
    "en/translation.json",
    "de.json",
    "es.json",
    "fr.json",
    "hi.json",
    "it.json",
    "ja.json",
    "ko.json",
    "nl.json",
    "pl.json",
    "pt-BR.json",
    "ru.json",
    "tr.json",
    "uk.json",
    "zh-CN.json",
)

# Allowed root files inside CPython donor root (avoid copying pyvenv.cfg, logs, caches).
PYTHON_ROOT_FIXED_NAMES: frozenset[str] = frozenset(
    {
        "python.exe",
        "pythonw.exe",
        "python3.dll",
        "license",
        "license.txt",
        "sqlite3.dll",
    }
)
PYTHON_ROOT_DLL_PREFIXES: tuple[str, ...] = (
    "vcruntime",
    "msvcp",
    "concrt",
    "libcrypto",
    "libssl",
    "libffi",
    "zlib",
    "libbz2",
    "liblzma",
    "libexpat",
    "libmpdec",
    "libzstd",
)

CACHE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".nbc", ".nbi"})
MD5_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
PATCHLEVEL_VERSION_RE = re.compile(
    r'^\s*#define\s+PY_VERSION\s+"(\d+\.\d+\.\d+[^"]*)"', re.MULTILINE
)
VS_FIXEDFILEINFO_SIGNATURE = b"\xbd\x04\xef\xfe"


class BundleError(ValueError):
    """Raised when an input, layout, or safety invariant fails."""


@dataclass(frozen=True)
class PinnedRequirement:
    source: str
    raw_name: str
    canonical_name: str
    version: str
    extras: frozenset[str]


@dataclass(frozen=True)
class PlannedFile:
    destination_rel: str
    source_path: Path | None
    inline_bytes: bytes | None


def _is_reparse_point(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    if getattr(st, "st_file_attributes", 0) & package_files.REPARSE_POINT:
        return True
    try:
        return os.path.isjunction(path)
    except OSError:
        return False


def _norm_key(path: Path) -> Path:
    return Path(os.path.normcase(str(path.resolve(strict=False))))


def _paths_overlap(a: Path, b: Path) -> bool:
    ka = _norm_key(a)
    kb = _norm_key(b)
    return ka == kb or ka in kb.parents or kb in ka.parents


def reject_reparse(path: Path, label: str) -> None:
    if os.path.lexists(path) and _is_reparse_point(path):
        raise BundleError(f"{label}: refusing symlink/junction reparse point: {path}")


def _assert_contained_no_reparse(path: Path, root: Path, label: str) -> Path:
    """Verify path stays inside root with no symlink/junction components under root."""
    root_abs = Path(os.path.abspath(str(root)))
    path_abs = Path(os.path.abspath(str(path)))
    try:
        rel = path_abs.relative_to(root_abs)
    except ValueError as exc:
        raise BundleError(f"{label}: path escapes {root}: {path}") from exc
    cur = root_abs
    reject_reparse(cur, label)
    for part in rel.parts:
        cur = cur / part
        reject_reparse(cur, label)
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise BundleError(
            f"{label}: resolved target {resolved_path} escapes {resolved_root}"
        ) from exc
    return resolved_path


def _assert_pe_header(stream: BinaryIO, label: str, *, x64_dll: bool = False) -> None:
    if stream.read(2) != b"MZ":
        raise BundleError(f"{label}: missing Windows PE signature")
    if not x64_dll:
        return
    stream.seek(0x3C)
    offset_bytes = stream.read(4)
    if len(offset_bytes) != 4:
        raise BundleError(f"{label}: missing Windows PE header offset")
    (offset,) = struct.unpack("<I", offset_bytes)
    if offset < 64:
        raise BundleError(f"{label}: invalid Windows PE header offset")
    stream.seek(offset)
    header = stream.read(26)
    if len(header) != 26:
        raise BundleError(f"{label}: incomplete Windows PE header")
    signature, machine, optional_size, flags, magic = struct.unpack(
        "<4sH14xHHH", header
    )
    # IMAGE_FILE_MACHINE_AMD64, PE32+, and IMAGE_FILE_DLL.
    if (signature, machine, magic) != (b"PE\0\0", 0x8664, 0x20B) or not flags & 0x2000:
        raise BundleError(f"{label}: expected an x86-64 Windows PE32+ DLL")
    if optional_size < 112 or len(stream.read(optional_size - 2)) != optional_size - 2:
        raise BundleError(f"{label}: incomplete Windows PE32+ optional header")


def assert_regular_pe(path: Path, label: str, *, x64_dll: bool = False) -> None:
    if not path.is_file():
        raise BundleError(f"{label}: expected regular file: {path}")
    with path.open("rb") as stream:
        _assert_pe_header(stream, f"{label}: {path}", x64_dll=x64_dll)


def _validate_swiftshader_icd(raw: bytes, label: str) -> None:
    def unique_object(entries: list[tuple[str, object]]) -> dict[str, object]:
        if len({key.casefold() for key, _ in entries}) != len(entries):
            raise BundleError(f"{label}: duplicate key in ICD manifest")
        return dict(entries)

    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"{label}: invalid UTF-8 ICD manifest: {exc}") from exc
    icd = obj.get("ICD") if isinstance(obj, dict) else None
    if not isinstance(icd, dict) or obj.get("file_format_version") not in (
        "1.0.0",
        "1.0.1",
    ):
        raise BundleError(
            f"{label}: expected a Vulkan ICD manifest with format 1.0.0 or 1.0.1"
        )
    api = icd.get("api_version")
    if not isinstance(api, str) or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", api) is None:
        raise BundleError(f"{label}: invalid ICD.api_version")
    if icd.get("library_arch", "64") != "64":
        raise BundleError(f"{label}: ICD.library_arch must be 64 when present")
    library = icd.get("library_path")
    # A bare filename lets the Vulkan loader use OS DLL search.
    if (
        not isinstance(library, str)
        or library.replace("\\", "/") != f"./{SWIFTSHADER_DLL_NAME}"
    ):
        raise BundleError(
            f"{label}: ICD.library_path must explicitly address ./{SWIFTSHADER_DLL_NAME}"
        )


def _chromium_notice_record(raw: bytes, label: str) -> dict[str, object]:
    if b'<span class="title">SwiftShader</span>' not in raw:
        raise BundleError(
            f"{label}: Chromium third-party notices lack the SwiftShader section"
        )
    return {"sha256": package_files.sha(raw), "bytes": len(raw)}


def plan_swiftshader(
    donor: Path, repo_root: Path
) -> tuple[list[PlannedFile], dict[str, object]]:
    if not donor.is_dir():
        raise BundleError(f"Stock runtime directory not found: {donor}")

    def read(leaf: str) -> bytes:
        source = _assert_contained_no_reparse(donor / leaf, donor, "stock-runtime-dir")
        if not source.is_file():
            raise BundleError(f"Expected a regular stock runtime file: {source}")
        return source.read_bytes()

    icd = read(SWIFTSHADER_ICD_NAME)
    _validate_swiftshader_icd(icd, str(donor / SWIFTSHADER_ICD_NAME))
    dll = read(SWIFTSHADER_DLL_NAME)
    _assert_pe_header(io.BytesIO(dll), str(donor / SWIFTSHADER_DLL_NAME), x64_dll=True)
    raw_notice = read(CHROMIUM_NOTICE_NAME)
    notice_record = _chromium_notice_record(
        raw_notice, str(donor / CHROMIUM_NOTICE_NAME)
    )
    compressed = io.BytesIO()
    with zipfile.ZipFile(compressed, "w") as archive:
        # ZipInfo has a fixed DOS timestamp. The entry retains the donor's bytes.
        archive.writestr(
            zipfile.ZipInfo(CHROMIUM_NOTICE_NAME),
            raw_notice,
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        )
    notice = _assert_contained_no_reparse(
        repo_root / "native/app/assets/swiftshader-notices.txt",
        repo_root,
        SWIFTSHADER_NOTICE_REL,
    )
    if not notice.is_file() or notice.stat().st_size == 0:
        raise BundleError(f"SwiftShader packaging notice missing or empty: {notice}")
    return [
        PlannedFile(SWIFTSHADER_ICD_REL, None, icd),
        PlannedFile(SWIFTSHADER_DLL_REL, None, dll),
        PlannedFile(CHROMIUM_NOTICE_ZIP_REL, None, compressed.getvalue()),
        PlannedFile(SWIFTSHADER_NOTICE_REL, notice, None),
    ], {"upstream_notice": notice_record}


def _is_cache_relative(relative_posix: str) -> bool:
    parts = PurePosixPath(relative_posix).parts
    if "__pycache__" in parts:
        return True
    return PurePosixPath(relative_posix).suffix.lower() in CACHE_SUFFIXES


def _walk_checked(
    root: Path,
    skip: Callable[[str, bool], bool] | None = None,
) -> list[str]:
    reject_reparse(root, "Directory")
    if not root.is_dir():
        raise BundleError(f"Expected directory, not found: {root}")
    return package_files.walk(root, skip)


def git_output(repo_root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo_root), *arguments],
        capture_output=True,
        check=False,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise BundleError(
            f"git {' '.join(arguments)} failed in {repo_root}: {result.stderr.strip()}"
        )
    return result.stdout


def git_tracked_files(repo_root: Path, subdir_posix: str) -> list[str]:
    prefix = subdir_posix.rstrip("/") + "/"
    raw = git_output(repo_root, "ls-files", "-z", "--", subdir_posix)
    tracked = sorted(
        entry.removeprefix(prefix)
        for entry in raw.split("\0")
        if entry and entry.startswith(prefix)
    )
    if not tracked:
        raise BundleError(
            f"No git-tracked files found under {repo_root / subdir_posix}"
        )
    return tracked


def _git_provenance(repo_root: Path) -> dict[str, object]:
    head = git_output(repo_root, "rev-parse", "HEAD").strip()
    branch = git_output(repo_root, "rev-parse", "--abbrev-ref", "HEAD").strip()
    dirty_backend = bool(
        git_output(repo_root, "status", "--porcelain", "--", "backend/src").strip()
    )
    dirty_assets = bool(
        git_output(
            repo_root,
            "status",
            "--porcelain",
            "--",
            "LICENSE",
            "src/public/fonts",
            "src/common/locales",
            *NOTICE_SOURCES.values(),
        ).strip()
    )
    return {
        "git_head": head,
        "git_branch": branch,
        "backend_dirty": dirty_backend,
        "assets_dirty": dirty_assets,
    }


def _extract_string_literal(node: ast.AST, ctx: str) -> str:
    try:
        value: object = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise BundleError(f"{ctx}: expected string literal") from exc
    if not isinstance(value, str) or not value.strip():
        raise BundleError(f"{ctx}: expected non-empty string literal")
    return value.strip()


def _parse_req_name_and_extras(raw_name: str, ctx: str) -> tuple[str, frozenset[str]]:
    try:
        req = Requirement(raw_name)
    except InvalidRequirement as exc:
        raise BundleError(f"{ctx}: invalid package name {raw_name!r}: {exc}") from exc
    return canonicalize_name(req.name), frozenset(
        canonicalize_name(extra) for extra in req.extras
    )


def parse_install_server_deps(path: Path) -> list[PinnedRequirement]:
    """Statically parse `deps = [DependencyInfo(...), ...]` without importing backend."""
    if not path.is_file():
        raise BundleError(f"Server dependency declaration missing: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    deps_list: ast.List | None = None
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "deps"
            and isinstance(stmt.value, ast.List)
        ):
            deps_list = stmt.value
            break
        if (
            isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "deps" for t in stmt.targets)
            and isinstance(stmt.value, ast.List)
        ):
            deps_list = stmt.value
            break
    if deps_list is None or not deps_list.elts:
        raise BundleError(
            f"Could not statically locate non-empty `deps` list in {path}"
        )

    parsed: list[PinnedRequirement] = []
    for idx, elt in enumerate(deps_list.elts):
        ctx = f"{path.name}:deps[{idx}]"
        if not isinstance(elt, ast.Call):
            raise BundleError(f"{ctx}: expected DependencyInfo(...) call")
        func_name = (
            elt.func.id
            if isinstance(elt.func, ast.Name)
            else elt.func.attr
            if isinstance(elt.func, ast.Attribute)
            else ""
        )
        if func_name != "DependencyInfo":
            raise BundleError(f"{ctx}: unexpected call {func_name!r}")
        kw = {k.arg: k.value for k in elt.keywords if k.arg is not None}
        pkg_node = kw.get("package_name") or (
            elt.args[0] if len(elt.args) >= 1 else None
        )
        ver_node = kw.get("version") or (elt.args[1] if len(elt.args) >= 2 else None)
        if pkg_node is None or ver_node is None:
            raise BundleError(f"{ctx}: missing package_name or version")
        raw_name = _extract_string_literal(pkg_node, f"{ctx}.package_name")
        version = _extract_string_literal(ver_node, f"{ctx}.version")
        canon, extras = _parse_req_name_and_extras(raw_name, ctx)
        parsed.append(
            PinnedRequirement(
                source="install_server_deps.py",
                raw_name=raw_name,
                canonical_name=canon,
                version=version,
                extras=extras,
            )
        )
    return parsed


def parse_standard_package_deps(path: Path) -> list[PinnedRequirement]:
    """Statically parse `chaiNNer_standard`'s `add_package(..., dependencies=[...])`."""
    if not path.is_file():
        raise BundleError(f"chaiNNer_standard declaration missing: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    deps_list: ast.List | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else ""
        )
        if func_name != "add_package":
            continue
        for kw in node.keywords:
            if kw.arg == "dependencies" and isinstance(kw.value, ast.List):
                deps_list = kw.value
                break
        if deps_list is not None:
            break
    if deps_list is None or not deps_list.elts:
        raise BundleError(
            f"Could not statically locate non-empty `dependencies` list in {path}"
        )

    parsed: list[PinnedRequirement] = []
    for idx, elt in enumerate(deps_list.elts):
        ctx = f"chaiNNer_standard:dependencies[{idx}]"
        if not isinstance(elt, ast.Call):
            raise BundleError(f"{ctx}: expected Dependency(...) call")
        func_name = (
            elt.func.id
            if isinstance(elt.func, ast.Name)
            else elt.func.attr
            if isinstance(elt.func, ast.Attribute)
            else ""
        )
        if func_name != "Dependency":
            raise BundleError(f"{ctx}: unexpected call {func_name!r}")
        kw = {k.arg: k.value for k in elt.keywords if k.arg is not None}
        pypi_node = kw.get("pypi_name")
        ver_node = kw.get("version")
        if pypi_node is None or ver_node is None:
            raise BundleError(f"{ctx}: missing pypi_name or version")
        raw_name = _extract_string_literal(pypi_node, f"{ctx}.pypi_name")
        version = _extract_string_literal(ver_node, f"{ctx}.version")
        canon, extras = _parse_req_name_and_extras(raw_name, ctx)
        parsed.append(
            PinnedRequirement(
                source="chaiNNer_standard/__init__.py",
                raw_name=raw_name,
                canonical_name=canon,
                version=version,
                extras=extras,
            )
        )
    return parsed


def collect_excluded_distribution_names(backend_src: Path) -> frozenset[str]:
    """Non-speculative excluded distributions: package_files.EXCLUDED plus optional packages."""
    excluded: set[str] = {canonicalize_name(name) for name in package_files.EXCLUDED}
    packages_dir = backend_src / "packages"
    if not packages_dir.is_dir():
        raise BundleError(f"Backend packages directory missing: {packages_dir}")
    _assert_contained_no_reparse(packages_dir, backend_src, "backend/packages")
    with os.scandir(packages_dir) as entries:
        subdirs = sorted(
            (
                Path(entry.path)
                for entry in entries
                if entry.is_dir(follow_symlinks=False)
            ),
            key=lambda p: p.name.casefold(),
        )
    for pkg_dir in subdirs:
        if pkg_dir.name in {"chaiNNer_standard", "__pycache__"}:
            continue
        init_py = pkg_dir / "__init__.py"
        if not init_py.is_file() or _is_reparse_point(init_py):
            continue
        tree = ast.parse(init_py.read_text(encoding="utf-8"), filename=str(init_py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if func_name != "Dependency":
                continue
            for kw in node.keywords:
                if kw.arg != "pypi_name":
                    continue
                try:
                    raw_val: object = ast.literal_eval(kw.value)
                except ValueError, TypeError, SyntaxError:
                    continue
                if isinstance(raw_val, str) and raw_val.strip():
                    canon, _ = _parse_req_name_and_extras(
                        raw_val.strip(), f"{pkg_dir.name}/__init__.py"
                    )
                    excluded.add(canon)
    return frozenset(excluded)


def _parse_version_strict(version_text: str, ctx: str) -> Version:
    try:
        return Version(version_text)
    except InvalidVersion as exc:
        raise BundleError(f"{ctx}: invalid PEP 440 version {version_text!r}") from exc


def _decode_pe_version_string(candidate: str, major: int, minor: int) -> str | None:
    if re.fullmatch(r"\d+\.\d+\.\d+[A-Za-z0-9._+-]*", candidate):
        four_part = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", candidate)
        if four_part is not None:
            p_maj = int(four_part.group(1))
            p_min = int(four_part.group(2))
            p_field3 = int(four_part.group(3))
            if p_maj == major and p_min == minor:
                p_micro = p_field3 // 1000 if p_field3 >= 1000 else p_field3
                return f"{p_maj}.{p_min}.{p_micro}"
            return None
        return candidate
    return None


def _detect_python_version_static(donor: Path, major: int, minor: int) -> str:
    """Detect CPython X.Y.Z purely statically without executing donor python.exe."""
    patchlevel = donor / "include" / "patchlevel.h"
    if patchlevel.is_file() and not _is_reparse_point(patchlevel):
        text = patchlevel.read_text(encoding="utf-8", errors="replace")
        match = PATCHLEVEL_VERSION_RE.search(text)
        if match is not None:
            return match.group(1)

    dll = donor / f"python{major}{minor}.dll"
    if not dll.is_file():
        raise BundleError(f"CPython donor lacks {dll.name}: {donor}")
    data = dll.read_bytes()

    # Read ProductVersion / FileVersion string from PE VS_VERSION_INFO UTF-16LE string table.
    for key_name in ("ProductVersion\x00", "FileVersion\x00"):
        key_utf16 = key_name.encode("utf-16le")
        pos = data.find(key_utf16)
        while pos != -1:
            val_start = pos + len(key_utf16)
            # VS_VERSION_INFO aligns the value on a 32-bit boundary: at most one 2-byte zero pad.
            if (
                val_start + 2 <= len(data)
                and data[val_start : val_start + 2] == b"\x00\x00"
            ):
                val_start += 2
            val_end = val_start
            while (
                val_end + 1 < len(data) and data[val_end : val_end + 2] != b"\x00\x00"
            ):
                val_end += 2
                if val_end - val_start > 128:
                    break
            candidate = (
                data[val_start:val_end].decode("utf-16le", errors="ignore").strip()
            )
            decoded = _decode_pe_version_string(candidate, major, minor)
            if decoded is not None:
                return decoded
            pos = data.find(key_utf16, pos + 2)

    # Fallback: parse VS_FIXEDFILEINFO (CPython FIELD3 = micro*1000 + level*10 + serial).
    sig_pos = data.find(VS_FIXEDFILEINFO_SIGNATURE)
    if sig_pos != -1 and sig_pos + 16 <= len(data):
        _, _, ver_ms, ver_ls = struct.unpack_from("<IIII", data, sig_pos)
        pe_major = (ver_ms >> 16) & 0xFFFF
        pe_minor = ver_ms & 0xFFFF
        pe_field3 = (ver_ls >> 16) & 0xFFFF
        pe_micro = pe_field3 // 1000 if pe_field3 >= 1000 else pe_field3
        if pe_major == major and pe_minor == minor:
            return f"{pe_major}.{pe_minor}.{pe_micro}"

    raise BundleError(
        f"Could not determine CPython version statically from {donor} "
        f"(checked include/patchlevel.h and {dll.name})"
    )


def _python_marker_env(version: str) -> dict[str, str]:
    major_minor = ".".join(version.split(".")[:2])
    return {
        "os_name": "nt",
        "sys_platform": "win32",
        "platform_machine": "AMD64",
        "platform_python_implementation": "CPython",
        "platform_system": "Windows",
        "implementation_name": "cpython",
        "python_version": major_minor,
        "python_full_version": version,
        "implementation_version": version,
    }


def _merge_root_pins(raw_pins: list[PinnedRequirement]) -> dict[str, PinnedRequirement]:
    merged: dict[str, PinnedRequirement] = {}
    for pin in raw_pins:
        existing = merged.get(pin.canonical_name)
        if existing is not None:
            if _parse_version_strict(
                existing.version, existing.source
            ) != _parse_version_strict(pin.version, pin.source):
                raise BundleError(
                    f"Conflicting backend version pins for {pin.canonical_name}: "
                    f"{existing.source} pins {existing.version}, "
                    f"{pin.source} pins {pin.version}"
                )
            merged[pin.canonical_name] = PinnedRequirement(
                source=f"{existing.source}+{pin.source}",
                raw_name=existing.raw_name,
                canonical_name=existing.canonical_name,
                version=existing.version,
                extras=existing.extras | pin.extras,
            )
        else:
            merged[pin.canonical_name] = pin
    if "chainner-pip" not in merged:
        raise BundleError(
            "install_server_deps.py no longer declares chainner-pip; review packaging pins"
        )
    return merged


def collect_root_pins_from_backend(
    backend_src: Path, expected_pip_version: str
) -> dict[str, PinnedRequirement]:
    server_path = backend_src / "dependencies/install_server_deps.py"
    standard_path = backend_src / "packages/chaiNNer_standard/__init__.py"
    return _merge_root_pins(
        [
            *parse_install_server_deps(server_path),
            *parse_standard_package_deps(standard_path),
            PinnedRequirement(
                source="lock/pip",
                raw_name="pip",
                canonical_name="pip",
                version=expected_pip_version,
                extras=frozenset(),
            ),
        ]
    )


def _reject_site_metadata_reparse(site: Path) -> None:
    """Reject symlink/junction metadata directories or core metadata files before reading."""
    with os.scandir(site) as entries:
        for entry in entries:
            if not entry.name.endswith((".dist-info", ".egg-info")):
                continue
            entry_path = Path(entry.path)
            reject_reparse(entry_path, "python-donor/metadata")
            if entry.is_dir(follow_symlinks=False):
                for meta_name in ("METADATA", "RECORD", "PKG-INFO"):
                    reject_reparse(entry_path / meta_name, "python-donor/metadata")


def fresh_install_closure(
    donor: Path,
    dists: dict[str, Any],
    root_pins: dict[str, PinnedRequirement],
    expected_python_version: str,
    excluded_names: frozenset[str],
) -> frozenset[str]:
    """The distributions of a fresh install: the root pins and their transitive
    requirements among the donor's distributions (build_editor_catalog.py reads it too)."""
    # 1. Verify all root pins (install_server_deps + chaiNNer_standard + lock-pinned pip).
    for name, pin in sorted(root_pins.items()):
        dist = dists.get(name)
        if dist is None:
            raise BundleError(
                f"CPython donor {donor} is missing required distribution {pin.raw_name}=={pin.version} "
                f"(declared by {pin.source})"
            )
        installed_ver = _parse_version_strict(dist.version, f"donor:{dist.name}")
        pinned_ver = _parse_version_strict(pin.version, f"{pin.source}:{pin.raw_name}")
        if installed_ver != pinned_ver:
            raise BundleError(
                f"CPython donor {donor} has {dist.name}=={dist.version}, "
                f"expected pinned {pin.version} (from {pin.source})"
            )

    # 2. Fixed-point transitive Requires-Dist closure under Windows CPython 3.14 markers.
    env = _python_marker_env(expected_python_version)
    selected_extras: dict[str, set[str]] = {
        name: {"", *pin.extras} for name, pin in root_pins.items()
    }
    queue: deque[str] = deque(sorted(selected_extras))
    while queue:
        current = queue.popleft()
        dist = dists[current]
        extras_for_current = selected_extras[current]
        for req_line in dist.requires or []:
            try:
                req = Requirement(req_line)
            except InvalidRequirement as exc:
                raise BundleError(
                    f"Unreadable Requires-Dist in {dist.name} ({donor}): {req_line!r}"
                ) from exc
            marker = req.marker
            if marker is not None and not any(
                marker.evaluate({**env, "extra": extra}) for extra in extras_for_current
            ):
                continue
            target = canonicalize_name(req.name)
            target_dist = dists.get(target)
            if target_dist is None:
                raise BundleError(
                    f"CPython donor {donor} lacks transitive dependency {req_line!r} "
                    f"(required by {dist.name}=={dist.version})"
                )
            if not req.specifier.contains(target_dist.version, prereleases=True):
                raise BundleError(
                    f"CPython donor {donor} has incompatible transitive dependency "
                    f"{target_dist.name}=={target_dist.version} for {req_line!r} "
                    f"(required by {dist.name}=={dist.version})"
                )
            wanted_extras = {canonicalize_name(e) for e in req.extras}
            if target not in selected_extras:
                selected_extras[target] = {"", *wanted_extras}
                queue.append(target)
            elif not wanted_extras <= selected_extras[target]:
                selected_extras[target] |= wanted_extras
                queue.append(target)

    # 3. Verify the resolved CPU closure is disjoint from repo-declared dev/oracle and optional package deps.
    selected_set = frozenset(selected_extras)
    excluded_hits = sorted(
        f"{name}=={dists[name].version}" for name in (selected_set & excluded_names)
    )
    if excluded_hits:
        raise BundleError(
            "Resolved CPU runtime closure unexpectedly includes excluded/optional "
            f"distributions: {', '.join(excluded_hits)}"
        )
    return selected_set


def _resolve_donor_distributions(
    donor: Path,
    root_pins: dict[str, PinnedRequirement],
    expected_python_version: str,
    excluded_names: frozenset[str],
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Resolve exact pinned + transitive CPU distributions and their RECORD paths."""
    donor = donor.resolve(strict=True)
    site = donor / package_files.SITE_PACKAGES
    if not site.is_dir():
        raise BundleError(f"CPython donor lacks {package_files.SITE_PACKAGES}: {donor}")
    _assert_contained_no_reparse(site, donor, "python-donor")
    _reject_site_metadata_reparse(site)

    dists = package_files.runtime_distributions(donor)
    if not dists:
        raise BundleError(f"CPython donor has no installed distributions in {site}")

    selected_set = fresh_install_closure(
        donor, dists, root_pins, expected_python_version, excluded_names
    )

    # 4. Collect RECORD-owned files for selected distributions and verify no overlap with unselected ones.
    selected_rel_map: dict[str, str] = {}
    selected_owner_paths: dict[str, set[str]] = {}

    for name in sorted(selected_set):
        dist = dists[name]
        listed = dist.files
        if listed is None:
            raise BundleError(
                f"Selected distribution {dist.name}=={dist.version} has no RECORD in {donor}"
            )
        dist_info_dirs: set[Path] = set()
        for entry in listed:
            raw_entry = Path(str(entry))
            if not raw_entry.parts or raw_entry.is_absolute() or raw_entry.drive:
                raise BundleError(
                    f"Distribution {dist.name} RECORD contains invalid path: {entry!r}"
                )
            logical = Path(os.path.normpath(site / raw_entry))
            try:
                rel_from_donor = logical.relative_to(donor).as_posix()
            except ValueError as exc:
                raise BundleError(
                    f"Distribution {dist.name} RECORD path escapes donor {donor}: {entry}"
                ) from exc
            if _is_cache_relative(rel_from_donor):
                continue
            if not logical.is_file():
                raise BundleError(
                    f"Distribution {dist.name} RECORD lists missing file: {logical}"
                )
            _assert_contained_no_reparse(logical, donor, f"RECORD:{dist.name}")
            folded = rel_from_donor.casefold()
            selected_rel_map.setdefault(folded, rel_from_donor)
            if not raw_entry.parts[0].endswith((".dist-info", ".egg-info")):
                selected_owner_paths.setdefault(folded, set()).add(name)
            elif raw_entry.parts[0].endswith(".dist-info"):
                dist_info_dirs.add(site / raw_entry.parts[0])

        # Ensure complete .dist-info metadata (e.g. RECORD, METADATA, REQUESTED, INSTALLER, licenses).
        if not dist_info_dirs:
            raise BundleError(
                f"Selected distribution {dist.name}=={dist.version} has no .dist-info directory in RECORD"
            )
        for info_dir in sorted(dist_info_dirs):
            _assert_contained_no_reparse(info_dir, donor, f"dist-info:{dist.name}")
            for meta_rel in _walk_checked(info_dir, package_files.cache_skip):
                meta_path = info_dir / meta_rel
                if _is_cache_relative(meta_rel):
                    continue
                _assert_contained_no_reparse(meta_path, donor, f"dist-info:{dist.name}")
                rel_from_donor = meta_path.relative_to(donor).as_posix()
                selected_rel_map.setdefault(rel_from_donor.casefold(), rel_from_donor)

    # Check that no unselected donor distribution shares a non-metadata file with selected ones.
    shared_conflicts: list[str] = []
    for name, dist in sorted(dists.items()):
        if name in selected_set:
            continue
        for entry in dist.files or []:
            raw_entry = Path(str(entry))
            if not raw_entry.parts or raw_entry.is_absolute() or raw_entry.drive:
                continue
            if raw_entry.parts[0].endswith((".dist-info", ".egg-info")):
                continue
            logical = Path(os.path.normpath(site / raw_entry))
            try:
                rel_from_donor = logical.relative_to(donor).as_posix()
            except ValueError:
                continue
            if _is_cache_relative(rel_from_donor):
                continue
            folded = rel_from_donor.casefold()
            if folded in selected_owner_paths:
                owners = ", ".join(sorted(selected_owner_paths[folded]))
                shared_conflicts.append(
                    f"{rel_from_donor} (selected: {owners}; unselected: {name})"
                )
    if shared_conflicts:
        raise BundleError(
            "Donor site-packages has file-ownership conflicts with unselected distributions: "
            + "; ".join(shared_conflicts[:10])
        )

    # Verify core pip and chainner_pip runtime modules required by `python -m pip` and dependencies/store.py.
    required_site_modules = (
        f"{package_files.SITE_PACKAGES}/pip/__init__.py",
        f"{package_files.SITE_PACKAGES}/pip/__main__.py",
        f"{package_files.SITE_PACKAGES}/pip/_vendor/packaging/version.py",
        f"{package_files.SITE_PACKAGES}/pip/_vendor/packaging/requirements.py",
        f"{package_files.SITE_PACKAGES}/chainner_pip/__init__.py",
        f"{package_files.SITE_PACKAGES}/chainner_pip/__main__.py",
    )
    missing_modules = [
        rel for rel in required_site_modules if rel.casefold() not in selected_rel_map
    ]
    if missing_modules:
        raise BundleError(
            "Resolved donor site-packages closure lacks required pip/chainner_pip runtime files: "
            + ", ".join(missing_modules)
        )

    selected_versions = {name: dists[name].version for name in sorted(selected_set)}
    excluded_donor_versions = {
        name: dists[name].version for name in sorted(set(dists) - selected_set)
    }
    rel_files = sorted(selected_rel_map.values())
    return selected_versions, excluded_donor_versions, rel_files


def _plan_python_runtime(
    donor: Path,
    root_pins: dict[str, PinnedRequirement],
    expected_python_version: str,
    lock_sha256: str,
    excluded_names: frozenset[str],
) -> tuple[list[PlannedFile], dict[str, object]]:
    reject_reparse(donor, "python-donor")
    if not donor.is_dir():
        raise BundleError(f"CPython donor directory not found: {donor}")
    donor = donor.resolve(strict=True)

    expected_ver = _parse_version_strict(expected_python_version, "lock/interpreter")
    major, minor = expected_ver.major, expected_ver.minor
    if (major, minor) < (3, 14):
        raise BundleError(
            f"Lock CPython version must be 3.14 or newer, got {expected_python_version}"
        )

    detected_version = _detect_python_version_static(donor, major, minor)
    if detected_version != expected_python_version:
        raise BundleError(
            f"CPython donor {donor} is {detected_version}, expected {expected_python_version}"
        )

    dll_name = f"python{major}{minor}.dll"
    zip_name = f"python{major}{minor}.zip"
    for required_root in ("python.exe", "pythonw.exe", "python3.dll", dll_name):
        candidate = donor / required_root
        _assert_contained_no_reparse(candidate, donor, "python-donor")
        assert_regular_pe(candidate, f"python-donor/{required_root}")

    for required_dir in ("DLLs", "Lib"):
        sub = donor / required_dir
        _assert_contained_no_reparse(sub, donor, "python-donor")
        if not sub.is_dir():
            raise BundleError(f"CPython donor lacks {required_dir}/ directory: {donor}")

    # Collect allowed root files (interpreters, core DLLs, vcruntime*, LICENSE/LICENSE.txt).
    root_files: list[str] = []
    has_vcruntime = False
    has_license = False
    with os.scandir(donor) as donor_entries:
        scanned = sorted(donor_entries, key=lambda e: e.name.casefold())
    for entry in scanned:
        entry_path = Path(entry.path)
        if _is_reparse_point(entry_path):
            raise BundleError(f"python-donor: refusing reparse point: {entry_path}")
        if not entry.is_file(follow_symlinks=False):
            continue
        low = entry.name.lower()
        include = (
            low in PYTHON_ROOT_FIXED_NAMES
            or low in {dll_name.lower(), zip_name.lower()}
            or (low.endswith(".dll") and low.startswith(PYTHON_ROOT_DLL_PREFIXES))
        )
        if not include:
            continue
        if low.startswith("vcruntime") and low.endswith(".dll"):
            has_vcruntime = True
        if low in {"license", "license.txt"}:
            has_license = True
        root_files.append(entry.name)

    if not has_vcruntime:
        raise BundleError(f"CPython donor {donor} lacks vcruntime*.dll at its root")
    if not has_license:
        raise BundleError(
            f"CPython donor {donor} lacks LICENSE or LICENSE.txt at its root"
        )

    # Collect DLLs/ (skipping caches, PDBs, import libs) via package_files.walk.
    dll_files = [
        f"DLLs/{rel}"
        for rel in _walk_checked(donor / "DLLs", package_files.cache_skip)
        if not _is_cache_relative(rel)
        and PurePosixPath(rel).suffix.lower() not in {".pdb", ".lib"}
    ]

    # Collect stdlib Lib/ excluding Lib/site-packages/ and all bytecode caches.
    def stdlib_skip(relative: str, is_dir: bool) -> bool:
        if is_dir and relative.casefold() == "site-packages":
            return True
        if package_files.cache_skip(relative, is_dir):
            return True
        return not is_dir and _is_cache_relative(relative)

    stdlib_files = [f"Lib/{rel}" for rel in _walk_checked(donor / "Lib", stdlib_skip)]

    # Resolve selected CPU site-packages + RECORD-listed Scripts files.
    dist_versions, excluded_donor_versions, record_files = _resolve_donor_distributions(
        donor, root_pins, expected_python_version, excluded_names
    )

    all_donor_rels: dict[str, str] = {}
    for rel in [*root_files, *dll_files, *stdlib_files, *record_files]:
        folded = rel.casefold()
        if folded not in all_donor_rels:
            all_donor_rels[folded] = rel

    planned: list[PlannedFile] = []
    for rel in sorted(all_donor_rels.values()):
        src = _assert_contained_no_reparse(donor / rel, donor, "python-donor")
        planned.append(
            PlannedFile(
                destination_rel=RUNTIME_PREFIX + rel,
                source_path=src,
                inline_bytes=None,
            )
        )

    runtime_meta: dict[str, object] = {
        "interpreter_version": detected_version,
        "pip_version": dist_versions["pip"],
        "chainner_pip_version": dist_versions["chainner-pip"],
        "lock_sha256": lock_sha256,
        "donor": str(donor),
        "root_pins": {name: pin.version for name, pin in sorted(root_pins.items())},
        "distributions": dist_versions,
        "distribution_count": len(dist_versions),
        "excluded_donor_distributions": excluded_donor_versions,
        "file_count": len(planned),
    }
    return planned, runtime_meta


def resolve_gui_exe(gui_exe: Path | None, gui_build_dir: Path | None) -> Path:
    if gui_exe is not None:
        reject_reparse(gui_exe, "gui-exe")
        assert_regular_pe(gui_exe, "gui-exe")
        return gui_exe.resolve(strict=True)
    assert gui_build_dir is not None
    reject_reparse(gui_build_dir, "gui-build-dir")
    if not gui_build_dir.is_dir():
        raise BundleError(f"GUI build directory not found: {gui_build_dir}")
    gui_build_dir = gui_build_dir.resolve(strict=True)
    candidate = gui_build_dir / EXECUTABLE_NAME
    if not os.path.lexists(candidate):
        raise BundleError(
            f"GUI build directory {gui_build_dir} lacks built executable ({EXECUTABLE_NAME})"
        )
    _assert_contained_no_reparse(candidate, gui_build_dir, "gui-build-dir")
    assert_regular_pe(candidate, "gui-exe")
    return candidate.resolve(strict=True)


def _resolve_native_artifacts(native_bin_dir: Path) -> dict[str, Path]:
    """Locate the exact 3 native artifacts inside native_bin_dir unambiguously."""
    reject_reparse(native_bin_dir, "native-bin-dir")
    if not native_bin_dir.is_dir():
        raise BundleError(f"Native binary directory not found: {native_bin_dir}")
    native_bin_dir = native_bin_dir.resolve(strict=True)

    candidate_map: dict[str, tuple[str, ...]] = {
        "nodes/impl/chainner_native.dll": (
            "nodes/impl/chainner_native.dll",
            "chainner_native.dll",
        ),
        "nodes/impl/_chainner_graph.pyd": (
            "nodes/impl/_chainner_graph.pyd",
            "_chainner_graph.pyd",
        ),
        "chainner_ext/chainner_ext.pyd": (
            "chainner_ext/chainner_ext.pyd",
            "chainner_ext.pyd",
        ),
    }

    resolved: dict[str, Path] = {}
    for dest_rel in REQUIRED_NATIVE_ARTIFACTS:
        found: list[Path] = []
        seen_resolved: set[Path] = set()
        for rel_candidate in candidate_map[dest_rel]:
            cand = native_bin_dir / rel_candidate
            if os.path.lexists(cand):
                real = _assert_contained_no_reparse(
                    cand, native_bin_dir, f"native-bin-dir/{dest_rel}"
                )
                if real.is_file() and real not in seen_resolved:
                    seen_resolved.add(real)
                    found.append(real)
        if not found:
            tried = ", ".join(candidate_map[dest_rel])
            raise BundleError(
                f"Native binary directory {native_bin_dir} is missing {dest_rel} "
                f"(checked: {tried})"
            )
        if len(found) > 1:
            raise BundleError(
                f"Ambiguous copies of {dest_rel} in {native_bin_dir}: "
                + ", ".join(str(p) for p in found)
            )
        assert_regular_pe(found[0], f"native-artifact:{dest_rel}")
        resolved[dest_rel] = found[0]
    return resolved


def _is_exact_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_catalog_bytes(raw: bytes, label: str) -> dict[str, object]:
    """Validate offline node-catalog.json including embedded runSemantics."""
    try:
        text = raw.decode("utf-8-sig")
        parsed: object = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"{label}: invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BundleError(f"{label}: root must be a JSON object")

    if "complete" in parsed and parsed["complete"] is not True:
        raise BundleError(
            f"{label}: refusing incomplete /nodes capture (complete != true)"
        )

    nodes = parsed.get("nodes")
    categories = parsed.get("categories")
    if not isinstance(nodes, list) or not nodes:
        raise BundleError(f"{label}: requires non-empty 'nodes' array")
    if not isinstance(categories, list) or not categories:
        raise BundleError(f"{label}: requires non-empty 'categories' array")

    schema_ids: set[str] = set()
    for idx, entry in enumerate(nodes):
        if not isinstance(entry, dict):
            raise BundleError(f"{label}: nodes[{idx}] must be a JSON object")
        sid = entry.get("schemaId")
        if not isinstance(sid, str) or not sid.strip():
            raise BundleError(
                f"{label}: nodes[{idx}].schemaId must be a non-empty string"
            )
        schema_ids.add(sid)

    staged_edit_only_count = 0
    editor_meta = parsed.get("editorCatalog")
    if editor_meta is not None:
        if not isinstance(editor_meta, dict):
            raise BundleError(f"{label}: 'editorCatalog' must be a JSON object")
        if "formatVersion" in editor_meta:
            ed_fv: object = editor_meta["formatVersion"]
            if not _is_exact_int(ed_fv) or ed_fv != 1:
                raise BundleError(f"{label}: unsupported editorCatalog.formatVersion")
        if "releaseVersion" in editor_meta and not isinstance(
            editor_meta["releaseVersion"], str
        ):
            raise BundleError(f"{label}: editorCatalog.releaseVersion must be a string")
        if "stagedEditOnlySchemaIds" in editor_meta:
            staged = editor_meta["stagedEditOnlySchemaIds"]
            if not isinstance(staged, list):
                raise BundleError(
                    f"{label}: editorCatalog.stagedEditOnlySchemaIds must be an array"
                )
            for item in staged:
                if not isinstance(item, str) or not item or item not in schema_ids:
                    raise BundleError(
                        f"{label}: editorCatalog.stagedEditOnlySchemaIds contains unknown/invalid schemaId {item!r}"
                    )
            staged_edit_only_count = len(staged)

    # Embedded runSemantics is mandatory for native Experimental offline bundles.
    run_sem = parsed.get("runSemantics")
    if not isinstance(run_sem, dict):
        raise BundleError(
            f"{label}: missing required embedded 'runSemantics' object; generate it with "
            "`node native/app/tools/extract_run_semantics.cjs --input <raw-catalog.json> "
            "--embed-into <catalog.json>`"
        )
    sem_fv: object = run_sem.get("formatVersion")
    if not _is_exact_int(sem_fv) or sem_fv != 1:
        raise BundleError(f"{label}: runSemantics.formatVersion must be integer 1")
    sem_schemas = run_sem.get("schemas")
    if not isinstance(sem_schemas, dict) or not sem_schemas:
        raise BundleError(f"{label}: runSemantics.schemas must be a non-empty object")

    for sid, sem_entry in sem_schemas.items():
        if not isinstance(sid, str) or not sid or not isinstance(sem_entry, dict):
            raise BundleError(f"{label}: malformed runSemantics entry {sid!r}")
        shape = sem_entry.get("shape")
        if not isinstance(shape, str) or MD5_HEX_RE.fullmatch(shape) is None:
            raise BundleError(
                f"{label}: runSemantics[{sid!r}].shape must be a 32-char lowercase MD5 hex string"
            )
        if "passthrough" not in sem_entry:
            raise BundleError(f"{label}: runSemantics[{sid!r}] missing 'passthrough'")
        passthrough = sem_entry["passthrough"]
        if passthrough is not None:
            if not isinstance(passthrough, list) or not passthrough:
                raise BundleError(
                    f"{label}: runSemantics[{sid!r}].passthrough must be null or non-empty list"
                )
            seen_outputs: set[int] = set()
            for pair in passthrough:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise BundleError(
                        f"{label}: runSemantics[{sid!r}].passthrough has invalid [outputId, inputId] pair"
                    )
                out_id: object = pair[0]
                in_id: object = pair[1]
                if not _is_exact_int(out_id) or not _is_exact_int(in_id):
                    raise BundleError(
                        f"{label}: runSemantics[{sid!r}].passthrough has invalid [outputId, inputId] pair"
                    )
                if out_id in seen_outputs:
                    raise BundleError(
                        f"{label}: runSemantics[{sid!r}].passthrough duplicates output ID {out_id}"
                    )
                seen_outputs.add(out_id)

    missing_sem = sorted(schema_ids - set(sem_schemas))
    if missing_sem:
        raise BundleError(
            f"{label}: runSemantics is missing {len(missing_sem)} node schema(s), "
            f"e.g. {', '.join(missing_sem[:10])}"
        )

    return {
        "node_count": len(schema_ids),
        "category_count": len(categories),
        "run_semantics_count": len(sem_schemas),
        "staged_edit_only_count": staged_edit_only_count,
    }


def _build_synthetic_gradient_example_bytes() -> bytes:
    """Deterministic migration-47 Gradient to PNG.chn matching native/app/tests/app_core_tests.cpp."""
    grad_id = "11111111-1111-4111-8111-111111111111"
    save_id = "22222222-2222-4222-8222-222222222222"
    view_id = "33333333-3333-4333-8333-333333333333"
    content: dict[str, object] = {
        "nodes": [
            {
                "data": {
                    "schemaId": "chainner:image:create_gradient",
                    "inputData": {
                        "0": 32,
                        "1": 24,
                        "2": 0,
                        "3": "Horizontal",
                        "4": 45,
                        "5": 100,
                        "6": 0,
                        "7": 100,
                        "8": 0,
                        "9": '{"kind":"rgba","values":[0.12,0.28,0.68,1]}',
                        "10": '{"kind":"rgba","values":[0.92,0.52,0.18,1]}',
                    },
                    "id": grad_id,
                },
                "id": grad_id,
                "position": {"x": 80, "y": 120},
                "type": "regularNode",
                "selected": False,
                "height": 320,
                "width": 260,
            },
            {
                "data": {
                    "schemaId": "chainner:image:save",
                    "inputData": {
                        "3": "gradient",
                        "4": "png",
                    },
                    "id": save_id,
                },
                "id": save_id,
                "position": {"x": 460, "y": 60},
                "type": "regularNode",
                "selected": False,
                "height": 300,
                "width": 260,
            },
            {
                "data": {
                    "schemaId": "chainner:image:view",
                    "inputData": {},
                    "id": view_id,
                },
                "id": view_id,
                "position": {"x": 460, "y": 420},
                "type": "regularNode",
                "selected": False,
                "height": 240,
                "width": 240,
            },
        ],
        "edges": [
            {
                "id": "44444444-4444-4444-8444-444444444441",
                "sourceHandle": f"{grad_id}-0",
                "targetHandle": f"{save_id}-0",
                "source": grad_id,
                "target": save_id,
                "type": "main",
                "animated": False,
                "data": {},
            },
            {
                "id": "44444444-4444-4444-8444-444444444442",
                "sourceHandle": f"{grad_id}-0",
                "targetHandle": f"{view_id}-0",
                "source": grad_id,
                "target": view_id,
                "type": "main",
                "animated": False,
                "data": {},
            },
        ],
        "viewport": {"x": 0, "y": 0, "zoom": 1},
    }
    content_json = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    checksum = hashlib.md5(content_json.encode("utf-8")).hexdigest()
    envelope: dict[str, object] = {
        "version": "0.25.0",
        "content": content,
        "timestamp": "2026-01-01T00:00:00.000Z",
        "checksum": checksum,
        "migration": 47,
    }
    return (
        json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def validate_example_chn_bytes(raw: bytes, label: str) -> None:
    try:
        parsed: object = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"{label}: invalid UTF-8 JSON chain file: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BundleError(f"{label}: root must be a JSON object")
    version = parsed.get("version")
    migration = parsed.get("migration")
    content = parsed.get("content")
    if not isinstance(version, str) or not version.strip():
        raise BundleError(f"{label}: missing non-empty 'version' string")
    if not _is_exact_int(migration) or migration < 31:
        raise BundleError(f"{label}: invalid or legacy 'migration' value {migration!r}")
    if not isinstance(content, dict):
        raise BundleError(f"{label}: missing 'content' object")
    nodes = content.get("nodes")
    edges = content.get("edges")
    if not isinstance(nodes, list) or not nodes:
        raise BundleError(f"{label}: content.nodes must be a non-empty array")
    if not isinstance(edges, list):
        raise BundleError(f"{label}: content.edges must be an array")


def plan_tracked_repo_assets(
    repo_root: Path,
    native_artifacts: dict[str, Path],
) -> list[PlannedFile]:
    planned: list[PlannedFile] = []

    # 1. Original LICENSE at bundle root.
    license_src = _assert_contained_no_reparse(
        repo_root / "LICENSE", repo_root, "LICENSE"
    )
    if not license_src.is_file() or license_src.stat().st_size == 0:
        raise BundleError(f"Repository root LICENSE missing or empty: {license_src}")
    planned.append(PlannedFile("LICENSE", license_src, None))

    # 2. All 3 tracked font families & licenses under src/public/fonts/.
    fonts_root = repo_root / "src/public/fonts"
    tracked_fonts = git_tracked_files(repo_root, "src/public/fonts")
    tracked_font_set = set(tracked_fonts)
    missing_fonts = [rel for rel in REQUIRED_FONT_ASSETS if rel not in tracked_font_set]
    if missing_fonts:
        raise BundleError(
            "Tracked src/public/fonts is missing required font/license assets: "
            + ", ".join(missing_fonts)
        )
    for rel in tracked_fonts:
        src = _assert_contained_no_reparse(fonts_root / rel, fonts_root, f"fonts/{rel}")
        if not src.is_file():
            raise BundleError(f"Tracked font asset missing on disk: {src}")
        planned.append(PlannedFile(f"resources/fonts/{rel}", src, None))

    # 3. Tracked attribution & third-party license notices.
    for dest_rel, repo_rel in sorted(NOTICE_SOURCES.items()):
        src = _assert_contained_no_reparse(repo_root / repo_rel, repo_root, dest_rel)
        if not src.is_file() or src.stat().st_size == 0:
            raise BundleError(f"Tracked notice missing or empty: {src}")
        planned.append(PlannedFile(dest_rel, src, None))

    # 4. Tracked stock locale assets under src/common/locales/.
    locales_root = repo_root / "src/common/locales"
    tracked_locales = git_tracked_files(repo_root, "src/common/locales")
    tracked_locale_set = set(tracked_locales)
    missing_locales = [
        rel for rel in REQUIRED_LOCALE_ASSETS if rel not in tracked_locale_set
    ]
    if missing_locales:
        raise BundleError(
            "Tracked src/common/locales is missing required locale files: "
            + ", ".join(missing_locales)
        )
    for rel in tracked_locales:
        src = _assert_contained_no_reparse(
            locales_root / rel, locales_root, f"locales/{rel}"
        )
        if not src.is_file():
            raise BundleError(f"Tracked locale file missing on disk: {src}")
        try:
            locale_obj: object = json.loads(src.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BundleError(f"Invalid locale JSON {src}: {exc}") from exc
        if not isinstance(locale_obj, dict):
            raise BundleError(f"Locale JSON root must be an object: {src}")
        planned.append(PlannedFile(f"resources/locales/{rel}", src, None))

    # 5. Tracked backend/src files (zero stray binaries, zero caches) + the given native
    #    artifacts (this stager's exact 3; the release driver's whole set).
    backend_root = repo_root / "backend/src"
    tracked_backend = git_tracked_files(repo_root, "backend/src")
    tracked_backend_set = set(tracked_backend)
    for required_tracked in (
        "run.py",
        "server_host.py",
        "server.py",
        "nodes/impl/chainner_native.LICENSE.txt",
        "dependencies/install_server_deps.py",
        "dependencies/store.py",
        "packages/chaiNNer_standard/__init__.py",
    ):
        if required_tracked not in tracked_backend_set:
            raise BundleError(
                f"Tracked backend/src is missing required file: {required_tracked}"
            )

    for rel in tracked_backend:
        if _is_cache_relative(rel):
            raise BundleError(
                f"Tracked backend/src unexpectedly contains cache file: {rel}"
            )
        if rel in package_files.LINUX_ONLY_TRACKED:
            # Only Linux loads it: the Windows package leaves it out
            continue
        if (
            PurePosixPath(rel).suffix.lower() in {".dll", ".pyd"}
            and rel not in package_files.WINDOWS_ONLY_TRACKED
        ):
            raise BundleError(
                f"Tracked backend/src unexpectedly contains native DLL/PYD: {rel}"
            )
        src = _assert_contained_no_reparse(
            backend_root / rel, backend_root, f"backend/{rel}"
        )
        if not src.is_file():
            raise BundleError(f"Tracked backend file missing on disk: {src}")
        planned.append(PlannedFile(BACKEND_PREFIX + rel, src, None))

    for rel, source in sorted(native_artifacts.items()):
        planned.append(PlannedFile(BACKEND_PREFIX + rel, source, None))

    return planned


def _check_fresh_destination(destination: Path) -> None:
    """Require destination to be absent or an empty verified ordinary directory."""
    if destination == destination.parent:
        raise BundleError(
            f"Output directory cannot be a filesystem root: {destination}"
        )
    reject_reparse(destination, "output")
    if not os.path.lexists(destination):
        return
    if not destination.is_dir():
        raise BundleError(f"Output path exists and is not a directory: {destination}")
    if any(destination.iterdir()):
        raise BundleError(
            f"Refusing non-empty output directory {destination}; "
            "stage into a fresh absent or empty directory so existing files stay untouched"
        )


def _validate_no_aliasing(
    destination: Path,
    repo_root: Path,
    gui_exe: Path,
    gui_build_dir: Path | None,
    python_donor: Path,
    stock_runtime_dir: Path,
    native_bin_dir: Path,
    catalog: Path,
    example_chn: Path | None,
) -> None:
    _check_fresh_destination(destination)

    # Check existing ancestor directly above destination for reparse point.
    parent = destination.parent
    while not os.path.lexists(parent) and parent != parent.parent:
        parent = parent.parent
    reject_reparse(parent, "output-parent")

    dest_key = _norm_key(destination)
    repo_key = _norm_key(repo_root)
    if dest_key == repo_key or dest_key in repo_key.parents:
        raise BundleError(
            f"Output directory {destination} cannot equal or contain repository root {repo_root}"
        )

    protected_sources: list[tuple[str, Path]] = [
        ("gui-exe", gui_exe),
        ("python-donor", python_donor),
        ("stock-runtime-dir", stock_runtime_dir),
        ("native-bin-dir", native_bin_dir),
        ("catalog", catalog),
        ("repo:LICENSE", repo_root / "LICENSE"),
        ("repo:backend", repo_root / "backend"),
        ("repo:src", repo_root / "src"),
        ("repo:native/app", repo_root / "native/app"),
        ("repo:native/tools", repo_root / "native/tools"),
        ("repo:native/third_party", repo_root / "native/third_party"),
        ("repo:.git", repo_root / ".git"),
    ]
    if gui_build_dir is not None:
        protected_sources.append(("gui-build-dir", gui_build_dir))
    if example_chn is not None:
        protected_sources.append(("example-chn", example_chn))

    for label, source in protected_sources:
        if _paths_overlap(destination, source):
            raise BundleError(
                f"Output directory {destination} overlaps read-only input {label} ({source})"
            )


def write_planned_file(
    item: tuple[PlannedFile, Path],
) -> tuple[str, dict[str, object]]:
    planned, stage_root = item
    target = stage_root / planned.destination_rel
    if planned.source_path is not None:
        _, digest, length = package_files.copy_verified(
            (planned.source_path, target, False)
        )
    else:
        assert planned.inline_bytes is not None
        data = planned.inline_bytes
        digest = package_files.sha(data)
        package_files.replace_verified(target, data, digest)
        length = len(data)
    return planned.destination_rel, {"sha256": digest, "bytes": length}


def _verify_swiftshader(
    bundle_dir: Path, manifest: dict[str, Any], recorded_files: dict[str, Any]
) -> dict[str, object]:
    pair = {SWIFTSHADER_ICD_REL, SWIFTSHADER_DLL_REL}
    if {
        path
        for path in recorded_files
        if path.casefold().startswith(SWIFTSHADER_PREFIX)
    } != pair:
        raise BundleError(
            f"Bundle must contain exactly the ICD manifest and DLL in {SWIFTSHADER_PREFIX}"
        )
    if (
        SWIFTSHADER_NOTICE_REL not in recorded_files
        or CHROMIUM_NOTICE_ZIP_REL not in recorded_files
    ):
        raise BundleError("Bundle is missing the SwiftShader notices")
    if (bundle_dir / SWIFTSHADER_NOTICE_REL).stat().st_size == 0:
        raise BundleError("Bundle SwiftShader packaging notice is empty")
    icd = bundle_dir / SWIFTSHADER_ICD_REL
    _validate_swiftshader_icd(icd.read_bytes(), str(icd))
    assert_regular_pe(
        bundle_dir / SWIFTSHADER_DLL_REL, SWIFTSHADER_DLL_REL, x64_dll=True
    )

    notice_path = bundle_dir / CHROMIUM_NOTICE_ZIP_REL
    try:
        with zipfile.ZipFile(notice_path) as archive:
            entries = archive.infolist()
            if len(entries) != 1 or entries[0].filename != CHROMIUM_NOTICE_NAME:
                raise BundleError(
                    f"{notice_path}: expected only {CHROMIUM_NOTICE_NAME}"
                )
            if entries[0].compress_type != zipfile.ZIP_DEFLATED:
                raise BundleError(
                    f"{notice_path}: expected a DEFLATE-compressed notice"
                )
            notice_record = _chromium_notice_record(
                archive.read(entries[0]), str(notice_path)
            )
    except zipfile.BadZipFile as exc:
        raise BundleError(f"{notice_path}: invalid notice ZIP: {exc}") from exc
    verified: dict[str, object] = {"swiftshader": {"upstream_notice": notice_record}}
    if verified != manifest.get("graphics"):
        raise BundleError(
            "The uncompressed Chromium notice disagrees with the bundle manifest"
        )
    return verified


def verify_bundle_tree(
    bundle_dir: Path,
    *,
    allow_runtime_state: bool = False,
    workers: int = 8,
) -> dict[str, object]:
    """Independently verify recorded files, software graphics, catalog semantics, and Python closure."""
    reject_reparse(bundle_dir, "bundle")
    if not bundle_dir.is_dir():
        raise BundleError(f"Bundle directory not found: {bundle_dir}")
    bundle_dir = bundle_dir.resolve(strict=True)

    manifest_path = bundle_dir / MANIFEST_NAME
    _assert_contained_no_reparse(manifest_path, bundle_dir, "bundle-manifest")
    if not manifest_path.is_file():
        raise BundleError(f"Bundle manifest missing: {manifest_path}")
    manifest_raw: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest_raw, dict):
        raise BundleError(
            f"Bundle manifest root must be a JSON object: {manifest_path}"
        )
    manifest: dict[str, Any] = manifest_raw
    schema = manifest.get("schema")
    if (
        schema not in (LEGACY_SCHEMA, LEGACY_V2_SCHEMA, SCHEMA)
        or manifest.get("state") != "complete"
    ):
        raise BundleError(
            f"Bundle manifest has unexpected schema/state: "
            f"{manifest.get('schema')!r} / {manifest.get('state')!r}"
        )

    recorded_files = manifest.get("files")
    if not isinstance(recorded_files, dict) or not recorded_files:
        raise BundleError(
            f"Bundle manifest has empty/invalid 'files' map: {manifest_path}"
        )

    # 1. Walk whole bundle via package_files.walk (refuses reparse points) and verify exact inventory.
    def runtime_state_skip(relative: str, is_dir: bool) -> bool:
        if is_dir and relative == "settings.json":
            raise BundleError(f"Expected a regular file at {bundle_dir / relative}")
        if not allow_runtime_state:
            return False
        head = PurePosixPath(relative).parts[0].casefold()
        return is_dir and head == "backend-storage"

    present = set(_walk_checked(bundle_dir, runtime_state_skip))
    expected_paths = set(recorded_files) | {MANIFEST_NAME}
    missing = sorted(expected_paths - present)
    extra = sorted(present - expected_paths)
    if allow_runtime_state:
        extra = [
            rel
            for rel in extra
            if not _is_cache_relative(rel)
            and not (
                rel == "settings.json"
                and stat.S_ISREG((bundle_dir / rel).lstat().st_mode)
            )
        ]
    if missing or extra:
        raise BundleError(
            f"Bundle file inventory mismatch in {bundle_dir}: "
            f"missing={missing[:10]}, unexpected={extra[:10]}"
        )

    # 2. Independently verify SHA-256 and byte length for every recorded file.
    def check_entry(item: tuple[str, object]) -> str | None:
        rel, rec = item
        if not isinstance(rec, dict):
            return f"manifest:{rel}"
        path = bundle_dir / rel
        if not path.is_file():
            return f"missing:{rel}"
        if path.stat().st_size != rec.get("bytes"):
            return f"size:{rel}"
        if package_files.hash_file(path) != rec.get("sha256"):
            return f"sha256:{rel}"
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        mismatches = [
            err
            for err in pool.map(check_entry, sorted(recorded_files.items()))
            if err is not None
        ]
    if mismatches:
        raise BundleError(
            f"Bundle file integrity check failed ({len(mismatches)} mismatch(es)): "
            + ", ".join(mismatches[:10])
        )

    # 3. Verify zero cache leakage inside fresh bundle.
    if not allow_runtime_state:
        caches = sorted(rel for rel in recorded_files if _is_cache_relative(rel))
        if caches:
            raise BundleError(
                f"Bundle contains bytecode/numba cache files: {caches[:10]}"
            )

    # 4. Verify required root executable, LICENSE, example, catalog, fonts, notices, locales.
    gui_meta = manifest.get("gui")
    executable = gui_meta.get("destination") if isinstance(gui_meta, dict) else None
    if (
        not isinstance(gui_meta, dict)
        or executable not in (EXECUTABLE_NAME, LEGACY_EXECUTABLE_NAME)
        or executable not in recorded_files
    ):
        raise BundleError(
            f"Bundle manifest 'gui' names no recorded executable: {executable!r}"
        )
    assert_regular_pe(bundle_dir / executable, executable)
    if (bundle_dir / "LICENSE").stat().st_size == 0:
        raise BundleError("Bundle LICENSE is empty")
    validate_example_chn_bytes(
        (bundle_dir / EXAMPLE_REL).read_bytes(), f"{bundle_dir}/{EXAMPLE_REL}"
    )
    catalog_info = validate_catalog_bytes(
        (bundle_dir / CATALOG_REL).read_bytes(), f"{bundle_dir}/{CATALOG_REL}"
    )

    for rel in REQUIRED_FONT_ASSETS:
        if f"resources/fonts/{rel}" not in recorded_files:
            raise BundleError(
                f"Bundle missing required font/license asset: resources/fonts/{rel}"
            )
    for dest_rel in NOTICE_SOURCES:
        if dest_rel not in recorded_files:
            # Older v3 editors predate the ETA data. New builds also embed its notice in the executable.
            if dest_rel == RELATIVE_TIME_NOTICE:
                continue
            if dest_rel in FILTER_LIBRARY_NOTICE_SOURCES:
                continue
            # Bundles staged before the documentation search port carry no MiniSearch notice.
            if dest_rel == DOCS_SEARCH_NOTICE:
                continue
            if schema != SCHEMA and dest_rel in UNICODE_NOTICE_SOURCES:
                continue
            raise BundleError(f"Bundle missing required notice: {dest_rel}")
        if (bundle_dir / dest_rel).stat().st_size == 0:
            raise BundleError(f"Bundle notice is empty: {dest_rel}")
    for rel in REQUIRED_LOCALE_ASSETS:
        if f"resources/locales/{rel}" not in recorded_files:
            raise BundleError(
                f"Bundle missing required locale asset: resources/locales/{rel}"
            )
    graphics = (
        _verify_swiftshader(bundle_dir, manifest, recorded_files)
        if schema in (LEGACY_V2_SCHEMA, SCHEMA)
        else None
    )

    # 5. Verify resources/src has exact 3 native DLL/PYD artifacts and no other DLL/PYD.
    backend_binaries = sorted(
        rel.removeprefix(BACKEND_PREFIX)
        for rel in recorded_files
        if rel.startswith(BACKEND_PREFIX)
        and PurePosixPath(rel).suffix.lower() in {".dll", ".pyd"}
    )
    if backend_binaries != sorted(REQUIRED_NATIVE_ARTIFACTS):
        raise BundleError(
            "Bundle resources/src native DLL/PYD set does not match the exact 3 required "
            f"artifacts: got {backend_binaries}, expected {sorted(REQUIRED_NATIVE_ARTIFACTS)}"
        )
    for rel in REQUIRED_NATIVE_ARTIFACTS:
        assert_regular_pe(bundle_dir / BACKEND_PREFIX / rel, f"bundle:{rel}")

    # Verify manifest summary digests match manifest["files"] records.
    if (
        gui_meta.get("sha256") != recorded_files[executable]["sha256"]
        or gui_meta.get("bytes") != recorded_files[executable]["bytes"]
    ):
        raise BundleError("Bundle manifest 'gui' record disagrees with 'files'")
    cat_meta = manifest.get("catalog")
    if (
        not isinstance(cat_meta, dict)
        or cat_meta.get("sha256") != recorded_files[CATALOG_REL]["sha256"]
        or cat_meta.get("bytes") != recorded_files[CATALOG_REL]["bytes"]
    ):
        raise BundleError("Bundle manifest 'catalog' record disagrees with 'files'")
    nat_meta = manifest.get("native_artifacts")
    if not isinstance(nat_meta, dict):
        raise BundleError("Bundle manifest missing 'native_artifacts' metadata")
    for rel in REQUIRED_NATIVE_ARTIFACTS:
        rec = nat_meta.get(rel)
        file_rec = recorded_files[BACKEND_PREFIX + rel]
        if (
            not isinstance(rec, dict)
            or rec.get("sha256") != file_rec["sha256"]
            or rec.get("bytes") != file_rec["bytes"]
        ):
            raise BundleError(
                f"Bundle manifest native_artifacts[{rel!r}] disagrees with 'files'"
            )

    # 6. Verify private Python runtime layout, CPython version, lock-pinned pip, and static closure.
    py_root = bundle_dir / "python/python"
    py_meta = manifest.get("python_runtime")
    if not isinstance(py_meta, dict):
        raise BundleError("Bundle manifest missing python_runtime metadata")
    expected_py_ver = str(py_meta.get("interpreter_version", ""))
    expected_pip_ver = str(py_meta.get("pip_version", ""))
    lock_sha = py_meta.get("lock_sha256")
    if not isinstance(lock_sha, str) or SHA256_HEX_RE.fullmatch(lock_sha) is None:
        raise BundleError(
            "Bundle manifest python_runtime.lock_sha256 must be a 64-char SHA-256 hex"
        )
    parsed_py_ver = _parse_version_strict(
        expected_py_ver, "manifest.interpreter_version"
    )
    _parse_version_strict(expected_pip_ver, "manifest.pip_version")
    detected_py_ver = _detect_python_version_static(
        py_root, parsed_py_ver.major, parsed_py_ver.minor
    )
    if detected_py_ver != expected_py_ver:
        raise BundleError(
            f"Staged Python version {detected_py_ver} disagrees with manifest {expected_py_ver}"
        )

    for req_pe in (
        "python.exe",
        "pythonw.exe",
        "python3.dll",
        f"python{parsed_py_ver.major}{parsed_py_ver.minor}.dll",
    ):
        assert_regular_pe(py_root / req_pe, f"python/python/{req_pe}")
    if not any(
        p.is_file()
        and p.name.lower().startswith("vcruntime")
        and p.name.lower().endswith(".dll")
        for p in py_root.iterdir()
    ):
        raise BundleError("Staged python/python lacks vcruntime*.dll")
    if not ((py_root / "LICENSE").is_file() or (py_root / "LICENSE.txt").is_file()):
        raise BundleError("Staged python/python lacks LICENSE or LICENSE.txt")

    # Independently re-derive root pins and non-speculative exclusions from staged resources/src/.
    staged_backend = bundle_dir / BACKEND_PREFIX
    root_pins = collect_root_pins_from_backend(staged_backend, expected_pip_ver)
    excluded_names = collect_excluded_distribution_names(staged_backend)
    verified_dist_versions, extra_staged_dists, _ = _resolve_donor_distributions(
        py_root, root_pins, expected_py_ver, excluded_names
    )
    if extra_staged_dists:
        raise BundleError(
            "Staged python/python contains unrequested extra distributions: "
            + ", ".join(sorted(extra_staged_dists))
        )
    if verified_dist_versions != py_meta.get("distributions"):
        raise BundleError(
            "Staged python/python distributions differ from manifest python_runtime.distributions"
        )

    return {
        "verified": True,
        "bundle": str(bundle_dir),
        "schema": schema,
        **({"graphics": graphics} if graphics is not None else {}),
        "total_files": len(recorded_files),
        "executable": {
            "path": executable,
            **recorded_files[executable],
        },
        "native_artifacts": {
            rel: recorded_files[BACKEND_PREFIX + rel]
            for rel in REQUIRED_NATIVE_ARTIFACTS
        },
        "catalog": catalog_info,
        "python_version": detected_py_ver,
        "pip_version": verified_dist_versions["pip"],
        "chainner_pip_version": verified_dist_versions["chainner-pip"],
        "python_distributions": len(verified_dist_versions),
    }


def _stage_and_commit(
    destination: Path,
    planned: list[PlannedFile],
    manifest_base: dict[str, Any],
    *,
    native_artifacts: dict[str, Path],
    catalog_info: dict[str, object],
    python_meta: dict[str, object],
    workers: int,
) -> dict[str, object]:
    _check_fresh_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    reject_reparse(destination.parent, "output-parent")

    nonce = secrets.token_hex(6)
    stage_dir = destination.parent / f".{destination.name}.stage-{os.getpid()}-{nonce}"
    stage_owned = False

    try:
        stage_dir.mkdir(parents=False, exist_ok=False)
        stage_owned = True

        # Single verified copy/write pass via package_files.copy_verified / replace_verified.
        pairs = [(item, stage_dir) for item in planned]
        files_record: dict[str, dict[str, object]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for count, (rel, rec) in enumerate(pool.map(write_planned_file, pairs), 1):
                files_record[rel] = rec
                if count % 1000 == 0:
                    print(
                        f"Staged and verified {count} files",
                        file=sys.stderr,
                        flush=True,
                    )

        native_meta: dict[str, dict[str, object]] = {
            rel: {
                "source": str(native_artifacts[rel]),
                **files_record[BACKEND_PREFIX + rel],
            }
            for rel in REQUIRED_NATIVE_ARTIFACTS
        }
        manifest: dict[str, Any] = {
            **manifest_base,
            "state": "complete",
            "gui": {
                "destination": EXECUTABLE_NAME,
                **files_record[EXECUTABLE_NAME],
            },
            "catalog": {
                "destination": CATALOG_REL,
                **files_record[CATALOG_REL],
                **catalog_info,
            },
            "native_artifacts": native_meta,
            "python_runtime": python_meta,
            "files": dict(sorted(files_record.items())),
        }
        package_manifest.write_json(stage_dir / MANIFEST_NAME, manifest)

        # Metadata-only inventory check on stage_dir before publish (zero re-hashing).
        staged_paths = set(_walk_checked(stage_dir))
        expected_paths = set(files_record) | {MANIFEST_NAME}
        if staged_paths != expected_paths:
            missing = sorted(expected_paths - staged_paths)
            extra = sorted(staged_paths - expected_paths)
            raise BundleError(
                f"Staging directory inventory mismatch: missing={missing[:10]}, extra={extra[:10]}"
            )

        # Recheck final destination right at publish; commit only into absent or verified empty dir.
        reject_reparse(destination.parent, "output-parent")
        _check_fresh_destination(destination)

        if not os.path.lexists(destination):
            os.rename(stage_dir, destination)
            stage_owned = False
        else:
            destination.rmdir()
            try:
                os.rename(stage_dir, destination)
            except OSError:
                destination.mkdir(exist_ok=True)
                raise
            stage_owned = False

        published = destination.resolve(strict=True)
        return {
            "result": "staged",
            "bundle": str(published),
            "manifest": str((published / MANIFEST_NAME).resolve(strict=True)),
            "schema": SCHEMA,
            "graphics": manifest["graphics"],
            "total_files": len(files_record),
            "executable": {
                "path": EXECUTABLE_NAME,
                **files_record[EXECUTABLE_NAME],
            },
            "native_artifacts": {
                rel: files_record[BACKEND_PREFIX + rel]
                for rel in REQUIRED_NATIVE_ARTIFACTS
            },
            "catalog": catalog_info,
            "python_version": python_meta["interpreter_version"],
            "pip_version": python_meta["pip_version"],
            "chainner_pip_version": python_meta["chainner_pip_version"],
            "python_distributions": python_meta["distribution_count"],
        }
    finally:
        if stage_owned and os.path.lexists(stage_dir):
            shutil.rmtree(stage_dir, ignore_errors=True)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--verify-bundle",
        type=Path,
        default=None,
        help="Independent read-only verification of an already-staged Experimental bundle directory",
    )
    parser.add_argument(
        "--allow-runtime-state",
        action="store_true",
        help="With --verify-bundle: allow root settings.json, runtime backend-storage/ and bytecode caches",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=PROJECT,
        help="Git checkout root supplying tracked LICENSE, fonts, notices, locales, lock, and backend/src",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Fresh destination bundle directory (must be absent or an empty ordinary directory)",
    )
    gui_group = parser.add_mutually_exclusive_group()
    gui_group.add_argument(
        "--gui-exe",
        type=Path,
        default=None,
        help="Explicit path to built chaiNNer.exe",
    )
    gui_group.add_argument(
        "--gui-build-dir",
        type=Path,
        default=None,
        help="Explicit CMake build directory containing chaiNNer.exe",
    )
    parser.add_argument(
        "--python-donor",
        type=Path,
        default=None,
        help="Read-only CPython donor directory matching native/python-stack.lock.txt (including pip)",
    )
    parser.add_argument(
        "--stock-runtime-dir",
        type=Path,
        help="Read-only stock runtime directory containing vk_swiftshader_icd.json, "
        "vk_swiftshader.dll, and LICENSES.chromium.html",
    )
    parser.add_argument(
        "--native-bin-dir",
        type=Path,
        default=None,
        help="Directory holding the exact 3 rebuilt native artifacts "
        "(chainner_native.dll, _chainner_graph.pyd, chainner_ext.pyd)",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Explicit generated offline node-catalog.json containing embedded runSemantics",
    )
    parser.add_argument(
        "--example-chn",
        type=Path,
        default=None,
        help="Optional explicit Gradient to PNG.chn file; if omitted, synthesizes a clean migration-47 example",
    )
    parser.add_argument(
        "--copy-workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Bounded parallel file copy/hash workers (1-32, default up to 8)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate all inputs and print resolved inventory/digests without writing anything",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    if not 1 <= args.copy_workers <= 32:
        raise BundleError("--copy-workers must be between 1 and 32")

    if args.verify_bundle is not None:
        conflicting = [
            flag
            for flag, is_set in (
                ("--output", args.output is not None),
                ("--gui-exe", args.gui_exe is not None),
                ("--gui-build-dir", args.gui_build_dir is not None),
                ("--python-donor", args.python_donor is not None),
                ("--stock-runtime-dir", args.stock_runtime_dir is not None),
                ("--native-bin-dir", args.native_bin_dir is not None),
                ("--catalog", args.catalog is not None),
                ("--example-chn", args.example_chn is not None),
                ("--validate-only", bool(args.validate_only)),
            )
            if is_set
        ]
        if conflicting:
            raise BundleError(
                "--verify-bundle cannot be combined with staging flag(s): "
                + ", ".join(conflicting)
            )
        summary = verify_bundle_tree(
            args.verify_bundle,
            allow_runtime_state=args.allow_runtime_state,
            workers=args.copy_workers,
        )
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return 0

    if args.allow_runtime_state:
        raise BundleError("--allow-runtime-state is only valid with --verify-bundle")

    # Staging / preflight mode: require explicit inputs.
    missing_flags = [
        flag
        for flag, value in (
            ("--gui-exe or --gui-build-dir", args.gui_exe or args.gui_build_dir),
            ("--python-donor", args.python_donor),
            ("--stock-runtime-dir", args.stock_runtime_dir),
            ("--native-bin-dir", args.native_bin_dir),
            ("--catalog", args.catalog),
        )
        if value is None
    ]
    if not args.validate_only and args.output is None:
        missing_flags.insert(0, "--output")
    if missing_flags:
        raise BundleError(
            "Missing required input argument(s): " + ", ".join(missing_flags)
        )

    repo_root = args.repo_root
    reject_reparse(repo_root, "repo-root")
    if not repo_root.is_dir():
        raise BundleError(f"Repository root not found: {repo_root}")
    repo_root = repo_root.resolve(strict=True)

    lock_path = repo_root / package_manifest.LOCK
    _assert_contained_no_reparse(lock_path, repo_root, "python-stack-lock")
    lock = package_manifest.read_lock(lock_path)
    expected_python_version = str(lock["interpreter"])
    expected_pip_version = str(lock["pip"])
    lock_digest = package_manifest.lock_sha256(lock_path)

    gui_exe = resolve_gui_exe(args.gui_exe, args.gui_build_dir)
    python_donor = args.python_donor
    assert python_donor is not None
    reject_reparse(python_donor, "python-donor")
    stock_runtime_dir = args.stock_runtime_dir
    assert stock_runtime_dir is not None
    native_bin_dir = args.native_bin_dir
    assert native_bin_dir is not None
    native_artifacts = _resolve_native_artifacts(native_bin_dir)

    catalog_path = args.catalog
    assert catalog_path is not None
    reject_reparse(catalog_path, "catalog")
    if not catalog_path.is_file():
        raise BundleError(f"Offline node catalog not found: {catalog_path}")
    catalog_resolved = catalog_path.resolve(strict=True)
    catalog_bytes = catalog_resolved.read_bytes()
    catalog_info = validate_catalog_bytes(catalog_bytes, str(catalog_resolved))

    example_source_label: str
    example_resolved: Path | None = None
    if args.example_chn is not None:
        reject_reparse(args.example_chn, "example-chn")
        if not args.example_chn.is_file():
            raise BundleError(f"Example chain file not found: {args.example_chn}")
        example_resolved = Path(args.example_chn).resolve(strict=True)
        example_bytes = example_resolved.read_bytes()
        validate_example_chn_bytes(example_bytes, str(example_resolved))
        example_source_label = str(example_resolved)
    else:
        example_bytes = _build_synthetic_gradient_example_bytes()
        validate_example_chn_bytes(example_bytes, "synthetic-example")
        example_source_label = "synthetic:gradient-to-png-m47"

    destination: Path | None = (
        Path(os.path.abspath(str(args.output))) if args.output is not None else None
    )
    if destination is not None:
        _validate_no_aliasing(
            destination,
            repo_root,
            gui_exe,
            args.gui_build_dir,
            python_donor,
            stock_runtime_dir,
            native_bin_dir,
            catalog_resolved,
            example_resolved,
        )

    graphics_planned, swiftshader_meta = plan_swiftshader(stock_runtime_dir, repo_root)
    graphics_meta = {"swiftshader": swiftshader_meta}
    backend_src = repo_root / "backend/src"
    root_pins = collect_root_pins_from_backend(backend_src, expected_pip_version)
    excluded_names = collect_excluded_distribution_names(backend_src)
    python_planned, python_meta = _plan_python_runtime(
        python_donor, root_pins, expected_python_version, lock_digest, excluded_names
    )
    repo_planned = plan_tracked_repo_assets(repo_root, native_artifacts)
    provenance = {"utc": datetime.now(UTC).isoformat(), **_git_provenance(repo_root)}

    planned: list[PlannedFile] = [
        PlannedFile(EXECUTABLE_NAME, gui_exe, None),
        PlannedFile(EXAMPLE_REL, None, example_bytes),
        PlannedFile(CATALOG_REL, None, catalog_bytes),
        *graphics_planned,
        *repo_planned,
        *python_planned,
    ]

    # Guard against any duplicate destination path (case-insensitive on Windows).
    seen_dests: dict[str, str] = {}
    for item in planned:
        folded = item.destination_rel.casefold()
        if folded in seen_dests:
            raise BundleError(
                f"Duplicate bundle destination path: {item.destination_rel} "
                f"(conflicts with {seen_dests[folded]})"
            )
        seen_dests[folded] = item.destination_rel

    if args.validate_only:
        native_meta_preview: dict[str, dict[str, object]] = {
            rel: {
                "source": str(native_artifacts[rel]),
                "sha256": package_files.hash_file(native_artifacts[rel]),
                "bytes": native_artifacts[rel].stat().st_size,
            }
            for rel in REQUIRED_NATIVE_ARTIFACTS
        }
        summary: dict[str, object] = {
            "validation_only": True,
            "bundle_modified": False,
            "total_planned_files": len(planned),
            "gui": {
                "destination": EXECUTABLE_NAME,
                "sha256": package_files.hash_file(gui_exe),
                "bytes": gui_exe.stat().st_size,
            },
            "catalog": {
                "destination": CATALOG_REL,
                "sha256": package_files.sha(catalog_bytes),
                "bytes": len(catalog_bytes),
                **catalog_info,
            },
            "native_artifacts": native_meta_preview,
            "graphics": graphics_meta,
            "python_runtime": python_meta,
            "example_chn": example_source_label,
            "provenance": provenance,
        }
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
        return 0

    manifest_base: dict[str, Any] = {
        "schema": SCHEMA,
        "provenance": provenance,
        "graphics": graphics_meta,
        "inputs": {
            "repo_root": str(repo_root),
            "gui_exe": str(gui_exe),
            "python_donor": str(python_donor.resolve(strict=True)),
            "stock_runtime_dir": str(stock_runtime_dir.resolve(strict=True)),
            "native_bin_dir": str(native_bin_dir.resolve(strict=True)),
            "catalog": str(catalog_resolved),
            "example_chn": example_source_label,
        },
    }

    assert destination is not None
    result = _stage_and_commit(
        destination,
        planned,
        manifest_base,
        native_artifacts=native_artifacts,
        catalog_info=catalog_info,
        python_meta=python_meta,
        workers=args.copy_workers,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BundleError, OSError, ValueError, RuntimeError) as error:
        print(f"Experimental bundle failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
