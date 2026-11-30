"""vsrepo's package catalog (vspackages3.json, file format 3): fetching it, choosing a
release for this machine, the dependency closure and a package's status. The format and
the rules follow vsrepo (vsrepo.py: the definitions fetch, `get_latest_installable_release`
and `install_package`). The host imports this module: nothing here imports VapourSynth,
the worker or numpy."""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import platform
import re
import sys
import zipfile
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dependencies.store import distribution_name
from nodes.utils.pinned_download import ensure_requests

CATALOG_URL = "https://www.vapoursynth.com/vsrepo/vspackages3.zip"
CATALOG_FILE = "vspackages3.json"
FETCHED_FILE = "fetched.json"
FILE_FORMAT = 3
# The newest plugin API the app's VapourSynth (R81) loads. R81 refuses API 3.
MAX_API = 4
# Which API each plugin's newest win64 release was built for, read from its export table
# by native/tools/vsrepo_api_scan.py; the catalog's own "api" mark is mostly missing.
API_FILE = Path(__file__).parents[1] / "names" / "vsrepo_api.json"

Package = dict[str, Any]
Release = dict[str, Any]

# IsProcessorFeaturePresent's codes (winnt.h)
_PF_AVX2 = 40
_PF_AVX512F = 41
# x86-64 microarchitecture levels (the "-v3" and "-v4" in a target name) as /proc/cpuinfo flags
_V3_FLAGS = frozenset({"avx2", "bmi1", "bmi2", "fma", "movbe"})
_V4_FLAGS = frozenset({"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"})


class CatalogError(RuntimeError):
    """The catalog could not be fetched, read, or used."""


def _check_format(data: Mapping[str, Any]) -> list[Package]:
    if data.get("file-format") != FILE_FORMAT:
        raise CatalogError(
            f"The package catalog has file format {data.get('file-format')!r}; "
            f"only format {FILE_FORMAT} is supported."
        )
    return data["packages"]


def fetch_catalog(folder: Path, url: str = CATALOG_URL) -> bool:
    """Download the catalog zip into `folder` with If-Modified-Since, as vsrepo does.
    True when the files were replaced, False when the server said it is unchanged."""
    fetched = folder / FETCHED_FILE
    # the server redirects clients with the default python-requests agent to a dead host
    headers = {"User-Agent": "chaiNNer-C"}
    if (folder / CATALOG_FILE).is_file() and fetched.is_file():
        try:
            previous = json.loads(fetched.read_text(encoding="utf-8"))
            if previous["url"] == url and previous["last_modified"]:
                headers["If-Modified-Since"] = previous["last_modified"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            # the catalog is fetched whole again; fetched.json is rewritten after it
            raise CatalogError(f"{fetched} cannot be read: {error}") from error
    try:
        ensure_requests()
    except RuntimeError as error:
        raise CatalogError(str(error)) from error
    import requests

    try:
        response = requests.get(url, headers=headers, timeout=(15, 60))
        if response.status_code == 304:
            return False
        response.raise_for_status()
    except requests.RequestException as error:
        raise CatalogError(
            f"Could not download the package catalog {url}: {error}"
        ) from error
    try:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            content = archive.read(CATALOG_FILE)
        _check_format(json.loads(content))
    except (zipfile.BadZipFile, KeyError, ValueError) as error:
        raise CatalogError(
            f"The package catalog {url} cannot be read: {error}"
        ) from error
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / (CATALOG_FILE + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, folder / CATALOG_FILE)
    # fetched.json is written last: it is what makes the next request conditional
    record = {
        "url": url,
        "last_modified": response.headers.get("Last-Modified"),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    temporary = folder / (FETCHED_FILE + ".tmp")
    temporary.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(temporary, fetched)
    return True


# Windows opens the device for a path part with one of these names, whatever follows
# the first dot; superscript digits are devices too.
_DEVICES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"{port}{n}" for port in ("com", "lpt") for n in "123456789¹²³"}
)
# Characters Windows refuses in a name; ":" also makes a drive or a data stream.
_REFUSED_CHARACTERS = frozenset('<>:"|?*') | {chr(code) for code in range(32)}


def checked_path(path: Any, single: bool = False) -> str:
    """`path` (a catalog identifier, a wheel's file name, a destination or an archive
    member) as relative parts joined by "/"; raises ValueError naming what is wrong.
    Refused on every platform, as the catalog is shared: a part that is empty, "." or
    "..", which also refuses a path rooted with "/" or "\\" and a share; a part
    Windows rewrites (one ending in a dot or a space, a device name) or refuses (a
    character such as ":", which also refuses a drive and an alternate data stream).
    `single`: one part only, a file or folder name."""
    if not isinstance(path, str) or not path:
        raise ValueError("it is not a name")
    parts = path.replace("\\", "/").split("/")
    if single and len(parts) > 1:
        raise ValueError("it is more than one name")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"it holds the part {part!r}")
        if part[-1] in ". ":
            raise ValueError(f"{part!r} ends in a dot or a space")
        if _REFUSED_CHARACTERS & set(part):
            raise ValueError(f"{part!r} holds a character Windows refuses")
        if part.split(".")[0].rstrip(" ").lower() in _DEVICES:
            raise ValueError(f"{part!r} is a Windows device name")
    return "/".join(parts)


def release_layout(url: str, files: Mapping[str, Any]) -> tuple[str, bool]:
    """The file name of a release's download (the URL's last segment without its
    query) and whether the download is a bare file: one listed file whose source is
    that name, as vsrepo decides (vsrepo.py:544-548)."""
    name = url.split("?", 1)[0].rsplit("/", 1)[-1]
    only = next(iter(files.values())) if len(files) == 1 else None
    return name, only is not None and only[0] == name


def load_catalog(folder: Path, refused: list[str] | None = None) -> dict[str, Package]:
    """The packages of `folder`'s catalog by identifier. A package whose identifier
    checked_path refuses as a single name (it becomes a folder name) is left out, its
    reason added to `refused`."""
    data = json.loads((folder / CATALOG_FILE).read_text(encoding="utf-8"))
    _check_format(data)
    packages: dict[str, Package] = {}
    for package in data["packages"]:
        identifier = package.get("identifier") if isinstance(package, dict) else None
        try:
            identifier = checked_path(identifier, single=True)
        except ValueError as error:
            if refused is not None:
                refused.append(
                    f"The catalog package {identifier!r} is left out: {error}."
                )
            continue
        packages[identifier] = package
    return packages


def target_name() -> str:
    """This machine's vsrepo target (vsrepo.py detect_target), 64-bit x86 only."""
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise CatalogError(
            f"No VapourSynth filter packages exist for {platform.machine()}."
        )
    if sys.platform == "win32":
        return "win64"
    if sys.platform == "linux":
        return "linux-glibc-x86_64"
    raise CatalogError(f"No VapourSynth filter packages exist for {sys.platform}.")


def cpu_level() -> int:
    """The x86-64 microarchitecture level this CPU supports among 1, 3 and 4: 3 is
    AVX2, 4 is AVX-512, the features the catalog's "-v3" and "-v4" targets are built
    for. Windows reports AVX-512F only, which every Windows CPU with it pairs with the
    rest of level 4."""
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return 1
    if sys.platform == "win32":
        present = ctypes.windll.kernel32.IsProcessorFeaturePresent
        if present(_PF_AVX2) and present(_PF_AVX512F):
            return 4
        return 3 if present(_PF_AVX2) else 1
    flags: set[str] = set()
    with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
        for line in cpuinfo:
            if line.startswith("flags"):
                flags = set(line.partition(":")[2].split())
                break
    if _V3_FLAGS <= flags:
        return 4 if _V4_FLAGS <= flags else 3
    return 1


def _bin_name(package: Package, target: str) -> str:
    """The release key holding the package's files (vsrepo.py get_bin_name)."""
    return {"PyScript": "script", "PyWheel": "wheel"}.get(package["type"], target)


def pick_release(
    package: Package, target: str, level: int = 1
) -> tuple[Release, str] | None:
    """The first release (newest first) with a build this machine can load, and the
    target name of that build. A release offers the best "-v<N>" variant of `target` with
    N up to `level`, else the plain build; a release with neither is skipped, as is one
    skipped. A PyScript or PyWheel has one build."""
    plain = _bin_name(package, target)
    variant = re.compile(re.escape(plain) + r"-v(\d+)")
    for release in package["releases"]:
        names = [plain]
        if plain == target:
            levels = {
                name: int(match[1])
                for name in release
                if (match := variant.fullmatch(name))
            }
            names = [
                *sorted(
                    (name for name in levels if levels[name] <= level),
                    key=levels.__getitem__,
                    reverse=True,
                ),
                plain,
            ]
        for name in names:
            if name in release:
                return release, name
    return None


def closure(
    packages: Mapping[str, Package],
    identifiers: Iterable[str],
    skip: Collection[str] = (),
    follow: Callable[[str], bool] = lambda _identifier: True,
) -> list[str]:
    """`identifiers` and everything they depend on, dependencies first, each once.
    `skip` (installed or provided identifiers) and what only they need are left out,
    as are the dependencies of a package `follow` says False for (a wheel, which
    brings its own). A dependency cycle ends where it closes; a dependency the catalog
    lacks raises."""
    order: list[str] = []
    seen = set(skip)

    def visit(identifier: str) -> None:
        if identifier in seen:
            return
        seen.add(identifier)
        if identifier not in packages:
            raise CatalogError(f"The catalog has no package {identifier!r}.")
        dependencies = packages[identifier].get("dependencies", [])
        for dependency in dependencies if follow(identifier) else ():
            if isinstance(dependency, str):
                visit(dependency)
        order.append(identifier)

    for identifier in identifiers:
        visit(identifier)
    return order


def load_api_data(path: Path = API_FILE) -> dict[str, dict[str, Any]]:
    """The shipped API table (identifier -> {version, api}); api is 4, 3, or 0 for a
    package with no plugin entry point."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema"] != 1:
        raise CatalogError(f"{path.name} has schema {data['schema']}, not 1.")
    return data["packages"]


def _api_of(
    package: Package,
    release: Release,
    name: str,
    api_data: Mapping[str, Mapping[str, Any]],
) -> int | None:
    """The plugin API of the release's build: the catalog's explicit mark if there is
    one (4 or higher below the running VapourSynth's limit counts as 4), else the scan's
    value for exactly this release version, else None. A missing mark is never API 3."""
    mark = release[name].get("api", package.get("api"))
    if mark is not None:
        return int(mark) if int(mark) <= 3 or int(mark) > MAX_API else 4
    known = api_data.get(package["identifier"])
    if known is not None and known["version"] == release["version"]:
        return known["api"]
    return None


@dataclass(frozen=True)
class PackageStatus:
    """`status` is one of installed, update, modified, provided, unsupported and
    available. `reason` is api3, api_too_new or no_build for unsupported (and no_plugin
    for a package that holds no plugin: a library or models). `unchecked` marks a plugin
    whose release the API table does not know. `source` is wheel when the package names
    a Python wheel (`pypiname`), else catalog."""

    status: str
    source: str
    pypiname: str | None = None
    reason: str | None = None
    unchecked: bool = False


def _files_match(record: Mapping[str, Any], root: Path) -> bool:
    for entry in record["files"]:
        try:
            digest = hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()
        except FileNotFoundError:
            return False
        if digest != entry["sha256"]:
            return False
    return True


def status(
    package: Package,
    target: str,
    level: int = 1,
    *,
    record: Mapping[str, Any] | None = None,
    root: Path | None = None,
    loaded: Collection[str] = (),
    pip: Collection[str] = (),
    api_data: Mapping[str, Mapping[str, Any]] = {},
) -> PackageStatus:
    """The package's state. `record` is its entry in installed.json (None if we did not
    install it) and `root` the folder its recorded file paths are relative to; `loaded`
    is the set of plugin identifiers the scan sees, `pip` the installed distribution
    names and `api_data` the shipped API table. A package with a `pypiname` has a wheel
    to fall back on, so API 3 alone never makes it unsupported."""
    pypiname = package.get("pypiname")
    source = "wheel" if pypiname or package["type"] == "PyWheel" else "catalog"

    def result(state: str, **extra: Any) -> PackageStatus:
        return PackageStatus(state, source, pypiname, **extra)

    picked = pick_release(package, target, level)
    if record is not None:
        if root is not None and not _files_match(record, root):
            return result("modified")
        # a wheel's record keeps the catalog's version beside the index's
        installed = record.get("catalog_version") or record["version"]
        if picked is not None and picked[0]["version"] != installed:
            return result("update")
        return result("installed")
    distributions = {distribution_name(name) for name in pip}
    shipped = (pypiname, package.get("wheelname"))
    if package["identifier"] in loaded or any(
        name and distribution_name(name) in distributions for name in shipped
    ):
        return result("provided")
    if picked is None:
        return result("unsupported", reason="no_build")
    if package["type"] != "VSPlugin":
        return result("available")
    api = _api_of(package, picked[0], picked[1], api_data)
    if api == 0:
        return result("unsupported", reason="no_plugin")
    if api is not None and api > MAX_API:
        return result("unsupported", reason="api_too_new")
    if api is None:
        return result("available", unchecked=True)
    if api <= 3 and not pypiname:
        return result("unsupported", reason="api3")
    return result("available")


INDEX_URL = "https://pypi.org/pypi/{name}/json"
_RELEASE_VERSION = re.compile(r"\d+(\.\d+)*")


@dataclass(frozen=True)
class WheelRelease:
    version: str
    filename: str
    url: str
    sha256: str


def wheel_fits(filename: str, python_tag: str, platform_tag: str) -> bool:
    """Whether a wheel's file name tags (PEP 427: name-version[-build]-python-abi-platform)
    suit CPython `python_tag` ("cp312") on `platform_tag` ("win_amd64" or
    "linux_x86_64"). Matched here, as packaging is not a dependency of the backend:
    pure Python (`py3`, `py2.py3`, `py3N` up to this minor), this interpreter's own
    `cp3NN`, and `abi3` from an older `cp3N`; on Linux every `manylinux*_x86_64` (the
    glibc version is not checked) as well as `linux_x86_64`."""
    parts = filename.removesuffix(".whl").split("-")
    if len(parts) < 5:
        return False
    pythons, abis, platforms = (part.split(".") for part in parts[-3:])
    minor = int(python_tag[3:])
    suits_platform = any(
        tag == platform_tag
        or (
            platform_tag == "linux_x86_64"
            and tag.startswith(("manylinux", "linux"))
            and tag.endswith("x86_64")
        )
        or tag == "any"
        for tag in platforms
    )
    suits_interpreter = False
    for python in pythons:
        for abi in abis:
            if python == python_tag and abi in (python_tag, "none"):
                suits_interpreter = True
            elif (
                python.startswith("cp3")
                and abi == "abi3"
                and python[3:].isdigit()
                and int(python[3:]) <= minor
            ):
                suits_interpreter = True
            elif (
                python.startswith("py3")
                and abi == "none"
                and (python == "py3" or int(python[3:]) <= minor)
            ):
                suits_interpreter = True
    return suits_interpreter and suits_platform


def wheel_release(
    pypiname: str,
    python_tag: str,
    platform_tag: str,
    fetch: Callable[[str], Mapping[str, Any]],
) -> WheelRelease | None:
    """The newest non-yanked final release of `pypiname` with a wheel for this Python
    and platform, from the package index's JSON (`fetch(url)` returns the parsed
    reply); None when no release has one. A reply without the expected fields raises
    CatalogError."""
    index = fetch(INDEX_URL.format(name=pypiname))
    best: tuple[tuple[int, ...], WheelRelease] | None = None
    try:
        for version, files in index["releases"].items():
            if not _RELEASE_VERSION.fullmatch(version):
                continue
            key = tuple(int(number) for number in version.split("."))
            if best is not None and key <= best[0]:
                continue
            for file in files:
                if (
                    file["packagetype"] == "bdist_wheel"
                    and not file.get("yanked")
                    and wheel_fits(file["filename"], python_tag, platform_tag)
                ):
                    best = (
                        key,
                        WheelRelease(
                            version,
                            file["filename"],
                            file["url"],
                            file["digests"]["sha256"],
                        ),
                    )
                    break
    except (KeyError, TypeError, AttributeError) as error:
        raise CatalogError(
            f"The package index's reply for {pypiname} lacks {error}."
        ) from error
    return None if best is None else best[1]
