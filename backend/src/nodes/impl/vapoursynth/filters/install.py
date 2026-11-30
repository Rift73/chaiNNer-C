"""The filter library's installer: stage(), commit(), discard(), remove(), update() and
clean_staging(), on the storage folder (`<storage>\\vapoursynth`) they are given.

Under `filters/`:
- `plugins/vsrepo/` holds every catalog plugin package's files, each at the destination
  path its catalog entry names, as vsrepo installs them into one folder: a plugin finds
  the libraries another package puts beside it (FFT3DFilter and FFTW, vs-placebo and
  libdovi). A file two packages ship with the same content is shared and goes with its
  last owner; the same path with other content is refused.
- `plugins/file-<sha256[:12]>/` holds a user's own plugin file, `scripts/` the catalog's
  and the user's scripts; wheels go into the app's Python through its pip.
- `installed.json` records each package and its files (paths relative to `filters/`,
  with "/"), written last by every change.
- `staging/<id>/` holds a stage until it is committed or discarded: `root/` mirrors
  `filters/` with the new files, `stage.json` the plan; a commit adds `backup/` (the
  files it replaces or deletes) and `commit.json` (its journal, which clean_staging
  rolls back after a crash).
- `downloads/` keeps unfinished downloads (`.part`), which the next stage resumes.

The host calls these with the worker stopped (no VapourSynth process holds the files);
a file another process holds is reported as `in_use`. Nothing here imports VapourSynth:
every new plugin file and script is loaded in the probe's child first."""

from __future__ import annotations

import email
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import uuid
import zipfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dependencies.store import ENV as PIP_ENV
from dependencies.store import (
    PIP_REASON_LINES,
    distribution_name,
    scan_installed_packages,
)
from nodes.utils.pinned_download import download, ensure_requests, sha256_of

from ..user_modules import PIP_TIMEOUT, pip_command, requirement_met
from . import archive, layout, probe, vsrepo_catalog
from .suggest import suggest

INSTALLED = "installed.json"
SCHEMA = 1
# The folder of the catalog's plugin packages, inside filters/plugins.
SHARED = "vsrepo"
STAGING = "staging"
DOWNLOADS = "downloads"
STAGE_FILE = "stage.json"
JOURNAL = "commit.json"
# How many finished commits installed.json names: a stage folder whose deletion failed
# keeps its journal, and clean_staging must not roll a finished commit back.
KEEP_COMMITS = 64
CODES = frozenset(
    {
        "download_failed",
        "hash_mismatch",
        "extract_failed",
        "load_failed",
        "unsupported",
        "already_provided",
        "name_taken",
        "stale_layout",
        "bad_layout",
        "busy",
        "in_use",
        # installed.json, a stage or the package asked for cannot be read or found
        "bad_record",
    }
)
_PLUGIN_SUFFIXES = (".dll", ".so", ".dylib")
_ARCHIVE_SUFFIXES = (".zip", ".7z", ".rar")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_HEADERS = {"User-Agent": "chaiNNer-C"}
# The stage ids stage() makes (uuid4().hex[:12]); nothing else names a stage folder.
_STAGE_ID = re.compile(r"[0-9a-f]{12}")

# progress(message, done, total): "Downloading X" with bytes, "Checking X", "Loading X"
Progress = Callable[[str, int, int | None], None]
# cancelled() raises to cancel; it is called between steps and download chunks
Cancelled = Callable[[], None]


class InstallError(RuntimeError):
    """A failed step: `code` is one of CODES, `detail` what the reply shows with it
    (the URL, member, file, provider or packages involved)."""

    def __init__(self, code: str, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


def _filters(storage: Path) -> Path:
    return storage / "filters"


def _same(path: str) -> str:
    """A recorded path as the file system compares it."""
    return path.lower() if sys.platform == "win32" else path


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_installed(storage: Path) -> dict[str, Any]:
    """installed.json: {"schema", "commits", "packages": {identifier: record}};
    "commits" names the last stages (and removals) that finished."""
    path = _filters(storage) / INSTALLED
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema": SCHEMA, "commits": [], "packages": {}}
    except (OSError, ValueError) as error:
        raise InstallError("bad_record", f"{path} cannot be read: {error}") from error
    if data.get("schema") != SCHEMA:
        raise InstallError("bad_record", f"{path} has schema {data.get('schema')!r}.")
    return data


def unfinished_commits(storage: Path) -> list[str]:
    """The stages whose commit journal installed.json does not name as finished: a
    commit a crash or a failed rollback left, which clean_staging rolls back at the
    next start."""
    staging = _filters(storage) / STAGING
    journals = sorted(p.parent.name for p in staging.glob(f"*/{JOURNAL}"))
    if not journals:
        return []
    committed = set(read_installed(storage).get("commits", []))
    return [stage_id for stage_id in journals if stage_id not in committed]


def refuse_while_recovering(storage: Path) -> None:
    """busy while an unfinished commit's journal exists: a new change would publish
    files that its rollback could then move or restore over."""
    unfinished = unfinished_commits(storage)
    if unfinished:
        raise InstallError(
            "busy",
            "An unfinished install is being recovered; it is rolled back when the"
            " app starts again.",
            {"job": "recovery", "stage_ids": unfinished},
        )


def _read_stage(folder: Path) -> dict[str, Any]:
    try:
        return json.loads((folder / STAGE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise InstallError(
            "bad_record", f"No staged install {folder.name}: {error}"
        ) from error


def _python_tags() -> tuple[str, str]:
    """The wheel tags of the app's Python, which runs the host too."""
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return python, "win_amd64" if sys.platform == "win32" else "linux_x86_64"


def _fetch_json(url: str) -> Mapping[str, Any]:
    try:
        ensure_requests()
    except RuntimeError as error:
        raise InstallError("download_failed", str(error), {"url": url}) from error
    import requests

    try:
        response = requests.get(url, headers=_HEADERS, timeout=(15, 60))
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as error:
        raise InstallError(
            "download_failed", f"Could not read {url}: {error}", {"url": url}
        ) from error


def _fetch(
    target: Path,
    url: str,
    name: str,
    sha256: str | None,
    progress: Progress,
    cancelled: Cancelled,
) -> None:
    """Downloads (or resumes) `url` into `target` and checks the whole file's SHA-256
    when given; a file that does not match is deleted."""
    target.parent.mkdir(parents=True, exist_ok=True)
    received = 0

    def advance(count: int) -> None:
        nonlocal received
        received += count
        progress(f"Downloading {name}", received, None)

    try:
        download(target, url, advance, cancelled)
    except RuntimeError as error:
        raise InstallError("download_failed", str(error), {"url": url}) from error
    progress(f"Checking {name}", 0, None)
    if sha256 is not None and sha256_of(target) != sha256:
        target.unlink()
        raise InstallError(
            "hash_mismatch",
            f"The download of {name} does not match its SHA-256; it was deleted.",
            {"url": url, "member": target.name},
        )


def _safe_relative(path: str, identifier: str, single: bool = False) -> str:
    """A catalog identifier, destination or member path, or a wheel's file name, as
    vsrepo_catalog.checked_path accepts it; refused when it leaves its folder or names
    what Windows rewrites."""
    try:
        return vsrepo_catalog.checked_path(path, single)
    except ValueError as error:
        raise InstallError(
            "extract_failed",
            f"{identifier} names the path {path!r}, which is refused: {error}.",
            {"identifier": identifier, "member": path},
        ) from error


def _stage_folder(storage: Path, stage_id: Any) -> Path:
    """The folder of a stage id from outside; anything but the shape stage() makes is
    refused, so the id never names another folder."""
    if not isinstance(stage_id, str) or not _STAGE_ID.fullmatch(stage_id):
        raise InstallError(
            "bad_record", f"{stage_id!r} is not a stage id.", {"stage_id": stage_id}
        )
    return _filters(storage) / STAGING / stage_id


def _archive_name(url: str) -> str:
    # vsrepo reads every archive that is not .7z as a zip (GitHub's zipball URLs)
    name = vsrepo_catalog.release_layout(url, {})[0] or "download"
    return name if name.lower().endswith(_ARCHIVE_SUFFIXES) else name + ".zip"


def wheel_requirements(
    wheel: Path, wheel_names: Mapping[str, str]
) -> list[dict[str, Any]]:
    """The Requires-Dist of a wheel's METADATA (no extras) that the app's Python does
    not satisfy, or that name a catalog plugin's wheel: [{requirement, name, status
    ("satisfied" or "missing"), identifier (the catalog package, or None)}]. pip
    installs wheels with --no-deps, so the stage lists them."""
    from pip._vendor.packaging.requirements import InvalidRequirement, Requirement

    try:
        with zipfile.ZipFile(wheel) as zf:
            (metadata,) = [
                name
                for name in zf.namelist()
                if name.count("/") == 1 and name.endswith(".dist-info/METADATA")
            ]
            message = email.message_from_bytes(zf.read(metadata))
    except (zipfile.BadZipFile, ValueError, OSError) as error:
        raise InstallError(
            "extract_failed",
            f"{wheel.name} has no readable METADATA: {error}",
            {"file": wheel.name},
        ) from error
    listed = []
    for text in message.get_all("Requires-Dist") or []:
        try:
            requirement = Requirement(text)
        except InvalidRequirement as error:
            raise InstallError(
                "extract_failed",
                f"{wheel.name} has a requirement pip cannot read: {error}",
                {"file": wheel.name, "requirement": text},
            ) from error
        if requirement.marker is not None and "extra" in str(requirement.marker):
            continue
        name = distribution_name(requirement.name)
        satisfied = requirement_met(text)
        identifier = wheel_names.get(name)
        if satisfied and identifier is None:
            continue
        listed.append(
            {
                "requirement": text,
                "name": name,
                "status": "satisfied" if satisfied else "missing",
                "identifier": identifier,
            }
        )
    return listed


class _Stager:
    """One stage: plans, downloads, verifies and probes into `folder`."""

    def __init__(
        self,
        storage: Path,
        folder: Path,
        update: bool,
        progress: Progress,
        cancelled: Cancelled,
    ) -> None:
        self.filters = _filters(storage)
        self.folder = folder
        self.root = folder / "root"
        self.update = update
        self.progress = progress
        self.cancelled = cancelled
        self.records: dict[str, Any] = read_installed(storage)["packages"]
        try:
            self.layout = layout.read_layout(storage)
        except layout.LayoutError as error:
            raise InstallError(error.code, str(error)) from error
        # planned files of this stage by path: (identifier, sha256)
        self.planned: dict[str, tuple[str, str]] = {}
        self.packages: list[dict[str, Any]] = []
        self.reply: list[dict[str, Any]] = []
        # stages catalog packages (and what they need) that are not planned yet: a
        # wheel's requirements, before the wheel is probed (set by _stage_catalog)
        self.stage_requirements: Callable[[list[str]], None] = lambda _ids: None

    # files

    def owner_clash(self, identifier: str, path: str, sha256: str) -> bool:
        """Whether `path` is already another package's with the same content (then
        it is shared, not staged); raises in_use for other content."""
        shared = False
        others = [
            (other, entry["sha256"])
            for other, record in self.records.items()
            if other != identifier
            for entry in record["files"]
            if _same(entry["path"]) == _same(path)
        ]
        if _same(path) in self.planned:
            others.append(self.planned[_same(path)])
        for other, digest in others:
            if digest != sha256:
                raise InstallError(
                    "in_use",
                    f"{identifier} and {other} both install {path}, with other content.",
                    {"path": path, "packages": [identifier, other]},
                )
            shared = True
        return shared

    def place(self, identifier: str, source: Path, path: str, sha256: str) -> bool:
        """Moves a verified file into the stage at `path` (relative to filters/);
        False when it is shared with an installed package instead."""
        if self.owner_clash(identifier, path, sha256):
            return False
        self.planned[_same(path)] = (identifier, sha256)
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(source, target)
        except OSError as error:
            # a held file, or a source two destinations name (moved by the first)
            raise InstallError(
                "in_use" if isinstance(error, PermissionError) else "extract_failed",
                f"{identifier}: {source.name} could not be staged as {path}: {error}",
                {"identifier": identifier, "path": path},
            ) from error
        return True

    def catalog_files(
        self, package: Mapping[str, Any], build: Mapping[str, Any], base: str
    ) -> tuple[list[dict[str, str]], list[str]]:
        """The files of a catalog release, verified and staged under `base`: the
        record's file list and the staged paths."""
        identifier = _safe_relative(package["identifier"], package["identifier"], True)
        url = build["url"]
        files = {
            _safe_relative(dest, identifier): member
            for dest, member in build["files"].items()
        }
        downloads = self.filters / DOWNLOADS / identifier
        name, bare = vsrepo_catalog.release_layout(url, build["files"])
        single = next(iter(files.values())) if bare else None
        target = downloads / (
            _safe_relative(name, identifier, True) if bare else _archive_name(url)
        )
        self.cancelled()
        _fetch(
            target,
            url,
            package["name"],
            single[1] if bare and single is not None else None,
            self.progress,
            self.cancelled,
        )
        extracted = self.folder / "x" / identifier
        if not bare:
            try:
                archive.extract(target, extracted)
            except archive.ArchiveError as error:
                target.unlink()
                raise InstallError(
                    error.code, str(error), {"identifier": identifier, "url": url}
                ) from error
        record: list[dict[str, str]] = []
        staged: list[str] = []
        sources: dict[str, Path] = {}
        for dest, (member, sha256) in files.items():
            source = target if bare else extracted / _safe_relative(member, identifier)
            if not source.is_file() or sha256_of(source) != sha256:
                # the archive is not the one the catalog describes: fetch it again
                target.unlink(missing_ok=True)
                raise InstallError(
                    "hash_mismatch",
                    f"{member} in {package['name']} does not match the catalog's"
                    " SHA-256.",
                    {"identifier": identifier, "member": member, "url": url},
                )
            sources[dest] = source
        for dest, (_member, sha256) in files.items():
            path = f"{base}/{dest}"
            record.append({"path": path, "sha256": sha256})
            if self.place(identifier, sources[dest], path, sha256):
                staged.append(path)
        target.unlink(missing_ok=True)
        if extracted.exists():
            shutil.rmtree(extracted)
        return record, staged

    # probes

    def replacing(self, identifier: str) -> list[str]:
        """The installed plugin files (relative to plugins/) an update leaves out."""
        record = self.records.get(identifier) if self.update else None
        if record is None:
            return []
        return [
            entry["path"].removeprefix("plugins/")
            for entry in record["files"]
            if entry["path"].startswith("plugins/")
        ]

    def probe_plugins(
        self, identifier: str, files: Iterable[Path], distribution: str | None = None
    ) -> list[dict[str, Any]]:
        """The loaded probes of a package's plugin-type files; raises for a package
        none of whose files loads (a file VapourSynth calls no plugin is a library).
        `distribution`: the installed wheel the files update, left out of the probe."""
        loaded: list[dict[str, Any]] = []
        refusals: list[dict[str, Any]] = []
        libraries: list[str] = []
        for path in files:
            self.cancelled()
            self.progress(f"Loading {path.name}", 0, None)
            result = probe.probe_plugin(
                path,
                self.filters / "plugins",
                self.replacing(identifier),
                replacing_distribution=distribution,
            )
            result["file"] = path.name
            if result["status"] in ("loaded", "no_clip_functions"):
                # builds of one plugin for other CPUs (vszip.avx2.dll beside
                # vszip.dll, chosen by its folder's manifest) count once
                if all(r["identifier"] != result["identifier"] for r in loaded):
                    loaded.append(result)
            elif result.get("reason") != "not_a_plugin":
                refusals.append(result)
            else:
                libraries.append(f"{path.name}: {result.get('message', '')}")
        if loaded:
            return loaded
        order = ("unsupported", "already_provided", "load_failed")
        refusals.sort(key=lambda result: order.index(result["status"]))
        first = (
            refusals[0]
            if refusals
            else {
                "status": "load_failed",
                "reason": "not_a_plugin",
                "message": "None of its files loads as a VapourSynth plugin. "
                + " ".join(libraries),
            }
        )
        raise InstallError(
            first["status"],
            f"{identifier}: {first.get('message', '')}",
            {
                "identifier": identifier,
                "file": first.get("file"),
                "reason": first.get("reason"),
                "provider": first.get("provider"),
            },
        )

    def probe_script(
        self,
        identifier: str,
        folder: Path,
        module: str,
        import_dirs: Sequence[Path] = (),
    ) -> dict:
        self.cancelled()
        self.progress(f"Loading {module}", 0, None)
        result = probe.probe_module(
            folder,
            module,
            self.filters / "scripts",
            replacing=self.update,
            import_dirs=import_dirs,
        )
        if result["status"] not in ("loaded", "no_clip_functions"):
            raise InstallError(
                result["status"],
                f"{identifier}: {result.get('message', '')}",
                {"identifier": identifier, "reason": result.get("reason")},
            )
        return result

    # packages

    def add(
        self,
        identifier: str,
        record: dict[str, Any],
        staged: list[str],
        probes: Sequence[Mapping[str, Any]],
        category: str | None,
        wheel_file: str | None = None,
    ) -> None:
        if any(package["identifier"] == identifier for package in self.packages):
            raise InstallError(
                "already_provided",
                f"The stage holds {identifier} twice.",
                {"identifier": identifier},
            )
        functions = [fn for result in probes for fn in result.get("functions", [])]
        namespace = next(
            (result.get("namespace") for result in probes if "namespace" in result),
            None,
        )
        record["functions"] = [fn["id"] for fn in functions]
        record["namespace"] = namespace or record.get("namespace")
        methods = self.layout.get("method", {})
        listed = []
        for fn in functions:
            current = (methods.get(fn["id"]) or {}).get("family")
            node, label = suggest(
                fn["id"], category, namespace or fn["id"].partition(".")[0], current
            )
            listed.append(
                {
                    "id": fn["id"],
                    "signature": fn["params"],
                    "returns": fn["returns"],
                    "doc": fn.get("doc", ""),
                    "suggested_node": node,
                    "suggested_label": label,
                }
            )
        self.packages.append(
            {
                "identifier": identifier,
                "record": record,
                "staged": staged,
                "wheel_file": wheel_file,
            }
        )
        self.reply.append(
            {
                "identifier": identifier,
                "name": record["name"],
                "version": record["version"],
                "source": "wheel" if record["wheel"] else record["source"],
                "functions": listed,
                "left_out": [
                    n for result in probes for n in result.get("left_out", [])
                ],
                "errors": [e for result in probes for e in result.get("errors", [])],
                # a wheel's requirements pip does not install (wheel_requirements)
                "requires": [],
            }
        )

    def catalog_package(
        self,
        package: Mapping[str, Any],
        choice: tuple[str, Any],
        api_data: Mapping[str, Mapping[str, Any]],
        requested: bool,
        wheel_names: Mapping[str, str],
        latest: str | None = None,
    ) -> None:
        """Stages one catalog package; the catalog packages its wheel requires that the
        app's Python lacks are staged first (`wheel_names`: distribution ->
        identifier), so that its probe can import them. `latest`: the catalog's
        version of it here, which a wheel's record keeps beside the wheel's own."""
        identifier = package["identifier"]
        old = self.records.get(identifier) or {}
        kind, picked = choice
        record: dict[str, Any] = {
            "name": package["name"],
            "type": package["type"],
            "source": "vsrepo",
            "dependencies": [],
            "wheel": None,
            "description": package.get("description", ""),
            "website": package.get("website") or package.get("github") or "",
            "category": package.get("category"),
            "requested": requested or bool(old.get("requested")),
            "target": None,
        }
        if kind == "wheel":
            wheel: vsrepo_catalog.WheelRelease = picked
            if not wheel.filename.endswith(".whl"):
                raise InstallError(
                    "bad_record",
                    f"{identifier}'s wheel {wheel.filename!r} is not a .whl file.",
                    {"identifier": identifier, "member": wheel.filename},
                )
            _safe_relative(wheel.filename, identifier, True)
            target = self.filters / DOWNLOADS / wheel.filename
            _fetch(
                target,
                wheel.url,
                package["name"],
                wheel.sha256,
                self.progress,
                self.cancelled,
            )
            wheel_file = f"wheels/{wheel.filename}"
            (self.root / "wheels").mkdir(parents=True, exist_ok=True)
            _move(target, self.root / wheel_file)
            name = package.get("pypiname") or package.get("wheelname") or identifier
            record |= {
                "version": wheel.version,
                # what vsrepo_catalog.status compares with the catalog
                "catalog_version": latest,
                "files": [],
                "wheel": {
                    "distribution": distribution_name(name),
                    "version": wheel.version,
                },
            }
            requires = wheel_requirements(self.root / wheel_file, wheel_names)
            # the catalog packages it requires, so that a removal keeps them
            record["dependencies"] = [
                entry["identifier"] for entry in requires if entry["identifier"]
            ]
            self.stage_requirements(
                [
                    entry["identifier"]
                    for entry in requires
                    if entry["status"] == "missing" and entry["identifier"]
                ]
            )
            probes = self.probe_wheel(identifier, package, self.root / wheel_file)
            self.add(
                identifier, record, [], probes, package.get("category"), wheel_file
            )
            self.reply[-1]["requires"] = requires
            return
        release, build_name = picked
        build = release[build_name]
        base = "scripts" if package["type"] == "PyScript" else f"plugins/{SHARED}"
        files, staged = self.catalog_files(package, build, base)
        record |= {
            "version": release["version"],
            "files": files,
            "target": build_name,
            "dependencies": [
                d for d in package.get("dependencies", []) if isinstance(d, str)
            ],
        }
        if package["type"] == "PyScript":
            module = package.get("modulename") or identifier
            probes = [self.probe_script(identifier, self.root / "scripts", module)]
        else:
            binaries = [
                self.root / path
                for path in staged
                if path.lower().endswith(_PLUGIN_SUFFIXES)
            ]
            if api_data.get(identifier, {}).get("api") == 0 or not binaries:
                # models, runtimes or libraries: files only
                probes = []
            else:
                # an update from a wheel: its plugin is left out of the probe, and
                # the commit uninstalls the wheel
                previous = (old.get("wheel") or {}) if self.update else {}
                probes = self.probe_plugins(
                    identifier, binaries, previous.get("distribution")
                )
        self.add(identifier, record, staged, probes, package.get("category"))

    def probe_wheel(
        self, identifier: str, package: Mapping[str, Any], wheel: Path
    ) -> list[dict[str, Any]]:
        """The wheel's plugin files probed from a copy outside the app's Python (it is
        installed at commit); a wheel without one is probed as its module, with the
        stage's other unpacked wheels (its requirements) importable."""
        unpacked = self.folder / "w" / _safe_relative(identifier, identifier, True)
        # a wheel is a zip; extract() knows archives by their suffix
        copy = self.folder / "w" / f"{identifier}.zip"
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wheel, copy)
        try:
            archive.extract(copy, unpacked)
        except archive.ArchiveError as error:
            raise InstallError(
                error.code, str(error), {"identifier": identifier}
            ) from error
        plugins = sorted(
            path
            for path in unpacked.rglob("*")
            if path.is_file() and path.suffix.lower() in _PLUGIN_SUFFIXES
        )
        if plugins:
            old = self.records.get(identifier) if self.update else None
            previous = (old or {}).get("wheel") or {}
            return self.probe_plugins(identifier, plugins, previous.get("distribution"))
        module = package.get("modulename") or identifier
        others = [p for p in unpacked.parent.iterdir() if p.is_dir() and p != unpacked]
        return [self.probe_script(identifier, unpacked, module, sorted(others))]

    def user_file(self, path: Path) -> None:
        """A user's own package: a plugin file, a script, or a folder or archive
        (.zip, .7z, .rar) whose files stay together, at their relative paths. With a
        plugin file, the package goes into plugins/file-<sha256[:12]>/ and each plugin
        file is probed with the others beside it; its other files (a .py among them:
        a helper or an example, which the plugin does not need imported) are support
        files. Without one, its top-level .py files are scripts, in scripts/ with the
        rest beside them. A folder's or archive's identity is the SHA-256 of its
        files' sorted SHA-256s, a single file's its own."""
        path = Path(path)
        suffix = path.suffix.lower()
        copies = self.folder / "in" / str(len(self.packages))
        if path.is_dir():
            shutil.copytree(path, copies)
        elif path.is_file() and suffix in _ARCHIVE_SUFFIXES:
            if suffix == ".zip":
                # before extraction: Windows rewrites some names as it writes them
                try:
                    with zipfile.ZipFile(path) as zf:
                        members = [m.filename.rstrip("/") for m in zf.infolist()]
                except (zipfile.BadZipFile, OSError) as error:
                    raise InstallError(
                        "extract_failed", f"{path.name}: {error}", {"file": str(path)}
                    ) from error
                for member in members:
                    _safe_relative(member, path.name)
            try:
                archive.extract(path, copies)
            except archive.ArchiveError as error:
                raise InstallError(
                    error.code, str(error), {"file": str(path)}
                ) from error
        elif path.is_file() and suffix in (".py", *_PLUGIN_SUFFIXES):
            copies.mkdir(parents=True)
            shutil.copyfile(path, copies / path.name)
        else:
            raise InstallError(
                "unsupported",
                f"{path.name} is neither a plugin file, a Python script, a folder nor"
                " an archive.",
                {"file": str(path)},
            )
        files = {
            _safe_relative(source.relative_to(copies).as_posix(), path.name): source
            for source in sorted(copies.rglob("*"))
            if source.is_file()
        }
        hashes = {relative: sha256_of(source) for relative, source in files.items()}
        single = path.is_file() and suffix not in _ARCHIVE_SUFFIXES
        if single and hashes[path.name] != sha256_of(path):
            raise InstallError(
                "hash_mismatch",
                f"{path.name} changed while it was copied.",
                {"file": str(path)},
            )
        if single:
            identity = hashes[path.name]
        else:
            joined = "\n".join(sorted(hashes.values())).encode()
            identity = hashlib.sha256(joined).hexdigest()
        plugins = [r for r in hashes if r.lower().endswith(_PLUGIN_SUFFIXES)]
        scripts = [r for r in hashes if "/" not in r and r.lower().endswith(".py")]
        if not plugins and not scripts:
            raise InstallError(
                "unsupported",
                f"{path.name} holds no plugin file and no Python script.",
                {"file": str(path)},
            )
        folder = f"plugins/file-{identity[:12]}" if plugins else "scripts"
        label = path.stem if single and not plugins else f"file-{identity[:12]}"
        staged = [
            f"{folder}/{relative}"
            for relative, source in files.items()
            if self.place(label, source, f"{folder}/{relative}", hashes[relative])
        ]
        binaries = [
            self.root / folder / relative
            for relative in plugins
            if f"{folder}/{relative}" in staged
        ]
        if not staged or (plugins and not binaries):
            # the same files are installed
            raise InstallError(
                "already_provided",
                f"{path.name} is installed already.",
                {"identifier": label},
            )
        if plugins:
            probes = self.probe_plugins(path.name, binaries)
            identifier = probes[0]["identifier"]
        else:
            identifier = label
            probes = [
                self.probe_script(identifier, self.root / "scripts", relative[:-3])
                for relative in scripts
            ]
        record = {
            "name": path.stem if single else path.name,
            "type": "VSPlugin" if plugins else "PyScript",
            "source": "file",
            "version": identity[:12],
            "dependencies": [],
            "wheel": None,
            "files": [
                {"path": f"{folder}/{relative}", "sha256": hashes[relative]}
                for relative in files
            ],
            "description": "",
            "website": "",
            "category": None,
            "requested": True,
            "target": None,
        }
        self.add(identifier, record, staged, probes, None)


def stage(
    storage: Path,
    identifiers: Sequence[str] = (),
    files: Sequence[Path] = (),
    *,
    progress: Progress,
    cancelled: Cancelled,
    loaded: Collection[str] = (),
    pip: Collection[str] = (),
    update: bool = False,
) -> dict[str, Any]:
    """Downloads, verifies and probes catalog packages (with what they need that is
    not installed) or the user's own files into a new stage, and returns
    {stage_id, packages: [{identifier, name, version, source, functions: [{id,
    signature, returns, doc, suggested_node, suggested_label}], left_out, errors}],
    skipped: [{identifier, reason}]}. `loaded` holds the plugin identifiers the scan
    sees and `pip` the app's Python's distributions (a package they provide is
    skipped). `update`: the identifiers are installed packages to replace. The
    installed set is never changed; a failure deletes the stage (an unfinished
    download stays and is resumed)."""
    refuse_while_recovering(storage)
    filters = _filters(storage)
    stage_id = uuid.uuid4().hex[:12]
    folder = filters / STAGING / stage_id
    folder.mkdir(parents=True)
    try:
        stager = _Stager(storage, folder, update, progress, cancelled)
        skipped: list[dict[str, str]] = []
        if identifiers:
            skipped = _stage_catalog(stager, identifiers, loaded, pip)
        for path in files:
            stager.user_file(Path(path))
        for leftover in ("x", "w", "in"):
            if (folder / leftover).exists():
                shutil.rmtree(folder / leftover)
        _write_json(
            folder / STAGE_FILE,
            {"stage_id": stage_id, "update": update, "packages": stager.packages},
        )
    except BaseException:
        shutil.rmtree(folder)
        raise
    return {"stage_id": stage_id, "packages": stager.reply, "skipped": skipped}


def _stage_catalog(
    stager: _Stager,
    identifiers: Sequence[str],
    loaded: Collection[str],
    pip: Collection[str],
) -> list[dict[str, str]]:
    try:
        catalog = vsrepo_catalog.load_catalog(stager.filters / "catalog")
    except (OSError, ValueError, vsrepo_catalog.CatalogError) as error:
        raise InstallError(
            "bad_record", f"The package catalog cannot be read: {error}"
        ) from error
    target = vsrepo_catalog.target_name()
    level = vsrepo_catalog.cpu_level()
    api_data = vsrepo_catalog.load_api_data()
    python_tag, platform_tag = _python_tags()
    for identifier in identifiers:
        if identifier not in catalog:
            raise InstallError(
                "bad_record", f"The catalog has no package {identifier!r}."
            )
        if stager.update and identifier not in stager.records:
            raise InstallError("bad_record", f"{identifier} is not installed.")
    choices: dict[str, tuple[str, Any]] = {}

    def choose(identifier: str) -> tuple[str, Any]:
        if identifier in choices:
            return choices[identifier]
        package = catalog[identifier]
        replaced = stager.update and identifier in identifiers
        state = vsrepo_catalog.status(
            package, target, level, loaded=loaded, pip=pip, api_data=api_data
        )
        choice: tuple[str, Any]
        if state.status == "provided" and not replaced:
            choice = ("provided", None)
        elif state.status == "unsupported" and state.reason == "no_plugin":
            # models, runtimes or libraries: installed as files
            choice = ("catalog", vsrepo_catalog.pick_release(package, target, level))
        elif state.status == "unsupported":
            raise InstallError(
                "unsupported",
                f"{package['name']} cannot run here ({state.reason}).",
                {"identifier": identifier, "reason": state.reason},
            )
        else:
            wheel = None
            name = package.get("pypiname")
            if name:
                try:
                    wheel = vsrepo_catalog.wheel_release(
                        name, python_tag, platform_tag, _fetch_json
                    )
                except vsrepo_catalog.CatalogError as error:
                    raise InstallError(
                        "download_failed",
                        str(error),
                        {"url": vsrepo_catalog.INDEX_URL.format(name=name)},
                    ) from error
            elif package["type"] == "PyWheel":
                release, build = vsrepo_catalog.pick_release(package, target) or (
                    {},
                    "",
                )
                wheel = vsrepo_catalog.WheelRelease(
                    release["version"],
                    # the URL's own name: pip installs a file named .whl only
                    vsrepo_catalog.release_layout(release[build]["url"], {})[0],
                    release[build]["url"],
                    release[build]["hash"],
                )
            if wheel is not None:
                choice = ("wheel", wheel)
            else:
                # no wheel for this Python: the catalog's own build, if it can run
                alone = vsrepo_catalog.status(
                    {**package, "pypiname": None},
                    target,
                    level,
                    api_data=api_data,
                )
                if alone.status == "unsupported":
                    raise InstallError(
                        "unsupported",
                        f"{package['name']} has no wheel for this Python, and its"
                        f" catalog build cannot run here ({alone.reason}).",
                        {"identifier": identifier, "reason": alone.reason},
                    )
                picked = vsrepo_catalog.pick_release(package, target, level)
                choice = ("catalog", picked)
        choices[identifier] = choice
        return choice

    installed = set(stager.records) - (set(identifiers) if stager.update else set())
    try:
        order = vsrepo_catalog.closure(
            catalog,
            identifiers,
            installed,
            follow=lambda identifier: choose(identifier)[0] == "catalog",
        )
    except vsrepo_catalog.CatalogError as error:
        raise InstallError("bad_record", str(error)) from error
    wheel_names = {
        distribution_name(package["pypiname"]): identifier
        for identifier, package in catalog.items()
        if package.get("pypiname")
    }
    # what the app's Python has now, for the wheels' requirements
    scan_installed_packages()
    skipped = []
    planned = set(installed)

    def stage_closure(wanted: list[str]) -> None:
        # also a wheel's missing requirements that the catalog has, staged before
        # the wheel (stage_requirements)
        for identifier in vsrepo_catalog.closure(
            catalog,
            [w for w in wanted if w not in planned],
            planned,
            follow=lambda name: choose(name)[0] == "catalog",
        ):
            if identifier in planned:
                continue
            planned.add(identifier)
            choice = choose(identifier)
            if choice[0] == "provided":
                skipped.append({"identifier": identifier, "reason": "provided"})
                continue
            latest = vsrepo_catalog.pick_release(catalog[identifier], target, level)
            stager.catalog_package(
                catalog[identifier],
                choice,
                api_data,
                identifier in identifiers,
                wheel_names,
                None if latest is None else latest[0]["version"],
            )

    stager.stage_requirements = stage_closure
    stage_closure(order)
    return skipped


def update(
    storage: Path,
    identifiers: Sequence[str],
    *,
    progress: Progress,
    cancelled: Cancelled,
    loaded: Collection[str] = (),
    pip: Collection[str] = (),
) -> dict[str, Any]:
    """stage() of installed packages' newest releases; their commit keeps the
    placements of the functions that still exist."""
    return stage(
        storage,
        identifiers,
        progress=progress,
        cancelled=cancelled,
        loaded=loaded,
        pip=pip,
        update=True,
    )


def discard(storage: Path, stage_id: str) -> None:
    """Deletes a stage that was not committed."""
    folder = _stage_folder(storage, stage_id)
    if (folder / JOURNAL).exists():
        raise InstallError(
            "busy",
            f"A commit of {stage_id} did not finish; clean_staging rolls it back.",
            {"stage_id": stage_id},
        )
    if folder.exists():
        shutil.rmtree(folder)


def _pip(python: Path, arguments: Sequence[str], what: str) -> None:
    command = [
        *pip_command(python),
        *arguments,
        "--disable-chainner_pip-version-check",
    ]
    try:
        done = subprocess.run(
            command,
            env=PIP_ENV,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=PIP_TIMEOUT,
            check=False,
            creationflags=_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise InstallError(
            "load_failed", f"pip could not {what}: {error}", {"command": command}
        ) from error
    if done.returncode != 0:
        output = "\n".join(
            (done.stdout + done.stderr).strip().splitlines()[-PIP_REASON_LINES:]
        )
        locked = "WinError 5" in output or "WinError 32" in output
        raise InstallError(
            "in_use" if locked else "load_failed",
            f"pip could not {what}:\n{output}",
            {"command": command},
        )


def _move(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(source, target)
    except PermissionError as error:
        raise InstallError(
            "in_use",
            f"{source} is in use by another process.",
            {"path": str(source)},
        ) from error


def _prune(filters: Path, paths: Iterable[str]) -> None:
    """Removes the folders the deleted files leave empty, up to plugins/ and scripts/."""
    keep = {filters / "plugins", filters / "scripts", filters / "plugins" / SHARED}
    for path in paths:
        folder = (filters / path).parent
        while folder not in keep and filters in folder.parents:
            if not folder.is_dir() or any(folder.iterdir()):
                break
            folder.rmdir()
            folder = folder.parent


def _required_by(records: dict[str, Any]) -> None:
    for identifier, record in records.items():
        record["required_by"] = sorted(
            other
            for other, entry in records.items()
            if identifier in entry.get("dependencies", [])
        )


def _apply(
    storage: Path,
    folder: Path,
    out: Sequence[str],
    into: Mapping[str, str],
    doc: dict[str, Any] | None,
    base_revision: int,
    install: Sequence[tuple[str, str, bool]],
    uninstall: Sequence[str],
    records: dict[str, Any],
    python: Path,
    progress: Progress,
) -> int:
    """The steps of a commit or a removal after its checks (see commit()). `out` are
    installed paths to back up (replaced or deleted), `into` the staged paths to
    publish with their SHA-256, `install` (wheel file, distribution, new) the wheels, `uninstall` distributions.
    Returns the layout's revision."""
    filters = _filters(storage)
    layout_file = layout.layout_path(storage)
    old_layout = layout_file.read_bytes() if layout_file.is_file() else None
    revision = base_revision if doc is None else base_revision + 1
    journal = {
        "out": list(out),
        "in": list(into),
        # what a rollback may move back: a published file with other content is a
        # later change's
        "hashes": dict(into),
        "layout": None if old_layout is None else old_layout.decode("utf-8"),
        "revision": None if doc is None else revision,
        "new_wheels": [distribution for _, distribution, new in install if new],
    }
    _write_json(folder / JOURNAL, journal)
    try:
        progress("Moving files", 0, len(out) + len(into))
        for path in out:
            _move(filters / path, folder / "backup" / path)
        for path in into:
            _move(folder / "root" / path, filters / path)
        if doc is not None:
            layout.write_layout(storage, doc, base_revision)
        for wheel, distribution, _new in install:
            progress(f"Installing {distribution}", 0, None)
            _pip(
                python,
                [
                    "install",
                    "--no-deps",
                    "--no-index",
                    "--no-cache-dir",
                    "--no-warn-script-location",
                    str(folder / "root" / wheel),
                ],
                f"install {distribution}",
            )
        for distribution in uninstall:
            progress(f"Removing {distribution}", 0, None)
            _pip(python, ["uninstall", "-y", distribution], f"remove {distribution}")
        _required_by(records)
        commits = [*read_installed(storage).get("commits", []), folder.name]
        _write_json(
            filters / INSTALLED,
            {
                "schema": SCHEMA,
                "commits": commits[-KEEP_COMMITS:],
                "packages": records,
            },
        )
    except BaseException as error:
        problems = _roll_back(storage, folder, journal, python)
        if isinstance(error, layout.LayoutError):
            raise InstallError(
                error.code, str(error), {"rollback": problems}
            ) from error
        if isinstance(error, InstallError) and problems:
            error.detail = {**(error.detail or {}), "rollback": problems}
        raise
    return revision


def _roll_back(
    storage: Path, folder: Path, journal: Mapping[str, Any], python: Path
) -> list[str]:
    """Undoes a commit's steps that ran, in reverse order, by what is on disk (so it
    also finishes a rollback a crash cut short), and deletes the journal; returns what
    it could not undo."""
    filters = _filters(storage)
    problems: list[str] = []
    for distribution in journal["new_wheels"]:
        try:
            _pip(python, ["uninstall", "-y", distribution], f"remove {distribution}")
        except InstallError as error:
            problems.append(str(error))
    if journal["revision"] is not None:
        try:
            current = layout.read_layout(storage).get("revision", 0)
        except layout.LayoutError as error:
            problems.append(str(error))
        else:
            if current == journal["revision"]:
                path = layout.layout_path(storage)
                if journal["layout"] is None:
                    path.unlink()
                else:
                    temporary = path.with_name(path.name + ".tmp")
                    temporary.write_text(
                        journal["layout"], encoding="utf-8", newline=""
                    )
                    os.replace(temporary, path)
    for path in reversed(journal["in"]):
        published, staged = filters / path, folder / "root" / path
        if (
            published.is_file()
            and not staged.exists()
            and sha256_of(published) == journal["hashes"][path]
        ):
            try:
                _move(published, staged)
            except InstallError as error:
                problems.append(str(error))
    for path in reversed(journal["out"]):
        backup, installed = folder / "backup" / path, filters / path
        if backup.exists() and not installed.exists():
            try:
                _move(backup, installed)
            except InstallError as error:
                problems.append(str(error))
    if not problems:
        (folder / JOURNAL).unlink()
    return problems


def _layout_for(storage: Path, base_revision: int) -> dict[str, Any]:
    try:
        doc = layout.read_layout(storage)
    except layout.LayoutError as error:
        raise InstallError(error.code, str(error)) from error
    if doc.get("revision", 0) != base_revision:
        raise InstallError(
            "stale_layout",
            f"The layout is at revision {doc.get('revision', 0)}, not {base_revision};"
            " reload it.",
        )
    return doc


def _check_layout(doc: Mapping[str, Any]) -> None:
    problems = layout.check_layout(doc)
    if problems:
        raise InstallError(problems[0].code, str(problems[0]))


def _owned(records: Mapping[str, Any], skip: Collection[str]) -> set[str]:
    return {
        _same(entry["path"])
        for identifier, record in records.items()
        if identifier not in skip
        for entry in record["files"]
    }


def _clean(folder: Path) -> list[str]:
    """Deletes a finished stage; a failure is returned (the next start retries)."""
    try:
        shutil.rmtree(folder)
    except OSError as error:
        return [f"{folder} was not deleted: {error}"]
    return []


def commit(
    storage: Path,
    stage_id: str,
    base_revision: int,
    new_nodes: Sequence[Mapping[str, str]],
    placements: Mapping[str, Mapping[str, Any]],
    *,
    python: Path,
    progress: Progress,
) -> dict[str, Any]:
    """Installs a stage: `new_nodes` [{name}] become user nodes, `placements` {function
    id: {family, label, hide}} go into the layout (an update keeps the placements of
    its functions that still exist). Returns {status, revision, installed, warnings}.

    The order of the steps; a failure in 3 to 7 rolls back the steps before it in
    reverse order (a crash from 2 on is rolled back by clean_staging at the next start):
    1. Check: the stage, the layout's revision (stale_layout before anything moves),
       the new nodes and placements (name_taken, bad_layout), and that no other
       package owns a staged path with other content (in_use).
    2. Journal: commit.json lists the moves, the old layout and the new wheels.
    3. Back up: the installed files the stage replaces or the update drops move into
       the stage's backup folder (a file another process holds gives in_use).
    4. Publish: the staged files move into place (os.replace on one volume).
    5. Layout: layout.toml through write_layout.
    6. pip: the wheels from their verified local files. A rollback after this uninstalls
       a wheel that was new, but cannot bring back the version an update replaced:
       status() then reports that package as an update.
    7. Record: installed.json, last; from here the commit is done.
    8. Clean: the stage folder and its backups are deleted (a failure is a warning;
       the next start deletes it)."""
    filters = _filters(storage)
    folder = _stage_folder(storage, stage_id)
    if (folder / JOURNAL).exists():
        raise InstallError(
            "busy", f"A commit of {stage_id} did not finish.", {"stage_id": stage_id}
        )
    refuse_while_recovering(storage)
    plan = _read_stage(folder)
    records = read_installed(storage)["packages"]
    doc = _layout_for(storage, base_revision)
    original = json.dumps(doc, sort_keys=True)
    nodes = doc.setdefault("node", {})
    for node in new_nodes:
        try:
            nodes[layout.node_key(node["name"], doc)] = {"name": node["name"]}
        except layout.LayoutError as error:
            raise InstallError(
                error.code, str(error), {"name": node["name"]}
            ) from error
    methods = doc.setdefault("method", {})
    identifiers = [package["identifier"] for package in plan["packages"]]
    staged_functions = {
        function_id
        for package in plan["packages"]
        for function_id in package["record"]["functions"]
    }
    unknown = sorted(set(placements) - staged_functions)
    if unknown:
        raise InstallError(
            "bad_layout",
            f"The stage has no function {', '.join(unknown)} to place.",
            {"functions": unknown},
        )
    new_records = {k: v for k, v in records.items() if k not in identifiers}
    for package in plan["packages"]:
        record = package["record"]
        old = records.get(package["identifier"])
        for function_id in set(old["functions"] if old else ()) - set(
            record["functions"]
        ):
            methods.pop(function_id, None)
        for function_id in record["functions"]:
            if function_id in placements:
                entry = {**methods.get(function_id, {}), **placements[function_id]}
                if record["description"]:
                    entry.setdefault("help", record["description"])
                methods[function_id] = entry
        new_records[package["identifier"]] = {
            **record,
            "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    _check_layout(doc)
    changed = json.dumps(doc, sort_keys=True) != original
    others = {
        _same(entry["path"]): (identifier, entry["sha256"])
        for identifier, record in records.items()
        if identifier not in identifiers
        for entry in record["files"]
    }
    into: dict[str, str] = {}
    for package in plan["packages"]:
        sha = {_same(e["path"]): e["sha256"] for e in package["record"]["files"]}
        for path in package["staged"]:
            owner = others.get(_same(path))
            if owner is not None and owner[1] != sha[_same(path)]:
                raise InstallError(
                    "in_use",
                    f"{package['identifier']} and {owner[0]} both install {path},"
                    " with other content.",
                    {"path": path, "packages": [package["identifier"], owner[0]]},
                )
            into[path] = sha[_same(path)]
    # a file the stage shares with an installed package (not staged) must still be
    # there: a removal since the stage may have deleted it
    publishing = {_same(path) for path in into}
    for package in plan["packages"]:
        for entry in package["record"]["files"]:
            shared = filters / entry["path"]
            if _same(entry["path"]) not in publishing and (
                not shared.is_file() or sha256_of(shared) != entry["sha256"]
            ):
                raise InstallError(
                    "bad_record",
                    f"{entry['path']}, which {package['identifier']} shares with an"
                    " installed package, changed since the stage; stage it again.",
                    {"path": entry["path"], "identifier": package["identifier"]},
                )
    kept = _owned(new_records, ())
    dropped = [
        entry["path"]
        for identifier in identifiers
        for entry in (records.get(identifier) or {"files": []})["files"]
        if _same(entry["path"]) not in kept
    ]
    out = sorted(
        {path for path in into if (filters / path).exists()}
        | {path for path in dropped if (filters / path).exists()}
    )
    install = [
        (
            package["wheel_file"],
            package["record"]["wheel"]["distribution"],
            not (records.get(package["identifier"]) or {}).get("wheel"),
        )
        for package in plan["packages"]
        if package["wheel_file"]
    ]
    # an update from a wheel to the catalog's own build
    uninstall = [
        records[package["identifier"]]["wheel"]["distribution"]
        for package in plan["packages"]
        if not package["record"]["wheel"]
        and (records.get(package["identifier"]) or {}).get("wheel")
    ]
    revision = _apply(
        storage,
        folder,
        out,
        into,
        doc if changed else None,
        base_revision,
        install,
        uninstall,
        new_records,
        python,
        progress,
    )
    _prune(filters, dropped)
    return {
        "status": "ok",
        "revision": revision,
        "installed": identifiers,
        "warnings": _clean(folder),
    }


def remove(
    storage: Path,
    identifiers: Sequence[str],
    base_revision: int,
    *,
    python: Path,
    progress: Progress,
    remove_unused_dependencies: bool = False,
) -> dict[str, Any]:
    """Removes installed packages that no other installed package needs: exactly the
    files their records list that no remaining package also owns, their wheels (pip)
    and their functions' placements; with `remove_unused_dependencies`, also the
    dependencies installed for them alone. Returns {status, removed, revision,
    warnings}. The steps are commit()'s 2 to 8, with pip uninstalling."""
    refuse_while_recovering(storage)
    filters = _filters(storage)
    records = read_installed(storage)["packages"]
    for identifier in identifiers:
        if identifier not in records:
            raise InstallError("bad_record", f"{identifier} is not installed.")
    targets = set(identifiers)
    while remove_unused_dependencies:
        unused: set[str] = set()
        for identifier in targets:
            for dependency in records[identifier].get("dependencies", []):
                record = records.get(dependency)
                if (
                    record is not None
                    and dependency not in targets
                    and not record.get("requested")
                    and set(record.get("required_by", [])) <= targets
                ):
                    unused.add(dependency)
        if not unused:
            break
        targets |= unused
    for identifier in sorted(targets):
        needed = set(records[identifier].get("required_by", [])) - targets
        if needed:
            raise InstallError(
                "in_use",
                f"{identifier} is needed by {', '.join(sorted(needed))}.",
                {"identifier": identifier, "required_by": sorted(needed)},
            )
    removed = [records[identifier] for identifier in sorted(targets)]
    doc = _layout_for(storage, base_revision)
    methods = doc.get("method", {})
    gone = {
        function_id
        for record in removed
        for function_id in record["functions"]
        if function_id in methods
    }
    for function_id in gone:
        del methods[function_id]
    kept = _owned(records, targets)
    out = sorted(
        {
            entry["path"]
            for record in removed
            for entry in record["files"]
            if _same(entry["path"]) not in kept and (filters / entry["path"]).exists()
        }
    )
    uninstall = [
        record["wheel"]["distribution"] for record in removed if record.get("wheel")
    ]
    remaining = {k: v for k, v in records.items() if k not in targets}
    folder = filters / STAGING / uuid.uuid4().hex[:12]
    folder.mkdir(parents=True)
    revision = _apply(
        storage,
        folder,
        out,
        {},
        doc if gone else None,
        base_revision,
        [],
        uninstall,
        remaining,
        python,
        progress,
    )
    _prune(filters, out)
    return {
        "status": "ok",
        "removed": sorted(targets),
        "revision": revision,
        "warnings": _clean(folder),
    }


def clean_staging(storage: Path, python: Path) -> list[str]:
    """At start: rolls back a commit a crash cut short (installed.json does not name
    it) and deletes every stage, each folder by itself. Returns what could not be
    undone or deleted, an unexpected failure with its traceback."""
    filters = _filters(storage)
    staging = filters / STAGING
    if not staging.is_dir():
        return []
    problems: list[str] = []
    try:
        committed: set[str] | None = set(read_installed(storage).get("commits", []))
    except InstallError as error:
        # which journals finished is unknown: they stay for the next start
        committed = None
        problems.append(f"No commit journal was rolled back: {error}")
    for folder in sorted(staging.iterdir()):
        journal_file = folder / JOURNAL
        try:
            if journal_file.exists():
                if committed is None:
                    continue
                if folder.name not in committed:
                    journal = json.loads(journal_file.read_text(encoding="utf-8"))
                    undone = _roll_back(storage, folder, journal, python)
                    if undone:
                        problems += undone
                        continue
            problems += _clean(folder)
        except Exception as error:
            problems.append(
                f"The stage {folder.name} was not recovered:\n"
                + "".join(traceback.format_exception(error))
            )
    return problems
