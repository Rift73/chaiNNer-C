from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from functools import cache
from types import ModuleType
from typing import TYPE_CHECKING, Callable, Iterable, Iterator
from urllib.parse import unquote

from custom_types import UpdateProgressFn

# run.py imports this module before it starts the worker, which asyncio's import
# (~0.09 s, logging's with it) would delay: the coroutines below import it, as they
# run in the host's event loop, which has imported it already.
if TYPE_CHECKING:
    from logging import Logger

python_path = sys.executable
dir_path = os.path.dirname(os.path.realpath(__file__))
# chainner_pip with the fix for wheels it downloaded twice
run_chainner_pip = os.path.join(dir_path, "run_chainner_pip.py")

installed_packages: dict[str, str] = {}

COLLECTING_REGEX = re.compile(r"Collecting ([a-zA-Z0-9-_]+)")
# The package of a file pip downloads, from the file's name (name-version...), as in
# "Downloading https://download.pytorch.org/whl/cu132/torch-2.14.1%2Bcu132-...whl"
DOWNLOADING_REGEX = re.compile(r"Downloading (?:\S*/)?([^/\s]+?)-\d")
UNINSTALLING_REGEX = re.compile(r"Uninstalling ([a-zA-Z0-9-_]+)-+")
# pip's --progress-bar=raw line while a file downloads: the bytes so far and the
# file's size, 0 when the index did not give one
RAW_PROGRESS_REGEX = re.compile(r"Progress (\d+) of (\d+)")
# The file of pip's "Downloading <file or URL> (<size>)" line, or of the line of its
# retry that resumes a download cut short
DOWNLOADING_FILE_REGEX = re.compile(
    r"\s*(?:Downloading|Resuming download) (?:\S*/)?(\S+)"
)
# Seconds between two progress lines of one download in the log
PROGRESS_LINE_INTERVAL = 2.0

DEP_MAX_PROGRESS = 0.8

# Never uninstalled as a dependency nothing needs (unneeded_dependencies): the
# installer, and NumPy and SciPy, which chaiNNer-C's code imports without a package
# that lists them.
KEPT_DISTRIBUTIONS = frozenset({"pip", "setuptools", "wheel", "numpy", "scipy"})

# How many of pip's last output lines a failed run's message can carry.
PIP_REASON_LINES = 10
# How an OSError for a full disk reads in pip's output (POSIX; Windows' disk full
# and handle disk full).
DISK_FULL_ERRORS = ("[Errno 28]", "[WinError 112]", "[WinError 39]")

ENV = {
    **os.environ,
    "PYTHONIOENCODING": "utf-8",
    # Disable user site-packages to prevent pip from using global Python packages
    # This ensures packages are installed in chaiNNer's isolated environment
    "PYTHONNOUSERSITE": "1",
}


@dataclass(frozen=True)
class DependencyInfo:
    package_name: str
    version: str
    display_name: str | None = None
    from_file: str | None = None
    extra_index_url: str | None = None
    url: str | None = None
    # The distributions it replaces (api.Dependency.replaces)
    replaces: tuple[str, ...] = ()

    @property
    def distribution(self) -> str:
        return distribution_name(self.package_name)


def distribution_name(package_name: str) -> str:
    """The name pip lists (and uninstalls) a package by: without the [extras] it was
    installed with, as in "vsjetpack[deinterlace]", and normalized as pip compares
    names (PEP 503), since pip lists a package by the spelling in its own metadata:
    "onnx_graphsurgeon" for onnx-graphsurgeon."""
    return re.sub(r"[-_.]+", "-", package_name.split("[", 1)[0]).lower()


@cache
def _version_module() -> ModuleType:
    """packaging's version module. A fresh Python has no packaging until the server's
    dependencies are installed, and the installed packages are listed before that: the
    pip every Python chaiNNer-C runs has carries the same module."""
    try:
        return importlib.import_module("packaging.version")
    except ModuleNotFoundError:
        return importlib.import_module("pip._vendor.packaging.version")


def listed_version(version: str) -> str:
    """The version as pip lists it: in packaging's canonical form, so "v17.1" is 17.1
    and "1.0RC1" is 1.0rc1. A version that is not one stays as the metadata has it."""
    versions = _version_module()
    try:
        return str(versions.Version(version))
    except versions.InvalidVersion:
        return version


def scan_installed_packages() -> None:
    """Fills installed_packages with the distributions this Python has, as `pip list`
    lists them (pip reads the same metadata), in this process: a pip process takes
    0.3-1 s. The first distribution on sys.path wins a name, as for imports and pip.

    Run again after every pip run: importlib's caches of the folders are dropped, so
    what pip added or removed is found, and the dict is updated in place, as other
    modules hold it."""
    importlib.invalidate_caches()
    found: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        metadata = distribution.metadata
        name = metadata["Name"]
        if name:
            found.setdefault(
                distribution_name(name), listed_version(metadata["Version"])
            )
    installed_packages.clear()
    installed_packages.update(found)


def pin(dependency: DependencyInfo) -> str:
    package_name = dependency.package_name

    if dependency.from_file is not None:
        whl_file = f"{dir_path}/whls/{package_name}/{dependency.from_file}"
        if os.path.isfile(whl_file):
            return whl_file

    if dependency.url is not None:
        return f"{package_name} @ {dependency.url}"

    return f"{package_name}=={dependency.version}"


SEMVER_REGEX = re.compile(r"(\d+)(?:\.(\d+)(?:\.(\d+))?)?")


def coerce_semver(version: str) -> tuple[int, int, int]:
    match = re.search(SEMVER_REGEX, version)
    if match:
        return (
            int(match.group(1) or 0),
            int(match.group(2) or 0),
            int(match.group(3) or 0),
        )
    return (0, 0, 0)


def replaced(replaces: Iterable[str], name: str, version: str) -> bool:
    """Whether the installed distribution `name` (as pip lists it) at `version` is one
    of the builds `replaces` names (api.Dependency.replaces): a distribution, any of its
    builds, or "<distribution>+<label>", its builds whose local version label starts
    with label ("torch+rocm": torch 2.14.1+rocm7.14, not 2.14.1+cu132 or 2.14.1). A
    distribution ending in "*" names every distribution whose name starts with the rest
    ("rocm-sdk-device-*": rocm-sdk-device-gfx1100)."""
    for entry in replaces:
        distribution, _, label = entry.partition("+")
        pattern = distribution_name(distribution)
        if (
            name.startswith(pattern[:-1]) if pattern.endswith("*") else name == pattern
        ) and version.partition("+")[2].startswith(label):
            return True
    return False


def filter_necessary_to_install(dependencies: Iterable[DependencyInfo]):
    """
    Filters out dependencies that are already installed and have the same or higher version.
    """
    dependencies_to_install: list[DependencyInfo] = []
    for dependency in dependencies:
        version = installed_packages.get(dependency.distribution, None)
        if version:
            installed_version = coerce_semver(version)
            dep_version = coerce_semver(dependency.version)
            # A local label (spandrel 0.4.2+c2, the fork's build) is a different
            # build of the same numbers: only that exact version satisfies it. An
            # installed build the dependency replaces never does (PyTorch's ROCm
            # build where the CPU build is listed).
            if (
                installed_version < dep_version
                or ("+" in dependency.version and version != dependency.version)
                or replaced(dependency.replaces, dependency.distribution, version)
            ):
                dependencies_to_install.append(dependency)
        elif not version:
            dependencies_to_install.append(dependency)
    return dependencies_to_install


def replaced_distributions(
    dependencies: Iterable[DependencyInfo],
) -> list[DependencyInfo]:
    """The installed distributions the dependencies replace: other builds of their
    modules under another name (onnxruntime-gpu for onnxruntime-migraphx), builds of
    their own distribution they name by local label (PyTorch's ROCm build), and what
    only the replaced builds ran on (ROCm's runtime). pip would install over the first's
    files and keep both listed, and a later uninstall of either would delete files the
    other needs; it would keep the second where the dependency's version names no label
    (torch==2.14.1 is met by 2.14.1+rocm7.14) and never remove the third. So the
    installer uninstalls them first."""
    names = sorted(
        {
            name
            for dep in dependencies
            if dep.replaces
            for name, version in installed_packages.items()
            if replaced(dep.replaces, name, version)
        }
    )
    return [
        DependencyInfo(package_name=name, version=installed_packages[name])
        for name in names
    ]


def unneeded_dependencies(
    leaving: Iterable[DependencyInfo], keep: Iterable[str]
) -> list[DependencyInfo]:
    """The installed distributions pip pulled in for `leaving` that nothing staying
    installed needs, for an uninstall to remove with them: their requirements (with
    the extras `leaving` names), followed through their own, except what a
    distribution staying installed requires (under any of its extras), what shares a
    file with one (or has no RECORD), what was installed by name (pip's REQUESTED
    mark: chaiNNer-C's server packages, the user's own installs), KEPT_DISTRIBUTIONS
    and `keep` (distribution names: what chaiNNer-C lists itself). Raises ValueError for a requirement that cannot be read: what its
    distribution needs is unknown."""
    # pip's own reading of requirements, as pip installed them.
    from pip._vendor.packaging.requirements import Requirement

    found: dict[str, importlib.metadata.Distribution] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            found.setdefault(distribution_name(name), distribution)

    def required(
        distribution: importlib.metadata.Distribution, extras: frozenset[str] | None
    ) -> dict[str, frozenset[str]]:
        """The installed distributions it requires on this Python, each with the
        extras it asks for; with the given extras, or under any of its own (None)."""
        if extras is None:
            extras = frozenset(distribution.metadata.get_all("Provides-Extra") or ())
        names: dict[str, frozenset[str]] = {}
        for text in distribution.requires or ():
            requirement = Requirement(text)
            marker = requirement.marker
            if marker is not None and not any(
                marker.evaluate({"extra": extra}) for extra in ("", *extras)
            ):
                continue
            name = distribution_name(requirement.name)
            if name in found:
                names.setdefault(name, frozenset(requirement.extras))
        return names

    removing = {dep.distribution for dep in leaving}
    pulled: dict[str, frozenset[str]] = {}
    pending = [
        (dep.distribution, frozenset(Requirement(dep.package_name).extras))
        for dep in leaving
        if dep.distribution in found
    ]
    while pending:
        name, extras = pending.pop()
        for dependency, its_extras in required(found[name], extras).items():
            if dependency not in removing and dependency not in pulled:
                pulled[dependency] = its_extras
                pending.append((dependency, its_extras))
    needs = {
        name: set(required(distribution, None))
        for name, distribution in found.items()
        if name not in removing
    }

    def files(distribution: importlib.metadata.Distribution) -> frozenset[str] | None:
        """The files its RECORD lists, outside metadata folders; None without one."""
        listed = distribution.files
        if listed is None:
            return None
        return frozenset(
            os.path.normcase(os.path.normpath(str(path)))
            for path in listed
            if not path.parts[0].endswith((".dist-info", ".egg-info"))
        )

    # The distributions that list each file, but `leaving`.
    owners: dict[str, set[str]] = {}
    for name, distribution in found.items():
        if name not in removing:
            for path in files(distribution) or ():
                owners.setdefault(path, set()).add(name)
    kept = KEPT_DISTRIBUTIONS.union(keep)
    records = {
        name: files(found[name])
        for name in pulled
        if name not in kept and found[name].read_text("REQUESTED") is None
    }
    # Without a RECORD, what an uninstall would delete is unknown: it stays.
    unneeded = {name for name, record in records.items() if record is not None}
    # Down to what no distribution that stays (all but these and `leaving`) needs,
    # and what shares no file with one: pip deletes every file of a RECORD, and
    # urllib3-future (vs-jetpack's niquests) installs into urllib3's folder, over 30
    # of urllib3's own files, which requests needs.
    while needed := {
        dependency
        for name, dependencies in needs.items()
        if name not in unneeded
        for dependency in dependencies
        if dependency in unneeded
    } | {
        name
        for name in unneeded
        if any(
            owner != name and owner not in unneeded
            for path in records[name] or ()
            for owner in owners[path]
        )
    }:
        unneeded -= needed
    return [
        DependencyInfo(package_name=name, version=found[name].version)
        for name in sorted(unneeded)
    ]


def extra_index_args(dependencies: Iterable[DependencyInfo]) -> list[str]:
    """pip's --extra-index-url arguments, one per URL: pip takes a comma-joined
    list as a single URL, which matches nothing."""
    urls = sorted(
        {
            dep_info.extra_index_url
            for dep_info in dependencies
            if dep_info.extra_index_url
        }
    )
    return [arg for url in urls for arg in ("--extra-index-url", url)]


def pip_error_message(action: str, last_lines: Iterable[str]) -> str:
    """The message of a failed pip run, with pip's reason: its last lines from its
    first error on, plus the warning just before it (the last retry of an
    unreachable index). A report too long for the lines kept (a crash's traceback)
    is shown by its end. A full disk is named first, as pip's report reads like any
    other OSError."""
    lines = list(last_lines)
    first_error = next(
        (i for i, line in enumerate(lines) if line.startswith(("ERROR:", "error:"))),
        0,
    )
    if first_error > 0 and lines[first_error - 1].startswith("WARNING:"):
        first_error -= 1
    if any(error in line for line in lines for error in DISK_FULL_ERRORS):
        summary = (
            f"Disk space ran out while {action} dependencies."
            " Please free up disk space and try again."
        )
    else:
        summary = f"An error occurred while {action} dependencies."
    return "\n".join([summary, *lines[first_error:]])


def readable_pip_output(
    lines: Iterable[str], clock: Callable[[], float]
) -> Iterator[str]:
    """pip's output lines (run with --progress-bar=raw), its progress lines replaced by
    a readable one at most every PROGRESS_LINE_INTERVAL seconds of a download. Without
    a terminal pip prints nothing else while a file downloads, and the native program
    ends a start whose log stops growing: these lines exist only while bytes arrive,
    so its limit still means that nothing is happening."""
    name = "a file"
    shown = clock()
    for read in lines:
        line = read.rstrip("\n")
        progress = RAW_PROGRESS_REGEX.fullmatch(line)
        if progress is None:
            downloading = DOWNLOADING_FILE_REGEX.match(line)
            if downloading is not None:
                name = unquote(downloading.group(1))
                shown = clock()
            yield line
            continue
        now = clock()
        if now - shown < PROGRESS_LINE_INTERVAL:
            continue
        shown = now
        current, total = int(progress.group(1)), int(progress.group(2))
        if total > 0:
            unit_size, unit = size_unit(total)
            yield (
                f"Downloading {name}: {current * 100 // total}%"
                f" ({current / unit_size:.1f} of {total / unit_size:.1f} {unit})"
            )
        else:
            unit_size, unit = size_unit(current)
            yield f"Downloading {name}: {current / unit_size:.1f} {unit}"


def size_unit(amount: int) -> tuple[int, str]:
    """The unit an amount of bytes reads best in, in pip's decimal units."""
    if amount >= 1_000_000_000:
        return 1_000_000_000, "GB"
    if amount >= 1_000_000:
        return 1_000_000, "MB"
    return 1_000, "kB"


def install_dependencies_sync(
    dependencies: list[DependencyInfo],
):
    dependencies_to_install = filter_necessary_to_install(dependencies)
    if len(dependencies_to_install) == 0:
        return 0

    uninstall_dependencies_sync(replaced_distributions(dependencies_to_install))
    command = [
        python_path,
        "-m",
        "pip",
        "install",
        *[pin(dep_info) for dep_info in dependencies_to_install],
        "--disable-pip-version-check",
        "--no-warn-script-location",
        "--progress-bar=raw",
        *extra_index_args(dependencies_to_install),
    ]
    try:
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            # A byte that is not UTF-8 (a build tool's message in the console's code
            # page) is shown escaped instead of ending the read while pip still runs.
            errors="backslashreplace",
            env=ENV,
        ) as process:
            assert process.stdout is not None
            for line in readable_pip_output(process.stdout, time.monotonic):
                print(line, flush=True)
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        # pip changes more than these (their dependencies, a run that failed midway)
        scan_installed_packages()

    return len(dependencies_to_install)


class _PipProgress:
    """The progress callback while pip's output is read. A failing call ends the calls,
    not the read: pip is read to its end (with nobody reading, a full pipe would block
    it, and a half-done change is worse than a finished one), then `raise_error` raises
    the call's error."""

    def __init__(self, callback: UpdateProgressFn) -> None:
        self.callback = callback
        self.error: Exception | None = None

    async def __call__(
        self, message: str, progress: float, status_progress: float | None
    ) -> None:
        if self.error is None:
            try:
                await self.callback(message, progress, status_progress)
            except Exception as error:
                self.error = error

    def raise_error(self) -> None:
        if self.error is not None:
            raise self.error


async def install_dependencies(
    dependencies: list[DependencyInfo],
    update_progress_cb: UpdateProgressFn | None = None,
    logger: Logger | None = None,
):
    import asyncio

    # If there's no progress callback, just install the dependencies synchronously
    if update_progress_cb is None:
        return install_dependencies_sync(dependencies)

    dependencies_to_install = filter_necessary_to_install(dependencies)
    if len(dependencies_to_install) == 0:
        return 0

    await uninstall_dependencies(
        replaced_distributions(dependencies_to_install), update_progress_cb, logger
    )

    dependency_name_map = {
        dep_info.distribution: dep_info.display_name or dep_info.package_name
        for dep_info in dependencies_to_install
    }
    deps_count = len(dependencies_to_install)
    deps_counter = 0
    transitive_deps_counter = 0

    def get_progress_amount():
        transitive_progress = 1 - 1 / (2**transitive_deps_counter)
        progress = (deps_counter + transitive_progress) / (deps_count + 1)
        return min(max(0, progress), 1) * DEP_MAX_PROGRESS

    # Used to increment by a small amount between collect and download
    dep_small_incr = (DEP_MAX_PROGRESS / deps_count) / 2

    try:
        process = subprocess.Popen(
            [
                python_path,
                # TODO: Change this back to "pip" once pip updates with my changes
                run_chainner_pip,
                "install",
                *[pin(dep_info) for dep_info in dependencies_to_install],
                "--disable-chainner_pip-version-check",
                "--no-warn-script-location",
                "--progress-bar=json",
                "--no-cache-dir",
                *extra_index_args(dependencies_to_install),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            # A byte that is not UTF-8 (a build tool's message in the console's code
            # page) is shown escaped instead of ending the read while pip still runs.
            errors="backslashreplace",
            env=ENV,
        )
        assert process.stdout is not None
        last_lines: deque[str] = deque(maxlen=PIP_REASON_LINES)
        progress = _PipProgress(update_progress_cb)
        installing_name = "Unknown"
        # Up to the end of the output, which holds pip's error lines when it fails. Read
        # in a thread: pip can be silent for a long time (a slow index, its retries), and
        # the event loop must keep serving progress events and requests meanwhile.
        while nextline := await asyncio.to_thread(process.stdout.readline):
            line = nextline.strip()
            if not line:
                continue

            if not line.startswith("Progress:"):
                last_lines.append(line)
                if logger is not None:
                    logger.info(line)

            # The Collecting step of pip. It tells us what package is being installed.
            if "Collecting" in line:
                match = COLLECTING_REGEX.search(line)
                if match:
                    package_name = match.group(1)
                    installing_name = dependency_name_map.get(
                        distribution_name(package_name), None
                    )
                    if installing_name is None:
                        installing_name = package_name
                        transitive_deps_counter += 1
                    else:
                        deps_counter += 1
                    await progress(
                        f"Collecting {installing_name}...", get_progress_amount(), None
                    )
            # The Downloading step of pip. It tells us what package is currently being downloaded.
            # Later, we can use this to get the progress of the download.
            # For now, we just tell the user that it's happening.
            elif "Downloading" in line:
                # pip downloads the wheels it resolved from metadata files after the
                # last Collecting step, so the file names the package.
                match = DOWNLOADING_REGEX.search(line)
                if match:
                    package_name = match.group(1)
                    installing_name = dependency_name_map.get(
                        distribution_name(package_name), package_name
                    )
                await progress(
                    f"Downloading {installing_name}...",
                    get_progress_amount() + dep_small_incr,
                    None,
                )
            # We can parse this line to get the progress of the download, but only in our pip fork for now
            elif "Progress:" in line:
                json_line = line.replace("Progress:", "").strip()
                try:
                    parsed = json.loads(json_line)
                    current, total = parsed["current"], parsed["total"]
                    percent = (
                        current / total if total is not None and total > 0 else None
                    )
                except (ValueError, KeyError, TypeError) as e:
                    if logger is not None:
                        logger.warning("Unreadable pip progress line %r: %s", line, e)
                    continue
                if percent is not None:
                    await progress(
                        f"Downloading {installing_name}...",
                        get_progress_amount() + dep_small_incr,
                        percent,
                    )
            # The Installing step of pip. Installs happen for all the collected packages at once.
            # We can't get the progress of the installation, so we just tell the user that it's happening.
            elif "Installing collected packages" in line:
                await progress("Installing collected dependencies...", 0.9, None)

        exit_code = await asyncio.to_thread(process.wait)
        progress.raise_error()
        if exit_code != 0:
            raise ValueError(pip_error_message("installing", last_lines))

        await update_progress_cb("Finished installing dependencies...", 1, None)
    finally:
        # pip changes more than these (their dependencies, a run that failed midway)
        scan_installed_packages()

    return len(dependencies_to_install)


def uninstall_dependencies_sync(
    dependencies: list[DependencyInfo],
):
    if len(dependencies) == 0:
        return

    try:
        subprocess.check_call(
            [
                python_path,
                "-m",
                "pip",
                "uninstall",
                *[d.distribution for d in dependencies],
                "-y",
            ],
            env=ENV,
        )
    finally:
        # pip changes more than these (their dependencies, a run that failed midway)
        scan_installed_packages()


async def uninstall_dependencies(
    dependencies: list[DependencyInfo],
    update_progress_cb: UpdateProgressFn | None = None,
    logger: Logger | None = None,
):
    import asyncio

    # If there's no progress callback, just uninstall the dependencies synchronously
    if update_progress_cb is None:
        return uninstall_dependencies_sync(dependencies)

    if len(dependencies) == 0:
        return

    dependency_name_map = {
        dep_info.distribution: dep_info.display_name or dep_info.package_name
        for dep_info in dependencies
    }
    deps_count = len(dependencies)
    deps_counter = 0
    transitive_deps_counter = 0

    def get_progress_amount():
        transitive_progress = 1 - 1 / (2**transitive_deps_counter)
        progress = (deps_counter + transitive_progress) / (deps_count + 1)
        return min(max(0, progress), 1)

    # Used to increment by a small amount between collect and download
    dep_small_incr = (1 / deps_count) / 2

    try:
        process = subprocess.Popen(
            [
                python_path,
                "-m",
                # TODO: Change this back to "pip" once pip updates with my changes
                "chainner_pip",
                "uninstall",
                *[d.distribution for d in dependencies],
                "-y",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            # A byte that is not UTF-8 (a build tool's message in the console's code
            # page) is shown escaped instead of ending the read while pip still runs.
            errors="backslashreplace",
            env=ENV,
        )
        assert process.stdout is not None
        last_lines: deque[str] = deque(maxlen=PIP_REASON_LINES)
        progress = _PipProgress(update_progress_cb)
        uninstalling_name = "Unknown"
        # Up to the end of the output, which holds pip's error lines when it fails. Read
        # in a thread: pip can be silent for a long time (a slow index, its retries), and
        # the event loop must keep serving progress events and requests meanwhile.
        while nextline := await asyncio.to_thread(process.stdout.readline):
            line = nextline.strip()
            if not line:
                continue

            if not line.startswith("Progress:"):
                last_lines.append(line)
                if logger is not None:
                    logger.info(line)

            # The Uninstalling step of pip. It tells us what package is being UNinstalled.
            if "Uninstalling" in line:
                match = UNINSTALLING_REGEX.search(line)
                if match:
                    package_name = match.group(1)
                    uninstalling_name = dependency_name_map.get(
                        distribution_name(package_name), None
                    )
                    if uninstalling_name is None:
                        uninstalling_name = package_name
                        transitive_deps_counter += 1
                    else:
                        deps_counter += 1
                    await progress(
                        f"Uninstalling {uninstalling_name}...",
                        get_progress_amount(),
                        None,
                    )
            # The Downloading step of pip. It tells us what package is currently being downloaded.
            # Later, we can use this to get the progress of the download.
            # For now, we just tell the user that it's happening.
            elif "Successfully uninstalled" in line:
                await progress(
                    f"Uninstalled {uninstalling_name}.",
                    get_progress_amount() + dep_small_incr,
                    None,
                )

        exit_code = await asyncio.to_thread(process.wait)
        progress.raise_error()
        if exit_code != 0:
            raise ValueError(pip_error_message("uninstalling", last_lines))

        await update_progress_cb("Finished uninstalling dependencies...", 1, None)
    finally:
        # pip changes more than these (their dependencies, a run that failed midway)
        scan_installed_packages()


__all__ = [
    "ENV",
    "DependencyInfo",
    "install_dependencies",
    "install_dependencies_sync",
    "installed_packages",
    "python_path",
]
