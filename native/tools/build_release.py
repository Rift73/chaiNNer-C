#!/usr/bin/env python3
"""Build the Windows release zip of the native program from a clean commit.

Stages the release layout from the commit's tracked files and the given inputs, adds the
markers installed Electron releases need to accept it as an update, writes a reproducible
zip to <output-dir>, checks it (check_release_zip.py) and prints its name, size and
SHA-256. The zip is named for the product version (native/app/src/core/app_version.hpp).
A manifest for the commit is written beside the zip, never into it.

  chaiNNer.exe                         the built program (--gui-exe), whose build stamp must
                                       name the commit's tree (or --build-tree) clean
  LICENSE
  chaiNNer-cli.cmd                     the command-line launcher (tracked, copied as is)
  portable                             empty: the install is portable
  release-files.txt                    the entries the release owns (forge.config.js:278-300)
  resources/app/README.txt             only so that installed Electron releases accept it
  resources/editor/node-catalog.json   built from the commit (build_editor_catalog.py), or --catalog
  resources/fonts, locales, notices    tracked files
  resources/graphics/swiftshader/      (--software-renderer-dir, accepted by SHA-256)
  resources/src/                       tracked backend/src + the build's native binaries

The zip carries no Python: the program downloads it at first start. The stager
(stage_experimental_bundle.py) stages one for local try-outs.

Run with --help for the inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import check_release_zip
import package_files
import package_manifest
import stage_experimental_bundle as stager
from stage_experimental_bundle import BundleError, PlannedFile

PROJECT = Path(__file__).resolve().parents[2]
MANIFEST_SCHEMA = "chaiNNer-C/release/v1"
# The sentence of the tracked SwiftShader notice that points to the bundle manifest, which a
# release zip does not carry: the release states the hash itself.
NOTICE_MANIFEST_SENTENCE = (
    b"The bundle manifest records the original HTML's size and SHA-256 hash."
)
APP_MARKER = "resources/app/README.txt"
APP_MARKER_TEXT = (
    b"This folder holds only this note. chaiNNer-C v0.3.13 and earlier accept an\r\n"
    b"update only from a release that has it; the program does not use it.\r\n"
)
COPY_WORKERS = min(8, os.cpu_count() or 1)
CATALOG_BUILDER = "native/tools/build_editor_catalog.py"


def app_version(repo: Path) -> str:
    """The product version, read from the one definition the program compiles in."""
    header = repo / check_release_zip.APP_VERSION_HEADER
    found = check_release_zip.APP_VERSION.findall(header.read_text(encoding="utf-8"))
    if len(found) != 1:
        raise BundleError(f"{header} does not define CHAINNER_APP_VERSION once")
    return found[0]


def check_clean(repo: Path) -> None:
    """As the last release script: no tracked change, no untracked path under backend/src
    or src (ignored build outputs, such as the native binaries, are not reported)."""
    tracked = stager.git_output(
        repo, "status", "--porcelain", "--untracked-files=no"
    ).strip()
    if tracked:
        raise BundleError(
            f"{repo} has uncommitted changes in tracked files:\n{tracked}"
        )
    untracked = stager.git_output(
        repo,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "backend/src",
        "src",
    ).strip()
    if untracked:
        raise BundleError(
            f"{repo} has untracked paths under backend/src or src:\n{untracked}"
        )


def plan_software_renderer(folder: Path, repo: Path) -> list[PlannedFile]:
    """The software renderer and its notice, accepted only with the recorded SHA-256."""
    for name, expected in check_release_zip.SOFTWARE_RENDERER_SHA256.items():
        path = folder / name
        stager.reject_reparse(path, "software-renderer-dir")
        if not path.is_file():
            raise BundleError(f"Software renderer file not found: {path}")
        actual = package_files.hash_file(path)
        if actual != expected:
            raise BundleError(
                f"{path} has SHA-256 {actual}, not the recorded {expected} "
                "(check_release_zip.SOFTWARE_RENDERER_SHA256)"
            )
    planned, _ = stager.plan_swiftshader(folder, repo)
    return [
        PlannedFile(item.destination_rel, None, release_notice(item))
        if item.destination_rel == stager.SWIFTSHADER_NOTICE_REL
        else item
        for item in planned
    ]


def release_notice(item: PlannedFile) -> bytes:
    """The tracked notice with its manifest sentence replaced by the recorded hash."""
    assert item.source_path is not None
    text = item.source_path.read_bytes()
    if text.count(NOTICE_MANIFEST_SENTENCE) != 1:
        raise BundleError(
            f"{item.source_path} lacks the sentence {NOTICE_MANIFEST_SENTENCE.decode()!r}"
        )
    sha = check_release_zip.SOFTWARE_RENDERER_SHA256["LICENSES.chromium.html"]
    return text.replace(
        NOTICE_MANIFEST_SENTENCE,
        f"The original HTML's SHA-256 hash is {sha}.".encode("ascii"),
    )


def native_binaries(repo: Path) -> dict[str, Path]:
    backend = repo / "backend/src"
    tracked = stager.git_tracked_files(repo, "backend/src")
    present = check_release_zip.present_native_binaries(backend, tracked)
    allow = os.environ.get(package_files.ALLOW_NO_VOSR_PLUGIN) == "1"
    missing = sorted(check_release_zip.required_native_binaries(allow) - set(present))
    if missing:
        raise BundleError(
            f"{backend} lacks {missing}: build the native layer (native/MAINTAINING.md, "
            "section 8). Only for a release meant to lack the TensorRT plugins, set "
            f"{package_files.ALLOW_NO_VOSR_PLUGIN}=1."
        )
    for name, path in present.items():
        stager.assert_regular_pe(path, f"native binary {name}")
    return present


def build_catalog(repo: Path, args: argparse.Namespace) -> bytes:
    """The offline node catalog built from the repository's backend by its own
    build_editor_catalog.py, which loads the backend in-process (no server)."""
    if args.node_modules is None:
        raise BundleError(
            "Without --catalog the node catalog is built from the repository, which needs "
            "--node-modules (an installed node_modules: npm ci) for its run semantics"
        )
    with tempfile.TemporaryDirectory(prefix="node-catalog-") as folder:
        output = Path(folder) / "node-catalog.json"
        command = [
            sys.executable,
            "-B",
            str(repo / CATALOG_BUILDER),
            "--output",
            str(output),
            "--node-modules",
            str(args.node_modules),
        ]
        if args.node is not None:
            command += ["--node", args.node]
        if args.python is not None:
            command += ["--python", str(args.python)]
        done = subprocess.run(command, stdin=subprocess.DEVNULL, check=False)
        if done.returncode != 0:
            raise BundleError(
                f"{CATALOG_BUILDER} failed (exit {done.returncode}); no catalog was built"
            )
        return output.read_bytes()


def plan_release(
    repo: Path, gui_exe: Path, catalog: bytes, software_renderer: list[PlannedFile]
) -> list[PlannedFile]:
    planned = [
        PlannedFile(check_release_zip.EXECUTABLE, gui_exe, None),
        PlannedFile(check_release_zip.PORTABLE, None, b""),
        PlannedFile(
            check_release_zip.LAUNCHER,
            repo / check_release_zip.LAUNCHER_SOURCE,
            None,
        ),
        PlannedFile(APP_MARKER, None, APP_MARKER_TEXT),
        PlannedFile(check_release_zip.CATALOG, None, catalog),
        *software_renderer,
        *stager.plan_tracked_repo_assets(repo, native_binaries(repo)),
    ]
    tops = {item.destination_rel.split("/")[0] for item in planned}
    text = check_release_zip.release_files_text(tops)
    planned.append(
        PlannedFile(check_release_zip.RELEASE_FILES, None, text.encode("ascii"))
    )
    seen: dict[str, str] = {}
    for item in planned:
        folded = item.destination_rel.casefold()
        if folded in seen:
            raise BundleError(
                f"Two release files at {item.destination_rel} and {seen[folded]}"
            )
        seen[folded] = item.destination_rel
    return planned


def stage(planned: list[PlannedFile], folder: Path) -> dict[str, dict[str, object]]:
    folder.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=COPY_WORKERS) as pool:
        return dict(
            sorted(
                pool.map(
                    stager.write_planned_file, [(item, folder) for item in planned]
                )
            )
        )


def write_zip(folder: Path, zip_path: Path) -> None:
    """Every file below folder, in sorted order, with one date and one mode, forward
    slashes and no folder entries: the same folder gives the same bytes."""
    temporary = zip_path.with_name(zip_path.name + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
            for relative in package_files.walk(folder):
                source = folder / relative
                info = zipfile.ZipInfo(relative, check_release_zip.ZIP_DATE)
                info.create_system = check_release_zip.ZIP_SYSTEM
                info.external_attr = check_release_zip.ZIP_FILE_MODE << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                info.file_size = source.stat().st_size
                with source.open("rb") as reader, archive.open(info, "w") as writer:
                    shutil.copyfileobj(reader, writer, 1 << 20)
        os.replace(temporary, zip_path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gui-exe", type=Path, required=True, help="The built program (chaiNNer.exe)"
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        help="An offline node catalog with embedded runSemantics to ship instead of the"
        " one built from the commit",
    )
    parser.add_argument(
        "--node-modules",
        type=Path,
        help="Without --catalog: an installed node_modules (npm ci) for the catalog's"
        " run semantics (read only)",
    )
    parser.add_argument(
        "--node", help="Without --catalog: the Node of .nvmrc (default: node on PATH)"
    )
    parser.add_argument(
        "--python",
        type=Path,
        help="Without --catalog: the runtime the backend loads in, the lock runtime plus"
        " every optional package's dependencies (default: the lock runtime)",
    )
    parser.add_argument(
        "--software-renderer-dir",
        type=Path,
        required=True,
        help="A folder holding vk_swiftshader.dll, vk_swiftshader_icd.json and "
        "LICENSES.chromium.html with the recorded SHA-256 (read only)",
    )
    parser.add_argument("--repo-root", type=Path, default=PROJECT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where the zip and its manifest go (default <repo-root>/out/release)",
    )
    check_release_zip.add_build_stamp_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    repo = args.repo_root.resolve(strict=True)
    check_clean(repo)
    commit = stager.git_output(repo, "rev-parse", "HEAD").strip()
    output = (args.output_dir or repo / "out/release").resolve()
    zip_path = output / f"chaiNNer-C-v{app_version(repo)}-win-x64.zip"
    manifest_path = zip_path.with_suffix(".manifest.json")
    for path in (zip_path, manifest_path):
        if os.path.lexists(path):
            raise BundleError(f"{path} exists: nothing is overwritten")

    gui_exe = stager.resolve_gui_exe(args.gui_exe, None)
    tree, date = check_release_zip.expected_stamp(
        repo, commit, args.build_tree, args.build_date
    )
    refusal = check_release_zip.build_stamp_refusal(gui_exe.read_bytes(), tree, date)
    if refusal is not None:
        raise BundleError(
            f"{gui_exe} is not a clean build of the tree {tree} dated {date}: {refusal}."
            " Build the program at the commit (native/MAINTAINING.md, section 8)."
        )
    if args.catalog is not None:
        catalog = args.catalog.resolve(strict=True).read_bytes()
        catalog_label = str(args.catalog)
    else:
        catalog = build_catalog(repo, args)
        catalog_label = CATALOG_BUILDER
    catalog_info = stager.validate_catalog_bytes(catalog, catalog_label)
    refusal = check_release_zip.catalog_refusal(catalog, repo, commit, tree, date)
    if refusal is not None:
        raise BundleError(
            f"{catalog_label} is not the node catalog of the tree {tree} dated {date}:"
            f" {refusal}. Build it at the commit with {CATALOG_BUILDER}"
            " (native/MAINTAINING.md, section 8)."
        )
    software_renderer = plan_software_renderer(args.software_renderer_dir, repo)
    planned = plan_release(repo, gui_exe, catalog, software_renderer)

    staging = output / f".stage-{commit[:12]}-{os.getpid()}"
    try:
        files = stage(planned, staging)
        write_zip(staging, zip_path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if os.path.lexists(staging):
        raise BundleError(f"The staging folder {staging} could not be removed")

    results = check_release_zip.check_zip(
        zip_path,
        repo=repo,
        commit=commit,
        allow_no_tensorrt_plugins=os.environ.get(package_files.ALLOW_NO_VOSR_PLUGIN)
        == "1",
        build_tree=tree,
        build_date=date,
    )
    for ok, line in results:
        print(("ok   " if ok else "FAIL ") + line, flush=True)
    failures = check_release_zip.failed(results)
    if failures:
        zip_path.unlink()
        raise BundleError(f"The zip fails its checks and was removed: {failures[0]}")

    zip_record = {
        "sha256": package_files.hash_file(zip_path),
        "bytes": zip_path.stat().st_size,
    }
    package_manifest.write_json(
        manifest_path,
        {
            "schema": MANIFEST_SCHEMA,
            "commit": commit,
            "tree": stager.git_output(repo, "rev-parse", "HEAD^{tree}").strip(),
            "commit_date": stager.git_output(
                repo, "log", "-1", "--format=%cI", "HEAD"
            ).strip(),
            "zip": {"name": zip_path.name, **zip_record},
            "catalog": catalog_info,
            "files": files,
        },
    )
    # The Linux zip is built here in a later step: native/tools/build_linux_release.sh
    # --ref <commit>, run in WSL, then checked like this one.
    print("Linux zip: not built in this step", flush=True)
    print(json.dumps({"zip": str(zip_path), **zip_record}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BundleError, OSError, ValueError, RuntimeError) as error:
        print(f"Release build failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
