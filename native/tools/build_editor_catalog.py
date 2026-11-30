#!/usr/bin/env python3
"""Build the offline editor catalog (resources/editor/node-catalog.json) from the
repository, without a server.

The backend loads in the catalog runtime (--python, default the lock runtime
native/runtime/cpython-<version>), which must have every optional package installed: the
frameworks, tensorrt in the version chaiNNer_tensorrt declares, and VapourSynth with its
plugin set. It loads in two processes of its own, as the worker loads it, with a
temporary storage folder and the GPU hidden:

  full    every package's nodes: the editing snapshot
  fresh   the nodes a fresh install shows, before anything is installed in the dependency
          manager: the imports that only the other packages' declared dependencies
          provide are unavailable (the stager's Python closure: install_server_deps.py
          and chaiNNer_standard). The base.

Both are formatted by the backend's /nodes formatting (server.nodes_payload) and merged
by stage_editor_catalog.py: the nodes only the full load has are the staged edit-only
ones. Run semantics are then embedded by native/app/tools/extract_run_semantics.cjs,
which runs the stock TypeScript sources of src/common with an installed node_modules
(npm ci from package-lock.json), read only, and the Node major of .nvmrc.

No catalog is written when a node module fails to load, but for the fresh load's
missing optional dependencies, when the VapourSynth function scan fails, or when the
catalog's node ids differ from release-node-ids.txt.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.abc
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

PROJECT = Path(__file__).resolve().parents[2]
BACKEND = PROJECT / "backend/src"
EXTRACTOR = PROJECT / "native/app/tools/extract_run_semantics.cjs"
NVMRC = PROJECT / ".nvmrc"
# The node ids a release catalog has, sorted; user_functions is left out, as it exists
# only with a user's own VapourSynth function files.
NODE_IDS = Path(__file__).resolve().with_name("release-node-ids.txt")
CAPTURES = ("full", "fresh")


class CatalogError(RuntimeError):
    pass


class Unavailable(importlib.abc.MetaPathFinder):
    """Makes the given top-level modules fail to import as if not installed."""

    def __init__(self, names: frozenset[str]) -> None:
        self.names = names

    def find_spec(self, fullname: str, _path: object, _target: object = None) -> None:
        top = fullname.partition(".")[0]
        if top in self.names:
            raise ModuleNotFoundError(f"No module named '{top}'", name=top)


def fresh_install_unavailable() -> frozenset[str]:
    """The top-level modules of this runtime that only distributions outside a fresh
    install's closure provide."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import package_files
    import package_manifest
    import stage_experimental_bundle as stager
    from packaging.utils import canonicalize_name

    lock = package_manifest.read_lock(PROJECT / package_manifest.LOCK)
    runtime = Path(sys.prefix)
    fresh = stager.fresh_install_closure(
        runtime,
        package_files.runtime_distributions(runtime),
        stager.collect_root_pins_from_backend(BACKEND, str(lock["pip"])),
        str(lock["interpreter"]),
        stager.collect_excluded_distribution_names(BACKEND),
    )
    names = frozenset(
        top
        for top, providers in importlib.metadata.packages_distributions().items()
        if all(canonicalize_name(name) not in fresh for name in providers)
    )
    # The stager's own imports (packaging): the backend must import them afresh.
    for name in [name for name in sys.modules if name.partition(".")[0] in names]:
        del sys.modules[name]
    return names


def capture(kind: str, output: Path) -> None:
    """Loads the backend in this process and writes its /nodes answer to output."""
    unavailable: frozenset[str] = frozenset()
    if kind == "fresh":
        unavailable = fresh_install_unavailable()
        sys.meta_path.insert(0, Unavailable(unavailable))
    with tempfile.TemporaryDirectory(prefix="editor-catalog-") as storage:
        # As the worker's main() sets them: numba's cache, and the VapourSynth function
        # catalog its family nodes are generated from (scanned from this runtime's
        # VapourSynth and plugins; without it none of them registers).
        os.environ["NUMBA_CACHE_DIR"] = str(Path(storage) / "numba-cache")
        os.environ["CHAINNER_VS_DIR"] = str(Path(storage) / "vapoursynth")
        sys.path.insert(0, str(BACKEND))
        # The worker runs server.py: modules find the backend's files by its path. The
        # module parses its command line when imported.
        sys.modules["__main__"].__file__ = str(BACKEND / "server.py")
        sys.argv = [str(BACKEND / "server.py")]
        server = importlib.import_module("server")
        server.use_process_temp_folder(Path(storage))
        server.node_loading.load(
            server.AppContext.get(server.app).config, Path(storage)
        )
        failures = [
            f"{error.module}: {error.error!r}"
            for errors in server.node_loading.errors.values()
            for error in errors
            if not (
                isinstance(error.error, ModuleNotFoundError)
                and (error.error.name or "").partition(".")[0] in unavailable
            )
        ]
        if failures:
            missing = sorted(
                {
                    error.error.name
                    for errors in server.node_loading.errors.values()
                    for error in errors
                    if isinstance(error.error, ModuleNotFoundError) and error.error.name
                }
                - unavailable
            )
            raise CatalogError(
                f"{len(failures)} node module(s) failed to load in the {kind} load:\n"
                + "\n".join(failures)
                + (f"\nMissing modules: {', '.join(missing)}" if missing else "")
                + "\nThe catalog runtime needs the dependencies of every optional package"
                " installed (each package's Dependency list in backend/src/packages)."
            )
        if kind == "full":
            from nodes.impl.vapoursynth.catalog import ensure_catalog

            # The scan's own result, read again (its key is unchanged): None when it
            # failed or VapourSynth is missing, and then no family node registered.
            if ensure_catalog(Path(storage) / "vapoursynth") is None:
                raise CatalogError(
                    "The VapourSynth function scan failed or VapourSynth is not installed:"
                    " the catalog runtime needs VapourSynth and its plugins"
                )
        payload = server.nodes_payload(server.node_loading.complete())
    if payload["complete"] is not True:
        raise CatalogError(f"The {kind} load is not complete")
    output.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def check_node_ids(ids: list[str], listed: list[str]) -> None:
    """Refuses a catalog whose node ids differ from the release list."""
    missing = sorted(set(listed) - set(ids))
    new = sorted(set(ids) - set(listed))
    if missing or new:
        raise CatalogError(
            f"The catalog's nodes differ from {NODE_IDS.name}:"
            + (f"\nMissing: {', '.join(missing)}" if missing else "")
            + (f"\nNew: {', '.join(new)}" if new else "")
            + f"\n{NODE_IDS.name} is updated in the same commit that adds or removes a"
            " node; a missing node otherwise means the catalog runtime lacks a framework"
            " or a plugin."
        )


def build_stamp() -> dict[str, object]:
    """The tree, commit date and uncommitted-changes flag the catalog is built from, as
    native/app/cmake/build_stamp.cmake gives them to the program: CHAINNER_BUILD_TREE and
    CHAINNER_BUILD_DATE for an exported commit, else the repository's HEAD. The release
    tools compare them with the program's."""
    tree = os.environ.get("CHAINNER_BUILD_TREE", "")
    date = os.environ.get("CHAINNER_BUILD_DATE", "")
    if tree and date:
        return {"tree": tree, "date": date, "dirty": False}
    tree, date, changes = (
        subprocess.run(
            ["git", "--no-optional-locks", "-C", str(PROJECT), *arguments],
            capture_output=True,
            check=True,
            encoding="utf-8",
        ).stdout.strip()
        for arguments in (
            ("rev-parse", "HEAD^{tree}"),
            ("log", "-1", "--format=%cI"),
            ("status", "--porcelain", "--untracked-files=no"),
        )
    )
    return {"tree": tree, "date": date, "dirty": changes != ""}


def node_major(node: str) -> int:
    version = subprocess.run(
        [node, "--version"], capture_output=True, check=True, encoding="utf-8"
    ).stdout.strip()
    return int(version.lstrip("v").split(".")[0])


def build(
    output: Path, node_modules: Path, node: str | None, python: Path
) -> dict[str, object]:
    """Writes the catalog to output and returns what the stager's check reads of it."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stage_editor_catalog
    import stage_experimental_bundle as stager

    node = node or shutil.which("node")
    if node is None:
        raise CatalogError("No Node found: pass --node or put node on PATH")
    wanted = int(NVMRC.read_text(encoding="utf-8").strip().lstrip("v").split(".")[0])
    found = node_major(node)
    if found != wanted:
        raise CatalogError(f"{node} is Node {found}; .nvmrc asks for Node {wanted}")
    if not (node_modules / "typescript").is_dir():
        raise CatalogError(f"{node_modules} holds no installed typescript (npm ci)")

    # As the app starts its backend (backend_manager.cpp, build_backend_env; src/main/env.ts):
    # this PC's Python settings and its user site-packages do not shape the catalog
    removed = {
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONPLATLIBDIR",
        "PYTHONSAFEPATH",
        "PYTHONNOUSERSITE",
    }
    environment = {
        **{
            name: value
            for name, value in os.environ.items()
            if name.upper() not in removed
        },
        "PYTHONNOUSERSITE": "1",
        "CUDA_VISIBLE_DEVICES": "-1",
        # As backend/tests/conftest.py: ncnn's import otherwise creates a Vulkan instance.
        "VK_LOADER_DRIVERS_DISABLE": "*",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="editor-catalog-") as folder:
        work = Path(folder)
        for kind in CAPTURES:
            done = subprocess.run(
                [
                    str(python),
                    "-B",
                    __file__,
                    "--capture",
                    kind,
                    "--output",
                    str(work / f"{kind}.json"),
                ],
                cwd=work,
                env=environment,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if done.returncode != 0:
                raise CatalogError(f"The {kind} load failed (exit {done.returncode})")
        merged, base_count, staged_count = stage_editor_catalog.merge_catalogs(
            stage_editor_catalog.read_payload(
                work / "fresh.json", "base", allow_ui_cache=False
            ),
            stage_editor_catalog.read_payload(
                work / "full.json", "snapshot", allow_ui_cache=True
            ),
        )
        nodes = cast("list[dict[str, object]]", merged["nodes"])
        check_node_ids(
            [str(node["schemaId"]) for node in nodes],
            NODE_IDS.read_text(encoding="utf-8").split(),
        )
        cast("dict[str, object]", merged["editorCatalog"])["buildStamp"] = build_stamp()
        stage_editor_catalog.write_atomic(work / "merged.json", merged)
        embedded = work / "catalog.json"
        subprocess.run(
            [
                node,
                str(EXTRACTOR),
                "--input",
                str(work / "merged.json"),
                "--embed-into",
                str(embedded),
                "--node-modules",
                str(node_modules),
                "--repo-root",
                str(PROJECT),
            ],
            cwd=work,
            stdin=subprocess.DEVNULL,
            check=True,
        )
        data = embedded.read_bytes()
        info = stager.validate_catalog_bytes(data, str(embedded))
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, output)
    print(
        f"Wrote {output}: base={base_count}, staged_edit_only={staged_count}, "
        f"run_semantics={info['run_semantics_count']}",
        flush=True,
    )
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--node-modules",
        type=Path,
        help="An installed node_modules with typescript, @chainner/navi and uuid (read only)",
    )
    parser.add_argument("--node", help="The Node executable (default: node on PATH)")
    parser.add_argument(
        "--python",
        type=Path,
        help="The runtime the backend loads in: the lock runtime plus every optional"
        " package's dependencies (default native/runtime/cpython-<lock interpreter>)",
    )
    parser.add_argument("--capture", choices=CAPTURES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.capture is not None:
        capture(args.capture, args.output)
        return 0
    if args.node_modules is None:
        parser.error("--node-modules is required to embed the run semantics")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import package_manifest

    python = args.python or package_manifest.provisioned_runtime(PROJECT) / "python.exe"
    build(
        args.output.resolve(),
        args.node_modules.resolve(strict=True),
        args.node,
        python.resolve(strict=True),
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (CatalogError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Editor catalog build failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
