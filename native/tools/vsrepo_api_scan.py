"""Which plugin API each vsrepo plugin was built for, read from the DLL export tables.

Usage (from the repository root):
  PYTHONPATH=backend/src python native/tools/vsrepo_api_scan.py --catalog vspackages3.json --downloads FOLDER --out vsrepo_api.json

For every VSPlugin of the catalog with a win64 release, the first win64 release (the
newest, in the catalog's order) is downloaded into FOLDER/<identifier>_<release index>/,
extracted, and every listed file is checked against the catalog's SHA-256. The export
directory of each listed .dll then says the API: VapourSynthPluginInit2 is API 4,
VapourSynthPluginInit alone is API 3, and neither is 0 (a package with no plugin entry
point: models, runtimes, libraries). Nothing downloaded is loaded or run.

The output is backend/src/nodes/impl/vapoursynth/names/vsrepo_api.json:
  {"schema": 1, "catalog_sha256": ..., "packages": {identifier: {"version", "api"}}}
A package that cannot be fetched, extracted or verified is left out and listed on stderr
with the reason. A folder of an earlier run is reused when its files still have the
catalog's hashes; a package whose folder holds only the archive is extracted again.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from nodes.impl.vapoursynth.filters.archive import extract
from nodes.impl.vapoursynth.filters.vsrepo_catalog import release_layout
from nodes.utils.pinned_download import download, sha256_of

TARGET = "win64"
INIT = "VapourSynthPluginInit"
INIT2 = "VapourSynthPluginInit2"
WORKERS = 4


class ScanError(RuntimeError):
    """A package that could not be examined; the message is the reason."""


def pe_exports(data: bytes) -> list[str]:
    """The names in a PE file's export directory (32 or 64 bit). Raises ValueError if
    the bytes are not a PE file or the directory does not parse."""
    try:
        header = struct.unpack_from("<I", data, 0x3C)[0]
        if data[header : header + 4] != b"PE\0\0":
            raise ValueError("not a PE file")
        sections = struct.unpack_from("<H", data, header + 6)[0]
        optional_size = struct.unpack_from("<H", data, header + 20)[0]
        optional = header + 24
        magic = struct.unpack_from("<H", data, optional)[0]
        # the first data directory (exports) follows the 96 or 112 fixed bytes
        directory = optional + (112 if magic == 0x20B else 96)
        export_rva = struct.unpack_from("<I", data, directory)[0]
        table = [
            struct.unpack_from("<IIII", data, optional + optional_size + i * 40 + 8)
            for i in range(sections)
        ]

        def offset(rva: int) -> int:
            for virtual_size, virtual, raw_size, raw in table:
                if virtual <= rva < virtual + max(virtual_size, raw_size):
                    return rva - virtual + raw
            raise ValueError(f"RVA {rva:#x} lies in no section")

        if export_rva == 0:
            return []
        start = offset(export_rva)
        count = struct.unpack_from("<I", data, start + 24)[0]
        if count == 0:
            return []
        names = offset(struct.unpack_from("<I", data, start + 32)[0])
        result = []
        for index in range(count):
            at = offset(struct.unpack_from("<I", data, names + 4 * index)[0])
            result.append(data[at : data.index(b"\0", at)].decode("latin1"))
        return result
    except struct.error as error:
        raise ValueError(f"truncated PE file: {error}") from error


def api_of(exports: set[str]) -> int:
    """4 with the Init2 entry point, 3 with the old one alone, else 0."""
    if INIT2 in exports:
        return 4
    return 3 if INIT in exports else 0


def _member_paths(folder: Path, url: str, files: Mapping[str, list[str]]):
    """Where each listed file is (installed name -> path), and the archive's path. A
    bare file (one entry named as the URL's last segment, as vsrepo decides) is the
    download itself."""
    last, bare = release_layout(url, files)
    suffix = Path(last).suffix.lower()
    archive = folder / ("archive" + suffix)
    if bare:
        return dict.fromkeys(files, archive), archive, True
    base = folder / "x"
    return (
        {name: base.joinpath(*source[0].split("/")) for name, source in files.items()},
        archive,
        False,
    )


def _bad_members(
    paths: Mapping[str, Path], files: Mapping[str, list[str]]
) -> list[str]:
    bad = []
    for name, path in paths.items():
        if not path.is_file() or sha256_of(path) != files[name][1].lower():
            bad.append(name)
    return bad


def examine(package: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """The table entry of one package; raises ScanError with the reason."""
    release = next(
        (r for r in package["releases"] if isinstance(r, dict) and TARGET in r), None
    )
    if release is None:
        raise ScanError(f"no {TARGET} release")
    entry = release[TARGET]
    files = entry["files"]
    paths, archive, bare = _member_paths(folder, entry["url"], files)
    if _bad_members(paths, files):
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if not archive.is_file():
                download(archive, entry["url"], lambda _count: None, lambda: None)
            if not bare:
                extract(archive, folder / "x")
        except RuntimeError as error:
            raise ScanError(f"{type(error).__name__}: {error}") from error
        bad = _bad_members(paths, files)
        if bad:
            raise ScanError(f"hash mismatch or missing: {', '.join(bad)}")
    exports: set[str] = set()
    for name, path in paths.items():
        if name.lower().endswith(".dll"):
            try:
                exports.update(pe_exports(path.read_bytes()))
            except ValueError as error:
                raise ScanError(f"{name}: {error}") from error
    return {"version": release["version"], "api": api_of(exports)}


def scan(
    packages: Sequence[Mapping[str, Any]], downloads: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The table of every VSPlugin with a win64 release, and the reason for each one
    left out."""
    wanted = [
        p
        for p in packages
        if p["type"] == "VSPlugin"
        and any(isinstance(r, dict) and TARGET in r for r in p["releases"])
    ]

    def run(package: Mapping[str, Any]) -> tuple[str, dict[str, Any] | str]:
        index = next(i for i, r in enumerate(package["releases"]) if TARGET in r)
        name = re.sub(r"[^\w.-]", "_", package["identifier"]) + f"_{index}"
        try:
            return package["identifier"], examine(package, downloads / name)
        except ScanError as error:
            return package["identifier"], str(error)

    table: dict[str, dict[str, Any]] = {}
    left_out: dict[str, str] = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for identifier, outcome in pool.map(run, wanted):
            if isinstance(outcome, str):
                left_out[identifier] = outcome
            else:
                table[identifier] = outcome
    return table, left_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read the plugin API of every vsrepo plugin from its DLL export table."
    )
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    if catalog["file-format"] != 3:
        parser.error(f"{args.catalog.name} has file format {catalog['file-format']}")
    table, left_out = scan(catalog["packages"], args.downloads)
    document = {
        "schema": 1,
        "catalog_sha256": sha256_of(args.catalog),
        "packages": table,
    }
    args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    counts = {
        api: sum(1 for v in table.values() if v["api"] == api) for api in (4, 3, 0)
    }
    print(f"api 4: {counts[4]}, api 3: {counts[3]}, no plugin: {counts[0]}")
    for identifier, reason in left_out.items():
        print(f"left out {identifier}: {reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
