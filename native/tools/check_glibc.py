"""The glibc floor of the Linux release's ELF files.

Usage:
  python native/tools/check_glibc.py [--floor 2.28] PATH... [--third-party PATH...]

Each PATH is an ELF file or a directory searched for them (symbolic links are
skipped). The loader's view decides: the dynamic section's needed libraries and
version requirements, read through the program headers. Every file is listed
with its highest GLIBC_ version and its needed libraries. A file of PATH fails
when it needs
- a GLIBC_ version above the floor, or an unnumbered one (GLIBC_PRIVATE, or
  GLIBC_ABI_DT_RELR, which glibc 2.36 introduced);
- libstdc++ or libgcc_s: the modules link both statically, so that they need
  glibc alone, except the MIGraphX runner (SHARED_RUNTIME_MODULES), which links
  them shared as MIGraphX does and fails instead when it needs a GLIBCXX_,
  CXXABI_ or GCC_ version above those of the C++ runtime that glibc 2.28's
  distributions ship (GCC 8's, the sysroot's: RUNTIME_CEILINGS);
- libpython: the interpreter provides its symbols as a module loads.
A tracked prebuilt library (PREBUILT) is judged by its own floor and may need the
C++ runtimes it lists, up to RUNTIME_CEILINGS; it loads only where the system can
(the application leaves it out elsewhere).
The --third-party files (the Electron runtime's; files also under a PATH are
left out) are listed with their glibc findings alone, which never fail the
check. Exit status 1 when a file of PATH fails.
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

ELF_MAGIC = b"\x7fELF"
PT_LOAD = 1
PT_DYNAMIC = 2
DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_VERNEED = 0x6FFFFFFE
DT_VERNEEDNUM = 0x6FFFFFFF
GLIBC_VERSION = re.compile(r"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?")
# The C++ and compiler runtimes the modules link statically.
STATIC_RUNTIMES = re.compile(r"(libstdc\+\+|libgcc_s)\.so")
# Modules that link both runtimes shared: the MIGraphX runner, through which
# MIGraphX's C++ exceptions unwind (native/migraphx_runner/CMakeLists.txt).
SHARED_RUNTIME_MODULES = frozenset({"_chainner_migraphx.so"})
# The newest version of each runtime version family that Rocky Linux 8's GCC 8
# libstdc++.so.6.0.25 and libgcc_s.so.1 define (the glibc 2.28 sysroot's).
RUNTIME_VERSION = re.compile(r"(GLIBCXX|CXXABI|GCC)_(\d+(?:\.\d+)*)")
RUNTIME_CEILINGS = {"GLIBCXX": (3, 4, 25), "CXXABI": (1, 3, 11), "GCC": (7, 0, 0)}
LIBPYTHON = re.compile(r"libpython\d")
BOTH_RUNTIMES = frozenset({"libstdc++.so.6", "libgcc_s.so.1"})


@dataclass(frozen=True)
class Prebuilt:
    """A tracked library built elsewhere: its glibc floor and the C++ runtimes it
    links shared, each with its reason."""

    floor: tuple[int, ...]
    floor_reason: str
    runtimes: dict[str, str]


PREBUILT = {
    "libflashrelay_trt_plugins.so": Prebuilt(
        (2, 34),
        "FlashRelay's converter ships it built against glibc 2.34; the application"
        " loads it only where the system can (flashrelay.load_plugins), so FlashRelay's"
        " TensorRT route needs glibc 2.34 and every other part keeps the package's floor",
        {
            "libstdc++.so.6": "its plugins are C++ built with the system's runtime,"
            " which every glibc 2.34 distribution ships",
            "libgcc_s.so.1": "the C++ runtime's unwinder, shipped with libstdc++",
        },
    ),
}


@dataclass
class Dependencies:
    """The needed libraries and, per library, the versions a file requires."""

    needed: list[str] = field(default_factory=list)
    versions: dict[str, list[str]] = field(default_factory=dict)


def read_dependencies(path: Path) -> Dependencies:
    """The dynamic section's DT_NEEDED entries and DT_VERNEED requirements."""
    data = path.read_bytes()
    if data[4:6] != b"\x02\x01":
        raise ValueError(f"{path}: not a little-endian ELF64 file")
    (phoff,) = struct.unpack_from("<Q", data, 32)
    phentsize, phnum = struct.unpack_from("<HH", data, 54)
    loads: list[tuple[int, int, int]] = []
    dynamic: tuple[int, int] | None = None
    for index in range(phnum):
        kind, _, offset, vaddr, _, filesz, _, _ = struct.unpack_from(
            "<IIQQQQQQ", data, phoff + index * phentsize
        )
        if kind == PT_LOAD:
            loads.append((vaddr, filesz, offset))
        elif kind == PT_DYNAMIC:
            dynamic = (offset, filesz)
    result = Dependencies()
    if dynamic is None:
        return result

    def file_offset(address: int) -> int:
        for vaddr, filesz, offset in loads:
            if vaddr <= address < vaddr + filesz:
                return address - vaddr + offset
        raise ValueError(f"{path}: address {address:#x} lies in no loaded segment")

    entries: dict[int, list[int]] = {}
    start, size = dynamic
    for position in range(start, start + size, 16):
        tag, value = struct.unpack_from("<qQ", data, position)
        if tag == DT_NULL:
            break
        entries.setdefault(tag, []).append(value)
    strtab = file_offset(entries[DT_STRTAB][0])

    def string(offset: int) -> str:
        begin = strtab + offset
        return data[begin : data.index(b"\0", begin)].decode()

    result.needed = [string(offset) for offset in entries.get(DT_NEEDED, [])]
    if DT_VERNEED in entries:
        record = file_offset(entries[DT_VERNEED][0])
        for _ in range(entries[DT_VERNEEDNUM][0]):
            _, count, name, aux, following = struct.unpack_from("<HHIII", data, record)
            versions = result.versions.setdefault(string(name), [])
            entry = record + aux
            for _ in range(count):
                _, _, _, version, entry_next = struct.unpack_from("<IHHII", data, entry)
                versions.append(string(version))
                entry += entry_next
            record += following
    return result


def glibc_key(version: str) -> tuple[int, ...]:
    match = GLIBC_VERSION.fullmatch(version)
    if match is None:
        raise ValueError(f"not a GLIBC_ version: {version}")
    return tuple(int(part) for part in match.groups() if part is not None)


def runtime_too_new(library: str, version: str) -> bool:
    """Whether a version a file requires of libstdc++ or libgcc_s is unnumbered
    or newer than RUNTIME_CEILINGS allows."""
    if not STATIC_RUNTIMES.match(library):
        return False
    match = RUNTIME_VERSION.fullmatch(version)
    if match is None:
        return True
    key = tuple(int(part) for part in match.group(2).split("."))
    return key > RUNTIME_CEILINGS[match.group(1)]


def problems(
    dependencies: Dependencies,
    floor: tuple[int, ...],
    ours: bool,
    shared_runtimes: frozenset[str],
) -> list[str]:
    """What keeps a file from loading on every glibc from the floor on (and, for
    our own files, with glibc alone, or with glibc and the floor's C++ runtime
    for the shared_runtimes a module links shared)."""
    found: list[str] = []
    for library, versions in dependencies.versions.items():
        for version in versions:
            if version.startswith("GLIBC_") and (
                not GLIBC_VERSION.fullmatch(version) or glibc_key(version) > floor
            ):
                found.append(f"{library} {version}")
            elif library in shared_runtimes and runtime_too_new(library, version):
                found.append(f"{library} {version}")
    for library in dependencies.needed:
        if ours and (
            (STATIC_RUNTIMES.match(library) and library not in shared_runtimes)
            or LIBPYTHON.match(library)
        ):
            found.append(f"needs {library}")
    return found


def elf_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = []
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and not candidate.is_symlink():
            with candidate.open("rb") as stream:
                if stream.read(4) == ELF_MAGIC:
                    files.append(candidate)
    return files


def check(files: list[Path], floor: tuple[int, ...], ours: bool) -> int:
    """Lists files; the number of them that fail, when they are ours."""
    failed = 0
    for file in files:
        dependencies = read_dependencies(file)
        glibc = [
            version
            for versions in dependencies.versions.values()
            for version in versions
            if GLIBC_VERSION.fullmatch(version)
        ]
        highest = max(glibc, key=glibc_key) if glibc else "no GLIBC_ version"
        needed = " ".join(dependencies.needed) or "nothing"
        print(f"{file}: {highest}; needs {needed}")
        prebuilt = PREBUILT.get(file.name) if ours else None
        shared: frozenset[str] = frozenset()
        if prebuilt is not None:
            shared = frozenset(prebuilt.runtimes)
            print(
                f"  prebuilt, floor glibc {'.'.join(map(str, prebuilt.floor))}:"
                f" {prebuilt.floor_reason}"
            )
            for library, reason in prebuilt.runtimes.items():
                print(f"  prebuilt, may need {library}: {reason}")
        elif ours and file.name in SHARED_RUNTIME_MODULES:
            shared = BOTH_RUNTIMES
        found = problems(
            dependencies,
            floor if prebuilt is None else prebuilt.floor,
            ours,
            shared,
        )
        for problem in found:
            print(f"  {'FAIL' if ours else 'note'}: {problem}")
        if ours and found:
            failed += 1
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--floor", default="2.28", help="the oldest glibc (2.28)")
    parser.add_argument("--third-party", nargs="+", type=Path, default=[])
    args = parser.parse_args(argv)
    floor = glibc_key(f"GLIBC_{args.floor}")
    ours = [file for path in args.paths for file in elf_files(path)]
    resolved = {file.resolve() for file in ours}
    third_party = [
        file
        for path in args.third_party
        for file in elf_files(path)
        if file.resolve() not in resolved
    ]
    failed = check(ours, floor, ours=True)
    if third_party:
        print("third-party files (reported only):")
        check(third_party, floor, ours=False)
    if failed:
        print(f"{failed} file(s) need more than glibc {args.floor}")
        return 1
    print(
        f"every checked file needs glibc {args.floor} or older alone (a tracked"
        " prebuilt library: its own floor)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
