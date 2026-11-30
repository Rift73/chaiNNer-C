"""Where VapourSynth is and how its child processes start: this Python, vspipe, and the
environment of every child. The host imports this module: nothing here imports
VapourSynth, numpy, psutil or the api."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
from functools import cache
from pathlib import Path

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# How many of a VapourSynth child's last stderr lines an error message keeps.
STDERR_TAIL_LINES = 20
# R81 says on every run that it refuses API 3 plugins, and vs-jetpack's extras install
# one (bm3dcpu): the line says nothing about the script.
_API3_NOTICE = re.compile(
    r"^(\w+: )?Plugin .* uses API 3, which is no longer supported\.$"
)


class VSPathsError(RuntimeError):
    """VapourSynth, or the Python that runs it, cannot be found or configured."""


def storage_dir() -> Path | None:
    """The VapourSynth storage folder (`<storage>\\vapoursynth`, which the server names
    in CHAINNER_VS_DIR), or None outside the server."""
    value = os.environ.get("CHAINNER_VS_DIR")
    return Path(value) if value else None


def filters_dir() -> Path | None:
    """The folder of the installed filters (`plugins`, `scripts`, ...) in the storage
    folder, or None outside the server."""
    storage = storage_dir()
    return None if storage is None else storage / "filters"


def extra_plugin_env() -> dict[str, str]:
    """The variable that makes VapourSynth load the installed filters' plugins (it
    walks the folder's subfolders), or nothing while the folder does not exist."""
    filters = filters_dir()
    if filters is None or not (filters / "plugins").is_dir():
        return {}
    return {"VAPOURSYNTH_EXTRA_PLUGIN_PATH": str(filters / "plugins")}


def vs_python() -> Path:
    """The Python that runs VapourSynth's children (scan, vsview): this one."""
    return Path(sys.executable)


def vspipe() -> Path:
    """vspipe of this Python's VapourSynth, by absolute path: a bare `vspipe` can
    find another VapourSynth on PATH."""
    spec = importlib.util.find_spec("vapoursynth")
    if spec is None or not spec.submodule_search_locations:
        raise VSPathsError(
            "VapourSynth is not installed. Install the VapourSynth package in the"
            " dependency manager."
        )
    name = "vspipe.exe" if sys.platform == "win32" else "vspipe"
    return Path(spec.submodule_search_locations[0]) / name


def _inherited_env() -> dict[str, str]:
    env = dict(os.environ)
    # The only way a child would load another VapourSynth's plugins.
    env.pop("VAPOURSYNTH_EXTRA_PLUGIN_PATH", None)
    return env


@cache
def _venv_appdata() -> str | None:
    # vsscript reads its config from %APPDATA%\vapoursynth; a venv (development) needs
    # one, kept inside the venv so nothing goes to the user's Roaming folder. A
    # runtime's own Python is configured implicitly.
    if sys.prefix == sys.base_prefix:
        return None
    appdata = Path(sys.prefix) / "vsconfig"
    if not (appdata / "vapoursynth" / "vapoursynth.toml").is_file():
        subprocess.run(
            [str(vs_python()), "-I", "-B", "-m", "vapoursynth", "config"],
            env={**_inherited_env(), "APPDATA": str(appdata)},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            creationflags=_NO_WINDOW,
        )
    return str(appdata)


def _libpython() -> Path:
    """This Python's shared libpython, which vsscript loads to run a script."""
    name = sysconfig.get_config_var("INSTSONAME")
    folders = (
        Path(sys.base_prefix) / "lib",
        Path(sys.base_prefix) / "lib64",
        Path(sysconfig.get_config_var("LIBDIR") or "."),
    )
    for folder in folders:
        if name and (folder / name).is_file():
            return folder / name
    raise VSPathsError(
        "VapourSynth needs a Python with a shared libpython, and this one has none."
    )


@cache
def vsscript_config_home() -> str:
    # On Linux vsscript reads $XDG_CONFIG_HOME/vapoursynth/vapoursynth.toml, whatever
    # the Python: a line per libvsscript.so (by its real path) with the executable and
    # the libpython to load and the executable's modification time, which must all be
    # right. `vapoursynth config` writes the line, but cannot find the libpython of a
    # Python whose sysconfig names the machine that built it, and takes the path of a
    # library reached through a link as it is. So the line is written here, in a folder
    # inside the runtime (nothing goes to the user's config), and kept current for a
    # runtime that was moved or whose Python was replaced.
    library = os.path.realpath(vspipe().parent / "libvsscript.so")
    key = library.replace("/lib64/", "/lib/")
    mtime = int(os.stat(sys.executable).st_mtime)
    values = [sys.executable, str(_libpython()), str(mtime)]
    quoted = [json.dumps(text, ensure_ascii=False) for text in (key, *values)]
    line = f"{quoted[0]} = [{','.join(quoted[1:])}]\n"
    home = Path(sys.prefix) / "vsconfig"
    config = home / "vapoursynth" / "vapoursynth.toml"
    if not config.is_file() or config.read_text(encoding="utf-8") != line:
        config.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=config.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(line)
            os.replace(name, config)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
    return str(home)


def vs_env() -> dict[str, str]:
    """The environment of every VapourSynth child process."""
    env = _inherited_env()
    if sys.platform.startswith("linux"):
        env["XDG_CONFIG_HOME"] = vsscript_config_home()
    else:
        appdata = _venv_appdata()
        if appdata is not None:
            env["APPDATA"] = appdata
    return {**env, **extra_plugin_env()}
