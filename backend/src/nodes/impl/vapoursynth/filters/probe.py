"""The probe of one new plugin file or script module before it is installed: scan.py's
--probe-plugin and --probe-module in a child process of VapourSynth's Python, so that
a file that crashes or hangs costs only the child. The host calls it while staging:
nothing here imports VapourSynth, numpy, psutil or the api.

The child loads the installed filters' plugins itself (the environment has no
VAPOURSYNTH_EXTRA_PLUGIN_PATH), so that a probe for an update leaves out the package
it replaces (files of the shared catalog folder, or a user file's subfolder); R81's
own autoload has no way to skip one."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from ..scan import STEP
from ..vs_paths import (
    _API3_NOTICE,
    _NO_WINDOW,
    STDERR_TAIL_LINES,
    vs_env,
    vs_python,
)

SCAN_PY = Path(__file__).parents[1] / "scan.py"
PROBE_TIMEOUT = 60


def stderr_tail(stderr: str) -> str:
    """The end of scan.py's stderr, without its steps and R81's notices of the API 3
    plugins it did not load."""
    lines = [
        line
        for line in stderr.splitlines()
        if not _API3_NOTICE.match(line) and STEP not in line
    ]
    return "\n".join(lines[-STDERR_TAIL_LINES:]).strip()


def probe_plugin(
    path: Path,
    plugins_dir: Path,
    replacing: Sequence[str] = (),
    replacing_distribution: str | None = None,
) -> dict[str, Any]:
    """The probe of a plugin file, with the installed filters' plugins of
    `plugins_dir` loaded first, except the paths `replacing` (relative to
    `plugins_dir` with "/": the files, or the subfolder, of the package the file
    updates): scan.py's result (see its docstring), or "load_failed" with reason
    "crashed" (the child's stderr tail, or its exit code) or "timeout" (longer than
    PROBE_TIMEOUT s). `replacing_distribution`: the file updates that installed wheel,
    which the child then does not load. This process never loads the file."""
    arguments = ["--probe-plugin", str(path), "--plugins-dir", str(plugins_dir)]
    for left_out in replacing:
        arguments += ["--replacing", left_out]
    if replacing_distribution is not None:
        arguments += ["--replacing-distribution", replacing_distribution]
    return _probe(arguments)


def probe_module(
    folder: Path,
    name: str,
    scripts_dir: Path,
    replacing: bool = False,
    import_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """probe_plugin for the script module `name` of `folder`, with the installed
    filter scripts of `scripts_dir` importable; `replacing`: the module updates the
    installed script of its name, which then does not count as taken. `import_dirs`:
    more folders importable after `folder` (a stage's unpacked wheels it requires)."""
    arguments = ["--probe-module", str(folder), name, "--scripts-dir", str(scripts_dir)]
    if replacing:
        arguments += ["--replacing", name]
    for extra in import_dirs:
        arguments += ["--import-dir", str(extra)]
    return _probe(arguments)


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Ends the child and what it started: a venv's python.exe is a launcher whose
    Python runs as its child, and a hung one would keep the stderr file."""
    if sys.platform == "win32":
        # check=False: the tree may have ended by itself meanwhile.
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            creationflags=_NO_WINDOW,
            check=False,
        )
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _probe(arguments: Sequence[str]) -> dict[str, Any]:
    env = vs_env()
    env.pop("VAPOURSYNTH_EXTRA_PLUGIN_PATH", None)
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder, "probe.json")
        command = [
            str(vs_python()),
            "-I",
            "-B",
            str(SCAN_PY),
            *arguments,
            "--out",
            str(out),
        ]
        # A file, not a pipe: a process the file started may keep stderr open.
        with Path(folder, "stderr.txt").open("w+b") as log:
            with subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=log,
                creationflags=_NO_WINDOW,
                start_new_session=sys.platform != "win32",
            ) as process:
                try:
                    returncode = process.wait(timeout=PROBE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    _kill_tree(process)
                    return {
                        "status": "load_failed",
                        "reason": "timeout",
                        "message": f"Loading it took longer than {PROBE_TIMEOUT} s.",
                    }
            log.seek(0)
            stderr = log.read().decode("utf-8", "replace")
        if returncode != 0 or not out.is_file():
            return {
                "status": "load_failed",
                "reason": "crashed",
                "message": stderr_tail(stderr)
                or f"Loading it ended the process with code {returncode}.",
            }
        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except ValueError as error:
            return {
                "status": "load_failed",
                "reason": "crashed",
                "message": f"The probe's result cannot be read: {error}",
            }
