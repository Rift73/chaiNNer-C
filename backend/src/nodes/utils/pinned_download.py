"""One file from a URL: resumed from its .part file, published with os.replace and
verified on disk. Imports no torch, and no requests until a download runs."""

from __future__ import annotations

import errno
import hashlib
import importlib
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import requests

CHUNK = 4 * 1024 * 1024


def ensure_requests() -> None:
    """Makes `import requests` work, or raises RuntimeError saying why it cannot.
    requests comes with the Standard package's dependencies, which the host installs
    after it has started (install_server_deps.py gives it only its own), so the host's
    downloads import it when they run; one installed since the start is found."""
    try:
        importlib.import_module("requests")
    except ModuleNotFoundError:
        # the import system caches folder listings: a package pip added since is new
        importlib.invalidate_caches()
        try:
            importlib.import_module("requests")
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Downloading needs the requests package, which comes with the Standard"
                " package's dependencies; they are not installed yet. Install them"
                f" in the Dependency Manager and try again ({error})."
            ) from error


def unreachable(url: str, error: requests.RequestException) -> RuntimeError:
    import requests

    if isinstance(error, requests.HTTPError) and error.response is not None:
        return RuntimeError(
            f"The server answered HTTP {error.response.status_code} for {url}."
        )
    return RuntimeError(
        f"Could not download {url}: {error}. Check the internet connection and run "
        "again; finished and partial files are kept."
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def forget_nothing(_path: Path) -> None:
    pass


def download(
    target: Path,
    url: str,
    advance: Callable[[int], None],
    cancelled: Callable[[], None],
    sha256: str | None = None,
    size: int | None = None,
    file_digest: Callable[[Path], str] = sha256_of,
    forget_digest: Callable[[Path], None] = forget_nothing,
    chunk: int = CHUNK,
) -> None:
    """Resume a partial file when the server honours ranges; publish, then verify the
    published file on disk (against sha256 when given; the size is checked while
    receiving, and the received count against size when given). advance(count) gets the
    bytes received (negative when a server ignoring a range restarts the file);
    cancelled() is called before each chunk is written and raises to cancel. The caller
    holds the folder's download lock."""
    ensure_requests()
    import requests

    part = target.with_name(target.name + ".part")
    offset = part.stat().st_size if part.is_file() else 0
    if size is not None and offset > size:
        part.unlink()
        offset = 0
    try:
        if size is None or offset < size:
            headers = {"Range": f"bytes={offset}-"} if offset else None
            with requests.get(
                url, headers=headers, stream=True, timeout=(15, 60)
            ) as response:
                # Without a known size, a part the server has no more bytes for
                # (HTTP 416) is a finished download.
                if not (size is None and offset and response.status_code == 416):
                    response.raise_for_status()
                    resumed = response.status_code == 206 and response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {offset}-")
                    if offset and not resumed:
                        if response.status_code != 200:
                            raise RuntimeError(
                                f"The server answered HTTP {response.status_code} "
                                f"for a partial {url}."
                            )
                        # The server ignored the range: start this file again.
                        advance(-offset)
                        offset = 0
                    with part.open("ab" if offset else "wb") as output:
                        for data in response.iter_content(chunk):
                            cancelled()
                            output.write(data)
                            offset += len(data)
                            if size is not None and offset > size:
                                break
                            advance(len(data))
    except requests.RequestException as error:
        raise unreachable(url, error) from error
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise RuntimeError(
                f"The disk holding {target.parent} is full. Free some space and run "
                "again; the download resumes where it stopped."
            ) from error
        raise
    if size is not None and offset < size:
        raise RuntimeError(
            f"The download of {target.name} stopped at {offset:,} of {size:,} bytes. "
            "Run again to resume it."
        )
    mismatch = RuntimeError(
        f"The downloaded {target.name} does not match its SHA-256, so it was "
        "deleted. Run again to download it again."
    )
    if size is not None and offset > size:
        part.unlink()
        raise mismatch
    forget_digest(target)
    os.replace(part, target)
    # The bytes on disk are what later runs load, not the bytes received.
    if sha256 is not None and file_digest(target) != sha256:
        forget_digest(target)
        target.unlink()
        raise mismatch
