from __future__ import annotations

import asyncio
import atexit
import re
import socket
import subprocess
import threading
import time
from typing import Any, Coroutine, Iterable, TypeVar

import aiohttp
from sanic import HTTPResponse, Request
from sanic.log import logger

from api import Package
from worker_spawn import find_free_port, spawn_worker


def _port_in_use(port: int):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


T = TypeVar("T")

SANIC_LOG_REGEX = re.compile(r"^\s*\[[^\[\]]*\] \[\d*\] \[(\w*)\] (.*)")


class _WorkerProcess:
    def __init__(self, flags: list[str], process: subprocess.Popen[str] | None = None):
        """Starts a worker with `flags` (its port first), or takes `process`, a worker
        started already (spawn_worker)."""
        self._process = process if process is not None else spawn_worker(flags)
        self._stop_event = threading.Event()

        # Create a separate thread to read and print the output of the subprocess
        self._stdout_thread = threading.Thread(
            target=self._read_stdout,
            daemon=True,
            name="stdout reader",
        )
        self._stdout_thread.start()
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            daemon=True,
            name="stderr reader",
        )
        self._stderr_thread.start()

        atexit.register(self.close)

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def close(self):
        if self._process is None:
            # already closed
            return

        logger.info("Closing worker process...")
        self._stop_event.set()
        try:
            self._process.terminate()
            self._process.kill()
        except Exception:
            logger.error("Failed to terminate worker process", exc_info=True)
        self._process = None
        atexit.unregister(self.close)

        self._stdout_thread = None
        self._stderr_thread = None

    def _read_stdout(self):
        p = self._process
        if p is None or p.stdout is None:
            return

        stopped = False
        for line in p.stdout:
            stopped = self._stop_event.is_set()
            if stopped:
                break

            stripped_line = line.rstrip()
            match_obj = re.match(SANIC_LOG_REGEX, stripped_line)
            if match_obj is not None:
                log_level, message = match_obj.groups()
                message = f"[Worker] {message}"
                if log_level == "DEBUG":
                    logger.debug(message)
                elif log_level == "INFO":
                    logger.info(message)
                elif log_level == "WARNING":
                    logger.warning(message)
                elif log_level == "ERROR":
                    logger.error(message)
                elif log_level == "CRITICAL":
                    logger.critical(message)
                else:
                    logger.info(message)
            else:
                logger.info(f"[Worker] {stripped_line}")

        cause = "stop event" if stopped else "stdout ending"
        logger.info(f"Stopped reading worker stdout due to {cause}")

        stopped = self._stop_event.is_set()
        if not stopped:
            # the worker ended on its own, so it likely crashed
            returncode = p.wait()
            if returncode == 0:
                logger.info("Worker process ended normally")
            else:
                logger.error(
                    f"Worker process ended with non-zero return code {returncode}"
                )

    def _read_stderr(self):
        p = self._process
        if p is None or p.stderr is None:
            return

        stopped = False
        for line in p.stderr:
            stopped = self._stop_event.is_set()
            if stopped:
                break

            stripped_line = line.rstrip()
            logger.warning(f"[Worker] {stripped_line}")

        cause = "stop event" if stopped else "stderr ending"
        logger.info(f"Stopped reading worker stderr due to {cause}")


def _log_pip_outcome(job: asyncio.Task[object]) -> None:
    """Reports how a pip run ended after the request that started it closed."""
    if job.cancelled():
        logger.error("Dependency change was cancelled after its request closed")
    elif (error := job.exception()) is not None:
        logger.error(
            f"Dependency change failed after its request closed: {error}",
            exc_info=error,
        )
    else:
        logger.info("Dependency change finished after its request closed")


class WorkerServer:
    def __init__(self, flags: Iterable[str] = []):
        self._process = None
        # A worker started before this server (adopt), which the first start takes.
        self._adopted: subprocess.Popen[str] | None = None

        self._port = find_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._flags = list(flags)
        self._session = None
        self._is_ready = False
        self._is_checking_ready = False
        self._manually_close: set[aiohttp.ClientResponse] = set()
        # The pip runs that change the worker's packages (run_pip_job).
        self._pip_jobs: set[asyncio.Task[object]] = set()
        # Held by each change of the worker's packages or filters (change_dependencies)
        # and by each filter library job: one at a time.
        self.package_lock = asyncio.Lock()

    @property
    def pid(self) -> int | None:
        """The worker process's PID, None while none runs."""
        return None if self._process is None else self._process.pid

    def adopt(self, port: int, process: subprocess.Popen[str]) -> None:
        """Takes a worker that run.py started on `port` before this server existed: the
        next start uses it instead of starting one."""
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._adopted = process

    async def run_pip_job(self, job: Coroutine[Any, Any, T]) -> T:
        """Runs a pip install or uninstall as a task of its own and returns its result.
        A cancelled caller (the app's request, closed by a reload) neither stops pip
        mid-install nor lets the worker start under it: start() waits for the job, and
        the job's outcome is logged once it ends."""
        task = asyncio.ensure_future(job)
        self._pip_jobs.add(task)
        task.add_done_callback(self._pip_jobs.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(_log_pip_outcome)
            raise

    async def start(self, extra_flags: Iterable[str] = []):
        # Never while pip changes the packages: the worker would import them half
        # installed.
        while self._pip_jobs:
            await asyncio.wait(set(self._pip_jobs))
        # Overlapping restarts (a second /kill while the first restarts) each start a
        # worker: one started meanwhile is stopped, not left running owned by nothing.
        # No await between this check and the assignments below.
        while self._process is not None or self._session is not None:
            await self.stop()
        adopted, self._adopted = self._adopted, None
        if adopted is not None:
            logger.info(f"Taking the worker process started on port {self._port}...")
            self._process = _WorkerProcess([], adopted)
        else:
            logger.info(f"Starting worker process on port {self._port}...")
            self._process = _WorkerProcess(
                [str(self._port), *self._flags, *extra_flags]
            )
        self._session = aiohttp.ClientSession(base_url=self._base_url)
        self._is_ready = False
        self._is_checking_ready = False
        await self.wait_for_ready()
        logger.info("Worker process started")

    async def stop(self):
        adopted, self._adopted = self._adopted, None
        if adopted:
            adopted.kill()
        process, self._process = self._process, None
        if process:
            process.close()
        session, self._session = self._session, None
        if session:
            for resp in self._manually_close:
                resp.close()
            self._manually_close.clear()
            await session.close()
        logger.info("Worker process stopped")

    async def stop_run(self, timeout: float = 3) -> None:
        """Stops the worker's run, if one runs, before the worker is closed: its Stop ends what
        the run started (Save Video's FFmpeg, and the temporary file it deletes). A second
        /kill waits for a stopped run's node and cleanups. Given up after `timeout` seconds:
        the worker is closed then all the same."""
        session = self._session
        if session is None:
            return

        async def kill() -> None:
            for _ in range(2):
                async with session.post("/kill") as response:
                    answer = await response.json()
                if answer.get("type") == "no-executor":
                    return

        try:
            await asyncio.wait_for(kill(), timeout)
        except (TimeoutError, aiohttp.ClientError, ValueError) as error:
            logger.warning(
                f"The worker's run was not stopped before closing it: {error!r}"
            )

    async def restart(self, extra_flags: Iterable[str] = []):
        logger.info("Restarting worker...")
        await self.stop()
        await self.start(extra_flags)

    async def wait_for_ready(self, timeout: float = 300):
        if self._is_ready:
            return

        async def test_connection(session: aiohttp.ClientSession):
            async with session.get(
                "/health", timeout=aiohttp.ClientTimeout(total=5)
            ) as resp:
                resp.raise_for_status()

        start = time.time()
        while self._is_checking_ready and time.time() - start < timeout:
            await asyncio.sleep(0.1)

        if self._is_ready:
            return

        try:
            self._is_checking_ready = True

            while time.time() - start < timeout:
                if (
                    self._process is not None
                    and self._session is not None
                    and _port_in_use(self._port)
                ):
                    try:
                        if not self._is_ready:
                            await test_connection(self._session)
                            self._is_ready = True
                        return
                    except asyncio.TimeoutError:
                        logger.warning("Server not ready yet due to timeout")
                    except Exception as e:
                        logger.warning("Server not ready yet", exc_info=e)

                await asyncio.sleep(0.1)

            raise TimeoutError("Server did not start in time")
        finally:
            self._is_checking_ready = False

    async def proxy_request(self, request: Request, timeout: int | None = 300):
        if request.route is None:
            raise ValueError("Route not found")
        await self.wait_for_ready()
        assert self._session is not None
        async with self._session.request(
            request.method,
            f"/{request.route.path}",
            headers=request.headers,
            data=request.body,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            headers = resp.headers
            status = resp.status
            body = await resp.read()
            response_headers = {
                k: v
                for k, v in headers.items()
                if k.lower()
                not in ("content-type", "content-length", "transfer-encoding")
            }
            return HTTPResponse(
                body,
                status=status,
                headers=response_headers,
                content_type=headers.get("Content-Type") or request.content_type,
            )

    async def get_sse(self, request: Request):
        await self.wait_for_ready()
        assert self._session is not None
        async with self._session.request(
            request.method,
            "/sse",
            headers=request.headers,
            data=request.body,
            # The stream lasts as long as the worker: a total limit would cut it
            # in the middle of a long run.
            timeout=aiohttp.ClientTimeout(total=None, connect=5),
        ) as resp:
            self._manually_close.add(resp)
            try:
                async for data, _ in resp.content.iter_chunks():
                    yield data
            finally:
                self._manually_close.discard(resp)

    async def registered_nodes(self) -> tuple[list[str], bool]:
        """The schema ids of the nodes the worker has registered so far, and whether it
        has loaded every node (or failed to)."""
        await self.wait_for_ready()
        assert self._session is not None
        async with self._session.get("/nodes/registered") as resp:
            resp.raise_for_status()
            registered = await resp.json()
            return registered["schemaIds"], registered["done"]

    async def get_packages(self):
        """The packages with their dependencies. The worker answers once its packages
        have registered, before their nodes have loaded."""
        await self.wait_for_ready()
        assert self._session is not None
        logger.debug("Fetching packages...")
        async with self._session.get(
            "/packages", params={"hideInternal": "false", "waitForNodes": "false"}
        ) as packages_resp:
            packages_json = await packages_resp.json()
            packages = [Package.from_dict(p) for p in packages_json]
            return packages
