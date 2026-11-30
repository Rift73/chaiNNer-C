from __future__ import annotations

import asyncio
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import wraps
from json import dumps as stringify
from json import loads as json_parse
from pathlib import Path
from typing import Any, Awaitable, Callable, Coroutine, Final, TypeVar

import aiohttp
import psutil
from sanic import Sanic
from sanic.log import access_logger, logger
from sanic.request import Request
from sanic.response import HTTPResponse, json

import api
import leftovers
from custom_types import UpdateProgressFn
from dependencies.store import (
    DependencyInfo,
    distribution_name,
    filter_necessary_to_install,
    install_dependencies,
    installed_packages,
    replaced,
    scan_installed_packages,
    uninstall_dependencies,
    unneeded_dependencies,
)
from events import BackendEventBroadcast, BackendStatusEvent
from gpu import amd, nvidia
from nodes.impl.cors import add_cors
from nodes.impl.vapoursynth import catalog as vs_catalog
from nodes.impl.vapoursynth.filters import install, layout, vsrepo_catalog
from nodes.impl.vapoursynth.filters.suggest import suggest
from nodes.impl.vapoursynth.user_modules import (
    install_user_modules,
    missing_user_modules,
)
from nodes.impl.vapoursynth.vs_paths import vs_python
from response import (
    CLIENT_GONE,
    RESTART_WORKER_HEADER,
    error_response,
    no_executor_response,
    success_response,
)
from server_config import LOG_CONFIG, ServerConfig, SSEFilter
from server_process_helper import WorkerServer

T = TypeVar("T")


class AppContext:
    def __init__(self):
        self.config: Final[ServerConfig] = ServerConfig.parse_argv()

        self._worker: Final[WorkerServer] = WorkerServer(self.config.worker_flags())
        self.pool: Final[ThreadPoolExecutor] = ThreadPoolExecutor(max_workers=4)
        self.is_ready = False
        self.setup_events: Final = BackendEventBroadcast()

    def get_worker_unmanaged(self) -> WorkerServer:
        """
        Returns the worker server instance no matter what state it is currently in.
        """
        return self._worker

    async def get_worker(self) -> WorkerServer:
        """
        Returns the worker server instance after it is ready.
        """
        while not self.is_ready:
            await asyncio.sleep(0.1)
        return self._worker

    @staticmethod
    def get(app_instance: Sanic) -> AppContext:
        assert isinstance(app_instance.ctx, AppContext)
        return app_instance.ctx


app = Sanic("chaiNNer_host", ctx=AppContext(), log_config=LOG_CONFIG)
app.config.REQUEST_TIMEOUT = sys.maxsize
app.config.RESPONSE_TIMEOUT = sys.maxsize
add_cors(app)


access_logger.addFilter(SSEFilter(("/sse", "/setup-sse")))


@app.route("/health")
async def health(_request: Request):
    """Simple health check endpoint that doesn't require full setup"""
    return json({"status": "ok"})


@app.route("/nodes")
async def nodes(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


@app.route("/run", methods=["POST"])
async def run(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    # a filter library change that stops the worker waits for its end (filter_job)
    filter_jobs.runs += 1
    try:
        response = await worker.proxy_request(request, timeout=None)
    finally:
        filter_jobs.runs -= 1
    await restart_if_broken(worker, response)
    return response


async def restart_if_broken(worker: WorkerServer, response: HTTPResponse) -> None:
    """Restart the worker when its response says its CUDA context is broken: only a
    new process gets the GPU's memory back and can run on the GPU again."""
    if response.headers.get(RESTART_WORKER_HEADER):
        logger.warning(
            "The worker's CUDA context is broken (a sticky CUDA error); restarting it"
            " to free the GPU's memory."
        )
        await worker.restart()


@app.route("/run/individual", methods=["POST"])
async def run_individual(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


@app.route("/clear-cache/individual", methods=["POST"])
async def clear_cache_individual(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


@app.route("/preview/image", methods=["POST"])
async def preview_image(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


@app.route("/preview/release", methods=["POST"])
async def preview_release(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


@app.route("/pause", methods=["POST"])
async def pause(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


@app.route("/resume", methods=["POST"])
async def resume(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request, timeout=None)


@app.route("/kill", methods=["POST"])
async def kill(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    killed: HTTPResponse | None = None
    try:
        response = await worker.proxy_request(request, timeout=3)
        # No run to kill (Stop just as a run ended) is not a reason to restart the
        # worker, which would drop every loaded model.
        if response.status == 400 and json_parse(response.body or b"null") == (
            no_executor_response()
        ):
            return json(success_response(), status=200)
        if response.status > 200:
            if response.body is None:
                raise Exception(
                    "Unknown error occurred while attempting to stop execution."
                )
            raise Exception(response.body.decode())
        killed = response
    except Exception:
        logger.warning("Stop failed; restarting the worker.", exc_info=True)
        try:
            await worker.restart()
        except Exception as exception:
            logger.error("Restarting the worker failed.", exc_info=True)
            return json(
                error_response("Error killing execution!", exception), status=500
            )
    if killed is not None:
        await restart_if_broken(worker, killed)
    return json(success_response(), status=200)


@app.route("/python-info", methods=["GET"])
async def python_info(_request: Request):
    version = (
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    )
    return json({"python": sys.executable, "version": version})


@dataclass
class SystemStat:
    label: str
    percent: float


@app.route("/system-usage", methods=["GET"])
async def system_usage(_request: Request):
    stats_list = []
    cpu_usage = psutil.cpu_percent()
    mem_usage = psutil.virtual_memory().percent
    stats_list.append(SystemStat("CPU", cpu_usage))
    stats_list.append(SystemStat("RAM", mem_usage))
    for device in nvidia.devices:
        usage = device.get_current_vram_usage()
        stats_list.append(
            SystemStat(
                f"VRAM {device.index}" if len(nvidia.devices) > 1 else "VRAM",
                usage.used / usage.total * 100,
            )
        )
    # AMD GPUs show without an NVIDIA GPU, those that run models: a GeForce laptop's Radeon
    # graphics and a Ryzen's small graphics stay out. A GPU whose counters cannot be read (no
    # sysfs folder in a sandbox, a missing Windows counter) is left out, logged once, so the
    # CPU and RAM stats still show.
    amd_gpus = [] if nvidia.devices else [gpu for gpu in amd.devices if gpu.eligible]
    for gpu in amd_gpus:
        try:
            usage = gpu.get_current_vram_usage()
        except (OSError, ValueError):
            if gpu.index not in _unreadable_amd_gpus:
                _unreadable_amd_gpus.add(gpu.index)
                logger.warning(
                    "The memory of %s cannot be read.", gpu.name, exc_info=True
                )
            continue
        if usage.total > 0:
            stats_list.append(
                SystemStat(
                    f"VRAM {gpu.index}" if len(amd_gpus) > 1 else "VRAM",
                    usage.used / usage.total * 100,
                )
            )
    return json([asdict(x) for x in stats_list])


# The AMD GPUs whose memory could not be read, by HIP index: logged once each.
_unreadable_amd_gpus: set[int] = set()


@app.route("/packages", methods=["GET"])
async def get_packages(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


def installed_versions(packages: list[api.Package]) -> dict[str, str]:
    """The installed version of each dependency of the packages that is installed. A
    build the dependency replaces (PyTorch's ROCm build where NVIDIA's is listed) is
    not that dependency: the dependency manager shows it missing, to be installed."""
    installed_deps: dict[str, str] = {}
    for package in packages:
        for pkg_dep in package.dependencies:
            name = distribution_name(pkg_dep.pypi_name)
            installed_version = installed_packages.get(name, None)
            if installed_version is not None and not replaced(
                pkg_dep.replaces, name, installed_version
            ):
                installed_deps[pkg_dep.pypi_name] = installed_version
    return installed_deps


@app.route("/installed-dependencies", methods=["GET"])
async def get_installed_dependencies(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return json(installed_versions(await worker.get_packages()))


@app.route("/features")
async def get_features(request: Request):
    worker = await AppContext.get(request.app).get_worker()
    return await worker.proxy_request(request)


def deps_to_dep_info(deps: list[api.Dependency]) -> list[DependencyInfo]:
    return [
        DependencyInfo(
            package_name=dep.pypi_name,
            display_name=dep.display_name,
            version=dep.version,
            extra_index_url=dep.extra_index_url,
            url=dep.url,
            replaces=dep.replaces,
        )
        for dep in deps
    ]


def create_update_progress(ctx: AppContext) -> UpdateProgressFn:
    async def update_progress(
        message: str,
        progress: float,
        status_progress: float | None = None,
    ):
        logger.info(f"Progress: {message} {progress} {status_progress}")
        ctx.setup_events.put(
            {
                "event": "package-install-status",
                "data": {
                    "message": message,
                    "progress": progress,
                    "statusProgress": status_progress,
                },
            }
        )

    return update_progress


async def change_dependencies(
    worker: WorkerServer,
    job: Coroutine[Any, Any, T],
    warnings: list[str] | None = None,
) -> T:
    """Runs a pip install or uninstall (or a filter library change) with the worker
    stopped, returns its result, and starts the worker again also after a failed run.
    pip runs to its end even if the request closes (the app reloads), and the worker
    starts only after it. One change at a time: a second waits for the first (a filter
    library request is refused instead, filter_job). `warnings`: a worker that does
    not start after a change that succeeded is logged and added there, beside the
    result, instead of failing the change."""
    async with worker.package_lock:
        await worker.stop()
        try:
            result = await worker.run_pip_job(job)
        except BaseException:
            await worker.start()
            raise
        try:
            await worker.start()
        except Exception as error:
            if warnings is None:
                raise
            logger.error(
                f"The worker did not start after the change: {error}", exc_info=True
            )
            warnings.append(f"The worker did not start after the change: {error}")
        return result


def shared_distributions(
    uninstalling: list[api.Package], packages: list[api.Package]
) -> set[str]:
    """The distributions of the packages to uninstall that a package staying installed
    lists too, as the PyTorch, ONNX and MIGraphX packages list the same ROCm wheels on AMD
    GPUs: uninstalling them would break it. A package stays installed while a
    dependency that only it lists is installed."""
    leaving_ids = {p.id for p in uninstalling}
    leaving = {
        distribution_name(d.pypi_name) for p in uninstalling for d in p.dependencies
    }
    shared: set[str] = set()
    for package in packages:
        if package.id in leaving_ids:
            continue
        own = {distribution_name(d.pypi_name) for d in package.dependencies}
        if any(name in installed_packages for name in own - leaving):
            shared |= own & leaving
    return shared


def selected_packages(
    ids: list[str], packages: list[api.Package]
) -> list[api.Package] | HTTPResponse:
    """The packages of `ids`, or the 404 response naming the first unknown one."""
    known = {p.id for p in packages}
    unknown = [i for i in ids if i not in known]
    if unknown:
        return json(
            {"status": "error", "message": f"Package {unknown[0]} not found"},
            status=404,
        )
    return [p for p in packages if p.id in ids]


@app.route("/packages/uninstall", methods=["POST"])
async def uninstall_dependencies_request(request: Request):
    package_ids: list[str] = request.json["packages"]

    ctx = AppContext.get(request.app)
    worker = await ctx.get_worker()
    packages = await worker.get_packages()

    selected = selected_packages(package_ids, packages)
    if isinstance(selected, HTTPResponse):
        return selected

    try:
        progress = create_update_progress(ctx)
        shared = shared_distributions(selected, packages)
        deps: list[DependencyInfo] = []
        for p in selected:
            deps.extend(
                d
                for d in deps_to_dep_info(p.dependencies)
                if d.distribution not in shared
            )
        # And what pip pulled in for them that nothing staying installed needs (about
        # 1.8 GB for VapourSynth: vsview's PySide6, CUDA wheels, plugins). What
        # chaiNNer-C lists itself stays: the server's packages (run.py has imported
        # their list), the other packages'.
        from dependencies.install_server_deps import deps as server_deps

        listed = {
            distribution_name(d.pypi_name)
            for p in packages
            if p.id not in package_ids
            for d in p.dependencies
        }
        try:
            deps.extend(
                await asyncio.to_thread(
                    unneeded_dependencies,
                    deps,
                    listed | {d.distribution for d in server_deps},
                )
            )
        except ValueError as error:
            logger.warning(f"Uninstalling only the listed dependencies: {error}")

        if len(deps) > 0:
            await change_dependencies(
                worker, uninstall_dependencies(deps, progress, logger)
            )

        return json({"status": "ok"})
    except Exception as ex:
        logger.error(f"Error uninstalling dependencies: {ex}", exc_info=True)
        return json({"status": "error", "message": str(ex)}, status=500)


@app.route("/packages/install", methods=["POST"])
async def install_dependencies_request(request: Request):
    package_ids: list[str] = request.json["packages"]

    ctx = AppContext.get(request.app)
    worker = await ctx.get_worker()
    packages = await worker.get_packages()

    selected = selected_packages(package_ids, packages)
    if isinstance(selected, HTTPResponse):
        return selected

    try:
        progress = create_update_progress(ctx)
        deps: list[DependencyInfo] = []
        for p in selected:
            deps.extend(deps_to_dep_info(p.dependencies))

        if len(deps) > 0:

            async def install() -> None:
                await install_dependencies(deps, progress, logger)
                # The VapourSynth user modules that are missing (all of them after
                # VapourSynth's first install) go in while the worker is stopped.
                await install_user_modules(
                    missing_user_modules(ctx.config.storage_dir), progress
                )

            await change_dependencies(worker, install())
        return json({"status": "ok"})
    except Exception as ex:
        logger.error(f"Error installing dependencies: {ex}", exc_info=True)
        return json({"status": "error", "message": str(ex)}, status=500)


# The filter library: VapourSynth filters from vsrepo's catalog or the user's own files,
# installed into <storage>/vapoursynth/filters (filters/install.py). A failure is
# {"status": "error", code, message, detail} with an install.CODES code; HTTP 409 for
# busy, else 400.


def no_web_origin(
    handler: Callable[[Request], Awaitable[HTTPResponse]],
) -> Callable[[Request], Awaitable[HTTPResponse]]:
    """A filter library route refuses a request that carries an Origin header (403,
    forbidden) before any work: a web page sends one, and the native interface, the
    only client of these routes, sends none. A stage loads native code, so a page that
    guesses the port must not reach them; cors.py answers their preflight with no
    permission."""

    @wraps(handler)
    async def checked(request: Request) -> HTTPResponse:
        if request.headers.get("Origin") is not None:
            return json(
                {
                    "status": "error",
                    "code": "forbidden",
                    "message": "The filter library answers no request from a web page.",
                    "detail": None,
                },
                status=403,
            )
        return await handler(request)

    return checked


def filter_storage(ctx: AppContext) -> Path:
    """The VapourSynth storage folder, which every filter library request works on."""
    if ctx.config.storage_dir is None:
        raise install.InstallError(
            "bad_record", "The backend was started without a storage folder."
        )
    return Path(ctx.config.storage_dir) / "vapoursynth"


def filter_error(error: install.InstallError | layout.LayoutError) -> HTTPResponse:
    return json(
        {
            "status": "error",
            "code": error.code,
            "message": str(error),
            "detail": getattr(error, "detail", None),
        },
        status=409 if error.code == "busy" else 400,
    )


def request_field(request: Request, name: str, *default: Any) -> Any:
    """A field of the request's JSON body, else `default`; a missing field without
    one is bad_record."""
    body = request.json if isinstance(request.json, dict) else {}
    if name in body:
        return body[name]
    if not default:
        raise install.InstallError("bad_record", f"The request has no {name}.")
    return default[0]


def filter_progress(ctx: AppContext) -> install.Progress:
    """The installer's progress (from its thread) as package-install-status events."""
    loop = asyncio.get_running_loop()

    def progress(message: str, done: int, total: int | None) -> None:
        event: BackendStatusEvent = {
            "event": "package-install-status",
            "data": {
                "message": message,
                "progress": done / total if total else 0.0,
                "statusProgress": None,
            },
        }
        loop.call_soon_threadsafe(ctx.setup_events.put, event)

    return progress


class FilterJobCancelled(Exception):
    """Raised in a stage's or update's thread by its cancel check. Not a RuntimeError:
    the installer reports those as the download's failure."""


class FilterJobs:
    """The running filter library job's kind (stage, update, discard, commit, remove,
    layout), the cancel request of a stage or update, and how many chain runs (/run)
    are going on."""

    def __init__(self) -> None:
        self.kind: str | None = None
        self.cancel = threading.Event()
        self.runs = 0

    def check_cancel(self) -> None:
        """The installer's cancel check, called between steps and download chunks."""
        if self.cancel.is_set():
            raise FilterJobCancelled("The install was cancelled.")


filter_jobs = FilterJobs()


def cancelled_reply(error: FilterJobCancelled) -> HTTPResponse:
    """A cancelled stage or update: not an error (status "cancelled")."""
    return json(
        {
            "status": "cancelled",
            "code": "cancelled",
            "message": str(error),
            "detail": None,
        }
    )


def vapoursynth_processes(
    storage: Path, worker_pid: int | None
) -> list[psutil.Process]:
    """The processes that may hold the installed filters' files: the worker's process
    tree (`worker_pid`: the worker, the chain run's frame process, vspipe, the scan, a
    vsview it opened) and every vsview a chain opened before, which outlives its
    worker: chains/*/vsview.pid holds its PID and start time (a PID used again by
    another process is not taken). The host's other children are not among them."""
    found: list[psutil.Process] = []
    if worker_pid is not None:
        try:
            worker = psutil.Process(worker_pid)
            found = [worker, *worker.children(recursive=True)]
        except psutil.NoSuchProcess:
            # a worker that has ended holds no file
            found = []
    for record in storage.glob("chains/*/vsview.pid"):
        try:
            pid, started = record.read_text(encoding="utf-8").split()[:2]
            viewer = psutil.Process(int(pid))
            if abs(viewer.create_time() - float(started)) < 1:
                found.append(viewer)
        except psutil.NoSuchProcess:
            continue
        except (OSError, ValueError, psutil.Error) as error:
            logger.warning(f"The vsview record {record} cannot be used: {error}")
    return found


def end_processes(processes: list[psutil.Process], timeout: float = 10) -> None:
    """Ends the processes, waiting for each to exit; one that is still running then
    is in_use."""
    running = [p for p in processes if p.is_running()]
    for process in running:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(running, timeout=timeout)
    if alive:
        raise install.InstallError(
            "in_use",
            "A VapourSynth process did not end: "
            + ", ".join(f"{p.name()} ({p.pid})" for p in alive),
            {"processes": [p.pid for p in alive]},
        )


async def filter_job(
    ctx: AppContext, kind: str, work: Callable[[], T], restart: bool = False
) -> T:
    """Runs `work` in a thread, one filter library or dependency change at a time (a
    second request gets busy). `restart`: with the worker stopped (change_dependencies),
    after the VapourSynth processes that may hold the files have ended; the worker
    starts again whatever happened, and a start that fails after the work succeeded is
    a warning in the result's `warnings`. Otherwise the worker keeps running. The work
    runs to its end even if the request closes."""
    worker = ctx.get_worker_unmanaged()
    if worker.package_lock.locked():
        raise install.InstallError(
            "busy", "Another install or removal is running; try again when it ends."
        )
    if restart and filter_jobs.runs:
        # stopping the worker would end the run (and its vsview)
        raise install.InstallError(
            "busy", "A chain is running; try again when it ends.", {"job": "run"}
        )
    if restart:
        storage = filter_storage(ctx)
        # Before the worker stops: its children are found through it.
        processes = vapoursynth_processes(storage, worker.pid)

        def stopped_work() -> T:
            end_processes(processes)
            return work()

        # No await before change_dependencies takes the lock.
        filter_jobs.kind = kind
        warnings: list[str] = []
        try:
            result = await change_dependencies(
                worker, asyncio.to_thread(stopped_work), warnings
            )
        finally:
            filter_jobs.kind = None
        if isinstance(result, dict):
            result.setdefault("warnings", []).extend(warnings)
        return result
    async with worker.package_lock:
        filter_jobs.kind = kind
        filter_jobs.cancel.clear()
        task = asyncio.ensure_future(asyncio.to_thread(work))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # The lock stays held until the work has ended.
            await asyncio.wait({task})
            raise
        finally:
            filter_jobs.kind = None


def loaded_plugins(storage: Path) -> set[str]:
    """The identifiers of the plugins the worker's last scan saw that the filter
    library did not install (a pip wheel's, VapourSynth's own)."""
    try:
        scan = json_parse((storage / "catalog.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return set()
    ours = str((storage / "filters").resolve()).lower()
    return {
        fn["identifier"]
        for fn in scan.get("functions", [])
        if fn.get("identifier")
        and not str(fn.get("path") or "").lower().startswith(ours)
    }


def catalog_reply(storage: Path, refresh: bool) -> dict[str, Any]:
    folder = storage / "filters" / "catalog"
    if refresh or not (folder / vsrepo_catalog.CATALOG_FILE).is_file():
        try:
            vsrepo_catalog.fetch_catalog(folder)
        except vsrepo_catalog.CatalogError as error:
            raise install.InstallError(
                "download_failed", str(error), {"url": vsrepo_catalog.CATALOG_URL}
            ) from error
    refused: list[str] = []
    try:
        packages = vsrepo_catalog.load_catalog(folder, refused)
        api_data = vsrepo_catalog.load_api_data()
    except (OSError, ValueError, vsrepo_catalog.CatalogError) as error:
        raise install.InstallError("bad_record", str(error)) from error
    for problem in refused:
        logger.warning(problem)
    try:
        target = vsrepo_catalog.target_name()
    except vsrepo_catalog.CatalogError as error:
        raise install.InstallError("unsupported", str(error)) from error
    level = vsrepo_catalog.cpu_level()
    try:
        fetched = json_parse(
            (folder / vsrepo_catalog.FETCHED_FILE).read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        fetched = {}
    records = install.read_installed(storage)["packages"]
    loaded = loaded_plugins(storage)
    entries = []
    for identifier, package in packages.items():
        record = records.get(identifier)
        # the node the name table or the vsrepo category gives the package's
        # namespace, else None (the stage suggests per function)
        namespace = package.get("namespace") or package.get("modulename")
        suggested = (
            suggest(f"{namespace}.", package.get("category"), namespace)[0]
            if isinstance(namespace, str) and namespace
            else None
        )
        state = vsrepo_catalog.status(
            package,
            target,
            level,
            record=record,
            root=storage / "filters",
            loaded=loaded,
            pip=installed_packages,
            api_data=api_data,
        )
        picked = vsrepo_catalog.pick_release(package, target, level)
        entries.append(
            {
                "identifier": identifier,
                "name": package["name"],
                "type": package["type"],
                "category": package.get("category"),
                "description": package.get("description"),
                "website": package.get("website") or package.get("github"),
                "device": package.get("device", []),
                "status": state.status,
                "source": state.source,
                "reason": state.reason,
                "unchecked": state.unchecked,
                "pypiname": state.pypiname,
                "installed_version": record["version"] if record else None,
                "latest_version": picked[0]["version"] if picked else None,
                "dependencies": [
                    d for d in package.get("dependencies", []) if isinstance(d, str)
                ],
                "suggested_node": suggested if suggested in layout.FAMILIES else None,
            }
        )
    return {
        "fetched_at": fetched.get("fetched_at"),
        "target": target,
        "packages": entries,
        # the catalog's entries left out (load_catalog), each with its reason
        "refused": refused,
    }


@app.get("/vapoursynth/filters/catalog")
@no_web_origin
async def filter_catalog(request: Request):
    """vsrepo's catalog (fetched first with refresh=1, or when there is none), each
    package with its status here."""
    ctx = AppContext.get(request.app)
    try:
        storage = filter_storage(ctx)
        refresh = request.args.get("refresh") == "1"
        return json(await asyncio.to_thread(catalog_reply, storage, refresh))
    except install.InstallError as error:
        return filter_error(error)


def scan_problems(
    storage: Path, records: dict[str, Any]
) -> list[dict[str, str | None]]:
    """The errors of the worker's last scan (catalog.json) that concern an installed
    filter, each with the package that owns it: a plugin whose functions could not be
    listed ("plugin <namespace>: ..."), a script that did not import ("filter script
    <file>: ...") or one of its functions ("<module>.<name>: ...")."""
    try:
        scan = json_parse((storage / "catalog.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    owners: list[tuple[tuple[str, ...], str]] = []
    for identifier, record in records.items():
        prefixes = [
            f"filter script {Path(entry['path']).name}:"
            for entry in record["files"]
            if entry["path"].startswith("scripts/")
        ]
        if record.get("namespace"):
            prefixes += [f"plugin {record['namespace']}:", f"{record['namespace']}."]
        owners.append((tuple(prefixes), identifier))
    return [
        {"code": "load_failed", "message": error, "package": identifier}
        for error in scan.get("errors", [])
        for prefixes, identifier in owners
        if prefixes and error.startswith(prefixes)
    ]


def placements(
    storage: Path, doc: dict[str, Any], records: dict[str, Any]
) -> list[dict[str, Any]]:
    """Where every function of the worker's last scan (catalog.json) is, with the
    overlays and the layout applied as the worker applies them (catalog.load_catalog):
    [{id, node_key, node_name, label, hidden, source ("layout" when layout.toml
    places it, else "builtin"), package (the installed.json identifier that owns it,
    or None)}]. Hidden methods are listed too, in the family they would have."""
    path = storage / vs_catalog.CATALOG
    if not path.is_file():
        return []
    overlays = vs_catalog.overlay_paths(storage)
    tables = vs_catalog.read_overlays(vs_catalog.parse_overlays(overlays))
    keys = layout.family_keys(doc)
    owners = {
        function_id: identifier
        for identifier, record in records.items()
        for function_id in record["functions"]
    }
    placed = doc.get("method", {})

    def entry(method_id: str, family: str, label: str, hidden: bool) -> dict:
        own = placed.get(method_id)
        return {
            "id": method_id,
            "node_key": keys.get(family),
            "node_name": family,
            "label": label,
            "hidden": hidden,
            "source": (
                "layout" if isinstance(own, dict) and "family" in own else "builtin"
            ),
            "package": owners.get(method_id),
        }

    listed = [
        entry(method.id, method.family, method.label, False)
        for method in vs_catalog.load_catalog(path, overlays).methods
    ]
    scan = json_parse(path.read_text(encoding="utf-8"))
    listed += [
        entry(
            fn["id"],
            vs_catalog.family_of(fn, tables[fn["id"]]),
            str(tables[fn["id"]].get("label") or fn["id"]),
            True,
        )
        for fn in scan.get("functions", [])
        if (tables.get(fn.get("id")) or {}).get("hide")
    ]
    return listed


def layout_reply(storage: Path) -> dict[str, Any]:
    doc = layout.read_layout(storage)
    records = install.read_installed(storage)["packages"]
    methods = {
        method_id: {k: table[k] for k in ("family", "label", "hide") if k in table}
        for method_id, table in doc.get("method", {}).items()
        if isinstance(table, dict)
    }
    return {
        "revision": doc.get("revision", 0),
        "nodes": [node._asdict() for node in layout.node_list(doc)],
        # the names a new node may not take (compared as node_key does: case and
        # punctuation around words aside)
        "reserved": list(layout.RESERVED_NAMES),
        "methods": methods,
        "unplaced": sorted(
            function_id
            for record in records.values()
            for function_id in record["functions"]
            if "family" not in methods.get(function_id, {})
        ),
        "installed": records,
        "placements": placements(storage, doc, records),
        # A hand-edited file's problems (check_layout), shown and never overwritten,
        # then the last scan's errors in installed filters.
        "problems": [
            {"code": problem.code, "message": str(problem), "package": None}
            for problem in layout.check_layout(doc)
        ]
        + scan_problems(storage, records),
    }


@app.get("/vapoursynth/filters/layout")
@no_web_origin
async def filter_layout(request: Request):
    """The nodes, where each method is, the installed packages' functions that are in
    no node, and the installed packages."""
    ctx = AppContext.get(request.app)
    try:
        return json(await asyncio.to_thread(layout_reply, filter_storage(ctx)))
    except (install.InstallError, layout.LayoutError) as error:
        return filter_error(error)


def stage_work(ctx: AppContext, request: Request, update: bool) -> Callable[[], Any]:
    storage = filter_storage(ctx)
    identifiers = list(request_field(request, "identifiers", []))
    files = [] if update else [Path(f) for f in request_field(request, "files", [])]
    if not identifiers and not files:
        raise install.InstallError("bad_record", "The request names no package.")
    progress = filter_progress(ctx)
    loaded = loaded_plugins(storage)
    pip = set(installed_packages)

    def work() -> Any:
        if update:
            return install.update(
                storage,
                identifiers,
                progress=progress,
                cancelled=filter_jobs.check_cancel,
                loaded=loaded,
                pip=pip,
            )
        return install.stage(
            storage,
            identifiers,
            files,
            progress=progress,
            cancelled=filter_jobs.check_cancel,
            loaded=loaded,
            pip=pip,
        )

    return work


@app.post("/vapoursynth/filters/stage")
@no_web_origin
async def filter_stage(request: Request):
    """Downloads, checks and loads (in a child) catalog packages or the user's files
    into a stage, with the worker running; nothing installed changes."""
    ctx = AppContext.get(request.app)
    try:
        return json(
            await filter_job(ctx, "stage", stage_work(ctx, request, update=False))
        )
    except install.InstallError as error:
        return filter_error(error)
    except FilterJobCancelled as error:
        return cancelled_reply(error)


@app.post("/vapoursynth/filters/update")
@no_web_origin
async def filter_update(request: Request):
    """stage of installed packages' newest releases; their commit keeps the
    placements."""
    ctx = AppContext.get(request.app)
    try:
        return json(
            await filter_job(ctx, "update", stage_work(ctx, request, update=True))
        )
    except install.InstallError as error:
        return filter_error(error)
    except FilterJobCancelled as error:
        return cancelled_reply(error)


@app.post("/vapoursynth/filters/discard")
@no_web_origin
async def filter_discard(request: Request):
    ctx = AppContext.get(request.app)
    try:
        storage = filter_storage(ctx)
        stage_id = str(request_field(request, "stage_id"))
        await filter_job(ctx, "discard", lambda: install.discard(storage, stage_id))
        return json({"status": "ok"})
    except install.InstallError as error:
        return filter_error(error)


def changed_filters(result: dict[str, Any]) -> dict[str, Any]:
    """After a commit or removal: the app's Python's distributions are read again (a
    wheel went in or out)."""
    scan_installed_packages()
    return result


@app.post("/vapoursynth/filters/commit")
@no_web_origin
async def filter_commit(request: Request):
    """Installs a stage and places its functions, with the worker stopped; answers once
    the worker is back, also after a failure. Body: {stage_id, base_revision,
    new_nodes: [{name}], placements: {function id: {family, label, hide}}}. A commit
    of an update keeps the layout entries (node, label, hide) of the functions its
    placements do not mention, and drops those of functions the new release lacks."""
    ctx = AppContext.get(request.app)
    try:
        storage = filter_storage(ctx)
        stage_id = str(request_field(request, "stage_id"))
        base_revision = int(request_field(request, "base_revision"))
        new_nodes = list(request_field(request, "new_nodes", []))
        placements = dict(request_field(request, "placements", {}))
        progress = filter_progress(ctx)

        def work() -> dict[str, Any]:
            return changed_filters(
                install.commit(
                    storage,
                    stage_id,
                    base_revision,
                    new_nodes,
                    placements,
                    python=vs_python(),
                    progress=progress,
                )
            )

        return json(await filter_job(ctx, "commit", work, restart=True))
    except install.InstallError as error:
        return filter_error(error)


@app.post("/vapoursynth/filters/remove")
@no_web_origin
async def filter_remove(request: Request):
    """Removes installed packages and their functions' placements, with the worker
    stopped; answers once the worker is back. Body: {identifiers, base_revision (the
    layout's revision, as the placements change), remove_unused_dependencies}."""
    ctx = AppContext.get(request.app)
    try:
        storage = filter_storage(ctx)
        identifiers = list(request_field(request, "identifiers"))
        base_revision = int(request_field(request, "base_revision"))
        unused = bool(request_field(request, "remove_unused_dependencies", False))
        progress = filter_progress(ctx)

        def work() -> dict[str, Any]:
            return changed_filters(
                install.remove(
                    storage,
                    identifiers,
                    base_revision,
                    python=vs_python(),
                    progress=progress,
                    remove_unused_dependencies=unused,
                )
            )

        return json(await filter_job(ctx, "remove", work, restart=True))
    except install.InstallError as error:
        return filter_error(error)


def posted_layout(storage: Path, request: Request) -> tuple[dict[str, Any], int]:
    """The layout the request makes, checked against the file (stale_layout) and
    itself before the worker stops (busy while an unfinished install is being
    recovered). `nodes` lists every user node ({key, name}; a new
    one has no key); `methods` sets the named keys of the methods it names (a null
    value deletes a key), and the others stay as they are."""
    install.refuse_while_recovering(storage)
    base_revision = int(request_field(request, "base_revision"))
    doc = layout.read_layout(storage)
    if doc.get("revision", 0) != base_revision:
        raise layout.LayoutError(
            "stale_layout",
            f"the layout is at revision {doc.get('revision', 0)}, not"
            f" {base_revision}; reload it",
        )
    posted = list(request_field(request, "nodes"))
    nodes = {n["key"]: {"name": n["name"]} for n in posted if n.get("key")}
    for node in posted:
        if not node.get("key"):
            nodes[layout.node_key(node["name"], {"node": nodes})] = {
                "name": node["name"]
            }
    # a node whose key exists under another name is renamed: the methods in it follow
    # (the file names families by name)
    before = {
        key: table.get("name")
        for key, table in doc.get("node", {}).items()
        if isinstance(table, dict)
    }
    renamed = {
        before[key]: table["name"]
        for key, table in nodes.items()
        if key in before and before[key] != table["name"]
    }
    methods = {
        method_id: (
            {**table, "family": renamed[table["family"]]}
            if isinstance(table, dict)
            and isinstance(table.get("family"), str)
            and table["family"] in renamed
            else table
        )
        for method_id, table in doc.get("method", {}).items()
    }
    for method_id, table in dict(request_field(request, "methods")).items():
        entry = {**methods.get(method_id, {}), **table}
        entry = {k: v for k, v in entry.items() if v is not None}
        if entry:
            methods[method_id] = entry
        else:
            methods.pop(method_id, None)
    new = {**doc, "node": nodes, "method": methods}
    problems = layout.check_layout(new)
    if problems:
        raise problems[0]
    return new, base_revision


@app.post("/vapoursynth/filters/layout")
@no_web_origin
async def filter_set_layout(request: Request):
    """Rewrites layout.toml (the user's nodes and where each method is) with the
    worker stopped; answers once the worker is back."""
    ctx = AppContext.get(request.app)
    try:
        storage = filter_storage(ctx)
        doc, base_revision = posted_layout(storage, request)
        return json(
            await filter_job(
                ctx,
                "layout",
                lambda: {
                    "status": "ok",
                    "revision": layout.write_layout(storage, doc, base_revision),
                    "warnings": [],
                },
                restart=True,
            )
        )
    except (install.InstallError, layout.LayoutError) as error:
        return filter_error(error)


@app.post("/vapoursynth/filters/cancel")
@no_web_origin
async def filter_cancel(_request: Request):
    """Cancels the running stage or update and answers once it has ended (its stage is
    deleted; an unfinished download stays and the next stage resumes it). A commit,
    removal or layout change cannot be cancelled: it changes the installed files."""
    kind = filter_jobs.kind
    if kind in ("stage", "update"):
        filter_jobs.cancel.set()
        while filter_jobs.kind is not None:
            await asyncio.sleep(0.05)
        return json({"status": "ok", "cancelled": kind})
    if kind is not None:
        return filter_error(
            install.InstallError(
                "busy",
                f"The running {kind} cannot be cancelled: it changes the installed"
                " files. It ends on its own.",
                {"job": kind},
            )
        )
    return json({"status": "ok", "cancelled": None})


@app.get("/sse")
async def sse(request: Request):
    headers = {"Cache-Control": "no-cache"}
    response = await request.respond(headers=headers, content_type="text/event-stream")
    if response is None:
        return

    worker = await AppContext.get(request.app).get_worker()
    while True:
        try:
            async for data in worker.get_sse(request):
                await response.send(data)
        except (*CLIENT_GONE, aiohttp.ClientConnectionError):
            # The app's client has gone, or the worker it streams from.
            break
        except Exception:
            logger.error("The event stream failed.", exc_info=True)
            break


@app.get("/setup-sse")
async def setup_sse(request: Request):
    ctx = AppContext.get(request.app)
    headers = {"Cache-Control": "no-cache"}
    response = await request.respond(headers=headers, content_type="text/event-stream")
    if response is None:
        return

    listener = ctx.setup_events.listen()
    try:
        while True:
            message = await listener.get()
            await response.send(
                f"event: {message['event']}\ndata: {stringify(message['data'])}\n\n"
            )
    except CLIENT_GONE:
        pass
    except Exception:
        logger.error("The setup event stream failed.", exc_info=True)
    finally:
        ctx.setup_events.stop_listening(listener)


@app.post("/shutdown")
async def shutdown(request: Request):
    await close_server(request.app)
    return json(success_response())


@app.get("/status")
async def status(request: Request):
    ctx = AppContext.get(request.app)

    worker_status = None
    if ctx.is_ready:
        try:
            worker = ctx.get_worker_unmanaged()
            worker_status = await worker.proxy_request(request)
            if worker_status.body is not None:
                worker_status = json_parse(worker_status.body)
        except Exception as ex:
            worker_status = {"success": False, "error": str(ex)}

    return json(
        {
            "ready": ctx.is_ready,
            "worker": worker_status,
        }
    )


async def import_packages(
    cxt: AppContext,
    update_progress_cb: UpdateProgressFn,
):
    config = cxt.config
    worker = cxt.get_worker_unmanaged()
    packages = await worker.get_packages()

    logger.info("Checking dependencies...")

    to_install: list[api.Dependency] = []
    for package in packages:
        logger.info(f"Checking dependencies for {package.name}...")

        if config.install_builtin_packages:
            to_install.extend(package.dependencies)
            continue

        if package.name == "chaiNNer_standard":
            to_install.extend(package.dependencies)

        # check auto updates
        for dep in package.dependencies:
            is_installed = (
                installed_packages.get(distribution_name(dep.pypi_name), None)
                is not None
            )
            if dep.auto_update and is_installed:
                to_install.append(dep)

    try:
        deps_to_install = filter_necessary_to_install(deps_to_dep_info(to_install))
        # The worker scans the VapourSynth user modules when its nodes load; pip
        # installs the missing ones here, at each start while one is missing.
        user_modules = missing_user_modules(config.storage_dir)

        restart_flags: list[str] = []
        if config.error_on_failed_node:
            restart_flags.append("--error-on-failed-node")
        if config.close_after_start:
            restart_flags.append("--close-after-start")

        if len(restart_flags) > 0 or len(deps_to_install) > 0 or user_modules:
            await worker.stop()
            try:
                await install_dependencies(deps_to_install, update_progress_cb, logger)
            except Exception as ex:
                # The app warns of it: the worker restarts with the packages it had, so
                # the nodes and models that need the new ones do not load, silently.
                cxt.setup_events.put(
                    {
                        "event": "startup-install-failed",
                        "data": {
                            "packages": [
                                f"{d.display_name or d.package_name} {d.version}"
                                for d in deps_to_install
                            ],
                            "error": str(ex),
                        },
                    }
                )
                raise
            finally:
                # Also after a failed install, as the dependency manager's routes do:
                # a stopped worker would fail every route until the next start. Each
                # user module logs its own failure.
                try:
                    await install_user_modules(user_modules, update_progress_cb)
                finally:
                    await worker.start(restart_flags)
        else:
            logger.info("No dependencies to install. Skipping worker restart.")
    except Exception as ex:
        logger.error(f"Error installing dependencies: {ex}", exc_info=True)
        if config.close_after_start:
            raise ValueError("Error installing dependencies") from ex

    logger.info("Done checking dependencies...")


async def setup(sanic_app: Sanic):
    ctx = AppContext.get(sanic_app)
    worker = ctx.get_worker_unmanaged()

    async def update_progress(
        message: str, progress: float, status_progress: float | None = None
    ):
        ctx.setup_events.put(
            {
                "event": "backend-status",
                "data": {
                    "message": message,
                    "progress": progress,
                    "statusProgress": status_progress,
                },
            }
        )

    logger.info("Starting setup...")

    ctx.setup_events.put({"event": "backend-started", "data": None})

    await update_progress("Importing nodes...", 0.0, None)

    logger.info("Importing nodes...")

    await import_packages(ctx, update_progress)

    logger.info("Backend almost ready...")

    await update_progress("Loading Nodes...", 1.0, None)

    # Wait to set backend-ready until nodes are loaded
    await worker.wait_for_ready()
    ctx.is_ready = True
    ctx.setup_events.put({"event": "backend-ready", "data": None})

    logger.info("Done.")

    # The worker loads its heavy nodes meanwhile. The app waits for them before it
    # sends a request that would wait for them in the worker: its window has 6
    # connections to this host, which the previews of the nodes that have loaded need.
    try:
        await announce_registered_nodes(ctx, worker)
    except Exception as error:
        logger.error(
            f"Following the worker's node loading failed: {error}", exc_info=True
        )
    ctx.setup_events.put({"event": "backend-nodes-loaded", "data": None})


async def announce_registered_nodes(ctx: AppContext, worker: WorkerServer) -> None:
    """Tells the app which nodes the worker has registered (backend-nodes-registered)
    while it loads them, until it has loaded every node: the app sends a node's preview
    only once its node is registered, and the full node list once every node is."""
    announced: list[str] = []
    while True:
        schema_ids, done = await worker.registered_nodes()
        if schema_ids != announced:
            ctx.setup_events.put(
                {"event": "backend-nodes-registered", "data": {"schemaIds": schema_ids}}
            )
            announced = schema_ids
        if done:
            return
        await asyncio.sleep(0.05)


setup_task = None
close_task = None


async def close_server(sanic_app: Sanic):
    logger.info("Closing server...")

    if sys.platform == "linux":
        # The app sends SIGTERM once it has the answer to the shutdown request, as
        # insurance (on Windows it is TerminateProcess, which no handler sees). Sanic's
        # handler for it stops the event loop again, which cuts short the shutdown
        # coroutines Sanic still runs on that loop (RuntimeError: Event loop stopped
        # before Future completed), and uvloop cannot remove that handler once the loop
        # has stopped. The default action ends the process at once, as on Windows; the
        # worker is stopped below, and it exits with its host in any case.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)

    try:
        if setup_task is not None:
            await setup_task
    except Exception as ex:
        logger.error(f"Error waiting for server to start: {ex}", exc_info=True)

    worker = AppContext.get(sanic_app).get_worker_unmanaged()
    # Its run ends as a Stop ends it (a Save Video deletes its temporary file), then the
    # worker ends.
    await worker.stop_run()
    await worker.stop()
    # Sanic 25 serves only after the after_server_start listeners return, and loses
    # a stop requested before that.
    while not sanic_app.state.is_running:
        await asyncio.sleep(0.01)
    sanic_app.stop()


@app.after_server_stop
async def after_server_stop(sanic_app: Sanic):
    worker = AppContext.get(sanic_app).get_worker_unmanaged()
    await worker.stop()
    logger.info("Server closed.")


@app.after_server_start
async def after_server_start(sanic_app: Sanic):
    global setup_task, close_task
    loop = asyncio.get_running_loop()

    ctx = AppContext.get(sanic_app)

    worker = ctx.get_worker_unmanaged()
    await worker.start()
    await worker.wait_for_ready()

    # start the setup task
    setup_task = loop.create_task(setup(sanic_app))

    # start task to close the server
    if ctx.config.close_after_start:
        close_task = loop.create_task(close_server(sanic_app))


def main(worker: tuple[int, subprocess.Popen[str]] | None = None):
    """Runs the host; `worker` (its port and process) is a worker started already."""
    ctx = AppContext.get(app)
    if worker is not None:
        ctx.get_worker_unmanaged().adopt(*worker)
    elif ctx.config.storage_dir is not None:
        # run.py cleans them before it starts the worker; this host starts its own
        # worker later (after_server_start).
        leftovers.remove_filter_leftovers(Path(ctx.config.storage_dir), sys.executable)
    app.run(port=ctx.config.port, single_process=True)


if __name__ == "__main__":
    main()
