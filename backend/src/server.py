from __future__ import annotations

import asyncio
import functools
import gc
import importlib
import itertools
import math
import os
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Coroutine, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Final, NotRequired, TypedDict, cast

import psutil
from sanic import Sanic
from sanic.exceptions import BadRequest
from sanic.log import access_logger, logger
from sanic.request import Request
from sanic.response import HTTPResponse, json, raw

import api
import cuda_allocator
import image_limits
import load_failures
from api import (
    ExecutionOptions,
    Group,
    JsonExecutionOptions,
    NodeData,
    NodeId,
)
from chain.cache import OutputCache
from chain.chain import Chain, FunctionNode, GeneratorNode
from chain.json import JsonNode, parse_json
from chain.optimize import optimize
from events import Event, EventConsumer, EventQueue, ExecutionErrorData, event_text
from folder_videos import FolderVideosRun, run_executor
from linux_libraries import log_missing_libraries
from native_executor import NativeExecutor, ending_runs, executor_kind, file_identity
from nodes.impl import background_work, native, native_profile, numpy_pool
from nodes.impl.cors import add_cors
from nodes.impl.gpu_setup import capture_lock
from nodes.impl.tensorrt import cache as tensorrt_cache
from preview_store import (
    PREVIEW_TRANSPORT_HANDLE_V1,
    PreviewRunSession,
    PreviewStore,
)
from process import ExecutionId, Executor, NodeExecutionError, NodeOutput
from process_temp import use_process_temp_folder
from progress_controller import Aborted
from response import (
    CLIENT_GONE,
    RESTART_WORKER_HEADER,
    already_running_response,
    error_response,
    no_executor_response,
    success_response,
)
from server_config import LOG_CONFIG, ServerConfig, SSEFilter
from system import load_system_cpp_runtime

# Pillow's and OpenCV's image size limit, before any module imports cv2 (the node modules load later)
image_limits.apply()

POOL_SIZE = 8  # executor pool workers, each Executor's pool_size; item window P = max(1, POOL_SIZE - 2)

# The packages in the order they register, which orders their categories.
PACKAGES: Final = (
    "chaiNNer_standard",
    "chaiNNer_pytorch",
    "chaiNNer_ncnn",
    "chaiNNer_onnx",
    "chaiNNer_tensorrt",
    "chaiNNer_migraphx",
    "chaiNNer_vapoursynth",
    "chaiNNer_external",
)
# The packages whose node modules load first, so their nodes run while the frameworks
# load: none of their modules imports a framework or another heavy library at its top.
# LATE_MODULES load after the frameworks all the same, which keeps their nodes' places
# in the node list (test_light_nodes.py checks both).
LIGHT_PACKAGES: Final = ("chaiNNer_standard", "chaiNNer_external")
LATE_MODULES: Final = frozenset(
    {
        "packages.chaiNNer_standard.image.create_images.create_noise",
        "packages.chaiNNer_standard.image_channel.misc.alpha_matting",
    }
)
# The order the other node modules load in, a package at a time: PyTorch, the most
# used framework (Load Model, Upscale Image), first.
HEAVY_ORDER: Final = (
    "chaiNNer_pytorch",
    "chaiNNer_ncnn",
    "chaiNNer_onnx",
    "chaiNNer_tensorrt",
    "chaiNNer_migraphx",
    "chaiNNer_vapoursynth",
    "chaiNNer_external",
    "chaiNNer_standard",
)


class RunTracker:
    """The runs the worker serves (/run, /run/individual), for NodeLoading's one
    gc.freeze, which is skipped while a run is in flight or once a run of a node outside
    the light set has answered (its model may sit in the output cache, and frozen
    objects are never collected). Updated by the request middleware on the loop thread;
    the lock keeps a run from starting between the check and the freeze."""

    ROUTES: Final = frozenset({"/run", "/run/individual"})

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_flight = 0
        self.ran_heavy_node = False

    def started(self) -> None:
        with self.lock:
            self.in_flight += 1

    def answered(self, heavy: bool) -> None:
        with self.lock:
            self.in_flight -= 1
            self.ran_heavy_node = self.ran_heavy_node or heavy

    def freeze_blocker(self) -> str | None:
        """Why the freeze must be skipped, or None. Call it holding the lock."""
        if self.in_flight > 0:
            return f"{self.in_flight} run(s) in flight"
        if self.ran_heavy_node:
            return "a run of a node outside the light set has completed"
        return None


class NodeLoading:
    """How far the worker's node loading is. It runs beside serving: the packages and
    their light node modules first, then the other node modules a package at a time.
    Set by the loading thread, read by requests."""

    def __init__(self) -> None:
        # The packages are registered (their dependencies are known).
        self.packages_registered = threading.Event()
        # The packages are registered and the light node modules loaded.
        self.light_loaded = threading.Event()
        # The schema ids of the light nodes, once they have loaded.
        self.light_schemata: frozenset[str] = frozenset()
        # By package id: every node module of the package has loaded or failed.
        self.package_loaded: dict[str, threading.Event] = {
            name: threading.Event() for name in PACKAGES
        }
        # By package id: the node modules that failed to load.
        self.errors: dict[str, list[api.LoadErrorInfo]] = {}
        # The failures other than a missing dependency of the previous start, by module.
        self.previous_failures: dict[str, str] = {}
        # Every package has loaded, or the loading failed.
        self.done = threading.Event()

    def package_of(self, schema_id: str) -> api.Package | None:
        """The package a node most likely belongs to, by its schema id, which names one
        of the package's categories ("chainner:pytorch:upscale_image")."""
        if not self.light_loaded.is_set():
            return None
        parts = schema_id.split(":")
        if len(parts) != 3:
            return None
        for package in api.registry.packages.values():
            if any(category.id == parts[1] for category in package.categories):
                return package
        return None

    def load_error(self, schema_id: str) -> str | None:
        """Why the package of a node that is not registered failed to load, once it has;
        None while it loads, or if its modules loaded."""
        package = self.package_of(schema_id)
        if package is None or not self.package_loaded[package.id].is_set():
            return None
        errors = self.errors.get(package.id)
        if not errors:
            return None
        reasons = "; ".join(sorted({str(e.error) for e in errors})[:3])
        return f"{schema_id} is not available: the {package.name} nodes failed to load ({reasons})."

    def settled(self, schema_id: str) -> bool:
        """Whether a node that is not registered is known not to come anymore."""
        return self.done.is_set() or self.load_error(schema_id) is not None

    def complete(self) -> bool:
        """Whether every node module loaded, but those whose dependency is not
        installed and those that failed the same way at the previous start. A module
        that failed otherwise may load at the next start (torch under memory pressure:
        WinError 1455), so the app does not cache this list; one that fails at every
        start would keep every start from caching it (load_failures)."""
        return all(
            self.previous_failures.get(error.module)
            == load_failures.failure(error.error)
            for errors in self.errors.values()
            for error in errors
            if not isinstance(error.error, ModuleNotFoundError)
        )

    def load(self, config: ServerConfig, storage_dir: Path) -> None:
        """Loads every package's nodes, setting the events as it goes, failures included,
        and records the failures in storage_dir for the next start (load_failures).
        Raises if config.error_on_failed_node and a node module failed, or if a node
        failed its checks."""
        self.previous_failures = load_failures.read(storage_dir)
        try:
            load_errors = self._load()
            log_load_errors(load_errors)
            load_failures.record(storage_dir, load_failures.failures_of(load_errors))
            if len(load_errors) > 0 and config.error_on_failed_node:
                raise ValueError("Error importing nodes")
        finally:
            for loaded in self.package_loaded.values():
                loaded.set()
            self.packages_registered.set()
            self.light_loaded.set()
            self.done.set()

    def _load(self) -> list[api.LoadErrorInfo]:
        # Before any module that may load a C++ runtime (Pillow's).
        try:
            load_system_cpp_runtime()
        except OSError as error:
            logger.error(
                f"Could not load the system C++ runtime (msvcp140.dll): {error}."
                " PyTorch and ONNX Runtime may fail to load."
            )
        log_missing_libraries()
        light, rest = register_packages()
        self.packages_registered.set()
        load_errors: list[api.LoadErrorInfo] = []

        def load(name: str, batch: list[api.NodeModule]) -> None:
            errors = api.registry.load_modules(batch)
            self.errors.setdefault(name, []).extend(errors)
            load_errors.extend(errors)

        start = time.perf_counter()
        logger.info("Loading Nodes...")
        for name, batch in light.items():
            load(name, batch)
        self.light_schemata = frozenset(api.registry.nodes)
        self.light_loaded.set()
        for name in PACKAGES:
            if not rest[name]:
                self.package_loaded[name].set()
        logger.info(
            f"Loaded {len(api.registry.nodes)} nodes in"
            f" {time.perf_counter() - start:.2f} s; loading the other nodes"
        )

        for name in HEAVY_ORDER:
            if rest[name]:
                try:
                    load(name, rest[name])
                finally:
                    self.package_loaded[name].set()
                logger.info(
                    f"Loaded the {name} nodes after {time.perf_counter() - start:.2f} s"
                )
        self.freeze_objects()
        return load_errors

    def freeze_objects(self) -> None:
        """Moves every object the start made (the modules, the node registry, the
        frameworks' state) out of the collector's reach, once: each later full
        collection (collect_failed_run, return_device_memory) then took about 0 ms
        instead of 136-164 ms. Skipped, and never retried, while a run is in flight
        or once a run of a node outside the light set has completed (RunTracker), as
        their objects must stay collectable."""
        with run_tracker.lock:
            reason = run_tracker.freeze_blocker()
            if reason is None:
                gc.collect()
                gc.freeze()
        if reason is None:
            logger.info(f"gc frozen: {gc.get_freeze_count()} objects")
        else:
            logger.info(f"freeze skipped: {reason}")


def register_packages() -> tuple[
    dict[str, list[api.NodeModule]], dict[str, list[api.NodeModule]]
]:
    """Registers the packages and splits each one's node modules (by package id) into
    the light ones, which load first, and the others."""
    for name in PACKAGES:
        importlib.import_module(f"packages.{name}")
    packages = {p.id: p for p in api.registry.packages.values()}
    modules = {
        name: api.registry.node_modules(__file__, packages[name]) for name in PACKAGES
    }
    light = {
        name: [m for m in modules[name] if m.name not in LATE_MODULES]
        for name in LIGHT_PACKAGES
    }
    rest = {
        name: [m for m in modules[name] if m not in light.get(name, [])]
        for name in PACKAGES
    }
    return light, rest


@dataclass(frozen=True)
class IndividualCacheProof:
    token: str
    schema: str
    inputs: tuple[object, ...]
    options: JsonExecutionOptions
    files: tuple[str, ...]
    versions: tuple[str, ...]


class AppContext:
    def __init__(self):
        self.config: Final[ServerConfig] = ServerConfig.parse_argv()
        self.executor: Executor | NativeExecutor | FolderVideosRun | None = None
        # A /run is in its handler: set before its first await (it waits for previews
        # before its executor exists), so a second /run is refused meanwhile.
        self.run_starting = False
        # Stop arrived while that /run waited for previews: it ends without running.
        self.run_stopped_early = False
        # Pause/Resume while a /run waits applies before its first node runs.
        self.run_paused_early = False
        # The last admitted token also rejects a late Pause after that run ended.
        self.last_run_token: str | None = None
        self.pending_pause_token: str | None = None
        self.individual_executors: dict[ExecutionId, Executor | NativeExecutor] = {}
        self.cache: dict[NodeId, NodeOutput] = {}
        self.individual_cache_proofs: dict[NodeId, IndividualCacheProof] = {}
        self.preview_store: Final[PreviewStore] = PreviewStore()
        self.pool: Final[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=POOL_SIZE, initializer=numpy_pool.install
        )

    @cached_property
    def queue(self) -> EventQueue:
        return EventQueue()

    def forget_individual_output(self, node_id: NodeId) -> bool:
        self.individual_cache_proofs.pop(node_id, None)
        return self.cache.pop(node_id, None) is not None

    @cached_property
    def storage_dir(self) -> Path:
        if self.config.storage_dir is not None:
            logger.info(f"Using given storage directory: {self.config.storage_dir}")
            return Path(self.config.storage_dir)

        default_sub_dir = "chaiNNer/backend-storage"

        try:
            # appdirs is likely only installed on dev machines
            from appdirs import user_data_dir

            app_data_dir = Path(user_data_dir(roaming=True)) / default_sub_dir
            logger.info(f"Using app data as storage directory: {app_data_dir}")
            return app_data_dir
        except ImportError:
            pass

        # last resort: use the system's temporary directory
        temp = Path(tempfile.gettempdir()) / default_sub_dir
        logger.info(f"No storage directory given. Using temporary directory: {temp}")
        return Path(temp)

    @staticmethod
    def get(app_instance: Sanic) -> AppContext:
        assert isinstance(app_instance.ctx, AppContext)
        return app_instance.ctx


app = Sanic("chaiNNer_executor", ctx=AppContext(), log_config=LOG_CONFIG)
app.config.REQUEST_TIMEOUT = sys.maxsize
app.config.RESPONSE_TIMEOUT = sys.maxsize
add_cors(app)
# PyTorch's CUDA allocator settings, before any module imports torch (the node modules
# load later); after the app, as its warning goes to the app's log
cuda_allocator.apply()


class ZeroCounter:
    def __init__(self) -> None:
        self.count = 0

    async def wait_zero(self) -> None:
        while self.count != 0:
            await asyncio.sleep(0.01)

    def __enter__(self):
        self.count += 1

    def __exit__(self, _exc_type: object, _exc_value: object, _exc_traceback: object):
        self.count -= 1


run_individual_counter = ZeroCounter()

run_tracker = RunTracker()
node_loading = NodeLoading()


def run_schema_ids(request: Request) -> list[str] | None:
    """The schema ids a /run or /run/individual request runs, None if unreadable."""
    try:
        body = request.json
        if request.path == "/run":
            return [node["schemaId"] for node in body["data"]]
        return [body["schemaId"]]
    except Exception:
        return None


def track_run(
    handler: Callable[[Request], Coroutine[Any, Any, HTTPResponse]],
) -> Callable[[Request], Coroutine[Any, Any, HTTPResponse]]:
    """Counts a /run or /run/individual handler as a run in flight (RunTracker) until it
    ends, also when Sanic cancels it (a dropped request: how the app's Stop ends a /run),
    which skips the response middleware."""

    @functools.wraps(handler)
    async def tracked(request: Request) -> HTTPResponse:
        run_tracker.started()
        try:
            return await handler(request)
        finally:
            schema_ids = run_schema_ids(request)
            run_tracker.answered(
                schema_ids is None
                or any(s not in node_loading.light_schemata for s in schema_ids)
            )

    return tracked


setup_task = None
close_task = None


async def nodes_available():
    """Waits until every node has loaded (or failed to): the node and package lists are
    complete then. Shielded: a request given up while the nodes load (the worker serves
    from its start) must cancel only itself, not the loading every later request waits
    for."""
    if setup_task is not None:
        await asyncio.shield(setup_task)


async def wait_for_nodes(
    schema_ids: Iterable[str], stopped: Callable[[], bool] = lambda: False
) -> None:
    """Waits until the nodes of `schema_ids` are registered, or known not to come: a run
    issued while the worker starts waits for its nodes to load. A node whose package
    failed to load raises ValueError with the package's error; a node no package has is
    left to the caller. Returns early once `stopped()`."""
    while True:
        pending = [
            schema_id
            for schema_id in schema_ids
            if schema_id not in api.registry.nodes
            and not node_loading.settled(schema_id)
        ]
        if not pending or stopped():
            break
        await asyncio.sleep(0.01)
    if stopped():
        return
    for schema_id in schema_ids:
        if schema_id not in api.registry.nodes:
            error = node_loading.load_error(schema_id)
            if error is not None:
                raise ValueError(error)


async def wait_for_background_work(stopped: Callable[[], bool]) -> None:
    """Waits for what previews left running, a model's GPU warm-up: the run would do that
    work first. Returns early once `stopped()`."""
    while background_work.pending() and not stopped():
        await asyncio.sleep(0.01)


access_logger.addFilter(SSEFilter(("/sse",)))


@app.route("/health")
async def health(_request: Request):
    """Simple health check endpoint that doesn't require full setup"""
    return json({"status": "ok"})


@app.route("/nodes/registered")
async def registered_nodes(_request: Request):
    """The schema ids of the nodes registered so far, and whether every node has loaded
    (or failed to). The host reads it while the nodes load (announce_registered_nodes)."""
    # Done first: once done, the list read after it is complete.
    done = node_loading.done.is_set()
    return json({"schemaIds": list(api.registry.nodes), "done": done})


def nodes_payload(complete: bool) -> dict[str, object]:
    """The /nodes answer for the registered nodes: the route's, and the offline editor
    catalog's base (native/tools/build_editor_catalog.py)."""
    node_list = []
    for node, sub in api.registry.nodes.values():
        node_dict = {
            "schemaId": node.schema_id,
            "name": node.name,
            "category": sub.category.id,
            "nodeGroup": sub.id,
            "inputs": [x.to_dict() for x in node.inputs],
            "outputs": [x.to_dict() for x in node.outputs],
            "groupLayout": [
                g.to_dict() if isinstance(g, Group) else g for g in node.group_layout
            ],
            "iteratorInputs": [x.to_dict() for x in node.iterable_inputs],
            "iteratorOutputs": [x.to_dict() for x in node.iterable_outputs],
            "keyInfo": node.key_info.to_dict() if node.key_info else None,
            "suggestions": [x.to_dict() for x in node.suggestions],
            "keywords": node.keywords,
            "description": node.description,
            "seeAlso": node.see_also,
            "icon": node.icon,
            "kind": node.kind,
            "hasSideEffects": node.side_effects,
            "deprecated": node.deprecated,
            "features": node.features,
        }
        node_list.append(node_dict)

    return {
        "nodes": node_list,
        "categories": [x.to_dict() for x in api.registry.categories],
        "categoriesMissingNodes": [],
        "complete": complete,
    }


@app.route("/nodes")
async def nodes(_request: Request):
    """Gets a list of all nodes as well as the node information"""
    await nodes_available()
    logger.debug(api.registry.categories)
    return json(nodes_payload(node_loading.complete()))


class PreviewSessionRetention(TypedDict):
    # A legacy seek may name the previous committed handle-v1 run's owner token.
    # Its own token must be distinct, and the client must use the same document.
    retainPreviewSession: NotRequired[str]


def retains_preview_session(store: PreviewStore, request: object) -> bool:
    if not isinstance(request, dict) or "previewTransport" in request:
        return False
    token = request.get("token")
    owner = request.get("retainPreviewSession")
    return (
        isinstance(token, str)
        and bool(token.strip())
        and isinstance(owner, str)
        and bool(owner.strip())
        and token != owner
        and store.has_sealed_session(owner)
    )


class RunRequest(PreviewSessionRetention):
    data: list[JsonNode]
    options: JsonExecutionOptions
    sendBroadcastData: bool
    # A seek render's: the widths of the views that show its large images, as
    # RunIndividualRequest's (preview_sizes reads it). Absent: every preview.
    previewSizes: NotRequired[object]
    # Optional correlation token: when provided as a non-empty string, every execution
    # event emitted by this /run carries it (TokenEvents). Omitted by older callers.
    token: NotRequired[str]
    # Optional capability negotiation: "handle-v1" alongside a non-empty token opts
    # large-image broadcasts into run-scoped lazy handles served via /preview/image.
    previewTransport: NotRequired[str]
    # Absent for stock callers. Native runs explicitly admit only the source previews
    # in this map (node id to token), and an empty map disables reuse for that run.
    # Request JSON, so individual_cache_for_run checks its shape.
    individualCacheTokens: NotRequired[object]


def source_file_versions(paths: tuple[str, ...]) -> tuple[str, ...] | None:
    versions: list[str] = []
    for path in paths:
        version = file_identity(path)
        if version is None:
            return None
        versions.append(version)
    return tuple(versions)


async def individual_cache_for_run(
    ctx: AppContext, request: RunRequest
) -> dict[NodeId, NodeOutput]:
    if "individualCacheTokens" not in request:
        return ctx.cache.copy()
    allowed = request["individualCacheTokens"]
    if not isinstance(allowed, dict) or not allowed:
        return {}
    candidates: list[tuple[NodeId, NodeOutput, IndividualCacheProof]] = []
    for node in request["data"]:
        node_id = node["id"]
        proof = ctx.individual_cache_proofs.get(node_id)
        output = ctx.cache.get(node_id)
        if (
            proof is None
            or output is None
            or allowed.get(node_id) != proof.token
            or node["schemaId"] != proof.schema
            or request["options"] != proof.options
            or len(node["inputs"]) != len(proof.inputs)
            or any(
                item["type"] != "value" or item["value"] != value
                for item, value in zip(node["inputs"], proof.inputs)
            )
        ):
            continue
        candidates.append((node_id, output, proof))

    def verify() -> set[NodeId]:
        return {
            node_id
            for node_id, _, proof in candidates
            if source_file_versions(proof.files) == proof.versions
        }

    if not candidates:
        return {}
    verified = await asyncio.to_thread(verify)
    # An explicit clear or a newer individual request can replace an entry
    # while its file versions are being checked.
    return {
        node_id: output
        for node_id, output, proof in candidates
        if node_id in verified and ctx.individual_cache_proofs.get(node_id) is proof
    }


@app.route("/run", methods=["POST"])
@track_run
async def run(request: Request):
    """Runs the provided nodes"""
    ctx = AppContext.get(request.app)

    if ctx.executor or ctx.run_starting:
        message = "Cannot run another executor while the first one is still running."
        logger.warning(message)
        return json(already_running_response(message), status=500)
    # No await between the check and this: both /runs could otherwise pass it while
    # the first waits for previews.
    ctx.run_starting = True
    ctx.run_stopped_early = False

    executor_id = ExecutionId("main-executor " + uuid.uuid4().hex)
    run_token: str | None = None
    preview_session: PreviewRunSession | None = None
    run_started = False

    tracer = None
    try:
        retain_session = False
        try:
            if ctx.config.trace:
                logger.info("Starting VizTracer...")
                from viztracer import VizTracer

                tracer = VizTracer()
                tracer.log_async = True
                tracer.start()

            body: object = request.json
            full_data = cast(RunRequest, body)
            retain_session = retains_preview_session(ctx.preview_store, body)
        finally:
            # Even a malformed /run keeps the ordinary release behavior.
            if (
                not retain_session
                and ctx.preview_store.clear_all()
                and not ending_runs()
            ):
                numpy_pool.release()

        raw_token = body.get("token") if isinstance(body, dict) else None
        if isinstance(raw_token, str) and raw_token:
            run_token = raw_token
        # Native control requests and /run use separate connections. Apply the
        # matching early pause before the handler can yield or execute any node.
        ctx.last_run_token = run_token
        ctx.run_paused_early = (
            run_token is not None and ctx.pending_pause_token == run_token
        )
        ctx.pending_pause_token = None
        raw_transport = body.get("previewTransport") if isinstance(body, dict) else None
        if raw_transport == PREVIEW_TRANSPORT_HANDLE_V1 and run_token is not None:
            preview_session = ctx.preview_store.begin_run(run_token)
        # wait until the chain's nodes have loaded and all previews are done
        await wait_for_nodes(
            {node["schemaId"] for node in full_data["data"]},
            lambda: ctx.run_stopped_early,
        )
        await run_individual_counter.wait_zero()
        await wait_for_background_work(lambda: ctx.run_stopped_early)
        parent_cache = (
            {}
            if ctx.run_stopped_early
            else await individual_cache_for_run(ctx, full_data)
        )
        if ctx.run_stopped_early:
            ctx.preview_store.revoke_session(preview_session)
            logger.info("The run was stopped before it started.")
            return json(success_response(), status=200)

        logger.debug(full_data)
        chain = parse_json(full_data["data"])
        optimize(chain)

        # Remove all Generator values from the cache for each new run
        # Otherwise, their state will cause them to resume from where they left off
        schema_data = api.registry.nodes
        for node in chain.nodes.values():
            node_schema = schema_data.get(node.schema_id)
            if node_schema:
                node_data, _ = node_schema
                if node_data.kind == "generator":
                    ctx.forget_individual_output(node.id)
                    parent_cache.pop(node.id, None)

        logger.info("Running new executor...")
        # CHAINNER_C_EXECUTOR: the native run engine or process.Executor (native_executor.py).
        executor_class = NativeExecutor if executor_kind() == "native" else Executor
        run_queue: EventConsumer = (
            ctx.queue
            if run_token is None
            else TokenEvents(ctx.queue, run_token, all_events=True)
        )
        executor = run_executor(
            executor_class,
            id=executor_id,
            chain=chain,
            send_broadcast_data=full_data["sendBroadcastData"],
            options=ExecutionOptions.parse(full_data["options"]),
            loop=app.loop,
            queue=run_queue,
            pool=ctx.pool,
            storage_dir=ctx.storage_dir,
            parent_cache=OutputCache(static_data=parent_cache),
            pool_size=POOL_SIZE,
            preview_sizes=preview_sizes(full_data.get("previewSizes")),
            preview_session=preview_session,
        )
        try:
            native_profile.reset()
            if native_profile.enabled():
                native_profile.start_loop_thread_cpu()
            ctx.executor = executor
            run_started = True
            if ctx.run_paused_early:
                executor.pause()
            await executor.run()
        except Aborted:
            ctx.preview_store.revoke_session(preview_session, keep_stopped=True)
            asyncio.get_running_loop().call_soon(collect_failed_run, ctx)
        except asyncio.CancelledError:
            # An ordinary Stop may close /run before /kill. An opted-in Stop
            # can already have sealed the exact visible preview being fetched.
            ctx.preview_store.revoke_session(preview_session, keep_stopped=True)
            asyncio.get_running_loop().call_soon(collect_failed_run, ctx)
            raise
        finally:
            ctx.preview_store.seal_session(preview_session)
            ctx.executor = None
            # No gc.collect() here: a successful run never collects; collect_failed_run
            # runs one after a failed or stopped run.
            # Before the line, whose "numpy_pool" entry reports the release.
            numpy_pool.release()
            line = native_profile.log_line()
            if line is not None:
                logger.info(line)
            # The RAM pinned through PyTorch (the VRAM offload's, the temporal routes'),
            # given back when a run ends.
            pytorch_utils = sys.modules.get("nodes.impl.pytorch.utils")
            if pytorch_utils is not None:
                pytorch_utils.release_pinned_memory()

        return json(success_response(), status=200)
    except Exception as exception:
        logger.error(exception)
        if (
            isinstance(exception, NodeExecutionError)
            and exception.__cause__ is not None
        ):
            trace = "".join(
                traceback.format_exception(
                    type(exception.__cause__),
                    exception.__cause__,
                    exception.__cause__.__traceback__,
                )
            )
        else:
            trace = traceback.format_exc()
        logger.error(trace)

        error: ExecutionErrorData = {
            "message": "Error running nodes!",
            "source": None,
            "exception": str(exception),
            "exceptionTrace": trace,
        }
        if isinstance(exception, NodeExecutionError):
            error["source"] = {
                "nodeId": exception.node_id,
                "schemaId": exception.node_data.schema_id,
                "inputs": exception.inputs,
            }

        if run_token is not None:
            error["token"] = run_token
        ctx.queue.put({"event": "execution-error", "data": error})
        # After this handler returns, so the error is unreferenced by then.
        asyncio.get_running_loop().call_soon(collect_failed_run, ctx)
        return json(
            error_response("Error running nodes!", exception, trace=trace),
            status=500,
            headers=restart_headers(),
        )
    finally:
        if not run_started:
            ctx.preview_store.revoke_session(preview_session)
        ctx.run_starting = False
        ctx.run_paused_early = False
        if ctx.config.trace and tracer is not None:
            logger.info("Stopping VizTracer...")
            tracer.stop()
            tracer.save(f"../traces/trace_{executor_id}.json")


def collect_failed_run(ctx: AppContext) -> None:
    """Frees what a failed or stopped /run's reference cycles hold, then releases the
    NumPy pool if no /run executes.

    The error's traceback holds the run's frames, and the futures and Lazy results
    that hold the error are reachable from those frames, so the run's inputs (its
    arrays) live until a collection reaches the cycle's oldest generation. A stopped
    /run is collected too: its arrays were measured still held after the next /runs.
    run schedules this with call_soon, so it runs once the handler has returned and
    dropped the exception. A successful run never collects: gc's only other use is
    return_device_memory, outside runs. The tensors the collection frees stay
    reserved by PyTorch, so they go back to the driver too. While a stopped run's node
    still runs (and may queue CUDA work), the release waits for that run's end.
    """
    gc.collect()
    # Not while a /run executes: it releases at its own end. Nor while a stopped run's
    # node still runs (it may still queue CUDA work): once it ended.
    ending = ending_runs()
    if ctx.executor is None and ending:
        release_after_ending(ctx, ending)
    elif ctx.executor is None:
        numpy_pool.release()
        try:
            return_device_memory(collect=False)
        except Exception as error:
            # A broken CUDA context; the host restarts the worker (restart_headers).
            logger.error("Could not return the GPU's memory: %s", error)


def cuda_context_broken() -> bool:
    """Whether a GPU's CUDA context in this process has a sticky error (an illegal
    access, or an out-of-memory error inside a kernel). Every later CUDA call fails in
    it, freeing memory included, so its memory stays taken until the process ends.

    Synchronizing a device inside another thread's CUDA graph capture (an individual run
    beside this one) would end that capture and fail here as if the context were broken:
    while the capture turn is taken the check is skipped, never waited for, and the next
    response checks again."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return False
    try:
        synchronize_used_devices(torch)
    except Exception as error:
        logger.error("The CUDA context of a GPU is broken: %s", error)
        return True
    return False


def synchronize_used_devices(torch: Any) -> None:
    """Wait for the work queued on each GPU this process used; a sticky CUDA error
    raises. Synchronizing a device inside another thread's CUDA graph capture would end
    that capture: while the capture turn is taken nothing is synchronized, and the turn
    is never waited for."""
    if not capture_lock.acquire(blocking=False):
        return
    try:
        for device in range(torch.cuda.device_count()):
            # Only devices this process used: synchronizing another would create a context.
            if torch.cuda.memory_reserved(device) != 0:
                torch.cuda.synchronize(device)
    finally:
        capture_lock.release()


# The releases that wait for stopped runs' nodes (the loop keeps weak references to tasks).
deferred_releases: set[asyncio.Future[None]] = set()


def release_after_ending(ctx: AppContext, ending: list[asyncio.Task[None]]) -> None:
    """collect_failed_run's release, once the stopped runs whose node still ran ended."""

    async def release() -> None:
        await asyncio.wait(ending)
        if ctx.executor is None and not ending_runs():
            numpy_pool.release()
            try:
                return_device_memory(collect=False)
            except Exception as error:
                logger.error("Could not return the GPU's memory: %s", error)

    task = asyncio.ensure_future(release())
    deferred_releases.add(task)
    task.add_done_callback(deferred_releases.discard)


def restart_headers() -> dict[str, str]:
    """The headers that ask the host to restart this worker when its CUDA context is
    broken; none otherwise, and none checked while a stopped run's node still runs
    (its CUDA work would stall the loop's synchronize; its run's end collects)."""
    if ending_runs():
        return {}
    return {RESTART_WORKER_HEADER: "1"} if cuda_context_broken() else {}


class RunIndividualRequest(PreviewSessionRetention):
    id: NodeId
    inputs: list[object]
    schemaId: str
    options: JsonExecutionOptions
    # A seek preview's request: its run's node-broadcast and node-finish events carry it,
    # and the reply, sent once the broadcasts are queued, says whether a broadcast came.
    token: NotRequired[str]
    # A seek preview's request: the widths of the views that show the node's large
    # images; its broadcast has only their previews (LargeImageOutput.get_broadcast_data's
    # sizes). Absent or empty: every preview; preview_sizes reads it, whatever it holds.
    previewSizes: NotRequired[object]
    verifyCacheFiles: NotRequired[bool]


async def individual_cache_proof(
    request: RunIndividualRequest, schema: NodeData
) -> IndividualCacheProof | None:
    token = request.get("token")
    if (
        request.get("verifyCacheFiles") is not True
        or not isinstance(token, str)
        or not token
    ):
        return None
    values = tuple(request["inputs"])
    if len(values) != len(schema.inputs):
        return None
    files: list[str] = []
    for input_, value in zip(schema.inputs, values):
        if input_.kind == "directory" and value:
            return None
        if input_.kind != "file" or value is None:
            continue
        if not isinstance(value, str) or not value:
            return None
        files.append(value)
    if not files:
        return None
    paths = tuple(files)
    versions = await asyncio.to_thread(source_file_versions, paths)
    if versions is None:
        return None
    return IndividualCacheProof(
        token, schema.schema_id, values, request["options"], paths, versions
    )


# The widest view a previewSizes entry names: wider ones get the largest tier all the same.
PREVIEW_SIZE_LIMIT = 65536


def preview_sizes(field: object) -> list[int]:
    """A request's previewSizes as the executors take them: its finite numbers above 0, in
    whole px (rounded up, so the tier made is at least as wide) and at most
    PREVIEW_SIZE_LIMIT. Anything else is left out, and a field that is no list, or keeps
    no entry, makes every preview: a malformed field never fails the run."""
    if not isinstance(field, list):
        return []
    return [
        min(math.ceil(size), PREVIEW_SIZE_LIMIT)
        for size in field
        if isinstance(size, (int, float))
        and not isinstance(size, bool)
        and math.isfinite(size)
        and size > 0
    ]


@dataclass
class TokenEvents(EventConsumer):
    """A run's events with its request's token attached. By default (/run/individual)
    only node-broadcast and node-finish carry it and `broadcast` tracks whether a
    node-broadcast came; with `all_events=True` (optional full /run token correlation)
    every execution event whose payload is a dict carries it."""

    queue: EventConsumer
    token: str
    broadcast: bool = False
    all_events: bool = False

    def put(self, event: Event) -> None:
        kind = event["event"]
        if kind == "node-broadcast":
            self.broadcast = True
        if kind in ("node-broadcast", "node-finish") or (
            self.all_events and isinstance(event["data"], dict)
        ):
            data: dict[str, object] = {
                **cast("dict[str, object]", event["data"]),
                "token": self.token,
            }
            event = cast(Event, {"event": kind, "data": data})
        self.queue.put(event)


@app.route("/run/individual", methods=["POST"])
@track_run
async def run_individual(request: Request):
    """Runs a single node"""
    ctx = AppContext.get(request.app)
    start = time.perf_counter()
    node_id: NodeId | None = None
    arrival: int | None = None
    try:
        full_data: RunIndividualRequest = request.json
        logger.debug(full_data)

        node_id = full_data["id"]
        ctx.forget_individual_output(node_id)
        if not retains_preview_session(ctx.preview_store, full_data):
            ctx.preview_store.release_node(node_id)
        arrival = next(individual_arrivals)
        latest_individual_arrival[node_id] = arrival
        # Counted from before the wait for its node: a /run waits for every preview,
        # also one still waiting for its node to load.
        with run_individual_counter:
            await wait_for_nodes([full_data["schemaId"]])
            if latest_individual_arrival.get(node_id) != arrival:
                # A newer preview of this node arrived while this one waited for its node
                # to load (an input changed): the waiters resume in no particular order,
                # and only the newest may run, else it could be killed by this one and
                # this one's output cached.
                return json({"success": True, "data": None})
            schema_data = api.registry.nodes.get(full_data["schemaId"])

            if schema_data is None:
                raise ValueError(
                    f"Invalid node {full_data['schemaId']} attempted to run individually"
                )

            node_data, _ = schema_data
            if node_data.kind == "generator":
                node = GeneratorNode(node_id, full_data["schemaId"])
            elif node_data.kind == "regularNode":
                node = FunctionNode(node_id, full_data["schemaId"])
            else:
                raise ValueError(
                    f"Invalid node kind {node_data.kind} attempted to run individually"
                )
            cache_proof = (
                await individual_cache_proof(full_data, node_data)
                if isinstance(node, FunctionNode)
                else None
            )
            if latest_individual_arrival.get(node_id) != arrival:
                return json({"success": True, "data": None})
            if node_data.node_context:
                # Scope cache registrations to the actual body, which may outlive
                # this handler after Stop. A cleared body's late use cannot retain
                # resources or release a newer same-ID preview's registration.
                preview = tensorrt_cache.Preview(node_id)
                node.data = replace(
                    node_data, run=functools.partial(preview.run, node_data.run)
                )
            chain = Chain()
            chain.add_node(node)

            for index, i in enumerate(full_data["inputs"]):
                chain.inputs.set(node_id, node.data.inputs[index].id, i)

            # only yield certain types of events
            queue = EventConsumer.filter(ctx.queue, EventConsumer.INDIVIDUAL_RUN_EVENTS)
            token = full_data.get("token")
            token_events = None if token is None else TokenEvents(queue, token)
            if token_events is not None:
                queue = token_events

            execution_id = ExecutionId("individual-executor " + node_id)
            executor_class = NativeExecutor if executor_kind() == "native" else Executor
            executor = executor_class(
                id=execution_id,
                chain=chain,
                send_broadcast_data=True,
                options=ExecutionOptions.parse(full_data["options"]),
                loop=app.loop,
                queue=queue,
                storage_dir=ctx.storage_dir,
                pool=ctx.pool,
                pool_size=POOL_SIZE,
                preview_sizes=preview_sizes(full_data.get("previewSizes")),
            )

            try:
                if execution_id in ctx.individual_executors:
                    # kill the previous executor (if any)
                    old_executor = ctx.individual_executors[execution_id]
                    old_executor.kill()

                ctx.individual_executors[execution_id] = executor
                if isinstance(node, GeneratorNode):
                    output = await executor.process_generator_node(node)
                else:
                    output = await executor.process_regular_node(node)
                if (
                    not isinstance(node, GeneratorNode)
                    and latest_individual_arrival.get(node_id) == arrival
                ):
                    ctx.cache[node_id] = output
                    if cache_proof is not None:
                        ctx.individual_cache_proofs[node_id] = cache_proof
            except Aborted:
                pass
            finally:
                if ctx.individual_executors.get(execution_id, None) == executor:
                    ctx.individual_executors.pop(execution_id, None)
                # The NumPy pool is released once the broadcasts are sent. The
                # response waits for that only with a token (a seek preview's).
                release = asyncio.create_task(release_after_broadcasts(ctx, executor))
                individual_releases.add(release)
                release.add_done_callback(individual_releases.discard)
            if token_events is not None:
                # The reply of a seek preview says whether its broadcast came. A
                # cancelled handler (its client gone) leaves the shared release to
                # finish: it closes the run's engine and releases the pool.
                await asyncio.shield(release)

        # From the request's arrival, a wait for the node to load included: the time
        # from a launch to a startup chain's first preview reads from the log.
        logger.info(
            f"Individual run of {full_data['schemaId']} finished in"
            f" {(time.perf_counter() - start) * 1000:.0f} ms"
        )
        return json(
            {
                "success": True,
                "data": None
                if token_events is None
                else {"broadcast": token_events.broadcast},
            }
        )
    except Exception as exception:
        logger.error(exception, exc_info=True)
        return json({"success": False, "error": str(exception)})
    finally:
        if node_id is not None and latest_individual_arrival.get(node_id) == arrival:
            latest_individual_arrival.pop(node_id, None)


# The deferred NumPy pool releases of /run/individual, held until they finish.
individual_releases: set[asyncio.Task[None]] = set()
# The newest preview owns its node's cache entry until completion; clearing the node
# revokes that ownership, including while a preview waits for its node to load.
individual_arrivals = itertools.count()
latest_individual_arrival: dict[NodeId, int] = {}


async def release_after_broadcasts(
    ctx: AppContext, executor: Executor | NativeExecutor
) -> None:
    """Releases the NumPy pool once an individual run's broadcasts are sent.

    The broadcasts free their temporaries when they finish; a release before that
    would leave them idle until the next release point.
    """
    try:
        try:
            await executor.flush_broadcasts()
        finally:
            # Not while a /run executes: it releases at its own end.
            if ctx.executor is None:
                numpy_pool.release()
    except Exception:
        logger.exception(
            "Error sending an individual run's broadcasts or releasing the NumPy pool"
        )


def return_device_memory(collect: bool = True) -> None:
    """Hand GPU memory that released node resources freed back to the driver.

    PyTorch keeps freed blocks reserved for reuse, so the memory stays occupied in the OS
    until emptied. Never imports torch: without a loaded, initialized CUDA there is
    nothing to return. collect=False for a caller that has just collected.
    """
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        if collect:
            gc.collect()
        # A closed TensorRT engine's weights go back to the driver only once the device
        # synchronizes: the Kandinsky BF16 engine (RTX 5090, TensorRT 11.4) kept 7.7 GB
        # through empty_cache until then. Before empty_cache, which the check of the
        # devices used reads.
        synchronize_used_devices(torch)
        torch.cuda.empty_cache()


# Seconds after the last /clear-cache/individual of a burst before the one return.
DEVICE_MEMORY_RETURN_DELAY = 0.05
# The pending return of a burst, None when none is pending.
device_memory_return: asyncio.TimerHandle | None = None


def return_device_memory_after_burst(ctx: AppContext) -> None:
    """Runs return_device_memory once, DEVICE_MEMORY_RETURN_DELAY seconds after the
    last of a burst of node clears.

    Deleting N nodes sends N /clear-cache/individual requests, and each return is a
    full collection (tens of ms with a loaded chain) on this loop; a new request
    replaces the pending return, so the burst ends with one.
    """
    global device_memory_return
    if device_memory_return is not None:
        device_memory_return.cancel()

    def run() -> None:
        global device_memory_return
        device_memory_return = None
        # Not while a /run executes: it releases at its own end. Nor while a stopped
        # run's node still runs: the release waits for its GPU work (2.1 s of a stalled
        # loop in a VRAM overflow), and release_after_ending returns the memory after it.
        if ctx.executor is None and not ending_runs():
            return_device_memory()

    device_memory_return = asyncio.get_running_loop().call_later(
        DEVICE_MEMORY_RETURN_DELAY, run
    )


@app.route("/clear-cache/individual", methods=["POST"])
async def clear_cache_individual(request: Request):
    ctx = AppContext.get(request.app)
    try:
        full_data = request.json
        # TensorRT and VOSR engines, sessions and models outlive runs (every
        # SharedCache); a session in use is freed when its run returns it.
        latest_individual_arrival.pop(full_data["id"], None)
        execution_id = ExecutionId("individual-executor " + full_data["id"])
        individual = ctx.individual_executors.get(execution_id)
        if individual is not None:
            individual.kill()
        tensorrt_cache.release_node(full_data["id"])
        # A Load Video node's Preview reader holds its file open; the app never clears a
        # node per seek, so seeking keeps its reader. Without the video module loaded no
        # reader exists. A reader that fails to close stops nothing below; its error is
        # the answer once the node is cleared.
        close_error: Exception | None = None
        video = sys.modules.get("nodes.impl.video")
        if video is not None:
            try:
                video.close_preview(full_data["id"])
            except Exception as error:
                close_error = error
        return_device_memory_after_burst(ctx)
        released_previews = ctx.preview_store.release_node(full_data["id"])
        removed_cache = ctx.forget_individual_output(full_data["id"])
        if (
            (removed_cache or released_previews)
            and ctx.executor is None
            and not ending_runs()
        ):
            numpy_pool.release()
        if close_error is not None:
            raise close_error
        return json({"success": True, "data": None})
    except Exception as exception:
        logger.error(exception, exc_info=True)
        return json({"success": False, "error": str(exception)})


def run_control_token(request: Request) -> str | None:
    # A request without a token controls the current executor.
    if not request.body:
        return None
    body = request.json
    if isinstance(body, dict) and "token" not in body:
        return None
    token = body.get("token") if isinstance(body, dict) else None
    if not isinstance(token, str) or not token:
        raise BadRequest("Expected a non-empty run token.")
    return token


@app.route("/pause", methods=["POST"])
async def pause(request: Request):
    """Pauses the current execution"""
    ctx = AppContext.get(request.app)

    logger.info("Attempting to pause executor...")

    token = run_control_token(request)
    if token is not None:
        if ctx.run_starting:
            if token != ctx.last_run_token or ctx.run_stopped_early:
                return json(no_executor_response(), status=400)
        elif token != ctx.last_run_token:
            ctx.pending_pause_token = token
            logger.info("Queued pause for the incoming run.")
            return json(success_response(), status=200)

    if not ctx.executor:
        if ctx.run_starting and not ctx.run_stopped_early:
            ctx.run_paused_early = True
            return json(success_response(), status=200)
        logger.warning("No executor to pause.")
        return json(no_executor_response(), status=400)

    try:
        ctx.executor.pause()
        logger.info("Paused executor.")
        return json(success_response(), status=200)
    except Exception as exception:
        logger.error(exception, exc_info=True)
        return json(error_response("Error pausing execution!", exception), status=500)


@app.route("/resume", methods=["POST"])
async def resume(request: Request):
    """Resumes the current execution"""
    ctx = AppContext.get(request.app)

    logger.info("Attempting to resume executor...")

    token = run_control_token(request)
    if token is not None:
        if not ctx.run_starting:
            if token != ctx.pending_pause_token:
                return json(no_executor_response(), status=400)
            ctx.pending_pause_token = None
            return json(success_response(), status=200)
        if token != ctx.last_run_token or ctx.run_stopped_early:
            return json(no_executor_response(), status=400)

    if not ctx.executor:
        if ctx.run_starting and not ctx.run_stopped_early:
            ctx.run_paused_early = False
            return json(success_response(), status=200)
        logger.warning("No executor to resume.")
        return json(no_executor_response(), status=400)

    try:
        ctx.executor.resume()
        logger.info("Resumed executor.")
        return json(success_response(), status=200)
    except Exception as exception:
        logger.error(exception, exc_info=True)
        return json(error_response("Error resuming execution!", exception), status=500)


@app.route("/kill", methods=["POST"])
async def kill(request: Request):
    """Kills the current execution"""
    ctx = AppContext.get(request.app)

    retained = None
    body = (
        request.json
        if request.body and request.content_type == "application/json"
        else None
    )
    if isinstance(body, dict) and "retainPreviewHandle" in body:
        token = run_control_token(request)
        handle = body["retainPreviewHandle"]
        if token is None or not _is_valid_preview_handle(handle):
            raise BadRequest("Expected the run token and its preview handle.")
        if token != ctx.last_run_token:
            return json(no_executor_response(), status=400)
        assert isinstance(handle, str)
        retained = ctx.preview_store.retain_stopped_handle(token, handle)
        if retained is not None:
            # The editor releases on receipt. Bound the lifetime if its fetch
            # never completes or the client disconnects (its receive timeout is 15 s).
            def expire_preview() -> None:
                if (
                    ctx.preview_store.revoke_session(retained)
                    and ctx.executor is None
                    and not ending_runs()
                ):
                    numpy_pool.release()

            asyncio.get_running_loop().call_later(15, expire_preview)

    logger.info("Attempting to kill executor...")
    ctx.pending_pause_token = None
    # Seal/clear before signalling the executor so late broadcasts cannot register.
    cleared_previews = retained is None and ctx.preview_store.clear_all()
    # Stopped runs whose node still runs (the native engine's): this Stop, a second one,
    # waits for them as Stop waited before, so a node that never returns exceeds the
    # host's /kill timeout and the host restarts the worker. A single Stop stays prompt.
    ending = ending_runs()

    async def after_ending() -> None:
        if ending:
            logger.info("Waiting for a stopped run's node to finish...")
            await asyncio.wait(ending)

    if not ctx.executor:
        if ctx.run_starting:
            # A /run waiting for previews: it ends there instead of starting.
            ctx.run_stopped_early = True
            logger.info("Stopped a run that waited for previews.")
            await after_ending()
            if cleared_previews and not ending_runs():
                numpy_pool.release()
            return json(success_response(), status=200)
        if ending:
            await after_ending()
            if cleared_previews and not ending_runs():
                numpy_pool.release()
            logger.info("Killed executor.")
            return json(success_response(), status=200, headers=restart_headers())
        if cleared_previews:
            numpy_pool.release()
        logger.warning("No executor to kill.")
        return json(no_executor_response(), status=400)

    try:
        ctx.executor.kill()
        while ctx.executor:
            await asyncio.sleep(0.0001)
        await after_ending()
        logger.info("Killed executor.")
        return json(success_response(), status=200, headers=restart_headers())
    except Exception as exception:
        logger.error(exception, exc_info=True)
        return json(error_response("Error killing execution!", exception), status=500)


def _is_valid_preview_handle(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 32
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@app.route("/preview/image", methods=["POST"])
async def preview_image(request: Request):
    """Lazily renders one legal tier of a retained run-scoped output handle."""
    ctx = AppContext.get(request.app)
    try:
        body = request.json
    except Exception:
        return json({"type": "error", "message": "Invalid JSON body."}, status=400)
    if not isinstance(body, dict):
        return json(
            {"type": "error", "message": "Request body must be a JSON object."},
            status=400,
        )

    token = body.get("token")
    handle = body.get("handle")
    width = body.get("width")
    height = body.get("height")

    if not isinstance(token, str) or not token:
        return json(
            {"type": "error", "message": "Field 'token' must be a non-empty string."},
            status=400,
        )
    if not _is_valid_preview_handle(handle):
        return json(
            {
                "type": "error",
                "message": "Field 'handle' must be a 32-character lowercase hex string.",
            },
            status=400,
        )
    if not _is_int(width) or not _is_int(height):
        return json(
            {
                "type": "error",
                "message": "Fields 'width' and 'height' must be integers.",
            },
            status=400,
        )
    assert isinstance(handle, str)
    assert isinstance(width, int) and isinstance(height, int)
    if width <= 0 or height <= 0:
        return json(
            {
                "type": "error",
                "message": "Fields 'width' and 'height' must be positive integers.",
            },
            status=422,
        )

    try:
        result = await ctx.preview_store.render_image(token, handle, width, height)
    except Exception as exception:
        logger.error("Failed to render preview image: %s", exception, exc_info=True)
        return json(
            {"type": "error", "message": "Failed to render preview image."},
            status=500,
        )

    if result.status == 200:
        return raw(
            result.body,
            status=200,
            content_type=result.content_type,
            headers={"Cache-Control": "no-store"},
        )
    headers = {"Retry-After": "1"} if result.status == 503 else None
    return json(
        {"type": "error", "message": result.error or "Preview unavailable."},
        status=result.status,
        headers=headers,
    )


@app.route("/preview/release", methods=["POST"])
async def preview_release(request: Request):
    """Releases retained preview handles only for the matching run token."""
    ctx = AppContext.get(request.app)
    try:
        body = request.json
    except Exception:
        return json({"type": "error", "message": "Invalid JSON body."}, status=400)
    if not isinstance(body, dict):
        return json(
            {"type": "error", "message": "Request body must be a JSON object."},
            status=400,
        )

    token = body.get("token")
    if not isinstance(token, str) or not token:
        return json(
            {"type": "error", "message": "Field 'token' must be a non-empty string."},
            status=400,
        )

    released = ctx.preview_store.release_token(token)
    if released and ctx.executor is None and not ending_runs():
        numpy_pool.release()
    return json({"type": "success", "released": released}, status=200)


@app.route("/status")
async def status(_request: Request):
    ctx = AppContext.get(app)

    executor_status: str
    if ctx.executor:
        e = ctx.executor
        if e.progress.aborted:
            executor_status = "killing"
        elif e.progress.paused:
            executor_status = "paused"
        else:
            executor_status = "running"
    elif ctx.run_starting:
        if ctx.run_stopped_early:
            executor_status = "killing"
        elif ctx.run_paused_early:
            executor_status = "paused"
        else:
            executor_status = "running"
    else:
        executor_status = "ready"

    return json({"executor": executor_status})


@app.route("/packages", methods=["GET"])
async def get_packages(request: Request):
    # The host reads only the dependencies, which the packages register before their
    # nodes load; some node modules add settings.
    if request.args.get("waitForNodes", "true") == "true":
        await nodes_available()
    else:
        while not node_loading.packages_registered.is_set():
            await asyncio.sleep(0.01)

    hide_internal = request.args.get("hideInternal", "true") == "true"

    packages = []
    for package in api.registry.packages.values():
        if package.name == "chaiNNer_standard" and hide_internal:
            # The editor gets the standard package for its settings (the Result Cache)
            # alone: without its built-in dependencies, as the dependency manager lists
            # only a package with dependencies.
            packages.append({**package.to_dict(), "dependencies": []})
            continue

        packages.append(package.to_dict())

    return json(packages)


@app.route("/features")
async def get_features(_request: Request):
    await nodes_available()

    features: list[tuple[api.Feature, api.Package]] = []
    for package in api.registry.packages.values():
        for feature in package.features:
            features.append((feature, package))

    # check all features in parallel
    async def check(feature: api.Feature) -> api.FeatureState | None:
        if feature.behavior is None:
            # no behavior assigned
            return None

        try:
            return await feature.behavior.check()
        except Exception as e:
            return api.FeatureState.disabled(str(e))

    # because good API design just isn't pythonic, asyncio.gather will return List[Any].
    results: list[api.FeatureState | None] = await asyncio.gather(
        *[check(f) for f, _ in features]
    )

    features_json = []
    for (feature, package), state in zip(features, results):
        if state is None:
            continue

        features_json.append(
            {
                "packageId": package.id,
                "featureId": feature.id,
                "enabled": state.is_enabled,
                "details": state.details,
            }
        )

    return json(features_json)


@app.get("/sse")
async def sse(request: Request):
    ctx = AppContext.get(request.app)
    headers = {"Cache-Control": "no-cache"}
    response = await request.respond(headers=headers, content_type="text/event-stream")
    if response is None:
        return

    try:
        # Sanic sends the headers with the first body write, even on an idle stream.
        await response.send(": connected\n\n")
        while True:
            message = await ctx.queue.get()
            await response.send(event_text(message))
    except CLIENT_GONE:
        return


def log_load_errors(load_errors: list[api.LoadErrorInfo]) -> None:
    if len(load_errors) > 0:
        import_errors: list[api.LoadErrorInfo] = []
        for e in load_errors:
            if not isinstance(e.error, ModuleNotFoundError):
                logger.warning(
                    f"Failed to load {e.module} ({e.file}):", exc_info=e.error
                )
            else:
                import_errors.append(e)

        if len(import_errors) > 0:
            logger.warning(f"Failed to import {len(import_errors)} modules:")

            by_error: dict[str, list[api.LoadErrorInfo]] = {}
            for e in import_errors:
                key = str(e.error)
                if key not in by_error:
                    by_error[key] = []
                by_error[key].append(e)

            for error in sorted(by_error.keys()):
                modules = [e.module for e in by_error[error]]
                if len(modules) == 1:
                    logger.warning(f"{error}  ->  {modules[0]}")
                else:
                    count = len(modules)
                    if count > 3:
                        modules = [*modules[:2], f"and {count - 2} more ..."]
                    l = "\n".join("  ->  " + m for m in modules)
                    logger.warning(f"{error}  ->  {count} modules ...\n{l}")


async def import_packages(ctx: AppContext):
    """Loads every package's nodes in a thread of its own, so the worker serves from its
    start: runs of the nodes that have loaded go ahead, the others wait for theirs
    (wait_for_nodes)."""
    await asyncio.to_thread(node_loading.load, ctx.config, ctx.storage_dir)


async def setup(sanic_app: Sanic):
    await import_packages(AppContext.get(sanic_app))
    logger.info(native.isa_line())


exit_code = 0


async def close_server(sanic_app: Sanic):
    global exit_code

    try:
        await nodes_available()
    except Exception as ex:
        logger.error(f"Error waiting for server to start: {ex}", exc_info=True)
        exit_code = 1

    # Sanic 25 serves only after the after_server_start listeners return, and loses
    # a stop requested before that. Setup can finish first.
    while not sanic_app.state.is_running:
        await asyncio.sleep(0.01)

    # now we can close the server
    logger.info("Closing server...")
    sanic_app.stop()


@app.after_server_start
async def after_server_start(sanic_app: Sanic):
    global setup_task, close_task
    ctx = AppContext.get(sanic_app)
    loop = asyncio.get_running_loop()

    # start the setup task
    setup_task = loop.create_task(setup(sanic_app))

    # start task to close the server
    if ctx.config.close_after_start:
        close_task = loop.create_task(close_server(sanic_app))


@app.after_server_stop
async def after_server_stop(sanic_app: Sanic):
    AppContext.get(sanic_app).preview_store.close()
    # Load Video's Preview keeps each node's video open between its runs, so stepping
    # through frames needs no new seek; the readers close here. Never imports the video
    # module: without Load Video's node module loaded, no reader was opened.
    video = sys.modules.get("nodes.impl.video")
    if video is not None:
        video.close_previews()


def exit_with_host(pid: int) -> None:
    """Ends this worker once its host process has ended.

    A host that is killed or crashes stops nothing (the app kills the host when its
    /shutdown takes over 10 s), so the worker kept running with its GPU memory, DLLs
    and port.
    """
    try:
        psutil.Process(pid).wait()
    except psutil.NoSuchProcess:
        pass
    logger.warning(f"The host process {pid} ended; the worker exits.")
    os._exit(1)


def main():
    ctx = AppContext.get(app)
    config = ctx.config
    if config.host_pid is not None:
        threading.Thread(
            target=exit_with_host,
            args=(config.host_pid,),
            daemon=True,
            name="host watch",
        ).start()
    # numba (PyMatting's cache=True kernels) otherwise writes its cache beside the
    # runtime's site-packages. numba reads the variable when it is first imported, and
    # the node modules that import it load in setup's thread, after this.
    os.environ["NUMBA_CACHE_DIR"] = str(ctx.storage_dir / "numba-cache")
    # The VapourSynth package keeps its function catalog, user functions and overlays
    # there; it reads the variable when its node modules load, in setup.
    os.environ["CHAINNER_VS_DIR"] = str(ctx.storage_dir / "vapoursynth")
    # Temporary files go to a folder of this worker's own; the folders of workers that
    # ended without removing theirs are removed.
    use_process_temp_folder(ctx.storage_dir)
    # Before the event loop exists: its tasks copy this thread's context.
    numpy_pool.install()
    app.run(port=config.port, single_process=True)
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
