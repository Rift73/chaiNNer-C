"""Run-scoped lazy preview store for immutable graph outputs (handle-v1).

When a full /run opts into `"previewTransport": "handle-v1"` with a non-empty
correlation token, LargeImageOutput broadcasts register immutable float32 image
outputs here instead of eagerly resizing and base64-encoding every tier onto SSE.

Two orthogonal budgets (logical/committed accounting, not exact process RSS):
1. Source backing pool (`PREVIEW_RETAINED_BUDGET_BYTES = 384 MiB`, max 256 handles):
   Every live source reference held by the preview service (retained handles,
   active encode jobs even after eviction or run revocation, pending drops
   awaiting outside-lock destruction, and in-progress staging copies) is charged
   in one shared lease ledger (`union_bytes(leases) + staging_bytes <= 384 MiB`).
   Direct zero-copy retention is used only for read-only native float32 ndarrays
   rooted in an owning read-only ndarray, `bytes`, or proven engine-owned pooled
   `ImageStorage` (`_chainner_graph.engine_image_backing`), billing actual live
   committed capacity from `numpy_pool` (which may reuse blocks up to 2x requested
   size) while keeping view bounds strictly within logical storage size. Opaque/
   borrowed/writable/oversized-parent arrays reserve exact staging bytes first and
   allocate one off-pool immutable `bytes` copy (`tobytes(order="C")` + read-only
   `frombuffer(...).reshape(shape)`). When active pins leave too little source
   budget, registration returns `previewUnavailable` immediately without stalling.
2. Encode work budget (`PREVIEW_INFLIGHT_BUDGET_BYTES = 256 MiB`, max 2 active
   jobs, max 32 queued waiters returning HTTP 503 when full):
   Meters estimated Python-side working memory for admitted encodes, strictly
   enforced even when `active_encodes == 0`. Unaffordable tiers return HTTP 422
   while preserving affordable lower tiers. Allocator/object metadata, idle
   `numpy_pool` warm retention, native codec/resampler C scratch buffers, and
   finished HTTP response bodies awaiting socket flush are separate/unmeasured.
"""

from __future__ import annotations

import asyncio
import importlib
import itertools
import secrets
import sys
import threading
import traceback
from collections import OrderedDict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np
from sanic.log import logger

from api import NodeId, OutputId
from nodes.impl import numpy_pool
from nodes.utils.utils import get_h_w_c

if TYPE_CHECKING:
    from nodes.properties.outputs.numpy_outputs import PreviewTierSpec

PREVIEW_TRANSPORT_HANDLE_V1: Final = "handle-v1"

PREVIEW_RETAINED_BUDGET_BYTES: Final = 384 * 1024 * 1024
PREVIEW_MAX_HANDLES: Final = 256

PREVIEW_MAX_ACTIVE_ENCODES: Final = 2
PREVIEW_MAX_WAITING_ENCODES: Final = 32
PREVIEW_INFLIGHT_BUDGET_BYTES: Final = 256 * 1024 * 1024

_MIB: Final = 1024 * 1024
_Span = tuple[int, int]


def _numpy_outputs() -> ModuleType:
    """Load numpy_outputs lazily so server.py calls image_limits.apply() before cv2."""
    module = sys.modules.get("nodes.properties.outputs.numpy_outputs")
    if module is None:
        module = importlib.import_module("nodes.properties.outputs.numpy_outputs")
    return module


def _native_graph_attr(name: str) -> Callable[..., Any] | None:
    try:
        from nodes.impl.native_graph import graph

        return getattr(graph(), name, None)
    except Exception:
        return None


def _engine_image_backing(arr: np.ndarray) -> _Span | None:
    """Query `(root_lo, root_lo + billed_bytes)` for engine-owned pooled storage."""
    query = _native_graph_attr("engine_image_backing")
    if not callable(query):
        return None
    result = query(arr)
    if result is None:
        return None
    root_addr, billed_bytes = result
    if billed_bytes <= 0:
        return None
    lo = int(root_addr)
    return (lo, lo + int(billed_bytes))


def _numpy_pool_array_capacity(root_arr: np.ndarray) -> int:
    """Committed live pool capacity for an owning ndarray, or 0 if untracked/older pyd."""
    query = _native_graph_attr("numpy_pool_array_capacity")
    if not callable(query):
        return 0
    return int(query(root_arr))


def _array_byte_bounds(arr: np.ndarray) -> _Span:
    """Half-open [low, high) virtual address bounds of a NumPy array's elements."""
    low = int(arr.ctypes.data)
    if arr.size == 0:
        return (low, low)
    high = low
    for dim, stride in zip(arr.shape, arr.strides):
        step = (dim - 1) * stride
        if step < 0:
            low += step
        else:
            high += step
    return (low, high + arr.itemsize)


def _inspect_immutable_backing(arr: np.ndarray) -> _Span | None:
    """Return trusted committed backing `(lo, hi)` for zero-copy retention, else None."""
    if type(arr) is not np.ndarray or arr.flags.writeable or arr.size == 0:
        return None

    arr_lo, arr_hi = _array_byte_bounds(arr)
    current: object = arr
    seen: set[int] = set()
    while True:
        obj_id = id(current)
        if obj_id in seen:
            return None
        seen.add(obj_id)

        if isinstance(current, np.ndarray):
            if (
                type(current) is not np.ndarray
                or current.flags.writeable
                or current.dtype.hasobject
            ):
                return None
            if current.base is None:
                if not current.flags.owndata:
                    return None
                root_lo, root_hi = _array_byte_bounds(current)
                if arr_lo < root_lo or arr_hi > root_hi:
                    return None
                data_addr = int(current.ctypes.data)
                pooled_cap = _numpy_pool_array_capacity(current)
                span_lo = min(root_lo, data_addr) if pooled_cap > 0 else root_lo
                span_hi = max(
                    root_hi,
                    root_lo + int(current.nbytes),
                    data_addr + pooled_cap if pooled_cap > 0 else root_hi,
                )
                return (span_lo, span_hi)
            current = cast(object, current.base)
        elif isinstance(current, bytes):
            if len(current) == 0:
                return None
            root_lo, root_hi = _array_byte_bounds(
                np.frombuffer(current, dtype=np.uint8)
            )
            logical_hi = max(root_hi, root_lo + len(current))
            if arr_lo < root_lo or arr_hi > logical_hi:
                return None
            return (root_lo, logical_hi)
        elif isinstance(current, memoryview):
            owner = cast(object, current.obj)
            if not current.readonly or owner is None:
                return None
            current = owner
        else:
            return _engine_image_backing(arr)


def _union_bytes(intervals: Iterable[_Span]) -> int:
    """Exact total bytes covered by the union of half-open [lo, hi) address spans."""
    spans = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not spans:
        return 0
    total = 0
    cur_lo, cur_hi = spans[0]
    for lo, hi in spans[1:]:
        if lo <= cur_hi:
            cur_hi = max(cur_hi, hi)
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    return total + (cur_hi - cur_lo)


def _estimate_encode_bytes(
    src_h: int,
    src_w: int,
    channels: int,
    dst_h: int,
    dst_w: int,
    *,
    contiguous: bool = True,
    shapes_fn: Callable[[int, int], list[tuple[int, int]]] | None = None,
) -> int:
    """Analytical estimate of peak Python-side working bytes for one tier encode."""
    encode_bytes = 2 * dst_h * dst_w * channels
    if (src_h, src_w) == (dst_h, dst_w):
        return encode_bytes + (0 if contiguous else src_h * src_w * channels * 4)

    get_shapes = shapes_fn or _numpy_outputs().preview_shapes
    peak_resize = 0
    cur_h, cur_w, cur_contiguous = src_h, src_w, contiguous
    for step_h, step_w in get_shapes(src_h, src_w):
        if (cur_h, cur_w) != (step_h, step_w):
            step_bytes = step_h * step_w * channels * 4
            if channels == 4 or not cur_contiguous:
                step_bytes += cur_h * cur_w * channels * 4
            peak_resize = max(peak_resize, step_bytes)
            cur_h, cur_w, cur_contiguous = step_h, step_w, True
        if (step_h, step_w) == (dst_h, dst_w):
            break
    return max(peak_resize, encode_bytes) + dst_h * dst_w * channels


def _clear_exception_frames(exc: BaseException) -> None:
    """Clear frame locals on chained exceptions so tracebacks cannot pin arrays."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        tb = cur.__traceback__
        if tb is not None:
            traceback.clear_frames(tb)
            cur.__traceback__ = None
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
            cur.__cause__ = None
        if cur.__context__ is not None:
            stack.append(cur.__context__)
            cur.__context__ = None


def _resolve_future(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.set_result(None)


def _unavailable(
    width: int, height: int, channels: int, reason: str
) -> dict[str, object]:
    return {
        "width": width,
        "height": height,
        "channels": channels,
        "previewTiers": [],
        "previewUnavailable": reason,
    }


def _handle_payload(entry: _PreviewEntry) -> dict[str, object]:
    return {
        "width": entry.width,
        "height": entry.height,
        "channels": entry.channels,
        "previewHandle": entry.handle,
        "previewTiers": [dict(t) for t in entry.tiers],
    }


@dataclass(frozen=True)
class RenderResult:
    status: int
    body: bytes = b""
    content_type: str = "application/json"
    error: str | None = None


@dataclass(frozen=True)
class _PreviewEntry:
    handle: str
    lease_id: int
    node_id: NodeId
    output_id: OutputId
    array: np.ndarray
    retained_directly: bool
    width: int
    height: int
    channels: int
    full_size: bool
    tiers: tuple[PreviewTierSpec, ...]
    span: _Span


@dataclass(frozen=True)
class _ImageMeta:
    node_id: NodeId
    output_id: OutputId
    width: int
    height: int
    channels: int
    full_size: bool
    tiers: tuple[PreviewTierSpec, ...]


@dataclass(frozen=True)
class _AdmittedJob:
    session_id: int
    lease_id: int
    box: list[np.ndarray]
    pool: ThreadPoolExecutor
    full_size: bool
    work_bytes: int


@dataclass(frozen=True)
class _QueuedWait:
    session_id: int
    waiter: asyncio.Future[None]


@dataclass(frozen=True)
class _TierMiss:
    src_h: int
    src_w: int
    channels: int
    full_size: bool
    contiguous: bool


class PreviewRunSession:
    """Run-scoped session handle passed to executors for one opted-in /run."""

    def __init__(self, store: PreviewStore, token: str) -> None:
        self._store = store
        self.token: Final = token

    def register_large_image(
        self,
        node_id: NodeId,
        output_id: OutputId,
        value: object,
        *,
        full_size: bool = False,
    ) -> dict[str, object]:
        return self._store.register_large_image(
            self, node_id, output_id, value, full_size=full_size
        )


class _SessionState:
    """Mutable handle table for one run session (guarded exclusively by store lock)."""

    def __init__(self, session_id: int, session: PreviewRunSession, token: str) -> None:
        self.session_id: Final = session_id
        self.session: Final = session
        self.token: Final = token
        self.revoked = False
        self.registration_sealed = False
        self.stop_retained = False
        self.handles: OrderedDict[str, _PreviewEntry] = OrderedDict()
        self.by_output: dict[tuple[NodeId, OutputId], str] = {}
        self.output_gen: dict[tuple[NodeId, OutputId], int] = {}
        self.node_gen: dict[NodeId, int] = {}


class PreviewStore:
    """Process-local run-scoped preview handle registry and bounded lazy encoder."""

    def __init__(
        self,
        *,
        retained_budget_bytes: int = PREVIEW_RETAINED_BUDGET_BYTES,
        max_handles: int = PREVIEW_MAX_HANDLES,
        max_active_encodes: int = PREVIEW_MAX_ACTIVE_ENCODES,
        max_waiting_encodes: int = PREVIEW_MAX_WAITING_ENCODES,
        inflight_budget_bytes: int = PREVIEW_INFLIGHT_BUDGET_BYTES,
    ) -> None:
        self._source_budget: Final = max(1, retained_budget_bytes)
        self._max_handles: Final = max(1, max_handles)
        self._max_active_encodes: Final = max(1, max_active_encodes)
        self._max_waiting_encodes: Final = max(0, max_waiting_encodes)
        self._work_budget: Final = max(1, inflight_budget_bytes)

        self._lock = threading.Lock()
        self._session_ids = itertools.count(1)
        self._lease_ids = itertools.count(1)
        self._active_state: _SessionState | None = None

        # Unified source-backing ledger: retained handles, active encode jobs,
        # and pending outside-lock drops each hold a unique lease_id -> (lo, hi).
        self._leases: dict[int, _Span] = {}
        self._staging_bytes = 0

        # Separate encode work meter.
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False
        self._active_encodes = 0
        self._active_work_bytes = 0
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = (
            set()
        )

    def begin_run(self, token: str) -> PreviewRunSession:
        """Atomically revoke any previous run's handles and start a new run session."""
        if not token:
            raise ValueError("Preview run token must be a non-empty string.")
        dropped: list[_PreviewEntry] = []
        session = PreviewRunSession(self, token)
        state = _SessionState(next(self._session_ids), session, token)
        with self._lock:
            self._revoke_locked(self._active_state, dropped)
            self._active_state = state
        self._release_entries(dropped, wake=True)
        return session

    def clear_all(self) -> bool:
        """Atomically revoke the active session and release all retained handles."""
        return self._revoke_if(lambda _s: True, return_had_handles=True)

    def release_token(self, token: str) -> bool:
        """Release handles only if the active session matches `token`."""
        return self._revoke_if(lambda s: s.token == token)

    def has_sealed_session(self, token: str) -> bool:
        """Whether this token owns the current handle session after its run ended."""
        with self._lock:
            state = self._active_state
            return (
                state is not None
                and not state.revoked
                and state.registration_sealed
                and not state.stop_retained
                and state.token == token
            )

    def revoke_session(
        self, session: PreviewRunSession | None, *, keep_stopped: bool = False
    ) -> bool:
        """Atomically revoke a specific run session without touching any newer run."""
        if session is None:
            return False
        return self._revoke_if(
            lambda s: s.session is session and not (keep_stopped and s.stop_retained)
        )

    def retain_stopped_handle(
        self, token: str, handle: str
    ) -> PreviewRunSession | None:
        """Seal a stopped run and keep only its already-published pending preview."""
        dropped: list[_PreviewEntry] = []
        with self._lock:
            state = self._active_state
            if (
                state is None
                or state.revoked
                or state.token != token
                or state.stop_retained
                or handle not in state.handles
            ):
                return None
            state.registration_sealed = True
            state.stop_retained = True
            for key, registered in tuple(state.by_output.items()):
                if registered != handle:
                    self._pop_output_locked(state, key, dropped)
        self._release_entries(dropped, wake=True)
        return state.session

    def seal_session(self, session: PreviewRunSession | None) -> None:
        """Prevent late registrations after a run ends while keeping existing handles."""
        if session is None:
            return
        with self._lock:
            state = self._active_state
            if state is not None and state.session is session:
                state.registration_sealed = True

    def release_node(self, node_id: NodeId) -> bool:
        """Drop any retained preview handles belonging to `node_id`."""
        dropped: list[_PreviewEntry] = []
        with self._lock:
            state = self._active_state
            if state is not None and not state.revoked:
                state.node_gen[node_id] = state.node_gen.get(node_id, 0) + 1
                for key in [k for k in state.by_output if k[0] == node_id]:
                    self._pop_output_locked(state, key, dropped)
        released = bool(dropped)
        self._release_entries(dropped, wake=released)
        return released

    def register_large_image(
        self,
        session: PreviewRunSession,
        node_id: NodeId,
        output_id: OutputId,
        value: object,
        *,
        full_size: bool = False,
    ) -> dict[str, object]:
        """Register an immutable LargeImageOutput for lazy rendering (never stalls)."""
        if not isinstance(value, np.ndarray) or value.ndim not in (2, 3):
            return _unavailable(
                0, 0, 0, "Preview unavailable: output is not a valid image array."
            )

        h, w, c = get_h_w_c(value)
        if (
            value.dtype.hasobject
            or value.dtype.fields is not None
            or value.dtype != np.float32
            or not value.dtype.isnative
        ):
            self._remove_output(session, node_id, output_id)
            return _unavailable(
                w,
                h,
                c,
                f"Preview unavailable: unsupported image dtype ({value.dtype}).",
            )
        if h <= 0 or w <= 0:
            self._remove_output(session, node_id, output_id)
            return _unavailable(w, h, c, "Preview unavailable: output image is empty.")

        outputs_mod = _numpy_outputs()
        all_tiers: list[PreviewTierSpec] = outputs_mod.preview_tier_specs(
            h, w, c, full_size=full_size
        )
        if not all_tiers:
            self._remove_output(session, node_id, output_id)
            return _unavailable(
                w,
                h,
                c,
                f"Preview unavailable: unsupported image format ({w}x{h}, {c} channel(s)).",
            )

        trusted_span = _inspect_immutable_backing(value)
        can_direct = (
            trusted_span is not None
            and 0 < (trusted_span[1] - trusted_span[0]) <= self._source_budget
        )
        retained_contiguous = value.flags.c_contiguous if can_direct else True

        shapes_fn = outputs_mod.preview_shapes
        affordable_tiers = tuple(
            t
            for t in all_tiers
            if _estimate_encode_bytes(
                h,
                w,
                c,
                t["height"],
                t["width"],
                contiguous=retained_contiguous,
                shapes_fn=shapes_fn,
            )
            <= self._work_budget
        )
        if not affordable_tiers:
            self._remove_output(session, node_id, output_id)
            return _unavailable(
                w,
                h,
                c,
                f"Preview unavailable: all preview tiers for {w}x{h} exceed the "
                f"encode memory budget ({self._work_budget / _MIB:.1f} MiB).",
            )

        meta = _ImageMeta(node_id, output_id, w, h, c, full_size, affordable_tiers)
        if can_direct and trusted_span is not None:
            return self._register_direct(session, meta, value, trusted_span)
        return self._register_copied(session, meta, value)

    async def render_image(
        self, token: str, handle: str, width: int, height: int
    ) -> RenderResult:
        """Lazily encode one legal tier of a live handle on a background thread."""
        outputs_mod = _numpy_outputs()
        loop = asyncio.get_running_loop()
        expected_session_id: int | None = None

        while True:
            step = self._try_admit_locked(
                loop,
                expected_session_id,
                token,
                handle,
                width,
                height,
                outputs_mod.preview_shapes,
            )
            if isinstance(step, RenderResult):
                return step
            if isinstance(step, _TierMiss):
                return self._resolve_tier_miss(
                    step,
                    width,
                    height,
                    outputs_mod.preview_shapes,
                    outputs_mod.preview_tier_specs,
                )
            if isinstance(step, _QueuedWait):
                expected_session_id = step.session_id
                waiter = step.waiter
                del step
                try:
                    await waiter
                except BaseException:
                    with self._lock:
                        self._waiters.discard((loop, waiter))
                    raise
                continue
            job = step
            del step
            break

        encode_fn = outputs_mod.encode_preview_tier
        session_id = job.session_id
        lease_id = job.lease_id
        box = job.box
        pool = job.pool
        full_size = job.full_size
        work_bytes = job.work_bytes
        del job

        released = False

        def release_once(_done: object = None) -> None:
            nonlocal released
            leftover: list[np.ndarray] = []
            with self._lock:
                if released:
                    return
                released = True
                if box:
                    leftover.append(box.pop())
                else:
                    self._active_encodes -= 1
                    self._active_work_bytes -= work_bytes
                    self._leases.pop(lease_id, None)
            if leftover:
                leftover.clear()
                with self._lock:
                    self._active_encodes -= 1
                    self._active_work_bytes -= work_bytes
                    self._leases.pop(lease_id, None)
            self._wake_waiters()

        def run_encode() -> tuple[bytes, Literal["png", "jpeg"]] | str:
            img: np.ndarray | None = None
            try:
                with self._lock:
                    if released or not box:
                        return "Preview encode cancelled before start."
                    img = box.pop()
                try:
                    return encode_fn(img, width, height, full_size=full_size)
                except Exception as exc:
                    err_summary = f"{type(exc).__name__}: {exc}"
                    tb_text = traceback.format_exc()
                    _clear_exception_frames(exc)
                    logger.error(
                        "Failed to render preview image (%dx%d): %s\n%s",
                        width,
                        height,
                        err_summary,
                        tb_text,
                    )
                    return "Failed to render preview image."
            finally:
                del img
                release_once()

        submitted = False
        try:
            cf_future = pool.submit(run_encode)
            submitted = True
            cf_future.add_done_callback(release_once)
        except RuntimeError:
            if not submitted:
                release_once()
            with self._lock:
                closed = self._closed
            if closed:
                return RenderResult(410, error="Preview service is shutting down.")
            raise
        except BaseException:
            if not submitted:
                release_once()
            raise

        outcome = await asyncio.wrap_future(cf_future, loop=loop)
        if isinstance(outcome, str):
            if not self._is_handle_live(session_id, token, handle):
                return RenderResult(
                    410, error="Preview handle expired while rendering."
                )
            return RenderResult(500, error=outcome)

        raw_bytes, fmt = outcome
        if not self._is_handle_live(session_id, token, handle):
            return RenderResult(410, error="Preview handle expired while rendering.")

        mime_type = "image/png" if fmt == "png" else "image/jpeg"
        return RenderResult(200, body=raw_bytes, content_type=mime_type)

    def close(self) -> None:
        """Release all retained handles and shut down the background encoder pool."""
        dropped: list[_PreviewEntry] = []
        pool: ThreadPoolExecutor | None = None
        with self._lock:
            self._closed = True
            self._revoke_locked(self._active_state, dropped)
            self._active_state = None
            pool, self._pool = self._pool, None
        self._release_entries(dropped, wake=True)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    # Registration helpers

    def _prepare_registration(
        self,
        session: PreviewRunSession,
        meta: _ImageMeta,
        *,
        direct_value: np.ndarray | None = None,
        direct_span: _Span | None = None,
        copy_bytes: int = 0,
    ) -> dict[str, object] | tuple[int, int]:
        """Evict/drop replaced handles outside lock, then either commit a direct entry
        (returning its broadcast payload) or reserve `copy_bytes` in staging (returning
        `(output_gen, node_gen)`), or return an unavailable payload immediately."""
        key = (meta.node_id, meta.output_id)
        gen: int | None = None
        node_gen = 0
        need_bytes = (
            direct_span[1] - direct_span[0] if direct_span is not None else copy_bytes
        )

        for _ in range(3):
            dropped: list[_PreviewEntry] = []
            result: dict[str, object] | tuple[int, int] | None = None
            with self._lock:
                state = self._registerable_state_locked(session)
                if state is None:
                    return _unavailable(
                        meta.width,
                        meta.height,
                        meta.channels,
                        "Preview unavailable: run is no longer active.",
                    )
                if gen is None:
                    if direct_value is not None:
                        reused = self._try_reuse_direct_locked(
                            state, key, direct_value, meta.full_size
                        )
                        if reused is not None:
                            return reused
                    gen = state.output_gen.get(key, 0) + 1
                    state.output_gen[key] = gen
                    node_gen = state.node_gen.get(meta.node_id, 0)
                elif (
                    state.output_gen.get(key) != gen
                    or state.node_gen.get(meta.node_id, 0) != node_gen
                ):
                    return _unavailable(
                        meta.width,
                        meta.height,
                        meta.channels,
                        "Preview unavailable: output was superseded or cleared.",
                    )

                self._pop_output_locked(state, key, dropped)
                if self._fits_now_locked(
                    state, span=direct_span, extra_bytes=copy_bytes
                ):
                    if direct_value is not None and direct_span is not None:
                        result = self._insert_payload_locked(
                            state, meta, direct_value, True, direct_span
                        )
                    else:
                        self._staging_bytes += copy_bytes
                        result = (gen, node_gen)
                else:
                    pinned = self._pinned_spans_locked(state, dropped)
                    min_needed = (
                        _union_bytes([*pinned, direct_span])
                        if direct_span is not None
                        else _union_bytes(pinned) + copy_bytes
                    )
                    if min_needed + self._staging_bytes > self._source_budget:
                        held = _union_bytes(pinned) + self._staging_bytes
                        result = self._pinned_budget_payload(meta, need_bytes, held)
                    else:
                        self._evict_until_fits_locked(
                            state, dropped, span=direct_span, extra_bytes=copy_bytes
                        )

            if dropped:
                self._release_entries(dropped, wake=True)
            if result is not None:
                return result

        with self._lock:
            held = _union_bytes(self._leases.values()) + self._staging_bytes
        return self._pinned_budget_payload(meta, need_bytes, held)

    def _register_direct(
        self,
        session: PreviewRunSession,
        meta: _ImageMeta,
        value: np.ndarray,
        span: _Span,
    ) -> dict[str, object]:
        prepared = self._prepare_registration(
            session, meta, direct_value=value, direct_span=span
        )
        assert isinstance(prepared, dict)
        return prepared

    def _register_copied(
        self, session: PreviewRunSession, meta: _ImageMeta, value: np.ndarray
    ) -> dict[str, object]:
        copy_bytes = int(value.nbytes)
        if copy_bytes <= 0:
            self._remove_output(session, meta.node_id, meta.output_id)
            return _unavailable(
                meta.width,
                meta.height,
                meta.channels,
                "Preview unavailable: output image is empty.",
            )
        if copy_bytes > self._source_budget:
            self._remove_output(session, meta.node_id, meta.output_id)
            return _unavailable(
                meta.width,
                meta.height,
                meta.channels,
                f"Preview unavailable: image ({copy_bytes / _MIB:.1f} MiB) exceeds "
                f"preview memory budget ({self._source_budget / _MIB:.0f} MiB).",
            )

        prepared = self._prepare_registration(session, meta, copy_bytes=copy_bytes)
        if isinstance(prepared, dict):
            return prepared
        gen, node_gen = prepared
        key = (meta.node_id, meta.output_id)

        # Single off-pool immutable copy via C-order bytes (exact size, avoids 2x pool
        # block reuse, handles strided/negative-stride views in one pass).
        raw: bytes | None = None
        owned: np.ndarray | None = None
        reserved = True
        try:
            try:
                raw = value.tobytes(order="C")
                owned = np.frombuffer(raw, dtype=np.float32).reshape(value.shape)
                raw = None
            except MemoryError:
                return _unavailable(
                    meta.width,
                    meta.height,
                    meta.channels,
                    "Preview unavailable: insufficient memory to retain image preview.",
                )
            lo, hi = _array_byte_bounds(owned)
            span: _Span = (lo, max(hi, lo + owned.nbytes))
            if span[1] - span[0] > self._source_budget:
                return _unavailable(
                    meta.width,
                    meta.height,
                    meta.channels,
                    f"Preview unavailable: image ({(span[1] - span[0]) / _MIB:.1f} MiB) "
                    f"exceeds preview memory budget ({self._source_budget / _MIB:.0f} MiB).",
                )

            commit_dropped: list[_PreviewEntry] = []
            payload: dict[str, object] | None = None
            with self._lock:
                state = self._registerable_state_locked(session)
                if (
                    state is not None
                    and state.output_gen.get(key) == gen
                    and state.node_gen.get(meta.node_id, 0) == node_gen
                ):
                    while len(state.handles) >= self._max_handles:
                        self._evict_oldest_locked(state, commit_dropped)
                    if (
                        _union_bytes([*self._leases.values(), span])
                        + (self._staging_bytes - copy_bytes)
                        <= self._source_budget
                    ):
                        self._staging_bytes -= copy_bytes
                        reserved = False
                        payload = self._insert_payload_locked(
                            state, meta, owned, False, span
                        )
                        owned = None
            if commit_dropped:
                self._release_entries(commit_dropped, wake=True)
            if payload is not None:
                return payload
            return _unavailable(
                meta.width,
                meta.height,
                meta.channels,
                "Preview unavailable: output was superseded or run ended.",
            )
        finally:
            # Destroy uncommitted scratch bytes/array OUTSIDE lock BEFORE releasing staging.
            del raw, owned
            if reserved:
                with self._lock:
                    self._staging_bytes -= copy_bytes

    # Admission helpers (never leak _PreviewEntry or _SessionState outside lock)

    def _try_admit_locked(
        self,
        loop: asyncio.AbstractEventLoop,
        expected_session_id: int | None,
        token: str,
        handle: str,
        width: int,
        height: int,
        shapes_fn: Callable[[int, int], list[tuple[int, int]]],
    ) -> _AdmittedJob | _QueuedWait | _TierMiss | RenderResult:
        with self._lock:
            if self._closed:
                return RenderResult(410, error="Preview service is shutting down.")
            state = self._active_state
            if (
                state is None
                or state.revoked
                or state.token != token
                or (
                    expected_session_id is not None
                    and state.session_id != expected_session_id
                )
            ):
                return RenderResult(
                    410, error="Preview handle has expired or been released."
                )
            entry = state.handles.get(handle)
            if entry is None:
                return RenderResult(
                    410, error="Preview handle has expired or been evicted."
                )

            src_h, src_w, channels = entry.height, entry.width, entry.channels
            full_size = entry.full_size
            contiguous = entry.array.flags.c_contiguous
            if not any(
                t["width"] == width and t["height"] == height for t in entry.tiers
            ):
                return _TierMiss(src_h, src_w, channels, full_size, contiguous)

            if expected_session_id is None:
                state.handles.move_to_end(handle)
            work_bytes = _estimate_encode_bytes(
                src_h,
                src_w,
                channels,
                height,
                width,
                contiguous=contiguous,
                shapes_fn=shapes_fn,
            )
            if work_bytes > self._work_budget:
                return self._tier_budget_error(width, height, work_bytes)

            if (
                self._active_encodes < self._max_active_encodes
                and self._active_work_bytes + work_bytes <= self._work_budget
            ):
                lease_id = next(self._lease_ids)
                self._leases[lease_id] = entry.span
                self._active_encodes += 1
                self._active_work_bytes += work_bytes
                return _AdmittedJob(
                    session_id=state.session_id,
                    lease_id=lease_id,
                    box=[entry.array],
                    pool=self._ensure_pool_locked(),
                    full_size=full_size,
                    work_bytes=work_bytes,
                )

            if len(self._waiters) >= self._max_waiting_encodes:
                return RenderResult(
                    503, error="Preview encoder is busy; retry shortly."
                )
            waiter = loop.create_future()
            self._waiters.add((loop, waiter))
            return _QueuedWait(session_id=state.session_id, waiter=waiter)

    def _resolve_tier_miss(
        self,
        miss: _TierMiss,
        width: int,
        height: int,
        shapes_fn: Callable[[int, int], list[tuple[int, int]]],
        tier_specs_fn: Callable[..., list[PreviewTierSpec]],
    ) -> RenderResult:
        stock_tiers = tier_specs_fn(
            miss.src_h, miss.src_w, miss.channels, full_size=miss.full_size
        )
        if any(t["width"] == width and t["height"] == height for t in stock_tiers):
            work_bytes = _estimate_encode_bytes(
                miss.src_h,
                miss.src_w,
                miss.channels,
                height,
                width,
                contiguous=miss.contiguous,
                shapes_fn=shapes_fn,
            )
            return self._tier_budget_error(width, height, work_bytes)
        return RenderResult(
            422,
            error=(
                f"Requested tier {width}x{height} is not available for this "
                f"preview ({miss.src_w}x{miss.src_h})."
            ),
        )

    # Internal ledger and state helpers (call with self._lock held unless noted)

    def _revoke_if(
        self,
        predicate: Callable[[_SessionState], bool],
        *,
        return_had_handles: bool = False,
    ) -> bool:
        dropped: list[_PreviewEntry] = []
        matched = False
        with self._lock:
            state = self._active_state
            if state is not None and predicate(state):
                matched = True
                self._revoke_locked(state, dropped)
                self._active_state = None
        had_handles = bool(dropped)
        self._release_entries(dropped, wake=matched or had_handles)
        return had_handles if return_had_handles else matched

    def _is_handle_live(self, session_id: int, token: str, handle: str) -> bool:
        with self._lock:
            state = self._active_state
            return (
                not self._closed
                and state is not None
                and not state.revoked
                and state.session_id == session_id
                and state.token == token
                and handle in state.handles
            )

    def _registerable_state_locked(
        self, session: PreviewRunSession
    ) -> _SessionState | None:
        state = self._active_state
        if (
            self._closed
            or state is None
            or state.session is not session
            or state.revoked
            or state.registration_sealed
        ):
            return None
        return state

    def _try_reuse_direct_locked(
        self,
        state: _SessionState,
        key: tuple[NodeId, OutputId],
        value: np.ndarray,
        full_size: bool,
    ) -> dict[str, object] | None:
        handle = state.by_output.get(key)
        if handle is None:
            return None
        existing = state.handles.get(handle)
        if (
            existing is not None
            and existing.retained_directly
            and existing.array is value
            and existing.full_size == full_size
        ):
            state.output_gen[key] = state.output_gen.get(key, 0) + 1
            state.handles.move_to_end(handle)
            return _handle_payload(existing)
        return None

    def _pop_output_locked(
        self,
        state: _SessionState,
        key: tuple[NodeId, OutputId],
        dropped: list[_PreviewEntry],
    ) -> None:
        handle = state.by_output.pop(key, None)
        if handle is not None:
            entry = state.handles.pop(handle, None)
            if entry is not None:
                dropped.append(entry)

    def _evict_oldest_locked(
        self, state: _SessionState, dropped: list[_PreviewEntry]
    ) -> int:
        evicted_handle, evicted = state.handles.popitem(last=False)
        ek = (evicted.node_id, evicted.output_id)
        if state.by_output.get(ek) == evicted_handle:
            del state.by_output[ek]
        dropped.append(evicted)
        return evicted.lease_id

    def _revoke_locked(
        self, state: _SessionState | None, dropped: list[_PreviewEntry]
    ) -> None:
        if state is None:
            return
        state.revoked = True
        state.registration_sealed = True
        if state.handles:
            dropped.extend(state.handles.values())
            state.handles.clear()
        state.by_output.clear()

    def _remove_output(
        self, session: PreviewRunSession, node_id: NodeId, output_id: OutputId
    ) -> None:
        dropped: list[_PreviewEntry] = []
        key = (node_id, output_id)
        with self._lock:
            state = self._active_state
            if (
                state is not None
                and state.session is session
                and not state.revoked
                and not state.stop_retained
            ):
                state.output_gen[key] = state.output_gen.get(key, 0) + 1
                self._pop_output_locked(state, key, dropped)
        if dropped:
            self._release_entries(dropped, wake=True)

    def _fits_now_locked(
        self,
        state: _SessionState,
        *,
        span: _Span | None = None,
        extra_bytes: int = 0,
    ) -> bool:
        if len(state.handles) >= self._max_handles:
            return False
        used = (
            _union_bytes([*self._leases.values(), span])
            if span is not None
            else _union_bytes(self._leases.values()) + extra_bytes
        )
        return used + self._staging_bytes <= self._source_budget

    def _pinned_spans_locked(
        self, state: _SessionState, dropping: list[_PreviewEntry]
    ) -> list[_Span]:
        evictable = {e.lease_id for e in state.handles.values()}
        evictable.update(e.lease_id for e in dropping)
        return [s for lid, s in self._leases.items() if lid not in evictable]

    def _evict_until_fits_locked(
        self,
        state: _SessionState,
        dropped: list[_PreviewEntry],
        *,
        span: _Span | None = None,
        extra_bytes: int = 0,
    ) -> None:
        dropping_ids = {e.lease_id for e in dropped}
        while state.handles:
            kept_spans = [
                s for lid, s in self._leases.items() if lid not in dropping_ids
            ]
            projected = (
                _union_bytes([*kept_spans, span])
                if span is not None
                else _union_bytes(kept_spans) + extra_bytes
            )
            if (
                len(state.handles) < self._max_handles
                and projected + self._staging_bytes <= self._source_budget
            ):
                break
            dropping_ids.add(self._evict_oldest_locked(state, dropped))

    def _insert_payload_locked(
        self,
        state: _SessionState,
        meta: _ImageMeta,
        array: np.ndarray,
        retained_directly: bool,
        span: _Span,
    ) -> dict[str, object]:
        while True:
            handle = secrets.token_hex(16)
            if handle not in state.handles:
                break
        lease_id = next(self._lease_ids)
        self._leases[lease_id] = span
        entry = _PreviewEntry(
            handle=handle,
            lease_id=lease_id,
            node_id=meta.node_id,
            output_id=meta.output_id,
            array=array,
            retained_directly=retained_directly,
            width=meta.width,
            height=meta.height,
            channels=meta.channels,
            full_size=meta.full_size,
            tiers=meta.tiers,
            span=span,
        )
        state.handles[handle] = entry
        state.by_output[(meta.node_id, meta.output_id)] = handle
        return _handle_payload(entry)

    def _release_entries(self, dropped: list[_PreviewEntry], *, wake: bool) -> None:
        """Destroy dropped entry refs OUTSIDE the lock, then release their leases."""
        lease_ids: list[int] = []
        while dropped:
            lease_ids.append(dropped.pop().lease_id)
        if lease_ids:
            with self._lock:
                for lid in lease_ids:
                    self._leases.pop(lid, None)
        if wake:
            self._wake_waiters()

    def _pinned_budget_payload(
        self, meta: _ImageMeta, needed_bytes: int, held_bytes: int
    ) -> dict[str, object]:
        return _unavailable(
            meta.width,
            meta.height,
            meta.channels,
            f"Preview unavailable: image ({needed_bytes / _MIB:.1f} MiB) exceeds "
            f"available preview memory budget ({self._source_budget / _MIB:.0f} "
            f"MiB total, {held_bytes / _MIB:.1f} MiB pinned by active preview work).",
        )

    def _tier_budget_error(
        self, width: int, height: int, work_bytes: int
    ) -> RenderResult:
        return RenderResult(
            422,
            error=(
                f"Requested preview tier {width}x{height} requires an estimated "
                f"{work_bytes / _MIB:.1f} MiB of working memory, exceeding the "
                f"per-encode budget ({self._work_budget / _MIB:.1f} MiB); "
                f"request a smaller tier."
            ),
        )

    def _ensure_pool_locked(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self._max_active_encodes,
                thread_name_prefix="preview-encode",
                initializer=numpy_pool.install,
            )
        return self._pool

    def _wake_waiters(self) -> None:
        with self._lock:
            waiters = list(self._waiters)
            self._waiters.clear()
        for loop, fut in waiters:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(_resolve_future, fut)
                except RuntimeError:
                    pass
