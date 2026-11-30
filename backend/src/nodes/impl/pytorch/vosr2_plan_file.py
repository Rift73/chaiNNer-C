"""VOSR's TensorRT plans as its engine caches keep them: Zstandard-compressed (about a
quarter smaller) in independent frames, which threads decompress at about 3 GB/s (one
thread: 1 GB/s). A build writes plain plans; the cache compresses them, and a set cached
plain (by older versions) on its next use."""

from __future__ import annotations

import mmap
import os
import time
from bisect import bisect_right
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from io import BufferedReader, BytesIO
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, cast

from compression import zstd
from sanic.log import logger

if TYPE_CHECKING:
    import tensorrt as trt

# Weights leave little to find: level 3 makes plans as small as level 19 does
# (74-82 %), at about 1 GB/s instead of a few MB/s.
LEVEL = 3
SUFFIX = ".plan.zst"
# Frames of this much plan keep the ratio of one long frame (0.994 GB of 1.207 either way).
FRAME = 64 << 20
THREADS = 8


def compressed(directory: Path, name: str) -> Path:
    """A stage's plan as a cache keeps it."""
    return directory / f"{name}{SUFFIX}"


def plain(directory: Path, name: str) -> Path:
    """A stage's plan as a build writes it."""
    return directory / f"{name}.plan"


def stored(directory: Path, manifest: dict, name: str) -> Path:
    """A cached set's plan of a stage, as its manifest describes the set."""
    if manifest.get("compression") == "zstd":
        return compressed(directory, name)
    return plain(directory, name)


def set_aside(directory: Path, label: str, model: str = "VOSR") -> None:
    """Move a corrupt cached set out of its cache's way, so a fresh set can take its
    place; it stays until one has (vosr2_engine_cache.remove_unused_sets). `model`
    names the model in the message."""
    quarantine = directory.with_name(f"quarantine-{directory.name}-{time.time_ns()}")
    directory.rename(quarantine)
    logger.warning(
        "The cached %s %s engine set %s is corrupt; moved it to %s.",
        model,
        label,
        directory,
        quarantine,
    )


def compress(source: Path, target: Path) -> None:
    """Compress the plan at source into target, which appears only when complete."""
    part = target.with_name(f"{target.name}.part")
    with source.open("rb") as reader, part.open("wb") as writer:
        with ThreadPoolExecutor(THREADS) as pool:
            blocks = iter(lambda: reader.read(FRAME), b"")
            while batch := list(islice(blocks, THREADS)):
                writer.writelines(
                    pool.map(lambda block: zstd.compress(block, level=LEVEL), batch)
                )
    os.replace(part, target)


class CompressedPlan:
    """A compressed plan read as a file, a frame at a time: a read takes the frame that
    holds the position, while the next THREADS frames decompress ahead on threads, so it
    holds at most THREADS + 1 frames of the plan (a set compressed as one frame, by
    older versions, is that frame)."""

    def __init__(self, data: mmap.mmap):
        self.view = memoryview(data)
        self.frames: list[memoryview] = []
        # Where each frame starts in the plan
        self.starts: list[int] = []
        self.size = 0
        start = 0
        try:
            while start < len(self.view):
                end = start + zstd.get_frame_size(self.view[start:])
                self.frames.append(self.view[start:end])
                # None for a frame written without its size (typed int, but a
                # streaming compressor's frame gives None)
                size = cast(
                    int | None, zstd.get_frame_info(self.frames[-1]).decompressed_size
                )
                if size is None:
                    raise ValueError("A plan's frame does not record its size.")
                self.starts.append(self.size)
                self.size += size
                start = end
        except BaseException:
            self._release()
            raise
        self.position = 0
        self.pool = ThreadPoolExecutor(THREADS)
        self.pending: dict[int, Future[bytes]] = {}

    def _frame(self, index: int) -> bytes:
        ahead = range(index, min(index + THREADS + 1, len(self.frames)))
        for passed in [key for key in self.pending if key not in ahead]:
            self.pending.pop(passed).cancel()
        for key in ahead:
            if key not in self.pending:
                self.pending[key] = self.pool.submit(zstd.decompress, self.frames[key])
        return self.pending[index].result()

    def read(self, size: int) -> bytes:
        """At most `size` bytes from the position, never past the end of its frame."""
        if size <= 0 or self.position >= self.size:
            return b""
        index = bisect_right(self.starts, self.position) - 1
        frame = self._frame(index)
        offset = self.position - self.starts[index]
        end = min(len(frame), offset + size)
        self.position += end - offset
        return frame[offset:end]

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        origin = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.size}
        self.position = origin[whence] + offset
        return self.position

    def _release(self) -> None:
        """Let go of the file's memory, which the map needs before it closes."""
        for frame in self.frames:
            frame.release()
        self.view.release()

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)
        self.pending.clear()
        self._release()


@contextmanager
def plan_reader(path: Path) -> Iterator[trt.IStreamReaderV2]:
    """The plan at `path` as a TensorRT stream reader that never holds the whole plan
    in host memory: TensorRT asks again for what a read returned short of, so a read
    returns at most FRAME bytes, from the file of a plain plan or a frame of a
    compressed one (CompressedPlan). VOSR's stages read their plans with open_plan."""
    import tensorrt as trt

    with ExitStack() as stack:
        file = stack.enter_context(path.open("rb"))
        source: BufferedReader | CompressedPlan = file
        if path.name.endswith(".zst"):
            data = stack.enter_context(
                mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            )
            source = CompressedPlan(data)
            stack.callback(source.close)

        class Reader(trt.IStreamReaderV2):
            def __init__(self):
                super().__init__()

            def read(self, size: int, cuda_stream_ptr: int) -> bytes:
                return source.read(min(size, FRAME))

            def seek(self, offset: int, where: trt.SeekPosition) -> bool:
                if where == trt.SeekPosition.SET:
                    source.seek(offset)
                elif where == trt.SeekPosition.CUR:
                    source.seek(offset, os.SEEK_CUR)
                elif where == trt.SeekPosition.END:
                    source.seek(-offset, os.SEEK_END)
                else:
                    raise ValueError(f"Invalid seek origin {where} in {path}.")
                return True

        yield Reader()


def open_plan(path: Path) -> BytesIO | BufferedReader:
    """A plan to read, whole in memory if it is compressed (a set compressed by older
    versions is one frame, which takes one thread)."""
    if not path.name.endswith(".zst"):
        return path.open("rb")
    with path.open("rb") as file, mmap.mmap(
        file.fileno(), 0, access=mmap.ACCESS_READ
    ) as data:
        with memoryview(data) as view:
            frames = []
            start = 0
            while start < len(view):
                size = zstd.get_frame_size(view[start:])
                frames.append(view[start : start + size])
                start += size
            with ThreadPoolExecutor(THREADS) as pool:
                plan = b"".join(pool.map(zstd.decompress, frames))
            for frame in frames:
                frame.release()
    return BytesIO(plan)
