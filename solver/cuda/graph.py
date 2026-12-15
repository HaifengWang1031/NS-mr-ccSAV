"""CUDA graph capture and stream ordering independent of the spatial discretization."""
from __future__ import annotations

from collections.abc import Callable

import cupy as cp


class ArrayGraph:
    """Replay a fixed-shape array transformation with private scratch storage."""

    def __init__(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray) -> None:
        self._input = cp.empty_like(rhs, order='F')
        self._input[...] = rhs
        # Intermediate arrays die during capture. Their addresses must remain
        # reserved for replay even if the application clears its own free blocks.
        self._pool = cp.cuda.MemoryPool(cp.cuda.get_allocator())
        self._capture = cp.cuda.Stream(non_blocking=True)
        self._capture.wait_event(cp.cuda.get_current_stream().record())
        with self._capture, cp.cuda.using_allocator(self._pool.malloc):
            # Compile kernels and populate this stream's private pool once.
            apply(self._input)
            self._capture.synchronize()
            self._capture.begin_capture()
            try:
                self._output = apply(self._input)
            finally:
                self._graph = self._capture.end_capture()

    def replay(self, rhs: cp.ndarray) -> cp.ndarray:
        if (rhs.shape != self._input.shape or rhs.dtype != self._input.dtype
                or rhs.device != self._input.device or rhs.device != cp.cuda.Device()):
            raise ValueError('Graph input must match the captured shape, dtype and device')
        # Reserve the output before launching any work that depends on the pool.
        result = cp.empty_like(self._output, order='F')
        self._input[...] = rhs
        self._graph.launch(cp.cuda.get_current_stream())
        # Previous stage loads and refinement solutions must survive later replays.
        result[...] = self._output
        return result


class GraphExecution:
    """Serialize related graphs and shared buffers across sequential stream changes.

    Enter before updating any captured factors or shared BLAS workspace.
    Each slot always replays the same transformation with the same layout.
    """

    def __init__(self) -> None:
        self._graphs: dict[str, ArrayGraph] = {}
        self._stream = cp.cuda.get_current_stream()
        self._ready = cp.cuda.Event(disable_timing=True)
        self._ready.record()

    def __enter__(self) -> None:
        stream = cp.cuda.get_current_stream()
        if stream.ptr != self._stream.ptr:
            stream.wait_event(self._ready)
            self._stream = stream

    def __exit__(self, *exc: object) -> None:
        # Even a failed solve may already have enqueued work using the pool.
        self.record_ready()

    def record_ready(self) -> None:
        self._ready.record()

    @property
    def captured(self) -> bool:
        return bool(self._graphs)

    def run_pair(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray) -> cp.ndarray:
        """Replay the two-column SAV batch. Other batch sizes run the same operations eagerly."""
        if rhs.shape[1] != 2:
            return apply(rhs)
        return self.replay(apply, rhs)

    def capture(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray, *, slot: str) -> None:
        """Reserve a known layout at setup time without launching the graph."""
        if slot in self._graphs:
            raise ValueError(f'Graph slot already captured: {slot}')
        self._graphs[slot] = ArrayGraph(apply, rhs)

    def replay(self, apply: Callable[[cp.ndarray], cp.ndarray], rhs: cp.ndarray, *,
               slot: str = 'default') -> cp.ndarray:
        if slot not in self._graphs:
            self.capture(apply, rhs, slot=slot)
        return self._graphs[slot].replay(rhs)

    def close(self) -> None:
        self._ready.synchronize()
        self._graphs.clear()
