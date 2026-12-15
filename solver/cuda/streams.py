"""Event handoff for sequential callers of a stream-bound cuDSS factor."""
from collections.abc import Iterator
from contextlib import contextmanager

import cupy as cp


@contextmanager
def solver_stream(owner: cp.cuda.Stream) -> Iterator[None]:
    """Order inputs before the solve and results before the caller's next work."""
    caller = cp.cuda.get_current_stream()
    if caller.ptr == owner.ptr:
        yield
        return
    owner.wait_event(caller.record())
    try:
        with owner:
            yield
    finally:
        # A failed solve may already have enqueued writes to shared buffers.
        caller.wait_event(owner.record())
