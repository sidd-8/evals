"""Target invocation and result normalization."""

from __future__ import annotations

import inspect
import time
import traceback
from collections.abc import Awaitable, Callable
from typing import Any, TypeAlias

from .models import ErrorInfo, InvocationResult

Target: TypeAlias = Callable[[Any], Any | Awaitable[Any]]


async def invoke_target(target: Target, case_input: Any) -> InvocationResult:
    """Invoke a sync or async target and normalize its observable result.

    Plain return values become ``InvocationResult(output=value)``. A target may
    return an ``InvocationResult`` to expose richer observations such as tool
    calls. The library-measured wall-clock duration always replaces any
    duration supplied by the target.

    Ordinary exceptions are captured in the result. Exceptions derived
    directly from ``BaseException``, including cancellation, ``KeyboardInterrupt``,
    and ``SystemExit``, are intentionally allowed to propagate.
    """

    started_at = time.perf_counter_ns()

    try:
        value = target(case_input)
        if inspect.isawaitable(value):
            value = await value
    except Exception as error:
        return InvocationResult(
            error=ErrorInfo(
                type=_qualified_type_name(error),
                message=str(error),
                traceback=traceback.format_exc(),
            ),
            duration_ms=_elapsed_ms(started_at),
        )

    duration_ms = _elapsed_ms(started_at)
    if isinstance(value, InvocationResult):
        return value.model_copy(update={"duration_ms": duration_ms})
    return InvocationResult(output=value, duration_ms=duration_ms)


def _elapsed_ms(started_at: int) -> float:
    return (time.perf_counter_ns() - started_at) / 1_000_000


def _qualified_type_name(error: Exception) -> str:
    error_type = type(error)
    if error_type.__module__ == "builtins":
        return error_type.__qualname__
    return f"{error_type.__module__}.{error_type.__qualname__}"
