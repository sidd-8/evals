"""Grader contracts and invocation."""

from __future__ import annotations

import inspect
import traceback
from collections.abc import Awaitable
from typing import Protocol, runtime_checkable

from .models import Case, ErrorInfo, Grade, GradeStatus, InvocationResult


@runtime_checkable
class Grader(Protocol):
    """A named evaluator of one case and its observed invocation."""

    name: str

    def grade(
        self,
        case: Case,
        invocation: InvocationResult,
    ) -> Grade | Awaitable[Grade]:
        """Return a grade, either immediately or asynchronously."""

        ...


async def invoke_grader(
    grader: Grader,
    case: Case,
    invocation: InvocationResult,
) -> Grade:
    """Invoke a grader and isolate ordinary grader failures.

    A successful grader must return a ``Grade`` attributed to its own name.
    Invalid returns, name mismatches, and ordinary exceptions become an error
    grade. Cancellation and process-control exceptions continue to propagate.
    """

    grader_name = _grader_name(grader)

    try:
        result = grader.grade(case, invocation)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, Grade):
            raise TypeError(
                f"grader must return Grade, got {type(result).__qualname__}"
            )
        if result.grader != grader_name:
            raise ValueError(
                f"grade is attributed to {result.grader!r}, "
                f"but grader name is {grader_name!r}"
            )
        return result
    except Exception as error:
        error_info = ErrorInfo(
            type=_qualified_type_name(error),
            message=str(error),
            traceback=traceback.format_exc(),
        )
        return Grade(
            grader=grader_name,
            status=GradeStatus.ERROR,
            reason=f"{error_info.type}: {error_info.message}",
            error=error_info,
        )


def _grader_name(grader: Grader) -> str:
    name = getattr(grader, "name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()

    grader_type = type(grader)
    fallback = grader_type.__qualname__
    if grader_type.__module__ != "builtins":
        fallback = f"{grader_type.__module__}.{fallback}"
    return f"<invalid grader: {fallback}>"


def _qualified_type_name(error: Exception) -> str:
    error_type = type(error)
    if error_type.__module__ == "builtins":
        return error_type.__qualname__
    return f"{error_type.__module__}.{error_type.__qualname__}"
