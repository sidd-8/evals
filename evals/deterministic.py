"""Built-in deterministic graders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import (
    ArgumentMatch,
    Case,
    Grade,
    GradeStatus,
    InvocationResult,
    ToolCall,
    ToolConstraint,
)


@dataclass(frozen=True, slots=True)
class ExactMatchGrader:
    """Compare actual and expected outputs recursively and type-strictly."""

    name: str = "exact_match"

    def grade(self, case: Case, invocation: InvocationResult) -> Grade:
        if not case.has_expected_output:
            return Grade(
                grader=self.name,
                status=GradeStatus.SKIPPED,
                reason="case does not define expected_output",
            )

        if invocation.error is not None:
            return Grade(
                grader=self.name,
                status=GradeStatus.FAIL,
                score=0,
                reason=(
                    "target failed before producing the expected output: "
                    f"{invocation.error.type}: {invocation.error.message}"
                ),
            )

        passed = _strict_equal(case.expected_output, invocation.output)
        return Grade(
            grader=self.name,
            status=GradeStatus.PASS if passed else GradeStatus.FAIL,
            score=1.0 if passed else 0.0,
            reason="output exactly matched" if passed else "output did not exactly match",
            details={
                "expected": case.expected_output,
                "actual": invocation.output,
            },
        )


@dataclass(frozen=True, slots=True)
class ToolConstraintGrader:
    """Evaluate observed tool calls against a case's tool constraints."""

    name: str = "tool_constraints"

    def grade(self, case: Case, invocation: InvocationResult) -> Grade:
        if not case.expected_tools:
            return Grade(
                grader=self.name,
                status=GradeStatus.SKIPPED,
                reason="case does not define expected_tools",
            )

        if invocation.tool_calls is None:
            return Grade(
                grader=self.name,
                status=GradeStatus.SKIPPED,
                reason="target did not expose tool-call observations",
            )

        results = [
            _evaluate_constraint(constraint, invocation.tool_calls)
            for constraint in case.expected_tools
        ]
        satisfied = sum(result["passed"] for result in results)
        total = len(results)
        passed = satisfied == total

        return Grade(
            grader=self.name,
            status=GradeStatus.PASS if passed else GradeStatus.FAIL,
            score=satisfied / total,
            reason=(
                f"all {total} tool constraints satisfied"
                if passed
                else f"{satisfied} of {total} tool constraints satisfied"
            ),
            details={
                "constraints": results,
                "observed_call_count": len(invocation.tool_calls),
            },
        )


def _evaluate_constraint(
    constraint: ToolConstraint,
    tool_calls: list[ToolCall],
) -> dict[str, Any]:
    matched_indices = [
        index
        for index, call in enumerate(tool_calls)
        if _call_matches(constraint, call)
    ]
    matched_count = len(matched_indices)
    above_minimum = matched_count >= constraint.min_calls
    below_maximum = (
        constraint.max_calls is None or matched_count <= constraint.max_calls
    )

    return {
        "name": constraint.name,
        "arguments": constraint.arguments,
        "argument_match": constraint.argument_match.value,
        "min_calls": constraint.min_calls,
        "max_calls": constraint.max_calls,
        "matched_calls": matched_count,
        "matched_call_indices": matched_indices,
        "passed": above_minimum and below_maximum,
    }


def _call_matches(constraint: ToolConstraint, call: ToolCall) -> bool:
    if call.name != constraint.name:
        return False
    if constraint.arguments is None:
        return True
    if constraint.argument_match is ArgumentMatch.EXACT:
        return _strict_equal(constraint.arguments, call.arguments)
    return _is_recursive_subset(constraint.arguments, call.arguments)


def _strict_equal(expected: Any, actual: Any) -> bool:
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(
            _strict_equal(value, actual[key]) for key, value in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return len(expected) == len(actual) and all(
            _strict_equal(expected_item, actual_item)
            for expected_item, actual_item in zip(expected, actual, strict=True)
        )
    return expected == actual


def _is_recursive_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and _is_recursive_subset(value, actual[key])
            for key, value in expected.items()
        )
    return _strict_equal(expected, actual)
