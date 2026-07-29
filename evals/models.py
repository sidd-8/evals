"""Validated, serializable models shared across the eval lifecycle."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticSerializationError

NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]
Metadata = dict[str, Any]


class EvalsModel(BaseModel):
    """Common behavior for public eval models."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Criterion(EvalsModel):
    """A natural-language requirement, typically consumed by an LLM judge."""

    description: NonEmptyString
    id: NonEmptyString | None = None
    weight: float = Field(default=1.0, gt=0)


class ArgumentMatch(StrEnum):
    """How expected tool arguments are compared with observed arguments."""

    SUBSET = "subset"
    EXACT = "exact"


class ToolConstraint(EvalsModel):
    """Constraints over matching calls to one tool.

    A shorthand string represents a required tool call. A forbidden tool is
    represented with ``min_calls=0`` and ``max_calls=0``.
    """

    name: NonEmptyString
    arguments: dict[str, Any] | None = None
    argument_match: ArgumentMatch = ArgumentMatch.SUBSET
    min_calls: int = Field(default=1, ge=0)
    max_calls: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_call_bounds(self) -> Self:
        if self.max_calls is not None and self.min_calls > self.max_calls:
            raise ValueError("min_calls cannot be greater than max_calls")
        return self


class Case(EvalsModel):
    """A single evaluation scenario."""

    id: NonEmptyString
    input: Any
    expected_output: Any = None
    criteria: list[Criterion] = Field(default_factory=list)
    expected_tools: list[ToolConstraint] = Field(default_factory=list)
    metadata: Metadata = Field(default_factory=dict)

    @field_validator("criteria", mode="before")
    @classmethod
    def normalize_criteria(cls, value: Any) -> Any:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("criteria must be a list")
        return [
            {"description": criterion} if isinstance(criterion, str) else criterion
            for criterion in value
        ]

    @field_validator("expected_tools", mode="before")
    @classmethod
    def normalize_tool_constraints(cls, value: Any) -> Any:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("expected_tools must be a list")
        return [
            {"name": constraint} if isinstance(constraint, str) else constraint
            for constraint in value
        ]

    @property
    def has_expected_output(self) -> bool:
        """Whether expected_output was supplied, including an explicit null."""

        return "expected_output" in self.model_fields_set

    def fingerprint(self) -> str:
        """Return a stable hash of the case's evaluation semantics.

        Identity and administrative metadata are intentionally excluded. The
        version in the prefix allows the canonical representation to evolve
        without silently treating fingerprints from different algorithms as
        equivalent.
        """

        try:
            serialized = self.model_dump(
                mode="json",
                include={
                    "input",
                    "expected_output",
                    "criteria",
                    "expected_tools",
                },
            )
            canonical = json.dumps(
                {
                    "input": serialized["input"],
                    "expected_output_present": self.has_expected_output,
                    "expected_output": serialized["expected_output"],
                    "criteria": serialized["criteria"],
                    "expected_tools": serialized["expected_tools"],
                },
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        except (PydanticSerializationError, TypeError, ValueError) as error:
            raise ValueError(
                f"case {self.id!r} cannot be fingerprinted; "
                "case values must be JSON-serializable"
            ) from error

        digest = hashlib.sha256(canonical).hexdigest()
        return f"case-v1:sha256:{digest}"


class Dataset(EvalsModel):
    """A named, optionally versioned collection of evaluation cases."""

    name: NonEmptyString
    cases: list[Case]
    version: NonEmptyString | None = None
    metadata: Metadata = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> Self:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                duplicates.add(case.id)
            seen.add(case.id)
        if duplicates:
            duplicate_list = ", ".join(sorted(duplicates))
            raise ValueError(f"case IDs must be unique; duplicates: {duplicate_list}")
        return self


class ToolCall(EvalsModel):
    """An observed call made by the target."""

    name: NonEmptyString
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: NonEmptyString | None = None
    metadata: Metadata = Field(default_factory=dict)


class ErrorInfo(EvalsModel):
    """A serializable error captured while invoking a target or grader."""

    type: NonEmptyString
    message: str
    traceback: str | None = None


class InvocationResult(EvalsModel):
    """Raw observations captured from one target invocation."""

    output: Any = None
    tool_calls: list[ToolCall] | None = None
    error: ErrorInfo | None = None
    duration_ms: float = Field(default=0.0, ge=0)
    metadata: Metadata = Field(default_factory=dict)


class GradeStatus(StrEnum):
    """Possible outcomes from a grader."""

    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"
    ERROR = "error"


class Grade(EvalsModel):
    """The result produced by one grader."""

    grader: NonEmptyString
    status: GradeStatus
    score: float | None = Field(default=None, ge=0, le=1)
    reason: str | None = None
    details: Metadata = Field(default_factory=dict)
    error: ErrorInfo | None = None


class CaseStatus(StrEnum):
    """Overall outcome of evaluating one case."""

    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"
    ERROR = "error"


class CaseResult(EvalsModel):
    """An invocation and all grades produced for one case."""

    case_id: NonEmptyString
    case_fingerprint: NonEmptyString
    invocation: InvocationResult
    grades: list[Grade] = Field(default_factory=list)
    status: CaseStatus
    score: float | None = Field(default=None, ge=0, le=1)

    @property
    def passed(self) -> bool:
        return self.status is CaseStatus.PASS


class RunSummary(EvalsModel):
    """Aggregate counts and score for an evaluation run."""

    total: int = Field(ge=0)
    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    skipped: int = Field(default=0, ge=0)
    errors: int = Field(default=0, ge=0)
    score: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        classified = self.passed + self.failed + self.skipped + self.errors
        if classified != self.total:
            raise ValueError(
                "passed + failed + skipped + errors must equal total"
            )
        return self


class RunResult(EvalsModel):
    """Detailed and aggregate results from an evaluation run."""

    id: NonEmptyString
    dataset_name: NonEmptyString
    dataset_version: NonEmptyString | None = None
    started_at: datetime
    completed_at: datetime
    cases: list[CaseResult]
    summary: RunSummary
    metadata: Metadata = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_run(self) -> Self:
        if self.summary.total != len(self.cases):
            raise ValueError("summary.total must equal the number of case results")
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot be earlier than started_at")
        return self
