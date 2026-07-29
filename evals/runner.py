"""Sequential evaluation runner."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias
from uuid import uuid4

from .graders import Grader, invoke_grader
from .loaders import load_dataset
from .models import (
    CaseResult,
    CaseStatus,
    Dataset,
    Grade,
    GradeStatus,
    RunResult,
    RunSummary,
)
from .targets import Target, invoke_target

DatasetSource: TypeAlias = Dataset | str | Path


async def evaluate(
    dataset: DatasetSource,
    target: Target,
    graders: Sequence[Grader],
) -> RunResult:
    """Evaluate every dataset case sequentially in dataset order."""

    loaded_dataset = load_dataset(dataset) if not isinstance(dataset, Dataset) else dataset
    configured_graders = tuple(graders)
    _validate_unique_grader_names(configured_graders)
    fingerprints = {
        case.id: case.fingerprint() for case in loaded_dataset.cases
    }

    started_at = datetime.now(timezone.utc)
    case_results: list[CaseResult] = []

    for case in loaded_dataset.cases:
        invocation = await invoke_target(target, case.input)
        grades = [
            await invoke_grader(grader, case, invocation)
            for grader in configured_graders
        ]
        case_results.append(
            CaseResult(
                case_id=case.id,
                case_fingerprint=fingerprints[case.id],
                invocation=invocation,
                grades=grades,
                status=_case_status(invocation.error is not None, grades),
                score=_mean_grade_score(grades),
            )
        )

    completed_at = datetime.now(timezone.utc)
    return RunResult(
        id=str(uuid4()),
        dataset_name=loaded_dataset.name,
        dataset_version=loaded_dataset.version,
        started_at=started_at,
        completed_at=completed_at,
        cases=case_results,
        summary=_summarize(case_results),
    )


def _validate_unique_grader_names(graders: Sequence[Grader]) -> None:
    names = [grader.name for grader in graders]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            "grader names must be unique; duplicates: " + ", ".join(duplicates)
        )


def _case_status(target_errored: bool, grades: list[Grade]) -> CaseStatus:
    if target_errored or any(grade.status is GradeStatus.ERROR for grade in grades):
        return CaseStatus.ERROR
    if any(grade.status is GradeStatus.FAIL for grade in grades):
        return CaseStatus.FAIL
    if any(grade.status is GradeStatus.PASS for grade in grades):
        return CaseStatus.PASS
    return CaseStatus.SKIPPED


def _mean_grade_score(grades: list[Grade]) -> float | None:
    scores = [grade.score for grade in grades if grade.score is not None]
    return sum(scores) / len(scores) if scores else None


def _summarize(case_results: list[CaseResult]) -> RunSummary:
    scores = [result.score for result in case_results if result.score is not None]
    return RunSummary(
        total=len(case_results),
        passed=sum(result.status is CaseStatus.PASS for result in case_results),
        failed=sum(result.status is CaseStatus.FAIL for result in case_results),
        skipped=sum(result.status is CaseStatus.SKIPPED for result in case_results),
        errors=sum(result.status is CaseStatus.ERROR for result in case_results),
        score=sum(scores) / len(scores) if scores else None,
    )
