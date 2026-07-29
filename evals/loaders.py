"""Dataset loading APIs."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from pydantic import ValidationError
import yaml

from .models import Dataset

PathLike: TypeAlias = str | Path


class DatasetLoadError(ValueError):
    """Raised when a dataset file cannot be read, parsed, or validated."""

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"could not load dataset from {path}: {reason}")


def load_dataset(path: PathLike) -> Dataset:
    """Load a dataset from a JSON or YAML file based on its extension."""

    dataset_path = Path(path)
    suffix = dataset_path.suffix.lower()
    if suffix == ".json":
        return load_json_dataset(dataset_path)
    if suffix in {".yaml", ".yml"}:
        return load_yaml_dataset(dataset_path)
    raise DatasetLoadError(
        dataset_path,
        f"unsupported file extension {suffix or '<none>'!r}; "
        "expected .json, .yaml, or .yml",
    )


def load_json_dataset(path: PathLike) -> Dataset:
    """Load and validate a UTF-8 JSON dataset from ``path``.

    The returned dataset has the same normalization and validation behavior as
    ``Dataset.model_validate``. The original exception is retained as the
    chained cause for callers that need structured validation details.
    """

    dataset_path = Path(path)

    try:
        content = dataset_path.read_bytes()
    except OSError as error:
        raise DatasetLoadError(dataset_path, str(error)) from error

    try:
        return Dataset.model_validate_json(content)
    except ValidationError as error:
        raise DatasetLoadError(dataset_path, _validation_reason(error)) from error


def load_yaml_dataset(path: PathLike) -> Dataset:
    """Safely load and validate a UTF-8 YAML dataset from ``path``."""

    dataset_path = Path(path)

    try:
        content = dataset_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise DatasetLoadError(dataset_path, str(error)) from error

    try:
        payload = yaml.safe_load(content)
    except yaml.YAMLError as error:
        raise DatasetLoadError(dataset_path, _yaml_reason(error)) from error

    try:
        return Dataset.model_validate(payload)
    except ValidationError as error:
        raise DatasetLoadError(dataset_path, _validation_reason(error)) from error


def _validation_reason(error: ValidationError) -> str:
    """Return a compact summary while preserving full details on ``__cause__``."""

    issues = error.errors(include_url=False)
    if not issues:
        return str(error)

    issue = issues[0]
    location = ".".join(str(part) for part in issue["loc"]) or "<document>"
    extra = len(issues) - 1
    suffix = f" (and {extra} more error{'s' if extra != 1 else ''})" if extra else ""
    return f"{location}: {issue['msg']}{suffix}"


def _yaml_reason(error: yaml.YAMLError) -> str:
    problem = getattr(error, "problem", None)
    mark = getattr(error, "problem_mark", None)
    if mark is not None:
        message = problem or str(error).splitlines()[0]
        return f"line {mark.line + 1}, column {mark.column + 1}: {message}"
    return str(error)
