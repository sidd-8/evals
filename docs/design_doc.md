# Evals Library Design

## Status

This document describes the initial direction for the library. It is a living
design document and should be updated as decisions are made and features are
implemented.

The repository currently contains a minimal Python project scaffold. The eval
data model, runtime, graders, and reporting described below are not yet
implemented.

## Goal

Build a Python library that supplies the common infrastructure required to
evaluate an arbitrary system.

Library users provide:

1. A dataset containing evaluation cases.
2. A Python target that invokes the system under test.
3. One or more graders that define how results should be scored.

The library:

1. Loads and validates the dataset.
2. Invokes the target for each case.
3. Captures the observable result of each invocation.
4. Runs the selected graders.
5. Aggregates case results into a run result.
6. Produces useful machine-readable and human-readable reports.

The system under test may be an LLM workflow, agent, ordinary Python function,
HTTP client, or any other system accessible through a Python callable.

## Scope and Ownership

The user owns:

- The application or system under test.
- The LLM workflow, prompts, models, agent loop, and tool execution, when
  applicable.
- The target adapter used to invoke that system.
- The evaluation data.
- The choice and configuration of graders.
- Any application-specific graders.
- Which internal observations, such as tool calls, are exposed to the library.

The library owns:

- Dataset parsing, normalization, and validation.
- Sync and async target invocation.
- Execution controls such as concurrency and timeouts.
- Capture of externally observable facts such as output, duration, and errors.
- A contract through which targets can provide richer observations.
- Grader orchestration.
- Result aggregation.
- Reporting and serialization.
- A set of reusable deterministic graders.
- Eventually, optional LLM-based graders and framework adapters.

The core library should not require users to build their application with a
particular model provider or agent framework.

## Conceptual Flow

```text
Dataset
  |
  +-- Case + Target --> InvocationResult
                            |
                            +-- Graders --> Grades
                                              |
                                              +-- CaseResult

All CaseResults --------------------------------> RunResult
```

The stages should remain distinct:

1. Produce an output.
2. Observe the invocation.
3. Grade the observations.

This separation allows an invocation to be stored and re-graded without
rerunning the target.

## Core Data Model

The following names and exact field types are provisional.

### Dataset

A named and optionally versioned collection of cases.

```python
class Dataset:
    name: str
    version: str | None
    cases: list[Case]
    metadata: dict[str, object]
```

Datasets should be loadable from Python, JSON, and YAML.

JSON and YAML datasets can be loaded from UTF-8 files:

```python
from evals import load_dataset, load_json_dataset, load_yaml_dataset

dataset = load_dataset("insurance_cases.yaml")

# Explicit format-specific APIs are also available.
json_dataset = load_json_dataset("insurance_cases.json")
yaml_dataset = load_yaml_dataset("insurance_cases.yml")
```

Loading errors include the source path and a compact parse or validation
location. The original exception remains available as the error's chained
cause. YAML is parsed with `safe_load`; comments are supported and discarded
during parsing.

### Case

A single evaluation scenario.

```python
class Case:
    id: str
    input: object
    expected_output: object | None
    criteria: list[Criterion]
    expected_tools: list[ToolConstraint]
    metadata: dict[str, object]
```

`input` and `expected_output` must support structured data rather than being
limited to strings. `expected_output` is optional because some cases may be
graded without a canonical answer.

### Criteria

Criteria are natural-language instructions intended primarily for an LLM judge.
For example:

```yaml
criteria:
  - Must contain a valid Insurance block.
  - Must not expose an internal policy identifier.
```

Criteria are a list so each requirement can eventually be scored and explained
independently. Deterministic graders need not use this field.

### Expected Tool Constraints

`expected_tools` describes constraints over acceptable observed tool calls. It
does not necessarily prescribe one exact execution trace.

The initial constraint model should be able to express:

- Required and forbidden tools.
- Exact or partial argument matching.
- Minimum and maximum call counts.
- Whether additional calls are allowed.
- Optionally, call ordering.

The external format should support a concise shorthand:

```yaml
expected_tools:
  - lookup_customer
  - name: get_active_insurance
    arguments:
      status: active
    min_calls: 1
    max_calls: 1
```

String entries should be normalized internally into required tool constraints.
The precise matching semantics still need to be designed.

### Target

A target is a user-provided Python callable pointing to the system under test.
It may be synchronous or asynchronous.

Simple targets may return a plain value:

```python
def target(case_input):
    return application.run(case_input)
```

Targets that expose richer observations may return an `InvocationResult`:

```python
async def target(case_input):
    run = await agent.run(case_input)
    return InvocationResult(
        output=run.output,
        tool_calls=normalize_tool_calls(run.tool_calls),
    )
```

A later context-based API may let targets record observations while running:

```python
async def target(case_input, context):
    # The application can call context.record_tool_call(...) from its hooks.
    ...
```

Plain return values will be normalized to `InvocationResult(output=value)`.

The initial invocation API is async:

```python
from evals import invoke_target

invocation = await invoke_target(target, case.input)
```

It accepts both synchronous and asynchronous one-argument callables. It also
handles a synchronous callable that returns an awaitable. The library records
wall-clock duration and replaces any `duration_ms` supplied in a rich target
result so that this field has consistent semantics.

Ordinary target exceptions are captured as `ErrorInfo`. Cancellation,
`KeyboardInterrupt`, and `SystemExit` propagate rather than being converted
into evaluation data. Synchronous targets currently execute in the event-loop
thread; thread offloading can be added as an explicit runtime policy when
concurrency is implemented.

### InvocationResult

The raw observation produced by invoking the target for one case. It is not
itself a score.

```python
class InvocationResult:
    output: object | None
    tool_calls: list[ToolCall] | None
    error: ErrorInfo | None
    duration_ms: float
    metadata: dict[str, object]
```

The distinction between `None` and an empty list for optional observations is
important:

- `tool_calls=None`: tool calls were not observable.
- `tool_calls=[]`: tool calls were observable and none occurred.

An arbitrary Python callable is a black box. The library can always observe its
returned output, elapsed time, and raised errors, but it cannot infer internal
tool activity. Users must explicitly return or record tool-call observations,
or use a future framework adapter.

The observation model may later grow to include messages, token usage, cost,
provider traces, or other artifacts.

### Grader

A grader evaluates a case and its invocation result.

```python
class Grader(Protocol):
    name: str

    def grade(
        self,
        case: Case,
        invocation: InvocationResult,
    ) -> Grade | Awaitable[Grade]:
        ...
```

The library supports both sync and async user-defined graders through an async
invocation boundary:

```python
from evals import invoke_grader

grade = await invoke_grader(grader, case, invocation)
```

Graders must return a `Grade` attributed to their declared `name`. Invalid
returns, attribution mismatches, and ordinary grader exceptions are isolated as
`ERROR` grades containing structured `ErrorInfo`. Cancellation and
process-control exceptions propagate.

Initial graders should be deterministic. Candidate built-ins include:

- Exact output match. Implemented as a recursive, type-strict comparison.
- Structured or partial output match.
- JSON Schema validation.
- Text containment or regular-expression matching.
- Tool-constraint validation. Implemented with recursive subset or exact
  argument matching and minimum/maximum call counts.

`ExactMatchGrader` skips a case without `expected_output`, including the
important distinction between an omitted expectation and an explicit `null`.
A target error fails an expected output comparison.

`ToolConstraintGrader` skips a case without constraints or without observable
tool calls. Each constraint is evaluated independently; calls are not allocated
between constraints. Additional calls are allowed unless constrained
explicitly. A name-only constraint matches every observed call with that tool
name. Subset argument matching recurses through mappings, while lists and
scalar values are compared exactly and type-strictly.

An LLM judge can later implement the same grader interface and use a case's
criteria.

Graders are selected explicitly by the user. The presence of
`expected_tools` does not automatically enable tool grading.

### Grade

A grader result should communicate applicability and operational failures in
addition to pass or fail.

```python
class GradeStatus(Enum):
    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"
    ERROR = "error"


class Grade:
    grader: str
    status: GradeStatus
    score: float | None
    reason: str | None
    details: dict[str, object]
    error: ErrorInfo | None
```

For a tool-constraint grader:

- `PASS` means observed tool calls satisfy the constraints.
- `FAIL` means observed tool calls violate the constraints.
- `SKIPPED` means the target did not expose tool-call observations.
- `ERROR` means the grader could not execute correctly.

Missing observations must not be interpreted as an empty observation.

### CaseResult and RunResult

`CaseResult` combines what happened with how it was graded:

```python
class CaseResult:
    case_id: str
    case_fingerprint: str
    invocation: InvocationResult
    grades: list[Grade]
    status: CaseStatus
    score: float | None
```

`case_fingerprint` is a derived, versioned SHA-256 hash of the case's evaluation
semantics. It includes `input`, the presence and value of `expected_output`,
`criteria`, and `expected_tools`. It excludes the case ID and administrative
metadata. This allows comparisons between runs to distinguish unchanged cases
from cases that reused an ID after their definition changed.

Fingerprinting requires the semantic case values to be JSON-serializable. The
canonical representation sorts object keys, rejects non-finite numbers, and
uses an algorithm-version prefix so the representation can evolve without
silently comparing incompatible hashes.

`RunResult` contains all case results and aggregate statistics:

```python
class RunResult:
    id: str
    dataset_name: str
    dataset_version: str | None
    started_at: datetime
    completed_at: datetime
    cases: list[CaseResult]
    summary: RunSummary
```

The sequential runner uses mutually exclusive case outcomes:

- `ERROR` when target invocation failed or any grader errored.
- `FAIL` when at least one grader failed and no error occurred.
- `PASS` when at least one grader passed and no grader failed or errored.
- `SKIPPED` when no graders ran or every grader skipped.

A case score is the arithmetic mean of its available grader scores. A run score
is the arithmetic mean of available case scores. Skipped or errored grades with
no numeric score do not contribute to the mean. The detailed statuses and
counts remain authoritative; the aggregate score is a convenience.

## Proposed User Experience

The intended high-level API is approximately:

```python
result = await evaluate(
    dataset="insurance_cases.yaml",
    target=my_target,
    graders=[
        ExactMatchGrader(),
        ToolConstraintGrader(),
    ],
)
```

The API accepts an already constructed `Dataset` or a JSON/YAML dataset path.
Cases, and their graders, currently run sequentially in dataset/configuration
order. A convenient synchronous entry point may wrap the async-first runtime.

Example dataset:

```yaml
name: insurance-agent
version: "1"

cases:
  - id: active-insurance
    input:
      customer_id: "123"
    expected_output:
      status: active
    criteria:
      - Must contain a valid Insurance block.
    expected_tools:
      - name: get_active_insurance
        arguments:
          customer_id: "123"
        min_calls: 1
        max_calls: 1
```

The complete example can be run from the repository root:

```shell
uv run python examples/insurance_eval.py
```

## Requirements

### Initial Requirements

- Python-first library.
- Support CPython 3.11 through 3.14, with Python 3.14 used for local
  development.
- Structured, typed models for datasets, cases, observations, grades, and
  results.
- Python, JSON, and YAML dataset support.
- Structured inputs and expected outputs.
- Optional natural-language criteria.
- Optional tool-call constraints.
- Sync and async targets.
- Plain-value and rich-result target return forms.
- Sync and async graders.
- Explicit grader selection.
- Deterministic built-in graders.
- Per-case error isolation: one target or grader failure should not erase the
  rest of the run.
- Machine-readable results with clear pass, fail, skipped, and error states.
- Re-grading of saved invocation results without re-invoking the target.

### Likely Runtime Requirements

- Configurable concurrency.
- Per-invocation and possibly per-grader timeouts.
- Deterministic result ordering even when cases run concurrently.
- Run and case metadata.
- Useful validation errors that identify the dataset and case.
- Result serialization.
- Summary statistics.

Retries need careful treatment. Automatically retrying a nondeterministic
target can change evaluation semantics, so retries should be explicit and
recorded if supported.

### Future Requirements

- LLM-as-a-judge grader using `criteria`.
- Optional adapters for popular agent frameworks.
- Rich trace, message, token, and cost observations.
- CLI execution.
- Multiple report formats.
- Dataset filtering, sampling, and repetitions.
- Baseline comparison and regression detection.
- Caching and resumable runs.

## Design Principles

1. **Framework agnostic:** the core must not depend on a particular LLM,
   provider, or agent framework.
2. **Simple by default:** returning a plain Python value should be sufficient
   for an output-only evaluation.
3. **Progressively richer observation:** users may opt into tool or trace
   grading by exposing additional observations.
4. **Explicit scoring:** users choose graders; dataset fields do not silently
   activate scoring behavior.
5. **Honest applicability:** unavailable observations result in a skipped or
   otherwise non-applicable grade, not a false failure or success.
6. **Composable graders:** deterministic, custom, and LLM-based graders share
   one contract.
7. **Serializable boundaries:** cases, invocation results, grades, and run
   results should be persistable where practical.
8. **Re-grade without rerun:** observation capture and scoring remain separate.

## Implementation Status

### Implemented

- Minimal Python package/project scaffold.
- Initial design documented here.
- Pydantic-based public data models for datasets, cases, criteria, tool
  constraints, invocation observations, grades, case results, and run results.
- String shorthand normalization for criteria and expected tools.
- Validation for unique case IDs, tool call bounds, summary counts, and
  normalized scores.
- Distinction between an omitted expected output and an explicitly expected
  `null`.
- Distinction between unobserved tool calls and an observed empty tool-call
  list.
- Versioned deterministic case fingerprints for reliable cross-run comparison.
- JSON serialization and validation through the model API.
- UTF-8 JSON dataset file loading with path-aware parse and validation errors.
- Safe UTF-8 YAML dataset loading, including comments and multiline strings.
- Extension-based JSON/YAML dataset loading.
- Sync and async target invocation with plain-value and rich-result
  normalization, duration measurement, and exception capture.
- Runtime-checkable sync/async grader contract with isolated error grades.
- Exact-match and tool-constraint deterministic graders.
- Sequential `evaluate()` pipeline with run identity, timestamps, case
  fingerprints, mutually exclusive outcomes, and summary aggregation.
- End-to-end YAML insurance evaluation example.
- Installable Python package metadata.
- Initial model unit tests.

### Pending: Runtime Hardening

- Async concurrency with stable output ordering.
- Timeouts and cancellation behavior.
- Explicit retry policy and attempt history.
- Sync convenience API.
- Saved invocation/result format and re-grading API.
- Better reports and CLI support.

### Pending: Extensions

- LLM judge grader.
- Framework-specific observation adapters.
- Additional deterministic graders.
- Trace, token, and cost observations.
- Baseline and regression workflows.

## Open Questions

1. What exact semantics should tool argument matching use: exact, subset,
   JSONPath, predicates, or selectable match modes?
2. How should ordered tool constraints and additional tool calls be expressed?
3. Can graders be marked as required independently of the current case outcome
   aggregation rules?
4. What is the serialization format for arbitrary Python outputs and metadata?
5. Should target context/event recording be part of the first release or follow
   the explicit `InvocationResult` return contract?
6. What should the package be named to avoid confusion with other projects
    named `evals`?

## Non-Goals for the Initial Version

- Owning or implementing the user's LLM/agent workflow.
- Requiring a particular model provider or agent framework.
- Automatically discovering internal tool calls from arbitrary Python code.
- Providing a hosted evaluation service.
- Building a full experiment-tracking platform.
- Treating every evaluation as an LLM-judge problem.
