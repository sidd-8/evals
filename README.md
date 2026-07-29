# evals

Framework-agnostic evaluation infrastructure for Python systems.

Users provide a JSON/YAML dataset, a Python target, and graders. The library
invokes each case, captures observations, runs the graders, and returns detailed
case and run results.

```python
from evals import ExactMatchGrader, ToolConstraintGrader, evaluate

result = await evaluate(
    dataset="examples/insurance_cases.yaml",
    target=my_target,
    graders=[
        ExactMatchGrader(),
        ToolConstraintGrader(),
    ],
)
```

Run the complete example:

```shell
uv run python examples/insurance_eval.py
```

See [the design document](docs/design_doc.md) for the current architecture,
requirements, implementation status, and pending work.
