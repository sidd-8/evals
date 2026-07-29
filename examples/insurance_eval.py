"""Run a small end-to-end evaluation from a YAML dataset."""

from __future__ import annotations

import asyncio
from pathlib import Path

from evals import (
    ExactMatchGrader,
    InvocationResult,
    ToolCall,
    ToolConstraintGrader,
    evaluate,
)


async def insurance_target(case_input):
    customer_id = case_input["customer_id"]
    status = "active" if customer_id == "123" else "not_found"
    return InvocationResult(
        output={"customer_id": customer_id, "status": status},
        tool_calls=[
            ToolCall(
                name="get_active_insurance",
                arguments={"customer_id": customer_id},
            )
        ],
    )


async def main() -> None:
    dataset_path = Path(__file__).with_name("insurance_cases.yaml")
    result = await evaluate(
        dataset=dataset_path,
        target=insurance_target,
        graders=[
            ExactMatchGrader(),
            ToolConstraintGrader(),
        ],
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
