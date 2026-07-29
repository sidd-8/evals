import unittest
from datetime import timezone

from evals import (
    Case,
    CaseStatus,
    Dataset,
    ExactMatchGrader,
    Grade,
    GradeStatus,
    InvocationResult,
    ToolCall,
    ToolConstraintGrader,
    evaluate,
)


class SequentialRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_evaluates_cases_in_order_and_builds_summary(self) -> None:
        dataset = Dataset(
            name="insurance",
            version="1",
            cases=[
                Case(
                    id="passing",
                    input={"result": "active"},
                    expected_output="active",
                ),
                Case(
                    id="failing",
                    input={"result": "inactive"},
                    expected_output="active",
                ),
                Case(id="skipped", input={"result": "unknown"}),
            ],
        )
        invoked = []

        def target(case_input):
            invoked.append(case_input["result"])
            return case_input["result"]

        result = await evaluate(dataset, target, [ExactMatchGrader()])

        self.assertEqual(invoked, ["active", "inactive", "unknown"])
        self.assertEqual(
            [case.status for case in result.cases],
            [CaseStatus.PASS, CaseStatus.FAIL, CaseStatus.SKIPPED],
        )
        self.assertEqual(
            [case.case_id for case in result.cases],
            ["passing", "failing", "skipped"],
        )
        self.assertEqual(result.summary.total, 3)
        self.assertEqual(result.summary.passed, 1)
        self.assertEqual(result.summary.failed, 1)
        self.assertEqual(result.summary.skipped, 1)
        self.assertEqual(result.summary.errors, 0)
        self.assertEqual(result.summary.score, 0.5)

    async def test_records_run_identity_timestamps_and_fingerprints(self) -> None:
        case = Case(id="case", input="hello", expected_output="world")
        dataset = Dataset(name="example", version="2026-07", cases=[case])

        result = await evaluate(dataset, lambda _: "world", [ExactMatchGrader()])

        self.assertEqual(result.dataset_name, "example")
        self.assertEqual(result.dataset_version, "2026-07")
        self.assertRegex(
            result.id,
            r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-"
            r"[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
        )
        self.assertIs(result.started_at.tzinfo, timezone.utc)
        self.assertIs(result.completed_at.tzinfo, timezone.utc)
        self.assertGreaterEqual(result.completed_at, result.started_at)
        self.assertEqual(result.cases[0].case_fingerprint, case.fingerprint())

    async def test_target_error_marks_case_as_error(self) -> None:
        dataset = Dataset(
            name="example",
            cases=[Case(id="case", input="hello", expected_output="world")],
        )

        def target(_):
            raise RuntimeError("target unavailable")

        result = await evaluate(dataset, target, [ExactMatchGrader()])

        self.assertEqual(result.cases[0].status, CaseStatus.ERROR)
        self.assertFalse(result.cases[0].passed)
        self.assertEqual(result.summary.errors, 1)
        self.assertEqual(result.cases[0].grades[0].status, GradeStatus.FAIL)

    async def test_grader_error_marks_case_as_error_and_continues(self) -> None:
        class SometimesBrokenGrader:
            name = "sometimes-broken"

            def grade(self, case, invocation):
                if case.id == "first":
                    raise RuntimeError("grader failed")
                return Grade(
                    grader=self.name,
                    status=GradeStatus.PASS,
                    score=1,
                )

        dataset = Dataset(
            name="example",
            cases=[
                Case(id="first", input=1),
                Case(id="second", input=2),
            ],
        )

        result = await evaluate(dataset, lambda value: value, [SometimesBrokenGrader()])

        self.assertEqual(
            [case.status for case in result.cases],
            [CaseStatus.ERROR, CaseStatus.PASS],
        )
        self.assertEqual(result.summary.errors, 1)
        self.assertEqual(result.summary.passed, 1)

    async def test_combines_output_and_tool_grades(self) -> None:
        dataset = Dataset(
            name="example",
            cases=[
                Case(
                    id="case",
                    input="input",
                    expected_output="active",
                    expected_tools=["lookup"],
                )
            ],
        )

        def target(_):
            return InvocationResult(
                output="active",
                tool_calls=[ToolCall(name="lookup")],
            )

        result = await evaluate(
            dataset,
            target,
            [ExactMatchGrader(), ToolConstraintGrader()],
        )

        self.assertEqual(result.cases[0].status, CaseStatus.PASS)
        self.assertEqual(result.cases[0].score, 1)
        self.assertEqual(result.summary.score, 1)

    async def test_no_graders_marks_cases_skipped(self) -> None:
        dataset = Dataset(
            name="example",
            cases=[Case(id="case", input="input")],
        )

        result = await evaluate(dataset, lambda _: "output", [])

        self.assertEqual(result.cases[0].status, CaseStatus.SKIPPED)
        self.assertIsNone(result.cases[0].score)
        self.assertEqual(result.summary.skipped, 1)
        self.assertIsNone(result.summary.score)

    async def test_rejects_duplicate_grader_names_before_invocation(self) -> None:
        dataset = Dataset(
            name="example",
            cases=[Case(id="case", input="input")],
        )
        invoked = False

        def target(_):
            nonlocal invoked
            invoked = True
            return "output"

        with self.assertRaisesRegex(
            ValueError,
            "grader names must be unique; duplicates: exact_match",
        ):
            await evaluate(
                dataset,
                target,
                [ExactMatchGrader(), ExactMatchGrader()],
            )

        self.assertFalse(invoked)

    async def test_validates_fingerprints_before_invoking_any_case(self) -> None:
        dataset = Dataset(
            name="example",
            cases=[
                Case(id="valid", input="input"),
                Case(id="not-serializable", input=object()),
            ],
        )
        invoked = False

        def target(_):
            nonlocal invoked
            invoked = True
            return "output"

        with self.assertRaisesRegex(
            ValueError,
            "case values must be JSON-serializable",
        ):
            await evaluate(dataset, target, [])

        self.assertFalse(invoked)


if __name__ == "__main__":
    unittest.main()
