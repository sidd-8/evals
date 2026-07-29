import asyncio
import unittest

from evals import (
    Case,
    Grade,
    GradeStatus,
    Grader,
    InvocationResult,
    invoke_grader,
)


class PassingSyncGrader:
    name = "passing-sync"

    def grade(self, case, invocation):
        passed = invocation.output == case.expected_output
        return Grade(
            grader=self.name,
            status=GradeStatus.PASS if passed else GradeStatus.FAIL,
            score=float(passed),
        )


class PassingAsyncGrader:
    name = "passing-async"

    async def grade(self, case, invocation):
        await asyncio.sleep(0)
        return Grade(
            grader=self.name,
            status=GradeStatus.PASS,
            score=1,
            details={"case_id": case.id, "output": invocation.output},
        )


class GraderContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.case = Case(id="case", input="hello", expected_output="world")
        self.invocation = InvocationResult(output="world")

    async def test_sync_grader_satisfies_runtime_protocol(self) -> None:
        grader = PassingSyncGrader()

        result = await invoke_grader(grader, self.case, self.invocation)

        self.assertIsInstance(grader, Grader)
        self.assertEqual(result.status, GradeStatus.PASS)
        self.assertEqual(result.score, 1)

    async def test_awaits_async_grader(self) -> None:
        result = await invoke_grader(
            PassingAsyncGrader(),
            self.case,
            self.invocation,
        )

        self.assertEqual(result.status, GradeStatus.PASS)
        self.assertEqual(result.details["case_id"], "case")

    async def test_converts_grader_exception_to_error_grade(self) -> None:
        class BrokenGrader:
            name = "broken"

            def grade(self, case, invocation):
                raise RuntimeError("cannot score output")

        result = await invoke_grader(
            BrokenGrader(),
            self.case,
            self.invocation,
        )

        self.assertEqual(result.grader, "broken")
        self.assertEqual(result.status, GradeStatus.ERROR)
        self.assertIsNone(result.score)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error.type, "RuntimeError")
        self.assertIn("cannot score output", result.reason)

    async def test_converts_invalid_return_to_error_grade(self) -> None:
        class BooleanGrader:
            name = "boolean"

            def grade(self, case, invocation):
                return True

        result = await invoke_grader(
            BooleanGrader(),
            self.case,
            self.invocation,
        )

        self.assertEqual(result.status, GradeStatus.ERROR)
        self.assertEqual(result.error.type, "TypeError")
        self.assertIn("must return Grade", result.reason)

    async def test_converts_attribution_mismatch_to_error_grade(self) -> None:
        class MismatchedGrader:
            name = "configured-name"

            def grade(self, case, invocation):
                return Grade(grader="different-name", status=GradeStatus.PASS)

        result = await invoke_grader(
            MismatchedGrader(),
            self.case,
            self.invocation,
        )

        self.assertEqual(result.grader, "configured-name")
        self.assertEqual(result.status, GradeStatus.ERROR)
        self.assertEqual(result.error.type, "ValueError")

    async def test_propagates_cancellation(self) -> None:
        class CancelledGrader:
            name = "cancelled"

            async def grade(self, case, invocation):
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await invoke_grader(
                CancelledGrader(),
                self.case,
                self.invocation,
            )


if __name__ == "__main__":
    unittest.main()
