import unittest

from evals import (
    Case,
    ErrorInfo,
    ExactMatchGrader,
    GradeStatus,
    InvocationResult,
    ToolCall,
    ToolConstraintGrader,
)


class ExactMatchGraderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.grader = ExactMatchGrader()

    def test_passes_type_strict_structured_match(self) -> None:
        case = Case(
            id="case",
            input="input",
            expected_output={"active": True, "policies": [{"id": 123}]},
        )
        invocation = InvocationResult(
            output={"policies": [{"id": 123}], "active": True}
        )

        grade = self.grader.grade(case, invocation)

        self.assertEqual(grade.status, GradeStatus.PASS)
        self.assertEqual(grade.score, 1)

    def test_fails_nested_bool_int_mismatch(self) -> None:
        case = Case(
            id="case",
            input="input",
            expected_output={"active": True},
        )
        invocation = InvocationResult(output={"active": 1})

        grade = self.grader.grade(case, invocation)

        self.assertEqual(grade.status, GradeStatus.FAIL)
        self.assertEqual(grade.score, 0)

    def test_skips_case_without_expected_output(self) -> None:
        grade = self.grader.grade(
            Case(id="case", input="input"),
            InvocationResult(output=None),
        )

        self.assertEqual(grade.status, GradeStatus.SKIPPED)
        self.assertIsNone(grade.score)

    def test_explicit_null_is_gradable(self) -> None:
        grade = self.grader.grade(
            Case(id="case", input="input", expected_output=None),
            InvocationResult(output=None),
        )

        self.assertEqual(grade.status, GradeStatus.PASS)

    def test_target_error_is_a_failed_expectation(self) -> None:
        grade = self.grader.grade(
            Case(id="case", input="input", expected_output="output"),
            InvocationResult(
                error=ErrorInfo(type="RuntimeError", message="target failed")
            ),
        )

        self.assertEqual(grade.status, GradeStatus.FAIL)
        self.assertIn("RuntimeError: target failed", grade.reason)


class ToolConstraintGraderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.grader = ToolConstraintGrader()

    def test_passes_recursive_subset_and_allows_extra_calls(self) -> None:
        case = Case(
            id="case",
            input="input",
            expected_tools=[
                {
                    "name": "lookup",
                    "arguments": {"filter": {"status": "active"}},
                    "min_calls": 1,
                    "max_calls": 1,
                }
            ],
        )
        invocation = InvocationResult(
            tool_calls=[
                ToolCall(name="unrelated"),
                ToolCall(
                    name="lookup",
                    arguments={
                        "customer_id": "123",
                        "filter": {"status": "active", "region": "US"},
                    },
                ),
            ]
        )

        grade = self.grader.grade(case, invocation)

        self.assertEqual(grade.status, GradeStatus.PASS)
        self.assertEqual(grade.score, 1)
        self.assertEqual(
            grade.details["constraints"][0]["matched_call_indices"],
            [1],
        )

    def test_exact_arguments_reject_additional_keys(self) -> None:
        case = Case(
            id="case",
            input="input",
            expected_tools=[
                {
                    "name": "lookup",
                    "arguments": {"status": "active"},
                    "argument_match": "exact",
                }
            ],
        )
        invocation = InvocationResult(
            tool_calls=[
                ToolCall(
                    name="lookup",
                    arguments={"status": "active", "region": "US"},
                )
            ]
        )

        grade = self.grader.grade(case, invocation)

        self.assertEqual(grade.status, GradeStatus.FAIL)
        self.assertEqual(grade.details["constraints"][0]["matched_calls"], 0)

    def test_supports_forbidden_tool_constraint(self) -> None:
        case = Case(
            id="case",
            input="input",
            expected_tools=[{"name": "delete_policy", "min_calls": 0, "max_calls": 0}],
        )

        absent = self.grader.grade(case, InvocationResult(tool_calls=[]))
        present = self.grader.grade(
            case,
            InvocationResult(tool_calls=[ToolCall(name="delete_policy")]),
        )

        self.assertEqual(absent.status, GradeStatus.PASS)
        self.assertEqual(present.status, GradeStatus.FAIL)

    def test_reports_partial_constraint_score(self) -> None:
        case = Case(
            id="case",
            input="input",
            expected_tools=["lookup_customer", "get_policy"],
        )
        invocation = InvocationResult(
            tool_calls=[ToolCall(name="lookup_customer")]
        )

        grade = self.grader.grade(case, invocation)

        self.assertEqual(grade.status, GradeStatus.FAIL)
        self.assertEqual(grade.score, 0.5)
        self.assertEqual(
            [result["passed"] for result in grade.details["constraints"]],
            [True, False],
        )

    def test_skips_when_case_has_no_tool_expectations(self) -> None:
        grade = self.grader.grade(
            Case(id="case", input="input"),
            InvocationResult(tool_calls=[]),
        )

        self.assertEqual(grade.status, GradeStatus.SKIPPED)

    def test_skips_when_tool_calls_were_not_observed(self) -> None:
        grade = self.grader.grade(
            Case(id="case", input="input", expected_tools=["lookup"]),
            InvocationResult(tool_calls=None),
        )

        self.assertEqual(grade.status, GradeStatus.SKIPPED)
        self.assertIn("did not expose", grade.reason)


if __name__ == "__main__":
    unittest.main()
