import unittest

from pydantic import ValidationError

from evals import (
    ArgumentMatch,
    Case,
    Dataset,
    InvocationResult,
    ToolCall,
    ToolConstraint,
)


class CaseModelTests(unittest.TestCase):
    def test_normalizes_criteria_and_tool_shorthand(self) -> None:
        case = Case.model_validate(
            {
                "id": "insurance",
                "input": {"customer_id": "123"},
                "criteria": ["Must contain a valid Insurance block."],
                "expected_tools": [
                    "lookup_customer",
                    {
                        "name": "get_active_insurance",
                        "arguments": {"status": "active"},
                        "argument_match": "exact",
                    },
                ],
            }
        )

        self.assertEqual(
            case.criteria[0].description,
            "Must contain a valid Insurance block.",
        )
        self.assertEqual(case.expected_tools[0].name, "lookup_customer")
        self.assertEqual(
            case.expected_tools[1].argument_match,
            ArgumentMatch.EXACT,
        )

    def test_distinguishes_missing_expected_output_from_explicit_null(self) -> None:
        missing = Case(id="missing", input="hello")
        explicit_null = Case.model_validate(
            {"id": "null", "input": "hello", "expected_output": None}
        )

        self.assertFalse(missing.has_expected_output)
        self.assertTrue(explicit_null.has_expected_output)
        self.assertNotIn("expected_output", missing.model_dump(exclude_unset=True))
        self.assertIn("expected_output", explicit_null.model_dump(exclude_unset=True))

    def test_fingerprint_is_stable_and_excludes_identity_and_metadata(self) -> None:
        first = Case(
            id="first-id",
            input={"b": 2, "a": 1},
            expected_output={"status": "active"},
            criteria=["Must be active."],
            metadata={"owner": "team-a"},
        )
        equivalent = Case(
            id="second-id",
            input={"a": 1, "b": 2},
            expected_output={"status": "active"},
            criteria=["Must be active."],
            metadata={"owner": "team-b"},
        )

        self.assertEqual(first.fingerprint(), equivalent.fingerprint())
        self.assertRegex(
            first.fingerprint(),
            r"^case-v1:sha256:[0-9a-f]{64}$",
        )

    def test_fingerprint_changes_when_evaluation_semantics_change(self) -> None:
        original = Case(id="case", input="hello", expected_output="world")
        changed_input = Case(id="case", input="goodbye", expected_output="world")
        changed_expected = Case(id="case", input="hello", expected_output="earth")

        self.assertNotEqual(original.fingerprint(), changed_input.fingerprint())
        self.assertNotEqual(original.fingerprint(), changed_expected.fingerprint())

    def test_fingerprint_distinguishes_missing_output_from_explicit_null(self) -> None:
        missing = Case(id="case", input="hello")
        explicit_null = Case(id="case", input="hello", expected_output=None)

        self.assertNotEqual(missing.fingerprint(), explicit_null.fingerprint())

    def test_fingerprint_rejects_non_serializable_values(self) -> None:
        case = Case(id="case", input=object())

        with self.assertRaisesRegex(
            ValueError,
            "case values must be JSON-serializable",
        ):
            case.fingerprint()


class DatasetModelTests(unittest.TestCase):
    def test_rejects_duplicate_case_ids(self) -> None:
        with self.assertRaisesRegex(ValidationError, "duplicates: repeated"):
            Dataset(
                name="duplicate cases",
                cases=[
                    Case(id="repeated", input=1),
                    Case(id="repeated", input=2),
                ],
            )

    def test_round_trips_through_json(self) -> None:
        dataset = Dataset(
            name="insurance",
            version="1",
            cases=[
                Case(
                    id="active-policy",
                    input={"customer_id": "123"},
                    expected_output={"status": "active"},
                    expected_tools=["get_active_insurance"],
                )
            ],
        )

        restored = Dataset.model_validate_json(dataset.model_dump_json())

        self.assertEqual(restored, dataset)


class ToolModelTests(unittest.TestCase):
    def test_rejects_impossible_call_bounds(self) -> None:
        with self.assertRaisesRegex(
            ValidationError,
            "min_calls cannot be greater than max_calls",
        ):
            ToolConstraint(name="lookup", min_calls=2, max_calls=1)

    def test_preserves_unobserved_vs_observed_no_calls(self) -> None:
        unobserved = InvocationResult(output="ok")
        observed_none = InvocationResult(output="ok", tool_calls=[])
        observed_call = InvocationResult(
            output="ok",
            tool_calls=[ToolCall(name="lookup", arguments={"id": "123"})],
        )

        self.assertIsNone(unobserved.tool_calls)
        self.assertEqual(observed_none.tool_calls, [])
        self.assertEqual(observed_call.tool_calls[0].name, "lookup")


if __name__ == "__main__":
    unittest.main()
