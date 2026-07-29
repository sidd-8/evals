import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from evals import DatasetLoadError, load_json_dataset


class JsonDatasetLoaderTests(unittest.TestCase):
    def test_loads_and_normalizes_json_dataset(self) -> None:
        payload = {
            "name": "insurance",
            "version": "1",
            "cases": [
                {
                    "id": "active-policy",
                    "input": {"customer_id": "123"},
                    "expected_output": {"status": "active"},
                    "criteria": ["Must contain a valid Insurance block."],
                    "expected_tools": [
                        "lookup_customer",
                        {
                            "name": "get_active_insurance",
                            "arguments": {"status": "active"},
                        },
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            dataset = load_json_dataset(path)

        self.assertEqual(dataset.name, "insurance")
        self.assertEqual(
            dataset.cases[0].criteria[0].description,
            payload["cases"][0]["criteria"][0],
        )
        self.assertEqual(
            [constraint.name for constraint in dataset.cases[0].expected_tools],
            ["lookup_customer", "get_active_insurance"],
        )

    def test_reports_invalid_json_with_the_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text('{"name":', encoding="utf-8")

            with self.assertRaises(DatasetLoadError) as raised:
                load_json_dataset(path)

        self.assertEqual(raised.exception.path, path)
        self.assertIn("broken.json", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, ValidationError)

    def test_reports_nested_validation_location(self) -> None:
        payload = {
            "name": "insurance",
            "cases": [{"id": "case", "input": "hello", "unexpected": True}],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaisesRegex(
                DatasetLoadError,
                r"cases\.0\.unexpected: Extra inputs are not permitted",
            ):
                load_json_dataset(path)

    def test_reports_missing_file(self) -> None:
        path = Path("/definitely/not/a/dataset.json")

        with self.assertRaises(DatasetLoadError) as raised:
            load_json_dataset(path)

        self.assertEqual(raised.exception.path, path)
        self.assertIsInstance(raised.exception.__cause__, FileNotFoundError)


if __name__ == "__main__":
    unittest.main()
