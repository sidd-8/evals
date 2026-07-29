import tempfile
import unittest
from pathlib import Path

import yaml

from evals import DatasetLoadError, load_dataset, load_yaml_dataset


class YamlDatasetLoaderTests(unittest.TestCase):
    def test_loads_comments_multiline_criteria_and_shorthand(self) -> None:
        source = """\
# Comments make handwritten datasets easier to maintain.
name: insurance
version: "1"
cases:
  - id: active-policy
    input:
      customer_id: "123"
    expected_output:
      status: active
    criteria:
      - |
        Must contain a valid Insurance block.
        The policy status must be active.
    expected_tools:
      - lookup_customer
      - name: get_active_insurance
        arguments:
          status: active
"""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.yaml"
            path.write_text(source, encoding="utf-8")

            dataset = load_yaml_dataset(path)

        self.assertEqual(dataset.name, "insurance")
        self.assertIn(
            "The policy status must be active.",
            dataset.cases[0].criteria[0].description,
        )
        self.assertEqual(
            [constraint.name for constraint in dataset.cases[0].expected_tools],
            ["lookup_customer", "get_active_insurance"],
        )

    def test_generic_loader_supports_yml_extension(self) -> None:
        source = "name: example\ncases:\n  - id: first\n    input: hello\n"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.yml"
            path.write_text(source, encoding="utf-8")

            dataset = load_dataset(path)

        self.assertEqual(dataset.cases[0].input, "hello")

    def test_reports_yaml_syntax_location(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.yaml"
            path.write_text("name: example\ncases: [\n", encoding="utf-8")

            with self.assertRaisesRegex(
                DatasetLoadError,
                r"line \d+, column \d+",
            ) as raised:
                load_yaml_dataset(path)

        self.assertIsInstance(raised.exception.__cause__, yaml.YAMLError)

    def test_reports_model_validation_location(self) -> None:
        source = """\
name: insurance
cases:
  - id: case
    input: hello
    unexpected: true
"""

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text(source, encoding="utf-8")

            with self.assertRaisesRegex(
                DatasetLoadError,
                r"cases\.0\.unexpected: Extra inputs are not permitted",
            ):
                load_yaml_dataset(path)

    def test_generic_loader_rejects_unknown_extension(self) -> None:
        with self.assertRaisesRegex(
            DatasetLoadError,
            r"expected \.json, \.yaml, or \.yml",
        ):
            load_dataset("dataset.txt")


if __name__ == "__main__":
    unittest.main()
