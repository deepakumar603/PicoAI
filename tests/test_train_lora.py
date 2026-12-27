import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.train_lora import (
    parse_qa_pairs,
    resolve_hub_repo_id,
    select_dataset_paths,
)


class ResolveHubRepoIdTests(unittest.TestCase):
    def test_uses_configured_repo_id_for_upload(self) -> None:
        self.assertEqual(
            resolve_hub_repo_id(True, " test-org/test-adapter "),
            "test-org/test-adapter",
        )

    def test_requires_repo_id_when_upload_is_enabled(self) -> None:
        with self.assertRaisesRegex(ValueError, "ADAPTER_REPO_ID"):
            resolve_hub_repo_id(True, "")

    def test_does_not_require_repo_id_when_upload_is_disabled(self) -> None:
        self.assertIsNone(resolve_hub_repo_id(False, ""))


class ParseQAPairsTests(unittest.TestCase):
    def test_parses_numbered_pairs_and_multiline_answers(self) -> None:
        generated = """Question 1: What is Angular?
Answer 1: A web framework.
It uses TypeScript.
Q2: What is React?
A2: A UI library.
"""
        self.assertEqual(
            parse_qa_pairs(generated),
            [
                ("What is Angular?", "A web framework. It uses TypeScript."),
                ("What is React?", "A UI library."),
            ],
        )

    def test_ignores_output_without_question_and_answer_labels(self) -> None:
        self.assertEqual(parse_qa_pairs("This is not structured Q&A."), [])


class SelectDatasetPathsTests(unittest.TestCase):
    def test_discovers_all_json_and_jsonl_files_recursively(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            nested_dir = data_dir / "backend"
            nested_dir.mkdir()
            angular = data_dir / "angular.jsonl"
            java = nested_dir / "java.json"
            (data_dir / "guide.pdf").touch()
            angular.touch()
            java.touch()

            self.assertEqual(select_dataset_paths(data_dir, None), [angular, java])

    def test_explicit_names_select_only_requested_datasets(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            angular = data_dir / "angular.jsonl"
            react = data_dir / "react.json"
            angular.touch()
            react.touch()

            self.assertEqual(
                select_dataset_paths(data_dir, ["angular", "react.json"]),
                [angular, react],
            )


if __name__ == "__main__":
    unittest.main()
