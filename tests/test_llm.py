import os
import unittest
from unittest.mock import patch

from app.config import Settings
from app.llm import load_adapter


class LoadAdapterTests(unittest.TestCase):
    @patch.dict(os.environ, {"HUGGINGFACE_API_KEY": "test-token"}, clear=True)
    def test_reads_hugging_face_api_key_environment_name(self) -> None:
        settings = Settings(_env_file=None)

        self.assertEqual(settings.hf_token, "test-token")

    @patch("peft.PeftModel.from_pretrained")
    def test_loads_hugging_face_repository_with_token(self, from_pretrained) -> None:
        base_model = object()
        adapter_model = object()
        from_pretrained.return_value = adapter_model
        settings = Settings(
            _env_file=None,
            adapter_repo_id="test-org/test-adapter",
            hf_token="test-token",
        )

        result = load_adapter(base_model, settings)

        self.assertIs(result, adapter_model)
        from_pretrained.assert_called_once_with(
            base_model,
            "test-org/test-adapter",
            token="test-token",
        )

    def test_rejects_both_local_path_and_repository_id(self) -> None:
        settings = Settings(
            _env_file=None,
            adapter_path="adapters/pico-lora",
            adapter_repo_id="test-org/test-adapter",
        )

        with self.assertRaisesRegex(ValueError, "only one"):
            load_adapter(object(), settings)

    @patch("peft.PeftModel.from_pretrained")
    def test_keeps_local_adapter_validation(self, from_pretrained) -> None:
        settings = Settings(_env_file=None, adapter_path="missing-local-adapter")

        with self.assertRaisesRegex(FileNotFoundError, "ADAPTER_PATH"):
            load_adapter(object(), settings)

        from_pretrained.assert_not_called()


if __name__ == "__main__":
    unittest.main()
