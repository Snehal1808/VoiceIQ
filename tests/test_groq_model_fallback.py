import unittest
from types import SimpleNamespace

from src.summarization.groq_utils import (
    DEFAULT_MODEL,
    FALLBACK_MODELS,
    create_chat_completion,
)


class ModelNotFoundError(Exception):
    status_code = 404


class InvalidKeyError(Exception):
    status_code = 401


class FakeCompletions:
    def __init__(self, failures=None):
        self.failures = failures or {}
        self.calls = []

    def create(self, **kwargs):
        model = kwargs["model"]
        self.calls.append(model)
        if model in self.failures:
            raise self.failures[model]
        return SimpleNamespace(model=model)


class GroqModelFallbackTests(unittest.TestCase):
    def test_default_model_uses_current_gpt_oss(self):
        self.assertEqual(DEFAULT_MODEL, "openai/gpt-oss-120b")

    def test_retired_model_falls_back_to_gpt_oss_120b(self):
        completions = FakeCompletions({
            "llama-3.3-70b-versatile": ModelNotFoundError("model_not_found")
        })
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        response, used_model = create_chat_completion(
            client,
            model="llama-3.3-70b-versatile",
            messages=[],
        )

        self.assertEqual(used_model, "openai/gpt-oss-120b")
        self.assertEqual(response.model, used_model)
        self.assertEqual(
            completions.calls,
            ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"],
        )

    def test_second_fallback_is_used_when_120b_is_unavailable(self):
        completions = FakeCompletions({
            "retired-model": ModelNotFoundError("model_not_found"),
            "openai/gpt-oss-120b": ModelNotFoundError("not accessible"),
        })
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        response, used_model = create_chat_completion(
            client,
            model="retired-model",
            messages=[],
        )

        self.assertEqual(used_model, "openai/gpt-oss-20b")
        self.assertEqual(response.model, used_model)

    def test_invalid_api_key_does_not_try_fallback_models(self):
        completions = FakeCompletions({
            "openai/gpt-oss-120b": InvalidKeyError("invalid API key")
        })
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        with self.assertRaises(InvalidKeyError):
            create_chat_completion(client, messages=[])

        self.assertEqual(completions.calls, ["openai/gpt-oss-120b"])


if __name__ == "__main__":
    unittest.main()
