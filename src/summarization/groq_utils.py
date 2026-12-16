"""
Shared Groq model selection with automatic fallback for retired or inaccessible IDs.
"""
import os


DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
FALLBACK_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)


def _is_model_unavailable(error):
    """Return True only for errors that indicate a model ID is unavailable."""
    status_code = getattr(error, "status_code", None)
    detail = " ".join([
        str(error),
        str(getattr(error, "body", "") or ""),
    ]).lower()

    return (
        status_code == 404
        or "model_not_found" in detail
        or (
            "does not exist" in detail
            and ("model" in detail or "access" in detail)
        )
    )


def create_chat_completion(client, *, model=None, **request_kwargs):
    """
    Create a Groq chat completion, falling back only when a model is unavailable.

    Other errors (invalid API key, rate limit, malformed request, network failure)
    are raised immediately and are not masked by trying another model.
    """
    requested_model = str(model or DEFAULT_MODEL).strip()
    candidates = []
    for candidate in (requested_model, *FALLBACK_MODELS):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    failures = []
    for candidate in candidates:
        try:
            response = client.chat.completions.create(
                model=candidate,
                **request_kwargs,
            )
            return response, candidate
        except Exception as exc:
            if not _is_model_unavailable(exc):
                raise
            failures.append(f"{candidate}: {type(exc).__name__}: {exc}")

    detail = " | ".join(failures)
    raise RuntimeError(
        "No configured Groq chat model is available to this API key. "
        f"Tried: {', '.join(candidates)}. "
        "Check the models enabled for your Groq project or set GROQ_MODEL "
        "to an active model ID. Details: "
        f"{detail}"
    )


__all__ = [
    "DEFAULT_MODEL",
    "FALLBACK_MODELS",
    "create_chat_completion",
]
