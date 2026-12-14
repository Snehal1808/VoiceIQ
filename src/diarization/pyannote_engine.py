import inspect
import os
from contextlib import nullcontext
from functools import lru_cache

MODEL_ID = "pyannote/speaker-diarization-3.1"


def _checkpoint_safe_globals(torch):
    """
    Allowlist only TorchVersion while loading trusted pyannote checkpoints.

    PyTorch 2.6 changed torch.load's default to weights_only=True. The older
    pyannote 3.1 checkpoint stores torch.torch_version.TorchVersion metadata.
    Allowlisting this specific string-like metadata class keeps weights-only
    loading enabled; do not switch globally to weights_only=False.
    """
    serialization = getattr(torch, "serialization", None)
    safe_globals = getattr(serialization, "safe_globals", None)
    torch_version_module = getattr(torch, "torch_version", None)
    torch_version_class = getattr(torch_version_module, "TorchVersion", None)

    if callable(safe_globals) and torch_version_class is not None:
        return safe_globals([torch_version_class])

    return nullcontext()


def _configure_torch():
    """Limit PyTorch CPU parallelism for small hosted instances."""
    import torch

    thread_count = max(1, int(os.getenv("VOICEIQ_CPU_THREADS", "2")))
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch permits this setting only before inter-op work has started.
        pass
    return torch


@lru_cache(maxsize=1)
def _load_pipeline(hf_token: str):
    """Load and reuse the 3.1 diarization pipeline for this app process."""
    torch = _configure_torch()

    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "pyannote.audio is not installed. Check requirements.txt and redeploy."
        ) from exc

    try:
        parameters = inspect.signature(Pipeline.from_pretrained).parameters
    except (TypeError, ValueError):
        parameters = {}

    if "token" in parameters:
        auth_kwargs = {"token": hf_token}
    elif "use_auth_token" in parameters:
        auth_kwargs = {"use_auth_token": hf_token}
    else:
        # pyannote.audio 3.x commonly uses use_auth_token.
        auth_kwargs = {"use_auth_token": hf_token}

    try:
        # pyannote 3.1's trusted checkpoint stores a TorchVersion metadata
        # object. Keep PyTorch's restricted weights-only loader enabled and
        # allowlist this one known class only for the duration of model loading.
        with _checkpoint_safe_globals(torch):
            pipeline = Pipeline.from_pretrained(MODEL_ID, **auth_kwargs)
        if hasattr(pipeline, "to"):
            pipeline.to(torch.device("cpu"))
        return pipeline
    except TypeError as exc:
        raise RuntimeError(
            "The installed pyannote.audio version rejected its authentication "
            "argument. VoiceIQ pins pyannote.audio 3.4.0; check the deployment logs "
            "and confirm that the new requirements finished installing."
        ) from exc
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()

        if any(term in lowered for term in (
            "401", "403", "gated", "unauthorized", "forbidden"
        )):
            raise RuntimeError(
                "Hugging Face denied access to pyannote/speaker-diarization-3.1. "
                "Accept the conditions for BOTH model repositories while signed "
                "in with the account that created your token: "
                "https://huggingface.co/pyannote/speaker-diarization-3.1 and "
                "https://huggingface.co/pyannote/segmentation-3.0. "
                "The token must have gated-repository read access."
            ) from exc

        raise RuntimeError(
            f"Could not load the {MODEL_ID} diarization pipeline: {message}"
        ) from exc


def _annotation_to_turns(annotation):
    """Convert a pyannote Annotation into simple, serializable speaker turns."""
    if annotation is None or not hasattr(annotation, "itertracks"):
        raise RuntimeError(
            "The diarization pipeline returned an unsupported output format. "
            "Expected a pyannote Annotation."
        )

    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        speaker_id = str(speaker)
        if not speaker_id:
            continue
        turns.append({
            "start": float(turn.start),
            "end": float(turn.end),
            "speaker": speaker_id,
        })

    return sorted(turns, key=lambda item: (item["start"], item["end"]))


def diarize(path: str, hf_token: str):
    """Run pyannote 3.1 and return speaker turns plus detected speaker IDs."""
    if not hf_token:
        raise ValueError(
            "A Hugging Face token is required for speaker diarization. "
            "Accept the 3.1 and segmentation-3.0 model conditions, then paste "
            "a token with gated-model read access into the VoiceIQ sidebar."
        )

    pipeline = _load_pipeline(hf_token)
    torch = _configure_torch()

    try:
        with torch.inference_mode():
            result = pipeline(path)
    except Exception as exc:
        raise RuntimeError(
            f"pyannote speaker-diarization-3.1 failed while processing audio: {exc}"
        ) from exc

    annotation = getattr(result, "speaker_diarization", result)
    turns = _annotation_to_turns(annotation)
    speaker_ids = sorted({turn["speaker"] for turn in turns})

    return turns, speaker_ids


def assign_speakers(segments, turns):
    """Assign each ASR segment to the speaker with maximum time overlap."""
    for segment in segments:
        start = float(segment["start"])
        end = float(segment["end"])
        best_speaker = "Unknown"
        best_overlap = 0.0

        for turn in turns:
            overlap = max(
                0.0,
                min(end, float(turn["end"])) - max(start, float(turn["start"])),
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]

        segment["speaker"] = best_speaker

    return segments
