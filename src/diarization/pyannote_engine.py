import inspect

MODEL_ID = "pyannote/speaker-diarization-community-1"


def diarize(path: str, hf_token: str):
    """
    Run the current pyannote Community-1 speaker diarization pipeline.

    Community-1 bundles its segmentation, embedding and PLDA assets in one
    gated repository and is compatible with the current pyannote.audio stack.
    """
    if not hf_token:
        raise ValueError(
            "A Hugging Face token is required for speaker diarization. "
            "Create a read token and accept the Community-1 model conditions."
        )

    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "pyannote.audio is not installed. Check requirements.txt and redeploy."
        ) from exc

    # Support both older and newer authentication keyword names.
    try:
        parameters = inspect.signature(Pipeline.from_pretrained).parameters
    except (TypeError, ValueError):
        parameters = {}

    if "token" in parameters:
        auth_kwargs = {"token": hf_token}
    elif "use_auth_token" in parameters:
        auth_kwargs = {"use_auth_token": hf_token}
    else:
        auth_kwargs = {"token": hf_token}

    try:
        pipeline = Pipeline.from_pretrained(MODEL_ID, **auth_kwargs)
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()

        if any(term in lowered for term in (
            "401", "403", "gated", "unauthorized", "forbidden"
        )):
            raise RuntimeError(
                "Hugging Face denied access to pyannote/speaker-diarization-community-1. "
                "Open https://huggingface.co/pyannote/speaker-diarization-community-1 "
                "while signed in with the account that created your token, accept "
                "the model conditions, and ensure your token has gated-repository "
                "read access."
            ) from exc

        raise RuntimeError(
            f"Could not load the {MODEL_ID} diarization pipeline: {message}"
        ) from exc

    try:
        result = pipeline(path)
    except Exception as exc:
        raise RuntimeError(
            f"Community-1 failed while processing the audio: {exc}"
        ) from exc

    # Community-1 may return a structured result containing speaker_diarization.
    annotation = getattr(result, "speaker_diarization", result)

    if not hasattr(annotation, "itertracks"):
        raise RuntimeError(
            "The diarization pipeline returned an unsupported output format. "
            "Expected a pyannote Annotation or an object containing speaker_diarization."
        )

    turns = []
    speakers = set()

    for turn, _, speaker in annotation.itertracks(yield_label=True):
        speaker_id = str(speaker)
        turns.append({
            "start": float(turn.start),
            "end": float(turn.end),
            "speaker": speaker_id,
        })
        speakers.add(speaker_id)

    turns.sort(key=lambda item: (item["start"], item["end"]))
    return turns, sorted(speakers)


def assign_speakers(segments, turns):
    """Assign each transcript segment to the speaker with maximum time overlap."""
    for seg in segments:
        best_speaker, best_overlap = "Unknown", 0.0

        for turn in turns:
            overlap = max(
                0.0,
                min(seg["end"], turn["end"]) - max(seg["start"], turn["start"]),
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn["speaker"]

        seg["speaker"] = best_speaker

    return segments
