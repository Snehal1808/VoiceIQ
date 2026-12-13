from faster_whisper import WhisperModel

_MODEL = None
_MODEL_NAME = None

def transcribe(path: str, model_size: str = "small", device: str = "cpu"):
    """Transcribe audio with faster-whisper. Returns timestamped segments."""
    global _MODEL, _MODEL_NAME
    if _MODEL is None or _MODEL_NAME != (model_size, device):
        compute_type = "int8" if device == "cpu" else "float16"
        _MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
        _MODEL_NAME = (model_size, device)

    segments, info = _MODEL.transcribe(
        path, beam_size=5, vad_filter=True, word_timestamps=False
    )
    output = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            output.append({
                "start": float(seg.start),
                "end": float(seg.end),
                "text": text,
                "speaker": "Unknown",
                "emotion": None,
                "emotion_confidence": None,
            })
    return output, {
        "language": info.language,
        "language_probability": float(info.language_probability),
    }
