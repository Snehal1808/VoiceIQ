import os

from faster_whisper import WhisperModel

_MODEL = None
_MODEL_CONFIG = None


def transcribe(path: str, model_size: str = "small", device: str = "cpu"):
    """Transcribe audio with CPU-conscious faster-whisper settings."""
    global _MODEL, _MODEL_CONFIG

    cpu_threads = max(1, int(os.getenv("VOICEIQ_CPU_THREADS", "2")))
    config = (model_size, device, cpu_threads)
    if _MODEL is None or _MODEL_CONFIG != config:
        compute_type = "int8" if device == "cpu" else "float16"
        _MODEL = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
        )
        _MODEL_CONFIG = config

    segments, info = _MODEL.transcribe(
        path,
        beam_size=1,
        best_of=1,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=False,
    )

    output = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            output.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "text": text,
                "speaker": "Unknown",
                "emotion": None,
                "emotion_confidence": None,
            })

    return output, {
        "language": info.language,
        "language_probability": float(info.language_probability),
    }
