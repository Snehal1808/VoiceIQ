from transformers import pipeline

_CLASSIFIER = None

# SUPERB emotion-recognition checkpoints commonly emit abbreviated labels.
LABEL_MAP = {
    "ang": "angry",
    "anger": "angry",
    "angry": "angry",
    "hap": "happy",
    "happiness": "happy",
    "happy": "happy",
    "neu": "neutral",
    "neutral": "neutral",
    "sad": "sad",
    "sadness": "sad",
    "dis": "disgust",
    "disgust": "disgust",
    "fea": "fear",
    "fear": "fear",
    "sur": "surprise",
    "surprise": "surprise",
    "cal": "calm",
    "calm": "calm",
}


def get_classifier():
    global _CLASSIFIER
    if _CLASSIFIER is None:
        _CLASSIFIER = pipeline(
            "audio-classification",
            model="superb/wav2vec2-base-superb-er",
            device=-1,
        )
    return _CLASSIFIER


def predict_emotion(audio, sr: int, segments):
    """Attach normalized emotion labels and model confidence to ASR segments."""
    clf = get_classifier()

    for segment in segments:
        start = max(0, int(float(segment["start"]) * sr))
        end = min(len(audio), int(float(segment["end"]) * sr))
        crop = audio[start:end]

        if len(crop) < int(0.25 * sr):
            segment["emotion"] = "unknown"
            segment["emotion_label"] = "Unknown"
            segment["emotion_confidence"] = None
            continue

        try:
            predictions = clf(
                {"raw": crop, "sampling_rate": sr},
                top_k=1,
            )
            best = predictions[0] if predictions else {}
            raw_label = str(best.get("label", "unknown")).strip().lower()
            normalized = LABEL_MAP.get(raw_label, raw_label.replace("_", " "))

            segment["emotion"] = normalized
            segment["emotion_label"] = normalized.title()
            score = best.get("score")
            segment["emotion_confidence"] = (
                round(float(score), 4) if score is not None else None
            )
        except Exception:
            segment["emotion"] = "unknown"
            segment["emotion_label"] = "Unknown"
            segment["emotion_confidence"] = None

    return segments
