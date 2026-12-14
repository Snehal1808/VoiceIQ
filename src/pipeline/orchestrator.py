from pathlib import Path
from collections import Counter, defaultdict

from src.preprocessing.audio import convert_to_wav, load_audio
from src.transcription.whisper_engine import transcribe
from src.diarization.pyannote_engine import diarize, assign_speakers
from src.emotion.classifier import predict_emotion
from src.summarization.meeting_summary import summarize


def analyze_audio(
    audio_path: str,
    enable_diarization=True,
    enable_emotion=False,
    enable_summary=True,
    hf_token=None,
    groq_api_key=None,
):
    normalized_path = convert_to_wav(audio_path)

    try:
        audio, sr, duration = load_audio(normalized_path)
        segments, asr_info = transcribe(normalized_path)

        diarization_turns = []
        speaker_ids = []
        diarization_status = "disabled"
        diarization_error = None

        if enable_diarization:
            try:
                diarization_turns, speaker_ids = diarize(normalized_path, hf_token)
                segments = assign_speakers(segments, diarization_turns)
                diarization_status = (
                    "completed" if speaker_ids else "no_speakers_detected"
                )
            except Exception as exc:
                # Keep ASR usable, but report the diarization failure explicitly.
                diarization_status = "failed"
                diarization_error = str(exc)
                for segment in segments:
                    segment["speaker"] = "Unknown"

        if enable_emotion:
            segments = predict_emotions_safely(audio, sr, segments)
        else:
            for segment in segments:
                segment["emotion"] = None
                segment["emotion_label"] = "Not analyzed"
                segment["emotion_confidence"] = None

        turns_by_speaker = defaultdict(list)
        overlap_counts = Counter()
        overlap_events = []

        for turn in diarization_turns:
            speaker_id = turn.get("speaker")
            start = float(turn.get("start", 0.0))
            end = float(turn.get("end", 0.0))
            if speaker_id and end > start:
                turns_by_speaker[speaker_id].append({
                    "start": start,
                    "end": end,
                    "duration": end - start,
                })

        # Detect simultaneous speech, not conversational intent. These are
        # labelled overlap events and are deliberately not called interruptions.
        ordered_turns = sorted(
            diarization_turns,
            key=lambda item: (float(item.get("start", 0.0)), float(item.get("end", 0.0))),
        )
        for index, left in enumerate(ordered_turns):
            left_start = float(left.get("start", 0.0))
            left_end = float(left.get("end", 0.0))
            left_speaker = left.get("speaker")
            for right in ordered_turns[index + 1:]:
                right_start = float(right.get("start", 0.0))
                if right_start >= left_end:
                    break
                right_end = float(right.get("end", 0.0))
                right_speaker = right.get("speaker")
                overlap = min(left_end, right_end) - max(
                    left_start, right_start
                )
                if overlap > 0.10 and left_speaker != right_speaker:
                    overlap_events.append({
                        "start": round(max(left_start, right_start), 2),
                        "end": round(min(left_end, right_end), 2),
                        "duration": round(overlap, 2),
                        "speakers": [str(left_speaker), str(right_speaker)],
                    })
                    overlap_counts[left_speaker] += 1
                    overlap_counts[right_speaker] += 1

        emotion_counts = defaultdict(Counter)
        emotion_confidences = defaultdict(list)
        for segment in segments:
            speaker = segment.get("speaker", "Unknown")
            emotion = segment.get("emotion")
            confidence = segment.get("emotion_confidence")
            if speaker != "Unknown" and emotion and emotion != "unknown":
                emotion_counts[speaker][emotion] += 1
                if confidence is not None:
                    emotion_confidences[speaker].append(float(confidence))

        # Measure speaking time from pyannote turns rather than whole ASR
        # segments, so a sentence crossing a speaker change is not over-counted.
        speaker_stats = defaultdict(float)
        speaker_turn_counts = defaultdict(int)
        for speaker_id, turns in turns_by_speaker.items():
            for turn in turns:
                speaker_stats[speaker_id] += turn["duration"]
                speaker_turn_counts[speaker_id] += 1

        total_detected_speech = sum(speaker_stats.values())
        speakers = []

        for speaker_id in speaker_ids:
            speaker_turns = turns_by_speaker.get(speaker_id, [])
            durations = [turn["duration"] for turn in speaker_turns]
            speaking_time = speaker_stats.get(speaker_id, 0.0)
            confidences = emotion_confidences.get(speaker_id, [])

            speakers.append({
                "speaker_id": speaker_id,
                "estimated_speaking_time": round(speaking_time, 2),
                "speaking_percentage": round(
                    speaking_time / total_detected_speech * 100, 1
                ) if total_detected_speech > 0 else 0.0,
                "turn_count": speaker_turn_counts.get(speaker_id, 0),
                "average_turn_duration": round(
                    sum(durations) / len(durations), 2
                ) if durations else 0.0,
                "longest_turn": round(max(durations), 2) if durations else 0.0,
                "overlap_count": overlap_counts.get(speaker_id, 0),
                "emotion_distribution": dict(emotion_counts.get(speaker_id, {})),
                "average_emotion_confidence": round(
                    sum(confidences) / len(confidences), 3
                ) if confidences else None,
                "transcript_segment_count": sum(
                    1 for segment in segments
                    if segment.get("speaker") == speaker_id
                ),
            })

        unassigned_transcript_segments = sum(
            1 for segment in segments
            if segment.get("speaker", "Unknown") == "Unknown"
        )

        summary = summarize(segments, groq_api_key) if enable_summary else None

        return {
            "metadata": {
                "filename": Path(audio_path).name,
                "duration": duration,
                "sample_rate": sr,
                **asr_info,
            },
            "diarization_enabled": bool(enable_diarization),
            "diarization_status": diarization_status,
            "diarization_error": diarization_error,
            "unassigned_transcript_segments": unassigned_transcript_segments,
            "speakers": speakers,
            "total_detected_speech_time": round(total_detected_speech, 2),
            "total_speaking_turns": len(diarization_turns),
            "overlap_events": overlap_events,
            "diarization_turns": diarization_turns,
            "segments": segments,
            "summary": summary,
        }
    finally:
        Path(normalized_path).unlink(missing_ok=True)


def predict_emotions_safely(audio, sr, segments):
    """Keep transcription usable if the optional emotion model fails."""
    try:
        return predict_emotion(audio, sr, segments)
    except Exception:
        for segment in segments:
            segment["emotion"] = "unavailable"
            segment["emotion_label"] = "Unavailable"
            segment["emotion_confidence"] = None
        return segments
