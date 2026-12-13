# VoiceIQ – Real-Time Speech Intelligence System

VoiceIQ is a modular speech intelligence application combining automatic speech recognition, speaker diarization, vocal-expression classification and generative meeting analysis.

## Features

- Upload WAV, MP3, M4A, OGG or FLAC recordings.
- Timestamped transcription using faster-whisper.
- Speaker diarization using pyannote Community-1.
- Speaker statistics: speaking duration, percentage of detected speaker activity, turn count, average/longest turn duration and overlap events.
- Speaker-wise emotion distribution and average emotion-model confidence.
- Normalized emotion labels (for example, `neu` → `Neutral`, `ang` → `Angry`) with confidence percentages.
- Interactive speaker-turn timeline and transcript player. Click a speaker turn or transcript segment to seek to that point; transcript lines highlight during playback.
- LLM-generated executive summary, topics, key points, decisions, explicit action items, speaker contributions and unresolved questions through Groq.
- Ask VoiceIQ: transcript-grounded question answering with timestamped speaker evidence. Without Groq, a local keyword-retrieval fallback displays matching passages.
- Download structured JSON output.

## Architecture

`Upload → FFmpeg normalization → faster-whisper → pyannote Community-1 → emotion classifier → analytics → Groq meeting intelligence / Ask VoiceIQ → Streamlit dashboard`

## Setup

Python 3.10 or 3.11 is recommended for local development.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

FFmpeg must be installed locally and available on PATH. Streamlit Community Cloud installs it from the root-level `packages.txt`.

## Hugging Face speaker diarization setup

1. Sign in to Hugging Face.
2. Open https://huggingface.co/pyannote/speaker-diarization-community-1.
3. Review and accept the gated-model conditions.
4. Create a Fine-grained token with permission to read gated repositories you can access.
5. Paste the token into VoiceIQ and enable speaker diarization.

## Groq meeting intelligence and Ask VoiceIQ

1. Create an API key at https://console.groq.com/keys.
2. Paste it into the Groq API key field in the sidebar.
3. Run the analysis again to generate an LLM meeting report.
4. Open the Ask VoiceIQ tab to ask questions about the transcript.

The default model is `llama-3.3-70b-versatile`. You can override it by setting `GROQ_MODEL` in your deployment environment.

The LLM prompts instruct the model to use only the supplied transcript, avoid inventing owners or deadlines, and cite transcript segment IDs. The application validates evidence IDs before showing source passages.

Without a Groq key, the meeting report is clearly marked as an extractive fallback and Ask VoiceIQ uses local transcript keyword retrieval.

## Speaker analytics

Speaker percentages are normalized over total detected speaker activity. Overlapping speech can mean this denominator differs from recording duration. Overlap events indicate simultaneous speech and are not automatically interpreted as interruptions.

## Interactive playback limitation

For browser-synchronized playback, VoiceIQ embeds recordings up to 12 MB in the interactive player. Larger recordings use Streamlit's standard audio player; the transcript and analytics remain available, but click-to-seek synchronization is disabled for those files.

## Evaluation and limitations

- ASR: Word Error Rate (WER).
- Diarization: Diarization Error Rate (DER).
- Emotion: Macro F1, per-class precision/recall and confusion matrix.
- Summarization: factuality review and action-item precision/recall.
- Speed: real-time factor (processing time / audio duration).

Emotion labels are estimates of vocal expression, not measurements of a person's internal emotional state. Diarization can be less accurate with overlapping speech, background noise or very short turns. Use speaker-disjoint test sets for evaluation.

Do not commit API keys, private recordings, datasets or model weights.
