# VoiceIQ – Real-Time Speech Intelligence System

VoiceIQ combines automatic speech recognition, speaker diarization, vocal-expression classification and meeting intelligence.

## Features

- Record voice directly in the browser using the microphone at 16 kHz.
- Alternatively upload WAV, MP3, M4A, OGG or FLAC recordings.
- Timestamped transcription using faster-whisper.
- Speaker diarization using the previously working pyannote `speaker-diarization-3.1` model.
- Speaker statistics: speaking duration, participation percentage, turn counts and overlap events.
- Optional emotion classification and speaker-wise emotion statistics.
- Synchronized audio playback and timestamped transcript.
- Meeting summaries, decisions and action items through Groq.
- Ask VoiceIQ: transcript-grounded question answering with timestamped evidence.
- Download structured JSON output.

## Deployment dependencies

VoiceIQ runs CPU inference on Streamlit Community Cloud. The requirements file therefore installs matched CPU-only wheels:

- `torch==2.5.1+cpu`
- `torchaudio==2.5.1+cpu`
- `pyannote.audio==3.4.0`

PyTorch 2.6 changed the default `torch.load` behavior to `weights_only=True`. Older pyannote 3.1 checkpoints include a `TorchVersion` metadata object. VoiceIQ narrowly allowlists this specific class during trusted model loading, while keeping restricted weights-only loading enabled. The requirements also pin PyTorch 2.5.1+cpu for a consistent runtime.

Select **Python 3.12** in Streamlit Community Cloud's Advanced settings. Community Cloud does not let you change an existing app's Python version in place; changing Python requires deleting and redeploying the app. Keep the same repository, branch, entrypoint (`app.py`), custom subdomain and secrets when redeploying.

## Setup

Python 3.12 is recommended. Streamlit 1.40 or later is required for the built-in microphone recorder.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

FFmpeg must be installed locally and available on PATH. Streamlit Community Cloud installs it from the root-level `packages.txt`.

## Recording directly in VoiceIQ

1. Select **Record voice** on the audio input selector.
2. Allow microphone access when your browser asks.
3. Record your message and stop the recording.
4. Preview the captured audio, then select **Analyze recording**.

The browser recorder returns a WAV file at 16 kHz and sends it through the same transcription, speaker diarization, optional emotion analysis and meeting-intelligence pipeline as an uploaded file. Microphone access requires a secure browser context (HTTPS) and user permission. You can still choose **Upload audio** at any time.

## Hugging Face speaker diarization setup

1. Sign in to Hugging Face.
2. Accept the model conditions for BOTH repositories:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Create a Fine-grained token with permission to read gated repositories.
4. Paste the token into the VoiceIQ sidebar.
5. Speaker diarization is enabled by default. Upload a recording and select **Analyze recording**.

Speaker IDs such as `SPEAKER_00` are anonymous clusters, not real-world names. Diarization quality can be affected by overlapping speech, noise and very short turns.

## CPU-friendly settings

- Whisper uses CPU INT8 inference, a beam size of 1 and one worker.
- The Whisper model is reused after its first load.
- The pyannote pipeline is cached for the current app process.
- The Runtime diagnostics expander displays the installed PyTorch, torchaudio, pyannote.audio and NumPy versions so the actual deployed environment can be checked.
- Emotion classification is optional and disabled by default because it adds another model and inference pass.
- Set `VOICEIQ_CPU_THREADS` in the deployment environment to change the default of two CPU threads.

These changes reduce CPU overhead but cannot guarantee that long recordings will never hit Streamlit Community Cloud resource limits. Start with a short recording when validating a new deployment.

## Groq meeting intelligence and Ask VoiceIQ

1. Create an API key at https://console.groq.com/keys.
2. Paste it into the Groq API key field in the sidebar.
3. Run the analysis again to generate an LLM meeting report.
4. Open the Ask VoiceIQ tab to ask questions about the transcript.

VoiceIQ uses `openai/gpt-oss-120b` by default, with automatic fallback to `openai/gpt-oss-20b` if the configured model returns a model-not-found/access error. Override the preferred model with the `GROQ_MODEL` deployment environment variable. The selected Groq models have published per-token pricing; check your Groq project billing and usage limits before sustained use. `llama-3.3-70b-versatile` was retired for free/developer-tier usage on 16 August 2026.

Without a Groq key, the meeting report uses an extractive fallback and Ask VoiceIQ uses local transcript keyword retrieval.

## Evaluation and limitations

- ASR: Word Error Rate (WER).
- Diarization: Diarization Error Rate (DER).
- Emotion: Macro F1, per-class precision/recall and confusion matrix.
- Summarization: factuality review and action-item precision/recall.
- Speed: real-time factor (processing time / audio duration).

Emotion labels are estimates of vocal expression, not measurements of a person's internal emotional state. Evaluate on held-out speaker-disjoint data before reporting performance.

Do not commit API keys, private recordings, datasets or model weights.
