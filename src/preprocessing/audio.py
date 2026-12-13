from pathlib import Path
import shutil
import subprocess
import tempfile

import librosa
import numpy as np
import soundfile as sf

SUPPORTED = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}


def convert_to_wav(input_path: str, target_sr: int = 16000) -> str:
    """
    Convert an uploaded audio file to mono, 16 kHz PCM WAV using FFmpeg.
    Returns a temporary WAV path. The caller must delete it when finished.
    """
    source = Path(input_path)
    if source.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported audio format: {source.suffix or 'unknown'}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is not available in this environment. On Streamlit Community "
            "Cloud, verify that the root-level packages.txt contains 'ffmpeg'."
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
        output_path = handle.name

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", str(source),
        "-vn",
        "-ac", "1",
        "-ar", str(target_sr),
        "-c:a", "pcm_s16le",
        output_path,
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if not Path(output_path).exists() or Path(output_path).stat().st_size == 0:
            raise RuntimeError("FFmpeg produced an empty WAV file.")
        return output_path
    except Exception as exc:
        Path(output_path).unlink(missing_ok=True)
        details = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(f"Could not decode/convert the uploaded audio: {details}") from exc


def load_audio(path: str, target_sr: int = 16000):
    """Load normalized audio, convert to mono and resample to target_sr."""
    audio, sr = librosa.load(path, sr=target_sr, mono=True)
    if audio.size == 0:
        raise ValueError("The uploaded audio appears to be empty.")
    duration = float(len(audio) / target_sr)
    return audio.astype(np.float32), target_sr, duration


def save_wav(audio, sr: int, path: str):
    sf.write(path, audio, sr)
