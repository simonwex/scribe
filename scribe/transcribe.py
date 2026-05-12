"""mlx-whisper transcription wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MODEL_ID = "mlx-community/whisper-large-v3-turbo"

# RMS below this threshold = silence; skip to avoid Whisper hallucinations
_SILENCE_RMS = 0.0005


def _is_silence(audio: np.ndarray) -> bool:
    if audio.size == 0:
        return True
    return float(np.sqrt(np.mean(audio ** 2))) < _SILENCE_RMS


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float = 1.0


@dataclass
class Segment:
    start: float    # seconds relative to chunk start
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


def transcribe_chunk(
    audio: np.ndarray,
    language: str | None = None,
    model_id: str = MODEL_ID,
    offset_seconds: float = 0.0,
) -> list[Segment]:
    """
    Transcribe a 16 kHz mono float32 numpy array.
    Returns segments with timestamps offset by offset_seconds.
    """
    if _is_silence(audio):
        return []

    import mlx_whisper

    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_id,
        language=language,
        word_timestamps=True,
        fp16=False,  # MLX handles precision internally
    )

    segments: list[Segment] = []
    for seg in result.get("segments", []):
        words = [
            Word(
                start=w["start"] + offset_seconds,
                end=w["end"] + offset_seconds,
                text=w["word"],
                probability=w.get("probability", 1.0),
            )
            for w in seg.get("words", [])
        ]
        segments.append(
            Segment(
                start=seg["start"] + offset_seconds,
                end=seg["end"] + offset_seconds,
                text=seg["text"].strip(),
                words=words,
            )
        )
    return segments


def transcribe_file(
    path: str,
    language: str | None = None,
    model_id: str = MODEL_ID,
) -> list[Segment]:
    """Transcribe a WAV file in one pass (better accuracy than chunked)."""
    import mlx_whisper
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)

    return transcribe_chunk(audio, language=language, model_id=model_id, offset_seconds=0.0)
