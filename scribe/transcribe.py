"""mlx-whisper transcription wrapper."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MODEL_ID = "mlx-community/whisper-large-v3-turbo"

_SILENCE_RMS = 0.005

_vad_model = None

_HALLUCINATION_PATTERNS = [
    re.compile(r'^[\s\.…!…]+$'),
    re.compile(r'^(thank you\.?|thanks\.?|you\.?|okay\.?|ok\.?|hmm+\.?)\s*$', re.I),
    re.compile(r'\b(\w+)(\s+\1){4,}'),
]


def _is_silence(audio: np.ndarray) -> bool:
    if audio.size == 0:
        return True
    return float(np.sqrt(np.mean(audio ** 2))) < _SILENCE_RMS


def _get_vad():
    global _vad_model
    if _vad_model is None:
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad()
    return _vad_model


def _has_speech(audio: np.ndarray, threshold: float = 0.3) -> bool:
    if audio.size == 0:
        return False
    import torch
    from silero_vad import get_speech_timestamps
    model = _get_vad()
    tensor = torch.from_numpy(audio)
    timestamps = get_speech_timestamps(tensor, model, sampling_rate=16000, threshold=threshold)
    return len(timestamps) > 0


def _is_hallucination(text: str) -> bool:
    t = text.strip()
    return any(p.search(t) for p in _HALLUCINATION_PATTERNS)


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
    if not _has_speech(audio):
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
        text = seg["text"].strip()
        if _is_hallucination(text):
            continue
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
                text=text,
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
