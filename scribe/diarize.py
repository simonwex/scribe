"""pyannote speaker diarization wrapper."""

from __future__ import annotations

import os
import io
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np

DIARIZE_MODEL = "pyannote/speaker-diarization-3.1"
WHISPER_RATE = 16000

_pipeline = None


def _load_pipeline(hf_token: str | None = None):
    global _pipeline
    if _pipeline is None:
        from pyannote.audio import Pipeline
        import torch

        token = hf_token or os.environ.get("HUGGINGFACE_TOKEN")
        if not token:
            raise RuntimeError(
                "HUGGINGFACE_TOKEN is required for speaker diarization.\n"
                "Set it in .env or export HUGGINGFACE_TOKEN=hf_...\n"
                "Also accept model terms at: "
                "https://huggingface.co/pyannote/speaker-diarization-3.1"
            )

        _pipeline = Pipeline.from_pretrained(DIARIZE_MODEL, token=token)

        # Use Metal (MPS) on Apple Silicon, fall back to CPU
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        _pipeline = _pipeline.to(device)

    return _pipeline


@dataclass
class SpeakerTurn:
    speaker: str     # e.g. "SPEAKER_00"
    start: float     # seconds
    end: float


def diarize_audio(
    audio: np.ndarray,
    sample_rate: int = WHISPER_RATE,
    hf_token: str | None = None,
    num_speakers: int | None = None,
) -> list[SpeakerTurn]:
    """
    Run diarization on a mono float32 numpy array.
    Returns a list of SpeakerTurn sorted by start time.
    """
    import torch

    pipeline = _load_pipeline(hf_token)

    # pyannote expects a dict with waveform tensor + sample_rate
    waveform = torch.from_numpy(audio).unsqueeze(0)  # (1, samples)
    input_dict = {"waveform": waveform, "sample_rate": sample_rate}

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    out = pipeline(input_dict, **kwargs)
    annotation = out.speaker_diarization if hasattr(out, "speaker_diarization") else out

    turns: list[SpeakerTurn] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append(SpeakerTurn(speaker=speaker, start=turn.start, end=turn.end))

    turns.sort(key=lambda t: t.start)
    return turns


def diarize_file(
    path: str,
    hf_token: str | None = None,
    num_speakers: int | None = None,
) -> list[SpeakerTurn]:
    """Diarize a WAV file directly (most accurate for deferred mode)."""
    pipeline = _load_pipeline(hf_token)

    kwargs = {}
    if num_speakers is not None:
        kwargs["num_speakers"] = num_speakers

    out = pipeline(path, **kwargs)
    annotation = out.speaker_diarization if hasattr(out, "speaker_diarization") else out

    turns: list[SpeakerTurn] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append(SpeakerTurn(speaker=speaker, start=turn.start, end=turn.end))

    turns.sort(key=lambda t: t.start)
    return turns


class SpeakerRemapper:
    """
    Keeps speaker labels stable across successive diarization chunks.
    Maps each chunk's SPEAKER_XX labels to global SPEAKER_00, SPEAKER_01 etc.
    based on temporal overlap with previously seen turns.
    """

    def __init__(self) -> None:
        self._global_speakers: list[tuple[float, float, str]] = []  # (start, end, global_id)
        self._next_id = 0

    def remap(self, turns: list[SpeakerTurn], chunk_offset: float) -> list[SpeakerTurn]:
        offset_turns = [
            SpeakerTurn(t.speaker, t.start + chunk_offset, t.end + chunk_offset)
            for t in turns
        ]

        local_to_global: dict[str, str] = {}

        for turn in offset_turns:
            if turn.speaker in local_to_global:
                continue

            # Find the global speaker with the most overlap in the 2 s overlap window
            best_global: str | None = None
            best_overlap = 0.0

            for g_start, g_end, g_id in self._global_speakers:
                overlap = max(0.0, min(turn.end, g_end) - max(turn.start, g_start))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_global = g_id

            if best_global is None or best_overlap < 0.3:
                # New speaker
                best_global = f"SPEAKER_{self._next_id:02d}"
                self._next_id += 1

            local_to_global[turn.speaker] = best_global

        remapped = []
        for turn in offset_turns:
            g_id = local_to_global[turn.speaker]
            self._global_speakers.append((turn.start, turn.end, g_id))
            remapped.append(SpeakerTurn(speaker=g_id, start=turn.start, end=turn.end))

        # Prune old turns to keep memory bounded (keep last 120 s)
        if offset_turns:
            cutoff = offset_turns[-1].end - 120.0
            self._global_speakers = [(s, e, g) for s, e, g in self._global_speakers if e > cutoff]

        return remapped
