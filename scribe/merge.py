"""Merge Whisper segments with pyannote speaker turns."""

from __future__ import annotations

from dataclasses import dataclass, field

from .diarize import SpeakerTurn
from .transcribe import Segment


@dataclass
class Turn:
    speaker: str
    start: float
    end: float
    text: str


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _speaker_at(t_start: float, t_end: float, turns: list[SpeakerTurn]) -> str:
    """Return the speaker with the most overlap for the given time interval."""
    best_speaker = "SPEAKER_00"
    best_overlap = -1.0
    for turn in turns:
        ov = _overlap(t_start, t_end, turn.start, turn.end)
        if ov > best_overlap:
            best_overlap = ov
            best_speaker = turn.speaker
    return best_speaker


def merge(segments: list[Segment], speaker_turns: list[SpeakerTurn]) -> list[Turn]:
    """
    Assign a speaker label to each Whisper segment.
    Consecutive segments from the same speaker are merged into one Turn.
    """
    if not segments:
        return []

    labelled: list[tuple[str, Segment]] = []
    for seg in segments:
        speaker = _speaker_at(seg.start, seg.end, speaker_turns)
        labelled.append((speaker, seg))

    # Merge consecutive same-speaker segments
    merged: list[Turn] = []
    cur_speaker, cur_seg = labelled[0]
    cur_text = cur_seg.text
    cur_start = cur_seg.start
    cur_end = cur_seg.end

    for speaker, seg in labelled[1:]:
        if speaker == cur_speaker:
            cur_text += " " + seg.text
            cur_end = seg.end
        else:
            merged.append(Turn(speaker=cur_speaker, start=cur_start, end=cur_end, text=cur_text.strip()))
            cur_speaker = speaker
            cur_text = seg.text
            cur_start = seg.start
            cur_end = seg.end

    merged.append(Turn(speaker=cur_speaker, start=cur_start, end=cur_end, text=cur_text.strip()))
    return merged
