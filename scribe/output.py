"""Rich terminal renderer and markdown file writer."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import IO, Optional

from rich.console import Console
from rich.text import Text
from rich.theme import Theme

from .merge import Turn

# Cycle through these colours for successive speakers
_SPEAKER_COLORS = [
    "bold cyan",
    "bold green",
    "bold yellow",
    "bold magenta",
    "bold blue",
    "bold red",
]

_speaker_color_cache: dict[str, str] = {}
_speaker_color_index = 0


def _color_for(speaker: str) -> str:
    global _speaker_color_index
    if speaker not in _speaker_color_cache:
        _speaker_color_cache[speaker] = _SPEAKER_COLORS[
            _speaker_color_index % len(_SPEAKER_COLORS)
        ]
        _speaker_color_index += 1
    return _speaker_color_cache[speaker]


def _fmt_ts(seconds: float) -> str:
    td = datetime.timedelta(seconds=int(seconds))
    total = int(td.total_seconds())
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


console = Console(theme=Theme({}))


def render_turn(turn: Turn) -> None:
    """Print a single speaker turn to the terminal."""
    color = _color_for(turn.speaker)
    label = Text(f"[{_fmt_ts(turn.start)}] {turn.speaker}: ", style=color)
    body = Text(turn.text)
    console.print(label + body)


def render_turns(turns: list[Turn]) -> None:
    for t in turns:
        render_turn(t)


def turns_to_markdown(turns: list[Turn]) -> str:
    lines = []
    for t in turns:
        lines.append(f"> **[{_fmt_ts(t.start)}] {t.speaker}:** {t.text}\n")
    return "\n".join(lines)


def render_vu_meter(rms: float, peak: float, width: int = 40, status: str = "") -> Text:
    """Render a mixer-style horizontal VU meter as a Rich Text object."""
    import math

    DB_MIN = -60.0
    DB_MAX = 0.0

    def to_db(v: float) -> float:
        return max(DB_MIN, min(DB_MAX, 20.0 * math.log10(max(v, 1e-9))))

    def db_to_pos(db: float) -> int:
        return int((db - DB_MIN) / (DB_MAX - DB_MIN) * width)

    db = to_db(rms)
    peak_db = to_db(peak)
    fill = db_to_pos(db)
    peak_pos = min(db_to_pos(peak_db), width - 1)

    # Colour zone boundaries (in bar positions)
    green_end = db_to_pos(-18.0)
    yellow_end = db_to_pos(-6.0)

    bar = Text()
    bar.append(" IN  ▐", style="dim")
    for i in range(width):
        if i == peak_pos and peak_pos > fill:
            bar.append("▲", style="bold white")
        elif i < fill:
            if i < green_end:
                bar.append("█", style="green")
            elif i < yellow_end:
                bar.append("█", style="yellow")
            else:
                bar.append("█", style="bold red")
        else:
            bar.append("░", style="dim")
    bar.append("▌", style="dim")

    db_str = f"  {db:+.0f} dB"
    peak_str = f"  ▲ {peak_db:+.0f}" if peak_pos > 0 else ""
    bar.append(db_str + peak_str, style="dim")

    # Scale line
    scale = Text()
    scale.append("      ", style="dim")
    ticks = {db_to_pos(d): str(d) for d in (-48, -36, -24, -12, -6)}
    tick_line = [" "] * width
    for pos, label in ticks.items():
        if 0 <= pos < width:
            for j, ch in enumerate(label):
                if pos + j < width:
                    tick_line[pos + j] = ch
    scale.append("".join(tick_line), style="dim")

    from rich.console import Group
    lines = [bar, scale]
    if status:
        lines.append(Text(f" {status}", style="dim"))
    return Group(*lines)


def auto_output_path(turns: list[Turn], base_dir: str | Path = "transcripts") -> Path:
    """Generate a dated, content-derived filename in base_dir."""
    import re
    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    words = " ".join(t.text for t in turns[:5]).split()[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", " ".join(words).lower()).strip("-")[:50].rstrip("-")
    name = f"{ts}_{slug or 'transcript'}.md"
    return Path(base_dir) / name


class MarkdownWriter:
    """Append-mode markdown transcript file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._f: IO | None = None

    def open(self, title: str | None = None) -> None:
        mode = "a" if self.path.exists() else "w"
        self._f = self.path.open(mode, encoding="utf-8")
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        heading = title or "Transcript"
        if mode == "w":
            self._f.write(f"# {heading}\n\n_Started: {ts}_\n\n")
        else:
            self._f.write(f"\n---\n\n_Resumed: {ts}_\n\n")
        self._f.flush()

    def write_turn(self, turn: Turn) -> None:
        if self._f is None:
            return
        self._f.write(f"> **[{_fmt_ts(turn.start)}] {turn.speaker}:** {turn.text}\n\n")
        self._f.flush()

    def write_turns(self, turns: list[Turn]) -> None:
        for t in turns:
            self.write_turn(t)

    def write_section(self, heading: str, body: str) -> None:
        if self._f is None:
            return
        self._f.write(f"\n## {heading}\n\n{body}\n")
        self._f.flush()

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None
