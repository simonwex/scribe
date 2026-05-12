"""scribe — personal meeting transcription tool."""

from __future__ import annotations

import os
import signal
import sys
import threading
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()

# Suppress HuggingFace Hub ETag-check progress bars (files are cached, not re-downloaded)
import os as _os
_os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

app = typer.Typer(
    help="Personal scribe: capture audio and produce speaker-labelled transcripts.",
    no_args_is_help=True,
)
console = Console()


# ---------------------------------------------------------------------------
# devices
# ---------------------------------------------------------------------------

@app.command()
def devices():
    """List all available audio input devices."""
    from .audio import list_input_devices

    inputs = list_input_devices()
    if not inputs:
        console.print("[red]No input devices found.[/red]")
        raise typer.Exit(1)

    console.print("\n[bold]Available input devices:[/bold]\n")
    for d in inputs:
        console.print(f"  {d}")
    console.print(
        "\n[dim]Tip: 'Microsoft Teams Audio' and 'ZoomAudioDevice' capture call audio directly. "
        "For other apps, install BlackHole and route audio output to it.[/dim]\n"
    )


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------

@app.command()
def record(
    device: int = typer.Option(..., "--device", "-d", help="Input device index (see `scribe devices`)"),
    output: Path = typer.Option(Path("recording.wav"), "--output", "-o", help="Output WAV file"),
):
    """Record audio to a WAV file (no transcription). Press Ctrl-C to stop."""
    from .audio import AudioCapture

    console.print(f"[bold green]Recording[/bold green] → [cyan]{output}[/cyan]")
    console.print("[dim]Press Ctrl-C to stop.[/dim]\n")

    capture = AudioCapture(device=device, wav_path=str(output))
    capture.start()

    stop_event = threading.Event()

    def _stop(sig, frame):
        stop_event.set()
        capture.stop()

    signal.signal(signal.SIGINT, _stop)
    stop_event.wait()

    console.print(f"\n[bold green]Saved:[/bold green] {output}")


# ---------------------------------------------------------------------------
# transcribe
# ---------------------------------------------------------------------------

@app.command()
def transcribe(
    wav_file: Path = typer.Argument(..., help="WAV file to transcribe"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output markdown file"),
    language: Optional[str] = typer.Option(None, "--language", "-l", help="Language code, e.g. 'en'"),
    model: str = typer.Option("mlx-community/whisper-large-v3-turbo", "--model", help="MLX Whisper model"),
    no_diarize: bool = typer.Option(False, "--no-diarize", help="Skip speaker diarization"),
    num_speakers: Optional[int] = typer.Option(None, "--speakers", help="Hint: number of speakers"),
    use_claude: bool = typer.Option(False, "--claude", help="Send transcript to Claude for cleanup + summary"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HUGGINGFACE_TOKEN"),
):
    """Transcribe a saved WAV file (full-file, best accuracy)."""
    from .transcribe import transcribe_file
    from .diarize import diarize_file
    from .merge import merge
    from .output import render_turns, MarkdownWriter

    if not wav_file.exists():
        console.print(f"[red]File not found: {wav_file}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Transcribing[/bold] {wav_file} …")
    segments = transcribe_file(str(wav_file), language=language, model_id=model)

    if not segments:
        console.print("[yellow]No speech detected.[/yellow]")
        raise typer.Exit(0)

    if no_diarize:
        from .transcribe import Segment
        from .diarize import SpeakerTurn
        from .merge import Turn
        turns = [Turn(speaker="SPEAKER_00", start=s.start, end=s.end, text=s.text) for s in segments]
    else:
        console.print("Running speaker diarization …")
        speaker_turns = diarize_file(str(wav_file), hf_token=hf_token, num_speakers=num_speakers)
        turns = merge(segments, speaker_turns)

    console.print()
    render_turns(turns)

    from .output import auto_output_path
    md_path = output or auto_output_path(turns)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    writer = MarkdownWriter(md_path)
    writer.open(title=f"Transcript of {wav_file.name}")
    writer.write_turns(turns)

    if use_claude:
        _claude_postprocess(turns, writer)

    writer.close()
    console.print(f"\n[bold green]Transcript saved:[/bold green] {md_path}")


# ---------------------------------------------------------------------------
# live
# ---------------------------------------------------------------------------

@app.command()
def live(
    device: int = typer.Option(..., "--device", "-d", help="Input device index (see `scribe devices`)"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output markdown file"),
    save_wav: Optional[Path] = typer.Option(None, "--save-wav", help="Also save raw WAV recording"),
    language: Optional[str] = typer.Option(None, "--language", "-l"),
    model: str = typer.Option("mlx-community/whisper-large-v3-turbo", "--model"),
    no_diarize: bool = typer.Option(False, "--no-diarize"),
    num_speakers: Optional[int] = typer.Option(None, "--speakers"),
    chunk: int = typer.Option(10, "--chunk", help="Chunk size in seconds (default 10)"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", envvar="HUGGINGFACE_TOKEN"),
):
    """Record + transcribe in real-time. Press Ctrl-C to stop."""
    import time
    from rich.live import Live
    from rich.spinner import Spinner
    from rich.text import Text
    from .audio import AudioCapture
    from .transcribe import transcribe_chunk
    from .diarize import diarize_audio, SpeakerRemapper
    from .merge import merge, Turn
    from .output import render_turns, MarkdownWriter, auto_output_path, render_vu_meter
    import datetime as _dt
    import time as _time

    auto_name = output is None
    if auto_name:
        Path("transcripts").mkdir(exist_ok=True)
        tmp_path = Path("transcripts") / f"tmp_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        md_path = tmp_path
    else:
        md_path = output
        md_path.parent.mkdir(parents=True, exist_ok=True)

    writer = MarkdownWriter(md_path)
    writer.open()

    remapper = SpeakerRemapper()
    all_turns: list[Turn] = []
    capture = AudioCapture(device=device, wav_path=str(save_wav) if save_wav else None, chunk_seconds=chunk)

    console.print(f"[bold green]Live transcription[/bold green] — saving to [cyan]transcripts/[/cyan]" if auto_name else f"[bold green]Live transcription[/bold green] → [cyan]{md_path}[/cyan]")
    if save_wav:
        console.print(f"[dim]Also recording WAV → {save_wav}[/dim]")
    console.print(f"[dim]Chunk size: {chunk}s — transcription appears after each chunk. Ctrl-C to stop.[/dim]\n")

    status_text: list[str] = ["Listening…"]
    peak_hold: list[float] = [0.0]
    peak_ts: list[float] = [0.0]

    capture.start()

    def _meter_renderer():
        rms = capture.level_rms
        now = _time.time()
        if rms > peak_hold[0]:
            peak_hold[0] = rms
            peak_ts[0] = now
        elif now - peak_ts[0] > 1.5:
            peak_hold[0] *= 0.85
        return render_vu_meter(rms, peak_hold[0], status=status_text[0])

    try:
        with Live(_meter_renderer(), refresh_per_second=20, console=console) as live_display:
            for chunk_data in capture.chunks():
                status_text[0] = "Transcribing…"
                live_display.update(_meter_renderer())

                segments = transcribe_chunk(
                    chunk_data.audio,
                    language=language,
                    model_id=model,
                    offset_seconds=chunk_data.start_time,
                )

                if not segments:
                    status_text[0] = "Listening…"
                    live_display.update(_meter_renderer())
                    continue

                if no_diarize:
                    turns = [Turn(speaker="SPEAKER_00", start=s.start, end=s.end, text=s.text) for s in segments]
                else:
                    status_text[0] = "Diarizing…"
                    live_display.update(_meter_renderer())
                    raw_turns = diarize_audio(
                        chunk_data.audio,
                        hf_token=hf_token,
                        num_speakers=num_speakers,
                    )
                    global_turns = remapper.remap(raw_turns, chunk_offset=chunk_data.start_time)
                    turns = merge(segments, global_turns)

                all_turns.extend(turns)
                render_turns(turns)
                writer.write_turns(turns)
                status_text[0] = "Listening…"
                live_display.update(_meter_renderer())

    except KeyboardInterrupt:
        pass
    finally:
        capture.stop()

    writer.close()

    # Rename temp file to content-derived name
    if auto_name and md_path.exists():
        final_path = auto_output_path(all_turns)
        md_path.rename(final_path)
        md_path = final_path

    console.print(f"\n[bold green]Transcript saved:[/bold green] {md_path}")


# ---------------------------------------------------------------------------
# Claude post-processing
# ---------------------------------------------------------------------------

def _claude_postprocess(turns, writer) -> None:
    import anthropic
    from .merge import Turn
    from .output import turns_to_markdown, console

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        console.print("[yellow]ANTHROPIC_API_KEY not set — skipping Claude post-processing.[/yellow]")
        return

    console.print("\n[bold]Sending to Claude for cleanup + summary …[/bold]")

    raw_transcript = turns_to_markdown(turns)

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=(
            "You are an expert meeting scribe. "
            "Given a raw auto-transcribed meeting transcript (possibly with errors), produce:\n"
            "1. A lightly cleaned-up version with obvious transcription errors fixed\n"
            "2. A concise summary (3-5 bullet points)\n"
            "3. A list of action items with owners (if identifiable)\n\n"
            "Preserve speaker labels and timestamps. "
            "Output clean Markdown."
        ),
        messages=[
            {
                "role": "user",
                "content": f"Here is the transcript:\n\n{raw_transcript}",
            }
        ],
    )

    result = response.content[0].text
    console.print("\n[bold cyan]Claude summary:[/bold cyan]\n")
    console.print(result)

    writer.write_section("Claude Summary & Action Items", result)


if __name__ == "__main__":
    app()
