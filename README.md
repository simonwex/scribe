# scribe

Local meeting transcription tool. Captures audio from any sound device and produces timestamped, speaker-labelled transcripts using [whisper-large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo) on Apple Silicon GPU and [pyannote](https://huggingface.co/pyannote/speaker-diarization-3.1) for speaker diarization. Everything runs locally — no audio leaves your machine.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- [uv](https://github.com/astral-sh/uv)
- Python 3.11+
- A free [HuggingFace](https://huggingface.co) account (for pyannote model access)

## Setup

**1. Install dependencies**

```bash
uv venv --python 3.11
uv pip install -e .
```

**2. Configure tokens**

```bash
cp .env.example .env
```

Edit `.env` and fill in:

```
HUGGINGFACE_TOKEN=hf_...      # from https://huggingface.co/settings/tokens
ANTHROPIC_API_KEY=sk-ant-...  # only needed for --claude mode
```

**3. Accept HuggingFace model terms**

Visit each of these and click "Agree and access repository":

- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/speaker-diarization-community-1
- https://huggingface.co/pyannote/segmentation-3.0

Models (~1.5 GB total) download automatically on first run.

**4. Grant microphone permission**

Go to **System Settings → Privacy & Security → Microphone** and enable access for your terminal app. Required to capture mic input.

---

## Capturing Teams / Zoom audio

Your system already exposes virtual audio devices you can use directly:

| Device | Captures |
|--------|----------|
| Microsoft Teams Audio | Teams call audio |
| ZoomAudioDevice | Zoom call audio |

> Run `scribe devices` to see current device indices — they can shift when devices are added/removed.

For other apps (Slack, Meet, etc.) install [BlackHole](https://github.com/ExistentialAudio/BlackHole), then in **Audio MIDI Setup**:

1. Create a **Multi-Output Device**: BlackHole 2ch + your headphones
2. Create an **Aggregate Device**: BlackHole 2ch + your mic
3. Set the app's speaker output to the Multi-Output Device
4. Use the Aggregate Device as the scribe input — captures both sides of the call

---

## Usage

### List input devices

```bash
uv run scribe devices
```

### Live transcription

Record and transcribe in real-time. Output appears every 10 seconds (one chunk).

```bash
uv run scribe live --device 9 --output transcripts/meeting.md
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--device` / `-d` | required | Input device index |
| `--output` / `-o` | `transcript.md` | Output markdown file |
| `--chunk` | `10` | Chunk size in seconds |
| `--save-wav` | — | Also save raw WAV recording |
| `--no-diarize` | off | Skip speaker labels (faster) |
| `--speakers` | auto | Hint: number of speakers |
| `--language` / `-l` | auto | Language code, e.g. `en` |

### Record only

Capture to a WAV file for later processing. Press Ctrl-C to stop.

```bash
uv run scribe record --device 9 --output recording.wav
```

### Transcribe a file

Process a saved WAV — full-file diarization is more accurate than live chunked mode.

```bash
uv run scribe transcribe recording.wav
uv run scribe transcribe recording.wav --output transcripts/meeting.md --speakers 3
```

### Transcribe + Claude summary

Send the transcript to Claude for cleanup, a summary, and action items. Requires `ANTHROPIC_API_KEY` in `.env`.

```bash
uv run scribe transcribe recording.wav --claude
```

Claude appends a **Summary & Action Items** section to the markdown output.

---

## Output format

Transcripts are saved as markdown:

```markdown
# Transcript

_Started: 2026-05-07 10:55_

> **[00:00] SPEAKER_00:** Hey, can everyone hear me?

> **[00:04] SPEAKER_01:** Yep, loud and clear.

> **[00:07] SPEAKER_00:** Great, let's get started.
```

Re-running against an existing file appends with a `--- Resumed: timestamp` separator rather than overwriting.

---

## Recommended workflow

```bash
# During the call — record to WAV (no processing lag)
uv run scribe record --device 9 --output recording.wav

# After the call — transcribe with full diarization + Claude summary
uv run scribe transcribe recording.wav --claude --output transcripts/meeting.md
```

Or go fully live:

```bash
uv run scribe live --device 9 --save-wav recording.wav --output transcripts/meeting.md
```

---

## Notes

- **Silence is skipped** — chunks below an energy threshold are not sent to Whisper, preventing hallucinations on silent audio.
- **Speaker IDs are consistent** across chunks in live mode but may not match between separate runs.
- **First run is slow** — models download once and are cached in `~/.cache/huggingface`.
- **Privacy** — all processing is local. Nothing is sent to any server unless you use `--claude`.
