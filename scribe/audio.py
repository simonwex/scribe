"""Audio device listing and continuous capture with VAD gating."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

CAPTURE_RATE = 44100
WHISPER_RATE = 16000
CHANNELS = 1
CHUNK_SECONDS = 10
OVERLAP_SECONDS = 2
DTYPE = "float32"


@dataclass
class DeviceInfo:
    index: int
    name: str
    max_input_channels: int
    default_samplerate: float

    def __str__(self) -> str:
        return f"[{self.index:2d}] {self.name}  ({int(self.default_samplerate)} Hz, {self.max_input_channels} ch)"


def list_input_devices() -> list[DeviceInfo]:
    devices = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            devices.append(
                DeviceInfo(
                    index=i,
                    name=d["name"],
                    max_input_channels=d["max_input_channels"],
                    default_samplerate=d["default_samplerate"],
                )
            )
    return devices


def _to_mono_float32(data: np.ndarray) -> np.ndarray:
    """Convert any channel layout to mono float32."""
    if data.size == 0:
        return np.zeros(0, dtype=np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data.astype(np.float32)


def _downsample(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Resample audio using a simple rational ratio."""
    from math import gcd
    g = gcd(from_rate, to_rate)
    up = to_rate // g
    down = from_rate // g
    return resample_poly(audio, up, down).astype(np.float32)


@dataclass
class AudioChunk:
    audio: np.ndarray   # 16 kHz mono float32
    start_time: float   # wall-clock seconds since capture began
    end_time: float


class AudioCapture:
    """
    Continuous capture from a sounddevice input, yielding 16 kHz mono
    AudioChunks of ~30 s with 2 s overlap via an internal queue.
    """

    def __init__(
        self,
        device: int | str | None = None,
        chunk_seconds: int = CHUNK_SECONDS,
        overlap_seconds: int = OVERLAP_SECONDS,
        wav_path: str | None = None,
    ):
        self.device = device
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.wav_path = wav_path

        self._q: queue.Queue[AudioChunk | None] = queue.Queue()
        self._raw_buf: list[np.ndarray] = []
        self._raw_samples = 0
        self._start_wall: float = 0.0
        self._stream: sd.InputStream | None = None
        self._wav_writer: sf.SoundFile | None = None
        self._lock = threading.Lock()
        self._stopped = False
        self.level_rms: float = 0.0  # updated every ~100ms callback block

        info = sd.query_devices(device, "input")
        self._capture_rate = int(info["default_samplerate"])
        self._capture_channels = int(info["max_input_channels"])
        self._chunk_cap_samples = int(self._capture_rate * chunk_seconds)
        self._overlap_cap_samples = int(self._capture_rate * overlap_seconds)

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        mono = _to_mono_float32(indata)
        self.level_rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size > 0 else 0.0
        with self._lock:
            self._raw_buf.append(mono.copy())
            self._raw_samples += len(mono)

            if self._wav_writer is not None:
                self._wav_writer.write(mono)

            if self._raw_samples >= self._chunk_cap_samples:
                raw = np.concatenate(self._raw_buf)
                chunk_audio = raw[: self._chunk_cap_samples]
                ws16 = _downsample(chunk_audio, self._capture_rate, WHISPER_RATE)

                elapsed_end = self._raw_samples / self._capture_rate
                elapsed_start = elapsed_end - self.chunk_seconds
                self._q.put(
                    AudioChunk(
                        audio=ws16,
                        start_time=max(0.0, elapsed_start),
                        end_time=elapsed_end,
                    )
                )

                # Keep overlap at the tail
                keep = raw[self._chunk_cap_samples - self._overlap_cap_samples :]
                self._raw_buf = [keep]
                self._raw_samples = len(keep)

    def start(self) -> None:
        if self.wav_path:
            self._wav_writer = sf.SoundFile(
                self.wav_path,
                mode="w",
                samplerate=self._capture_rate,
                channels=self._capture_channels,
                format="WAV",
                subtype="FLOAT",
            )
        self._start_wall = time.time()
        self._stream = sd.InputStream(
            device=self.device,
            channels=self._capture_channels,
            samplerate=self._capture_rate,
            dtype=DTYPE,
            callback=self._callback,
            blocksize=int(self._capture_rate * 0.1),  # 100 ms blocks
        )
        self._stream.start()

    def stop(self) -> None:
        self._stopped = True
        if self._stream:
            self._stream.stop()
            self._stream.close()

        # Flush remaining audio as a final (possibly short) chunk
        with self._lock:
            if self._raw_samples > 0:
                raw = np.concatenate(self._raw_buf)
                ws16 = _downsample(raw, self._capture_rate, WHISPER_RATE)
                elapsed_end = self._raw_samples / self._capture_rate
                elapsed_start = max(0.0, elapsed_end - len(raw) / self._capture_rate)
                self._q.put(
                    AudioChunk(audio=ws16, start_time=elapsed_start, end_time=elapsed_end)
                )
            self._q.put(None)  # sentinel

        if self._wav_writer:
            self._wav_writer.close()

    def chunks(self) -> Iterator[AudioChunk]:
        """Yield chunks until stop() is called."""
        while True:
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                if self._stopped:
                    break
                continue
            if item is None:
                break
            yield item
