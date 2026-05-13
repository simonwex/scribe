"""Interactive device picker with live RMS metering."""

from __future__ import annotations

import atexit
import curses
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

_interrupted = False

# Silence the sounddevice atexit traceback on KeyboardInterrupt.
# atexit handlers run LIFO, so this runs before sounddevice's _exit_handler.
def _quiet_stderr_on_interrupt() -> None:
    if _interrupted:
        try:
            sys.stderr = open(os.devnull, "w")
        except Exception:
            pass

atexit.register(_quiet_stderr_on_interrupt)

from .audio import list_input_devices, DeviceInfo

PROJECT_DIR = Path(__file__).parent.parent

DB_MIN = -60.0
DB_MAX = 0.0
METER_WIDTH = 20
REFRESH_HZ = 10
NAME_MAX = 32


def _to_db(v: float) -> float:
    return max(DB_MIN, min(DB_MAX, 20.0 * math.log10(max(v, 1e-9))))


def _db_to_fill(db: float) -> int:
    return int((db - DB_MIN) / (DB_MAX - DB_MIN) * METER_WIDTH)


GREEN_END = _db_to_fill(-18.0)
YELLOW_END = _db_to_fill(-6.0)


class _DeviceMonitor:
    def __init__(self, devices: list[DeviceInfo]):
        self._devices = devices
        self._rms: dict[int, float] = {d.index: 0.0 for d in devices}
        self._peak: dict[int, float] = {d.index: 0.0 for d in devices}
        self._available: dict[int, bool] = {}
        self._streams: list[sd.InputStream] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        for dev in self._devices:
            try:
                stream = sd.InputStream(
                    device=dev.index,
                    channels=1,
                    samplerate=dev.default_samplerate,
                    dtype="float32",
                    blocksize=2048,
                    callback=self._make_callback(dev.index),
                )
                stream.start()
                self._streams.append(stream)
                self._available[dev.index] = True
            except Exception:
                self._available[dev.index] = False

    def _make_callback(self, idx: int):
        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if indata.size > 0:
                rms = float(np.sqrt(np.mean(indata ** 2)))
                with self._lock:
                    self._rms[idx] = rms
        return callback

    def tick(self) -> None:
        with self._lock:
            for idx in self._peak:
                cur = self._rms.get(idx, 0.0)
                if cur > self._peak[idx]:
                    self._peak[idx] = cur
                else:
                    self._peak[idx] *= 0.88

    def rms(self, idx: int) -> float:
        with self._lock:
            return self._rms.get(idx, 0.0)

    def peak(self, idx: int) -> float:
        with self._lock:
            return self._peak.get(idx, 0.0)

    def available(self, idx: int) -> bool:
        return self._available.get(idx, False)

    def stop(self) -> None:
        for s in self._streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self._streams.clear()


def _draw_bar(stdscr, row: int, col: int, rms: float, use_color: bool) -> None:
    db = _to_db(rms)
    fill = max(0, min(_db_to_fill(db), METER_WIDTH))
    for j in range(METER_WIDTH):
        ch = "█" if j < fill else "░"
        if use_color:
            if j < fill:
                if j < GREEN_END:
                    attr = curses.color_pair(2)
                elif j < YELLOW_END:
                    attr = curses.color_pair(3)
                else:
                    attr = curses.color_pair(4)
            else:
                attr = curses.color_pair(5) | curses.A_DIM
        else:
            attr = curses.A_NORMAL if j < fill else curses.A_DIM
        stdscr.addstr(row, col + j, ch, attr)


def _run_picker(stdscr, extra_args: list[str]) -> int:
    devices = list_input_devices()
    if not devices:
        return -1

    monitor = _DeviceMonitor(devices)
    monitor.start()

    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.keypad(True)

    use_color = curses.has_colors()
    if use_color:
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_GREEN, -1)
        curses.init_pair(3, curses.COLOR_YELLOW, -1)
        curses.init_pair(4, curses.COLOR_RED, -1)
        curses.init_pair(5, curses.COLOR_WHITE, -1)

    cursor = 0
    selected = None

    while selected is None:
        monitor.tick()
        stdscr.erase()
        h, w = stdscr.getmaxyx()

        # Header
        header_attr = (curses.color_pair(1) | curses.A_BOLD) if use_color else curses.A_BOLD
        stdscr.addstr(0, 0, "  Select audio input device"[:w], header_attr)
        stdscr.addstr(1, 0, ("  " + "─" * max(0, w - 3))[:w])

        # Rows
        for i, dev in enumerate(devices):
            row = i + 2
            if row >= h - 2:
                break

            is_cursor = (i == cursor)
            avail = monitor.available(dev.index)
            rms = monitor.rms(dev.index) if avail else 0.0
            db = _to_db(rms)

            prefix = "▶ " if is_cursor else "  "
            name = dev.name[:NAME_MAX]
            info = f"({int(dev.default_samplerate)} Hz, {dev.max_input_channels} ch)"
            db_str = f" {db:+.0f}dB" if avail else "  ---  "

            # Fixed-width columns
            label = f"{prefix}[{dev.index:2d}] {name:<{NAME_MAX}}  {info:<22}"
            label = label[:w]

            row_attr = curses.A_REVERSE if is_cursor else curses.A_NORMAL
            stdscr.addstr(row, 0, label, row_attr)

            bar_x = len(label)
            if avail and bar_x + METER_WIDTH + 8 < w:
                stdscr.addstr(row, bar_x, " ")
                _draw_bar(stdscr, row, bar_x + 1, rms, use_color)
                stdscr.addstr(row, bar_x + 1 + METER_WIDTH, db_str[:w - bar_x - METER_WIDTH - 1])
            elif not avail and bar_x + 6 < w:
                stdscr.addstr(row, bar_x, "  (unavailable)", curses.A_DIM)

        # Footer
        footer = "  ↑↓ navigate   Enter start   q quit"
        try:
            stdscr.addstr(h - 1, 0, footer[:w], curses.A_DIM)
        except curses.error:
            pass

        stdscr.refresh()

        key = stdscr.getch()
        if key == curses.KEY_UP:
            cursor = max(0, cursor - 1)
        elif key == curses.KEY_DOWN:
            cursor = min(len(devices) - 1, cursor + 1)
        elif key in (curses.KEY_ENTER, ord('\n'), ord('\r')):
            selected = devices[cursor].index
        elif key in (ord('q'), ord('Q'), 27):
            selected = -1
        else:
            time.sleep(1.0 / REFRESH_HZ)

    monitor.stop()
    return selected


def main() -> None:
    extra_args = [a for a in sys.argv[1:] if a not in ("-h", "--help")]
    if "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: scribe [LIVE_OPTIONS...]\n\nShows a live device picker with RMS metering. Arrow keys to navigate, Enter to start, q to quit.\nAny options are forwarded to `scribe live`.")
        sys.exit(0)

    try:
        result = curses.wrapper(lambda stdscr: _run_picker(stdscr, extra_args))
    except KeyboardInterrupt:
        global _interrupted
        _interrupted = True
        sys.exit(0)

    if result == -1:
        sys.exit(0)

    cmd = ["uv", "run", "--directory", str(PROJECT_DIR), "scribe", "live", "--device", str(result)]
    cmd.extend(extra_args)
    os.execvp("uv", cmd)


if __name__ == "__main__":
    main()
