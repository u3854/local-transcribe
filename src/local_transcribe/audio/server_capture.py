"""Server-side macOS audio capture (Mic via sounddevice, System via ScreenCaptureKit)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import sounddevice as sd

from local_transcribe.config import Settings

ServerSource = Literal["mic", "system", "both"]

_SWIFT_SOURCE = Path(__file__).resolve().parent.parent / "native" / "sc_audio_capture.swift"


def list_input_devices() -> list[dict]:
    """Return available CoreAudio input devices via sounddevice."""
    devices: list[dict] = []
    try:
        default_in = sd.default.device[0]
        for idx, dev in enumerate(sd.query_devices()):
            if int(dev.get("max_input_channels", 0)) > 0:
                devices.append(
                    {
                        "id": idx,
                        "name": str(dev["name"]),
                        "channels": int(dev["max_input_channels"]),
                        "default_samplerate": float(dev["default_samplerate"]),
                        "is_default": idx == default_in,
                    }
                )
    except Exception:
        return []
    return devices


def swift_helper_status(settings: Settings, bin_name: str) -> dict:
    """Report whether a ScreenCaptureKit Swift helper is supported and compiled."""
    bin_path = settings.bin_dir / bin_name
    swiftc = shutil.which("swiftc")
    return {
        "supported": sys.platform == "darwin" and swiftc is not None,
        "compiled": bin_path.is_file(),
        "binary_path": str(bin_path),
    }


def compile_swift_helper(
    settings: Settings,
    *,
    source_path: Path,
    bin_name: str,
    frameworks: list[str],
    label: str = "ScreenCaptureKit helper",
) -> Path:
    """Compile and cache a Swift helper binary under `CACHE_DIR/bin/` if needed."""
    if sys.platform != "darwin":
        raise RuntimeError(f"{label} is only supported on macOS.")
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError("Swift compiler (swiftc) not found. Install Xcode Command Line Tools.")

    settings.bin_dir.mkdir(parents=True, exist_ok=True)
    bin_path = settings.bin_dir / bin_name
    if bin_path.is_file() and bin_path.stat().st_mtime >= source_path.stat().st_mtime:
        return bin_path

    module_cache = settings.cache_dir / "swift-module-cache"
    module_cache.mkdir(parents=True, exist_ok=True)
    cmd = [
        swiftc,
        "-O",
        "-parse-as-library",
        "-module-cache-path",
        str(module_cache),
        str(source_path),
    ]
    for fw in frameworks:
        cmd.extend(["-framework", fw])
    cmd.extend(["-o", str(bin_path)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile {label}:\n{res.stderr.strip()}")
    return bin_path


def sc_helper_status(settings: Settings) -> dict:
    """Report whether ScreenCaptureKit audio helper is available / compiled."""
    return swift_helper_status(settings, "sc_audio_capture")


def ensure_sc_helper(settings: Settings) -> Path:
    """Compile the ScreenCaptureKit Swift audio helper on macOS if needed."""
    return compile_swift_helper(
        settings,
        source_path=_SWIFT_SOURCE,
        bin_name="sc_audio_capture",
        frameworks=["AppKit", "ScreenCaptureKit", "AVFoundation", "CoreMedia", "Foundation"],
        label="ScreenCaptureKit audio helper",
    )


class ServerAudioCapture:
    """Captures 16 kHz mono float32 audio on the server host."""

    def __init__(
        self,
        settings: Settings,
        *,
        source: ServerSource,
        device_id: int | None,
        on_samples: Callable[[np.ndarray], None],
        on_error: Callable[[str], None],
        audio_app_bundle_id: str | None = None,
        audio_app_pid: int | None = None,
        audio_app_name: str | None = None,
    ) -> None:
        self.settings = settings
        self.source = source
        self.device_id = device_id
        self.on_samples = on_samples
        self.on_error = on_error
        self.audio_app_bundle_id = (audio_app_bundle_id or "").strip() or None
        self.audio_app_pid = int(audio_app_pid) if audio_app_pid else None
        self.audio_app_name = (audio_app_name or "").strip() or None

        self._stop_event = threading.Event()
        self._mic_stream: sd.InputStream | None = None
        self._sc_proc: subprocess.Popen[bytes] | None = None
        self._threads: list[threading.Thread] = []

        self._lock = threading.Lock()
        self._mic_buf: deque[np.ndarray] = deque()
        self._sys_buf: deque[np.ndarray] = deque()

    def start(self) -> None:
        """Start capturing from Mic, System Audio, or Both (mixed)."""
        if self.source in ("system", "both"):
            bin_path = ensure_sc_helper(self.settings)
            self._start_sc_process(bin_path)

        if self.source in ("mic", "both"):
            self._start_mic_stream()

        if self.source == "both":
            mixer = threading.Thread(target=self._mixer_loop, daemon=True)
            mixer.start()
            self._threads.append(mixer)

    def stop(self) -> None:
        """Cleanly terminate streams and subprocesses."""
        self._stop_event.set()
        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:
                pass
            self._mic_stream = None

        if self._sc_proc is not None:
            try:
                self._sc_proc.terminate()
                self._sc_proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._sc_proc.kill()
                except Exception:
                    pass
            self._sc_proc = None

        for t in self._threads:
            t.join(timeout=1.5)
        self._threads.clear()

    def _start_mic_stream(self) -> None:
        sr = self.settings.sample_rate
        blocksize = int(sr * 0.05)  # 50 ms

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if self._stop_event.is_set():
                return
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            if self.source == "mic":
                self.on_samples(mono)
            else:
                with self._lock:
                    self._mic_buf.append(mono)

        self._mic_stream = sd.InputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            device=self.device_id,
            callback=callback,
        )
        self._mic_stream.start()

    def _build_sc_command(self, bin_path: Path) -> list[str]:
        cmd = [str(bin_path)]
        if self.audio_app_bundle_id:
            cmd.extend(["--bundle-id", self.audio_app_bundle_id])
        if self.audio_app_pid and self.audio_app_pid > 0:
            cmd.extend(["--pid", str(self.audio_app_pid)])
        if self.audio_app_name:
            cmd.extend(["--app-name", self.audio_app_name])
        return cmd

    def _start_sc_process(self, bin_path: Path) -> None:
        proc = subprocess.Popen(
            self._build_sc_command(bin_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._sc_proc = proc

        # Wait briefly for READY or immediate permission failure
        ready_deadline = time.monotonic() + 5.0
        stderr_lines: list[str] = []
        assert proc.stderr is not None

        def read_stderr() -> None:
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                stderr_lines.append(line)
                if line != "READY" and not self._stop_event.is_set() and proc.poll() not in (None, 0):
                    self.on_error(line)

        err_thread = threading.Thread(target=read_stderr, daemon=True)
        err_thread.start()
        self._threads.append(err_thread)

        while time.monotonic() < ready_deadline:
            if "READY" in stderr_lines:
                break
            if proc.poll() is not None:
                err_msg = "\n".join(stderr_lines) or f"Helper exited with code {proc.returncode}"
                raise RuntimeError(err_msg)
            time.sleep(0.05)

        if "READY" not in stderr_lines and proc.poll() is not None:
            raise RuntimeError("\n".join(stderr_lines) or "ScreenCaptureKit helper failed to start.")

        reader = threading.Thread(target=self._read_sc_stdout, args=(proc,), daemon=True)
        reader.start()
        self._threads.append(reader)

    def _read_sc_stdout(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        # 50 ms of 16 kHz float32 = 800 * 4 = 3200 bytes
        chunk_bytes = int(self.settings.sample_rate * 0.05) * 4
        while not self._stop_event.is_set():
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            valid = len(data) - (len(data) % 4)
            if valid <= 0:
                continue
            arr = np.frombuffer(data[:valid], dtype=np.float32).copy()
            if self.source == "system":
                self.on_samples(arr)
            else:
                with self._lock:
                    self._sys_buf.append(arr)

    def _mixer_loop(self) -> None:
        """Mix Mic + System buffers into one 16 kHz stream every 50 ms."""
        sr = self.settings.sample_rate
        hop = int(sr * 0.05)
        mic_tail = np.empty(0, dtype=np.float32)
        sys_tail = np.empty(0, dtype=np.float32)

        while not self._stop_event.is_set():
            time.sleep(0.05)
            with self._lock:
                mic_parts = [mic_tail] if mic_tail.size else []
                while self._mic_buf:
                    mic_parts.append(self._mic_buf.popleft())
                sys_parts = [sys_tail] if sys_tail.size else []
                while self._sys_buf:
                    sys_parts.append(self._sys_buf.popleft())

            mic_arr = np.concatenate(mic_parts) if mic_parts else np.empty(0, dtype=np.float32)
            sys_arr = np.concatenate(sys_parts) if sys_parts else np.empty(0, dtype=np.float32)

            if mic_arr.size < hop and sys_arr.size < hop:
                mic_tail = mic_arr
                sys_tail = sys_arr
                continue

            take = max(mic_arr.size, sys_arr.size)
            # Align to hop multiples when both have data, otherwise drain available
            n = min(mic_arr.size, sys_arr.size) if (mic_arr.size >= hop and sys_arr.size >= hop) else take
            if n == 0:
                mic_tail = mic_arr
                sys_tail = sys_arr
                continue

            m_slice = mic_arr[:n] if mic_arr.size >= n else np.pad(mic_arr, (0, n - mic_arr.size))
            s_slice = sys_arr[:n] if sys_arr.size >= n else np.pad(sys_arr, (0, n - sys_arr.size))
            mic_tail = mic_arr[n:] if mic_arr.size > n else np.empty(0, dtype=np.float32)
            sys_tail = sys_arr[n:] if sys_arr.size > n else np.empty(0, dtype=np.float32)

            mixed = np.clip(0.55 * m_slice + 0.65 * s_slice, -1.0, 1.0).astype(np.float32)
            self.on_samples(mixed)
