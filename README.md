# local-transcribe

Lightweight local live audio transcriber and Video-to-SRT generator powered by MLX Whisper (`mlx-community/whisper-small-mlx`), FastAPI, and a zero-build Web UI.

## Requirements

- macOS on Apple Silicon (Metal GPU)
- Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe` (for Video → SRT)
- Xcode Command Line Tools (`swiftc`) for native macOS System Audio capture (ScreenCaptureKit)

## Quickstart

```zsh
uv sync
cp .env.example .env   # optional: customize host, port, VAD defaults, shortcuts
uv run local-transcribe serve
```

> **macOS Privacy Isolation (optional):** To scope Screen & System Audio Recording / Microphone permissions strictly to `LocalTranscribeServer.app` instead of `iTerm.app` / `Terminal.app`:
> ```zsh
> uv run local-transcribe server-app
> ```

Open `http://127.0.0.1:8765`.

## Remote Usage (SSH or Local Wi-Fi)

- **Via SSH tunnel (recommended for remote browser mic/audio):**
  ```zsh
  ssh -L 8765:127.0.0.1:8765 <user>@<mac-host>
  ```
  Then open `http://localhost:8765` on the remote laptop. `localhost` is a browser secure context, so client mic and screen/tab audio work over plain HTTP.

- **Over local Wi-Fi:**
  - Server-side Mac capture only: `uv run local-transcribe serve --host 0.0.0.0` → open `http://<mac-ip>:8765`
  - Client browser capture over Wi-Fi (requires HTTPS): `uv run local-transcribe serve --host 0.0.0.0 --https` → open `https://<mac-ip>:8765` (generates a self-signed cert in `./.cache/certs/`).

## Features

- **Explicit Capture Modes:** Switch cleanly between **This Browser (Client)** (captures on the machine viewing the UI) and **Server Mac (Host)** (captures directly on the Mac). The top status pill always shows which host is actively capturing.
- **Audio Sources:** `Mic`, `System Audio` (macOS ScreenCaptureKit on server; `getDisplayMedia` *"Also share system audio"* in Chrome/Edge on client), and `Mic + System (Mixed)` for Zoom/Teams calls.
- **Visual Cues & Window Picker:**
  - Select a specific **Zoom / Teams window or display** (`ScreenCaptureKit` on Mac) or reuse your browser screen share.
  - **Grab Screen (`Alt+G`)** manually anytime during a call (even when visual auto-recording is off).
  - **Record Visual Cues (`Alt+V`)** armable before Start or toggled mid-call, with **Change Detection** (skips identical frames) or **Fixed Interval + Dedupe**.
  - **Video → SRT Keyframes (`ffmpeg`):** Automatically extracts deduplicated scene-change keyframes into `./.cache/jobs/<id>/frames/` (or `--extract-frames` via CLI).
- **Live VAD Chunking:** Splits speech automatically on configurable silence gaps (`1.0s` default) with live RMS meter, pre-roll, min-speech filter, and max-chunk guard.
- **Transcript Controls:** Live timestamps on screen, **Include timestamps** toggle for Copy/Export (off by default), `.txt` / `.md` / `.srt` export (`.md` automatically bundles a `.zip` with `transcript.md` + interleaved `frames/` images when visual cues were recorded), and session history.
- **Video → SRT:** Upload a video/audio file from the browser or point to a file path on the server, or run via CLI:
  ```zsh
  uv run local-transcribe srt /path/to/video.mp4 --extract-frames
  ```
- **Unified Local Cache (`./.cache/`):** All sessions, uploads, SRT jobs, certs, and helper binaries live under `./.cache/` and can be inspected or cleared directly from the **Cache** panel in the UI.

## Default Keyboard Shortcuts

Configurable via `.env` / `src/local_transcribe/config.py`:

| Shortcut | Action |
| :--- | :--- |
| `Alt+S` | Start / Stop recording |
| `Alt+P` | Pause / Resume recording |
| `Alt+C` | Copy transcript |
| `Alt+X` | Clear live view (keeps saved session) |
| `Alt+G` | Grab current screen / window frame |
| `Alt+V` | Toggle Record Visual Cues |

## Other CLI Commands

```zsh
uv run local-transcribe devices       # List server CoreAudio input devices
uv run local-transcribe windows       # List capturable macOS windows & displays
uv run local-transcribe setup-audio   # Pre-compile ScreenCaptureKit audio & visual helpers
uv run pytest -v                      # Run automated tests
```
