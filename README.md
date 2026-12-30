# local-transcribe

Local live audio transcriber, dictation tool, Video-to-SRT generator, and LLM Notes / Subtitle Translation suite powered by MLX Whisper, FastAPI, an OpenAI-compatible LLM backend (e.g., `llama-server`), a zero-build Web UI, and a Tauri desktop app for macOS and Windows.

## Requirements

**Server (Apple Silicon Mac):**
- macOS on Apple Silicon (Metal GPU)
- Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` / `ffprobe` (for Video → SRT)
- Xcode Command Line Tools (`swiftc`) for native macOS ScreenCaptureKit audio/screen capture

**Desktop client (optional, macOS or Windows):**
- Node.js + Rust/Cargo (for building the Tauri app in `desktop/`)
- **Optional LLM server:** any OpenAI-compatible `/v1/chat/completions` server (e.g. `llama-server` on port `9931`) for Notes generation and SRT translation.

## Quickstart

### Web UI + Server

```zsh
uv sync
cp .env.example .env   # optional: customize host, port, VAD defaults, LLM endpoint/profile
uv run local-transcribe serve
```

Open `http://127.0.0.1:8765`.

> **macOS Privacy Isolation (recommended):** Run the backend inside `LocalTranscribeServer.app` so Screen & System Audio Recording / Microphone permissions attach to it instead of `iTerm.app` / `Terminal.app`:
> ```zsh
> ./scripts/start-server.sh          # or: uv run local-transcribe server-app
> ./scripts/start-server.sh --lan    # expose on local Wi-Fi (0.0.0.0)
> ```

### Desktop App (Tauri)

```zsh
# macOS (starts backend if needed + launches Local Transcribe.app)
./scripts/start-app.sh             # add --dev for hot reload, --rebuild to force rebuild, --detach for background

# Windows (build desktop client pointing at your Mac server)
powershell -ExecutionPolicy Bypass -File scripts/build-windows.ps1
```

The desktop app includes a floating overlay window (with position persistence & window/display following), native loopback/system audio capture on macOS & Windows, per-client session scoping, global hotkeys, and live dictation.

## Remote Usage (SSH or Local Wi-Fi)

- **Via SSH tunnel (recommended for remote browser mic/audio):**
  ```zsh
  ssh -L 8765:127.0.0.1:8765 <user>@<mac-host>
  ```
  Open `http://localhost:8765` on the remote laptop (or connect the desktop app to `http://127.0.0.1:8765`).
- **Over local Wi-Fi:**
  - Server-side Mac capture / Desktop client: `./scripts/start-server.sh --lan` (or `uv run local-transcribe serve --host 0.0.0.0`) → `http://<mac-ip>:8765`
  - Client browser capture over Wi-Fi (requires HTTPS): `uv run local-transcribe serve --host 0.0.0.0 --https` → `https://<mac-ip>:8765` (auto-generates a self-signed cert in `./.cache/certs/`).

## Features

### Transcription, Audio & Visual Cues
- **Explicit Capture Modes:** Switch between **This Browser / Desktop (Client)** and **Server Mac (Host)**. Multi-client sessions are isolated by `X-Client-Id` / `client_id`.
- **Audio Sources:** `Mic`, `System Audio` (ScreenCaptureKit on macOS, WASAPI loopback on Windows, `getDisplayMedia` in Chrome/Edge), and `Mic + System (Mixed)` with live peak meters and optional pre-mix mic VAD / hold-to-talk gating.
- **Live Dictation & Auto-Paste (Desktop):** Burst or streaming delivery that pastes directly into the active external app (falls back to clipboard copy if macOS Accessibility isn't granted).
- **Visual Cues & Window Picker:** Grab a specific window or display manually (`Alt+G`) or record automatically (`Alt+V`) with **Change Detection** or **Fixed Interval + Dedupe**.
- **Video → SRT:** Upload a video/audio file or pass a server-local path, with optional scene-change keyframe extraction (`ffmpeg`) into `./.cache/jobs/<id>/frames/`.
- **Exports & Unified Cache (`./.cache/`):** Copy or export `.txt` / `.md` / `.srt` (`.md` bundles a `.zip` with `transcript.md` + `frames/` when visual cues exist). Manage all local data via the UI or `local-transcribe clear-cache`.

### LLM Notes & SRT Translation (Phase 2)
Connect any OpenAI-compatible endpoint (configured in `.env` or live in **Settings → LLM Endpoint**). Includes a trace viewer for inspecting prompts, tokens, timings, and attached frames.

- **Notes & Summary:** Grounded, rolling-context Markdown notes with presets (`Detailed`, `Class / Study`, `Summary`, `Action Items`, custom), multimodal visual marker embedding (`[[V1]]`), tree-reduce consolidation, and offline-safe **HTML export with LaTeX math rendering**.
- **Model Profiles (`src/local_transcribe/llm/profiles.py`):** Adapt sampler defaults, context window, extra request keys, capabilities, and translation strategy per model family:
  | Profile | Best for | Defaults & Strategy |
  | :--- | :--- | :--- |
  | `gemma4` *(default)* | Gemma 4 / general VLMs | Vision + Notes + Call A scene brief + JSON schema batch (`temp=1.0`, `top_p=0.95`, `top_k=64`, `repeat_penalty=1.1`, `ctx=16384`) |
  | `hy-mt3-context` | `tencent/Hy-MT3-7B` (text-only MT) | `user`-only prompt with `[Background Information]`, glossary, rolling prior cues, and `<sN>` XML tag batching (`temp=0.7`, `top_p=0.6`, `top_k=20`, `repeat_penalty=1.05`, `ctx=4096`, no Notes/vision) |
  | `hy-mt3-scene` | Hy-MT3 variants that summarize well (e.g. `heresy-ara`) | Text-only Call A rolling scene brief fed into Call B `[Background Information]` + `<sN>` XML tags |
  | `direct-mt` | Strict barebones MT models | 1-to-1 `user`-only per-cue translation, no batching/context/glossary/Notes |

  Add or override custom profiles in `./.cache/llm_profiles.json`. The server also probes llama-server's `/props` endpoint to report live `n_ctx` and modalities.
- **SRT Translation Controls:** Choose a **strategy override** (`scene_grounded`, `xml_batch`, `pipe_batch`, `per_cue`), optional **glossary** (`src = dst`, `src -> dst`, `src: dst`), optional **background / tone context**, bilingual output, and thermal cooldowns. Tag/pipe batching automatically falls back per-cue for any missing or mismatched index.

## Testing a New Translation / LLM Model

Use the built-in smoke-test script to check direct translation, glossary adherence, `[Background Information]` disambiguation, rolling context, batching format speed/reliability (`|||`, `<sN>`, JSON, raw SRT), summarization, and `/props`:

```zsh
python3 scripts/smoke_test_llm.py http://127.0.0.1:9931
python3 scripts/smoke_test_llm.py http://127.0.0.1:9931 --temp 0.7 --top-p 0.6 --top-k 20
```

## Default Keyboard Shortcuts

Web UI defaults (configurable via `.env` / `src/local_transcribe/config.py`):

| Shortcut | Action |
| :--- | :--- |
| `Alt+S` | Start / Stop recording |
| `Alt+P` | Pause / Resume recording |
| `Alt+C` | Copy transcript |
| `Alt+X` | Clear live view (keeps saved session) |
| `Alt+G` | Grab current screen / window frame |
| `Alt+V` | Toggle Record Visual Cues |

Desktop global shortcuts (configurable in **Settings**, including Dictate & Paste defaulting to `Alt+Shift+D` and Mic Gate) work while Zoom/Teams or other apps are focused.

## CLI & Helper Scripts

```zsh
uv run local-transcribe serve [--lan] [--https] [--preload]
uv run local-transcribe server-app [--lan] [--detach|--stop|--status]
uv run local-transcribe srt /path/to/video.mp4 --extract-frames
uv run local-transcribe devices                      # List server CoreAudio inputs
uv run local-transcribe windows                      # List capturable macOS windows & displays
uv run local-transcribe setup-audio                  # Pre-compile ScreenCaptureKit helpers
uv run local-transcribe clear-cache --scope all      # Clear sessions / uploads / jobs (--dry-run, --client-id)
uv run pytest -v                                     # Run Python test suite

node scripts/bump-version.mjs 0.5.0                  # Bump version across Python + Tauri manifests
python3 scripts/smoke_test_llm.py <url>              # Smoke-test a local OpenAI-compatible model
./scripts/clear-cache.sh                             # Wrapper for cache cleanup
./scripts/sign-app.sh                                # Sign macOS bundle
```
