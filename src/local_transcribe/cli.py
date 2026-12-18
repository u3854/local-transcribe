"""CLI entrypoint for local-transcribe."""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import uvicorn

from local_transcribe.audio.server_capture import (
    ensure_sc_helper,
    list_input_devices,
)
from local_transcribe.config import Settings, detect_lan_ip, get_settings
from local_transcribe.server.app import create_app
from local_transcribe.server.isolated_app import (
    get_server_app_status,
    launch_server_app,
    stop_server_app,
)
from local_transcribe.storage.cache import CacheManager, _format_bytes_human, sanitize_client_id
from local_transcribe.stt.srt import extract_audio_wav, transcribe_wav_to_srt
from local_transcribe.stt.whisper_engine import WhisperEngine
from local_transcribe.visual.mac_capture import ensure_sc_screen_helper, list_capture_targets
from local_transcribe.visual.video_frames import extract_video_keyframes


def _ensure_self_signed_cert(settings: Settings) -> tuple[Path, Path]:
    cert_path = settings.certs_dir / "cert.pem"
    key_path = settings.certs_dir / "key.pem"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("openssl not found; cannot generate self-signed TLS cert.")

    settings.certs_dir.mkdir(parents=True, exist_ok=True)
    lan_ip = detect_lan_ip()
    san_entries = ["DNS:localhost", "IP:127.0.0.1"]
    if lan_ip:
        san_entries.append(f"IP:{lan_ip}")

    cmd = [
        openssl,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-nodes",
        "-sha256",
        "-days",
        "365",
        "-subj",
        "/CN=local-transcribe",
        "-addext",
        f"subjectAltName={','.join(san_entries)}",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to generate TLS cert:\n{res.stderr.strip()}")
    return cert_path, key_path


def _collect_serve_args(args: argparse.Namespace) -> list[str]:
    forwarded: list[str] = []
    if getattr(args, "lan", False):
        forwarded.extend(["--host", "0.0.0.0"])
    elif args.host:
        forwarded.extend(["--host", str(args.host)])
    if args.port:
        forwarded.extend(["--port", str(args.port)])
    if args.https:
        forwarded.append("--https")
    if args.preload:
        forwarded.append("--preload")
    if args.no_keep_loaded:
        forwarded.append("--no-keep-loaded")
    return forwarded


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> None:
    if getattr(args, "isolated_app", False):
        launch_server_app(settings, serve_args=_collect_serve_args(args), detach=False)
        return

    host = "0.0.0.0" if getattr(args, "lan", False) else (args.host or settings.host)
    port = args.port or settings.port
    use_https = args.https or settings.https
    keep_loaded = not args.no_keep_loaded if args.no_keep_loaded else settings.keep_model_loaded

    eff_settings = replace(settings, host=host, port=port, https=use_https, keep_model_loaded=keep_loaded)
    app = create_app(eff_settings, preload=args.preload)

    scheme = "https" if use_https else "http"
    print(f"local-transcribe listening on {scheme}://{host}:{port}")
    if host == "0.0.0.0":
        lan_ip = detect_lan_ip()
        if lan_ip:
            print(f"LAN URL: {scheme}://{lan_ip}:{port}")
    else:
        print(f"SSH tunnel from another machine: ssh -L {port}:{host}:{port} <user>@{socket.gethostname()}")

    uvicorn_kwargs: dict = {
        "app": app,
        "host": host,
        "port": port,
        "log_level": "info",
    }
    if use_https:
        cert_path, key_path = _ensure_self_signed_cert(eff_settings)
        uvicorn_kwargs["ssl_certfile"] = str(cert_path)
        uvicorn_kwargs["ssl_keyfile"] = str(key_path)

    uvicorn.run(**uvicorn_kwargs)


def _cmd_srt(args: argparse.Namespace, settings: Settings) -> None:
    media_path = Path(args.input).expanduser().resolve()
    if not media_path.is_file():
        print(f"Error: file not found: {media_path}", file=sys.stderr)
        sys.exit(1)

    out_path = Path(args.output).expanduser().resolve() if args.output else media_path.with_suffix(".srt")
    tmp_wav = settings.jobs_dir / f"cli_{media_path.stem}.wav"

    print(f"Extracting audio from {media_path.name}...")
    extract_audio_wav(
        media_path,
        tmp_wav,
        sample_rate=settings.sample_rate,
        ffmpeg_bin=settings.ffmpeg_bin,
        ffprobe_bin=settings.ffprobe_bin,
    )

    engine = WhisperEngine(settings)
    try:
        srt_text = transcribe_wav_to_srt(
            tmp_wav,
            engine,
            settings,
            on_progress=lambda frac, msg: print(f"[{int(frac * 100):3d}%] {msg}"),
        )
        out_path.write_text(srt_text, encoding="utf-8")
        print(f"Saved subtitles to {out_path}")

        if args.extract_frames:
            frames_dir = out_path.parent / f"{out_path.stem}_frames"
            frames = extract_video_keyframes(
                media_path,
                frames_dir,
                scene_threshold=settings.video_scene_threshold,
                fallback_interval_sec=settings.video_fallback_interval_sec,
                max_width=settings.visual_max_width,
                jpeg_quality=settings.visual_jpeg_quality,
                change_threshold=settings.visual_change_threshold,
                max_dup_distance=settings.visual_dhash_dup_distance,
                max_frames=settings.visual_max_frames_per_session,
                ffmpeg_bin=settings.ffmpeg_bin,
                ffprobe_bin=settings.ffprobe_bin,
            )
            print(f"Extracted {len(frames)} unique visual keyframe(s) to {frames_dir}")
    finally:
        tmp_wav.unlink(missing_ok=True)
        engine.unload()


def _cmd_devices(settings: Settings) -> None:
    print("Input audio devices (sounddevice):")
    devices = list_input_devices()
    if not devices:
        print("  (none detected)")
    for dev in devices:
        marker = " *default" if dev["is_default"] else ""
        print(f"  [{dev['id']}] {dev['name']} ({dev['channels']}ch @ {int(dev['default_samplerate'])} Hz){marker}")


def _cmd_setup_audio(settings: Settings) -> None:
    audio_path = ensure_sc_helper(settings)
    print(f"Compiled ScreenCaptureKit audio helper at: {audio_path}")
    screen_path = ensure_sc_screen_helper(settings)
    print(f"Compiled ScreenCaptureKit visual helper at: {screen_path}")


def _cmd_windows(settings: Settings) -> None:
    res = list_capture_targets(settings)
    if res.get("error"):
        print(f"Error: {res['error']}", file=sys.stderr)
        sys.exit(1)
    print("Capturable macOS windows & displays:")
    for t in res.get("targets", []):
        tag = "[MEETING]" if t.get("is_meeting_app") else f"[{t.get('target_type', 'window').upper()}]"
        print(f"  {tag} id={t['target_id']} {t['label']} ({t['width']}x{t['height']})")


def _cmd_server_app(args: argparse.Namespace, settings: Settings) -> None:
    if args.status:
        st = get_server_app_status(settings)
        if st["running"]:
            print(f"LocalTranscribeServer.app is running (app PID {st['app_pid']}, server PID {st['server_pid']})")
            print(f"Logs: {st['log_file']}")
        else:
            print("LocalTranscribeServer.app is not running.")
        return

    if args.stop:
        stopped = stop_server_app(settings)
        print("Stopped LocalTranscribeServer.app." if stopped else "LocalTranscribeServer.app is not running.")
        return

    launch_server_app(
        settings,
        serve_args=_collect_serve_args(args),
        detach=bool(args.detach),
    )


def _cmd_clear_cache(args: argparse.Namespace, settings: Settings) -> None:
    raw_cid = getattr(args, "client_id", None)
    client_id = sanitize_client_id(raw_cid) if raw_cid else None
    if raw_cid and client_id is None:
        print(f"Error: invalid client ID: {raw_cid!r}", file=sys.stderr)
        sys.exit(1)

    cache = CacheManager(settings)
    stats = cache.get_cache_stats(client_id=client_id)
    buckets = stats.get("buckets", {})
    target_keys = ("sessions",) if args.scope == "sessions" else (
        ("uploads", "jobs") if args.scope == "uploads_and_jobs" else ("sessions", "uploads", "jobs")
    )
    target_items = sum(int(buckets.get(k, {}).get("items", 0)) for k in target_keys)
    target_bytes = sum(int(buckets.get(k, {}).get("bytes", 0)) for k in target_keys)

    owner_desc = f"client '{client_id}'" if client_id else "ALL clients"
    print(f"Cache directory: {settings.cache_dir}")
    print(f"Scope: {args.scope} ({owner_desc})")
    for key in target_keys:
        info = buckets.get(key, {})
        print(
            f"  - {key}: {info.get('items', 0)} item(s) ({_format_bytes_human(int(info.get('bytes', 0)))})"
        )

    if target_items == 0:
        print("Nothing to clear.")
        return

    server_status = get_server_app_status(settings)
    if server_status.get("running"):
        print(
            f"Warning: LocalTranscribeServer.app is currently running "
            f"(server PID {server_status.get('server_pid')}).",
            file=sys.stderr,
        )

    if args.dry_run:
        print(
            f"[dry-run] Would remove {target_items} item(s) (~{_format_bytes_human(target_bytes)}); "
            "preserving certs/, bin/, runtime_settings.json, and LocalTranscribeServer.app."
        )
        return

    if not args.yes:
        reply = input(
            f"Delete {target_items} item(s) (~{_format_bytes_human(target_bytes)})? [y/N]: "
        ).strip().lower()
        if reply not in {"y", "yes"}:
            print("Aborted.")
            return

    res = cache.clear_cache(args.scope, client_id=client_id)
    print(
        f"Cleared {res['removed_items']} item(s) "
        f"({_format_bytes_human(int(res['removed_bytes']))}) from {settings.cache_dir}. "
        "Preserved certs/, bin/, runtime_settings.json, and LocalTranscribeServer.app."
    )


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="local-transcribe")
    sub = parser.add_subparsers(dest="command")

    def add_serve_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--host", default=None, help=f"Bind host (default: {settings.host})")
        p.add_argument("--lan", action="store_true", help="Bind to 0.0.0.0 for local Wi-Fi / LAN access")
        p.add_argument("--port", type=int, default=None, help=f"Bind port (default: {settings.port})")
        p.add_argument("--https", action="store_true", help="Serve over HTTPS using a self-signed cert in ./.cache/certs/")
        p.add_argument("--preload", action="store_true", help="Load Whisper model immediately on server startup")
        p.add_argument("--no-keep-loaded", action="store_true", help="Unload Whisper model after stopping a live session")

    serve_p = sub.add_parser("serve", help="Start the local-transcribe web server")
    add_serve_flags(serve_p)
    serve_p.add_argument(
        "--isolated-app",
        action="store_true",
        help="Run inside ./.cache/LocalTranscribeServer.app so macOS permissions isolate from terminal apps",
    )

    app_p = sub.add_parser(
        "server-app",
        help="Run or manage the isolated ./.cache/LocalTranscribeServer.app bundle (macOS TCC isolation)",
    )
    add_serve_flags(app_p)
    app_p.add_argument("--detach", action="store_true", help="Leave LocalTranscribeServer.app running in background")
    app_p.add_argument("--stop", action="store_true", help="Stop running LocalTranscribeServer.app")
    app_p.add_argument("--status", action="store_true", help="Check status of LocalTranscribeServer.app")

    srt_p = sub.add_parser("srt", help="Generate an .srt file from a video or audio file")
    srt_p.add_argument("input", help="Path to video or audio file")
    srt_p.add_argument("-o", "--output", default=None, help="Output .srt path")
    srt_p.add_argument(
        "--extract-frames",
        action="store_true",
        default=False,
        help="Extract deduplicated visual keyframes alongside the .srt",
    )

    sub.add_parser("devices", help="List available server audio input devices")
    sub.add_parser("windows", help="List capturable macOS windows & displays")
    sub.add_parser("setup-audio", help="Compile macOS ScreenCaptureKit audio & visual helpers")

    clear_p = sub.add_parser(
        "clear-cache",
        help="Manually clear cached sessions, uploads, and SRT jobs on the server",
    )
    clear_p.add_argument(
        "--scope",
        choices=["all", "sessions", "uploads_and_jobs"],
        default="all",
        help="Which cache buckets to clear (default: all)",
    )
    clear_p.add_argument(
        "--client-id",
        default=None,
        help="Optional client ID to scope clearing to one client (default: clear all clients)",
    )
    clear_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be removed without deleting anything",
    )
    clear_p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt",
    )

    args = parser.parse_args()
    if args.command in (None, "serve"):
        if args.command is None:
            args = serve_p.parse_args([])
        _cmd_serve(args, settings)
    elif args.command == "server-app":
        _cmd_server_app(args, settings)
    elif args.command == "srt":
        _cmd_srt(args, settings)
    elif args.command == "devices":
        _cmd_devices(settings)
    elif args.command == "windows":
        _cmd_windows(settings)
    elif args.command == "setup-audio":
        _cmd_setup_audio(settings)
    elif args.command == "clear-cache":
        _cmd_clear_cache(args, settings)
