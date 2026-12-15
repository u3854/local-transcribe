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
from local_transcribe.config import Settings, get_settings
from local_transcribe.server.app import create_app
from local_transcribe.stt.srt import extract_audio_wav, transcribe_wav_to_srt
from local_transcribe.stt.whisper_engine import WhisperEngine


def _detect_lan_ip() -> str | None:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except Exception:
        return None


def _ensure_self_signed_cert(settings: Settings) -> tuple[Path, Path]:
    cert_path = settings.certs_dir / "cert.pem"
    key_path = settings.certs_dir / "key.pem"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path

    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("openssl not found; cannot generate self-signed TLS cert.")

    settings.certs_dir.mkdir(parents=True, exist_ok=True)
    lan_ip = _detect_lan_ip()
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


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> None:
    host = args.host or settings.host
    port = args.port or settings.port
    use_https = args.https or settings.https
    keep_loaded = not args.no_keep_loaded if args.no_keep_loaded else settings.keep_model_loaded

    eff_settings = replace(settings, host=host, port=port, https=use_https, keep_model_loaded=keep_loaded)
    app = create_app(eff_settings, preload=args.preload)

    scheme = "https" if use_https else "http"
    print(f"local-transcribe listening on {scheme}://{host}:{port}")
    if host == "0.0.0.0":
        lan_ip = _detect_lan_ip()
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
    path = ensure_sc_helper(settings)
    print(f"Compiled ScreenCaptureKit audio helper at: {path}")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(prog="local-transcribe")
    sub = parser.add_subparsers(dest="command")

    serve_p = sub.add_parser("serve", help="Start the local-transcribe web server")
    serve_p.add_argument("--host", default=None, help=f"Bind host (default: {settings.host})")
    serve_p.add_argument("--port", type=int, default=None, help=f"Bind port (default: {settings.port})")
    serve_p.add_argument("--https", action="store_true", help="Serve over HTTPS using a self-signed cert in ./.cache/certs/")
    serve_p.add_argument("--preload", action="store_true", help="Load Whisper model immediately on server startup")
    serve_p.add_argument("--no-keep-loaded", action="store_true", help="Unload Whisper model after stopping a live session")

    srt_p = sub.add_parser("srt", help="Generate an .srt file from a video or audio file")
    srt_p.add_argument("input", help="Path to video or audio file")
    srt_p.add_argument("-o", "--output", default=None, help="Output .srt path")

    sub.add_parser("devices", help="List available server audio input devices")
    sub.add_parser("setup-audio", help="Compile the macOS ScreenCaptureKit audio helper")

    args = parser.parse_args()
    if args.command in (None, "serve"):
        if args.command is None:
            args = serve_p.parse_args([])
        _cmd_serve(args, settings)
    elif args.command == "srt":
        _cmd_srt(args, settings)
    elif args.command == "devices":
        _cmd_devices(settings)
    elif args.command == "setup-audio":
        _cmd_setup_audio(settings)
