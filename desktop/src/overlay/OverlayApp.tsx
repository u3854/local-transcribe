import { useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Camera, GripVertical, Maximize2, Mic, MicOff, Play, Square } from "lucide-react";
import { desktopCommands, formatClock } from "../shared/api";
import { applyAccentColor } from "../shared/theme";
import type { DesktopRuntimeState, LocalMeterPayload } from "../shared/types";

export default function OverlayApp() {
  const [state, setState] = useState<DesktopRuntimeState | null>(null);
  const [meter, setMeter] = useState<LocalMeterPayload | null>(null);
  const [grabFlash, setGrabFlash] = useState(false);
  const [busyGrab, setBusyGrab] = useState(false);

  useEffect(() => {
    applyAccentColor(state?.settings.accent_color);
  }, [state?.settings.accent_color]);

  useEffect(() => {
    desktopCommands.getState().then(setState).catch(() => {});

    const unlistenState = listen<DesktopRuntimeState>("desktop:state", (ev) => {
      setState(ev.payload);
    });
    const unlistenMeter = listen<LocalMeterPayload>("desktop:meter", (ev) => {
      setMeter(ev.payload);
    });
    const unlistenFlash = listen("desktop:grab-flash", () => {
      setGrabFlash(true);
      setTimeout(() => setGrabFlash(false), 450);
    });

    return () => {
      unlistenState.then((fn) => fn());
      unlistenMeter.then((fn) => fn());
      unlistenFlash.then((fn) => fn());
    };
  }, []);

  const isActive = state?.session_state === "recording" || state?.session_state === "paused";
  const isPaused = state?.session_state === "paused";
  const isConnected = state?.connected ?? false;
  const micArmed = state?.mic_armed ?? true;
  const micSpeaking = Boolean(micArmed && meter?.mic_speech && state?.session_state === "recording");
  const sysActive = Boolean(state?.session_state === "recording" && (meter?.sys_rms ?? 0) > 0.003);
  const frameCount = state?.frame_count ?? 0;

  async function handleStartStop() {
    try {
      await desktopCommands.toggleStartStop();
    } catch {
      // Errors surface in main companion UI
    }
  }

  async function handleGrab() {
    if (!isActive || busyGrab) return;
    setBusyGrab(true);
    try {
      await desktopCommands.grabFrame();
      setGrabFlash(true);
      setTimeout(() => setGrabFlash(false), 450);
    } catch {
      // ignore on HUD
    } finally {
      setBusyGrab(false);
    }
  }

  async function handleMicToggle() {
    try {
      await desktopCommands.toggleMicArmed();
    } catch {
      // ignore
    }
  }

  function startDrag(e: React.MouseEvent) {
    if (e.button !== 0) return;
    getCurrentWindow().startDragging().catch(() => {});
  }

  return (
    <div className="h-full w-full flex items-center justify-center p-1">
      <div
        className={[
          "h-[38px] w-full rounded-full px-1.5 flex items-center justify-between gap-1",
          "bg-[#0e1118]/92 backdrop-blur-xl border transition-colors duration-200",
          grabFlash
            ? "border-emerald-400/90 shadow-[0_0_16px_color-mix(in_srgb,var(--color-emerald-400)_45%,transparent)]"
            : isActive
              ? "border-white/15 shadow-[0_8px_24px_rgba(0,0,0,0.55)]"
              : "border-white/10 shadow-[0_8px_24px_rgba(0,0,0,0.45)]",
        ].join(" ")}
      >
        {/* Drag Grip */}
        <button
          type="button"
          onMouseDown={startDrag}
          title={`Drag overlay (${state?.mode === "system" ? "System" : "Meeting"} mode)`}
          className="cursor-grab active:cursor-grabbing text-zinc-500 hover:text-zinc-300 h-7 w-5 flex items-center justify-center"
        >
          <GripVertical className="w-3.5 h-3.5" />
        </button>

        {/* Button 1: Start / Stop (icon-only) */}
        <button
          type="button"
          onClick={handleStartStop}
          disabled={!isConnected && !isActive}
          title={
            !isConnected
              ? "Mac server offline"
              : isActive
                ? `Stop recording (${formatClock(state?.elapsed_ms ?? 0)})`
                : `Start (${state?.mode === "system" ? "System" : "Meeting"} mode)`
          }
          className={[
            "relative h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed border",
            isActive
              ? sysActive
                ? "bg-rose-500/25 hover:bg-rose-500/35 text-rose-200 border-sky-400/70 shadow-[0_0_10px_rgba(56,189,248,0.45)]"
                : "bg-rose-500/20 hover:bg-rose-500/35 text-rose-300 border-rose-500/40"
              : isConnected
                ? "bg-emerald-500/20 hover:bg-emerald-500/35 text-emerald-300 border-emerald-500/40"
                : "bg-white/[0.04] text-zinc-500 border-white/10",
          ].join(" ")}
        >
          {isActive ? (
            <>
              <Square className="w-3 h-3 fill-rose-300 text-rose-300" />
              <span
                className={[
                  "absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full border border-[#0e1118]",
                  isPaused ? "bg-amber-400" : "bg-rose-400 hud-pulse",
                ].join(" ")}
              />
            </>
          ) : (
            <Play className="w-3.5 h-3.5 fill-current ml-0.5" />
          )}
        </button>

        {/* Button 2: Screengrab (icon-only) */}
        <button
          type="button"
          onClick={handleGrab}
          disabled={!isActive || busyGrab}
          title={
            isActive
              ? `Grab screen (${state?.settings.visual_target.label ?? "Display"})${frameCount > 0 ? ` · ${frameCount} saved` : ""}`
              : "Start a session to grab screen"
          }
          className={[
            "relative h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer",
            "bg-white/[0.06] hover:bg-white/[0.14] text-zinc-200 border border-white/10",
            "disabled:opacity-35 disabled:cursor-not-allowed",
          ].join(" ")}
        >
          <Camera className="w-3.5 h-3.5" />
          {frameCount > 0 && (
            <span className="absolute -top-1 -right-1 min-w-[14px] h-[14px] px-0.5 rounded-full bg-emerald-500 text-[#0b0d12] text-[9px] font-bold flex items-center justify-center tabular-nums">
              {frameCount}
            </span>
          )}
        </button>

        {/* Mic Gate Toggle (icon-only) */}
        <button
          type="button"
          onClick={handleMicToggle}
          title={
            micArmed
              ? "Mic Gate ON (click or hotkey to mute)"
              : "Mic Gate OFF (click or hotkey to unmute)"
          }
          className={[
            "h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer border",
            micArmed
              ? micSpeaking
                ? "bg-emerald-500/30 border-emerald-400 text-emerald-200 shadow-[0_0_10px_color-mix(in_srgb,var(--color-emerald-400)_45%,transparent)]"
                : "bg-emerald-500/15 border-emerald-500/35 text-emerald-300 hover:bg-emerald-500/25"
              : "bg-white/[0.04] border-white/10 text-zinc-500 hover:text-zinc-300 hover:bg-white/[0.08]",
          ].join(" ")}
        >
          {micArmed ? <Mic className="w-3.5 h-3.5" /> : <MicOff className="w-3.5 h-3.5" />}
        </button>

        {/* Expand Companion Window (icon-only) */}
        <button
          type="button"
          onClick={() => desktopCommands.openCompanionWindow()}
          title="Open Companion Window"
          className="h-7 w-7 rounded-full flex items-center justify-center text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.08] transition-colors cursor-pointer"
        >
          <Maximize2 className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
}
