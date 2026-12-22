import { useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  AudioLines,
  Camera,
  Check,
  Copy,
  GripVertical,
  Loader2,
  Maximize2,
  Mic,
  MicOff,
  Play,
  Square,
} from "lucide-react";
import { desktopCommands, formatClock } from "../shared/api";
import { applyAccentColor } from "../shared/theme";
import type {
  DesktopRuntimeState,
  DictationResultPayload,
  LocalMeterPayload,
} from "../shared/types";

export default function OverlayApp() {
  const [state, setState] = useState<DesktopRuntimeState | null>(null);
  const [meter, setMeter] = useState<LocalMeterPayload | null>(null);
  const [grabFlash, setGrabFlash] = useState<"none" | "emerald" | "amber">("none");
  const [copyFlash, setCopyFlash] = useState(false);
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
      setGrabFlash("emerald");
      setTimeout(() => setGrabFlash("none"), 450);
    });
    const unlistenDictation = listen<DictationResultPayload>("desktop:dictation-result", (ev) => {
      const payload = ev.payload;
      if (payload.action === "pasted") {
        setGrabFlash("emerald");
        setCopyFlash(true);
        setTimeout(() => {
          setGrabFlash("none");
          setCopyFlash(false);
        }, 700);
      } else if (payload.action === "copied") {
        setGrabFlash(payload.reason ? "amber" : "emerald");
        setCopyFlash(true);
        setTimeout(() => {
          setGrabFlash("none");
          setCopyFlash(false);
        }, payload.reason ? 1100 : 700);
      }
    });

    return () => {
      unlistenState.then((fn) => fn());
      unlistenMeter.then((fn) => fn());
      unlistenFlash.then((fn) => fn());
      unlistenDictation.then((fn) => fn());
    };
  }, []);

  const isDictation = state?.session_kind === "dictation";
  const isFinalizing = Boolean(state?.dictation_finalizing);
  const isActive = state?.session_state === "recording" || state?.session_state === "paused";
  const isMeetingActive = isActive && !isDictation;
  const isDictating = isActive && isDictation;
  const isPaused = state?.session_state === "paused";
  const isConnected = state?.connected ?? false;
  const micArmed = state?.mic_armed ?? true;
  const micSpeaking = Boolean(
    (isDictating || micArmed) && meter?.mic_speech && state?.session_state === "recording"
  );
  const sysActive = Boolean(isMeetingActive && state?.session_state === "recording" && (meter?.sys_rms ?? 0) > 0.003);
  const frameCount = state?.frame_count ?? 0;
  const hasCopyableText = Boolean(
    (state?.last_transcript_text ?? "").trim() || (state?.last_dictation_text ?? "").trim()
  );

  async function handleStartStop() {
    if (isDictating || isFinalizing) return;
    try {
      await desktopCommands.toggleStartStop();
    } catch {
      // Errors surface in main companion UI
    }
  }

  async function handleDictate() {
    if ((!isConnected && !isDictating) || isMeetingActive || isFinalizing) return;
    try {
      await desktopCommands.toggleDictation();
    } catch {
      // Errors surface in main companion UI
    }
  }

  async function handleQuickCopy() {
    if (!hasCopyableText) return;
    try {
      await desktopCommands.quickCopyLatest();
    } catch {
      // ignore on HUD
    }
  }

  async function handleGrab() {
    if (!isMeetingActive || busyGrab) return;
    setBusyGrab(true);
    try {
      await desktopCommands.grabFrame();
      setGrabFlash("emerald");
      setTimeout(() => setGrabFlash("none"), 450);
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
    desktopCommands.setOverlayFollowPaused(true).catch(() => {});
    const resume = () => {
      window.removeEventListener("mouseup", resume);
      window.removeEventListener("blur", resume);
      setTimeout(() => {
        desktopCommands.setOverlayFollowPaused(false).catch(() => {});
      }, 150);
    };
    window.addEventListener("mouseup", resume);
    window.addEventListener("blur", resume);
    getCurrentWindow()
      .startDragging()
      .catch(() => {})
      .finally(() => {
        setTimeout(() => {
          desktopCommands.setOverlayFollowPaused(false).catch(() => {});
        }, 250);
      });
  }

  const borderClass =
    grabFlash === "emerald"
      ? "border-emerald-400/90 shadow-[0_0_16px_color-mix(in_srgb,var(--color-emerald-400)_45%,transparent)]"
      : grabFlash === "amber"
        ? "border-amber-400/90 shadow-[0_0_16px_rgba(251,191,36,0.4)]"
        : isDictating
          ? "border-sky-400/65 shadow-[0_8px_24px_rgba(14,165,233,0.3)]"
          : isActive
            ? "border-white/15 shadow-[0_8px_24px_rgba(0,0,0,0.55)]"
            : "border-white/10 shadow-[0_8px_24px_rgba(0,0,0,0.45)]";

  return (
    <div className="h-full w-full flex items-center justify-center p-1">
      <div
        className={[
          "h-[38px] w-full rounded-full px-1.5 flex items-center justify-between gap-1",
          "bg-[#0e1118]/92 backdrop-blur-xl border transition-colors duration-200",
          borderClass,
        ].join(" ")}
      >
        {/* Drag Grip */}
        <button
          type="button"
          onMouseDown={startDrag}
          title={`Drag overlay (${state?.mode === "system" ? "System" : "Meeting"} mode)`}
          className="cursor-grab active:cursor-grabbing text-zinc-500 hover:text-zinc-300 h-7 w-5 flex items-center justify-center shrink-0"
        >
          <GripVertical className="w-3.5 h-3.5" />
        </button>

        {/* Button 1: Start / Stop Meeting or System Session */}
        <button
          type="button"
          onClick={handleStartStop}
          disabled={(!isConnected && !isMeetingActive) || isDictating || isFinalizing}
          title={
            !isConnected
              ? "Server offline"
              : isDictating || isFinalizing
                ? "Finish dictation first"
                : isMeetingActive
                  ? `Stop recording (${formatClock(state?.elapsed_ms ?? 0)})`
                  : `Start (${state?.mode === "system" ? "System" : "Meeting"} mode)`
          }
          className={[
            "relative h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed border shrink-0",
            isMeetingActive
              ? sysActive
                ? "bg-rose-500/25 hover:bg-rose-500/35 text-rose-200 border-sky-400/70 shadow-[0_0_10px_rgba(56,189,248,0.45)]"
                : "bg-rose-500/20 hover:bg-rose-500/35 text-rose-300 border-rose-500/40"
              : isConnected
                ? "bg-emerald-500/20 hover:bg-emerald-500/35 text-emerald-300 border-emerald-500/40"
                : "bg-white/[0.04] text-zinc-500 border-white/10",
          ].join(" ")}
        >
          {isMeetingActive ? (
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

        {/* Button 2: Live Dictation (mic-only -> copy/paste into active app) */}
        <button
          type="button"
          onClick={handleDictate}
          disabled={(!isConnected && !isDictating) || isMeetingActive || isFinalizing}
          title={
            !isConnected
              ? "Server offline"
              : isMeetingActive
                ? "Stop session to dictate"
                : isFinalizing
                  ? "Transcribing dictation..."
                  : isDictating
                    ? `Stop dictation (${formatClock(state?.elapsed_ms ?? 0)})`
                    : `Dictate & ${state?.settings.dictation_auto_paste === false ? "copy" : "paste"} (${state?.settings.shortcuts.dictate || "Alt+Shift+D"})`
          }
          className={[
            "relative h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed border shrink-0",
            isDictating
              ? micSpeaking
                ? "bg-sky-500/35 border-sky-300 text-sky-100 shadow-[0_0_12px_rgba(56,189,248,0.65)]"
                : "bg-sky-500/25 border-sky-400/70 text-sky-200 hover:bg-sky-500/35"
              : isFinalizing
                ? "bg-sky-500/15 border-sky-400/40 text-sky-300"
                : "bg-white/[0.06] hover:bg-sky-500/20 text-zinc-200 hover:text-sky-200 border-white/10 hover:border-sky-400/40",
          ].join(" ")}
        >
          {isFinalizing ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <AudioLines className="w-3.5 h-3.5" />
          )}
          {isDictating && (
            <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full border border-[#0e1118] bg-sky-400 hud-pulse" />
          )}
        </button>

        {/* Button 3: Quick Copy latest transcript / dictation */}
        <button
          type="button"
          onClick={handleQuickCopy}
          disabled={!hasCopyableText}
          title={
            hasCopyableText
              ? "Copy latest transcript to clipboard"
              : "No transcript yet to copy"
          }
          className={[
            "h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer border shrink-0",
            copyFlash
              ? "bg-emerald-500/25 border-emerald-400/60 text-emerald-200"
              : "bg-white/[0.06] hover:bg-white/[0.14] text-zinc-200 border-white/10",
            "disabled:opacity-35 disabled:cursor-not-allowed",
          ].join(" ")}
        >
          {copyFlash ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
        </button>

        {/* Button 4: Screengrab */}
        <button
          type="button"
          onClick={handleGrab}
          disabled={!isMeetingActive || busyGrab}
          title={
            isMeetingActive
              ? `Grab screen (${state?.settings.visual_target.label ?? "Display"})${frameCount > 0 ? ` · ${frameCount} saved` : ""}`
              : "Start a meeting/system session to grab screen"
          }
          className={[
            "relative h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer shrink-0",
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

        {/* Button 5: Mic Gate Toggle */}
        <button
          type="button"
          onClick={handleMicToggle}
          title={
            micArmed
              ? "Mic Gate ON (click or hotkey to mute)"
              : "Mic Gate OFF (click or hotkey to unmute)"
          }
          className={[
            "h-7 w-7 rounded-full flex items-center justify-center transition-all cursor-pointer border shrink-0",
            micArmed
              ? micSpeaking
                ? "bg-emerald-500/30 border-emerald-400 text-emerald-200 shadow-[0_0_10px_color-mix(in_srgb,var(--color-emerald-400)_45%,transparent)]"
                : "bg-emerald-500/15 border-emerald-500/35 text-emerald-300 hover:bg-emerald-500/25"
              : "bg-white/[0.04] border-white/10 text-zinc-500 hover:text-zinc-300 hover:bg-white/[0.08]",
          ].join(" ")}
        >
          {micArmed ? <Mic className="w-3.5 h-3.5" /> : <MicOff className="w-3.5 h-3.5" />}
        </button>

        {/* Button 6: Expand Companion Window */}
        <button
          type="button"
          onClick={() => desktopCommands.openCompanionWindow()}
          title="Open Companion Window"
          className="h-7 w-7 rounded-full flex items-center justify-center text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.08] transition-colors cursor-pointer shrink-0"
        >
          <Maximize2 className="w-3.5 h-3.5" />
        </button>
      </div>
    </div>
  );
}
