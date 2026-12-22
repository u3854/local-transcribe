import { useEffect, useMemo, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  Camera,
  Copy,
  Download,
  Mic,
  MicOff,
  Pause,
  Play,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { desktopCommands, formatClock, serverApi, setApiClientId, withClientIdQuery } from "../shared/api";
import { applyAccentColor } from "../shared/theme";
import type {
  CaptureMode,
  DesktopRuntimeState,
  DesktopSettings,
  DictationResultPayload,
  LlmHealthStatus,
  LocalMeterPayload,
  ModelPreset,
  ServerStatus,
  SessionSummary,
  TranscriptSegment,
  VisualFrame,
} from "../shared/types";
import TopBar from "./components/TopBar";
import NotesDrawer from "./components/NotesDrawer";
import SrtView from "./components/SrtView";
import SettingsModal from "./components/SettingsModal";
import TargetsPopover from "./components/TargetsPopover";

export default function App() {
  const [state, setState] = useState<DesktopRuntimeState | null>(null);
  const [meter, setMeter] = useState<LocalMeterPayload | null>(null);
  const [serverStatus, setServerStatus] = useState<ServerStatus | null>(null);
  const [llmStatus, setLlmStatus] = useState<LlmHealthStatus | null>(null);
  const [modelPresets, setModelPresets] = useState<ModelPreset[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);

  const [activeTab, setActiveTab] = useState<"live" | "srt">("live");
  const [viewingSessionId, setViewingSessionId] = useState<string>("__live__");
  const [lastLiveSessionId, setLastLiveSessionId] = useState<string | null>(null);
  const [sessionName, setSessionName] = useState("");
  const [segments, setSegments] = useState<TranscriptSegment[]>([]);
  const [frames, setFrames] = useState<VisualFrame[]>([]);
  const [includeTimestamps, setIncludeTimestamps] = useState(false);

  const [notesOpen, setNotesOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [lightboxFrame, setLightboxFrame] = useState<VisualFrame | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [sysPeakPct, setSysPeakPct] = useState(0);
  const [micPeakPct, setMicPeakPct] = useState(0);

  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  const sysPeakTimerRef = useRef<number | null>(null);
  const micPeakTimerRef = useRef<number | null>(null);

  function showToast(msg: string) {
    setToast(msg);
    setTimeout(() => {
      setToast((prev) => (prev === msg ? null : prev));
    }, 2800);
  }

  async function refreshLlmStatus(serverUrl: string) {
    try {
      const res = await serverApi.getLlmStatus(serverUrl);
      setLlmStatus(res);
    } catch {
      setLlmStatus({ reachable: false });
    }
  }

  async function refreshServerMeta(serverUrl: string) {
    try {
      const [status, cfg, sessList] = await Promise.all([
        serverApi.getStatus(serverUrl),
        serverApi.getConfig(serverUrl),
        serverApi.listSessions(serverUrl),
      ]);
      setServerStatus(status);
      if (cfg.stt_models) setModelPresets(cfg.stt_models);
      setSessions(
        sessList.sessions.filter(
          (s) => (s.segment_count ?? 0) > 0 && (s.preview ?? "").trim().length > 0
        )
      );
      refreshLlmStatus(serverUrl);
    } catch {
      // server offline
    }
  }

  useEffect(() => {
    applyAccentColor(state?.settings.accent_color);
  }, [state?.settings.accent_color]);

  useEffect(() => {
    desktopCommands
      .getState()
      .then((initial) => {
        setApiClientId(initial.settings.client_id);
        setState(initial);
        if (initial.session_id) setLastLiveSessionId(initial.session_id);
        if (initial.connected) refreshServerMeta(initial.server_url);
      })
      .catch(() => {});

    const unlistenState = listen<DesktopRuntimeState>("desktop:state", (ev) => {
      const isDictation = ev.payload.session_kind === "dictation";
      setApiClientId(ev.payload.settings.client_id);
      if (ev.payload.session_id && !isDictation) {
        setLastLiveSessionId(ev.payload.session_id);
      }
      setState((prev) => {
        if (
          ev.payload.connected &&
          !isDictation &&
          (!prev || !prev.connected || prev.session_id !== ev.payload.session_id)
        ) {
          refreshServerMeta(ev.payload.server_url);
        }
        if (ev.payload.session_state === "idle") {
          setMeter(null);
          setSysPeakPct(0);
          setMicPeakPct(0);
        }
        if (
          !isDictation &&
          ev.payload.session_state === "recording" &&
          prev?.session_state === "idle"
        ) {
          setViewingSessionId("__live__");
          setLastLiveSessionId(ev.payload.session_id ?? null);
          setSegments([]);
          setFrames([]);
        }
        return ev.payload;
      });
    });

    const toMeterPct = (rms: number) =>
      rms <= 0.0005 ? 0 : Math.min(100, Math.round(Math.pow(Math.min(1, rms / 0.14), 0.65) * 100));

    const unlistenMeter = listen<LocalMeterPayload>("desktop:meter", (ev) => {
      setMeter(ev.payload);
      const sPct = toMeterPct(ev.payload.sys_rms);
      const mPct = ev.payload.mic_armed ? toMeterPct(ev.payload.mic_rms) : 0;

      setSysPeakPct((prev) => {
        if (sPct >= prev) {
          if (sysPeakTimerRef.current) window.clearTimeout(sysPeakTimerRef.current);
          sysPeakTimerRef.current = window.setTimeout(() => setSysPeakPct(0), 900);
          return sPct;
        }
        return prev;
      });

      setMicPeakPct((prev) => {
        if (mPct >= prev) {
          if (micPeakTimerRef.current) window.clearTimeout(micPeakTimerRef.current);
          micPeakTimerRef.current = window.setTimeout(() => setMicPeakPct(0), 900);
          return mPct;
        }
        return prev;
      });
    });

    const unlistenSeg = listen<{ session_id: string; segment: TranscriptSegment }>(
      "backend:segment",
      (ev) => {
        setSegments((prev) => {
          if (prev.some((s) => s.index === ev.payload.segment.index)) return prev;
          return [...prev, ev.payload.segment];
        });
      }
    );

    const unlistenFrame = listen<{ session_id: string; frame: VisualFrame }>(
      "backend:frame",
      (ev) => {
        setFrames((prev) => {
          if (prev.some((f) => f.filename === ev.payload.frame.filename)) return prev;
          return [...prev, ev.payload.frame];
        });
      }
    );

    const unlistenErr = listen<{ message?: string }>("backend:error", (ev) => {
      if (ev.payload?.message) showToast(ev.payload.message);
    });

    const unlistenDictation = listen<DictationResultPayload>("desktop:dictation-result", (ev) => {
      const p = ev.payload;
      if (p.action === "pasted") {
        showToast("Dictation pasted into active app");
      } else if (p.action === "copied") {
        showToast(p.reason || "Copied transcript to clipboard");
      } else if (p.action === "empty") {
        showToast("No speech detected during dictation");
      }
    });

    return () => {
      unlistenState.then((fn) => fn());
      unlistenMeter.then((fn) => fn());
      unlistenSeg.then((fn) => fn());
      unlistenFrame.then((fn) => fn());
      unlistenErr.then((fn) => fn());
      unlistenDictation.then((fn) => fn());
    };
  }, []);

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [segments.length]);

  useEffect(() => {
    if (!state?.connected) {
      setLlmStatus(null);
      return;
    }
    const url = state.server_url;
    refreshLlmStatus(url);
    const timer = setInterval(() => refreshLlmStatus(url), 15_000);
    return () => clearInterval(timer);
  }, [state?.connected, state?.server_url]);

  // Load historical session when selected
  useEffect(() => {
    if (!state?.connected || viewingSessionId === "__live__") return;
    serverApi
      .getSession(state.server_url, viewingSessionId)
      .then((data) => {
        setSegments(data.segments);
        setFrames(data.frames);
        setSessionName(data.meta.name || "");
      })
      .catch(() => showToast("Failed loading session"));
  }, [viewingSessionId, state?.connected, state?.server_url]);

  const effectiveSessionId = useMemo(() => {
    if (viewingSessionId !== "__live__") return viewingSessionId;
    return state?.session_id ?? lastLiveSessionId ?? null;
  }, [viewingSessionId, state?.session_id, lastLiveSessionId]);

  if (!state) {
    return (
      <div className="h-full flex items-center justify-center text-xs text-zinc-500">
        Starting Local Transcribe...
      </div>
    );
  }

  const isActive = state.session_state !== "idle";
  const isPaused = state.session_state === "paused";
  const toPct = (rms: number) =>
    rms <= 0.0005 ? 0 : Math.min(100, Math.round(Math.pow(Math.min(1, rms / 0.14), 0.65) * 100));
  const micLevelPct = isActive && state.mic_armed ? toPct(meter?.mic_rms ?? 0) : 0;
  const sysLevelPct = isActive ? toPct(meter?.sys_rms ?? 0) : 0;
  const sysActive = isActive && (meter?.sys_rms ?? 0) > 0.003;

  async function handleStartStop() {
    try {
      if (isActive) {
        await desktopCommands.stopSession();
        refreshServerMeta(state!.server_url);
      } else {
        setViewingSessionId("__live__");
        setLastLiveSessionId(null);
        setSegments([]);
        setFrames([]);
        await desktopCommands.startSession(sessionName);
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Action failed");
    }
  }

  async function handleModeChange(mode: CaptureMode) {
    try {
      await desktopCommands.setMode(mode);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed changing mode");
    }
  }

  async function handleSelectModel(modelId: string) {
    try {
      await serverApi.selectModel(state!.server_url, modelId);
      await refreshServerMeta(state!.server_url);
      showToast("Whisper model updated");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed switching model");
    }
  }

  async function handleRenameBlur() {
    if (!effectiveSessionId) return;
    try {
      await serverApi.renameSession(state!.server_url, effectiveSessionId, sessionName);
      refreshServerMeta(state!.server_url);
    } catch {
      // ignore
    }
  }

  function handleCopyTranscript() {
    if (segments.length === 0) return;
    const text = segments
      .map((s) => (includeTimestamps ? `[${s.elapsed_clock ?? ""}] ${s.text}` : s.text))
      .join("\n");
    navigator.clipboard.writeText(text);
    showToast("Transcript copied");
  }

  async function handleDeleteFrame(filename: string) {
    if (!effectiveSessionId) return;
    try {
      await serverApi.deleteFrame(state!.server_url, effectiveSessionId, filename);
      setFrames((prev) => prev.filter((f) => f.filename !== filename));
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed deleting frame");
    }
  }

  async function handleSaveSettings(next: DesktopSettings) {
    await desktopCommands.updateSettings(next);
  }

  async function handleDownload(url: string, fallbackFilename: string) {
    try {
      const saved = await desktopCommands.downloadExport(url, fallbackFilename);
      showToast(`Saved ${saved.filename} to Downloads`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Export failed");
    }
  }

  return (
    <div className="h-full flex flex-col bg-[#0b0d12] text-zinc-100 overflow-x-hidden">
      <TopBar
        state={state}
        serverStatus={serverStatus}
        llmStatus={llmStatus}
        modelPresets={modelPresets}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onModeChange={handleModeChange}
        onServerChange={async (url) => {
          try {
            await desktopCommands.setServerUrl(url);
          } catch (err) {
            showToast(err instanceof Error ? err.message : "Server update failed");
          }
        }}
        onSelectModel={handleSelectModel}
        onRefreshLlmStatus={() => {
          if (state.connected) {
            refreshLlmStatus(state.server_url);
          }
        }}
        onOpenSettings={() => setSettingsOpen(true)}
        onToggleOverlay={() => desktopCommands.toggleOverlayWindow()}
      />

      {activeTab === "srt" ? (
        <SrtView
          serverUrl={state.server_url}
          connected={state.connected}
          onToast={showToast}
        />
      ) : (
        <div className="flex-1 flex min-h-0 min-w-0 overflow-hidden">
          {/* Main Transcript Canvas */}
          <main className="flex-1 flex flex-col min-w-0 overflow-hidden">
            {/* Slim Session Header */}
            <div className="min-h-11 py-1.5 px-4 border-b border-white/[0.06] flex flex-wrap items-center justify-between gap-2 min-w-0">
              <div className="flex items-center gap-2 min-w-0 flex-1">
                <select
                  value={viewingSessionId}
                  onChange={(e) => {
                    const val = e.target.value;
                    setViewingSessionId(val);
                    if (val === "__live__") {
                      if (!isActive) {
                        setLastLiveSessionId(null);
                        setSegments([]);
                        setFrames([]);
                        setSessionName("");
                      }
                    }
                  }}
                  className="h-7 px-2 rounded-lg bg-white/[0.04] border border-white/[0.08] text-xs text-zinc-200 focus:outline-none min-w-0 max-w-[165px] shrink"
                >
                  <option value="__live__" className="bg-[#141821]">
                    {isActive ? "● Active Live Session" : "Current Live Session"}
                  </option>
                  {sessions.map((s) => (
                    <option key={s.session_id} value={s.session_id} className="bg-[#141821]">
                      {s.name ? `${s.name} (${s.session_id.slice(0, 8)})` : s.session_id}
                    </option>
                  ))}
                </select>

                <input
                  value={sessionName}
                  onChange={(e) => setSessionName(e.target.value)}
                  onBlur={handleRenameBlur}
                  placeholder="Title (optional)..."
                  className="h-7 min-w-[70px] flex-1 max-w-[180px] px-2 rounded-lg bg-transparent hover:bg-white/[0.03] focus:bg-white/[0.05] border border-transparent focus:border-white/10 text-xs text-zinc-200 placeholder:text-zinc-500 focus:outline-none transition-colors"
                />
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                <label
                  className="flex items-center gap-1 text-xs text-zinc-400 cursor-pointer mr-1 whitespace-nowrap shrink-0"
                  title="Include timestamps when copying or exporting"
                >
                  <input
                    type="checkbox"
                    checked={includeTimestamps}
                    onChange={(e) => setIncludeTimestamps(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  <span>Export TS</span>
                </label>

                <button
                  type="button"
                  onClick={handleCopyTranscript}
                  disabled={segments.length === 0}
                  className="h-7 px-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs text-zinc-300 flex items-center gap-1 disabled:opacity-35 cursor-pointer whitespace-nowrap shrink-0"
                >
                  <Copy className="w-3 h-3" />
                  <span>Copy</span>
                </button>

                {effectiveSessionId && segments.length > 0 && (
                  <div className="flex items-center rounded-lg bg-white/[0.04] border border-white/[0.08] overflow-hidden shrink-0">
                    {(["txt", "md", "srt"] as const).map((fmt) => (
                      <button
                        key={fmt}
                        type="button"
                        onClick={() =>
                          handleDownload(
                            serverApi.exportSessionUrl(
                              state.server_url,
                              effectiveSessionId,
                              fmt,
                              includeTimestamps
                            ),
                            `transcript_${effectiveSessionId}.${fmt}`
                          )
                        }
                        title={
                          fmt === "md" && frames.length > 0
                            ? "Export Markdown + frames (.zip)"
                            : `Export .${fmt} to Downloads`
                        }
                        className="h-7 px-2 flex items-center text-[11px] text-zinc-300 hover:bg-white/[0.08] border-r last:border-r-0 border-white/[0.06] whitespace-nowrap cursor-pointer"
                      >
                        .{fmt}
                      </button>
                    ))}
                  </div>
                )}

                <button
                  type="button"
                  onClick={() => setNotesOpen((v) => !v)}
                  className={[
                    "h-7 px-2.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap shrink-0",
                    notesOpen
                      ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-200"
                      : "bg-white/[0.04] hover:bg-white/[0.09] border-white/[0.08] text-zinc-200",
                  ].join(" ")}
                >
                  <Sparkles className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  <span>AI Notes</span>
                </button>
              </div>
            </div>

            {/* Visual Cues Filmstrip (only shown when frames exist) */}
            {frames.length > 0 && (
              <div className="px-5 py-2.5 border-b border-white/[0.06] bg-white/[0.015] flex items-center gap-2.5 overflow-x-auto">
                <span className="text-[11px] text-zinc-400 shrink-0 font-medium">
                  Cues ({frames.length})
                </span>
                {frames.map((frame) => (
                  <div
                    key={frame.filename}
                    className="group relative shrink-0 rounded-lg overflow-hidden border border-white/10 hover:border-emerald-400/50 transition-colors cursor-pointer"
                    onClick={() => setLightboxFrame(frame)}
                  >
                    <img
                      src={withClientIdQuery(`${state.server_url}${frame.url}`)}
                      alt={frame.target_label}
                      className="h-12 w-20 object-cover"
                    />
                    <span className="absolute bottom-0.5 left-0.5 px-1 rounded bg-black/75 text-[9px] font-mono text-zinc-200">
                      V{frame.index} · {frame.elapsed_clock}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteFrame(frame.filename);
                      }}
                      className="opacity-0 group-hover:opacity-100 absolute top-0.5 right-0.5 p-0.5 rounded bg-black/80 text-zinc-300 hover:text-rose-300 transition-opacity cursor-pointer"
                    >
                      <Trash2 className="w-2.5 h-2.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {/* Spacious Transcript Stream */}
            <div className="flex-1 min-w-0 overflow-y-auto overflow-x-hidden px-5 py-6">
              {segments.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center max-w-md mx-auto space-y-3">
                  <div className="text-sm font-medium text-zinc-200">
                    {isActive
                      ? "Listening for speech..."
                      : state.mode === "meeting"
                        ? "Ready for Meeting Capture"
                        : "Ready for System Audio Capture"}
                  </div>
                  <p className="text-xs text-zinc-500 leading-relaxed">
                    {state.mode === "meeting"
                      ? "System audio + Mic Gate (ON by default) are captured locally and streamed to your Mac Whisper server."
                      : "System audio is captured with your Mic Gate OFF by default (toggle on anytime)."}
                  </p>
                  <div className="flex items-center gap-3 text-[11px] text-zinc-500 pt-1">
                    <span>
                      Start/Stop:{" "}
                      <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] text-zinc-300 font-mono">
                        {state.settings.shortcuts.start_stop}
                      </kbd>
                    </span>
                    <span>
                      Grab:{" "}
                      <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] text-zinc-300 font-mono">
                        {state.settings.shortcuts.grab_frame}
                      </kbd>
                    </span>
                    <span>
                      Mic:{" "}
                      <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] text-zinc-300 font-mono">
                        {state.settings.shortcuts.mic_gate}
                      </kbd>
                    </span>
                  </div>
                </div>
              ) : (
                <div className="w-full max-w-[min(100%,72ch)] mx-auto space-y-4">
                  {segments.map((seg) => (
                    <div key={seg.index} className="group flex flex-col items-center text-center gap-1 min-w-0">
                      <span className="text-[11px] font-mono text-zinc-500 px-2 py-0.5 rounded-full bg-white/[0.03] border border-white/[0.05]">
                        {seg.elapsed_clock ?? formatClock(seg.start_ms)}
                        {seg.wall_time ? ` · ${seg.wall_time}` : ""}
                      </span>
                      <p className="w-full text-[14px] leading-relaxed text-zinc-200 [overflow-wrap:anywhere] whitespace-pre-wrap">
                        {seg.text}
                      </p>
                    </div>
                  ))}
                  <div ref={transcriptEndRef} />
                </div>
              )}
            </div>

            {/* Sleek Bottom Control Dock */}
            <footer className="min-h-13 py-2 px-4 border-t border-white/[0.07] bg-[#0f1219]/80 backdrop-blur-md flex flex-wrap items-center justify-between gap-2 min-w-0">
              <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                <button
                  type="button"
                  disabled={!state.connected && !isActive}
                  onClick={handleStartStop}
                  className={[
                    "h-8 px-4 rounded-xl text-xs font-medium flex items-center gap-2 transition-all cursor-pointer disabled:opacity-40",
                    isActive
                      ? "bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-200"
                      : "bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200",
                  ].join(" ")}
                >
                  {isActive ? (
                    <>
                      <Square className="w-3 h-3 fill-rose-300 text-rose-300" />
                      <span>Stop</span>
                      <span className="font-mono text-[11px] text-rose-100/90 ml-1">
                        {formatClock(state.elapsed_ms)}
                      </span>
                    </>
                  ) : (
                    <>
                      <Play className="w-3 h-3 fill-emerald-300 text-emerald-300" />
                      <span>Start {state.mode === "meeting" ? "Meeting" : "System"}</span>
                    </>
                  )}
                </button>

                {isActive && (
                  <button
                    type="button"
                    onClick={() => desktopCommands.togglePause()}
                    className="h-8 px-3 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1.5 cursor-pointer"
                  >
                    {isPaused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
                    <span>{isPaused ? "Resume" : "Pause"}</span>
                  </button>
                )}

                {/* Mic Gate Pill + Peak Meter */}
                <button
                  type="button"
                  onClick={() => desktopCommands.toggleMicArmed()}
                  title={
                    state.mic_armed
                      ? `Mic On${meter?.mic_speech ? " (Speech detected)" : ""}`
                      : "Mic Off (click to unmute)"
                  }
                  className={[
                    "h-8 px-2.5 rounded-xl border text-xs font-medium flex items-center gap-2 transition-all cursor-pointer",
                    state.mic_armed
                      ? meter?.mic_speech && isActive
                        ? "bg-emerald-500/25 border-emerald-400/60 text-emerald-100"
                        : "bg-emerald-500/15 border-emerald-500/35 text-emerald-200 hover:bg-emerald-500/25"
                      : "bg-white/[0.04] border-white/[0.08] text-zinc-400 hover:text-zinc-200",
                  ].join(" ")}
                >
                  {state.mic_armed ? <Mic className="w-3.5 h-3.5" /> : <MicOff className="w-3.5 h-3.5" />}
                  <span>{state.mic_armed ? "Mic" : "Muted"}</span>
                  {state.mic_armed && (
                    <span className="relative w-12 h-2 rounded-full bg-black/45 border border-white/[0.08] overflow-hidden">
                      <span
                        className="block h-full bg-gradient-to-r from-sky-400 to-emerald-400 transition-[width] duration-75"
                        style={{ width: `${micLevelPct}%` }}
                      />
                      {micPeakPct > 2 && (
                        <span
                          className="absolute top-0 bottom-0 w-0.5 bg-white/80 transition-[left] duration-150"
                          style={{ left: `calc(${micPeakPct}% - 1px)` }}
                        />
                      )}
                    </span>
                  )}
                </button>

                {/* System Audio Peak Meter */}
                <div
                  title={`System audio: ${state.settings.audio_app?.app_name ?? "All System Audio"}`}
                  className={[
                    "h-8 px-2.5 rounded-xl border text-xs flex items-center gap-2 transition-colors",
                    sysActive
                      ? "bg-sky-500/10 border-sky-400/35 text-sky-200"
                      : "bg-white/[0.03] border-white/[0.07] text-zinc-400",
                  ].join(" ")}
                >
                  <span
                    className={[
                      "w-1.5 h-1.5 rounded-full transition-colors",
                      sysActive ? "bg-sky-400" : "bg-zinc-600",
                    ].join(" ")}
                  />
                  <span className="text-[11px] font-medium">Sys</span>
                  <span className="relative w-14 h-2 rounded-full bg-black/45 border border-white/[0.08] overflow-hidden">
                    <span
                      className="block h-full bg-gradient-to-r from-indigo-400 via-sky-400 to-emerald-400 transition-[width] duration-75"
                      style={{ width: `${sysLevelPct}%` }}
                    />
                    {sysPeakPct > 2 && (
                      <span
                        className="absolute top-0 bottom-0 w-0.5 bg-white/80 transition-[left] duration-150"
                        style={{ left: `calc(${sysPeakPct}% - 1px)` }}
                      />
                    )}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                <TargetsPopover
                  settings={state.settings}
                  isRecording={isActive}
                  onUpdateSettings={handleSaveSettings}
                  onToast={showToast}
                />

                <button
                  type="button"
                  disabled={!isActive}
                  onClick={() => desktopCommands.grabFrame().catch((e) => showToast(String(e)))}
                  className="h-8 px-2.5 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1.5 disabled:opacity-35 cursor-pointer whitespace-nowrap"
                >
                  <Camera className="w-3.5 h-3.5" />
                  <span>Grab</span>
                </button>

                <button
                  type="button"
                  onClick={() => desktopCommands.toggleAutoVisual()}
                  className={[
                    "h-8 px-2.5 rounded-xl border text-xs flex items-center gap-1.5 transition-colors cursor-pointer whitespace-nowrap",
                    state.auto_visual
                      ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-200"
                      : "bg-white/[0.04] border-white/[0.08] text-zinc-400 hover:text-zinc-200",
                  ].join(" ")}
                  title="Auto-capture visual cues on slide/screen changes"
                >
                  <span>Auto: {state.auto_visual ? "On" : "Off"}</span>
                </button>
              </div>
            </footer>
          </main>

          <NotesDrawer
            open={notesOpen}
            serverUrl={state.server_url}
            sessionId={effectiveSessionId}
            onClose={() => setNotesOpen(false)}
            onToast={showToast}
          />
        </div>
      )}

      <SettingsModal
        open={settingsOpen}
        settings={state.settings}
        appVersion={state.app_version}
        logPath={state.log_path ?? null}
        platform={state.platform}
        serverStatus={serverStatus}
        connected={state.connected}
        sessionActive={state.session_state !== "idle"}
        onClose={() => setSettingsOpen(false)}
        onSave={handleSaveSettings}
        onRefreshStatus={() => refreshServerMeta(state.server_url)}
        onRefreshLlmStatus={() => refreshLlmStatus(state.server_url)}
        onToast={showToast}
      />

      {lightboxFrame && (
        <div
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-6"
          onClick={() => setLightboxFrame(null)}
        >
          <div
            className="max-w-4xl w-full rounded-2xl bg-[#11151f] border border-white/10 overflow-hidden shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="h-10 px-4 border-b border-white/[0.08] flex items-center justify-between text-xs text-zinc-300">
              <span className="font-mono">
                V{lightboxFrame.index} · {lightboxFrame.elapsed_clock} · {lightboxFrame.target_label}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    handleDownload(
                      withClientIdQuery(`${state.server_url}${lightboxFrame.url}`),
                      lightboxFrame.filename
                    )
                  }
                  title="Save frame to Downloads"
                  className="text-zinc-400 hover:text-white cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setLightboxFrame(null)}
                  className="text-zinc-400 hover:text-white cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>
            <img
              src={withClientIdQuery(`${state.server_url}${lightboxFrame.url}`)}
              alt={lightboxFrame.target_label}
              className="w-full max-h-[78vh] object-contain bg-black"
            />
          </div>
        </div>
      )}

      {toast && (
        <div className="fixed bottom-16 right-5 z-50 px-3.5 py-2 rounded-xl bg-[#161b26] border border-white/10 shadow-xl text-xs text-zinc-100">
          {toast}
        </div>
      )}
    </div>
  );
}
