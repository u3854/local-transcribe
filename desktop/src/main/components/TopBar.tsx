import { useState } from "react";
import { Check, Cpu, Film, MonitorSpeaker, PanelTop, Radio, Settings, Users } from "lucide-react";
import type {
  CaptureMode,
  DesktopRuntimeState,
  LlmHealthStatus,
  ModelPreset,
  ServerStatus,
} from "../../shared/types";

interface TopBarProps {
  state: DesktopRuntimeState;
  serverStatus: ServerStatus | null;
  llmStatus: LlmHealthStatus | null;
  modelPresets: ModelPreset[];
  activeTab: "live" | "srt";
  onTabChange: (tab: "live" | "srt") => void;
  onModeChange: (mode: CaptureMode) => void;
  onServerChange: (url: string) => Promise<void>;
  onSelectModel: (modelId: string) => Promise<void>;
  onRefreshLlmStatus: () => void;
  onOpenSettings: () => void;
  onToggleOverlay: () => void;
}

export default function TopBar({
  state,
  serverStatus,
  llmStatus,
  modelPresets,
  activeTab,
  onTabChange,
  onModeChange,
  onServerChange,
  onSelectModel,
  onRefreshLlmStatus,
  onOpenSettings,
  onToggleOverlay,
}: TopBarProps) {
  const [serverOpen, setServerOpen] = useState(false);
  const [serverInput, setServerInput] = useState(state.server_url);

  const isActive = state.session_state !== "idle";
  const isMac = (state.platform ?? "macos") === "macos";
  const currentModelId = serverStatus?.model?.model_id ?? "";
  const models = modelPresets.length
    ? modelPresets
    : serverStatus?.model?.presets ?? [
        { id: "mlx-community/whisper-small-mlx", label: "Small · fast" },
        { id: "mlx-community/whisper-large-v3-turbo-asr-8bit", label: "Large v3 Turbo · accurate" },
      ];

  async function applyServer(url: string) {
    await onServerChange(url);
    setServerOpen(false);
  }

  return (
    <header
      data-tauri-drag-region
      className={[
        "h-12 shrink-0 border-b border-white/[0.07] bg-[#0f1219]/90 backdrop-blur-md pr-3 flex items-center justify-between gap-2 select-none relative z-30 min-w-0 overflow-hidden",
        isMac ? "pl-20" : "pl-3",
      ].join(" ")}
    >
      {/* Left: Server Status + Meeting/System Mode */}
      <div className="flex items-center gap-2 min-w-0">
        <div className="relative">
          <button
            type="button"
            onClick={() => {
              setServerInput(state.server_url);
              setServerOpen((v) => !v);
            }}
            className="h-7 px-2.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-xs flex items-center gap-2 transition-colors cursor-pointer"
          >
            <span
              className={[
                "w-2 h-2 rounded-full",
                state.connected ? "bg-emerald-400" : "bg-rose-400",
              ].join(" ")}
            />
            <span className="text-zinc-200 font-medium truncate max-w-[150px]">
              {state.connected
                ? serverStatus?.host || "Inference Server"
                : "Offline"}
            </span>
          </button>

          {serverOpen && (
            <div className="absolute left-0 top-9 w-80 rounded-xl bg-[#141821] border border-white/10 shadow-2xl p-3 z-50">
              <div className="text-[11px] uppercase tracking-wider text-zinc-400 font-medium mb-2">
                Backend Server (SSH or Wi-Fi LAN)
              </div>
              <div className="flex gap-1.5 mb-2.5">
                <input
                  value={serverInput}
                  onChange={(e) => setServerInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") applyServer(serverInput);
                  }}
                  placeholder="http://127.0.0.1:8765"
                  className="flex-1 h-8 px-2.5 rounded-lg bg-black/40 border border-white/10 text-xs text-zinc-100 focus:outline-none focus:border-emerald-500/60"
                />
                <button
                  type="button"
                  disabled={isActive}
                  onClick={() => applyServer(serverInput)}
                  className="h-8 px-3 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/35 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer"
                >
                  Connect
                </button>
              </div>
              <div className="space-y-1">
                {state.settings.saved_servers.map((prof) => (
                  <button
                    key={prof.url}
                    type="button"
                    disabled={isActive}
                    onClick={() => applyServer(prof.url)}
                    className="w-full px-2 py-1.5 rounded-lg hover:bg-white/[0.06] text-left flex items-center justify-between text-xs text-zinc-300 disabled:opacity-40 cursor-pointer"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-zinc-200">{prof.name}</div>
                      <div className="truncate text-[10px] text-zinc-500 font-mono">{prof.url}</div>
                    </div>
                    {prof.url === state.server_url && (
                      <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    )}
                  </button>
                ))}
              </div>
              {isActive && (
                <p className="text-[11px] text-amber-300/80 mt-2">
                  Stop active session to switch servers.
                </p>
              )}
            </div>
          )}
        </div>

        {/* Two-Mode Switch: Meeting vs System */}
        <div
          className="h-7 p-0.5 rounded-lg bg-white/[0.04] border border-white/[0.07] flex items-center"
          title="Meeting: System + Mic Gate ON by default. System: System Audio with Mic Gate OFF by default."
        >
          <button
            type="button"
            onClick={() => onModeChange("meeting")}
            className={[
              "h-6 px-2.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all cursor-pointer",
              state.mode === "meeting"
                ? "bg-white/[0.12] text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-200",
            ].join(" ")}
          >
            <Users className="w-3 h-3" />
            <span>Meeting</span>
          </button>
          <button
            type="button"
            onClick={() => onModeChange("system")}
            className={[
              "h-6 px-2.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all cursor-pointer",
              state.mode === "system"
                ? "bg-white/[0.12] text-white shadow-sm"
                : "text-zinc-400 hover:text-zinc-200",
            ].join(" ")}
          >
            <MonitorSpeaker className="w-3 h-3" />
            <span>System</span>
          </button>
        </div>
      </div>

      {/* Center/Right: Whisper Model + LLM Status + Navigation + Overlay Toggle + Settings */}
      <div className="flex items-center gap-1.5 shrink-0 min-w-0">
        <div className="h-7 px-2 rounded-lg bg-white/[0.04] border border-white/[0.07] flex items-center gap-1.5 min-w-0">
          <Cpu className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
          <select
            value={currentModelId}
            disabled={!state.connected || isActive}
            onChange={(e) => onSelectModel(e.target.value)}
            className="bg-transparent text-xs text-zinc-200 focus:outline-none disabled:opacity-50 cursor-pointer max-w-[130px] truncate"
          >
            {models.map((m) => (
              <option key={m.id} value={m.id} className="bg-[#141821] text-zinc-100">
                {m.label}
              </option>
            ))}
          </select>
          {serverStatus?.model?.loaded && (
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" title="Whisper warm in memory" />
          )}
        </div>

        {/* Minimal llama-server status indicator */}
        <button
          type="button"
          onClick={onRefreshLlmStatus}
          title={
            !state.connected
              ? "Backend offline"
              : llmStatus?.reachable
                ? `llama-server running (${llmStatus.available_models?.[0] || llmStatus.configured_model || "connected"} · ${llmStatus.base_url || ""}) — click to refresh`
                : `llama-server offline (${llmStatus?.error || llmStatus?.base_url || "not reachable"}) — click to recheck`
          }
          className="h-7 px-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.07] text-[11px] text-zinc-300 flex items-center gap-1.5 shrink-0 cursor-pointer transition-colors"
        >
          <span
            className={[
              "w-1.5 h-1.5 rounded-full shrink-0",
              !state.connected || llmStatus === null
                ? "bg-zinc-500"
                : llmStatus.reachable
                  ? "bg-emerald-400"
                  : "bg-zinc-500",
            ].join(" ")}
          />
          <span className={llmStatus?.reachable ? "text-zinc-200" : "text-zinc-500"}>LLM</span>
        </button>

        {/* Live vs Video->SRT */}
        <div className="h-7 p-0.5 rounded-lg bg-white/[0.04] border border-white/[0.07] flex items-center">
          <button
            type="button"
            onClick={() => onTabChange("live")}
            className={[
              "h-6 px-2.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all cursor-pointer",
              activeTab === "live"
                ? "bg-white/[0.12] text-white"
                : "text-zinc-400 hover:text-zinc-200",
            ].join(" ")}
          >
            <Radio className="w-3 h-3" />
            <span>Live</span>
          </button>
          <button
            type="button"
            onClick={() => onTabChange("srt")}
            className={[
              "h-6 px-2.5 rounded-md text-xs font-medium flex items-center gap-1.5 transition-all cursor-pointer",
              activeTab === "srt"
                ? "bg-white/[0.12] text-white"
                : "text-zinc-400 hover:text-zinc-200",
            ].join(" ")}
          >
            <Film className="w-3 h-3" />
            <span>Video → SRT</span>
          </button>
        </div>

        <button
          type="button"
          onClick={onToggleOverlay}
          title="Show / Hide Floating HUD"
          className="h-7 w-7 rounded-lg bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.07] flex items-center justify-center text-zinc-300 transition-colors cursor-pointer"
        >
          <PanelTop className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={onOpenSettings}
          title="Settings & Shortcuts"
          className="h-7 w-7 rounded-lg bg-white/[0.04] hover:bg-white/[0.09] border border-white/[0.07] flex items-center justify-center text-zinc-300 transition-colors cursor-pointer"
        >
          <Settings className="w-3.5 h-3.5" />
        </button>
      </div>
    </header>
  );
}
