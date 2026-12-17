import { useEffect, useState } from "react";
import { RefreshCw, Trash2, X } from "lucide-react";
import { desktopCommands, serverApi } from "../../shared/api";
import type {
  DesktopSettings,
  InputDeviceInfo,
  ServerStatus,
  VisualTargetsPayload,
} from "../../shared/types";

interface SettingsModalProps {
  open: boolean;
  settings: DesktopSettings;
  serverStatus: ServerStatus | null;
  connected: boolean;
  onClose: () => void;
  onSave: (next: DesktopSettings) => Promise<void>;
  onRefreshStatus: () => void;
  onToast: (msg: string) => void;
}

export default function SettingsModal({
  open,
  settings,
  serverStatus,
  connected,
  onClose,
  onSave,
  onRefreshStatus,
  onToast,
}: SettingsModalProps) {
  const [draft, setDraft] = useState<DesktopSettings>(settings);
  const [devices, setDevices] = useState<InputDeviceInfo[]>([]);
  const [targetsPayload, setTargetsPayload] = useState<VisualTargetsPayload | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    setDraft(settings);
    refreshLocalHardware();
  }, [open, settings]);

  async function refreshLocalHardware() {
    desktopCommands.listLocalDevices().then(setDevices).catch(() => {});
    desktopCommands.listLocalTargets().then(setTargetsPayload).catch(() => {});
  }

  if (!open) return null;

  async function handleSave() {
    setSaving(true);
    try {
      await onSave(draft);
      onToast("Settings saved");
      onClose();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed saving settings");
    } finally {
      setSaving(false);
    }
  }

  async function handleClearCache(scope: "uploads_and_jobs" | "sessions" | "all") {
    try {
      const res = await serverApi.clearCache(draft.server_url, scope);
      onToast(`Cleared ${res.removed_items} item(s)`);
      onRefreshStatus();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed clearing cache");
    }
  }

  async function handleUnloadModel() {
    try {
      await serverApi.unloadModel(draft.server_url);
      onToast("Whisper unloaded from memory");
      onRefreshStatus();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed unloading model");
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm p-4">
      <div className="w-full max-w-xl rounded-2xl bg-[#11151f] border border-white/10 shadow-2xl overflow-hidden flex flex-col max-h-[88vh]">
        <div className="h-12 px-5 border-b border-white/[0.08] flex items-center justify-between">
          <span className="text-sm font-medium text-zinc-100">Desktop &amp; Capture Settings</span>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-lg text-zinc-400 hover:text-white hover:bg-white/[0.08] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto space-y-5 text-xs">
          {/* Local Audio & Visual Targets */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
                Client Capture Hardware
              </h3>
              <button
                type="button"
                onClick={refreshLocalHardware}
                className="text-zinc-400 hover:text-zinc-200 flex items-center gap-1 cursor-pointer"
              >
                <RefreshCw className="w-3 h-3" />
                <span>Refresh</span>
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-zinc-400 mb-1">Microphone Input</label>
                <select
                  value={draft.mic_device_name ?? ""}
                  onChange={(e) =>
                    setDraft({ ...draft, mic_device_name: e.target.value || null })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="">System Default Mic</option>
                  {devices.map((d) => (
                    <option key={d.name} value={d.name}>
                      {d.name} {d.is_default ? "(Default)" : ""}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-zinc-400 mb-1">System / Call Audio App</label>
                <select
                  value={draft.audio_app ? `${draft.audio_app.bundle_id}|${draft.audio_app.process_id}` : ""}
                  onChange={(e) => {
                    const val = e.target.value;
                    if (!val) {
                      setDraft({ ...draft, audio_app: null });
                      return;
                    }
                    const found = targetsPayload?.apps.find(
                      (a) => `${a.bundle_id}|${a.process_id}` === val
                    );
                    setDraft({ ...draft, audio_app: found ?? null });
                  }}
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="">All System Audio</option>
                  {(targetsPayload?.apps ?? []).map((app) => (
                    <option
                      key={`${app.bundle_id}|${app.process_id}`}
                      value={`${app.bundle_id}|${app.process_id}`}
                    >
                      {app.is_meeting_app ? "★ " : ""}
                      {app.app_name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-zinc-400 mb-1">Screengrab Target</label>
                <select
                  value={`${draft.visual_target.target_type}:${draft.visual_target.target_id}`}
                  onChange={(e) => {
                    const [ttype, tidRaw] = e.target.value.split(":");
                    const tid = Number(tidRaw) || 0;
                    const found = targetsPayload?.targets.find(
                      (t) => t.target_type === ttype && t.target_id === tid
                    );
                    setDraft({
                      ...draft,
                      visual_target: found
                        ? {
                            target_type: found.target_type,
                            target_id: found.target_id,
                            label: found.label,
                          }
                        : { target_type: "display", target_id: 0, label: "Primary Display" },
                    });
                  }}
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="display:0">Primary Display</option>
                  {(targetsPayload?.targets ?? []).map((t) => (
                    <option
                      key={`${t.target_type}:${t.target_id}`}
                      value={`${t.target_type}:${t.target_id}`}
                    >
                      {t.is_meeting_app ? "★ " : ""}
                      {t.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-zinc-400 mb-1">Auto-Capture Strategy</label>
                <select
                  value={draft.visual_mode}
                  onChange={(e) => setDraft({ ...draft, visual_mode: e.target.value })}
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="change">Change Detection (2.5s)</option>
                  <option value="interval">Fixed Interval (15s)</option>
                </select>
              </div>
            </div>

            {targetsPayload?.error && (
              <p className="text-[11px] text-amber-300/90">{targetsPayload.error}</p>
            )}
          </section>

          {/* Mic Gate & Speech VAD */}
          <section className="space-y-3 border-t border-white/[0.07] pt-4">
            <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
              Mic Gate &amp; Speech Isolation
            </h3>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-zinc-400 mb-1">Mic Hotkey Mode</label>
                <select
                  value={draft.mic_gate_behavior}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      mic_gate_behavior: e.target.value as "toggle" | "hold",
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="toggle">Toggle Mute / Unmute</option>
                  <option value="hold">Hold-to-Talk (Push-to-Talk)</option>
                </select>
              </div>

              <div className="flex items-end pb-1.5">
                <label className="flex items-center gap-2 cursor-pointer text-zinc-200">
                  <input
                    type="checkbox"
                    checked={draft.mic_vad_enabled}
                    onChange={(e) =>
                      setDraft({ ...draft, mic_vad_enabled: e.target.checked })
                    }
                    className="accent-emerald-500"
                  />
                  <span>Pre-mix Speech VAD (ignore typing/silence)</span>
                </label>
              </div>
            </div>

            {draft.mic_vad_enabled && (
              <div>
                <div className="flex justify-between text-zinc-400 mb-1">
                  <span>Mic VAD Threshold</span>
                  <span className="font-mono text-zinc-200">
                    {draft.mic_vad_threshold.toFixed(3)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.003}
                  max={0.05}
                  step={0.001}
                  value={draft.mic_vad_threshold}
                  onChange={(e) =>
                    setDraft({ ...draft, mic_vad_threshold: Number(e.target.value) })
                  }
                  className="w-full accent-emerald-500"
                />
              </div>
            )}
          </section>

          {/* Global Shortcuts */}
          <section className="space-y-3 border-t border-white/[0.07] pt-4">
            <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
              Global Shortcuts (work while Zoom/Teams is focused)
            </h3>
            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label className="block text-zinc-400 mb-1">Start / Stop</label>
                <input
                  value={draft.shortcuts.start_stop}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      shortcuts: { ...draft.shortcuts, start_stop: e.target.value },
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-zinc-400 mb-1">Screengrab</label>
                <input
                  value={draft.shortcuts.grab_frame}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      shortcuts: { ...draft.shortcuts, grab_frame: e.target.value },
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-zinc-400 mb-1">Mic Gate</label>
                <input
                  value={draft.shortcuts.mic_gate}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      shortcuts: { ...draft.shortcuts, mic_gate: e.target.value },
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                />
              </div>
            </div>
          </section>

          {/* Server Cache & Memory */}
          {connected && serverStatus && (
            <section className="space-y-2.5 border-t border-white/[0.07] pt-4">
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
                  Mac Server Memory &amp; Cache ({serverStatus.cache.total_human})
                </h3>
                {serverStatus.model.loaded && (
                  <button
                    type="button"
                    onClick={handleUnloadModel}
                    className="text-zinc-300 hover:text-white underline cursor-pointer"
                  >
                    Unload Whisper
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => handleClearCache("uploads_and_jobs")}
                  className="h-7 px-2.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-zinc-300 flex items-center gap-1 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>Clear SRT Jobs ({serverStatus.cache.jobs_count})</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleClearCache("sessions")}
                  className="h-7 px-2.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-zinc-300 flex items-center gap-1 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>Clear Past Sessions ({serverStatus.cache.sessions_count})</span>
                </button>
              </div>
            </section>
          )}
        </div>

        <div className="h-14 px-5 border-t border-white/[0.08] flex items-center justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="h-8 px-3 rounded-lg text-xs text-zinc-400 hover:text-zinc-200 cursor-pointer"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={handleSave}
            className="h-8 px-4 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer"
          >
            {saving ? "Saving..." : "Save Settings"}
          </button>
        </div>
      </div>
    </div>
  );
}
