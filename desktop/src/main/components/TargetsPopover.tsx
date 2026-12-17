import { useEffect, useRef, useState } from "react";
import { AppWindow, ChevronUp, RefreshCw, Volume2 } from "lucide-react";
import { desktopCommands } from "../../shared/api";
import type { DesktopSettings, VisualTargetsPayload } from "../../shared/types";

interface TargetsPopoverProps {
  settings: DesktopSettings;
  isRecording: boolean;
  onUpdateSettings: (next: DesktopSettings) => Promise<void>;
  onToast: (msg: string) => void;
}

export default function TargetsPopover({
  settings,
  isRecording,
  onUpdateSettings,
  onToast,
}: TargetsPopoverProps) {
  const [open, setOpen] = useState(false);
  const [targets, setTargets] = useState<VisualTargetsPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  async function refreshTargets() {
    setLoading(true);
    try {
      const res = await desktopCommands.listLocalTargets();
      setTargets(res);
    } catch {
      // ignore
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (open) {
      refreshTargets();
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    function handleOutside(ev: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(ev.target as Node)) {
        setOpen(false);
      }
    }
    window.addEventListener("mousedown", handleOutside);
    return () => window.removeEventListener("mousedown", handleOutside);
  }, [open]);

  async function selectVisualTarget(targetType: string, targetId: number, label: string) {
    try {
      await onUpdateSettings({
        ...settings,
        visual_target: { target_type: targetType, target_id: targetId, label },
      });
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed updating screengrab target");
    }
  }

  async function selectAudioApp(val: string) {
    if (isRecording) {
      onToast("Stop recording to switch audio app filter");
      return;
    }
    try {
      if (!val) {
        await onUpdateSettings({ ...settings, audio_app: null });
        return;
      }
      const found = targets?.apps.find((a) => `${a.bundle_id}|${a.process_id}` === val) ?? null;
      await onUpdateSettings({ ...settings, audio_app: found });
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed updating audio app");
    }
  }

  const audioSummary = settings.audio_app ? settings.audio_app.app_name : "All Audio";
  const visualSummary = settings.visual_target.label || "Primary Display";

  return (
    <div ref={containerRef} className="relative min-w-0">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        title={`Audio: ${audioSummary} · Screengrab: ${visualSummary}`}
        className={[
          "h-8 px-2.5 rounded-xl border text-xs flex items-center gap-1.5 transition-colors cursor-pointer max-w-[145px]",
          open
            ? "bg-white/[0.1] border-white/20 text-zinc-100"
            : "bg-white/[0.04] hover:bg-white/[0.09] border-white/[0.08] text-zinc-300",
        ].join(" ")}
      >
        <AppWindow className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
        <span className="truncate">{visualSummary}</span>
        <ChevronUp className="w-3 h-3 text-zinc-500 shrink-0" />
      </button>

      {open && (
        <div className="absolute right-0 bottom-10 w-80 rounded-xl bg-[#131722] border border-white/12 shadow-2xl p-3.5 z-50 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
              Capture Sources
            </span>
            <button
              type="button"
              onClick={refreshTargets}
              className="text-zinc-400 hover:text-zinc-100 flex items-center gap-1 text-[11px] cursor-pointer"
            >
              <RefreshCw className={`w-3 h-3 ${loading ? "animate-spin" : ""}`} />
              <span>Refresh</span>
            </button>
          </div>

          <div>
            <label className="flex items-center gap-1.5 text-[11px] text-zinc-400 mb-1">
              <Volume2 className="w-3 h-3" />
              <span>System / Call Audio App</span>
              {isRecording && <span className="text-amber-300/80">(stop to change)</span>}
            </label>
            <select
              disabled={isRecording}
              value={
                settings.audio_app
                  ? `${settings.audio_app.bundle_id}|${settings.audio_app.process_id}`
                  : ""
              }
              onChange={(e) => selectAudioApp(e.target.value)}
              className="w-full h-8 px-2.5 rounded-lg bg-black/40 border border-white/10 text-xs text-zinc-100 focus:outline-none disabled:opacity-50"
            >
              <option value="">All System Audio</option>
              {(targets?.apps ?? []).map((app) => (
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

          <div>
            <label className="flex items-center gap-1.5 text-[11px] text-zinc-400 mb-1">
              <AppWindow className="w-3 h-3" />
              <span>Window / Display to Grab</span>
            </label>
            <select
              value={`${settings.visual_target.target_type}:${settings.visual_target.target_id}`}
              onChange={(e) => {
                const [ttype, tidRaw] = e.target.value.split(":");
                const tid = Number(tidRaw) || 0;
                const found = targets?.targets.find(
                  (t) => t.target_type === ttype && t.target_id === tid
                );
                selectVisualTarget(
                  ttype,
                  tid,
                  found?.label ?? (ttype === "display" ? "Primary Display" : `Window ${tid}`)
                );
              }}
              className="w-full h-8 px-2.5 rounded-lg bg-black/40 border border-white/10 text-xs text-zinc-100 focus:outline-none"
            >
              <option value="display:0">Primary Display</option>
              {(targets?.targets ?? []).map((t) => (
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

          {targets?.error && (
            <p className="text-[11px] text-amber-300/90 leading-snug">{targets.error}</p>
          )}
        </div>
      )}
    </div>
  );
}
