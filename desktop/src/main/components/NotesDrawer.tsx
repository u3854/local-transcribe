import { useEffect, useState } from "react";
import { Copy, Download, Sparkles, X } from "lucide-react";
import { desktopCommands, serverApi } from "../../shared/api";
import type { LlmHealthStatus, LlmJobStatus, NoteRecord } from "../../shared/types";

interface NotesDrawerProps {
  open: boolean;
  serverUrl: string;
  sessionId: string | null;
  onClose: () => void;
  onToast: (msg: string) => void;
}

const PRESETS = [
  { id: "detailed", label: "Detailed Notes" },
  { id: "class_notes", label: "Study Notes" },
  { id: "summary", label: "Summary" },
  { id: "actions", label: "Action Items" },
  { id: "custom", label: "Custom" },
];

export default function NotesDrawer({
  open,
  serverUrl,
  sessionId,
  onClose,
  onToast,
}: NotesDrawerProps) {
  const [preset, setPreset] = useState("detailed");
  const [customInstruction, setCustomInstruction] = useState("");
  const [includeVisuals, setIncludeVisuals] = useState(true);
  const [embedImages, setEmbedImages] = useState(true);
  const [consolidate, setConsolidate] = useState(false);

  const [notes, setNotes] = useState<NoteRecord[]>([]);
  const [activeNote, setActiveNote] = useState<NoteRecord | null>(null);
  const [job, setJob] = useState<LlmJobStatus | null>(null);
  const [llmStatus, setLlmStatus] = useState<LlmHealthStatus | null>(null);

  useEffect(() => {
    if (!open || !sessionId) return;
    serverApi
      .getLlmStatus(serverUrl)
      .then(setLlmStatus)
      .catch(() => setLlmStatus({ reachable: false, error: "Backend unreachable" }));
    serverApi
      .listNotes(serverUrl, sessionId)
      .then((res) => {
        setNotes(res.notes);
        if (res.notes.length > 0 && !activeNote) {
          setActiveNote(res.notes[0]);
        }
      })
      .catch(() => {});
  }, [open, sessionId, serverUrl]);

  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;
    const timer = setInterval(async () => {
      try {
        const next = await serverApi.getLlmJob(serverUrl, job.job_id);
        setJob(next);
        if (next.status === "done" && sessionId) {
          const list = await serverApi.listNotes(serverUrl, sessionId);
          setNotes(list.notes);
          if (list.notes.length > 0) setActiveNote(list.notes[0]);
          onToast("Notes generated");
        } else if (next.status === "cancelled") {
          onToast("Notes cancelled");
        } else if (next.status === "error") {
          onToast(next.error || "Notes generation failed");
        }
      } catch {
        // ignore transient poll error
      }
    }, 900);
    return () => clearInterval(timer);
  }, [job, serverUrl, sessionId]);

  if (!open) return null;

  const isRunning = job?.status === "queued" || job?.status === "running";

  async function handleGenerate() {
    if (!sessionId) {
      onToast("Select or record a session first");
      return;
    }
    try {
      const created = await serverApi.startNotes(serverUrl, sessionId, {
        preset,
        custom_instruction: customInstruction,
        include_visuals: includeVisuals,
        embed_images: embedImages,
        consolidate,
      });
      setJob(created);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed to start notes job");
    }
  }

  async function handleCancel() {
    if (!job?.job_id) return;
    try {
      const updated = await serverApi.cancelLlmJob(serverUrl, job.job_id);
      setJob(updated);
      onToast(updated.status === "cancelled" ? "Notes cancelled" : "Cancelling notes...");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed to cancel job");
      setJob(null);
    }
  }

  return (
    <aside className="w-[360px] max-w-[44vw] shrink-0 border-l border-white/[0.08] bg-[#0e1118] flex flex-col h-full min-w-0 overflow-hidden">
      <div className="h-12 px-4 border-b border-white/[0.07] flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-emerald-400" />
          <span className="text-sm font-medium">AI Notes</span>
          {llmStatus !== null && (
            <span
              title={
                llmStatus.reachable
                  ? `${llmStatus.available_models?.[0] || llmStatus.configured_model || "connected"} (${llmStatus.base_url || ""})`
                  : llmStatus.error || `Offline (${llmStatus.base_url || ""})`
              }
              className={[
                "text-[10px] px-2 py-0.5 rounded-full border",
                llmStatus.reachable
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-amber-500/10 border-amber-500/30 text-amber-300",
              ].join(" ")}
            >
              {llmStatus.reachable ? "LLM Ready" : "LLM Offline"}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded-lg text-zinc-400 hover:text-white hover:bg-white/[0.08] cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="p-4 space-y-3 border-b border-white/[0.07]">
        <div className="flex flex-wrap gap-1.5">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => setPreset(p.id)}
              className={[
                "px-2.5 py-1 rounded-lg text-xs border transition-colors cursor-pointer",
                preset === p.id
                  ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-200"
                  : "bg-white/[0.03] border-white/[0.08] text-zinc-400 hover:text-zinc-200",
              ].join(" ")}
            >
              {p.label}
            </button>
          ))}
        </div>

        <textarea
          value={customInstruction}
          onChange={(e) => setCustomInstruction(e.target.value)}
          rows={2}
          placeholder="Optional focus (e.g., highlight architecture decisions)..."
          className="w-full rounded-lg bg-black/35 border border-white/[0.08] px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50 resize-none"
        />

        <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-300">
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={includeVisuals}
              onChange={(e) => setIncludeVisuals(e.target.checked)}
              className="accent-emerald-500"
            />
            <span>Visual cues</span>
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={embedImages}
              onChange={(e) => setEmbedImages(e.target.checked)}
              className="accent-emerald-500"
            />
            <span>Embed images</span>
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer">
            <input
              type="checkbox"
              checked={consolidate}
              onChange={(e) => setConsolidate(e.target.checked)}
              className="accent-emerald-500"
            />
            <span>Consolidate</span>
          </label>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!sessionId || isRunning}
            onClick={handleGenerate}
            className="flex-1 h-8 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer"
          >
            {isRunning ? `Generating (${Math.round((job?.progress ?? 0) * 100)}%)...` : "Generate Notes"}
          </button>
          {isRunning && (
            <button
              type="button"
              onClick={handleCancel}
              className="h-8 px-3 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/35 text-rose-200 text-xs cursor-pointer"
            >
              Cancel
            </button>
          )}
        </div>

        {isRunning && job && (
          <div className="space-y-1">
            <div className="flex justify-between text-[11px] text-zinc-400 gap-2">
              <span className="truncate">{job.message || "Processing..."}</span>
              <span className="shrink-0">{Math.round((job.progress ?? 0) * 100)}%</span>
            </div>
            <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
              <div
                className="h-full bg-emerald-400 transition-all duration-300"
                style={{ width: `${Math.max(4, Math.round((job.progress ?? 0) * 100))}%` }}
              />
            </div>
          </div>
        )}

        {llmStatus && !llmStatus.reachable && llmStatus.error && (
          <p className="text-[11px] text-amber-300/80 leading-snug">{llmStatus.error}</p>
        )}
      </div>

      {/* Saved Notes Selector & Preview */}
      <div className="flex-1 flex flex-col min-h-0 min-w-0 p-4 overflow-hidden">
        {notes.length > 0 && (
          <div className="flex items-center justify-between gap-2 mb-3 min-w-0">
            <select
              value={activeNote?.note_id ?? ""}
              onChange={(e) => {
                const found = notes.find((n) => n.note_id === e.target.value) ?? null;
                setActiveNote(found);
              }}
              className="flex-1 min-w-0 h-7 px-2 rounded-lg bg-white/[0.04] border border-white/[0.08] text-xs text-zinc-200 focus:outline-none truncate"
            >
              {notes.map((n) => (
                <option key={n.note_id} value={n.note_id} className="bg-[#141821]">
                  {n.preset} · {n.created_at}
                </option>
              ))}
            </select>

            {activeNote && sessionId && (
              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  title="Copy Markdown"
                  onClick={() => {
                    navigator.clipboard.writeText(activeNote.markdown);
                    onToast("Markdown copied");
                  }}
                  className="h-7 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 text-xs flex items-center gap-1 cursor-pointer"
                >
                  <Copy className="w-3 h-3" />
                </button>
                <button
                  type="button"
                  title="Export Markdown (bundles .zip with images when visual cues are used)"
                  onClick={() =>
                    desktopCommands
                      .downloadExport(
                        serverApi.exportNoteUrl(serverUrl, sessionId, activeNote.note_id, "auto"),
                        `notes_${sessionId}.md`
                      )
                      .then((saved) => onToast(`Saved ${saved.filename} to Downloads`))
                      .catch((e) => onToast(e instanceof Error ? e.message : "Export failed"))
                  }
                  className="h-7 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 text-xs flex items-center gap-1 whitespace-nowrap cursor-pointer"
                >
                  <Download className="w-3 h-3" />
                  <span>.md</span>
                </button>
                <button
                  type="button"
                  title="Export self-contained HTML"
                  onClick={() =>
                    desktopCommands
                      .downloadExport(
                        serverApi.exportNoteUrl(serverUrl, sessionId, activeNote.note_id, "html"),
                        `notes_${sessionId}.html`
                      )
                      .then((saved) => onToast(`Saved ${saved.filename} to Downloads`))
                      .catch((e) => onToast(e instanceof Error ? e.message : "Export failed"))
                  }
                  className="h-7 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] text-zinc-300 text-xs flex items-center gap-1 whitespace-nowrap cursor-pointer"
                >
                  <span>.html</span>
                </button>
              </div>
            )}
          </div>
        )}

        {activeNote ? (
          <pre className="flex-1 overflow-y-auto overflow-x-hidden whitespace-pre-wrap [overflow-wrap:anywhere] text-xs leading-relaxed text-zinc-200 bg-black/25 rounded-xl border border-white/[0.06] p-3 font-sans">
            {activeNote.markdown}
          </pre>
        ) : (
          <div className="flex-1 flex items-center justify-center text-xs text-zinc-500 text-center px-4">
            Generate structured notes or summaries for this session once transcript segments are available.
          </div>
        )}
      </div>
    </aside>
  );
}
