import { useEffect, useRef, useState } from "react";
import { Copy, Download, Languages, RefreshCw, RotateCcw, Upload, X } from "lucide-react";
import { desktopCommands, formatBytes, serverApi } from "../../shared/api";
import type {
  LlmHealthStatus,
  LlmJobStatus,
  SrtJob,
  UploadedMediaItem,
  UploadProgress,
} from "../../shared/types";

interface SrtViewProps {
  serverUrl: string;
  connected: boolean;
  onToast: (msg: string) => void;
}

export default function SrtView({ serverUrl, connected, onToast }: SrtViewProps) {
  const [jobs, setJobs] = useState<SrtJob[]>([]);
  const [uploads, setUploads] = useState<UploadedMediaItem[]>([]);
  const [selectedUploadId, setSelectedUploadId] = useState("");
  const [activeJob, setActiveJob] = useState<SrtJob | null>(null);
  const [language, setLanguage] = useState("");
  const [localPath, setLocalPath] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const dragDepthRef = useRef(0);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);

  // Translation state
  const [translateOpen, setTranslateOpen] = useState(false);
  const [llmStatus, setLlmStatus] = useState<LlmHealthStatus | null>(null);
  const [targetLang, setTargetLang] = useState("");
  const [glossary, setGlossary] = useState("");
  const [backgroundContext, setBackgroundContext] = useState("");
  const [strategy, setStrategy] = useState("");
  const [useVisuals, setUseVisuals] = useState(true);
  const [bilingual, setBilingual] = useState(false);
  const [transJob, setTransJob] = useState<LlmJobStatus | null>(null);
  const [translatedSrt, setTranslatedSrt] = useState("");
  const [transId, setTransId] = useState<string | null>(null);

  useEffect(() => {
    if (!connected || !translateOpen) return;
    serverApi.getLlmStatus(serverUrl).then(setLlmStatus).catch(() => {});
  }, [connected, translateOpen, serverUrl]);

  function refreshUploads() {
    serverApi
      .listSrtUploads(serverUrl)
      .then((res) => {
        setUploads(res.uploads);
        setSelectedUploadId((prev) =>
          prev && res.uploads.some((u) => u.upload_id === prev)
            ? prev
            : res.uploads[0]?.upload_id ?? ""
        );
      })
      .catch(() => {});
  }

  useEffect(() => {
    if (!connected) return;
    serverApi
      .listSrtJobs(serverUrl)
      .then((res) => {
        setJobs(res.jobs);
        if (res.jobs.length > 0 && !activeJob) {
          serverApi.getSrtJob(serverUrl, res.jobs[0].job_id).then(setActiveJob).catch(() => {});
        }
      })
      .catch(() => {});
    refreshUploads();
  }, [connected, serverUrl]);

  // Poll active SRT job
  useEffect(() => {
    if (!activeJob || activeJob.status === "done" || activeJob.status === "error") return;
    const timer = setInterval(async () => {
      try {
        const next = await serverApi.getSrtJob(serverUrl, activeJob.job_id);
        setActiveJob(next);
        if (next.status === "done") {
          onToast("SRT generated");
          serverApi.listSrtJobs(serverUrl).then((r) => setJobs(r.jobs)).catch(() => {});
        } else if (next.status === "error") {
          onToast(next.error || "SRT generation failed");
        }
      } catch {
        // ignore transient poll error
      }
    }, 900);
    return () => clearInterval(timer);
  }, [activeJob, serverUrl]);

  // Poll translation job
  useEffect(() => {
    if (!transJob || (transJob.status !== "queued" && transJob.status !== "running")) return;
    const timer = setInterval(async () => {
      try {
        const next = await serverApi.getLlmJob(serverUrl, transJob.job_id);
        setTransJob(next);
        if (next.status === "done") {
          const res = next.result as { srt_text?: string } | undefined;
          if (res?.srt_text) setTranslatedSrt(res.srt_text);
          if (next.result_id) setTransId(next.result_id);
          onToast("SRT translation ready");
        } else if (next.status === "cancelled") {
          onToast("SRT translation cancelled");
        } else if (next.status === "error") {
          onToast(next.error || "SRT translation failed");
        }
      } catch {
        // ignore
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [transJob, serverUrl]);

  function acceptDroppedFile(file: File | null | undefined) {
    if (!file) return;
    setSelectedFile(file);
  }

  async function handleUpload() {
    if (!selectedFile) return;
    setUploading(true);
    setUploadProgress({ loaded: 0, total: selectedFile.size, percent: 0 });
    try {
      const res = await serverApi.uploadSrtFile(
        serverUrl,
        selectedFile,
        language,
        (prog) => setUploadProgress(prog)
      );
      const job = await serverApi.getSrtJob(serverUrl, res.job_id);
      setActiveJob(job);
      setSelectedFile(null);
      refreshUploads();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  }

  async function handleTranscribeExistingUpload() {
    if (!selectedUploadId) return;
    try {
      const res = await serverApi.transcribeUpload(serverUrl, selectedUploadId, language);
      const job = await serverApi.getSrtJob(serverUrl, res.job_id);
      setActiveJob(job);
      serverApi.listSrtJobs(serverUrl).then((r) => setJobs(r.jobs)).catch(() => {});
      onToast("Re-transcribing uploaded media...");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting transcription");
    }
  }

  async function handleRetranscribeActive() {
    if (!activeJob) return;
    try {
      const res = await serverApi.retranscribeSrtJob(serverUrl, activeJob.job_id, language);
      const job = await serverApi.getSrtJob(serverUrl, res.job_id);
      setActiveJob(job);
      serverApi.listSrtJobs(serverUrl).then((r) => setJobs(r.jobs)).catch(() => {});
      onToast("Re-transcribing with active Whisper model...");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting re-transcription");
    }
  }

  async function handleLocalPath() {
    if (!localPath.trim()) return;
    try {
      const res = await serverApi.localSrtPath(serverUrl, localPath.trim(), language);
      const job = await serverApi.getSrtJob(serverUrl, res.job_id);
      setActiveJob(job);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting local SRT job");
    }
  }

  async function handleTranslate() {
    if (!activeJob || !targetLang.trim()) {
      onToast("Enter a target language first");
      return;
    }
    const profileSupportsVision = llmStatus?.profile?.supports_vision ?? true;
    try {
      const created = await serverApi.startSrtTranslate(serverUrl, activeJob.job_id, {
        target_language: targetLang.trim(),
        glossary: glossary.trim(),
        background_context: backgroundContext.trim(),
        ...(strategy ? { strategy } : {}),
        include_visuals: profileSupportsVision ? useVisuals : false,
        bilingual,
      });
      setTransJob(created);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting translation");
    }
  }

  const isProcessing =
    activeJob !== null && activeJob.status !== "done" && activeJob.status !== "error";
  const isTranslating = transJob?.status === "queued" || transJob?.status === "running";

  return (
    <div className="flex-1 min-h-0 min-w-0 overflow-y-auto overflow-x-hidden p-5 grid grid-cols-[minmax(250px,320px)_1fr] gap-5">
      {/* Left Input Card */}
      <section className="rounded-2xl bg-white/[0.02] border border-white/[0.07] p-4 flex flex-col gap-4">
        <div>
          <h2 className="text-sm font-medium text-zinc-100">Video / Audio → SRT</h2>
          <p className="text-xs text-zinc-400 mt-1">
            Upload a media file or specify a path already on the Mac server.
          </p>
        </div>

        <div>
          <label className="block text-[11px] text-zinc-400 mb-1">Spoken Language (optional)</label>
          <input
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            placeholder="Auto-detect (or en, es, ja, hi)"
            className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50"
          />
        </div>

        <label
          onDragEnter={(e) => {
            e.preventDefault();
            e.stopPropagation();
            dragDepthRef.current += 1;
            setIsDragging(true);
          }}
          onDragOver={(e) => {
            e.preventDefault();
            e.stopPropagation();
            e.dataTransfer.dropEffect = "copy";
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            e.stopPropagation();
            dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
            if (dragDepthRef.current === 0) setIsDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            e.stopPropagation();
            dragDepthRef.current = 0;
            setIsDragging(false);
            acceptDroppedFile(e.dataTransfer.files?.[0]);
          }}
          className={[
            "relative rounded-xl border border-dashed p-4 text-center cursor-pointer transition-colors",
            isDragging
              ? "border-emerald-400 bg-emerald-500/15"
              : "border-white/15 hover:border-emerald-500/45 bg-black/20",
          ].join(" ")}
        >
          <input
            type="file"
            accept="video/*,audio/*"
            className="hidden"
            onChange={(e) => acceptDroppedFile(e.target.files?.[0])}
          />
          {selectedFile && !uploading && (
            <button
              type="button"
              onClick={(e) => {
                e.preventDefault();
                e.stopPropagation();
                setSelectedFile(null);
              }}
              title="Clear selection"
              className="absolute top-2 right-2 p-1 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-white/10 cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
          <Upload
            className={`w-5 h-5 mx-auto mb-1.5 ${isDragging ? "text-emerald-300" : "text-zinc-400"}`}
          />
          <div className="text-xs text-zinc-200 truncate px-3">
            {isDragging
              ? "Drop video or audio file here"
              : selectedFile
                ? selectedFile.name
                : "Drop video/audio here or click to browse"}
          </div>
          {selectedFile && (
            <div className="text-[11px] text-zinc-400 mt-0.5">
              {formatBytes(selectedFile.size)}
            </div>
          )}
        </label>

        <button
          type="button"
          disabled={!connected || !selectedFile || uploading}
          onClick={handleUpload}
          className="h-8 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer"
        >
          {uploading
            ? `Uploading (${uploadProgress?.percent ?? 0}%)...`
            : "Upload & Generate SRT"}
        </button>

        {uploading && uploadProgress && (
          <div className="rounded-xl bg-black/30 border border-white/[0.07] p-3 space-y-1.5">
            <div className="flex justify-between text-[11px] text-zinc-300 gap-2">
              <span className="truncate">
                Uploading ({formatBytes(uploadProgress.loaded)} / {formatBytes(uploadProgress.total)})
              </span>
              <span className="shrink-0 font-mono">{uploadProgress.percent}%</span>
            </div>
            <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
              <div
                className="h-full bg-sky-400 transition-all duration-150"
                style={{ width: `${Math.max(2, uploadProgress.percent)}%` }}
              />
            </div>
          </div>
        )}

        <div className="border-t border-white/[0.06] pt-3 space-y-2">
          <div className="flex items-center justify-between">
            <label className="block text-[11px] text-zinc-400">Previously Uploaded</label>
            <button
              type="button"
              disabled={!connected}
              onClick={refreshUploads}
              title="Refresh uploaded files"
              className="text-zinc-500 hover:text-zinc-200 disabled:opacity-40 cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" />
            </button>
          </div>
          {uploads.length === 0 ? (
            <p className="text-[11px] text-zinc-500">No uploaded files cached yet.</p>
          ) : (
            <div className="flex gap-1.5">
              <select
                value={selectedUploadId}
                onChange={(e) => setSelectedUploadId(e.target.value)}
                className="flex-1 min-w-0 h-8 px-2 rounded-lg bg-black/35 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none focus:border-emerald-500/50"
              >
                {uploads.map((u) => (
                  <option key={u.upload_id} value={u.upload_id} className="bg-[#141821]">
                    {u.filename} ({formatBytes(u.size_bytes)})
                  </option>
                ))}
              </select>
              <button
                type="button"
                disabled={!connected || !selectedUploadId || isProcessing}
                onClick={handleTranscribeExistingUpload}
                className="h-8 px-2.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs text-zinc-200 disabled:opacity-40 cursor-pointer shrink-0"
              >
                Run
              </button>
            </div>
          )}
        </div>

        <div className="border-t border-white/[0.06] pt-3 space-y-2">
          <label className="block text-[11px] text-zinc-400">Or Server-Local Path</label>
          <div className="flex gap-1.5">
            <input
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              placeholder="/Users/.../video.mp4"
              className="flex-1 h-8 px-2.5 rounded-lg bg-black/35 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50"
            />
            <button
              type="button"
              disabled={!connected || !localPath.trim()}
              onClick={handleLocalPath}
              className="h-8 px-3 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs text-zinc-200 disabled:opacity-40 cursor-pointer"
            >
              Run
            </button>
          </div>
        </div>

        {isProcessing && activeJob && (
          <div className="mt-auto rounded-xl bg-black/30 border border-white/[0.07] p-3 space-y-1.5">
            <div className="flex justify-between text-[11px] text-zinc-300 gap-2">
              <span className="truncate">{activeJob.message || "Processing..."}</span>
              <span className="shrink-0">{Math.round((activeJob.progress ?? 0) * 100)}%</span>
            </div>
            <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
              <div
                className="h-full bg-emerald-400 transition-all duration-300"
                style={{ width: `${Math.max(4, Math.round((activeJob.progress ?? 0) * 100))}%` }}
              />
            </div>
          </div>
        )}
      </section>

      {/* Right Output Card */}
      <section className="rounded-2xl bg-white/[0.02] border border-white/[0.07] p-4 flex flex-col min-h-0">
        <div className="flex items-center justify-between gap-2 pb-3 border-b border-white/[0.07]">
          <div className="flex items-center gap-2">
            <select
              value={activeJob?.job_id ?? ""}
              onChange={(e) => {
                const id = e.target.value;
                if (id) serverApi.getSrtJob(serverUrl, id).then(setActiveJob).catch(() => {});
              }}
              className="h-7 px-2.5 rounded-lg bg-white/[0.04] border border-white/[0.08] text-xs text-zinc-200 focus:outline-none max-w-[260px]"
            >
              {jobs.length === 0 && <option value="">No SRT jobs yet</option>}
              {jobs.map((j) => (
                <option key={j.job_id} value={j.job_id} className="bg-[#141821]">
                  {j.source_name} ({j.status})
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            {activeJob && (activeJob.can_retranscribe ?? activeJob.can_extract_frames) && (
              <button
                type="button"
                disabled={isProcessing || uploading}
                onClick={handleRetranscribeActive}
                title="Re-transcribe original media with the currently selected Whisper model"
                className="h-7 px-2.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Re-transcribe</span>
              </button>
            )}
            <button
              type="button"
              disabled={!activeJob?.srt_text}
              onClick={() => setTranslateOpen((v) => !v)}
              className="h-7 px-2.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
            >
              <Languages className="w-3.5 h-3.5" />
              <span>Translate</span>
            </button>
            <button
              type="button"
              disabled={!activeJob?.srt_text}
              onClick={() => {
                if (!activeJob?.srt_text) return;
                navigator.clipboard.writeText(activeJob.srt_text);
                onToast("SRT copied");
              }}
              className="h-7 px-2.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1 disabled:opacity-40 cursor-pointer"
            >
              <Copy className="w-3.5 h-3.5" />
            </button>
            {activeJob?.status === "done" && (
              <button
                type="button"
                onClick={() =>
                  desktopCommands
                    .downloadExport(
                      serverApi.downloadSrtUrl(serverUrl, activeJob.job_id),
                      `${activeJob.source_name || "subtitles"}.srt`
                    )
                    .then((saved) => onToast(`Saved ${saved.filename} to Downloads`))
                    .catch((e) => onToast(e instanceof Error ? e.message : "Download failed"))
                }
                className="h-7 px-2.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/35 text-emerald-200 text-xs flex items-center gap-1 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>.srt</span>
              </button>
            )}
          </div>
        </div>

        {translateOpen && activeJob && (() => {
          const activeProfile = llmStatus?.profile;
          const canVision = activeProfile?.supports_vision ?? true;
          const canBg = activeProfile?.supports_background_context ?? true;
          const canGlossary = activeProfile?.supports_glossary ?? true;
          const canSummarize = activeProfile?.supports_summarization ?? true;
          return (
          <div className="my-3 rounded-xl bg-black/30 border border-white/[0.08] p-3 space-y-2.5">
            <div className="grid grid-cols-3 gap-2">
              <input
                value={targetLang}
                onChange={(e) => setTargetLang(e.target.value)}
                placeholder="Target language (e.g. Spanish, Japanese)"
                className="h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none"
              />
              <input
                value={glossary}
                onChange={(e) => setGlossary(e.target.value)}
                disabled={!canGlossary}
                placeholder={
                  canGlossary
                    ? "Glossary (e.g. TurboSlice = TurboSlice)"
                    : "Glossary unsupported by profile"
                }
                className="h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 disabled:opacity-45 focus:outline-none"
              />
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value)}
                className="h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none"
              >
                <option value="" className="bg-[#141821]">
                  Profile default ({activeProfile?.translate_strategy || "scene_grounded"})
                </option>
                {canSummarize && (
                  <option value="scene_grounded" className="bg-[#141821]">
                    Scene-grounded (Call A + B)
                  </option>
                )}
                <option value="xml_batch" className="bg-[#141821]">
                  XML tag batch (&lt;sN&gt;)
                </option>
                <option value="pipe_batch" className="bg-[#141821]">
                  Pipe batch (|||)
                </option>
                <option value="per_cue" className="bg-[#141821]">
                  Direct per cue
                </option>
              </select>
            </div>
            {canBg && (
              <input
                value={backgroundContext}
                onChange={(e) => setBackgroundContext(e.target.value)}
                placeholder='Optional background / tone (e.g. casual tech talk; "smoke test" means software check)'
                className="w-full h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none"
              />
            )}
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-4 text-xs text-zinc-300">
                <label
                  className={`flex items-center gap-1.5 ${
                    canVision ? "cursor-pointer" : "opacity-45 cursor-not-allowed"
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={canVision && useVisuals}
                    disabled={!canVision}
                    onChange={(e) => setUseVisuals(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  <span>{canVision ? "Scene keyframes" : "Scene keyframes (text-only)"}</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={bilingual}
                    onChange={(e) => setBilingual(e.target.checked)}
                    className="accent-emerald-500"
                  />
                  <span>Bilingual</span>
                </label>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={isTranslating}
                  onClick={handleTranslate}
                  className="h-7 px-3 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer"
                >
                  {isTranslating
                    ? `Translating (${Math.round((transJob?.progress ?? 0) * 100)}%)...`
                    : "Start Translation"}
                </button>
                {isTranslating && transJob && (
                  <button
                    type="button"
                    onClick={() =>
                      serverApi
                        .cancelLlmJob(serverUrl, transJob.job_id)
                        .then(setTransJob)
                        .catch(() => {})
                    }
                    className="h-7 px-2.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/35 text-rose-200 text-xs cursor-pointer"
                  >
                    Cancel
                  </button>
                )}
              </div>
            </div>
            {translatedSrt && (
              <div className="space-y-1.5">
                <div className="flex justify-between items-center text-[11px] text-zinc-400">
                  <span>Translated Output</span>
                  {transId && (
                    <button
                      type="button"
                      onClick={() =>
                        desktopCommands
                          .downloadExport(
                            serverApi.downloadTranslatedSrtUrl(serverUrl, activeJob.job_id, transId),
                            `translated_${activeJob.source_name || "subtitles"}.srt`
                          )
                          .then((saved) => onToast(`Saved ${saved.filename} to Downloads`))
                          .catch((e) => onToast(e instanceof Error ? e.message : "Download failed"))
                      }
                      className="text-emerald-300 hover:underline cursor-pointer"
                    >
                      Download translated .srt
                    </button>
                  )}
                </div>
                <textarea
                  readOnly
                  value={translatedSrt}
                  rows={6}
                  className="w-full rounded-lg bg-black/40 border border-white/[0.06] p-2.5 text-xs font-mono text-zinc-200 focus:outline-none"
                />
              </div>
            )}
          </div>
          );
        })()}

        <textarea
          readOnly
          value={activeJob?.srt_text || ""}
          placeholder="Generated .srt subtitles will appear here..."
          className="flex-1 mt-3 w-full rounded-xl bg-black/25 border border-white/[0.06] p-3 text-xs font-mono text-zinc-200 leading-relaxed resize-none focus:outline-none"
        />
      </section>
    </div>
  );
}
