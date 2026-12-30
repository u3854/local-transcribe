import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Columns2,
  Copy,
  Download,
  FileText,
  Languages,
  Loader2,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { desktopCommands, formatBytes, serverApi } from "../../shared/api";
import type {
  LlmHealthStatus,
  LlmJobStatus,
  SrtJob,
  SrtTranslationRecord,
  TranslateStrategy,
  UploadedMediaItem,
  UploadProgress,
} from "../../shared/types";
import HelpTooltip from "./HelpTooltip";

interface SrtViewProps {
  serverUrl: string;
  connected: boolean;
  onToast: (msg: string) => void;
}

const STRATEGY_META: Record<
  TranslateStrategy,
  { label: string; shortLabel: string; description: string }
> = {
  scene_grounded: {
    label: "Scene-grounded (2-step)",
    shortLabel: "Scene-grounded",
    description:
      "Step 1 drafts a short summary of each batch (with video keyframes if supported). Step 2 translates using that context. Best consistency; slower.",
  },
  xml_batch: {
    label: "XML tag batch (<sN>)",
    shortLabel: "XML batch",
    description:
      "Translates a batch of lines wrapped in <s1>…</s1> tags in a single call with optional background info, glossary, and prior lines. ~1.5× faster; great for MT models like Hy-MT3.",
  },
  pipe_batch: {
    label: "Pipe batch (|||)",
    shortLabel: "Pipe batch",
    description:
      "Translates numbered '1 ||| text' lines in one batch. Compact fallback when a model drops or corrupts XML tags.",
  },
  per_cue: {
    label: "Direct per cue (1-by-1)",
    shortLabel: "Per cue",
    description:
      "Translates one subtitle line at a time with minimal framing. Slowest, but safest for strict translation models that break formatting in batches.",
  },
};

function stripFileExtension(name: string): string {
  const cleaned = name.trim();
  if (!cleaned) return "subtitles";
  const lastSlash = Math.max(cleaned.lastIndexOf("/"), cleaned.lastIndexOf("\\"));
  const base = lastSlash >= 0 ? cleaned.slice(lastSlash + 1) : cleaned;
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

function slugifyLanguage(lang: string): string {
  return (
    lang
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+|_+$/g, "") || "translated"
  );
}

/**
 * Build a consistent `.srt` filename with the translation language as a postfix
 * (e.g. `lecture.mp4` -> `lecture.srt`, `lecture.mp4` + `"Spanish"` -> `lecture.spanish.srt`).
 */
function buildSrtFilename(sourceName?: string | null, targetLanguage?: string | null): string {
  const stem = stripFileExtension(sourceName || "subtitles");
  if (!targetLanguage || !targetLanguage.trim()) {
    return `${stem}.srt`;
  }
  return `${stem}.${slugifyLanguage(targetLanguage)}.srt`;
}

function formatShortTimestamp(iso?: string): string {
  if (!iso) return "";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso.replace("T", " ").slice(0, 16);
  return dt.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatDuration(sec?: number): string {
  if (!sec || !Number.isFinite(sec) || sec <= 0) return "";
  const total = Math.round(sec);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${m}:${String(s).padStart(2, "0")}`;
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
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);

  const dragDepthRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const jobSelectReqRef = useRef(0);
  const activeJobIdRef = useRef<string | null>(null);
  const jobsRef = useRef<SrtJob[]>([]);

  // Translation configuration state
  const [translateOpen, setTranslateOpen] = useState(false);
  const [llmStatus, setLlmStatus] = useState<LlmHealthStatus | null>(null);
  const [targetLang, setTargetLang] = useState("");
  const [glossary, setGlossary] = useState("");
  const [backgroundContext, setBackgroundContext] = useState("");
  const [strategy, setStrategy] = useState<"" | TranslateStrategy>("");
  const [useVisuals, setUseVisuals] = useState(true);
  const [bilingual, setBilingual] = useState(false);

  // Per-SRT-job translation records & active LLM jobs
  const [translations, setTranslations] = useState<SrtTranslationRecord[]>([]);
  const [selectedTransId, setSelectedTransId] = useState("");
  const [translationsLoading, setTranslationsLoading] = useState(false);
  const [translationsError, setTranslationsError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"split" | "source" | "translated">("split");
  const [transJobsByJobId, setTransJobsByJobId] = useState<Record<string, LlmJobStatus>>({});

  useEffect(() => {
    activeJobIdRef.current = activeJob?.job_id ?? null;
  }, [activeJob?.job_id]);

  useEffect(() => {
    jobsRef.current = jobs;
  }, [jobs]);

  const activeJobId = activeJob?.job_id ?? null;
  const activeJobStatus = activeJob?.status ?? null;

  const selectedTranslation = useMemo(() => {
    if (!activeJobId || translations.length === 0) return null;
    const found = translations.find(
      (t) => t.trans_id === selectedTransId && t.job_id === activeJobId
    );
    return found ?? (translations[0]?.job_id === activeJobId ? translations[0] : null);
  }, [activeJobId, translations, selectedTransId]);

  const activeTransJob = activeJobId ? transJobsByJobId[activeJobId] ?? null : null;
  const isTranslating =
    activeTransJob?.status === "queued" || activeTransJob?.status === "running";

  const activeProfile = llmStatus?.profile;
  const canVision = activeProfile?.supports_vision ?? true;
  const canBg = activeProfile?.supports_background_context ?? true;
  const canGlossary = activeProfile?.supports_glossary ?? true;
  const canSummarize = activeProfile?.supports_summarization ?? true;
  const profileDefaultStrategy: TranslateStrategy =
    activeProfile?.translate_strategy ?? "scene_grounded";
  const effectiveStrategy: TranslateStrategy = strategy || profileDefaultStrategy;

  // Reset per-server state if server URL changes or disconnects
  useEffect(() => {
    if (!connected) {
      setLlmStatus(null);
      return;
    }
    refreshJobs(true);
    refreshUploads();
    serverApi.getLlmStatus(serverUrl).then(setLlmStatus).catch(() => {});
  }, [connected, serverUrl]);

  // Refresh LLM status whenever translation panel opens
  useEffect(() => {
    if (!connected || !translateOpen) return;
    serverApi.getLlmStatus(serverUrl).then(setLlmStatus).catch(() => {});
  }, [connected, translateOpen, serverUrl]);

  // Load saved translations associated with the currently selected SRT job.
  // Always clears previous job's translations immediately when switching jobs.
  useEffect(() => {
    setTranslations([]);
    setSelectedTransId("");
    setTranslationsError(null);

    if (!connected || !activeJobId || activeJobStatus !== "done") {
      setTranslationsLoading(false);
      return;
    }

    let cancelled = false;
    setTranslationsLoading(true);

    serverApi
      .listSrtTranslations(serverUrl, activeJobId)
      .then((res) => {
        if (cancelled) return;
        const items = Array.isArray(res.translations) ? res.translations : [];
        setTranslations(items);
        setSelectedTransId(items[0]?.trans_id ?? "");
      })
      .catch((err) => {
        if (cancelled) return;
        setTranslations([]);
        setSelectedTransId("");
        setTranslationsError(
          err instanceof Error ? err.message : "Failed loading saved translations"
        );
      })
      .finally(() => {
        if (!cancelled) setTranslationsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [connected, serverUrl, activeJobId, activeJobStatus]);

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

  function refreshJobs(autoSelectFirst = false) {
    serverApi
      .listSrtJobs(serverUrl)
      .then((res) => {
        setJobs(res.jobs);
        if (autoSelectFirst && res.jobs.length > 0 && !activeJobIdRef.current) {
          selectJob(res.jobs[0].job_id);
        }
      })
      .catch(() => {});
  }

  function selectJob(jobId: string) {
    if (!jobId) {
      setActiveJob(null);
      return;
    }
    const reqId = ++jobSelectReqRef.current;
    // Immediately clear prior job's translations so they never flash while loading the next SRT
    if (jobId !== activeJobIdRef.current) {
      setTranslations([]);
      setSelectedTransId("");
      setTranslationsError(null);
    }
    serverApi
      .getSrtJob(serverUrl, jobId)
      .then((job) => {
        if (jobSelectReqRef.current !== reqId) return;
        setActiveJob(job);
      })
      .catch((err) => {
        if (jobSelectReqRef.current !== reqId) return;
        onToast(err instanceof Error ? err.message : "Failed loading SRT job");
      });
  }

  function reloadTranslationsForJob(jobId: string, preferredTransId?: string | null) {
    if (activeJobIdRef.current !== jobId) return;
    setTranslationsLoading(true);
    setTranslationsError(null);
    serverApi
      .listSrtTranslations(serverUrl, jobId)
      .then((res) => {
        if (activeJobIdRef.current !== jobId) return;
        const items = Array.isArray(res.translations) ? res.translations : [];
        setTranslations(items);
        if (preferredTransId && items.some((t) => t.trans_id === preferredTransId)) {
          setSelectedTransId(preferredTransId);
        } else {
          setSelectedTransId(items[0]?.trans_id ?? "");
        }
      })
      .catch(() => {
        if (activeJobIdRef.current !== jobId) return;
        setTranslationsError("Failed refreshing saved translations");
      })
      .finally(() => {
        if (activeJobIdRef.current === jobId) setTranslationsLoading(false);
      });
  }

  // Poll active SRT transcription job
  useEffect(() => {
    if (!activeJob || activeJob.status === "done" || activeJob.status === "error") return;
    const targetId = activeJob.job_id;
    const timer = setInterval(async () => {
      try {
        const next = await serverApi.getSrtJob(serverUrl, targetId);
        if (activeJobIdRef.current === targetId) {
          setActiveJob(next);
        }
        setJobs((prev) =>
          prev.map((j) => (j.job_id === targetId ? { ...j, status: next.status, progress: next.progress } : j))
        );
        if (next.status === "done") {
          onToast(`SRT ready: ${stripFileExtension(next.source_name)}.srt`);
          refreshJobs(false);
        } else if (next.status === "error") {
          onToast(next.error || "SRT generation failed");
          refreshJobs(false);
        }
      } catch {
        // ignore transient poll error
      }
    }, 900);
    return () => clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status, serverUrl]);

  // Poll all active translation LLM jobs, strictly keyed by SRT job_id
  const activeTransJobKeys = useMemo(
    () =>
      Object.entries(transJobsByJobId)
        .filter(([, j]) => j.status === "queued" || j.status === "running")
        .map(([srtJobId, j]) => `${srtJobId}:${j.job_id}`)
        .sort()
        .join("|"),
    [transJobsByJobId]
  );

  useEffect(() => {
    if (!activeTransJobKeys) return;
    const pairs = activeTransJobKeys.split("|").map((entry) => {
      const idx = entry.indexOf(":");
      return { srtJobId: entry.slice(0, idx), llmJobId: entry.slice(idx + 1) };
    });

    const timer = setInterval(async () => {
      for (const { srtJobId, llmJobId } of pairs) {
        try {
          const next = await serverApi.getLlmJob(serverUrl, llmJobId);
          setTransJobsByJobId((prev) => {
            if (prev[srtJobId]?.job_id !== llmJobId) return prev;
            return { ...prev, [srtJobId]: next };
          });

          const srcName = jobsRef.current.find((j) => j.job_id === srtJobId)?.source_name;
          const shortLabel = srcName ? stripFileExtension(srcName) : srtJobId;

          if (next.status === "done") {
            onToast(`Translation ready for ${shortLabel}`);
            if (activeJobIdRef.current === srtJobId) {
              reloadTranslationsForJob(srtJobId, next.result_id);
            }
          } else if (next.status === "cancelled") {
            onToast(`Translation cancelled for ${shortLabel}`);
          } else if (next.status === "error") {
            onToast(next.error || `Translation failed for ${shortLabel}`);
          }
        } catch {
          // ignore transient poll error
        }
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [activeTransJobKeys, serverUrl]);

  function acceptDroppedFile(file: File | null | undefined) {
    if (!file) return;
    setSelectedFile(file);
  }

  function clearSelectedFile() {
    setSelectedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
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
      clearSelectedFile();
      refreshUploads();
      refreshJobs(false);
      selectJob(res.job_id);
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
      refreshJobs(false);
      selectJob(res.job_id);
      onToast("Transcribing cached media...");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting transcription");
    }
  }

  async function handleRetranscribeActive() {
    if (!activeJob) return;
    try {
      const res = await serverApi.retranscribeSrtJob(serverUrl, activeJob.job_id, language);
      refreshJobs(false);
      selectJob(res.job_id);
      onToast("Re-transcribing with active Whisper model...");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting re-transcription");
    }
  }

  async function handleLocalPath() {
    if (!localPath.trim()) return;
    try {
      const res = await serverApi.localSrtPath(serverUrl, localPath.trim(), language);
      refreshJobs(false);
      selectJob(res.job_id);
      onToast("Started local file transcription");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting local SRT job");
    }
  }

  async function handleTranslate() {
    if (!activeJob) return;
    if (!targetLang.trim()) {
      onToast("Enter a target language first");
      return;
    }
    const targetJobId = activeJob.job_id;
    try {
      const created = await serverApi.startSrtTranslate(serverUrl, targetJobId, {
        target_language: targetLang.trim(),
        glossary: canGlossary ? glossary.trim() : "",
        background_context: canBg ? backgroundContext.trim() : "",
        ...(strategy ? { strategy } : {}),
        include_visuals: canVision ? useVisuals : false,
        bilingual,
      });
      setTransJobsByJobId((prev) => ({ ...prev, [targetJobId]: created }));
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed starting translation");
    }
  }

  async function handleCancelTranslation() {
    if (!activeJob || !activeTransJob) return;
    const srtJobId = activeJob.job_id;
    try {
      const updated = await serverApi.cancelLlmJob(serverUrl, activeTransJob.job_id);
      setTransJobsByJobId((prev) => ({ ...prev, [srtJobId]: updated }));
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed cancelling translation");
    }
  }

  const isProcessing =
    activeJob !== null && activeJob.status !== "done" && activeJob.status !== "error";
  const selectedUpload = uploads.find((u) => u.upload_id === selectedUploadId) ?? null;

  const profileCapabilityChips = useMemo(() => {
    if (!activeProfile) return [];
    return [
      {
        label: activeProfile.supports_vision ? "Vision" : "Text-only",
        active: activeProfile.supports_vision,
      },
      {
        label: activeProfile.supports_summarization ? "Scene brief" : "Direct MT",
        active: activeProfile.supports_summarization,
      },
      { label: "Glossary", active: activeProfile.supports_glossary },
      { label: "Context", active: activeProfile.supports_background_context },
      {
        label: activeProfile.supports_notes ? "Notes" : "Translate only",
        active: activeProfile.supports_notes,
      },
    ];
  }, [activeProfile]);

  const sourceFilename = buildSrtFilename(activeJob?.source_name);
  const translatedFilename = selectedTranslation
    ? buildSrtFilename(activeJob?.source_name, selectedTranslation.target_language)
    : "";

  return (
    <div className="flex-1 min-h-0 min-w-0 overflow-y-auto overflow-x-hidden p-3 sm:p-4 lg:p-5">
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(260px,315px)_minmax(0,1fr)] gap-3 sm:gap-4 lg:gap-5 lg:h-full lg:min-h-0">
        {/* Left Input Card */}
        <section className="min-w-0 rounded-2xl bg-white/[0.02] border border-white/[0.07] p-3.5 sm:p-4 flex flex-col gap-3.5 overflow-hidden lg:overflow-y-auto">
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <h2 className="text-sm font-medium text-zinc-100 truncate">Video / Audio → SRT</h2>
              <HelpTooltip
                title="Video & Audio Transcription"
                side="bottom"
                content={
                  <>
                    <p>
                      Generate timestamped SubRip (<code>.srt</code>) subtitles using the active
                      Whisper model on your Mac server.
                    </p>
                    <p className="text-zinc-400">
                      Video keyframes are extracted lazily only when you translate with{" "}
                      <strong className="text-zinc-200">Scene keyframes</strong> enabled.
                    </p>
                  </>
                }
              />
            </div>
            <p className="text-xs text-zinc-400 mt-1 leading-relaxed">
              Upload media, re-run a cached upload, or point to a file on the server.
            </p>
          </div>

          <div className="min-w-0">
            <label
              htmlFor="srt-language-input"
              className="flex items-center gap-1.5 text-[11px] text-zinc-400 mb-1"
            >
              <span>Spoken Language (optional)</span>
              <HelpTooltip
                title="Spoken Language Hint"
                content={
                  <p>
                    Force Whisper to decode a specific language code (e.g. <code>en</code>,{" "}
                    <code>es</code>, <code>ja</code>, <code>hi</code>) to reduce hallucinated text
                    during noisy or quiet segments. Leave blank to auto-detect.
                  </p>
                }
              />
            </label>
            <input
              id="srt-language-input"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              placeholder="Auto-detect (or en, es, ja, hi)"
              className="w-full min-w-0 h-8 px-2.5 rounded-lg bg-black/35 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50"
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
            title={selectedFile ? selectedFile.name : "Drop video or audio file here"}
            className={[
              "relative w-full min-w-0 overflow-hidden rounded-xl border border-dashed p-3.5 text-center cursor-pointer transition-colors",
              isDragging
                ? "border-emerald-400 bg-emerald-500/15"
                : "border-white/15 hover:border-emerald-500/45 bg-black/20",
            ].join(" ")}
          >
            <input
              ref={fileInputRef}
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
                  clearSelectedFile();
                }}
                title="Clear selection"
                className="absolute top-1.5 right-1.5 p-1 rounded-md text-zinc-400 hover:text-zinc-100 hover:bg-white/10 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
            <Upload
              className={`w-5 h-5 mx-auto mb-1.5 ${isDragging ? "text-emerald-300" : "text-zinc-400"}`}
            />
            <div className="w-full min-w-0 text-xs text-zinc-200 truncate px-4">
              {isDragging
                ? "Drop video or audio file here"
                : selectedFile
                  ? selectedFile.name
                  : "Drop media here or click to browse"}
            </div>
            {selectedFile ? (
              <div className="text-[11px] text-zinc-400 mt-0.5 tabular-nums">
                {formatBytes(selectedFile.size)}
              </div>
            ) : (
              <div className="text-[10px] text-zinc-500 mt-0.5">
                MP4, MKV, MOV, MP3, WAV, M4A…
              </div>
            )}
          </label>

          <button
            type="button"
            disabled={!connected || !selectedFile || uploading}
            onClick={handleUpload}
            className="h-8 w-full rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer transition-colors"
          >
            {uploading
              ? `Uploading (${uploadProgress?.percent ?? 0}%)...`
              : "Upload & Generate SRT"}
          </button>

          {uploading && uploadProgress && (
            <div className="rounded-xl bg-black/30 border border-white/[0.07] p-2.5 space-y-1.5 min-w-0">
              <div className="flex justify-between text-[11px] text-zinc-300 gap-2 min-w-0">
                <span className="truncate">
                  {formatBytes(uploadProgress.loaded)} / {formatBytes(uploadProgress.total)}
                </span>
                <span className="shrink-0 font-mono tabular-nums">{uploadProgress.percent}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
                <div
                  className="h-full bg-sky-400 transition-all duration-150"
                  style={{ width: `${Math.max(2, uploadProgress.percent)}%` }}
                />
              </div>
            </div>
          )}

          {/* Cached Uploads */}
          <div className="border-t border-white/[0.06] pt-3 space-y-2 min-w-0">
            <div className="flex items-center justify-between gap-2 min-w-0">
              <label
                htmlFor="srt-cached-upload"
                className="flex items-center gap-1.5 text-[11px] text-zinc-400 min-w-0"
              >
                <span className="truncate">Previously Uploaded</span>
                <HelpTooltip
                  title="Cached Media Uploads"
                  content={
                    <p>
                      Media files already stored in the server&apos;s upload cache. Pick one and
                      click <strong className="text-zinc-200">Run</strong> to generate a new SRT
                      (for example after switching Whisper models or language hints) without
                      re-uploading.
                    </p>
                  }
                />
              </label>
              <button
                type="button"
                disabled={!connected}
                onClick={refreshUploads}
                title="Refresh uploaded files list"
                className="text-zinc-500 hover:text-zinc-200 disabled:opacity-40 cursor-pointer shrink-0 p-0.5"
              >
                <RefreshCw className="w-3 h-3" />
              </button>
            </div>
            {uploads.length === 0 ? (
              <p className="text-[11px] text-zinc-500">No uploaded files cached yet.</p>
            ) : (
              <div className="flex gap-1.5 min-w-0">
                <select
                  id="srt-cached-upload"
                  value={selectedUploadId}
                  title={
                    selectedUpload
                      ? `${selectedUpload.filename} (${formatBytes(selectedUpload.size_bytes)})`
                      : undefined
                  }
                  onChange={(e) => setSelectedUploadId(e.target.value)}
                  className="flex-1 min-w-0 h-8 px-2 rounded-lg bg-black/35 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none focus:border-emerald-500/50 truncate"
                >
                  {uploads.map((u) => (
                    <option
                      key={u.upload_id}
                      value={u.upload_id}
                      title={`${u.filename} (${formatBytes(u.size_bytes)})`}
                      className="bg-[#141821]"
                    >
                      {u.filename} ({formatBytes(u.size_bytes)})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={!connected || !selectedUploadId || isProcessing}
                  onClick={handleTranscribeExistingUpload}
                  title="Run Whisper on selected cached file"
                  className="h-8 px-2.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs text-zinc-200 disabled:opacity-40 cursor-pointer shrink-0"
                >
                  Run
                </button>
              </div>
            )}
          </div>

          {/* Server-Local Path */}
          <div className="border-t border-white/[0.06] pt-3 space-y-2 min-w-0">
            <label
              htmlFor="srt-local-path"
              className="flex items-center gap-1.5 text-[11px] text-zinc-400"
            >
              <span className="truncate">Or Server-Local Path</span>
              <HelpTooltip
                title="Direct Server Path"
                content={
                  <p>
                    Transcribe a file already sitting on the inference server&apos;s disk to skip
                    upload time and size limits (useful for large 4K recordings over Wi-Fi).
                  </p>
                }
              />
            </label>
            <div className="flex gap-1.5 min-w-0">
              <input
                id="srt-local-path"
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && connected && localPath.trim()) handleLocalPath();
                }}
                placeholder="/Users/.../video.mp4"
                className="flex-1 min-w-0 h-8 px-2.5 rounded-lg bg-black/35 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 font-mono focus:outline-none focus:border-emerald-500/50"
              />
              <button
                type="button"
                disabled={!connected || !localPath.trim()}
                onClick={handleLocalPath}
                className="h-8 px-2.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs text-zinc-200 disabled:opacity-40 cursor-pointer shrink-0"
              >
                Run
              </button>
            </div>
          </div>

          {/* Active SRT transcription progress */}
          {isProcessing && activeJob && (
            <div className="mt-auto rounded-xl bg-black/30 border border-white/[0.07] p-3 space-y-1.5 min-w-0">
              <div className="flex items-center justify-between text-[11px] text-zinc-300 gap-2 min-w-0">
                <span className="flex items-center gap-1.5 min-w-0">
                  <Loader2 className="w-3 h-3 animate-spin text-emerald-400 shrink-0" />
                  <span className="truncate">{activeJob.message || "Processing..."}</span>
                </span>
                <span className="shrink-0 font-mono tabular-nums">
                  {Math.round((activeJob.progress ?? 0) * 100)}%
                </span>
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
        <section className="min-w-0 min-h-[440px] lg:min-h-0 rounded-2xl bg-white/[0.02] border border-white/[0.07] p-3.5 sm:p-4 flex flex-col overflow-x-hidden overflow-y-auto">
          {/* Header Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/[0.07] min-w-0 shrink-0">
            <div className="flex items-center gap-2 min-w-0 flex-1 basis-[200px]">
              <select
                value={activeJob?.job_id ?? ""}
                title={
                  activeJob
                    ? `${activeJob.source_name} (${activeJob.status})`
                    : "Select an SRT job"
                }
                onChange={(e) => selectJob(e.target.value)}
                className="flex-1 min-w-0 max-w-[340px] h-7 px-2.5 rounded-lg bg-white/[0.04] border border-white/[0.08] text-xs text-zinc-200 focus:outline-none focus:border-emerald-500/40 truncate"
              >
                {jobs.length === 0 && (
                  <option value="" className="bg-[#141821]">
                    No SRT jobs yet
                  </option>
                )}
                {jobs.map((j) => (
                  <option
                    key={j.job_id}
                    value={j.job_id}
                    title={j.source_name}
                    className="bg-[#141821]"
                  >
                    {j.source_name} ({j.status})
                  </option>
                ))}
              </select>
              <HelpTooltip
                title="SRT Job Switcher"
                side="bottom"
                content={
                  <p>
                    Switch between transcribed videos/audio files. Each SRT job stores its own
                    translations separately—switching jobs automatically loads that job&apos;s
                    associated translation or clears the view if none exists.
                  </p>
                }
              />
              {activeJob?.duration_sec ? (
                <span className="hidden sm:inline-block text-[10px] font-mono text-zinc-500 shrink-0 tabular-nums">
                  {formatDuration(activeJob.duration_sec)}
                </span>
              ) : null}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 shrink-0">
              {activeJob && (activeJob.can_retranscribe ?? activeJob.can_extract_frames) && (
                <button
                  type="button"
                  disabled={isProcessing || uploading}
                  onClick={handleRetranscribeActive}
                  title="Re-transcribe original media using the currently selected Whisper model and language hint"
                  className="h-7 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1.5 disabled:opacity-40 cursor-pointer whitespace-nowrap"
                >
                  <RotateCcw className="w-3.5 h-3.5 shrink-0" />
                  <span className="hidden sm:inline">Re-transcribe</span>
                </button>
              )}

              <button
                type="button"
                disabled={!activeJob?.srt_text}
                onClick={() => setTranslateOpen((v) => !v)}
                className={[
                  "h-7 px-2.5 rounded-lg border text-xs flex items-center gap-1.5 disabled:opacity-40 cursor-pointer whitespace-nowrap transition-colors",
                  translateOpen
                    ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-200"
                    : "bg-white/[0.05] hover:bg-white/[0.1] border-white/[0.08] text-zinc-200",
                ].join(" ")}
              >
                <Languages className="w-3.5 h-3.5 shrink-0" />
                <span>Translate</span>
                {translations.length > 0 && (
                  <span className="px-1.5 py-px rounded-full bg-emerald-500/20 text-emerald-300 text-[10px] font-mono tabular-nums">
                    {translations.length}
                  </span>
                )}
                {isTranslating && (
                  <Loader2 className="w-3 h-3 animate-spin text-emerald-300 shrink-0" />
                )}
              </button>

              <button
                type="button"
                disabled={!activeJob?.srt_text}
                title="Copy original SRT to clipboard"
                onClick={() => {
                  if (!activeJob?.srt_text) return;
                  navigator.clipboard.writeText(activeJob.srt_text);
                  onToast("Original SRT copied");
                }}
                className="h-7 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1 disabled:opacity-40 cursor-pointer"
              >
                <Copy className="w-3.5 h-3.5" />
              </button>

              {activeJob?.status === "done" && (
                <button
                  type="button"
                  title={`Download ${sourceFilename}`}
                  onClick={() =>
                    desktopCommands
                      .downloadExport(
                        serverApi.downloadSrtUrl(serverUrl, activeJob.job_id),
                        sourceFilename
                      )
                      .then((saved) => onToast(`Saved ${saved.filename} to Downloads`))
                      .catch((e) => onToast(e instanceof Error ? e.message : "Download failed"))
                  }
                  className="h-7 px-2.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/35 text-emerald-200 text-xs flex items-center gap-1 cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5 shrink-0" />
                  <span>.srt</span>
                </button>
              )}
            </div>
          </div>

          {/* Transcription error banner */}
          {activeJob?.status === "error" && (
            <div className="mt-3 rounded-xl bg-rose-500/10 border border-rose-500/30 px-3 py-2 flex items-start gap-2 text-xs text-rose-200 min-w-0">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-rose-300" />
              <div className="min-w-0 [overflow-wrap:anywhere]">
                <span className="font-medium">Transcription failed: </span>
                {activeJob.error || activeJob.message || "Unknown error"}
              </div>
            </div>
          )}

          {/* Collapsible Translate Configuration Drawer */}
          {translateOpen && activeJob && (
            <div className="mt-3 rounded-xl bg-black/30 border border-white/[0.08] p-3 space-y-2.5 min-w-0 shrink-0">
              {/* Active Model Profile summary strip */}
              <div className="rounded-lg bg-white/[0.03] border border-white/[0.07] px-2.5 py-2 space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center justify-between gap-2 min-w-0">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <Sparkles className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                    <span className="text-[11px] text-zinc-400 shrink-0">Profile:</span>
                    <span className="text-xs font-medium text-zinc-100 truncate">
                      {activeProfile?.label || "Loading profile…"}
                    </span>
                    <HelpTooltip
                      title="Active Model Profile"
                      side="bottom"
                      maxWidth={300}
                      content={
                        <>
                          <p>
                            A <strong className="text-zinc-200">model profile</strong> configures
                            sampler parameters, prompt format, context limits, and the default
                            translation strategy for the connected LLM server.
                          </p>
                          <p className="text-zinc-400">
                            Switch profiles in <strong className="text-zinc-200">Settings → Local LLM</strong>{" "}
                            to match the model you loaded (e.g. Gemma 4 VLM vs. Hy-MT3).
                          </p>
                        </>
                      }
                    />
                  </div>
                  <span
                    className={[
                      "text-[10px] px-2 py-0.5 rounded-full border shrink-0",
                      llmStatus?.reachable
                        ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                        : "bg-amber-500/10 border-amber-500/30 text-amber-300",
                    ].join(" ")}
                  >
                    {llmStatus === null
                      ? "Checking LLM…"
                      : llmStatus.reachable
                        ? "LLM Ready"
                        : "LLM Offline"}
                  </span>
                </div>

                {activeProfile?.description && (
                  <p className="text-[11px] text-zinc-400 leading-snug">
                    {activeProfile.description}
                  </p>
                )}

                {profileCapabilityChips.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                    {profileCapabilityChips.map((chip) => (
                      <span
                        key={chip.label}
                        className={[
                          "text-[10px] px-1.5 py-0.5 rounded border whitespace-nowrap",
                          chip.active
                            ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-200"
                            : "bg-white/[0.02] border-white/[0.06] text-zinc-500",
                        ].join(" ")}
                      >
                        {chip.label}
                      </span>
                    ))}
                    {activeProfile?.context_tokens ? (
                      <span className="text-[10px] px-1.5 py-0.5 rounded border bg-white/[0.02] border-white/[0.06] text-zinc-400 font-mono tabular-nums">
                        ctx {activeProfile.context_tokens}
                      </span>
                    ) : null}
                  </div>
                )}
              </div>

              {/* Translation form fields */}
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2 min-w-0">
                <div className="min-w-0">
                  <label className="flex items-center gap-1 text-[10px] text-zinc-400 mb-1">
                    <span>Target Language</span>
                    <HelpTooltip
                      title="Target Language"
                      content={
                        <p>
                          Language to translate subtitles into (e.g. <code>Spanish</code>,{" "}
                          <code>Japanese</code>, <code>Hindi</code>, <code>French</code>). This is
                          also appended as a filename postfix on download (e.g.{" "}
                          <code>video.spanish.srt</code>).
                        </p>
                      }
                    />
                  </label>
                  <input
                    value={targetLang}
                    onChange={(e) => setTargetLang(e.target.value)}
                    placeholder="e.g. Spanish, Japanese"
                    className="w-full min-w-0 h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50"
                  />
                </div>

                <div className="min-w-0">
                  <label className="flex items-center gap-1 text-[10px] text-zinc-400 mb-1">
                    <span>Glossary (optional)</span>
                    <HelpTooltip
                      title="Terminology Glossary"
                      content={
                        <>
                          <p>
                            Keep product names, jargon, or recurring terms consistent across cues.
                          </p>
                          <p className="text-zinc-400">
                            Separate entries with <code>;</code> or newlines using{" "}
                            <code>Source = Target</code> (e.g.{" "}
                            <code>TurboSlice = TurboSlice; KV cache = caché KV</code>).
                          </p>
                        </>
                      }
                    />
                  </label>
                  <input
                    value={glossary}
                    onChange={(e) => setGlossary(e.target.value)}
                    disabled={!canGlossary}
                    placeholder={
                      canGlossary
                        ? "Term = Preferred term"
                        : "Unsupported by active profile"
                    }
                    className="w-full min-w-0 h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 disabled:opacity-45 focus:outline-none focus:border-emerald-500/50"
                  />
                </div>

                <div className="min-w-0 sm:col-span-2 xl:col-span-1">
                  <label className="flex items-center gap-1 text-[10px] text-zinc-400 mb-1">
                    <span>Translation Strategy</span>
                    <HelpTooltip
                      title="Translation Strategies"
                      maxWidth={310}
                      content={
                        <div className="space-y-1.5">
                          <div>
                            <strong className="text-zinc-100">Scene-grounded (2-step):</strong>{" "}
                            Summarizes scene topic (with keyframes if supported), then translates
                            each batch using that brief.
                          </div>
                          <div>
                            <strong className="text-zinc-100">XML tag batch (&lt;sN&gt;):</strong>{" "}
                            Single-pass batch translation with <code>&lt;s1&gt;…&lt;/s1&gt;</code>{" "}
                            tags. Fast and tuned for MT models like Hy-MT3.
                          </div>
                          <div>
                            <strong className="text-zinc-100">Pipe batch (|||):</strong> Compact{" "}
                            <code>1 ||| text</code> format if a model struggles with XML tags.
                          </div>
                          <div>
                            <strong className="text-zinc-100">Direct per cue:</strong> One line at
                            a time with minimal framing. Slowest, safest fallback.
                          </div>
                        </div>
                      }
                    />
                  </label>
                  <select
                    value={strategy}
                    onChange={(e) => setStrategy(e.target.value as "" | TranslateStrategy)}
                    className="w-full min-w-0 h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none focus:border-emerald-500/50 truncate"
                  >
                    <option value="" className="bg-[#141821]">
                      Profile default · {STRATEGY_META[profileDefaultStrategy].shortLabel}
                    </option>
                    {canSummarize && (
                      <option value="scene_grounded" className="bg-[#141821]">
                        {STRATEGY_META.scene_grounded.label}
                      </option>
                    )}
                    <option value="xml_batch" className="bg-[#141821]">
                      {STRATEGY_META.xml_batch.label}
                    </option>
                    <option value="pipe_batch" className="bg-[#141821]">
                      {STRATEGY_META.pipe_batch.label}
                    </option>
                    <option value="per_cue" className="bg-[#141821]">
                      {STRATEGY_META.per_cue.label}
                    </option>
                  </select>
                </div>
              </div>

              <p className="text-[11px] text-zinc-500 leading-snug">
                <span className="text-zinc-300 font-medium">
                  {STRATEGY_META[effectiveStrategy].shortLabel}:
                </span>{" "}
                {STRATEGY_META[effectiveStrategy].description}
              </p>

              {canBg && (
                <div className="min-w-0">
                  <label className="flex items-center gap-1 text-[10px] text-zinc-400 mb-1">
                    <span>Background / Tone Context (optional)</span>
                    <HelpTooltip
                      title="Background Information"
                      content={
                        <p>
                          Give the model domain or speaker tone hints so ambiguous idioms translate
                          naturally (e.g.{" "}
                          <em>
                            &ldquo;Casual tech talk; &lsquo;smoke test&rsquo; means software
                            check.&rdquo;
                          </em>
                          ).
                        </p>
                      }
                    />
                  </label>
                  <input
                    value={backgroundContext}
                    onChange={(e) => setBackgroundContext(e.target.value)}
                    placeholder='e.g. casual tech talk; "smoke test" means software check'
                    className="w-full min-w-0 h-8 px-2.5 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-500/50"
                  />
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-zinc-300">
                  <label
                    className={`flex items-center gap-1.5 ${
                      canVision && effectiveStrategy === "scene_grounded"
                        ? "cursor-pointer"
                        : "opacity-50 cursor-not-allowed"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={
                        canVision && effectiveStrategy === "scene_grounded" && useVisuals
                      }
                      disabled={!canVision || effectiveStrategy !== "scene_grounded"}
                      onChange={(e) => setUseVisuals(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    <span>
                      {!canVision
                        ? "Scene keyframes (text-only profile)"
                        : effectiveStrategy !== "scene_grounded"
                          ? "Scene keyframes (2-step only)"
                          : "Scene keyframes"}
                    </span>
                    <HelpTooltip
                      title="Visual Scene Keyframes"
                      content={
                        <p>
                          Extracts keyframes on demand from the source video and attaches up to 2
                          frames per batch during Step 1 summarization to disambiguate on-screen
                          terms and slides. Requires a vision-capable profile and the{" "}
                          <strong className="text-zinc-200">Scene-grounded</strong> strategy.
                        </p>
                      }
                    />
                  </label>

                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={bilingual}
                      onChange={(e) => setBilingual(e.target.checked)}
                      className="accent-emerald-500"
                    />
                    <span>Bilingual</span>
                    <HelpTooltip
                      title="Bilingual Subtitles"
                      content={
                        <p>
                          Places the translated subtitle line above the original source line inside
                          each timed cue.
                        </p>
                      }
                    />
                  </label>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    disabled={isTranslating || !connected}
                    onClick={handleTranslate}
                    className="h-7 px-3 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-xs font-medium disabled:opacity-40 cursor-pointer whitespace-nowrap"
                  >
                    {isTranslating
                      ? `Translating (${Math.round((activeTransJob?.progress ?? 0) * 100)}%)...`
                      : "Start Translation"}
                  </button>
                  {isTranslating && (
                    <button
                      type="button"
                      onClick={handleCancelTranslation}
                      className="h-7 px-2.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/35 text-rose-200 text-xs cursor-pointer whitespace-nowrap"
                    >
                      Cancel
                    </button>
                  )}
                </div>
              </div>

              {/* Live translation progress for this SRT job */}
              {isTranslating && activeTransJob && (
                <div className="rounded-lg bg-black/40 border border-white/[0.07] px-2.5 py-2 space-y-1.5 min-w-0">
                  <div className="flex items-center justify-between gap-2 text-[11px] text-zinc-300 min-w-0">
                    <span className="flex items-center gap-1.5 min-w-0">
                      <Loader2 className="w-3 h-3 animate-spin text-emerald-400 shrink-0" />
                      <span className="truncate">
                        {activeTransJob.message || "Translating subtitles…"}
                      </span>
                    </span>
                    <span className="shrink-0 font-mono tabular-nums">
                      {Math.round((activeTransJob.progress ?? 0) * 100)}%
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
                    <div
                      className="h-full bg-emerald-400 transition-all duration-300"
                      style={{
                        width: `${Math.max(4, Math.round((activeTransJob.progress ?? 0) * 100))}%`,
                      }}
                    />
                  </div>
                </div>
              )}

              {activeTransJob?.status === "error" && (
                <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-2.5 py-2 text-[11px] text-rose-200 flex items-start gap-2 min-w-0">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-rose-300" />
                  <span className="min-w-0 [overflow-wrap:anywhere]">
                    {activeTransJob.error || activeTransJob.message || "Translation failed"}
                  </span>
                </div>
              )}
            </div>
          )}

          {/* Associated Saved Translations Bar (scoped to activeJob) */}
          {activeJob?.status === "done" && (translationsLoading || translations.length > 0 || translationsError) && (
            <div className="mt-3 rounded-xl bg-white/[0.025] border border-white/[0.07] px-3 py-2 flex flex-wrap items-center justify-between gap-2 min-w-0 shrink-0">
              <div className="flex flex-wrap items-center gap-2 min-w-0 flex-1">
                {translationsLoading ? (
                  <span className="flex items-center gap-1.5 text-[11px] text-zinc-400">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    <span>Loading translations for this SRT…</span>
                  </span>
                ) : translationsError ? (
                  <span className="text-[11px] text-rose-300 truncate">{translationsError}</span>
                ) : (
                  <>
                    <div className="flex items-center gap-1.5 text-[11px] text-zinc-400 shrink-0">
                      <Languages className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Saved</span>
                      <HelpTooltip
                        title="Saved Translations"
                        content={
                          <p>
                            Translations saved specifically for{" "}
                            <strong className="text-zinc-200">{sourceFilename}</strong>. Switch
                            between languages or versions here. Changing to a different SRT job
                            updates this list automatically.
                          </p>
                        }
                      />
                    </div>
                    <select
                      value={selectedTranslation?.trans_id ?? ""}
                      onChange={(e) => setSelectedTransId(e.target.value)}
                      title={
                        selectedTranslation
                          ? `${selectedTranslation.target_language} · ${selectedTranslation.cue_count} cues`
                          : undefined
                      }
                      className="min-w-0 max-w-[260px] flex-1 h-7 px-2 rounded-lg bg-black/40 border border-white/[0.08] text-xs text-zinc-100 focus:outline-none truncate"
                    >
                      {translations.map((tr) => {
                        const when = formatShortTimestamp(tr.created_at);
                        return (
                          <option key={tr.trans_id} value={tr.trans_id} className="bg-[#141821]">
                            {tr.target_language}
                            {tr.bilingual ? " (bilingual)" : ""} · {tr.cue_count} cues
                            {when ? ` · ${when}` : ""}
                          </option>
                        );
                      })}
                    </select>

                    {selectedTranslation && (
                      <div className="hidden md:flex flex-wrap items-center gap-1.5 text-[10px] text-zinc-400">
                        {selectedTranslation.strategy && (
                          <span className="px-1.5 py-0.5 rounded bg-white/[0.04] border border-white/[0.07]">
                            {STRATEGY_META[selectedTranslation.strategy as TranslateStrategy]
                              ?.shortLabel || selectedTranslation.strategy}
                          </span>
                        )}
                        {selectedTranslation.used_frame_count > 0 && (
                          <span className="px-1.5 py-0.5 rounded bg-sky-500/10 border border-sky-500/25 text-sky-200">
                            {selectedTranslation.used_frame_count} frame(s)
                          </span>
                        )}
                        {selectedTranslation.fallback_cues > 0 && (
                          <span
                            title="Some cues fell back to per-cue translation or source text after batch mismatch"
                            className="px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-500/25 text-amber-200"
                          >
                            {selectedTranslation.fallback_cues} fallback
                          </span>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>

              {selectedTranslation && (
                <div className="flex items-center gap-1.5 shrink-0">
                  <div
                    className="h-7 p-0.5 rounded-lg bg-black/35 border border-white/[0.07] flex items-center"
                    title="Switch subtitle view mode"
                  >
                    {(
                      [
                        { id: "split", label: "Split", icon: Columns2 },
                        { id: "source", label: "Source", icon: FileText },
                        { id: "translated", label: "Translated", icon: Languages },
                      ] as const
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setViewMode(m.id)}
                        className={[
                          "h-6 px-2 rounded-md text-[11px] flex items-center gap-1 transition-colors cursor-pointer whitespace-nowrap",
                          viewMode === m.id
                            ? "bg-white/[0.12] text-white"
                            : "text-zinc-400 hover:text-zinc-200",
                        ].join(" ")}
                      >
                        <m.icon className="w-3 h-3 shrink-0" />
                        <span className="hidden sm:inline">{m.label}</span>
                      </button>
                    ))}
                  </div>

                  <button
                    type="button"
                    title="Copy translated SRT to clipboard"
                    onClick={() => {
                      navigator.clipboard.writeText(selectedTranslation.srt_text);
                      onToast("Translated SRT copied");
                    }}
                    className="h-7 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.08] text-xs text-zinc-200 flex items-center gap-1 cursor-pointer"
                  >
                    <Copy className="w-3.5 h-3.5" />
                  </button>

                  <button
                    type="button"
                    title={`Download ${translatedFilename}`}
                    onClick={() =>
                      desktopCommands
                        .downloadExport(
                          serverApi.downloadTranslatedSrtUrl(
                            serverUrl,
                            activeJob.job_id,
                            selectedTranslation.trans_id
                          ),
                          translatedFilename
                        )
                        .then((saved) => onToast(`Saved ${saved.filename} to Downloads`))
                        .catch((e) => onToast(e instanceof Error ? e.message : "Download failed"))
                    }
                    className="h-7 px-2.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/35 text-emerald-200 text-xs flex items-center gap-1 cursor-pointer whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5 shrink-0" />
                    <span>.{slugifyLanguage(selectedTranslation.target_language)}.srt</span>
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Subtitle Output Panes */}
          <div className="flex-1 min-h-[240px] lg:min-h-0 min-w-0 mt-3 flex flex-col">
            {!selectedTranslation ? (
              <textarea
                readOnly
                value={activeJob?.srt_text || ""}
                placeholder={
                  isProcessing
                    ? "Transcribing audio into subtitles…"
                    : "Generated .srt subtitles will appear here…"
                }
                className="flex-1 w-full min-h-[240px] lg:min-h-0 rounded-xl bg-black/25 border border-white/[0.06] p-3 text-xs font-mono text-zinc-200 leading-relaxed resize-none focus:outline-none"
              />
            ) : viewMode === "source" ? (
              <div className="flex-1 flex flex-col min-h-0 min-w-0 gap-1.5">
                <div className="flex items-center justify-between text-[11px] text-zinc-400 px-0.5 min-w-0">
                  <span className="truncate font-mono" title={sourceFilename}>
                    Original · {sourceFilename}
                  </span>
                </div>
                <textarea
                  readOnly
                  value={activeJob?.srt_text || ""}
                  className="flex-1 w-full min-h-[220px] lg:min-h-0 rounded-xl bg-black/25 border border-white/[0.06] p-3 text-xs font-mono text-zinc-200 leading-relaxed resize-none focus:outline-none"
                />
              </div>
            ) : viewMode === "translated" ? (
              <div className="flex-1 flex flex-col min-h-0 min-w-0 gap-1.5">
                <div className="flex items-center justify-between text-[11px] text-zinc-400 px-0.5 min-w-0 gap-2">
                  <span className="truncate font-mono" title={translatedFilename}>
                    {selectedTranslation.target_language} · {translatedFilename}
                  </span>
                  <span className="shrink-0 text-zinc-500 truncate max-w-[180px]">
                    {selectedTranslation.model_id}
                  </span>
                </div>
                <textarea
                  readOnly
                  value={selectedTranslation.srt_text || ""}
                  className="flex-1 w-full min-h-[220px] lg:min-h-0 rounded-xl bg-black/30 border border-emerald-500/20 p-3 text-xs font-mono text-zinc-100 leading-relaxed resize-none focus:outline-none"
                />
              </div>
            ) : (
              <div className="flex-1 min-h-0 min-w-0 grid grid-cols-1 xl:grid-cols-2 gap-3">
                <div className="flex flex-col min-h-[200px] xl:min-h-0 min-w-0 gap-1.5">
                  <div className="flex items-center justify-between text-[11px] text-zinc-400 px-0.5 min-w-0">
                    <span className="truncate font-mono" title={sourceFilename}>
                      Original · {sourceFilename}
                    </span>
                  </div>
                  <textarea
                    readOnly
                    value={activeJob?.srt_text || ""}
                    className="flex-1 w-full min-h-[180px] xl:min-h-0 rounded-xl bg-black/25 border border-white/[0.06] p-3 text-xs font-mono text-zinc-200 leading-relaxed resize-none focus:outline-none"
                  />
                </div>
                <div className="flex flex-col min-h-[200px] xl:min-h-0 min-w-0 gap-1.5">
                  <div className="flex items-center justify-between text-[11px] text-zinc-400 px-0.5 min-w-0 gap-2">
                    <span
                      className="truncate font-mono text-emerald-300/90"
                      title={translatedFilename}
                    >
                      {selectedTranslation.target_language} · {translatedFilename}
                    </span>
                    <span className="shrink-0 text-zinc-500 text-[10px] truncate max-w-[140px]">
                      {selectedTranslation.model_id}
                    </span>
                  </div>
                  <textarea
                    readOnly
                    value={selectedTranslation.srt_text || ""}
                    className="flex-1 w-full min-h-[180px] xl:min-h-0 rounded-xl bg-black/30 border border-emerald-500/20 p-3 text-xs font-mono text-zinc-100 leading-relaxed resize-none focus:outline-none"
                  />
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
