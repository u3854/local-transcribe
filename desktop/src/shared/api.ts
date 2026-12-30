import { invoke } from "@tauri-apps/api/core";
import type {
  CaptureMode,
  DesktopRuntimeState,
  DesktopSettings,
  InputDeviceInfo,
  LlmEndpointConfig,
  LlmHealthStatus,
  LlmJobStatus,
  NoteRecord,
  ServerStatus,
  SessionSummary,
  SrtJob,
  SrtTranslationRecord,
  TranscriptSegment,
  UploadedMediaItem,
  UploadProgress,
  VisualFrame,
  VisualTargetsPayload,
} from "./types";

export const desktopCommands = {
  getState: () => invoke<DesktopRuntimeState>("get_desktop_state"),
  setServerUrl: (url: string) => invoke<DesktopRuntimeState>("set_server_url", { url }),
  setMode: (mode: CaptureMode) => invoke<DesktopRuntimeState>("set_capture_mode", { mode }),
  setMicArmed: (armed: boolean) => invoke<DesktopRuntimeState>("set_mic_armed", { armed }),
  toggleMicArmed: () => invoke<DesktopRuntimeState>("toggle_mic_armed"),
  startSession: (sessionName?: string) =>
    invoke<DesktopRuntimeState>("start_session", { sessionName: sessionName ?? null }),
  stopSession: () => invoke<DesktopRuntimeState>("stop_session"),
  toggleStartStop: () => invoke<DesktopRuntimeState>("toggle_start_stop"),
  startDictation: () => invoke<DesktopRuntimeState>("start_dictation"),
  stopDictation: () => invoke<DesktopRuntimeState>("stop_dictation"),
  toggleDictation: () => invoke<DesktopRuntimeState>("toggle_dictation"),
  quickCopyLatest: () => invoke<string>("quick_copy_latest"),
  getAccessibilityStatus: (prompt = false) =>
    invoke<boolean | null>("get_accessibility_status", { prompt }),
  openAccessibilitySettings: () => invoke<void>("open_accessibility_settings"),
  setOverlayFollowPaused: (paused: boolean) =>
    invoke<void>("set_overlay_follow_paused", { paused }),
  togglePause: () => invoke<DesktopRuntimeState>("toggle_pause"),
  grabFrame: () => invoke<{ saved: boolean; skipped?: boolean; frame?: VisualFrame }>("grab_frame"),
  toggleAutoVisual: () => invoke<DesktopRuntimeState>("toggle_auto_visual"),
  updateSettings: (settings: DesktopSettings) =>
    invoke<DesktopRuntimeState>("update_settings", { settings }),
  listLocalDevices: () => invoke<InputDeviceInfo[]>("list_local_devices"),
  listLocalTargets: () => invoke<VisualTargetsPayload>("list_local_targets"),
  downloadExport: (url: string, fallbackFilename: string) =>
    invoke<{ filename: string; path: string }>("download_export", {
      url,
      fallbackFilename,
    }),
  openCompanionWindow: () => invoke<void>("open_companion_window"),
  toggleOverlayWindow: () => invoke<void>("toggle_overlay_window"),
};

let activeClientId: string | null = null;

export function setApiClientId(clientId: string | null | undefined): void {
  const cleaned = (clientId ?? "").trim();
  activeClientId = cleaned || null;
}

export function withClientIdQuery(url: string): string {
  if (!activeClientId) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}client_id=${encodeURIComponent(activeClientId)}`;
}

async function apiJson<T>(serverUrl: string, path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers ?? undefined);
  if (activeClientId && !headers.has("X-Client-Id")) {
    headers.set("X-Client-Id", activeClientId);
  }
  const res = await fetch(`${serverUrl}${path}`, { ...init, headers });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore non-json error
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const serverApi = {
  getStatus: (serverUrl: string) => apiJson<ServerStatus>(serverUrl, "/api/status"),
  getConfig: (serverUrl: string) => apiJson<{ stt_models?: { id: string; label: string }[] }>(serverUrl, "/api/config"),
  selectModel: (serverUrl: string, modelId: string) =>
    apiJson<{ model_id: string; loaded: boolean }>(serverUrl, "/api/model/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    }),
  unloadModel: (serverUrl: string) =>
    apiJson<{ unloaded: boolean }>(serverUrl, "/api/model/unload", { method: "POST" }),
  listSessions: (serverUrl: string) =>
    apiJson<{ sessions: SessionSummary[] }>(serverUrl, "/api/sessions"),
  getSession: (serverUrl: string, sessionId: string) =>
    apiJson<{
      meta: SessionSummary;
      segments: TranscriptSegment[];
      frames: VisualFrame[];
    }>(serverUrl, `/api/sessions/${sessionId}`),
  renameSession: (serverUrl: string, sessionId: string, name: string) =>
    apiJson<{ meta: SessionSummary }>(serverUrl, `/api/sessions/${sessionId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  deleteFrame: (serverUrl: string, sessionId: string, filename: string) =>
    apiJson<{ deleted: boolean }>(
      serverUrl,
      `/api/sessions/${sessionId}/frames/${encodeURIComponent(filename)}`,
      { method: "DELETE" }
    ),
  dedupeFrames: (serverUrl: string, sessionId: string) =>
    apiJson<{ removed: number; frames: VisualFrame[] }>(
      serverUrl,
      `/api/sessions/${sessionId}/frames/dedupe`,
      { method: "POST" }
    ),
  exportSessionUrl: (serverUrl: string, sessionId: string, fmt: "txt" | "md" | "srt", timestamps: boolean) =>
    withClientIdQuery(
      `${serverUrl}/api/sessions/${sessionId}/export?fmt=${fmt}&timestamps=${timestamps ? "true" : "false"}`
    ),

  // Notes & LLM
  getLlmStatus: (serverUrl: string) =>
    apiJson<LlmHealthStatus>(serverUrl, "/api/llm/status"),
  getLlmConfig: (serverUrl: string) =>
    apiJson<LlmEndpointConfig>(serverUrl, "/api/llm/config"),
  updateLlmConfig: (
    serverUrl: string,
    payload: {
      base_url: string;
      model: string;
      profile?: string;
      vision_base_url?: string;
      vision_model?: string;
      api_key?: string;
      clear_api_key?: boolean;
    }
  ) =>
    apiJson<{ config: LlmEndpointConfig; health: LlmHealthStatus }>(serverUrl, "/api/llm/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  updateLanConfig: (serverUrl: string, allowLan: boolean) =>
    apiJson<{
      bind_host: string;
      configured_host: string;
      allow_lan: boolean;
      restart_required: boolean;
      lan_ip: string | null;
      lan_url: string | null;
    }>(serverUrl, "/api/server/lan-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ allow_lan: allowLan }),
    }),
  listNotes: (serverUrl: string, sessionId: string) =>
    apiJson<{ notes: NoteRecord[] }>(serverUrl, `/api/sessions/${sessionId}/notes`),
  startNotes: (
    serverUrl: string,
    sessionId: string,
    payload: {
      preset: string;
      custom_instruction: string;
      include_visuals: boolean;
      embed_images: boolean;
      consolidate: boolean;
    }
  ) =>
    apiJson<LlmJobStatus>(serverUrl, `/api/sessions/${sessionId}/notes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getLlmJob: (serverUrl: string, jobId: string) =>
    apiJson<LlmJobStatus>(serverUrl, `/api/llm/jobs/${jobId}`),
  cancelLlmJob: (serverUrl: string, jobId: string) =>
    apiJson<LlmJobStatus>(serverUrl, `/api/llm/jobs/${jobId}/cancel`, {
      method: "POST",
    }),
  exportNoteUrl: (serverUrl: string, sessionId: string, noteId: string, fmt: "auto" | "md" | "html") =>
    withClientIdQuery(
      `${serverUrl}/api/sessions/${sessionId}/notes/${noteId}/export?fmt=${fmt}`
    ),

  // SRT
  listSrtJobs: (serverUrl: string) => apiJson<{ jobs: SrtJob[] }>(serverUrl, "/api/srt/jobs"),
  getSrtJob: (serverUrl: string, jobId: string) =>
    apiJson<SrtJob>(serverUrl, `/api/srt/jobs/${jobId}`),
  listSrtUploads: (serverUrl: string) =>
    apiJson<{ uploads: UploadedMediaItem[] }>(serverUrl, "/api/srt/uploads"),
  uploadSrtFile: (
    serverUrl: string,
    file: File,
    language: string,
    onProgress?: (progress: UploadProgress) => void
  ) =>
    new Promise<{ job_id: string }>((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);
      if (language.trim()) form.append("language", language.trim());

      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${serverUrl}/api/srt/upload`);
      if (activeClientId) {
        xhr.setRequestHeader("X-Client-Id", activeClientId);
      }
      xhr.upload.onprogress = (ev) => {
        if (!onProgress || !ev.lengthComputable || ev.total <= 0) return;
        const percent = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
        onProgress({ loaded: ev.loaded, total: ev.total, percent });
      };
      xhr.onload = () => {
        let data: { job_id?: string; detail?: string } | null = null;
        try {
          data = JSON.parse(xhr.responseText);
        } catch {
          data = null;
        }
        if (xhr.status >= 200 && xhr.status < 300 && data?.job_id) {
          resolve({ job_id: data.job_id });
        } else {
          reject(new Error(data?.detail || `Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      xhr.onabort = () => reject(new Error("Upload cancelled"));
      xhr.send(form);
    }),
  transcribeUpload: (serverUrl: string, uploadId: string, language: string) =>
    apiJson<{ job_id: string }>(
      serverUrl,
      `/api/srt/uploads/${encodeURIComponent(uploadId)}/transcribe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language: language.trim() || null }),
      }
    ),
  retranscribeSrtJob: (serverUrl: string, jobId: string, language: string) =>
    apiJson<{ job_id: string }>(
      serverUrl,
      `/api/srt/jobs/${encodeURIComponent(jobId)}/retranscribe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language: language.trim() || null }),
      }
    ),
  localSrtPath: (serverUrl: string, path: string, language: string) =>
    apiJson<{ job_id: string }>(serverUrl, "/api/srt/local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, language: language.trim() || null }),
    }),
  downloadSrtUrl: (serverUrl: string, jobId: string) =>
    withClientIdQuery(`${serverUrl}/api/srt/jobs/${jobId}/download`),
  startSrtTranslate: (
    serverUrl: string,
    jobId: string,
    payload: {
      target_language: string;
      glossary: string;
      background_context?: string;
      strategy?: string;
      include_visuals: boolean;
      bilingual: boolean;
    }
  ) =>
    apiJson<LlmJobStatus>(serverUrl, `/api/srt/jobs/${jobId}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listSrtTranslations: (serverUrl: string, jobId: string) =>
    apiJson<{ translations: SrtTranslationRecord[] }>(
      serverUrl,
      `/api/srt/jobs/${encodeURIComponent(jobId)}/translations`
    ),
  downloadTranslatedSrtUrl: (serverUrl: string, jobId: string, transId: string) =>
    withClientIdQuery(
      `${serverUrl}/api/srt/jobs/${encodeURIComponent(jobId)}/translations/${encodeURIComponent(transId)}/download`
    ),

  // Cache
  clearCache: (serverUrl: string, scope: "uploads_and_jobs" | "sessions" | "all") =>
    apiJson<{ removed_items: number }>(serverUrl, "/api/cache/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope }),
    }),
};

export function formatClock(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  if (hrs > 0) {
    return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let val = bytes;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${idx === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[idx]}`;
}
