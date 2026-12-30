export type CaptureMode = "meeting" | "system";
export type MicGateBehavior = "toggle" | "hold";
export type SessionState = "idle" | "recording" | "paused";
export type SessionKind = "session" | "dictation";
export type DictationDelivery = "burst" | "streaming";
export type OverlayFollowMode = "fixed" | "display" | "window";
export type OverlayFollowAnchor = "top_right" | "top_center" | "bottom_center" | "bottom_right";

export interface ServerProfile {
  name: string;
  url: string;
}

export interface AudioAppTarget {
  process_id: number;
  app_name: string;
  bundle_id: string;
  is_meeting_app: boolean;
}

export interface VisualTarget {
  target_type: "display" | "window" | string;
  target_id: number;
  label: string;
}

export interface ShortcutSettings {
  start_stop: string;
  grab_frame: string;
  mic_gate: string;
  dictate: string;
}

export interface DesktopSettings {
  client_id?: string;
  server_url: string;
  saved_servers: ServerProfile[];
  mode: CaptureMode;
  mic_device_name: string | null;
  audio_app: AudioAppTarget | null;
  visual_target: VisualTarget;
  visual_mode: "change" | "interval" | string;
  auto_visual: boolean;
  mic_gate_behavior: MicGateBehavior;
  mic_vad_enabled: boolean;
  mic_vad_threshold: number;
  accent_color?: string;
  overlay_position?: { x: number; y: number } | null;
  dictation_auto_paste?: boolean;
  dictation_delivery?: DictationDelivery;
  dictation_hotkey_behavior?: MicGateBehavior;
  overlay_follow_mode?: OverlayFollowMode;
  overlay_follow_anchor?: OverlayFollowAnchor;
  shortcuts: ShortcutSettings;
}

export interface DesktopRuntimeState {
  app_version?: string;
  log_path?: string | null;
  platform?: string;
  connected: boolean;
  server_url: string;
  session_id: string | null;
  session_state: SessionState;
  session_kind?: SessionKind;
  dictation_finalizing?: boolean;
  last_transcript_text?: string;
  last_dictation_text?: string;
  accessibility_trusted?: boolean | null;
  mode: CaptureMode;
  mic_armed: boolean;
  auto_visual: boolean;
  frame_count: number;
  elapsed_ms: number;
  last_error: string | null;
  settings: DesktopSettings;
}

export interface DictationResultPayload {
  action: "pasted" | "copied" | "empty";
  text: string;
  reason?: string | null;
}

export interface LocalMeterPayload {
  mic_rms: number;
  sys_rms: number;
  mic_speech: boolean;
  mic_armed: boolean;
}

export interface InputDeviceInfo {
  name: string;
  is_default: boolean;
}

export interface CaptureTargetInfo {
  target_type: "window" | "display" | string;
  target_id: number;
  title: string;
  app_name: string;
  bundle_id: string;
  process_id: number;
  width: number;
  height: number;
  is_meeting_app: boolean;
  label: string;
}

export interface VisualTargetsPayload {
  supported: boolean;
  targets: CaptureTargetInfo[];
  apps: AudioAppTarget[];
  error: string | null;
}

export interface TranscriptSegment {
  index: number;
  start_ms: number;
  end_ms: number;
  wall_time: string;
  source: string;
  text: string;
  elapsed_clock?: string;
  inference_ms?: number;
}

export interface VisualFrame {
  index: number;
  frame_id: string;
  filename: string;
  timestamp_ms: number;
  wall_time: string;
  capture_mode: string;
  trigger: string;
  target_label: string;
  width: number;
  height: number;
  elapsed_clock: string;
  url: string;
}

export interface SessionSummary {
  session_id: string;
  name?: string;
  created_at: string;
  capture_mode: string;
  source_type: string;
  segment_count?: number;
  frame_count?: number;
  preview?: string;
}

export interface ModelPreset {
  id: string;
  label: string;
}

export interface ServerStatus {
  host: string;
  platform: string;
  model: {
    model_id: string;
    loaded: boolean;
    busy: boolean;
    presets?: ModelPreset[];
  };
  cache: {
    cache_dir: string;
    total_human: string;
    sessions_count: number;
    jobs_count: number;
    uploads_count: number;
  };
  network?: {
    bind_host: string;
    port: number;
    https: boolean;
    allow_lan: boolean;
    lan_ip: string | null;
    lan_url: string | null;
  };
}

export interface NoteRecord {
  note_id: string;
  preset: string;
  created_at: string;
  markdown: string;
  model_id: string;
  chunk_count: number;
  referenced_frames?: string[];
}

export type TranslateStrategy = "scene_grounded" | "xml_batch" | "pipe_batch" | "per_cue";

export interface LlmModelProfile {
  id: string;
  label: string;
  description: string;
  temperature: number | null;
  top_p: number | null;
  top_k: number | null;
  repeat_penalty: number | null;
  context_tokens: number;
  max_output_tokens: number;
  supports_vision: boolean;
  supports_system_prompt: boolean;
  supports_summarization: boolean;
  supports_notes: boolean;
  supports_background_context: boolean;
  supports_glossary: boolean;
  translate_strategy: TranslateStrategy;
  translate_use_rolling_context: boolean;
}

export interface LlmServerProps {
  n_ctx?: number | null;
  modalities?: {
    vision?: boolean;
    video?: boolean;
    audio?: boolean;
  } | null;
}

export interface LlmHealthStatus {
  reachable: boolean;
  base_url?: string;
  configured_model?: string;
  available_models?: string[];
  profile?: LlmModelProfile;
  profiles?: LlmModelProfile[];
  server_props?: LlmServerProps | null;
  vision_base_url?: string;
  vision_model?: string;
  has_api_key?: boolean;
  error?: string | null;
}

export interface LlmEndpointConfig {
  base_url: string;
  model: string;
  profile?: string;
  profiles?: LlmModelProfile[];
  vision_base_url: string;
  vision_model: string;
  has_api_key: boolean;
}

export interface LlmJobStatus {
  job_id: string;
  status: "queued" | "running" | "done" | "error" | "cancelled";
  progress: number;
  message?: string;
  result_id?: string | null;
  error?: string | null;
  result?: Record<string, unknown> | null;
}

export interface SrtTranslationRecord {
  trans_id: string;
  job_id: string;
  created_at: string;
  target_language: string;
  cue_count: number;
  batch_count: number;
  used_frame_count: number;
  fallback_cues: number;
  bilingual: boolean;
  model_id: string;
  profile_id?: string;
  strategy?: string;
  has_trace?: boolean;
  srt_text: string;
}

export interface SrtJob {
  job_id: string;
  source_name: string;
  status: "queued" | "extracting" | "transcribing" | "done" | "error";
  progress: number;
  message?: string;
  srt_text?: string;
  duration_sec?: number;
  frame_count?: number;
  error?: string | null;
  created_at?: string;
  can_extract_frames?: boolean;
  can_retranscribe?: boolean;
}

export interface UploadedMediaItem {
  upload_id: string;
  filename: string;
  size_bytes: number;
  modified_at: string;
  latest_job_id: string | null;
  latest_status: string | null;
}

export interface UploadProgress {
  loaded: number;
  total: number;
  percent: number;
}
