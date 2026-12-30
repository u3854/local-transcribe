import { useEffect, useRef, useState } from "react";
import { Check, Palette, Plus, RefreshCw, Trash2, Wifi, X } from "lucide-react";
import { desktopCommands, serverApi } from "../../shared/api";
import { ACCENT_PRESETS, applyAccentColor } from "../../shared/theme";
import type {
  DesktopSettings,
  DictationDelivery,
  InputDeviceInfo,
  LlmEndpointConfig,
  LlmModelProfile,
  OverlayFollowAnchor,
  OverlayFollowMode,
  ServerStatus,
  VisualTargetsPayload,
} from "../../shared/types";
import HelpTooltip from "./HelpTooltip";

interface SettingsModalProps {
  open: boolean;
  settings: DesktopSettings;
  appVersion?: string;
  logPath?: string | null;
  platform?: string;
  serverStatus: ServerStatus | null;
  connected: boolean;
  sessionActive: boolean;
  onClose: () => void;
  onSave: (next: DesktopSettings) => Promise<void>;
  onRefreshStatus: () => void;
  onRefreshLlmStatus: () => void;
  onToast: (msg: string) => void;
}

function normalizeClientUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!trimmed) return "http://127.0.0.1:8765";
  if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) return trimmed;
  return `http://${trimmed}`;
}

export default function SettingsModal({
  open,
  settings,
  appVersion,
  logPath,
  platform,
  serverStatus,
  connected,
  sessionActive,
  onClose,
  onSave,
  onRefreshStatus,
  onRefreshLlmStatus,
  onToast,
}: SettingsModalProps) {
  const isMac = (platform ?? "macos") === "macos";
  const [draft, setDraft] = useState<DesktopSettings>(settings);
  const [devices, setDevices] = useState<InputDeviceInfo[]>([]);
  const [targetsPayload, setTargetsPayload] = useState<VisualTargetsPayload | null>(null);
  const [saving, setSaving] = useState(false);
  const [axTrusted, setAxTrusted] = useState<boolean | null>(null);

  // Backend LAN / profile helpers
  const [profileName, setProfileName] = useState("");
  const [serverTestMsg, setServerTestMsg] = useState<string | null>(null);
  const [serverTestOk, setServerTestOk] = useState<boolean | null>(null);
  const [testingServer, setTestingServer] = useState(false);

  // LLM endpoint settings (fetched from connected backend)
  const [llmLoaded, setLlmLoaded] = useState(false);
  const [llmBaseUrl, setLlmBaseUrl] = useState("");
  const [llmModel, setLlmModel] = useState("");
  const [llmProfile, setLlmProfile] = useState("gemma4");
  const [llmProfiles, setLlmProfiles] = useState<LlmModelProfile[]>([]);
  const [llmVisionUrl, setLlmVisionUrl] = useState("");
  const [llmVisionModel, setLlmVisionModel] = useState("");
  const [llmApiKey, setLlmApiKey] = useState("");
  const [llmHasKey, setLlmHasKey] = useState(false);
  const [llmClearKey, setLlmClearKey] = useState(false);
  const [llmDirty, setLlmDirty] = useState(false);
  const [llmTestMsg, setLlmTestMsg] = useState<string | null>(null);
  const [llmTestOk, setLlmTestOk] = useState<boolean | null>(null);
  const [testingLlm, setTestingLlm] = useState(false);

  const wasOpenRef = useRef(false);

  useEffect(() => {
    if (!open) {
      wasOpenRef.current = false;
      return;
    }
    if (wasOpenRef.current) return;
    wasOpenRef.current = true;

    setDraft(settings);
    setServerTestMsg(null);
    setServerTestOk(null);
    setProfileName("");
    setLlmDirty(false);
    setLlmApiKey("");
    setLlmClearKey(false);
    setLlmTestMsg(null);
    setLlmTestOk(null);
    setLlmLoaded(false);
    refreshLocalHardware();
    if (isMac) {
      desktopCommands.getAccessibilityStatus(false).then(setAxTrusted).catch(() => {});
    }
  }, [open, settings, isMac]);

  useEffect(() => {
    if (!open || !isMac) return;
    const onFocus = () => {
      desktopCommands.getAccessibilityStatus(false).then(setAxTrusted).catch(() => {});
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [open, isMac]);

  useEffect(() => {
    if (!open) return;
    if (connected) {
      if (!llmLoaded && !llmDirty) {
        loadLlmConfig(settings.server_url);
      }
    } else {
      setLlmLoaded(false);
    }
  }, [open, connected, llmLoaded, llmDirty, settings.server_url]);

  async function refreshLocalHardware() {
    desktopCommands.listLocalDevices().then(setDevices).catch(() => {});
    desktopCommands.listLocalTargets().then(setTargetsPayload).catch(() => {});
  }

  async function loadLlmConfig(serverUrl: string) {
    try {
      const cfg: LlmEndpointConfig = await serverApi.getLlmConfig(serverUrl);
      setLlmBaseUrl(cfg.base_url);
      setLlmModel(cfg.model);
      setLlmProfile(cfg.profile || "gemma4");
      setLlmProfiles(cfg.profiles ?? []);
      setLlmVisionUrl(cfg.vision_base_url);
      setLlmVisionModel(cfg.vision_model);
      setLlmHasKey(cfg.has_api_key);
      setLlmLoaded(true);
    } catch {
      setLlmLoaded(false);
    }
  }

  if (!open) return null;

  async function handleTestBackend() {
    const target = normalizeClientUrl(draft.server_url);
    setTestingServer(true);
    setServerTestMsg(null);
    try {
      const st = await serverApi.getStatus(target);
      setServerTestOk(true);
      const lanHint = st.network?.lan_url ? ` · LAN: ${st.network.lan_url}` : "";
      setServerTestMsg(`Connected to ${st.host} (${st.platform})${lanHint}`);
    } catch (err) {
      setServerTestOk(false);
      setServerTestMsg(err instanceof Error ? err.message : `Cannot reach ${target}`);
    } finally {
      setTestingServer(false);
    }
  }

  function handleAddProfile() {
    const normalized = normalizeClientUrl(draft.server_url);
    const label =
      profileName.trim() ||
      normalized.replace(/^https?:\/\//, "");
    const existing = draft.saved_servers.filter((p) => p.url !== normalized);
    setDraft({
      ...draft,
      server_url: normalized,
      saved_servers: [...existing, { name: label, url: normalized }],
    });
    setProfileName("");
    onToast(`Added profile "${label}"`);
  }

  function handleRemoveProfile(url: string) {
    if (draft.saved_servers.length <= 1) {
      onToast("Keep at least one saved server profile");
      return;
    }
    setDraft({
      ...draft,
      saved_servers: draft.saved_servers.filter((p) => p.url !== url),
    });
  }

  async function handleToggleLanHost(allowLan: boolean) {
    try {
      const res = await serverApi.updateLanConfig(settings.server_url, allowLan);
      onRefreshStatus();
      if (res.restart_required) {
        onToast(
          allowLan
            ? `Saved HOST=0.0.0.0 in .env — restart backend to use ${res.lan_url || "LAN"}`
            : "Saved HOST=127.0.0.1 in .env — restart backend to restrict to localhost"
        );
      } else {
        onToast(`Backend already configured for ${res.configured_host}`);
      }
    } catch (err) {
      onToast(err instanceof Error ? err.message : "Failed updating backend host config");
    }
  }

  async function applyLlmConfig(targetServerUrl: string) {
    const trimmedBase = llmBaseUrl.trim();
    if (!trimmedBase) {
      throw new Error("LLM Base URL cannot be empty");
    }
    const payload: {
      base_url: string;
      model: string;
      profile?: string;
      vision_base_url?: string;
      vision_model?: string;
      api_key?: string;
      clear_api_key?: boolean;
    } = {
      base_url: trimmedBase,
      model: llmModel.trim() || "local-model",
      profile: llmProfile,
      vision_base_url: llmVisionUrl.trim(),
      vision_model: llmVisionModel.trim(),
      clear_api_key: llmClearKey,
    };
    if (!llmClearKey && llmApiKey.trim()) {
      payload.api_key = llmApiKey.trim();
    }
    const res = await serverApi.updateLlmConfig(targetServerUrl, payload);
    setLlmBaseUrl(res.config.base_url);
    setLlmModel(res.config.model);
    setLlmProfile(res.config.profile || "gemma4");
    setLlmProfiles(res.config.profiles ?? []);
    setLlmVisionUrl(res.config.vision_base_url);
    setLlmVisionModel(res.config.vision_model);
    setLlmHasKey(res.config.has_api_key);
    setLlmApiKey("");
    setLlmClearKey(false);
    setLlmDirty(false);
    onRefreshLlmStatus();
    return res;
  }

  async function handleTestAndApplyLlm() {
    setTestingLlm(true);
    setLlmTestMsg(null);
    try {
      const res = await applyLlmConfig(settings.server_url);
      if (res.health.reachable) {
        const modelName =
          res.health.available_models?.[0] || res.health.configured_model || "connected";
        const ctxNote = res.health.server_props?.n_ctx
          ? ` · n_ctx=${res.health.server_props.n_ctx}`
          : "";
        setLlmTestOk(true);
        setLlmTestMsg(`Connected to ${res.health.base_url} (${modelName}${ctxNote})`);
      } else {
        setLlmTestOk(false);
        setLlmTestMsg(res.health.error || `Saved, but ${res.health.base_url} is unreachable`);
      }
    } catch (err) {
      setLlmTestOk(false);
      setLlmTestMsg(err instanceof Error ? err.message : "Failed updating LLM endpoint");
    } finally {
      setTestingLlm(false);
    }
  }

  async function handleSave() {
    setSaving(true);
    try {
      const normalizedServer = normalizeClientUrl(draft.server_url);
      const nextDraft: DesktopSettings = {
        ...draft,
        server_url: normalizedServer,
        accent_color: draft.accent_color || "mint",
      };
      if (connected && llmLoaded && llmDirty && normalizedServer === settings.server_url) {
        await applyLlmConfig(settings.server_url);
      }
      await onSave(nextDraft);
      applyAccentColor(nextDraft.accent_color);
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

  function handleClose() {
    applyAccentColor(settings.accent_color);
    onClose();
  }

  const net = serverStatus?.network;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm p-4">
      <div className="w-full max-w-xl rounded-2xl bg-[#11151f] border border-white/10 shadow-2xl overflow-hidden flex flex-col max-h-[88vh]">
        <div className="h-12 px-5 border-b border-white/[0.08] flex items-center justify-between">
          <span className="text-sm font-medium text-zinc-100">Desktop &amp; Network Settings</span>
          <button
            type="button"
            onClick={handleClose}
            className="p-1 rounded-lg text-zinc-400 hover:text-white hover:bg-white/[0.08] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto space-y-5 text-xs">
          {/* Backend Connection (SSH vs Wi-Fi LAN) */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold flex items-center gap-1.5">
                <Wifi className="w-3.5 h-3.5 text-emerald-400" />
                <span>Backend Server (SSH Tunnel or Wi-Fi LAN)</span>
              </h3>
              {connected && net && (
                <span className="text-[11px] text-zinc-400 font-mono">
                  Bound: {net.bind_host}:{net.port}
                </span>
              )}
            </div>

            <div className="flex gap-2">
              <input
                value={draft.server_url}
                disabled={sessionActive}
                onChange={(e) => setDraft({ ...draft, server_url: e.target.value })}
                placeholder="http://127.0.0.1:8765 or http://192.168.1.50:8765"
                className="flex-1 h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none focus:border-emerald-500/60 disabled:opacity-50"
              />
              <button
                type="button"
                disabled={testingServer}
                onClick={handleTestBackend}
                className="h-8 px-3 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-zinc-200 cursor-pointer disabled:opacity-40"
              >
                {testingServer ? "Testing..." : "Test"}
              </button>
            </div>

            {serverTestMsg && (
              <p
                className={
                  serverTestOk
                    ? "text-[11px] text-emerald-300"
                    : "text-[11px] text-rose-300"
                }
              >
                {serverTestMsg}
              </p>
            )}

            {/* Quick-save profile */}
            <div className="flex gap-2 items-center">
              <input
                value={profileName}
                onChange={(e) => setProfileName(e.target.value)}
                placeholder="Profile label (e.g. Mac Wi-Fi)"
                className="flex-1 h-7 px-2.5 rounded-lg bg-black/25 border border-white/10 text-zinc-200 focus:outline-none"
              />
              <button
                type="button"
                onClick={handleAddProfile}
                className="h-7 px-2.5 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-zinc-200 flex items-center gap-1 cursor-pointer"
              >
                <Plus className="w-3 h-3" />
                <span>Save Profile</span>
              </button>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {draft.saved_servers.map((prof) => {
                const active = normalizeClientUrl(draft.server_url) === prof.url;
                return (
                  <div
                    key={prof.url}
                    className={[
                      "h-7 pl-2.5 pr-1.5 rounded-lg border flex items-center gap-1.5 text-[11px]",
                      active
                        ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-200"
                        : "bg-white/[0.03] border-white/10 text-zinc-300",
                    ].join(" ")}
                  >
                    <button
                      type="button"
                      disabled={sessionActive}
                      onClick={() => setDraft({ ...draft, server_url: prof.url })}
                      className="flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      title={prof.url}
                    >
                      {active && <Check className="w-3 h-3 text-emerald-400" />}
                      <span>{prof.name}</span>
                      <span className="text-zinc-500 font-mono">({prof.url.replace(/^https?:\/\//, "")})</span>
                    </button>
                    {draft.saved_servers.length > 1 && (
                      <button
                        type="button"
                        onClick={() => handleRemoveProfile(prof.url)}
                        className="p-0.5 text-zinc-500 hover:text-rose-300 cursor-pointer"
                        title="Remove profile"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>

            <p className="text-[11px] text-zinc-400">
              Use <code className="text-zinc-300">http://127.0.0.1:8765</code> over SSH tunnel, or{" "}
              <code className="text-zinc-300">http://&lt;mac-ip&gt;:8765</code> over Wi-Fi (start Mac server with{" "}
              <code className="text-zinc-300">--lan</code>).
            </p>

            {connected && net && (
              <div className="rounded-lg bg-black/25 border border-white/[0.07] p-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="text-[11px] text-zinc-300 space-y-0.5">
                  <div>
                    Mac LAN URL:{" "}
                    <span className="font-mono text-zinc-100">{net.lan_url || "Unavailable"}</span>
                  </div>
                  <div className="text-zinc-400">
                    {net.allow_lan
                      ? "Server currently accepts Wi-Fi LAN connections (0.0.0.0)."
                      : "Server is currently bound to localhost only (127.0.0.1)."}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => handleToggleLanHost(!net.allow_lan)}
                  className="h-7 px-2.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-zinc-200 cursor-pointer"
                >
                  {net.allow_lan ? "Set Localhost in .env" : "Enable LAN in .env"}
                </button>
              </div>
            )}
          </section>

          {/* Backend LLM Endpoint (Immediate Runtime Switch) */}
          <section className="space-y-3 border-t border-white/[0.07] pt-4">
            <div className="flex items-center justify-between">
              <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
                LLM Endpoint (Notes &amp; SRT Translation)
              </h3>
              {connected && llmLoaded && (
                <button
                  type="button"
                  disabled={testingLlm}
                  onClick={handleTestAndApplyLlm}
                  className="text-emerald-300 hover:text-emerald-200 underline cursor-pointer disabled:opacity-40"
                >
                  {testingLlm ? "Testing..." : "Apply & Test LLM"}
                </button>
              )}
            </div>

            {!connected ? (
              <p className="text-[11px] text-zinc-500">
                Connect to the backend server above to view or edit its LLM endpoint URL.
              </p>
            ) : (
              <>
                <div>
                  <label className="flex items-center gap-1.5 text-zinc-400 mb-1">
                    <span>Model Profile (Sampler + Strategy)</span>
                    <HelpTooltip
                      title="LLM Model Profiles"
                      maxWidth={310}
                      content={
                        <div className="space-y-1.5">
                          <p>
                            Profiles tune sampling settings, context limits, prompt formatting, and
                            feature availability for the model loaded on your LLM server:
                          </p>
                          <p>
                            <strong className="text-zinc-100">Gemma 4 / General VLM:</strong>{" "}
                            All-purpose vision + text. Enables AI notes &amp; 2-step scene-grounded
                            SRT translation.
                          </p>
                          <p>
                            <strong className="text-zinc-100">Hy-MT3 · Fast Context:</strong>{" "}
                            Text-only MT using single-pass XML tags + rolling context (~1.5× faster).
                          </p>
                          <p>
                            <strong className="text-zinc-100">Hy-MT3 · Scene Summary:</strong>{" "}
                            Text-only 2-step brief + XML tag translation for tighter consistency.
                          </p>
                          <p>
                            <strong className="text-zinc-100">Direct MT:</strong> Line-by-line
                            fallback with no batching or extra context.
                          </p>
                        </div>
                      }
                    />
                  </label>
                  <select
                    value={llmProfile}
                    onChange={(e) => {
                      setLlmProfile(e.target.value);
                      setLlmDirty(true);
                    }}
                    className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                  >
                    {(llmProfiles.length > 0
                      ? llmProfiles
                      : [
                          {
                            id: "gemma4",
                            label: "Gemma 4 / General VLM",
                            description:
                              "All-purpose vision + text model. Supports AI meeting notes and 2-step scene-grounded SRT translation.",
                            context_tokens: 16384,
                            supports_vision: true,
                            supports_notes: true,
                            supports_background_context: true,
                            supports_glossary: true,
                            supports_summarization: true,
                            translate_strategy: "scene_grounded",
                          } as LlmModelProfile,
                        ]
                    ).map((p) => (
                      <option key={p.id} value={p.id} className="bg-[#141821]">
                        {p.label}
                      </option>
                    ))}
                  </select>
                  {(() => {
                    const active = llmProfiles.find((p) => p.id === llmProfile);
                    if (!active) return null;
                    const strategyLabel =
                      active.translate_strategy === "scene_grounded"
                        ? "2-step scene"
                        : active.translate_strategy === "xml_batch"
                          ? "XML batch"
                          : active.translate_strategy === "pipe_batch"
                            ? "Pipe batch"
                            : "Per cue";
                    return (
                      <div className="mt-1.5 space-y-1.5">
                        <p className="text-[11px] text-zinc-400 leading-snug">
                          {active.description}
                        </p>
                        <div className="flex flex-wrap gap-1">
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              active.supports_vision
                                ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-200"
                                : "bg-white/[0.02] border-white/[0.06] text-zinc-500"
                            }`}
                          >
                            {active.supports_vision ? "Vision" : "Text-only"}
                          </span>
                          <span className="text-[10px] px-1.5 py-0.5 rounded border bg-white/[0.03] border-white/[0.08] text-zinc-300">
                            {strategyLabel}
                          </span>
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              active.supports_glossary
                                ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-200"
                                : "bg-white/[0.02] border-white/[0.06] text-zinc-500"
                            }`}
                          >
                            Glossary
                          </span>
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              active.supports_background_context
                                ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-200"
                                : "bg-white/[0.02] border-white/[0.06] text-zinc-500"
                            }`}
                          >
                            Context
                          </span>
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              active.supports_notes
                                ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-200"
                                : "bg-white/[0.02] border-white/[0.06] text-zinc-500"
                            }`}
                          >
                            {active.supports_notes ? "Notes enabled" : "Translate only"}
                          </span>
                          <span className="text-[10px] px-1.5 py-0.5 rounded border bg-white/[0.02] border-white/[0.06] text-zinc-400 font-mono tabular-nums">
                            ctx {active.context_tokens}
                          </span>
                        </div>
                      </div>
                    );
                  })()}
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-zinc-400 mb-1">LLM Base URL (Wi-Fi or localhost)</label>
                    <input
                      value={llmBaseUrl}
                      onChange={(e) => {
                        setLlmBaseUrl(e.target.value);
                        setLlmDirty(true);
                      }}
                      placeholder="http://127.0.0.1:9931/v1"
                      className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-zinc-400 mb-1">LLM Model ID</label>
                    <input
                      value={llmModel}
                      onChange={(e) => {
                        setLlmModel(e.target.value);
                        setLlmDirty(true);
                      }}
                      placeholder="local-model"
                      className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className="block text-zinc-400 mb-1">Vision Base URL (optional)</label>
                    <input
                      value={llmVisionUrl}
                      onChange={(e) => {
                        setLlmVisionUrl(e.target.value);
                        setLlmDirty(true);
                      }}
                      placeholder="Same as LLM Base URL"
                      className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                    />
                  </div>
                  <div>
                    <label className="block text-zinc-400 mb-1">
                      API Key {llmHasKey && !llmClearKey ? "(saved)" : "(optional)"}
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        type="password"
                        value={llmApiKey}
                        onChange={(e) => {
                          setLlmApiKey(e.target.value);
                          setLlmClearKey(false);
                          setLlmDirty(true);
                        }}
                        placeholder={llmHasKey && !llmClearKey ? "Enter new key to replace" : "Optional Bearer token"}
                        className="flex-1 h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 font-mono focus:outline-none"
                      />
                      {llmHasKey && !llmClearKey && (
                        <button
                          type="button"
                          onClick={() => {
                            setLlmClearKey(true);
                            setLlmApiKey("");
                            setLlmDirty(true);
                          }}
                          className="h-8 px-2 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-zinc-300 cursor-pointer"
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {llmTestMsg && (
                  <p
                    className={
                      llmTestOk
                        ? "text-[11px] text-emerald-300"
                        : "text-[11px] text-amber-300"
                    }
                  >
                    {llmTestMsg}
                  </p>
                )}
              </>
            )}
          </section>

          {/* Local Audio & Visual Targets */}
          <section className="space-y-3 border-t border-white/[0.07] pt-4">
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
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="block text-zinc-400 mb-1">Start / Stop Session</label>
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
                <label className="block text-zinc-400 mb-1">Dictate &amp; Paste</label>
                <input
                  value={draft.shortcuts.dictate ?? "Alt+Shift+D"}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      shortcuts: { ...draft.shortcuts, dictate: e.target.value },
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

          {/* Live Dictation & Quick-Copy */}
          <section className="space-y-3 border-t border-white/[0.07] pt-4">
            <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
              Live Dictation &amp; Quick-Copy
            </h3>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-zinc-400 mb-1">Delivery Mode</label>
                <select
                  value={draft.dictation_delivery ?? "burst"}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      dictation_delivery: e.target.value as DictationDelivery,
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="burst">Burst (paste full text on stop)</option>
                  <option value="streaming">Streaming (paste each phrase)</option>
                </select>
              </div>
              <div>
                <label className="block text-zinc-400 mb-1">Dictation Hotkey Mode</label>
                <select
                  value={draft.dictation_hotkey_behavior ?? "toggle"}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      dictation_hotkey_behavior: e.target.value as "toggle" | "hold",
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                >
                  <option value="toggle">Toggle Start / Stop</option>
                  <option value="hold">Hold-to-Dictate</option>
                </select>
              </div>
            </div>
            <label className="flex items-center gap-2 cursor-pointer text-zinc-200">
              <input
                type="checkbox"
                checked={draft.dictation_auto_paste ?? true}
                onChange={(e) =>
                  setDraft({ ...draft, dictation_auto_paste: e.target.checked })
                }
                className="accent-emerald-500"
              />
              <span>
                Auto-paste into active external app (falls back to clipboard copy if blocked)
              </span>
            </label>
            {isMac && (
              <div className="rounded-lg bg-black/25 border border-white/[0.07] p-2.5 flex items-center justify-between gap-2">
                <div className="text-[11px] text-zinc-300">
                  macOS Accessibility:{" "}
                  <span
                    className={
                      axTrusted
                        ? "text-emerald-300 font-medium"
                        : "text-amber-300 font-medium"
                    }
                  >
                    {axTrusted === null
                      ? "Checking..."
                      : axTrusted
                        ? "Granted (auto-paste & smooth window tracking ready)"
                        : "Not granted (clipboard-only fallback active)"}
                  </span>
                </div>
                {axTrusted === false && (
                  <button
                    type="button"
                    onClick={() => {
                      desktopCommands.getAccessibilityStatus(true).then(setAxTrusted).catch(() => {});
                      desktopCommands.openAccessibilitySettings().catch(() => {});
                    }}
                    className="h-7 px-2.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-zinc-200 cursor-pointer shrink-0"
                  >
                    Enable
                  </button>
                )}
              </div>
            )}
          </section>

          {/* macOS Floating HUD Follow Behavior */}
          {isMac && (
            <section className="space-y-3 border-t border-white/[0.07] pt-4">
              <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
                Floating HUD Positioning (macOS)
              </h3>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-zinc-400 mb-1">Follow Mode</label>
                  <select
                    value={draft.overlay_follow_mode ?? "fixed"}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        overlay_follow_mode: e.target.value as OverlayFollowMode,
                      })
                    }
                    className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                  >
                    <option value="fixed">Fixed (remember position)</option>
                    <option value="display">Follow Active Display</option>
                    <option value="window">Follow Active Window</option>
                  </select>
                </div>
                {(draft.overlay_follow_mode ?? "fixed") === "window" && (
                  <div>
                    <label className="block text-zinc-400 mb-1">Window Anchor</label>
                    <select
                      value={draft.overlay_follow_anchor ?? "bottom_center"}
                      onChange={(e) =>
                        setDraft({
                          ...draft,
                          overlay_follow_anchor: e.target.value as OverlayFollowAnchor,
                        })
                      }
                      className="w-full h-8 px-2.5 rounded-lg bg-black/35 border border-white/10 text-zinc-100 focus:outline-none"
                    >
                      <option value="bottom_center">Bottom Center</option>
                      <option value="bottom_right">Bottom Right</option>
                      <option value="top_center">Top Center</option>
                      <option value="top_right">Top Right</option>
                    </select>
                  </div>
                )}
              </div>
              <p className="text-[11px] text-zinc-400">
                Active Display keeps the same relative screen spot across monitors. Active Window
                docks to the focused external window (uses Accessibility for smooth tracking, with
                automatic fallback).
              </p>
            </section>
          )}

          {/* Appearance / Accent Color */}
          <section className="space-y-3 border-t border-white/[0.07] pt-4">
            <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold flex items-center gap-1.5">
              <Palette className="w-3.5 h-3.5 text-emerald-400" />
              <span>Accent Color</span>
            </h3>
            <div className="grid grid-cols-4 gap-2">
              {ACCENT_PRESETS.map((preset) => {
                const selected = (draft.accent_color || "mint") === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      setDraft({ ...draft, accent_color: preset.id });
                      applyAccentColor(preset.id);
                    }}
                    className={[
                      "h-8 px-2.5 rounded-lg border flex items-center gap-2 text-[11px] transition-colors cursor-pointer",
                      selected
                        ? "bg-white/[0.1] border-white/40 text-white font-medium"
                        : "bg-black/25 border-white/10 text-zinc-300 hover:bg-white/[0.06]",
                    ].join(" ")}
                  >
                    <span
                      className="w-3 h-3 rounded-full shrink-0 border border-white/25"
                      style={{ backgroundColor: preset.swatch }}
                    />
                    <span className="truncate">{preset.label}</span>
                  </button>
                );
              })}
            </div>
          </section>

          {/* Server Cache & Memory */}
          {connected && serverStatus && (
            <section className="space-y-2.5 border-t border-white/[0.07] pt-4">
              <div className="flex items-center justify-between">
                <h3 className="text-[11px] uppercase tracking-wider text-zinc-400 font-semibold">
                  Server Memory &amp; Cache ({serverStatus.cache.total_human})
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

        <div className="h-14 px-5 border-t border-white/[0.08] flex items-center justify-between gap-2">
          <div className="min-w-0 text-[11px] text-zinc-500 truncate" title={logPath || undefined}>
            <span>v{appVersion || "0.2.0"}</span>
            {logPath ? <span className="ml-2 font-mono text-zinc-600">{logPath}</span> : null}
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleClose}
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
    </div>
  );
}
