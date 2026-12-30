/* local-transcribe zero-build frontend */

function _generateClientId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }
  return `web_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

function getClientId() {
  const key = "lt_client_id";
  let cid = "";
  try {
    cid = (localStorage.getItem(key) || "").trim();
  } catch {
    // ignore storage restriction
  }
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(cid)) {
    cid = _generateClientId();
    try {
      localStorage.setItem(key, cid);
    } catch {
      // ignore storage restriction
    }
  }
  return cid;
}

function withClientIdQuery(url) {
  const cid = getClientId();
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}client_id=${encodeURIComponent(cid)}`;
}

const _origFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  if (typeof input === "string" && input.startsWith("/api/")) {
    const headers = new Headers(init.headers || undefined);
    if (!headers.has("X-Client-Id")) {
      headers.set("X-Client-Id", getClientId());
    }
    return _origFetch(input, { ...init, headers });
  }
  return _origFetch(input, init);
};

const state = {
  config: null,
  ws: null,
  live: {
    state: "idle", // idle | recording | paused
    capture_mode: null,
    source_type: null,
    session: null,
    lastSessionId: null,
    nameOwnerSessionId: null,
    activeCount: 0,
    maxSessions: 2,
    serverCaptureBusy: false,
    activeSessions: [],
    triedReattach: false,
  },
  viewingSessionId: "__live__",
  segments: [],
  shortcuts: {
    start_stop: "Alt+S",
    pause_resume: "Alt+P",
    copy_transcript: "Alt+C",
    clear_view: "Alt+X",
    grab_frame: "Alt+G",
    toggle_visual: "Alt+V",
  },
  clientAudio: {
    ctx: null,
    workletNode: null,
    streams: [],
  },
  clientVideo: {
    displayStream: null,
    ownsStream: false,
    videoEl: null,
    canvas: null,
    timer: null,
    prevSample: null,
  },
  visual: {
    recording: false,
    mode: "change",
    target: { target_type: "display", target_id: 0, label: "Primary Display" },
    targets: [],
    apps: [],
    targetsLoaded: false,
    frames: [],
    stripCollapsed: false,
    sessionStartMonotonic: 0,
    pausedStarted: 0,
    pausedTotalMs: 0,
  },
  srt: {
    selectedFile: null,
    activeJobId: null,
    pollTimer: null,
  },
  llm: {
    activeNotesJobId: null,
    lastNotesJobId: null,
    notesPollTimer: null,
    currentNote: null,
    savedNotes: [],
    activeTranslateJobId: null,
    lastTranslateJobId: null,
    translatePollTimer: null,
    currentTranslation: null,
    savedTranslations: [],
    srtJobs: [],
    activeTrace: null,
    activeTraceUrl: null,
    selectedTraceStepIdx: 0,
  },
};

const $ = (id) => document.getElementById(id);

function showToast(message, isError = false) {
  const container = $("toast-container");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

function selectedMode() {
  const checked = document.querySelector('input[name="capture-mode"]:checked');
  return checked ? checked.value : "client";
}

function selectedSource() {
  const checked = document.querySelector('input[name="audio-source"]:checked');
  return checked ? checked.value : "mic";
}

/* --- Configurable Keyboard Shortcuts --- */
function matchesShortcut(event, binding) {
  if (!binding) return false;
  const parts = binding.split("+").map((p) => p.trim().toLowerCase());
  const key = parts[parts.length - 1];
  const needAlt = parts.includes("alt");
  const needCtrl = parts.includes("ctrl") || parts.includes("control");
  const needShift = parts.includes("shift");
  const needMeta = parts.includes("meta") || parts.includes("cmd");

  if (event.altKey !== needAlt) return false;
  if (event.ctrlKey !== needCtrl) return false;
  if (event.shiftKey !== needShift) return false;
  if (event.metaKey !== needMeta) return false;

  const eventKey = (event.key || "").toLowerCase();
  const codeKey = (event.code || "").replace(/^key/i, "").toLowerCase();
  return eventKey === key || codeKey === key;
}

function renderShortcutHints() {
  $("kbd-start-stop").textContent = state.shortcuts.start_stop;
  $("kbd-pause-resume").textContent = state.shortcuts.pause_resume;
  $("kbd-copy").textContent = state.shortcuts.copy_transcript;
  $("kbd-clear").textContent = state.shortcuts.clear_view;
  $("kbd-grab-frame").textContent = state.shortcuts.grab_frame || "Alt+G";
  $("kbd-visual-toggle").textContent = state.shortcuts.toggle_visual || "Alt+V";
}

/* --- Init & Config --- */
async function init() {
  bindEvents();
  await loadConfig();
  await refreshStatus();
  await refreshDevices();
  await refreshSessions();
  await refreshSrtJobs();
  connectWebSocket();
  updateCaptureModeUI();
}

async function loadConfig() {
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    state.config = cfg;
    if (cfg.shortcuts) {
      state.shortcuts = cfg.shortcuts;
      renderShortcutHints();
    }
    $("include-timestamps").checked = Boolean(cfg.include_timestamps_default);
    if (cfg.vad) {
      applyVadValuesToInputs(cfg.vad);
    }
    if (cfg.visual) {
      state.visual.mode = cfg.visual.mode_default || "change";
      $("visual-mode-select").value = state.visual.mode;
    }
    if (cfg.llm) {
      if (cfg.llm.notes_reasoning_effort && [...$("note-reasoning-effort").options].some((o) => o.value === cfg.llm.notes_reasoning_effort)) {
        $("note-reasoning-effort").value = cfg.llm.notes_reasoning_effort;
      }
      if (cfg.llm.translate_reasoning_effort && [...$("srt-translate-reasoning").options].some((o) => o.value === cfg.llm.translate_reasoning_effort)) {
        $("srt-translate-reasoning").value = cfg.llm.translate_reasoning_effort;
      }
      if (cfg.llm.cooldown_sec !== undefined) {
        const cdStr = String(Math.round(cfg.llm.cooldown_sec));
        if ([...$("note-cooldown-sec").options].some((o) => o.value === cdStr)) {
          $("note-cooldown-sec").value = cdStr;
        }
        if ([...$("srt-translate-cooldown-sec").options].some((o) => o.value === cdStr)) {
          $("srt-translate-cooldown-sec").value = cdStr;
        }
      }
    }
    if (cfg.stt_models && Array.isArray(cfg.stt_models)) {
      const sel = $("stt-model-select");
      sel.innerHTML = "";
      for (const item of cfg.stt_models) {
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = item.label || item.id;
        sel.appendChild(opt);
      }
      if (cfg.model_id && [...sel.options].some((o) => o.value === cfg.model_id)) {
        sel.value = cfg.model_id;
      }
    }
    if (cfg.language) {
      $("srt-audio-lang").value = cfg.language;
    }
  } catch (err) {
    showToast(`Failed to load config: ${err.message}`, true);
  }
}

function applyVadValuesToInputs(vad) {
  if (vad.energy_threshold !== undefined) {
    $("vad-threshold").value = vad.energy_threshold;
    $("val-threshold").textContent = Number(vad.energy_threshold).toFixed(3);
    updateThresholdMarker(vad.energy_threshold);
  }
  if (vad.silence_gap_sec !== undefined) {
    $("vad-silence").value = vad.silence_gap_sec;
    $("val-silence").textContent = `${Number(vad.silence_gap_sec).toFixed(1)}s`;
  }
  if (vad.min_speech_sec !== undefined) {
    $("vad-min-speech").value = vad.min_speech_sec;
    $("val-min-speech").textContent = `${Number(vad.min_speech_sec).toFixed(2)}s`;
  }
  if (vad.max_chunk_sec !== undefined) {
    $("vad-max-chunk").value = vad.max_chunk_sec;
    $("val-max-chunk").textContent = `${Math.round(vad.max_chunk_sec)}s`;
  }
}

function readVadFromInputs() {
  return {
    energy_threshold: parseFloat($("vad-threshold").value),
    silence_gap_sec: parseFloat($("vad-silence").value),
    min_speech_sec: parseFloat($("vad-min-speech").value),
    max_chunk_sec: parseFloat($("vad-max-chunk").value),
  };
}

function updateThresholdMarker(threshold) {
  const pct = Math.min(100, Math.max(0, (threshold / 0.12) * 100));
  $("meter-threshold-marker").style.left = `${pct}%`;
}

/* --- Status, Devices & Cache --- */
async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    $("host-badge").textContent = `Server: ${data.host}`;
    updateModelBadge(data.model);
    if (data.cache) updateCacheUI(data.cache);
    if (data.sc_helper) {
      $("sck-status-note").textContent = data.sc_helper.supported
        ? data.sc_helper.compiled
          ? "System Audio: ScreenCaptureKit ready"
          : "System Audio: ScreenCaptureKit helper will compile on first start"
        : "System Audio requires macOS ScreenCaptureKit";
    }
  } catch (err) {
    showToast(`Status error: ${err.message}`, true);
  }
}

function updateModelBadge(model) {
  if (!model) return;
  const sel = $("stt-model-select");
  if (model.model_id) {
    if (![...sel.options].some((o) => o.value === model.model_id)) {
      const opt = document.createElement("option");
      opt.value = model.model_id;
      opt.textContent = model.model_id.split("/").pop() || model.model_id;
      sel.appendChild(opt);
    }
    sel.value = model.model_id;
  }
  sel.disabled = Boolean(model.loading || state.live.activeCount > 0);
  const label = model.loading
    ? "loading..."
    : model.loaded
      ? "loaded"
      : "standby";
  $("model-status-text").textContent = label;
  $("unload-model-btn").hidden = !model.loaded;
}

function updateCacheUI(cache) {
  $("cache-size-label").textContent = formatBytes(cache.total_bytes);
  $("cache-dir-path").textContent = `Location: ${cache.cache_dir}`;
  const grid = $("cache-buckets");
  grid.innerHTML = "";
  for (const [name, info] of Object.entries(cache.buckets || {})) {
    const card = document.createElement("div");
    card.className = "cache-bucket";
    card.innerHTML = `
      <div class="name">${name}</div>
      <div class="stat">${formatBytes(info.bytes)}</div>
      <div class="muted small">${info.items} item(s)</div>
    `;
    grid.appendChild(card);
  }
}

async function refreshDevices() {
  try {
    const res = await fetch("/api/devices");
    const data = await res.json();
    const sel = $("server-device-select");
    sel.innerHTML = "";
    const autoOpt = document.createElement("option");
    autoOpt.value = "";
    autoOpt.textContent = "System Default Mic";
    sel.appendChild(autoOpt);

    for (const dev of data.input_devices || []) {
      const opt = document.createElement("option");
      opt.value = String(dev.id);
      opt.textContent = `${dev.name}${dev.is_default ? " (default)" : ""}`;
      sel.appendChild(opt);
    }
  } catch {
    // Ignore device refresh failures
  }
}

async function refreshVisualTargets() {
  try {
    const res = await fetch("/api/visual/targets");
    const data = await res.json();
    const sel = $("visual-target-select");
    const note = $("visual-target-note");
    const prevVal = sel.value;
    sel.innerHTML = "";

    const targets = data.targets || [];
    const apps = data.apps || [];
    state.visual.targets = targets;
    state.visual.apps = apps;

    const appSel = $("server-audio-app-select");
    const prevAppVal = appSel.value;
    appSel.innerHTML = '<option value="">All System Audio (entire Mac)</option>';
    for (const app of apps) {
      const opt = document.createElement("option");
      opt.value = app.bundle_id || String(app.process_id);
      const prefix = app.is_meeting_app ? "[Meeting] " : "";
      opt.textContent = `${prefix}${app.app_name} only`;
      appSel.appendChild(opt);
    }
    if (prevAppVal && [...appSel.options].some((o) => o.value === prevAppVal)) {
      appSel.value = prevAppVal;
    }

    if (data.error) {
      note.textContent = data.error;
    } else if (targets.length === 0) {
      note.textContent = "No macOS windows detected (check Screen Recording permission).";
    } else {
      const meetingCount = targets.filter((t) => t.is_meeting_app).length;
      note.textContent = meetingCount > 0
        ? `Detected ${meetingCount} meeting/browser window(s).`
        : "Showing active macOS displays & windows.";
    }

    if (targets.length === 0) {
      const fallbackOpt = document.createElement("option");
      fallbackOpt.value = "display:0";
      fallbackOpt.textContent = "Primary Display";
      sel.appendChild(fallbackOpt);
    } else {
      for (const t of targets) {
        const opt = document.createElement("option");
        opt.value = `${t.target_type}:${t.target_id}`;
        const prefix = t.is_meeting_app ? "[Meeting] " : t.target_type === "display" ? "[Display] " : "";
        opt.textContent = `${prefix}${t.label}`;
        sel.appendChild(opt);
      }
    }

    if (prevVal && [...sel.options].some((o) => o.value === prevVal)) {
      sel.value = prevVal;
    } else if (targets.length > 0) {
      // Auto-select first meeting app window if available, else first display
      const preferred = targets.find((t) => t.is_meeting_app) || targets.find((t) => t.target_type === "display") || targets[0];
      sel.value = `${preferred.target_type}:${preferred.target_id}`;
    }
    syncSelectedVisualTarget();
  } catch {
    // Ignore target refresh failures
  }
}

function syncSelectedVisualTarget() {
  const sel = $("visual-target-select");
  const val = sel.value || "display:0";
  const [ttype, rawId] = val.split(":");
  const tid = parseInt(rawId || "0", 10) || 0;
  const found = state.visual.targets.find((t) => t.target_type === ttype && t.target_id === tid);
  state.visual.target = {
    target_type: ttype === "window" ? "window" : "display",
    target_id: tid,
    label: found ? found.label : (sel.options[sel.selectedIndex]?.textContent || "Primary Display"),
  };
}

async function loadSessionData(sessionId, { intoLiveView = false } = {}) {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!res.ok) return;
  const data = await res.json();
  state.segments = data.segments || [];
  state.visual.frames = data.frames || [];
  if (intoLiveView) {
    state.viewingSessionId = "__live__";
  }
  state.live.nameOwnerSessionId = sessionId;
  const nameInput = $("session-name-input");
  if (nameInput && document.activeElement !== nameInput) {
    nameInput.value = data.meta?.name || "";
  }
  renderTranscript();
  renderLiveVisualStrip();
  if (!$("notes-panel").hidden) {
    await refreshSessionNotes(sessionId);
  }
}

function activeEditableSessionId() {
  if (state.viewingSessionId !== "__live__") {
    return state.viewingSessionId;
  }
  if (state.live.session?.session_id) {
    return state.live.session.session_id;
  }
  return state.live.nameOwnerSessionId;
}

async function commitSessionName({ silent = false } = {}) {
  const sid = activeEditableSessionId();
  if (!sid) return;
  const rawName = $("session-name-input").value.trim();
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: rawName }),
    });
    if (!res.ok) {
      if (!silent) showToast("Could not update transcript name", true);
      return;
    }
    const data = await res.json();
    const savedName = data.meta?.name || "";
    if (state.live.session?.session_id === sid) {
      state.live.session.name = savedName;
    }
    await refreshSessions();
    if (!silent) {
      showToast(savedName ? `Named "${savedName}"` : "Cleared transcript name");
    }
  } catch {
    if (!silent) showToast("Could not update transcript name", true);
  }
}

async function refreshSessions() {
  try {
    const res = await fetch("/api/sessions");
    const data = await res.json();
    const sel = $("session-select");
    const prev = sel.value;
    const activeIds = new Set((state.live.activeSessions || []).map((s) => s.session_id));
    sel.innerHTML = '<option value="__live__">Current Live Session</option>';
    for (const s of data.sessions || []) {
      const opt = document.createElement("option");
      opt.value = s.session_id;
      const isLive = activeIds.has(s.session_id);
      const prefix = isLive ? "LIVE · " : "";
      const titlePart = s.name ? `${s.name} · ` : "";
      opt.textContent = `${prefix}${titlePart}${s.created_at} (${s.capture_mode}/${s.source_type} · ${s.segment_count})`;
      sel.appendChild(opt);
    }
    if ([...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    }
  } catch {
    // Ignore session list failures
  }
}

/* --- WebSocket Live Coordination --- */
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(
    withClientIdQuery(`${proto}//${location.host}/ws/live`)
  );
  ws.binaryType = "arraybuffer";
  state.ws = ws;

  ws.onopen = () => {
    // Synced via initial state packet
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "state") {
      handleLiveState(msg);
    } else if (msg.type === "segment") {
      handleNewSegment(msg);
    } else if (msg.type === "frame") {
      handleNewFrame(msg);
    } else if (msg.type === "meter") {
      handleMeter(msg);
    } else if (msg.type === "model") {
      updateModelBadge(msg);
    } else if (msg.type === "error") {
      showToast(msg.message, true);
    }
  };

  ws.onclose = () => {
    state.live.triedReattach = false;
    stopClientAudioCapture();
    setTimeout(connectWebSocket, 1500);
  };
}

function handleLiveState(msg) {
  const prevSessionId = state.live.session?.session_id || state.live.lastSessionId;
  const activeSessions = msg.active_sessions || [];
  const activeCount = msg.active_count ?? activeSessions.length;
  const maxSessions = msg.max_sessions ?? state.config?.max_concurrent_live_sessions ?? 2;
  const serverBusy = Boolean(msg.server_capture_busy);

  state.live = {
    state: msg.state,
    capture_mode: msg.capture_mode,
    source_type: msg.source_type,
    session: msg.session,
    lastSessionId: msg.session?.session_id || prevSessionId,
    nameOwnerSessionId: msg.session?.session_id || state.live.nameOwnerSessionId,
    activeCount,
    maxSessions,
    serverCaptureBusy: serverBusy,
    activeSessions,
    triedReattach: state.live.triedReattach,
  };
  if (msg.session?.session_id) {
    const nameInput = $("session-name-input");
    if (nameInput && document.activeElement !== nameInput) {
      nameInput.value = msg.session.name || "";
    }
  }

  // Re-attach on page refresh if this tab was controlling an active Server Mac session
  if (!state.live.triedReattach) {
    state.live.triedReattach = true;
    if (msg.state === "idle") {
      const savedSid = sessionStorage.getItem("localTranscribeServerSessionId");
      if (savedSid && activeSessions.some((s) => s.session_id === savedSid)) {
        state.ws?.send(JSON.stringify({ action: "subscribe", session_id: savedSid }));
        loadSessionData(savedSid, { intoLiveView: true });
        return;
      }
      sessionStorage.removeItem("localTranscribeServerSessionId");
    }
  }

  if (msg.state !== "idle" && msg.capture_mode === "server" && msg.session?.session_id) {
    sessionStorage.setItem("localTranscribeServerSessionId", msg.session.session_id);
  } else if (msg.state === "idle") {
    sessionStorage.removeItem("localTranscribeServerSessionId");
  }

  if (msg.vad) {
    applyVadValuesToInputs(msg.vad);
  }
  if (msg.visual) {
    state.visual.recording = Boolean(msg.visual.recording);
    if (msg.visual.mode) {
      state.visual.mode = msg.visual.mode;
      $("visual-mode-select").value = msg.visual.mode;
    }
  }

  const pill = $("active-capture-pill");
  const pillText = $("active-capture-label");
  pill.className = "capture-pill";

  if (msg.state === "idle") {
    pill.classList.add("capture-idle");
    if (activeCount > 0) {
      pillText.textContent = `IDLE (${activeCount}/${maxSessions} LIVE ELSEWHERE)`;
      pill.title = activeSessions
        .map((s) => `${s.client_label || s.capture_mode} (${s.capture_mode}/${s.source_type})`)
        .join(", ");
    } else {
      pillText.textContent = `IDLE — NO ACTIVE CAPTURE (0/${maxSessions})`;
      pill.title = "";
    }
    $("start-stop-btn").classList.remove("recording");
    $("start-stop-label").textContent = "Start";
    $("pause-resume-btn").disabled = true;
    $("pause-resume-label").textContent = "Pause";
    stopClientVisualLoop();
    stopClientAudioCapture();
    state.visual.sessionStartMonotonic = 0;
    state.visual.pausedStarted = 0;
    state.visual.pausedTotalMs = 0;
    handleMeter({ rms: 0, is_speech: false });
    refreshStatus();
    refreshSessions();
  } else {
    if (!state.visual.sessionStartMonotonic) {
      state.visual.sessionStartMonotonic = performance.now();
      state.visual.pausedStarted = 0;
      state.visual.pausedTotalMs = 0;
    }
    if (msg.state === "paused") {
      if (!state.visual.pausedStarted) {
        state.visual.pausedStarted = performance.now();
      }
    } else if (state.visual.pausedStarted) {
      state.visual.pausedTotalMs += Math.max(0, performance.now() - state.visual.pausedStarted);
      state.visual.pausedStarted = 0;
    }
    const isClient = msg.capture_mode === "client";
    pill.classList.add(isClient ? "capture-client" : "capture-server");
    if (msg.state === "paused") {
      pill.classList.add("capture-paused");
    }
    const where = isClient ? "THIS BROWSER (CLIENT)" : "SERVER MAC (HOST)";
    const src = (msg.source_type || "").toUpperCase();
    const stateTag = msg.state === "paused" ? " [PAUSED]" : "";
    const countTag = activeCount > 1 ? ` · ${activeCount}/${maxSessions}` : "";
    pillText.textContent = `CAPTURING ON ${where} · ${src}${stateTag}${countTag}`;
    pill.title = "";

    $("start-stop-btn").classList.add("recording");
    $("start-stop-label").textContent = "Stop";
    $("pause-resume-btn").disabled = false;
    $("pause-resume-label").textContent = msg.state === "paused" ? "Resume" : "Pause";

    if (isClient && state.visual.recording) {
      startClientVisualLoop();
    } else if (isClient && !state.visual.recording) {
      stopClientVisualLoop();
    }
    refreshSessions();
  }

  updateCaptureModeUI();
}

function handleNewSegment(msg) {
  if (state.viewingSessionId !== "__live__") return;
  if (msg.session_id && state.live.session?.session_id && msg.session_id !== state.live.session.session_id) {
    return;
  }
  state.segments.push(msg.segment);
  renderTranscript();
}

function handleNewFrame(msg) {
  if (state.viewingSessionId !== "__live__") return;
  if (msg.session_id && state.live.session?.session_id && msg.session_id !== state.live.session.session_id) {
    return;
  }
  if (msg.frame) {
    state.visual.frames.push(msg.frame);
    renderLiveVisualStrip();
  }
}

function handleMeter(msg) {
  if (msg.session_id && state.live.session?.session_id && msg.session_id !== state.live.session.session_id) {
    return;
  }
  const pct = Math.min(100, (msg.rms / 0.12) * 100);
  $("meter-bar").style.width = `${pct}%`;
  const badge = $("speech-indicator");
  badge.textContent = msg.is_speech ? "Speech" : "Silent";
  badge.classList.toggle("active", Boolean(msg.is_speech));
}

function updateCaptureModeUI() {
  const mode = selectedMode();
  const source = selectedSource();
  const isIdle = state.live.state === "idle";
  const insecureBrowser = mode === "client" && !window.isSecureContext;
  const limitReached = isIdle && state.live.activeCount >= state.live.maxSessions;
  const serverBusyBlocked = isIdle && mode === "server" && state.live.serverCaptureBusy;

  $("client-source-hint").hidden = mode !== "client";
  $("server-device-box").hidden = !(mode === "server" && (source === "mic" || source === "both"));
  $("server-audio-app-box").hidden = !(mode === "server" && (source === "system" || source === "both"));
  $("server-visual-target-box").hidden = mode !== "server";
  $("insecure-context-banner").hidden = !insecureBrowser;

  if (mode === "server" && !state.visual.targetsLoaded) {
    state.visual.targetsLoaded = true;
    refreshVisualTargets();
  }

  document.querySelectorAll('input[name="capture-mode"], input[name="audio-source"]').forEach((el) => {
    el.disabled = !isIdle;
  });
  $("server-device-select").disabled = !isIdle;
  $("server-audio-app-select").disabled = !isIdle;
  $("stt-model-select").disabled = state.live.activeCount > 0;

  const startBtn = $("start-stop-btn");
  startBtn.disabled = isIdle && (insecureBrowser || limitReached || serverBusyBlocked);
  startBtn.title = limitReached
    ? `Maximum concurrent sessions (${state.live.maxSessions}) active`
    : serverBusyBlocked
      ? "Server Mac capture is already in use by another active session"
      : "";
  updateVisualControlsUI();
}

function updateVisualControlsUI() {
  const isIdle = state.live.state === "idle";
  const recBtn = $("visual-record-btn");
  const recLabel = $("visual-record-label");
  const badge = $("visual-status-badge");
  const grabBtn = $("grab-frame-btn");

  grabBtn.disabled = isIdle;
  recBtn.classList.toggle("btn-visual-active", state.visual.recording);
  badge.classList.toggle("active", state.visual.recording);

  if (state.visual.recording) {
    recLabel.textContent = isIdle ? "Visual Rec: ARMED" : "Stop Visual Cues";
    badge.textContent = isIdle ? "Armed" : `Recording (${state.visual.mode})`;
  } else {
    recLabel.textContent = "Record Visual Cues";
    badge.textContent = "Off";
  }
}

/* --- Start / Pause / Stop --- */
async function toggleStartStop() {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    showToast("WebSocket not connected yet.", true);
    return;
  }

  if (state.live.state !== "idle") {
    stopClientAudioCapture();
    state.ws.send(JSON.stringify({ action: "stop" }));
    return;
  }

  const mode = selectedMode();
  const source = selectedSource();
  const vad = readVadFromInputs();

  if (state.live.activeCount >= state.live.maxSessions) {
    showToast(`Maximum concurrent live sessions (${state.live.maxSessions}) already active.`, true);
    return;
  }
  if (mode === "server" && state.live.serverCaptureBusy) {
    showToast("Server Mac capture is already in use by another active session.", true);
    return;
  }

  if (mode === "client") {
    if (!window.isSecureContext) {
      showToast("Client capture requires HTTPS or localhost.", true);
      return;
    }
    try {
      await startClientAudioCapture(source);
    } catch (err) {
      stopClientAudioCapture();
      showToast(`Browser audio error: ${err.message}`, true);
      return;
    }
  }

  if (state.viewingSessionId !== "__live__") {
    state.viewingSessionId = "__live__";
    $("session-select").value = "__live__";
  }
  state.segments = [];
  state.visual.frames = [];
  state.visual.sessionStartMonotonic = performance.now();
  state.visual.pausedStarted = 0;
  state.visual.pausedTotalMs = 0;
  renderTranscript();
  renderLiveVisualStrip();

  syncSelectedVisualTarget();
  const appVal = $("server-audio-app-select").value;
  const selectedApp = appVal
    ? (state.visual.apps || []).find((a) => (a.bundle_id || String(a.process_id)) === appVal)
    : null;
  const nameInput = $("session-name-input");
  const pendingName =
    state.live.nameOwnerSessionId === null && nameInput ? nameInput.value.trim() : "";
  if (state.live.nameOwnerSessionId !== null && nameInput) {
    nameInput.value = "";
  }
  state.live.nameOwnerSessionId = null;
  state.ws.send(
    JSON.stringify({
      action: "start",
      mode,
      source,
      client_id: getClientId(),
      name: pendingName,
      device_id: $("server-device-select").value || null,
      audio_app: selectedApp
        ? {
            bundle_id: selectedApp.bundle_id,
            process_id: selectedApp.process_id,
            app_name: selectedApp.app_name,
          }
        : null,
      vad,
      visual: {
        recording: state.visual.recording,
        mode: state.visual.mode,
        target: state.visual.target,
      },
      client_label: navigator.platform || "Browser",
    })
  );
}

function togglePauseResume() {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  if (state.live.state === "recording") {
    state.ws.send(JSON.stringify({ action: "pause" }));
  } else if (state.live.state === "paused") {
    state.ws.send(JSON.stringify({ action: "resume" }));
  }
}

async function startClientAudioCapture(source) {
  stopClientAudioCapture();
  const streams = [];

  // Create AudioContext synchronously inside the user gesture before async pickers
  const ctx = new AudioContext();
  state.clientAudio = { ctx, workletNode: null, streams };

  if (source === "mic" || source === "both") {
    const micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });
    streams.push(micStream);
  }

  if (source === "system" || source === "both") {
    const displayStream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
      systemAudio: "include",
    });
    if (displayStream.getAudioTracks().length === 0) {
      const surface = displayStream.getVideoTracks()[0]?.getSettings?.().displaySurface;
      displayStream.getTracks().forEach((t) => t.stop());
      streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
      if (/Firefox/i.test(navigator.userAgent)) {
        throw new Error(
          "Firefox does not support sharing system or tab audio in getDisplayMedia(). Use Edge/Chrome for client System Audio, or use Mic / Server Mac mode here."
        );
      }
      if (surface === "window") {
        throw new Error(
          "Window sharing on Windows/Edge usually has no audio. Share 'Entire Screen' (or an Edge Tab) and enable 'Also share system audio'."
        );
      }
      throw new Error(
        "No audio track shared. Select 'Entire Screen' or an Edge Tab and check 'Also share system audio'."
      );
    }
    // Keep displayStream's video track alive for zero-prompt screen grabs / visual cues
    if (displayStream.getVideoTracks().length > 0) {
      attachClientDisplayStream(displayStream, false);
    }
    streams.push(displayStream);
  }

  if (ctx.state === "suspended") {
    await ctx.resume();
  }
  await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
  const workletNode = new AudioWorkletNode(ctx, "pcm16-downsample-processor", {
    processorOptions: { targetSampleRate: 16000 },
  });

  // Web Audio sums multiple sources connected to the same input node
  const mixerGain = ctx.createGain();
  mixerGain.gain.value = streams.length > 1 ? 0.65 : 1.0;

  for (const s of streams) {
    const audioOnly = new MediaStream(s.getAudioTracks());
    const srcNode = ctx.createMediaStreamSource(audioOnly);
    srcNode.connect(mixerGain);
    s.getAudioTracks().forEach((track) => {
      track.onended = () => {
        if (state.live.state !== "idle" && state.live.capture_mode === "client") {
          showToast("Browser audio track ended.");
          toggleStartStop();
        }
      };
    });
  }

  mixerGain.connect(workletNode);
  // Keep AudioWorklet processing active without playing audio out speakers
  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;
  workletNode.connect(silentGain);
  silentGain.connect(ctx.destination);

  workletNode.port.onmessage = (event) => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN && state.live.state === "recording") {
      state.ws.send(event.data);
    }
  };

  state.clientAudio = { ctx, workletNode, streams };
}

function stopClientAudioCapture() {
  stopClientVisualLoop();
  if (state.clientVideo.displayStream && state.clientVideo.ownsStream) {
    state.clientVideo.displayStream.getTracks().forEach((t) => t.stop());
  }
  if (state.clientVideo.videoEl) {
    state.clientVideo.videoEl.srcObject = null;
  }
  state.clientVideo = {
    displayStream: null,
    ownsStream: false,
    videoEl: null,
    canvas: null,
    timer: null,
    prevSample: null,
  };

  const { ctx, workletNode, streams } = state.clientAudio;
  if (workletNode) {
    try { workletNode.disconnect(); } catch {}
  }
  if (ctx) {
    try { ctx.close(); } catch {}
  }
  for (const s of streams || []) {
    s.getTracks().forEach((t) => t.stop());
  }
  state.clientAudio = { ctx: null, workletNode: null, streams: [] };
}

/* --- Visual Cues Capture, Strip & Lightbox --- */
function attachClientDisplayStream(stream, ownsStream) {
  const videoEl = document.createElement("video");
  videoEl.muted = true;
  videoEl.playsInline = true;
  videoEl.autoplay = true;
  videoEl.srcObject = stream;
  videoEl.play().catch(() => {});

  state.clientVideo.displayStream = stream;
  state.clientVideo.ownsStream = ownsStream;
  state.clientVideo.videoEl = videoEl;
  state.clientVideo.prevSample = null;

  const vtrack = stream.getVideoTracks()[0];
  if (vtrack) {
    vtrack.onended = () => {
      stopClientVisualLoop();
      state.clientVideo.displayStream = null;
      state.clientVideo.videoEl = null;
      if (state.visual.recording && state.live.capture_mode === "client") {
        state.visual.recording = false;
        sendVisualConfigUpdate();
        updateVisualControlsUI();
        showToast("Shared screen video track ended.");
      }
    };
  }
}

async function ensureClientDisplayTrack() {
  const existing = state.clientVideo.displayStream;
  if (existing && existing.getVideoTracks().some((t) => t.readyState === "live")) {
    return existing;
  }
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: true,
    audio: false,
  });
  attachClientDisplayStream(stream, true);
  // Wait briefly for video dimensions to populate
  const v = state.clientVideo.videoEl;
  if (v && v.readyState < 2) {
    await new Promise((resolve) => {
      const done = () => resolve();
      v.addEventListener("loadeddata", done, { once: true });
      setTimeout(done, 800);
    });
  }
  return stream;
}

async function captureAndUploadClientFrame(trigger) {
  const sid = state.live.session?.session_id;
  if (!sid) return;
  const v = state.clientVideo.videoEl;
  if (!v || !v.videoWidth || !v.videoHeight) return;

  const maxW = state.config?.visual?.max_width || 1280;
  const scale = v.videoWidth > maxW ? maxW / v.videoWidth : 1;
  const targetW = Math.max(2, Math.round(v.videoWidth * scale));
  const targetH = Math.max(2, Math.round(v.videoHeight * scale));

  if (!state.clientVideo.canvas) {
    state.clientVideo.canvas = document.createElement("canvas");
  }
  const canvas = state.clientVideo.canvas;
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(v, 0, 0, targetW, targetH);

  // Fast client-side pre-filter for auto change mode so static slides skip network upload
  if (trigger === "change") {
    const sample = sampleCanvasLuma(canvas);
    const prev = state.clientVideo.prevSample;
    if (prev && sampleDiffRatio(prev, sample) < (state.config?.visual?.change_threshold || 0.05) * 0.6) {
      return;
    }
    state.clientVideo.prevSample = sample;
  }

  const quality = (state.config?.visual?.jpeg_quality || 82) / 100;
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  if (!blob) return;

  const form = new FormData();
  form.append("file", blob, "frame.jpg");
  form.append("trigger", trigger);
  form.append("target_label", "Browser Screen Share");
  let elapsedMs = 0;
  if (state.visual.sessionStartMonotonic) {
    const nowRef =
      state.live.state === "paused" && state.visual.pausedStarted
        ? state.visual.pausedStarted
        : performance.now();
    elapsedMs = Math.max(
      0,
      Math.round(nowRef - state.visual.sessionStartMonotonic - state.visual.pausedTotalMs)
    );
  }
  form.append("elapsed_ms", String(elapsedMs));

  const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/frames`, {
    method: "POST",
    body: form,
  });
  const data = await res.json();
  if (res.ok && data.saved && trigger === "manual") {
    state.clientVideo.prevSample = sampleCanvasLuma(canvas);
  }
  return data;
}

function sampleCanvasLuma(sourceCanvas) {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 36;
  const cx = c.getContext("2d");
  cx.drawImage(sourceCanvas, 0, 0, 64, 36);
  const data = cx.getImageData(0, 0, 64, 36).data;
  const out = new Uint8Array(64 * 36);
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    out[p] = (data[i] * 77 + data[i + 1] * 150 + data[i + 2] * 29) >> 8;
  }
  return out;
}

function sampleDiffRatio(a, b) {
  let changed = 0;
  for (let i = 0; i < a.length; i++) {
    if (Math.abs(a[i] - b[i]) > 14) changed++;
  }
  return changed / a.length;
}

function startClientVisualLoop() {
  stopClientVisualLoop();
  const pollMs =
    state.visual.mode === "interval"
      ? (state.config?.visual?.fixed_interval_sec || 15) * 1000
      : (state.config?.visual?.poll_interval_sec || 2.5) * 1000;

  const tick = async () => {
    if (state.live.state !== "recording" || !state.visual.recording || state.live.capture_mode !== "client") {
      return;
    }
    try {
      await captureAndUploadClientFrame(state.visual.mode);
    } catch {
      // Ignore transient capture error
    }
  };
  tick();
  state.clientVideo.timer = setInterval(tick, Math.max(600, pollMs));
}

function stopClientVisualLoop() {
  if (state.clientVideo.timer) {
    clearInterval(state.clientVideo.timer);
    state.clientVideo.timer = null;
  }
}

function sendVisualConfigUpdate() {
  syncSelectedVisualTarget();
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(
      JSON.stringify({
        action: "visual_config",
        visual: {
          recording: state.visual.recording,
          mode: state.visual.mode,
          target: state.visual.target,
        },
      })
    );
  }
}

async function toggleVisualRecording() {
  const next = !state.visual.recording;
  const mode = state.live.state === "idle" ? selectedMode() : state.live.capture_mode;

  if (next && mode === "client" && state.live.state !== "idle") {
    try {
      await ensureClientDisplayTrack();
    } catch (err) {
      showToast(`Screen capture cancelled: ${err.message}`, true);
      return;
    }
  }

  state.visual.recording = next;
  sendVisualConfigUpdate();
  updateVisualControlsUI();

  if (mode === "client" && state.live.state !== "idle") {
    if (next) startClientVisualLoop();
    else stopClientVisualLoop();
  }
  showToast(
    next
      ? state.live.state === "idle"
        ? "Visual cues armed — will record on Start"
        : "Visual cue recording started"
      : "Visual cue recording stopped"
  );
}

async function grabManualFrame() {
  if (state.live.state === "idle") {
    showToast("Start a live session first to grab a screen frame.", true);
    return;
  }
  try {
    if (state.live.capture_mode === "server") {
      syncSelectedVisualTarget();
      sendVisualConfigUpdate();
      const res = await fetch("/api/live/visual/grab", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Grab failed");
      showToast(`Grabbed frame from ${data.frame?.target_label || "Mac"}`);
    } else {
      await ensureClientDisplayTrack();
      const data = await captureAndUploadClientFrame("manual");
      if (data?.saved) {
        showToast("Grabbed frame from browser screen");
      }
    }
  } catch (err) {
    showToast(`Grab failed: ${err.message}`, true);
  }
}

function formatMsClock(ms) {
  const totalSec = Math.max(0, Math.floor((Number(ms) || 0) / 1000));
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  return [hrs, mins, secs].map((v) => String(v).padStart(2, "0")).join(":");
}

function renderFrameStrip(containerEl, frames, { allowDelete = false, onDelete = null } = {}) {
  containerEl.innerHTML = "";
  for (const frame of frames) {
    const card = document.createElement("div");
    card.className = "frame-card";
    const img = document.createElement("img");
    img.src = withClientIdQuery(frame.url);
    img.loading = "lazy";
    img.alt = frame.target_label || "Visual cue";

    const meta = document.createElement("div");
    meta.className = "frame-card-meta";
    const ts = document.createElement("span");
    ts.className = "mono";
    const frameElapsed = frame.elapsed_clock || formatMsClock(frame.timestamp_ms);
    ts.textContent = frameElapsed || frame.wall_time || "";
    if (frameElapsed && frame.wall_time) {
      ts.title = `Elapsed ${frameElapsed} · Clock ${frame.wall_time}`;
    }
    const tag = document.createElement("span");
    tag.className = `frame-trigger-tag${frame.trigger === "manual" ? " manual" : ""}`;
    tag.textContent = frame.trigger;

    meta.appendChild(ts);
    meta.appendChild(tag);
    card.appendChild(img);
    card.appendChild(meta);

    card.addEventListener("click", () => {
      $("lightbox-img").src = withClientIdQuery(frame.url);
      const clockNote = frame.wall_time ? ` (${frame.wall_time})` : "";
      $("lightbox-caption").textContent = `${frameElapsed || ""}${clockNote} · ${frame.trigger} · ${frame.target_label || ""}`;
      $("frame-lightbox").hidden = false;
    });

    if (allowDelete && onDelete) {
      const del = document.createElement("button");
      del.className = "frame-del-btn";
      del.type = "button";
      del.title = "Delete frame";
      del.textContent = "×";
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onDelete(frame);
      });
      card.appendChild(del);
    }

    containerEl.appendChild(card);
  }
  containerEl.scrollLeft = containerEl.scrollWidth;
}

function renderLiveVisualStrip() {
  const frames = state.visual.frames || [];
  const section = $("visual-strip-section");
  const strip = $("visual-strip");
  $("visual-frame-count").textContent = String(frames.length);

  if (frames.length === 0 && !state.visual.recording) {
    section.hidden = true;
    strip.innerHTML = "";
    return;
  }

  section.hidden = false;
  strip.hidden = state.visual.stripCollapsed;
  $("toggle-visual-strip-btn").textContent = state.visual.stripCollapsed ? "Show" : "Hide";

  const activeSid =
    state.viewingSessionId !== "__live__"
      ? state.viewingSessionId
      : state.live.session?.session_id;

  renderFrameStrip(strip, frames, {
    allowDelete: Boolean(activeSid),
    onDelete: async (frame) => {
      if (!activeSid) return;
      const res = await fetch(
        `/api/sessions/${encodeURIComponent(activeSid)}/frames/${encodeURIComponent(frame.filename)}`,
        { method: "DELETE" }
      );
      if (res.ok) {
        state.visual.frames = state.visual.frames.filter((f) => f.filename !== frame.filename);
        renderLiveVisualStrip();
      }
    },
  });
}

/* --- Transcript Rendering, Copy, Clear & Export --- */
function renderTranscript() {
  const list = $("transcript-list");
  const empty = $("transcript-empty");
  if (state.segments.length === 0) {
    list.innerHTML = "";
    empty.hidden = false;
    return;
  }
  empty.hidden = true;

  const stickToBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 80;
  list.innerHTML = "";
  for (const seg of state.segments) {
    const row = document.createElement("div");
    row.className = "segment-item";

    const ts = document.createElement("div");
    ts.className = "segment-ts";
    const segElapsed = seg.elapsed_clock || (seg.start_ms != null ? formatMsClock(seg.start_ms) : "");
    if (seg.wall_time && segElapsed) {
      const wall = document.createElement("div");
      wall.textContent = seg.wall_time;
      const elapsed = document.createElement("div");
      elapsed.className = "segment-ts-sub";
      elapsed.textContent = segElapsed;
      ts.appendChild(wall);
      ts.appendChild(elapsed);
      ts.title = `Clock ${seg.wall_time} · Elapsed ${segElapsed}`;
    } else {
      ts.textContent = seg.wall_time || segElapsed || "";
    }

    const body = document.createElement("div");
    body.className = "segment-text";
    body.textContent = seg.text;

    row.appendChild(ts);
    row.appendChild(body);
    list.appendChild(row);
  }

  if (stickToBottom) {
    list.scrollTop = list.scrollHeight;
  }
}

function buildCopyText() {
  const includeTs = $("include-timestamps").checked;
  return state.segments
    .map((s) => (includeTs ? `[${s.wall_time}] ${s.text}` : s.text))
    .join("\n");
}

async function copyTranscript() {
  const text = buildCopyText();
  if (!text) {
    showToast("Nothing to copy yet.");
    return;
  }
  await copyStringToClipboard(text, "Transcript copied");
}

async function copyStringToClipboard(text, okMsg) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    showToast(okMsg);
  } catch (err) {
    showToast(`Copy failed: ${err.message}`, true);
  }
}

function clearTranscriptView() {
  state.segments = [];
  if (state.live.state === "idle") {
    state.live.nameOwnerSessionId = null;
    if ($("session-name-input")) {
      $("session-name-input").value = "";
    }
  }
  renderTranscript();
  showToast("Cleared live view (saved session kept in ./.cache)");
}

function exportCurrentSession(fmt) {
  const sid =
    state.viewingSessionId !== "__live__"
      ? state.viewingSessionId
      : state.live.session?.session_id || state.live.lastSessionId;
  if (!sid) {
    showToast("No session available to export yet.", true);
    return;
  }
  const includeTs = $("include-timestamps").checked;
  window.location.href = withClientIdQuery(
    `/api/sessions/${encodeURIComponent(sid)}/export?fmt=${fmt}&timestamps=${includeTs}`
  );
}

/* --- Video -> SRT --- */
function setSelectedSrtFile(file) {
  state.srt.selectedFile = file;
  $("drop-zone-label").textContent = file
    ? `Selected: ${file.name} (${formatBytes(file.size)})`
    : "Drop video/audio file here or click to browse";
  $("upload-srt-btn").disabled = !file;
}

async function startUploadSrt() {
  const file = state.srt.selectedFile;
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  form.append("extract_frames", "false");
  const lang = $("srt-audio-lang").value.trim();
  if (lang) form.append("language", lang);
  $("upload-srt-btn").disabled = true;
  $("toggle-srt-translate-btn").disabled = true;
  $("srt-frames-section").hidden = true;
  $("srt-progress-box").hidden = false;
  $("srt-status-text").textContent = "Uploading to ./.cache/uploads/...";
  $("srt-progress-pct").textContent = "0%";
  $("srt-progress-fill").style.width = "0%";

  try {
    const data = await new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/srt/upload");
      xhr.setRequestHeader("X-Client-Id", getClientId());
      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable || ev.total <= 0) return;
        const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
        $("srt-status-text").textContent = `Uploading (${formatBytes(ev.loaded)} / ${formatBytes(ev.total)})...`;
        $("srt-progress-pct").textContent = `${pct}%`;
        $("srt-progress-fill").style.width = `${pct}%`;
      };
      xhr.onload = () => {
        let parsed = null;
        try {
          parsed = JSON.parse(xhr.responseText);
        } catch {
          parsed = null;
        }
        if (xhr.status >= 200 && xhr.status < 300 && parsed) {
          resolve(parsed);
        } else {
          reject(new Error(parsed?.detail || `Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      xhr.send(form);
    });
    pollSrtJob(data.job_id);
  } catch (err) {
    showToast(err.message, true);
    $("upload-srt-btn").disabled = false;
  }
}

async function startLocalSrt() {
  const path = $("local-media-path").value.trim();
  if (!path) {
    showToast("Enter a server file path first.", true);
    return;
  }
  const lang = $("srt-audio-lang").value.trim() || null;
  $("toggle-srt-translate-btn").disabled = true;
  $("srt-frames-section").hidden = true;
  $("srt-progress-box").hidden = false;
  $("srt-status-text").textContent = "Starting local SRT job...";
  try {
    const res = await fetch("/api/srt/local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, extract_frames: false, language: lang }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to start SRT job");
    pollSrtJob(data.job_id);
  } catch (err) {
    showToast(err.message, true);
  }
}

function pollSrtJob(jobId) {
  if (state.srt.pollTimer) clearInterval(state.srt.pollTimer);
  state.srt.activeJobId = jobId;

  const check = async () => {
    try {
      const res = await fetch(`/api/srt/jobs/${encodeURIComponent(jobId)}`);
      const job = await res.json();
      const pct = Math.round((job.progress || 0) * 100);
      $("srt-status-text").textContent = job.message || job.status;
      $("srt-progress-pct").textContent = `${pct}%`;
      $("srt-progress-fill").style.width = `${pct}%`;

      if (job.status === "done") {
        clearInterval(state.srt.pollTimer);
        state.srt.pollTimer = null;
        await applyLoadedSrtJob(job);
        await refreshSrtJobs();
        refreshStatus();
        showToast("SRT generation complete!");
      } else if (job.status === "error") {
        clearInterval(state.srt.pollTimer);
        state.srt.pollTimer = null;
        $("upload-srt-btn").disabled = !state.srt.selectedFile;
        showToast(job.error || "SRT generation failed", true);
      }
    } catch {
      // Retry on next tick
    }
  };

  check();
  state.srt.pollTimer = setInterval(check, 800);
}

async function applyLoadedSrtJob(job) {
  state.srt.activeJobId = job.job_id;
  $("srt-output-text").value = job.srt_text || "";
  $("srt-filename-badge").textContent = job.source_name || "";
  $("copy-srt-btn").disabled = !job.srt_text;
  $("download-srt-btn").disabled = !job.has_output;
  $("upload-srt-btn").disabled = !state.srt.selectedFile;
  $("toggle-srt-translate-btn").disabled = !job.srt_text;

  if (job.frame_count > 0) {
    const fres = await fetch(`/api/srt/jobs/${encodeURIComponent(job.job_id)}/frames`);
    if (fres.ok) {
      const fdata = await fres.json();
      const frames = fdata.frames || [];
      $("srt-frame-count").textContent = String(frames.length);
      $("srt-frames-section").hidden = frames.length === 0;
      renderFrameStrip($("srt-frames-strip"), frames);
    }
  } else {
    $("srt-frames-section").hidden = true;
  }
  await refreshSrtTranslations(job.job_id);
}

async function refreshSrtJobs() {
  try {
    const res = await fetch("/api/srt/jobs");
    if (!res.ok) return;
    const data = await res.json();
    const jobs = data.jobs || [];
    state.llm.srtJobs = jobs;
    const sel = $("srt-job-select");
    const prev = state.srt.activeJobId || sel.value;
    sel.innerHTML = '<option value="">Select completed SRT...</option>';
    for (const j of jobs) {
      const opt = document.createElement("option");
      opt.value = j.job_id;
      opt.textContent = `${j.source_name} (${j.created_at || j.job_id})`;
      sel.appendChild(opt);
    }
    if (prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    } else if (jobs.length > 0 && !state.srt.activeJobId) {
      sel.value = jobs[0].job_id;
      await applyLoadedSrtJob(jobs[0]);
    }
  } catch {
    // Ignore SRT job list failures
  }
}

/* --- Phase 2: LLM Status, Notes & SRT Translation --- */
async function loadLlmEndpointConfig() {
  try {
    const res = await fetch("/api/llm/config");
    if (!res.ok) return;
    const cfg = await res.json();
    $("llm-base-url-input").value = cfg.base_url || "";
    $("llm-model-input").value = cfg.model || "";
    $("llm-vision-url-input").value = cfg.vision_base_url || "";
    $("llm-api-key-input").value = "";
    $("llm-api-key-input").placeholder = cfg.has_api_key
      ? "Saved (enter new key to replace)"
      : "Optional Bearer token";
  } catch {
    // Ignore transient config load failures
  }
}

async function saveLlmEndpointConfig({ clearApiKey = false } = {}) {
  const baseUrl = $("llm-base-url-input").value.trim();
  const model = $("llm-model-input").value.trim() || "local-model";
  const visionUrl = $("llm-vision-url-input").value.trim();
  const apiKeyRaw = $("llm-api-key-input").value;
  if (!baseUrl) {
    showToast("LLM Base URL is required", true);
    return;
  }
  const body = {
    base_url: baseUrl,
    model,
    vision_base_url: visionUrl,
    clear_api_key: clearApiKey,
  };
  if (!clearApiKey && apiKeyRaw.trim()) {
    body.api_key = apiKeyRaw.trim();
  }
  try {
    const res = await fetch("/api/llm/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "Failed updating LLM endpoint", true);
      return;
    }
    await loadLlmEndpointConfig();
    const health = data.health || {};
    const pill = $("llm-status-pill");
    if (health.reachable) {
      const activeModel = (health.available_models && health.available_models[0]) || health.configured_model;
      pill.textContent = `LLM ready (${activeModel})`;
      pill.className = "pill";
      showToast(`LLM updated & connected: ${health.base_url}`);
    } else {
      pill.textContent = "LLM unreachable";
      pill.className = "pill pill-muted";
      showToast(health.error || `Saved ${data.config?.base_url}, but endpoint is unreachable`, true);
    }
  } catch (err) {
    showToast(`Failed saving LLM endpoint: ${err.message}`, true);
  }
}

async function checkLlmStatus({ silent = false } = {}) {
  const pill = $("llm-status-pill");
  try {
    const res = await fetch("/api/llm/status");
    const data = await res.json();
    if (data.reachable) {
      const activeModel = (data.available_models && data.available_models[0]) || data.configured_model;
      pill.textContent = `LLM ready (${activeModel})`;
      pill.className = "pill";
      if (!silent) showToast(`Connected to LLM: ${activeModel}`);
    } else {
      pill.textContent = "LLM unreachable";
      pill.className = "pill pill-muted";
      if (!silent) showToast(data.error || "LLM endpoint unreachable", true);
    }
  } catch (err) {
    pill.textContent = "LLM error";
    pill.className = "pill pill-muted";
    if (!silent) showToast(`LLM status error: ${err.message}`, true);
  }
}

function activeNotesTargetSessionId() {
  if (state.viewingSessionId && state.viewingSessionId !== "__live__") {
    return state.viewingSessionId;
  }
  return state.live.session?.session_id || state.live.lastSessionId || null;
}

async function refreshSessionNotes(sessionId) {
  const sel = $("saved-notes-select");
  sel.innerHTML = '<option value="">(None yet)</option>';
  state.llm.savedNotes = [];
  if (!sessionId || sessionId === "__live__") {
    $("notes-result-box").hidden = true;
    state.llm.currentNote = null;
    return;
  }
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/notes`);
    if (!res.ok) return;
    const data = await res.json();
    const notes = data.notes || [];
    state.llm.savedNotes = notes;
    for (const n of notes) {
      const opt = document.createElement("option");
      opt.value = n.note_id;
      opt.textContent = `${n.created_at} (${n.preset})`;
      sel.appendChild(opt);
    }
    if (notes.length > 0) {
      sel.value = notes[0].note_id;
      displayNoteResult(notes[0]);
    } else {
      $("notes-result-box").hidden = true;
      state.llm.currentNote = null;
    }
  } catch {
    // Ignore saved note load failure
  }
}

function escapeHtmlSafe(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function formatInlineMarkdown(escapedLine, sessionId) {
  let out = escapedLine;
  // Render ![alt](frames/filename.jpg) directly from session frames endpoint
  out = out.replace(/!\[([^\]]*)\]\((frames\/[^)\s]+)\)/g, (_m, alt, relPath) => {
    const fname = relPath.replace(/^frames\//, "");
    const src = withClientIdQuery(
      `/api/sessions/${encodeURIComponent(sessionId)}/frames/${encodeURIComponent(fname)}`
    );
    return `<figure class="notes-inline-figure"><img class="notes-inline-img" src="${src}" alt="${alt}" data-fname="${fname}" data-caption="${alt}" /><figcaption class="muted small">${alt}</figcaption></figure>`;
  });
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  return out;
}

function renderNotesMarkdown(markdown, sessionId) {
  const container = $("notes-rendered");
  container.innerHTML = "";
  const lines = String(markdown || "").replaceAll("\r\n", "\n").split("\n");
  const htmlParts = [];
  let inCode = false;
  let listTag = null;

  const closeList = () => {
    if (listTag) {
      htmlParts.push(`</${listTag}>`);
      listTag = null;
    }
  };

  for (const rawLine of lines) {
    if (rawLine.trim().startsWith("```")) {
      closeList();
      if (!inCode) {
        inCode = true;
        htmlParts.push("<pre><code>");
      } else {
        inCode = false;
        htmlParts.push("</code></pre>");
      }
      continue;
    }
    if (inCode) {
      htmlParts.push(`${escapeHtmlSafe(rawLine)}\n`);
      continue;
    }

    const trimmed = rawLine.trim();
    if (!trimmed) {
      closeList();
      continue;
    }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      closeList();
      const lvl = hMatch[1].length;
      htmlParts.push(`<h${lvl}>${formatInlineMarkdown(escapeHtmlSafe(hMatch[2]), sessionId)}</h${lvl}>`);
      continue;
    }

    const ulMatch = trimmed.match(/^[-*+]\s+(.*)$/);
    if (ulMatch) {
      if (listTag && listTag !== "ul") closeList();
      if (!listTag) {
        listTag = "ul";
        htmlParts.push("<ul>");
      }
      htmlParts.push(`<li>${formatInlineMarkdown(escapeHtmlSafe(ulMatch[1]), sessionId)}</li>`);
      continue;
    }

    const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (listTag && listTag !== "ol") closeList();
      if (!listTag) {
        listTag = "ol";
        htmlParts.push("<ol>");
      }
      htmlParts.push(`<li>${formatInlineMarkdown(escapeHtmlSafe(olMatch[1]), sessionId)}</li>`);
      continue;
    }

    closeList();
    htmlParts.push(`<p>${formatInlineMarkdown(escapeHtmlSafe(trimmed), sessionId)}</p>`);
  }
  closeList();
  if (inCode) htmlParts.push("</code></pre>");
  container.innerHTML = htmlParts.join("");

  container.querySelectorAll(".notes-inline-img").forEach((imgEl) => {
    imgEl.addEventListener("click", () => {
      $("lightbox-img").src = imgEl.src;
      $("lightbox-caption").textContent = imgEl.dataset.caption || imgEl.dataset.fname || "Visual Cue";
      $("frame-lightbox").hidden = false;
    });
  });
}

function formatDurationMs(ms) {
  const num = Number(ms || 0);
  if (!Number.isFinite(num) || num <= 0) return "0s";
  if (num < 1000) return `${Math.round(num)}ms`;
  const sec = num / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const mins = Math.floor(sec / 60);
  const rem = Math.round(sec % 60);
  return `${mins}m ${rem}s`;
}

function formatTraceTelemetryText(summary) {
  if (!summary || !summary.call_count) return "";
  const parts = [
    `${summary.call_count} call${summary.call_count === 1 ? "" : "s"}`,
    `${(summary.prompt_tokens || 0).toLocaleString()} in / ${(summary.completion_tokens || 0).toLocaleString()} out tok`,
    `${formatDurationMs(summary.inference_ms)} LLM`,
  ];
  if (summary.cooldown_ms > 0) parts.push(`+${formatDurationMs(summary.cooldown_ms)} rest`);
  if (summary.avg_tokens_per_sec) parts.push(`${summary.avg_tokens_per_sec} tok/s`);
  return parts.join(" · ");
}

function renderTraceSummaryBar(el, summary) {
  el.innerHTML = "";
  if (!summary || !summary.call_count) {
    el.hidden = true;
    return;
  }
  const chips = [
    `${summary.call_count} LLM call${summary.call_count === 1 ? "" : "s"}`,
    `${(summary.prompt_tokens || 0).toLocaleString()} in / ${(summary.completion_tokens || 0).toLocaleString()} out tok`,
    `${formatDurationMs(summary.inference_ms)} inference`,
  ];
  if (summary.cooldown_ms > 0) chips.push(`+${formatDurationMs(summary.cooldown_ms)} cooldown`);
  if (summary.avg_tokens_per_sec) chips.push(`${summary.avg_tokens_per_sec} tok/s`);
  if (summary.retry_count > 0) chips.push(`${summary.retry_count} retry`);
  if (summary.error_count > 0) chips.push(`${summary.error_count} error`);

  for (const label of chips) {
    const span = document.createElement("span");
    span.className = "trace-summary-chip";
    span.textContent = label;
    el.appendChild(span);
  }
  el.hidden = false;
}

function extractPromptTextFromContent(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return String(content || "");
  return content
    .map((part) => {
      if (!part || typeof part !== "object") return String(part || "");
      if (part.type === "text") return String(part.text || "");
      if (part.type === "image_ref") {
        const alias = part.alias ? `${part.alias} ` : "";
        const clock = part.clock ? `@ ${part.clock} ` : "";
        const fname = part.filename || "image";
        return `[Attached Image ${alias}${clock}— ${fname}]`;
      }
      return JSON.stringify(part);
    })
    .join("\n\n");
}

function renderTraceMetricsStrip(summary) {
  const strip = $("trace-metrics-strip");
  strip.innerHTML = "";
  const cards = [
    { label: "LLM Calls", value: `${summary?.call_count ?? 0}` },
    { label: "Input Tokens", value: (summary?.prompt_tokens ?? 0).toLocaleString() },
    { label: "Output Tokens", value: (summary?.completion_tokens ?? 0).toLocaleString() },
    { label: "Inference Time", value: formatDurationMs(summary?.inference_ms || 0) },
    { label: "Cooldown Wait", value: formatDurationMs(summary?.cooldown_ms || 0) },
    { label: "Avg Speed", value: summary?.avg_tokens_per_sec ? `${summary.avg_tokens_per_sec} tok/s` : "—" },
  ];
  for (const c of cards) {
    const card = document.createElement("div");
    card.className = "trace-metric-card";
    card.innerHTML = `<span class="trace-metric-label">${escapeHtmlSafe(c.label)}</span><span class="trace-metric-value">${escapeHtmlSafe(c.value)}</span>`;
    strip.appendChild(card);
  }
}

function makeTraceCodeBlock(title, text, { rawText = null, startCollapsed = false, startExpanded = false } = {}) {
  const wrap = document.createElement("div");
  wrap.className = `trace-block${startCollapsed ? " collapsed" : ""}${startExpanded ? " expanded" : ""}`;

  const head = document.createElement("div");
  head.className = "trace-block-head";

  const toggleBtn = document.createElement("button");
  toggleBtn.type = "button";
  toggleBtn.className = "trace-block-toggle";
  const charCount = (text || "").length;
  const lineCount = text ? String(text).split("\n").length : 0;
  const syncToggleLabel = () => {
    const icon = wrap.classList.contains("collapsed") ? "▸" : "▾";
    toggleBtn.textContent = `${icon} ${title} (${lineCount} lines · ${charCount.toLocaleString()} chars)`;
  };
  syncToggleLabel();
  toggleBtn.addEventListener("click", () => {
    wrap.classList.toggle("collapsed");
    syncToggleLabel();
  });
  head.appendChild(toggleBtn);

  const actions = document.createElement("div");
  actions.className = "row-gap";
  let showingRaw = false;

  const pre = document.createElement("pre");
  pre.className = "trace-pre";
  pre.textContent = text || "(empty)";

  const expandBtn = document.createElement("button");
  expandBtn.type = "button";
  expandBtn.className = "btn btn-ghost btn-sm";
  expandBtn.textContent = wrap.classList.contains("expanded") ? "Compact" : "Full Height";
  expandBtn.addEventListener("click", () => {
    if (wrap.classList.contains("collapsed")) {
      wrap.classList.remove("collapsed");
      syncToggleLabel();
    }
    const isExp = wrap.classList.toggle("expanded");
    expandBtn.textContent = isExp ? "Compact" : "Full Height";
  });
  actions.appendChild(expandBtn);

  if (rawText && rawText.trim() && rawText.trim() !== (text || "").trim()) {
    const rawBtn = document.createElement("button");
    rawBtn.type = "button";
    rawBtn.className = "btn btn-ghost btn-sm";
    rawBtn.textContent = "Show Raw";
    rawBtn.addEventListener("click", () => {
      showingRaw = !showingRaw;
      rawBtn.textContent = showingRaw ? "Show Cleaned" : "Show Raw";
      pre.textContent = (showingRaw ? rawText : text) || "(empty)";
    });
    actions.appendChild(rawBtn);
  }

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "btn btn-ghost btn-sm";
  copyBtn.textContent = "Copy";
  copyBtn.addEventListener("click", () => {
    copyStringToClipboard(pre.textContent, `${title} copied`);
  });
  actions.appendChild(copyBtn);

  head.appendChild(actions);
  wrap.appendChild(head);
  wrap.appendChild(pre);
  return wrap;
}

function renderTraceStepDetail(step) {
  const detail = $("trace-step-detail");
  detail.innerHTML = "";
  if (!step) {
    detail.innerHTML = '<p class="muted small">No steps recorded yet.</p>';
    return;
  }

  const head = document.createElement("div");
  head.className = "row-between";
  const hTitle = document.createElement("strong");
  hTitle.textContent = `#${step.step_index} · ${step.label || step.stage}`;
  head.appendChild(hTitle);

  const statusTag = document.createElement("span");
  const isRetry = String(step.stage || "").includes("retry");
  statusTag.className = `trace-status-dot${step.status === "error" ? " error" : isRetry ? " retry" : ""}`;
  statusTag.textContent = step.status === "error" ? "error" : isRetry ? "retry" : "ok";
  head.appendChild(statusTag);
  detail.appendChild(head);

  const metaRow = document.createElement("div");
  metaRow.className = "trace-detail-meta";
  const badges = [
    `Latency: ${formatDurationMs(step.latency_ms)}`,
    `Tokens: ${(step.prompt_tokens ?? "—")} in / ${(step.completion_tokens ?? "—")} out`,
    `Temp: ${step.temperature}`,
  ];
  if (step.top_p !== null && step.top_p !== undefined) badges.push(`Top-P: ${step.top_p}`);
  if (step.top_k !== null && step.top_k !== undefined && step.top_k > 0) badges.push(`Top-K: ${step.top_k}`);
  if (step.repeat_penalty !== null && step.repeat_penalty !== undefined) badges.push(`Repeat: ${step.repeat_penalty}`);
  badges.push(`Reasoning: ${step.reasoning_effort || "default"}`);
  if (step.finish_reason) badges.push(`Stop: ${step.finish_reason}`);
  if (step.response_format_type) badges.push(`Format: ${step.response_format_type}`);
  if (step.timings?.prompt_per_second) badges.push(`Prompt: ${step.timings.prompt_per_second} tok/s`);
  if (step.timings?.predicted_per_second) badges.push(`Gen: ${step.timings.predicted_per_second} tok/s`);

  for (const b of badges) {
    const chip = document.createElement("span");
    chip.className = "trace-summary-chip";
    chip.textContent = b;
    metaRow.appendChild(chip);
  }
  detail.appendChild(metaRow);

  if (step.error) {
    const errDiv = document.createElement("div");
    errDiv.className = "trace-error-banner";
    errDiv.textContent = step.error;
    detail.appendChild(errDiv);
  }

  const frames = step.attached_frames || [];
  if (frames.length > 0) {
    const frameSection = document.createElement("div");
    frameSection.className = "trace-frames-row";
    for (const f of frames) {
      if (!f.url) continue;
      const card = document.createElement("div");
      card.className = "trace-frame-thumb";
      const img = document.createElement("img");
      img.src = f.url;
      img.alt = f.filename || "Frame";
      const cap = document.createElement("span");
      cap.textContent = `${f.alias ? `${f.alias} · ` : ""}${f.clock || f.filename}`;
      card.appendChild(img);
      card.appendChild(cap);
      card.addEventListener("click", () => {
        $("lightbox-img").src = f.url;
        $("lightbox-caption").textContent = `${f.alias ? `${f.alias} · ` : ""}${f.clock || ""} (${f.filename})`;
        $("frame-lightbox").hidden = false;
      });
      frameSection.appendChild(card);
    }
    if (frameSection.childElementCount > 0) {
      detail.appendChild(frameSection);
    }
  }

  const msgs = step.messages || [];
  const systemMsgs = msgs.filter((m) => m.role === "system");
  const convoMsgs = msgs.filter((m) => m.role !== "system");

  if (step.output !== undefined || step.raw_output !== undefined) {
    detail.appendChild(
      makeTraceCodeBlock("Assistant Output", step.output || "", { rawText: step.raw_output || null })
    );
  }

  if (convoMsgs.length > 0) {
    const userFormatted = convoMsgs
      .map((m) => {
        const body = extractPromptTextFromContent(m.content);
        return convoMsgs.length > 1 ? `[${String(m.role || "user").toUpperCase()}]\n${body}` : body;
      })
      .join("\n\n---\n\n");
    detail.appendChild(
      makeTraceCodeBlock(convoMsgs.length > 1 ? "Conversation Prompt (incl. retries)" : "User Prompt", userFormatted)
    );
  }

  if (systemMsgs.length > 0) {
    const sysText = systemMsgs.map((m) => extractPromptTextFromContent(m.content)).join("\n\n");
    detail.appendChild(makeTraceCodeBlock("System Prompt", sysText));
  }
}

function renderTraceModalData(trace) {
  state.llm.activeTrace = trace;
  const firstStepModel = (trace.steps || []).find((s) => s.model)?.model || "";
  const rawModel = (firstStepModel || trace.model_id || "local-model").split("/").pop();
  $("trace-model-pill").textContent = rawModel;
  renderTraceMetricsStrip(trace.summary || {});

  const list = $("trace-steps-list");
  list.innerHTML = "";
  const steps = trace.steps || [];
  if (steps.length === 0) {
    list.innerHTML = '<div class="muted small" style="padding:8px;">No LLM calls recorded yet.</div>';
    renderTraceStepDetail(null);
    return;
  }

  if (state.llm.selectedTraceStepIdx >= steps.length) {
    state.llm.selectedTraceStepIdx = 0;
  }

  steps.forEach((step, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `trace-step-btn${idx === state.llm.selectedTraceStepIdx ? " active" : ""}`;
    const isRetry = String(step.stage || "").includes("retry");
    const statusCls = step.status === "error" ? " error" : isRetry ? " retry" : "";
    const statusLabel = step.status === "error" ? "err" : isRetry ? "retry" : "ok";
    const tokText =
      step.prompt_tokens != null || step.completion_tokens != null
        ? `${step.prompt_tokens ?? "?"} → ${step.completion_tokens ?? "?"} tok`
        : "no tok info";
    const visionTag = step.use_vision ? " · VLM" : "";

    btn.innerHTML = `
      <div class="trace-step-btn-top">
        <span>${step.step_index}. ${escapeHtmlSafe(step.label || step.stage)}</span>
        <span class="trace-status-dot${statusCls}">${statusLabel}</span>
      </div>
      <div class="trace-step-btn-meta">
        <span>${escapeHtmlSafe(tokText)}${visionTag}</span>
        <span>${escapeHtmlSafe(formatDurationMs(step.latency_ms))}</span>
      </div>
    `;
    btn.addEventListener("click", () => {
      state.llm.selectedTraceStepIdx = idx;
      list.querySelectorAll(".trace-step-btn").forEach((b, bIdx) => {
        b.classList.toggle("active", bIdx === idx);
      });
      renderTraceStepDetail(step);
    });
    list.appendChild(btn);
  });

  renderTraceStepDetail(steps[state.llm.selectedTraceStepIdx]);
}

async function openTraceInspector({ url, title = "LLM Process Trace", liveRefresh = false }) {
  try {
    const res = await fetch(url);
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || "Trace not available");
    }
    const trace = await res.json();
    state.llm.activeTraceUrl = url;
    state.llm.selectedTraceStepIdx = 0;
    $("trace-modal-title").textContent = title;
    $("trace-refresh-btn").hidden = !liveRefresh;
    renderTraceModalData(trace);
    $("trace-modal").hidden = false;
  } catch (err) {
    showToast(err.message, true);
  }
}

function downloadActiveTraceJson() {
  const trace = state.llm.activeTrace;
  if (!trace) return;
  const slug = `${trace.kind || "llm"}_${trace.result_id || trace.job_id || "trace"}`.replace(/[^a-zA-Z0-9_-]+/g, "_");
  const blob = new Blob([JSON.stringify(trace, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${slug}_trace.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function displayNoteResult(note) {
  state.llm.currentNote = note;
  const imgs = (note.referenced_frames || []).length;
  $("notes-meta-label").textContent = `${note.preset} · ${note.chunk_count} chunk(s) · ${imgs} image(s) linked`;
  $("export-notes-btn").textContent = imgs > 0 ? "Export (.zip + images)" : "Export (.md)";
  $("view-notes-trace-btn").hidden = !note.has_trace;
  renderTraceSummaryBar($("notes-trace-summary-bar"), note.trace_summary);
  renderNotesMarkdown(note.markdown || "", note.session_id);
  $("notes-result-box").hidden = false;
}

async function startNotesGeneration() {
  const sid = activeNotesTargetSessionId();
  if (!sid) {
    showToast("Record or select a session first.", true);
    return;
  }
  const payload = {
    preset: $("note-preset-select").value,
    custom_instruction: $("note-custom-instruction").value.trim(),
    include_visuals: $("note-include-visuals").checked,
    embed_images: $("note-include-visuals").checked && $("note-embed-images").checked,
    consolidate: $("note-consolidate").checked,
    reasoning_effort: $("note-reasoning-effort").value,
    cooldown_sec: parseFloat($("note-cooldown-sec").value || "0"),
  };
  $("generate-notes-btn").disabled = true;
  $("cancel-notes-btn").hidden = false;
  $("notes-progress-box").hidden = false;
  $("notes-live-trace-btn").hidden = true;
  $("notes-progress-telemetry").hidden = true;
  $("notes-progress-telemetry").textContent = "";
  $("notes-status-text").textContent = "Starting notes job...";
  $("notes-progress-pct").textContent = "0%";
  $("notes-progress-fill").style.width = "0%";

  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/notes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Could not start notes job");
    state.llm.lastNotesJobId = data.job_id;
    pollNotesJob(data.job_id, sid);
  } catch (err) {
    $("generate-notes-btn").disabled = false;
    $("cancel-notes-btn").hidden = true;
    showToast(err.message, true);
  }
}

function pollNotesJob(llmJobId, sessionId) {
  if (state.llm.notesPollTimer) clearInterval(state.llm.notesPollTimer);
  state.llm.activeNotesJobId = llmJobId;

  const check = async () => {
    try {
      const res = await fetch(`/api/llm/jobs/${encodeURIComponent(llmJobId)}`);
      if (!res.ok) return;
      const job = await res.json();
      const pct = Math.round((job.progress || 0) * 100);
      $("notes-status-text").textContent = job.message || job.status;
      $("notes-progress-pct").textContent = `${pct}%`;
      $("notes-progress-fill").style.width = `${pct}%`;
      const tel = formatTraceTelemetryText(job.trace_summary);
      $("notes-progress-telemetry").textContent = tel;
      $("notes-progress-telemetry").hidden = !tel;
      $("notes-live-trace-btn").hidden = !(job.has_trace && job.trace_summary?.call_count > 0);

      if (job.status === "done") {
        clearInterval(state.llm.notesPollTimer);
        state.llm.notesPollTimer = null;
        state.llm.activeNotesJobId = null;
        $("generate-notes-btn").disabled = false;
        $("cancel-notes-btn").hidden = true;
        await refreshSessionNotes(sessionId);
        if (job.result) displayNoteResult(job.result);
        refreshStatus();
        showToast("Notes generated!");
      } else if (job.status === "cancelled" || job.status === "error") {
        clearInterval(state.llm.notesPollTimer);
        state.llm.notesPollTimer = null;
        state.llm.activeNotesJobId = null;
        $("generate-notes-btn").disabled = false;
        $("cancel-notes-btn").hidden = true;
        showToast(job.error || job.message || "Notes stopped", job.status === "error");
      }
    } catch {
      // Retry next tick
    }
  };
  check();
  state.llm.notesPollTimer = setInterval(check, 800);
}

async function cancelNotesGeneration() {
  if (!state.llm.activeNotesJobId) return;
  await fetch(`/api/llm/jobs/${encodeURIComponent(state.llm.activeNotesJobId)}/cancel`, {
    method: "POST",
  });
}

async function refreshSrtTranslations(jobId) {
  const sel = $("saved-translations-select");
  sel.innerHTML = '<option value="">Saved translations...</option>';
  state.llm.savedTranslations = [];
  if (!jobId) {
    $("srt-translated-box").hidden = true;
    state.llm.currentTranslation = null;
    return;
  }
  try {
    const res = await fetch(`/api/srt/jobs/${encodeURIComponent(jobId)}/translations`);
    if (!res.ok) return;
    const data = await res.json();
    const items = data.translations || [];
    state.llm.savedTranslations = items;
    for (const tr of items) {
      const opt = document.createElement("option");
      opt.value = tr.trans_id;
      opt.textContent = `${tr.target_language} (${tr.created_at})`;
      sel.appendChild(opt);
    }
    if (items.length > 0) {
      sel.value = items[0].trans_id;
      displayTranslationResult(items[0]);
    } else {
      $("srt-translated-box").hidden = true;
      state.llm.currentTranslation = null;
    }
  } catch {
    // Ignore saved translations load error
  }
}

function displayTranslationResult(tr) {
  state.llm.currentTranslation = tr;
  $("srt-translated-meta").textContent = `${tr.target_language} · ${tr.cue_count} cues · ${tr.used_frame_count || 0} frame(s)${tr.fallback_cues ? ` · ${tr.fallback_cues} fallback` : ""}`;
  $("view-translate-trace-btn").hidden = !tr.has_trace;
  renderTraceSummaryBar($("translate-trace-summary-bar"), tr.trace_summary);
  $("srt-translated-text").value = tr.srt_text || "";
  $("srt-translated-box").hidden = false;
}

async function startSrtTranslation() {
  const jobId = state.srt.activeJobId;
  if (!jobId) {
    showToast("Generate or select a completed SRT job first.", true);
    return;
  }
  const targetLang = $("srt-target-lang").value.trim();
  if (!targetLang) {
    showToast("Enter a target language (e.g. Spanish, Hindi).", true);
    return;
  }
  const payload = {
    target_language: targetLang,
    include_visuals: $("srt-translate-visuals").checked,
    bilingual: $("srt-translate-bilingual").checked,
    glossary: $("srt-glossary").value.trim(),
    reasoning_effort: $("srt-translate-reasoning").value,
    cooldown_sec: parseFloat($("srt-translate-cooldown-sec").value || "0"),
  };
  $("start-translate-srt-btn").disabled = true;
  $("cancel-translate-srt-btn").hidden = false;
  $("translate-progress-box").hidden = false;
  $("translate-live-trace-btn").hidden = true;
  $("translate-progress-telemetry").hidden = true;
  $("translate-progress-telemetry").textContent = "";
  $("translate-status-text").textContent = "Starting SRT translation...";
  $("translate-progress-pct").textContent = "0%";
  $("translate-progress-fill").style.width = "0%";

  try {
    const res = await fetch(`/api/srt/jobs/${encodeURIComponent(jobId)}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Could not start SRT translation");
    state.llm.lastTranslateJobId = data.job_id;
    pollTranslateJob(data.job_id, jobId);
  } catch (err) {
    $("start-translate-srt-btn").disabled = false;
    $("cancel-translate-srt-btn").hidden = true;
    showToast(err.message, true);
  }
}

function pollTranslateJob(llmJobId, srtJobId) {
  if (state.llm.translatePollTimer) clearInterval(state.llm.translatePollTimer);
  state.llm.activeTranslateJobId = llmJobId;

  const check = async () => {
    try {
      const res = await fetch(`/api/llm/jobs/${encodeURIComponent(llmJobId)}`);
      if (!res.ok) return;
      const job = await res.json();
      const pct = Math.round((job.progress || 0) * 100);
      $("translate-status-text").textContent = job.message || job.status;
      $("translate-progress-pct").textContent = `${pct}%`;
      $("translate-progress-fill").style.width = `${pct}%`;
      const tel = formatTraceTelemetryText(job.trace_summary);
      $("translate-progress-telemetry").textContent = tel;
      $("translate-progress-telemetry").hidden = !tel;
      $("translate-live-trace-btn").hidden = !(job.has_trace && job.trace_summary?.call_count > 0);

      if (job.status === "done") {
        clearInterval(state.llm.translatePollTimer);
        state.llm.translatePollTimer = null;
        state.llm.activeTranslateJobId = null;
        $("start-translate-srt-btn").disabled = false;
        $("cancel-translate-srt-btn").hidden = true;
        // Refresh frames in case lazy extraction ran before translation
        const jres = await fetch(`/api/srt/jobs/${encodeURIComponent(srtJobId)}`);
        if (jres.ok) {
          await applyLoadedSrtJob(await jres.json());
        }
        if (job.result) displayTranslationResult(job.result);
        refreshStatus();
        showToast("SRT translation complete!");
      } else if (job.status === "cancelled" || job.status === "error") {
        clearInterval(state.llm.translatePollTimer);
        state.llm.translatePollTimer = null;
        state.llm.activeTranslateJobId = null;
        $("start-translate-srt-btn").disabled = false;
        $("cancel-translate-srt-btn").hidden = true;
        showToast(job.error || job.message || "Translation stopped", job.status === "error");
      }
    } catch {
      // Retry next tick
    }
  };
  check();
  state.llm.translatePollTimer = setInterval(check, 800);
}

async function cancelSrtTranslation() {
  if (!state.llm.activeTranslateJobId) return;
  await fetch(`/api/llm/jobs/${encodeURIComponent(state.llm.activeTranslateJobId)}/cancel`, {
    method: "POST",
  });
}

/* --- Events --- */
function bindEvents() {
  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });

  // Mode / source changes
  document.querySelectorAll('input[name="capture-mode"], input[name="audio-source"]').forEach((el) => {
    el.addEventListener("change", updateCaptureModeUI);
  });

  $("refresh-devices-btn").addEventListener("click", refreshDevices);
  $("refresh-audio-apps-btn").addEventListener("click", refreshVisualTargets);
  $("refresh-targets-btn").addEventListener("click", refreshVisualTargets);
  $("visual-target-select").addEventListener("change", () => {
    syncSelectedVisualTarget();
    if (state.live.state !== "idle") sendVisualConfigUpdate();
  });
  $("visual-mode-select").addEventListener("change", () => {
    state.visual.mode = $("visual-mode-select").value;
    if (state.live.state !== "idle") {
      sendVisualConfigUpdate();
      if (state.live.capture_mode === "client" && state.visual.recording) {
        startClientVisualLoop();
      }
    }
    updateVisualControlsUI();
  });
  $("visual-record-btn").addEventListener("click", toggleVisualRecording);
  $("grab-frame-btn").addEventListener("click", grabManualFrame);
  $("toggle-visual-strip-btn").addEventListener("click", () => {
    state.visual.stripCollapsed = !state.visual.stripCollapsed;
    renderLiveVisualStrip();
  });
  $("dedupe-frames-btn").addEventListener("click", async () => {
    const sid =
      state.viewingSessionId !== "__live__"
        ? state.viewingSessionId
        : state.live.session?.session_id;
    if (!sid) return;
    const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}/frames/dedupe`, { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      state.visual.frames = data.frames || [];
      renderLiveVisualStrip();
      showToast(`Removed ${data.removed} duplicate frame(s)`);
    }
  });
  $("lightbox-close-btn").addEventListener("click", () => { $("frame-lightbox").hidden = true; });
  $("lightbox-backdrop").addEventListener("click", () => { $("frame-lightbox").hidden = true; });

  $("start-stop-btn").addEventListener("click", toggleStartStop);
  $("pause-resume-btn").addEventListener("click", togglePauseResume);
  $("copy-btn").addEventListener("click", copyTranscript);
  $("clear-btn").addEventListener("click", clearTranscriptView);

  document.querySelectorAll(".export-btn").forEach((btn) => {
    btn.addEventListener("click", () => exportCurrentSession(btn.dataset.fmt));
  });

  // Live VAD slider updates
  let vadTimer = null;
  const sendVadUpdate = () => {
    const vad = readVadFromInputs();
    $("val-threshold").textContent = vad.energy_threshold.toFixed(3);
    updateThresholdMarker(vad.energy_threshold);
    $("val-silence").textContent = `${vad.silence_gap_sec.toFixed(1)}s`;
    $("val-min-speech").textContent = `${vad.min_speech_sec.toFixed(2)}s`;
    $("val-max-chunk").textContent = `${Math.round(vad.max_chunk_sec)}s`;
    clearTimeout(vadTimer);
    vadTimer = setTimeout(() => {
      if (state.ws && state.ws.readyState === WebSocket.OPEN && state.live.state !== "idle") {
        state.ws.send(JSON.stringify({ action: "update_config", vad }));
      }
    }, 120);
  };
  ["vad-threshold", "vad-silence", "vad-min-speech", "vad-max-chunk"].forEach((id) => {
    $(id).addEventListener("input", sendVadUpdate);
  });

  // Sessions selector
  $("session-select").addEventListener("change", async (e) => {
    const val = e.target.value;
    if (val === "__live__") {
      state.viewingSessionId = "__live__";
      if (state.live.session) {
        await loadSessionData(state.live.session.session_id, { intoLiveView: true });
      } else {
        state.segments = [];
        state.visual.frames = [];
        state.live.nameOwnerSessionId = null;
        if ($("session-name-input")) $("session-name-input").value = "";
        renderTranscript();
        renderLiveVisualStrip();
      }
      return;
    }

    const isLiveElsewhere = (state.live.activeSessions || []).some((s) => s.session_id === val);
    if (isLiveElsewhere && state.live.state === "idle" && state.ws?.readyState === WebSocket.OPEN) {
      state.viewingSessionId = "__live__";
      $("session-select").value = "__live__";
      state.ws.send(JSON.stringify({ action: "subscribe", session_id: val }));
      await loadSessionData(val, { intoLiveView: true });
      return;
    }

    state.viewingSessionId = val;
    await loadSessionData(val, { intoLiveView: false });
  });

  const sessionNameInput = $("session-name-input");
  sessionNameInput.addEventListener("change", () => {
    if (activeEditableSessionId()) {
      commitSessionName();
    }
  });
  sessionNameInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      if (activeEditableSessionId()) {
        commitSessionName();
      }
      sessionNameInput.blur();
    }
  });

  // Model select & unload
  $("stt-model-select").addEventListener("change", async () => {
    const sel = $("stt-model-select");
    const chosenId = sel.value;
    if (!chosenId) return;
    sel.disabled = true;
    try {
      const res = await fetch("/api/model/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: chosenId }),
      });
      const data = await res.json();
      if (!res.ok) {
        await refreshStatus();
        showToast(data.detail || "Could not switch model", true);
        return;
      }
      updateModelBadge(data);
      const shortName = chosenId.split("/").pop();
      showToast(
        data.cached
          ? `Switched to ${shortName}`
          : `Switched to ${shortName} (downloads into HF cache on first run)`
      );
    } catch (err) {
      await refreshStatus();
      showToast(`Model switch failed: ${err.message}`, true);
    } finally {
      sel.disabled = state.live.activeCount > 0;
    }
  });

  $("unload-model-btn").addEventListener("click", async () => {
    const res = await fetch("/api/model/unload", { method: "POST" });
    if (res.ok) {
      updateModelBadge(await res.json());
      showToast("Model unloaded from memory");
    } else {
      const err = await res.json();
      showToast(err.detail || "Could not unload model", true);
    }
  });

  // Cache manager
  $("cache-btn").addEventListener("click", async () => {
    await refreshStatus();
    $("cache-panel").hidden = !$("cache-panel").hidden;
  });
  $("close-cache-btn").addEventListener("click", () => {
    $("cache-panel").hidden = true;
  });
  document.querySelectorAll("[data-clear-scope]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const scope = btn.dataset.clearScope;
      const res = await fetch("/api/cache/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scope }),
      });
      const data = await res.json();
      if (scope !== "uploads_and_jobs") {
        if (state.live.state === "idle") {
          state.live.lastSessionId = null;
        }
        if (state.viewingSessionId !== "__live__") {
          state.viewingSessionId = "__live__";
          state.segments = [];
          state.visual.frames = [];
          renderTranscript();
          renderLiveVisualStrip();
        }
      }
      updateCacheUI(data.stats);
      await refreshSessions();
      showToast(`Cleared ${data.removed_items} item(s) (${formatBytes(data.removed_bytes)})`);
    });
  });

  // SRT controls
  const dropZone = $("drop-zone");
  const fileInput = $("srt-file-input");
  fileInput.addEventListener("change", () => setSelectedSrtFile(fileInput.files[0] || null));
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      setSelectedSrtFile(e.dataTransfer.files[0]);
    }
  });
  $("upload-srt-btn").addEventListener("click", startUploadSrt);
  $("local-srt-btn").addEventListener("click", startLocalSrt);
  $("copy-srt-btn").addEventListener("click", () =>
    copyStringToClipboard($("srt-output-text").value, "SRT copied")
  );
  $("download-srt-btn").addEventListener("click", () => {
    if (state.srt.activeJobId) {
      window.location.href = withClientIdQuery(
        `/api/srt/jobs/${encodeURIComponent(state.srt.activeJobId)}/download`
      );
    }
  });

  // Phase 2 Notes & Summary events
  $("toggle-notes-panel-btn").addEventListener("click", async () => {
    const panel = $("notes-panel");
    panel.hidden = !panel.hidden;
    if (!panel.hidden) {
      await loadLlmEndpointConfig();
      await checkLlmStatus({ silent: true });
      const sid = activeNotesTargetSessionId();
      if (sid) await refreshSessionNotes(sid);
    }
  });
  $("close-notes-panel-btn").addEventListener("click", () => {
    $("notes-panel").hidden = true;
  });
  $("toggle-llm-config-btn").addEventListener("click", async () => {
    const box = $("llm-config-box");
    box.hidden = !box.hidden;
    if (!box.hidden) {
      await loadLlmEndpointConfig();
    }
  });
  $("save-llm-config-btn").addEventListener("click", () => saveLlmEndpointConfig({ clearApiKey: false }));
  $("clear-llm-key-btn").addEventListener("click", () => saveLlmEndpointConfig({ clearApiKey: true }));
  $("check-llm-btn").addEventListener("click", () => checkLlmStatus({ silent: false }));
  $("note-include-visuals").addEventListener("change", () => {
    const enabled = $("note-include-visuals").checked;
    $("note-embed-images").disabled = !enabled;
    if (!enabled) $("note-embed-images").checked = false;
  });
  $("generate-notes-btn").addEventListener("click", startNotesGeneration);
  $("cancel-notes-btn").addEventListener("click", cancelNotesGeneration);
  $("saved-notes-select").addEventListener("change", () => {
    const id = $("saved-notes-select").value;
    const found = (state.llm.savedNotes || []).find((n) => n.note_id === id);
    if (found) displayNoteResult(found);
  });
  $("copy-notes-btn").addEventListener("click", () => {
    if (state.llm.currentNote?.markdown) {
      copyStringToClipboard(state.llm.currentNote.markdown, "Markdown notes copied");
    }
  });
  $("export-notes-btn").addEventListener("click", () => {
    const note = state.llm.currentNote;
    if (!note) return;
    window.location.href = withClientIdQuery(
      `/api/sessions/${encodeURIComponent(note.session_id)}/notes/${encodeURIComponent(note.note_id)}/export`
    );
  });
  $("export-notes-html-btn").addEventListener("click", () => {
    const note = state.llm.currentNote;
    if (!note) return;
    window.location.href = withClientIdQuery(
      `/api/sessions/${encodeURIComponent(note.session_id)}/notes/${encodeURIComponent(note.note_id)}/export?fmt=html`
    );
  });
  $("view-notes-trace-btn").addEventListener("click", () => {
    const note = state.llm.currentNote;
    if (!note?.has_trace) return;
    openTraceInspector({
      url: `/api/sessions/${encodeURIComponent(note.session_id)}/notes/${encodeURIComponent(note.note_id)}/trace`,
      title: `LLM Trace · Notes (${note.preset})`,
    });
  });
  $("notes-live-trace-btn").addEventListener("click", () => {
    const jid = state.llm.activeNotesJobId || state.llm.lastNotesJobId;
    if (!jid) return;
    openTraceInspector({
      url: `/api/llm/jobs/${encodeURIComponent(jid)}/trace`,
      title: "LLM Trace · Live Notes Run",
      liveRefresh: true,
    });
  });

  // Phase 2 SRT Translation events
  $("srt-job-select").addEventListener("change", async () => {
    const jobId = $("srt-job-select").value;
    if (!jobId) return;
    const res = await fetch(`/api/srt/jobs/${encodeURIComponent(jobId)}`);
    if (res.ok) {
      const job = await res.json();
      state.srt.activeJobId = job.job_id;
      await applyLoadedSrtJob(job);
    }
  });
  $("toggle-srt-translate-btn").addEventListener("click", () => {
    const panel = $("srt-translate-panel");
    panel.hidden = !panel.hidden;
  });
  $("close-srt-translate-btn").addEventListener("click", () => {
    $("srt-translate-panel").hidden = true;
  });
  $("start-translate-srt-btn").addEventListener("click", startSrtTranslation);
  $("cancel-translate-srt-btn").addEventListener("click", cancelSrtTranslation);
  $("saved-translations-select").addEventListener("change", () => {
    const tid = $("saved-translations-select").value;
    const found = (state.llm.savedTranslations || []).find((t) => t.trans_id === tid);
    if (found) displayTranslationResult(found);
  });
  $("copy-translated-srt-btn").addEventListener("click", () => {
    copyStringToClipboard($("srt-translated-text").value, "Translated SRT copied");
  });
  $("download-translated-srt-btn").addEventListener("click", () => {
    const tr = state.llm.currentTranslation;
    if (tr) {
      window.location.href = withClientIdQuery(
        `/api/srt/jobs/${encodeURIComponent(tr.job_id)}/translations/${encodeURIComponent(tr.trans_id)}/download`
      );
    }
  });
  $("view-translate-trace-btn").addEventListener("click", () => {
    const tr = state.llm.currentTranslation;
    if (!tr?.has_trace) return;
    openTraceInspector({
      url: `/api/srt/jobs/${encodeURIComponent(tr.job_id)}/translations/${encodeURIComponent(tr.trans_id)}/trace`,
      title: `LLM Trace · ${tr.target_language} Translation`,
    });
  });
  $("translate-live-trace-btn").addEventListener("click", () => {
    const jid = state.llm.activeTranslateJobId || state.llm.lastTranslateJobId;
    if (!jid) return;
    openTraceInspector({
      url: `/api/llm/jobs/${encodeURIComponent(jid)}/trace`,
      title: "LLM Trace · Live Translation Run",
      liveRefresh: true,
    });
  });

  // Trace modal controls
  $("trace-close-btn").addEventListener("click", () => {
    $("trace-modal").hidden = true;
  });
  $("trace-maximize-btn").addEventListener("click", () => {
    const dlg = $("trace-dialog");
    const max = dlg.classList.toggle("maximized");
    $("trace-maximize-btn").textContent = max ? "Restore" : "Expand";
  });
  $("trace-backdrop").addEventListener("click", () => {
    $("trace-modal").hidden = true;
  });
  $("trace-download-btn").addEventListener("click", downloadActiveTraceJson);
  $("trace-refresh-btn").addEventListener("click", async () => {
    if (!state.llm.activeTraceUrl) return;
    try {
      const res = await fetch(state.llm.activeTraceUrl);
      if (res.ok) renderTraceModalData(await res.json());
    } catch {
      // Ignore refresh failure
    }
  });

  // Global keyboard shortcuts (disabled while typing in inputs/textareas/selects)
  window.addEventListener("keydown", (event) => {
    const tag = (event.target && event.target.tagName) || "";
    if (tag === "INPUT" && event.target.type === "text") return;
    if (tag === "TEXTAREA" || tag === "SELECT") return;

    if (matchesShortcut(event, state.shortcuts.start_stop)) {
      event.preventDefault();
      toggleStartStop();
    } else if (matchesShortcut(event, state.shortcuts.pause_resume)) {
      event.preventDefault();
      togglePauseResume();
    } else if (matchesShortcut(event, state.shortcuts.copy_transcript)) {
      event.preventDefault();
      copyTranscript();
    } else if (matchesShortcut(event, state.shortcuts.clear_view)) {
      event.preventDefault();
      clearTranscriptView();
    } else if (matchesShortcut(event, state.shortcuts.grab_frame)) {
      event.preventDefault();
      grabManualFrame();
    } else if (matchesShortcut(event, state.shortcuts.toggle_visual)) {
      event.preventDefault();
      toggleVisualRecording();
    } else if (event.key === "Escape" && !$("frame-lightbox").hidden) {
      $("frame-lightbox").hidden = true;
    } else if (event.key === "Escape" && !$("trace-modal").hidden) {
      $("trace-modal").hidden = true;
    }
  });
}

init();
