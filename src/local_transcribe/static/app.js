/* local-transcribe zero-build frontend */

const state = {
  config: null,
  ws: null,
  live: {
    state: "idle", // idle | recording | paused
    capture_mode: null,
    source_type: null,
    session: null,
    lastSessionId: null,
  },
  viewingSessionId: "__live__",
  segments: [],
  shortcuts: {
    start_stop: "Alt+S",
    pause_resume: "Alt+P",
    copy_transcript: "Alt+C",
    clear_view: "Alt+X",
  },
  clientAudio: {
    ctx: null,
    workletNode: null,
    streams: [],
  },
  srt: {
    selectedFile: null,
    activeJobId: null,
    pollTimer: null,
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
}

/* --- Init & Config --- */
async function init() {
  bindEvents();
  await loadConfig();
  await refreshStatus();
  await refreshDevices();
  await refreshSessions();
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
  const label = model.loading
    ? "Model: loading..."
    : model.loaded
      ? `Model loaded (${model.model_id.split("/").pop()})`
      : `Model standby (${model.model_id.split("/").pop()})`;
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

async function refreshSessions() {
  try {
    const res = await fetch("/api/sessions");
    const data = await res.json();
    const sel = $("session-select");
    const prev = sel.value;
    sel.innerHTML = '<option value="__live__">Current Live Session</option>';
    for (const s of data.sessions || []) {
      const opt = document.createElement("option");
      opt.value = s.session_id;
      opt.textContent = `${s.created_at} (${s.capture_mode}/${s.source_type} · ${s.segment_count})`;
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
  const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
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
    } else if (msg.type === "meter") {
      handleMeter(msg);
    } else if (msg.type === "model") {
      updateModelBadge(msg);
    } else if (msg.type === "error") {
      showToast(msg.message, true);
    }
  };

  ws.onclose = () => {
    stopClientAudioCapture();
    setTimeout(connectWebSocket, 1500);
  };
}

function handleLiveState(msg) {
  const prevSessionId = state.live.session?.session_id || state.live.lastSessionId;
  state.live = {
    state: msg.state,
    capture_mode: msg.capture_mode,
    source_type: msg.source_type,
    session: msg.session,
    lastSessionId: msg.session?.session_id || prevSessionId,
  };
  if (msg.vad) {
    applyVadValuesToInputs(msg.vad);
  }

  const pill = $("active-capture-pill");
  const pillText = $("active-capture-label");
  pill.className = "capture-pill";

  if (msg.state === "idle") {
    pill.classList.add("capture-idle");
    pillText.textContent = "IDLE — NO ACTIVE CAPTURE";
    $("start-stop-btn").classList.remove("recording");
    $("start-stop-label").textContent = "Start";
    $("pause-resume-btn").disabled = true;
    $("pause-resume-label").textContent = "Pause";
    stopClientAudioCapture();
    handleMeter({ rms: 0, is_speech: false });
    refreshStatus();
    refreshSessions();
  } else {
    const isClient = msg.capture_mode === "client";
    pill.classList.add(isClient ? "capture-client" : "capture-server");
    if (msg.state === "paused") {
      pill.classList.add("capture-paused");
    }
    const where = isClient ? "THIS BROWSER (CLIENT)" : "SERVER MAC (HOST)";
    const src = (msg.source_type || "").toUpperCase();
    const stateTag = msg.state === "paused" ? " [PAUSED]" : "";
    pillText.textContent = `CAPTURING ON ${where} · ${src}${stateTag}`;

    $("start-stop-btn").classList.add("recording");
    $("start-stop-label").textContent = "Stop";
    $("pause-resume-btn").disabled = false;
    $("pause-resume-label").textContent = msg.state === "paused" ? "Resume" : "Pause";
  }

  updateCaptureModeUI();
}

function handleNewSegment(msg) {
  if (state.viewingSessionId !== "__live__") return;
  state.segments.push(msg.segment);
  renderTranscript();
}

function handleMeter(msg) {
  const pct = Math.min(100, (msg.rms / 0.12) * 100);
  $("meter-bar").style.width = `${pct}%`;
  const badge = $("speech-indicator");
  badge.textContent = msg.is_speech ? "Speech" : "Silent";
  badge.classList.toggle("active", Boolean(msg.is_speech));
}

function updateCaptureModeUI() {
  const mode = selectedMode();
  const isIdle = state.live.state === "idle";
  const insecureBrowser = mode === "client" && !window.isSecureContext;

  $("client-source-hint").hidden = mode !== "client";
  $("server-device-box").hidden = mode !== "server";
  $("insecure-context-banner").hidden = !insecureBrowser;

  document.querySelectorAll('input[name="capture-mode"], input[name="audio-source"]').forEach((el) => {
    el.disabled = !isIdle;
  });
  $("server-device-select").disabled = !isIdle;

  $("start-stop-btn").disabled = isIdle && insecureBrowser;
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
  renderTranscript();

  state.ws.send(
    JSON.stringify({
      action: "start",
      mode,
      source,
      device_id: $("server-device-select").value || null,
      vad,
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
        systemAudio: "include",
      },
    });
    // Drop video track immediately; only audio is needed
    displayStream.getVideoTracks().forEach((t) => t.stop());
    if (displayStream.getAudioTracks().length === 0) {
      streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
      throw new Error("No audio track shared. Check 'Also share system audio'.");
    }
    streams.push(displayStream);
  }

  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
  const workletNode = new AudioWorkletNode(ctx, "pcm16-downsample-processor", {
    processorOptions: { targetSampleRate: 16000 },
  });

  // Web Audio sums multiple sources connected to the same input node
  const mixerGain = ctx.createGain();
  mixerGain.gain.value = streams.length > 1 ? 0.65 : 1.0;

  for (const s of streams) {
    const srcNode = ctx.createMediaStreamSource(s);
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
    ts.textContent = seg.wall_time || seg.elapsed_clock || "";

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
  window.location.href = `/api/sessions/${encodeURIComponent(sid)}/export?fmt=${fmt}&timestamps=${includeTs}`;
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
  $("upload-srt-btn").disabled = true;
  $("srt-progress-box").hidden = false;
  $("srt-status-text").textContent = "Uploading to ./.cache/uploads/...";
  $("srt-progress-pct").textContent = "0%";
  $("srt-progress-fill").style.width = "0%";

  try {
    const res = await fetch("/api/srt/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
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
  $("srt-progress-box").hidden = false;
  $("srt-status-text").textContent = "Starting local SRT job...";
  try {
    const res = await fetch("/api/srt/local", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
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
        $("srt-output-text").value = job.srt_text || "";
        $("srt-filename-badge").textContent = job.source_name;
        $("copy-srt-btn").disabled = !job.srt_text;
        $("download-srt-btn").disabled = !job.has_output;
        $("upload-srt-btn").disabled = !state.srt.selectedFile;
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
  document.querySelectorAll('input[name="capture-mode"]').forEach((el) => {
    el.addEventListener("change", updateCaptureModeUI);
  });

  $("refresh-devices-btn").addEventListener("click", refreshDevices);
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
    state.viewingSessionId = val;
    if (val === "__live__") {
      if (state.live.session) {
        const res = await fetch(`/api/sessions/${encodeURIComponent(state.live.session.session_id)}`);
        const data = await res.json();
        state.segments = data.segments || [];
      } else {
        state.segments = [];
      }
      renderTranscript();
      return;
    }
    const res = await fetch(`/api/sessions/${encodeURIComponent(val)}`);
    if (res.ok) {
      const data = await res.json();
      state.segments = data.segments || [];
      renderTranscript();
    }
  });

  // Model unload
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
          renderTranscript();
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
      window.location.href = `/api/srt/jobs/${encodeURIComponent(state.srt.activeJobId)}/download`;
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
    }
  });
}

init();
