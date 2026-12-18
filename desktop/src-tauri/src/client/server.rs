use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use reqwest::multipart;
use serde::Serialize;
use serde_json::{json, Value};
use tauri::async_runtime::JoinHandle;
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, Mutex};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMsg;

use crate::audio::{self, AudioCaptureHandle};
use crate::config::{
    is_valid_client_id, load_settings, normalize_server_url, save_settings, CaptureMode,
    DesktopSettings, MicGateBehavior,
};
use crate::visual;

#[derive(Debug, Clone, Serialize)]
pub struct DesktopRuntimeState {
    pub app_version: String,
    pub log_path: Option<String>,
    pub platform: String,
    pub connected: bool,
    pub server_url: String,
    pub session_id: Option<String>,
    pub session_state: String,
    pub mode: CaptureMode,
    pub mic_armed: bool,
    pub auto_visual: bool,
    pub frame_count: usize,
    pub elapsed_ms: u64,
    pub last_error: Option<String>,
    pub settings: DesktopSettings,
}

struct InnerState {
    connected: bool,
    session_id: Option<String>,
    session_state: String,
    mode: CaptureMode,
    mic_armed: bool,
    auto_visual: bool,
    frame_count: usize,
    started_instant: Option<Instant>,
    paused_started: Option<Instant>,
    paused_total: Duration,
    last_error: Option<String>,
    settings: DesktopSettings,
    ws_tx: Option<mpsc::Sender<WsMsg>>,
    ws_generation: u64,
    audio_handle: Option<Box<dyn AudioCaptureHandle>>,
    visual_task: Option<JoinHandle<()>>,
}

impl InnerState {
    fn elapsed_ms(&self) -> u64 {
        if self.session_state == "idle" {
            return 0;
        }
        let Some(started) = self.started_instant else {
            return 0;
        };
        let total = if self.session_state == "paused" {
            self.paused_started
                .map(|p| p.saturating_duration_since(started))
                .unwrap_or_else(|| started.elapsed())
        } else {
            started.elapsed()
        };
        total.saturating_sub(self.paused_total).as_millis() as u64
    }

    fn snapshot(&self) -> DesktopRuntimeState {
        DesktopRuntimeState {
            app_version: env!("CARGO_PKG_VERSION").to_string(),
            log_path: crate::diag::log_path_string(),
            platform: std::env::consts::OS.to_string(),
            connected: self.connected,
            server_url: self.settings.server_url.clone(),
            session_id: self.session_id.clone(),
            session_state: self.session_state.clone(),
            mode: self.mode,
            mic_armed: self.mic_armed,
            auto_visual: self.auto_visual,
            frame_count: self.frame_count,
            elapsed_ms: self.elapsed_ms(),
            last_error: self.last_error.clone(),
            settings: self.settings.clone(),
        }
    }
}

#[derive(Clone)]
pub struct BackendManager {
    app: AppHandle,
    http: reqwest::Client,
    inner: Arc<Mutex<InnerState>>,
}

impl BackendManager {
    pub fn new(app: AppHandle) -> Self {
        let settings = load_settings(&app);
        let default_mode = settings.mode;
        let default_armed = default_mode == CaptureMode::Meeting;
        let auto_visual = settings.auto_visual;

        let inner = InnerState {
            connected: false,
            session_id: None,
            session_state: "idle".to_string(),
            mode: default_mode,
            mic_armed: default_armed,
            auto_visual,
            frame_count: 0,
            started_instant: None,
            paused_started: None,
            paused_total: Duration::ZERO,
            last_error: None,
            settings,
            ws_tx: None,
            ws_generation: 0,
            audio_handle: None,
            visual_task: None,
        };

        Self {
            app,
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            inner: Arc::new(Mutex::new(inner)),
        }
    }

    pub fn start_background_tasks(&self) {
        let mgr = self.clone();
        tauri::async_runtime::spawn(async move {
            mgr.ws_connection_loop().await;
        });

        let timer_mgr = self.clone();
        tauri::async_runtime::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(1));
            loop {
                interval.tick().await;
                let should_emit = {
                    let guard = timer_mgr.inner.lock().await;
                    guard.session_state == "recording"
                };
                if should_emit {
                    timer_mgr.emit_state().await;
                }
            }
        });
    }

    pub async fn snapshot(&self) -> DesktopRuntimeState {
        self.inner.lock().await.snapshot()
    }

    pub async fn client_id(&self) -> String {
        self.inner.lock().await.settings.client_id.clone()
    }

    pub async fn emit_state(&self) {
        let snap = self.snapshot().await;
        let _ = self.app.emit("desktop:state", snap);
    }

    fn ws_url_for(http_url: &str, client_id: &str) -> String {
        let base = normalize_server_url(http_url);
        let ws_base = if let Some(rest) = base.strip_prefix("https://") {
            format!("wss://{rest}/ws/live")
        } else if let Some(rest) = base.strip_prefix("http://") {
            format!("ws://{rest}/ws/live")
        } else {
            format!("ws://{base}/ws/live")
        };
        if client_id.is_empty() {
            ws_base
        } else {
            format!("{ws_base}?client_id={client_id}")
        }
    }

    async fn ws_connection_loop(&self) {
        loop {
            let (server_url, client_id, generation) = {
                let mut g = self.inner.lock().await;
                g.ws_generation += 1;
                (
                    g.settings.server_url.clone(),
                    g.settings.client_id.clone(),
                    g.ws_generation,
                )
            };

            let ws_url = Self::ws_url_for(&server_url, &client_id);
            match connect_async(&ws_url).await {
                Ok((ws_stream, _)) => {
                    let (mut write, mut read) = ws_stream.split();
                    let (tx, mut rx) = mpsc::channel::<WsMsg>(256);

                    {
                        let mut g = self.inner.lock().await;
                        if g.ws_generation != generation {
                            continue;
                        }
                        g.connected = true;
                        g.last_error = None;
                        g.ws_tx = Some(tx);
                    }
                    self.emit_state().await;

                    let write_task = tokio::spawn(async move {
                        while let Some(msg) = rx.recv().await {
                            if write.send(msg).await.is_err() {
                                break;
                            }
                        }
                    });

                    while let Some(incoming) = read.next().await {
                        {
                            let g = self.inner.lock().await;
                            if g.ws_generation != generation {
                                break;
                            }
                        }
                        match incoming {
                            Ok(WsMsg::Text(text)) => {
                                self.handle_server_json(&text).await;
                            }
                            Ok(WsMsg::Close(_)) => break,
                            Err(_) => break,
                            _ => {}
                        }
                    }

                    write_task.abort();
                    self.handle_ws_disconnected(generation).await;
                }
                Err(err) => {
                    let mut g = self.inner.lock().await;
                    if g.ws_generation == generation {
                        g.connected = false;
                        g.ws_tx = None;
                        g.last_error = Some(format!("Server offline ({server_url}): {err}"));
                    }
                    drop(g);
                    self.emit_state().await;
                }
            }

            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    async fn handle_ws_disconnected(&self, generation: u64) {
        let mut handle_to_stop: Option<Box<dyn AudioCaptureHandle>> = None;
        let mut visual_to_abort: Option<JoinHandle<()>> = None;
        let mut was_active = false;

        {
            let mut g = self.inner.lock().await;
            if g.ws_generation != generation {
                return;
            }
            g.connected = false;
            g.ws_tx = None;
            if g.session_state != "idle" {
                was_active = true;
                g.session_state = "idle".to_string();
                g.session_id = None;
                g.started_instant = None;
                g.paused_started = None;
                g.paused_total = Duration::ZERO;
                g.last_error = Some("Connection to Mac server dropped; session stopped.".to_string());
                handle_to_stop = g.audio_handle.take();
                visual_to_abort = g.visual_task.take();
            }
        }

        if let Some(v) = visual_to_abort {
            v.abort();
        }
        if let Some(handle) = handle_to_stop {
            tokio::task::spawn_blocking(move || handle.stop()).await.ok();
        }
        if was_active {
            let _ = self.app.emit(
                "backend:error",
                json!({"message": "Connection to Mac server dropped; live capture stopped."}),
            );
        }
        self.emit_state().await;
    }

    async fn handle_server_json(&self, text: &str) {
        let Ok(payload) = serde_json::from_str::<Value>(text) else {
            return;
        };
        let msg_type = payload.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match msg_type {
            "state" => {
                let server_state = payload
                    .get("state")
                    .and_then(|v| v.as_str())
                    .unwrap_or("idle");
                let server_sid = payload
                    .get("session")
                    .and_then(|s| s.get("session_id"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let frame_count = payload
                    .get("visual")
                    .and_then(|v| v.get("frame_count"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;

                let mut handle_to_stop: Option<Box<dyn AudioCaptureHandle>> = None;
                let mut visual_to_abort: Option<JoinHandle<()>> = None;

                {
                    let mut g = self.inner.lock().await;
                    let capture_mode = payload
                        .get("capture_mode")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");

                    // Only bind client capture state if this socket owns a client session or went idle
                    if server_state == "idle" {
                        if g.session_state != "idle" {
                            g.session_state = "idle".to_string();
                            g.session_id = None;
                            g.started_instant = None;
                            g.paused_started = None;
                            g.paused_total = Duration::ZERO;
                            handle_to_stop = g.audio_handle.take();
                            visual_to_abort = g.visual_task.take();
                        }
                    } else if capture_mode == "client" && g.audio_handle.is_some() {
                        g.session_id = server_sid;
                        g.frame_count = frame_count;
                        if server_state == "paused" && g.session_state != "paused" {
                            g.paused_started = Some(Instant::now());
                        } else if server_state == "recording" && g.session_state == "paused" {
                            if let Some(ps) = g.paused_started.take() {
                                g.paused_total += ps.elapsed();
                            }
                        }
                        g.session_state = server_state.to_string();
                    }
                }

                if let Some(v) = visual_to_abort {
                    v.abort();
                }
                if let Some(h) = handle_to_stop {
                    tokio::task::spawn_blocking(move || h.stop()).await.ok();
                }

                let _ = self.app.emit("backend:state", payload);
                self.emit_state().await;
            }
            "segment" => {
                let _ = self.app.emit("backend:segment", payload);
            }
            "frame" => {
                {
                    let mut g = self.inner.lock().await;
                    if let Some(idx) = payload
                        .get("frame")
                        .and_then(|f| f.get("index"))
                        .and_then(|v| v.as_u64())
                    {
                        g.frame_count = g.frame_count.max(idx as usize);
                    } else {
                        g.frame_count += 1;
                    }
                }
                let _ = self.app.emit("backend:frame", payload);
                self.emit_state().await;
            }
            "model" => {
                let _ = self.app.emit("backend:model", payload);
            }
            "error" => {
                let msg = payload
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Server error")
                    .to_string();
                {
                    let mut g = self.inner.lock().await;
                    g.last_error = Some(msg);
                }
                let _ = self.app.emit("backend:error", payload);
                self.emit_state().await;
            }
            _ => {}
        }
    }

    async fn send_ws_json(&self, value: Value) -> Result<(), String> {
        let tx = {
            let g = self.inner.lock().await;
            g.ws_tx.clone()
        };
        let Some(tx) = tx else {
            return Err("Not connected to Mac server.".to_string());
        };
        tx.send(WsMsg::Text(value.to_string().into()))
            .await
            .map_err(|_| "WebSocket connection closed.".to_string())
    }

    pub async fn set_server_url(&self, raw_url: String) -> Result<DesktopRuntimeState, String> {
        let normalized = normalize_server_url(&raw_url);
        let is_active = {
            let g = self.inner.lock().await;
            g.session_state != "idle"
        };
        if is_active {
            return Err("Stop the active capture session before switching servers.".to_string());
        }

        {
            let mut g = self.inner.lock().await;
            g.settings.server_url = normalized.clone();
            if !g
                .settings
                .saved_servers
                .iter()
                .any(|s| s.url == normalized)
            {
                g.settings.saved_servers.push(crate::config::ServerProfile {
                    name: normalized
                        .trim_start_matches("http://")
                        .trim_start_matches("https://")
                        .to_string(),
                    url: normalized.clone(),
                });
            }
            g.ws_generation += 1;
            g.ws_tx = None;
            g.connected = false;
            save_settings(&self.app, &g.settings)?;
        }

        // Trigger fresh loop iteration
        let mgr = self.clone();
        tauri::async_runtime::spawn(async move {
            mgr.ws_connection_loop().await;
        });

        Ok(self.snapshot().await)
    }

    pub async fn set_mode(&self, mode: CaptureMode) -> Result<DesktopRuntimeState, String> {
        let default_armed = mode == CaptureMode::Meeting;
        let (is_active, handle_armed_ref) = {
            let mut g = self.inner.lock().await;
            g.mode = mode;
            g.settings.mode = mode;
            g.mic_armed = default_armed;
            save_settings(&self.app, &g.settings)?;
            if let Some(ref handle) = g.audio_handle {
                handle.set_mic_armed(default_armed);
            }
            (g.session_state != "idle", default_armed)
        };

        if is_active {
            let source = if handle_armed_ref { "both" } else { "system" };
            let _ = self
                .send_ws_json(json!({ "action": "update_source", "source": source }))
                .await;
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn set_mic_armed(&self, armed: bool) -> Result<DesktopRuntimeState, String> {
        let is_active = {
            let mut g = self.inner.lock().await;
            if g.mic_armed == armed {
                return Ok(g.snapshot());
            }
            g.mic_armed = armed;
            if let Some(ref handle) = g.audio_handle {
                handle.set_mic_armed(armed);
            }
            g.session_state != "idle"
        };

        if is_active {
            let source = if armed { "both" } else { "system" };
            let _ = self
                .send_ws_json(json!({ "action": "update_source", "source": source }))
                .await;
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn toggle_mic_armed(&self) -> Result<DesktopRuntimeState, String> {
        let current = self.inner.lock().await.mic_armed;
        self.set_mic_armed(!current).await
    }

    pub async fn start_session(&self, session_name: Option<String>) -> Result<DesktopRuntimeState, String> {
        let (ws_tx, settings, mic_armed, auto_visual, already_active) = {
            let g = self.inner.lock().await;
            (
                g.ws_tx.clone(),
                g.settings.clone(),
                g.mic_armed,
                g.auto_visual,
                g.session_state != "idle",
            )
        };

        if already_active {
            return Ok(self.snapshot().await);
        }
        let Some(ws_tx) = ws_tx else {
            return Err(format!(
                "Cannot start: not connected to server ({}).",
                settings.server_url
            ));
        };

        let app_for_meter = self.app.clone();
        let app_for_err = self.app.clone();
        let tx_for_audio = ws_tx.clone();
        crate::diag::log("[server] start_session spawning platform capture");

        let capture_handle = tokio::task::spawn_blocking(move || {
            audio::start_platform_capture(
                settings.mic_device_name.clone(),
                settings.audio_app.clone(),
                mic_armed,
                settings.mic_vad_enabled,
                settings.mic_vad_threshold,
                Box::new(move |pcm16| {
                    let _ = tx_for_audio.try_send(WsMsg::Binary(pcm16.into()));
                }),
                Box::new(move |meter| {
                    let _ = app_for_meter.emit("desktop:meter", meter);
                }),
                Box::new(move |err| {
                    let _ = app_for_err.emit("backend:error", json!({ "message": err }));
                }),
            )
        })
        .await
        .map_err(|e| format!("Audio task panic: {e}"))??;

        let source = if mic_armed { "both" } else { "system" };
        {
            let mut g = self.inner.lock().await;
            g.audio_handle = Some(capture_handle);
            g.session_state = "recording".to_string();
            g.frame_count = 0;
            g.started_instant = Some(Instant::now());
            g.paused_started = None;
            g.paused_total = Duration::ZERO;
            g.last_error = None;
        }

        if let Err(err) = self
            .send_ws_json(json!({
                "action": "start",
                "mode": "client",
                "source": source,
                "client_label": "Desktop",
                "client_id": settings.client_id,
                "name": session_name.unwrap_or_default(),
                "visual": {
                    "mode": settings.visual_mode,
                    "recording": false
                }
            }))
            .await
        {
            self.stop_session().await.ok();
            return Err(err);
        }

        if auto_visual {
            self.ensure_visual_loop().await;
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn stop_session(&self) -> Result<DesktopRuntimeState, String> {
        let (handle, visual_task, was_active) = {
            let mut g = self.inner.lock().await;
            let active = g.session_state != "idle" || g.audio_handle.is_some();
            g.session_state = "idle".to_string();
            g.session_id = None;
            g.started_instant = None;
            g.paused_started = None;
            g.paused_total = Duration::ZERO;
            (g.audio_handle.take(), g.visual_task.take(), active)
        };

        if let Some(vt) = visual_task {
            vt.abort();
        }
        if let Some(h) = handle {
            tokio::task::spawn_blocking(move || h.stop()).await.ok();
        }
        if was_active {
            let _ = self.send_ws_json(json!({ "action": "stop" })).await;
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn toggle_start_stop(&self) -> Result<DesktopRuntimeState, String> {
        let state = self.inner.lock().await.session_state.clone();
        if state == "idle" {
            self.start_session(None).await
        } else {
            self.stop_session().await
        }
    }

    pub async fn toggle_pause(&self) -> Result<DesktopRuntimeState, String> {
        let state = self.inner.lock().await.session_state.clone();
        match state.as_str() {
            "recording" => {
                self.send_ws_json(json!({ "action": "pause" })).await?;
                {
                    let mut g = self.inner.lock().await;
                    g.session_state = "paused".to_string();
                    g.paused_started = Some(Instant::now());
                }
                self.emit_state().await;
            }
            "paused" => {
                self.send_ws_json(json!({ "action": "resume" })).await?;
                {
                    let mut g = self.inner.lock().await;
                    if let Some(ps) = g.paused_started.take() {
                        g.paused_total += ps.elapsed();
                    }
                    g.session_state = "recording".to_string();
                }
                self.emit_state().await;
            }
            _ => {}
        }
        Ok(self.snapshot().await)
    }

    pub async fn grab_frame(&self, trigger: &str) -> Result<Value, String> {
        let (sid, server_url, client_id, target, elapsed_ms) = {
            let g = self.inner.lock().await;
            (
                g.session_id.clone(),
                g.settings.server_url.clone(),
                g.settings.client_id.clone(),
                g.settings.visual_target.clone(),
                g.elapsed_ms(),
            )
        };

        let Some(session_id) = sid else {
            return Err("Start a session before grabbing a screen frame.".to_string());
        };

        let grabbed = tokio::task::spawn_blocking(move || {
            visual::grab_jpeg(&target.target_type, target.target_id)
        })
        .await
        .map_err(|e| format!("Screengrab task panic: {e}"))??;

        let part = multipart::Part::bytes(grabbed.jpeg_bytes)
            .file_name("frame.jpg")
            .mime_str("image/jpeg")
            .map_err(|e| format!("Multipart error: {e}"))?;

        let form = multipart::Form::new()
            .part("file", part)
            .text("trigger", trigger.to_string())
            .text("target_label", grabbed.target_label)
            .text("elapsed_ms", elapsed_ms.to_string());

        let url = format!("{server_url}/api/sessions/{session_id}/frames");
        let resp = self
            .http
            .post(&url)
            .header("X-Client-Id", &client_id)
            .multipart(form)
            .send()
            .await
            .map_err(|e| format!("Frame upload failed: {e}"))?;

        if !resp.status().is_success() {
            let detail = resp.text().await.unwrap_or_default();
            return Err(format!("Frame upload rejected: {detail}"));
        }

        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("Invalid server response: {e}"))?;

        if body.get("saved").and_then(|v| v.as_bool()).unwrap_or(false) {
            let _ = self.app.emit("desktop:grab-flash", json!({ "trigger": trigger }));
        }
        Ok(body)
    }

    pub async fn toggle_auto_visual(&self) -> Result<DesktopRuntimeState, String> {
        let (next_auto, is_recording) = {
            let mut g = self.inner.lock().await;
            g.auto_visual = !g.auto_visual;
            g.settings.auto_visual = g.auto_visual;
            save_settings(&self.app, &g.settings)?;
            (g.auto_visual, g.session_state == "recording")
        };

        if !next_auto {
            let vt = self.inner.lock().await.visual_task.take();
            if let Some(t) = vt {
                t.abort();
            }
        } else if is_recording {
            self.ensure_visual_loop().await;
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    async fn ensure_visual_loop(&self) {
        let mut g = self.inner.lock().await;
        if let Some(prev) = g.visual_task.take() {
            prev.abort();
        }
        let mgr = self.clone();
        let handle = tauri::async_runtime::spawn(async move {
            loop {
                let (active, auto_on, vmode) = {
                    let guard = mgr.inner.lock().await;
                    (
                        guard.session_state == "recording",
                        guard.auto_visual,
                        guard.settings.visual_mode.clone(),
                    )
                };
                if !auto_on {
                    break;
                }
                if active {
                    let trigger = if vmode == "interval" {
                        "interval"
                    } else {
                        "change"
                    };
                    if let Err(err) = mgr.grab_frame(trigger).await {
                        let _ = mgr.app.emit("backend:error", json!({ "message": err }));
                    }
                }
                let wait_ms = if vmode == "interval" { 15_000 } else { 2_500 };
                tokio::time::sleep(Duration::from_millis(wait_ms)).await;
            }
        });
        g.visual_task = Some(handle);
    }

    pub async fn update_settings(&self, next: DesktopSettings) -> Result<DesktopRuntimeState, String> {
        let mut cleaned = next;
        cleaned.server_url = normalize_server_url(&cleaned.server_url);
        if !cleaned
            .saved_servers
            .iter()
            .any(|s| s.url == cleaned.server_url)
        {
            cleaned.saved_servers.push(crate::config::ServerProfile {
                name: cleaned
                    .server_url
                    .trim_start_matches("http://")
                    .trim_start_matches("https://")
                    .to_string(),
                url: cleaned.server_url.clone(),
            });
        }

        let server_changed = {
            let mut g = self.inner.lock().await;
            if !is_valid_client_id(&cleaned.client_id) {
                cleaned.client_id = g.settings.client_id.clone();
            }
            let changed = g.settings.server_url != cleaned.server_url;
            if changed && g.session_state != "idle" {
                return Err("Stop the active session before changing the server URL.".to_string());
            }
            if let Some(ref handle) = g.audio_handle {
                handle.update_vad(cleaned.mic_vad_enabled, cleaned.mic_vad_threshold);
            }
            g.auto_visual = cleaned.auto_visual;
            g.settings = cleaned.clone();
            save_settings(&self.app, &g.settings)?;
            if changed {
                g.ws_generation += 1;
                g.ws_tx = None;
                g.connected = false;
            }
            changed
        };

        if server_changed {
            let mgr = self.clone();
            tauri::async_runtime::spawn(async move {
                mgr.ws_connection_loop().await;
            });
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn mic_gate_behavior(&self) -> MicGateBehavior {
        self.inner.lock().await.settings.mic_gate_behavior
    }
}
