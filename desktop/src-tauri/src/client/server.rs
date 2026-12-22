use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::{Sink, SinkExt, Stream, StreamExt};
use reqwest::multipart;
use serde::Serialize;
use serde_json::{json, Value};
#[cfg(not(test))]
type BgHandle = tauri::async_runtime::JoinHandle<()>;
#[cfg(test)]
type BgHandle = tokio::task::JoinHandle<()>;

fn spawn_bg<F>(fut: F) -> BgHandle
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    #[cfg(not(test))]
    {
        tauri::async_runtime::spawn(fut)
    }
    #[cfg(test)]
    {
        tokio::spawn(fut)
    }
}
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, Mutex};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::{Error as WsError, Message as WsMsg};

use crate::audio::{self, AudioCaptureHandle};
use crate::config::{
    is_valid_client_id, load_settings, normalize_server_url, save_settings, CaptureMode,
    DesktopSettings, DictationDelivery, MicGateBehavior, OverlayFollowAnchor, OverlayFollowMode,
    WindowPosition,
};
use crate::paste::{self, PasteOutcome};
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
    pub session_kind: String,
    pub dictation_finalizing: bool,
    pub last_transcript_text: String,
    pub last_dictation_text: String,
    pub accessibility_trusted: Option<bool>,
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
    session_kind: String,
    dictation_finalizing: bool,
    dictation_finalize_gen: u64,
    dictation_chunks: Vec<String>,
    last_transcript_text: String,
    last_dictation_text: String,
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
    ws_task: Option<BgHandle>,
    audio_handle: Option<Box<dyn AudioCaptureHandle>>,
    visual_task: Option<BgHandle>,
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
            session_kind: self.session_kind.clone(),
            dictation_finalizing: self.dictation_finalizing,
            last_transcript_text: self.last_transcript_text.clone(),
            last_dictation_text: self.last_dictation_text.clone(),
            accessibility_trusted: paste::accessibility_trusted(false),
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

type WsSink = Pin<Box<dyn Sink<WsMsg, Error = WsError> + Send>>;
type WsSource = Pin<Box<dyn Stream<Item = Result<WsMsg, WsError>> + Send>>;
type WsConnectFut = Pin<Box<dyn Future<Output = Result<(WsSink, WsSource), String>> + Send>>;

pub trait RuntimeHost: Send + Sync {
    fn emit_value(&self, event: &str, payload: Value);
    fn save_settings(&self, cfg: &DesktopSettings) -> Result<(), String>;
    fn connect_ws(&self, url: String) -> WsConnectFut;
    fn copy_text(&self, text: &str) -> Result<(), String>;
    fn deliver_dictation_text(&self, text: &str, auto_paste: bool) -> PasteOutcome;
}

struct TauriRuntimeHost(AppHandle);

impl RuntimeHost for TauriRuntimeHost {
    fn emit_value(&self, event: &str, payload: Value) {
        let _ = self.0.emit(event, payload);
    }

    fn save_settings(&self, cfg: &DesktopSettings) -> Result<(), String> {
        save_settings(&self.0, cfg)
    }

    fn connect_ws(&self, url: String) -> WsConnectFut {
        Box::pin(async move {
            let (ws_stream, _) = connect_async(&url).await.map_err(|e| e.to_string())?;
            let (write, read) = ws_stream.split();
            Ok((Box::pin(write) as WsSink, Box::pin(read) as WsSource))
        })
    }

    fn copy_text(&self, text: &str) -> Result<(), String> {
        paste::set_clipboard_text(text)
    }

    fn deliver_dictation_text(&self, text: &str, auto_paste: bool) -> PasteOutcome {
        paste::copy_and_optionally_paste(text, auto_paste)
    }
}

#[derive(Clone)]
pub struct BackendManager {
    host: Arc<dyn RuntimeHost>,
    http: reqwest::Client,
    inner: Arc<Mutex<InnerState>>,
}

impl BackendManager {
    pub fn new(app: AppHandle) -> Self {
        let settings = load_settings(&app);
        Self::with_host(settings, Arc::new(TauriRuntimeHost(app)))
    }

    fn with_host(settings: DesktopSettings, host: Arc<dyn RuntimeHost>) -> Self {
        let default_mode = settings.mode;
        let default_armed = default_mode == CaptureMode::Meeting;
        let auto_visual = settings.auto_visual;

        let inner = InnerState {
            connected: false,
            session_id: None,
            session_state: "idle".to_string(),
            session_kind: "session".to_string(),
            dictation_finalizing: false,
            dictation_finalize_gen: 0,
            dictation_chunks: Vec::new(),
            last_transcript_text: String::new(),
            last_dictation_text: String::new(),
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
            ws_task: None,
            audio_handle: None,
            visual_task: None,
        };

        Self {
            host,
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            inner: Arc::new(Mutex::new(inner)),
        }
    }

    pub fn start_background_tasks(&self) {
        let mgr = self.clone();
        spawn_bg(async move {
            mgr.restart_ws_loop().await;
        });

        let timer_mgr = self.clone();
        spawn_bg(async move {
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

    async fn restart_ws_loop(&self) {
        let (gen, prev_task) = {
            let mut g = self.inner.lock().await;
            g.ws_generation += 1;
            g.ws_tx = None;
            g.connected = false;
            (g.ws_generation, g.ws_task.take())
        };
        if let Some(old) = prev_task {
            old.abort();
        }
        let mgr = self.clone();
        let handle = spawn_bg(async move {
            mgr.ws_connection_loop(gen).await;
        });
        let mut g = self.inner.lock().await;
        if g.ws_generation == gen {
            g.ws_task = Some(handle);
        } else {
            handle.abort();
        }
    }

    pub async fn snapshot(&self) -> DesktopRuntimeState {
        self.inner.lock().await.snapshot()
    }

    pub async fn client_id(&self) -> String {
        self.inner.lock().await.settings.client_id.clone()
    }

    pub async fn emit_state(&self) {
        let snap = self.snapshot().await;
        if let Ok(val) = serde_json::to_value(snap) {
            self.host.emit_value("desktop:state", val);
        }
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

    async fn ws_connection_loop(&self, generation: u64) {
        loop {
            let (server_url, client_id) = {
                let g = self.inner.lock().await;
                if g.ws_generation != generation {
                    return;
                }
                (g.settings.server_url.clone(), g.settings.client_id.clone())
            };

            let ws_url = Self::ws_url_for(&server_url, &client_id);
            match self.host.connect_ws(ws_url).await {
                Ok((mut write, mut read)) => {
                    let (tx, mut rx) = mpsc::channel::<WsMsg>(256);

                    {
                        let mut g = self.inner.lock().await;
                        if g.ws_generation != generation {
                            drop(write);
                            drop(read);
                            return;
                        }
                        g.connected = true;
                        g.last_error = None;
                        g.ws_tx = Some(tx);
                    }
                    crate::diag::log(&format!(
                        "[ws] connected (gen={generation}, url={server_url})"
                    ));
                    self.emit_state().await;

                    let write_task = tokio::spawn(async move {
                        while let Some(msg) = rx.recv().await {
                            if write.send(msg).await.is_err() {
                                break;
                            }
                        }
                    });

                    let mut superseded = false;
                    while let Some(incoming) = read.next().await {
                        {
                            let g = self.inner.lock().await;
                            if g.ws_generation != generation {
                                superseded = true;
                                break;
                            }
                        }
                        match incoming {
                            Ok(WsMsg::Text(text)) => {
                                self.handle_server_json(&text).await;
                            }
                            Ok(WsMsg::Close(_)) => {
                                crate::diag::log(&format!(
                                    "[ws] server closed connection (gen={generation})"
                                ));
                                break;
                            }
                            Err(err) => {
                                crate::diag::log(&format!(
                                    "[ws] stream error (gen={generation}): {err}"
                                ));
                                break;
                            }
                            _ => {}
                        }
                    }

                    write_task.abort();
                    if superseded || self.inner.lock().await.ws_generation != generation {
                        return;
                    }
                    self.handle_ws_disconnected(generation).await;
                }
                Err(err) => {
                    let mut g = self.inner.lock().await;
                    if g.ws_generation != generation {
                        return;
                    }
                    g.connected = false;
                    g.ws_tx = None;
                    g.last_error = Some(format!("Server offline ({server_url}): {err}"));
                    drop(g);
                    self.emit_state().await;
                }
            }

            if self.inner.lock().await.ws_generation != generation {
                return;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    }

    async fn handle_ws_disconnected(&self, generation: u64) {
        let mut handle_to_stop: Option<Box<dyn AudioCaptureHandle>> = None;
        let mut visual_to_abort: Option<BgHandle> = None;
        let mut was_active = false;
        let mut finalize_gen: Option<u64> = None;

        {
            let mut g = self.inner.lock().await;
            if g.ws_generation != generation {
                return;
            }
            g.connected = false;
            g.ws_tx = None;
            if g.dictation_finalizing {
                finalize_gen = Some(g.dictation_finalize_gen);
            }
            if g.session_state != "idle" {
                was_active = true;
                if g.session_kind == "dictation" {
                    g.dictation_finalizing = true;
                    g.dictation_finalize_gen += 1;
                    finalize_gen = Some(g.dictation_finalize_gen);
                }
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
        if let Some(fg) = finalize_gen {
            self.finalize_dictation(fg).await;
        }
        if was_active {
            self.host.emit_value(
                "backend:error",
                json!({"message": "Connection to Mac server dropped; live capture stopped."}),
            );
        }
        self.emit_state().await;
    }

    async fn finalize_dictation(&self, expected_gen: u64) {
        let (joined, delivery, auto_paste) = {
            let mut g = self.inner.lock().await;
            if !g.dictation_finalizing || g.dictation_finalize_gen != expected_gen {
                return;
            }
            g.dictation_finalizing = false;
            g.session_kind = "session".to_string();
            g.session_id = None;
            let text = g.dictation_chunks.join(" ").trim().to_string();
            g.dictation_chunks.clear();
            if !text.is_empty() {
                g.last_dictation_text = text.clone();
            }
            (
                text,
                g.settings.dictation_delivery,
                g.settings.dictation_auto_paste,
            )
        };

        if delivery == DictationDelivery::Burst {
            let outcome = if joined.is_empty() {
                PasteOutcome::Empty
            } else {
                let host = Arc::clone(&self.host);
                let text_for_task = joined.clone();
                tokio::task::spawn_blocking(move || {
                    host.deliver_dictation_text(&text_for_task, auto_paste)
                })
                .await
                .unwrap_or(PasteOutcome::Copied {
                    text: joined,
                    reason: Some("Copied to clipboard (paste task interrupted).".to_string()),
                })
            };
            if let Ok(val) = serde_json::to_value(outcome) {
                self.host.emit_value("desktop:dictation-result", val);
            }
        } else if joined.is_empty() {
            if let Ok(val) = serde_json::to_value(PasteOutcome::Empty) {
                self.host.emit_value("desktop:dictation-result", val);
            }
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
                let mut visual_to_abort: Option<BgHandle> = None;
                let mut finalize_gen: Option<u64> = None;

                {
                    let mut g = self.inner.lock().await;
                    let capture_mode = payload
                        .get("capture_mode")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");

                    // Only bind client capture state if this socket owns a client session or went idle
                    if server_state == "idle" {
                        if g.dictation_finalizing {
                            finalize_gen = Some(g.dictation_finalize_gen);
                        }
                        let awaiting_start_ack = g.session_state != "idle"
                            && g.session_id.is_none()
                            && g.started_instant
                                .is_some_and(|t| t.elapsed() < Duration::from_secs(5));
                        if g.session_state != "idle" && !awaiting_start_ack {
                            crate::diag::log("[ws] server reported idle; stopping local capture");
                            if g.session_kind == "dictation" {
                                g.dictation_finalizing = true;
                                g.dictation_finalize_gen += 1;
                                finalize_gen = Some(g.dictation_finalize_gen);
                            }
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
                if let Some(fg) = finalize_gen {
                    self.finalize_dictation(fg).await;
                }

                self.host.emit_value("backend:state", payload);
                self.emit_state().await;
            }
            "segment" => {
                let seg_text = payload
                    .get("segment")
                    .and_then(|s| s.get("text"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();

                let (is_dictation_seg, stream_deliver): (bool, Option<(String, bool)>) = {
                    let mut g = self.inner.lock().await;
                    let is_dict = g.session_kind == "dictation"
                        && (g.session_state != "idle" || g.dictation_finalizing);
                    let deliver = if !seg_text.is_empty() {
                        g.last_transcript_text = seg_text.clone();
                        if is_dict {
                            let is_continuation = !g.dictation_chunks.is_empty();
                            g.dictation_chunks.push(seg_text.clone());
                            g.last_dictation_text = g.dictation_chunks.join(" ");
                            if g.settings.dictation_delivery == DictationDelivery::Streaming {
                                let starts_with_punct = matches!(
                                    seg_text.chars().next(),
                                    Some(',' | '.' | '!' | '?' | ';' | ':' | ')' | ']')
                                );
                                let formatted = if is_continuation && !starts_with_punct {
                                    format!(" {seg_text}")
                                } else {
                                    seg_text
                                };
                                Some((formatted, g.settings.dictation_auto_paste))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (is_dict, deliver)
                };

                if !is_dictation_seg {
                    self.host.emit_value("backend:segment", payload);
                }
                if let Some((chunk_text, auto_paste)) = stream_deliver {
                    let host = Arc::clone(&self.host);
                    let outcome = tokio::task::spawn_blocking(move || {
                        host.deliver_dictation_text(&chunk_text, auto_paste)
                    })
                    .await
                    .ok();
                    if let Some(res) = outcome {
                        if let Ok(val) = serde_json::to_value(res) {
                            self.host.emit_value("desktop:dictation-result", val);
                        }
                    }
                }
                self.emit_state().await;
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
                self.host.emit_value("backend:frame", payload);
                self.emit_state().await;
            }
            "model" => {
                self.host.emit_value("backend:model", payload);
            }
            "error" => {
                let msg = payload
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Server error")
                    .to_string();
                crate::diag::log(&format!("[ws] server error: {msg}"));
                let mut handle_to_stop: Option<Box<dyn AudioCaptureHandle>> = None;
                let mut visual_to_abort: Option<BgHandle> = None;
                {
                    let mut g = self.inner.lock().await;
                    g.last_error = Some(msg);
                    if g.session_state != "idle" && g.session_id.is_none() {
                        g.session_state = "idle".to_string();
                        g.started_instant = None;
                        g.paused_started = None;
                        g.paused_total = Duration::ZERO;
                        handle_to_stop = g.audio_handle.take();
                        visual_to_abort = g.visual_task.take();
                    }
                }
                if let Some(v) = visual_to_abort {
                    v.abort();
                }
                if let Some(h) = handle_to_stop {
                    tokio::task::spawn_blocking(move || h.stop()).await.ok();
                }
                self.host.emit_value("backend:error", payload);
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
            self.host.save_settings(&g.settings)?;
        }

        self.restart_ws_loop().await;

        Ok(self.snapshot().await)
    }

    pub async fn set_mode(&self, mode: CaptureMode) -> Result<DesktopRuntimeState, String> {
        let default_armed = mode == CaptureMode::Meeting;
        let (is_active, handle_armed_ref) = {
            let mut g = self.inner.lock().await;
            g.mode = mode;
            g.settings.mode = mode;
            g.mic_armed = default_armed;
            self.host.save_settings(&g.settings)?;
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
        let (ws_tx, settings, mic_armed, auto_visual, already_active, dictating) = {
            let g = self.inner.lock().await;
            (
                g.ws_tx.clone(),
                g.settings.clone(),
                g.mic_armed,
                g.auto_visual,
                g.session_state != "idle",
                g.dictation_finalizing || (g.session_kind == "dictation" && g.session_state != "idle"),
            )
        };

        if dictating {
            return Err("Finish the active dictation before starting a meeting session.".to_string());
        }
        if already_active {
            return Ok(self.snapshot().await);
        }
        let Some(ws_tx) = ws_tx else {
            return Err(format!(
                "Cannot start: not connected to server ({}).",
                settings.server_url
            ));
        };

        let host_for_meter = Arc::clone(&self.host);
        let host_for_err = Arc::clone(&self.host);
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
                    if let Ok(val) = serde_json::to_value(meter) {
                        host_for_meter.emit_value("desktop:meter", val);
                    }
                }),
                Box::new(move |err| {
                    host_for_err.emit_value("backend:error", json!({ "message": err }));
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
            g.session_kind = "session".to_string();
            g.dictation_finalizing = false;
            g.dictation_chunks.clear();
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
        let is_dictation = {
            let g = self.inner.lock().await;
            g.session_kind == "dictation"
        };
        if is_dictation {
            return self.stop_dictation().await;
        }
        let (handle, visual_task, was_active) = {
            let mut g = self.inner.lock().await;
            let active = g.session_state != "idle" || g.audio_handle.is_some();
            g.session_state = "idle".to_string();
            g.session_kind = "session".to_string();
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

    pub async fn start_dictation(&self) -> Result<DesktopRuntimeState, String> {
        let (ws_tx, settings, session_state, session_kind, finalizing) = {
            let g = self.inner.lock().await;
            (
                g.ws_tx.clone(),
                g.settings.clone(),
                g.session_state.clone(),
                g.session_kind.clone(),
                g.dictation_finalizing,
            )
        };

        if finalizing {
            return Ok(self.snapshot().await);
        }
        if session_state != "idle" {
            if session_kind == "dictation" {
                return Ok(self.snapshot().await);
            }
            return Err("Stop the active meeting/system session before starting dictation.".to_string());
        }
        let Some(ws_tx) = ws_tx else {
            return Err(format!(
                "Cannot dictate: not connected to server ({}).",
                settings.server_url
            ));
        };

        let host_for_meter = Arc::clone(&self.host);
        let host_for_err = Arc::clone(&self.host);
        let tx_for_audio = ws_tx.clone();
        crate::diag::log("[server] start_dictation spawning mic-only capture");

        let capture_handle = tokio::task::spawn_blocking(move || {
            audio::start_mic_only_capture(
                settings.mic_device_name.clone(),
                settings.mic_vad_enabled,
                settings.mic_vad_threshold,
                Box::new(move |pcm16| {
                    let _ = tx_for_audio.try_send(WsMsg::Binary(pcm16.into()));
                }),
                Box::new(move |meter| {
                    if let Ok(val) = serde_json::to_value(meter) {
                        host_for_meter.emit_value("desktop:meter", val);
                    }
                }),
                Box::new(move |err| {
                    host_for_err.emit_value("backend:error", json!({ "message": err }));
                }),
            )
        })
        .await
        .map_err(|e| format!("Dictation audio task panic: {e}"))??;

        {
            let mut g = self.inner.lock().await;
            g.audio_handle = Some(capture_handle);
            g.session_state = "recording".to_string();
            g.session_kind = "dictation".to_string();
            g.dictation_finalizing = false;
            g.dictation_chunks.clear();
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
                "source": "mic",
                "client_label": "Dictation",
                "client_id": settings.client_id,
                "name": "Dictation",
                "ephemeral": true,
                "vad": {
                    "energy_threshold": settings.mic_vad_threshold,
                    "silence_gap_sec": 0.6,
                    "min_speech_sec": 0.25,
                    "max_chunk_sec": 20.0
                },
                "visual": {
                    "mode": settings.visual_mode,
                    "recording": false
                }
            }))
            .await
        {
            self.stop_dictation().await.ok();
            return Err(err);
        }

        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn stop_dictation(&self) -> Result<DesktopRuntimeState, String> {
        let (handle, finalize_gen) = {
            let mut g = self.inner.lock().await;
            if g.session_kind != "dictation" && !g.dictation_finalizing {
                return Ok(g.snapshot());
            }
            if g.session_state == "idle" && g.audio_handle.is_none() {
                return Ok(g.snapshot());
            }
            g.session_state = "idle".to_string();
            g.started_instant = None;
            g.paused_started = None;
            g.paused_total = Duration::ZERO;
            g.dictation_finalizing = true;
            g.dictation_finalize_gen += 1;
            (g.audio_handle.take(), g.dictation_finalize_gen)
        };

        if let Some(h) = handle {
            tokio::task::spawn_blocking(move || h.stop()).await.ok();
        }
        if self.send_ws_json(json!({ "action": "stop" })).await.is_err() {
            self.finalize_dictation(finalize_gen).await;
            return Ok(self.snapshot().await);
        }

        // Safety fallback in case the server does not send an idle state ack.
        let mgr = self.clone();
        spawn_bg(async move {
            tokio::time::sleep(Duration::from_secs(12)).await;
            mgr.finalize_dictation(finalize_gen).await;
        });

        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn toggle_dictation(&self) -> Result<DesktopRuntimeState, String> {
        let (state, kind, finalizing) = {
            let g = self.inner.lock().await;
            (
                g.session_state.clone(),
                g.session_kind.clone(),
                g.dictation_finalizing,
            )
        };
        if finalizing {
            return Ok(self.snapshot().await);
        }
        if state == "idle" {
            self.start_dictation().await
        } else if kind == "dictation" {
            self.stop_dictation().await
        } else {
            Err("Stop the active meeting/system session before starting dictation.".to_string())
        }
    }

    pub async fn quick_copy_latest(&self) -> Result<String, String> {
        let text = {
            let g = self.inner.lock().await;
            if !g.last_transcript_text.trim().is_empty() {
                g.last_transcript_text.trim().to_string()
            } else {
                g.last_dictation_text.trim().to_string()
            }
        };
        if text.is_empty() {
            return Err("No transcript text yet to copy.".to_string());
        }
        let host = Arc::clone(&self.host);
        let text_for_copy = text.clone();
        tokio::task::spawn_blocking(move || host.copy_text(&text_for_copy))
            .await
            .map_err(|e| format!("Clipboard task panic: {e}"))??;

        let outcome = PasteOutcome::Copied {
            text: text.clone(),
            reason: None,
        };
        if let Ok(val) = serde_json::to_value(outcome) {
            self.host.emit_value("desktop:dictation-result", val);
        }
        Ok(text)
    }

    pub async fn dictation_hotkey_behavior(&self) -> MicGateBehavior {
        self.inner.lock().await.settings.dictation_hotkey_behavior
    }

    pub async fn follow_config(&self) -> (OverlayFollowMode, OverlayFollowAnchor) {
        let g = self.inner.lock().await;
        (
            g.settings.overlay_follow_mode,
            g.settings.overlay_follow_anchor,
        )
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
            self.host
                .emit_value("desktop:grab-flash", json!({ "trigger": trigger }));
        }
        Ok(body)
    }

    pub async fn toggle_auto_visual(&self) -> Result<DesktopRuntimeState, String> {
        let (next_auto, is_recording) = {
            let mut g = self.inner.lock().await;
            g.auto_visual = !g.auto_visual;
            g.settings.auto_visual = g.auto_visual;
            self.host.save_settings(&g.settings)?;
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
        let handle = spawn_bg(async move {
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
                        mgr.host
                            .emit_value("backend:error", json!({ "message": err }));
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
            // Preserve overlay_position managed by window move events so UI saves never clobber it.
            cleaned.overlay_position = g.settings.overlay_position;
            g.settings = cleaned.clone();
            self.host.save_settings(&g.settings)?;
            changed
        };

        if server_changed {
            self.restart_ws_loop().await;
        }
        self.emit_state().await;
        Ok(self.snapshot().await)
    }

    pub async fn set_overlay_position(&self, pos: WindowPosition) -> Result<(), String> {
        let mut g = self.inner.lock().await;
        if g.settings.overlay_position == Some(pos) {
            return Ok(());
        }
        g.settings.overlay_position = Some(pos);
        self.host.save_settings(&g.settings)
    }

    pub async fn mic_gate_behavior(&self) -> MicGateBehavior {
        self.inner.lock().await.settings.mic_gate_behavior
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex as StdMutex;

    use tokio::io::DuplexStream;
    use tokio_tungstenite::tungstenite::protocol::Role;
    use tokio_tungstenite::WebSocketStream;

    use super::*;

    #[derive(Clone)]
    struct MockServerCounts {
        active: Arc<AtomicUsize>,
        total_accepted: Arc<AtomicUsize>,
    }

    struct FakeHost {
        events: StdMutex<Vec<(String, Value)>>,
        servers: StdMutex<HashMap<String, MockServerCounts>>,
        saved_settings: StdMutex<Vec<DesktopSettings>>,
        copied: StdMutex<Vec<String>>,
        delivered: StdMutex<Vec<(String, bool)>>,
    }

    impl FakeHost {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                events: StdMutex::new(Vec::new()),
                servers: StdMutex::new(HashMap::new()),
                saved_settings: StdMutex::new(Vec::new()),
                copied: StdMutex::new(Vec::new()),
                delivered: StdMutex::new(Vec::new()),
            })
        }

        fn register_server(&self, base_url: &str) -> MockServerCounts {
            let counts = MockServerCounts {
                active: Arc::new(AtomicUsize::new(0)),
                total_accepted: Arc::new(AtomicUsize::new(0)),
            };
            self.servers
                .lock()
                .unwrap()
                .insert(base_url.to_string(), counts.clone());
            counts
        }

        fn events(&self) -> Vec<(String, Value)> {
            self.events.lock().unwrap().clone()
        }
    }

    impl RuntimeHost for FakeHost {
        fn emit_value(&self, event: &str, payload: Value) {
            self.events.lock().unwrap().push((event.to_string(), payload));
        }

        fn save_settings(&self, cfg: &DesktopSettings) -> Result<(), String> {
            self.saved_settings.lock().unwrap().push(cfg.clone());
            Ok(())
        }

        fn connect_ws(&self, url: String) -> WsConnectFut {
            let matched = {
                let map = self.servers.lock().unwrap();
                map.iter()
                    .find(|(k, _)| {
                        let suffix = k.trim_start_matches("http://");
                        url.starts_with(&format!("ws://{suffix}"))
                    })
                    .map(|(_, v)| v.clone())
            };

            Box::pin(async move {
                let Some(counts) = matched else {
                    return Err(format!("No mock server for {url}"));
                };

                let (client_io, server_io): (DuplexStream, DuplexStream) =
                    tokio::io::duplex(64 * 1024);
                let client_ws =
                    WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
                let server_ws =
                    WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;

                counts.total_accepted.fetch_add(1, Ordering::SeqCst);
                counts.active.fetch_add(1, Ordering::SeqCst);

                tokio::spawn(async move {
                    let (mut write, mut read) = server_ws.split();
                    let _ = write
                        .send(WsMsg::Text(
                            json!({ "type": "state", "state": "idle" })
                                .to_string()
                                .into(),
                        ))
                        .await;
                    while let Some(msg) = read.next().await {
                        match msg {
                            Ok(WsMsg::Text(txt)) => {
                                if let Ok(val) = serde_json::from_str::<Value>(&txt) {
                                    if val.get("action").and_then(|v| v.as_str()) == Some("start") {
                                        let _ = write
                                            .send(WsMsg::Text(
                                                json!({
                                                    "type": "state",
                                                    "state": "recording",
                                                    "capture_mode": "client",
                                                    "session": { "session_id": "sess_mock" },
                                                    "visual": { "frame_count": 0 }
                                                })
                                                .to_string()
                                                .into(),
                                            ))
                                            .await;
                                    }
                                }
                            }
                            Ok(WsMsg::Close(_)) | Err(_) => break,
                            _ => {}
                        }
                    }
                    counts.active.fetch_sub(1, Ordering::SeqCst);
                });

                let (w, r) = client_ws.split();
                Ok((Box::pin(w) as WsSink, Box::pin(r) as WsSource))
            })
        }

        fn copy_text(&self, text: &str) -> Result<(), String> {
            self.copied.lock().unwrap().push(text.to_string());
            Ok(())
        }

        fn deliver_dictation_text(&self, text: &str, auto_paste: bool) -> PasteOutcome {
            self.delivered
                .lock()
                .unwrap()
                .push((text.to_string(), auto_paste));
            if auto_paste {
                PasteOutcome::Pasted {
                    text: text.to_string(),
                }
            } else {
                PasteOutcome::Copied {
                    text: text.to_string(),
                    reason: None,
                }
            }
        }
    }

    struct DummyCapture {
        stopped: Arc<AtomicBool>,
    }

    impl AudioCaptureHandle for DummyCapture {
        fn set_mic_armed(&self, _armed: bool) {}
        fn update_vad(&self, _enabled: bool, _threshold: f32) {}
        fn stop(self: Box<Self>) {
            self.stopped.store(true, Ordering::SeqCst);
        }
    }

    fn test_manager(server_url: &str) -> (BackendManager, Arc<FakeHost>) {
        let mut settings = DesktopSettings::default();
        settings.server_url = server_url.to_string();
        settings.client_id = "test-client-1".to_string();
        let host = FakeHost::new();
        let mgr = BackendManager::with_host(settings, host.clone());
        (mgr, host)
    }

    #[tokio::test]
    async fn stale_idle_before_start_ack_does_not_stop_recording() {
        let (mgr, _host) = test_manager("http://127.0.0.1:8765");
        let stopped = Arc::new(AtomicBool::new(false));
        {
            let mut g = mgr.inner.lock().await;
            g.session_state = "recording".to_string();
            g.started_instant = Some(Instant::now());
            g.audio_handle = Some(Box::new(DummyCapture {
                stopped: Arc::clone(&stopped),
            }));
        }

        // Pre-ack idle broadcast must be ignored
        mgr.handle_server_json(&json!({ "type": "state", "state": "idle" }).to_string())
            .await;
        assert!(!stopped.load(Ordering::SeqCst));
        assert_eq!(mgr.snapshot().await.session_state, "recording");

        // Server acknowledges session start
        mgr.handle_server_json(
            &json!({
                "type": "state",
                "state": "recording",
                "capture_mode": "client",
                "session": { "session_id": "sess_123" },
                "visual": { "frame_count": 0 }
            })
            .to_string(),
        )
        .await;
        assert_eq!(mgr.snapshot().await.session_id.as_deref(), Some("sess_123"));

        // Subsequent idle after ack stops local capture cleanly
        mgr.handle_server_json(&json!({ "type": "state", "state": "idle" }).to_string())
            .await;
        assert!(stopped.load(Ordering::SeqCst));
        let snap = mgr.snapshot().await;
        assert_eq!(snap.session_state, "idle");
        assert_eq!(snap.session_id, None);
    }

    #[tokio::test]
    async fn server_error_before_start_ack_stops_local_capture() {
        let (mgr, host) = test_manager("http://127.0.0.1:8765");
        let stopped = Arc::new(AtomicBool::new(false));
        {
            let mut g = mgr.inner.lock().await;
            g.session_state = "recording".to_string();
            g.started_instant = Some(Instant::now());
            g.audio_handle = Some(Box::new(DummyCapture {
                stopped: Arc::clone(&stopped),
            }));
        }

        mgr.handle_server_json(
            &json!({ "type": "error", "message": "Max sessions reached" }).to_string(),
        )
        .await;

        assert!(stopped.load(Ordering::SeqCst));
        let snap = mgr.snapshot().await;
        assert_eq!(snap.session_state, "idle");
        assert_eq!(snap.last_error.as_deref(), Some("Max sessions reached"));
        assert!(host.events().iter().any(|(ev, _)| ev == "backend:error"));
    }

    #[tokio::test]
    async fn ws_disconnect_stops_active_capture_and_emits_error() {
        let (mgr, host) = test_manager("http://127.0.0.1:8765");
        let stopped = Arc::new(AtomicBool::new(false));
        {
            let mut g = mgr.inner.lock().await;
            g.connected = true;
            g.ws_generation = 7;
            g.session_state = "recording".to_string();
            g.session_id = Some("sess_abc".to_string());
            g.audio_handle = Some(Box::new(DummyCapture {
                stopped: Arc::clone(&stopped),
            }));
        }

        mgr.handle_ws_disconnected(7).await;

        assert!(stopped.load(Ordering::SeqCst));
        let snap = mgr.snapshot().await;
        assert!(!snap.connected);
        assert_eq!(snap.session_state, "idle");
        assert!(host.events().iter().any(|(ev, _)| ev == "backend:error"));
    }

    #[tokio::test]
    async fn switching_servers_keeps_single_ws_connection_without_storm() {
        let url_a = "http://127.0.0.1:18001".to_string();
        let url_b = "http://192.168.1.50:8765".to_string();
        let (mgr, host) = test_manager(&url_a);
        let srv_a = host.register_server(&url_a);
        let srv_b = host.register_server(&url_b);

        mgr.restart_ws_loop().await;
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if mgr.snapshot().await.connected && srv_a.active.load(Ordering::SeqCst) == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("connected to server A");

        // Rapidly switch between SSH and Wi-Fi URLs
        for url in [&url_b, &url_a, &url_b, &url_a, &url_b] {
            mgr.set_server_url(url.clone()).await.unwrap();
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if mgr.snapshot().await.connected && srv_b.active.load(Ordering::SeqCst) == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        })
        .await
        .expect("converged on server B");

        tokio::time::sleep(Duration::from_millis(250)).await;

        assert_eq!(srv_a.active.load(Ordering::SeqCst), 0);
        assert_eq!(srv_b.active.load(Ordering::SeqCst), 1);
        assert!(srv_a.total_accepted.load(Ordering::SeqCst) <= 4);
        assert!(srv_b.total_accepted.load(Ordering::SeqCst) <= 4);

        let ws_task = mgr.inner.lock().await.ws_task.take();
        if let Some(t) = ws_task {
            t.abort();
        }
    }

    #[tokio::test]
    async fn set_overlay_position_persists_and_update_settings_preserves_it() {
        let host = FakeHost::new();
        let mgr = BackendManager::with_host(DesktopSettings::default(), host.clone());

        let pos = WindowPosition { x: 18, y: 1034 };
        mgr.set_overlay_position(pos).await.unwrap();
        // Repeating the same position is a no-op (avoids redundant disk writes).
        mgr.set_overlay_position(pos).await.unwrap();
        assert_eq!(host.saved_settings.lock().unwrap().len(), 1);
        assert_eq!(mgr.snapshot().await.settings.overlay_position, Some(pos));

        // Saving SettingsModal with overlay_position = None must not erase the remembered bar position.
        let mut edited = mgr.snapshot().await.settings;
        edited.overlay_position = None;
        edited.accent_color = "ocean".to_string();
        let updated = mgr.update_settings(edited).await.unwrap();
        assert_eq!(updated.settings.overlay_position, Some(pos));
        assert_eq!(updated.settings.accent_color, "ocean");
        assert_eq!(
            host.saved_settings.lock().unwrap().last().unwrap().overlay_position,
            Some(pos)
        );
    }

    #[tokio::test]
    async fn dictation_burst_accumulates_chunks_and_delivers_on_idle_flush() {
        let (mgr, host) = test_manager("http://127.0.0.1:8765");
        {
            let mut g = mgr.inner.lock().await;
            g.session_kind = "dictation".to_string();
            g.session_state = "recording".to_string();
            g.dictation_finalizing = false;
            g.settings.dictation_delivery = DictationDelivery::Burst;
            g.settings.dictation_auto_paste = true;
        }

        mgr.handle_server_json(
            &json!({ "type": "segment", "segment": { "text": "Hello world" } }).to_string(),
        )
        .await;
        // Must not paste mid-dictation in burst mode
        assert!(host.delivered.lock().unwrap().is_empty());

        // Simulate stop_dictation transitioning to finalizing, then server flushing final chunk
        {
            let mut g = mgr.inner.lock().await;
            g.session_state = "idle".to_string();
            g.dictation_finalizing = true;
            g.dictation_finalize_gen = 1;
        }
        mgr.handle_server_json(
            &json!({ "type": "segment", "segment": { "text": "from dictation." } }).to_string(),
        )
        .await;
        assert!(host.delivered.lock().unwrap().is_empty());

        // Server signals flush complete via idle state
        mgr.handle_server_json(&json!({ "type": "state", "state": "idle" }).to_string())
            .await;

        let delivered = host.delivered.lock().unwrap().clone();
        assert_eq!(
            delivered,
            vec![("Hello world from dictation.".to_string(), true)]
        );
        let snap = mgr.snapshot().await;
        assert!(!snap.dictation_finalizing);
        assert_eq!(snap.session_kind, "session");
        assert_eq!(snap.last_dictation_text, "Hello world from dictation.");
    }

    #[tokio::test]
    async fn dictation_streaming_delivers_each_chunk_immediately() {
        let (mgr, host) = test_manager("http://127.0.0.1:8765");
        {
            let mut g = mgr.inner.lock().await;
            g.session_kind = "dictation".to_string();
            g.session_state = "recording".to_string();
            g.settings.dictation_delivery = DictationDelivery::Streaming;
            g.settings.dictation_auto_paste = false;
        }

        mgr.handle_server_json(
            &json!({ "type": "segment", "segment": { "text": "First phrase." } }).to_string(),
        )
        .await;
        mgr.handle_server_json(
            &json!({ "type": "segment", "segment": { "text": "Second phrase." } }).to_string(),
        )
        .await;
        mgr.handle_server_json(
            &json!({ "type": "segment", "segment": { "text": ", continued." } }).to_string(),
        )
        .await;

        let delivered = host.delivered.lock().unwrap().clone();
        assert_eq!(
            delivered,
            vec![
                ("First phrase.".to_string(), false),
                (" Second phrase.".to_string(), false),
                (", continued.".to_string(), false),
            ]
        );
    }

    #[tokio::test]
    async fn quick_copy_copies_latest_meeting_segment_and_dictation_guards_active_meeting() {
        let (mgr, host) = test_manager("http://127.0.0.1:8765");
        {
            let mut g = mgr.inner.lock().await;
            g.session_kind = "session".to_string();
            g.session_state = "recording".to_string();
        }
        assert!(mgr.start_dictation().await.is_err());

        mgr.handle_server_json(
            &json!({ "type": "segment", "segment": { "text": "Action item: ship f2." } })
                .to_string(),
        )
        .await;
        let copied = mgr.quick_copy_latest().await.unwrap();
        assert_eq!(copied, "Action item: ship f2.");
        assert_eq!(
            host.copied.lock().unwrap().clone(),
            vec!["Action item: ship f2.".to_string()]
        );
    }
}
