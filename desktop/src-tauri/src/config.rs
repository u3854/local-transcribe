use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use tauri::{AppHandle, Manager};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CaptureMode {
    Meeting,
    System,
}

impl Default for CaptureMode {
    fn default() -> Self {
        Self::Meeting
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MicGateBehavior {
    Toggle,
    Hold,
}

impl Default for MicGateBehavior {
    fn default() -> Self {
        Self::Toggle
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerProfile {
    pub name: String,
    pub url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioAppTarget {
    pub process_id: i32,
    pub app_name: String,
    pub bundle_id: String,
    pub is_meeting_app: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualTarget {
    pub target_type: String,
    pub target_id: i64,
    pub label: String,
}

impl Default for VisualTarget {
    fn default() -> Self {
        Self {
            target_type: "display".to_string(),
            target_id: 0,
            label: "Primary Display".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShortcutSettings {
    pub start_stop: String,
    pub grab_frame: String,
    pub mic_gate: String,
}

impl Default for ShortcutSettings {
    fn default() -> Self {
        Self {
            start_stop: "Alt+Shift+S".to_string(),
            grab_frame: "Alt+Shift+G".to_string(),
            mic_gate: "Alt+Shift+M".to_string(),
        }
    }
}

fn default_accent_color() -> String {
    "mint".to_string()
}

pub fn generate_client_id() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let hi = {
        let mut h = RandomState::new().build_hasher();
        h.write_u8(1);
        h.finish()
    };
    let lo = {
        let mut h = RandomState::new().build_hasher();
        h.write_u8(2);
        h.finish()
    };
    format!(
        "{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}",
        (hi >> 32) as u32,
        ((hi >> 16) & 0xffff) as u16,
        (hi & 0x0fff) as u16,
        ((lo >> 48) & 0x3fff) | 0x8000,
        lo & 0xffff_ffff_ffff
    )
}

pub fn is_valid_client_id(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty()
        && trimmed.len() <= 64
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DesktopSettings {
    #[serde(default = "generate_client_id")]
    pub client_id: String,
    pub server_url: String,
    pub saved_servers: Vec<ServerProfile>,
    pub mode: CaptureMode,
    pub mic_device_name: Option<String>,
    pub audio_app: Option<AudioAppTarget>,
    pub visual_target: VisualTarget,
    pub visual_mode: String,
    pub auto_visual: bool,
    pub mic_gate_behavior: MicGateBehavior,
    pub mic_vad_enabled: bool,
    pub mic_vad_threshold: f32,
    #[serde(default = "default_accent_color")]
    pub accent_color: String,
    pub shortcuts: ShortcutSettings,
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            client_id: generate_client_id(),
            server_url: "http://127.0.0.1:8765".to_string(),
            saved_servers: vec![ServerProfile {
                name: "Local Mac".to_string(),
                url: "http://127.0.0.1:8765".to_string(),
            }],
            mode: CaptureMode::Meeting,
            mic_device_name: None,
            audio_app: None,
            visual_target: VisualTarget::default(),
            visual_mode: "change".to_string(),
            auto_visual: false,
            mic_gate_behavior: MicGateBehavior::Toggle,
            mic_vad_enabled: true,
            mic_vad_threshold: 0.012,
            accent_color: default_accent_color(),
            shortcuts: ShortcutSettings::default(),
        }
    }
}

pub fn normalize_server_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return "http://127.0.0.1:8765".to_string();
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn settings_path(app: &AppHandle) -> Option<PathBuf> {
    app.path()
        .app_config_dir()
        .ok()
        .map(|dir| dir.join("desktop_settings.json"))
}

pub fn load_settings(app: &AppHandle) -> DesktopSettings {
    let Some(path) = settings_path(app) else {
        return DesktopSettings::default();
    };
    let Ok(text) = fs::read_to_string(&path) else {
        let cfg = DesktopSettings::default();
        let _ = save_settings(app, &cfg);
        return cfg;
    };
    let mut cfg: DesktopSettings = serde_json::from_str(&text).unwrap_or_default();
    cfg.server_url = normalize_server_url(&cfg.server_url);
    if !is_valid_client_id(&cfg.client_id) {
        cfg.client_id = generate_client_id();
        let _ = save_settings(app, &cfg);
    } else if !text.contains("\"client_id\"") {
        let _ = save_settings(app, &cfg);
    }
    cfg
}

pub fn save_settings(app: &AppHandle, cfg: &DesktopSettings) -> Result<(), String> {
    let Some(path) = settings_path(app) else {
        return Err("Unable to resolve app config directory".to_string());
    };
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating config dir: {e}"))?;
    }
    let body = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed serializing settings: {e}"))?;
    fs::write(&path, body).map_err(|e| format!("Failed writing settings: {e}"))
}
