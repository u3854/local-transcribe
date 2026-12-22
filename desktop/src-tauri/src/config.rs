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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DictationDelivery {
    Burst,
    Streaming,
}

impl Default for DictationDelivery {
    fn default() -> Self {
        Self::Burst
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OverlayFollowMode {
    Fixed,
    Display,
    Window,
}

impl Default for OverlayFollowMode {
    fn default() -> Self {
        Self::Fixed
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OverlayFollowAnchor {
    TopRight,
    TopCenter,
    BottomCenter,
    BottomRight,
}

impl Default for OverlayFollowAnchor {
    fn default() -> Self {
        Self::BottomCenter
    }
}

fn default_true() -> bool {
    true
}

fn default_dictate_shortcut() -> String {
    "Alt+Shift+D".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShortcutSettings {
    pub start_stop: String,
    pub grab_frame: String,
    pub mic_gate: String,
    #[serde(default = "default_dictate_shortcut")]
    pub dictate: String,
}

impl Default for ShortcutSettings {
    fn default() -> Self {
        Self {
            start_stop: "Alt+Shift+S".to_string(),
            grab_frame: "Alt+Shift+G".to_string(),
            mic_gate: "Alt+Shift+M".to_string(),
            dictate: default_dictate_shortcut(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct WindowPosition {
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorBounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

pub fn is_valid_window_position(x: i32, y: i32) -> bool {
    // Reject Win32 minimized sentinel (-32000, -32000) and absurd off-desktop values
    // while still permitting multi-monitor layouts positioned left/above primary.
    x > -30_000 && y > -30_000 && x < 100_000 && y < 100_000
}

/// Clamp a saved window position onto the best matching or nearest monitor so
/// windows never restore off-screen after external displays are unplugged or rearranged.
pub fn clamp_overlay_position(
    pos: WindowPosition,
    win_w: i32,
    win_h: i32,
    monitors: &[MonitorBounds],
) -> Option<WindowPosition> {
    if !is_valid_window_position(pos.x, pos.y) || monitors.is_empty() {
        return None;
    }
    let w = win_w.max(1);
    let h = win_h.max(1);

    // Pick the monitor with the largest overlap area; if none overlap, pick nearest center/distance.
    let mut best_mon = monitors[0];
    let mut best_overlap: i64 = -1;
    let mut best_dist_sq: i128 = i128::MAX;

    let win_right = pos.x as i64 + w as i64;
    let win_bottom = pos.y as i64 + h as i64;

    for &m in monitors {
        let m_right = m.x as i64 + m.width as i64;
        let m_bottom = m.y as i64 + m.height as i64;
        let ox = (win_right.min(m_right) - (pos.x as i64).max(m.x as i64)).max(0);
        let oy = (win_bottom.min(m_bottom) - (pos.y as i64).max(m.y as i64)).max(0);
        let overlap = ox * oy;

        let cx = pos.x as i128 + (w as i128) / 2;
        let cy = pos.y as i128 + (h as i128) / 2;
        let clamped_cx = cx.clamp(m.x as i128, (m_right - 1).max(m.x as i64) as i128);
        let clamped_cy = cy.clamp(m.y as i128, (m_bottom - 1).max(m.y as i64) as i128);
        let dx = cx - clamped_cx;
        let dy = cy - clamped_cy;
        let dist_sq = dx * dx + dy * dy;

        if overlap > best_overlap || (overlap == best_overlap && dist_sq < best_dist_sq) {
            best_overlap = overlap;
            best_dist_sq = dist_sq;
            best_mon = m;
        }
    }

    let max_x = best_mon.x + (best_mon.width - w).max(0);
    let max_y = best_mon.y + (best_mon.height - h).max(0);
    Some(WindowPosition {
        x: pos.x.clamp(best_mon.x, max_x),
        y: pos.y.clamp(best_mon.y, max_y),
    })
}

/// Compute the overlay position anchored to a target rect (active window or display)
/// and clamped within the containing screen's visible frame (top-left CG coordinates).
/// Returns `None` for degenerate/tiny helper windows (< 200x120).
#[allow(dead_code)]
pub fn compute_follow_position(
    target: MonitorBounds,
    visible: MonitorBounds,
    win_w: i32,
    win_h: i32,
    anchor: OverlayFollowAnchor,
    margin: i32,
) -> Option<WindowPosition> {
    if target.width < 200 || target.height < 120 || visible.width <= 0 || visible.height <= 0 {
        return None;
    }
    let w = win_w.max(1);
    let h = win_h.max(1);
    let m = margin.max(0);

    let (raw_x, raw_y) = match anchor {
        OverlayFollowAnchor::TopRight => (target.x + target.width - w - m, target.y + m),
        OverlayFollowAnchor::TopCenter => (target.x + (target.width - w) / 2, target.y + m),
        OverlayFollowAnchor::BottomCenter => (
            target.x + (target.width - w) / 2,
            target.y + target.height - h - m,
        ),
        OverlayFollowAnchor::BottomRight => (
            target.x + target.width - w - m,
            target.y + target.height - h - m,
        ),
    };

    let max_x = visible.x + (visible.width - w).max(0);
    let max_y = visible.y + (visible.height - h).max(0);
    Some(WindowPosition {
        x: raw_x.clamp(visible.x, max_x),
        y: raw_y.clamp(visible.y, max_y),
    })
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
    #[serde(default)]
    pub overlay_position: Option<WindowPosition>,
    #[serde(default = "default_true")]
    pub dictation_auto_paste: bool,
    #[serde(default)]
    pub dictation_delivery: DictationDelivery,
    #[serde(default)]
    pub dictation_hotkey_behavior: MicGateBehavior,
    #[serde(default)]
    pub overlay_follow_mode: OverlayFollowMode,
    #[serde(default)]
    pub overlay_follow_anchor: OverlayFollowAnchor,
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
            overlay_position: None,
            dictation_auto_paste: true,
            dictation_delivery: DictationDelivery::Burst,
            dictation_hotkey_behavior: MicGateBehavior::Toggle,
            overlay_follow_mode: OverlayFollowMode::Fixed,
            overlay_follow_anchor: OverlayFollowAnchor::BottomCenter,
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

#[cfg(test)]
mod tests {
    use super::{
        clamp_overlay_position, compute_follow_position, is_valid_window_position, DesktopSettings,
        DictationDelivery, MicGateBehavior, MonitorBounds, OverlayFollowAnchor, OverlayFollowMode,
        WindowPosition,
    };

    #[test]
    fn settings_deserialize_legacy_json_with_f2_and_follow_defaults() {
        let json = r#"{"server_url":"http://127.0.0.1:8765","shortcuts":{"start_stop":"Alt+Shift+S","grab_frame":"Alt+Shift+G","mic_gate":"Alt+Shift+M"}}"#;
        let parsed: DesktopSettings = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.overlay_position, None);
        assert!(parsed.dictation_auto_paste);
        assert_eq!(parsed.dictation_delivery, DictationDelivery::Burst);
        assert_eq!(parsed.dictation_hotkey_behavior, MicGateBehavior::Toggle);
        assert_eq!(parsed.overlay_follow_mode, OverlayFollowMode::Fixed);
        assert_eq!(parsed.overlay_follow_anchor, OverlayFollowAnchor::BottomCenter);
        assert_eq!(parsed.shortcuts.dictate, "Alt+Shift+D");
    }

    #[test]
    fn compute_follow_position_anchors_and_clamps() {
        let visible = MonitorBounds {
            x: 0,
            y: 25,
            width: 1440,
            height: 875,
        };
        let win = MonitorBounds {
            x: 200,
            y: 100,
            width: 800,
            height: 600,
        };
        assert_eq!(
            compute_follow_position(win, visible, 236, 46, OverlayFollowAnchor::BottomCenter, 16),
            Some(WindowPosition { x: 482, y: 638 })
        );
        assert_eq!(
            compute_follow_position(win, visible, 236, 46, OverlayFollowAnchor::TopRight, 16),
            Some(WindowPosition { x: 748, y: 116 })
        );

        // Tiny tooltip / popup window is ignored
        let tiny = MonitorBounds {
            x: 100,
            y: 100,
            width: 120,
            height: 40,
        };
        assert_eq!(
            compute_follow_position(tiny, visible, 236, 46, OverlayFollowAnchor::BottomCenter, 16),
            None
        );

        // Window extending off-screen left/bottom clamps safely inside visible frame
        let left_screen = MonitorBounds {
            x: -1920,
            y: 0,
            width: 1920,
            height: 1055,
        };
        let off_win = MonitorBounds {
            x: -2000,
            y: 900,
            width: 500,
            height: 400,
        };
        assert_eq!(
            compute_follow_position(
                off_win,
                left_screen,
                236,
                46,
                OverlayFollowAnchor::BottomCenter,
                16
            ),
            Some(WindowPosition { x: -1868, y: 1009 })
        );
    }

    #[test]
    fn settings_deserialize_without_overlay_position_defaults_to_none() {
        let json = r#"{"server_url":"http://127.0.0.1:8765"}"#;
        let parsed: DesktopSettings = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.overlay_position, None);
    }

    #[test]
    fn settings_roundtrip_preserves_overlay_position() {
        let mut cfg = DesktopSettings::default();
        cfg.overlay_position = Some(WindowPosition { x: 24, y: 1034 });
        let json = serde_json::to_string(&cfg).unwrap();
        let parsed: DesktopSettings = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.overlay_position, Some(WindowPosition { x: 24, y: 1034 }));
    }

    #[test]
    fn rejects_win32_minimized_sentinel_positions() {
        assert!(!is_valid_window_position(-32000, -32000));
        assert!(is_valid_window_position(-1920, 400));
        assert!(is_valid_window_position(0, 1034));
    }

    #[test]
    fn clamp_preserves_position_over_taskbar_and_recovers_unplugged_display() {
        let primary = MonitorBounds {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        };
        let secondary_left = MonitorBounds {
            x: -1920,
            y: 0,
            width: 1920,
            height: 1080,
        };

        // Exact taskbar bottom-left corner position stays untouched.
        assert_eq!(
            clamp_overlay_position(WindowPosition { x: 16, y: 1034 }, 176, 46, &[primary]),
            Some(WindowPosition { x: 16, y: 1034 })
        );

        // Secondary left monitor position stays intact when both displays are present.
        assert_eq!(
            clamp_overlay_position(
                WindowPosition { x: -1900, y: 1034 },
                176,
                46,
                &[primary, secondary_left]
            ),
            Some(WindowPosition { x: -1900, y: 1034 })
        );

        // If external right/left monitor is unplugged, clamp brings overlay back on-screen.
        assert_eq!(
            clamp_overlay_position(WindowPosition { x: 2400, y: 1400 }, 176, 46, &[primary]),
            Some(WindowPosition { x: 1744, y: 1034 })
        );
        assert_eq!(
            clamp_overlay_position(WindowPosition { x: -1900, y: 500 }, 176, 46, &[primary]),
            Some(WindowPosition { x: 0, y: 500 })
        );
    }
}
