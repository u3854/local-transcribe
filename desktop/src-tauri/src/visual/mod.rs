#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "windows")]
pub mod windows;

use serde::{Deserialize, Serialize};

use crate::config::AudioAppTarget;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureTargetInfo {
    pub target_type: String,
    pub target_id: i64,
    pub title: String,
    pub app_name: String,
    pub bundle_id: String,
    pub process_id: i32,
    pub width: i32,
    pub height: i32,
    pub is_meeting_app: bool,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualTargetsPayload {
    pub supported: bool,
    pub targets: Vec<CaptureTargetInfo>,
    pub apps: Vec<AudioAppTarget>,
    pub error: Option<String>,
}

pub struct GrabbedImage {
    pub jpeg_bytes: Vec<u8>,
    pub target_label: String,
}

pub fn list_targets() -> VisualTargetsPayload {
    #[cfg(target_os = "macos")]
    {
        macos::list_macos_targets()
    }
    #[cfg(target_os = "windows")]
    {
        windows::list_windows_targets()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        VisualTargetsPayload {
            supported: false,
            targets: Vec::new(),
            apps: Vec::new(),
            error: Some("Visual capture not yet implemented on this OS.".to_string()),
        }
    }
}

pub fn grab_jpeg(target_type: &str, target_id: i64) -> Result<GrabbedImage, String> {
    #[cfg(target_os = "macos")]
    {
        macos::grab_macos_jpeg(target_type, target_id)
    }
    #[cfg(target_os = "windows")]
    {
        windows::grab_windows_jpeg(target_type, target_id)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (target_type, target_id);
        Err("Visual capture not yet implemented on this OS.".to_string())
    }
}
