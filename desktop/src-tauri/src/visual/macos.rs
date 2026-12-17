use std::fs;
use std::process::Command;

use serde::Deserialize;
use tempfile::NamedTempFile;

use super::{CaptureTargetInfo, GrabbedImage, VisualTargetsPayload};
use crate::audio::macos::resolve_sidecar_path;
use crate::config::AudioAppTarget;

#[derive(Deserialize)]
struct HelperListPayload {
    targets: Vec<CaptureTargetInfo>,
    apps: Vec<AudioAppTarget>,
}

#[derive(Deserialize)]
struct HelperGrabPayload {
    target_label: String,
}

pub fn list_macos_targets() -> VisualTargetsPayload {
    let bin = match resolve_sidecar_path("sc_screen_capture") {
        Ok(p) => p,
        Err(err) => {
            return VisualTargetsPayload {
                supported: false,
                targets: Vec::new(),
                apps: Vec::new(),
                error: Some(err),
            }
        }
    };

    let output = match Command::new(&bin).arg("--list-windows").output() {
        Ok(out) => out,
        Err(err) => {
            return VisualTargetsPayload {
                supported: true,
                targets: Vec::new(),
                apps: Vec::new(),
                error: Some(format!("Failed running sc_screen_capture: {err}")),
            }
        }
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let hint = if stderr.contains("declined TCCs") {
            format!(
                "{stderr} If you recently rebuilt the app, remove stale entries ('-') and re-enable 'Local Transcribe.app', then quit & reopen."
            )
        } else if stderr.is_empty() {
            format!("sc_screen_capture exited with {}", output.status)
        } else {
            stderr
        };
        return VisualTargetsPayload {
            supported: true,
            targets: Vec::new(),
            apps: Vec::new(),
            error: Some(hint),
        };
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    match serde_json::from_str::<HelperListPayload>(stdout.trim()) {
        Ok(parsed) => VisualTargetsPayload {
            supported: true,
            targets: parsed.targets,
            apps: parsed.apps,
            error: None,
        },
        Err(err) => VisualTargetsPayload {
            supported: true,
            targets: Vec::new(),
            apps: Vec::new(),
            error: Some(format!("Invalid sc_screen_capture JSON: {err}")),
        },
    }
}

pub fn grab_macos_jpeg(target_type: &str, target_id: i64) -> Result<GrabbedImage, String> {
    let bin = resolve_sidecar_path("sc_screen_capture")?;
    let tmp = NamedTempFile::new().map_err(|e| format!("Failed creating temp file: {e}"))?;
    let out_path = tmp.path().to_string_lossy().to_string();
    let self_pid = std::process::id().to_string();

    let output = Command::new(&bin)
        .args([
            "--grab",
            "--target-type",
            target_type,
            "--target-id",
            &target_id.to_string(),
            "--max-width",
            "1280",
            "--quality",
            "0.82",
            "--exclude-pid",
            &self_pid,
            "--out",
            &out_path,
        ])
        .output()
        .map_err(|e| format!("Failed executing sc_screen_capture: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("Screen grab failed ({})", output.status)
        } else {
            stderr
        });
    }

    let meta_str = String::from_utf8_lossy(&output.stdout);
    let label = serde_json::from_str::<HelperGrabPayload>(meta_str.trim())
        .map(|m| m.target_label)
        .unwrap_or_else(|_| format!("{target_type}:{target_id}"));

    let jpeg_bytes = fs::read(tmp.path()).map_err(|e| format!("Failed reading grabbed JPEG: {e}"))?;
    if jpeg_bytes.is_empty() {
        return Err("ScreenCaptureKit returned an empty image.".to_string());
    }

    Ok(GrabbedImage {
        jpeg_bytes,
        target_label: label,
    })
}
