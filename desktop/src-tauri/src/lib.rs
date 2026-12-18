mod audio;
mod client;
mod config;
mod diag;
mod macos_window;
mod visual;
#[cfg(target_os = "windows")]
mod windows_window;

use std::path::{Path, PathBuf};
use serde::Serialize;
use serde_json::Value;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

use audio::InputDeviceInfo;
use client::server::{BackendManager, DesktopRuntimeState};
use config::{CaptureMode, DesktopSettings, MicGateBehavior};
use visual::VisualTargetsPayload;

fn toggle_window_visibility(app: &AppHandle, label: &str) {
    if let Some(win) = app.get_webview_window(label) {
        if win.is_visible().unwrap_or(false) {
            let _ = win.hide();
        } else {
            let _ = win.show();
            let _ = win.set_focus();
        }
    }
}

fn show_and_focus_window(app: &AppHandle, label: &str) {
    if let Some(win) = app.get_webview_window(label) {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

fn register_shortcuts_from_settings(app: &AppHandle, settings: &DesktopSettings) -> Result<(), String> {
    let gs = app.global_shortcut();
    let _ = gs.unregister_all();

    let start_key = settings.shortcuts.start_stop.trim().to_string();
    if !start_key.is_empty() {
        gs.on_shortcut(start_key.as_str(), |app_handle, _shortcut, event| {
            if event.state == ShortcutState::Pressed {
                let mgr = app_handle.state::<BackendManager>().inner().clone();
                let app_cloned = app_handle.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = mgr.toggle_start_stop().await {
                        let _ = app_cloned.emit("backend:error", serde_json::json!({ "message": err }));
                    }
                });
            }
        })
        .map_err(|e| format!("Failed registering Start/Stop shortcut '{start_key}': {e}"))?;
    }

    let grab_key = settings.shortcuts.grab_frame.trim().to_string();
    if !grab_key.is_empty() {
        gs.on_shortcut(grab_key.as_str(), |app_handle, _shortcut, event| {
            if event.state == ShortcutState::Pressed {
                let mgr = app_handle.state::<BackendManager>().inner().clone();
                let app_cloned = app_handle.clone();
                tauri::async_runtime::spawn(async move {
                    if let Err(err) = mgr.grab_frame("manual").await {
                        let _ = app_cloned.emit("backend:error", serde_json::json!({ "message": err }));
                    }
                });
            }
        })
        .map_err(|e| format!("Failed registering Screengrab shortcut '{grab_key}': {e}"))?;
    }

    let mic_key = settings.shortcuts.mic_gate.trim().to_string();
    if !mic_key.is_empty() {
        gs.on_shortcut(mic_key.as_str(), |app_handle, _shortcut, event| {
            let mgr = app_handle.state::<BackendManager>().inner().clone();
            let app_cloned = app_handle.clone();
            let ev_state = event.state;
            tauri::async_runtime::spawn(async move {
                let behavior = mgr.mic_gate_behavior().await;
                let res = match (behavior, ev_state) {
                    (MicGateBehavior::Toggle, ShortcutState::Pressed) => mgr.toggle_mic_armed().await,
                    (MicGateBehavior::Hold, ShortcutState::Pressed) => mgr.set_mic_armed(true).await,
                    (MicGateBehavior::Hold, ShortcutState::Released) => mgr.set_mic_armed(false).await,
                    _ => return,
                };
                if let Err(err) = res {
                    let _ = app_cloned.emit("backend:error", serde_json::json!({ "message": err }));
                }
            });
        })
        .map_err(|e| format!("Failed registering Mic Gate shortcut '{mic_key}': {e}"))?;
    }

    Ok(())
}

#[tauri::command]
async fn get_desktop_state(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    Ok(mgr.snapshot().await)
}

#[tauri::command]
async fn set_server_url(
    mgr: State<'_, BackendManager>,
    url: String,
) -> Result<DesktopRuntimeState, String> {
    mgr.set_server_url(url).await
}

#[tauri::command]
async fn set_capture_mode(
    mgr: State<'_, BackendManager>,
    mode: CaptureMode,
) -> Result<DesktopRuntimeState, String> {
    mgr.set_mode(mode).await
}

#[tauri::command]
async fn set_mic_armed(
    mgr: State<'_, BackendManager>,
    armed: bool,
) -> Result<DesktopRuntimeState, String> {
    mgr.set_mic_armed(armed).await
}

#[tauri::command]
async fn toggle_mic_armed(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.toggle_mic_armed().await
}

#[tauri::command]
async fn start_session(
    mgr: State<'_, BackendManager>,
    session_name: Option<String>,
) -> Result<DesktopRuntimeState, String> {
    mgr.start_session(session_name).await
}

#[tauri::command]
async fn stop_session(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.stop_session().await
}

#[tauri::command]
async fn toggle_start_stop(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.toggle_start_stop().await
}

#[tauri::command]
async fn toggle_pause(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.toggle_pause().await
}

#[tauri::command]
async fn grab_frame(mgr: State<'_, BackendManager>) -> Result<Value, String> {
    mgr.grab_frame("manual").await
}

#[tauri::command]
async fn toggle_auto_visual(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.toggle_auto_visual().await
}

#[tauri::command]
async fn update_settings(
    app: AppHandle,
    mgr: State<'_, BackendManager>,
    settings: DesktopSettings,
) -> Result<DesktopRuntimeState, String> {
    let next = mgr.update_settings(settings.clone()).await?;
    register_shortcuts_from_settings(&app, &next.settings)?;
    Ok(next)
}

#[tauri::command]
async fn list_local_devices() -> Result<Vec<InputDeviceInfo>, String> {
    Ok(tokio::task::spawn_blocking(audio::list_input_devices)
        .await
        .map_err(|e| format!("Failed listing audio devices: {e}"))?)
}

#[tauri::command]
async fn list_local_targets() -> Result<VisualTargetsPayload, String> {
    Ok(tokio::task::spawn_blocking(visual::list_targets)
        .await
        .map_err(|e| format!("Failed listing visual targets: {e}"))?)
}

#[derive(Debug, Clone, Serialize)]
struct DownloadResult {
    filename: String,
    path: String,
}

fn sanitize_download_filename(raw: &str, fallback: &str) -> String {
    let cleaned = raw
        .trim()
        .trim_matches('"')
        .trim_matches('\'');
    let leaf = Path::new(cleaned)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim();
    if leaf.is_empty() || leaf == "." || leaf == ".." {
        fallback.to_string()
    } else {
        leaf.to_string()
    }
}

fn extract_filename_from_disposition(header_val: &str) -> Option<String> {
    for part in header_val.split(';') {
        let trimmed = part.trim();
        if let Some(rest) = trimmed
            .strip_prefix("filename=")
            .or_else(|| trimmed.strip_prefix("FILENAME="))
        {
            return Some(rest.trim().trim_matches('"').to_string());
        }
    }
    None
}

fn unique_download_path(dir: &Path, filename: &str) -> PathBuf {
    let candidate = dir.join(filename);
    if !candidate.exists() {
        return candidate;
    }
    let path = Path::new(filename);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("export");
    let ext = path.extension().and_then(|s| s.to_str());
    for i in 1..1000 {
        let name = match ext {
            Some(e) if !e.is_empty() => format!("{stem} ({i}).{e}"),
            _ => format!("{stem} ({i})"),
        };
        let next = dir.join(name);
        if !next.exists() {
            return next;
        }
    }
    candidate
}

#[tauri::command]
async fn download_export(
    app: AppHandle,
    mgr: tauri::State<'_, BackendManager>,
    url: String,
    fallback_filename: String,
) -> Result<DownloadResult, String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let client_id = mgr.client_id().await;
    let resp = client
        .get(&url)
        .header("X-Client-Id", &client_id)
        .send()
        .await
        .map_err(|e| format!("Export download failed: {e}"))?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("Export failed ({status}): {body}"));
    }

    let header_name = resp
        .headers()
        .get(reqwest::header::CONTENT_DISPOSITION)
        .and_then(|v| v.to_str().ok())
        .and_then(extract_filename_from_disposition);

    let fallback = sanitize_download_filename(&fallback_filename, "export.bin");
    let filename = header_name
        .map(|n| sanitize_download_filename(&n, &fallback))
        .unwrap_or(fallback);

    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("Failed reading export bytes: {e}"))?;

    let downloads_dir = app
        .path()
        .download_dir()
        .map_err(|e| format!("Cannot resolve Downloads folder: {e}"))?;
    tokio::fs::create_dir_all(&downloads_dir)
        .await
        .map_err(|e| format!("Cannot create Downloads folder: {e}"))?;

    let dest = unique_download_path(&downloads_dir, &filename);
    tokio::fs::write(&dest, &bytes)
        .await
        .map_err(|e| format!("Failed writing export file: {e}"))?;

    let final_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&filename)
        .to_string();

    Ok(DownloadResult {
        filename: final_name,
        path: dest.to_string_lossy().to_string(),
    })
}

#[tauri::command]
fn open_companion_window(app: AppHandle) {
    show_and_focus_window(&app, "main");
}

#[tauri::command]
fn toggle_overlay_window(app: AppHandle) {
    toggle_window_visibility(&app, "overlay");
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_and_focus_window(app, "main");
        }))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .on_window_event(|window, event| {
            if window.label() == "main" {
                if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .setup(|app| {
            let handle = app.handle().clone();
            diag::init(&handle);
            let manager = BackendManager::new(handle.clone());
            manager.start_background_tasks();
            let initial_settings = config::load_settings(&handle);
            app.manage(manager);

            if let Some(overlay) = app.get_webview_window("overlay") {
                #[cfg(target_os = "macos")]
                macos_window::configure_overlay_window(&overlay);
                #[cfg(target_os = "windows")]
                windows_window::configure_overlay_window(&overlay);
            }

            if let Err(err) = register_shortcuts_from_settings(&handle, &initial_settings) {
                eprintln!("Shortcut registration warning: {err}");
            }

            let toggle_hud = MenuItem::with_id(app, "toggle_hud", "Show / Hide Floating HUD", true, None::<&str>)?;
            let open_main = MenuItem::with_id(app, "open_main", "Open Companion Window", true, None::<&str>)?;
            let start_stop = MenuItem::with_id(app, "start_stop", "Start / Stop Recording", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit Local Transcribe", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&toggle_hud, &open_main, &start_stop, &quit])?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app_handle, event| match event.id.as_ref() {
                    "toggle_hud" => toggle_window_visibility(app_handle, "overlay"),
                    "open_main" => show_and_focus_window(app_handle, "main"),
                    "start_stop" => {
                        let mgr = app_handle.state::<BackendManager>().inner().clone();
                        tauri::async_runtime::spawn(async move {
                            let _ = mgr.toggle_start_stop().await;
                        });
                    }
                    "quit" => {
                        app_handle.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        toggle_window_visibility(tray.app_handle(), "overlay");
                    }
                });

            if let Some(icon) = app.default_window_icon().cloned() {
                tray_builder = tray_builder.icon(icon);
            }
            let _ = tray_builder.build(app)?;

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_desktop_state,
            set_server_url,
            set_capture_mode,
            set_mic_armed,
            toggle_mic_armed,
            start_session,
            stop_session,
            toggle_start_stop,
            toggle_pause,
            grab_frame,
            toggle_auto_visual,
            update_settings,
            list_local_devices,
            list_local_targets,
            download_export,
            open_companion_window,
            toggle_overlay_window,
        ])
        .build(tauri::generate_context!())
        .expect("error while building local-transcribe desktop app")
        .run(|app_handle, event| {
            #[cfg(target_os = "macos")]
            if let tauri::RunEvent::Reopen {
                has_visible_windows,
                ..
            } = event
            {
                let main_hidden = app_handle
                    .get_webview_window("main")
                    .and_then(|w| w.is_visible().ok())
                    .map(|visible| !visible)
                    .unwrap_or(!has_visible_windows);
                if main_hidden {
                    show_and_focus_window(app_handle, "main");
                }
            }
            #[cfg(not(target_os = "macos"))]
            let _ = (app_handle, event);
        });
}

#[cfg(test)]
mod tests {
    use super::{extract_filename_from_disposition, sanitize_download_filename};

    #[test]
    fn parses_and_sanitizes_content_disposition_filename() {
        let parsed = extract_filename_from_disposition(
            "attachment; filename=\"Standup_notes_20261217.zip\"",
        );
        assert_eq!(parsed.as_deref(), Some("Standup_notes_20261217.zip"));

        let safe = sanitize_download_filename("../../evil/path.txt", "fallback.txt");
        assert_eq!(safe, "path.txt");

        let empty = sanitize_download_filename("..", "fallback.txt");
        assert_eq!(empty, "fallback.txt");
    }
}
