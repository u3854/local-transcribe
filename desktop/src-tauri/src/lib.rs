mod audio;
mod client;
mod config;
mod diag;
mod macos_window;
mod paste;
mod visual;
mod windows_window;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex as StdMutex;
use serde::Serialize;
use serde_json::Value;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, Position, State};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

use audio::InputDeviceInfo;
use client::server::{BackendManager, DesktopRuntimeState};
use config::{
    CaptureMode, DesktopSettings, MicGateBehavior, MonitorBounds, OverlayFollowMode, WindowPosition,
};
use visual::VisualTargetsPayload;

struct OverlayPositionTracker {
    restore_ready: AtomicBool,
    persist_enabled: AtomicBool,
    pending: StdMutex<Option<WindowPosition>>,
    seq: AtomicU64,
}

impl Default for OverlayPositionTracker {
    fn default() -> Self {
        Self {
            restore_ready: AtomicBool::new(false),
            persist_enabled: AtomicBool::new(true),
            pending: StdMutex::new(None),
            seq: AtomicU64::new(0),
        }
    }
}

fn collect_monitor_bounds(app: &AppHandle, overlay: &tauri::WebviewWindow) -> Vec<MonitorBounds> {
    let mut monitors = Vec::new();
    if let Ok(list) = app.available_monitors() {
        for m in list {
            let p = m.position();
            let s = m.size();
            monitors.push(MonitorBounds {
                x: p.x,
                y: p.y,
                width: s.width as i32,
                height: s.height as i32,
            });
        }
    }
    if monitors.is_empty() {
        if let Ok(Some(m)) = overlay.current_monitor().or_else(|_| app.primary_monitor()) {
            let p = m.position();
            let s = m.size();
            monitors.push(MonitorBounds {
                x: p.x,
                y: p.y,
                width: s.width as i32,
                height: s.height as i32,
            });
        }
    }
    monitors
}

fn restore_overlay_position(
    app: &AppHandle,
    overlay: &tauri::WebviewWindow,
    saved: Option<WindowPosition>,
) {
    let Some(saved_pos) = saved else {
        return;
    };
    let monitors = collect_monitor_bounds(app, overlay);
    let size = overlay.outer_size().ok();
    let win_w = size.map(|s| s.width as i32).unwrap_or(236);
    let win_h = size.map(|s| s.height as i32).unwrap_or(46);
    if let Some(target) = config::clamp_overlay_position(saved_pos, win_w, win_h, &monitors) {
        let _ = overlay.set_position(Position::Physical(PhysicalPosition::new(
            target.x, target.y,
        )));
    }
}

fn flush_pending_overlay_position(app: &AppHandle) {
    let Some(tracker) = app.try_state::<OverlayPositionTracker>() else {
        return;
    };
    let Some(pos) = tracker.pending.lock().ok().and_then(|mut p| p.take()) else {
        return;
    };
    if let Some(mgr) = app.try_state::<BackendManager>() {
        let mgr = mgr.inner().clone();
        let _ = tauri::async_runtime::block_on(mgr.set_overlay_position(pos));
    }
}

fn toggle_window_visibility(app: &AppHandle, label: &str) {
    if let Some(win) = app.get_webview_window(label) {
        if win.is_visible().unwrap_or(false) {
            let _ = win.hide();
        } else {
            let _ = win.show();
            let _ = win.set_focus();
            if label == "overlay" {
                windows_window::ensure_overlay_topmost(&win);
            }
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

    let dictate_key = settings.shortcuts.dictate.trim().to_string();
    if !dictate_key.is_empty() {
        gs.on_shortcut(dictate_key.as_str(), |app_handle, _shortcut, event| {
            let mgr = app_handle.state::<BackendManager>().inner().clone();
            let app_cloned = app_handle.clone();
            let ev_state = event.state;
            tauri::async_runtime::spawn(async move {
                let behavior = mgr.dictation_hotkey_behavior().await;
                let res = match (behavior, ev_state) {
                    (MicGateBehavior::Toggle, ShortcutState::Pressed) => mgr.toggle_dictation().await,
                    (MicGateBehavior::Hold, ShortcutState::Pressed) => mgr.start_dictation().await,
                    (MicGateBehavior::Hold, ShortcutState::Released) => mgr.stop_dictation().await,
                    _ => return,
                };
                if let Err(err) = res {
                    let _ = app_cloned.emit("backend:error", serde_json::json!({ "message": err }));
                }
            });
        })
        .map_err(|e| format!("Failed registering Dictate shortcut '{dictate_key}': {e}"))?;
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
async fn start_dictation(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.start_dictation().await
}

#[tauri::command]
async fn stop_dictation(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.stop_dictation().await
}

#[tauri::command]
async fn toggle_dictation(mgr: State<'_, BackendManager>) -> Result<DesktopRuntimeState, String> {
    mgr.toggle_dictation().await
}

#[tauri::command]
async fn quick_copy_latest(mgr: State<'_, BackendManager>) -> Result<String, String> {
    mgr.quick_copy_latest().await
}

#[tauri::command]
fn get_accessibility_status(prompt: Option<bool>) -> Option<bool> {
    paste::accessibility_trusted(prompt.unwrap_or(false))
}

#[tauri::command]
fn open_accessibility_settings() {
    paste::open_accessibility_settings();
}

#[tauri::command]
fn set_overlay_follow_paused(paused: bool) {
    macos_window::set_follow_paused(paused);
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
    let (follow_mode, follow_anchor) = mgr.follow_config().await;
    if let Some(tracker) = app.try_state::<OverlayPositionTracker>() {
        tracker
            .persist_enabled
            .store(follow_mode == OverlayFollowMode::Fixed, Ordering::SeqCst);
    }
    #[cfg(target_os = "macos")]
    if let Some(overlay) = app.get_webview_window("overlay") {
        macos_window::set_follow_config(&overlay, follow_mode, follow_anchor);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = follow_anchor;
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
        .on_window_event(|window, event| match window.label() {
            "main" => {
                if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
            "overlay" => match event {
                tauri::WindowEvent::Moved(pos) => {
                    let app = window.app_handle();
                    if let Some(tracker) = app.try_state::<OverlayPositionTracker>() {
                        if tracker.restore_ready.load(Ordering::SeqCst)
                            && tracker.persist_enabled.load(Ordering::SeqCst)
                            && !macos_window::is_programmatic_move_recent()
                            && !window.is_minimized().unwrap_or(false)
                            && config::is_valid_window_position(pos.x, pos.y)
                        {
                            let next = WindowPosition { x: pos.x, y: pos.y };
                            if let Ok(mut pending) = tracker.pending.lock() {
                                *pending = Some(next);
                            }
                            let seq = tracker.seq.fetch_add(1, Ordering::SeqCst) + 1;
                            let app_cloned = app.clone();
                            tauri::async_runtime::spawn(async move {
                                tokio::time::sleep(std::time::Duration::from_millis(350)).await;
                                let Some(tracker) = app_cloned.try_state::<OverlayPositionTracker>() else {
                                    return;
                                };
                                if tracker.seq.load(Ordering::SeqCst) != seq {
                                    return;
                                }
                                let pending = tracker.pending.lock().ok().and_then(|mut p| p.take());
                                if let (Some(pos), Some(mgr)) = (pending, app_cloned.try_state::<BackendManager>()) {
                                    let _ = mgr.set_overlay_position(pos).await;
                                }
                            });
                        }
                    }
                }
                tauri::WindowEvent::Focused(false) => {
                    if let Some(overlay) = window.app_handle().get_webview_window("overlay") {
                        windows_window::ensure_overlay_topmost(&overlay);
                    }
                }
                _ => {}
            },
            _ => {}
        })
        .setup(|app| {
            let handle = app.handle().clone();
            diag::init(&handle);
            paste::init_foreground_tracker();
            let manager = BackendManager::new(handle.clone());
            manager.start_background_tasks();
            let initial_settings = config::load_settings(&handle);
            app.manage(manager);
            let tracker = OverlayPositionTracker::default();
            tracker.persist_enabled.store(
                initial_settings.overlay_follow_mode == OverlayFollowMode::Fixed,
                Ordering::SeqCst,
            );
            app.manage(tracker);

            #[cfg(target_os = "macos")]
            {
                // Accessory policy is required on macOS so WindowServer honors
                // CanJoinAllSpaces | FullScreenAuxiliary over third-party full-screen Spaces
                // (e.g. full-screen Code - OSS, Zoom, Chrome). Companion window remains accessible
                // from the Floating HUD Expand button and the menu-bar tray icon.
                app.set_activation_policy(tauri::ActivationPolicy::Accessory);

                let overlay = tauri::WebviewWindowBuilder::new(
                    &handle,
                    "overlay",
                    tauri::WebviewUrl::App("overlay.html".into()),
                )
                .title("Local Transcribe HUD")
                .inner_size(236.0, 46.0)
                .decorations(false)
                .transparent(true)
                .always_on_top(true)
                .accept_first_mouse(true)
                .resizable(false)
                .skip_taskbar(true)
                .shadow(false)
                .visible(false)
                .build()?;

                restore_overlay_position(&handle, &overlay, initial_settings.overlay_position);
                macos_window::configure_overlay_window(&overlay);
                macos_window::set_follow_config(
                    &overlay,
                    initial_settings.overlay_follow_mode,
                    initial_settings.overlay_follow_anchor,
                );
                let _ = overlay.show();
            }

            #[cfg(not(target_os = "macos"))]
            if let Some(overlay) = app.get_webview_window("overlay") {
                restore_overlay_position(&handle, &overlay, initial_settings.overlay_position);
                #[cfg(target_os = "windows")]
                windows_window::configure_overlay_window(&overlay);
            }
            if let Some(tracker) = handle.try_state::<OverlayPositionTracker>() {
                tracker.restore_ready.store(true, Ordering::SeqCst);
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
                        flush_pending_overlay_position(app_handle);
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
            start_dictation,
            stop_dictation,
            toggle_dictation,
            quick_copy_latest,
            get_accessibility_status,
            open_accessibility_settings,
            set_overlay_follow_paused,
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
            match event {
                tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit => {
                    flush_pending_overlay_position(app_handle);
                }
                #[cfg(target_os = "macos")]
                tauri::RunEvent::Reopen {
                    has_visible_windows,
                    ..
                } => {
                    let main_hidden = app_handle
                        .get_webview_window("main")
                        .and_then(|w| w.is_visible().ok())
                        .map(|visible| !visible)
                        .unwrap_or(!has_visible_windows);
                    if main_hidden {
                        show_and_focus_window(app_handle, "main");
                    }
                }
                _ => {}
            }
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
