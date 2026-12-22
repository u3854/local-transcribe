use tauri::WebviewWindow;

use crate::config::{OverlayFollowAnchor, OverlayFollowMode};

#[cfg(target_os = "macos")]
extern "C" {
    fn lt_configure_overlay_window(ns_window_ptr: *mut std::ffi::c_void);
    fn lt_macos_set_follow_config(ns_window_ptr: *mut std::ffi::c_void, mode: i32, anchor: i32);
    fn lt_macos_set_follow_paused(paused: bool);
    fn lt_macos_is_programmatic_move_recent() -> bool;
    fn lt_macos_accessibility_trusted(prompt: bool) -> bool;
    fn lt_macos_open_accessibility_settings();
    fn lt_macos_set_clipboard_utf8(utf8: *const std::ffi::c_char) -> bool;
    fn lt_macos_paste_to_external_app() -> i32;
}

pub fn configure_overlay_window(window: &WebviewWindow) {
    #[cfg(target_os = "macos")]
    {
        if let Ok(ptr) = window.ns_window() {
            unsafe {
                lt_configure_overlay_window(ptr);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window;
    }
}

pub fn set_follow_config(
    window: &WebviewWindow,
    mode: OverlayFollowMode,
    anchor: OverlayFollowAnchor,
) {
    #[cfg(target_os = "macos")]
    {
        let mode_id = match mode {
            OverlayFollowMode::Fixed => 0,
            OverlayFollowMode::Display => 1,
            OverlayFollowMode::Window => 2,
        };
        let anchor_id = match anchor {
            OverlayFollowAnchor::TopRight => 0,
            OverlayFollowAnchor::TopCenter => 1,
            OverlayFollowAnchor::BottomCenter => 2,
            OverlayFollowAnchor::BottomRight => 3,
        };
        if let Ok(ptr) = window.ns_window() {
            unsafe {
                lt_macos_set_follow_config(ptr, mode_id, anchor_id);
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (window, mode, anchor);
    }
}

pub fn set_follow_paused(paused: bool) {
    #[cfg(target_os = "macos")]
    unsafe {
        lt_macos_set_follow_paused(paused);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = paused;
    }
}

pub fn is_programmatic_move_recent() -> bool {
    #[cfg(target_os = "macos")]
    unsafe {
        lt_macos_is_programmatic_move_recent()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(target_os = "macos")]
pub fn accessibility_trusted(prompt: bool) -> bool {
    unsafe { lt_macos_accessibility_trusted(prompt) }
}

#[cfg(target_os = "macos")]
pub fn open_accessibility_settings() {
    unsafe {
        lt_macos_open_accessibility_settings();
    }
}

#[cfg(target_os = "macos")]
pub fn set_clipboard_text(text: &str) -> Result<(), String> {
    let cstr = std::ffi::CString::new(text)
        .map_err(|_| "Clipboard text contains an interior NUL byte".to_string())?;
    let ok = unsafe { lt_macos_set_clipboard_utf8(cstr.as_ptr()) };
    if ok {
        Ok(())
    } else {
        Err("Failed writing to macOS clipboard".to_string())
    }
}

#[cfg(target_os = "macos")]
pub fn paste_to_external_app() -> i32 {
    unsafe { lt_macos_paste_to_external_app() }
}
