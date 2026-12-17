use tauri::WebviewWindow;

#[cfg(target_os = "macos")]
extern "C" {
    fn lt_configure_overlay_window(ns_window_ptr: *mut std::ffi::c_void);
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
