use tauri::WebviewWindow;

#[cfg(any(target_os = "windows", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RectBounds {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[cfg(any(target_os = "windows", test))]
fn rects_intersect(a: RectBounds, b: RectBounds) -> bool {
    a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top
}

#[cfg(any(target_os = "windows", test))]
fn is_taskbar_class_name(class_name: &str) -> bool {
    class_name == "Shell_TrayWnd" || class_name == "Shell_SecondaryTrayWnd"
}

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering};

    use tauri::WebviewWindow;
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK};
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetClassNameW, GetMessageW, GetWindow, GetWindowLongPtrW, GetWindowRect,
        IsWindow, IsWindowVisible, KillTimer, SetTimer, SetWindowDisplayAffinity, SetWindowPos,
        TranslateMessage, EVENT_SYSTEM_CAPTUREEND, EVENT_SYSTEM_FOREGROUND, GWL_EXSTYLE,
        GW_HWNDPREV, HWND_TOPMOST, MSG, SWP_ASYNCWINDOWPOS, SWP_NOACTIVATE, SWP_NOMOVE,
        SWP_NOSIZE, WDA_EXCLUDEFROMCAPTURE, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS,
        WM_TIMER, WS_EX_TOPMOST,
    };

    use super::{is_taskbar_class_name, rects_intersect, RectBounds};

    static WATCHED_OVERLAY_HWND: AtomicIsize = AtomicIsize::new(0);
    static BURST_TIMER_ID: AtomicUsize = AtomicUsize::new(0);
    static BURST_REMAINING: AtomicUsize = AtomicUsize::new(0);

    fn rect_to_bounds(r: RECT) -> RectBounds {
        RectBounds {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
        }
    }

    fn get_window_class_name(hwnd: HWND) -> Option<String> {
        let mut buf = [0u16; 128];
        let len = unsafe { GetClassNameW(hwnd, &mut buf) };
        if len <= 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..len as usize]))
    }

    fn needs_topmost_reassert(hwnd: HWND) -> bool {
        if unsafe { !IsWindow(Some(hwnd)).as_bool() || !IsWindowVisible(hwnd).as_bool() } {
            return false;
        }

        let ex_style = unsafe { GetWindowLongPtrW(hwnd, GWL_EXSTYLE) };
        if (ex_style & (WS_EX_TOPMOST.0 as isize)) == 0 {
            return true;
        }

        let mut overlay_rect = RECT::default();
        if unsafe { GetWindowRect(hwnd, &mut overlay_rect) }.is_err() {
            return false;
        }
        let overlay_bounds = rect_to_bounds(overlay_rect);

        // Walk upward in Z-order (GW_HWNDPREV moves toward the top of the Z-stack).
        // If a visible Windows taskbar sits ahead of the overlay AND overlaps it,
        // clicking the taskbar pushed Shell_TrayWnd in front of our HUD.
        // Note: while the Start menu is open, Windows elevates Start/Shell_TrayWnd into
        // ZBID_IMMERSIVE_MOGO, above ZBID_DESKTOP where unsigned HWND_TOPMOST windows live;
        // SetWindowPos can only restore Z-order once Start closes.
        let mut cur = unsafe { GetWindow(hwnd, GW_HWNDPREV) };
        let mut steps = 0usize;
        while let Ok(prev) = cur {
            if prev.0.is_null() || steps >= 128 {
                break;
            }
            steps += 1;
            if unsafe { IsWindowVisible(prev).as_bool() } {
                let mut other_rect = RECT::default();
                if unsafe { GetWindowRect(prev, &mut other_rect) }.is_ok()
                    && rects_intersect(overlay_bounds, rect_to_bounds(other_rect))
                {
                    if let Some(cls) = get_window_class_name(prev) {
                        if is_taskbar_class_name(&cls) {
                            return true;
                        }
                    }
                }
            }
            cur = unsafe { GetWindow(prev, GW_HWNDPREV) };
        }

        false
    }

    fn apply_topmost(hwnd: HWND, async_pos: bool) {
        if unsafe { !IsWindow(Some(hwnd)).as_bool() || !IsWindowVisible(hwnd).as_bool() } {
            return;
        }
        let mut flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE;
        if async_pos {
            flags |= SWP_ASYNCWINDOWPOS;
        }
        unsafe {
            let _ = SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, flags);
        }
    }

    fn reassert_if_occluded(async_pos: bool) {
        let raw = WATCHED_OVERLAY_HWND.load(Ordering::SeqCst);
        if raw == 0 {
            return;
        }
        let hwnd = HWND(raw as *mut c_void);
        if needs_topmost_reassert(hwnd) {
            apply_topmost(hwnd, async_pos);
        }
    }

    unsafe extern "system" fn win_event_proc(
        _hook: HWINEVENTHOOK,
        event: u32,
        _hwnd: HWND,
        _id_object: i32,
        _id_child: i32,
        _id_event_thread: u32,
        _dwms_event_time: u32,
    ) {
        if event == EVENT_SYSTEM_FOREGROUND || event == EVENT_SYSTEM_CAPTUREEND {
            reassert_if_occluded(true);
            // Schedule a short burst of follow-up checks because Explorer / XAML taskbar
            // click handling can re-raise Shell_TrayWnd one or two frames after mouse-up.
            BURST_REMAINING.store(4, Ordering::SeqCst);
            let existing = BURST_TIMER_ID.load(Ordering::SeqCst);
            let next_id = unsafe { SetTimer(None, existing, 50, None) };
            if next_id != 0 {
                BURST_TIMER_ID.store(next_id, Ordering::SeqCst);
            }
        }
    }

    fn start_topmost_watcher(hwnd: HWND) {
        let raw = hwnd.0 as isize;
        let prev = WATCHED_OVERLAY_HWND.swap(raw, Ordering::SeqCst);
        if prev != 0 {
            return;
        }

        let _ = std::thread::Builder::new()
            .name("overlay-topmost-watch".to_string())
            .spawn(move || unsafe {
                let hook_fg = SetWinEventHook(
                    EVENT_SYSTEM_FOREGROUND,
                    EVENT_SYSTEM_FOREGROUND,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let hook_cap = SetWinEventHook(
                    EVENT_SYSTEM_CAPTUREEND,
                    EVENT_SYSTEM_CAPTUREEND,
                    None,
                    Some(win_event_proc),
                    0,
                    0,
                    WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                );
                let watchdog_id = SetTimer(None, 0, 250, None);

                let mut msg = MSG::default();
                while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                    let cur_raw = WATCHED_OVERLAY_HWND.load(Ordering::SeqCst);
                    if cur_raw == 0 || !IsWindow(Some(HWND(cur_raw as *mut c_void))).as_bool() {
                        break;
                    }

                    if msg.message == WM_TIMER {
                        let timer_id = msg.wParam.0;
                        let burst_id = BURST_TIMER_ID.load(Ordering::SeqCst);
                        if burst_id != 0 && timer_id == burst_id {
                            reassert_if_occluded(true);
                            let left = BURST_REMAINING
                                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
                                    Some(v.saturating_sub(1))
                                })
                                .unwrap_or(0);
                            if left <= 1 {
                                let _ = KillTimer(None, burst_id);
                                BURST_TIMER_ID.store(0, Ordering::SeqCst);
                            }
                        } else if watchdog_id != 0 && timer_id == watchdog_id {
                            reassert_if_occluded(true);
                        }
                    }

                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }

                if watchdog_id != 0 {
                    let _ = KillTimer(None, watchdog_id);
                }
                let burst_id = BURST_TIMER_ID.swap(0, Ordering::SeqCst);
                if burst_id != 0 {
                    let _ = KillTimer(None, burst_id);
                }
                if !hook_fg.is_invalid() {
                    let _ = UnhookWinEvent(hook_fg);
                }
                if !hook_cap.is_invalid() {
                    let _ = UnhookWinEvent(hook_cap);
                }
            });
    }

    pub fn ensure_overlay_topmost(window: &WebviewWindow) {
        if let Ok(hwnd) = window.hwnd() {
            WATCHED_OVERLAY_HWND.store(hwnd.0 as isize, Ordering::SeqCst);
            apply_topmost(hwnd, false);
        }
    }

    pub fn configure_overlay_window(window: &WebviewWindow) {
        if let Ok(hwnd) = window.hwnd() {
            unsafe {
                let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
            }
            apply_topmost(hwnd, false);
            start_topmost_watcher(hwnd);
        }
    }
}

#[cfg(target_os = "windows")]
pub fn configure_overlay_window(window: &WebviewWindow) {
    imp::configure_overlay_window(window);
}

#[cfg(target_os = "windows")]
pub fn ensure_overlay_topmost(window: &WebviewWindow) {
    imp::ensure_overlay_topmost(window);
}

#[cfg(not(target_os = "windows"))]
#[allow(dead_code)]
pub fn configure_overlay_window(_window: &WebviewWindow) {}

#[cfg(not(target_os = "windows"))]
#[allow(dead_code)]
pub fn ensure_overlay_topmost(_window: &WebviewWindow) {}

#[cfg(test)]
mod tests {
    use super::{is_taskbar_class_name, rects_intersect, RectBounds};

    #[test]
    fn detects_primary_and_secondary_windows_taskbar_classes() {
        assert!(is_taskbar_class_name("Shell_TrayWnd"));
        assert!(is_taskbar_class_name("Shell_SecondaryTrayWnd"));
        assert!(!is_taskbar_class_name("Progman"));
        assert!(!is_taskbar_class_name("Chrome_WidgetWin_1"));
    }

    #[test]
    fn computes_rect_intersection_for_taskbar_overlap() {
        let taskbar = RectBounds {
            left: 0,
            top: 1032,
            right: 1920,
            bottom: 1080,
        };
        let overlay_bottom_left = RectBounds {
            left: 16,
            top: 1034,
            right: 192,
            bottom: 1080,
        };
        let overlay_above_taskbar = RectBounds {
            left: 16,
            top: 900,
            right: 192,
            bottom: 946,
        };

        assert!(rects_intersect(overlay_bottom_left, taskbar));
        assert!(!rects_intersect(overlay_above_taskbar, taskbar));
    }
}
