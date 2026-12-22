use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum PasteOutcome {
    Pasted { text: String },
    Copied { text: String, reason: Option<String> },
    Empty,
}

/// Initialize background foreground-window tracking (needed on Windows so clicking
/// a HUD button still knows which external app to paste back into).
pub fn init_foreground_tracker() {
    #[cfg(target_os = "windows")]
    win::init_foreground_tracker();
}

pub fn accessibility_trusted(prompt: bool) -> Option<bool> {
    #[cfg(target_os = "macos")]
    {
        Some(crate::macos_window::accessibility_trusted(prompt))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = prompt;
        None
    }
}

pub fn open_accessibility_settings() {
    #[cfg(target_os = "macos")]
    crate::macos_window::open_accessibility_settings();
}

pub fn set_clipboard_text(text: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        crate::macos_window::set_clipboard_text(text)
    }
    #[cfg(target_os = "windows")]
    {
        win::set_clipboard_text(text)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = text;
        Err("Clipboard copy is not implemented on this OS.".to_string())
    }
}

pub fn copy_and_optionally_paste(text: &str, auto_paste: bool) -> PasteOutcome {
    if text.trim().is_empty() {
        return PasteOutcome::Empty;
    }

    if let Err(err) = set_clipboard_text(text) {
        return PasteOutcome::Copied {
            text: text.to_string(),
            reason: Some(err),
        };
    }

    if !auto_paste {
        return PasteOutcome::Copied {
            text: text.to_string(),
            reason: None,
        };
    }

    #[cfg(target_os = "macos")]
    {
        match crate::macos_window::paste_to_external_app() {
            0 => PasteOutcome::Pasted {
                text: text.to_string(),
            },
            1 => PasteOutcome::Copied {
                text: text.to_string(),
                reason: Some(
                    "Copied to clipboard. Grant Accessibility permission in Settings to auto-paste."
                        .to_string(),
                ),
            },
            _ => PasteOutcome::Copied {
                text: text.to_string(),
                reason: Some("Copied to clipboard (could not synthesize Cmd+V).".to_string()),
            },
        }
    }

    #[cfg(target_os = "windows")]
    {
        match win::paste_to_external_app() {
            Ok(()) => PasteOutcome::Pasted {
                text: text.to_string(),
            },
            Err(reason) => PasteOutcome::Copied {
                text: text.to_string(),
                reason: Some(reason),
            },
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        PasteOutcome::Copied {
            text: text.to_string(),
            reason: Some("Auto-paste is not implemented on this OS; copied to clipboard.".to_string()),
        }
    }
}

#[cfg(target_os = "windows")]
mod win {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};
    use std::sync::Once;
    use std::thread;
    use std::time::Duration;

    use windows::Win32::Foundation::{HANDLE, HGLOBAL, HWND};
    use windows::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
    };
    use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
    use windows::Win32::System::Threading::GetCurrentProcessId;
    use windows::Win32::UI::Accessibility::{SetWinEventHook, HWINEVENTHOOK};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, VIRTUAL_KEY,
        VK_CONTROL,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetForegroundWindow, GetMessageW, GetWindowThreadProcessId, IsWindow,
        SetForegroundWindow, TranslateMessage, EVENT_SYSTEM_FOREGROUND, MSG,
        WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS,
    };

    const CF_UNICODETEXT_ID: u32 = 13;
    const VK_V_CODE: u16 = 0x56;

    static LAST_EXTERNAL_HWND: AtomicIsize = AtomicIsize::new(0);
    static SELF_PID: AtomicU32 = AtomicU32::new(0);
    static TRACKER_INIT: Once = Once::new();

    fn record_if_external(hwnd: HWND) {
        if hwnd.0.is_null() {
            return;
        }
        let mut pid = 0u32;
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
        }
        let self_pid = SELF_PID.load(Ordering::Relaxed);
        if pid != 0 && pid != self_pid {
            LAST_EXTERNAL_HWND.store(hwnd.0 as isize, Ordering::SeqCst);
        }
    }

    unsafe extern "system" fn win_event_proc(
        _hook: HWINEVENTHOOK,
        event: u32,
        hwnd: HWND,
        _id_object: i32,
        _id_child: i32,
        _event_thread: u32,
        _event_time: u32,
    ) {
        if event == EVENT_SYSTEM_FOREGROUND {
            record_if_external(hwnd);
        }
    }

    pub fn init_foreground_tracker() {
        TRACKER_INIT.call_once(|| {
            let pid = unsafe { GetCurrentProcessId() };
            SELF_PID.store(pid, Ordering::Relaxed);
            let initial = unsafe { GetForegroundWindow() };
            record_if_external(initial);

            let _ = thread::Builder::new()
                .name("lt-fg-tracker".to_string())
                .spawn(|| unsafe {
                    let _hook = SetWinEventHook(
                        EVENT_SYSTEM_FOREGROUND,
                        EVENT_SYSTEM_FOREGROUND,
                        None,
                        Some(win_event_proc),
                        0,
                        0,
                        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                    );
                    let mut msg = MSG::default();
                    while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                });
        });
    }

    pub fn set_clipboard_text(text: &str) -> Result<(), String> {
        let mut utf16: Vec<u16> = text.encode_utf16().collect();
        utf16.push(0);
        let byte_len = utf16.len() * size_of::<u16>();

        unsafe {
            let mut opened = false;
            for _ in 0..5 {
                if OpenClipboard(None).is_ok() {
                    opened = true;
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
            if !opened {
                return Err("Clipboard is busy; could not open Windows clipboard.".to_string());
            }

            let res = (|| -> Result<(), String> {
                EmptyClipboard().map_err(|e| format!("EmptyClipboard failed: {e}"))?;
                let hmem: HGLOBAL = GlobalAlloc(GMEM_MOVEABLE, byte_len)
                    .map_err(|e| format!("GlobalAlloc failed: {e}"))?;
                let locked = GlobalLock(hmem);
                if locked.is_null() {
                    return Err("GlobalLock failed for clipboard buffer.".to_string());
                }
                std::ptr::copy_nonoverlapping(utf16.as_ptr(), locked as *mut u16, utf16.len());
                let _ = GlobalUnlock(hmem);
                SetClipboardData(CF_UNICODETEXT_ID, Some(HANDLE(hmem.0)))
                    .map_err(|e| format!("SetClipboardData failed: {e}"))?;
                Ok(())
            })();

            let _ = CloseClipboard();
            res
        }
    }

    fn key_input(vk: VIRTUAL_KEY, key_up: bool) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: 0,
                    dwFlags: if key_up {
                        KEYEVENTF_KEYUP
                    } else {
                        Default::default()
                    },
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    pub fn paste_to_external_app() -> Result<(), String> {
        init_foreground_tracker();
        unsafe {
            let current = GetForegroundWindow();
            let mut current_pid = 0u32;
            if !current.0.is_null() {
                GetWindowThreadProcessId(current, Some(&mut current_pid));
            }
            let self_pid = SELF_PID.load(Ordering::Relaxed);
            if current_pid == self_pid || current.0.is_null() {
                let saved_raw = LAST_EXTERNAL_HWND.load(Ordering::SeqCst);
                if saved_raw != 0 {
                    let target = HWND(saved_raw as *mut c_void);
                    if IsWindow(Some(target)).as_bool() {
                        let _ = SetForegroundWindow(target);
                        thread::sleep(Duration::from_millis(65));
                    }
                }
            } else {
                record_if_external(current);
            }

            let inputs = [
                key_input(VK_CONTROL, false),
                key_input(VIRTUAL_KEY(VK_V_CODE), false),
                key_input(VIRTUAL_KEY(VK_V_CODE), true),
                key_input(VK_CONTROL, true),
            ];
            let sent = SendInput(&inputs, size_of::<INPUT>() as i32);
            if sent != inputs.len() as u32 {
                return Err(
                    "Copied to clipboard (Windows blocked paste into this window — press Ctrl+V)."
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}
