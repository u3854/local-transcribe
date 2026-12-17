use std::fs::{create_dir_all, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use tauri::{AppHandle, Manager};

static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
static LOG_LOCK: Mutex<()> = Mutex::new(());

pub fn init(app: &AppHandle) {
    let dir = app
        .path()
        .app_log_dir()
        .or_else(|_| app.path().app_local_data_dir())
        .unwrap_or_else(|_| std::env::temp_dir().join("local-transcribe"));
    let _ = create_dir_all(&dir);
    let path = dir.join("desktop.log");
    let _ = LOG_PATH.set(path.clone());

    log(&format!(
        "=== Local Transcribe started (os={}, arch={}) ===",
        std::env::consts::OS,
        std::env::consts::ARCH
    ));

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        log(&format!("RUST PANIC: {info}"));
        prev_hook(info);
    }));

    #[cfg(target_os = "windows")]
    install_windows_exception_logger();
}

pub fn log(msg: &str) {
    let Some(path) = LOG_PATH.get() else {
        eprintln!("{msg}");
        return;
    };
    let _guard = LOG_LOCK.lock();
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{msg}");
        let _ = file.flush();
    }
}

#[cfg(target_os = "windows")]
fn install_windows_exception_logger() {
    use windows::Win32::System::Diagnostics::Debug::{
        SetUnhandledExceptionFilter, EXCEPTION_POINTERS,
    };

    unsafe extern "system" fn handler(info: *const EXCEPTION_POINTERS) -> i32 {
        if !info.is_null() {
            let rec = (*info).ExceptionRecord;
            if !rec.is_null() {
                let code = (*rec).ExceptionCode.0 as u32;
                let addr = (*rec).ExceptionAddress as usize;
                log(&format!(
                    "WINDOWS UNHANDLED EXCEPTION: code=0x{code:08X} addr=0x{addr:X}"
                ));
            }
        }
        0 // EXCEPTION_CONTINUE_SEARCH
    }

    unsafe {
        SetUnhandledExceptionFilter(Some(handler));
    }
}
