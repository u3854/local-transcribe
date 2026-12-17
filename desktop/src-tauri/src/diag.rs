use std::fs::{create_dir_all, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use tauri::{AppHandle, Manager};

static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
static LOG_LOCK: Mutex<()> = Mutex::new(());

fn can_open_for_append(path: &PathBuf) -> bool {
    if let Some(parent) = path.parent() {
        let _ = create_dir_all(parent);
    }
    OpenOptions::new().create(true).append(true).open(path).is_ok()
}

pub fn init(app: &AppHandle) {
    let mut candidates: Vec<PathBuf> = Vec::new();

    // On Windows per-user installs (%LOCALAPPDATA%\Local Transcribe\), keep desktop.log
    // directly inside the install folder alongside local-transcribe-desktop.exe.
    #[cfg(target_os = "windows")]
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("desktop.log"));
        }
    }

    if let Ok(dir) = app.path().app_log_dir() {
        candidates.push(dir.join("desktop.log"));
    }
    if let Ok(dir) = app.path().app_local_data_dir() {
        candidates.push(dir.join("desktop.log"));
    }
    candidates.push(std::env::temp_dir().join("local-transcribe").join("desktop.log"));

    let chosen = candidates
        .into_iter()
        .find(|p| can_open_for_append(p))
        .unwrap_or_else(|| std::env::temp_dir().join("desktop.log"));

    let _ = LOG_PATH.set(chosen.clone());

    log(&format!(
        "=== Local Transcribe v{} started (os={}, arch={}, log={}) ===",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        chosen.display()
    ));

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        log(&format!("RUST PANIC: {info}"));
        prev_hook(info);
    }));

    #[cfg(target_os = "windows")]
    install_windows_exception_logger();
}

pub fn log_path_string() -> Option<String> {
    LOG_PATH.get().map(|p| p.to_string_lossy().to_string())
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
