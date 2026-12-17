use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::mic::{spawn_mic_thread, TARGET_SAMPLE_RATE};
use super::mixer::{spawn_mixer_thread, HOP_SAMPLES};
use super::vad::MicSpeechGate;
use super::{AudioCaptureHandle, LocalMeterPayload};
use crate::config::AudioAppTarget;

pub fn resolve_sidecar_path(bin_name: &str) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
    if let Some(dir) = exe.parent() {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return Ok(sibling);
        }
        let triple = if cfg!(target_arch = "aarch64") {
            "aarch64-apple-darwin"
        } else {
            "x86_64-apple-darwin"
        };
        let suffixed = dir.join(format!("{bin_name}-{triple}"));
        if suffixed.is_file() {
            return Ok(suffixed);
        }
    }
    Err(format!(
        "ScreenCaptureKit helper '{bin_name}' not found next to executable."
    ))
}

struct MacosCaptureHandle {
    stop_flag: Arc<AtomicBool>,
    gate: Arc<Mutex<MicSpeechGate>>,
    sc_child: Arc<Mutex<Option<Child>>>,
    threads: Vec<JoinHandle<()>>,
}

impl AudioCaptureHandle for MacosCaptureHandle {
    fn set_mic_armed(&self, armed: bool) {
        if let Ok(mut g) = self.gate.lock() {
            g.set_armed(armed);
        }
    }

    fn update_vad(&self, enabled: bool, threshold: f32) {
        if let Ok(mut g) = self.gate.lock() {
            g.set_vad(enabled, threshold);
        }
    }

    fn stop(mut self: Box<Self>) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.sc_child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn spawn_sc_audio(
    audio_app: Option<&AudioAppTarget>,
    stop_flag: Arc<AtomicBool>,
    sys_buf: Arc<Mutex<VecDeque<f32>>>,
    on_error: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<Child, String> {
    let bin_path = resolve_sidecar_path("sc_audio_capture")?;
    let mut cmd = Command::new(&bin_path);
    if let Some(app) = audio_app {
        if !app.bundle_id.trim().is_empty() {
            cmd.args(["--bundle-id", app.bundle_id.trim()]);
        }
        if app.process_id > 0 {
            cmd.args(["--pid", &app.process_id.to_string()]);
        }
        if !app.app_name.trim().is_empty() {
            cmd.args(["--app-name", app.app_name.trim()]);
        }
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed launching sc_audio_capture: {e}"))?;

    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "sc_audio_capture stderr unavailable".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "sc_audio_capture stdout unavailable".to_string())?;

    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let err_stop = Arc::clone(&stop_flag);
    let err_cb = Arc::clone(&on_error);

    thread::spawn(move || {
        let reader = BufReader::new(stderr);
        let mut lines = Vec::new();
        let mut notified_ready = false;
        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "READY" {
                notified_ready = true;
                let _ = ready_tx.send(Ok(()));
                continue;
            }
            lines.push(trimmed.clone());
            if notified_ready && !err_stop.load(Ordering::Relaxed) {
                err_cb(trimmed);
            }
        }
        if !notified_ready {
            let msg = if lines.is_empty() {
                "ScreenCaptureKit audio capture failed to start. Check Screen & System Audio Recording permission.".to_string()
            } else {
                lines.join("\n")
            };
            let _ = ready_tx.send(Err(msg));
        }
    });

    match ready_rx.recv_timeout(Duration::from_secs(6)) {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(
                "Timed out waiting for ScreenCaptureKit audio helper. Check Screen & System Audio Recording permission."
                    .to_string(),
            );
        }
    }

    let read_stop = Arc::clone(&stop_flag);
    thread::spawn(move || {
        let mut reader = stdout;
        let mut chunk = [0u8; HOP_SAMPLES * 4];
        while !read_stop.load(Ordering::Relaxed) {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    let usable = n - (n % 4);
                    if usable == 0 {
                        continue;
                    }
                    if let Ok(mut buf) = sys_buf.lock() {
                        for frame in chunk[..usable].chunks_exact(4) {
                            let val = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                            buf.push_back(val);
                        }
                        // Bound buffer to ~3 seconds max to prevent drift
                        while buf.len() > TARGET_SAMPLE_RATE * 3 {
                            buf.pop_front();
                        }
                    }
                }
                Err(_) => break,
            }
        }
    });

    Ok(child)
}

pub fn start_macos_capture(
    mic_device_name: Option<String>,
    audio_app: Option<AudioAppTarget>,
    mic_armed: bool,
    vad_enabled: bool,
    vad_threshold: f32,
    on_pcm16: Box<dyn Fn(Vec<u8>) + Send + Sync>,
    on_meter: Box<dyn Fn(LocalMeterPayload) + Send + Sync>,
    on_error: Box<dyn Fn(String) + Send + Sync>,
) -> Result<Box<dyn AudioCaptureHandle>, String> {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let gate = Arc::new(Mutex::new(MicSpeechGate::new(
        mic_armed,
        vad_enabled,
        vad_threshold,
    )));
    let mic_buf = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(TARGET_SAMPLE_RATE)));
    let sys_buf = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(TARGET_SAMPLE_RATE)));

    let err_arc: Arc<dyn Fn(String) + Send + Sync> = Arc::from(on_error);
    let pcm_arc: Arc<dyn Fn(Vec<u8>) + Send + Sync> = Arc::from(on_pcm16);
    let meter_arc: Arc<dyn Fn(LocalMeterPayload) + Send + Sync> = Arc::from(on_meter);

    let sc_child = spawn_sc_audio(
        audio_app.as_ref(),
        Arc::clone(&stop_flag),
        Arc::clone(&sys_buf),
        Arc::clone(&err_arc),
    )?;
    let sc_child = Arc::new(Mutex::new(Some(sc_child)));

    let mut threads = Vec::new();
    match spawn_mic_thread(
        mic_device_name,
        Arc::clone(&stop_flag),
        Arc::clone(&mic_buf),
        Arc::clone(&err_arc),
    ) {
        Ok(h) => threads.push(h),
        Err(e) => {
            stop_flag.store(true, Ordering::SeqCst);
            if let Ok(mut guard) = sc_child.lock() {
                if let Some(mut c) = guard.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
            return Err(e);
        }
    }

    let mixer_thread = spawn_mixer_thread(
        Arc::clone(&stop_flag),
        Arc::clone(&gate),
        Arc::clone(&mic_buf),
        Arc::clone(&sys_buf),
        pcm_arc,
        meter_arc,
    );
    threads.push(mixer_thread);

    Ok(Box::new(MacosCaptureHandle {
        stop_flag,
        gate,
        sc_child,
        threads,
    }))
}
