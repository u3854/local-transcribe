use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};

use super::mixer::mix_to_pcm16_le;
use super::vad::MicSpeechGate;
use super::{AudioCaptureHandle, LocalMeterPayload};
use crate::config::AudioAppTarget;

const TARGET_SAMPLE_RATE: usize = 16_000;
const HOP_SAMPLES: usize = 800; // 50 ms at 16 kHz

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

struct LinearResampler {
    in_rate: f64,
    out_rate: f64,
    pos: f64,
    prev_sample: Option<f32>,
}

impl LinearResampler {
    fn new(in_rate: u32, out_rate: usize) -> Self {
        Self {
            in_rate: in_rate.max(1) as f64,
            out_rate: out_rate.max(1) as f64,
            pos: 0.0,
            prev_sample: None,
        }
    }

    fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        if (self.in_rate - self.out_rate).abs() < 1.0 {
            return input.to_vec();
        }

        let step = self.in_rate / self.out_rate;
        let mut combined = Vec::with_capacity(input.len() + 1);
        let offset = if let Some(prev) = self.prev_sample {
            combined.push(prev);
            1.0
        } else {
            0.0
        };
        combined.extend_from_slice(input);

        let mut p = self.pos + offset;
        let max_idx = (combined.len() - 1) as f64;
        let mut out = Vec::with_capacity(((input.len() as f64) / step).ceil() as usize + 2);

        while p < max_idx {
            let idx = p.floor() as usize;
            let frac = (p - idx as f64) as f32;
            let a = combined[idx];
            let b = combined[idx + 1];
            out.push(a + (b - a) * frac);
            p += step;
        }

        self.prev_sample = combined.last().copied();
        self.pos = p - (combined.len() - 1) as f64;
        if self.pos < 0.0 {
            self.pos = 0.0;
        }
        out
    }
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

fn spawn_mic_thread(
    mic_device_name: Option<String>,
    stop_flag: Arc<AtomicBool>,
    mic_buf: Arc<Mutex<VecDeque<f32>>>,
    on_error: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<JoinHandle<()>, String> {
    let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let thread_stop = Arc::clone(&stop_flag);

    let handle = thread::spawn(move || {
        let stop_flag = thread_stop;
        let host = cpal::default_host();
        let device = if let Some(ref target_name) = mic_device_name {
            host.input_devices()
                .ok()
                .and_then(|mut list| {
                    list.find(|d| d.name().ok().as_deref() == Some(target_name.as_str()))
                })
                .or_else(|| host.default_input_device())
        } else {
            host.default_input_device()
        };

        let Some(device) = device else {
            let _ = init_tx.send(Err("No microphone input device available.".to_string()));
            return;
        };

        let supported = match device.default_input_config() {
            Ok(cfg) => cfg,
            Err(e) => {
                let _ = init_tx.send(Err(format!("Failed reading mic input config: {e}")));
                return;
            }
        };

        let channels = supported.channels().max(1) as usize;
        let in_rate = supported.sample_rate().0;
        let sample_format = supported.sample_format();
        let config: StreamConfig = supported.into();

        let resampler = Arc::new(Mutex::new(LinearResampler::new(
            in_rate,
            TARGET_SAMPLE_RATE,
        )));

        let push_mono = {
            let mic_buf = Arc::clone(&mic_buf);
            let resampler = Arc::clone(&resampler);
            let stop_flag = Arc::clone(&stop_flag);
            move |mono: &[f32]| {
                if stop_flag.load(Ordering::Relaxed) {
                    return;
                }
                let resampled = if let Ok(mut rs) = resampler.lock() {
                    rs.process(mono)
                } else {
                    return;
                };
                if let Ok(mut buf) = mic_buf.lock() {
                    buf.extend(resampled);
                    while buf.len() > TARGET_SAMPLE_RATE * 3 {
                        buf.pop_front();
                    }
                }
            }
        };

        let err_cb_stream = Arc::clone(&on_error);
        let stream_res = match sample_format {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _| {
                    let mut mono = Vec::with_capacity(data.len() / channels + 1);
                    for frame in data.chunks(channels) {
                        let sum: f32 = frame.iter().copied().sum();
                        mono.push(sum / frame.len().max(1) as f32);
                    }
                    push_mono(&mono);
                },
                move |err| err_cb_stream(format!("Mic stream error: {err}")),
                None,
            ),
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    let mut mono = Vec::with_capacity(data.len() / channels + 1);
                    for frame in data.chunks(channels) {
                        let sum: f32 = frame.iter().map(|&s| s as f32 / 32768.0).sum();
                        mono.push(sum / frame.len().max(1) as f32);
                    }
                    push_mono(&mono);
                },
                move |err| err_cb_stream(format!("Mic stream error: {err}")),
                None,
            ),
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    let mut mono = Vec::with_capacity(data.len() / channels + 1);
                    for frame in data.chunks(channels) {
                        let sum: f32 = frame
                            .iter()
                            .map(|&s| (s as f32 - 32768.0) / 32768.0)
                            .sum();
                        mono.push(sum / frame.len().max(1) as f32);
                    }
                    push_mono(&mono);
                },
                move |err| err_cb_stream(format!("Mic stream error: {err}")),
                None,
            ),
            other => {
                let _ = init_tx.send(Err(format!("Unsupported mic sample format: {other:?}")));
                return;
            }
        };

        let stream = match stream_res {
            Ok(s) => s,
            Err(e) => {
                let _ = init_tx.send(Err(format!(
                    "Failed opening microphone stream (check Microphone permission): {e}"
                )));
                return;
            }
        };

        if let Err(e) = stream.play() {
            let _ = init_tx.send(Err(format!("Failed starting microphone stream: {e}")));
            return;
        }

        let _ = init_tx.send(Ok(()));
        while !stop_flag.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(50));
        }
        drop(stream);
    });

    match init_rx.recv_timeout(Duration::from_secs(5)) {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(e)
        }
        Err(_) => {
            stop_flag.store(true, Ordering::SeqCst);
            let _ = handle.join();
            Err("Timed out initializing microphone input.".to_string())
        }
    }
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

    let mix_stop = Arc::clone(&stop_flag);
    let mix_gate = Arc::clone(&gate);
    let mix_mic = Arc::clone(&mic_buf);
    let mix_sys = Arc::clone(&sys_buf);
    let mixer_thread = thread::spawn(move || {
        let mut last_meter = Instant::now();
        while !mix_stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(50));
            if mix_stop.load(Ordering::Relaxed) {
                break;
            }

            let sys_hop: Vec<f32> = if let Ok(mut sb) = mix_sys.lock() {
                let take = sb.len().min(HOP_SAMPLES);
                let mut v: Vec<f32> = sb.drain(..take).collect();
                if v.len() < HOP_SAMPLES {
                    v.resize(HOP_SAMPLES, 0.0);
                }
                v
            } else {
                vec![0.0; HOP_SAMPLES]
            };

            let mic_hop: Vec<f32> = if let Ok(mut mb) = mix_mic.lock() {
                let take = mb.len().min(HOP_SAMPLES);
                let mut v: Vec<f32> = mb.drain(..take).collect();
                if v.len() < HOP_SAMPLES {
                    v.resize(HOP_SAMPLES, 0.0);
                }
                v
            } else {
                vec![0.0; HOP_SAMPLES]
            };

            let (gated_mic, mic_rms, mic_speech, mic_armed_now) =
                if let Ok(mut g) = mix_gate.lock() {
                    let (out, rms, sp) = g.process_hop(&mic_hop);
                    (out, rms, sp, g.is_armed())
                } else {
                    (vec![0.0; HOP_SAMPLES], 0.0, false, false)
                };

            let sys_rms = MicSpeechGate::compute_rms(&sys_hop);
            let pcm16 = mix_to_pcm16_le(&gated_mic, &sys_hop, mic_armed_now);
            pcm_arc(pcm16);

            if last_meter.elapsed() >= Duration::from_millis(80) {
                last_meter = Instant::now();
                meter_arc(LocalMeterPayload {
                    mic_rms,
                    sys_rms,
                    mic_speech,
                    mic_armed: mic_armed_now,
                });
            }
        }
    });
    threads.push(mixer_thread);

    Ok(Box::new(MacosCaptureHandle {
        stop_flag,
        gate,
        sc_child,
        threads,
    }))
}
