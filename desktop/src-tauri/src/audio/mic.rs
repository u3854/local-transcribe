use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, Host, SampleFormat, StreamConfig};

use super::resampler::LinearResampler;

pub const TARGET_SAMPLE_RATE: usize = 16_000;

/// Spawn a `cpal` capture thread where device lookup, config query, stream creation,
/// and playback all occur on the same OS thread (crucial for Windows COM STA).
pub fn spawn_cpal_capture_thread<F>(
    resolve_device: F,
    use_output_config: bool,
    label: &'static str,
    stop_flag: Arc<AtomicBool>,
    out_buf: Arc<Mutex<VecDeque<f32>>>,
    on_error: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<JoinHandle<()>, String>
where
    F: FnOnce(&Host) -> Result<Device, String> + Send + 'static,
{
    let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let thread_stop = Arc::clone(&stop_flag);

    let handle = thread::spawn(move || {
        let stop_flag = thread_stop;
        let host = cpal::default_host();
        let device = match resolve_device(&host) {
            Ok(d) => d,
            Err(e) => {
                let _ = init_tx.send(Err(e));
                return;
            }
        };

        let supported = if use_output_config {
            device.default_output_config()
        } else {
            device.default_input_config()
        };
        let supported = match supported {
            Ok(cfg) => cfg,
            Err(e) => {
                let _ = init_tx.send(Err(format!("Failed reading {label} config: {e}")));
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
            let out_buf = Arc::clone(&out_buf);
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
                if let Ok(mut buf) = out_buf.lock() {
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
                move |err| err_cb_stream(format!("{label} stream error: {err}")),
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
                move |err| err_cb_stream(format!("{label} stream error: {err}")),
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
                move |err| err_cb_stream(format!("{label} stream error: {err}")),
                None,
            ),
            other => {
                let _ = init_tx.send(Err(format!("Unsupported {label} sample format: {other:?}")));
                return;
            }
        };

        let stream = match stream_res {
            Ok(s) => s,
            Err(e) => {
                let _ = init_tx.send(Err(format!("Failed opening {label} stream: {e}")));
                return;
            }
        };

        if let Err(e) = stream.play() {
            let _ = init_tx.send(Err(format!("Failed starting {label} stream: {e}")));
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
            Err(format!("Timed out initializing {label} audio stream."))
        }
    }
}

pub fn spawn_mic_thread(
    mic_device_name: Option<String>,
    stop_flag: Arc<AtomicBool>,
    mic_buf: Arc<Mutex<VecDeque<f32>>>,
    on_error: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<JoinHandle<()>, String> {
    spawn_cpal_capture_thread(
        move |host| {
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
            device.ok_or_else(|| "No microphone input device available.".to_string())
        },
        false,
        "Microphone",
        stop_flag,
        mic_buf,
        on_error,
    )
}
