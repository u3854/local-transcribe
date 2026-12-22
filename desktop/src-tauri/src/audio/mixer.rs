use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::vad::MicSpeechGate;
use super::LocalMeterPayload;

pub const HOP_SAMPLES: usize = 800; // 50 ms at 16 kHz

/// Mix gated mic + system 16 kHz mono float32 hops into little-endian PCM16 bytes.
///
/// When `mic_armed == false`, system audio is passed through at unity gain (1.0)
/// so pure system/video playback retains full volume.
/// When `mic_armed == true`, mic and system are balanced (0.55 * mic + 0.65 * sys)
/// matching `ServerAudioCapture._mixer_loop`.
pub fn mix_to_pcm16_le(mic: &[f32], sys: &[f32], mic_armed: bool) -> Vec<u8> {
    let len = mic.len().max(sys.len());
    let mut bytes = Vec::with_capacity(len * 2);

    for i in 0..len {
        let s = sys.get(i).copied().unwrap_or(0.0);
        let mixed = if mic_armed {
            let m = mic.get(i).copied().unwrap_or(0.0);
            (0.55 * m + 0.65 * s).clamp(-1.0, 1.0)
        } else {
            s.clamp(-1.0, 1.0)
        };
        let pcm16 = (mixed * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        bytes.extend_from_slice(&pcm16.to_le_bytes());
    }
    bytes
}

/// Convert a mic-only 16 kHz mono float32 hop to PCM16 LE at unity gain (1.0)
/// for crisp dictation capture without meeting mix attenuation.
pub fn mono_to_pcm16_le(mic: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(mic.len() * 2);
    for &m in mic {
        let pcm16 = (m.clamp(-1.0, 1.0) * 32767.0)
            .round()
            .clamp(-32768.0, 32767.0) as i16;
        bytes.extend_from_slice(&pcm16.to_le_bytes());
    }
    bytes
}

/// Dedicated 50 ms mic-only sender thread for live dictation mode.
pub fn spawn_mic_only_mixer_thread(
    stop_flag: Arc<AtomicBool>,
    gate: Arc<Mutex<MicSpeechGate>>,
    mic_buf: Arc<Mutex<VecDeque<f32>>>,
    on_pcm16: Arc<dyn Fn(Vec<u8>) + Send + Sync>,
    on_meter: Arc<dyn Fn(LocalMeterPayload) + Send + Sync>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut last_meter = Instant::now();
        while !stop_flag.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(50));
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }

            let mic_hop: Vec<f32> = if let Ok(mut mb) = mic_buf.lock() {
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
                if let Ok(mut g) = gate.lock() {
                    let (out, rms, sp) = g.process_hop(&mic_hop);
                    (out, rms, sp, g.is_armed())
                } else {
                    (vec![0.0; HOP_SAMPLES], 0.0, false, false)
                };

            let pcm16 = mono_to_pcm16_le(&gated_mic);
            on_pcm16(pcm16);

            if last_meter.elapsed() >= Duration::from_millis(80) {
                last_meter = Instant::now();
                on_meter(LocalMeterPayload {
                    mic_rms,
                    sys_rms: 0.0,
                    mic_speech,
                    mic_armed: mic_armed_now,
                });
            }
        }
    })
}

/// Shared 50 ms mixer thread used by both macOS and Windows audio capture adapters.
pub fn spawn_mixer_thread(
    stop_flag: Arc<AtomicBool>,
    gate: Arc<Mutex<MicSpeechGate>>,
    mic_buf: Arc<Mutex<VecDeque<f32>>>,
    sys_buf: Arc<Mutex<VecDeque<f32>>>,
    on_pcm16: Arc<dyn Fn(Vec<u8>) + Send + Sync>,
    on_meter: Arc<dyn Fn(LocalMeterPayload) + Send + Sync>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut last_meter = Instant::now();
        while !stop_flag.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(50));
            if stop_flag.load(Ordering::Relaxed) {
                break;
            }

            let sys_hop: Vec<f32> = if let Ok(mut sb) = sys_buf.lock() {
                let take = sb.len().min(HOP_SAMPLES);
                let mut v: Vec<f32> = sb.drain(..take).collect();
                if v.len() < HOP_SAMPLES {
                    v.resize(HOP_SAMPLES, 0.0);
                }
                v
            } else {
                vec![0.0; HOP_SAMPLES]
            };

            let mic_hop: Vec<f32> = if let Ok(mut mb) = mic_buf.lock() {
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
                if let Ok(mut g) = gate.lock() {
                    let (out, rms, sp) = g.process_hop(&mic_hop);
                    (out, rms, sp, g.is_armed())
                } else {
                    (vec![0.0; HOP_SAMPLES], 0.0, false, false)
                };

            let sys_rms = MicSpeechGate::compute_rms(&sys_hop);
            let pcm16 = mix_to_pcm16_le(&gated_mic, &sys_hop, mic_armed_now);
            on_pcm16(pcm16);

            if last_meter.elapsed() >= Duration::from_millis(80) {
                last_meter = Instant::now();
                on_meter(LocalMeterPayload {
                    mic_rms,
                    sys_rms,
                    mic_speech,
                    mic_armed: mic_armed_now,
                });
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{mix_to_pcm16_le, mono_to_pcm16_le};

    #[test]
    fn mono_dictation_passes_unity_gain_and_clamps() {
        let bytes = mono_to_pcm16_le(&[0.5, -1.5, 1.5]);
        let s0 = i16::from_le_bytes([bytes[0], bytes[1]]);
        let s1 = i16::from_le_bytes([bytes[2], bytes[3]]);
        let s2 = i16::from_le_bytes([bytes[4], bytes[5]]);
        assert!((s0 - 16384).abs() <= 1);
        assert_eq!(s1, -32767);
        assert_eq!(s2, 32767);
    }

    #[test]
    fn system_only_passes_unity_gain_when_mic_disarmed() {
        let mic = vec![0.5f32; 4];
        let sys = vec![0.5f32; 4];
        let bytes = mix_to_pcm16_le(&mic, &sys, false);
        let sample = i16::from_le_bytes([bytes[0], bytes[1]]);
        assert!((sample - 16384).abs() <= 2);
    }

    #[test]
    fn armed_mix_balances_and_clamps() {
        let mic = vec![1.0f32; 2];
        let sys = vec![1.0f32; 2];
        let bytes = mix_to_pcm16_le(&mic, &sys, true);
        let sample = i16::from_le_bytes([bytes[0], bytes[1]]);
        assert_eq!(sample, 32767);
    }
}
