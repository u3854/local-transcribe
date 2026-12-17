pub mod mic;
pub mod mixer;
pub mod resampler;
pub mod vad;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "windows")]
pub mod windows;

use serde::Serialize;

use crate::config::AudioAppTarget;

#[derive(Debug, Clone, Serialize)]
pub struct InputDeviceInfo {
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalMeterPayload {
    pub mic_rms: f32,
    pub sys_rms: f32,
    pub mic_speech: bool,
    pub mic_armed: bool,
}

pub trait AudioCaptureHandle: Send {
    fn set_mic_armed(&self, armed: bool);
    fn update_vad(&self, enabled: bool, threshold: f32);
    fn stop(self: Box<Self>);
}

pub fn list_input_devices() -> Vec<InputDeviceInfo> {
    use cpal::traits::{DeviceTrait, HostTrait};
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.name().ok());

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };

    devices
        .filter_map(|d| {
            let name = d.name().ok()?;
            let is_default = default_name.as_deref() == Some(name.as_str());
            Some(InputDeviceInfo { name, is_default })
        })
        .collect()
}

pub fn start_platform_capture(
    mic_device_name: Option<String>,
    audio_app: Option<AudioAppTarget>,
    mic_armed: bool,
    vad_enabled: bool,
    vad_threshold: f32,
    on_pcm16: Box<dyn Fn(Vec<u8>) + Send + Sync>,
    on_meter: Box<dyn Fn(LocalMeterPayload) + Send + Sync>,
    on_error: Box<dyn Fn(String) + Send + Sync>,
) -> Result<Box<dyn AudioCaptureHandle>, String> {
    #[cfg(target_os = "macos")]
    {
        macos::start_macos_capture(
            mic_device_name,
            audio_app,
            mic_armed,
            vad_enabled,
            vad_threshold,
            on_pcm16,
            on_meter,
            on_error,
        )
    }
    #[cfg(target_os = "windows")]
    {
        windows::start_windows_capture(
            mic_device_name,
            audio_app,
            mic_armed,
            vad_enabled,
            vad_threshold,
            on_pcm16,
            on_meter,
            on_error,
        )
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (
            mic_device_name,
            audio_app,
            mic_armed,
            vad_enabled,
            vad_threshold,
            on_pcm16,
            on_meter,
            on_error,
        );
        Err("Native client audio capture is not yet implemented for this OS.".to_string())
    }
}
