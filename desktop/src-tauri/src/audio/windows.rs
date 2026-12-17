use std::collections::VecDeque;
use std::mem::{size_of, ManuallyDrop};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use cpal::traits::HostTrait;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::{
    ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
    IAudioCaptureClient, IAudioClient, AUDIOCLIENT_ACTIVATION_PARAMS,
    AUDIOCLIENT_ACTIVATION_PARAMS_0, AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
    AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS, AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_LOOPBACK,
    AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
    VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, WAVEFORMATEX, WAVE_FORMAT_PCM,
};
use windows::Win32::Media::Multimedia::WAVE_FORMAT_IEEE_FLOAT;
use windows::Win32::System::Com::StructuredStorage::{
    PROPVARIANT, PROPVARIANT_0, PROPVARIANT_0_0, PROPVARIANT_0_0_0,
};
use windows::Win32::System::Com::{
    CoInitializeEx, CoTaskMemAlloc, CoUninitialize, BLOB, COINIT_MULTITHREADED,
};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::Threading::{
    CreateEventW, OpenProcess, QueryFullProcessImageNameW, SetEvent, WaitForSingleObject,
    PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::Variant::VT_BLOB;
use windows_core::{implement, Interface, Ref, Result as WinResult, HRESULT, PWSTR};

use super::mic::{spawn_cpal_capture_thread, spawn_mic_thread, TARGET_SAMPLE_RATE};
use super::mixer::spawn_mixer_thread;
use super::resampler::LinearResampler;
use super::vad::MicSpeechGate;
use super::{AudioCaptureHandle, LocalMeterPayload};
use crate::config::AudioAppTarget;
use crate::diag;

struct ComGuard(bool);

impl ComGuard {
    fn init_mta() -> Self {
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        Self(hr.is_ok())
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

struct EventHandle(HANDLE);
unsafe impl Send for EventHandle {}
unsafe impl Sync for EventHandle {}

impl Drop for EventHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

struct WindowsCaptureHandle {
    stop_flag: Arc<AtomicBool>,
    gate: Arc<Mutex<MicSpeechGate>>,
    threads: Vec<JoinHandle<()>>,
}

impl AudioCaptureHandle for WindowsCaptureHandle {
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
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

#[implement(IActivateAudioInterfaceCompletionHandler)]
struct ActivationHandler {
    event: Arc<EventHandle>,
}

impl IActivateAudioInterfaceCompletionHandler_Impl for ActivationHandler_Impl {
    #[allow(non_snake_case)]
    fn ActivateCompleted(
        &self,
        _activateoperation: Ref<'_, IActivateAudioInterfaceAsyncOperation>,
    ) -> WinResult<()> {
        diag::log("[audio::windows] ActivateCompleted callback fired");
        unsafe {
            let _ = SetEvent(self.event.0);
        }
        Ok(())
    }
}

fn process_exe_name(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 512];
        let mut size = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut size,
        )
        .is_ok();
        let _ = CloseHandle(handle);
        if !ok || size == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..size as usize]);
        Path::new(&full)
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
    }
}

fn resolve_target_pid(app: &AudioAppTarget) -> Option<u32> {
    if app.process_id > 0 {
        let pid = app.process_id as u32;
        if let Some(exe) = process_exe_name(pid) {
            if app.bundle_id.is_empty() || exe == app.bundle_id.to_ascii_lowercase() {
                return Some(pid);
            }
        }
    }
    let want_exe = app.bundle_id.trim().to_ascii_lowercase();
    if want_exe.is_empty() {
        return None;
    }
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0).ok()?;
        let mut entry = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut found: Option<u32> = None;
        if Process32FirstW(snap, &mut entry).is_ok() {
            loop {
                let len = entry
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(entry.szExeFile.len());
                let exe = String::from_utf16_lossy(&entry.szExeFile[..len]).to_ascii_lowercase();
                if exe == want_exe && entry.th32ProcessID != 0 {
                    found = Some(entry.th32ProcessID);
                    break;
                }
                if Process32NextW(snap, &mut entry).is_err() {
                    break;
                }
            }
        }
        let _ = CloseHandle(snap);
        found
    }
}

fn activate_process_loopback_client(pid: u32) -> Result<IAudioClient, String> {
    unsafe {
        let raw_event = CreateEventW(None, true, false, None)
            .map_err(|e| format!("CreateEventW failed: {e}"))?;
        let event = Arc::new(EventHandle(raw_event));

        let handler: IActivateAudioInterfaceCompletionHandler = ActivationHandler {
            event: Arc::clone(&event),
        }
        .into();

        let blob_size = size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>();
        let params_ptr = CoTaskMemAlloc(blob_size).cast::<AUDIOCLIENT_ACTIVATION_PARAMS>();
        if params_ptr.is_null() {
            return Err("CoTaskMemAlloc failed for AUDIOCLIENT_ACTIVATION_PARAMS.".to_string());
        }
        std::ptr::write(
            params_ptr,
            AUDIOCLIENT_ACTIVATION_PARAMS {
                ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
                Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                    ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                        TargetProcessId: pid,
                        ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                    },
                },
            },
        );

        let prop = PROPVARIANT {
            Anonymous: PROPVARIANT_0 {
                Anonymous: ManuallyDrop::new(PROPVARIANT_0_0 {
                    vt: VT_BLOB,
                    wReserved1: 0,
                    wReserved2: 0,
                    wReserved3: 0,
                    Anonymous: PROPVARIANT_0_0_0 {
                        blob: BLOB {
                            cbSize: blob_size as u32,
                            pBlobData: params_ptr.cast(),
                        },
                    },
                }),
            },
        };

        diag::log("[audio::windows] calling ActivateAudioInterfaceAsync");
        let op = ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            &IAudioClient::IID,
            Some(&prop),
            &handler,
        )
        .map_err(|e| {
            format!("Process loopback unavailable (requires Windows 10 21H2+ / Windows 11): {e}")
        })?;

        diag::log("[audio::windows] waiting for ActivateAudioInterfaceAsync completion");
        let wait_res = WaitForSingleObject(event.0, 4000);
        if wait_res != WAIT_OBJECT_0 {
            return Err("Timed out activating WASAPI process loopback.".to_string());
        }

        diag::log("[audio::windows] calling GetActivateResult");
        let mut hr = HRESULT(0);
        let mut iface = None;
        op.GetActivateResult(&mut hr, &mut iface)
            .map_err(|e| format!("GetActivateResult failed: {e}"))?;
        hr.ok()
            .map_err(|e| format!("Process loopback activation failed: {e}"))?;
        let unknown = iface.ok_or_else(|| "Process loopback returned null interface.".to_string())?;
        let client: IAudioClient = unknown
            .cast()
            .map_err(|e| format!("Cast to IAudioClient failed: {e}"))?;
        diag::log("[audio::windows] IAudioClient activated");
        Ok(client)
    }
}

fn make_wave_format(is_float: bool, sample_rate: u32, channels: u16) -> WAVEFORMATEX {
    let bits: u16 = if is_float { 32 } else { 16 };
    let block_align = channels * (bits / 8);
    WAVEFORMATEX {
        wFormatTag: if is_float {
            WAVE_FORMAT_IEEE_FLOAT as u16
        } else {
            WAVE_FORMAT_PCM as u16
        },
        nChannels: channels,
        nSamplesPerSec: sample_rate,
        nAvgBytesPerSec: sample_rate * block_align as u32,
        nBlockAlign: block_align,
        wBitsPerSample: bits,
        cbSize: 0,
    }
}

fn spawn_process_loopback_thread(
    target_pid: u32,
    stop_flag: Arc<AtomicBool>,
    sys_buf: Arc<Mutex<VecDeque<f32>>>,
    on_error: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<JoinHandle<()>, String> {
    let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let thread_stop = Arc::clone(&stop_flag);

    let handle = thread::spawn(move || {
        // Declared first so all COM objects drop BEFORE CoUninitialize()
        let _com_guard = ComGuard::init_mta();
        diag::log(&format!("[audio::windows] process loopback activating pid={target_pid}"));

        let client = match activate_process_loopback_client(target_pid) {
            Ok(c) => c,
            Err(e) => {
                diag::log(&format!("[audio::windows] activate failed: {e}"));
                let _ = init_tx.send(Err(e));
                return;
            }
        };

        const IN_RATE: u32 = 48_000;
        const CHANNELS: u16 = 2;
        let float_flags = AUDCLNT_STREAMFLAGS_LOOPBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

        let float_fmt = make_wave_format(true, IN_RATE, CHANNELS);
        let pcm16_fmt = make_wave_format(false, IN_RATE, CHANNELS);

        let mut use_float = true;
        diag::log("[audio::windows] calling client.Initialize (float)");
        let init_res = unsafe {
            client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                float_flags,
                2_000_000,
                0,
                &float_fmt,
                None,
            )
        };
        if let Err(err_float) = init_res {
            diag::log(&format!(
                "[audio::windows] float loopback Initialize failed ({err_float}), trying PCM16"
            ));
            use_float = false;
            let pcm_res = unsafe {
                client.Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_LOOPBACK,
                    2_000_000,
                    0,
                    &pcm16_fmt,
                    None,
                )
            };
            if let Err(err_pcm) = pcm_res {
                let msg = format!("IAudioClient::Initialize failed: {err_pcm}");
                diag::log(&format!("[audio::windows] {msg}"));
                let _ = init_tx.send(Err(msg));
                return;
            }
        }

        diag::log("[audio::windows] calling client.GetService<IAudioCaptureClient>");
        let capture: IAudioCaptureClient = match unsafe { client.GetService() } {
            Ok(c) => c,
            Err(e) => {
                let _ = init_tx.send(Err(format!("GetService<IAudioCaptureClient> failed: {e}")));
                return;
            }
        };

        diag::log("[audio::windows] calling client.Start");
        if let Err(e) = unsafe { client.Start() } {
            let _ = init_tx.send(Err(format!("IAudioClient::Start failed: {e}")));
            return;
        }

        diag::log(&format!(
            "[audio::windows] process loopback started (float={use_float})"
        ));
        let _ = init_tx.send(Ok(()));

        let mut resampler = LinearResampler::new(IN_RATE, TARGET_SAMPLE_RATE);
        while !thread_stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(12));
            loop {
                let packet_frames = match unsafe { capture.GetNextPacketSize() } {
                    Ok(n) => n,
                    Err(e) => {
                        if !thread_stop.load(Ordering::Relaxed) {
                            on_error(format!("WASAPI process capture error: {e}"));
                        }
                        break;
                    }
                };
                if packet_frames == 0 {
                    break;
                }

                let mut data_ptr: *mut u8 = std::ptr::null_mut();
                let mut num_frames: u32 = 0;
                let mut flags: u32 = 0;
                if let Err(e) = unsafe {
                    capture.GetBuffer(&mut data_ptr, &mut num_frames, &mut flags, None, None)
                } {
                    if !thread_stop.load(Ordering::Relaxed) {
                        on_error(format!("WASAPI GetBuffer error: {e}"));
                    }
                    break;
                }

                let n = num_frames as usize;
                if n > 0 {
                    let mono = if (flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0
                        || data_ptr.is_null()
                    {
                        vec![0.0f32; n]
                    } else if use_float {
                        let byte_len = n * CHANNELS as usize * 4;
                        let bytes = unsafe { std::slice::from_raw_parts(data_ptr, byte_len) };
                        let mut out = Vec::with_capacity(n);
                        for frame in bytes.chunks_exact(8) {
                            let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                            let r = f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
                            out.push(0.5 * (l + r));
                        }
                        out
                    } else {
                        let byte_len = n * CHANNELS as usize * 2;
                        let bytes = unsafe { std::slice::from_raw_parts(data_ptr, byte_len) };
                        let mut out = Vec::with_capacity(n);
                        for frame in bytes.chunks_exact(4) {
                            let l = i16::from_le_bytes([frame[0], frame[1]]) as f32 / 32768.0;
                            let r = i16::from_le_bytes([frame[2], frame[3]]) as f32 / 32768.0;
                            out.push(0.5 * (l + r));
                        }
                        out
                    };
                    let resampled = resampler.process(&mono);
                    if let Ok(mut buf) = sys_buf.lock() {
                        buf.extend(resampled);
                        while buf.len() > TARGET_SAMPLE_RATE * 3 {
                            buf.pop_front();
                        }
                    }
                }

                let _ = unsafe { capture.ReleaseBuffer(num_frames) };
            }
        }

        let _ = unsafe { client.Stop() };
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
            Err("Timed out initializing WASAPI process loopback.".to_string())
        }
    }
}

fn spawn_default_output_loopback_thread(
    stop_flag: Arc<AtomicBool>,
    sys_buf: Arc<Mutex<VecDeque<f32>>>,
    on_error: Arc<dyn Fn(String) + Send + Sync>,
) -> Result<JoinHandle<()>, String> {
    diag::log("[audio::windows] starting cpal default output WASAPI loopback");
    spawn_cpal_capture_thread(
        |host| {
            host.default_output_device().ok_or_else(|| {
                "No Windows default audio output device available for WASAPI loopback.".to_string()
            })
        },
        true,
        "WASAPI Loopback",
        stop_flag,
        sys_buf,
        on_error,
    )
}

pub fn start_windows_capture(
    mic_device_name: Option<String>,
    audio_app: Option<AudioAppTarget>,
    mic_armed: bool,
    vad_enabled: bool,
    vad_threshold: f32,
    on_pcm16: Box<dyn Fn(Vec<u8>) + Send + Sync>,
    on_meter: Box<dyn Fn(LocalMeterPayload) + Send + Sync>,
    on_error: Box<dyn Fn(String) + Send + Sync>,
) -> Result<Box<dyn AudioCaptureHandle>, String> {
    diag::log(&format!(
        "[audio::windows] start_windows_capture mic={:?} app={:?} mic_armed={mic_armed}",
        mic_device_name,
        audio_app.as_ref().map(|a| &a.bundle_id)
    ));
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

    let mut threads = Vec::new();

    // System audio: per-process WASAPI loopback when an app is selected, falling back to All System Audio
    let sys_handle = if let Some(ref app) = audio_app {
        if let Some(pid) = resolve_target_pid(app) {
            match spawn_process_loopback_thread(
                pid,
                Arc::clone(&stop_flag),
                Arc::clone(&sys_buf),
                Arc::clone(&err_arc),
            ) {
                Ok(h) => h,
                Err(proc_err) => {
                    err_arc(format!(
                        "{proc_err} Falling back to All System Audio loopback."
                    ));
                    spawn_default_output_loopback_thread(
                        Arc::clone(&stop_flag),
                        Arc::clone(&sys_buf),
                        Arc::clone(&err_arc),
                    )?
                }
            }
        } else {
            err_arc(format!(
                "'{}' is not currently running; capturing All System Audio instead.",
                app.app_name
            ));
            spawn_default_output_loopback_thread(
                Arc::clone(&stop_flag),
                Arc::clone(&sys_buf),
                Arc::clone(&err_arc),
            )?
        }
    } else {
        spawn_default_output_loopback_thread(
            Arc::clone(&stop_flag),
            Arc::clone(&sys_buf),
            Arc::clone(&err_arc),
        )?
    };
    threads.push(sys_handle);

    // Microphone capture
    diag::log("[audio::windows] starting mic thread");
    match spawn_mic_thread(
        mic_device_name,
        Arc::clone(&stop_flag),
        Arc::clone(&mic_buf),
        Arc::clone(&err_arc),
    ) {
        Ok(h) => threads.push(h),
        Err(e) => {
            diag::log(&format!("[audio::windows] mic thread failed: {e}"));
            stop_flag.store(true, Ordering::SeqCst);
            for h in threads.drain(..) {
                let _ = h.join();
            }
            return Err(e);
        }
    }

    // Shared 50 ms mixer loop
    threads.push(spawn_mixer_thread(
        Arc::clone(&stop_flag),
        Arc::clone(&gate),
        Arc::clone(&mic_buf),
        Arc::clone(&sys_buf),
        pcm_arc,
        meter_arc,
    ));

    diag::log("[audio::windows] capture started successfully");
    Ok(Box::new(WindowsCaptureHandle {
        stop_flag,
        gate,
        threads,
    }))
}
