use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::size_of;
use std::path::Path;

use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
use windows::Win32::Graphics::Gdi::{
    BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, EnumDisplayMonitors,
    GetDC, GetMonitorInfoW, ReleaseDC, SelectObject, BI_RGB, BITMAPINFO, BITMAPINFOHEADER,
    DIB_RGB_COLORS, HDC, HMONITOR, MONITORINFOEXW, SRCCOPY,
};
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_ContainerFormatJpeg, GUID_WICPixelFormat32bppBGRA,
    IWICBitmapEncoder, IWICBitmapFrameEncode, IWICBitmapSource, IWICImagingFactory,
    WICBitmapEncoderNoCache, WICBitmapInterpolationModeFant,
};
use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
use windows::Win32::System::Com::StructuredStorage::{
    CreateStreamOnHGlobal, IPropertyBag2, PROPBAG2,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
    STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
};
use windows::Win32::System::Ole::PROPBAG2_TYPE_DATA;
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
    PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::Variant::{VARIANT, VARIANT_0, VARIANT_0_0, VARIANT_0_0_0, VT_R4};
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetWindowLongW, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
    GetWindowThreadProcessId, IsIconic, IsWindowVisible, GWL_EXSTYLE, MONITORINFOF_PRIMARY,
    PW_RENDERFULLCONTENT, WS_EX_TOOLWINDOW,
};
use windows_core::{Interface, BOOL, PWSTR};

use super::{CaptureTargetInfo, GrabbedImage, VisualTargetsPayload};
use crate::config::AudioAppTarget;

const MAX_WIDTH: u32 = 1280;
const JPEG_QUALITY: f32 = 0.82;

#[derive(Clone)]
struct MonitorRect {
    index: i64,
    is_primary: bool,
    rect: RECT,
}

fn is_meeting_or_browser_exe(exe_lower: &str) -> bool {
    matches!(
        exe_lower,
        "zoom.exe"
            | "cpthost.exe"
            | "ms-teams.exe"
            | "teams.exe"
            | "webexmta.exe"
            | "ciscowebexstart.exe"
            | "ptoneclk.exe"
            | "slack.exe"
            | "discord.exe"
            | "chrome.exe"
            | "msedge.exe"
            | "firefox.exe"
            | "brave.exe"
    )
}

fn friendly_app_name(exe_lower: &str, stem: &str) -> String {
    match exe_lower {
        "zoom.exe" => "Zoom".to_string(),
        "ms-teams.exe" | "teams.exe" => "Microsoft Teams".to_string(),
        "slack.exe" => "Slack".to_string(),
        "discord.exe" => "Discord".to_string(),
        "chrome.exe" => "Google Chrome".to_string(),
        "msedge.exe" => "Microsoft Edge".to_string(),
        "firefox.exe" => "Firefox".to_string(),
        "brave.exe" => "Brave".to_string(),
        "webexmta.exe" | "ciscowebexstart.exe" => "Webex".to_string(),
        _ => {
            if stem.is_empty() {
                "Application".to_string()
            } else {
                let mut chars = stem.chars();
                match chars.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                    None => "Application".to_string(),
                }
            }
        }
    }
}

fn query_process_exe(pid: u32) -> Option<(String, String)> {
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
        let path = Path::new(&full);
        let exe_lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        Some((exe_lower.clone(), friendly_app_name(&exe_lower, stem)))
    }
}

fn enum_monitors() -> Vec<MonitorRect> {
    unsafe extern "system" fn callback(
        hmon: HMONITOR,
        _hdc: HDC,
        _rect: *mut RECT,
        data: LPARAM,
    ) -> BOOL {
        let list = &mut *(data.0 as *mut Vec<MonitorRect>);
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        if GetMonitorInfoW(hmon, (&mut info as *mut MONITORINFOEXW).cast()).as_bool() {
            let idx = list.len() as i64;
            list.push(MonitorRect {
                index: idx,
                is_primary: (info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0,
                rect: info.monitorInfo.rcMonitor,
            });
        }
        BOOL(1)
    }

    let mut monitors: Vec<MonitorRect> = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(
            None,
            None,
            Some(callback),
            LPARAM((&mut monitors as *mut Vec<MonitorRect>) as isize),
        );
    }
    monitors.sort_by_key(|m| if m.is_primary { 0 } else { 1 });
    for (idx, m) in monitors.iter_mut().enumerate() {
        m.index = idx as i64;
    }
    monitors
}

struct EnumWindowsState {
    self_pid: u32,
    targets: Vec<CaptureTargetInfo>,
}

fn is_window_cloaked(hwnd: HWND) -> bool {
    let mut cloaked: u32 = 0;
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            (&mut cloaked as *mut u32).cast(),
            size_of::<u32>() as u32,
        )
        .is_ok()
            && cloaked != 0
    }
}

fn enum_windows_targets() -> Vec<CaptureTargetInfo> {
    unsafe extern "system" fn callback(hwnd: HWND, data: LPARAM) -> BOOL {
        let state = &mut *(data.0 as *mut EnumWindowsState);
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return BOOL(1);
        }
        if is_window_cloaked(hwnd) {
            return BOOL(1);
        }
        let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if (ex_style & WS_EX_TOOLWINDOW.0) != 0 {
            return BOOL(1);
        }

        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == 0 || pid == state.self_pid {
            return BOOL(1);
        }

        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return BOOL(1);
        }
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        if w < 200 || h < 150 {
            return BOOL(1);
        }

        let title_len = GetWindowTextLengthW(hwnd);
        let title = if title_len > 0 {
            let mut buf = vec![0u16; (title_len + 1) as usize];
            let copied = GetWindowTextW(hwnd, &mut buf);
            String::from_utf16_lossy(&buf[..copied.max(0) as usize])
                .trim()
                .to_string()
        } else {
            String::new()
        };

        let (exe_lower, app_name) =
            query_process_exe(pid).unwrap_or_else(|| (String::new(), "Application".to_string()));
        let meeting = is_meeting_or_browser_exe(&exe_lower);
        if title.is_empty() && !meeting {
            return BOOL(1);
        }

        let final_title = if title.is_empty() {
            app_name.clone()
        } else {
            title
        };
        let label = if final_title == app_name {
            app_name.clone()
        } else {
            format!("{app_name} — {final_title}")
        };

        state.targets.push(CaptureTargetInfo {
            target_type: "window".to_string(),
            target_id: hwnd.0 as isize as i64,
            title: final_title,
            app_name,
            bundle_id: exe_lower,
            process_id: pid as i32,
            width: w,
            height: h,
            is_meeting_app: meeting,
            label,
        });
        BOOL(1)
    }

    let mut state = EnumWindowsState {
        self_pid: std::process::id(),
        targets: Vec::new(),
    };
    unsafe {
        let _ = EnumWindows(
            Some(callback),
            LPARAM((&mut state as *mut EnumWindowsState) as isize),
        );
    }
    state.targets
}

pub fn list_windows_targets() -> VisualTargetsPayload {
    let mut targets = enum_windows_targets();
    let mut seen_apps = HashSet::<String>::new();
    let mut apps = Vec::<AudioAppTarget>::new();

    for t in &targets {
        if t.bundle_id.is_empty() || seen_apps.contains(&t.bundle_id) {
            continue;
        }
        seen_apps.insert(t.bundle_id.clone());
        apps.push(AudioAppTarget {
            process_id: t.process_id,
            app_name: t.app_name.clone(),
            bundle_id: t.bundle_id.clone(),
            is_meeting_app: t.is_meeting_app,
        });
    }

    let monitors = enum_monitors();
    for m in monitors {
        let w = m.rect.right - m.rect.left;
        let h = m.rect.bottom - m.rect.top;
        let label = if m.is_primary {
            format!("Display {} — Primary ({w}×{h})", m.index + 1)
        } else {
            format!("Display {} ({w}×{h})", m.index + 1)
        };
        targets.push(CaptureTargetInfo {
            target_type: "display".to_string(),
            target_id: m.index,
            title: label.clone(),
            app_name: "Display".to_string(),
            bundle_id: "display".to_string(),
            process_id: 0,
            width: w,
            height: h,
            is_meeting_app: false,
            label,
        });
    }

    targets.sort_by(|a, b| {
        b.is_meeting_app
            .cmp(&a.is_meeting_app)
            .then_with(|| a.target_type.cmp(&b.target_type))
            .then_with(|| a.label.cmp(&b.label))
    });

    apps.sort_by(|a, b| {
        b.is_meeting_app
            .cmp(&a.is_meeting_app)
            .then_with(|| a.app_name.cmp(&b.app_name))
    });

    VisualTargetsPayload {
        supported: true,
        targets,
        apps,
        error: None,
    }
}

fn encode_bgra_to_jpeg(width: u32, height: u32, bgra: &[u8]) -> Result<Vec<u8>, String> {
    unsafe {
        let com_hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        let com_ok = com_hr.is_ok();

        let res = (|| -> Result<Vec<u8>, String> {
            let factory: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                    .map_err(|e| format!("WIC factory error: {e}"))?;

            let bitmap = factory
                .CreateBitmapFromMemory(
                    width,
                    height,
                    &GUID_WICPixelFormat32bppBGRA,
                    width * 4,
                    bgra,
                )
                .map_err(|e| format!("WIC bitmap creation failed: {e}"))?;

            let (out_w, out_h, source): (u32, u32, IWICBitmapSource) = if width > MAX_WIDTH {
                let scaled_h = ((height as f64) * (MAX_WIDTH as f64) / (width as f64))
                    .round()
                    .max(1.0) as u32;
                let scaler = factory
                    .CreateBitmapScaler()
                    .map_err(|e| format!("WIC scaler failed: {e}"))?;
                scaler
                    .Initialize(
                        &bitmap,
                        MAX_WIDTH,
                        scaled_h,
                        WICBitmapInterpolationModeFant,
                    )
                    .map_err(|e| format!("WIC scale init failed: {e}"))?;
                (
                    MAX_WIDTH,
                    scaled_h,
                    scaler
                        .cast()
                        .map_err(|e| format!("WIC scaler cast failed: {e}"))?,
                )
            } else {
                (
                    width,
                    height,
                    bitmap
                        .cast()
                        .map_err(|e| format!("WIC bitmap cast failed: {e}"))?,
                )
            };

            let stream = CreateStreamOnHGlobal(Default::default(), true)
                .map_err(|e| format!("CreateStreamOnHGlobal failed: {e}"))?;

            let encoder: IWICBitmapEncoder = factory
                .CreateEncoder(&GUID_ContainerFormatJpeg, std::ptr::null())
                .map_err(|e| format!("WIC JPEG encoder creation failed: {e}"))?;
            encoder
                .Initialize(&stream, WICBitmapEncoderNoCache)
                .map_err(|e| format!("WIC encoder init failed: {e}"))?;

            let mut frame: Option<IWICBitmapFrameEncode> = None;
            let mut props: Option<IPropertyBag2> = None;
            encoder
                .CreateNewFrame(&mut frame, &mut props)
                .map_err(|e| format!("WIC CreateNewFrame failed: {e}"))?;
            let frame = frame.ok_or_else(|| "WIC returned null frame encoder".to_string())?;

            if let Some(ref prop_bag) = props {
                let mut name: Vec<u16> = "ImageQuality\0".encode_utf16().collect();
                let prop_desc = PROPBAG2 {
                    dwType: PROPBAG2_TYPE_DATA.0 as u32,
                    vt: VT_R4,
                    cfType: 0,
                    dwHint: 0,
                    pstrName: PWSTR(name.as_mut_ptr()),
                    clsid: Default::default(),
                };
                let mut val = VARIANT {
                    Anonymous: VARIANT_0 {
                        Anonymous: std::mem::ManuallyDrop::new(VARIANT_0_0 {
                            vt: VT_R4,
                            wReserved1: 0,
                            wReserved2: 0,
                            wReserved3: 0,
                            Anonymous: VARIANT_0_0_0 {
                                fltVal: JPEG_QUALITY,
                            },
                        }),
                    },
                };
                let _ = prop_bag.Write(1, &prop_desc, &mut val);
            }

            frame
                .Initialize(props.as_ref())
                .map_err(|e| format!("WIC frame init failed: {e}"))?;
            frame
                .SetSize(out_w, out_h)
                .map_err(|e| format!("WIC SetSize failed: {e}"))?;
            frame
                .WriteSource(&source, std::ptr::null())
                .map_err(|e| format!("WIC WriteSource failed: {e}"))?;
            frame
                .Commit()
                .map_err(|e| format!("WIC frame commit failed: {e}"))?;
            encoder
                .Commit()
                .map_err(|e| format!("WIC encoder commit failed: {e}"))?;

            let mut stat = STATSTG::default();
            stream
                .Stat(&mut stat, STATFLAG_NONAME)
                .map_err(|e| format!("IStream::Stat failed: {e}"))?;
            let total_size = stat.cbSize as usize;
            stream
                .Seek(0, STREAM_SEEK_SET, None)
                .map_err(|e| format!("IStream::Seek failed: {e}"))?;

            let mut out = vec![0u8; total_size];
            let mut offset = 0usize;
            while offset < total_size {
                let mut read_bytes: u32 = 0;
                let hr = stream.Read(
                    out[offset..].as_mut_ptr().cast(),
                    (total_size - offset) as u32,
                    Some(&mut read_bytes),
                );
                if hr.is_err() || read_bytes == 0 {
                    break;
                }
                offset += read_bytes as usize;
            }
            out.truncate(offset);
            if out.is_empty() {
                return Err("WIC JPEG encoder produced empty bytes.".to_string());
            }
            Ok(out)
        })();

        if com_ok {
            CoUninitialize();
        }
        res
    }
}

fn capture_rect_bgra(
    src_dc: HDC,
    src_x: i32,
    src_y: i32,
    width: i32,
    height: i32,
    print_hwnd: Option<HWND>,
) -> Result<Vec<u8>, String> {
    if width <= 0 || height <= 0 {
        return Err("Capture target has zero dimensions.".to_string());
    }
    unsafe {
        let mem_dc = CreateCompatibleDC(Some(src_dc));
        if mem_dc.is_invalid() {
            return Err("CreateCompatibleDC failed.".to_string());
        }

        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -height, // top-down BGRA
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let mut bits_ptr: *mut c_void = std::ptr::null_mut();
        let hbm = CreateDIBSection(
            Some(mem_dc),
            &bmi,
            DIB_RGB_COLORS,
            &mut bits_ptr,
            None,
            0,
        )
        .map_err(|e| {
            let _ = DeleteDC(mem_dc);
            format!("CreateDIBSection failed: {e}")
        })?;

        let old_obj = SelectObject(mem_dc, hbm.into());

        let captured = if let Some(hwnd) = print_hwnd {
            if PrintWindow(hwnd, mem_dc, PRINT_WINDOW_FLAGS(PW_RENDERFULLCONTENT)).as_bool() {
                true
            } else {
                BitBlt(mem_dc, 0, 0, width, height, Some(src_dc), src_x, src_y, SRCCOPY).is_ok()
            }
        } else {
            BitBlt(mem_dc, 0, 0, width, height, Some(src_dc), src_x, src_y, SRCCOPY).is_ok()
        };

        let result = if !captured || bits_ptr.is_null() {
            Err("Win32 screen capture failed.".to_string())
        } else {
            let byte_len = (width as usize) * (height as usize) * 4;
            let raw_slice = std::slice::from_raw_parts(bits_ptr.cast::<u8>(), byte_len);
            let mut copy = raw_slice.to_vec();
            // Ensure alpha channel is opaque so JPEG viewers never see zeroed alpha
            for px in copy.chunks_exact_mut(4) {
                px[3] = 255;
            }
            Ok(copy)
        };

        SelectObject(mem_dc, old_obj);
        let _ = DeleteObject(hbm.into());
        let _ = DeleteDC(mem_dc);
        result
    }
}

pub fn grab_windows_jpeg(target_type: &str, target_id: i64) -> Result<GrabbedImage, String> {
    if target_type == "window" && target_id != 0 {
        let hwnd = HWND(target_id as isize as *mut c_void);
        if !unsafe { IsWindowVisible(hwnd).as_bool() } {
            return Err("Selected window is no longer visible.".to_string());
        }
        let mut rect = RECT::default();
        unsafe {
            GetWindowRect(hwnd, &mut rect)
                .map_err(|e| format!("Failed reading window bounds: {e}"))?;
        }
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;

        let title_len = unsafe { GetWindowTextLengthW(hwnd) };
        let title = if title_len > 0 {
            let mut buf = vec![0u16; (title_len + 1) as usize];
            let copied = unsafe { GetWindowTextW(hwnd, &mut buf) };
            String::from_utf16_lossy(&buf[..copied.max(0) as usize])
                .trim()
                .to_string()
        } else {
            "Window".to_string()
        };

        let screen_dc = unsafe { GetDC(None) };
        let bgra_res = capture_rect_bgra(screen_dc, rect.left, rect.top, w, h, Some(hwnd));
        unsafe {
            let _ = ReleaseDC(None, screen_dc);
        }
        let bgra = bgra_res?;
        let jpeg_bytes = encode_bgra_to_jpeg(w as u32, h as u32, &bgra)?;
        return Ok(GrabbedImage {
            jpeg_bytes,
            target_label: title,
        });
    }

    let monitors = enum_monitors();
    if monitors.is_empty() {
        return Err("No Windows displays detected.".to_string());
    }
    let idx = (target_id.max(0) as usize).min(monitors.len() - 1);
    let mon = &monitors[idx];
    let w = mon.rect.right - mon.rect.left;
    let h = mon.rect.bottom - mon.rect.top;

    let screen_dc = unsafe { GetDC(None) };
    let bgra_res = capture_rect_bgra(screen_dc, mon.rect.left, mon.rect.top, w, h, None);
    unsafe {
        let _ = ReleaseDC(None, screen_dc);
    }
    let bgra = bgra_res?;
    let jpeg_bytes = encode_bgra_to_jpeg(w as u32, h as u32, &bgra)?;
    let label = if mon.is_primary {
        format!("Display {} (Primary)", mon.index + 1)
    } else {
        format!("Display {}", mon.index + 1)
    };
    Ok(GrabbedImage {
        jpeg_bytes,
        target_label: label,
    })
}
