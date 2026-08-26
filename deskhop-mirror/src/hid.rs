//! Direct HID output to the DeskHop vendor interface (no browser / WebHID needed).
//!
//! This lets the mirror app drive the *other* DeskHop computer's mouse by sending a
//! `MIRROR_MOUSE_MSG` raw packet over the device's Vendor HID interface.
//!
//! The DeskHop vendor interface is a HID collection with Usage Page 0xFF00, Usage 0x10.
//! It is exposed either in config mode (VID/PID 0x2E8A/0x107C) or, in normal mode, when the
//! `fast_config` setting is enabled (VID/PID 0x1209/0xC000).

use std::mem::{size_of, zeroed};
use std::ptr::null_mut;

use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
    SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW,
    SetupDiGetDeviceInterfaceDetailW, DIGCF_DEVICEINTERFACE, DIGCF_PRESENT,
    SP_DEVICE_INTERFACE_DATA, SP_DEVICE_INTERFACE_DETAIL_DATA_W,
};
use windows_sys::Win32::Devices::HumanInterfaceDevice::{
    HidD_FreePreparsedData, HidD_GetAttributes, HidD_GetPreparsedData, HidD_SetOutputReport,
    HidP_GetCaps, HIDD_ATTRIBUTES, HIDP_CAPS, PHIDP_PREPARSED_DATA,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
};
use windows_sys::core::GUID;

/// Vendor HID report id used by DeskHop for config / injected commands.
pub const VENDOR_REPORT_ID: u8 = 6;
/// Packet type for absolute mouse injection (`MIRROR_MOUSE_MSG` on the firmware side).
pub const MIRROR_MOUSE_MSG: u8 = 26;
/// Coordinate space the firmware uses for absolute mouse (0..MAX_SCREEN_COORD).
pub const MAX_SCREEN_COORD: i32 = 32767;
/// DeskHop vendor HID collection: Usage Page 0xFF00, Usage 0x10.
pub const DESKHOP_USAGE_PAGE: u16 = 0xFF00;
pub const DESKHOP_USAGE: u16 = 0x10;

/// GUID_DEVINTERFACE_HID
const GUID_DEVINTERFACE_HID: GUID = GUID {
    data1: 0x4d1e55b2,
    data2: 0xf16f,
    data3: 0x11cf,
    data4: [0x88, 0xcb, 0x00, 0x11, 0x11, 0x00, 0x00, 0x30],
};

#[derive(Debug, Clone)]
pub struct HidDeviceEntry {
    pub path: String,
    pub vendor_id: u16,
    pub product_id: u16,
}

/// Owns an open handle to a DeskHop vendor HID device.
pub struct HidManager {
    device: Option<HANDLE>,
    path: Option<String>,
}

unsafe fn read_wide(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut v = Vec::new();
    let mut i = 0usize;
    loop {
        let c = *ptr.add(i);
        if c == 0 {
            break;
        }
        v.push(c);
        i += 1;
    }
    String::from_utf16_lossy(&v)
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Build the full HID output report (report id prefix + 12-byte DeskHop raw packet).
fn build_report(target: u8, buttons: u8, x: i16, y: i16, wheel: i8) -> [u8; 13] {
    let mut data = [0u8; 8];
    data[0] = target;
    data[1] = buttons;
    data[2..4].copy_from_slice(&x.to_le_bytes());
    data[4..6].copy_from_slice(&y.to_le_bytes());
    data[6] = wheel as u8; // data[7] reserved

    let checksum = data.iter().fold(0u8, |acc, b| acc ^ b);

    let mut buf = [0u8; 13];
    buf[0] = VENDOR_REPORT_ID;
    buf[1] = 0xAA;
    buf[2] = 0x55;
    buf[3] = MIRROR_MOUSE_MSG;
    buf[4..12].copy_from_slice(&data);
    buf[12] = checksum;
    buf
}

impl HidManager {
    pub fn new() -> Self {
        HidManager {
            device: None,
            path: None,
        }
    }

    pub fn is_connected(&self) -> bool {
        self.device.is_some()
    }

    /// Enumerate HID devices that expose the DeskHop vendor collection
    /// (Usage Page 0xFF00, Usage 0x10).
    pub fn enumerate() -> Vec<HidDeviceEntry> {
        scan_all()
            .into_iter()
            .filter(|d| d.usage_page == DESKHOP_USAGE_PAGE && d.usage == DESKHOP_USAGE)
            .map(|d| HidDeviceEntry {
                path: d.path,
                vendor_id: d.vendor_id,
                product_id: d.product_id,
            })
            .collect()
    }

    pub fn connect(&mut self, path: &str) -> Result<(), String> {
        self.disconnect();
        let wpath = to_wide(path);
        let handle = unsafe {
            CreateFileW(
                wpath.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null_mut(),
                OPEN_EXISTING,
                0,
                null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE || handle.is_null() {
            return Err("无法打开 HID 设备 (CreateFileW 失败)".into());
        }
        self.device = Some(handle);
        self.path = Some(path.to_string());
        Ok(())
    }

    pub fn disconnect(&mut self) {
        if let Some(h) = self.device.take() {
            unsafe {
                CloseHandle(h);
            }
        }
        self.path = None;
    }

    /// Send an absolute mouse command. `target` is the destination board
    /// (0 = OUTPUT_A, 1 = OUTPUT_B); `x`/`y` are absolute coords in 0..MAX_SCREEN_COORD.
    pub fn send_mirror_mouse(
        &self,
        target: u8,
        buttons: u8,
        x: i16,
        y: i16,
        wheel: i8,
    ) -> Result<(), String> {
        let h = self.device.ok_or("HID 设备未连接")?;
        let report = build_report(target, buttons, x, y, wheel);

        let ok = unsafe {
            HidD_SetOutputReport(h, report.as_ptr() as *const _, report.len() as u32)
        };
        if ok {
            return Ok(());
        }

        // Fallback to a plain WriteFile if HidD_SetOutputReport is unsupported.
        let mut written: u32 = 0;
        let wok = unsafe {
            CreateFileW_fallback_write(h, report.as_ptr() as *const _, report.len() as u32, &mut written)
        };
        if wok {
            Ok(())
        } else {
            Err("发送 HID 报告失败 (HidD_SetOutputReport/WriteFile)".into())
        }
    }
}

// HidD_SetOutputReport is preferred; WriteFile is the fallback path.
#[allow(non_snake_case)]
unsafe fn CreateFileW_fallback_write(
    h: HANDLE,
    buf: *const u8,
    len: u32,
    written: *mut u32,
) -> bool {
    use windows_sys::Win32::Storage::FileSystem::WriteFile;
    WriteFile(h, buf as *const _, len, written, null_mut()) != 0
}

/// 一个 HID 顶层集合的原始信息（不过滤），用于诊断与 DeskHop 匹配。
#[derive(Debug, Clone)]
pub struct RawHidEntry {
    pub path: String,
    pub vendor_id: u16,
    pub product_id: u16,
    pub usage_page: u16,
    pub usage: u16,
}

/// 枚举本机所有 HID 顶层集合（不做过滤）。`enumerate()` 在此基础上按
/// DeskHop vendor collection (0xFF00/0x10) 过滤。
pub fn scan_all() -> Vec<RawHidEntry> {
    let mut out = Vec::new();

    let dev_info = unsafe {
        SetupDiGetClassDevsW(
            &GUID_DEVINTERFACE_HID,
            null_mut(),
            null_mut(),
            DIGCF_DEVICEINTERFACE | DIGCF_PRESENT,
        )
    };
    if (dev_info as usize) == INVALID_HANDLE_VALUE as usize {
        return out;
    }

    let mut index: u32 = 0;
    loop {
        let mut didata: SP_DEVICE_INTERFACE_DATA = unsafe { zeroed() };
        didata.cbSize = size_of::<SP_DEVICE_INTERFACE_DATA>() as u32;

        let ok = unsafe {
            SetupDiEnumDeviceInterfaces(dev_info, null_mut(), &GUID_DEVINTERFACE_HID, index, &mut didata)
        };
        if ok == 0 {
            break;
        }

        // First call: learn the required buffer size.
        let mut required: u32 = 0;
        unsafe {
            SetupDiGetDeviceInterfaceDetailW(
                dev_info,
                &didata,
                null_mut(),
                0,
                &mut required,
                null_mut(),
            );
        }
        if required == 0 {
            index += 1;
            continue;
        }

        let mut buf: Vec<u8> = vec![0u8; required as usize];
        let detail = buf.as_mut_ptr() as *mut SP_DEVICE_INTERFACE_DETAIL_DATA_W;
        unsafe {
            // Must equal sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W) as computed by C
            // (= 8 on both x86/x64 due to trailing padding); a wrong value fails with
            // ERROR_INVALID_USER_BUFFER (1784).
            (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
        }

        let ok = unsafe {
            SetupDiGetDeviceInterfaceDetailW(dev_info, &didata, detail, required, null_mut(), null_mut())
        };
        if ok == 0 {
            index += 1;
            continue;
        }

        let path = unsafe { read_wide(&(*detail).DevicePath as *const u16) };
        if let Some(entry) = probe(&path) {
            out.push(entry);
        }

        index += 1;
    }

    unsafe {
        SetupDiDestroyDeviceInfoList(dev_info);
    }
    out
}

/// Open a HID device (read-only is enough) and query its attributes + caps.
fn probe(path: &str) -> Option<RawHidEntry> {
    let wpath = to_wide(path);
    let handle = unsafe {
        CreateFileW(
            wpath.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            null_mut(),
            OPEN_EXISTING,
            0,
            null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return None;
    }

    let mut attr: HIDD_ATTRIBUTES = unsafe { zeroed() };
    attr.Size = size_of::<HIDD_ATTRIBUTES>() as u32;
    let got_attr = unsafe { HidD_GetAttributes(handle, &mut attr) };

    let mut usage_page = 0u16;
    let mut usage = 0u16;
    let mut pp: PHIDP_PREPARSED_DATA = 0;
    let got_pp = unsafe { HidD_GetPreparsedData(handle, &mut pp) };
    if got_pp && pp != 0 {
        let mut caps: HIDP_CAPS = unsafe { zeroed() };
        unsafe {
            HidP_GetCaps(pp, &mut caps);
        }
        usage_page = caps.UsagePage;
        usage = caps.Usage;
        unsafe {
            HidD_FreePreparsedData(pp);
        }
    }

    unsafe {
        CloseHandle(handle);
    }

    if !got_attr {
        return None;
    }

    Some(RawHidEntry {
        path: path.to_string(),
        vendor_id: attr.VendorID,
        product_id: attr.ProductID,
        usage_page,
        usage,
    })
}
