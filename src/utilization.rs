//! 进程 CPU / GPU 使用率采样（Windows 专用）。
//!
//! CPU：用 GetProcessTimes 取内核+用户累计时间，两次采样差 / 墙钟差。
//! GPU：用 PDH 性能计数器 `\GPU Engine(pid_<pid>_*)\Utilization Percentage`
//!       累加当前进程在各 GPU 引擎的利用率（两次采样差 / 采样间隔）。
//!
//! 其它平台返回占位实现。

#[cfg(target_os = "windows")]
pub struct UtilizationSampler {
    last_cpu_time: f64,
    last_gpu_time: f64,
    gpu_query: Option<GpuQuery>,
    last_sample: std::time::Instant,
}

#[cfg(target_os = "windows")]
impl UtilizationSampler {
    pub fn new() -> Self {
        let now = std::time::Instant::now();
        let gpu_query = GpuQuery::open();
        let gpu_time = gpu_query.as_ref().and_then(|g| g.sample()).unwrap_or(0.0);
        Self {
            last_cpu_time: process_cpu_seconds(),
            last_gpu_time: gpu_time,
            gpu_query,
            last_sample: now,
        }
    }

    /// 返回 (cpu%, gpu%)。内部推进采样。
    pub fn tick(&mut self) -> (f32, f32) {
        let now = std::time::Instant::now();
        let wall = (now - self.last_sample).as_secs_f64();
        if wall <= 0.0 {
            return (0.0, 0.0);
        }

        let cpu_time = process_cpu_seconds();
        let cpu_pct = ((cpu_time - self.last_cpu_time) / wall * 100.0) as f32;
        self.last_cpu_time = cpu_time;

        // GPU：sample() 返回 None 表示当前无 GPU 引擎数据（无 GPU 活动），
        // 此时保持上次值并报 0% 使用率，避免差值计算污染。
        let gpu_pct = match self.gpu_query.as_ref().and_then(|g| g.sample()) {
            Some(gpu_time) => {
                let pct = ((gpu_time - self.last_gpu_time) / wall * 100.0) as f32;
                self.last_gpu_time = gpu_time;
                pct
            }
            None => 0.0,
        };

        self.last_sample = now;

        (
            cpu_pct.clamp(0.0, 100.0),
            gpu_pct.clamp(0.0, 100.0),
        )
    }
}

#[cfg(target_os = "windows")]
pub fn process_cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    unsafe {
        let mut create = FileTime { low: 0, high: 0 };
        let mut exit = FileTime { low: 0, high: 0 };
        let mut kernel = FileTime { low: 0, high: 0 };
        let mut user = FileTime { low: 0, high: 0 };
        let h = GetCurrentProcess();
        if GetProcessTimes(h, &mut create, &mut exit, &mut kernel, &mut user) != 0 {
            let k = ((kernel.high as u64) << 32) | kernel.low as u64;
            let u = ((user.high as u64) << 32) | user.low as u64;
            (k + u) as f64 / 10_000_000.0
        } else {
            0.0
        }
    }
}

#[cfg(target_os = "windows")]
use windows_sys::Win32::System::Performance::{
    PDH_FMT_DOUBLE, PDH_HCOUNTER, PDH_HQUERY,
};

#[cfg(target_os = "windows")]
struct GpuQuery {
    h_query: PDH_HQUERY,
    counters: Vec<PDH_HCOUNTER>,
}

#[cfg(target_os = "windows")]
impl GpuQuery {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::Performance::{
            PdhAddCounterW, PdhCloseQuery, PdhCollectQueryData, PdhOpenQueryW,
        };

        let pid = std::process::id();
        let mut h_query: PDH_HQUERY = std::ptr::null_mut();
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut h_query) } != 0
            || h_query.is_null()
        {
            return None;
        }

        // 计数器路径：\GPU Engine(pid_<pid>_*)\Utilization Percentage
        let path = format!("\\GPU Engine(pid_{}_*)\\Utilization Percentage", pid);
        let mut chars: Vec<u16> = path.encode_utf16().collect();
        chars.push(0);
        let mut counters = Vec::new();
        let mut h_counter: PDH_HCOUNTER = std::ptr::null_mut();
        let r = unsafe { PdhAddCounterW(h_query, chars.as_ptr(), 0, &mut h_counter) };
        if r == 0 && !h_counter.is_null() {
            counters.push(h_counter);
        }

        if counters.is_empty() {
            unsafe {
                let _ = PdhCloseQuery(h_query);
            }
            return None;
        }

        // 首次采集建立基线
        let _ = unsafe { PdhCollectQueryData(h_query) };

        Some(Self { h_query, counters })
    }

    fn sample(&self) -> Option<f64> {
        use windows_sys::Win32::System::Performance::{
            PdhCollectQueryData, PdhGetFormattedCounterValue,
            PDH_FMT_COUNTERVALUE,
        };

        // PDH_NO_DATA 表示当前进程尚无 GPU 引擎实例（无 GPU 活动），静默视为 0。
        if unsafe { PdhCollectQueryData(self.h_query) } != 0 {
            return None;
        }
        let mut total = 0.0f64;
        for &hc in &self.counters {
            let mut item: PDH_FMT_COUNTERVALUE = unsafe { std::mem::zeroed() };
            let mut ty = 0;
            if unsafe { PdhGetFormattedCounterValue(hc, PDH_FMT_DOUBLE, &mut ty, &mut item) } == 0 {
                total += unsafe { item.Anonymous.doubleValue };
            }
        }
        Some(total)
    }
}

#[cfg(target_os = "windows")]
impl Drop for GpuQuery {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Performance::PdhCloseQuery;
        unsafe {
            let _ = PdhCloseQuery(self.h_query);
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub fn process_cpu_seconds() -> f64 {
    0.0
}

#[cfg(not(target_os = "windows"))]
pub struct UtilizationSampler {}

#[cfg(not(target_os = "windows"))]
impl UtilizationSampler {
    pub fn new() -> Self {
        Self {}
    }
    pub fn tick(&mut self) -> (f32, f32) {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_ticks() {
        let mut s = UtilizationSampler::new();
        std::thread::sleep(std::time::Duration::from_millis(300));
        let (cpu, gpu) = s.tick();
        assert!(cpu >= 0.0 && cpu <= 100.0);
        assert!(gpu >= 0.0 && gpu <= 100.0);
    }
}
