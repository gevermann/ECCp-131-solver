use serde::Serialize;
use std::path::Path;
use std::process::Child;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SystemActivity {
    pub idle_seconds: u64,
    pub fullscreen_active: bool,
    pub notification_state: String,
    pub supported: bool,
}

#[cfg(windows)]
pub fn query_system_activity() -> SystemActivity {
    use std::mem;
    use windows_sys::Win32::System::SystemInformation::GetTickCount;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};
    use windows_sys::Win32::UI::Shell::{
        SHQueryUserNotificationState, QUERY_USER_NOTIFICATION_STATE, QUNS_ACCEPTS_NOTIFICATIONS,
        QUNS_APP, QUNS_BUSY, QUNS_NOT_PRESENT, QUNS_PRESENTATION_MODE, QUNS_QUIET_TIME,
        QUNS_RUNNING_D3D_FULL_SCREEN,
    };

    let mut idle_seconds: u64 = 0;
    unsafe {
        let mut lii: LASTINPUTINFO = mem::zeroed();
        lii.cbSize = mem::size_of::<LASTINPUTINFO>() as u32;
        if GetLastInputInfo(&mut lii) != 0 {
            let now_tick = GetTickCount();
            let idle_ms = now_tick.wrapping_sub(lii.dwTime);
            idle_seconds = (idle_ms / 1000) as u64;
        }
    }

    let mut fullscreen_active = false;
    let mut state_label = "normal".to_string();
    unsafe {
        let mut state: QUERY_USER_NOTIFICATION_STATE = 0;
        if SHQueryUserNotificationState(&mut state) == 0 {
            match state {
                s if s == QUNS_RUNNING_D3D_FULL_SCREEN => {
                    fullscreen_active = true;
                    state_label = "d3d_fullscreen".to_string();
                }
                s if s == QUNS_BUSY => {
                    fullscreen_active = true;
                    state_label = "busy_fullscreen".to_string();
                }
                s if s == QUNS_PRESENTATION_MODE => {
                    fullscreen_active = true;
                    state_label = "presentation".to_string();
                }
                s if s == QUNS_NOT_PRESENT => {
                    state_label = "away_or_locked".to_string();
                }
                s if s == QUNS_QUIET_TIME => {
                    state_label = "quiet_time".to_string();
                }
                s if s == QUNS_APP => {
                    state_label = "store_app".to_string();
                }
                s if s == QUNS_ACCEPTS_NOTIFICATIONS => {
                    state_label = "normal".to_string();
                }
                other => {
                    state_label = format!("state_{other}");
                }
            }
        }
    }

    SystemActivity {
        idle_seconds,
        fullscreen_active,
        notification_state: state_label,
        supported: true,
    }
}

#[cfg(not(windows))]
pub fn query_system_activity() -> SystemActivity {
    SystemActivity {
        idle_seconds: 0,
        fullscreen_active: false,
        notification_state: "unsupported_os".to_string(),
        supported: false,
    }
}

#[cfg(windows)]
pub fn atomic_replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let ok = unsafe {
        MoveFileExW(
            src_w.as_ptr(),
            dst_w.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(windows))]
pub fn atomic_replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(src, dst)
}

/// Windows Job Object configured with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so that
/// every spawned worker / multi-GPU grandchild / benchmark process terminates
/// automatically if the desktop GUI crashes or is force-killed.
#[cfg(windows)]
pub struct ProcessJob {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for ProcessJob {}
#[cfg(windows)]
unsafe impl Sync for ProcessJob {}

#[cfg(windows)]
impl ProcessJob {
    pub fn new() -> Option<Self> {
        use std::ffi::c_void;
        use std::mem;
        use std::ptr;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        unsafe {
            let handle = CreateJobObjectW(ptr::null(), ptr::null());
            if handle.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const c_void,
                mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(handle);
                return None;
            }
            Some(Self { handle })
        }
    }

    pub fn assign_child(&self, child: &Child) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        unsafe {
            let raw = child.as_raw_handle();
            let _ = AssignProcessToJobObject(self.handle, raw);
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessJob {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        unsafe {
            if !self.handle.is_null() {
                CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(not(windows))]
pub struct ProcessJob;

#[cfg(not(windows))]
impl ProcessJob {
    pub fn new() -> Option<Self> {
        Some(Self)
    }

    pub fn assign_child(&self, _child: &Child) {}
}
