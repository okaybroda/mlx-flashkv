use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_uint, c_ulong, c_void};
use std::path::Path;

pub const O_RDONLY: c_int = 0;
pub const O_RDWR: c_int = 2;
pub const O_NOFOLLOW: c_int = 0x0100;
pub const O_CREAT: c_int = 0x0200;
pub const O_TRUNC: c_int = 0x0400;

pub const F_RDAHEAD: c_int = 45;
pub const F_NOCACHE: c_int = 48;
pub const F_FULLFSYNC: c_int = 51;

pub const QOS_CLASS_USER_INTERACTIVE: c_uint = 0x21;
pub const QOS_CLASS_USER_INITIATED: c_uint = 0x19;
pub const QOS_CLASS_UTILITY: c_uint = 0x11;

pub const RUSAGE_SELF: c_int = 0;

extern "C" {
    pub fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn pread(fd: c_int, buf: *mut c_void, nbyte: usize, offset: i64) -> isize;
    pub fn pwrite(fd: c_int, buf: *const c_void, nbyte: usize, offset: i64) -> isize;
    pub fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    pub fn fsync(fd: c_int) -> c_int;
    pub fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) -> c_int;
    fn statvfs(path: *const c_char, buf: *mut [u8; 64]) -> c_int;
    fn getrusage(who: c_int, r_usage: *mut [u8; 144]) -> c_int;
}

pub fn set_thread_qos(qos_class: c_uint) {
    unsafe {
        let _ = pthread_set_qos_class_self_np(qos_class, 0);
    }
}

pub fn free_disk_bytes(path: &Path) -> Result<u64, String> {
    let target = if path.exists() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("/"))
    };
    let c_path = CString::new(target.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid path: {e}"))?;
    let mut raw = [0u8; 64];
    let rc = unsafe { statvfs(c_path.as_ptr(), &mut raw) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let frsize = c_ulong::from_ne_bytes(raw[8..16].try_into().unwrap()) as u64;
    let bavail = u32::from_ne_bytes(raw[24..28].try_into().unwrap()) as u64;
    Ok(frsize.saturating_mul(bavail))
}

pub fn peak_rss_bytes() -> u64 {
    let mut raw = [0u8; 144];
    let rc = unsafe { getrusage(RUSAGE_SELF, &mut raw) };
    if rc != 0 {
        return 0;
    }
    // On macOS aarch64, ru_maxrss is at offset 32 (8 bytes, in bytes).
    i64::from_ne_bytes(raw[32..40].try_into().unwrap()).max(0) as u64
}

pub fn open_direct_readonly(path: &Path) -> Result<c_int, String> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid path: {e}"))?;
    let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
    if fd < 0 {
        return Err(format!(
            "open({}, O_RDONLY) failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    if unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) } < 0 {
        let err = std::io::Error::last_os_error();
        unsafe { close(fd) };
        return Err(format!("fcntl(F_NOCACHE, 1) failed: {err}"));
    }
    if unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) } < 0 {
        let err = std::io::Error::last_os_error();
        unsafe { close(fd) };
        return Err(format!("fcntl(F_RDAHEAD, 0) failed: {err}"));
    }
    Ok(fd)
}

pub fn open_direct_create(path: &Path) -> Result<c_int, String> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid path: {e}"))?;
    let fd = unsafe {
        open(
            c_path.as_ptr(),
            O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW,
            0o600 as c_int,
        )
    };
    if fd < 0 {
        return Err(format!(
            "open({}, O_CREAT) failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    if unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) } < 0 {
        let err = std::io::Error::last_os_error();
        unsafe { close(fd) };
        return Err(format!("fcntl(F_NOCACHE, 1) on create failed: {err}"));
    }
    Ok(fd)
}

pub fn open_direct_readwrite(path: &Path) -> Result<c_int, String> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|e| format!("invalid path: {e}"))?;
    let fd = unsafe { open(c_path.as_ptr(), O_RDWR | O_NOFOLLOW) };
    if fd < 0 {
        return Err(format!(
            "open({}, O_RDWR) failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    if unsafe { fcntl(fd, F_NOCACHE, 1 as c_int) } < 0 {
        let err = std::io::Error::last_os_error();
        unsafe { close(fd) };
        return Err(format!("fcntl(F_NOCACHE, 1) on O_RDWR failed: {err}"));
    }
    if unsafe { fcntl(fd, F_RDAHEAD, 0 as c_int) } < 0 {
        let err = std::io::Error::last_os_error();
        unsafe { close(fd) };
        return Err(format!("fcntl(F_RDAHEAD, 0) on O_RDWR failed: {err}"));
    }
    Ok(fd)
}

pub fn fsync_fd(fd: c_int) -> Result<(), i32> {
    if unsafe { fsync(fd) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(5))
    }
}

pub fn full_fsync_fd(fd: c_int) -> Result<(), i32> {
    if unsafe { fcntl(fd, F_FULLFSYNC, 0 as c_int) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(5))
    }
}

pub fn pread_exact(fd: c_int, buf: *mut u8, len: usize, offset: u64) -> Result<(), i32> {
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            pread(
                fd,
                buf.add(done) as *mut c_void,
                len - done,
                (offset + done as u64) as i64,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
            if err == 4 {
                continue;
            }
            return Err(if err == 0 { 5 } else { err });
        }
        if n == 0 {
            return Err(5);
        }
        done += n as usize;
    }
    Ok(())
}

pub fn pwrite_exact(fd: c_int, buf: *const u8, len: usize, offset: u64) -> Result<(), i32> {
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            pwrite(
                fd,
                buf.add(done) as *const c_void,
                len - done,
                (offset + done as u64) as i64,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(5);
            if err == 4 {
                continue;
            }
            return Err(if err == 0 { 5 } else { err });
        }
        if n == 0 {
            return Err(5);
        }
        done += n as usize;
    }
    Ok(())
}
