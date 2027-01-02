//! Unix PTY creation and shell spawning without extra crates (libSystem FFI).

use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::os::raw::{c_char, c_int, c_ulong};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::{AsRawFd, FromRawFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

const O_RDWR: c_int = 2;
const O_NOCTTY: c_int = 131_072;
const TIOCSCTTY: c_ulong = 536_900_705;
const TIOCSWINSZ: c_ulong = 2_148_037_735;
const F_SETFD: c_int = 2;
const FD_CLOEXEC: c_int = 1;
const SIGTERM: c_int = 15;
const SIGKILL: c_int = 9;

unsafe extern "C" {
    fn posix_openpt(oflag: c_int) -> c_int;
    fn grantpt(fd: c_int) -> c_int;
    fn unlockpt(fd: c_int) -> c_int;
    fn ptsname(fd: c_int) -> *mut c_char;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn setsid() -> c_int;
    fn tcgetpgrp(fd: c_int) -> c_int;
    fn kill(pid: i32, sig: c_int) -> c_int;
}

#[repr(C)]
struct WinSize {
    rows: u16,
    cols: u16,
    xpixel: u16,
    ypixel: u16,
}

pub struct PtySpawn {
    pub master: Arc<File>,
    pub child: Arc<Mutex<Child>>,
    pub pid: u32,
}

pub fn spawn_shell_pty(cwd: &Path) -> Result<PtySpawn, String> {
    spawn_shell_pty_with(
        Path::new("/bin/bash"),
        &["--noprofile", "--norc", "-i"],
        cwd,
        160,
        40,
    )
}

/// Spawns a specific interactive shell in `cwd` with initial `(cols, rows)` on a fresh PTY.
pub fn spawn_shell_pty_with(
    shell: &Path,
    args: &[&str],
    cwd: &Path,
    cols: u16,
    rows: u16,
) -> Result<PtySpawn, String> {
    // SAFETY: posix_openpt/grantpt/unlockpt/ptsname operate on a freshly opened PTY master fd.
    let master_raw = unsafe { posix_openpt(O_RDWR | O_NOCTTY) };
    if master_raw < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    // SAFETY: master_raw is a valid open fd owned here; failure closes it below.
    let setup_ok = unsafe { grantpt(master_raw) == 0 && unlockpt(master_raw) == 0 };
    if !setup_ok {
        // SAFETY: master_raw opened above and not wrapped yet.
        unsafe { close_fd(master_raw) };
        return Err(std::io::Error::last_os_error().to_string());
    }
    // SAFETY: master_raw valid PTY master; ptsname returns static NUL-terminated path.
    let name_ptr = unsafe { ptsname(master_raw) };
    if name_ptr.is_null() {
        // SAFETY: master_raw still owned here.
        unsafe { close_fd(master_raw) };
        return Err(std::io::Error::last_os_error().to_string());
    }
    // SAFETY: ptsname non-null valid C string per contract.
    let slave_bytes = unsafe { CStr::from_ptr(name_ptr) }.to_bytes();
    let slave_path = std::path::PathBuf::from(std::ffi::OsStr::from_bytes(slave_bytes));
    // SAFETY: fcntl variadic F_SETFD takes an int flag; sets close-on-exec on master.
    unsafe { fcntl(master_raw, F_SETFD, FD_CLOEXEC) };

    let slave = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(O_NOCTTY)
        .open(&slave_path)
        .map_err(|e| e.to_string())?;
    // SAFETY: fcntl F_SETFD with FD_CLOEXEC on valid slave fd.
    unsafe { fcntl(slave.as_raw_fd(), F_SETFD, FD_CLOEXEC) };

    let slave_stdin = slave.try_clone().map_err(|e| e.to_string())?;
    let slave_stderr = slave.try_clone().map_err(|e| e.to_string())?;
    let slave_fd = slave.as_raw_fd();

    let mut cmd = Command::new(shell);
    cmd.args(args)
        .current_dir(cwd)
        .env("TERM", "xterm-256color")
        .stdin(Stdio::from(slave_stdin))
        .stdout(Stdio::from(slave))
        .stderr(Stdio::from(slave_stderr));
    // SAFETY: pre_exec closure runs after fork before exec; only async-signal-safe syscalls.
    unsafe {
        cmd.pre_exec(move || {
            if setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: TIOCSCTTY ioctl on the child slave fd with zero arg; non-null fd.
            if ioctl(slave_fd, TIOCSCTTY, 0_u64) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let win = WinSize {
                rows,
                cols,
                xpixel: 0,
                ypixel: 0,
            };
            // SAFETY: win is stack WinSize valid for the duration of this ioctl call.
            if ioctl(slave_fd, TIOCSWINSZ, std::ptr::from_ref(&win)) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let spawned = cmd.spawn();
    let child = match spawned {
        Ok(c) => c,
        Err(e) => {
            // SAFETY: master_raw still unwrapped on spawn failure.
            unsafe { close_fd(master_raw) };
            return Err(e.to_string());
        }
    };
    let pid = child.id();
    // SAFETY: master_raw is a live open fd uniquely owned here; wrapped once into File.
    let master_file = unsafe { File::from_raw_fd(master_raw) };
    let master = Arc::new(master_file);
    Ok(PtySpawn {
        master,
        child: Arc::new(Mutex::new(child)),
        pid,
    })
}

/// Resizes an open PTY master window size to `(cols, rows)`.
pub fn resize_pty_master(master_fd: i32, cols: u16, rows: u16) -> Result<(), String> {
    let win = WinSize {
        rows,
        cols,
        xpixel: 0,
        ypixel: 0,
    };
    // SAFETY: master_fd is borrowed from a live PTY master File; win is a valid stack WinSize pointer for this ioctl.
    let rc = unsafe { ioctl(master_fd, TIOCSWINSZ, std::ptr::from_ref(&win)) };
    if rc < 0 {
        Err(std::io::Error::last_os_error().to_string())
    } else {
        Ok(())
    }
}

unsafe extern "C" {
    fn close(fd: c_int) -> c_int;
    fn getsid(pid: i32) -> c_int;
}

unsafe fn close_fd(fd: c_int) {
    // SAFETY: caller guarantees fd is open and owned by this call site.
    unsafe { close(fd) };
}

pub(crate) fn is_valid_sweep_target(target_sid: i32, own_sid: i32) -> bool {
    target_sid > 1 && own_sid > 0 && own_sid != target_sid
}

pub(crate) fn is_session_member(
    target_sid: i32,
    own_sid: i32,
    candidate_pid: i32,
    candidate_sid: i32,
    candidate_zombie: bool,
) -> bool {
    is_valid_sweep_target(target_sid, own_sid)
        && candidate_pid > 1
        && candidate_sid == target_sid
        && !candidate_zombie
}

fn session_member_pids(session_id: i32) -> Vec<i32> {
    // SAFETY: getsid(0) is a read-only syscall with no pointer arguments.
    let own_sid = unsafe { getsid(0) };
    if !is_valid_sweep_target(session_id, own_sid) {
        return Vec::new();
    }
    let Ok(out) = std::process::Command::new("/bin/ps")
        .args(["-Ao", "pid=,stat="])
        .output()
    else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut members = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(pid_str) = parts.next() else {
            continue;
        };
        let stat = parts.next().unwrap_or("");
        let Ok(pid) = pid_str.parse::<i32>() else {
            continue;
        };
        let zombie = stat.starts_with('Z');
        if pid <= 1 || zombie {
            continue;
        }
        // SAFETY: getsid is a read-only syscall on an integer pid.
        let candidate_sid = unsafe { getsid(pid) };
        if is_session_member(session_id, own_sid, pid, candidate_sid, zombie) {
            members.push(pid);
        }
    }
    members
}

pub fn session_member_count(session_id: i32) -> usize {
    session_member_pids(session_id).len()
}

pub fn signal_session_term(session_id: i32) -> usize {
    signal_session_members(session_id, SIGTERM)
}

pub fn signal_session_kill(session_id: i32) -> usize {
    signal_session_members(session_id, SIGKILL)
}

fn signal_session_members(session_id: i32, sig: c_int) -> usize {
    session_member_pids(session_id)
        .into_iter()
        .filter(|pid| {
            // SAFETY: getsid is a read-only syscall on an integer pid; guards pid reuse before kill.
            let sid_now = unsafe { getsid(*pid) };
            if sid_now != session_id || sid_now <= 1 {
                return false;
            }
            // SAFETY: kill on a re-verified foreign-session member pid; own session filtered above.
            unsafe { kill(*pid, sig) == 0 }
        })
        .count()
}

pub fn foreground_pgid(master_fd: i32) -> Option<i32> {
    // SAFETY: tcgetpgrp is read-only query on valid master fd.
    let pg = unsafe { tcgetpgrp(master_fd) };
    if pg > 0 {
        Some(pg)
    } else {
        None
    }
}

pub fn signal_group_raw(pgid: i32, sig: c_int) -> Result<(), String> {
    let target = pgid
        .checked_neg()
        .ok_or_else(|| "invalid process group id".to_string())?;
    // SAFETY: kill with negative pid targets process group; no memory involved.
    let rc = unsafe { kill(target, sig) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().to_string())
    }
}

pub fn signal_group_term(pgid: i32) -> Result<(), String> {
    signal_group_raw(pgid, SIGTERM)
}

pub fn signal_group_kill(pgid: i32) -> Result<(), String> {
    signal_group_raw(pgid, SIGKILL)
}
