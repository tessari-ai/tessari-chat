//! Embedded loopback HTTP server for previewing local HTML sites and games.

use std::collections::VecDeque;
use std::fs;
use std::io;
use std::net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{JoinHandle, Thread};
use std::time::Duration;

use super::codec::percent_encode_path;
use super::http::{handle_connection, write_busy, RootEntry};

const MAX_CONCURRENT_CONNECTIONS: usize = 32;
const MAX_ROOT_TOKENS: usize = 64;
const SOCKET_TIMEOUT: Duration = Duration::from_secs(3);

struct ServerShared {
    port: u16,
    shutdown: AtomicBool,
    active: AtomicUsize,
    roots: Mutex<VecDeque<RootEntry>>,
    open_streams: Mutex<Vec<(u64, TcpStream)>>,
}

pub(crate) fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|err| err.into_inner())
}

/// Loopback-only static file server scoped to explicitly registered root folders.
///
/// Threading note: dedicated named OS threads (not a tokio runtime) because
/// library crates must never construct runtimes (`async-patterns.md` M1) and
/// this server must work from sync GUI and test contexts alike; concurrency and
/// sockets are strictly bounded and joined deterministically on `Drop`.
pub struct PreviewServer {
    local_addr: SocketAddr,
    shared: Arc<ServerShared>,
    accept_handle: Option<JoinHandle<()>>,
    accept_thread: Option<Thread>,
}

impl PreviewServer {
    /// Binds an ephemeral port on `127.0.0.1` and starts the accept loop.
    pub fn start() -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        let shared = Arc::new(ServerShared {
            port: local_addr.port(),
            shutdown: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            roots: Mutex::new(VecDeque::new()),
            open_streams: Mutex::new(Vec::new()),
        });
        // Dedicated accept thread (see struct doc for why no tokio runtime is created).
        let thread_shared = Arc::clone(&shared);
        let accept_handle = std::thread::Builder::new()
            .name("preview-http-accept".to_string())
            .spawn(move || run_accept_loop(listener, thread_shared))?;
        let accept_thread = Some(accept_handle.thread().clone());
        Ok(Self {
            local_addr,
            shared,
            accept_handle: Some(accept_handle),
            accept_thread,
        })
    }

    /// Socket address the server listens on (always IPv4 loopback).
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Builds an HTTP URL serving `rel_entry` inside `canonical_root`.
    /// Each canonical root gets a stable random 128-bit URL token; reusing a
    /// root refreshes its recency, and at most 64 roots stay registered (LRU).
    pub fn url_for_entry(&self, canonical_root: &Path, rel_entry: &Path) -> String {
        let root =
            fs::canonicalize(canonical_root).unwrap_or_else(|_| canonical_root.to_path_buf());
        let token = {
            let mut registry = lock_unpoisoned(&self.shared.roots);
            let existing_pos = registry.iter().position(|entry| entry.root == root);
            match existing_pos {
                Some(pos) => match registry.remove(pos) {
                    Some(entry) => {
                        let t = entry.token.clone();
                        registry.push_back(entry);
                        t
                    }
                    None => new_token(&mut registry, root.clone()),
                },
                None => new_token(&mut registry, root.clone()),
            }
        };
        let encoded = percent_encode_path(rel_entry);
        if encoded.is_empty() {
            format!("http://{}/{token}/", self.local_addr)
        } else {
            format!("http://{}/{token}/{encoded}", self.local_addr)
        }
    }
}

fn new_token(registry: &mut VecDeque<RootEntry>, root: PathBuf) -> String {
    let token = uuid::Uuid::new_v4().simple().to_string();
    registry.push_back(RootEntry {
        token: token.clone(),
        root,
    });
    if registry.len() > MAX_ROOT_TOKENS {
        registry.pop_front();
    }
    token
}

impl Drop for PreviewServer {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(thread) = self.accept_thread.take() {
            thread.unpark();
        }
        if let Some(handle) = self.accept_handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_accept_loop(listener: TcpListener, shared: Arc<ServerShared>) {
    let mut handles: Vec<JoinHandle<()>> = Vec::new();
    let mut next_id: u64 = 1;
    while !shared.shutdown.load(Ordering::Acquire) {
        reap_finished(&mut handles);
        match listener.accept() {
            Ok((mut stream, _)) => {
                // BSD/macOS accept() inherits O_NONBLOCK from nonblocking listener
                // (KB failure-mode-macos-nonblocking-accept-inheritance): clear it first.
                if stream.set_nonblocking(false).is_err() {
                    drop(stream);
                    continue;
                }
                let _ = stream.set_read_timeout(Some(SOCKET_TIMEOUT));
                let _ = stream.set_write_timeout(Some(SOCKET_TIMEOUT));
                let _ = stream.set_nodelay(true);
                if shared.active.load(Ordering::Relaxed) >= MAX_CONCURRENT_CONNECTIONS {
                    write_busy(&mut stream);
                    continue;
                }
                shared.active.fetch_add(1, Ordering::AcqRel);
                let conn_id = next_id;
                next_id = next_id.wrapping_add(1);
                if let Ok(dup) = stream.try_clone() {
                    lock_unpoisoned(&shared.open_streams).push((conn_id, dup));
                }
                let thread_shared = Arc::clone(&shared);
                let spawned = std::thread::Builder::new()
                    .name("preview-http-conn".to_string())
                    .spawn(move || {
                        handle_connection(&mut stream, thread_shared.port, &thread_shared.roots);
                        lock_unpoisoned(&thread_shared.open_streams)
                            .retain(|(id, _)| *id != conn_id);
                        thread_shared.active.fetch_sub(1, Ordering::AcqRel);
                    });
                match spawned {
                    Ok(handle) => handles.push(handle),
                    Err(_) => {
                        lock_unpoisoned(&shared.open_streams).retain(|(id, _)| *id != conn_id);
                        shared.active.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            }
            Err(ref err) if err.kind() == io::ErrorKind::WouldBlock => {
                std::thread::park_timeout(Duration::from_millis(5));
            }
            Err(_) => std::thread::park_timeout(Duration::from_millis(10)),
        }
    }
    {
        let open = lock_unpoisoned(&shared.open_streams);
        for (_, socket) in open.iter() {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }
    for handle in handles {
        let _ = handle.join();
    }
}

fn reap_finished(handles: &mut Vec<JoinHandle<()>>) {
    let mut i = 0;
    while i < handles.len() {
        if handles[i].is_finished() {
            let handle = handles.swap_remove(i);
            let _ = handle.join();
        } else {
            i += 1;
        }
    }
}
