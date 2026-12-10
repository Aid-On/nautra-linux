//! Carries what guests ask of shared directories to Almide, and the answers
//! back (src/main.almd). Here are only the connections: how many, how long
//! each may take, and how large a frame is.

use crate::host::kwtty::{exec_subprocess, ExecOptions};
use crate::host::limits::Workers;
use crate::host::vsock::{VsockHost, VsockStream};
use crate::share_files;
use ring::rand::{SecureRandom, SystemRandom};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use wasmtime::{bail, format_err, Result};

pub const PORT: u32 = 564;
const MOST_CONNECTIONS: usize = 16;
const MOST_UNATTACHED: usize = 4;
const MOST_FRAMES_UNATTACHED: usize = 8;
const TO_ATTACH: Duration = Duration::from_secs(5);
const TO_MOVE_A_FRAME: Duration = Duration::from_secs(30);
const TO_ASK_AGAIN: Duration = Duration::from_secs(3600);
const HEADER: usize = 7;
const MOST_FRAME: usize = 131_072;
const ANSWERED_ATTACH: u8 = 105;

struct Share {
    number: i64,
    read_only: bool,
    key: String,
}

type Event = (i64, Vec<u8>);

static EVENTS: LazyLock<(Sender<Event>, Mutex<Receiver<Event>>)> = LazyLock::new(|| {
    let (sender, receiver) = mpsc::channel();
    (sender, Mutex::new(receiver))
});
static ANSWERS: LazyLock<Mutex<HashMap<i64, Sender<Vec<u8>>>>> = LazyLock::new(Mutex::default);
static SHARES: LazyLock<Mutex<Vec<Share>>> = LazyLock::new(Mutex::default);
static NEXT: AtomicI64 = AtomicI64::new(1);

pub(super) fn finished(code: i32) {
    let _ = EVENTS.0.send((0, i64::from(code).to_le_bytes().to_vec()));
}

pub(super) fn next() -> Vec<u8> {
    let event = EVENTS.1.lock().unwrap().recv();
    let (connection, frame) = event.expect("the sender is never dropped");
    let mut told = Vec::with_capacity(8 + frame.len());
    told.extend(connection.to_le_bytes());
    told.extend(frame);
    told
}

pub(super) fn untaken() -> String {
    let shares = SHARES.lock().unwrap();
    let lines = shares.iter().map(|share| {
        let kind = if share.read_only { "ro" } else { "rw" };
        format!("{} {kind} {}", share.number, share.key)
    });
    lines.collect::<Vec<_>>().join("\n")
}

/// A connection has this one, so no other may.
pub(super) fn taken(number: i64) -> i64 {
    SHARES
        .lock()
        .unwrap()
        .retain(|share| share.number != number);
    0
}

pub(super) fn answer(connection: i64, frame: &[u8]) -> i64 {
    let answers = ANSWERS.lock().unwrap();
    let sent = answers
        .get(&connection)
        .map(|answer| answer.send(frame.to_vec()));
    i64::from(matches!(sent, Some(Ok(()))))
}

/// The guest's side of every shared directory.
#[derive(Default)]
pub(super) struct Guest {
    connections: Arc<Workers>,
    unattached: Arc<Workers>,
}

impl Guest {
    pub(super) fn listen(vsock: &Arc<VsockHost>) {
        let guest = Self::default();
        vsock.listen_with_limit(PORT, MOST_CONNECTIONS, move |stream| guest.serve(&stream));
    }

    fn serve(&self, stream: &VsockStream) {
        let (Some(_connection), Some(unattached)) = (
            self.connections.acquire(MOST_CONNECTIONS),
            self.unattached.acquire(MOST_UNATTACHED),
        ) else {
            stream.reset();
            return;
        };
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let (sender, answers) = mpsc::channel();
        ANSWERS.lock().unwrap().insert(number, sender);

        let mut unattached = Some(unattached);
        let attach_by = Instant::now() + TO_ATTACH;
        let mut frames = 0;
        loop {
            let by = |time| {
                if unattached.is_some() {
                    attach_by
                } else {
                    Instant::now() + time
                }
            };
            if unattached.is_some() && frames == MOST_FRAMES_UNATTACHED {
                break;
            }
            frames += 1;
            let Some(frame) = read_frame(stream, by(TO_ASK_AGAIN), || by(TO_MOVE_A_FRAME)) else {
                break;
            };
            let attaches = frame[4] + 1 == ANSWERED_ATTACH;
            if EVENTS.0.send((number, frame)).is_err() {
                break;
            }
            let Ok(answer) = answers.recv() else { break };
            let attached = answer.get(4) == Some(&ANSWERED_ATTACH);
            let refused = attaches && !attached && unattached.is_some();
            if attached {
                unattached = None;
            }
            let by = if refused {
                attach_by
            } else {
                Instant::now() + TO_MOVE_A_FRAME
            };
            if stream.write_all_deadline(&answer, Some(by)).is_err() || refused {
                break;
            }
        }
        ANSWERS.lock().unwrap().remove(&number);
        let _ = EVENTS.0.send((number, Vec::new()));
        stream.close();
    }
}

fn read_frame(
    stream: &VsockStream,
    begins_by: Instant,
    ends_by: impl FnOnce() -> Instant,
) -> Option<Vec<u8>> {
    let mut length = [0; 4];
    stream
        .read_exact_deadline(&mut length, Some(begins_by))
        .ok()?;
    let size = u32::from_le_bytes(length) as usize;
    if !(HEADER..=MOST_FRAME).contains(&size) {
        return None;
    }
    let mut frame = vec![0; size];
    frame[..4].copy_from_slice(&length);
    stream
        .read_exact_deadline(&mut frame[4..], Some(ends_by()))
        .ok()?;
    Some(frame)
}

/// Has the guest mount a directory of the host.
pub(super) fn mount(
    vsock: &Arc<VsockHost>,
    directory: &Path,
    at: &str,
    read_only: bool,
) -> Result<()> {
    if !at.starts_with('/') || at == "/" || at.contains('\0') {
        bail!("invalid guest mount path {at:?}");
    }
    let Some(directory) = directory.to_str() else {
        bail!("mount {directory:?}: its path is not UTF-8");
    };
    let number = share_files::sf_share(directory, read_only);
    if number < 0 {
        let error = std::io::Error::from_raw_os_error(-number as i32);
        bail!("mount {directory:?}: {error}");
    }
    let mut random = [0; 16];
    SystemRandom::new()
        .fill(&mut random)
        .map_err(|_| format_err!("no random numbers for a mount's name"))?;
    let key: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
    SHARES.lock().unwrap().push(Share {
        number,
        read_only,
        key: key.clone(),
    });
    let mut arguments = vec!["9p".to_owned(), key, at.to_owned()];
    arguments.extend(read_only.then(|| "ro".to_owned()));
    let mut options = ExecOptions::new("/usr/bin/kwbox", arguments);
    options.user = Some("root".to_owned());
    options.timeout_ms = Some(15_000);
    let ended = exec_subprocess(vsock, &options);
    taken(number);
    let ended = ended?;
    if ended.exit_code != Some(0) {
        let said = format!(
            "{} {}",
            ended.stderr_lossy().trim(),
            ended.stdout_lossy().trim()
        );
        bail!(
            "mount {at} failed (exit {:?}): {}",
            ended.exit_code,
            said.trim()
        );
    }
    Ok(())
}
