//! An asynchronous spill ring: bounded queued reads and writes over caller buffers.
//!
//! The caller lends each op's buffer and gets a ticket. `workers` threads run
//! the ops; at most `depth` wait in the queue, so a submit blocks while the
//! ring is full. [`Ring::wait`] returns one op's result; [`Ring::close`] drains
//! every op still queued or running, stops the workers, and only then returns
//! the first failure by ticket order among the ops nobody waited for.
//!
//! `O_DIRECT` is set on the descriptor when asked. A file system that refuses
//! the flag (`EINVAL` at `F_SETFL` or at the first op) and an op that is not
//! aligned to `align` in address, length and offset each switch the whole ring
//! to buffered IO once, and [`Ring::counters`] counts the switch. The ring
//! never verifies bytes: a reader holds them to the digest it recorded.
#![forbid(unsafe_code)]

use crate::Fault;
use crate::fused::pread_full;
use rustix::fd::BorrowedFd;
use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
use rustix::io::{Errno, pwrite};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// One queued op on a caller buffer the caller keeps alive until its wait or the close.
pub enum Op {
    Write(&'static [u8]),
    Read(&'static mut [u8]),
}

impl Op {
    fn bytes(&self) -> &[u8] {
        match self {
            Op::Write(buf) => buf,
            Op::Read(buf) => buf,
        }
    }
}

#[derive(Default)]
struct Counters {
    direct_ops: AtomicU64,
    buffered_ops: AtomicU64,
    fallbacks: AtomicU64,
    written: AtomicU64,
    read: AtomicU64,
}

struct Shared {
    fd: BorrowedFd<'static>,
    align: u64,
    direct: AtomicBool,
    flags: Mutex<()>,
    counters: Counters,
    /// Submitted tickets not yet waited for: `None` while running, then the result.
    done: Mutex<BTreeMap<u64, Option<Result<(), Fault>>>>,
    finished: Condvar,
}

/// The ring. `submit`, `wait` and `counters` may run on any threads at once.
pub struct Ring {
    shared: Arc<Shared>,
    queue: SyncSender<(u64, Op, u64)>,
    workers: Vec<JoinHandle<()>>,
    next: AtomicU64,
}

fn bump(counter: &AtomicU64, by: u64) {
    counter.fetch_add(by, Ordering::Relaxed);
}

impl Shared {
    /// Switch the ring to buffered IO (once): clear `O_DIRECT` on the descriptor.
    fn fall_back(&self) -> Result<(), Fault> {
        let _held = self.flags.lock().map_err(|_| Fault::Args)?;
        if self.direct.load(Ordering::Acquire) {
            fcntl_setfl(self.fd, fcntl_getfl(self.fd)? - OFlags::DIRECT)?;
            self.direct.store(false, Ordering::Release);
            bump(&self.counters.fallbacks, 1);
        }
        Ok(())
    }

    fn aligned(&self, op: &Op, offset: u64) -> bool {
        let bytes = op.bytes();
        let a = self.align;
        offset.is_multiple_of(a)
            && (bytes.len() as u64).is_multiple_of(a)
            && (bytes.as_ptr() as u64).is_multiple_of(a)
    }

    fn transfer(&self, op: &mut Op, offset: u64) -> Result<(), Fault> {
        match op {
            Op::Read(buf) => match pread_full(self.fd, buf, offset)? == buf.len() {
                true => Ok(()),
                false => Err(Fault::Truncated),
            },
            Op::Write(buf) => {
                let mut done = 0;
                while let Some(rest) = buf.get(done..).filter(|rest| !rest.is_empty()) {
                    let at = offset.checked_add(done as u64).ok_or(Fault::Args)?;
                    match pwrite(self.fd, rest, at) {
                        Ok(0) => return Err(Fault::ShortWrite),
                        Ok(moved) => done += moved,
                        Err(Errno::INTR) => {}
                        Err(errno) => return Err(errno.into()),
                    }
                }
                Ok(())
            }
        }
    }

    fn run(&self, mut op: Op, offset: u64) -> Result<(), Fault> {
        offset
            .checked_add(op.bytes().len() as u64)
            .ok_or(Fault::Args)?;
        if self.direct.load(Ordering::Acquire) && !self.aligned(&op, offset) {
            self.fall_back()?;
        }
        let direct = self.direct.load(Ordering::Acquire);
        let mut result = self.transfer(&mut op, offset);
        if direct && result == Err(Fault::Os(Errno::INVAL.raw_os_error())) {
            self.fall_back()?;
            result = self.transfer(&mut op, offset);
        }
        if result.is_ok() {
            let c = &self.counters;
            let still_direct = direct && self.direct.load(Ordering::Acquire);
            bump(
                if still_direct {
                    &c.direct_ops
                } else {
                    &c.buffered_ops
                },
                1,
            );
            let moved = if matches!(op, Op::Write(_)) {
                &c.written
            } else {
                &c.read
            };
            bump(moved, op.bytes().len() as u64);
        }
        result
    }

    fn finish(&self, ticket: u64, result: Result<(), Fault>) {
        if let Ok(mut done) = self.done.lock() {
            done.insert(ticket, Some(result));
        }
        self.finished.notify_all();
    }
}

fn work(shared: &Shared, queue: &Mutex<Receiver<(u64, Op, u64)>>) {
    loop {
        let next = match queue.lock() {
            Ok(receiver) => receiver.recv(),
            Err(_) => return,
        };
        let Ok((ticket, op, offset)) = next else {
            return;
        };
        shared.finish(ticket, shared.run(op, offset));
    }
}

impl Ring {
    pub fn new(
        fd: BorrowedFd<'static>,
        workers: usize,
        depth: usize,
        direct: bool,
        align: u64,
    ) -> Result<Self, Fault> {
        if workers == 0 || !align.is_power_of_two() || align < 512 {
            return Err(Fault::Args);
        }
        let shared = Arc::new(Shared {
            fd,
            align,
            direct: AtomicBool::new(false),
            flags: Mutex::new(()),
            counters: Default::default(),
            done: Mutex::new(BTreeMap::new()),
            finished: Condvar::new(),
        });
        if direct {
            match fcntl_setfl(fd, fcntl_getfl(fd)? | OFlags::DIRECT) {
                Ok(()) => shared.direct.store(true, Ordering::Release),
                Err(Errno::INVAL) => bump(&shared.counters.fallbacks, 1),
                Err(errno) => return Err(errno.into()),
            }
        }
        let (queue, receiver) = sync_channel(depth);
        let receiver = Arc::new(Mutex::new(receiver));
        let workers = (0..workers)
            .map(|i| {
                let (shared, receiver) = (Arc::clone(&shared), Arc::clone(&receiver));
                std::thread::Builder::new()
                    .name(format!("pq-io-ring-{i}"))
                    .spawn(move || work(&shared, &receiver))
                    .map_err(|e| Fault::Os(e.raw_os_error().unwrap_or(1)))
            })
            .collect::<Result<Vec<_>, Fault>>()?;
        Ok(Ring {
            shared,
            queue,
            workers,
            next: AtomicU64::new(0),
        })
    }

    /// Queue `op` at `offset`; blocks while `depth` ops already wait.
    pub fn submit(&self, op: Op, offset: u64) -> Result<u64, Fault> {
        let ticket = self.next.fetch_add(1, Ordering::Relaxed);
        self.shared
            .done
            .lock()
            .map_err(|_| Fault::Args)?
            .insert(ticket, None);
        if self.queue.send((ticket, op, offset)).is_err() {
            self.shared
                .done
                .lock()
                .map_err(|_| Fault::Args)?
                .remove(&ticket);
            return Err(Fault::Args);
        }
        Ok(ticket)
    }

    /// Block until `ticket` completes and return its result; a ticket is waited for once.
    pub fn wait(&self, ticket: u64) -> Result<(), Fault> {
        let mut done = self.shared.done.lock().map_err(|_| Fault::Args)?;
        loop {
            match done.get(&ticket) {
                None => return Err(Fault::Args),
                Some(None) => done = self.shared.finished.wait(done).map_err(|_| Fault::Args)?,
                Some(Some(_)) => return done.remove(&ticket).flatten().unwrap_or(Err(Fault::Args)),
            }
        }
    }

    pub fn counters(&self) -> [u64; 5] {
        {
            let c = &self.shared.counters;
            [
                &c.direct_ops,
                &c.buffered_ops,
                &c.fallbacks,
                &c.written,
                &c.read,
            ]
            .map(|n| n.load(Ordering::Relaxed))
        }
    }

    /// Drain every op, join the workers, then return the first failure by ticket.
    pub fn close(self) -> Result<(), Fault> {
        let Ring {
            shared,
            queue,
            workers,
            ..
        } = self;
        drop(queue);
        let joined = workers
            .into_iter()
            .map(JoinHandle::join)
            .filter(Result::is_err)
            .count();
        let done = std::mem::take(&mut *shared.done.lock().map_err(|_| Fault::Args)?);
        // Every op has run once the workers are joined; an unfinished one would be a bug.
        let first = done
            .into_values()
            .find_map(|result| result.map_or(Some(Fault::Args), Result::err));
        match (joined, first) {
            (_, Some(fault)) => Err(fault),
            (0, None) => Ok(()),
            _ => Err(Fault::Args),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::os::fd::AsFd;

    fn leak_file(dir: &std::path::Path, name: &str) -> BorrowedFd<'static> {
        let path = dir.join(format!("pq-io-ring-{}-{name}", std::process::id()));
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(&path).unwrap();
        let file: &'static File = Box::leak(Box::new(file));
        file.as_fd()
    }

    /// A `len`-byte buffer at an `align`-multiple address.
    fn aligned(len: usize, align: usize, fill: u8) -> &'static mut [u8] {
        let raw = Box::leak(vec![fill; len + align].into_boxed_slice());
        let skip = raw.as_ptr().align_offset(align);
        &mut raw[skip..skip + len]
    }

    fn round_trip(dir: &std::path::Path, direct: bool, unaligned: bool) -> [u64; 5] {
        let fd = leak_file(dir, &format!("{direct}-{unaligned}"));
        let ring = Ring::new(fd, 3, 2, direct, 4096).unwrap();
        let len = if unaligned { 4096 * 3 + 7 } else { 4096 * 3 };
        let writes: Vec<u64> = (0..8u8)
            .map(|i| {
                ring.submit(Op::Write(aligned(len, 4096, i)), u64::from(i) * 16384)
                    .unwrap()
            })
            .collect();
        for ticket in writes {
            ring.wait(ticket).unwrap();
        }
        // Read contents are checked through the C ABI (tests/test_io_rs.py), which can see the buffer.
        for i in 0..8u8 {
            let ticket = ring
                .submit(Op::Read(aligned(len, 4096, 0xff)), u64::from(i) * 16384)
                .unwrap();
            ring.wait(ticket).unwrap();
        }
        // The descriptor may still hold O_DIRECT, which needs an aligned buffer.
        let check = aligned(len, 4096, 0);
        for i in 0..8u8 {
            assert_eq!(pread_full(fd, check, u64::from(i) * 16384).unwrap(), len);
            assert!(check.iter().all(|&b| b == i));
        }
        assert_eq!(
            ring.wait(0),
            Err(Fault::Args),
            "a ticket is waited for once"
        );
        let counters = ring.counters();
        ring.close().unwrap();
        counters
    }

    #[test]
    fn writes_and_reads_round_trip_with_and_without_direct() {
        let dir = std::env::temp_dir();
        let buffered = round_trip(&dir, false, false);
        assert_eq!(buffered, [0, 16, 0, 8 * 12288, 8 * 12288]);
        let direct = round_trip(&dir, true, false);
        assert_eq!(direct[0] + direct[1], 16);
        let forced = round_trip(&dir, true, true);
        assert_eq!(forced[..3], [0, 16, 1]);
    }

    #[test]
    fn close_drains_every_op_before_the_first_error() {
        let read_only: &'static File = Box::leak(Box::new(File::open("/dev/null").unwrap()));
        let read_only = read_only.as_fd();
        let ring = Ring::new(read_only, 2, 1, false, 4096).unwrap();
        for i in 0..6u64 {
            ring.submit(Op::Write(aligned(4096, 4096, 1)), i * 4096)
                .unwrap();
        }
        let ok = ring.submit(Op::Read(aligned(0, 4096, 0)), 0).unwrap();
        assert_eq!(ring.wait(ok), Ok(()));
        assert_eq!(ring.close(), Err(Fault::Os(Errno::BADF.raw_os_error())));
    }

    #[test]
    fn refuses_bad_geometry_and_short_reads() {
        let fd = leak_file(&std::env::temp_dir(), "geom");
        assert!(Ring::new(fd, 0, 1, false, 4096).is_err());
        assert!(Ring::new(fd, 1, 1, false, 3000).is_err());
        let ring = Ring::new(fd, 1, 0, false, 4096).unwrap();
        let ticket = ring.submit(Op::Read(aligned(10, 1, 0)), 0).unwrap();
        assert_eq!(ring.wait(ticket), Err(Fault::Truncated));
        ring.close().unwrap();
    }

    #[test]
    fn large_offsets_preserve_bytes_and_reject_overflow() {
        let fd = leak_file(&std::env::temp_dir(), "offset");
        let ring = Ring::new(fd, 1, 1, false, 4096).unwrap();
        let offset = 233_405_000_000;
        ring.wait(ring.submit(Op::Write(b"data"), offset).unwrap())
            .unwrap();
        let mut bytes = [0; 4];
        assert_eq!(pread_full(fd, &mut bytes, offset), Ok(4));
        assert_eq!(&bytes, b"data");
        for op in [Op::Write(b"data"), Op::Read(aligned(4, 1, 0))] {
            let ticket = ring.submit(op, u64::MAX - 2).unwrap();
            assert_eq!(ring.wait(ticket), Err(Fault::Args));
        }
        assert_eq!(ring.counters(), [0, 1, 0, 4, 0]);
        ring.close().unwrap();
    }
}
