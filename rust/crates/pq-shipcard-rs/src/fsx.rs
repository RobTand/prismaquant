//! Descriptor-relative file access that never follows a symlink.
//!
//! Every open resolves beneath the artifact root with `RESOLVE_NO_SYMLINKS`,
//! carries `O_NOFOLLOW | O_NONBLOCK` (a FIFO cannot block the open) and is
//! accepted only when `fstat` reports a regular file. Sizes and digests come
//! from the same descriptor, and a file whose stat moves while it is read is
//! declined, so no name is resolved twice for one claim.

use ring::digest::{Context, SHA256};
use rustix::fs::{AtFlags, FileType, Mode, OFlags, ResolveFlags, Stat};
use std::fs::File;
use std::io::Read;
use std::os::fd::{AsFd, OwnedFd};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Input this engine cannot prove it answers exactly as the Python reference.
#[derive(Debug)]
pub struct Decline(pub String);

impl<E: std::fmt::Display> From<E> for Decline {
    fn from(e: E) -> Self {
        Decline(e.to_string())
    }
}

pub type R<T> = Result<T, Decline>;

pub fn decline<T>(why: impl Into<String>) -> R<T> {
    Err(Decline(why.into()))
}

pub const CHUNK: usize = 1024 * 1024;

/// In-process timings, kept only when `PQ_SHIPCARD_RS_PROFILE` is set and
/// written to stderr as one JSON line by `main`.
pub static PROFILE: Mutex<Vec<(&'static str, f64)>> = Mutex::new(Vec::new());

pub fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PQ_SHIPCARD_RS_PROFILE").is_some())
}

pub fn note(label: &'static str, seconds: f64) {
    if profiling()
        && let Ok(mut rows) = PROFILE.lock()
    {
        rows.push((label, seconds));
    }
}

/// `shipcard._content_stat`: exact integers, nanoseconds as CPython builds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContentStat {
    pub device: u64,
    pub inode: u64,
    pub bytes: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

#[allow(clippy::unnecessary_cast)]
pub fn content_stat(st: &Stat) -> ContentStat {
    ContentStat {
        device: st.st_dev as u64,
        inode: st.st_ino as u64,
        bytes: st.st_size as u64,
        mtime_ns: st.st_mtime as i128 * 1_000_000_000 + st.st_mtime_nsec as i128,
        ctime_ns: st.st_ctime as i128 * 1_000_000_000 + st.st_ctime_nsec as i128,
    }
}

pub fn kind(st: &Stat) -> FileType {
    FileType::from_raw_mode(st.st_mode)
}

pub fn lstat_at(dir: impl AsFd, name: &str) -> R<Stat> {
    Ok(rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW)?)
}

/// Open the artifact root by walking each path component with
/// `O_NOFOLLOW`, so neither the root nor any parent can be a symlink (a
/// trailing slash cannot make the kernel follow one either). `..` declines.
pub fn open_root(path: &str) -> R<(OwnedFd, Stat)> {
    if path.is_empty() || (path.len() > 1 && path.ends_with('/')) {
        return decline("empty artifact path or trailing slash");
    }
    let (start, rest) = match path.strip_prefix('/') {
        Some(rest) => ("/", rest),
        None => (".", path),
    };
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
    let mut dir = rustix::fs::open(start, flags, Mode::empty())?;
    for part in rest.split('/') {
        match part {
            "" | "." => continue,
            ".." => return decline("parent component in the artifact path"),
            _ => dir = rustix::fs::openat(&dir, part, flags | OFlags::NOFOLLOW, Mode::empty())?,
        }
    }
    let opened = rustix::fs::fstat(&dir)?;
    Ok((dir, opened))
}

/// Walk the path again: it must still name the directory the run opened.
pub fn require_same_root(path: &str, opened: &Stat) -> R<()> {
    let now = content_stat(&open_root(path)?.1);
    let then = content_stat(opened);
    if (now.device, now.inode) == (then.device, then.inode) {
        Ok(())
    } else {
        decline("artifact root changed during the run")
    }
}

fn open_beneath(root: impl AsFd, rel: &str, extra: OFlags) -> R<OwnedFd> {
    Ok(rustix::fs::openat2(
        root,
        rel,
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK | extra,
        Mode::empty(),
        ResolveFlags::NO_SYMLINKS | ResolveFlags::BENEATH | ResolveFlags::NO_MAGICLINKS,
    )?)
}

/// Sorted UTF-8 names in one directory, without `.` and `..`.
pub fn names(dir: impl AsFd) -> R<Vec<String>> {
    let mut out = Vec::new();
    for entry in rustix::fs::Dir::read_from(dir)? {
        let entry = entry?;
        let name = entry
            .file_name()
            .to_str()
            .map_err(|_| Decline("non-UTF-8 name".into()))?;
        if name != "." && name != ".." {
            out.push(name.to_owned());
        }
    }
    out.sort();
    Ok(out)
}

pub struct Entry {
    /// POSIX path relative to the root.
    pub rel: String,
    pub name: String,
    pub top: bool,
    pub dir: bool,
    pub size: u64,
}

/// Every entry below the root, as `Path.rglob("*")` lists it. Any symlink or
/// special file anywhere is declined: the reference follows symlinks and
/// treats special files by type, and this engine reproduces neither.
pub fn walk(root: &OwnedFd) -> R<Vec<Entry>> {
    let mut out = Vec::new();
    let mut pending = vec![String::new()];
    while let Some(prefix) = pending.pop() {
        let dir = if prefix.is_empty() {
            rustix::io::dup(root)?
        } else {
            open_beneath(root, &prefix, OFlags::DIRECTORY)?
        };
        for name in names(&dir)? {
            let st = lstat_at(&dir, &name)?;
            let rel = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            let is_dir = match kind(&st) {
                FileType::Directory => true,
                FileType::RegularFile => false,
                _ => return decline(format!("{rel}: not a regular file or directory")),
            };
            if is_dir {
                pending.push(rel.clone());
            }
            out.push(Entry {
                rel,
                name,
                top: prefix.is_empty(),
                dir: is_dir,
                size: st.st_size as u64,
            });
        }
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    Ok(out)
}

/// Open one regular file beneath the root.
pub fn open_regular(root: impl AsFd, rel: &str) -> R<(File, Stat)> {
    let fd = open_beneath(root, rel, OFlags::empty())?;
    let st = rustix::fs::fstat(&fd)?;
    if kind(&st) != FileType::RegularFile {
        return decline(format!("{rel}: not a regular file"));
    }
    Ok((File::from(fd), st))
}

fn unchanged(file: &File, before: &Stat, rel: &str) -> R<()> {
    if content_stat(&rustix::fs::fstat(file)?) == content_stat(before) {
        Ok(())
    } else {
        decline(format!("{rel}: changed while read"))
    }
}

/// The whole file: its size and SHA-256 from one descriptor.
pub fn hash_file(root: impl AsFd, rel: &str) -> R<(u64, String)> {
    let (mut file, st) = open_regular(root, rel)?;
    let mut digest = Context::new(&SHA256);
    let mut buffer = vec![0u8; CHUNK];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
        total += n as u64;
    }
    unchanged(&file, &st, rel)?;
    if total != st.st_size as u64 {
        return decline(format!("{rel}: size differs from bytes read"));
    }
    Ok((total, hex(digest.finish().as_ref())))
}

/// The whole file's bytes, for the small JSON documents an identity parses.
pub fn read_file(root: impl AsFd, rel: &str) -> R<Vec<u8>> {
    let (mut file, st) = open_regular(root, rel)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    unchanged(&file, &st, rel)?;
    Ok(bytes)
}

pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| {
            [
                DIGITS[(b >> 4) as usize] as char,
                DIGITS[(b & 15) as usize] as char,
            ]
        })
        .collect()
}

/// Worker threads for `items` jobs: the request's budget, capped at the CPUs
/// this process may run on (`sched_getaffinity`, so a Flux allocation holds).
pub fn workers(threads: usize, items: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    threads.min(cpus).min(items).max(1)
}

/// Map `f` over `items` on at most `threads` scoped workers, largest first,
/// returning results in input order. The first declined item wins.
pub fn par_map<T: Sync, U: Send>(
    items: &[T],
    weight: impl Fn(&T) -> u64,
    threads: usize,
    f: impl Fn(&T) -> R<U> + Sync,
) -> R<Vec<U>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(weight(&items[i])));
    let next = AtomicUsize::new(0);
    let slots: Mutex<Vec<Option<R<U>>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..workers(threads, items.len()) {
            scope.spawn(|| {
                let mut busy = 0.0;
                while let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let item = std::time::Instant::now();
                    let result = f(&items[index]);
                    busy += item.elapsed().as_secs_f64();
                    if let Ok(mut slots) = slots.lock() {
                        slots[index] = Some(result);
                    }
                }
                note("worker_busy_s", busy);
            });
        }
    });
    note("parallel_wall_s", started.elapsed().as_secs_f64());
    let slots = slots
        .into_inner()
        .map_err(|_| Decline("worker poisoned".into()))?;
    slots
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| decline("worker lost an item")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_never_exceed_the_affinity() {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        assert_eq!(workers(256, 10_000), cpus);
        assert_eq!(workers(256, 1), 1);
        assert_eq!(workers(1, 0), 1);
    }

    #[test]
    fn root_walk_declines_symlinked_roots_and_parents() {
        let base = std::env::temp_dir().join(format!("pq-shipcard-rs-{}", std::process::id()));
        let real = base.join("real");
        std::fs::create_dir_all(real.join("inner")).expect("mkdir");
        std::os::unix::fs::symlink(&real, base.join("link")).expect("symlink");
        let path = |p: std::path::PathBuf| p.to_str().expect("utf-8").to_owned();
        assert!(open_root(&path(real.join("inner"))).is_ok());
        for bad in [
            base.join("link"),
            base.join("link/"),
            base.join("link/inner"),
            real.join("inner/.."),
        ] {
            assert!(open_root(&path(bad.clone())).is_err(), "{bad:?}");
        }
        assert!(open_root(&(path(base.join("link")) + "/")).is_err());
        assert!(open_root(&(path(real.join("inner")) + "/")).is_err());
        let (_, opened) = open_root(&path(real.join("inner"))).expect("open");
        assert!(require_same_root(&path(real.join("inner")), &opened).is_ok());
        std::fs::rename(real.join("inner"), real.join("moved")).expect("rename");
        std::fs::create_dir(real.join("inner")).expect("mkdir");
        assert!(require_same_root(&path(real.join("inner")), &opened).is_err());
        std::fs::remove_dir_all(&base).expect("cleanup");
    }
}
