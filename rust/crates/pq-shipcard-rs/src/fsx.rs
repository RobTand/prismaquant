//! Descriptor-relative file access that never follows a symlink.
//!
//! Every open resolves beneath the artifact root with `RESOLVE_NO_SYMLINKS`,
//! carries `O_NOFOLLOW | O_NONBLOCK` (a FIFO cannot block the open) and is
//! accepted only when `fstat` reports a regular file. Sizes and digests come
//! from the same descriptor, and a file whose stat moves while it is read is
//! declined, so no name is resolved twice for one claim.

use rustix::fs::{AtFlags, FileType, Mode, OFlags, ResolveFlags, Stat};
use sha2::{Digest, Sha256};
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

/// Open the artifact root itself: a real directory, never a symlink.
pub fn open_root(path: &str) -> R<(OwnedFd, Stat)> {
    let before = rustix::fs::lstat(path)?;
    if kind(&before) != FileType::Directory {
        return decline("artifact root is not a real directory");
    }
    let fd = rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )?;
    let opened = rustix::fs::fstat(&fd)?;
    if content_stat(&opened) != content_stat(&before) {
        return decline("artifact root changed while opening");
    }
    Ok((fd, opened))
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
    let mut digest = Sha256::new();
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
    Ok((total, hex(&digest.finalize())))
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
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, items.len().max(1)) {
            scope.spawn(|| {
                loop {
                    let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let result = f(&items[index]);
                    if let Ok(mut slots) = slots.lock() {
                        slots[index] = Some(result);
                    }
                }
            });
        }
    });
    let slots = slots
        .into_inner()
        .map_err(|_| Decline("worker poisoned".into()))?;
    slots
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| decline("worker lost an item")))
        .collect()
}
