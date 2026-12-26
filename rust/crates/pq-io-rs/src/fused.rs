//! Positional reads and single-pass hashing of reads and copies.
#![forbid(unsafe_code)]

use crate::Fault;
use rayon::prelude::*;
use ring::digest::{Context, SHA256};
use rustix::fd::BorrowedFd;
use rustix::io::{Errno, pread, write};

/// The read size of every loop here; it changes how bytes move, never a digest.
pub const CHUNK: usize = 8 << 20;

/// A SHA-256 digest.
pub type Sha = [u8; 32];

fn finish(hasher: Context) -> Sha {
    let mut sha = Sha::default();
    sha.copy_from_slice(hasher.finish().as_ref());
    sha
}

/// Fill `buf` from `offset` until it is full or the file ends; the bytes read.
pub fn pread_full(fd: BorrowedFd<'_>, buf: &mut [u8], offset: u64) -> Result<usize, Fault> {
    offset.checked_add(buf.len() as u64).ok_or(Fault::Args)?;
    let mut done = 0;
    while let Some(rest) = buf.get_mut(done..).filter(|rest| !rest.is_empty()) {
        let at = offset.checked_add(done as u64).ok_or(Fault::Args)?;
        match pread(fd, rest, at) {
            Ok(0) => break,
            Ok(got) => done += got,
            Err(Errno::INTR) => {}
            Err(errno) => return Err(errno.into()),
        }
    }
    Ok(done)
}

fn io_pool(workers: usize) -> Result<rayon::ThreadPool, Fault> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers.max(1))
        .thread_name(|i| format!("pq-io-rs-{i}"))
        .build()
        .map_err(|_| Fault::Args)
}

pub(crate) struct Read<'a> {
    pub fd: BorrowedFd<'a>,
    pub offset: u64,
    pub dst: &'a mut [u8],
}

impl Read<'_> {
    fn run(&mut self) -> Result<(), Fault> {
        if pread_full(self.fd, self.dst, self.offset)? != self.dst.len() {
            return Err(Fault::Truncated);
        }
        Ok(())
    }
}

/// Keep results in request order. No worker pool survives the call or crosses a fork.
pub(crate) fn pread_batch(
    reads: &mut [Read<'_>],
    workers: usize,
) -> Result<Vec<Result<(), Fault>>, Fault> {
    let workers = workers.min(reads.len()).min(64);
    if workers <= 1 {
        return Ok(reads.iter_mut().map(Read::run).collect());
    }
    Ok(io_pool(workers)?.install(|| reads.par_iter_mut().map(Read::run).collect()))
}

/// Write all of `buf` at the descriptor's current position.
pub fn write_all(fd: BorrowedFd<'_>, buf: &[u8]) -> Result<(), Fault> {
    let mut done = 0;
    while let Some(rest) = buf.get(done..).filter(|rest| !rest.is_empty()) {
        match write(fd, rest) {
            Ok(0) => return Err(Fault::ShortWrite),
            Ok(moved) => done += moved,
            Err(Errno::INTR) => {}
            Err(errno) => return Err(errno.into()),
        }
    }
    Ok(())
}

fn require_eof(fd: BorrowedFd<'_>, at: u64) -> Result<(), Fault> {
    let mut probe = [0u8; 1];
    match pread_full(fd, &mut probe, at)? {
        0 => Ok(()),
        _ => Err(Fault::Longer),
    }
}

/// Read `[offset, offset + dst.len())` into `dst` and hash it on the same pass.
///
/// With `eof`, the file must end exactly there ([`Fault::Longer`] otherwise).
pub fn read_hash_into(
    fd: BorrowedFd<'_>,
    offset: u64,
    dst: &mut [u8],
    eof: bool,
) -> Result<Sha, Fault> {
    let mut hasher = Context::new(&SHA256);
    offset.checked_add(dst.len() as u64).ok_or(Fault::Args)?;
    let mut at = offset;
    for part in dst.chunks_mut(CHUNK) {
        if pread_full(fd, part, at)? != part.len() {
            return Err(Fault::Truncated);
        }
        hasher.update(part);
        at = at.checked_add(part.len() as u64).ok_or(Fault::Args)?;
    }
    if eof {
        require_eof(fd, at)?;
    }
    Ok(finish(hasher))
}

/// Hash `len` bytes from `offset` through a scratch buffer of at most [`CHUNK`].
pub fn hash_range(fd: BorrowedFd<'_>, offset: u64, len: u64, eof: bool) -> Result<Sha, Fault> {
    let mut hasher = Context::new(&SHA256);
    let end = copy_into(fd, None, offset, len, &mut hasher, &mut Vec::new())?;
    if eof {
        require_eof(fd, end)?;
    }
    Ok(finish(hasher))
}

/// Stream `len` bytes from `src` at `offset` to `dst`'s position (if any), hashing them.
fn copy_into(
    src: BorrowedFd<'_>,
    dst: Option<BorrowedFd<'_>>,
    offset: u64,
    len: u64,
    hasher: &mut Context,
    buf: &mut Vec<u8>,
) -> Result<u64, Fault> {
    let end = offset.checked_add(len).ok_or(Fault::Args)?;
    let chunk = len.min(CHUNK as u64) as usize;
    if chunk > buf.len() {
        buf.resize(chunk, 0);
    }
    let mut done = 0u64;
    while done < len {
        let want = usize::try_from(len - done).map_or(buf.len(), |rest| rest.min(buf.len()));
        let part = buf.get_mut(..want).ok_or(Fault::Args)?;
        let at = offset.checked_add(done).ok_or(Fault::Args)?;
        if pread_full(src, part, at)? != want {
            return Err(Fault::Truncated);
        }
        if let Some(dst) = dst {
            write_all(dst, part)?;
        }
        hasher.update(part);
        done += want as u64;
    }
    Ok(end)
}

/// Copy `len` bytes of `src` from `offset` to `dst`'s position; the SHA-256 of the bytes written.
pub fn copy_hash(
    src: BorrowedFd<'_>,
    dst: BorrowedFd<'_>,
    offset: u64,
    len: u64,
) -> Result<Sha, Fault> {
    let mut hasher = Context::new(&SHA256);
    copy_into(src, Some(dst), offset, len, &mut hasher, &mut Vec::new())?;
    Ok(finish(hasher))
}

/// One source span `[begin, end)` of a descriptor.
#[derive(Clone, Copy)]
pub struct Span<'a> {
    pub fd: BorrowedFd<'a>,
    pub begin: u64,
    pub end: u64,
}

/// Write `head`, then every span in order, to `dst`'s position.
///
/// Returns the SHA-256 of everything written and the byte count: for a new
/// file, the digest and size of the whole file, with no second read.
pub fn write_concat(
    dst: BorrowedFd<'_>,
    head: &[u8],
    spans: &[Span<'_>],
) -> Result<(Sha, u64), Fault> {
    let (total, longest) = spans
        .iter()
        .try_fold((head.len() as u64, 0u64), |(sum, longest), span| {
            let len = span.end.checked_sub(span.begin)?;
            Some((sum.checked_add(len)?, longest.max(len)))
        })
        .ok_or(Fault::Args)?;
    let mut buf = Vec::with_capacity(longest.min(CHUNK as u64) as usize);
    let mut hasher = Context::new(&SHA256);
    write_all(dst, head)?;
    hasher.update(head);
    for span in spans {
        copy_into(
            span.fd,
            Some(dst),
            span.begin,
            span.end - span.begin,
            &mut hasher,
            &mut buf,
        )?;
    }
    Ok((finish(hasher), total))
}

/// Hash each `(fd, len)` whole-file entry on a pool of exactly `workers` threads.
///
/// Results come back in input order; each file must hold exactly `len` bytes.
pub fn hash_many(
    files: &[(BorrowedFd<'_>, u64)],
    workers: usize,
) -> Result<Vec<Result<Sha, Fault>>, Fault> {
    Ok(io_pool(workers)?.install(|| {
        files
            .par_iter()
            .map(|&(fd, len)| hash_range(fd, 0, len, true))
            .collect()
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::os::fd::AsFd;

    fn scratch(name: &str, bytes: &[u8]) -> File {
        let path = std::env::temp_dir().join(format!("pq-io-rs-{}-{name}", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.write_all(bytes).unwrap();
        std::fs::remove_file(&path).unwrap();
        file
    }

    fn sha(bytes: &[u8]) -> Sha {
        let mut hasher = Context::new(&SHA256);
        hasher.update(bytes);
        finish(hasher)
    }

    #[test]
    fn batch_keeps_scattered_bytes_and_faults_in_request_order() {
        let a = scratch("batch-a", b"abcdefgh");
        let b = scratch("batch-b", b"01234567");
        assert!(pread_batch(&mut [], 3).unwrap().is_empty());
        let mut single = [0; 2];
        let mut one = [Read {
            fd: a.as_fd(),
            offset: 4,
            dst: &mut single,
        }];
        assert_eq!(pread_batch(&mut one, 64).unwrap(), [Ok(())]);
        assert_eq!(&single, b"ef");
        for workers in [0, 1, 3, usize::MAX] {
            let mut out = [0; 6];
            let (left, right) = out.split_at_mut(3);
            let mut short = [0; 2];
            let mut reads = [
                Read {
                    fd: b.as_fd(),
                    offset: 5,
                    dst: right,
                },
                Read {
                    fd: a.as_fd(),
                    offset: 7,
                    dst: &mut short,
                },
                Read {
                    fd: b.as_fd(),
                    offset: u64::MAX,
                    dst: &mut [],
                },
                Read {
                    fd: a.as_fd(),
                    offset: 2,
                    dst: left,
                },
            ];
            assert_eq!(
                pread_batch(&mut reads, workers).unwrap(),
                [Ok(()), Err(Fault::Truncated), Ok(()), Ok(())]
            );
            assert_eq!(&out, b"cde567");
            assert_eq!(&short, b"h\0");
        }
    }

    #[test]
    fn sha256_matches_the_fips_vectors() {
        let hex = |d: Sha| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(
            hex(sha(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(sha(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut split = Context::new(&SHA256);
        split.update(b"ab");
        split.update(b"");
        split.update(b"c");
        assert_eq!(finish(split), sha(b"abc"));
    }

    #[test]
    fn read_hash_into_matches_and_fences_length() {
        let data: Vec<u8> = (0..(CHUNK + 4097)).map(|i| (i * 31 % 251) as u8).collect();
        let file = scratch("read", &data);
        let mut dst = vec![0u8; data.len()];
        assert_eq!(
            read_hash_into(file.as_fd(), 0, &mut dst, true).unwrap(),
            sha(&data)
        );
        assert_eq!(dst, data);
        let mut short = vec![0u8; data.len() - 1];
        assert_eq!(
            read_hash_into(file.as_fd(), 0, &mut short, true),
            Err(Fault::Longer)
        );
        let mut long = vec![0u8; data.len() + 1];
        assert_eq!(
            read_hash_into(file.as_fd(), 0, &mut long, false),
            Err(Fault::Truncated)
        );
        assert_eq!(
            hash_range(file.as_fd(), 5, 100, false).unwrap(),
            sha(&data[5..105])
        );
        assert_eq!(hash_range(file.as_fd(), 0, 0, false).unwrap(), sha(b""));
    }

    #[test]
    fn copy_and_concat_hash_what_they_write() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i % 253) as u8).collect();
        let src = scratch("src", &data);
        let dst = scratch("dst", b"");
        assert_eq!(
            copy_hash(src.as_fd(), dst.as_fd(), 10, 5000).unwrap(),
            sha(&data[10..5010])
        );
        let spans = [
            Span {
                fd: src.as_fd(),
                begin: 7,
                end: 9,
            },
            Span {
                fd: src.as_fd(),
                begin: 0,
                end: 0,
            },
            Span {
                fd: src.as_fd(),
                begin: 50_000,
                end: 100_000,
            },
        ];
        let (digest, total) = write_concat(dst.as_fd(), b"HEAD", &spans).unwrap();
        let mut expected = data[10..5010].to_vec();
        let tail = [b"HEAD".as_slice(), &data[7..9], &data[50_000..]].concat();
        assert_eq!(digest, sha(&tail));
        assert_eq!(total, tail.len() as u64);
        expected.extend(&tail);
        let mut back = vec![0u8; expected.len()];
        assert_eq!(
            pread_full(dst.as_fd(), &mut back, 0).unwrap(),
            expected.len()
        );
        assert_eq!(back, expected);
        let bad = [Span {
            fd: src.as_fd(),
            begin: 99_999,
            end: 100_001,
        }];
        assert_eq!(write_concat(dst.as_fd(), b"", &bad), Err(Fault::Truncated));
        let reversed = [Span {
            fd: src.as_fd(),
            begin: 2,
            end: 1,
        }];
        assert_eq!(write_concat(dst.as_fd(), b"", &reversed), Err(Fault::Args));
    }

    #[test]
    fn hash_many_keeps_input_order_and_per_file_faults() {
        let files: Vec<(File, Vec<u8>)> = (0..9u8)
            .map(|i| {
                let bytes = vec![i; usize::from(i) * 1000 + 1];
                (scratch(&format!("many{i}"), &bytes), bytes)
            })
            .collect();
        let mut jobs: Vec<(BorrowedFd<'_>, u64)> = files
            .iter()
            .map(|(f, b)| (f.as_fd(), b.len() as u64))
            .collect();
        if let Some(job) = jobs.get_mut(3) {
            job.1 -= 1;
        }
        let out = hash_many(&jobs, 4).unwrap();
        for (i, ((_, bytes), result)) in files.iter().zip(&out).enumerate() {
            if i == 3 {
                assert_eq!(*result, Err(Fault::Longer));
            } else {
                assert_eq!(*result, Ok(sha(bytes)));
            }
        }
    }

    #[test]
    fn concat_preserves_order_and_rejects_wrap_before_writing() {
        let src = scratch("many-spans", b"abcdefg");
        let dst = scratch("joined", b"");
        let fd = src.as_fd();
        let out = dst.as_fd();
        assert_eq!(copy_hash(fd, out, u64::MAX, 2), Err(Fault::Args));
        assert_eq!(
            read_hash_into(fd, u64::MAX, &mut [0; 1], false),
            Err(Fault::Args)
        );
        assert_eq!(hash_range(fd, 1, u64::MAX, false), Err(Fault::Args));
        let huge = Span {
            fd,
            begin: 0,
            end: u64::MAX,
        };
        assert_eq!(write_concat(out, b"!", &[huge]), Err(Fault::Args));
        assert_eq!(dst.metadata().unwrap().len(), 0);
        let spans = [
            Span {
                fd,
                begin: 4,
                end: 6,
            },
            Span {
                fd,
                begin: 3,
                end: 3,
            },
            Span {
                fd,
                begin: 0,
                end: 3,
            },
        ]
        .repeat(2000);
        let expected = [b"head".as_slice(), &b"efabc".repeat(2000)].concat();
        assert_eq!(
            write_concat(out, b"head", &spans),
            Ok((sha(&expected), 10004))
        );
        let mut bytes = vec![0; 10004];
        assert_eq!(pread_full(out, &mut bytes, 0), Ok(10004));
        assert_eq!(bytes, expected);
    }
}
