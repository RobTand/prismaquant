use std::cell::Cell;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use rustix::fd::{AsFd, OwnedFd};
use rustix::fs::{self, AtFlags, CWD, FileType, Mode, OFlags, ResolveFlags};
use rustix::io::Errno;

const DIR: OFlags = OFlags::PATH.union(OFlags::DIRECTORY).union(OFlags::CLOEXEC);
const INSIDE: ResolveFlags = ResolveFlags::BENEATH.union(ResolveFlags::NO_SYMLINKS);

pub struct Checkout<'a> {
    pub path: &'a Path,
    fd: OwnedFd,
}

impl<'a> Checkout<'a> {
    pub fn open(path: &'a Path) -> Result<Self> {
        let fd = fs::openat2(CWD, path, DIR, Mode::empty(), ResolveFlags::NO_SYMLINKS)
            .with_context(|| format!("open checkout {}", path.display()))?;
        Ok(Self { path, fd })
    }

    pub fn is_file(&self, path: &str) -> Result<bool> {
        let fd = match fs::openat2(
            &self.fd,
            path,
            OFlags::PATH | OFlags::CLOEXEC,
            Mode::empty(),
            INSIDE,
        ) {
            Ok(fd) => fd,
            Err(Errno::NOENT | Errno::NOTDIR | Errno::LOOP) => return Ok(false),
            Err(error) => {
                return Err(error).with_context(|| format!("inspect tracked path {path}"));
            }
        };
        let stat = fs::fstat(fd).with_context(|| format!("stat tracked path {path}"))?;
        Ok(FileType::from_raw_mode(stat.st_mode) == FileType::RegularFile)
    }

    pub fn file(&self, path: &str) -> Result<File> {
        regular(&self.fd, Path::new(path)).with_context(|| format!("read {path}"))
    }

    pub fn optional(&self, path: &str) -> Result<Option<String>> {
        match regular(&self.fd, Path::new(path)) {
            Ok(file) => Ok(Some(text(file)?)),
            Err(error) if error.downcast_ref::<Errno>() == Some(&Errno::NOENT) => Ok(None),
            Err(error) => Err(error).with_context(|| format!("read {path}")),
        }
    }

    pub fn output(&self, path: &str) -> Result<Output> {
        let (parent, name) = destination(Path::new(path))?;
        let dir = fs::openat2(&self.fd, parent, DIR, Mode::empty(), INSIDE)
            .with_context(|| format!("open output directory for {path}"))?;
        Ok(Output { dir, name })
    }
}

fn regular(dir: impl AsFd, path: &Path) -> Result<File> {
    let fd = fs::openat2(
        dir,
        path,
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
        INSIDE,
    )?;
    ensure!(
        FileType::from_raw_mode(fs::fstat(&fd)?.st_mode) == FileType::RegularFile,
        "expected a regular file at {}",
        path.display()
    );
    Ok(fd.into())
}

pub fn text(mut file: impl Read) -> Result<String> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(decode(&bytes))
}

pub fn decode(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text.into_owned()
    }
}

fn destination(path: &Path) -> Result<(&Path, OsString)> {
    Ok((
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
        path.file_name()
            .context("output path must name a file")?
            .to_owned(),
    ))
}

pub fn write_path(path: &Path, bytes: &[u8]) -> Result<()> {
    let (parent, name) = destination(path)?;
    let dir = fs::openat2(CWD, parent, DIR, Mode::empty(), ResolveFlags::NO_SYMLINKS)
        .with_context(|| format!("open output directory for {}", path.display()))?;
    let output = Output { dir, name };
    let mode = output.mode()?;
    output.stage(bytes, mode)?.publish()
}

pub struct Output {
    dir: OwnedFd,
    name: OsString,
}

impl Output {
    pub fn mode(&self) -> Result<Option<Mode>> {
        match fs::statat(&self.dir, &self.name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) if FileType::from_raw_mode(stat.st_mode) == FileType::RegularFile => {
                Ok(Some(Mode::from_raw_mode(stat.st_mode)))
            }
            Ok(_) => bail!(
                "refusing non-regular output {}",
                self.name.to_string_lossy()
            ),
            Err(Errno::NOENT) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub fn matches(&self, payload: &[u8]) -> Result<bool> {
        equivalent(regular(&self.dir, Path::new(&self.name))?, payload)
    }

    pub fn backup(&self, mode: Option<Mode>) -> Result<Option<Staged<'_>>> {
        let Some(mode) = mode else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        regular(&self.dir, Path::new(&self.name))?.read_to_end(&mut bytes)?;
        self.stage(&bytes, Some(mode)).map(Some)
    }

    pub fn stage(&self, payload: &[u8], mode: Option<Mode>) -> Result<Staged<'_>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        for _ in 0..32 {
            let name = format!(
                ".pq-graph-{pid}-{:x}.tmp",
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            let fd = match fs::openat(
                &self.dir,
                name.as_str(),
                OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC,
                Mode::RUSR | Mode::WUSR | Mode::RGRP | Mode::ROTH,
            ) {
                Ok(fd) => fd,
                Err(Errno::EXIST) => continue,
                Err(error) => return Err(error.into()),
            };
            let stat = match fs::fstat(&fd) {
                Ok(stat) => stat,
                Err(error) => {
                    let _ = fs::unlinkat(&self.dir, name.as_str(), AtFlags::empty());
                    return Err(error.into());
                }
            };
            let staged = Staged {
                output: self,
                name,
                stat,
                retain: Cell::new(false),
            };
            if let Some(mode) = mode {
                fs::fchmod(&fd, mode)?;
            }
            let mut file = File::from(fd);
            file.write_all(payload)?;
            file.rewind()?;
            ensure!(equivalent(&mut file, payload)?, "staged bytes differ");
            file.sync_all()?;
            return Ok(staged);
        }
        bail!("cannot allocate a temporary output name")
    }
}

fn equivalent(file: impl Read, payload: &[u8]) -> Result<bool> {
    let mut actual = Vec::new();
    file.take(payload.len() as u64 + 1)
        .read_to_end(&mut actual)?;
    Ok(actual == payload)
}

pub struct Staged<'a> {
    output: &'a Output,
    name: String,
    stat: fs::Stat,
    retain: Cell<bool>,
}

impl Staged<'_> {
    pub fn publish(&self) -> Result<()> {
        self.output.mode()?;
        fs::renameat(
            &self.output.dir,
            OsStr::new(&self.name),
            &self.output.dir,
            &self.output.name,
        )?;
        Ok(())
    }

    pub fn rollback(&self, original: Option<&Staged<'_>>, published: &[u8]) -> Result<()> {
        let output = self.output;
        let restore = || -> Result<()> {
            let file = match regular(&output.dir, Path::new(&output.name)) {
                Err(error)
                    if original.is_none()
                        && error.downcast_ref::<Errno>() == Some(&Errno::NOENT) =>
                {
                    return Ok(());
                }
                result => result?,
            };
            let before = fs::fstat(&file)?;
            ensure!(
                (before.st_dev, before.st_ino) == (self.stat.st_dev, self.stat.st_ino)
                    && equivalent(file, published)?,
                "destination changed after publication"
            );
            let current = fs::statat(&output.dir, &output.name, AtFlags::SYMLINK_NOFOLLOW)?;
            ensure!(
                (
                    current.st_dev,
                    current.st_ino,
                    current.st_ctime,
                    current.st_ctime_nsec
                ) == (
                    before.st_dev,
                    before.st_ino,
                    before.st_ctime,
                    before.st_ctime_nsec
                ),
                "destination changed during rollback verification"
            );
            if let Some(backup) = original {
                backup.publish()?;
            } else {
                fs::unlinkat(&output.dir, &output.name, AtFlags::empty())?;
            }
            Ok(())
        };
        restore().map_err(|error| {
            if let Some(backup) = original {
                backup.retain.set(true);
                return error.context(format!("backup retained as {}", backup.name));
            }
            error
        })
    }
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        if !self.retain.get() {
            let _ = fs::unlinkat(&self.output.dir, self.name.as_str(), AtFlags::empty());
        }
    }
}
