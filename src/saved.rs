//! Prompt states on disk, so that a restarted server need not read an agent's
//! instructions and tools again (ADR 52).
//!
//! A file holds the state after exactly the tokens before the first user
//! message. Its name is a hash of those tokens and of what made the state, and
//! both are in the file too, so a file is used only where it fits.

use crate::model::{Model, State};
use crate::store::{Elem, Store};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Change it with the fields of [`State`] or their meaning.
const FORMAT: u32 = 1;
/// Files kept; the least recently used goes first.
const KEEP: usize = 4;
/// Shorter prompts are read again sooner than they are worth a file.
pub const MIN_TOKENS: usize = 256;

/// Writes or reads fields in order: one walk over a [`State`] does both, so
/// the two cannot differ.
pub(crate) struct Codec<'a> {
    io: Io<'a>,
    hash: u64,
}

enum Io<'a> {
    Save(&'a mut dyn Write),
    /// The source, and the bytes left in it: a damaged length must not
    /// allocate more than the file holds.
    Load(&'a mut dyn Read, u64),
}

fn mix(mut h: u64, bytes: &[u8]) -> u64 {
    let mut step = |w: u64| h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    let (words, tail) = bytes.as_chunks::<8>();
    words.iter().for_each(|w| step(u64::from_le_bytes(*w)));
    let mut last = [0; 8];
    last[..tail.len()].copy_from_slice(tail);
    step(u64::from_le_bytes(last));
    step(bytes.len() as u64);
    h
}

fn damaged() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "damaged state file")
}

fn as_bytes<T: Elem>(v: &[T]) -> &[u8] {
    // SAFETY: an `Elem` is plain data without padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

impl<'a> Codec<'a> {
    fn new(io: Io<'a>) -> Self {
        Self { io, hash: 0 }
    }

    /// `old` when saving; when loading, the values that were saved.
    fn slice<T: Elem>(&mut self, old: &[T]) -> io::Result<Option<Vec<T>>> {
        match &mut self.io {
            Io::Save(w) => {
                let bytes = as_bytes(old);
                w.write_all(&(old.len() as u64).to_le_bytes())?;
                w.write_all(bytes)?;
                self.hash = mix(self.hash, bytes);
                Ok(None)
            }
            Io::Load(r, left) => {
                let mut n = [0; 8];
                r.read_exact(&mut n)?;
                let n = u64::from_le_bytes(n);
                let size = n.checked_mul(size_of::<T>() as u64);
                *left = size
                    .and_then(|s| s.checked_add(8))
                    .and_then(|s| left.checked_sub(s))
                    .ok_or_else(damaged)?;
                let mut v = vec![T::default(); n as usize];
                // SAFETY: as in `as_bytes`, and any bytes are a valid `Elem`.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), size_of_val(&v[..]))
                };
                r.read_exact(bytes)?;
                self.hash = mix(self.hash, bytes);
                Ok(Some(v))
            }
        }
    }

    pub fn vec<T: Elem>(&mut self, v: &mut Vec<T>) -> io::Result<()> {
        if let Some(x) = self.slice(v)? {
            *v = x;
        }
        Ok(())
    }

    pub fn store<T: Elem>(&mut self, s: &mut Store<T>) -> io::Result<()> {
        if let Some(x) = self.slice(s)? {
            s.truncate(0);
            s.extend_from_slice(&x);
        }
        Ok(())
    }

    pub fn number(&mut self, n: &mut u32) -> io::Result<()> {
        if let Some(x) = self.slice(&[*n])? {
            *n = *x.first().ok_or_else(damaged)?;
        }
        Ok(())
    }

    pub fn rows<T: Elem>(&mut self, rows: &mut Vec<Vec<T>>) -> io::Result<()> {
        let mut n = rows.len() as u32;
        self.number(&mut n)?;
        if let Io::Load(_, left) = self.io {
            if n as u64 * 8 > left {
                return Err(damaged());
            }
            *rows = vec![vec![]; n as usize];
        }
        rows.iter_mut().try_for_each(|r| self.vec(r))
    }

    pub fn option<T: Elem>(&mut self, x: &mut Option<Vec<T>>) -> io::Result<()> {
        let mut rows: Vec<_> = x.take().into_iter().collect();
        self.rows(&mut rows)?;
        *x = rows.pop();
        Ok(())
    }

    /// The hash of all before it.
    fn seal(&mut self) -> io::Result<()> {
        let want = self.hash;
        let parts = [want as u32, (want >> 32) as u32];
        match self.slice(&parts)? {
            Some(x) if x != parts => Err(damaged()),
            _ => Ok(()),
        }
    }
}

/// The folder of state files, for one model as this process runs it.
pub struct SavedStates {
    dir: PathBuf,
    /// The folder of the states that `prime` made for this model.
    primed: PathBuf,
    /// What a state depends on besides its tokens.
    made_by: Vec<u32>,
}

impl SavedStates {
    pub fn new(dir: PathBuf, model: &Model) -> io::Result<Self> {
        let mut made_by = format!(
            "{FORMAT} {} {} {}",
            env!("CARGO_PKG_VERSION"),
            model.backend(),
            model.mtp
        );
        for p in &model.g.shards {
            let m = fs::metadata(p)?;
            let t = m.modified()?.duration_since(SystemTime::UNIX_EPOCH);
            let t = t.unwrap_or_default().as_nanos();
            made_by += &format!("\n{} {} {t}", fs::canonicalize(p)?.display(), m.len());
        }
        let name: String = model
            .name()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || "._-".contains(c) {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        Ok(Self {
            primed: dir
                .with_file_name("primed")
                .join(name.trim_start_matches('.')),
            dir,
            made_by: made_by.bytes().map(u32::from).collect(),
        })
    }

    pub fn primed(&self) -> &Path {
        &self.primed
    }

    fn path(&self, dir: &Path, ids: &[u32]) -> PathBuf {
        let h = mix(mix(0, as_bytes(&self.made_by)), as_bytes(ids));
        dir.join(format!("{h:016x}.state"))
    }

    fn walk(&self, c: &mut Codec, ids: &[u32], st: &mut State) -> io::Result<()> {
        let (mut made_by, mut of) = (self.made_by.clone(), ids.to_vec());
        c.vec(&mut made_by)?;
        c.vec(&mut of)?;
        if made_by != self.made_by || of != ids {
            return Err(damaged());
        }
        st.walk(c)?;
        c.seal()
    }

    /// The state after `ids`, if a sound file holds it.
    pub fn load(&self, model: &Model, ids: &[u32]) -> Option<State> {
        self.read(&self.dir, model, ids)
    }

    /// The same from what `prime` made.
    pub fn load_primed(&self, model: &Model, ids: &[u32]) -> Option<State> {
        self.read(&self.primed, model, ids)
    }

    fn read(&self, dir: &Path, model: &Model, ids: &[u32]) -> Option<State> {
        let path = self.path(dir, ids);
        let file = File::options().read(true).write(true).open(&path).ok()?;
        let read = || {
            let left = file.metadata()?.len();
            let mut st = model.new_state();
            let mut r = BufReader::new(&file);
            self.walk(&mut Codec::new(Io::Load(&mut r, left)), ids, &mut st)?;
            if st.pos != ids.len() {
                return Err(damaged());
            }
            Ok(st)
        };
        match read() {
            Ok(st) => {
                // The time of last use, for `prune`.
                let _ = file.set_modified(SystemTime::now());
                Some(st)
            }
            Err(e) => {
                eprintln!("warning: not using {}: {e}", path.display());
                None
            }
        }
    }

    /// Write the state after `ids`. The file appears whole or not at all; the
    /// seal finds one that a power cut left incomplete.
    pub fn save(&self, ids: &[u32], st: &mut State) -> io::Result<()> {
        self.write(&self.dir, ids, st)?;
        prune(&self.dir, KEEP)
    }

    /// Write one of the states that `prime` makes.
    pub fn save_primed(&self, ids: &[u32], st: &mut State) -> io::Result<()> {
        self.write(&self.primed, ids, st)
    }

    /// Delete the primed states that are not for one of `keep`.
    pub fn keep_primed(&self, keep: &[Vec<u32>]) -> io::Result<()> {
        let keep: Vec<_> = keep.iter().map(|k| self.path(&self.primed, k)).collect();
        fs::read_dir(&self.primed)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "state" || x == "tmp"))
            .filter(|p| !keep.contains(p))
            .try_for_each(fs::remove_file)
    }

    fn write(&self, dir: &Path, ids: &[u32], st: &mut State) -> io::Result<()> {
        private_dir(dir)?;
        let path = self.path(dir, ids);
        let tmp = path.with_extension("tmp");
        let written = private_file(&tmp).and_then(|f| {
            let mut w = BufWriter::new(f);
            self.walk(&mut Codec::new(Io::Save(&mut w)), ids, st)?;
            w.flush()
        });
        let done = written.and_then(|()| fs::rename(&tmp, &path));
        if done.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        done
    }
}

/// Delete all but the `keep` most recently used files.
fn prune(dir: &Path, keep: usize) -> io::Result<()> {
    let mut files: Vec<(SystemTime, PathBuf)> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "state" || x == "tmp"))
        .filter_map(|p| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    files.sort();
    let extra = files.len().saturating_sub(keep);
    files[..extra]
        .iter()
        .try_for_each(|(_, p)| fs::remove_file(p))
}

/// An agent's instructions can hold private text: only the user may read them.
/// On Windows the user's profile folder already sees to that.
fn private_dir(dir: &Path) -> io::Result<()> {
    let mut b = fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
    b.create(dir)
}

fn private_file(path: &Path) -> io::Result<File> {
    let mut o = File::options();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}
