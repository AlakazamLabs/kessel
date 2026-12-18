//! What a store keeps per record of its host's sequence, without its content. A long-lived
//! document's index is its memory between cuts, so nothing here is per-record except a checksum:
//! - `crcs`: each record's CRC-32C, in one persistent vector (about 5 B a record): how a record
//!   read back is matched to the one taken, **for every record, always**;
//! - `others`: the records that aren't log records (the header, a checkpoint, compaction markers),
//!   with their kinds;
//! - `inserts`: the text inserts of the log records not yet compacted (a purge's element index);
//!   none for a compacted one or a checkpoint (`Store::unindexed`: a purge reads those).
//!
//! A clone is O(1), every part being persistent. All of it is behind this type: `adopt_cut`
//! replaces a prefix through [`RecordTable::replace_prefix`] and knows nothing of the parts.

use std::mem::size_of;

use crate::codec::format::RecordIndex;
use crate::codec::id::{ApplyPos, Epoch};

use super::{Insert, Kept, KeptKind};
use crate::cmap::{ChunkMap, ChunkVec};

/// A run of log records: `n` of them from record `j`, from position `at`, each one up on both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LogRun {
    j: u64,
    at: u64,
    n: u64,
    /// Log records before this run.
    before: u64,
}

/// Planted bugs (set by the self-check only), each of which it must catch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TablePlant {
    /// A record's epoch read from the run after its own.
    WrongEpochRun,
    /// A log record's position read one too high.
    WrongLogPosition,
    /// A rewritten record's checksum not kept.
    KeepsOldCrc,
}

/// The record index (module docs).
#[derive(Clone, Debug, Default)]
pub(crate) struct RecordTable {
    crcs: ChunkVec<u32>,
    epoch0: Option<Epoch>,
    /// From record 1 on: the first record of each run and its epoch, ascending.
    epochs: ChunkVec<(u64, Epoch)>,
    others: ChunkVec<(u64, KeptKind)>,
    logs: ChunkVec<LogRun>,
    nlogs: u64,
    inserts: ChunkMap<u64, Vec<Insert>>,
    /// The insert vectors' capacities.
    inserts_heap: usize,
}

impl RecordTable {
    #[inline(always)]
    fn planted(&self, _: TablePlant) -> bool {
        false
    }

    /// Records held.
    pub(crate) fn len(&self) -> usize {
        self.crcs.len()
    }

    /// Whether it holds none.
    pub(crate) fn is_empty(&self) -> bool {
        self.crcs.is_empty()
    }

    /// Heap bytes, O(1): every part's nodes and the insert vectors.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.crcs.heap_bytes()
            + self.epochs.heap_bytes()
            + self.others.heap_bytes()
            + self.logs.heap_bytes()
            + self.inserts.heap_bytes()
            + self.inserts_heap
    }

    /// The heap by part: checksums, epochs and kinds, log positions, inserts.
    #[allow(dead_code)]
    pub(crate) fn heap_split(&self) -> [(usize, usize); 4] {
        [
            (self.crcs.heap_bytes(), self.crcs.len()),
            (
                self.epochs.heap_bytes() + self.others.heap_bytes(),
                self.epochs.len() + self.others.len(),
            ),
            (self.logs.heap_bytes(), self.nlogs as usize),
            (
                self.inserts.heap_bytes() + self.inserts_heap,
                self.inserts.len(),
            ),
        ]
    }

    /// Append a record's entry.
    pub(crate) fn push(&mut self, k: Kept) {
        let j = self.crcs.len() as u64;
        self.crcs.push(k.crc);
        match self.epoch0 {
            None => self.epoch0 = Some(k.epoch),
            Some(_) => {
                if self.epochs.last().is_none_or(|x| x.1 != k.epoch) {
                    self.epochs.push((j, k.epoch));
                }
            }
        }
        match k.kind {
            KeptKind::Log { at } => {
                let at = at.get();
                let go_on = self
                    .logs
                    .last()
                    .is_some_and(|r| r.j + r.n == j && r.at + r.n == at);
                if go_on {
                    let last = self.logs.len() - 1;
                    if let Some(r) = self.logs.get_mut(last) {
                        r.n += 1;
                    }
                } else {
                    self.logs.push(LogRun {
                        j,
                        at,
                        n: 1,
                        before: self.nlogs,
                    });
                }
                self.nlogs += 1;
            }
            kind => self.others.push((j, kind)),
        }
        if !k.inserts.is_empty() {
            self.inserts_heap += k.inserts.capacity() * size_of::<Insert>();
            self.inserts.insert(j, k.inserts);
        }
    }

    /// Record `j`'s stored checksum.
    pub(crate) fn crc(&self, j: usize) -> Option<u32> {
        self.crcs.get(j).copied()
    }

    /// A rewritten record's checksum.
    pub(crate) fn set_crc(&mut self, j: usize, crc: u32) {
        if self.planted(TablePlant::KeepsOldCrc) {
            return;
        }
        if let Some(x) = self.crcs.get_mut(j) {
            *x = crc;
        }
    }

    /// Record `j`'s epoch.
    pub(crate) fn epoch(&self, j: usize) -> Option<Epoch> {
        if j >= self.len() {
            return None;
        }
        if j == 0 {
            return self.epoch0;
        }
        let mut i = self.epochs.partition_point(|x| x.0 <= j as u64);
        if self.planted(TablePlant::WrongEpochRun) && i < self.epochs.len() {
            i += 1;
        }
        self.epochs.get(i.checked_sub(1)?).map(|x| x.1)
    }

    /// The last record's epoch.
    pub(crate) fn last_epoch(&self) -> Option<Epoch> {
        self.epoch(self.len().checked_sub(1)?)
    }

    /// Record `j`'s kind.
    pub(crate) fn kind(&self, j: usize) -> Option<KeptKind> {
        if j >= self.len() {
            return None;
        }
        let w = j as u64;
        if let Ok(i) = self.others.binary_search_by_key(&w, |x| x.0) {
            return self.others.get(i).map(|x| x.1);
        }
        let r = self
            .logs
            .get(self.logs.partition_point(|r| r.j <= w).checked_sub(1)?)?;
        let off = w - r.j;
        (off < r.n).then(|| KeptKind::Log {
            at: self.position(r.at + off),
        })
    }

    /// A forward walk over the kinds of records asked for in ascending order ([`KindWalk`]).
    pub(crate) fn kind_walk(&self) -> KindWalk<'_> {
        KindWalk {
            t: self,
            other: 0,
            log: 0,
            last: None,
        }
    }

    fn position(&self, at: u64) -> ApplyPos {
        ApplyPos::from_stored(if self.planted(TablePlant::WrongLogPosition) {
            at + 1
        } else {
            at
        })
    }

    /// Record `j`'s text inserts (empty: compacted, a checkpoint, or none).
    pub(crate) fn inserts(&self, j: usize) -> &[Insert] {
        self.inserts.get(&(j as u64)).map_or(&[], Vec::as_slice)
    }

    /// Every record with inserts, ascending, with them.
    pub(crate) fn all_inserts(&self) -> impl Iterator<Item = (usize, &[Insert])> + '_ {
        self.inserts
            .iter()
            .map(|(j, v)| (*j as usize, v.as_slice()))
    }

    /// Record `j`'s entry as a value.
    pub(crate) fn kept(&self, j: usize) -> Option<Kept> {
        Some(Kept {
            kind: self.kind(j)?,
            epoch: self.epoch(j)?,
            crc: self.crc(j)?,
            inserts: self.inserts(j).to_vec(),
        })
    }

    /// Every entry as a value (test support: the simulation's fingerprint, the self-check).
    #[allow(dead_code)]
    pub(crate) fn all(&self) -> Vec<Kept> {
        (0..self.len()).filter_map(|j| self.kept(j)).collect()
    }

    /// Log records held.
    pub(crate) fn log_count(&self) -> usize {
        self.nlogs as usize
    }

    /// Log records whose position is below `at`.
    pub(crate) fn logs_below(&self, at: u64) -> usize {
        let i = self.logs.partition_point(|r| r.at < at);
        let Some(r) = i.checked_sub(1).and_then(|p| self.logs.get(p)) else {
            return 0;
        };
        (r.before + (at - r.at).min(r.n)) as usize
    }

    /// The log records from the `from`-th on: `(record, position)`, in record order.
    pub(crate) fn logs_from(
        &self,
        from: usize,
    ) -> impl Iterator<Item = (RecordIndex, ApplyPos)> + '_ {
        let f = from as u64;
        let first = self.logs.partition_point(|r| r.before + r.n <= f);
        self.logs.iter_from(first).flat_map(move |r| {
            let skip = f.saturating_sub(r.before);
            (skip..r.n).map(move |k| (RecordIndex(r.j + k), self.position(r.at + k)))
        })
    }

    /// The log record that took position `at`.
    pub(crate) fn record_at(&self, at: u64) -> Option<RecordIndex> {
        let r = self
            .logs
            .get(self.logs.partition_point(|r| r.at <= at).checked_sub(1)?)?;
        let off = at - r.at;
        (off < r.n).then_some(RecordIndex(r.j + off))
    }

    /// Record `j`'s inserts dropped (its changes are compacted); `false` if it had none.
    pub(crate) fn drop_inserts(&mut self, j: usize) -> bool {
        match self.inserts.remove(&(j as u64)) {
            Some(v) => {
                self.inserts_heap -= v.capacity() * size_of::<Insert>();
                true
            }
            None => false,
        }
    }

    /// `adopt_cut`'s one call: the records before `n` replaced by `first` (the
    /// cut's own entries), the records from `n` on keeping their entries, renumbered after them.
    /// O(records kept). The replaced table comes back.
    #[allow(dead_code)]
    pub(crate) fn replace_prefix(&mut self, n: usize, first: Vec<Kept>) -> RecordTable {
        let keep: Vec<Kept> = (n..self.len()).filter_map(|j| self.kept(j)).collect();
        let mut out = RecordTable::default();
        for k in first.into_iter().chain(keep) {
            out.push(k);
        }
        // the replaced table goes back to the caller, which decides where it is dropped
        std::mem::replace(self, out)
    }
}

/// [`RecordTable::kind`] for records asked for in ascending order (a compaction marker's list),
/// as ONE forward walk over the table's kinds and log runs instead of two binary searches a
/// record. Each answer is `kind(j)`'s. A record asked for below the one before it (never in a
/// decoded marker, whose list is strictly ascending) is looked up as `kind` does, and the walk
/// goes on from where it was. A cursor that would move more than [`WALK_STEPS`] entries
/// moves by a binary search instead, so a sparse list costs no more than the lookups.
pub(crate) struct KindWalk<'a> {
    t: &'a RecordTable,
    /// The first entry of `others` not below the last record asked for.
    other: usize,
    /// The first log run not ending at or below the last record asked for.
    log: usize,
    last: Option<u64>,
}

/// Entries a [`KindWalk`] cursor steps over one by one before it searches.
const WALK_STEPS: usize = 8;

impl KindWalk<'_> {
    /// Record `j`'s kind: [`RecordTable::kind`]'s answer.
    pub(crate) fn kind(&mut self, j: usize) -> Option<KeptKind> {
        let t = self.t;
        let w = j as u64;
        if self.last.is_some_and(|l| w < l) {
            return t.kind(j);
        }
        self.last = Some(w);
        if j >= t.len() {
            return None;
        }
        self.other = forward(&t.others, self.other, |x| x.0 < w);
        if let Some(x) = t.others.get(self.other).filter(|x| x.0 == w) {
            return Some(x.1);
        }
        self.log = forward(&t.logs, self.log, |r| r.j + r.n <= w);
        let r = t.logs.get(self.log)?;
        (r.j <= w).then(|| KeptKind::Log {
            at: t.position(r.at + (w - r.j)),
        })
    }
}

/// The first index from `from` on whose entry fails `below` (`below` holds for a prefix of `v`):
/// stepped over one by one up to [`WALK_STEPS`] entries, else a binary search.
fn forward<T>(v: &ChunkVec<T>, from: usize, below: impl Fn(&T) -> bool) -> usize {
    let mut i = from;
    for _ in 0..WALK_STEPS {
        match v.get(i) {
            Some(x) if below(x) => i += 1,
            _ => return i,
        }
    }
    v.partition_point(below).max(i)
}
