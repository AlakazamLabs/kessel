//! A purge in progress (record kind `0x09`): the live store's record of a purge that has started
//! and not finished, so a load after a crash hides what it erases and the purge can resume. Only a
//! store whose history archive has started holds one; which store may hold it is the store's rule
//! (`MPCE-E577`), not the codec's.
//!
//! Body: `version u8 (= 1), target_purge_epoch varint, part_index varint, flags u8,
//! target_count varint, (root lp(utf8), run_count varint, (agent varint, start_seq varint,
//! len varint)*)*, branch_count varint, branch_id bytes[16]*`, then the record's chained MAC.
//! Flag `0x01` marks a purge's last part; the other flag bits are 0. The record holds no text,
//! no digest and no author beyond an agent id: a root name is an identity, never content.
//!
//! The codec checks one record: the version, the flags, the epoch and the part's bound, at least
//! one target or branch, roots and runs and branches strictly ascending and runs disjoint. How the
//! parts of one purge follow each other, and which epoch comes next, is the store's to check.

use crate::codec::body::{event_id, js_run, write_id};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::id::IdRun;
use crate::codec::{DecodeRefusal, Limits};

#[cfg(feature = "unstable-history-archive")]
const PURGE_PENDING_VERSION: u8 = 1;
#[cfg(feature = "unstable-history-archive")]
const FINAL_PART: u8 = 0x01;

/// The most parts one purge's record of progress takes.
pub const MAX_PURGE_PENDING_PARTS: u64 = 256;

/// The bytes of a conflict branch's id.
const BRANCH_ID_BYTES: usize = 16;

/// The least bytes one target takes: a one-byte root name and its length, a run count, one run of
/// three one-byte numbers.
const MIN_TARGET_BYTES: usize = 6;

/// The least bytes one run takes: three one-byte numbers.
const MIN_RUN_BYTES: usize = 3;

/// One part of a purge in progress.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PurgePendingBody {
    /// Which purge of this store it records, from 1.
    pub target_purge_epoch: u64,
    /// This part's place in the purge's parts, from 0, below [`MAX_PURGE_PENDING_PARTS`].
    pub part_index: u64,
    /// Whether this is the purge's last part.
    pub final_part: bool,
    /// The roots and the runs of events in each that the purge erases, roots strictly ascending.
    pub targets: Vec<PurgeTarget>,
    /// The conflict branches the purge erases, strictly ascending.
    pub branches: Vec<[u8; BRANCH_ID_BYTES]>,
}

/// One root a purge erases events of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PurgeTarget {
    /// The root's name: an identity, never content.
    pub root: String,
    /// The runs of events it erases: at least one, ascending, disjoint and not continuing each
    /// other.
    pub runs: Vec<IdRun>,
}

/// Write `p`'s body (the caller's: canonical). The record's MAC follows it.
pub(crate) fn write(w: &mut Writer, p: &PurgePendingBody) {
    w.u8(PURGE_PENDING_VERSION);
    w.varint(p.target_purge_epoch);
    w.varint(p.part_index);
    w.u8(if p.final_part { FINAL_PART } else { 0 });
    w.varint(p.targets.len() as u64);
    for t in &p.targets {
        w.lp(t.root.as_bytes());
        w.varint(t.runs.len() as u64);
        for run in &t.runs {
            write_id(w, &run.start);
            w.varint(run.len);
        }
    }
    w.varint(p.branches.len() as u64);
    for b in &p.branches {
        w.bytes(b);
    }
}

/// Read one part's body (up to its MAC). An unknown version or flag bit is `UnknownValue`
/// (`MPCE-E165`, the field named); any other form but the canonical one is `NonCanonical`.
pub(crate) fn read(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<PurgePendingBody, DecodeRefusal> {
    let vat = r.offset();
    if r.u8()? != PURGE_PENDING_VERSION {
        return Err(DecodeRefusal::UnknownValue {
            at: vat,
            field: "purge pending version",
        });
    }
    let target_purge_epoch = r.js_nonzero()?;
    let pat = r.offset();
    let part_index = r.varint()?;
    if part_index >= MAX_PURGE_PENDING_PARTS {
        return Err(DecodeRefusal::NonCanonical { at: pat });
    }
    let fat = r.offset();
    let flags = r.u8()?;
    if flags & !FINAL_PART != 0 {
        return Err(DecodeRefusal::UnknownValue {
            at: fat,
            field: "purge pending flag",
        });
    }
    let tat = r.offset();
    let n = r.count(MIN_TARGET_BYTES, u64::MAX, "bytes_remaining")?;
    let mut targets: Vec<PurgeTarget> = budget.vec(n)?;
    for _ in 0..n {
        let rat = r.offset();
        let root = r.string(limits.root_name_bytes, "root_name_bytes", budget)?;
        if targets
            .last()
            .is_some_and(|p| p.root.as_bytes() >= root.as_bytes())
        {
            return Err(DecodeRefusal::NonCanonical { at: rat });
        }
        let runs = read_runs(r, budget)?;
        targets.push(PurgeTarget { root, runs });
    }
    let m = r.count(BRANCH_ID_BYTES, u64::MAX, "bytes_remaining")?;
    let mut branches: Vec<[u8; BRANCH_ID_BYTES]> = budget.vec(m)?;
    for _ in 0..m {
        let iat = r.offset();
        let mut id = [0u8; BRANCH_ID_BYTES];
        id.copy_from_slice(r.bytes(BRANCH_ID_BYTES)?);
        if branches.last().is_some_and(|p| *p >= id) {
            return Err(DecodeRefusal::NonCanonical { at: iat });
        }
        branches.push(id);
    }
    if targets.is_empty() && branches.is_empty() {
        return Err(DecodeRefusal::NonCanonical { at: tat });
    }
    Ok(PurgePendingBody {
        target_purge_epoch,
        part_index,
        final_part: flags & FINAL_PART != 0,
        targets,
        branches,
    })
}

/// One target's runs: at least one, ascending, disjoint and not continuing the one before (one
/// run, one encoding).
fn read_runs(r: &mut Reader<'_>, budget: &mut Budget) -> Result<Vec<IdRun>, DecodeRefusal> {
    let cat = r.offset();
    let n = r.count(MIN_RUN_BYTES, u64::MAX, "bytes_remaining")?;
    if n == 0 {
        return Err(DecodeRefusal::NonCanonical { at: cat });
    }
    let mut runs: Vec<IdRun> = budget.vec(n)?;
    for _ in 0..n {
        let at = r.offset();
        let start = event_id(r)?;
        let lat = r.offset();
        let len = r.js_nonzero()?;
        js_run(start.seq.get(), len, lat)?;
        if let Some(p) = runs.last() {
            let ok = p.start.agent < start.agent
                || (p.start.agent == start.agent
                    && p.start
                        .seq
                        .checked_add(p.len)
                        .is_some_and(|end| end < start.seq));
            if !ok {
                return Err(DecodeRefusal::NonCanonical { at });
            }
        }
        runs.push(IdRun { start, len });
    }
    Ok(runs)
}
