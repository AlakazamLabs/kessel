//! The purge's rewrite of the history archive's `0x01` segments: the targets' content leaves
//! every archived record that held it.
//!
//! An archived record's MAC names no other record, so only the records that held the content
//! are rewritten, one at a time: each inner record by the live store's own rewriter
//! ([`crate::store::purge`]) and sealed again in its generation's link chain, and any compaction
//! marker of that generation that lists one of them takes its new tag. A purge seal after them
//! says which, and the live store's new record 0 names the archive as it then is.
//!
//! [`Rewriter`] is that rewrite, a record at a time; `ArchivePurgeJob` (`archive_purge_job.rs`)
//! scans an archive with it. The rows hold the job against a second writer, tests only: one pass
//! plans (`PurgedArchive::plan`: the records to rewrite, their new MACs, the seal and the new
//! anchor, no record bytes kept), a second writes (`PurgedArchive::write_to`: each record made
//! again, checked against the plan, then `ArchiveStore::purge_segments`).

use super::sealed::verified;
use super::{ArchiveRefusal, Lineage};
use crate::codec::{ArchiveBody, Record};
use crate::codec::{Codec, Door, RecordBody};
use crate::graph::digest::{store_link0, store_link_next, MacKey};
use crate::history::CutCancel;
use crate::refusal::Refusal;
use crate::store::purge::{erase_record, Targets};
use crate::store::{
    found_version, is_stamped, reseal_archived, reseal_archived_ok, version_unannounced, MacTag,
};
use crate::{Canonical, Limits, Untrusted};
use std::collections::BTreeMap;

/// Where the rewriter is in an archived generation, which may span several segments.
#[derive(Default)]
struct Place {
    /// The link the next record is sealed under (none: not a stamped-log store's generation).
    link: Option<[u8; 32]>,
    /// The generation's required header bits (THE RULE's check at a checkpoint's reseal).
    required: u64,
    /// The next record's index in its generation.
    next: u64,
    /// The new tags of the records rewritten so far, by index: a later compaction marker of the
    /// generation may list one, and a load holds the record to it (`MPCE-E575`).
    tags: BTreeMap<u64, MacTag>,
}

/// Where one archived record's rewrite leaves its generation. The rewriter takes it only once the
/// record is sealed ([`Rewriter::take`]), so a step that is refused or cancelled part way leaves
/// the rewriter as it was.
pub(super) struct Turn {
    link: Option<[u8; 32]>,
    required: u64,
    next: u64,
    /// The record starts a generation: the tags before it are another generation's.
    starts: bool,
    /// The new tags this record adds.
    tags: BTreeMap<u64, MacTag>,
}

/// One archived record with the targets' content erased, not sealed yet.
pub(super) struct Turned {
    pub(super) body: ArchiveBody,
    /// Whether the erase changed it.
    pub(super) changed: bool,
    /// Its MAC as stored.
    pub(super) mac: [u8; 16],
    /// Where it leaves its generation: the rewriter takes it once the record is sealed.
    pub(super) turn: Turn,
}

/// Rewrites archived `0x01` segments in order, from the first on, one in memory at a time. It owns
/// what it reads by, so a job that holds it goes to another thread.
pub(crate) struct Rewriter {
    pub(super) key: MacKey,
    pub(super) line: Lineage,
    pub(super) limits: Limits,
    targets: Targets,
    place: Place,
}

impl Rewriter {
    pub(crate) fn new(key: &MacKey, line: &Lineage, limits: &Limits, targets: &Targets) -> Self {
        Rewriter {
            key: key.clone(),
            line: *line,
            limits: *limits,
            targets: targets.clone(),
            place: Place::default(),
        }
    }

    /// Archive record `i` with the targets' content erased (its MAC checked for its index),
    /// `cancel` polled before each record in it (`MPCE-E1082`). The rewriter itself moves on with
    /// [`Rewriter::take`].
    pub(super) fn turn(
        &self,
        i: u64,
        bytes: &[u8],
        cancel: Option<&CutCancel>,
    ) -> Result<Turned, ArchiveRefusal> {
        let (mut body, mac) = verified(&self.key, &self.line, &self.limits, i, bytes)
            .ok_or(ArchiveRefusal::SegmentMac)?;
        let mut turn = Turn {
            link: self.place.link,
            required: self.place.required,
            next: self.place.next,
            starts: false,
            tags: BTreeMap::new(),
        };
        let mut changed = false;
        // a purge seal holds no document content
        if let ArchiveBody::Segment(s) = &mut body {
            for r in &mut s.records {
                cancel
                    .map_or(Ok(()), CutCancel::poll)
                    .map_err(ArchiveRefusal::Read)?;
                let new = self.record(&mut turn, r, false);
                if let Some(new) = new.map_err(ArchiveRefusal::Read)? {
                    *r = new.into_vec();
                    changed = true;
                }
            }
        }
        Ok(Turned {
            body,
            changed,
            mac,
            turn,
        })
    }

    /// One generation's store records, in order from its record 0, each without the targets'
    /// content and sealed again for its place as an archived one is: in memory only, for an archive
    /// reader that hides a purge not finished yet (`ArchiveRead`'s `pending_purge_mask`), archived
    /// generation or live store alike. Each record it erases must carry its own MAC as stored, or
    /// it is `MPCE-E575` at its index: a damaged record is never sealed as good. The rewriter's
    /// place in the archive doesn't move.
    pub(super) fn generation(&self, records: &mut [Vec<u8>]) -> Result<(), Refusal> {
        let mut turn = Turn {
            link: None,
            required: 0,
            next: 0,
            starts: true,
            tags: BTreeMap::new(),
        };
        for r in records.iter_mut() {
            if let Some(new) = self.record(&mut turn, r, true)? {
                *r = new.into_vec();
            }
        }
        Ok(())
    }

    /// The record `turn` came from is done (`changed`: it was rewritten): on to the next.
    pub(super) fn take(&mut self, turn: Turn, changed: bool) {
        let place = &mut self.place;
        (place.link, place.required, place.next) = (turn.link, turn.required, turn.next);
        if turn.starts {
            place.tags = turn.tags;
        } else {
            place.tags.extend(turn.tags);
        }
        let _ = changed;
    }

    /// Back to the archive's first record.
    pub(super) fn restart(&mut self) {
        self.place = Place::default();
    }

    /// The new tag of the generation's record `j`, when it was rewritten.
    fn tag(&self, turn: &Turn, j: u64) -> Option<MacTag> {
        let before = || self.place.tags.get(&j).filter(|_| !turn.starts);
        turn.tags.get(&j).or_else(before).copied()
    }

    /// One store record of a generation: rewritten when it held the content, or when it is a
    /// sealed compaction marker that lists the tag of one that did. `stored`: its own MAC as stored
    /// is checked first (`Refusal::RecordMac`), where nothing checked the bytes it came in.
    fn record(
        &self,
        turn: &mut Turn,
        bytes: &[u8],
        stored: bool,
    ) -> Result<Option<Canonical>, Refusal> {
        let recs =
            Codec::decode_records(Untrusted(bytes), &self.limits).map_err(Refusal::Decode)?;
        let one = <[Record; 1]>::try_from(recs.into_vec());
        let [mut rec] = one.map_err(|_| Refusal::Invariant {
            name: "an archived record is one record",
        })?;
        if let RecordBody::Header(h) = &rec.body {
            *turn = Turn {
                link: is_stamped(h).then(|| store_link0(&self.key, bytes)),
                required: h.required,
                next: 1,
                starts: true,
                tags: BTreeMap::new(),
            };
            return Ok(None);
        }
        let (j, link) = (turn.next, turn.link);
        turn.next = j.saturating_add(1);
        turn.link = link.map(|l| store_link_next(&self.key, &l, j));
        let changed = if let RecordBody::Compaction {
            rewritten,
            macs: Some(tags),
        } = &mut rec.body
        {
            let mut retagged = false;
            for (at, tag) in rewritten.iter().zip(tags.iter_mut()) {
                let Some(new) = self.tag(turn, at.0) else {
                    continue;
                };
                if *tag != new {
                    *tag = new;
                    retagged = true;
                }
            }
            retagged
        } else {
            !erase_record(&mut rec, &self.targets).is_empty()
        };
        if !changed {
            return Ok(None);
        }
        let found = found_version(bytes)?;
        // THE RULE, as a load asks it: a crafted archive's checkpoint is refused, never sealed again
        if let Some(r) = version_unannounced(turn.required, found, j) {
            return Err(r);
        }
        if stored && !reseal_archived_ok(&self.key, &rec, bytes, found, link) {
            let record = crate::codec::format::RecordIndex(j);
            return Err(Refusal::RecordMac { record });
        }
        let (new, tag) =
            reseal_archived(&self.key, &self.limits, turn.required, &rec, found, link)?;
        if let Some(tag) = tag {
            turn.tags.insert(j, tag);
        }
        Ok(Some(new))
    }
}
