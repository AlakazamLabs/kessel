//! The store: a document's record sequence, its load path and its
//! quarantine outcome.
//!
//! **One door.** Every record is decoded by `crate::codec::Codec::decode_records`,
//! one record per [`RecordSource`] entry; its events then pass the event graph's admission
//! checks exactly as a relayed update's do (`Admission::Relay`). There is no second decoder
//! and no check that is skipped for stored bytes: a store is as hostile as a wire.
//!
//! **A valid record sequence** `r0 … r(n−1)` (P-b). Each entry holds exactly one record that
//! passes the door alone (magic, format, engine, kind, length, CRC-32C, canonical body), and:
//! - **S7** a purge's targets are inserts of their roots in earlier records, and
//!   no earlier record still holds their content (the host rewrote every record the purge
//!   named in the same transaction as the purge). The store takes that transaction as ONE
//!   atomic step: the **host durability contract** below.
//!
//! **Host durability contract**.
//! One contract for a cut and a purge: **the store moves from G to
//! G' as ONE atomic step**, so that after a crash it is G whole or G' whole. For a cut, G' is the
//! new generation (`Engine::adopt_cut`'s flow). For a purge, G' is G with the purge's transaction
//! applied: its record, its rewrites (earlier records, new bytes) and its marker(s). Two means
//! give the same bytes, so the engine can't tell them apart and needn't:
//! - **a host on files** writes G' under a NEW name, fsyncs that file, renames it over the store,
//!   then fsyncs the directory (the switch is durable only once that returns), and at startup,
//!   before it opens the store, removes any leftover G' (a crash before the rename leaves one; it
//!   is never the store). Each step is REQUIRED: written over the store, or renamed before its
//!   own fsync, a crash can leave neither G nor G' whole; without the directory's fsync a crash
//!   can bring G back after the host took the switch as done; a leftover opened, or written into
//!   again, is a torn or mixed store. It needs up to about twice the store's size on disk while
//!   G' is written;
//! - **a transactional host** (a redb host, say) may write G' in place inside ONE transaction: a
//!   purge's record, rewrites and marker(s), or a cut's new generation with the old one dropped.
//!
//! A record the document takes after the cut's adopt, or after the purge, belongs to G', and is
//! durable only once the switch is. No ordered, non-atomic way of writing a purge's transaction in
//! place is safe: a rewrite in place that a crash cuts short breaks the store whatever the order,
//! and the ordered fallback this contract once allowed is withdrawn. A
//! purge's G' is the records `Engine::purge_generation` builds, and the document refuses
//! head-changing calls (`MPCE-E584`) until the host releases the purge's switch token after the
//! switch; a host that writes a purge over its store in place, outside one transaction, is out of
//! contract. The marker on disk is the purge's commit. On a stamped store a load tells:
//! - **committed** (its marker on disk): a record the marker names (its latest) that doesn't
//!   carry the tag it lists is an un-purge or tamper, `MPCE-E575` at that record; so is a marker
//!   whose rewrites are missing (the same bytes as an un-purge).
//!
//! **What a host that broke the contract gets** (it wrote part of a purge's transaction in place,
//! then crashed). None of these is a state the contract allows, and none has a recovery through the
//! public API: the host opens the copy of the store from before the purge and runs the purge again
//! (`MPCE-E575`'s, `MPCE-E561`'s, `MPCE-E562`'s and `MPCE-E563`'s next steps say so). Not every
//! such store is refused (the last item):
//! - **every rewrite whole, no marker**: the store loads, to the state after the purge (its
//!   content was erased in place). The records that purge may have rewritten (those holding an
//!   insert of a target no committed purge erased before it) aren't held to an earlier marker's
//!   tags. A purge that targets nothing else (a no-op, such as a re-run of a committed purge)
//!   excuses nothing: a record an earlier committed marker names stays `MPCE-E575` when tampered;
//! - **the purge's record alone** (a crash before its rewrites): `MPCE-E563` at the purge's
//!   record (S7: an earlier record still holds its content), the valid prefix there, which loads
//!   to the state before the purge;
//! - **a rewrite cut short** (a torn in-place rewrite): `MPCE-E561` at that record, whatever was
//!   written before it; nothing past it is opened, so the valid prefix can be the header alone;
//! - **a purge rewrite written by truncating and rewriting, then cut off**: when that record is
//!   the store's last (the purge's record not on disk), `MPCE-E562` at it, whose truncate advice
//!   would drop a record written before the purge (its next step says so); otherwise as above;
//! - **partly rewritten, no marker**: `MPCE-E563` at the purge's record (S7), or `MPCE-E575` at an
//!   earlier record a committed marker names (the reported valid prefix always loads). A valid
//!   prefix that ends at the purge's record then holds content erased with no purge in its log, a
//!   state no transaction committed;
//! - **a store that OPENS with the content erased and no purge in its log**, with no refusal: the
//!   load can't tell it from a committed state, so a broken purge isn't always caught.
//!
//! **The valid prefix an `MPCE-E563` reports is NOT a committed state**.
//! After a crash before the rewrites (a host that broke the contract) it is the state before a
//! purge the host asked for and never saw done; after a crash part-way through the rewrites it
//! holds content erased with no purge in its log. A host must not adopt it as the document: it
//! opens the copy of the store from before the purge and runs the purge again.
//!
//! **The excuse's reach**. With the last sealed marker
//! at `m`, the purges after `m` are open. The load waives ONE check, the tag the latest committed
//! marker lists for a record, and only for a record below the last open purge that holds an
//! insert (its content erased or not) of an element the open purges target and no committed
//! purge targeted: an indexed record by the index's inserts; record 1 when it is a checkpoint (the
//! index keeps no inserts for it) only when its own bytes hold such an insert, read on this path
//! only.
//! Every excused record is still
//! held to:
//! - its own MAC under the store's key at its own index (the first pass: `MPCE-E575` at it);
//! - S7 for every purge, committed or open (the first pass): a record still holding a target's
//!   content is `MPCE-E563` at that purge's record, or `MPCE-E575` at the record when a committed
//!   marker after that purge names it.
//!
//! What the waiver can't tell: a record at an excused index, signed with the store's own key at
//! that index (so over this store's record 0), holding an open purge target's insert and no
//! purge target's content, that isn't the version this writer's crashed purge wrote (one other
//! untargeted element, say). Besides that purge's rewrite (`purge::erase`), the code that signs
//! a record at an existing index with the store's key:
//! - `Engine::cut` (`Doc::checkpoint_records`, cut): record 1 of a new generation, over the cut's
//!   header, which carries the cut generation's tag over this store's record 0: it never equals
//!   this store's record 0, so nothing the cut seals verifies here;
//! - `Engine::adopt_cut` (`Store::reseal_kept`): each kept log or S record, re-sealed at its new
//!   index in the new generation (never a checkpoint or a marker: a cut with either past it is
//!   refused), over the cut's tagged record 0, so none verifies here;
//! - `Store::encode_records` (a re-encode): each record at its own index, the same bytes under the
//!   same record 0; after a restamp, under a new record 0 (each sealed marker rebuilt
//!   with its named records' new tags), so none verifies here;
//! - `Store::take_checkpoint`: record 1 of a store built from a checkpoint, over that store's
//!   header.
//!
//! Appends (log, S and marker records) sign only the next index; `Store::reseal_tail` signs
//! nothing (it keeps the last record's seal in memory). Test-only re-seals are not in a build.
//!
//! This format has no safe way for a host to write a purge other than moving the store from G to
//! G' in one atomic step (either means of the host durability contract); a host that writes a
//! purge over its store in place, outside one transaction, is out of contract.
//!
//! Every rule looks only backwards, so **every prefix of a valid sequence is valid**, and the
//! empty sequence is valid (the empty document). The **valid prefix** of any sequence is its
//! longest valid prefix.
//!
//! **Load** succeeds only on a valid sequence. Otherwise it fails with [`LoadFailure`]: the
//! first record `k` that broke a rule, and `valid_prefix = k`.
//! If it chooses, it serves the prefix
//! read-only by loading the cut `r0 … r(k−1)`, which loads to the state at that prefix's
//! frontier; it never truncates on its own. **The reported valid prefix always loads**:
//! the sealed markers' tags inside it are checked on a refusal too, so a refusal
//! later in the pass never hides an `E575` earlier in the prefix.
//!
//! On a refused load,
//! the reported valid prefix loads, and its document is a committed state of the store with the
//! erasures of every purge committed by the crash point (its sealed marker before the damage)
//! applied. A purge committed after the crash point may already show (erasure happens in place
//! and can't be undone), or not. Every other element is as committed. The prefix never shows
//! content a purge committed by the crash point erased. It may show less, and it may sit below
//! the longest prefix that loads (the report names the conflicting record, not the marker).
//! **The store writers this covers** (until rows over the others read): log appends,
//! `Store::purge` (its record, its rewrites and its sealed marker, with the tail re-seal it
//! drives) and `Store::append_compaction`. It does NOT yet cover a store holding records
//! written by `Engine::checkpoint` / `checkpoint_parts`, `Engine::cut` with `Engine::adopt_cut`
//! (`Store::reseal_kept`), `Store::encode_records` with a restamp, or `Store::take_checkpoint`.
//!
//! The codes:
//!
//! | Code | When |
//! |---|---|
//! | `E560 store_newer` | a record's format isn't this build's (`StoreNewer`), or the header sets a required feature bit this build doesn't know (`StoreNewerFeatures`, with the unknown bits), or, with the archive feature, a record whose MAC verifies holds a version or flag bit this build doesn't know (`StoreNewerField`, the field named) |
//! | `E561 store_corrupt` | an entry fails the door (checksum, structure, magic, an unknown kind), holds no record or more than one, or can't be read |
//! | `E1083 store_record_over_limit` | a whole, undamaged record (its header's length the entry's, its checksum right) over a limit in force: `record_bytes`, or `string_bytes_per_op` |
//! | `E562 store_torn` | the **last** entry is cut short (or empty): a crash mid-append |
//! | `E564 wrong_engine` | another engine's records |
//!
//! **Damage or a limit.** `E561` means damage only. A good record over a limit
//! in force names the limit (`E1083`) wherever it is met: at the load (`door_refusal`) and on
//! every read back of a record this store took (`Store::decode_entry`, the one function that
//! decides it: a read back, a recompute's header and records, a checkpoint's fallback read, a
//! cut's reseal). No shipped build lowers a store's limits after its load, so today only test
//! builds (`Store::set_limits`) meet a good record over a limit on a read back.
//!
//! A purge's compaction markers are sealed the same way and list each rewritten
//! record's new MAC tag; a record is checked against its LATEST marker, so an in-place un-purge (its
//! old bytes and old MAC put back) is `E575` at it. **Limits, stated:** a dropped tail is not
//! detectable (no record after it is missing); if a marker is the store's last record, dropping the
//! tail removes it, and an older copy of the records it named then loads; more generally, restoring
//! an older copy of the store undoes every purge after that point. Erasure is guaranteed against
//! in-place edits, not against restoring old copies: old copies hold the content anyway, and erasing
//! backups is the host's operational job.
//!
//! **Costs, named.** Each record taken steps the link chain once (one HMAC; `Links`). E575's
//! check after a load's pass reads no record back: it holds each record's tag as the pass took
//! it, about 16 B a record of a stamped store at the open's peak, never resident (dropped before
//! the replay).
//!
//! **Digests.** A log record holds its runs' structure and content, so every keyed digest
//! is recomputed from the records under the key the host passes in; none is
//! stored. A purged run's content digest is erased with its content.
#![allow(dead_code)] // the engine calls most of it; tests and the fuzz entry use the rest

use std::mem::size_of;
use std::sync::Arc;

use crate::codec::engine_internal::ckpt::GraphVersion;
use crate::codec::format::{
    RecordIndex, StoreHeader, CHECKPOINT_FLOOR, FEATURE_REQUIRED_STAMPED_LOG,
};
use crate::codec::id::{AgentId, ApplyPos, Epoch, EventId};
use crate::codec::{
    encode, Body, Canonical, Codec, ContentPiece, DecodeRefusal, Door, Limits, Record, RecordBody,
    Segment, Untrusted,
};

use crate::admit::{Admission, DigestKey, StoreNonce, StoreSecret};
use crate::bridge::{body_runs_for, BodyFrom};
use crate::erase::{LoadFailure, LoadReport};
use crate::graph::check::{Step9, OWN_EDIT_STALE, STEP6_STALE, STEP9_STALE};
use crate::graph::digest::{
    checkpoint_mac_key_of, checkpoint_mac_linked, checkpoint_mac_linked_ok, content_digest_keyed,
    content_digest_parts, key_check, key_check_ok, record_mac, record_mac_ok, secret_check,
    secret_check_ok, store_link0, store_link_next, MacKey, MacKeyed,
};
use crate::graph::digest::{pset_key_of, pset_root_of, PsetRoot};
use crate::graph::work;
use crate::graph::{ContentDigest, DecodedUpdate, Graph, RawId, SettledDigests};
use crate::history::RecordSource;
use crate::refusal::Refusal;

#[cfg(feature = "unstable-history-archive")]
pub(crate) mod archive_finish;
#[cfg(fuzzing)]
pub mod fuzzing;
pub(crate) mod purge;
#[cfg(feature = "unstable-history-archive")]
pub(crate) mod purge_room;
mod table;
use table::RecordTable;

/// Planted bugs for the store's tests. Each breaks one load rule; the property tests must
/// catch every one. Only test builds can plant one ([`Mutant::of`]); elsewhere every load runs
/// with [`Mutant::NONE`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoreMutant {
    /// The store's write check of an append meets a walk over its budget: the only way to reach that
    /// refusal there, since an own change's walk is at the head and a taken one passed the door's.
    WriteCheckOverBudget,
    /// `Store::walk_digests` gives a wrong digest (its test-build check against the old path must see it).
    WalkWrongDigest,
    /// A record whose checksum fails is accepted: its CRC is recomputed and it is decoded
    /// again (a second, trusting decode).
    AcceptBadChecksum,
    /// A record that fails the door is skipped, and the load goes on.
    SkipBadRecord,
    /// A failed load returns the valid prefix as if it were the whole store (silent
    /// truncation of the tail).
    AutoTruncate,
    SkipPositionCheck,
    SkipEpochCheck,
    IgnoreRequiredFeatures,
    SkipKeyCheck,
    /// S0b off: the header's secret check value is not checked, and no secret isn't refused.
    SkipSecretCheck,
    /// The key check value doesn't depend on the key (computed under a fixed key when
    /// written and when checked): a wrong key is accepted.
    KeyCheckUnkeyed,
    KeepPurgedContent,
    RewriteFirstOnly,
    /// S7 off on load: a purge whose targets' content is still in an earlier record loads
    /// (the host didn't rewrite).
    SkipPurgeCheck,
    /// `rewrite_after` rewrites nothing: a replica that applied a relayed purge keeps the
    /// purged content in its earlier records (the next load must refuse it, S7).
    SkipRewriteAfter,
    /// A multi-root purge applied root by root, each root checked only when its turn comes:
    /// when a later root refuses, the earlier roots' purges are already applied (a partial
    /// multi-root purge; the whole call must be one change or nothing).
    PartialMultiRoot,
    /// A purge after a cut clears the checkpoint's content digests only for target elements
    /// that were live there: a change whose purged text was already hidden (deleted before the
    /// cut) keeps its keyed content digest on disk, a guess oracle for the erased text.
    KeepHiddenDigests,
    /// `adopt_cut` takes a cut with a purge since its position, or one whose rewrite isn't
    /// finished: the new generation holds purged content before the purge (the next load must
    /// refuse it, S7).
    AdoptIgnoresPendingPurge,
    AdoptKeepsCutDigests,
    /// `adopt_cut` takes a source of any length as the old generation (since the re-seal, what it
    /// reads the kept records from): a record the host's store holds past the document's is left
    /// out of the new generation.
    AdoptSkipsIndexCheck,
    /// An index push leaves the index commit unstepped: the Swap's stage
    /// must refuse, never install, when its fold of the caught-up records and the commit differ.
    CommitSkipsPushStep,
}

/// What the store keeps of record `i`: an index entry, never the record's content. The bytes
/// stay in the host's store; the store reads a record back through the host's
/// [`RecordSource`] when it must (a purge's rewrite, S7 on load, a re-encoding), and checks
/// that what it reads is the record it took (`MPCE-E563` otherwise: the host's store moved).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Kept {
    /// What the record is.
    pub(crate) kind: KeptKind,
    /// The epoch it was written in.
    pub(crate) epoch: Epoch,
    /// Its own CRC-32C, as stored in its last four bytes: how a
    /// record read back is matched to the one taken. Rewritten with the record.
    pub(crate) crc: u32,
    /// The text inserts it holds: `(root, agent, first seq, length)` (the store's element
    /// index, so a purge reads back only the records holding its targets). Root names are
    /// the store's interned ones ([`RootNames`]): one allocation per name, not per insert.
    pub(crate) inserts: Vec<Insert>,
}

/// One text insert a record holds: `(root, agent, first seq, length)`.
pub(crate) type Insert = (RootName, AgentId, u64, u64);

pub(crate) type RootName = Arc<String>;

/// The root names a store's index names, each held once and shared, sorted. A new name is
/// added when a record first names it; with its heap (each name's `Arc` and the table).
#[derive(Clone, Debug, Default)]
pub(crate) struct RootNames {
    names: Vec<RootName>,
    heap: usize,
}

impl RootNames {
    /// `name`, shared.
    pub(crate) fn intern(&mut self, name: &str) -> RootName {
        match self.names.binary_search_by(|n| n.as_str().cmp(name)) {
            Ok(i) => match self.names.get(i) {
                Some(a) => Arc::clone(a),
                None => Arc::new(name.to_owned()),
            },
            Err(i) => {
                let a: RootName = Arc::new(name.to_owned());
                let cap = self.names.capacity();
                self.names.insert(i, Arc::clone(&a));
                // a name's allocations: the `Arc` (two counts and the `String`) and its bytes
                let grew = (self.names.capacity() - cap) * size_of::<RootName>();
                self.heap += 16 + size_of::<String>() + a.capacity() + grew;
                a
            }
        }
    }
}

/// A kept record's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeptKind {
    /// Record 0.
    Header,
    /// A change, at its permanent apply position.
    Log {
        /// Its position.
        at: ApplyPos,
    },
    /// A purge's compaction marker.
    Compaction,
    /// An S record (kind `0x07`, stamped-log stores): S as `Engine::set_stable` set it. Not a
    /// change, no position: the stamped log records after it name it.
    Stable,
    Checkpoint {
        /// The position it stands for.
        at: ApplyPos,
    },
    /// A checkpoint's part: record 1 + `index`.
    CheckpointPart {
        /// Its index in the checkpoint.
        index: u64,
    },
}

/// The claim that a body handed to [`Store::encode_change`] is, exactly, the body an accepted
/// update decoded to: every run of the update is new, so none was dropped, and the root table is
/// the update's own. The decoder's limits and its budget were
/// enforced on those same bytes, so the encoder's decode-back has nothing left to find
/// (`encode::BodyOrigin::AsDecoded`). The one thing not settled by limits holding for the whole
/// update is a part of it: with a resent run dropped, the body is shorter than what was decoded
/// and its decode budget (per input byte) is smaller, so a body that isn't the whole update stays
/// on the decode-back. Made only by [`AsDecoded::if_unchanged`], from `Doc::apply`; a new caller
/// holding a body from anywhere else passes `None` (the row
/// `only_apply_says_as_decoded` holds this to one site).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AsDecoded {
    wire_bytes: u64,
}

impl AsDecoded {
    /// `Some` when the body about to be encoded is exactly the decoded update's.
    pub(crate) fn if_unchanged(
        every_run_new: bool,
        roots_unchanged: bool,
        wire_bytes: u64,
    ) -> Option<Self> {
        (every_run_new && roots_unchanged).then_some(AsDecoded { wire_bytes })
    }
}

/// The CRC-32C a valid encoded record carries in its last four bytes.
pub(crate) const REPLAY_KEEP_BYTES: u64 = 16 << 20;

#[inline(always)]
const fn replay_keep_bytes() -> u64 {
    REPLAY_KEEP_BYTES
}

/// The records a load's first pass keeps decoded for its replay, in record order: the
/// text checkpoint, and log records while their entries total at most [`REPLAY_KEEP_BYTES`].
#[derive(Debug, Default)]
pub(crate) struct ReplayKept {
    recs: std::collections::VecDeque<(u64, Record)>,
    tail_bytes: u64,
}

impl ReplayKept {
    /// Whether a record of this body and `bytes` entry bytes is kept.
    fn room_for(&self, body: &RecordBody, bytes: u64) -> bool {
        if decode_oracle() {
            return false;
        }
        match body {
            RecordBody::Checkpoint(_) | RecordBody::CheckpointHead(_) => true,
            RecordBody::Log { .. } | RecordBody::StampedLog { .. } => {
                self.tail_bytes.saturating_add(bytes) <= replay_keep_bytes()
            }
            _ => false,
        }
    }

    fn keep(&mut self, i: u64, rec: Record, bytes: u64) {
        if !matches!(
            rec.body,
            RecordBody::Checkpoint(_) | RecordBody::CheckpointHead(_)
        ) {
            self.tail_bytes = self.tail_bytes.saturating_add(bytes);
        }
        self.recs.push_back((i, rec));
    }

    /// Record `j` if kept (those before it, never asked for, dropped).
    fn take(&mut self, j: u64) -> Option<Record> {
        while self.recs.front().is_some_and(|(i, _)| *i < j) {
            self.recs.pop_front();
        }
        if self.recs.front().is_some_and(|(i, _)| *i == j) {
            return self.recs.pop_front().map(|(_, r)| r);
        }
        None
    }
}

/// Never outside test builds.
#[inline(always)]
const fn stream_oracle() -> bool {
    false
}

/// Never outside test builds.
#[inline(always)]
pub(crate) const fn validation_off() -> bool {
    false
}

/// Record 1 as a load's replay takes it from the store's pass: decoded in
/// full, or (a plain text checkpoint) its validated head and its bytes read back, for the build's
/// streaming reader.
#[derive(Debug)]
pub(crate) enum KeptCheckpoint<'a> {
    /// Decoded in full.
    Full(crate::codec::Checkpoint),
    /// The head, and the entry read back (its checksum checked: `recheck_kept`).
    Head(
        crate::codec::engine_internal::ckpt_stream::CheckpointHead,
        std::borrow::Cow<'a, [u8]>,
    ),
}

/// Never outside test builds.
#[inline(always)]
const fn decode_oracle() -> bool {
    false
}

/// A record's stored CRC-32C: its last four bytes, little-endian (0 for a shorter one).
pub(crate) fn crc_of(bytes: &[u8]) -> u32 {
    match bytes.len().checked_sub(4).and_then(|n| bytes.get(n..)) {
        Some([a, b, c, d]) => u32::from_le_bytes([*a, *b, *c, *d]),
        _ => 0,
    }
}

/// The 16-byte tag a sealed compaction marker lists for a record it rewrote: the record's MAC
/// as it now stands, its first 16 bytes (a stamped log or S record's whole
/// MAC; a checkpoint record's, of its 32). `None` for a record with no MAC.
fn mac_tag(kind: Option<KeptKind>, entry: &[u8]) -> Option<[u8; crate::codec::RECORD_MAC_BYTES]> {
    let mac = match kind? {
        KeptKind::Checkpoint { .. } | KeptKind::CheckpointPart { .. } => {
            Record::checkpoint_mac_split(entry)?.1
        }
        KeptKind::Log { .. } | KeptKind::Stable => Record::record_mac_split(entry)?.1,
        _ => return None,
    };
    mac.get(..crate::codec::RECORD_MAC_BYTES)?.try_into().ok()
}

/// A real tag of all zeros is not a case handled, and that is safe. A tag is the first 16 bytes of
/// an HMAC-SHA-256 under the store's secret MAC key: all zero with probability 2^-128 a record, and
/// no one without the key can steer it there (one who has the key can seal any record anyway).
/// Were it ever to happen, the record would read as having no tag, and E575's check compares that
/// with the tag the latest committed marker lists for it: no tag is never equal to a listed tag, so
/// the check REFUSES (`E575` at that record, a store refused that was valid) unless the record is
/// excused by an open purge, as any record is. Reading zeros as none can only turn a pass into a
/// refusal, never a refusal into a pass: every record E575 refused before it still refuses. Test
/// builds check each tag the check uses against the record read back as an `Option` (the old
/// reading, `read_back_tag`; on every load but the rows that turn the oracle off), so a zero tag
/// there would fail the oracle, not pass unseen.
const NO_TAG: [u8; crate::codec::RECORD_MAC_BYTES] = [0; crate::codec::RECORD_MAC_BYTES];

/// An entry of a load's list of E575 tags read back as an `Option` ([`NO_TAG`] is `None`).
fn pass_tag(
    t: [u8; crate::codec::RECORD_MAC_BYTES],
) -> Option<[u8; crate::codec::RECORD_MAC_BYTES]> {
    (t != NO_TAG).then_some(t)
}

/// After a refusal at purge record `from` of a stamped-log store being loaded (`s`, through `from −
/// 1`): the first earlier record whose MAC tag isn't the one the LATEST sealed marker after `from`
/// lists for it (an in-place un-purge), if any. Reads the records after `from` once, stopping at the
/// first it can't read or decode; a marker whose own MAC fails ends the scan (that marker's own
/// refusal comes when the pass reaches it). The failure path only.
fn unpurged_after(
    s: &Store,
    src: &dyn RecordSource,
    from: u64,
    n: u64,
    limits: &Limits,
) -> Option<u64> {
    bench_tag!("store::unpurged_after");
    if !s.stamped() {
        return None;
    }
    let mut tags: std::collections::BTreeMap<u64, [u8; crate::codec::RECORD_MAC_BYTES]> =
        std::collections::BTreeMap::new();
    // the chain the load verified under, stepped forward once over the scan (at most one HMAC
    // per record read), never again from its last link for each marker
    let mut chain = s.loaded_links.as_ref().or(s.links.as_ref()).cloned();
    for k in from.saturating_add(1)..n {
        let Some(e) = src.read(RecordIndex(k)) else {
            break;
        };
        let Ok(recs) = Codec::decode_records(Untrusted(&e), limits) else {
            break;
        };
        let Some(r) = recs.into_vec().into_iter().next() else {
            break;
        };
        if let RecordBody::Compaction {
            rewritten,
            macs: Some(m),
        } = r.body
        {
            let link = match (chain.as_mut(), s.mac_key.as_ref(), k.checked_sub(1)) {
                (Some(c), Some(key), Some(t)) => {
                    c.advance(key, t);
                    Some(c.at(key, t))
                }
                _ => None,
            };
            if !s.stamped_mac_ok_under(k, &e, link) {
                break;
            }
            for (ix, t) in rewritten.iter().zip(m) {
                tags.insert(ix.0, t);
            }
        }
    }
    tags.into_iter()
        .filter(|(j, _)| *j < from)
        .find_map(|(j, want)| {
            let now = usize::try_from(j).ok().and_then(|k| {
                src.read(RecordIndex(j))
                    .and_then(|e| mac_tag(s.index.kind(k), &e))
            });
            (now != Some(want)).then_some(j)
        })
}

/// How many records one sealed compaction marker names at most under `limits`, by both bounds its
/// encoding is checked against. Its length: each record costs at most a 10-byte index varint and its
/// 16-byte tag, and 64 bytes cover the rest (the record header, the count, the marker's own MAC, the
/// checksum). Its allocation: each record takes 24 bytes (an index and a tag) and, at 17 bytes or
/// more, earns 17 times `alloc_per_input_byte`; only where that earns less than it takes (a bound of
/// 0 or 1; the default is 64) does what `alloc_slack` leaves after the decoder's record list (at most
/// 4 records for one record) bound it.
pub(crate) fn marker_capacity(limits: &Limits) -> usize {
    const TAG: usize = crate::codec::RECORD_MAC_BYTES;
    let by_bytes = limits.record_bytes.saturating_sub(64) / (10 + TAG);
    let takes = std::mem::size_of::<RecordIndex>() + TAG;
    let short = takes.saturating_sub(limits.alloc_per_input_byte.saturating_mul(1 + TAG));
    let spare = limits
        .alloc_slack
        .saturating_sub(4 * std::mem::size_of::<Record>());
    let by_alloc = spare.checked_div(short).unwrap_or(usize::MAX);
    by_bytes.min(by_alloc).max(1)
}

/// What kind of record `rec` is.
fn kind_of(rec: &Record) -> KeptKind {
    match &rec.body {
        RecordBody::Header(_) => KeptKind::Header,
        RecordBody::Log { at, .. } | RecordBody::StampedLog { at, .. } => KeptKind::Log { at: *at },
        RecordBody::Checkpoint(c) => KeptKind::Checkpoint { at: c.at },
        RecordBody::CheckpointHead(h) => KeptKind::Checkpoint { at: h.graph.at },
        RecordBody::StructuredCheckpoint(c) => KeptKind::Checkpoint { at: c.text.at },
        RecordBody::CheckpointPart(p) => KeptKind::CheckpointPart { index: p.index },
        RecordBody::Stable { .. } => KeptKind::Stable,
        _ => KeptKind::Compaction,
    }
}

/// The index entry for `rec`, whose encoded bytes carry `crc`, its root names interned in
/// `names`. Its inserts vector is exactly as long as it holds (so a copy is the same size).
pub(crate) fn kept_of(rec: &Record, crc: u32, names: &mut RootNames) -> Kept {
    let kind = kind_of(rec);
    let mut inserts: Vec<Insert> = Vec::new();
    if let Some(c) = rec.body.checkpoint() {
        for root in &c.roots {
            let name = names.intern(&root.name);
            for run in &root.runs {
                inserts.push((
                    Arc::clone(&name),
                    run.start.agent,
                    run.start.seq.get(),
                    run.len,
                ));
            }
        }
    }
    if let RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } = &rec.body {
        for run in &body.runs {
            let mut seq = run.seq.get();
            for seg in &run.segments {
                if let crate::codec::Segment::TextInsert(t) = seg {
                    if let Some(root) = body.root_name(t.root) {
                        inserts.push((names.intern(root), run.agent, seq, t.len));
                    }
                }
                seq = seq.saturating_add(seg.len());
            }
        }
    }
    inserts.shrink_to_fit();
    Kept {
        kind,
        epoch: rec.header.epoch,
        crc,
        inserts,
    }
}

/// A change's record body, plain (`0x01`) or stamped (`0x06`): the events it holds; `None` for any
/// other kind.
pub(crate) fn log_body(body: RecordBody) -> Option<Body> {
    match body {
        RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => Some(body),
        _ => None,
    }
}

/// Whether `header` is a stamped-log store's (required bit 3).
pub(crate) fn is_stamped(header: &StoreHeader) -> bool {
    header.required & FEATURE_REQUIRED_STAMPED_LOG != 0
}

/// Every [`LINK_STRIDE`]-th link is kept, so link `j` is at most `LINK_STRIDE − 1` HMACs away.
const LINK_STRIDE: u64 = 1024;

/// A stamped-log store's link chain: `link_0 = HMAC(key, "kessel-crdt/record-link/v1" ‖
/// record 0)`, `link_j = HMAC(key, link_{j−1} ‖ j as u64 LE)`. Record `j ≥ 1`'s MAC covers
/// `link_{j−1}`, so it is bound to record 0 (the store's nonce) and to its own index, and to no
/// other record: a purge re-seals only what it rewrites.
///
/// **Cost.** The links aren't stored: one per [`LINK_STRIDE`] records is kept (32 bytes each,
/// shared by a fork until it appends), and the last one computed. Each record taken (an append, or
/// a record read on a load) steps the last one once: one HMAC. A link anywhere else steps from the
/// nearest kept one: at most `LINK_STRIDE − 1` HMACs (about a millisecond). A purge's rewrite
/// carries the link on from one rewritten record to the next ([`CarriedLink`]), so all its links
/// together cost at most the records between the first and the last it rewrites, and one such start.
/// Its `Debug` is by hand and shows no link: each is an HMAC under the store's MAC key.
#[derive(Clone)]
pub(crate) struct Links {
    /// `link_0`.
    first: [u8; 32],
    /// `link_{k·LINK_STRIDE}`, for every such index up to `last`'s (`sparse[0]` is `link_0`).
    sparse: Arc<Vec<[u8; 32]>>,
    /// The highest link computed: `(j, link_j)`.
    last: (u64, [u8; 32]),
}

/// The index a Swap's stage replaced ([`Store::swap_stage_install`]), held by the build so the host
/// drops it off the edit path. O(the old generation's records).
pub(crate) struct RetiredIndex(RecordTable);

impl RetiredIndex {}

/// A Swap catch-up record ([`Store::swap_reseal`]): its new-generation bytes, and the old
/// record's checksum and kind for Stage C's check against the live index.
pub(crate) type SwapResealed = (Canonical, u32, KeptKind);

/// The old chain a Swap catch-up verifies under, and the link its walk carries
/// ([`Store::swap_reseal`]).
pub(crate) type OldChainWalk<'a> = (&'a SwapChain, &'a mut CarriedLink);

/// A Swap stage's install ([`Store::swap_stage_install`]): the
/// replaced graph and index (the host drops both off the edit path).
pub(crate) type SwapInstalled = (Graph, RetiredIndex);

/// The old generation's chain as a Swap build's copy held it ([`Store::swap_chain`]): the chain
/// the host's records are sealed under (`loaded_links` after a restamp, else `links`), as
/// [`Store::stamped_mac_ok`] reads it.
#[derive(Clone)]
pub(crate) struct SwapChain {
    links: Option<Links>,
    loaded_links: Option<Links>,
}

impl SwapChain {
    /// `link_{j−1}` of the old chain (`None` without a chain or a secret, or at record 0),
    /// stepped from `carried` (the link the walk took last) when that is nearer than the chain's
    /// own start, and carried on: a catch-up over rising records steps one
    /// HMAC a record, never back from the chain's start (that was O(delta²) a round).
    fn link_before(
        &self,
        key: Option<&MacKey>,
        j: u64,
        carried: &mut CarriedLink,
    ) -> Option<[u8; 32]> {
        let l = self.loaded_links.as_ref().or(self.links.as_ref())?;
        let link = l.at_carried(key?, j.checked_sub(1)?, carried);
        Some(link)
    }
}

/// One digest the `AdoptSettle` loop settled: counted in `ADOPT_SETTLE_ITERS` in test builds,
/// nothing otherwise (the count stays outside the `phase!` call's tokens).
#[inline]
fn count_adopt_settle() {}

// no link: each is an HMAC under the store's MAC key
impl std::fmt::Debug for SwapChain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapChain").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Links {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // never a link's bytes: how far the chain is stepped and how many it keeps
        f.debug_struct("Links")
            .field("last", &self.last.0)
            .field("kept", &self.sparse.len())
            .finish_non_exhaustive()
    }
}

impl Links {
    /// Its heap, exactly: the shared `Arc` (two counts and the vector) and the vector's capacity
    /// of links. A fork shares it (counted in each store, never less than one holds).
    fn heap_bytes(&self) -> u64 {
        (2 * size_of::<usize>()
            + size_of::<Vec<[u8; 32]>>()
            + self.sparse.capacity() * size_of::<[u8; 32]>()) as u64
    }

    /// The chain of a store whose record 0 is `record0` (its bytes as stored), under `mac_key`;
    /// `None` without a key or for a store without required bit 3 (no chain).
    fn of<K: MacKeyed + ?Sized>(
        mac_key: Option<&K>,
        stamped: bool,
        record0: &[u8],
    ) -> Option<Links> {
        let key = mac_key.filter(|_| stamped)?;
        let first = store_link0(key, record0);
        Some(Links {
            first,
            sparse: Arc::new(vec![first]),
            last: (0, first),
        })
    }

    /// Where the steps to `link_j` start: the last link when it is at or below `j` (the next
    /// record's is then at hand), else the nearest kept one below `j`.
    fn start(&self, j: u64) -> (u64, [u8; 32]) {
        if self.last.0 <= j {
            return self.last;
        }
        let s = j / LINK_STRIDE;
        match usize::try_from(s).ok().and_then(|i| self.sparse.get(i)) {
            Some(l) => (s.saturating_mul(LINK_STRIDE), *l),
            None => (0, self.first),
        }
    }

    /// `link_j`, stepped from [`Links::start`].
    fn at<K: MacKeyed + ?Sized>(&self, mac_key: &K, j: u64) -> [u8; 32] {
        step_link(mac_key, self.start(j), j)
    }

    /// `link_j`, stepped from `carried` when that is nearer than [`Links::start`], and carried on.
    /// A carried link past `j` isn't used.
    fn at_carried<K: MacKeyed + ?Sized>(
        &self,
        mac_key: &K,
        j: u64,
        carried: &mut CarriedLink,
    ) -> [u8; 32] {
        let kept = self.start(j);
        let near = carried.0.filter(|c| kept.0 < c.0 && c.0 <= j);
        let l = step_link(mac_key, near.unwrap_or(kept), j);
        carried.0 = Some((j, l));
        l
    }

    /// Step the last link forward to `j` (never back), keeping every [`LINK_STRIDE`]-th.
    fn advance<K: MacKeyed + ?Sized>(&mut self, mac_key: &K, j: u64) {
        while self.last.0 < j {
            let k = self.last.0 + 1;
            let l = store_link_next(mac_key, &self.last.1, k);
            if k.is_multiple_of(LINK_STRIDE) {
                Arc::make_mut(&mut self.sparse).push(l);
            }
            self.last = (k, l);
        }
    }
}

/// The last link a walk over rising records took, `(j, link_j)`, for [`Links::at_carried`]; none
/// before the first. It belongs to the walk, never to the store. No `Debug`: a link is an HMAC
/// under the store's MAC key. A Swap build carries one over the old chain from catch-up round to
/// round (`BuiltCut`'s `old_link`): a copy walks each round, kept only
/// when the round succeeds.
#[derive(Default, Clone)]
pub(crate) struct CarriedLink(Option<(u64, [u8; 32])>);

/// `link_j`, stepped from `from` (`(k, link_k)`, `k ≤ j`).
fn step_link<K: MacKeyed + ?Sized>(mac_key: &K, from: (u64, [u8; 32]), j: u64) -> [u8; 32] {
    let (mut k, mut l) = from;
    while k < j {
        k += 1;
        l = store_link_next(mac_key, &l, k);
    }
    l
}

/// The link a record's MAC covers, as the build writes and verifies it: `link` itself, or none
/// under a test-only bug.
fn chained(link: Option<[u8; 32]>) -> Option<[u8; 32]> {
    if false {
        None
    } else {
        link
    }
}

/// Whether a load refuses a store without required bit 3 (`MPCE-E578`): always outside test
/// builds (`fuzzing` builds included), and in test builds only under the tests' release-check hook.
fn release_load_check() -> bool {
    let on = true;
    // under a test-only plant the check is off, so
    // the row sr_g5_unstamped_rewrite_is_e578 must fail on its own message
    on && !false
}

/// A new store's nonce, as the host passed it (host-minted: **the engine draws no
/// randomness**, it takes every random input from its caller). `MPCE-E582
/// store_nonce_invalid`, so that nothing is created, when there is none, when it is all zero, or
/// when it equals the first 16 bytes of a key it comes with: the document's digest key or the
/// store's secret (both 32 bytes; a nonce is 16, so "equal to a key" is equal to its first 16
/// bytes). That is all the engine can check: **uniqueness per store is the host's duty** (a fresh
/// nonce per store, never reused).
pub(crate) fn checked_nonce(
    nonce: Option<&StoreNonce>,
    digest_key: &DigestKey,
    secret: Option<&StoreSecret>,
) -> Result<[u8; 16], Refusal> {
    let n = nonce.ok_or(Refusal::StoreNonceInvalid)?.0;
    let is_key = digest_key.raw().starts_with(&n) || secret.is_some_and(|s| s.0.starts_with(&n));
    if n == [0u8; 16] || is_key {
        return Err(Refusal::StoreNonceInvalid);
    }
    Ok(n)
}

/// A new native store's header (every `Doc::new`, and a fork that becomes a store of its own):
/// required bit 3 (`FEATURE_REQUIRED_STAMPED_LOG`), required bit 4 (`CHECKPOINT_FLOOR`) and the
/// host's `nonce` ([`checked_nonce`]).
pub(crate) fn new_native_header(nonce: [u8; 16], structured: bool) -> StoreHeader {
    // Required bit 5 from creation for a list or map schema.
    let bit5 = if structured {
        crate::codec::engine_internal::STRUCTURED_ROOTS
    } else {
        0
    };
    StoreHeader::new()
        .with_required(FEATURE_REQUIRED_STAMPED_LOG | CHECKPOINT_FLOOR | bit5)
        .with_nonce(nonce)
}

pub(crate) struct CutText {
    /// The apply position it stands for.
    pub(crate) at: ApplyPos,
    /// Its text roots' names, interned as `keep` interns them.
    pub(crate) root_names: Vec<String>,
    /// How many changes it holds outside the compacted prefixes.
    pub(crate) changes: u64,
    /// The content bytes the whole checkpoint holds (its `doc_bytes`).
    pub(crate) doc_bytes: u64,
}

/// [`kept_of`] for the index: a checkpoint's inserts are every element it holds, which the text
/// layer has and a purge reads back from record 1, so they aren't indexed, and aren't built either
/// (one entry per run, on a path whose peak follows runs).
fn kept_for_index(rec: &Record, crc: u32, names: &mut RootNames) -> Kept {
    if let RecordBody::CheckpointHead(h) = &rec.body {
        if !skip_head_names_planted() {
            for root in &h.roots {
                names.intern(&root.name);
            }
        }
        return Kept {
            kind: kind_of(rec),
            epoch: rec.header.epoch,
            crc,
            inserts: Vec::new(),
        };
    }
    match rec.body.checkpoint() {
        Some(c) => {
            for root in &c.roots {
                names.intern(&root.name);
            }
            Kept {
                kind: kind_of(rec),
                epoch: rec.header.epoch,
                crc,
                inserts: Vec::new(),
            }
        }
        None => kept_of(rec, crc, names),
    }
}

/// Never outside test builds.
#[inline(always)]
const fn skip_head_names_planted() -> bool {
    false
}

/// A loaded store: the header, the event graph its log records built, and an index of its
/// records.
///
/// Its `Debug` is by hand: never `mac_key`'s bytes (only whether there is
/// one) and never a link's ([`Links`]' own `Debug`); a field added later shows nothing until it is
/// named there.
/// It doesn't reach the graph's `Debug` either, so the shipped library carries none of the graph
/// store's field names; test builds' whole-state digests read [`Store::state_form`] instead.
pub(crate) struct Store {
    /// The store's current incarnation (the header record's epoch). New records
    /// are written in it.
    epoch: Epoch,
    /// The header body, kept as loaded: unknown optional bits and extensions are written back
    /// unchanged.
    header: StoreHeader,
    pub(crate) graph: Graph,
    /// What is kept per record (index 0: the header), compact (`table`). Persistent: a fork
    /// shares it, O(1), and the first append after one copies one path.
    index: RecordTable,
    /// One past the last record that is neither a log record nor an S record (0: none), stepped
    /// at every index push and recomputed when the index is rewritten (`Store::recommit`):
    /// [`Store::adopt_cut_checks`] asks it in O(1).
    last_non_log_stable: u64,
    /// The running SHA-256 chain over the index entries: each push of record
    /// `j` steps it with `j`, its checksum and its kind ([`index_commit_step`]); recomputed when the
    /// index is rewritten. The Swap's stage compares it with its own fold of the records it caught
    /// up, in O(1).
    index_commit: [u8; 32],
    /// The root names the index's inserts share.
    names: RootNames,
    /// The first `bare_logs` log records hold only
    /// compacted changes, and their entries keep no insert list (`Store::compact_index`); a
    /// checkpoint's entry keeps none either. A purge reads those records instead
    /// ([`Store::unindexed`]: O(records)).
    bare_logs: usize,
    /// The archive anchor the last cut made writes into its record 0: set by every
    /// `Doc::cut` (`None` without an archive), read by the header its records are sealed over.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) cut_anchor: std::sync::Mutex<Option<crate::codec::AnchorExt>>,
    /// The purges in progress this store's records hold (record kind `0x09`, an archiving store
    /// only): each from its Step (a), or its record taken by a load,
    /// until its switch, in ascending `target_purge_epoch`. Their targets are in [`Store::pending`]
    /// too, so every record read back is erased of them before its content is used.
    #[cfg(feature = "unstable-history-archive")]
    pending_purges: Vec<crate::archive::PendingPurge>,
    /// The purges this store took since its checkpoint, in order (an archiving store only), each
    /// with the position of its change record: what tells a purge no `0x09` names from a finished
    /// one (`Store::hide_unnamed_purges`), and where the archive anchor's `purge_at` goes
    /// (`Store::head_purge_at`).
    #[cfg(feature = "unstable-history-archive")]
    purges_taken: Vec<archive_finish::TakenPurge>,
    /// The most bytes purges can make of record 1, its ceiling ([`purge_room`]), on a store that
    /// keeps an archive: measured when it was loaded or adopted. `None` without an archive.
    #[cfg(feature = "unstable-history-archive")]
    ckpt_ceiling: Option<u64>,
    /// The live log records that need more than `limits.record_bytes` for their purges: only a store
    /// written under a higher limit and opened under a lower one has any, since a writer keeps that
    /// room (`log_record_fits`). Noted by the load, never by an edit; the job of a purge asks it
    /// (`Store::purge_needs`).
    #[cfg(feature = "unstable-history-archive")]
    log_over: Option<archive_finish::LogOver>,
    /// What was taken since that ceiling was measured, as the most it can add to it: what
    /// `Meter::checkpoint_bytes_bound` counts there.
    #[cfg(feature = "unstable-history-archive")]
    ckpt_grown: purge_room::Grown,
    limits: Limits,
    /// A load's raise of the per-record walk ceiling, in walk units, already clamped at
    /// [`crate::erase::LOAD_WALK_RAISE_MAX`]; `None`: the ceiling function alone.
    load_raise: Option<u64>,
    /// The planted bug a writing store runs with (purge's rewrite mutants; test builds).
    write_mutant: Mutant,
    pending: purge::Targets,
    /// work units an admitted update brings to its own record's d walk (its wire bound,
    /// already checked by `Engine::check_update`), set only for the length of one append.
    credit: u64,
    ckpt_records: u64,
    /// A load's structured checkpoint records as the first pass decoded them, handed to the
    /// replay once ([`Store::take_ckpt_decoded`]) so each is decoded once, not twice (the
    /// replay still compares each with its stored bytes). Empty otherwise.
    ckpt_decoded: Vec<Record>,
    /// A load's text checkpoint (record 1) and its tail's log records as
    /// the first pass decoded them, for the replay to take once each ([`Store::read_kept`],
    /// [`Store::read_checkpoint_kept`]) instead of decoding them again; the tail's up to
    /// [`REPLAY_KEEP_BYTES`] of entries. Emptied by `Doc::load` after the replay.
    replay_decoded: ReplayKept,
    /// A load's note of the elements the log records it took hold as text, from each record as
    /// [`Store::take`] decoded it ([`purge::TextNote`]): what a purge's record is checked against
    /// (S7 on load) with no record read back. Empty outside a load's first pass.
    text_note: purge::TextNote,
    /// The undo log of an edit's or an apply's append,
    /// armed just before it ([`Store::arm_undo`]) and disarmed after its commit or its refusal
    /// ([`Store::disarm_undo`]); a poisoned document keeps it (`graph::undo`). Local fault
    /// bookkeeping: never replicated, never stored, in no digest.
    pub(crate) undo: crate::graph::undo::FrontierUndo,
    line_checked: bool,
    own_edit: bool,
    /// The record body of the own edit `take` just wrote (`Store::append_change_encoded` only),
    /// handed back to the edit for its op log; `None` outside that call.
    own_body: Option<Body>,
    step9: Option<Step9>,
    /// The store's checkpoint MAC key (`checkpoint_mac_key`): from the
    /// document's digest key and this store's secret; `None` with no secret configured: nothing
    /// is sealed (`MPCE-E566`) and no read builds the proof. Never persisted; wiped from memory on
    /// drop ([`MacKey`]).
    mac_key: Option<MacKey>,
    /// The store's persistent-set root (`graph::digest::PsetRoot`): from
    /// this store's secret, never the secret itself; `None` with no secret configured (test and
    /// fuzz builds only). [`Store::sync_pset_key`] derives the graph's set key from it and the
    /// header's nonce. In memory only; wiped from memory on drop.
    pset_root: Option<PsetRoot>,
    /// The last position that took a purge, among the records this store has seen (`ZERO` for
    /// none). A cut at or past it holds none of the purged content.
    last_purge: ApplyPos,
    /// No change at or before this position owes a digest: a load's or an adopted cut's checkpoint
    /// holds them, and a settle kept them.
    settled_through: ApplyPos,
    /// The runs of every log record this store has taken since it was made or loaded.
    runs_taken: u64,
    /// `runs_taken` when everything was last known settled: the runs since are what
    /// `Engine::unsettled_runs` counts. Two counters and not one, so a settle between a fork and its
    /// adoption can't make the adoption subtract what was already cleared.
    runs_settled: u64,
    /// How many cuts this store adopted. A cut made before the last of them counts records in
    /// an index that no longer stands.
    adopted: u64,
    /// What this store forked from, for a cut to prove (`None` unless it came from
    /// [`Store::fork`]).
    forked: Option<ForkProof>,
    /// The link chain of its record 0 as this store has it: a stamped-log
    /// store with a MAC key only. Stepped to the last record taken; a fork shares it.
    links: Option<Links>,
    /// After a restamp (a load at a higher epoch): the chain of record 0 as it was loaded, which the
    /// host's records are still sealed under until it writes [`Store::encode_records`]' output
    /// (then it loads the store again). `None` otherwise.
    loaded_links: Option<Links>,
    /// The latest S record's index (a stamped-log store; 0, record 0, while there is none: "no S
    /// yet"). Every stamped log record written names it.
    s_record: u64,
    /// The frontier that S record holds (empty with none): `Engine::set_stable` writes a new S
    /// record only for an S other than this one.
    s_frontier: Vec<EventId>,
    /// A load's S advances, one per S record taken (the floored load): `(its
    /// index, stable_advance_of's list)`, for `Doc::replay` to call the text layer's hook in record
    /// order. Empty outside a load (`Store::take_s_advances` drains it).
    s_advances: Vec<SAdvance>,
    /// A load's starting S, where `Doc::replay`'s frame starts (a load is floored at each record's
    /// stamped frame S): the graph's
    /// S marks, `(agent, mark)` ascending, as they stood when the pass began taking the records
    /// after the header and the checkpoint. Empty for a whole store; for a checkpoint store (a
    /// cut), the S its restore left (C), before the kept S record moves it. Empty outside a load
    /// (`Store::take_s_start` drains it, beside `take_s_advances`).
    s_start: Vec<(u64, u64)>,
    /// The content bytes its records hold (`crate::doc_bytes`): each log
    /// record's when taken, less what a purge's rewrite erases; a checkpoint stands for its own
    /// `doc_bytes`, which a load checks against its content. O(1) to read.
    doc_bytes: u64,
    /// While a load takes a checkpoint of several records: its `doc_bytes` field and the content
    /// its records have shown so far, compared at its last part (`MPCE-E563` on a mismatch).
    ckpt_bytes: Option<(u64, u64)>,
    /// The seal of the last record this store took, as the host's store holds it (`MPCE-E1018`,
    /// [`Store::head_held`]): set when a record is written or loaded, and when a rewrite or an
    /// adopted cut changes the last record's bytes. Bookkeeping of what the records hold: in no
    /// digest.
    tail: Option<TailSeal>,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mac_key = if self.mac_key.is_some() {
            "Some(..)"
        } else {
            "None"
        };
        f.debug_struct("Store")
            .field("epoch", &self.epoch)
            .field("header", &self.header)
            .field("records", &self.index.len())
            .field("mac_key", &format_args!("{mac_key}"))
            .field("links", &self.links)
            .field("loaded_links", &self.loaded_links)
            .field("s_record", &self.s_record)
            .field("doc_bytes", &self.doc_bytes)
            .finish_non_exhaustive()
    }
}

/// One S advance a load took: the S record's index and `stable_advance_of`'s list (`(agent,
/// old_mark, new_mark)`), for the text layer's hook.
pub(crate) type SAdvance = (u64, Vec<(u64, u64, u64)>);

/// What a `fork(None)` knows of its parent when it forks, for `Store::adopt_cut` to check. The
/// fork's records are exactly the parent's first `records`, through position `at`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ForkProof {
    /// The parent's replica number.
    replica: u64,
    at: ApplyPos,
    records: usize,
    /// The parent's [`Store::adopted`] count.
    adopted: u64,
}

impl ForkProof {
    /// The parent's records when it forked: the ones a cut of the fork replaces.
    pub(crate) fn records(&self) -> u64 {
        self.records as u64
    }
}

/// A record's seal as [`TailSeal`] keeps it: its last [`TAIL_SEAL_BYTES`] bytes.
pub(crate) type TailBytes = [u8; TAIL_SEAL_BYTES];

/// How many trailing bytes of a record [`TailSeal`] keeps: a sealed record's MAC tag (16 bytes,
/// right before its checksum: a stamped log, S or marker record's whole tag, a checkpoint
/// record's last 16 bytes of its tag) and its checksum (4 bytes).
const TAIL_SEAL_BYTES: usize = crate::codec::RECORD_MAC_BYTES + 4;

/// The last record a store took, as the host's store holds it:
/// its index and its seal. [`Store::head_held`] compares a store's
/// tail with it. Its `Debug` shows the index only, never the MAC's bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TailSeal {
    at: u64,
    seal: TailBytes,
    /// The record's length in bytes.
    len: u64,
    /// Taken by a load, which checked its checksum as it took it, and untouched since: nothing
    /// written, re-sealed or adopted after it.
    loaded: bool,
}

impl TailSeal {
    /// `entry`'s seal: its last [`TAIL_SEAL_BYTES`] bytes; `None` for a shorter entry.
    fn bytes(entry: &[u8]) -> Option<TailBytes> {
        let start = entry.len().checked_sub(TAIL_SEAL_BYTES)?;
        entry.get(start..)?.try_into().ok()
    }

    /// `entry`'s seal as record `at`, not a load's.
    fn of(at: u64, entry: &[u8]) -> Option<TailSeal> {
        TailSeal::bytes(entry).map(|seal| TailSeal {
            at,
            seal,
            len: entry.len() as u64,
            loaded: false,
        })
    }

    /// Whether `entry` as record `at` carries this seal (its index and its last
    /// [`TAIL_SEAL_BYTES`] bytes).
    fn holds(&self, at: u64, entry: &[u8]) -> bool {
        self.at == at && TailSeal::bytes(entry) == Some(self.seal)
    }

    /// This seal, no longer a load's (a fork's copy of the store).
    fn unloaded(self) -> TailSeal {
        TailSeal {
            loaded: false,
            ..self
        }
    }
}

impl std::fmt::Debug for TailSeal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TailSeal")
            .field("at", &self.at)
            .finish_non_exhaustive()
    }
}

/// How a record reaches [`Store::take`].
enum Taken {
    /// Read back from the host's store, with its stored checksum and its seal
    /// ([`TailSeal::bytes`]).
    Read(u32, Option<TailBytes>),
    /// Written by this store: its canonical bytes as given (`encode::record`, which decodes
    /// what it wrote). Used as they are unless `take` changes the record (a purge's own
    /// erasure), which encodes it again.
    Encoded(Canonical),
}

/// Proof that a checkpoint was read from this store and its MAC verified under this store's
/// key: only [`Store::verify_mac`] builds one (its field is private to
/// this module), after the MAC check, and only with a store secret configured: with none there
/// is no key to verify under, so no proof. [`Store::read_checkpoint`] returns it, and a load's
/// first pass hands it on in [`Verified`]. A trusting checkpoint load needs one; a
/// checkpoint from anywhere else (another store, host or peer) fails the MAC and never reaches
/// that path.
pub(crate) struct OwnStore {
    _verified: (),
}

/// Record 1, a checkpoint, as a load's first pass read it and verified it: its bytes (lent
/// where the source holds them) and the proof that its
/// MAC verified under this store's key (none with no store secret, as [`Store::verify_mac`]
/// gives). Only the first pass builds one (its fields are private to this module), with the
/// proof [`Store::verify_mac`] built for record 1 there. The replay takes these bytes and
/// verifies nothing again, so no read of the host's store comes between the verify and the use.
pub(crate) struct Verified<'a> {
    record: RecordIndex,
    bytes: std::borrow::Cow<'a, [u8]>,
    proof: Option<OwnStore>,
}

impl Verified<'_> {
    /// The verified bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The proof a trusting load takes (none with no store secret).
    pub(crate) fn into_proof(self) -> Option<OwnStore> {
        self.proof
    }
}

/// A load's first pass: the store, its report, and record 1 as verified ([`Verified`]; none
/// when record 1 isn't a checkpoint).
pub(crate) type LoadKept<'a> = (Store, LoadReport, Option<Verified<'a>>);

#[cfg(fuzzing)]
thread_local! {
    /// Planted (test builds), or the fuzz rig's way to a hostile checkpoint's body
    /// (`fuzzing::skip_macs`): a checkpoint's MAC is never checked.
    pub(crate) static MAC_SKIPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The checkpoint MAC key of a store under `key` and `secret`.
fn mac_key_of(key: &DigestKey, secret: Option<&StoreSecret>) -> Option<MacKey> {
    let planted = false;
    secret.map(|s| checkpoint_mac_key_of(key, s, planted))
}

/// [`mac_key_of`] for the history archive, whose links are keyed under the same MAC key.
#[cfg(feature = "unstable-history-archive")]
pub(crate) fn archive_mac_key(key: &DigestKey, secret: Option<&StoreSecret>) -> Option<MacKey> {
    mac_key_of(key, secret)
}

/// Whether `entry` (encoded checkpoint record `j`) carries its MAC under `mac_key`, over `link`
/// too (`link_{j−1}`) in a stamped-log store.
fn mac_ok(mac_key: &MacKey, j: u64, entry: &[u8], link: Option<&[u8; 32]>) -> bool {
    #[cfg(fuzzing)]
    if MAC_SKIPPED.with(|c| c.get()) {
        return true;
    }
    let _ = j;
    lp_count!(CMacs, 1);
    lp_count!(CMacBytes, entry.len());
    Record::checkpoint_mac_split(entry)
        .is_some_and(|(covered, mac)| checkpoint_mac_linked_ok(mac_key, covered, link, mac))
}

/// [`mac_ok`] with `poll` called before each 64 KiB chunk the MAC reads (its refusal returned
/// as it is): the same MAC over the same bytes, the same answer.
fn mac_ok_with(
    mac_key: &MacKey,
    j: u64,
    entry: &[u8],
    link: Option<&[u8; 32]>,
    poll: &mut dyn FnMut() -> Result<(), Refusal>,
) -> Result<bool, Refusal> {
    #[cfg(fuzzing)]
    if MAC_SKIPPED.with(|c| c.get()) {
        return Ok(true);
    }
    let _ = j;
    lp_count!(CMacs, 1);
    lp_count!(CMacBytes, entry.len());
    let Some((covered, mac)) = Record::checkpoint_mac_split(entry) else {
        return Ok(false);
    };
    crate::graph::digest::checkpoint_mac_linked_ok_polled(mac_key, covered, link, mac, poll)
}

/// `f` of each item, in order, on up to 8 threads (one item, or a platform without threads: on
/// this one). A worker that fails gives `None` for its items.
fn in_parallel<T: Sync, U: Send>(
    items: &[T],
    f: impl Fn(&T) -> Option<U> + Sync,
) -> Vec<Option<U>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        .min(items.len());
    if workers <= 1 {
        return items.iter().map(&f).collect();
    }
    let f = &f;
    std::thread::scope(|s| {
        let hs: Vec<_> = items
            .chunks(items.len().div_ceil(workers))
            .map(|c| {
                (
                    c.len(),
                    s.spawn(move || c.iter().map(f).collect::<Vec<Option<U>>>()),
                )
            })
            .collect();
        let mut out = Vec::with_capacity(items.len());
        for (n, h) in hs {
            match h.join() {
                Ok(v) => out.extend(v),
                Err(_) => out.extend((0..n).map(|_| None)),
            }
        }
        out
    })
}

/// One checkpoint record to verify: its index, its bytes, and the link its MAC covers (`None`
/// outside a stamped-log store).
type MacEntry<'a> = (u64, &'a [u8], Option<[u8; 32]>);

/// Which of a checkpoint's records (their indices, bytes and links) don't carry their MAC under
/// `mac_key`, verified in parallel.
fn macs_bad(mac_key: &MacKey, entries: &[MacEntry<'_>]) -> std::collections::BTreeSet<u64> {
    #[cfg(fuzzing)]
    if MAC_SKIPPED.with(|c| c.get()) {
        return std::collections::BTreeSet::new();
    }
    lp_count!(CMacs, entries.len());
    lp_count!(
        CMacBytes,
        entries.iter().map(|(_, e, _)| e.len()).sum::<usize>()
    );
    let ok = in_parallel(entries, |(_, e, l): &MacEntry<'_>| {
        Record::checkpoint_mac_split(e)
            .map(|(covered, mac)| checkpoint_mac_linked_ok(mac_key, covered, l.as_ref(), mac))
    });
    entries
        .iter()
        .zip(ok)
        .filter(|(_, v)| *v != Some(true))
        .map(|((i, _, _), _)| *i)
        .collect()
}

/// Records to rewrite: each index with its new canonical bytes.
pub(crate) type Rewrites = Vec<(RecordIndex, Canonical)>;

/// Whether a record is being loaded (checked against what the host wrote) or written by this
/// store (its purges rewrite earlier records).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Load,
    Write,
}

/// Load allocation per input byte, beyond the codec's own bound per entry
/// (`crate::codec::alloc_bound`, ≤ 64·n + 4 KiB): the event graph's entries, its admission
/// structures, and each run's payload re-encoded for its content digest. Total bytes
/// requested, frees not subtracted (an upper bound on the peak). Measured worst on the
/// allocation-heaviest shapes, in a release build: 140.5 B per input byte in all.
pub(crate) const LOAD_BYTES_PER_BYTE: usize = 192;

/// What [`Store::owed_digests_within`] hands back: the digests settled, the record bytes read,
/// and the records' bodies (for [`Store::owed_rest`]).
pub(crate) type OwedRead = (SettledDigests, u64, Vec<Body>);

/// How many record bytes one `check_update` may read to recompute owed digests: a small multiple of
/// the update's own bytes, so an honest resend (a record is about the size of the runs it holds)
/// passes and a small update can't name a large record. Past it: `MPCE-E570`.
pub(crate) fn recompute_bound(wire_bytes: u64) -> u64 {
    let slack = RECOMPUTE_SLACK;
    wire_bytes
        .saturating_mul(RECOMPUTE_PER_WIRE_BYTE)
        .saturating_add(slack)
}

/// [`recompute_bound`]'s factor.
const RECOMPUTE_PER_WIRE_BYTE: u64 = 4;
/// [`recompute_bound`]'s constant: room for a few small records.
const RECOMPUTE_SLACK: u64 = 64 << 10;

/// A load-check failure at record `i`.
/// A store's index summaries: `last_non_log_stable` and `index_commit`.
pub(crate) type IndexSums = (u64, [u8; 32]);

/// The index commit stepped for record `j`:
/// `sha256(prev || j.le || crc.le || kind_tag)`, the kind's tag its variant byte and its whole
/// payload (a log record's or a checkpoint's position, a part's index), so two entries that
/// [`Store::swap_batch_held`] would tell apart step it apart.
pub(crate) fn index_commit_step(prev: &[u8; 32], j: u64, crc: u32, kind: KeptKind) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let (tag, payload): (u8, u64) = match kind {
        KeptKind::Header => (0, 0),
        KeptKind::Log { at } => (1, at.get()),
        KeptKind::Compaction => (2, 0),
        KeptKind::Stable => (3, 0),
        KeptKind::Checkpoint { at } => (4, at.get()),
        KeptKind::CheckpointPart { index } => (5, index),
    };
    let mut h = Sha256::new();
    h.update(prev);
    h.update(j.to_le_bytes());
    h.update(crc.to_le_bytes());
    h.update([tag]);
    h.update(payload.to_le_bytes());
    h.finalize().into()
}

/// [`Store`]'s `last_non_log_stable` stepped for record `j` of kind `kind`.
fn non_log_stable_step(w: u64, j: u64, kind: KeptKind) -> u64 {
    if matches!(kind, KeptKind::Log { .. } | KeptKind::Stable) {
        w
    } else {
        j + 1
    }
}

fn check(i: u64) -> Refusal {
    Refusal::LoadCheck {
        record: RecordIndex(i),
    }
}

/// A checkpoint restore's refusal at record `i` (`MPCE-E563`, `MPCE-E1002` or `MPCE-E1000`).
fn restore_refused(why: crate::graph::store::RestoreRefused, i: u64) -> Refusal {
    use crate::graph::store::RestoreRefused as W;
    match why {
        W::Check => check(i),
        W::LamportAboveCeiling => Refusal::CheckpointLamportAboveCeiling {
            record: RecordIndex(i),
        },
        W::OwnLineParents { event } => Refusal::OwnLineParents {
            event,
            spent: crate::refusal::WorkSpent::ZERO,
        },
    }
}

/// The length fields of a log record that an erase, or a later epoch, can make longer.
const ERASE_FIELDS: u64 = 64;

/// What a log record of `body` needs free under `record_bytes` when it is written, so that it can
/// still be rewritten after any erase of its text.
///
/// Erasing scattered characters splits the text into pieces, each with 2 bytes of header: a kept
/// and an erased character cost 4 bytes of headers and save the erased one's width (at least 1), so
/// at most 3 bytes more for two characters. 1.5 a character is the worst, mixed widths included.
/// Read from the inserts' own lengths, with no walk over the text.
///
/// **A request of several parts**: parts of `P` bytes in all pass when
/// `P <= 2 * record_bytes / 5 - 128` (said in `Limits::record_bytes` and `Engine::check_update_parts`;
/// the rows hold both). By the format: every character is at least one byte of its part, so a record
/// that is as long as its parts needs at most `2.5 * P`. The record can be longer than its parts, in
/// three places, each inside the 2.5 times its own bytes count for:
/// - the meta section's byte a run (a run is 9 bytes or more);
/// - a root's number, one or two bytes more in the merged table (a segment that names a root is 5
///   bytes or more without its text);
/// - a run cut at S: its parent and its first insert's left are named anew, at most 32 bytes, for a
///   run whose own agent and seq take as much again and which lost a character or more.
///
/// The fixed part: the record's frame, epoch, position, S, MAC and checksum (67), its sections' tags,
/// lengths and counts (48), these 64 and a half character: 180, two fifths of which is 72. 128 is the
/// number given.
fn erase_room(body: &Body) -> u64 {
    let chars = body
        .runs
        .iter()
        .flat_map(|r| &r.segments)
        .filter_map(|s| match s {
            Segment::TextInsert(t) => Some(t),
            _ => None,
        })
        .map(|t| {
            t.content.iter().fold(t.len, |n, p| match p {
                ContentPiece::Purged(gone) => n.saturating_sub(*gone),
                ContentPiece::Text(_) => n,
            })
        })
        .fold(0, u64::saturating_add);
    chars
        .saturating_add(chars.div_ceil(2))
        .saturating_add(ERASE_FIELDS)
}

/// A log record over `record_bytes`, or nearer to it than its erase room: `MPCE-E980` with the
/// bytes over, the room counted (`need` is the record's length and its room).
fn record_too_large(need: u64, limits: &Limits) -> Refusal {
    Refusal::ChangeTooLarge {
        bound: "record_bytes",
        over: Some(need.saturating_sub(limits.record_bytes as u64)),
        remedy: crate::refusal::Remedy::NotApplicable,
    }
}

/// THE store's size check of a log record of `body`, `len` bytes encoded: its length and its erase
/// room ([`erase_room`]) within `record_bytes`, else `MPCE-E980` with the bytes over. The store's
/// append asks it, and so does every writer that sizes a log record before the append (a purge's
/// split), so what a writer decided fits is what the append takes.
pub(crate) fn log_record_fits(len: u64, body: &Body, limits: &Limits) -> Result<(), Refusal> {
    room_fits(len, erase_room(body), limits)
}

/// [`log_record_fits`] with the room already counted.
fn room_fits(len: u64, room: u64, limits: &Limits) -> Result<(), Refusal> {
    let need = len.saturating_add(room);
    if need > limits.record_bytes as u64 {
        return Err(record_too_large(need, limits));
    }
    Ok(())
}

/// `MPCE-E1083` where a whole, undamaged record is over a limit in force, `None` otherwise (the
/// door's own answer stands). Only the refusal path asks (the load's [`door_refusal`], and every
/// read back of a record the store took, [`Store::decode_entry`]), and only for the two limits a
/// cut tells a host to raise and keep raised (`MPCE-E1010`):
/// - `record_bytes`: the record's header gives exactly the length the store handed over, and its
///   checksum is right;
/// - `string_bytes_per_op`: the decoder refuses a string's length before it looks whether the bytes
///   are there, so that refusal alone can't tell a long string from a damaged length. The record
///   decodes again with that limit at its own length: every check passes, and the longest string is
///   measured, or the first answer stands.
///
/// The checksum and the decode prove no damage. They don't prove the store's writer: the record's MAC
/// is checked by the load under the raised limit.
fn over_limit(
    e: &DecodeRefusal,
    record: RecordIndex,
    entry: &[u8],
    limits: &Limits,
) -> Option<Refusal> {
    const STRING: DecodeRefusal = DecodeRefusal::CountOverBound {
        bound: "string_bytes_per_op",
    };
    let (limit, value) = match e {
        DecodeRefusal::FrameTooLarge => ("record_bytes", limits.record_bytes),
        e if *e == STRING => ("string_bytes_per_op", limits.string_bytes_per_op),
        _ => return None,
    };
    let trusted = false;
    let needed = if trusted {
        value.saturating_add(1) as u64
    } else if *e == STRING {
        let room = limits.with_string_bytes_per_op(entry.len());
        let recs = Codec::decode_records(Untrusted(entry), &room).ok()?;
        let longest = recs.as_slice().iter().map(crate::doc_bytes::longest_string);
        longest.max()?
    } else if crate::codec::engine_internal::whole_record_over_limit(entry, limits) {
        entry.len() as u64
    } else {
        return None;
    };
    let value = value as u64;
    (needed > value).then_some(Refusal::StoreRecordOverLimit {
        record,
        limit,
        value,
        needed,
    })
}

/// The store code for an entry that failed the door. `entry` is read for [`over_limit`] and the refused
/// format number's detail, after the codec refused exactly that field (offset 4 of a record
/// whose magic it matched): never to take anything.
pub(crate) fn door_refusal(
    e: &DecodeRefusal,
    i: u64,
    last: bool,
    entry: &[u8],
    limits: &Limits,
) -> Refusal {
    let record = RecordIndex(i);
    if let Some(r) = over_limit(e, record, entry, limits) {
        return r;
    }
    let found = || match entry.get(4..6) {
        Some([a, b]) => u16::from_le_bytes([*a, *b]),
        _ => 0,
    };
    match e {
        DecodeRefusal::Truncated { .. } if last => Refusal::StoreTorn { record },
        DecodeRefusal::UnknownField { at: 4 } => Refusal::StoreNewer { found: found() },
        DecodeRefusal::UnknownField { at: 6 } => Refusal::WrongEngine,
        DecodeRefusal::UnknownField { at }
            if found_version(entry)
                == Err(Refusal::Decode(DecodeRefusal::UnknownField { at: *at })) =>
        {
            Refusal::StoreNewer { found: found() }
        }
        _ => Refusal::StoreCorrupt { record },
    }
}

/// The graph section's version stored record `entry` carries (`None`: no graph section); an
/// unknown tag is the decoder's refusal at the tag (`door_refusal` maps it to `MPCE-E560`). The
/// one caller of the codec's `graph_version_of`: the door, purge, reseal
/// and the writer assert all read the version here.
pub(crate) fn found_version(entry: &[u8]) -> Result<Option<GraphVersion>, Refusal> {
    crate::codec::engine_internal::ckpt::graph_version_of(entry).map_err(Refusal::Decode)
}

/// The graph section's version a decoded checkpoint record 1 holds (`None`: no graph section, as in
/// a checkpoint part and every other record).
fn version_in(body: &RecordBody) -> Option<GraphVersion> {
    match body {
        RecordBody::Checkpoint(c) => Some(c.graph_version),
        RecordBody::CheckpointHead(h) => Some(h.graph.version),
        RecordBody::StructuredCheckpoint(c) => Some(c.text.graph_version),
        _ => None,
    }
}

/// THE RULE held against stored bytes, in every build: record `i`'s refusal (`MPCE-E563`) when its
/// graph section `found` is version 2 or later and the header it stands under (`required`, its
/// required bits) lacks `CHECKPOINT_FLOOR`. A load asks it of record 1, [`Store::check_read`] of
/// every record read back after it (a purge's and a reseal's among them), and the history archive's
/// purge of a record it seals again, so a store's bytes are refused before they can reach the
/// writers' `assert_graph_version_rule`. No writer of a released version made such a store.
pub(crate) fn version_unannounced(
    required: u64,
    found: Option<GraphVersion>,
    i: u64,
) -> Option<Refusal> {
    if false {
        return None;
    }
    (found.is_some_and(GraphVersion::has_floor) && required & CHECKPOINT_FLOOR == 0)
        .then(|| check(i))
}

/// A sealed compaction marker's tag of one record it lists ([`mac_tag`]).
#[cfg(feature = "unstable-history-archive")]
pub(crate) type MacTag = [u8; crate::codec::RECORD_MAC_BYTES];

/// Whether `entry`, a record of a generation as stored (`rec` its decode), carries the MAC
/// [`reseal_archived`] gives `rec` where it stands (`found`, `link`): a checkpoint's over `link`,
/// a stamped log, S or sealed marker record's over [`chained`]`(link)`; any other record carries
/// none. An archive reader's mask asks it of each record it erases before sealing it again, so a
/// damaged record is never sealed as good.
#[cfg(feature = "unstable-history-archive")]
pub(crate) fn reseal_archived_ok(
    key: &MacKey,
    rec: &Record,
    entry: &[u8],
    found: Option<GraphVersion>,
    link: Option<[u8; 32]>,
) -> bool {
    #[cfg(fuzzing)]
    if MAC_SKIPPED.with(|c| c.get()) {
        return true;
    }
    let checkpoint = found.is_some()
        || matches!(
            rec.body,
            RecordBody::Checkpoint(_)
                | RecordBody::StructuredCheckpoint(_)
                | RecordBody::CheckpointPart(_)
        );
    let stamped = matches!(
        rec.body,
        RecordBody::StampedLog { .. }
            | RecordBody::Stable { .. }
            | RecordBody::Compaction { macs: Some(_), .. }
    );
    if checkpoint {
        let link = link.as_ref();
        Record::checkpoint_mac_split(entry)
            .is_some_and(|(covered, mac)| checkpoint_mac_linked_ok(key, covered, link, mac))
    } else if stamped {
        Record::record_mac_split(entry)
            .is_some_and(|(covered, mac)| record_mac_ok(key, covered, chained(link).as_ref(), mac))
    } else {
        true
    }
}

/// An archived store record encoded and sealed again where it stands in its generation, as the
/// store's own writers seal it: a checkpoint at the graph section's version `found` it was stored
/// at (THE RULE, under the generation's header bits `required`), its MAC over `link`
/// (`link_{j−1}`; none in a generation that isn't a stamped-log store's); a stamped log, an S
/// record or a sealed compaction marker over [`chained`]`(link)`, as every record MAC is; any other
/// record as encoded. Its new tag when it has one. The history archive's purge (`archive_purge.rs`).
#[cfg(feature = "unstable-history-archive")]
pub(crate) fn reseal_archived(
    key: &MacKey,
    limits: &Limits,
    required: u64,
    rec: &Record,
    found: Option<GraphVersion>,
    link: Option<[u8; 32]>,
) -> Result<(Canonical, Option<MacTag>), Refusal> {
    use crate::codec::engine_internal::ckpt::record_at;
    const NO_ROOM: Refusal = Refusal::Invariant {
        name: "an archived record without room for its MAC",
    };
    let open = match found {
        Some(v) => record_at(rec, limits, v),
        None => encode::record(rec, limits),
    }
    .map_err(Refusal::Decode)?;
    let checkpoint = found.is_some()
        || matches!(
            rec.body,
            RecordBody::Checkpoint(_)
                | RecordBody::StructuredCheckpoint(_)
                | RecordBody::CheckpointPart(_)
        );
    let stamped = matches!(
        rec.body,
        RecordBody::StampedLog { .. }
            | RecordBody::Stable { .. }
            | RecordBody::Compaction { macs: Some(_), .. }
    );
    let sealed = if checkpoint {
        #[cfg(debug_assertions)]
        assert_graph_version_rule(required, open.as_bytes());
        #[cfg(not(debug_assertions))]
        let _ = required;
        let (covered, _) = Record::checkpoint_mac_split(open.as_bytes()).ok_or(NO_ROOM)?;
        let mac = checkpoint_mac_linked(key, covered, link.as_ref());
        Record::seal_encoded(open, &mac).ok_or(NO_ROOM)?
    } else if stamped {
        let (covered, _) = Record::record_mac_split(open.as_bytes()).ok_or(NO_ROOM)?;
        let mac = record_mac(key, covered, chained(link).as_ref());
        Record::seal_record_encoded(open, &mac).ok_or(NO_ROOM)?
    } else {
        open
    };
    let tag = mac_tag(Some(kind_of(rec)), sealed.as_bytes());
    Ok((sealed, tag))
}

/// THE RULE, held in test and debug builds at every writer that seals a
/// checkpoint record (the checkpoint writers' seal, a purge's or a reseal's rewrite): a graph
/// section is written at version 2 ONLY under a header carrying `CHECKPOINT_FLOOR` (`required`,
/// the bits of the header the record is sealed under); `open` is the record's bytes. A record with
/// no graph section passes.
#[cfg(debug_assertions)]
pub(crate) fn assert_graph_version_rule(required: u64, open: &[u8]) {
    let v2 = matches!(found_version(open), Ok(Some(v)) if v.has_floor());
    assert!(
        !v2 || required & CHECKPOINT_FLOOR != 0,
        "WRITER-VERSION: a version 2 graph section sealed under a header without CHECKPOINT_FLOOR"
    );
}

/// A record's bytes made with its relay update, for the position and epoch named (the paired encoder).
pub(crate) type EncodedRecord = Option<(ApplyPos, Epoch, Canonical)>;

impl Store {
    pub(crate) fn new(key: DigestKey, limits: Limits, epoch: Epoch, header: StoreHeader) -> Store {
        Store::new_with(key, limits, epoch, header, Mutant::NONE)
    }

    /// [`Store::new`] with a planted bug (the writer's side of the key-check mutants). The
    /// header's key check value is the document key's.
    pub(crate) fn new_with(
        key: DigestKey,
        limits: Limits,
        epoch: Epoch,
        header: StoreHeader,
        mutant: Mutant,
    ) -> Store {
        let header = header.with_key_check(check_value(&key, mutant));
        let mut s = Store::empty(key, limits, epoch, header);
        let rec = Record::new(epoch, RecordBody::Header(s.header.clone()));
        let crc = encode::record(&rec, &limits)
            .map(|c| crc_of(c.as_bytes()))
            .unwrap_or(0);
        s.keep(&rec, crc);
        s
    }

    fn empty(key: DigestKey, limits: Limits, epoch: Epoch, header: StoreHeader) -> Store {
        let mac_key = mac_key_of(&key, None);
        let mut s = Store {
            epoch,
            header,
            graph: Graph::new(key),
            index: RecordTable::default(),
            last_non_log_stable: 0,
            index_commit: [0; 32],
            names: RootNames::default(),
            bare_logs: 0,
            #[cfg(feature = "unstable-history-archive")]
            cut_anchor: std::sync::Mutex::default(),
            #[cfg(feature = "unstable-history-archive")]
            pending_purges: Vec::new(),
            #[cfg(feature = "unstable-history-archive")]
            purges_taken: Vec::new(),
            #[cfg(feature = "unstable-history-archive")]
            ckpt_ceiling: None,
            #[cfg(feature = "unstable-history-archive")]
            log_over: None,
            #[cfg(feature = "unstable-history-archive")]
            ckpt_grown: purge_room::Grown::default(),
            limits,
            load_raise: None,
            write_mutant: Mutant::NONE,
            pending: purge::Targets::new(),
            credit: 0,
            ckpt_records: 0,
            ckpt_decoded: Vec::new(),
            replay_decoded: ReplayKept::default(),
            text_note: purge::TextNote::default(),
            undo: crate::graph::undo::FrontierUndo::default(),
            line_checked: false,
            own_edit: false,
            own_body: None,
            step9: None,
            mac_key,
            pset_root: None,
            last_purge: ApplyPos::ZERO,
            settled_through: ApplyPos::ZERO,
            runs_taken: 0,
            runs_settled: 0,
            adopted: 0,
            forked: None,
            links: None,
            loaded_links: None,
            s_record: 0,
            s_frontier: Vec::new(),
            s_advances: Vec::new(),
            s_start: Vec::new(),
            doc_bytes: 0,
            ckpt_bytes: None,
            tail: None,
        };
        s.sync_pset_key();
        s
    }

    /// The graph's persistent-set key (the engine takes its randomness from its caller: its store
    /// SECRET with the nonce): HMAC under this store's root (from its secret) over the header's
    /// nonce. A store with no secret (test and fuzz builds only) keys from the nonce alone; so does
    /// a test-only bug, for every store. Called wherever the header, the graph or the
    /// root is replaced.
    pub(crate) fn sync_pset_key(&mut self) {
        self.graph.pset_key = match &self.pset_root {
            Some(root) if !false => pset_key_of(root, &self.header.nonce),
            _ => crate::graph::pset::PSetKey::from_nonce(self.header.nonce),
        };
    }

    /// Take record `rec` (stored checksum `crc`) as the next index entry.
    fn keep(&mut self, rec: &Record, crc: u32) {
        let k = kept_for_index(rec, crc, &mut self.names);
        self.step_watermarks(self.index.len() as u64, k.crc, k.kind);
        self.index.push(k);
        // the chain steps with every record taken (one HMAC), so the next record's link is at hand
        self.advance_links();
    }

    /// The O(1) index summaries stepped for record `j` (checksum `crc`, kind `kind`), pushed next.
    fn step_watermarks(&mut self, j: u64, crc: u32, kind: KeptKind) {
        self.last_non_log_stable = non_log_stable_step(self.last_non_log_stable, j, kind);
        // (test builds: planted CommitSkipsPushStep leaves the commit where it was)
        if !self.write_mutant.is(StoreMutant::CommitSkipsPushStep) {
            self.index_commit = index_commit_step(&self.index_commit, j, crc, kind);
        }
    }

    /// The index summaries recomputed over the whole index, O(records): after a rewrite of the
    /// index (`replace_prefix`, `set_crc`), never on the edit path.
    fn recommit(&mut self) {
        (self.last_non_log_stable, self.index_commit) = self.scan_sums();
    }

    /// The index summaries as a walk over the whole index finds them, O(records).
    fn scan_sums(&self) -> IndexSums {
        let (mut w, mut c) = (0, [0; 32]);
        let mut walk = self.index.kind_walk();
        for j in 0..self.index.len() {
            if let (Some(kind), Some(crc)) = (walk.kind(j), self.index.crc(j)) {
                w = non_log_stable_step(w, j as u64, kind);
                c = index_commit_step(&c, j as u64, crc, kind);
            }
        }
        (w, c)
    }

    /// The index commit: [`index_commit_step`] over every index entry, O(1).
    pub(crate) fn index_commit(&self) -> [u8; 32] {
        self.index_commit
    }

    /// The chain stepped to the last record taken.
    fn advance_links(&mut self) {
        let last = (self.index.len() as u64).saturating_sub(1);
        if let (Some(l), Some(k)) = (self.links.as_mut(), self.mac_key.as_ref()) {
            l.advance(k, last);
        }
    }

    /// This store's chain made again from record 0 as it has it now ([`Store::header_record`]),
    /// stepped to the last record taken: after the secret is set, a restamp, or an adopted cut.
    fn relink(&mut self) {
        let record0 = self.header_record().ok();
        self.links = record0.and_then(|r| {
            Links::of(
                self.mac_key.as_ref(),
                is_stamped(&self.header),
                r.as_bytes(),
            )
        });
        self.advance_links();
    }

    /// Whether this is a stamped-log store (required bit 3): its log records are `0x06`.
    pub(crate) fn stamped(&self) -> bool {
        is_stamped(&self.header)
    }

    /// The link record `j ≥ 1` of this store is sealed with (`link_{j−1}`); `None` without a
    /// chain. A checkpoint's MAC covers it as it is; a stamped record's as [`chained`] gives it.
    fn link_before(&self, j: u64) -> Option<[u8; 32]> {
        let (links, key) = (self.links.as_ref()?, self.mac_key.as_ref()?);
        Some(links.at(key, j.checked_sub(1)?))
    }

    /// [`Store::link_before`] for a walk over rising records, which owns `carried`: each link is
    /// stepped from the one before it. The store's own chain isn't changed.
    pub(crate) fn link_carried(&self, j: u64, carried: &mut CarriedLink) -> Option<[u8; 32]> {
        let (links, key) = (self.links.as_ref()?, self.mac_key.as_ref()?);
        Some(links.at_carried(key, j.checked_sub(1)?, carried))
    }

    /// Test builds: the store's whole state as text, every field by name, for `Doc::state_digest`
    /// and the rows that compare one store's state to another's. Its destructure has no `..`, so a
    /// field added to `Store` doesn't compile until it is added here. `mac_key` shows only whether
    /// there is one and the link chains go through `Links`' redacting `Debug`: key bytes stay out.
    /// (Also under `fuzzing`, for `state_digest`: without the test-only `full` and `walk_raw`.)
    #[cfg(fuzzing)]
    pub(crate) fn state_form(&self) -> String {
        let Store {
            epoch,
            header,
            graph,
            index,
            last_non_log_stable,
            index_commit,
            names,
            bare_logs,
            limits,
            load_raise,
            write_mutant,
            pending,
            credit,
            ckpt_records,
            ckpt_decoded,
            line_checked,
            own_edit,
            step9,
            mac_key,
            pset_root,
            last_purge,
            settled_through,
            runs_taken,
            runs_settled,
            adopted,
            forked,
            links,
            loaded_links,
            s_record,
            s_frontier,
            s_advances,
            s_start,
            doc_bytes,
            ckpt_bytes,
            replay_decoded,
            // a load's scratch (S7's note of the text its records hold), emptied when its pass
            // ends: in no digest
            text_note: _,
            // local fault bookkeeping, in no digest
            undo: _,
            // one own append's body, handed back inside it, in no digest
            own_body: _,
            // a cut's scratch, in no digest: every cut sets it before its record 0 reads it, and
            // nothing else does
            #[cfg(feature = "unstable-history-archive")]
                cut_anchor: _,
            // host storage: the purges in progress its records hold (their targets in `pending`)
            #[cfg(feature = "unstable-history-archive")]
                pending_purges: _,
            // host storage: the purges its records since the checkpoint hold (ids and positions)
            #[cfg(feature = "unstable-history-archive")]
                purges_taken: _,
            // host storage: record 1's size with the room its purges may need, measured once
            #[cfg(feature = "unstable-history-archive")]
                ckpt_ceiling: _,
            // host storage: the log records that need more than the limit for their purges, as loaded
            #[cfg(feature = "unstable-history-archive")]
                log_over: _,
            #[cfg(feature = "unstable-history-archive")]
                ckpt_grown: _,
            // E1018: the last record's seal, what the records hold, in no digest
            tail: _,
        } = self;
        let mac_key = if mac_key.is_some() {
            "Some(..)"
        } else {
            "None"
        };
        let pset_root = if pset_root.is_some() {
            "Some(..)"
        } else {
            "None"
        };
        let test_only = String::new();
        format!(
            "Store {{ epoch: {epoch:?}, header: {header:?}, graph: {graph:?}, index: {index:?}, last_non_log_stable: {last_non_log_stable:?}, index_commit: {index_commit:?}, names: {names:?}, bare_logs: {bare_logs:?}, \
             limits: {limits:?}, load_raise: {load_raise:?}, \
             write_mutant: {write_mutant:?}, pending: {pending:?}, credit: {credit:?}, ckpt_records: {ckpt_records:?}, ckpt_decoded: {ckpt_decoded:?}, \
             line_checked: {line_checked:?}, own_edit: {own_edit:?}, step9: {step9:?}, mac_key: {mac_key}, pset_root: {pset_root}, last_purge: {last_purge:?}, settled_through: {settled_through:?}, runs_taken: {runs_taken:?}, \
             runs_settled: {runs_settled:?}, adopted: {adopted:?}, forked: {forked:?}, links: {links:?}, loaded_links: {loaded_links:?}, s_record: {s_record:?}, \
             s_frontier: {s_frontier:?}, s_advances: {s_advances:?}, s_start: {s_start:?}, doc_bytes: {doc_bytes:?}, ckpt_bytes: {ckpt_bytes:?}, replay_decoded: {replay_decoded:?}{test_only} }}"
        )
    }

    /// [`Store::link_before`] for a record as the host's store holds it: after a restamp, under
    /// the chain it was loaded with, until the host rewrites the store.
    fn loaded_link_before(&self, j: u64) -> Option<[u8; 32]> {
        match (&self.loaded_links, self.mac_key.as_ref()) {
            (Some(l), Some(key)) => Some(l.at(key, j.checked_sub(1)?)),
            _ => self.link_before(j),
        }
    }

    /// A stamped log or S record's MAC as record `j` (`MAC_j`, over every byte of `entry` before
    /// the MAC and `link`: `link_{j−1}` of the chain it is sealed in). With no MAC key: all zero in
    /// test builds (the store-level tests' stores with no secret); a release build refuses
    /// (`MPCE-E566`: a bit-3 store requires a secret, the defensive check behind `Doc::new`'s).
    fn stamped_mac_linked(
        &self,
        entry: &[u8],
        link: Option<[u8; 32]>,
    ) -> Result<[u8; crate::codec::RECORD_MAC_BYTES], Refusal> {
        let (covered, _) = Record::record_mac_split(entry).ok_or(Refusal::Invariant {
            name: "a stamped record without room for its MAC",
        })?;
        match self.mac_key.as_ref() {
            Some(k) => Ok(record_mac(k, covered, chained(link).as_ref())),
            None if test_build!() => Ok([0; crate::codec::RECORD_MAC_BYTES]),
            None => Err(Refusal::StoreSecretMissing),
        }
    }

    /// `open` (an encoded stamped log or S record, its MAC all zero) sealed as record `j`.
    fn seal_stamped(&self, open: Canonical, j: u64) -> Result<Canonical, Refusal> {
        self.seal_stamped_under(open, self.link_before(j))
    }

    /// [`Store::seal_stamped`] under `link` (`link_{j−1}`).
    fn seal_stamped_under(
        &self,
        open: Canonical,
        link: Option<[u8; 32]>,
    ) -> Result<Canonical, Refusal> {
        let mac = self.stamped_mac_linked(open.as_bytes(), link)?;
        Record::seal_record_encoded(open, &mac).ok_or(Refusal::Invariant {
            name: "a stamped record without room for its MAC",
        })
    }

    /// [`Store::stamped_mac_ok`] under `link` (`link_{j−1}`, which the caller stepped to): the
    /// un-purge scan's, which walks the chain once. The same checks otherwise.
    fn stamped_mac_ok_under(&self, j: u64, entry: &[u8], link: Option<[u8; 32]>) -> bool {
        #[cfg(fuzzing)]
        if MAC_SKIPPED.with(|c| c.get()) {
            return true;
        }
        let Some(key) = self.mac_key.as_ref() else {
            return true;
        };
        // `j` names the record only to the test builds' count of MAC passes
        let _ = j;
        lp_count!(CMacs, 1);
        lp_count!(CMacBytes, entry.len());
        Record::record_mac_split(entry)
            .is_some_and(|(covered, mac)| record_mac_ok(key, covered, chained(link).as_ref(), mac))
    }

    /// Whether `entry` (a stamped log or S record read at index `j`) carries its MAC: under the chain
    /// the host's store was loaded with. With no MAC key (test and fuzz builds' stores with no
    /// secret) there is nothing to verify under, as for a checkpoint.
    fn stamped_mac_ok(&self, j: u64, entry: &[u8]) -> bool {
        #[cfg(fuzzing)]
        if MAC_SKIPPED.with(|c| c.get()) {
            return true;
        }
        let Some(key) = self.mac_key.as_ref() else {
            return true;
        };
        lp_count!(CMacs, 1);
        lp_count!(CMacBytes, entry.len());
        Record::record_mac_split(entry).is_some_and(|(covered, mac)| {
            record_mac_ok(
                key,
                covered,
                chained(self.loaded_link_before(j)).as_ref(),
                mac,
            )
        })
    }

    /// A change's record at `(at, epoch)`: a stamped log record naming the latest S record (0, "no
    /// S yet", before the first) in a stamped-log store, a plain one otherwise.
    pub(crate) fn log_record(&self, at: ApplyPos, epoch: Epoch, body: Body) -> Record {
        if self.stamped() {
            Record::new(
                epoch,
                RecordBody::StampedLog {
                    at,
                    stable: self.named_s(),
                    body,
                },
            )
        } else {
            Record::new(epoch, RecordBody::Log { at, body })
        }
    }

    /// The S record a stamped log record written now names: the latest (`s_record`; 0, "no S yet",
    /// before the first). Under a test-only bug: the S record before the latest, when there is
    /// one, which a load refuses (`MPCE-E579`) and a cut that doesn't keep it can't adopt
    /// (`MPCE-E581`).
    fn named_s(&self) -> RecordIndex {
        if false {
            let older = (1..self.s_record).rev().find(|&k| {
                matches!(
                    usize::try_from(k).ok().and_then(|k| self.index.kind(k)),
                    Some(KeptKind::Stable)
                )
            });
            if let Some(k) = older {
                return RecordIndex(k);
            }
        }
        RecordIndex(self.s_record)
    }

    /// The relay update and the record of the change `body` at `(at, epoch)`, from one encoding of
    /// their shared sections (`encode::update_and_log_record`): in a stamped-log store the stamped
    /// form, sealed as this store's next record (`MPCE-E566` with no store secret). `from`: `None`
    /// for a body built here (an edit, or anything else that isn't [`AsDecoded`]), whose update is
    /// decoded back in every build.
    pub(crate) fn encode_change(
        &self,
        body: &Body,
        at: ApplyPos,
        epoch: Epoch,
        limits: &Limits,
        from: Option<AsDecoded>,
    ) -> Result<(Canonical, Canonical), Refusal> {
        let origin = from.map_or(encode::BodyOrigin::Built, |d| {
            encode::BodyOrigin::AsDecoded {
                wire_bytes: d.wire_bytes,
            }
        });
        if !self.stamped() {
            return encode::update_and_log_record_from(body, at, epoch, limits, origin)
                .map_err(Refusal::Decode);
        }
        // the checksum is the seal's alone (written over the MAC): one pass, not two
        let (update, open) = encode::update_and_open_stamped_log_record(
            body,
            at,
            self.named_s(),
            epoch,
            limits,
            origin,
        )
        .map_err(Refusal::Decode)?;
        Ok((update, self.seal_stamped(open, self.index.len() as u64)?))
    }

    /// [`Store::encode_change`]'s record, with no update written: single-replica mode, where nobody is
    /// sent one. A refusal says only that the body isn't one the short way takes.
    pub(crate) fn encode_record_alone(
        &self,
        body: &Body,
        at: ApplyPos,
        epoch: Epoch,
        limits: &Limits,
    ) -> Result<Canonical, Refusal> {
        let stable = self.stamped().then(|| self.named_s());
        let record = encode::log_record_alone(body, at, stable, epoch, limits);
        let record = record.map_err(Refusal::Decode)?;
        match stable {
            Some(_) => self.seal_stamped(record, self.index.len() as u64),
            None => Ok(record),
        }
    }

    /// The record index's heap bytes (for the meter), O(1): its entries, the log positions,
    /// the inserts and the root names.
    pub(crate) fn index_heap_bytes(&self) -> u64 {
        (self.index.heap_bytes() + self.names.heap) as u64
    }

    /// The heap of the store's own fields beside its index, exactly (the meter split): the
    /// header's extensions (the vector and each one's bytes, by capacity), the
    /// MAC link chain and the one loaded before a restamp (`Links::heap_bytes`), and the S record's
    /// frontier (by capacity). The fields left out hold no heap between calls: `pending` is
    /// emptied by the rewrite it waits for, `ckpt_decoded`, `s_advances` and `s_start` are drained by
    /// the load that fills them, `step9` is set only for one append, and the rest are inline.
    pub(crate) fn fields_heap_bytes(&self) -> u64 {
        let ext = self.header.ext.capacity() * size_of::<crate::codec::format::HeaderExt>()
            + self
                .header
                .ext
                .iter()
                .map(|e| e.value.capacity())
                .sum::<usize>();
        let links = self.links.as_ref().map_or(0, Links::heap_bytes)
            + self.loaded_links.as_ref().map_or(0, Links::heap_bytes);
        ext as u64 + links + (self.s_frontier.capacity() * size_of::<EventId>()) as u64
    }

    /// `Engine::cut`: `header` and `records` (record 1 and its parts, sealed) as
    /// the new store's first records, with their index entries (`text`: what they need of record
    /// 1's text part, so no record is decoded again and the body isn't held a second time) and this
    /// store's fork proof, if it is still an unchanged fork. `header_body` is what the store's
    /// header becomes when the cut is adopted.
    pub(crate) fn make_cut(
        &self,
        text: CutText,
        header_body: StoreHeader,
        header: Canonical,
        records: Vec<Canonical>,
        owed: SettledDigests,
    ) -> Result<crate::history::Cut, Refusal> {
        let at = text.at;
        let settled = owed
            .into_iter()
            .filter(|((a, s), _)| {
                self.graph.entry_of(RawId::new(*a, *s)).is_some_and(|e| {
                    e.start == *s && e.at <= at && e.content == ContentDigest::Owed
                })
            })
            .collect();
        let mut names = self.names.clone();
        let mut kept = Vec::with_capacity(records.len() + 1);
        kept.push(kept_of(
            &Record::new(self.epoch, RecordBody::Header(header_body.clone())),
            crc_of(header.as_bytes()),
            &mut names,
        ));
        for (i, r) in records.iter().enumerate() {
            let crc = crc_of(r.as_bytes());
            kept.push(if i == 0 {
                // as `keep`: a purge reads back from record 1
                for name in &text.root_names {
                    names.intern(name);
                }
                Kept {
                    kind: KeptKind::Checkpoint { at },
                    epoch: self.epoch,
                    crc,
                    inserts: Vec::new(),
                }
            } else {
                Kept {
                    kind: KeptKind::CheckpointPart { index: i as u64 },
                    epoch: self.epoch,
                    crc,
                    inserts: Vec::new(),
                }
            });
        }
        let ckpt_records = records.len() as u64;
        // the S record a cut keeps (`Store::cut_s_record`), right after the checkpoint's records
        let mut s_record = 0;
        let mut s_from = 0;
        let mut s_sealed = None;
        if let Some((rec, sealed)) = self.cut_s_record(header.as_bytes(), ckpt_records + 1)? {
            kept.push(kept_of(&rec, crc_of(sealed.as_bytes()), &mut names));
            s_record = ckpt_records + 1;
            s_from = self.s_record;
            s_sealed = Some(sealed);
        }
        let mut all = Vec::with_capacity(records.len() + 2);
        all.push(header);
        all.extend(records);
        all.extend(s_sealed);
        let proof = self
            .forked
            .filter(|p| p.at == at && p.records == self.index.len());
        let ckpt_bytes = text.doc_bytes;
        Ok(crate::history::Cut {
            records: all,
            at,
            kept,
            names,
            settled,
            runs_taken: self.runs_taken,
            proof,
            header: header_body,
            ckpt_records,
            s_record,
            s_from,
            doc_bytes: (self.doc_bytes, ckpt_bytes),
            compaction_units: 0,
            compacted: None,
            retired: None,
            #[cfg(feature = "unstable-history-archive")]
            archive_segment: None,
            #[cfg(feature = "unstable-history-archive")]
            ckpt_ceiling: None,
            #[cfg(feature = "unstable-history-archive")]
            ckpt_grown: purge_room::Grown::default(),
        })
    }

    /// The S record a cut keeps, as record `j` of the new generation whose record 0 is `header` (its
    /// bytes): the one place both `Engine::cut` and `Engine::checkpoint_cut` take it from. A
    /// stamped-log store whose S has moved: an S record holding
    /// the latest S record's frontier, sealed with its chained MAC for index `j` under the new
    /// generation's chain (`link_{j−1}` depends only on record 0 and the index). `None` for a store
    /// whose S never moved or one without stamped log records: their cuts keep no S record.
    ///
    /// Why the latest S record is enough (the cut's S-record retention rests on it): a stamped
    /// log record names the store's `s_record` when it is written, and
    /// `s_record` only rises. `Engine::cut` keeps only the records taken since the fork, and
    /// `checkpoint_cut` keeps none. So every kept record names either the S record that was latest
    /// at the fork (kept here) or a later one (kept itself, past the cut).
    pub(crate) fn cut_s_record(
        &self,
        header: &[u8],
        j: u64,
    ) -> Result<Option<(Record, Canonical)>, Refusal> {
        // a test-only bug: the cut keeps no S record, so a record it keeps names one it dropped
        // (`MPCE-E581` at adoption)
        if !self.stamped() || self.s_frontier.is_empty() || false {
            return Ok(None);
        }
        let rec = Record::new(
            self.epoch,
            RecordBody::Stable {
                frontier: self.s_frontier.clone(),
            },
        );
        let open = encode::record(&rec, &self.limits).map_err(Refusal::Decode)?;
        let before = j.checked_sub(1).ok_or(Refusal::Invariant {
            name: "an S record at index 0",
        })?;
        let link = match (
            Links::of(self.mac_key.as_ref(), true, header),
            self.mac_key.as_ref(),
        ) {
            (Some(l), Some(k)) => Some(l.at(k, before)),
            _ => None,
        };
        let mac = self.stamped_mac_linked(open.as_bytes(), link)?;
        let sealed = Record::seal_record_encoded(open, &mac).ok_or(Refusal::Invariant {
            name: "a stamped record without room for its MAC",
        })?;
        Ok(Some((rec, sealed)))
    }

    /// The chain this store's records are sealed under, copied for a Swap build: what its
    /// catch-up verifies the old generation's records with, off the edit
    /// path. Two `Links` (each an `Arc` and two links), no record.
    pub(crate) fn swap_chain(&self) -> SwapChain {
        SwapChain {
            links: self.links.clone(),
            loaded_links: self.loaded_links.clone(),
        }
    }

    /// The old chain's link a Swap's first catch-up starts from:
    /// `link_{covered−1}` of `chain` (the build's copy of the old generation's chain), stepped
    /// ONCE here under this store's secret (the one [`Store::swap_reseal`] verifies under), then
    /// carried from round to round.
    pub(crate) fn swap_old_link(&self, chain: &SwapChain, covered: u64) -> CarriedLink {
        let mut c = CarriedLink::default();
        let _ = chain.link_before(self.mac_key.as_ref(), covered, &mut c);
        c
    }

    /// The new generation's chain (this store's, a staged generation's load), to seal catch-up
    /// records with.
    pub(crate) fn swap_links(&self) -> Option<Links> {
        self.links.clone()
    }

    /// The Swap's catch-up step on the staged generation's store
    /// (`self`, its chain and secret): old record `j` read from `old` and re-sealed as record `at`
    /// of the new generation, as [`Store::reseal_kept`] does, but off the edit path: its MAC is
    /// verified under the OLD chain (`old_chain`, the build's copy: `MPCE-E575`); an archive's
    /// record or a purge in progress is the load's `MPCE-E577`, judged first; it is no
    /// Log/Stable record (`MPCE-E568`: a purge since the build); and its checksum and kind are
    /// RETURNED, for the Stage C check against the live index (`MPCE-E563`), as this store's index
    /// doesn't hold them. `links` is the new chain, stepped forward to `link_{at−1}`. The old
    /// chain's link is carried in `old_chain.1` (the walk's copy).
    pub(crate) fn swap_reseal(
        &self,
        old: &dyn RecordSource,
        old_chain: OldChainWalk<'_>,
        j: u64,
        links: Option<&mut Links>,
        at: u64,
        s_map: &dyn Fn(u64) -> Option<u64>,
    ) -> Result<SwapResealed, Refusal> {
        self.reseal_taken(old, old_chain, j, links, at, s_map, false)
    }

    /// [`Store::swap_reseal`]'s body. With `pending_ok` (an archiving purge's catch-up alone,
    /// `Store::purge_reseal`) a purge in progress (record kind `0x09`) is taken too: verified and
    /// sealed as the other chained records are, its body as it was.
    #[allow(clippy::too_many_arguments)]
    fn reseal_taken(
        &self,
        old: &dyn RecordSource,
        old_chain: OldChainWalk<'_>,
        j: u64,
        links: Option<&mut Links>,
        at: u64,
        s_map: &dyn Fn(u64) -> Option<u64>,
        pending_ok: bool,
    ) -> Result<SwapResealed, Refusal> {
        let record = RecordIndex(j);
        let entry =
            swph_acc!("reseal.read", old.read(record)).ok_or(Refusal::StoreCorrupt { record })?;
        let crc = crc_of(&entry);
        let mut it = swph_acc!(
            "reseal.decode",
            self.decode_entry(j as usize, &entry, false)?
        )
        .into_iter();
        let mut rec = match (it.next(), it.next()) {
            (Some(r), None) => r,
            _ => return Err(Refusal::StoreCorrupt { record }),
        };
        // E577, the load's one refusal for this shape: an archive's record or a purge in
        // progress is never a live store's record (the load refuses one so), so one read here is a
        // source changed since the load. Refused before its kind is judged or its MAC checked
        #[cfg(feature = "unstable-history-archive")]
        let pending = pending_ok && matches!(rec.body, RecordBody::PurgePending(_));
        #[cfg(not(feature = "unstable-history-archive"))]
        let pending = pending_ok;
        #[cfg(feature = "unstable-history-archive")]
        if !pending
            && matches!(
                rec.body,
                RecordBody::Archive(_) | RecordBody::PurgePending(_)
            )
        {
            return Err(Refusal::RecordKindMismatch { record });
        }
        let kind = kind_of(&rec);
        if !pending && !matches!(kind, KeptKind::Log { .. } | KeptKind::Stable) {
            return Err(Refusal::CutPurgePending);
        }
        let sealed = pending
            || matches!(
                rec.body,
                RecordBody::StampedLog { .. } | RecordBody::Stable { .. }
            );
        if (matches!(rec.body, RecordBody::Log { .. }) && self.stamped())
            || (sealed && !self.stamped())
        {
            return Err(Refusal::RecordKindMismatch { record });
        }
        if sealed
            && !false
            && !swph_acc!(
                "reseal.old_mac_incl_link",
                self.stamped_mac_ok_under(
                    j,
                    &entry,
                    swph_acc!(
                        "reseal.old_link_at",
                        old_chain
                            .0
                            .link_before(self.mac_key.as_ref(), j, old_chain.1)
                    ),
                )
            )
        {
            return Err(Refusal::RecordMac { record });
        }
        if let RecordBody::StampedLog { stable, .. } = &mut rec.body {
            stable.0 = s_map(stable.0).ok_or(Refusal::CheckpointDropsSRecord { record })?;
        }
        let open = encode::record(&rec, &self.limits).map_err(|_| Refusal::Invariant {
            name: "a record read back re-encodes",
        })?;
        if !sealed {
            return Ok((open, crc, kind));
        }
        let link = match (links, self.mac_key.as_ref()) {
            (Some(l), Some(k)) => {
                let before = at.checked_sub(1).ok_or(Refusal::Invariant {
                    name: "a kept record at index 0",
                })?;
                swph_acc!("reseal.new_link_advance", l.advance(k, before));
                Some(swph_acc!("reseal.new_link_at", l.at(k, before)))
            }
            _ => None,
        };
        let mac = swph_acc!(
            "reseal.new_mac",
            self.stamped_mac_linked(open.as_bytes(), link)?
        );
        let sealed = Record::seal_record_encoded(open, &mac).ok_or(Refusal::Invariant {
            name: "a stamped record without room for its MAC",
        })?;
        Ok((sealed, crc, kind))
    }

    /// The Swap's incremental replay on the staged generation's store
    /// (`self`, loaded): record `i`, a catch-up or delta record this store's chain re-sealed
    /// (`sealed`), taken as a load's pass takes it (`Mode::Load`: an S record moves S and leaves
    /// its advance for [`Store::take_s_advances`]). The decoded record, for the replay. `MPCE-E568`
    /// on a record that is no change or S record, or a purge; nothing is taken on a refusal.
    pub(crate) fn swap_take(
        &mut self,
        i: u64,
        sealed: &Canonical,
        src: &dyn RecordSource,
    ) -> Result<Record, Refusal> {
        if self.index.len() as u64 != i {
            return Err(check(i));
        }
        let bytes = sealed.as_bytes();
        let mut it = self.decode_entry(i as usize, bytes, false)?.into_iter();
        let rec = match (it.next(), it.next()) {
            (Some(r), None) => r,
            _ => return Err(check(i)),
        };
        let change_or_s = matches!(
            rec.body,
            RecordBody::Log { .. } | RecordBody::StampedLog { .. } | RecordBody::Stable { .. }
        );
        if !change_or_s || purge_targets_of(&rec.body).is_some() {
            return Err(Refusal::CutPurgePending);
        }
        let kept = rec.clone();
        self.take(
            i,
            rec,
            bytes.len() as u64,
            Taken::Read(crc_of(bytes), TailSeal::bytes(bytes)),
            Mutant::NONE,
            Mode::Load,
            src,
        )?;
        // as after a load's pass: nothing kept for a second pass
        self.replay_decoded = ReplayKept::default();
        self.end_text_note();
        Ok(kept)
    }

    /// Stage C's check of the catch-up records, under the lock and
    /// in memory: each recorded `(index, checksum, kind)` against the live index (`MPCE-E563`
    /// naming the first that differs: another record than the one the host's store took).
    pub(crate) fn swap_batch_held(&self, caught: &[(u64, u32, KeptKind)]) -> Result<(), Refusal> {
        for &(j, crc, kind) in caught {
            let i = j as usize;
            if self.index.crc(i) != Some(crc) || self.index.kind(i) != Some(kind) {
                return Err(check(j));
            }
        }
        Ok(())
    }

    /// Stage C's check of the catch-up records in O(delta): `commit`, the
    /// build's index commit over the old generation's records `0..covered` (the job's snapshot
    /// stepped over each caught-up record's `(index, checksum, kind)`), stepped over this index's
    /// entries from `covered` on and compared with this store's index commit. Only when they
    /// differ are the caught-up records scanned ([`Store::swap_batch_held`]), naming the first
    /// that differs with the same `MPCE-E563`; a difference no caught-up record shows is a fault
    /// (`Invariant`). With `fold_delta` false (the delta past the stage's threshold, refused
    /// next) the scan runs as it did, so the refusal and its order are unchanged.
    pub(crate) fn swap_caught_held(
        &self,
        commit: &[u8; 32],
        covered: u64,
        caught: &[crate::history::CaughtEntry],
        fold_delta: bool,
    ) -> Result<(), Refusal> {
        if !fold_delta {
            return self.swap_batch_held(caught);
        }
        let mut c = *commit;
        let mut walk = self.index.kind_walk();
        for j in covered as usize..self.index.len() {
            match (walk.kind(j), self.index.crc(j)) {
                (Some(kind), Some(crc)) => c = index_commit_step(&c, j as u64, crc, kind),
                _ => return Err(check(j as u64)),
            }
        }
        if c == self.index_commit {
            return Ok(());
        }
        self.swap_batch_held(caught)?;
        Err(Refusal::Invariant {
            name:
                "a Swap's index commit differs from the live index's, every caught-up record held",
        })
    }

    /// `Engine::adopt_cut`'s first checks, writing nothing: the cut's proof (`MPCE-E188`), then a
    /// purge since the cut's position or one whose rewrite isn't finished (`MPCE-E568`). The
    /// records the cut replaces, when both pass. `Doc::adopt_cut` asks them before the purge
    /// window's barrier too: both stay true after the switch, so they win over `MPCE-E584`.
    pub(crate) fn adopt_cut_checks(&self, cut: &crate::history::Cut) -> Result<usize, Refusal> {
        let n = cut
            .proof
            .filter(|p| {
                p.replica == self.graph.replica
                    && p.adopted == self.adopted
                    && p.at == cut.at
                    && p.records <= self.index.len()
            })
            .map(|p| p.records)
            .ok_or(Refusal::WrongReplica)?;
        // the checkpoint holds what a purge after it erased, and a marker names records by the
        // indices this replaces: any record from `n` on that is neither a log nor an S record,
        // asked of the watermark in O(1)
        let purge_pending = !self.pending.is_empty()
            || self.last_purge > cut.at
            || self.last_non_log_stable > n as u64;
        if purge_pending
            && !self.write_mutant.is(StoreMutant::AdoptIgnoresPendingPurge)
            && !self.write_mutant.is(StoreMutant::AdoptKeepsCutDigests)
        {
            return Err(Refusal::CutPurgePending);
        }
        // MPCE-E1010: the new record 1 with the room its purges may need, as the cut measured it
        #[cfg(feature = "unstable-history-archive")]
        purge_room::fits(cut.ckpt_ceiling, &self.limits)?;
        Ok(n)
    }

    /// `Engine::adopt_cut` (the re-seal): whole or nothing.
    /// `old` is the host's store as it stands, the old generation: each record past the cut is read
    /// back from it and verified under the OLD chain at its OLD index (`MPCE-E575` naming it), then
    /// re-sealed for its index in the new generation, under that generation's chain (its record 0 is
    /// the cut's header). Nothing of the old generation before the cut is read. The graph is
    /// untouched: the changes it holds are the generation's.
    pub(crate) fn adopt_cut(
        &mut self,
        cut: &mut crate::history::Cut,
        old: &dyn RecordSource,
    ) -> Result<crate::history::CutAdopted, Refusal> {
        self.adopt_with(cut, old)
    }

    /// The Swap's Stage C checks on the store, under the lock,
    /// writing nothing: [`Store::adopt_cut`]'s first checks ([`Store::adopt_cut_checks`]: the
    /// cut's proof `MPCE-E188`, a purge `MPCE-E568`) and the old generation's length against the
    /// live index (`MPCE-E563`). `caught` is the records the Swap re-sealed off the edit path
    /// (every catch-up and delta record): with the cut's records they must be the live index's,
    /// and the caught-up store (`new_len` records) the cut's kept records and them. The records
    /// the cut drops and keeps.
    pub(crate) fn swap_stage_checks(
        &self,
        cut: &crate::history::Cut,
        old: &dyn RecordSource,
        caught: usize,
        new_len: u64,
    ) -> Result<(u64, u64), Refusal> {
        let checks = phase_guard!(AdoptChecks);
        let n = self.adopt_cut_checks(cut)?;
        drop(checks);
        let len = self.index.len() as u64;
        if old.len() != len && !self.write_mutant.is(StoreMutant::AdoptSkipsIndexCheck) {
            return Err(check(old.len().min(len)));
        }
        if n + caught != self.index.len() || new_len != (cut.kept.len() + caught) as u64 {
            return Err(Refusal::Invariant {
                name: "a Swap's caught-up store holds the live store's records",
            });
        }
        Ok((n as u64, len - n as u64))
    }

    /// The Swap's Stage C install, after [`Store::swap_stage_checks`]:
    /// `new`, the caught-up document's store (the staged generation loaded, then every catch-up
    /// and delta record taken: its index, chain, tail and S record are the new generation's),
    /// installed in place of this one. Nothing of this store is settled or rewritten (no
    /// `AdoptSettle`, no `replace_prefix`): its graph and index come back whole, for the host to
    /// drop off the edit path. Only the O(1) live fields [`Store::adopt_cut`] leaves on the live
    /// store are carried onto `new`: the adoption count (one more), the settled position and runs
    /// (`max` with the cut's, as `adopt_cut` sets them), the runs taken, the last purge, the fork
    /// proof, the load raise, the planted bug, the archive anchor, and the graph's live fields
    /// (`Graph::carry_live`; the set key synced to `new`'s header).
    pub(crate) fn swap_stage_install(
        &mut self,
        mut new: Store,
        cut: &crate::history::Cut,
    ) -> SwapInstalled {
        new.adopted = self.adopted + 1;
        new.settled_through = self.settled_through.max(cut.at);
        new.runs_taken = self.runs_taken;
        new.runs_settled = self.runs_settled.max(cut.runs_taken);
        new.last_purge = self.last_purge;
        new.forked = self.forked.take();
        new.load_raise = self.load_raise;
        new.write_mutant = std::mem::replace(&mut self.write_mutant, Mutant::NONE);
        #[cfg(feature = "unstable-history-archive")]
        {
            new.cut_anchor = std::mem::take(&mut self.cut_anchor);
            // measured at the build, and what this store took since, as an adoption has them
            new.ckpt_ceiling = cut.ckpt_ceiling;
            new.ckpt_grown = self.ckpt_grown.since(&cut.ckpt_grown);
        }
        new.graph.carry_live(&self.graph);
        new.sync_pset_key();
        // the last record's seal as the live store holds it, no longer a load's
        new.tail = new.tail.map(TailSeal::unloaded);
        // the index summaries: `new`'s own, stepped at each of its
        // index's pushes as it loaded and took the catch-up and delta records, so they describe
        // the index installed; this store's describe the replaced index and go with it. Nothing
        // here walks either index: the stage's checks before it are O(1) (the watermark) and
        // O(delta) (the commit)
        let replaced = std::mem::replace(self, new);
        (replaced.graph, RetiredIndex(replaced.index))
    }

    /// [`Store::adopt_cut`]: whole or nothing.
    fn adopt_with(
        &mut self,
        cut: &mut crate::history::Cut,
        old: &dyn RecordSource,
    ) -> Result<crate::history::CutAdopted, Refusal> {
        let checks = phase_guard!(AdoptChecks);
        let n = self.adopt_cut_checks(cut)?;
        drop(checks);
        let kept_records = self.index.len() - n;
        // the kept log records (an S record taken since the fork is kept too, and is no log record):
        // one step per kept record, as the re-seal below
        let kept_logs = (n..self.index.len())
            .filter(|&j| matches!(self.index.kind(j), Some(KeptKind::Log { .. })))
            .count();
        // the old generation's length, then each kept record read, verified and re-sealed (the phase
        // keeps its r1.9 name)
        let checksums = phase_guard!(AdoptChecksums);
        let len = self.index.len() as u64;
        if old.len() != len && !self.write_mutant.is(StoreMutant::AdoptSkipsIndexCheck) {
            return Err(check(old.len().min(len)));
        }
        // the new generation's chain from its record 0, the cut's header (the same nonce)
        let record0 = cut.records.first().ok_or(Refusal::Invariant {
            name: "a cut's header record",
        })?;
        let mut links = Links::of(
            self.mac_key.as_ref(),
            is_stamped(&cut.header),
            record0.as_bytes(),
        );
        let base = cut.kept.len();
        let from = n;
        let mut resealed = Vec::with_capacity(self.index.len() - from);
        // a kept stamped log record's S-record index, in the new generation: one
        // taken since the fork moves with the kept records; the fork's latest is the cut's copy;
        // "none yet" stays none only if the cut keeps none. Anything else names an S record the cut
        // didn't keep (`Store::cut_s_record` argues it can't happen): refused, nothing adopted
        let (n64, base64, s_from, s_cut) = (n as u64, base as u64, cut.s_from, cut.s_record);
        // outside test builds, nothing is listed
        macro_rules! note_s_name {
            ($s:expr) => {};
        }
        let s_map = |s: u64| -> Option<u64> {
            note_s_name!(s);
            if s >= n64 {
                Some(s - n64 + base64)
            } else if s == 0 {
                (s_cut == 0).then_some(0)
            } else {
                (s == s_from && s_cut != 0).then_some(s_cut)
            }
        };
        for j in from..self.index.len() {
            resealed.push(self.reseal_kept(
                old,
                j,
                links.as_mut(),
                (base + (j - n)) as u64,
                &s_map,
            )?);
        }
        drop(checksums);
        // every check passed: the entries move here; the sealed records stay in the `Cut`, for the
        // host to free off the edit path
        self.names = std::mem::take(&mut cut.names);
        let revive = self.write_mutant.is(StoreMutant::AdoptKeepsCutDigests);
        phase!(
            AdoptSettle,
            for ((a, s), d) in std::mem::take(&mut cut.settled) {
                count_adopt_settle();
                if revive {
                    self.graph.overwrite_digest(RawId::new(a, s), d);
                } else {
                    self.graph.settle_digest(RawId::new(a, s), d);
                }
            }
        );
        self.settled_through = self.settled_through.max(cut.at);
        self.runs_settled = self.runs_settled.max(cut.runs_taken);
        self.header = std::mem::replace(&mut cut.header, StoreHeader::new());
        // the purges before the cut are finished (`adopt_cut_checks`) and their records dropped
        #[cfg(feature = "unstable-history-archive")]
        self.purges_taken.clear();
        self.sync_pset_key();
        self.ckpt_records = cut.ckpt_records;
        #[cfg(feature = "unstable-history-archive")]
        {
            self.ckpt_ceiling = cut.ckpt_ceiling;
            self.log_over = self.log_over.and_then(|o| o.after_cut(n64, base64));
            self.ckpt_grown = self.ckpt_grown.since(&cut.ckpt_grown);
        }
        // the records the cut replaces held `before`; its checkpoint holds
        // `held` (live text and list and map values: deleted text below the cut goes)
        let (before, held) = cut.doc_bytes;
        self.doc_bytes = self.doc_bytes.saturating_sub(before).saturating_add(held);
        let kept = std::mem::take(&mut cut.kept);
        // the bare log records that stay: `bare_logs` counts from the first log record
        // (log records only: a kept S record is no log record)
        let dropped_logs = self.index.log_count().saturating_sub(kept_logs);
        self.bare_logs = self.bare_logs.saturating_sub(dropped_logs);
        let prior = phase!(AdoptReplace, {
            let prior = self.index.replace_prefix(n, kept);
            // the kept records' entries hold their re-sealed bytes' checksums: what the host writes
            for (k, r) in resealed.iter().enumerate() {
                let crc = crc_of(r.as_bytes());
                self.index.set_crc(base + k, crc);
            }
            prior
        });
        // the index summaries over the rewritten index (a legacy adopt: not under a Swap's lock)
        self.recommit();
        // the replaced index, dropped here
        phase!(AdoptDropOld, drop(prior));
        // the new generation's chain, stepped over its records: the one the kept records were
        // re-sealed under, and every later record is sealed under
        self.loaded_links = None;
        self.relink();
        // the new generation's last record: the last re-sealed one, else the cut's own last
        let last = (self.index.len() as u64).saturating_sub(1);
        self.tail = match resealed.last() {
            Some(r) => TailSeal::of(last, r.as_bytes()),
            None => cut
                .records
                .last()
                .filter(|_| cut.records.len() == base)
                .and_then(|r| TailSeal::of(last, r.as_bytes())),
        };
        // the S record's index in the new generation: one taken since the fork moves with the kept
        // records; an earlier one is the cut's own copy, right after its checkpoint
        if self.s_record >= n64 {
            self.s_record = self.s_record - n64 + base64;
        } else {
            self.s_record = cut.s_record;
            if cut.s_record == 0 {
                self.s_frontier = Vec::new();
            }
        }
        self.adopted += 1;
        Ok(crate::history::CutAdopted {
            dropped_records: n as u64,
            kept_records: kept_records as u64,
            resealed,
            // `Doc::adopt_cut` opens the window
            switch: crate::erase::SwitchPending::none(),
        })
    }

    /// Kept record `j` of the old generation (read from `old`), checked, and re-sealed as record `at`
    /// of the new one (`links`: its chain, stepped forward to `link_{at−1}`: one HMAC per record kept,
    /// as records are re-sealed in order). In order:
    /// 1. through the door (`MPCE-E561` when `old` can't give it or the door refuses it);
    /// 2. its kind against the header's bit 3, and never an archive's record or a purge in progress
    ///    (`MPCE-E577`, as the load);
    /// 3. a stamped log or S record: its MAC under the OLD chain at its OLD index, the chain the host's
    ///    records are sealed under (`MPCE-E575` at `j`), BEFORE anything is re-sealed: so a record
    ///    the host's store changed is never laundered into a valid MAC. A checksum isn't a MAC: a
    ///    changed record can keep its CRC;
    /// 4. against the index: its checksum and kind (`MPCE-E563`: another record);
    /// 5. encoded again (canonical: the same bytes) and, a stamped log or S record, sealed with
    ///    `MAC_at` over the new chain's `link_{at−1}`. Any other kind is the same bytes.
    fn reseal_kept(
        &self,
        old: &dyn RecordSource,
        j: usize,
        links: Option<&mut Links>,
        at: u64,
        s_map: &dyn Fn(u64) -> Option<u64>,
    ) -> Result<Canonical, Refusal> {
        bench_tag!("Store::reseal_kept");
        let record = RecordIndex(j as u64);
        let entry = old.read(record).ok_or(Refusal::StoreCorrupt { record })?;
        let crc = crc_of(&entry);
        let took = self.took(j, || crc);
        let mut it = self.decode_entry(j, &entry, took)?.into_iter();
        let mut rec = match (it.next(), it.next()) {
            (Some(r), None) => r,
            _ => return Err(Refusal::StoreCorrupt { record }),
        };
        // E577, the load's one refusal for this shape: an archive's record or a purge in
        // progress is never a live store's record (the load refuses one so), so one read here is a
        // source changed since the load. Refused before its kind is judged or its MAC checked
        #[cfg(feature = "unstable-history-archive")]
        if matches!(
            rec.body,
            RecordBody::Archive(_) | RecordBody::PurgePending(_)
        ) {
            return Err(Refusal::RecordKindMismatch { record });
        }
        let sealed = matches!(
            rec.body,
            RecordBody::StampedLog { .. }
                | RecordBody::Stable { .. }
                | RecordBody::Compaction { macs: Some(_), .. }
        );
        let plain_marker = matches!(rec.body, RecordBody::Compaction { macs: None, .. });
        if (matches!(rec.body, RecordBody::Log { .. }) && self.stamped())
            || (plain_marker && self.stamped())
            || (sealed && !self.stamped())
        {
            return Err(Refusal::RecordKindMismatch { record });
        }
        if sealed && !false && !self.stamped_mac_ok(j as u64, &entry) {
            return Err(Refusal::RecordMac { record });
        }
        if self.index.crc(j) != Some(crc) || self.index.kind(j) != Some(kind_of(&rec)) {
            return Err(check(j as u64));
        }
        // 6. a stamped log record names its S record by the new generation's index. One the
        //    cut didn't keep is `MPCE-E581` naming this record (the checkpoint would drop an S
        //    record a kept record names), nothing adopted
        if let RecordBody::StampedLog { stable, .. } = &mut rec.body {
            stable.0 = s_map(stable.0).ok_or(Refusal::CheckpointDropsSRecord { record })?;
        }
        let open = encode::record(&rec, &self.limits).map_err(|_| Refusal::Invariant {
            name: "a record read back re-encodes",
        })?;
        if !sealed {
            return Ok(open);
        }
        let link = match (links, self.mac_key.as_ref()) {
            (Some(l), Some(k)) => {
                let before = at.checked_sub(1).ok_or(Refusal::Invariant {
                    name: "a kept record at index 0",
                })?;
                l.advance(k, before);
                Some(l.at(k, before))
            }
            _ => None,
        };
        let mac = self.stamped_mac_linked(open.as_bytes(), link)?;
        Record::seal_record_encoded(open, &mac).ok_or(Refusal::Invariant {
            name: "a stamped record without room for its MAC",
        })
    }

    /// This store under its secret: the checkpoint MAC key derived again (see [`StoreSecret`]),
    /// and the header's secret check value with its record's checksum.
    pub(crate) fn with_secret(mut self, key: &DigestKey, secret: Option<&StoreSecret>) -> Store {
        self.mac_key = mac_key_of(key, secret);
        self.pset_root = secret.map(pset_root_of);
        self.sync_pset_key();
        if let Some(s) = secret {
            self.header = self.header.clone().with_secret_check(secret_check(key, s));
            let rec = Record::new(self.epoch, RecordBody::Header(self.header.clone()));
            let crc = encode::record(&rec, &self.limits)
                .map(|c| crc_of(c.as_bytes()))
                .unwrap_or(0);
            self.index.set_crc(0, crc);
            self.recommit();
        }
        // the chain starts from record 0 as it now is (its secret check value in it)
        self.relink();
        self
    }

    pub(crate) fn seal_at_found(
        &self,
        rec: &Record,
        j: u64,
        entry: &[u8],
    ) -> Result<Canonical, Refusal> {
        self.seal_at_version(rec, self.link_before(j), found_version(entry)?)
    }

    /// [`Store::seal_at_found`] under `link` (record `j`'s: `link_{j−1}`), with the version already
    /// read ([`found_version`]; `None`: a record with no graph section, sealed as
    /// [`Store::seal_at`] does).
    pub(crate) fn seal_at_version(
        &self,
        rec: &Record,
        link: Option<[u8; 32]>,
        found: Option<GraphVersion>,
    ) -> Result<Canonical, Refusal> {
        use crate::codec::engine_internal::ckpt::record_at;
        let Some(v) = found else {
            return self.seal_under(rec, link);
        };
        let v = if false { GraphVersion::V2 } else { v };
        let mac_key = self.mac_key.as_ref().ok_or(Refusal::StoreSecretMissing)?;
        let open = record_at(rec, &self.limits, v).map_err(Refusal::Decode)?;
        #[cfg(debug_assertions)]
        assert_graph_version_rule(self.header.required, open.as_bytes());
        let mac = {
            let (covered, _) =
                Record::checkpoint_mac_split(open.as_bytes()).ok_or(Refusal::Invariant {
                    name: "a checkpoint record without room for its MAC",
                })?;
            let link = link.filter(|_| self.stamped());
            checkpoint_mac_linked(mac_key, covered, link.as_ref())
        };
        Record::seal_encoded(open, &mac).ok_or(Refusal::Invariant {
            name: "a checkpoint record without room for its MAC",
        })
    }

    /// `rec` encoded as record 1 of this store ([`Store::seal_at`]): a fork's checkpoint.
    pub(crate) fn seal(&self, rec: Record) -> Result<Canonical, Refusal> {
        self.seal_at(&rec, 1)
    }

    /// `rec` encoded as record `j` of this store, sealed. A checkpoint record: its MAC under this
    /// store's key over every byte before the MAC (and, in a stamped-log store, `link_{j−1}`), so
    /// this store, and only a store with its key, loads it trusted; with no store secret it is
    /// refused (`MPCE-E566`), never sealed under an empty one. A stamped log or S record: its
    /// 16-byte MAC over every byte before it and `link_{j−1}` ([`Store::stamped_mac_linked`]). Any
    /// other record as encoded.
    pub(crate) fn seal_at(&self, rec: &Record, j: u64) -> Result<Canonical, Refusal> {
        self.seal_under(rec, self.link_before(j))
    }

    /// [`Store::seal_at`] under `link` (`link_{j−1}`).
    fn seal_under(&self, rec: &Record, link: Option<[u8; 32]>) -> Result<Canonical, Refusal> {
        match rec.body {
            RecordBody::Checkpoint(_)
            | RecordBody::StructuredCheckpoint(_)
            | RecordBody::CheckpointPart(_) => {
                let mac_key = self.mac_key.as_ref().ok_or(Refusal::StoreSecretMissing)?;
                let open = encode::record(rec, &self.limits).map_err(Refusal::Decode)?;
                let mac = {
                    let (covered, _) = Record::checkpoint_mac_split(open.as_bytes()).ok_or(
                        Refusal::Invariant {
                            name: "a checkpoint record without room for its MAC",
                        },
                    )?;
                    let link = link.filter(|_| self.stamped());
                    checkpoint_mac_linked(mac_key, covered, link.as_ref())
                };
                Record::seal_encoded(open, &mac).ok_or(Refusal::Invariant {
                    name: "a checkpoint record without room for its MAC",
                })
            }
            RecordBody::StampedLog { .. } | RecordBody::Stable { .. } => {
                let open = encode::record(rec, &self.limits).map_err(Refusal::Decode)?;
                self.seal_stamped_under(open, link)
            }
            _ => encode::record(rec, &self.limits).map_err(Refusal::Decode),
        }
    }

    /// A checkpoint's encoded records (record 1 and its parts, from the encoder, their MACs all
    /// zero) sealed, one MAC per record over every byte before it, computed in parallel. In a
    /// stamped-log store each MAC covers its link too, in the chain of the store the records open:
    /// `record0` is that store's record 0 (the cut's header). With no store secret a checkpoint is
    /// refused (`MPCE-E566`).
    pub(crate) fn seal_records(
        &self,
        open: Vec<Canonical>,
        record0: &[u8],
    ) -> Result<Vec<Canonical>, Refusal> {
        let mac_key = self.mac_key.as_ref().ok_or(Refusal::StoreSecretMissing)?;
        // record 1 + m is sealed with link_m
        let mut links: Vec<Option<[u8; 32]>> = Vec::with_capacity(open.len());
        if let Some(chain) = Links::of(Some(mac_key), self.stamped(), record0) {
            let mut l = chain.first;
            for m in 0..open.len() as u64 {
                if m > 0 {
                    l = store_link_next(mac_key, &l, m);
                }
                links.push(Some(l));
            }
        } else {
            links.resize(open.len(), None);
        }
        let items: Vec<(&Canonical, Option<[u8; 32]>)> = open.iter().zip(links).collect();
        let tags = in_parallel(&items, |item: &(&Canonical, Option<[u8; 32]>)| {
            let (c, l) = item;
            Record::checkpoint_mac_split(c.as_bytes())
                .map(|(covered, _)| checkpoint_mac_linked(mac_key, covered, l.as_ref()))
        });
        let mut out = Vec::with_capacity(open.len());
        for (c, tag) in open.into_iter().zip(tags) {
            let tag = tag.ok_or(Refusal::Invariant {
                name: "a checkpoint record without room for its MAC",
            })?;
            out.push(Record::seal_encoded(c, &tag).ok_or(Refusal::Invariant {
                name: "a checkpoint record without room for its MAC",
            })?);
        }
        Ok(out)
    }

    /// `entry` (checkpoint record `j`'s bytes) verified under this store's key (`MPCE-E567`
    /// otherwise): the proof a trusting load takes, and none with no store secret.
    pub(crate) fn verify_mac(
        &self,
        j: RecordIndex,
        entry: &[u8],
    ) -> Result<Option<OwnStore>, Refusal> {
        self.proof_after_mac(j, |k, link| Ok(mac_ok(k, j.0, entry, link)))
    }

    /// [`Store::verify_mac`] with the Swap's cancel polled between 64 KiB chunks of the bytes
    /// the MAC covers (`CancelWalk::LoadMac`; `MPCE-E1082`, nothing kept): the same MAC, the
    /// same answer. With no cancel it is [`Store::verify_mac`].
    pub(crate) fn verify_mac_polled(
        &self,
        j: RecordIndex,
        entry: &[u8],
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<Option<OwnStore>, Refusal> {
        if cancel.is_none() {
            return self.verify_mac(j, entry);
        }
        self.proof_after_mac(j, |k, link| {
            let mut poll =
                || crate::history::step_poll(cancel, crate::history::CancelWalk::LoadMac);
            mac_ok_with(k, j.0, entry, link, &mut poll)
        })
    }

    /// The one place the proof is built: `check` (record `j`'s MAC under this store's key, over
    /// `link_{j−1}` in a stamped-log store) runs first and its refusal is returned as it is; a
    /// MAC that fails is `MPCE-E567`, one that holds is the proof. With no store secret there is
    /// no key to check under: no check, and no proof.
    fn proof_after_mac(
        &self,
        j: RecordIndex,
        check: impl FnOnce(&MacKey, Option<&[u8; 32]>) -> Result<bool, Refusal>,
    ) -> Result<Option<OwnStore>, Refusal> {
        let link = if self.stamped() {
            self.loaded_link_before(j.0)
        } else {
            None
        };
        match &self.mac_key {
            Some(k) => {
                if check(k, link.as_ref())? {
                    Ok(Some(OwnStore { _verified: () }))
                } else {
                    Err(Refusal::CheckpointMac { record: j })
                }
            }
            None => Ok(None),
        }
    }

    /// Checkpoint record `j` read back through the host's store, its MAC verified under this
    /// store's key (`MPCE-E567` otherwise): the record (a text checkpoint, or a structured one
    /// whose parts follow it), and the proof a trusting load takes. With no store secret the MAC
    /// can't be checked: the record, and no proof.
    pub(crate) fn read_checkpoint(
        &self,
        src: &dyn RecordSource,
        j: usize,
    ) -> Result<(Record, Option<OwnStore>), Refusal> {
        bench_tag!("Store::read_checkpoint");
        let record = RecordIndex(j as u64);
        // as stored: its callers erase the pending targets themselves (`Doc::base_checkpoint`)
        let rec = lp!(RpCkptDecode, self.read_raw(src, j))?;
        let entry = src.read(record).ok_or(Refusal::StoreCorrupt { record })?;
        lp_count!(CMacRec1, u8::from(j == 1));
        let proof = lp!(RpCkptMac, self.verify_mac(record, &entry))?;
        match rec.body {
            RecordBody::Checkpoint(_) | RecordBody::StructuredCheckpoint(_) => Ok((rec, proof)),
            _ => Err(Refusal::LoadCheck { record }),
        }
    }

    /// The path digest's read of the store (`engine_observable.rs`): its graph. The
    /// rest is the host's storage as this replica took it (records, framing, budgets, purge
    /// rewrites owed, settles, the MAC key and its link chain, the S record's place and its pending
    /// advances: S itself is the graph's), set aside.
    #[cfg(fuzzing)]
    pub(crate) fn observe(&self) -> &Graph {
        classified!(
            self,
            Store {
                read: [graph],
                // The rule: a field is set aside when it only shapes host storage (bytes,
                // MACs, record positions), or when its effect reaches an observable only through the graph or
                // the texts, which are read; a new field is classified by it.
                excluded: [
                    epoch,               // host storage: the incarnation records are written in (record framing)
                    header,              // host storage: record 0's body as loaded
                    index, // host storage: what is kept per record (positions, kinds, CRCs)
                    last_non_log_stable, // host storage: derived from index (the last record whose kind is neither Log nor Stable, + 1)
                    index_commit, // host storage: derived from index (a running SHA-256 over each record's position, CRC and kind)
                    // host storage: test builds' copy of the index
                    names,     // host storage: the index's interned root names
                    bare_logs, // host storage: how many leading log records keep no insert list
                    // host storage: the archive anchor of the cut being made
                    #[cfg(feature = "unstable-history-archive")]
                    cut_anchor,
                    // host storage: the purges in progress its records hold (record kind 0x09)
                    #[cfg(feature = "unstable-history-archive")]
                    pending_purges,
                    // host storage: the purges its records since the checkpoint hold
                    #[cfg(feature = "unstable-history-archive")]
                    purges_taken,
                    // host storage: record 1's size with the room its purges may need, measured once
                    #[cfg(feature = "unstable-history-archive")]
                    ckpt_ceiling,
                    // host storage: the log records that need more than the limit for their purges, as loaded
                    #[cfg(feature = "unstable-history-archive")]
                    log_over,
                    // host storage: what its records can have added to that size since, a sum for the meter
                    #[cfg(feature = "unstable-history-archive")]
                    ckpt_grown,
                    limits, // host storage: the limits a record is checked against (configuration, no state)
                    // neither: test builds' count of the raw walk units the store's checks walked (a meter)
                    load_raise, // host storage: the host's raise of a record's walk ceiling (configuration)
                    write_mutant, // neither: the planted bug a writing store runs with, tests only (Mutant::NONE elsewhere)
                    pending, // host storage: purge rewrites owed in earlier records (bytes still to rewrite)
                    credit, // host storage: one append's work credit for its record, zero outside it
                    ckpt_records, // host storage: how many records the checkpoint takes (record positions)
                    ckpt_decoded, // through texts: a load's decoded checkpoint parts, drained into texts/structs (both read)
                    replay_decoded, // through texts: a load's decoded record 1 and tail, drained by its replay (texts read)
                    line_checked, // through the graph: one append's flag for which check path the graph takes, false outside it
                    own_edit, // through the graph: one append's flag (an own edit's direct re-checks), false outside it
                    own_body, // neither: one own edit's record body, handed back to its op log inside the append, None outside it
                    step9, // through the graph: one append's reused step-9 result for the graph's check, None outside it
                    mac_key, // host storage: the checkpoint MAC key (shapes MAC bytes only)
                    pset_root, // through the graph: the set key's root; the key shapes only the graph's set trees and hashes (no observable)
                    last_purge, // host storage: the last position that took a purge (record positions; a cut's guard)
                    settled_through, // host storage: the position through which no digest is owed (digests the records hold)
                    runs_taken, // host storage: runs taken since made or loaded (a counter over the host's records)
                    runs_settled, // host storage: runs_taken at the last settle (a counter over the host's records)
                    adopted, // host storage: how many cuts this store adopted (record positions; a stale cut's guard)
                    forked,  // host storage: what this store forked from, for a cut's proof
                    doc_bytes, // host storage: the content bytes the records hold
                    ckpt_bytes, // host storage: a multi-part checkpoint's doc_bytes check during a load, None after
                    links,
                    loaded_links, // host storage: after a restamp, the chain the host's records are still sealed under
                    s_record,
                    s_frontier, // through the graph: the latest S record's frontier, a copy of S the graph holds
                    s_advances, // through texts: a load's S advances, drained into texts before it returns
                    s_start,
                    undo, // neither: local fault bookkeeping, one append's undo log, clear outside it but on a poisoned document
                    tail, // host storage: the last record's MAC and checksum as stored, for MPCE-E1018
                    text_note, // host storage: a load's note of the elements its records hold as text (S7), empty after its pass
                ]
            }
        );
        &self.graph
    }

    /// `cut_state_digest`'s read of the store (every build; `engine_cut_digest.rs`): its graph;
    /// the rest set aside by name as `Store::observe` sets it aside (the same rule).
    pub(crate) fn digest_graph(&self) -> &Graph {
        // the guard written out (`engine_cut_digest.rs`'s docs): read is `graph`; every other
        // field is set aside by name. The rule: a field is set aside when it only shapes host
        // storage (bytes, MACs, record positions), or when its effect reaches an observable only
        // through the graph or the texts, which are read; a new field is classified by it.
        let Store {
            graph: _,
            // host storage: the incarnation records are written in (record framing)
            epoch: _,
            // host storage: record 0's body as loaded
            header: _,
            // host storage: what is kept per record (positions, kinds, CRCs)
            index: _,
            // host storage: derived from index (the last record whose kind is neither Log nor
            // Stable, + 1)
            last_non_log_stable: _,
            // host storage: derived from index (a running SHA-256 over each record's position, CRC
            // and kind)
            index_commit: _,
            // host storage: the index's interned root names
            names: _,
            // host storage: how many leading log records keep no insert list
            bare_logs: _,
            // host storage: the archive anchor of the cut being made
            #[cfg(feature = "unstable-history-archive")]
                cut_anchor: _,
            // host storage: the purges in progress its records hold (their targets are in
            // `pending`, which masks every read back)
            #[cfg(feature = "unstable-history-archive")]
                pending_purges: _,
            // host storage: the purges its records since the checkpoint hold (ids and positions)
            #[cfg(feature = "unstable-history-archive")]
                purges_taken: _,
            // host storage: record 1's size with the room its purges may need, measured once
            #[cfg(feature = "unstable-history-archive")]
                ckpt_ceiling: _,
            // host storage: the log records that need more than the limit for their purges, as loaded
            #[cfg(feature = "unstable-history-archive")]
                log_over: _,
            #[cfg(feature = "unstable-history-archive")]
                ckpt_grown: _,
            // host storage: the limits a record is checked against (configuration, no state)
            limits: _,
            // host storage: the host's raise of a record's walk ceiling (configuration)
            load_raise: _,
            // neither: the planted bug a writing store runs with, tests only (Mutant::NONE
            // elsewhere)
            write_mutant: _,
            // host storage: purge rewrites owed in earlier records (bytes still to rewrite)
            pending: _,
            // host storage: one append's work credit for its record, zero outside it
            credit: _,
            // host storage: how many records the checkpoint takes (record positions)
            ckpt_records: _,
            // through texts: a load's decoded checkpoint parts, drained into texts/structs (both
            // read)
            ckpt_decoded: _,
            // through texts: a load's decoded record 1 and tail, drained by its replay (texts read)
            replay_decoded: _,
            // through the graph: one append's flag for which check path the graph takes, false
            // outside it
            line_checked: _,
            // through the graph: one append's flag (an own edit's direct re-checks), false outside
            // it
            own_edit: _,
            // neither: one own edit's record body, handed back to its op log inside the append,
            // None outside it
            own_body: _,
            // through the graph: one append's reused step-9 result for the graph's check, None
            // outside it
            step9: _,
            // host storage: the checkpoint MAC key (shapes MAC bytes only)
            mac_key: _,
            // through the graph: the set key's root; the key shapes only the graph's set trees and
            // hashes (no observable)
            pset_root: _,
            // host storage: the last position that took a purge (record positions; a cut's guard)
            last_purge: _,
            // host storage: the position through which no digest is owed (digests the records hold)
            settled_through: _,
            // host storage: runs taken since made or loaded (a counter over the host's records)
            runs_taken: _,
            // host storage: runs_taken at the last settle (a counter over the host's records)
            runs_settled: _,
            // host storage: how many cuts this store adopted (record positions; a stale cut's
            // guard)
            adopted: _,
            // host storage: what this store forked from, for a cut's proof
            forked: _,
            // host storage: the content bytes the records hold
            doc_bytes: _,
            // host storage: a multi-part checkpoint's doc_bytes check during a load, None after
            ckpt_bytes: _,
            // host storage: the MAC link chain of record 0 (MAC bytes only)
            links: _,
            // host storage: after a restamp, the chain the host's records are still sealed under
            loaded_links: _,
            // host storage: the latest S record's index (record positions; S is the graph's)
            s_record: _,
            // through the graph: the latest S record's frontier, a copy of S the graph holds
            s_frontier: _,
            // through texts: a load's S advances, drained into texts before it returns
            s_advances: _,
            s_start: _,
            // neither: local fault bookkeeping, one append's undo log, clear outside it but on a
            // poisoned document
            undo: _,
            // host storage: the last record's MAC and checksum as stored, for MPCE-E1018
            tail: _,
            // host storage: a load's note of the elements its records hold as text (S7), empty
            // after its pass
            text_note: _,
        } = self;
        &self.graph
    }

    /// The store's incarnation epoch.
    pub(crate) fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// The header body.
    pub(crate) fn header(&self) -> &StoreHeader {
        &self.header
    }

    /// The record index, in order.
    pub(crate) fn index(&self) -> &RecordTable {
        &self.index
    }

    /// Record 0 as this store has it (after a restamp, its new epoch): the bytes the host
    /// writes for a new store or after a restore.
    pub(crate) fn header_record(&self) -> Result<Canonical, Refusal> {
        let rec = Record::new(self.epoch, RecordBody::Header(self.header.clone()));
        encode::record(&rec, &self.limits).map_err(Refusal::Decode)
    }

    /// Every record of this generation, read back from the host's store `src` (a cut drops them
    /// all): each must be the one this store holds at its place, else `MPCE-E563` naming it.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn own_records(&self, src: &dyn RecordSource) -> Result<Vec<Vec<u8>>, Refusal> {
        (0..self.index.len())
            .map(|j| {
                src.read(RecordIndex(j as u64))
                    .filter(|r| self.index.crc(j) == Some(crc_of(r)))
                    .ok_or_else(|| check(j as u64))
            })
            .collect()
    }

    /// A checkpoint's record 0 header: `h`
    /// with the cut generation's tag (header extension 1, `graph::digest::store_gen_tag`) over
    /// this store's record 0 and `at`, in place of an earlier generation's, every other extension
    /// kept. Its link 0 then differs from this store's, so no record this store sealed verifies in
    /// the store the checkpoint opens. With no store secret, `h` as it is (nothing can be sealed
    /// over it: `MPCE-E566`). (Two test-only plants: `h` as it is, the reuse; and `h` as it is
    /// when it already carries a tag.)
    pub(crate) fn with_gen_tag(&self, h: StoreHeader, at: u64) -> StoreHeader {
        let gen = crate::graph::digest::GEN_TAG;
        let (Some(key), Ok(rec0)) = (self.mac_key.as_ref(), self.header_record()) else {
            return h;
        };
        if false {
            return h;
        }
        // a test-only plant: a header already tagged keeps its tag
        if false && h.ext.iter().any(|e| e.tag == gen) {
            return h;
        }
        let tag = crate::graph::digest::store_gen_tag(key, rec0.as_bytes(), at);
        let mut ext: Vec<crate::codec::format::HeaderExt> =
            h.ext.iter().filter(|e| e.tag != gen).cloned().collect();
        let ix = ext.partition_point(|e| e.tag < gen);
        let value = tag.to_vec();
        ext.insert(ix, crate::codec::format::HeaderExt { tag: gen, value });
        h.with_ext(ext)
    }

    /// Whether a store secret is configured (the checkpoint MAC key): what a sealed write needs.
    pub(crate) fn has_mac_key(&self) -> bool {
        self.mac_key.is_some()
    }

    /// The new-tag rule's one exemption, decided
    /// from this store's state only, never from a caller's flag: record 1 is a checkpoint at the
    /// applied position AND it is the store's last record (records 0 and 1, no other). A checkpoint
    /// made now IS this store's own record 1, so the store it opens is this store (a fresh fork's,
    /// whose own nonce makes its chain fresh; a fork's checkpoint is always one record): there is no
    /// second chain to replay a record into, and `[header_record(), checkpoint()]` keeps pairing, as
    /// the fork contract documents. Any record past record 1 ends it: a log record, a purge's
    /// marker, an S record, or a checkpoint's own part (a loaded multi-part cut is not exempt, and
    /// its checkpoint takes a new tag).
    /// (A test-only plant: it still holds with ONE record past record 1.)
    pub(crate) fn ckpt_is_own_record1(&self) -> bool {
        let Some(KeptKind::Checkpoint { at }) = self.index.kind(1) else {
            return false;
        };
        let late = false;
        let n = self.index.len();
        (n == 2 && at == self.graph.applied) || (late && n == 3)
    }

    /// `MPCE-E1039`, asked on the load's failure path only, once record
    /// 1's MAC has failed under record 0's chain: whether record 1 (`entry`, a checkpoint at
    /// `at`) verifies under the chain of record 0 with the generation tag for `at`
    /// ([`Store::with_gen_tag`]), i.e. a checkpoint the host paired with a new store's
    /// `header_record()` instead of its `checkpoint_header()`. One more recompute, on a load
    /// that refuses either way.
    pub(crate) fn paired_with_new_header(&self, entry: &[u8], at: u64) -> bool {
        let (Some(key), true) = (self.mac_key.as_ref(), self.stamped()) else {
            return false;
        };
        let tagged = self.with_gen_tag(self.header.clone(), at);
        let rec = Record::new(self.epoch, RecordBody::Header(tagged));
        let Ok(rec0) = encode::record(&rec, &self.limits) else {
            return false;
        };
        let link = store_link0(key, rec0.as_bytes());
        mac_ok(key, 1, entry, Some(&link))
    }

    /// The host's store must hold exactly the records this store took (a write starts there).
    fn in_step(&self, src: &dyn RecordSource) -> Result<(), Refusal> {
        if src.len() != self.index.len() as u64 {
            return Err(check(src.len().min(self.index.len() as u64)));
        }
        Ok(())
    }

    /// Record `j` read back through the host's store: through the door, and the record this
    /// store took (its checksum and kind). `E561` when the source can't give it or the door
    /// refuses it; `E563` when it is another record (the host's store moved). While an archiving
    /// purge is in progress (Step (a) done), the record as read is
    /// masked: its targets' content and digests erased ([`Store::masked`]); the stored bytes are
    /// never rewritten here.
    pub(crate) fn read(&self, src: &dyn RecordSource, j: usize) -> Result<Record, Refusal> {
        self.read_raw(src, j).map(|r| self.masked(r))
    }

    /// [`Store::read`] with no mask: the record exactly as stored, for the checks that judge the
    /// stored bytes themselves (whether a target was inserted, whether its content is still
    /// unerased, a checkpoint's MAC).
    pub(crate) fn read_raw(&self, src: &dyn RecordSource, j: usize) -> Result<Record, Refusal> {
        self.read_sized(src, j).map(|(r, _)| r)
    }

    /// The targets every read masks: on a store that keeps an archive,
    /// those of every purge applied and not finished, the purges in progress (`0x09`) and the ones
    /// nothing names yet; `None` with none, so any other store reads exactly as before.
    pub(crate) fn read_mask(&self) -> Option<&purge::Targets> {
        #[cfg(feature = "unstable-history-archive")]
        if self.keeps_archive() && !self.pending.is_empty() {
            return Some(&self.pending);
        }
        None
    }

    /// `rec` as [`Store::read`] and [`Store::read_kept`] hand it out: masked by
    /// [`Store::read_mask`] (`store/purge.rs`'s canonical rewriter, in memory only), else as it is.
    pub(crate) fn masked(&self, mut rec: Record) -> Record {
        if let Some(mask) = self.read_mask().filter(|_| !READ_UNMASKED) {
            purge::erase_record(&mut rec, mask);
        }
        rec
    }

    pub(crate) fn read_sized(
        &self,
        src: &dyn RecordSource,
        j: usize,
    ) -> Result<(Record, usize), Refusal> {
        self.read_entry(src, j).map(|(r, e)| (r, e.len()))
    }

    pub(crate) fn read_entry(
        &self,
        src: &dyn RecordSource,
        j: usize,
    ) -> Result<(Record, Vec<u8>), Refusal> {
        let record = RecordIndex(j as u64);
        self.index.kind(j).ok_or(Refusal::LoadCheck { record })?;
        let entry = src.read(record).ok_or(Refusal::StoreCorrupt { record })?;
        self.check_read(j, &entry).map(|r| (r, entry))
    }

    /// Whether an entry read back as record `j` is the very record this store took: its stored
    /// checksum (`crc`, asked only when needed) is the index's; record 0, the header, is exempt (a
    /// restamp changes it).
    fn took(&self, j: usize, crc: impl FnOnce() -> u32) -> bool {
        (j == 0 && matches!(self.index.kind(j), Some(KeptKind::Header)))
            || self.index.crc(j) == Some(crc())
    }

    /// THE RULE for an entry read back after the load, in one place for every
    /// reader of it ([`Store::check_read`], so [`Store::read_entry`], [`Store::recompute_runs`] and
    /// [`Store::read_checkpoint_kept`]'s fallback; [`Store::reseal_kept`]; the header
    /// [`Store::recompute_runs`] reads): entry `j`'s records through the door under this store's
    /// limits. An entry the door refuses that is the record this store took (`took`,
    /// [`Store::took`]) and a whole, undamaged record over a limit in force gets the load's answer,
    /// `MPCE-E1083` ([`over_limit`]: its header's length and its checksum, read in place); anything
    /// else the door refuses is `MPCE-E561`, which means damage only.
    fn decode_entry(&self, j: usize, entry: &[u8], took: bool) -> Result<Vec<Record>, Refusal> {
        let record = RecordIndex(j as u64);
        let decoded = Codec::decode_records(Untrusted(entry), &self.limits).map_err(|e| {
            let over = if took {
                over_limit(&e, record, entry, &self.limits)
            } else {
                None
            };
            over.unwrap_or(Refusal::StoreCorrupt { record })
        })?;
        Ok(decoded.into_vec())
    }

    /// Entry `j` as read: through the door ([`Store::decode_entry`]), and the record this store
    /// took, its graph section at a version its header announces ([`version_unannounced`]).
    fn check_read(&self, j: usize, entry: &[u8]) -> Result<Record, Refusal> {
        let record = RecordIndex(j as u64);
        let kind = match (self.index.crc(j), self.index.kind(j)) {
            (Some(_), Some(k)) => k,
            _ => return Err(Refusal::LoadCheck { record }),
        };
        lp_count!(CDecodes, 1);
        lp_count!(CDecodeBytes, entry.len());
        lp_count!(CDecodeRec1, u8::from(j == 1));
        let took = self.took(j, || crc_of(entry));
        let mut it = self.decode_entry(j, entry, took)?.into_iter();
        let rec = match (it.next(), it.next()) {
            (Some(r), None) => r,
            _ => return Err(Refusal::StoreCorrupt { record }),
        };
        if !took || kind_of(&rec) != kind {
            return Err(Refusal::LoadCheck { record });
        }
        // THE RULE, as the load asked it: the stored checksum is no MAC, so a source that changed
        // since could hand back another checkpoint under the same one
        let found = version_in(&rec.body);
        if let Some(r) = version_unannounced(self.header.required, found, record.0) {
            return Err(r);
        }
        Ok(rec)
    }

    /// The sequence's canonical bytes, one entry per record, read back through the host's
    /// store and re-encoded: exactly the bytes it was loaded from, plus what was
    /// written since; record 0 as this store has it (a restamp changes it). After a restamp of a
    /// stamped-log store every checkpoint, stamped log and S record is sealed again under the new
    /// record 0's chain (its MAC covers its link); the host writes them all, then loads the store
    /// again.
    pub(crate) fn encode_records(&self, src: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal> {
        bench_tag!("Store::encode_records");
        let reseal = self.loaded_links.is_some();
        // a purge in progress: every earlier record masked, its targets'
        // content and digests erased in the copy only (the stored bytes stay as they are until
        // Step (b)), and each `0x09` kept as it is, so a copy still knows the purge must finish
        let mask = self.read_mask();
        let mut masked_any = false;
        let mut out = Vec::with_capacity(self.index.len());
        for j in 0..self.index.len() {
            if j == 0 {
                out.push(self.header_record()?);
                continue;
            }
            let (mut rec, entry) = self.read_entry(src, j)?;
            // (the rewriter erases log and checkpoint content only: a `0x09` comes out unchanged)
            let masked = mask.is_some_and(|m| !purge::erase_record(&mut rec, m).is_empty());
            masked_any |= masked;
            let sealed = matches!(
                rec.body,
                RecordBody::Checkpoint(_)
                    | RecordBody::StructuredCheckpoint(_)
                    | RecordBody::CheckpointPart(_)
                    | RecordBody::StampedLog { .. }
                    | RecordBody::Stable { .. }
            );
            // a masked record is sealed again as record `j` (its link depends on record 0 only,
            // so no other record's MAC moves), as a purge's rewrite seals one
            if (reseal && sealed) || masked {
                // a checkpoint keeps the graph section's version it was stored at (THE RULE)
                let sealed = self.seal_at_found(&rec, j as u64, &entry)?;
                // a checkpoint of a store that keeps an archive, its epoch perhaps longer now, still
                // has room for every later purge (MPCE-E1010)
                #[cfg(feature = "unstable-history-archive")]
                if rec.body.checkpoint().is_some() && purge_room::asked(&self.header) {
                    purge_room::has_room(sealed.as_bytes(), &self.limits)?;
                }
                out.push(sealed);
                continue;
            }
            // a sealed compaction marker is rebuilt in the new chain too,
            // and after a masked record (its tags are the masked records'); a test-only plant
            // re-encodes it as read on a restamp, its MAC and tags still the old chain's, as
            // before the fix
            let sealed_marker = matches!(rec.body, RecordBody::Compaction { macs: Some(_), .. });
            let unsealed_plant = false;
            if sealed_marker && ((reseal && !unsealed_plant) || masked_any) {
                out.push(self.resealed_marker(&rec, &out)?);
                continue;
            }
            out.push(
                encode::record(&rec, &self.limits).map_err(|_| Refusal::Invariant {
                    name: "a record read back re-encodes",
                })?,
            );
        }
        Ok(out)
    }

    /// A sealed compaction marker of a restamped store, rebuilt as record `out.len()` in the new
    /// record 0's chain: each listed tag is the NEW tag of the record it
    /// names, read from `out` (the records before it as rewritten; a marker names earlier records
    /// only), the marker keeps its own epoch, and it is sealed as [`Store::append_compaction`]
    /// seals one. The load refused a marker naming no earlier record with a MAC, so here that is
    /// an engine bug (`MPCE-E990`).
    fn resealed_marker(&self, rec: &Record, out: &[Canonical]) -> Result<Canonical, Refusal> {
        let RecordBody::Compaction { rewritten, .. } = &rec.body else {
            return Err(Refusal::Invariant {
                name: "a resealed marker is a marker",
            });
        };
        let tags: Option<Vec<_>> = rewritten
            .iter()
            .map(|ix| {
                let k = usize::try_from(ix.0).ok()?;
                mac_tag(self.index.kind(k), out.get(k)?.as_bytes())
            })
            .collect();
        let tags = tags.ok_or(Refusal::Invariant {
            name: "a resealed marker names a record without a MAC",
        })?;
        let body = RecordBody::Compaction {
            rewritten: rewritten.clone(),
            macs: Some(tags),
        };
        let open = encode::record(&Record::new(rec.header.epoch, body), &self.limits);
        self.seal_stamped(open.map_err(Refusal::Decode)?, out.len() as u64)
    }

    /// Admit a log record's body at record index `i`: its runs pass the graph's
    /// relay admission, every one new, and the change takes exactly position `at`. In write mode
    /// (the store's write check of a change this host appends): only resource refusals (E963
    /// `ResidentCap`, E960 `Budget`) pass through typed. An integrity rule failing on a record
    /// this store wrote is our encoder's bug and stays E990 `Invariant`, so it never blames a
    /// sender. In load mode every refusal is E563 at the record.
    fn admit_log(
        &mut self,
        i: u64,
        at: ApplyPos,
        body: &Body,
        bytes: u64,
        mutant: Mutant,
        mode: Mode,
    ) -> Result<(), Refusal> {
        let runs = phase!(
            StBodyRuns,
            body_runs_for(body, BodyFrom::Store, &self.limits, &|_, _| false)
                .map_err(|_| check(i))?
        );
        if runs.is_empty() {
            return Err(check(i)); // a change with no events takes no position
        }
        let purged: Vec<_> = runs
            .iter()
            .filter(|r| r.purged)
            .map(|r| r.run.first())
            .collect();
        let u = DecodedUpdate {
            runs: runs.into_iter().map(|r| r.run).collect(),
            wire_bytes: bytes,
        };
        // A load judges each record's walk against that record's ceiling: only a record past it stops the
        // load, and its walk stops as it passes it, so the time is about the ceiling's. A write spends the store's unspent
        // budget so far.
        let judged_at_end = mode == Mode::Load;
        // the record's walk ceiling, one function for both sides (the one budget): the door's bound
        // recomputed from the record, d̂ from this graph
        // before the check (a load's S is the S its writer stamped, so d̂ is the writer's), max'd with
        // the fixed floor. A load's is that or the host's raise, whichever is more; a write's is that
        // alone, so every record an engine writes loads under the default config
        let m = self.graph.charge_m();
        let base = self.graph.base_of(u.runs.iter());
        // the ceiling at B‴'s d: min(d̂‴ + A_aboveS, W + A_aboveS), as
        // step 9's verdict takes it
        let d_b3 = lp!(StDHat, self.graph.d_hat_b3(&base));
        let own = record_walk_ceiling(bytes, d_b3, m);
        let ceiling = if mode == Mode::Load {
            own.max(self.load_raise.unwrap_or(0))
        } else {
            own
        };
        let credit = if judged_at_end { ceiling } else { 0 };
        let credit = credit.saturating_add(self.credit);
        let site = if mode == Mode::Write {
            crate::graph::check::Site::Append
        } else {
            crate::graph::check::Site::Replay
        };
        let typed = |e: Refusal| match (mode, e) {
            (Mode::Write, e @ (Refusal::ResidentCap { .. } | Refusal::Budget { .. })) => e,
            (_, e @ Refusal::OwnLineParents { .. }) => e,
            (_, e @ Refusal::WalkBoundExceeded { .. }) => e,
            (Mode::Load, Refusal::Budget { .. }) if judged_at_end => Refusal::LoadWalkCeiling {
                record: RecordIndex(i),
            },
            _ => check(i),
        };
        let plan = if self.own_edit {
            let keep = |e: Refusal| if e == OWN_EDIT_STALE { e } else { typed(e) };
            phase!(
                StCheck,
                self.graph
                    .check_own_edit(&u, Admission::Relay, credit, site)
                    .map_err(keep)?
            )
        } else if self.line_checked {
            // a reused step-9 result that the walk contradicts is a bug of the caller's, kept as is
            let keep = |e: Refusal| {
                if e == STEP9_STALE || e == STEP6_STALE {
                    e
                } else {
                    typed(e)
                }
            };
            phase!(
                StCheck,
                self.graph
                    .check_line_checked(&u, Admission::Relay, credit, self.step9.as_ref(), site)
                    .map_err(keep)?
            )
        } else {
            phase!(
                StCheck,
                self.graph
                    .check_with_credit_at(&u, Admission::Relay, credit, site)
                    .map_err(typed)?
            )
        };
        if plan.order.len() != u.runs.len() {
            return Err(check(i)); // a record repeats a change it or an earlier record holds
        }
        if work::walk_units(plan.step9.walk_logical, m) > ceiling {
            if judged_at_end {
                return Err(Refusal::LoadWalkCeiling {
                    record: RecordIndex(i),
                });
            }
            if mode == Mode::Write {
                return Err(check(i));
            }
        }
        // the raw pops past the same ceiling, L within it: the bound fault on both sides, typed, never
        // E572/E574. Uncounted here: a write's
        // was refused at the append test first (the same plan and ceiling, counted there; only a
        // test-only bug reaches it here), and a load
        // that fails has no meter
        if work::walk_units(plan.walk, m) > ceiling {
            return Err(self.graph.record_walk_bound_fault(
                plan.walk,
                ceiling,
                if mode == Mode::Load {
                    "a load's record"
                } else {
                    "the store's write check"
                },
            ));
        }
        let next = self
            .graph
            .applied_through()
            .checked_next()
            .ok_or_else(|| check(i))?;
        if next != at && !mutant.is(StoreMutant::SkipPositionCheck) {
            return Err(check(i));
        }
        let undo = Some(&mut self.undo);
        match phase!(StApplyPlan, self.graph.apply_plan_noting(&u, &plan, undo)) {
            Ok(Some(_)) => {}
            _ => return Err(check(i)),
        }
        lp_count!(CWalk, plan.walk);
        lp_count!(CWalkUnits, work::walk_units(plan.walk, m));
        if mutant.is(StoreMutant::SkipPositionCheck) && at > self.graph.applied {
            self.graph.applied = at;
        }
        for first in purged {
            self.graph.erase_digest(first);
        }
        self.runs_taken = self.runs_taken.saturating_add(u.runs.len() as u64);
        Ok(())
    }

    /// Check record `i` (already through the door) against the sequence so far and
    /// keep its index entry. `from`: its stored checksum when it was read (a load), or its
    /// encoded bytes when this store writes it, which are returned (encoded again if a purge's
    /// erasure changed the record here).
    ///
    /// A log record with purge segments: its targets must be inserts of their
    /// roots in earlier records or this one. On `Mode::Load` no record may still hold their
    /// content (the host rewrote them; read back through `src`); on `Mode::Write` this store
    /// rewrites them now, reading them through `src`, and returns their new bytes (what the
    /// host must write in the same transaction).
    #[allow(clippy::too_many_arguments)]
    fn take(
        &mut self,
        i: u64,
        rec: Record,
        bytes: u64,
        from: Taken,
        mutant: Mutant,
        mode: Mode,
        src: &dyn RecordSource,
    ) -> Result<Option<Canonical>, Refusal> {
        // after the header, epochs never decrease, and none passes the header's (the
        // store's current incarnation)
        let pre = phase_guard!(StTakePre);
        let prev = if self.index.len() > 1 {
            self.index.last_epoch().unwrap_or(Epoch::new(0))
        } else {
            Epoch::new(0)
        };
        if (rec.header.epoch > self.epoch || rec.header.epoch < prev)
            && !mutant.is(StoreMutant::SkipEpochCheck)
        {
            return Err(check(i));
        }
        let mut rec = rec;
        let mut changed = false;
        let owed = self.ckpt_records > 0 && i <= self.ckpt_records;
        if owed != matches!(rec.body, RecordBody::CheckpointPart(_)) {
            return Err(Refusal::CheckpointIncomplete {
                record: RecordIndex(i),
            });
        }
        // THE RULE, read back: a checkpoint whose graph section is version 2 or later needs its
        // header's `CHECKPOINT_FLOOR`, before anything of the record is taken
        if mode == Mode::Load {
            if let Some(r) = version_unannounced(self.header.required, version_in(&rec.body), i) {
                return Err(r);
            }
        }
        match &rec.body {
            RecordBody::Header(_) => {
                return Err(check(i)); // the header is record 0 only
            }
            RecordBody::Log { at, body } | RecordBody::StampedLog { at, body, .. } => {
                let at = *at;
                if let RecordBody::StampedLog { stable, .. } = &rec.body {
                    if mode == Mode::Load && stable.0 != self.s_record {
                        return Err(Refusal::SIndexInvalid {
                            record: RecordIndex(i),
                        });
                    }
                }
                let targets = purge::targets_of(body);
                if !targets.is_empty() {
                    // S7, checked before anything changes
                    let fail = || {
                        if mode == Mode::Write {
                            Refusal::PurgeUnknown
                        } else {
                            check(i)
                        }
                    };
                    // (a write's targets were checked against the text layer by the engine;
                    // a load reads the records the index doesn't cover)
                    let reads: Option<&dyn RecordSource> =
                        if mode == Mode::Load { Some(src) } else { None };
                    #[cfg(feature = "unstable-history-archive")]
                    let taken_before = self.text_note.taken_before;
                    #[cfg(not(feature = "unstable-history-archive"))]
                    let taken_before = false;
                    if !taken_before
                        && !purge::all_inserted(self, Some(&rec), &targets, reads)
                            .map_err(|_| check(i))?
                    {
                        return Err(fail());
                    }
                    #[cfg(feature = "unstable-history-archive")]
                    let finished = !self.keeps_archive()
                        || (at <= self.finished_through() && !FINISHED_UNCHECKED);
                    #[cfg(not(feature = "unstable-history-archive"))]
                    let finished = true;
                    if mode == Mode::Load && finished && !mutant.is(StoreMutant::SkipPurgeCheck) {
                        let mut note = std::mem::take(&mut self.text_note);
                        let unerased =
                            purge::any_unerased(self, src, Some(&rec), &targets, &mut note);
                        self.text_note = note;
                        if unerased.map_err(|_| check(i))? {
                            return Err(check(i));
                        }
                    }
                }
                // S7's note: the elements this record holds as text, from this decode (a load's
                // first pass; a later purge's record is checked against it)
                if mode == Mode::Load {
                    self.text_note.note(body);
                }
                drop(pre);
                lp!(StTakeLog, self.admit_log(i, at, body, bytes, mutant, mode))?;
                if !targets.is_empty() {
                    self.last_purge = at;
                    #[cfg(feature = "unstable-history-archive")]
                    self.note_purge(at, &targets);
                }
                if !targets.is_empty() && mode == Mode::Write {
                    changed = true;
                    for first in purge::erase_record(&mut rec, &targets) {
                        self.graph.erase_digest(first);
                    }
                    for first in purge::changes_holding(&self.graph, &targets) {
                        self.graph.erase_digest(first);
                    }
                    for runs in targets.values() {
                        for t in runs {
                            let first =
                                crate::graph::RawId::new(t.start.agent.get(), t.start.seq.get());
                            if self.graph.compacted(first) {
                                self.graph.erase_prefix_content(first.agent);
                            }
                        }
                    }
                    // on an archiving store, what a finished purge erased isn't pending again:
                    // neither store holds it, and a load says the same
                    #[cfg(feature = "unstable-history-archive")]
                    let targets = self.unfinished(targets);
                    for (root, runs) in targets {
                        purge::add_runs(self.pending.entry(root).or_default(), runs);
                    }
                }
            }
            RecordBody::Checkpoint(c) => {
                // a checkpoint is the cut's first record: right after the header, on an empty
                // graph; the log records after it continue from its position
                lp_span!(StTakeCkpt);
                if i != 1 || self.index.len() != 1 || self.graph.changes != 0 {
                    return Err(check(i));
                }
                lp!(StRestoreGraph, self.restore_checkpoint(c))
                    .map_err(|w| restore_refused(w, i))?;
                if mode == Mode::Load {
                    self.s_start = self.graph.stable_marks();
                }
                // its doc_bytes is the content it holds, exactly
                let held = lp!(StDocBytes, crate::doc_bytes::text_checkpoint_bytes(c));
                if c.doc_bytes != held {
                    return Err(check(i));
                }
                self.doc_bytes = Store::restored(c.doc_bytes);
                self.ckpt_records = 1;
            }
            RecordBody::CheckpointHead(h) => {
                lp_span!(StTakeCkpt);
                if i != 1 || self.index.len() != 1 || self.graph.changes != 0 {
                    return Err(check(i));
                }
                let g = &h.graph;
                lp!(
                    StRestoreGraph,
                    self.restore_graph(g.at, &g.prefixes, &g.floor, &g.changes)
                )
                .map_err(|w| restore_refused(w, i))?;
                if mode == Mode::Load {
                    self.s_start = self.graph.stable_marks();
                }
                if g.doc_bytes != h.text_bytes() {
                    return Err(check(i));
                }
                self.doc_bytes = Store::restored(g.doc_bytes);
                self.ckpt_records = 1;
            }
            RecordBody::StructuredCheckpoint(c) => {
                if i != 1 || self.index.len() != 1 || self.graph.changes != 0 {
                    return Err(check(i));
                }
                // the writer's required bit (bit 5, structured roots): a store holding list or
                // map sections says so in its header
                if self.header.required & crate::codec::engine_internal::STRUCTURED_ROOTS == 0 {
                    return Err(check(i));
                }
                lp_span!(StTakeCkpt);
                lp!(StRestoreGraph, self.restore_checkpoint(&c.text))
                    .map_err(|w| restore_refused(w, i))?;
                if mode == Mode::Load {
                    self.s_start = self.graph.stable_marks();
                }
                // its doc_bytes is the content its records hold (text and sections), checked
                // once every part is in
                let seen = crate::doc_bytes::text_checkpoint_bytes(&c.text)
                    .saturating_add(crate::doc_bytes::sections_bytes(&c.roots));
                if c.parts.is_none() && c.text.doc_bytes != seen {
                    return Err(check(i));
                }
                self.ckpt_bytes = c.parts.is_some().then_some((c.text.doc_bytes, seen));
                self.doc_bytes = Store::restored(c.text.doc_bytes);
                self.ckpt_records = c.parts.as_ref().map_or(1, |p| p.parts);
            }
            RecordBody::CheckpointPart(p) => {
                // the next part, in order, right after record 1 (`owed` above)
                if p.index != i.saturating_sub(1)
                    || self.index.len() as u64 != i
                    || self.header.required & crate::codec::engine_internal::STRUCTURED_ROOTS == 0
                {
                    return Err(Refusal::CheckpointIncomplete {
                        record: RecordIndex(i),
                    });
                }
                // the part's content, and at the last part the whole checkpoint's against its field
                let (field, seen) = self.ckpt_bytes.ok_or_else(|| check(i))?;
                let seen = seen.saturating_add(crate::doc_bytes::sections_bytes(&p.roots));
                if i == self.ckpt_records {
                    // refused at record 1, which holds the field (as the roots rule names a
                    // checkpoint of several records)
                    if seen != field {
                        return Err(check(1));
                    }
                    self.ckpt_bytes = None;
                } else {
                    self.ckpt_bytes = Some((field, seen));
                }
            }
            RecordBody::Compaction { rewritten, .. } => {
                let named_ok = |k: Option<KeptKind>| {
                    k.is_some_and(|k| {
                        matches!(k, KeptKind::Log { .. } | KeptKind::Checkpoint { .. })
                    })
                };
                let mut walk = self.index.kind_walk();
                let ok = rewritten.iter().all(|ix| {
                    let k = usize::try_from(ix.0).ok();
                    ix.0 < i && named_ok(k.and_then(|k| walk.kind(k)))
                });
                if !ok {
                    return Err(check(i));
                }
            }
            // an S record: verified (its MAC, at load) and kept, and the stamped log records after
            // it name it
            RecordBody::Stable { frontier } => {
                // the floored load: S moves to the record's frontier here, so every
                // later record is taken with the S it was written under (the graph's floor and its
                // resident cap). The graph doesn't compact during the load's pass (`compaction` is
                // off until `Doc::load` restores it); `Doc::load` compacts once at its end, as
                // `set_stable` does. S never goes back: `MPCE-E576` at this record
                // (a test-only bug turns the floored load off: S not moved).
                // Every S record a load takes leaves one advance, `(i, what moved)`, in record order:
                // `Doc::replay` moves the text layer's in-S summaries and its frame by it, the frame's
                // S-record index to `i`; under the test-only bug nothing moved, so the advance is empty
                // (the frame agrees with the unmoved S)
                if mode == Mode::Load {
                    let advanced = if false {
                        Vec::new()
                    } else {
                        let ids: Vec<RawId> =
                            frontier.iter().map(|e| crate::bridge::raw(*e)).collect();
                        #[cfg(debug_assertions)]
                        let before = self.graph.stable_marks();
                        let moved = self.graph.set_stable_moved(&ids).map_err(|e| match e {
                            Refusal::StableRegress => Refusal::StableRecordRegressed {
                                record: RecordIndex(i),
                            },
                            Refusal::StablePartOfChange => e,
                            _ => check(i),
                        })?;
                        #[cfg(debug_assertions)]
                        {
                            let diffed = crate::engine::stable_advance_of(
                                &before,
                                &self.graph.stable_marks(),
                            );
                            assert_eq!(
                                moved, diffed,
                                "STABLE-MARKS: the record's moved marks differ from the marks' diff"
                            );
                        }
                        moved
                    };
                    self.s_advances.push((i, advanced));
                }
                self.s_record = i;
                self.s_frontier.clone_from(frontier);
            }
            // a purge in progress (record kind 0x09): kept; its parts' order and epochs are the
            // load's to check, and its writer's (`Doc::start_archiving_purge`)
            #[cfg(feature = "unstable-history-archive")]
            RecordBody::PurgePending(_) => {}
            #[allow(unreachable_patterns)]
            _ => return Err(check(i)),
        }
        // a log record's content bytes (plain or stamped), as it is kept (after its own purge's erasure)
        let added = match &rec.body {
            RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => {
                crate::doc_bytes::body_bytes(body, &self.limits)
            }
            _ => 0,
        };
        let (crc, seal, len, out) = match from {
            Taken::Read(c, seal) => (c, seal, bytes, None),
            Taken::Encoded(b) => {
                // a record this write changed (a purge's own erasure) is sealed again as record `i`
                let b = if changed {
                    phase!(StEncodeRecord, self.seal_at(&rec, i)?)
                } else {
                    b
                };
                let n = b.as_bytes().len() as u64;
                (
                    crc_of(b.as_bytes()),
                    TailSeal::bytes(b.as_bytes()),
                    n,
                    Some(b),
                )
            }
        };
        phase!(StKeep, lp!(StKeep, self.keep(&rec, crc)));
        // a load's record (its checksum checked as it was read) is marked so; a written one isn't
        let loaded = matches!(mode, Mode::Load);
        self.tail = seal.map(|seal| TailSeal {
            at: i,
            seal,
            len,
            loaded,
        });
        self.doc_bytes = self.doc_bytes.saturating_add(added);
        // record 1's room: what this record can add to the ceiling measured, for the meter
        #[cfg(feature = "unstable-history-archive")]
        self.note_grown(i, &rec);
        if matches!(mode, Mode::Load)
            && matches!(
                rec.body,
                RecordBody::StructuredCheckpoint(_) | RecordBody::CheckpointPart(_)
            )
        {
            self.ckpt_decoded.push(rec);
        } else if matches!(mode, Mode::Load) && self.replay_decoded.room_for(&rec.body, bytes) {
            self.replay_decoded.keep(i, rec, bytes);
        } else {
            // an own edit's body, as written (no erasure of its own), goes back to the edit
            match rec.body {
                RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. }
                    if self.own_edit && !changed && matches!(mode, Mode::Write) =>
                {
                    self.own_body = Some(body);
                }
                body => lp!(StDropRecord, drop(body)),
            }
        }
        Ok(out)
    }

    /// The structured checkpoint's records the load's first pass decoded (record 1, then its
    /// parts in order), once: empty after the first call, or when there are none.
    pub(crate) fn take_ckpt_decoded(&mut self) -> Vec<Record> {
        std::mem::take(&mut self.ckpt_decoded)
    }

    /// Record `j` for a load's replay: the first pass's decode when it
    /// kept it, once, checked to be the record this store took exactly as [`Store::read`] checks a
    /// read back, but with no second decode ([`Store::recheck_kept`]); else [`Store::read`]. Masked
    /// as [`Store::read`] is while a purge is in progress.
    pub(crate) fn read_kept(
        &mut self,
        src: &dyn RecordSource,
        j: usize,
    ) -> Result<Record, Refusal> {
        match self.replay_decoded.take(j as u64) {
            Some(rec) => {
                self.recheck_kept(src, j, &rec)?;
                Ok(self.masked(rec))
            }
            None => self.read(src, j),
        }
    }

    /// Record 1 for a load's replay: the first pass's
    /// verified bytes and proof ([`Verified`]), with no second read of the host's store and no
    /// second MAC. The record the pass decoded from them, once, checked to be the record
    /// this store took (its kind and checksum against the index: `E563`); when the pass kept none
    /// (test builds' decode oracle), the same bytes decoded through the door as a read back is.
    pub(crate) fn read_checkpoint_kept<'a>(
        &mut self,
        v: Verified<'a>,
    ) -> Result<(KeptCheckpoint<'a>, Option<OwnStore>), Refusal> {
        bench_tag!("Store::read_checkpoint");
        let Verified {
            record,
            bytes,
            proof,
        } = v;
        let j = usize::try_from(record.0).map_err(|_| Refusal::LoadCheck { record })?;
        self.index.kind(j).ok_or(Refusal::LoadCheck { record })?;
        let rec = match self.replay_decoded.take(record.0) {
            Some(rec) => {
                if self.index.crc(j) != Some(crc_of(&bytes))
                    || self.index.kind(j) != Some(kind_of(&rec))
                {
                    return Err(Refusal::LoadCheck { record });
                }
                rec
            }
            None => lp!(RpCkptDecode, self.check_read(j, &bytes))?,
        };
        match rec.body {
            RecordBody::Checkpoint(c) => Ok((KeptCheckpoint::Full(c), proof)),
            RecordBody::CheckpointHead(h) => Ok((KeptCheckpoint::Head(h, bytes), proof)),
            _ => Err(Refusal::LoadCheck { record }),
        }
    }

    /// A kept record `rec` against record `j` read back through the host's store, in
    /// [`Store::read_entry`]'s order and with its refusals: the index holds `j` (`E563`), the
    /// source gives it (`E561`), its bytes carry their own checksum (what a decode checks first:
    /// `E561` otherwise), and it is the record this store took: its checksum and `rec`'s kind
    /// against the index (`E563`). The entry, read once.
    fn recheck_kept<'a>(
        &self,
        src: &'a dyn RecordSource,
        j: usize,
        rec: &Record,
    ) -> Result<std::borrow::Cow<'a, [u8]>, Refusal> {
        let record = RecordIndex(j as u64);
        self.index.kind(j).ok_or(Refusal::LoadCheck { record })?;
        let entry = src
            .read_cow(record)
            .ok_or(Refusal::StoreCorrupt { record })?;
        let (crc, kind) = match (self.index.crc(j), self.index.kind(j)) {
            (Some(c), Some(k)) => (c, k),
            _ => return Err(Refusal::LoadCheck { record }),
        };
        if !Record::checksum_ok(&entry) {
            return Err(Refusal::StoreCorrupt { record });
        }
        if crc_of(&entry) != crc || kind_of(rec) != kind {
            return Err(Refusal::LoadCheck { record });
        }
        Ok(entry)
    }

    /// After a load's replay: whatever the first pass kept and the replay didn't take, dropped.
    pub(crate) fn end_replay(&mut self) {
        self.replay_decoded = ReplayKept::default();
    }

    /// After a load's first pass: its note of the text its records hold (S7), dropped.
    fn end_text_note(&mut self) {
        self.text_note = purge::TextNote::default();
    }

    /// Append a log record holding `body`'s runs as the next change (the save side: what
    /// `Engine::edit_as` and `Engine::apply` will write as `Change::record`). `src` is the
    /// host's store, which must hold exactly the records taken so far. The runs pass the same
    /// checks as on load; on a refusal nothing changes.
    pub(crate) fn append_log(
        &mut self,
        body: Body,
        src: &dyn RecordSource,
    ) -> Result<(Canonical, Vec<(RecordIndex, Canonical)>), Refusal> {
        self.in_step(src)?;
        let bytes = self.append_log_inner(body, src)?;
        let rewrite = self.rewrite_inner(src)?;
        Ok((bytes, rewrite))
    }

    /// append a change the engine made (`Engine::edit_as`) or applied (`Engine::apply`)
    /// as the next log record, with the same checks as [`Store::apply_log`] and nothing read
    /// back (a relayed purge's rewrite waits for [`Store::rewrite_after`]). `credit`: the work
    /// units the update's own check already allowed it (its wire bound), so a record that drops
    /// the update's known runs is not refused for being shorter. The host's store isn't at hand
    /// here; it is checked to be in step at the next read (`rewrite_after`, a purge,
    /// `encode_records`). On a refusal nothing changes.
    pub(crate) fn append_change(&mut self, body: Body, credit: u64) -> Result<Canonical, Refusal> {
        self.append_with(body, credit, false, None, None)
    }

    /// [`Store::append_change`] for an edit (no credit), with the record's bytes if the paired
    /// encoder made them (`encoded`, as [`Store::append_checked_change`]'s).
    pub(crate) fn append_change_encoded(
        &mut self,
        body: Body,
        encoded: EncodedRecord,
    ) -> Result<(Canonical, Option<Body>), Refusal> {
        self.own_edit = true;
        let out = self.append_with(body, 0, false, None, encoded);
        self.own_edit = false;
        let given = self.own_body.take();
        out.map(|c| (c, given))
    }

    /// [`Store::append_change`] for `Engine::apply`: `body` holds exactly the new runs of an
    /// update checked against this graph state (its token's position, or checked again in
    /// `apply`), so the record's check skips the per-run lamport and agent-line step
    /// (`Graph::check_line_checked`; run anyway in test and debug builds). Order and units are
    /// computed in full; the walk and the debits are
    /// `step9`'s (the update's own step 9) when [`Step9::reusable`] says the record's walk would
    /// find the same, and walked otherwise (and always in those builds, which refuse with
    /// `STEP9_STALE` if the two differ).
    ///
    /// `encoded`: the record's bytes, made with the relay update (`encode::update_and_log_record`,
    /// which decodes them back), for the position and epoch named; checked to be this store's next
    /// position and its epoch, then taken through every load rule as an encoding made here is.
    pub(crate) fn append_checked_change(
        &mut self,
        body: Body,
        credit: u64,
        step9: Step9,
        encoded: Option<(ApplyPos, Epoch, Canonical)>,
    ) -> Result<Canonical, Refusal> {
        self.append_with(body, credit, true, Some(step9), encoded)
    }

    /// Every digest owed in the store, and the record bytes read (`Store::settle_digests`,
    /// a checkpoint). `exact`: as [`Store::owed_digests`]; otherwise `src` may hold records past
    /// this store's (a fork's, whose parent went on writing).
    pub(crate) fn all_owed(
        &self,
        src: &dyn RecordSource,
        exact: bool,
    ) -> Result<(SettledDigests, u64), Refusal> {
        self.all_owed_polled(src, exact, None)
    }

    /// [`Store::all_owed`] for the Swap's build (only: `cancel` `Some`): its cancel polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] records of the read (`CancelWalk::AllOwed`,
    /// `MPCE-E1082`). Reads only: a cancel leaves nothing to put back.
    pub(crate) fn all_owed_polled(
        &self,
        src: &dyn RecordSource,
        exact: bool,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<(SettledDigests, u64), Refusal> {
        let wanted = swph_acc!("all_owed.owed_records", self.owed_records());
        swph_acc!(
            "all_owed.recompute",
            self.recompute(src, &wanted, exact, None, cancel)
        )
    }

    /// The resident changes whose digest is still owed (`ContentDigest::Owed`), counted over
    /// the graph: the Swap's staged read-back asserts none (every checkpoint change loads Known
    /// or Erased).
    pub(crate) fn owed_change_count(&self) -> usize {
        self.graph
            .agents
            .iter()
            .map(|(_, l)| {
                l.entries
                    .iter()
                    .filter(|e| e.content == ContentDigest::Owed)
                    .count()
            })
            .sum()
    }

    /// The log records after `settled_through`: every owed digest is held by one of them, so zero
    /// means nothing is owed. Binary search, no read and no walk.
    pub(crate) fn unsettled_records(&self) -> u64 {
        let settled = self
            .index
            .logs_below(self.settled_through.get().saturating_add(1));
        (self.index.log_count() - settled) as u64
    }

    /// The runs in the log records after `settled_through`, in O(1): see `runs_settled`.
    pub(crate) fn unsettled_runs(&self) -> u64 {
        self.runs_taken.saturating_sub(self.runs_settled)
    }

    /// Arm the undo log for an edit's or an apply's append, with the apply position and the
    /// counters before it (O(1), no allocation).
    pub(crate) fn arm_undo(&mut self) {
        if false {
            return;
        }
        let pre = crate::graph::undo::StorePre {
            doc_bytes: self.doc_bytes,
            log_count: self.index.log_count() as u64,
            settled_through: self.settled_through.get(),
            runs_taken: self.runs_taken,
            runs_settled: self.runs_settled,
        };
        self.undo.arm(self.graph.applied, pre);
    }

    /// Disarm the undo log, after a commit that succeeded or an append that was refused.
    pub(crate) fn disarm_undo(&mut self) {
        self.undo.disarm();
    }

    /// `unsettled_records` before the armed append, from its counters: the log records past
    /// the settle point then (the append's own record is past it, so it doesn't count).
    pub(crate) fn unsettled_records_before(&self) -> u64 {
        let p = self.undo.store_before();
        let settled = self.index.logs_below(p.settled_through.saturating_add(1)) as u64;
        p.log_count.saturating_sub(settled)
    }

    /// `unsettled_runs` before the armed append, from its counters.
    pub(crate) fn unsettled_runs_before(&self) -> u64 {
        let p = self.undo.store_before();
        p.runs_taken.saturating_sub(p.runs_settled)
    }

    /// The records holding every owed digest: nothing at or before `settled_through` owes one.
    fn owed_records(&self) -> Vec<usize> {
        self.changes_after(self.settled_through)
            .map(|(j, _)| j.0 as usize)
            .collect()
    }

    /// The digests owed by the changes in `wanted`, `(agent, first seq)`, and the record bytes read:
    /// what `Engine::check_update` compares a resend with. Goes through [`Store::recompute`], the
    /// one reader.
    ///
    /// The bytes read are capped against the update's own size ([`recompute_bound`]): past it,
    /// `MPCE-E570`, and the host settles and checks again. Only the wanted runs are hashed, so a forgery is
    /// refused for the record's decode and one hash; the records come back for [`Store::owed_rest`].
    pub(crate) fn owed_digests(
        &self,
        src: &dyn RecordSource,
        wanted: &[(u64, u64)],
        wire_bytes: u64,
    ) -> Result<(SettledDigests, u64, Vec<Body>), Refusal> {
        self.owed_digests_within(src, wanted, recompute_bound(wire_bytes))
    }

    pub(crate) fn owed_digests_within(
        &self,
        src: &dyn RecordSource,
        wanted: &[(u64, u64)],
        bound: u64,
    ) -> Result<OwedRead, Refusal> {
        if wanted.is_empty() {
            return Ok((SettledDigests::new(), 0, Vec::new()));
        }
        let records = self.records_holding(wanted)?;
        let only: std::collections::BTreeSet<(u64, u64)> = wanted.iter().copied().collect();
        self.recompute_runs(src, &records, true, Some(bound), Some(&only), None)
    }

    /// The records holding the digests of `wanted`, ascending, each once.
    fn records_holding(&self, wanted: &[(u64, u64)]) -> Result<Vec<usize>, Refusal> {
        let mut records: Vec<usize> = Vec::with_capacity(wanted.len());
        for (a, s) in wanted {
            let at = self
                .graph
                .entry_of(RawId::new(*a, *s))
                .map(|e| e.at)
                .ok_or(Refusal::Invariant {
                    name: "an owed change without its entry",
                })?;
            records.push(
                self.record_at(at)
                    .ok_or(Refusal::Invariant {
                        name: "an owed change without its record",
                    })?
                    .0 as usize,
            );
        }
        records.sort_unstable();
        records.dedup();
        Ok(records)
    }

    /// The one place an owed digest is recomputed: from records through the door,
    /// each passing its CRC-32C against the index (`MPCE-E561`, `E563`), under a header whose key
    /// check is this document's key (another key's is `E571` at record 0, and a zeroed check value
    /// is a malformed header, `E563`, as at a load). CRC-32C and the key check guard against
    /// accident, not tampering. That is enough here because a log record read back passes the strict
    /// decoder and integrates like a wire update, and is the same bytes an eager reload would read.
    /// A pending purge is erased from what is read first, so its content is never hashed: such a run
    /// settles as erased. Each record is read once. Returns the record bytes read for the caller to
    /// meter. `cancel` (the Swap's build only) is polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] records read.
    fn recompute(
        &self,
        src: &dyn RecordSource,
        records: &[usize],
        exact: bool,
        bound: Option<u64>,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<(SettledDigests, u64), Refusal> {
        let (out, bytes, _) = self.recompute_runs(src, records, exact, bound, None, cancel)?;
        Ok((out, bytes))
    }

    /// [`Store::recompute`], hashing only the runs in `wanted` when it is given, and handing back what
    /// was read so [`Store::owed_rest`] can finish those records without reading them again.
    fn recompute_runs(
        &self,
        src: &dyn RecordSource,
        records: &[usize],
        exact: bool,
        bound: Option<u64>,
        wanted: Option<&std::collections::BTreeSet<(u64, u64)>>,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<(SettledDigests, u64, Vec<Body>), Refusal> {
        bench_tag!("Store::recompute_runs");
        let mut out = SettledDigests::new();
        let mut read = Vec::new();
        if records.is_empty() {
            return Ok((out, 0, read));
        }
        span!(RecomputeTotal);
        if exact {
            self.in_step(src)?;
        } else if src.len() < self.index.len() as u64 {
            return Err(check(src.len()));
        }
        // the bound first: past it no record is read at all (with a host's `record_len`)
        if let Some(b) = bound {
            let mut total = 0u64;
            for &j in records {
                let record = RecordIndex(j as u64);
                total = total.saturating_add(
                    src.record_len(record)
                        .ok_or(Refusal::StoreCorrupt { record })?,
                );
                if total > b {
                    return Err(Refusal::ResendNeedsSettle);
                }
            }
        }
        phase!(RecomputeHeader, {
            let header = src.read(RecordIndex(0)).ok_or(Refusal::StoreCorrupt {
                record: RecordIndex(0),
            })?;
            let took = self.took(0, || crc_of(&header));
            let decoded = self.decode_entry(0, &header, took)?;
            // an absent check value is a malformed header (E563); another key's is E571
            match decoded.first().map(|r| &r.body) {
                Some(RecordBody::Header(h)) if h.key_check == [0; 32] => return Err(check(0)),
                Some(RecordBody::Header(h)) if !key_check_ok(&self.graph.key, &h.key_check) => {
                    return Err(Refusal::StoreKeysWrong)
                }
                Some(RecordBody::Header(_)) => {}
                _ => return Err(check(0)),
            }
            Ok::<(), Refusal>(())
        })?;
        let mut bytes = 0u64;
        let mut ticks = 0u64;
        for &j in records {
            crate::history::stride_tick(cancel, &mut ticks, crate::history::CancelWalk::AllOwed)?;
            let record = RecordIndex(j as u64);
            let entry = src.read(record).ok_or(Refusal::StoreCorrupt { record })?;
            bytes = bytes.saturating_add(entry.len() as u64);
            let mut rec = phase!(RecomputeDecode, self.check_read(j, &entry))?;
            if !self.pending.is_empty() {
                purge::erase_record(&mut rec, &self.pending);
            }
            let Some(body) = log_body(rec.body) else {
                return Err(check(j as u64));
            };
            match wanted {
                None => self.walk_digests(body, &mut out).map_err(|e| {
                    if matches!(e, Refusal::Invariant { .. }) {
                        e
                    } else {
                        check(j as u64)
                    }
                })?,
                Some(w) => {
                    let need = |a: u64, s: u64| w.contains(&(a, s));
                    let runs = phase!(
                        RecomputeRuns,
                        body_runs_for(&body, BodyFrom::Store, &self.limits, &need)
                    )
                    .map_err(|_| check(j as u64))?;
                    for r in runs.into_iter().filter(|r| need(r.run.agent, r.run.start)) {
                        let d = if r.purged {
                            None
                        } else {
                            Some(phase!(
                                RecomputeHash,
                                content_digest_keyed(&self.graph.keyed, &r.run)
                            ))
                        };
                        out.insert((r.run.agent, r.run.start), d);
                    }
                    read.push(body);
                }
            }
        }
        Ok((out, bytes, read))
    }

    /// The rest of the digests of records [`Store::owed_digests`] read for a resend that proved genuine,
    /// so a no-op's `apply` keeps the whole of each record: a sender can't then go through a record's runs
    /// one by one, each paying for the record again. No record is read.
    pub(crate) fn owed_rest(
        &self,
        read: Vec<Body>,
        out: &mut SettledDigests,
    ) -> Result<(), Refusal> {
        for body in read {
            self.walk_digests(body, out)?;
        }
        Ok(())
    }

    /// The digests of every run of `body` not already in `out`: what `content_digest_keyed` gives over
    /// `run_payload`, taken straight from the decoded record with no per-run allocation once the buffers
    /// have grown. Test builds check every digest, purged runs included, against that path.
    fn walk_digests(&self, body: Body, out: &mut SettledDigests) -> Result<(), Refusal> {
        let Body { roots, runs, .. } = body;
        let table = Body::new(roots, Vec::new());
        let mut one = Body::new(Vec::with_capacity(1), Vec::with_capacity(1));
        let mut buffers = encode::UpdateBuffers::default();
        let mut parents: Vec<RawId> = Vec::new();
        for mut run in runs {
            let guard = phase_guard!(RecomputeRuns);
            let (agent, start, lamport) = (run.agent.get(), run.seq.get(), run.lamport.get());
            if out.contains_key(&(agent, start)) {
                continue;
            }
            let len = run.len().ok_or(Refusal::CounterOverflow)?;
            let purged = run.segments.iter().any(|s| matches!(s, crate::codec::Segment::TextInsert(x) if x.content.iter().any(|p| matches!(p, crate::codec::ContentPiece::Purged(_)))));
            if purged {
                out.insert((agent, start), None);
                continue;
            }
            parents.clear();
            parents.extend(run.parents.iter().map(|p| crate::bridge::raw(*p)));
            // one root for the whole run (a merge names none: the table's path)
            let one_root = run
                .segments
                .first()
                .and_then(crate::codec::Segment::root)
                .filter(|r| run.segments.iter().all(|s| s.root() == Some(*r)));
            #[allow(unused_mut)]
            let mut d = if let Some(first_root) = one_root {
                let name = table.root_name(first_root).ok_or(Refusal::Invariant {
                    name: "a run's root outside the table",
                })?;
                if one.roots.first().map(String::as_str) != Some(name) {
                    one.roots.clear();
                    one.roots.push(name.to_owned());
                }
                for seg in &mut run.segments {
                    seg.set_root(0);
                    seg.strip_provenance();
                }
                one.runs.push(run);
                let payload = encode::update_unchecked_into(&one, &mut buffers);
                drop(guard);
                let d = phase!(
                    RecomputeHash,
                    content_digest_parts(
                        &self.graph.keyed,
                        agent,
                        start,
                        len,
                        lamport,
                        &parents,
                        payload
                    )
                );
                one.runs.clear();
                d
            } else {
                // several roots in one run: the table's remapping
                let payload = crate::bridge::run_payload(&table, &run, &self.limits)?;
                drop(guard);
                phase!(
                    RecomputeHash,
                    content_digest_parts(
                        &self.graph.keyed,
                        agent,
                        start,
                        len,
                        lamport,
                        &parents,
                        &payload
                    )
                )
            };
            out.insert((agent, start), Some(d));
        }
        Ok(())
    }

    /// `Engine::settle_digests`: every owed digest kept, or nothing on an error. Metered as new
    /// changes of the records' sizes.
    pub(crate) fn settle_digests(
        &mut self,
        src: &dyn RecordSource,
    ) -> Result<crate::history::Settled, Refusal> {
        let (digests, bytes) = self.all_owed(src, true)?;
        let m = self.graph.charge_m();
        let units = if digests.is_empty() {
            0
        } else {
            work::units(bytes, 0, m)
        };
        span!(SettleInstall);
        let mut changes = 0u64;
        for ((a, s), d) in digests {
            let id = RawId::new(a, s);
            if self
                .graph
                .entry_of(id)
                .is_some_and(|e| e.content == ContentDigest::Owed)
            {
                self.graph.settle_digest(id, d);
                changes += 1;
            }
        }
        self.graph.maintenance_total = self.graph.maintenance_total.saturating_add(units);
        self.settled_through = self.graph.applied;
        self.runs_settled = self.runs_taken;
        Ok(crate::history::Settled {
            changes,
            work_units: units,
        })
    }

    /// `Engine::set_stable`'s settle: the digests of `wanted` kept, the changes compacting is about to
    /// drop, or nothing on an error. Reads only their records; metered as `settle_digests`.
    pub(crate) fn settle_named(
        &mut self,
        src: &dyn RecordSource,
        wanted: &[(u64, u64)],
    ) -> Result<(), Refusal> {
        let records = self.records_holding(wanted)?;
        let (digests, bytes) = self.recompute(src, &records, true, None, None)?;
        let units = if bytes == 0 {
            0
        } else {
            work::units(bytes, 0, self.graph.charge_m())
        };
        if wanted.iter().any(|k| !digests.contains_key(k)) {
            return Err(Refusal::Invariant {
                name: "an owed digest no record gave",
            });
        }
        for (a, s) in wanted {
            let d = digests.get(&(*a, *s)).copied().flatten();
            self.graph.settle_digest(RawId::new(*a, *s), d);
        }
        self.graph.maintenance_total = self.graph.maintenance_total.saturating_add(units);
        Ok(())
    }

    /// The Swap's replay of a change record: the keyed content digest of each run of `body` (the
    /// record's decoded body, in memory) put in `stash`, the graph untouched (the change stays
    /// owed, as a full load leaves one above S). A purged run has no digest and is not stashed (a
    /// replayed record is never a purge). Not metered: the replay is off the edit path.
    pub(crate) fn stash_replayed(
        &self,
        body: Body,
        stash: &mut crate::history::ReplayedDigests,
    ) -> Result<(), Refusal> {
        let mut out = SettledDigests::new();
        self.walk_digests(body, &mut out)?;
        for (k, d) in out {
            if let Some(d) = d {
                stash.insert(k, d);
            }
        }
        Ok(())
    }

    /// A compacting S step of the Swap's replay: exactly the owed digests `wanted` (the changes
    /// moving into S) settled from `stash`, and taken out of it; no record is read. One the stash
    /// doesn't hold refuses (`MPCE-E990`) before anything is settled. Not metered: the replay is
    /// off the edit path.
    pub(crate) fn settle_stashed(
        &mut self,
        stash: &mut crate::history::ReplayedDigests,
        wanted: &[(u64, u64)],
    ) -> Result<(), Refusal> {
        if wanted.iter().any(|k| !stash.contains_key(k)) {
            return Err(Refusal::Invariant {
                name: "an owed digest the Swap's replay did not stash",
            });
        }
        for (a, s) in wanted {
            let d = stash.remove(&(*a, *s));
            self.graph.settle_digest(RawId::new(*a, *s), d);
        }
        Ok(())
    }

    /// The position and epoch this store's next record takes.
    pub(crate) fn next_record(&self) -> Option<(ApplyPos, Epoch)> {
        Some((self.graph.applied_through().checked_next()?, self.epoch))
    }

    fn append_with(
        &mut self,
        body: Body,
        credit: u64,
        line_checked: bool,
        step9: Option<Step9>,
        encoded: Option<(ApplyPos, Epoch, Canonical)>,
    ) -> Result<Canonical, Refusal> {
        self.credit = credit;
        self.line_checked = line_checked;
        self.step9 = step9;
        let out = self.append_log_encoded(body, &MemSource(Vec::new()), encoded);
        self.credit = 0;
        self.line_checked = false;
        self.step9 = None;
        out
    }

    /// a writable copy for `Engine::fork`: the same records index and graph (a new
    /// replica number), continuing this store's apply positions. O(roots + frontier):
    /// the index and the graph's lines are persistent and shared.
    pub(crate) fn fork(&self) -> Store {
        Store {
            epoch: self.epoch,
            header: self.header.clone(),
            graph: self.graph.fork(),
            index: self.index.clone(),
            last_non_log_stable: self.last_non_log_stable,
            index_commit: self.index_commit,
            names: self.names.clone(),
            bare_logs: self.bare_logs,
            #[cfg(feature = "unstable-history-archive")]
            cut_anchor: std::sync::Mutex::default(),
            #[cfg(feature = "unstable-history-archive")]
            pending_purges: self.pending_purges.clone(),
            #[cfg(feature = "unstable-history-archive")]
            purges_taken: self.purges_taken.clone(),
            #[cfg(feature = "unstable-history-archive")]
            ckpt_ceiling: self.ckpt_ceiling,
            #[cfg(feature = "unstable-history-archive")]
            log_over: self.log_over,
            #[cfg(feature = "unstable-history-archive")]
            ckpt_grown: self.ckpt_grown,
            limits: self.limits,
            load_raise: None,
            write_mutant: self.write_mutant,
            pending: self.pending.clone(),
            credit: 0,
            ckpt_records: self.ckpt_records,
            ckpt_decoded: Vec::new(),
            replay_decoded: ReplayKept::default(),
            text_note: purge::TextNote::default(),
            undo: crate::graph::undo::FrontierUndo::default(),
            line_checked: false,
            own_edit: false,
            own_body: None,
            step9: None,
            mac_key: self.mac_key.clone(),
            pset_root: self.pset_root.clone(),
            last_purge: self.last_purge,
            settled_through: self.settled_through,
            runs_taken: self.runs_taken,
            runs_settled: self.runs_settled,
            adopted: self.adopted,
            forked: Some(ForkProof {
                replica: self.graph.replica,
                at: self.graph.applied,
                records: self.index.len(),
                adopted: self.adopted,
            }),
            links: self.links.clone(),
            loaded_links: self.loaded_links.clone(),
            s_record: self.s_record,
            s_frontier: self.s_frontier.clone(),
            s_advances: Vec::new(),
            s_start: Vec::new(),
            doc_bytes: self.doc_bytes,
            ckpt_bytes: None,
            // a fork's copy: no longer the load's own record
            tail: self.tail.map(TailSeal::unloaded),
        }
    }

    /// The Swap's scratch copy: this store as it stands, the SAME replica (its graph cloned, not
    /// forked: no new replica number), its fork proof, chain, tail and S unchanged.
    /// O(roots + frontier): the index and the graph's lines are copy on write. Taken between
    /// records, where the edit and replay scratch (own body, step 9, undo, the replay's kept
    /// records, the text note, S advances) is at rest: those start empty, as a
    /// fork's.
    pub(crate) fn clone_same_identity(&self) -> Store {
        debug_assert!(
            self.s_advances.is_empty() && self.own_body.is_none() && self.step9.is_none(),
            "SWAP-SCRATCH: a store copied with scratch in flight"
        );
        Store {
            epoch: self.epoch,
            header: self.header.clone(),
            graph: self.graph.clone(),
            index: self.index.clone(),
            last_non_log_stable: self.last_non_log_stable,
            index_commit: self.index_commit,
            names: self.names.clone(),
            bare_logs: self.bare_logs,
            // a Swap build's document is no archive store's: no anchor to carry
            #[cfg(feature = "unstable-history-archive")]
            cut_anchor: std::sync::Mutex::default(),
            #[cfg(feature = "unstable-history-archive")]
            pending_purges: self.pending_purges.clone(),
            #[cfg(feature = "unstable-history-archive")]
            purges_taken: self.purges_taken.clone(),
            #[cfg(feature = "unstable-history-archive")]
            ckpt_ceiling: self.ckpt_ceiling,
            #[cfg(feature = "unstable-history-archive")]
            log_over: self.log_over,
            #[cfg(feature = "unstable-history-archive")]
            ckpt_grown: self.ckpt_grown,
            limits: self.limits,
            load_raise: self.load_raise,
            write_mutant: self.write_mutant,
            pending: self.pending.clone(),
            credit: self.credit,
            ckpt_records: self.ckpt_records,
            ckpt_decoded: self.ckpt_decoded.clone(),
            replay_decoded: ReplayKept::default(),
            text_note: purge::TextNote::default(),
            undo: crate::graph::undo::FrontierUndo::default(),
            line_checked: false,
            own_edit: false,
            own_body: None,
            step9: None,
            mac_key: self.mac_key.clone(),
            pset_root: self.pset_root.clone(),
            last_purge: self.last_purge,
            settled_through: self.settled_through,
            runs_taken: self.runs_taken,
            runs_settled: self.runs_settled,
            adopted: self.adopted,
            forked: self.forked,
            links: self.links.clone(),
            loaded_links: self.loaded_links.clone(),
            s_record: self.s_record,
            s_frontier: self.s_frontier.clone(),
            s_advances: Vec::new(),
            s_start: self.s_start.clone(),
            doc_bytes: self.doc_bytes,
            ckpt_bytes: self.ckpt_bytes,
            tail: self.tail,
        }
    }

    /// purge targets applied whose earlier records aren't rewritten yet (what a record
    /// read back must still have erased before its content is used).
    pub(crate) fn pending(&self) -> &purge::Targets {
        &self.pending
    }

    /// The purges in progress this store's records hold (record kind `0x09`), in ascending
    /// `target_purge_epoch` (`Doc::pending_purges`).
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn pending_purges(&self) -> &[crate::archive::PendingPurge] {
        &self.pending_purges
    }

    /// The next purge's `target_purge_epoch`: one past the last purge in
    /// progress, else one past record 0's anchor (`purge_epoch`; 0 with none).
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn next_purge_epoch(&self) -> u64 {
        let anchored = crate::archive::live_anchor(&self.header)
            .ok()
            .flatten()
            .map_or(0, |a| a.purge_epoch);
        self.pending_purges
            .last()
            .map_or(anchored, |p| p.target_purge_epoch)
            .saturating_add(1)
    }

    /// A purge in progress taken (Step (a)'s, or a load's at its last part): kept, and its targets
    /// hidden as an applied purge's are: pending (every record read back is erased of them), and
    /// the content digests of the changes holding them erased (a load's; Step (a)'s take did
    /// both already, so this is a no-op there but for the list).
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn take_pending_purge(
        &mut self,
        purge: crate::archive::PendingPurge,
        targets: &purge::Targets,
    ) {
        self.hide_purged(targets);
        self.pending_purges.push(purge);
    }

    /// Append one part of a purge in progress (record kind `0x09`, `body`) as this store's next
    /// record, sealed with its chained MAC as a stamped log record is (an archiving store is a
    /// stamped-log store). Returns its bytes, for the host to write in Step (a)'s transaction.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn append_purge_pending(
        &mut self,
        body: crate::codec::PurgePendingBody,
        src: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        if self.index.is_empty() || !self.stamped() {
            return Err(Refusal::Invariant {
                name: "a purge in progress outside a stamped-log store",
            });
        }
        let i = self.index.len() as u64;
        let rec = Record::new(self.epoch, RecordBody::PurgePending(body));
        let enc = encode::record(&rec, &self.limits).map_err(Refusal::Decode)?;
        let enc = self.seal_stamped(enc, i)?;
        let len = enc.len() as u64;
        match self.take(
            i,
            rec,
            len,
            Taken::Encoded(enc),
            Mutant::NONE,
            Mode::Write,
            src,
        )? {
            Some(bytes) => Ok(bytes),
            None => Err(Refusal::Invariant {
                name: "a written record has bytes",
            }),
        }
    }

    /// The graph a checkpoint describes (its compacted prefixes, then every change above them,
    /// `Graph::restore_compacted`): every change, re-checked as
    /// `Graph::restore` checks persisted entries (counters, gap-free seqs, parents in a causal
    /// order, lamport, the agent's own line), its content digest as kept (its structure digest
    /// is a function of those fields, never kept); the position is the checkpoint's.
    /// `Err` if anything is off: the load check (`MPCE-E563`), or, for a change naming a parent
    /// compacted below its prefix's kept changes, a lamport above what its parents allow
    /// (`MPCE-E1002`: such a parent allows at most that prefix's ceiling + 1, a readable parent its
    /// lamport + 1).
    fn restore_checkpoint(
        &mut self,
        c: &crate::codec::Checkpoint,
    ) -> Result<(), crate::graph::store::RestoreRefused> {
        self.restore_graph(c.at, &c.prefixes, &c.floor, &c.changes)
    }

    /// The graph a checkpoint's graph section describes (its position, prefixes and changes), restored
    /// on this empty store (from a validated head too, with no runs decoded).
    /// The same checks and refusals as [`Store::restore_checkpoint`].
    fn restore_graph(
        &mut self,
        at: ApplyPos,
        prefixes: &[crate::codec::CheckpointPrefix],
        floor: &crate::codec::CheckpointFloor,
        changes: &[crate::codec::CheckpointChange],
    ) -> Result<(), crate::graph::store::RestoreRefused> {
        use crate::graph::check::{own_line_rule, two_on_one_line, Site};
        use crate::graph::{Entry, RawId};
        let key = self.graph.key.clone();
        let entries = lp!(StRestoreEntries, {
            let mut entries: Vec<(u64, Entry)> = Vec::with_capacity(changes.len());
            for ch in changes {
                let parents: Vec<RawId> =
                    ch.parents.iter().map(|p| crate::bridge::raw(*p)).collect();
                // a checkpoint's change naming two parents on one agent's line: `MPCE-E1000`, first, as
                // a log record's at replay
                if own_line_rule(Site::Replay) && two_on_one_line(&parents) {
                    let event = EventId {
                        agent: ch.agent,
                        seq: ch.seq,
                    };
                    return Err(crate::graph::store::RestoreRefused::OwnLineParents { event });
                }
                if ch.at > at {
                    return Err(crate::graph::store::RestoreRefused::Check);
                }
                entries.push((
                    ch.agent.get(),
                    Entry {
                        start: ch.seq.get(),
                        len: ch.len,
                        lamport: ch.lamport.get(),
                        parents,
                        content: ContentDigest::from_checkpoint(ch.content_digest),
                        at: ch.at,
                        covered: 0,
                    },
                ));
            }
            entries.sort_by_key(|(a, e)| (e.at, e.lamport, *a, e.start));
            entries
        });
        let mut g = if prefixes.is_empty() && floor.agents.is_empty() {
            lp!(StRestoreInto, Graph::restore_why(key, entries))?
        } else {
            let mut restored = Vec::with_capacity(prefixes.len());
            for p in prefixes {
                if p.max_at > at {
                    return Err(crate::graph::store::RestoreRefused::Check);
                }
                // at the length it holds: a later compaction reserves what it adds
                let mut recent = Vec::with_capacity(p.recent.len());
                recent.extend(p.recent.iter().map(|(s, l)| (s.get(), l.get())));
                let prefix = crate::graph::compact::Prefix {
                    next: p.next,
                    top_lamport: 0,
                    changes: p.changes,
                    structure: p.structure,
                    content: p.content,
                    recent,
                    max_at: p.max_at,
                    c_max: p.top_in_compacted_frontier,
                    // a checkpoint's prefix is compacted changes (a floor is its own block, version 2)
                    kind: crate::graph::compact::PrefixKind::Compacted,
                };
                restored.push((p.agent.get(), prefix, p.top_in_frontier));
            }
            let s: Vec<RawId> = self
                .s_frontier
                .iter()
                .map(|e| crate::bridge::raw(*e))
                .collect();
            let tiered = floor
                .agents
                .iter()
                .map(|f| {
                    (
                        f.agent.get(),
                        crate::graph::compact::Floor::new(
                            f.next,
                            f.top_lamport.get(),
                            f.top_at_head,
                        ),
                        // one bit (version 4): at the head M is F
                        f.top_at_head,
                    )
                })
                .collect();
            lp!(
                StRestoreInto,
                Graph::restore_floored_why(key, restored, (tiered, floor.changes), entries, &s)
            )?
        };
        g.applied = at;
        if g.is_compacted() && false {
            g.restart_cut_index(at.get());
        }
        let replica = self.graph.replica;
        g.replica = replica;
        // the document's cap, which the load set before its first record, holds through the
        // checkpoint's graph too (the log tail after it is replayed under it)
        g.resident_cap = self.graph.resident_cap;
        // and its persistent sets' key (the header's nonce, `sync_pset_key`)
        g.pset_key = self.graph.pset_key.clone();
        self.graph = g;
        self.settled_through = at;
        Ok(())
    }

    /// take a checkpoint the engine made as this store's record 1 (a fork at an older
    /// version: its records are the header and this checkpoint). Returns the record's bytes.
    pub(crate) fn take_checkpoint(
        &mut self,
        c: crate::codec::Checkpoint,
    ) -> Result<Canonical, Refusal> {
        self.take_checkpoint_as(c, None)
    }

    /// [`Store::take_checkpoint`] for a single-replica fork: the graph is restored from `live` (its
    /// S unset) while the bytes kept as record 1 are `stored`'s, the S = head form the fork's own
    /// writer writes for that state (its position and content are `live`'s). Returns the record's
    /// bytes.
    pub(crate) fn take_checkpoint_stored(
        &mut self,
        live: crate::codec::Checkpoint,
        stored: crate::codec::Checkpoint,
    ) -> Result<Canonical, Refusal> {
        if stored.at != live.at || stored.doc_bytes != live.doc_bytes {
            return Err(Refusal::Invariant {
                name: "a fork's stored checkpoint is not its live one's state",
            });
        }
        self.take_checkpoint_as(live, Some(stored))
    }

    /// `c`'s graph restored on this empty store, nothing sealed or kept (a single-replica fork's
    /// scratch, from which its writer takes the stored form).
    pub(crate) fn restore_unsealed(&mut self, c: &crate::codec::Checkpoint) -> Result<(), Refusal> {
        self.restore_checkpoint(c)
            .map_err(|w| restore_refused(w, 1))
    }

    fn take_checkpoint_as(
        &mut self,
        c: crate::codec::Checkpoint,
        stored: Option<crate::codec::Checkpoint>,
    ) -> Result<Canonical, Refusal> {
        let sealed_rec = stored.map(|s| Record::new(self.epoch, RecordBody::Checkpoint(s)));
        let mut rec = Record::new(self.epoch, RecordBody::Checkpoint(c));
        // over a limit in force, typed
        let typed = |e| match e {
            Refusal::Decode(d) => {
                let c = rec.body.checkpoint();
                let piece = c.map_or(0, crate::engine::largest_piece);
                let bytes = crate::codec::encode::record_bytes_unchecked(&rec);
                crate::engine::checkpoint_over_limit(d, bytes, piece, &self.limits)
            }
            e => e,
        };
        let sealed = self
            .seal(sealed_rec.unwrap_or_else(|| rec.clone()))
            .map_err(typed)?;
        // a store that keeps an archive: record 1 with the room its purges may need (MPCE-E1010)
        #[cfg(feature = "unstable-history-archive")]
        if purge_room::asked(&self.header) {
            self.ckpt_ceiling = Some(purge_room::has_room(sealed.as_bytes(), &self.limits)?);
        }
        if let Some((_, mac)) = Record::checkpoint_mac_split(sealed.as_bytes()) {
            rec.mac.copy_from_slice(mac);
        }
        let len = sealed.len() as u64;
        match self.take(
            1,
            rec,
            len,
            Taken::Encoded(sealed),
            Mutant::NONE,
            Mode::Write,
            &MemSource(Vec::new()),
        ) {
            Ok(Some(b)) => Ok(b),
            _ => Err(Refusal::Invariant {
                name: "a fork's checkpoint failed the load rules",
            }),
        }
    }

    /// the checkpoint position this store starts from, if its record 1 is a checkpoint.
    pub(crate) fn checkpoint_at(&self) -> Option<ApplyPos> {
        match self.index.kind(1) {
            Some(KeptKind::Checkpoint { at }) => Some(at),
            _ => None,
        }
    }

    pub(crate) fn checkpoint_records(&self) -> u64 {
        self.ckpt_records
    }

    /// The store's records as this document holds them (its index's length): what the Swap's
    /// `prepare_cut` records as the job's snapshot.
    pub(crate) fn record_count(&self) -> u64 {
        self.index.len() as u64
    }

    /// The fuzz rig's prefix exclusion: the store's length at its last purge's switch, as
    /// loaded: that purge's record, the marker(s) after it and, after a marker, an S record. 0 with
    /// no purge record in the index, and for a purge that rewrote nothing (no marker after its
    /// record, which isn't the last). A purge record that is the last record counts (its marker may
    /// be cut off): it can't be told from one that rewrote nothing. No check, no refusal. Read by the
    /// fuzz property and by `seed_corpus_check`'s row
    /// `gen_end_excludes_only_a_generation_or_a_last_record_purge`.
    #[cfg(fuzzing)]
    pub(crate) fn gen_end(&self) -> u64 {
        if self.last_purge == ApplyPos::ZERO {
            return 0;
        }
        let len = self.index.len();
        let purge = Some(KeptKind::Log {
            at: self.last_purge,
        });
        let Some(j) = (0..len).rev().find(|&j| self.index.kind(j) == purge) else {
            return 0;
        };
        let mut end = j + 1;
        while self.index.kind(end) == Some(KeptKind::Compaction) {
            end += 1;
        }
        if end == j + 1 {
            return if end == len { end as u64 } else { 0 };
        }
        if self.index.kind(end) == Some(KeptKind::Stable) {
            end += 1;
        }
        end as u64
    }

    pub(crate) fn doc_bytes(&self) -> u64 {
        self.doc_bytes
    }

    /// A checkpoint's `doc_bytes` field, as a load restores it (a test-only bug drops it).
    fn restored(field: u64) -> u64 {
        field
    }

    /// the limits records are checked under.
    pub(crate) fn limits(&self) -> &Limits {
        &self.limits
    }

    /// The `Engine::apply` side of a change: append its record and apply it,
    /// reading nothing. If it holds a purge (a relayed one), the purged content leaves memory
    /// now and the earlier records are left for [`Store::rewrite_after`], which the host calls
    /// next and writes in the same transaction.
    pub(crate) fn apply_log(
        &mut self,
        body: Body,
        src: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        self.in_step(src)?;
        self.append_log_inner(body, src)
    }

    /// `Engine::rewrite_after`: after an apply that held a purge, rewrite
    /// every earlier record holding the purged content, reading each back through the host's
    /// store (which must already hold the applied record), and append a compaction marker
    /// naming them. Returns the records to write, in index order, the marker last; empty when
    /// nothing is pending. `E561`/`E563` if the host's store can't give a record or gives
    /// another (the host then discards this replica and reloads it from the purged primary).
    pub(crate) fn rewrite_after(&mut self, src: &dyn RecordSource) -> Result<Rewrites, Refusal> {
        self.in_step(src)?;
        self.rewrite_inner(src)
    }

    /// The pending rewrite, without the host's-store length check (a local purge runs it
    /// before the host has written the purge's record). The reads and seals come first
    /// ([`purge::erase_plan`]): a refusal there changes nothing, the targets still pending.
    fn rewrite_inner(&mut self, src: &dyn RecordSource) -> Result<Rewrites, Refusal> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        if self.write_mutant.is(StoreMutant::SkipRewriteAfter) {
            self.pending.clear();
            return Ok(Vec::new());
        }
        let plan = purge::erase_plan(self, src, &self.pending, self.write_mutant)?;
        self.finish_rewrite(plan, src)
    }

    /// A planned rewrite ([`purge::erase_plan`]) taken: the pending targets cleared, the
    /// rewritten records' checksums kept, and the marker(s) naming them appended. A marker
    /// refuses only on an engine bug: the records it names were just sealed by this store, and
    /// [`marker_capacity`] splits the names so that each marker is within the limits.
    fn finish_rewrite(
        &mut self,
        plan: Vec<purge::Planned>,
        src: &dyn RecordSource,
    ) -> Result<Rewrites, Refusal> {
        self.pending.clear();
        let mut rewrite = Vec::new();
        for (j, bytes, _) in purge::erase_apply(self, plan) {
            rewrite.push((RecordIndex(j as u64), bytes));
        }
        if !rewrite.is_empty() {
            // in a stamped-log store each marker lists the rewritten records' new MAC tags, so an
            // in-place un-purge (old bytes, old MAC) is refused at load (E575 at the record); as
            // many markers as the record limit needs, each naming its own records
            let named: Vec<(RecordIndex, Option<[u8; crate::codec::RECORD_MAC_BYTES]>)> = rewrite
                .iter()
                .map(|(i, b)| {
                    (
                        *i,
                        usize::try_from(i.0)
                            .ok()
                            .and_then(|j| mac_tag(self.index.kind(j), b.as_bytes())),
                    )
                })
                .collect();
            let chunk = if self.stamped() {
                marker_capacity(&self.limits)
            } else {
                named.len()
            };
            let parts = named.chunks(chunk.max(1));
            for part in parts {
                let ix: Vec<RecordIndex> = part.iter().map(|(i, _)| *i).collect();
                let tags = if self.stamped() {
                    Some(
                        part.iter()
                            .map(|(_, t)| {
                                t.ok_or(Refusal::Invariant {
                                    name: "a rewritten record without a MAC",
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    )
                } else {
                    None
                };
                let at = RecordIndex(self.index.len() as u64);
                let marker = self.append_compaction_inner(ix, tags, src)?;
                rewrite.push((at, marker));
            }
        }
        Ok(rewrite)
    }

    fn append_log_inner(
        &mut self,
        body: Body,
        src: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        self.append_log_encoded(body, src, None)
    }

    /// A change whose record is over `Limits::record_bytes`: `MPCE-E980`, with the bytes over,
    /// its erase room (`room`) counted. Nothing was written.
    fn over(&self, e: Refusal, rec: &Record, room: u64) -> Refusal {
        match e {
            Refusal::Decode(crate::codec::DecodeRefusal::FrameTooLarge) => record_too_large(
                (encode::record_bytes_unchecked(rec) as u64).saturating_add(room),
                &self.limits,
            ),
            e => e,
        }
    }

    /// [`Store::append_log_inner`], with the record's bytes already made for `(position,
    /// epoch)` (see [`Store::append_checked_change`]).
    fn append_log_encoded(
        &mut self,
        body: Body,
        src: &dyn RecordSource,
        encoded: Option<(ApplyPos, Epoch, Canonical)>,
    ) -> Result<Canonical, Refusal> {
        if self.index.is_empty() {
            return Err(Refusal::Invariant {
                name: "a store without its header: create one with Store::new",
            });
        }
        let at = self
            .graph
            .applied_through()
            .checked_next()
            .ok_or(Refusal::CounterOverflow)?;
        let enc = match encoded {
            Some((a, e, b)) if a == at && e == self.epoch => Some(b),
            Some(_) => {
                return Err(Refusal::Invariant {
                    name: "a record encoded for another position or epoch",
                })
            }
            None => None,
        };
        let i = self.index.len() as u64;
        let room = erase_room(&body);
        // a stamped log record in a stamped-log store, sealed as record `i` (`MPCE-E566` there with
        // no store secret, in a release build)
        let rec = self.log_record(at, self.epoch, body);
        // encoded (and checked) once: its length meters the walk, its bytes are the record's
        let enc = match enc {
            Some(b) => b,
            None => {
                phase!(StEncodeLen, self.seal_at(&rec, i)).map_err(|e| self.over(e, &rec, room))?
            }
        };
        let len = enc.len() as u64;
        // every log record, whatever makes it (an edit, a restore, an applied update, a request of
        // parts, a purge), asked here alone, before anything is taken. A purge's own record holds no
        // text (its room is the fixed part alone) and is its update and some 90 bytes. It fits only
        // because a purge is cut by this same check ([`log_record_fits`]): one change while its
        // record and its room are within `record_bytes`, several past that (the rows at the least
        // `record_bytes` a document takes: `tests/purge_several_release.rs`,
        // `tests/purge_room_release.rs`)
        room_fits(len, room, &self.limits)?;
        // `take` changes nothing unless every check passed (the graph's check, then its apply;
        // a purge's reads come before either)
        match self.take(
            i,
            rec,
            len,
            Taken::Encoded(enc),
            self.write_mutant,
            Mode::Write,
            src,
        ) {
            Ok(Some(bytes)) => Ok(bytes),
            Ok(None) => Err(Refusal::Invariant {
                name: "a written record has bytes",
            }),
            Err(Refusal::LoadCheck { record }) if record.0 == i => {
                Err(Refusal::AppendFailsLoadRules {
                    record,
                    spent: crate::refusal::WorkSpent::ZERO,
                })
            }
            Err(e) => Err(e),
        }
    }

    /// Append a compaction marker naming `rewritten` (strictly ascending earlier log records).
    /// It has no position, no seq and no change.
    /// In a stamped-log store the marker is sealed: each named record's MAC tag read back from `src`.
    pub(crate) fn append_compaction(
        &mut self,
        rewritten: Vec<RecordIndex>,
        src: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        self.in_step(src)?;
        let tags = if self.stamped() {
            let mut t = Vec::with_capacity(rewritten.len());
            for ix in &rewritten {
                let j = usize::try_from(ix.0).map_err(|_| check(ix.0))?;
                let (_, entry) = self.read_entry(src, j)?;
                t.push(
                    mac_tag(self.index.kind(j), &entry).ok_or(Refusal::Invariant {
                        name: "a rewritten record without a MAC",
                    })?,
                );
            }
            Some(t)
        } else {
            None
        };
        self.append_compaction_inner(rewritten, tags, src)
    }

    /// A compaction marker naming `rewritten`; `tags` (a stamped-log store's sealed form): their MAC
    /// tags, and the marker sealed with its own chained MAC as this store's next record.
    fn append_compaction_inner(
        &mut self,
        rewritten: Vec<RecordIndex>,
        tags: Option<Vec<[u8; crate::codec::RECORD_MAC_BYTES]>>,
        src: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        if self.index.is_empty() {
            return Err(Refusal::Invariant {
                name: "a store without its header: create one with Store::new",
            });
        }
        let sealed = tags.is_some();
        let rec = Record::new(
            self.epoch,
            RecordBody::Compaction {
                rewritten,
                macs: tags,
            },
        );
        let enc = encode::record(&rec, &self.limits).map_err(Refusal::Decode)?;
        let enc = if sealed {
            self.seal_stamped(enc, self.index.len() as u64)?
        } else {
            enc
        };
        let len = enc.len() as u64;
        let i = self.index.len() as u64;
        match self.take(
            i,
            rec,
            len,
            Taken::Encoded(enc),
            Mutant::NONE,
            Mode::Write,
            src,
        ) {
            Ok(Some(bytes)) => Ok(bytes),
            _ => Err(Refusal::Invariant {
                name: "a compaction marker failed the load rules",
            }),
        }
    }

    /// Append the S record of `frontier` (S's maximal events, one per agent, ascending by agent, as
    /// `Engine::set_stable` left it) as this store's next record, sealed with its chained MAC, and
    /// make it the S record every stamped log record written after it names (one S record per S
    /// advance, before any record admitted under it). A stamped-log
    /// store only. `src` is the host's store (the S record reads nothing from it). Returns the
    /// record's bytes, for the host to write next, before anything else.
    pub(crate) fn append_stable(
        &mut self,
        frontier: Vec<EventId>,
        src: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        if self.index.is_empty() || !self.stamped() {
            return Err(Refusal::Invariant {
                name: "an S record outside a stamped-log store",
            });
        }
        let i = self.index.len() as u64;
        let rec = Record::new(self.epoch, RecordBody::Stable { frontier });
        let enc = encode::record(&rec, &self.limits).map_err(Refusal::Decode)?;
        let enc = self.seal_stamped(enc, i)?;
        let len = enc.len() as u64;
        match self.take(
            i,
            rec,
            len,
            Taken::Encoded(enc),
            Mutant::NONE,
            Mode::Write,
            src,
        )? {
            Some(bytes) => Ok(bytes),
            None => Err(Refusal::Invariant {
                name: "a written record has bytes",
            }),
        }
    }

    /// `MPCE-E580 s_record_missing`: the host's store `src` holds no
    /// record at the latest S record's index, so the host didn't write the S record
    /// `Engine::set_stable` returned. O(1): its length only. `check_update`, `edit_as`, `apply`,
    /// `purge`, `rewrite_after`, `set_stable` and `adopt_cut` ask it first, so
    /// nothing is admitted or taken under an S record the host's store lacks. Off under a test-only
    /// bug.
    pub(crate) fn s_record_held(&self, src: &dyn RecordSource) -> Result<(), Refusal> {
        if self.s_record == 0 || false {
            return Ok(());
        }
        if src.len() <= self.s_record {
            return Err(Refusal::SRecordMissing {
                record: RecordIndex(self.s_record),
            });
        }
        Ok(())
    }

    /// `MPCE-E1018 store_moved`: the host's
    /// store `src` must still end where this store's records do. Another writer that appended to it
    /// (`src` longer than this store's index), or changed its last record, makes this document
    /// stale: refused, naming the record, before anything is taken. Every engine call that takes a
    /// record asks it, after [`Store::s_record_held`]: `edit_as`, `apply`, `set_stable`, `purge`,
    /// `rewrite_after` and `adopt_cut`.
    ///
    /// The last record is compared by its seal, its 16-byte MAC tag and its checksum, against the
    /// seal this store holds for its own last record. O(1): the store's length and one read of its
    /// last record (the one record a step that doesn't compact reads).
    /// Record 0 alone is never compared. Two STATED weaker checks:
    /// - a store BEHIND this one (a host may write an edit's record after the call; never in
    ///   single-replica mode, where [`Store::head_not_behind`] refuses it) ends at an earlier
    ///   record, whose seal isn't kept: that record is compared by its checksum only (a foreign
    ///   record with an equal CRC-32C would pass it);
    /// - a last record the store can't give (`read` is `None`: released or lost) is compared by the
    ///   length alone. A record that IS read and fails is never let through this way.
    ///
    /// A store fault is never masked: a last record that fails its own
    /// checksum is `MPCE-E561` whether or not its seal matches (one CRC-32C over its bytes), with
    /// one exception: the LOAD's own last record, untouched since
    /// (nothing written, re-sealed or adopted after it, and not a fork's copy), at the same
    /// position with the same length and seal, skips that CRC-32C, since the load checked its
    /// checksum as it took it; so the first call after loading a large checkpoint doesn't hash it
    /// twice. On a seal mismatch, one that fails its decode gets the load's answer ([`Store::tail_fault`]:
    /// `MPCE-E561`, or `MPCE-E1083` for a whole record over a limit in force here), a sealed one whose MAC
    /// doesn't verify at its index `MPCE-E575` (`MPCE-E567` for a checkpoint record), and only a
    /// whole, valid record that isn't this store's is `MPCE-E1018`. Off under a test-only bug.
    pub(crate) fn head_held(&self, src: &dyn RecordSource) -> Result<(), Refusal> {
        if false {
            return Ok(());
        }
        let (n, k) = (src.len(), self.index.len() as u64);
        if n > k {
            return Err(Refusal::StoreMoved {
                record: RecordIndex(k),
            });
        }
        let Some(j) = n.checked_sub(1).filter(|j| *j >= 1) else {
            return Ok(());
        };
        let record = RecordIndex(j);
        // an unreadable last record (released or lost): the length alone (the second weaker check);
        // read lent where the source holds it (`read_cow`), so the check copies no record on the
        // edit path (the allocator-call bounds)
        let Some(entry) = src.read_cow(record) else {
            return Ok(());
        };
        // the load's own last record, untouched since: the load checked its
        // checksum as it took it, so the same position, length and seal skip only the second
        // CRC-32C; any other tail (one this store wrote, re-sealed or adopted, a fork's, or one
        // that changed) is checked in full below. Under a test-only bug the length and seal aren't
        // compared.
        if let Some(t) = self.tail.filter(|t| t.loaded && t.at == j) {
            let same = false || (t.len == entry.len() as u64 && t.holds(j, &entry));
            if same {
                return Ok(());
            }
        }
        if !false && !Record::checksum_ok(&entry) {
            return Err(Refusal::StoreCorrupt { record });
        }
        let same = match self.tail {
            Some(t) if t.at == j => t.holds(j, &entry),
            _ => usize::try_from(j).ok().and_then(|j| self.index.crc(j)) == Some(crc_of(&entry)),
        };
        if same {
            return Ok(());
        }
        Err(self
            .tail_fault(j, &entry)
            .unwrap_or(Refusal::StoreMoved { record }))
    }

    /// `MPCE-E1018 store_moved` for a host's store BEHIND this one, in single-replica mode:
    /// there every record the engine returns is written before
    /// the next call, so a store shorter than this store's records lacks one this document took
    /// (say, a host that dropped what a refused call left behind): refused, naming the first record
    /// the store lacks, before anything is taken. O(1): the store's length. `Engine`'s write calls
    /// ask it after [`Store::head_held`], in the mode only; reads never do.
    /// Off under a test-only plant.
    pub(crate) fn head_not_behind(&self, src: &dyn RecordSource) -> Result<(), Refusal> {
        let (n, k) = (src.len(), self.index.len() as u64);
        if n < k && !false {
            return Err(Refusal::StoreMoved {
                record: RecordIndex(n),
            });
        }
        Ok(())
    }

    /// The fault a last record `j` that isn't this store's shows, if any (the refusal path of
    /// [`Store::head_held`] only). One that fails its decode gets the load's own answer
    /// ([`door_refusal`]), so the two can't differ on a record another document wrote: `MPCE-E1083`
    /// for a whole one over a limit in force here, `MPCE-E560` and `MPCE-E564` for a newer format's
    /// and another engine's, else `MPCE-E561`. (Never `MPCE-E562`, a load's answer to a last record
    /// that ends early: cutting the store there is a load's next step, not a writer's.)
    /// A sealed one whose MAC doesn't verify at `j`: `MPCE-E575` for a stamped log, S or sealed
    /// marker record (under the chain the host's records are sealed in), `MPCE-E567` for a
    /// checkpoint record (as a load and an adopt name it). `None`: a whole, valid record, another
    /// writer's.
    fn tail_fault(&self, j: u64, entry: &[u8]) -> Option<Refusal> {
        let record = RecordIndex(j);
        let decoded = match Codec::decode_records(Untrusted(entry), &self.limits) {
            Ok(d) => d,
            Err(e) => return Some(door_refusal(&e, j, false, entry, &self.limits)),
        };
        let mut recs = decoded.into_vec();
        if recs.len() != 1 {
            return Some(Refusal::StoreCorrupt { record });
        }
        match recs.remove(0).body {
            RecordBody::StampedLog { .. }
            | RecordBody::Stable { .. }
            | RecordBody::Compaction { macs: Some(_), .. } => {
                (!self.stamped_mac_ok(j, entry)).then_some(Refusal::RecordMac { record })
            }
            RecordBody::Checkpoint(_)
            | RecordBody::StructuredCheckpoint(_)
            | RecordBody::CheckpointPart(_) => self.verify_mac(record, entry).err(),
            _ => None,
        }
    }

    /// The last record's seal moved: record `j` was rewritten as `bytes` (a purge's rewrite). Kept
    /// only when `j` is the last record (the seal [`Store::head_held`] compares).
    pub(crate) fn reseal_tail(&mut self, j: u64, bytes: &[u8]) {
        if self.tail.is_some_and(|t| t.at == j) {
            self.tail = TailSeal::of(j, bytes);
        }
    }

    /// A load's S advances in record order (see the field), drained.
    pub(crate) fn take_s_advances(&mut self) -> Vec<SAdvance> {
        std::mem::take(&mut self.s_advances)
    }

    /// A load's starting S marks (see the field: where `Doc::replay`'s frame starts), drained.
    pub(crate) fn take_s_start(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.s_start)
    }

    /// The latest S record's index (0: none yet).
    pub(crate) fn s_record(&self) -> u64 {
        self.s_record
    }

    /// The frontier the latest S record holds (empty: none yet).
    pub(crate) fn s_frontier(&self) -> &[EventId] {
        &self.s_frontier
    }

    /// The log records' apply positions, in record order: the changes a history read
    /// (`changes_since`, `changed_since`, a replay) sees. The header and compaction markers
    /// are not changes and never appear.
    pub(crate) fn change_positions(&self) -> Vec<(RecordIndex, ApplyPos)> {
        self.index.logs_from(0).collect()
    }

    /// The log records after position `since`, in record order: O(log records) to start (a
    /// binary search on the positions, which increase along the log), then one per record.
    pub(crate) fn compact_index(&mut self, below: Option<ApplyPos>) {
        let to = match below {
            Some(b) => self.index.logs_below(b.get()),
            None => self.index.log_count(),
        };
        let from = self.bare_logs;
        if to <= from {
            return;
        }
        let js: Vec<usize> = self
            .index
            .logs_from(from)
            .take(to - from)
            .map(|(j, _)| j.0 as usize)
            .collect();
        for j in js {
            self.index.drop_inserts(j);
        }
        self.bare_logs = to;
    }

    pub(crate) fn unindexed(&self) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        if self.checkpoint_at().is_some() {
            out.push(1);
        }
        out.extend(
            self.index
                .logs_from(0)
                .take(self.bare_logs)
                .map(|(j, _)| j.0 as usize),
        );
        out
    }

    pub(crate) fn changes_after(
        &self,
        since: ApplyPos,
    ) -> impl Iterator<Item = (RecordIndex, ApplyPos)> + '_ {
        let i = self.index.logs_below(since.get().saturating_add(1));
        self.index.logs_from(i)
    }

    /// The log record that took position `at`, by binary search.
    pub(crate) fn record_at(&self, at: ApplyPos) -> Option<RecordIndex> {
        self.index.record_at(at.get())
    }
}

/// Load a store from `src` (P-b): the whole sequence must be valid (module docs). Every
/// entry goes through the one door, then the sequence rules; the first failure ends the load
/// with the failing record and the valid prefix before it.
#[cfg(fuzzing)]
pub(crate) fn load(
    key: DigestKey,
    limits: &Limits,
    epoch: Option<Epoch>,
    src: &dyn RecordSource,
) -> Result<(Store, LoadReport), LoadFailure> {
    load_with(key, limits, epoch, src, Mutant::NONE)
}

/// [`load`] of a store under its secret: every checkpoint record's MAC is verified under the
/// store's key before it is taken (`E567` at that record otherwise).
/// `raise`: the host's raise of each record's walk ceiling, clamped (`MPCE-E572`). `resident_cap` is `Config::resident_cap`, on the
/// graph before the first record is replayed (so the store's graph holds the document's cap throughout,
/// never the default).
/// Record 1, a checkpoint, comes back as the pass verified it ([`Verified`]), for the replay.
pub(crate) fn load_keyed<'a>(
    key: DigestKey,
    secret: Option<&StoreSecret>,
    limits: &Limits,
    epoch: Option<Epoch>,
    src: &'a dyn RecordSource,
    bounds: LoadBounds<'_>,
) -> Result<LoadKept<'a>, LoadFailure> {
    load_secret_kept(
        key,
        SecretCheck::Keyed(secret),
        limits,
        epoch,
        src,
        Mutant::NONE,
        bounds,
    )
}

/// What a load does about the store's secret.
pub(crate) enum SecretCheck<'a> {
    /// The engine's: the secret configured, or none (`MPCE-E566`), checked at the header.
    Keyed(Option<&'a StoreSecret>),
    /// Tests of the store's other rules and the fuzz rig: no secret, its check not read.
    #[cfg(fuzzing)]
    NotChecked,
}

/// The key check value a store under `key` carries. The `KeyCheckUnkeyed` mutant
/// computes it under a fixed key.
fn check_value(key: &DigestKey, mutant: Mutant) -> [u8; 32] {
    if mutant.is(StoreMutant::KeyCheckUnkeyed) {
        return key_check(&DigestKey::from_bytes([0; 32]));
    }
    key_check(key)
}

const SKIP_KEY_CHECKS: bool = false;

/// Whether `check` is `key`'s check value, in constant time.
fn check_value_ok(key: &DigestKey, check: &[u8; 32], mutant: Mutant) -> bool {
    if mutant.is(StoreMutant::SkipKeyCheck) || SKIP_KEY_CHECKS {
        return true;
    }
    if mutant.is(StoreMutant::KeyCheckUnkeyed) {
        return key_check_ok(&DigestKey::from_bytes([0; 32]), check);
    }
    key_check_ok(key, check)
}

/// [`load`] with a planted bug (test builds plant them; release builds pass `Mutant::NONE`).
#[cfg(fuzzing)]
pub(crate) fn load_with(
    key: DigestKey,
    limits: &Limits,
    epoch: Option<Epoch>,
    src: &dyn RecordSource,
    mutant: Mutant,
) -> Result<(Store, LoadReport), LoadFailure> {
    load_secret(
        key,
        SecretCheck::NotChecked,
        limits,
        epoch,
        src,
        mutant,
        LoadBounds {
            raise: None,
            resident_cap: crate::graph::RESIDENT_CAP,
            cancel: None,
        },
    )
}

/// A load's two document limits: the host's raise of each record's walk ceiling (`MPCE-E572`; `None`:
/// [`record_walk_ceiling`] alone, never no ceiling) and the resident cap the graph holds from the first
/// record replayed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoadBounds<'c> {
    pub(crate) raise: Option<u64>,
    pub(crate) resident_cap: u64,
    /// The Swap's cancel, polled every [`crate::history::CANCEL_POLL_STRIDE`] records of the
    /// pass (`MPCE-E1082`; the staged read-back's load). `None`: every other load.
    pub(crate) cancel: Option<&'c crate::history::CutCancel>,
}

// **Cost note: per record, a load walks no more than its append, or exactly its base** (load <=
// append, OR
// the replay's d cut took the record at exactly |b| raw pops with 2·|b| <= len). Both sides charge
// a record in `work::walk_units(pops, m)` (`admit_log`) with `m` the graph's change count, equal on
// both sides: a compaction keeps the count (graph/store.rs:531) and a
// restore counts every prefix's changes (graph/compact.rs:317). A record's d is counted one of two
// ways (graph/check.rs:695-760):
// - **the d cut** (graph/cut.rs:191-249), metered at its own steps, `|base| + lines`
//   (graph/cut.rs:235-248), and taken only when those are at most d (graph/cut.rs:231), each of the
//   d crossed changes being popped at least once by the walk (graph/cut.rs:33-36): on one graph the
//   gated cut (the door's, the append's) never costs more than the walk;
// - **the floored walk** (graph/check.rs:727) from the frontier, which pops only changes above S;
//   compaction removes only changes wholly inside S (graph/compact.rs:113), so two graphs with the
//   same changes and the same S pop the same walk, whatever each has compacted.
// The two graphs that count a record: the writer's at its append, and the load's at its replay. The
// load floors each record at the S its writer stamped (the S record moves S at
// store/mod.rs:1699), so S is equal. They differ only in what is compacted and in the cut index:
// - **Compaction.** The load's compacted part C is a subset of the writer's at the append. A
//   records-only load has none (its graph never compacts during the replay: compaction is off on
//   a new graph, graph/store.rs:290, until the load's end, engine.rs:2167). A load from a cut
//   generation has the checkpoint's C, the fork's own (`checkpoint_body` copies the fork's prefixes),
//   and every record it replays was appended AFTER the fork (`adopt_cut` keeps only the records the
//   store took since the fork, store/mod.rs:1067, and later records come after the adoption), when the
//   writer's C already held the fork's: compaction only grows (`Graph::compact`), and a cut or an
//   adoption never uncompacts the writer's graph. So a base event compacted at the load
//   (graph/cut.rs:195) is compacted at the writer, and the load's `compacted_max_at` is at most the
//   writer's (graph/cut.rs:205).
// - **The cut index.** A load from a compacted checkpoint derives the index from position
//   `cmax` = C's latest position (graph/compact.rs:325-331, graph/store.rs:620-682): `pos_from = cmax
//   - 1`, every position from `cmax` on, its change count (C and the kept changes at or below it) and
//   its frontier width (C's maximal tops and the kept changes' ends, less what a kept change names),
//   exact, since every change at a position after `cmax` is kept and the checkpoint lists it with its
//   position and parents under the checkpoint's MAC. A checkpoint whose C-maximal top is neither in
//   its frontier nor named by a kept change contradicts itself: refused, `MPCE-E563` at record 1
//   (graph/compact.rs). The writer cuts only at `p >= its compacted_max_at >= the load's cmax >
//   the load's pos_from` (graph/cut.rs), so the load's index holds `p`.
// So, per record: where the writer cut, every condition of the cut holds at the load too (the base
// isn't compacted there, `p` is indexed, S lies inside the prefix with the same entries), and the
// load cuts at |b| steps, at or below the writer's |b| + lines. Where the writer walked, the load
// cuts or walks the same floored walk. A load's replay
// takes the cut ungated and without the per-author scan, so where it cuts its steps are exactly
// |b|, which may pass the writer's pops: a record whose base is the frontier (d = 0) walked 0 at
// its append and loads at |b| lookups. The rule per record:
// load <= append, OR the replay cut took it at exactly |b| raw pops with 2·|b| <= len. The cut
// arm's walk is the record's own base, at most one event per writer concurrent at it (the base is
// F_p, an antichain, and step 7, MPCE-E195, keeps each agent's events a chain), no term of the
// history (history-free in pops; in units
// it carries ⌈log₂(m + 2)⌉, as every charge does). Where the writer compacted further than the load
// before an append (S advanced and compaction fired after the fork), the writer may walk where the
// load cuts: load < append, a conservative over-count. So the load is
// inside the ceiling: where load <= append, because the ceiling bounds the append (`MPCE-E574`); on
// the cut arm, because |b|·log <= (len/2)·log, inside the door's bound `walk_bound(len, d̂, m)`
// (2·(len + d̂)·log + 64) for any m, so the ungated cut causes no `MPCE-E572`.
//
// **The one walk budget.** The ceiling is [`record_walk_ceiling`]:
// `max(walk_bound(len, d̂, m), FLOOR + 16·len)`, the door's own bound recomputed from the record
// (d̂ from the version vectors floored at the stamped S, never from the walk), not the size-only
// FLOOR + 16·len, which would refuse honest catch-ups.
// - **Resends earn no walk** (step 3 sets a held run aside, graph/check.rs:333-340; step 9's base is
//   the new runs' parents only): an update padded with resent runs passes the door's B(n_wire), and
//   the check's append test against its record's ceiling (n_new) refuses it with `MPCE-E960` past it;
//   within it, the fixed floor's allowance, it is admitted.

/// The fixed floor of a log record's walk ceiling, for a record of `record_len` bytes, in the store's
/// walk units (pops·⌈log₂(m + 2)⌉, [`work::walk_units`]): `FLOOR + 16·len` with FLOOR =
/// `PLACE_WALK_FLOOR`, and no factor. It is not the ceiling alone: [`record_walk_ceiling`] is
/// `max(walk_bound(len, d̂, m), this)`, so a tiny record never refuses. Alone, as a size-only
/// ceiling, it would refuse honest catch-up records. The placement
/// walk's cap (`MPCE-E960`) is a separate admission budget, unchanged.
pub(crate) fn load_walk_ceiling(record_len: u64) -> u64 {
    let (floor, per_byte) = ceiling_terms();
    floor.saturating_add(record_len.saturating_mul(per_byte))
}

/// The walk ceiling of one log record (one budget at the door, the append
/// and the load): the door's bound recomputed from the record, `walk_bound(len, d̂, m)` (n is the
/// record's length, at least the update's when every run is new; d̂ is [`Graph::d_hat`] of the
/// record's base, floored at the S its writer stamped; m the graph's change count), max'd with
/// [`load_walk_ceiling`], the fixed floor so a tiny record never refuses. One formula: the door's
/// step 9 meters the walk against `walk_bound(n, d̂, m)`, so an admitted update's walk is inside it,
/// and nothing the door admits is refused at the append (`MPCE-E574`, a consistency check) or the
/// load (`MPCE-E572`). The load takes it or the host's raise, whichever is more.
pub(crate) fn record_walk_ceiling(record_len: u64, d_hat: u64, m: u64) -> u64 {
    // a test-only bug: the ceiling below the door's bound, the size-only one
    if false {
        return load_walk_ceiling(record_len);
    }
    work::walk_bound(record_len, d_hat, m).max(load_walk_ceiling(record_len))
}

/// [`load_walk_ceiling`]'s terms, `(FLOOR, per byte)`: `(PLACE_WALK_FLOOR, 16)` (65,536 in release).
fn ceiling_terms() -> (u64, u64) {
    (crate::engine::PLACE_WALK_FLOOR, 16)
}

/// [`load_secret_kept`] without record 1's verified bytes (the store's own tests and the fuzz
/// rig: no replay follows).
#[cfg(fuzzing)]
pub(crate) fn load_secret(
    key: DigestKey,
    check_of: SecretCheck<'_>,
    limits: &Limits,
    epoch: Option<Epoch>,
    src: &dyn RecordSource,
    mutant: Mutant,
    bounds: LoadBounds<'_>,
) -> Result<(Store, LoadReport), LoadFailure> {
    load_secret_kept(key, check_of, limits, epoch, src, mutant, bounds).map(|(s, r, _)| (s, r))
}

/// The load's first pass over `src`, and record 1 as it verified it ([`Verified`]: the bytes
/// and proof the replay takes, so record 1 is read once and its MAC verified once per load).
pub(crate) fn load_secret_kept<'a>(
    key: DigestKey,
    check_of: SecretCheck<'_>,
    limits: &Limits,
    epoch: Option<Epoch>,
    src: &'a dyn RecordSource,
    mutant: Mutant,
    bounds: LoadBounds<'_>,
) -> Result<LoadKept<'a>, LoadFailure> {
    bench_tag!("store::load_secret");
    let LoadBounds {
        raise,
        resident_cap,
        cancel,
    } = bounds;
    let secret = match &check_of {
        SecretCheck::Keyed(s) => *s,
        #[cfg(fuzzing)]
        SecretCheck::NotChecked => None,
    };
    // no store is opened with no secret, and nothing is read for it
    if matches!(check_of, SecretCheck::Keyed(None)) && !mutant.is(StoreMutant::SkipSecretCheck) {
        return Err(LoadFailure {
            refusal: Refusal::StoreSecretMissing,
            record: Some(RecordIndex(0)),
            valid_prefix: 0,
        });
    }
    let mac_key = mac_key_of(&key, secret);
    let pset_root = secret.map(pset_root_of);
    let mut restamped = false;
    let n = src.len();
    let mut inside: u64 = 0;
    let fail = |refusal: Refusal, i: u64, inside: u64| {
        let valid_prefix =
            if (i >= 2 && i <= inside) || matches!(refusal, Refusal::CheckpointIncomplete { .. }) {
                1
            } else {
                i
            };
        LoadFailure {
            refusal,
            record: Some(RecordIndex(i)),
            valid_prefix,
        }
    };
    let mut store: Option<Store> = None;
    // a structured checkpoint's records, read ahead when record 1 names them, and which of them
    // failed their MAC (all verified together, in parallel; refused when the pass reaches them)
    // (lent where the source holds them, as every record this pass reads)
    let mut ahead: std::collections::BTreeMap<u64, std::borrow::Cow<'_, [u8]>> =
        std::collections::BTreeMap::new();
    let mut mac_failed = std::collections::BTreeSet::new();
    let mut macs_through = 0u64;
    // the sealed markers' tags: record → its latest marker's tag for it
    let mut tags: std::collections::BTreeMap<u64, [u8; crate::codec::RECORD_MAC_BYTES]> =
        std::collections::BTreeMap::new();
    let mut pass_tags: Vec<[u8; crate::codec::RECORD_MAC_BYTES]> = Vec::new();
    let markers = std::cell::RefCell::new(Vec::<MarkerTags>::new());
    let purges = std::cell::RefCell::new(Vec::<PurgeTargets>::new());
    let finish_failed = |store: Option<Store>, f: LoadFailure, mutant: Mutant| {
        fail_settled(store, &markers.borrow(), &purges.borrow(), src, f, mutant)
    };
    // record 1, a checkpoint, as this pass verified it: what the replay takes
    let mut verified: Option<Verified<'a>> = None;
    // record 1's proof, as `Store::verify_mac` built it in this pass (none with no store secret)
    let mut proof1: Option<OwnStore> = None;
    let mut i = 0u64;
    // the Swap's cancel, polled every CANCEL_POLL_STRIDE records (MPCE-E1082; nothing kept)
    let mut ticks = 0u64;
    // a purge in progress: the first purge record that nothing names yet, and
    // the parts read of the purge in progress being read
    #[cfg(feature = "unstable-history-archive")]
    let mut unnamed_from: Option<u64> = None;
    #[cfg(feature = "unstable-history-archive")]
    let mut parts: Option<PartsRead> = None;
    while i < n {
        crate::history::stride_tick(cancel, &mut ticks, crate::history::CancelWalk::LoadRecords)
            .map_err(|refusal| LoadFailure {
                refusal,
                record: Some(RecordIndex(i)),
                valid_prefix: 0,
            })?;
        let last = i.saturating_add(1) == n;
        let Some(entry) = ahead.remove(&i).or_else(|| src.read_cow(RecordIndex(i))) else {
            return finish_failed(
                store,
                fail(
                    Refusal::StoreCorrupt {
                        record: RecordIndex(i),
                    },
                    i,
                    inside,
                ),
                mutant,
            );
        };
        lp_count!(CDecodes, 1);
        lp_count!(CDecodeBytes, entry.len());
        lp_count!(CDecodeRec1, u8::from(i == 1));
        let decoded = swph_acc!(
            "ld.st_decode",
            lp!(
                StDecode,
                decode_first_pass(&entry, i, last, limits, mutant, cancel)
            )
        );
        let rec = match decoded {
            Ok(Some(rec)) => rec,
            Ok(None) => {
                // the SkipBadRecord mutant: pass over it
                i = i.saturating_add(1);
                continue;
            }
            // the Swap's cancel, polled inside record 1's decode (MPCE-E1082; nothing kept)
            Err(Refusal::CutCancelled) => {
                return Err(LoadFailure {
                    refusal: Refusal::CutCancelled,
                    record: Some(RecordIndex(i)),
                    valid_prefix: 0,
                });
            }
            Err(r) => {
                // a version or flag bit this build doesn't know: a newer engine's record
                // (`MPCE-E560`, the field named) only once its MAC verifies ([`newer_value`]);
                // before that check, or when it fails, the door's refusal stands
                #[cfg(feature = "unstable-history-archive")]
                let r = newer_value(store.as_ref(), &entry, i, &r, limits).unwrap_or(r);
                return finish_failed(store, fail(r, i, inside), mutant);
            }
        };
        let bytes = entry.len() as u64;
        match store.as_mut() {
            None => {
                // record 0 is the header, with no unknown required feature
                let RecordBody::Header(h) = &rec.body else {
                    return Err(fail(check(i), i, inside));
                };
                if i != 0 {
                    return Err(fail(check(i), i, inside));
                }
                if h.unknown_required() != 0 && !mutant.is(StoreMutant::IgnoreRequiredFeatures) {
                    return Err(fail(
                        Refusal::StoreNewerFeatures {
                            unknown_required: h.unknown_required(),
                        },
                        i,
                        inside,
                    ));
                }
                // the history archive: record 0's own anchor fields, the same answer with the
                // archive at hand or not
                #[cfg(feature = "unstable-history-archive")]
                if let Err(r) = crate::archive::live_anchor(h) {
                    return Err(fail(r, i, inside));
                }
                // the store was written under this key. An absent check value (all zero) is a
                // malformed header (E563); another key's is an operator's error, not a corrupt
                // record: E571, check the keys
                if h.key_check == [0; 32] && !mutant.is(StoreMutant::SkipKeyCheck) {
                    return Err(fail(check(i), i, inside));
                }
                if !check_value_ok(&key, &h.key_check, mutant) {
                    return Err(fail(Refusal::StoreKeysWrong, i, inside));
                }
                // S0b: the store was written under this secret (a store with none is refused);
                // another secret isn't a tampered record, so it has its own code, before any
                // record could be read as one
                let skip = mutant.is(StoreMutant::SkipSecretCheck) || SKIP_KEY_CHECKS;
                if let (Some(s), false) = (secret, skip) {
                    if h.secret_check == [0; 32] {
                        return Err(fail(check(i), i, inside));
                    }
                    if !secret_check_ok(&key, s, &h.secret_check) {
                        return Err(fail(Refusal::StoreKeysWrong, i, inside));
                    }
                }
                // E578: a release build (and a fuzz build) loads only stamped-log stores; the
                // unstamped load path is the tests' (test builds refuse here under the hook)
                if !is_stamped(h) && release_load_check() {
                    return Err(fail(Refusal::UnstampedStoreRefused, i, inside));
                }
                let header = h.clone();
                let mut rec = rec;
                let current = match epoch {
                    None => rec.header.epoch,
                    Some(n) if n == rec.header.epoch => n,
                    Some(n) if n > rec.header.epoch => {
                        // a restore: only record 0 changes
                        rec.header.epoch = n;
                        restamped = true;
                        n
                    }
                    Some(_) => return Err(fail(check(i), i, inside)),
                };
                // the chain of record 0 as stored (its bytes before any restamp): what every later
                // record's MAC is verified under
                let links = Links::of(mac_key.as_ref(), is_stamped(&header), &entry);
                let mut s = Store {
                    mac_key: mac_key.clone(),
                    pset_root: pset_root.clone(),
                    links,
                    ..Store::empty(key.clone(), *limits, current, header)
                };
                s.sync_pset_key();
                s.graph.resident_cap = resident_cap;
                s.keep(&rec, crc_of(&entry));
                store = Some(s);
            }
            Some(s) => {
                // the history archive: record 1 says where this store starts, and record 0 where
                // its archive ends. Asked before record 1's MAC, so the answer is the archive's open's
                #[cfg(feature = "unstable-history-archive")]
                if let (1, Ok(Some(a))) = (i, crate::archive::live_anchor(&s.header)) {
                    let base = match &rec.body {
                        RecordBody::CheckpointHead(c) => c.graph.at,
                        b => b.checkpoint().map_or(ApplyPos::ZERO, |c| c.at),
                    };
                    if let Err(r) = crate::archive::based_at_end(&a, base) {
                        return Err(fail(r, 0, inside));
                    }
                }
                // E577: a record kind the header's feature bits don't allow: a plain log record in
                // a stamped-log store (required bit 3), or a stamped log or S record outside one
                let stamped =
                    s.header.required & crate::codec::format::FEATURE_REQUIRED_STAMPED_LOG != 0;
                let kind_ok = match &rec.body {
                    RecordBody::Log { .. } => !stamped,
                    RecordBody::StampedLog { .. } | RecordBody::Stable { .. } => stamped,
                    // a marker's form by its length: sealed exactly in a stamped-log store
                    RecordBody::Compaction { macs, .. } => macs.is_some() == stamped,
                    // an archive's record: never in a live store
                    #[cfg(feature = "unstable-history-archive")]
                    RecordBody::Archive(_) => false,
                    // a purge in progress: only in a stamped-log store that keeps a history
                    // archive (required bit 6)
                    #[cfg(feature = "unstable-history-archive")]
                    RecordBody::PurgePending(_) => {
                        stamped
                            && s.header.required
                                & crate::codec::format::FEATURE_REQUIRED_HISTORY_ARCHIVE
                                != 0
                    }
                    _ => true,
                };
                if !kind_ok {
                    return finish_failed(
                        store,
                        fail(
                            Refusal::RecordKindMismatch {
                                record: RecordIndex(i),
                            },
                            i,
                            inside,
                        ),
                        mutant,
                    );
                }
                // E575: a stamped log or S record's MAC, over the record and its link (bound to
                // record 0 and its own index), verified before anything in it is taken
                let chained = matches!(
                    rec.body,
                    RecordBody::StampedLog { .. }
                        | RecordBody::Stable { .. }
                        | RecordBody::Compaction { macs: Some(_), .. }
                );
                // a purge in progress is chained as they are
                #[cfg(feature = "unstable-history-archive")]
                let chained = chained || matches!(rec.body, RecordBody::PurgePending(_));
                let mac_bad = chained && !lp!(StMac, s.stamped_mac_ok(i, &entry));
                if mac_bad {
                    return finish_failed(
                        store,
                        fail(
                            Refusal::RecordMac {
                                record: RecordIndex(i),
                            },
                            i,
                            inside,
                        ),
                        mutant,
                    );
                }
                // a purge in progress (record kind 0x09): its parts are checked
                // here in order and held, untaken, until its last; at the last they are taken, its
                // targets hidden, and every purge taken before it must be named by now
                #[cfg(feature = "unstable-history-archive")]
                if let RecordBody::PurgePending(b) = &rec.body {
                    let (fin, ok) = (b.final_part, part_in_order(&mut parts, s, i, b));
                    if !ok {
                        return finish_failed(store, fail(check(i), i, inside), mutant);
                    }
                    let seal = (crc_of(&entry), TailSeal::bytes(&entry));
                    if let Some(p) = parts.as_mut() {
                        p.parts.push((i, rec, bytes, seal));
                    }
                    if fin {
                        if let Some(p) = parts.take() {
                            for (j, r, len, (crc, tail)) in p.parts {
                                let taken = s.take(
                                    j,
                                    r,
                                    len,
                                    Taken::Read(crc, tail),
                                    mutant,
                                    Mode::Load,
                                    src,
                                );
                                if let Err(r) = taken {
                                    return finish_failed(store, fail(r, j, inside), mutant);
                                }
                            }
                            let pending = crate::archive::PendingPurge::of(p.epoch, &p.targets);
                            s.take_pending_purge(pending, &p.targets);
                        }
                        // no `0x09` is written over a purge nothing names (`start_purge`,
                        // `start_rewrite_after`), so one that leaves a target unnamed isn't
                        // this store's: S7's refusal at the first such purge's record
                        if !SKIPS_NEEDED && !s.unnamed_targets().is_empty() {
                            let first = unnamed_from.unwrap_or(i);
                            let (r, at) = s7_refusal(s, src, first, n, limits);
                            return finish_failed(store, fail(r, at, inside), mutant);
                        }
                        unnamed_from = None;
                    }
                    // E575's tags: a 0x09 is no record a marker may name, so no tag
                    if let (true, Ok(at)) = (stamped, usize::try_from(i)) {
                        if pass_tags.capacity() == 0 {
                            let _ = pass_tags
                                .try_reserve_exact(usize::try_from(n).unwrap_or(usize::MAX));
                        }
                        pass_tags.resize(at, NO_TAG);
                        pass_tags.push(NO_TAG);
                    }
                    i = i.saturating_add(1);
                    continue;
                }
                // nothing but its next part may follow a purge in progress's unfinished parts: no
                // crash leaves a record after them (E563)
                #[cfg(feature = "unstable-history-archive")]
                if parts.is_some() {
                    return finish_failed(store, fail(check(i), i, inside), mutant);
                }
                // a sealed marker's tags: each named record is checked against its LATEST marker
                // once the pass is done (a later marker naming it again replaces the tag)
                if let RecordBody::Compaction {
                    rewritten,
                    macs: Some(m),
                    ..
                } = &rec.body
                {
                    for (ix, t) in rewritten.iter().zip(m) {
                        tags.insert(ix.0, *t);
                    }
                    let named = rewritten.iter().zip(m).map(|(ix, t)| (ix.0, *t));
                    markers.borrow_mut().push((i, named.collect()));
                }
                // a checkpoint's records are taken only once their MACs verify under this store's
                // key, one tag per record: one from another store (another host's, a peer's, an
                // import) is refused here. With no store secret there is no key to verify under:
                // the load's own checks only
                if matches!(
                    rec.body,
                    RecordBody::Checkpoint(_)
                        | RecordBody::CheckpointHead(_)
                        | RecordBody::StructuredCheckpoint(_)
                        | RecordBody::CheckpointPart(_)
                ) {
                    if let Some(mk) = &mac_key {
                        if i == 1 {
                            let parts = match &rec.body {
                                RecordBody::StructuredCheckpoint(c) => {
                                    c.parts.as_ref().map_or(1, |p| p.parts)
                                }
                                _ => 1,
                            };
                            macs_through = parts.min(n.saturating_sub(1));
                            for k in 2..=macs_through {
                                if let Some(e) = src.read_cow(RecordIndex(k)) {
                                    ahead.insert(k, e);
                                }
                            }
                            // in a stamped-log store record k's MAC covers link_{k−1}: the links
                            // of records 1 ..= macs_through, stepped once each
                            let mut links: Vec<[u8; 32]> = Vec::new();
                            if let (true, Some(mut l)) = (s.stamped(), s.link_before(1)) {
                                links.push(l);
                                for k in 2..=macs_through {
                                    l = store_link_next(mk, &l, k - 1);
                                    links.push(l);
                                }
                            }
                            let link = |k: u64| {
                                usize::try_from(k.saturating_sub(1))
                                    .ok()
                                    .and_then(|x| links.get(x).copied())
                            };
                            // record 1 through the store's one proof site (`Store::verify_mac`):
                            // the proof it builds goes on to the replay in `Verified`;
                            // the parts after it are verified together, in parallel
                            lp_count!(CMacRec1, 1);
                            match swph_acc!(
                                "ld.st_mac1",
                                lp!(StMac, s.verify_mac_polled(RecordIndex(1), &entry, cancel))
                            ) {
                                // the Swap's cancel, polled between the MAC's 64 KiB chunks
                                // (MPCE-E1082; nothing kept)
                                Err(Refusal::CutCancelled) => {
                                    return Err(LoadFailure {
                                        refusal: Refusal::CutCancelled,
                                        record: Some(RecordIndex(1)),
                                        valid_prefix: 0,
                                    });
                                }
                                Ok(p) => proof1 = p,
                                Err(r) => {
                                    // MPCE-E1039, on this failure path
                                    // only: a checkpoint paired with a new store's header
                                    let at = match &rec.body {
                                        RecordBody::CheckpointHead(c) => Some(c.graph.at),
                                        b => b.checkpoint().map(|c| c.at),
                                    };
                                    let paired = at
                                        .is_some_and(|a| s.paired_with_new_header(&entry, a.get()));
                                    let r = if paired {
                                        let record = RecordIndex(1);
                                        Refusal::CheckpointPairedWithNewStoreHeader { record }
                                    } else {
                                        r
                                    };
                                    return finish_failed(store, fail(r, i, inside), mutant);
                                }
                            }
                            let all: Vec<MacEntry<'_>> =
                                ahead.iter().map(|(k, e)| (*k, &e[..], link(*k))).collect();
                            mac_failed = swph_acc!("ld.st_macs", lp!(StMac, macs_bad(mk, &all)));
                        }
                        let link = if s.stamped() { s.link_before(i) } else { None };
                        let bad = if i <= macs_through {
                            mac_failed.contains(&i)
                        } else {
                            !lp!(StMac, mac_ok(mk, i, &entry, link.as_ref()))
                        };
                        if bad {
                            return finish_failed(
                                store,
                                fail(
                                    Refusal::CheckpointMac {
                                        record: RecordIndex(i),
                                    },
                                    i,
                                    inside,
                                ),
                                mutant,
                            );
                        }
                    }
                }
                // record 1, a checkpoint whose MAC passed above (with no store secret: the
                // load's own checks only), goes on to the replay as these bytes, read once
                let keep_verified = i == 1
                    && matches!(
                        rec.body,
                        RecordBody::Checkpoint(_)
                            | RecordBody::CheckpointHead(_)
                            | RecordBody::StructuredCheckpoint(_)
                    );
                // on a store that keeps an archive, record 1 with the room its purges may need,
                // measured for the purge that asks (MPCE-E1089); the load itself never refuses it
                #[cfg(feature = "unstable-history-archive")]
                if keep_verified && purge_room::asked(&s.header) {
                    match purge_room::loaded(&entry, limits) {
                        Ok(c) => s.ckpt_ceiling = Some(c),
                        Err(r) => return finish_failed(store, fail(r, i, inside), mutant),
                    }
                }
                // and a log record that needs more than this limit for its purges, for the same purge
                #[cfg(feature = "unstable-history-archive")]
                if purge_room::asked(&s.header) {
                    if let Err(r) = s.note_log_ceiling(i, &rec, &entry) {
                        return finish_failed(store, fail(r, i, inside), mutant);
                    }
                }
                s.load_raise = raise;
                let tag_kind = Some(kind_of(&rec))
                    .filter(|k| matches!(k, KeptKind::Log { .. } | KeptKind::Checkpoint { .. }));
                let purge_targets = purge_targets_of(&rec.body);
                let is_purge = purge_targets.is_some();
                let taken = swph_acc!(
                    "ld.st_take",
                    lp!(
                        StTake,
                        s.take(
                            i,
                            rec,
                            bytes,
                            Taken::Read(crc_of(&entry), TailSeal::bytes(&entry)),
                            mutant,
                            Mode::Load,
                            src
                        )
                    )
                );
                if let Err(r) = taken {
                    let unpurged = if is_purge && !false {
                        unpurged_after(s, src, i, n, limits)
                    } else {
                        None
                    };
                    let (r, at) = match unpurged {
                        Some(j) => (
                            Refusal::RecordMac {
                                record: RecordIndex(j),
                            },
                            j,
                        ),
                        None => {
                            let at = match r {
                                Refusal::LoadCheck { record } if record.0 < i => record.0,
                                _ => i,
                            };
                            (r, at)
                        }
                    };
                    return finish_failed(store, fail(r, at, inside), mutant);
                }
                // E575's tags (the check after the pass): each record's as this pass took it, its
                // own MAC's tag, so no record is read back for it. A store without stamped records
                // holds no sealed marker.
                if let (true, Ok(at)) = (stamped, usize::try_from(i)) {
                    // sized once, from the count it will hold (one entry a record of the store),
                    // never grown by doubling; a count too large to reserve grows as it goes
                    if pass_tags.capacity() == 0 {
                        let _ =
                            pass_tags.try_reserve_exact(usize::try_from(n).unwrap_or(usize::MAX));
                    }
                    pass_tags.resize(at, NO_TAG);
                    pass_tags.push(mac_tag(tag_kind, &entry).unwrap_or(NO_TAG));
                }
                inside = s.ckpt_records;
                // a store that keeps a history archive: its purges rewrite nothing in place, so
                // `uncommitted_rewrites` never reads them. One past the anchor's `purge_at` isn't
                // finished, whether or not a record still holds its content: a `0x09` names it, or
                // the end of the pass keeps it as applied and not named
                #[cfg(feature = "unstable-history-archive")]
                let purge_targets = purge_targets.filter(|_| !s.keeps_archive());
                #[cfg(feature = "unstable-history-archive")]
                if is_purge && s.keeps_archive() && s.last_purge > s.finished_through() {
                    unnamed_from = unnamed_from.or(Some(i));
                }
                if let Some(t) = purge_targets {
                    purges.borrow_mut().push((i, t));
                }
                if keep_verified {
                    verified = Some(Verified {
                        record: RecordIndex(1),
                        bytes: entry,
                        proof: proof1.take(),
                    });
                }
            }
        }
        i = i.saturating_add(1);
    }
    // a purge in progress whose last part never came: its parts never happened (a crash in its
    // Step (a)); they weren't taken, so the store's records are the
    // ones before them, and the host's store, longer, refuses an append (MPCE-E1018)
    #[cfg(feature = "unstable-history-archive")]
    let records_n = parts.take().map_or(n, |p| p.first);
    #[cfg(not(feature = "unstable-history-archive"))]
    let records_n = n;
    // the pass is over: S7's note goes (nothing after it reads it)
    if let Some(s) = store.as_mut() {
        s.end_text_note();
        // the archive: a purge it holds that nothing names yet is applied and not finished
        #[cfg(feature = "unstable-history-archive")]
        s.hide_unnamed_purges();
    }
    if !false {
        lp_span!(StTags);
        let mut unpurged = None;
        if let Some(s) = store.as_ref() {
            let excused = uncommitted_rewrites(n, &markers.borrow(), &purges.borrow(), s, src);
            for (j, want) in &tags {
                let at = usize::try_from(*j).ok();
                let now = at.and_then(|k| pass_tags.get(k).copied().and_then(pass_tag));
                if now.as_ref() != Some(want) && !excused.contains(j) {
                    unpurged = Some(*j);
                    break;
                }
            }
        }
        if let Some(j) = unpurged {
            return finish_failed(
                store,
                fail(
                    Refusal::RecordMac {
                        record: RecordIndex(j),
                    },
                    j,
                    inside,
                ),
                mutant,
            );
        }
    }
    // the pass's tags are done with: let them go before the replay
    drop(pass_tags);
    // the store ends before the checkpoint's last part
    if let Some(s) = &store {
        if s.ckpt_records >= n {
            let f = LoadFailure {
                refusal: Refusal::CheckpointIncomplete {
                    record: RecordIndex(n),
                },
                record: Some(RecordIndex(n)),
                valid_prefix: 1,
            };
            return finish_failed(store, f, mutant);
        }
    }

    let mut store = store.unwrap_or_else(|| {
        let mut s = Store {
            mac_key,
            pset_root,
            ..Store::empty(
                key,
                *limits,
                epoch.unwrap_or(Epoch::new(0)),
                StoreHeader::new(),
            )
        };
        s.sync_pset_key();
        s
    });
    // a restamp: record 0 is new, so is the chain the store seals with from now on; the records
    // as stored keep the one they were loaded under until the host rewrites them
    // (`Store::encode_records`)
    if restamped && store.links.is_some() {
        store.loaded_links = store.links.take();
        store.relink();
    }
    Ok((
        store,
        LoadReport {
            records: records_n,
            upgraded: restamped,
            stable_record: None,
        },
        verified,
    ))
}

/// A sealed marker's index and the `(record, tag)` pairs it lists, in its order.
type MarkerTags = (u64, Vec<(u64, [u8; crate::codec::RECORD_MAC_BYTES])>);

/// A stamped purge record's index and its targets.
type PurgeTargets = (u64, purge::Targets);

/// Tests only, never shipped: a load takes a purge in
/// progress's last part without asking that every purge taken before it is named by now.
#[cfg(feature = "unstable-history-archive")]
const SKIPS_NEEDED: bool = false;

/// Tests only, never shipped: a load asks S7 of no purge of a
/// store that keeps an archive, the finished ones too.
#[cfg(feature = "unstable-history-archive")]
const FINISHED_UNCHECKED: bool = false;

/// Tests only, never shipped: [`Store::read`] and
/// [`Store::read_kept`] hand out the records as stored while a purge isn't finished, its targets'
/// content unmasked (`encode_records` keeps its own mask).
const READ_UNMASKED: bool = false;

/// One `0x09` part read: its index, its record, its length, its checksum and its seal.
#[cfg(feature = "unstable-history-archive")]
type PartRead = (u64, Record, u64, (u32, Option<TailBytes>));

/// A purge in progress being read: its parts so far, checked and not yet taken (taken at its
/// last; at the end of the store without its last, never taken).
#[cfg(feature = "unstable-history-archive")]
struct PartsRead {
    /// Its `target_purge_epoch`.
    epoch: u64,
    /// Its first part's index.
    first: u64,
    /// The next part's `part_index`.
    next_part: u64,
    /// Its targets so far.
    targets: purge::Targets,
    /// Its last `(root, run)` so far, and its last branch: each part's go on after them.
    last_run: Option<(String, crate::codec::id::IdRun)>,
    last_branch: Option<[u8; 16]>,
    parts: Vec<PartRead>,
}

/// Whether `b`, record `i`, is the next part of the purge in progress being read (`parts`), or
/// the first of the next one (`MPCE-E563` otherwise): a first part
/// has `part_index` 0 and the epoch after the last one this store took (one past record 0's
/// anchor for the first); a next part the next `part_index` and the same epoch; the roots and
/// runs, and the branches, strictly ascending across the parts, runs disjoint. Kept in `parts`
/// when it is.
#[cfg(feature = "unstable-history-archive")]
fn part_in_order(
    parts: &mut Option<PartsRead>,
    s: &Store,
    i: u64,
    b: &crate::codec::PurgePendingBody,
) -> bool {
    match parts.as_ref() {
        Some(p) => {
            if b.target_purge_epoch != p.epoch || b.part_index != p.next_part {
                return false;
            }
        }
        None => {
            if b.part_index != 0 || b.target_purge_epoch != s.next_purge_epoch() {
                return false;
            }
            *parts = Some(PartsRead {
                epoch: b.target_purge_epoch,
                first: i,
                next_part: 0,
                targets: purge::Targets::new(),
                last_run: None,
                last_branch: None,
                parts: Vec::new(),
            });
        }
    }
    let Some(p) = parts.as_mut() else {
        return false;
    };
    for t in &b.targets {
        for r in &t.runs {
            let after = match &p.last_run {
                None => true,
                Some((root, last)) => match t.root.as_str().cmp(root.as_str()) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => {
                        r.start.agent > last.start.agent
                            || (r.start.agent == last.start.agent
                                && r.start.seq.get()
                                    > last.start.seq.get().saturating_add(last.len))
                    }
                },
            };
            if !after {
                return false;
            }
            p.last_run = Some((t.root.clone(), *r));
        }
        purge::add_runs(
            p.targets.entry(t.root.clone()).or_default(),
            t.runs.iter().copied(),
        );
    }
    for br in &b.branches {
        if p.last_branch.is_some_and(|l| l >= *br) {
            return false;
        }
        p.last_branch = Some(*br);
    }
    p.next_part = p.next_part.saturating_add(1);
    true
}

/// S7's refusal at an unnamed purge's record `at`: `MPCE-E575` at an
/// earlier record a sealed marker after it names whose MAC isn't the one it lists (an in-place
/// un-purge, as the load's own S7 refusal finds), else `MPCE-E563` at `at`.
#[cfg(feature = "unstable-history-archive")]
fn s7_refusal(
    s: &Store,
    src: &dyn RecordSource,
    at: u64,
    n: u64,
    limits: &Limits,
) -> (Refusal, u64) {
    let unpurged = if false {
        None
    } else {
        unpurged_after(s, src, at, n, limits)
    };
    match unpurged {
        Some(j) => (
            Refusal::RecordMac {
                record: RecordIndex(j),
            },
            j,
        ),
        None => (check(at), at),
    }
}

/// A stamped log record's purge targets, if it is a purge.
fn purge_targets_of(body: &RecordBody) -> Option<purge::Targets> {
    match body {
        RecordBody::StampedLog { body, .. } => {
            Some(purge::targets_of(body)).filter(|t| !t.is_empty())
        }
        _ => None,
    }
}

/// What a host that broke the host durability contract
/// may leave: the records the purges in the first `k` records that no sealed marker
/// follows there may have rewritten. Such a purge isn't committed: its rewrites are on disk and
/// its marker isn't, so a record it rewrote may carry another tag than an earlier marker lists,
/// and loads as the purge left it (the state after the purge: its content was erased in place). It can only have rewritten a
/// record holding an insert of a target that no committed purge (one before the last sealed
/// marker) erased before it, so a purge that targets nothing else excuses nothing:
/// a no-op purge (a re-run of a committed one) can't excuse a record an earlier
/// committed marker names. A host's re-run after a crash between the rewrites and the marker
/// is excused by the crashed purge it repeats. Empty when every purge is committed, or there is
/// none.
fn uncommitted_rewrites(
    k: u64,
    markers: &[MarkerTags],
    purges: &[PurgeTargets],
    s: &Store,
    src: &dyn RecordSource,
) -> std::collections::BTreeSet<u64> {
    if false {
        return planted_c12_excuse(k, markers, purges, s);
    }
    let sealed = markers.iter().map(|(m, _)| *m).filter(|m| *m < k).max();
    let (mut open, mut gone) = (purge::Targets::new(), purge::Targets::new());
    let mut last = None;
    for (p, t) in purges.iter().filter(|(p, _)| *p < k) {
        let into = if sealed.is_some_and(|m| *p < m) {
            &mut gone
        } else {
            last = Some(*p);
            &mut open
        };
        for (root, runs) in t {
            let e = into.entry(root.clone()).or_default();
            e.extend(runs.iter().copied());
        }
    }
    // the plant: by record, not by content (every record a committed marker names stays held)
    if false {
        let named: std::collections::BTreeSet<u64> = markers
            .iter()
            .filter(|(m, _)| *m < k)
            .flat_map(|(_, n)| n.iter().map(|(j, _)| *j))
            .collect();
        let Some(last) = last else {
            return std::collections::BTreeSet::new();
        };
        let open = purge::targets_minus(open, purge::Targets::new());
        return purge::candidates(s, &open)
            .into_iter()
            .filter_map(|j| u64::try_from(j).ok())
            .filter(|j| *j < last && !named.contains(j))
            .collect();
    }
    let left = purge::targets_minus(open, gone);
    let Some(last) = last.filter(|_| !left.is_empty()) else {
        return std::collections::BTreeSet::new();
    };
    let ckpt = s.checkpoint_at().is_some().then_some(1usize);
    let held = |j: usize| {
        false
            || s.read_raw(src, j)
                .is_ok_and(|r| purge::holds_insert(&r, &left))
    };
    purge::candidates(s, &left)
        .into_iter()
        .filter_map(|j| Some((j, u64::try_from(j).ok()?)))
        .filter(|(j, k)| *k < last && (ckpt != Some(*j) || held(*j)))
        .map(|(_, k)| k)
        .collect()
}

/// A test-only plant: the excuse covers the LAST purge's
/// candidates whenever no sealed marker follows it.
fn planted_c12_excuse(
    k: u64,
    markers: &[MarkerTags],
    purges: &[PurgeTargets],
    s: &Store,
) -> std::collections::BTreeSet<u64> {
    let Some((p, targets)) = purges.iter().rev().find(|(p, _)| *p < k) else {
        return std::collections::BTreeSet::new();
    };
    if markers.iter().any(|(m, _)| m > p && *m < k) {
        return std::collections::BTreeSet::new();
    }
    purge::candidates(s, targets)
        .into_iter()
        .filter_map(|j| u64::try_from(j).ok())
        .filter(|j| j < p)
        .collect()
}

/// The first record below `k` whose MAC tag, read back from `src`, isn't the one the latest of
/// `markers` below `k` lists for it (but for one an uncommitted purge there rewrote:
/// [`uncommitted_rewrites`]).
fn tag_mismatch_before(
    k: u64,
    markers: &[MarkerTags],
    purges: &[PurgeTargets],
    s: &Store,
    src: &dyn RecordSource,
) -> Option<u64> {
    let mut latest = std::collections::BTreeMap::new();
    for (_, named) in markers.iter().take_while(|(at, _)| *at < k) {
        latest.extend(named.iter().copied());
    }
    let excused = uncommitted_rewrites(k, markers, purges, s, src);
    for (j, want) in latest {
        let x = usize::try_from(j).unwrap_or(usize::MAX);
        let entry = src.read(RecordIndex(j));
        let now = entry.and_then(|e| mac_tag(s.index.kind(x), &e));
        if j < k && now != Some(want) && !excused.contains(&j) {
            return Some(j);
        }
    }
    None
}

/// A refused load's failure `f`, settled so its valid prefix loads:
/// the check after the pass (a record a sealed marker names carries the tag its
/// latest marker lists) runs only once the pass reaches the end, so a refusal before that hid
/// it. While a marker inside the reported valid prefix (the latest there) names a record that
/// doesn't carry its tag, the failure is `E575` at the first such record, the valid prefix there
/// (the header alone inside a checkpoint, as the load's `fail` does). Each step ends the prefix
/// earlier. The failure path only.
fn fail_settled<'a>(
    store: Option<Store>,
    markers: &[MarkerTags],
    purges: &[PurgeTargets],
    src: &dyn RecordSource,
    mut f: LoadFailure,
    mutant: Mutant,
) -> Result<LoadKept<'a>, LoadFailure> {
    // settled unless a test-only plant skips it
    let skip = false;
    if let (Some(s), false) = (store.as_ref(), skip) {
        while let Some(j) = tag_mismatch_before(f.valid_prefix, markers, purges, s, src) {
            let inside = s.ckpt_records;
            let valid_prefix = if (2..=inside).contains(&j) { 1 } else { j };
            let record = RecordIndex(j);
            let refusal = Refusal::RecordMac { record };
            f = LoadFailure {
                refusal,
                record: Some(record),
                valid_prefix,
            };
        }
    }
    finish_failed(store, f, mutant)
}

/// A failed load: the failure, or under the `AutoTruncate` mutant the prefix as if whole (with
/// no verified record 1 handed on).
fn finish_failed<'a>(
    store: Option<Store>,
    f: LoadFailure,
    mutant: Mutant,
) -> Result<LoadKept<'a>, LoadFailure> {
    if mutant.is(StoreMutant::AutoTruncate) {
        if let Some(mut s) = store {
            s.end_text_note();
            let records = s.index.len() as u64;
            return Ok((
                s,
                LoadReport {
                    records,
                    upgraded: false,
                    stable_record: None,
                },
                None,
            ));
        }
    }
    Err(f)
}

/// Entry `i` for a load's first pass (streaming): [`decode_one`], except
/// record 1 when it is one plain text checkpoint, which is validated with no run built
/// (`ckpt_stream::validate_entry`: the full decoder's order, refusals and budget, building nothing)
/// and comes back as its head ([`RecordBody::CheckpointHead`]). Anything else validation gives back
/// decoded in full is taken as [`decode_one`] takes it; a refusal goes through [`decode_one`] (the
/// same refusal: validation refuses exactly as the full decoder; and the test mutants' handling).
/// Test builds can take the old way ([`set_stream_oracle`]).
fn decode_first_pass(
    entry: &[u8],
    i: u64,
    last: bool,
    limits: &Limits,
    mutant: Mutant,
    cancel: Option<&crate::history::CutCancel>,
) -> Result<Option<Record>, Refusal> {
    if i == 1 && !stream_oracle() {
        bench_count!(LoadCkptParse, 1u64);
        // the planted bug (test builds): record 1's head with its texts unchecked
        if validation_off() {
            if let Some(v) =
                crate::codec::engine_internal::ckpt_stream::head_unchecked(Untrusted(entry), limits)
            {
                let mut rec = Record::new(v.epoch, RecordBody::CheckpointHead(v.head));
                rec.mac = v.mac;
                return Ok(Some(rec));
            }
        }
        // the Swap's cancel asked between the validation's steps (`CancelWalk::LoadDecode`):
        // stopped, MPCE-E1082 and nothing kept; with no cancel never asked
        let mut stop =
            || crate::history::step_poll(cancel, crate::history::CancelWalk::LoadDecode).is_err();
        let validated = crate::codec::engine_internal::ckpt_stream::validate_entry_polled(
            Untrusted(entry),
            limits,
            &mut stop,
        );
        let Some(validated) = validated else {
            return Err(Refusal::CutCancelled);
        };
        match validated {
            Ok(crate::codec::engine_internal::ckpt_stream::Validated::Checkpoint(v)) => {
                let mut rec = Record::new(v.epoch, RecordBody::CheckpointHead(v.head));
                rec.mac = v.mac;
                return Ok(Some(rec));
            }
            Ok(crate::codec::engine_internal::ckpt_stream::Validated::Records(rs)) => {
                count_materialised(&rs);
                return one_record(rs, i, last);
            }
            Err(_) => {}
        }
    }
    decode_one(entry, i, last, limits, mutant)
}

/// Record 1 decoded in full, its runs materialised (if a checkpoint).
fn count_materialised(rs: &crate::codec::Records) {
    let _ = rs;
    bench_count!(
        LoadCkptMaterialise,
        rs.as_slice()
            .iter()
            .filter_map(|r| r.body.checkpoint())
            .flat_map(|c| &c.roots)
            .map(|r| r.runs.len())
            .sum::<usize>()
    );
}

/// The one record decoded records hold, as [`decode_one`] takes them.
fn one_record(recs: crate::codec::Records, i: u64, last: bool) -> Result<Option<Record>, Refusal> {
    let mut it = recs.into_vec().into_iter();
    match (it.next(), it.next()) {
        (Some(r), None) => Ok(Some(r)),
        (None, _) if last => Err(Refusal::StoreTorn {
            record: RecordIndex(i),
        }),
        _ => Err(Refusal::StoreCorrupt {
            record: RecordIndex(i),
        }),
    }
}

/// An entry a load's door refused for a version or flag bit this
/// build doesn't know ([`DecodeRefusal::UnknownValue`]) is an authentic record from a newer
/// engine, `MPCE-E560` with the field named ([`Refusal::StoreNewerField`]), ONLY once its MAC has
/// been checked and verifies: this order is binding.
/// The door refuses before any MAC is read (the record doesn't decode,
/// and the load checks a stamped record's MAC after its decode), so the MAC is checked HERE, on the
/// entry's bytes, under this store's chain at the entry's own index, as the load checks a stamped
/// log record's. With no MAC to check (record 0: no store yet; a store with no MAC key, or not
/// stamped) or a MAC that fails, the door's refusal stands (`StoreCorrupt`, `MPCE-E561`). Any other
/// refusal of the door is left as it is: `None`.
#[cfg(feature = "unstable-history-archive")]
fn newer_value(
    store: Option<&Store>,
    entry: &[u8],
    i: u64,
    door: &Refusal,
    limits: &Limits,
) -> Option<Refusal> {
    if !matches!(door, Refusal::StoreCorrupt { .. }) {
        return None;
    }
    let Err(DecodeRefusal::UnknownValue { field, .. }) =
        Codec::decode_records(Untrusted(entry), limits)
    else {
        return None;
    };
    let s = store.filter(|s| s.mac_key.is_some() && s.stamped())?;
    s.stamped_mac_ok(i, entry)
        .then_some(Refusal::StoreNewerField {
            record: RecordIndex(i),
            field,
        })
}

/// Entry `i` through the door: exactly one record. `Ok(None)` only under `SkipBadRecord`.
fn decode_one(
    entry: &[u8],
    i: u64,
    last: bool,
    limits: &Limits,
    mutant: Mutant,
) -> Result<Option<Record>, Refusal> {
    let decoded = match Codec::decode_records(Untrusted(entry), limits) {
        Ok(d) => Ok(d),
        Err(e) => match mutant.retry_bad_checksum(entry, &e, limits) {
            Some(d) => Ok(d),
            None => Err(e),
        },
    };
    let recs = match decoded {
        Ok(d) => d,
        Err(e) if mutant.is(StoreMutant::SkipBadRecord) => {
            let _ = e;
            return Ok(None);
        }
        Err(e) => return Err(door_refusal(&e, i, last, entry, limits)),
    };
    one_record(recs, i, last)
}

// --- planted bugs: a zero-sized no-op outside test builds

/// Which planted bug a load runs with. Outside test builds it is always none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mutant {}

impl Mutant {
    /// No planted bug.
    pub(crate) const NONE: Mutant = Mutant {};

    /// Whether `kind` is planted (never, outside test builds).
    #[allow(unused_variables)]
    fn is(self, kind: StoreMutant) -> bool {
        false
    }

    /// `AcceptBadChecksum`: on a checksum refusal, fix the CRC and decode again.
    #[allow(unused_variables)]
    fn retry_bad_checksum(
        self,
        entry: &[u8],
        e: &DecodeRefusal,
        limits: &Limits,
    ) -> Option<crate::codec::Records> {
        None
    }
}

/// Test and fuzz builds: the first record `entry` holds, if it decodes.
#[cfg(fuzzing)]
fn first_record(entry: &[u8]) -> Option<Record> {
    let all = Codec::decode_records(Untrusted(entry), &crate::codec::DEFAULT_LIMITS).ok()?;
    all.into_vec().into_iter().next()
}

/// Test and fuzz builds: the link chain of the store whose record 0 is `record0`, under `mac_key`;
/// none when that isn't a stamped-log store's header.
#[cfg(fuzzing)]
fn links_over<K: MacKeyed + ?Sized>(mac_key: &K, record0: &[u8]) -> Option<Links> {
    let stamped = matches!(
        first_record(record0).map(|r| r.body),
        Some(RecordBody::Header(h)) if is_stamped(&h)
    );
    Links::of(Some(mac_key), stamped, record0)
}

/// Test and fuzz builds: `entry`, whose record is `rec`, with its MAC made right over `link` and then
/// its checksum: a checkpoint record's, or the chained MAC of a stamped log, S, sealed marker (the
/// tags it lists as they are) or `0x09` record. Any other record as it is.
#[cfg(fuzzing)]
fn reseal_linked<K: MacKeyed + ?Sized>(
    mac_key: &K,
    link: Option<[u8; 32]>,
    rec: &Record,
    entry: &[u8],
) -> Vec<u8> {
    let checkpoint = matches!(
        rec.body,
        RecordBody::Checkpoint(_)
            | RecordBody::StructuredCheckpoint(_)
            | RecordBody::CheckpointPart(_)
    );
    let stamped = matches!(
        rec.body,
        RecordBody::StampedLog { .. }
            | RecordBody::Stable { .. }
            | RecordBody::Compaction { macs: Some(_), .. }
    );
    #[cfg(feature = "unstable-history-archive")]
    let stamped = stamped || matches!(rec.body, RecordBody::PurgePending(_));
    let sealed = if checkpoint {
        Record::checkpoint_mac_split(entry).map(|(covered, _)| {
            let mac = checkpoint_mac_linked(mac_key, covered, link.as_ref());
            [covered, &mac[..]].concat()
        })
    } else if stamped {
        Record::record_mac_split(entry).map(|(covered, _)| {
            let mac = record_mac(mac_key, covered, chained(link).as_ref());
            [covered, &mac[..]].concat()
        })
    } else {
        None
    };
    let Some(mut v) = sealed else {
        return entry.to_vec();
    };
    let c = crc32c(&v);
    v.extend_from_slice(&c.to_le_bytes());
    v
}

/// CRC-32C, for the `AcceptBadChecksum` mutant, the tests' corruptions and the fuzz rig's reseal.
#[cfg(fuzzing)]
pub(crate) fn crc32c(b: &[u8]) -> u32 {
    let mut c = !0u32;
    for &x in b {
        c ^= u32::from(x);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// A host store held in memory: one entry per record. What the tests, the golden suite and
/// the fuzz target hand to [`load`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemSource(pub(crate) Vec<Vec<u8>>);

impl RecordSource for MemSource {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn byte_len(&self) -> u64 {
        self.0.iter().map(|e| e.len() as u64).sum()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        self.0.get(usize::try_from(at.0).ok()?).cloned()
    }

    fn read_cow(&self, at: RecordIndex) -> Option<std::borrow::Cow<'_, [u8]>> {
        let i = usize::try_from(at.0).ok()?;
        self.0
            .get(i)
            .map(|r| std::borrow::Cow::Borrowed(r.as_slice()))
    }
}
