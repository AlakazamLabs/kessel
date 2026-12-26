//! The traits a native document implements.
//!
//! - [`ReadText`] and [`ReadStructured`]: every read, split by freeze part: the
//!   text half freezes with the text roots, the structured half with the grids. A live
//!   document and its [`Engine::Snapshot`] both implement both, so any reader (blame, an
//!   audit, an export) runs on either.
//! - [`Engine`]: writes, admission, encoding, erasure, the stability frontier, metering.
//! - [`History`]: reads that go to the store's records through a [`RecordSource`].
//!
//! **Handles are IDs, validated per call**. No method returns a reference into
//! the document that outlives the borrow it came from; every element is named by a value
//! (a root name, a key, an [`EventId`], a [`RelPos`]) and re-resolved on each call. An ID
//! the replica doesn't hold gives `Ok(None)` or [`ElemState::Unknown`], never a dangling
//! element. Reads on a snapshot are consistent with that snapshot's version.
//!
//! **Reads never need `&mut`.** Every read is `&self`.
//!
//! **One trait for two engines**.

use std::ops::Range;
use std::sync::Arc;

#[cfg(feature = "unstable-multi-writer")]
use crate::admit::{Admission, Checked};
use crate::admit::{DigestKey, StoreNonce, StoreSecret};
use crate::audit::AuditFinding;
use crate::change::{Change, ChangeId, Edit, EditOptions};
use crate::erase::{LoadFailure, LoadReport, PurgeSpan, Purged, Rewritten, SwitchPending};
use crate::history::{
    BuiltCut, ChangeShape, Cut, CutAdopted, CutJob, CutStaged, RecordSource, Settled,
};
use crate::meter::{AgentMeter, LoadEstimate, Meter};
use crate::refusal::Refusal;
use crate::schema::{Schema, SchemaHook};
use crate::structured::{ElemState, Facet, Key, LeftChain, Value};
use crate::text::{Assoc, Attribution, BlameRun, Ranges, RelPos};
use crate::{AgentId, ApplyPos, Canonical, EventId, IdRun, Limits, Seq, Version, VersionVector};

// only the multi-writer admission surface takes untrusted bytes
#[cfg(feature = "unstable-multi-writer")]
use crate::Untrusted;

/// How a document is opened.
///
/// `#[non_exhaustive]`: a host builds one with [`Config::new`] (the digest key is required:
/// there is no safe default key, so there is no `Default`) and the `with_*` setters, so a
/// field added later never breaks its build. The fields stay public to read.
#[non_exhaustive]
#[derive(Clone)]
pub struct Config {
    /// The decoder bounds: each floored field at least `Limits::FLOOR`'s and `record_bytes` at
    /// least `3 * frame_bytes + 4096`, else
    /// [`Engine::new`] and [`Engine::load`] refuse with `MPCE-E985` naming the field. A local
    /// change is encoded under these with `frame_bytes` and `events_per_update` no larger than the
    /// floor's, so each part fits every valid peer: a change over a frame or `events_per_update` is
    /// taken in parts, and one over `record_bytes` is `MPCE-E980` naming the field.
    pub limits: Limits,
    /// The host's per-op schema check, if any.
    pub hook: Option<Arc<dyn SchemaHook>>,
    /// Most live snapshots at once; past it `snapshot` is `MPCE-E962`.
    pub max_snapshots: u32,
    /// The resident-state audit's sample rate: one change in this many (0: off).
    pub audit_every: u32,
    /// The document's equivocation-digest key, from the host's store metadata.
    /// The engine never persists it (see [`crate::admit::DigestKey`]).
    pub digest_key: DigestKey,
    /// The store's own secret (see [`StoreSecret`]), with which the checkpoint MAC key is
    /// derived. `None`: nothing can be sealed, so writing a checkpoint is `MPCE-E566`, and a
    /// checkpoint read back has only the load's own checks, not its MAC. Hosts set one.
    pub store_secret: Option<StoreSecret>,
    /// The nonce a **new** document's store takes as record 0's (see [`StoreNonce`]): host-minted,
    /// fresh for each store (the engine draws no randomness). Read by
    /// [`Engine::new`] and by [`Engine::load`] of an empty source, which refuse without one, or
    /// with an all-zero one or one equal to a key here (`MPCE-E582 store_nonce_invalid`, nothing
    /// created); a load of an existing store keeps its own record 0 and doesn't read it. A fork
    /// takes its own ([`Engine::fork`]). Uniqueness per store is the host's duty.
    pub store_nonce: Option<StoreNonce>,
    /// The host's raise of each record's load walk ceiling, in walk units (pops·⌈log₂(m + 2)⌉).
    /// `None` (the default): a record's ceiling is its append allowance, `FLOOR + 16·len` (FLOOR =
    /// 65,536), the function the store's write check holds every record it writes to, so an engine's
    /// own store always loads. `Some(r)`: the ceiling is that function or `r`, whichever is more, with
    /// `r` clamped at [`crate::erase::LOAD_WALK_RAISE_MAX`], so it is never unbounded.
    pub load_walk_per_record: Option<core::num::NonZeroU64>,
    /// The store's incarnation epoch, set with
    /// [`Config::with_epoch`]; hosts never write a store header themselves. `None` (the
    /// default): a new document starts at epoch 0, and a load keeps its header's. `Some(n)`: a
    /// new document starts at `n`; a load of a store whose header carries `n` loads as it is,
    /// one whose header carries less is **restamped** to `n` (a restore from backup: only
    /// record 0 changes, and `LoadReport::upgraded` asks the host to rewrite the records with
    /// `Engine::encode_records`), and one whose header carries more is refused
    /// (`MPCE-E563`: a host can't move a store back an incarnation).
    pub epoch: Option<crate::Epoch>,
    /// The resident cap: the most runs the document holds above the stability frontier S, once
    /// S is set. An update that would pass it is refused with `MPCE-E963`, nothing changed: a
    /// backstop behind the host's backpressure. Default 100,000 runs.
    pub resident_cap: u64,
    /// Whether the event graph compacts below S as S advances.
    /// Not state: a document loads the same either way.
    /// Read only outside single-replica mode: in single-replica mode (the default) it isn't read,
    /// and every checkpoint and cut is written compacted, whatever it says.
    pub compaction: bool,
    /// Single-replica mode: this document is the only
    /// replica of its content, written only through this engine's own calls ([`Engine::edit_as`],
    /// [`Engine::edit_without_hunks`], [`Engine::purge`]), and its stability frontier S follows its
    /// head: after every change, S is the whole version. Each such change returns its S record
    /// ([`crate::change::Change::stable_record`]) for the host to write right after the change's
    /// record, in the same transaction. A load lifts S to the head when the store's latest S record
    /// is behind it ([`crate::erase::LoadReport::stable_record`]). The calls that exchange updates with other
    /// replicas, and a host's own `Engine::set_stable`, are refused (`MPCE-E1008`). The mode
    /// doesn't compact ([`Config::compaction`] isn't read). It isn't stored: a load chooses it
    /// again. **On by default**: the default build has no other
    /// mode. Only the `unstable-multi-writer` feature turns it off (`Config::with_single_replica`)
    /// or leaves it (`Engine::leave_single_replica`).
    pub(crate) single_replica: bool,
    /// The sampled write-back check: `0` (the default) off;
    /// `n`: the streaming text loads of one store in `n` (keyed by the store's nonce and record
    /// count, never by the process), also run the old
    /// write-back check (record 1 parsed a third time and every stored run walked) beside the
    /// in-stream one. On a disagreement the load fails closed (`MPCE-E563`) and
    /// [`crate::engine::load_check_meter`] counts it; any nonzero count is an engine bug. The
    /// host sets the rate (for example 8 at first, and a low rate such as 64 later).
    /// Debug builds (debug assertions on) run the full write-back check on EVERY streaming load as a
    /// cross-check, which short-circuits the sample: there the rate is not consulted and
    /// `load_check_meter().writeback_samples` stays at 0, so a zero read in a debug build does not
    /// mean sampling is off. Not state: a document loads the same either way.
    pub writeback_sample: u32,
    /// Whether this document's store starts keeping a history archive at its next cut (feature
    /// `unstable-history-archive` only; see `Config::with_history_archive`). Off by default.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) history_archive: bool,
}

/// Every setting, with the key material redacted: the digest key, the store secret and the store
/// nonce print as `DigestKey(..)`, `StoreSecret(..)` and `StoreNonce(..)`, never their bytes; the
/// schema hook prints only whether one is set.
impl core::fmt::Debug for Config {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Config")
            .field("limits", &self.limits)
            .field("hook", &self.hook.as_ref().map(|_| ".."))
            .field("max_snapshots", &self.max_snapshots)
            .field("audit_every", &self.audit_every)
            .field("digest_key", &self.digest_key)
            .field("store_secret", &self.store_secret)
            .field("store_nonce", &self.store_nonce)
            .field("load_walk_per_record", &self.load_walk_per_record)
            .field("epoch", &self.epoch)
            .field("resident_cap", &self.resident_cap)
            .field("compaction", &self.compaction)
            .field("single_replica", &self.single_replica)
            .field("writeback_sample", &self.writeback_sample)
            .finish_non_exhaustive()
    }
}

impl Config {
    /// The default configuration for a document whose digest key is `digest_key`:
    /// [`crate::DEFAULT_LIMITS`], no schema hook, at most 4 live snapshots, the
    /// audit off, the resident cap at 100,000 runs.
    pub fn new(digest_key: DigestKey) -> Config {
        Config {
            limits: crate::DEFAULT_LIMITS,
            hook: None,
            max_snapshots: 4,
            audit_every: 0,
            digest_key,
            store_secret: None,
            store_nonce: None,
            load_walk_per_record: None,
            epoch: None,
            resident_cap: crate::graph::RESIDENT_CAP,
            compaction: true,
            single_replica: true,
            writeback_sample: 0,
            #[cfg(feature = "unstable-history-archive")]
            history_archive: false,
        }
    }

    /// With graph compaction below S on or off (see [`Config::compaction`]).
    pub fn with_compaction(mut self, on: bool) -> Self {
        self.compaction = on;
        self
    }

    /// With single-replica mode on or off (see `Config::single_replica`; on by default). Feature
    /// `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not for
    /// updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    pub fn with_single_replica(mut self, on: bool) -> Self {
        self.single_replica = on;
        self
    }

    /// With the history archive on or off (feature `unstable-history-archive` only). Unstable and
    /// not covered by any compatibility promise.
    ///
    /// - `true`: a store without required bit 6
    ///   (`crate::codec::format::FEATURE_REQUIRED_HISTORY_ARCHIVE`) STARTS archiving at its next cut:
    ///   that cut's new record 0 sets the bit. A checkpoint that isn't a cut doesn't.
    /// - The option never STOPS archiving: a store that has the bit keeps it at every cut,
    ///   whatever the option says, and a plain `purge` or `rewrite_after` on it is refused
    ///   (`MPCE-E1080`): its purge goes through `HistoryArchive::start_purge`.
    /// - `checkpoint_cut`, which keeps no segment, is refused (`MPCE-E1049`) on a store that has
    ///   the bit and with the option on, before the first cut too: cut with `cut` and `adopt_cut`.
    ///   So is `checkpoint_header`, the record 0 of an uncut new generation (a twin's too: it
    ///   shares the store and the option). `checkpoint` and `checkpoint_parts` answer, but for one
    ///   state: right after such a cut, with nothing written past record 1 (no change, no S
    ///   record). What they give there is the store's own record 1, which opens with its record 0
    ///   as a store that keeps the archive, so it is held to the room below as a cut is
    ///   (`MPCE-E1010`).
    /// - `false` (the default): a cut of a store without the bit writes none.
    ///
    /// A fork at an earlier version starts a store of its own, so its record 0 drops the bit and
    /// its config has this option off; a fork that wants an archive turns it on itself and starts
    /// archiving at its own next cut.
    ///
    /// **How large a document may be.** A purge can split a run of text at every character, so on
    /// a store that keeps an archive (and at the cut that starts one) the checkpoint must fit
    /// `Limits::record_bytes` with the room for that: `MPCE-E1010` names the size with it, and
    /// `Meter::checkpoint_bytes_bound` counts it. A character of settled text takes about 8 bytes
    /// of the limit with one-byte agent IDs, and 15 to 16 with random IDs of 8 bytes (one-byte
    /// text; a wider character adds its own bytes). At the default 64 MiB, worked out from the
    /// format and not measured:
    /// - one writer: about 8 million characters with short IDs, 4.3 million with random ones;
    /// - many writers: about 8 million with short IDs, 4.4 million with random ones, and a little
    ///   less where every character changes writer;
    /// - recent edits by many writers, until every replica has them, cost more: about 26 bytes a
    ///   character in turns of 64 with random IDs, so about 2.5 million. Measured, not worked out:
    ///   ten writers with random IDs in turns of 8 take about 34 bytes a character, so about 1.9
    ///   million characters; shorter turns and wider IDs need more. A cut refused for that can go
    ///   once they have settled.
    ///
    /// A higher `Limits::record_bytes` raises this. **Keep the limit raised.** The document opens
    /// under any limit that holds its records as they are (`MPCE-E1083` under a lower one), so
    /// under one lower than they were written under too. But a purge that needs more than that
    /// limit waits: `HistoryArchive::start_purge` refuses it before anything changes, or, where
    /// only the purge's job finds it, the purge is in progress, its text hidden and still stored.
    /// Both are `MPCE-E1089`, naming the size that finishes it. With `record_bytes` move
    /// `Limits::archive_record_bytes`, how much one request may bring back, and how large a purge's
    /// change, its records in progress and a compaction marker get before they are split. One run
    /// of text over `Limits::string_bytes_per_op` (4 MiB) stays `MPCE-E1010` whatever
    /// `record_bytes` is. The limit goes away once a checkpoint's text is stored in parts.
    #[cfg(feature = "unstable-history-archive")]
    pub fn with_history_archive(mut self, on: bool) -> Self {
        self.history_archive = on;
        self
    }

    /// With the full write-back check sampled on one streaming text load in `every` (`0`: off;
    /// see [`Config::writeback_sample`]). In debug builds the cross-check runs the full write-back check on
    /// every load instead, short-circuiting the sample (`writeback_samples` stays at 0 there).
    pub fn with_writeback_sample(mut self, every: u32) -> Self {
        self.writeback_sample = every;
        self
    }

    /// With this resident cap (see [`Config::resident_cap`]).
    pub fn with_resident_cap(mut self, runs: u64) -> Self {
        self.resident_cap = runs;
        self
    }

    /// With this store incarnation epoch (see [`Config::epoch`]).
    pub fn with_epoch(mut self, epoch: crate::Epoch) -> Self {
        self.epoch = Some(epoch);
        self
    }

    /// With these decoder bounds.
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// With this schema hook (`None`: no hook).
    pub fn with_hook(mut self, hook: Option<Arc<dyn SchemaHook>>) -> Self {
        self.hook = hook;
        self
    }

    /// With at most this many live snapshots.
    pub fn with_max_snapshots(mut self, n: u32) -> Self {
        self.max_snapshots = n;
        self
    }

    /// With the resident-state audit sampling one change in `n` (0: off).
    pub fn with_audit_every(mut self, n: u32) -> Self {
        self.audit_every = n;
        self
    }

    /// With this store's secret (see [`Config::store_secret`]).
    ///
    /// Records are authenticated with the store secret: anyone holding it can write records the
    /// engine will read, so treat the secret as write access to the document. The engine checks
    /// each record's structure, not the writer's intent.
    pub fn with_store_secret(mut self, secret: StoreSecret) -> Self {
        self.store_secret = Some(secret);
        self
    }

    /// With this nonce for a new document's store (see [`Config::store_nonce`]): the host's fresh
    /// random 16 bytes, one per store.
    pub fn with_store_nonce(mut self, nonce: StoreNonce) -> Self {
        self.store_nonce = Some(nonce);
        self
    }

    /// With this raise of each record's load walk ceiling, in walk units (see
    /// [`Config::load_walk_per_record`]): a record's ceiling is `max(FLOOR + 16·len, raise)`; a raise
    /// below the function changes nothing. **A raise above [`crate::erase::LOAD_WALK_RAISE_MAX`] is
    /// clamped to it at load** (it is kept as given here): a load never walks a record further than that.
    /// `None` (the default): the function alone. Past its ceiling a load stops at that record with
    /// `MPCE-E572`; a host raises it to open a store it decides to (one written by another engine or
    /// under a raised config).
    pub fn with_load_walk_per_record(mut self, raise: Option<core::num::NonZeroU64>) -> Self {
        self.load_walk_per_record = raise;
        self
    }

    /// With this digest key.
    pub fn with_digest_key(mut self, key: DigestKey) -> Self {
        self.digest_key = key;
        self
    }
}

/// Costs: O(1) for counters; O(log runs) for positions; O(output) for whole-root reads.
///
/// Sealed: implemented only by this crate's types, so methods can be added later.
pub trait ReadText: crate::sealed::Sealed {
    /// The schema.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value it had before: no edit or apply changes the
    /// schema. Debug builds panic, naming this accessor: reading it then is a caller bug.
    fn schema(&self) -> &Schema;

    /// The frontier this state is at. Equal versions mean equal content
    /// ([`Version`]'s contract), so this is the whole content check.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn version(&self) -> Version;

    /// The version vector this state is at.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn version_vector(&self) -> VersionVector;

    /// The last apply position this state includes.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn applied_through(&self) -> ApplyPos;

    /// The stability frontier S.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value it had before: no edit or apply moves S
    /// (in single-replica mode an edit or purge moves S inside its commit, after its one write
    /// point, and only a bug can refuse past it). Debug builds panic, naming this accessor: reading
    /// it then is a caller bug.
    fn stable(&self) -> Version;

    /// The next seq `agent` would take (0 if it never wrote): an agent's ID may be used
    /// again after a pause and continues from here.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn next_seq(&self, agent: AgentId) -> Seq;

    /// A text root's text.
    fn text(&self, root: &str) -> Result<String, Refusal>;

    /// A text root's length in UTF-8 bytes.
    fn text_len(&self, root: &str) -> Result<usize, Refusal>;

    /// Bytes `range` of a text root's text, both ends UTF-8 boundaries of it: one walk down to
    /// `range.start`, then only the leaves the range spans (deleted ones in it included), so
    /// O(log runs + the range's leaves). Refused `MPCE-E189` (`BadOffset`) for an end inside a
    /// scalar or past the text, `MPCE-E190` (`BadHunks`) for `start > end`, as
    /// [`ReadText::span_ids`].
    fn text_slice(&self, root: &str, range: Range<usize>) -> Result<String, Refusal>;

    /// A relative position at byte offset `at`.
    fn rel_pos(&self, root: &str, at: usize, assoc: Assoc) -> Result<RelPos, Refusal>;

    /// Where `pos` is now, as a byte offset; `None` when its element isn't in this state
    /// (a newer element asked of an older snapshot, another document's ID).
    fn resolve(&self, root: &str, pos: &RelPos) -> Result<Option<usize>, Refusal>;

    /// The live element at byte offset `at` (the scalar starting there), via the position
    /// index.
    fn elem_at(&self, root: &str, at: usize) -> Result<Option<EventId>, Refusal>;

    /// Where live element `elem` starts now; `None` if it is deleted or unknown.
    fn offset_of(&self, root: &str, elem: EventId) -> Result<Option<usize>, Refusal>;

    /// The element runs of a byte range of the current text (for purge spans and undo tokens).
    fn span_ids(&self, root: &str, range: Range<usize>) -> Result<Vec<IdRun>, Refusal>;

    /// Blame: the root's live text as runs. O(runs), from steady
    /// state: no replica, no copy (the seam's O(doc) `blame_runs` cost goes away).
    fn blame_runs(&self, root: &str) -> Result<Vec<BlameRun>, Refusal>;

    /// Blame of a byte range only (incremental blame): O(log runs + output).
    fn blame_runs_in(&self, root: &str, range: Range<usize>) -> Result<Vec<BlameRun>, Refusal>;

    /// The parts of byte range `range` whose elements change `change` inserted, by element
    /// or by provenance root ("which elements in this range did change C
    /// insert", given directly). Token expansion is the host's.
    fn inserted_by(
        &self,
        root: &str,
        range: Range<usize>,
        change: &ChangeId,
        by: Attribution,
    ) -> Result<Ranges, Refusal>;

    /// Whether `a` is causally before `b`. Both must be held, else `MPCE-E260`
    /// (`UnknownVersion`). Answered from the causal skeleton, so it doesn't need the full history.
    /// After compaction, two compacted events from different authors can no longer be ordered:
    /// the call returns `Err(HistoryCompacted)` (`MPCE-E262`) rather than a guess. Events from the
    /// same author, and two events neither of which has been compacted, are still ordered. For a
    /// compacted `a` and a `b` from another author that hasn't been compacted, `a` is before `b`
    /// when `b`'s history includes the whole of S (which includes everything compacted); otherwise
    /// the call returns `Err(HistoryCompacted)`. An event that hasn't been compacted is never
    /// before a compacted one. Compaction is on by default ([`Config::compaction`],
    /// [`Config::with_compaction`]); in single-replica mode, the default, that setting isn't read
    /// and every checkpoint and cut is written compacted, so a document loaded from one can hold
    /// compacted events.
    fn happened_before(&self, a: EventId, b: EventId) -> Result<bool, Refusal>;

    /// Whether `e` is in the causal closure of `of` (inclusive). `e` and every event of `of` must
    /// be held, else `MPCE-E260` (`UnknownVersion`). After compaction, a compacted `e` is in the
    /// past of `of` when `of` holds an event of `e`'s author at or after `e`, or when `of`'s
    /// history includes the whole of S (which includes everything compacted); otherwise the call
    /// returns `Err(HistoryCompacted)` (`MPCE-E262`) rather than a guess.
    fn in_past(&self, e: EventId, of: &Version) -> Result<bool, Refusal>;
}

/// The reads of movable list and map roots.
/// `winner` and the counters are O(1).
///
/// Sealed: implemented only by this crate's types, so methods can be added later.
#[doc(hidden)]
pub trait ReadStructured: crate::sealed::Sealed {
    /// A list root's live elements, in order.
    fn list(&self, root: &str) -> Result<Vec<(Key, Value)>, Refusal>;

    /// A key's state.
    fn elem(&self, root: &str, key: &Key) -> Result<ElemState, Refusal>;

    /// A key's element ID (its insert; for a concurrently duplicated key, the shown one:
    /// the highest insert). `None` if never inserted.
    fn elem_id(&self, root: &str, key: &Key) -> Result<Option<EventId>, Refusal>;

    /// A known element's value, live or hidden; `None` if unknown or dropped.
    fn elem_value(&self, root: &str, key: &Key) -> Result<Option<Value>, Refusal>;

    /// A list root's hidden (deleted, not dropped) elements with their values, by key.
    fn hidden(&self, root: &str) -> Result<Vec<(Key, Value)>, Refusal>;

    /// Every element of a list root, live and hidden, in place order (a hidden element sits
    /// where an undel would show it). Dropped elements are not listed.
    fn places(&self, root: &str) -> Result<Vec<Key>, Refusal>;

    /// A key's left chain now: its left neighbours in place order,
    /// nearest first, hidden ones included, up to and including the nearest live one, at
    /// most 8. The applied stream reports it for every move as made.
    fn left_chain(&self, root: &str, key: &Key) -> Result<LeftChain, Refusal>;

    /// A list root's **shadowed** elements: for a key inserted concurrently more than once,
    /// every insert but the highest by `(lamport, agent)`, with its element ID, by key. Keyed
    /// reads and every listing (`list`, `hidden`, `places`, live indices) show only the highest
    /// (the others are hidden); this is the host audit's reader.
    fn shadowed(&self, root: &str) -> Result<Vec<(Key, EventId)>, Refusal>;

    /// A map root's entries, by key.
    fn map(&self, root: &str) -> Result<Vec<(String, Value)>, Refusal>;

    /// One map key's value (`None`: absent, or a nested root: see [`ReadStructured::map_roots`]).
    fn map_get(&self, root: &str, key: &str) -> Result<Option<Value>, Refusal>;

    /// The keys of a map root whose value is a live nested map, with each nested root's ID.
    /// [`ReadStructured::map`] lists the plain values only.
    fn map_roots(&self, root: &str) -> Result<Vec<(String, EventId)>, Refusal>;

    /// The entries of the nested map live at `key` (`None`: the key holds no nested root).
    fn nested_map(&self, root: &str, key: &str) -> Result<Option<Vec<(String, Value)>>, Refusal>;

    /// The write that holds a facet now, O(1). For a map root only
    /// [`Facet::Value`] exists. `None` only for a key this state doesn't know: every write
    /// on this engine has an identity, so a known facet always has a holder.
    fn winner(&self, root: &str, key: &str, facet: Facet) -> Result<Option<EventId>, Refusal>;

    /// [`ReadStructured::winner`] resolved through `restores_write`: the
    /// original write when the holder put one back.
    fn winner_resolved(
        &self,
        root: &str,
        key: &str,
        facet: Facet,
    ) -> Result<Option<EventId>, Refusal>;

    /// The undels of an element that cover at least one of its deletes.
    fn covering_undels(&self, root: &str, key: &Key) -> Result<Vec<EventId>, Refusal>;

    /// Every delete of an element, ascending by ID (each ID names its agent). A host computes a
    /// restore's covered set from it: the deletes in the op's base, plus its author's own
    /// earlier deletes **by ID, not by closure**, since a re-based own change has the frontier
    /// as parents and a closure through it would pull in another client's delete.
    fn deletes_of(&self, root: &str, key: &Key) -> Result<Vec<EventId>, Refusal>;
}

/// A native document: writes, admission, encoding, erasure, the stability frontier,
/// metering. `Send`, not `Sync`: one caller at a time, so an agent ID used through
/// [`Engine::edit_as`] never has two callers at once.
///
/// Sealed through [`ReadText`]: implemented only by this crate's types.
pub trait Engine: ReadText + Sized + Send {
    /// A frozen, cheap view: taken in O(roots), readable with no lock on the
    /// document, consistent with the version it was taken at. It borrows nothing from the
    /// document: it may outlive the lock, the document, and the session.
    type Snapshot: ReadText + Clone + Send + Sync + 'static;

    /// An admitted update ([`Engine::check_update`]); only this engine builds one.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    type Checked: Checked;

    /// An empty document on `schema`, in a new native store: required bit 3, and record 0 carrying
    /// [`Config::store_nonce`], the host's (`MPCE-E566` with no store secret; `MPCE-E582
    /// store_nonce_invalid` with no nonce, an all-zero one, or one equal to the first 16 bytes of
    /// the digest key or the store secret; nothing created). The engine checks only those;
    /// uniqueness per store is the host's duty.
    fn new(schema: Schema, config: Config) -> Result<Self, Refusal>;

    /// Load from the store's records: any cut the host hands over (a checkpoint plus the
    /// records after it, or any valid prefix). Every byte goes through the one
    /// door; a failure tells the host to quarantine.
    /// One failure doesn't: `MPCE-E1083`, a whole record over a limit this host set lower than the
    /// document needs. Nothing is damaged; open it with the limit named raised.
    ///
    /// An empty source loads as [`Engine::new`] makes a document: a native store,
    /// required bit 3 and the host's [`Config::store_nonce`] (`MPCE-E566` with no store secret,
    /// `MPCE-E582` as `new`); the host writes its [`Engine::header_record`] as record 0 before anything else.
    ///
    /// **A load is bounded per record by its ceiling; keep S advancing.** Decode limits and every
    /// admission check still refuse. A load's work is bounded record by record, and the part of it no
    /// sender paid for is S's lag, which only the host shortens (the host's duty: keep S advancing; the
    /// S-lag gauge shows the lag). There is no running budget across records any more.
    /// Only a record whose own walk passes its
    /// ceiling stops a load: its append allowance,
    /// `FLOOR + 16·len` walk units, or the host's raise (`Config::load_walk_per_record`), whichever is
    /// more: `MPCE-E572` at that record, in bounded time. The store's write check holds every record it
    /// writes to the same function, and a load floors each record at the S stamped in it, so an
    /// engine's own store loads under the default config; the host may load another with a raise.
    ///
    /// A load restores S from the latest S record its records hold, and floors each
    /// stamped log record at the S record it names; a store with no S record loads with S at its
    /// checkpoint's own tops, or none (see [`Engine::checkpoint`]). In single-replica mode (the
    /// default) S follows the head; otherwise the host moves S further only with
    /// `Engine::set_stable` (feature `unstable-multi-writer`).
    ///
    /// A store saved in single-replica form (its record 1 a checkpoint a single-replica cut wrote,
    /// graph section version 4) opens only in single-replica mode: with `single_replica` false it is
    /// refused at record 1 (`MPCE-E1040` `single_replica_store`, nothing opened).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "A store that keeps a history archive may end inside the purge records of a purge",
        doc = "whose last append didn't finish (record kind `0x09` with no last part). It loads as",
        doc = "if those parts were never written: [`LoadReport::records`] stops before them, and",
        doc = "the purge they were to name, if its change record is there, is applied and not",
        doc = "named. The host then, in this order: cuts its store back to `LoadReport::records`;",
        doc = "then names the purge (`HistoryArchive::start_rewrite_after`) and appends what that",
        doc = "returns. Before the cut, naming it, as every call that writes, is `MPCE-E1018`: the",
        doc = "host's store is longer than the document's."
    )]
    fn load(
        schema: Schema,
        config: Config,
        records: &dyn RecordSource,
    ) -> Result<(Self, LoadReport), LoadFailure>;

    /// What loading `records` would cost, estimated from their sizes alone (no decode): so a
    /// host can admit a load against its pooled budget, or unload first.
    fn estimate_load(records: &dyn RecordSource) -> LoadEstimate;

    /// How many element units `text` spans on this engine: **Unicode scalars** (one element
    /// and one seq per scalar).
    fn units_of(text: &str) -> u64;

    /// A frozen view of the current state. `MPCE-E962` past
    /// [`Config::max_snapshots`]. A snapshot is never revoked: once taken, every read on it
    /// succeeds until it is dropped.
    fn snapshot(&self) -> Result<Self::Snapshot, Refusal>;

    /// A writable replica of this document, at its current state or at an earlier version
    /// it holds, such as a branch. Shares
    /// unchanged chunks with this document as a snapshot does.
    ///
    /// `nonce` is the host's fresh nonce for the store the fork may become (the engine
    /// draws no randomness). A fork at an earlier version is a store of
    /// its own (its `checkpoint_header()` and `checkpoint()` are records 0 and 1), and its record
    /// 0 carries `nonce`; a fork at the current version (`None`, or `Some` of it) is a twin: it
    /// shares this document's store and records. A twin uses none; pass a fresh one anyway, since
    /// a host should never reuse a parent's nonce out of habit. Every fork checks it first: all
    /// zero, equal to the first 16 bytes of this document's digest key or
    /// store secret, or equal to this document's own nonce (its record 0's), is `MPCE-E582
    /// store_nonce_invalid`, nothing forked. Uniqueness among the host's other stores is the
    /// host's duty: a fresh nonce for each store it keeps.
    ///
    /// Pair a fork's checkpoint with `checkpoint_header()`, which is right in every state.
    /// `header_record()` pairs with `checkpoint()` only for a fork that has written nothing past
    /// its checkpoint (there the two headers are the same bytes); otherwise it is refused at
    /// record 1 (`MPCE-E1039`).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive a wrong pairing is `MPCE-E563` after a",
        doc = "change, not `MPCE-E1039`: the code a damaged store gives. Nothing is damaged there,",
        doc = "so don't quarantine the store: throw away the pair you made, and take a new",
        doc = "generation from the archiving cut ([`Engine::cut`])."
    )]
    /// **Single-replica mode** (`Config::single_replica`): a fork inherits the mode.
    /// A twin has S at its head. A fork at an earlier version in single-replica mode
    /// has S unset until its first commit or a load in the mode (it starts with no compacted prefix, so
    /// no S; its `checkpoint()` is still written in the mode's compacted form, with S at its head).
    /// A fork at an earlier version of a document holding compacted events is `MPCE-E262`
    /// (`HistoryCompacted`).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "**History archive** (an unstable build option, off by default): a fork at an",
        doc = "earlier version starts unarchived: its record 0 has no required bit 6 and its",
        doc = "config has `Config::with_history_archive` off, so its `checkpoint_header()` is",
        doc = "right as above. A twin shares the store and the option: on a store that keeps a",
        doc = "history archive, or with the option on, its `checkpoint_header()` is",
        doc = "`MPCE-E1049`, as this document's."
    )]
    fn fork(&self, at: Option<&Version>, nonce: StoreNonce) -> Result<Self, Refusal>;

    /// This fork, detached from the purge rule of the document it was forked from: a purge of
    /// the first document no longer reaches this one: relay it.
    ///
    /// Every live fork ([`Engine::fork`], at the current version or an earlier one) holds the
    /// document it was forked from, and each document that one still holds, as an open snapshot
    /// does: a purge there is `MPCE-E964` (`Refusal::SnapshotsLive`, its `forks` count) until the
    /// fork is dropped or passed through this call. So a forgotten fork is a refusal, never erased
    /// content left in memory.
    ///
    /// - A fork or a snapshot taken from this fork **before** this call still holds every
    ///   document this fork held, until it is dropped or detached itself.
    /// - Forks and snapshots taken from this fork **after** this call hold this fork only.
    /// - This fork's own snapshots and forks keep holding it: a purge of this fork is refused
    ///   while they live, as before.
    /// - The engine's own copies hold nothing: a cut in flight (`Engine::prepare_cut`'s job) never
    ///   holds a purge back.
    /// - Forks never count toward [`Config::max_snapshots`] or `Meter::snapshots`.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "- On a store that keeps a history archive (an unstable build option), a purge on",
        doc = "  either document refuses the other's cuts placed before it (`MPCE-E1081`): take a",
        doc = "  fresh cut."
    )]
    fn into_independent(self) -> Self;

    /// Apply `edits` as `agent`, as **one change** across all its roots:
    /// validated first (offsets, hunks, ops in order, the schema hook),
    /// then applied whole, or refused with nothing changed. Returns the change: its IDs, the
    /// update to relay, the record to store, what it did and its work units.
    ///
    /// **Hunks are taken literally, element by element.** A hunk that deletes text and
    /// inserts the same text is two element ops: the old elements are deleted and new ones,
    /// with new IDs and this change's authorship, are inserted. It is never collapsed into a
    /// no-op. Undo's token rewrite depends on this.
    ///
    /// records: the host's store as it stands; MPCE-E580 if it lacks the latest S record the engine returned (nothing taken).
    ///
    /// MPCE-E1018 `store_moved` next if another document changed the host's store since this one
    /// last read or wrote it (the crate docs' "Guarantees: one process per store"): records past this
    /// document's last one, or a last record whose seal (its MAC tag and checksum) isn't the one the
    /// document holds; a store behind the document is compared by its last record's checksum only,
    /// and a last record the store can't give by the length alone: the two stated weaker checks. A
    /// last record that fails its own checksum is `MPCE-E561`, one whose MAC fails `MPCE-E575`
    /// (`MPCE-E567` for a checkpoint record): a store fault is never named E1018.
    /// A whole last record that another document wrote under higher limits, over one in force here, is
    /// `MPCE-E1083`, as a load answers: reopen with the limit named raised.
    /// Nothing is taken
    /// and the edit stays the caller's: reload, then make it again.
    fn edit_as(
        &mut self,
        agent: AgentId,
        edits: &[Edit],
        opts: &EditOptions,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal>;

    /// [`Engine::edit_as`] for a host that doesn't read the hunks: the same change, record and state,
    /// with [`Change::applied`] empty (every other field is what `edit_as` gives). Additive; the
    /// default is `edit_as`, then `applied` cleared, so the contract is the same on
    /// every engine. A host may call it in release only and keep, in its debug builds, `edit_as` for their own
    /// cross-check of the hunks.
    fn edit_without_hunks(
        &mut self,
        agent: AgentId,
        edits: &[Edit],
        opts: &EditOptions,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        let mut change = self.edit_as(agent, edits, opts, records)?;
        change.applied.clear();
        Ok(change)
    }

    /// Decode and check an update without applying it: the one
    /// strict decoder, then parents, cycles, equivocation, overlaps, ownership under
    /// `admission`, provenance, the schema hook, and its work units. Nothing changes.
    ///
    /// `records` is the host's store (exactly the records this document took).
    /// It is read only when the update resends a change this replica holds whose keyed content
    /// digest is still owed: the digest is recomputed from that change's record, read through
    /// `records` and passing CRC-32C and the store's key check, and compared with the resend's
    /// (`MPCE-E176 equivocation` on a mismatch; above S only: a run's part below S is held
    /// whatever it says and leaves the update). A recompute goes on the token's units and charge,
    /// as a new change of that size, so it is metered only for a check that reaches
    /// `apply`: a refused check meters nothing; the host's sender policy answers those. An `apply` that
    /// finds a no-op keeps what its check computed, so a repeat of that resend reads nothing. A record the source can't give, or one failing its checks, is `MPCE-E561`; a
    /// source that doesn't hold exactly the records taken is `MPCE-E563`. Never a silent pass. The
    /// bytes read per check are capped against the update's own size: past that, `MPCE-E570
    /// resend_needs_settle`, for the host to handle: `settle_digests`, then check again. A change
    /// whose content was purged owes no digest: its resend is checked by structure alone.
    ///
    /// **The S record (stamped-log stores):** once the update decodes, and before any check
    /// against this document, `records` must hold the latest S record [`Engine::set_stable`]
    /// returned (a record at its index; O(1), its length only). Otherwise `MPCE-E580
    /// s_record_missing` naming that index, and nothing is admitted: append the S record
    /// set_stable returned, then retry. [`Engine::check_update_parts`] checks the same.
    ///
    /// The bytes of an update carry no checksum: whatever carries them here has to make sure they
    /// arrive undamaged.
    ///
    /// For a single update. Calling it on each part of a cut answer in turn is **not**
    /// cut-invariant: each part's work allowance is its own bytes', so an answer the receiver
    /// would admit uncut can be refused cut (`MPCE-E960`). A catch-up answer in several parts
    /// goes through [`Engine::check_update_parts`].
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn check_update(
        &self,
        update: Untrusted<'_>,
        admission: Admission,
        records: &dyn RecordSource,
    ) -> Result<Self::Checked, Refusal>;

    /// Decode and check one answer delivered as
    /// consecutive parts (`encode_diff_parts_from_vv`'s, all of them, in order), as the one
    /// update they were cut from: one token, applied whole by [`Engine::apply`] (one change,
    /// one record). **Cut-invariant:** for any answer whose record fits (`Limits::record_bytes` says
    /// what a record leaves free; past it `apply` refuses with `MPCE-E980`, nothing taken), the
    /// verdict and the resulting state are the uncut update's.
    /// **Cut by this number:** parts whose lengths come to at most `2 * record_bytes / 5 - 128` bytes
    /// make a record that always fits, so `apply` never refuses them for `record_bytes`.
    ///
    /// - One part: exactly [`Engine::check_update`], under this document's own limits.
    /// - Two parts or more, under relay or peer admission only (else `MPCE-E986`, so a client
    ///   can't split its way past `frame_bytes`): each part is decoded under this document's
    ///   limits (a refusal is `Refusal::PartDecode`, the door's code with the part's index);
    ///   the runs are merged by root name into one canonical body; that body is encoded and
    ///   decoded back under the request limits (this document's, with only the cut bounds
    ///   `frame_bytes`, `events_per_update` and `agents_per_relay` lifted to `record_bytes`),
    ///   so everything the decoder refuses across parts is refused with its own code; then it is
    ///   checked once, its work allowance the merged update's own canonical length.
    /// - `records` is the host's store, read exactly as by [`Engine::check_update`]: only for a
    ///   resend of a change whose digest is owed, capped against the merged
    ///   update's own size. In a stamped-log store it must hold the latest S record
    ///   [`Engine::set_stable`] returned, as for [`Engine::check_update`]: else `MPCE-E580`.
    /// - An empty slice: `MPCE-E986`. An answer past that is the host's to apply as
    ///   consecutive sub-requests, each cut at a part boundary, in order: the guarantee above
    ///   these sizes is liveness, not invariance.
    ///
    /// The default body takes one part through [`Engine::check_update`] and refuses more
    /// (`MPCE-E986`), so other implementors keep building.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn check_update_parts(
        &self,
        parts: &[Untrusted<'_>],
        admission: Admission,
        records: &dyn RecordSource,
    ) -> Result<Self::Checked, Refusal> {
        match parts {
            [one] => self.check_update(*one, admission, records),
            _ => Err(Refusal::RequestMalformed),
        }
    }

    /// Apply an admitted update, whole. Returns the merged events' own effects
    /// as an applied stream in apply order, never a diff of states.
    ///
    /// If the state moved since the check, the update is checked again here, with no store at hand.
    /// If it now resends a change whose digest is owed: `MPCE-E569 recheck_needs_check`, nothing
    /// changed. The host handles it: `check_update` again, which gives a no-op or `MPCE-E176`.
    ///
    /// records: the host's store as it stands; MPCE-E580 if it lacks the latest S record the engine returned (nothing taken).
    ///
    /// MPCE-E1018 `store_moved` next if another document changed the host's store since this one
    /// last read or wrote it (the crate docs' "Guarantees: one process per store"): records past this
    /// document's last one, or a last record whose seal (its MAC tag and checksum) isn't the one the
    /// document holds; a store behind the document is compared by its last record's checksum only,
    /// and a last record the store can't give by the length alone: the two stated weaker checks. A
    /// last record that fails its own checksum is `MPCE-E561`, one whose MAC fails `MPCE-E575`
    /// (`MPCE-E567` for a checkpoint record): a store fault is never named E1018.
    /// A whole last record that another document wrote under higher limits, over one in force here, is
    /// `MPCE-E1083`, as a load answers: reopen with the limit named raised.
    /// Nothing is taken
    /// and the edit stays the caller's: reload, then make it again.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn apply(
        &mut self,
        update: Self::Checked,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal>;

    /// [`Engine::apply`] for a host that doesn't read the hunks: the same admission, the same record
    /// and the same state, with [`Change::applied`] empty (every other field is what `apply` gives).
    /// For a relay, a catch-up, a replica, any path whose caller keeps only the record: a live
    /// session that shows the change calls `apply`. Additive; the default is
    /// `apply`, then `applied` cleared, so the contract is the same on every engine.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn apply_without_hunks(
        &mut self,
        update: Self::Checked,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        let mut change = self.apply(update, records)?;
        change.applied.clear();
        Ok(change)
    }

    /// The whole state as one canonical update (for a joiner, an export). Over
    /// `Limits::frame_bytes`: `MPCE-E982` (use [`Engine::encode_state_parts_from`]).
    fn encode_state(&self) -> Result<Canonical, Refusal>;

    /// This state's version vector in one frame (wire frame kind 2), canonical. Fallible:
    /// a vector over `Limits::vv_part_limit` (64 KiB at valid limits, about
    /// 10^4 authors and up) is `MPCE-E983`, never a smaller or empty vector; send
    /// [`Engine::encode_version_vector_parts`] instead.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_version_vector(&self) -> Result<Canonical, Refusal>;

    /// This state's version vector as consecutive
    /// "vv range" parts (wire frame kind 4) covering the agent ID space from agent 1, each at most
    /// `Limits::vv_part_limit` bytes (exactly `FLOOR.vv_part_bytes` at valid limits, so every
    /// valid host takes every part), each carrying this host's limits hint (`LimitsHint::of`
    /// its `frame_bytes`, `events_per_update`, `agents_per_relay`) so the responder cuts its
    /// diff for this host. What a peer sends to ask for a diff
    /// ([`Engine::encode_diff_parts_from_vv`]). Any number of authors; never refused at limits
    /// at least `Limits::FLOOR` (only when one entry can't fit a part, far below it).
    ///
    /// The default body refuses (`MPCE-E983`), so other implementors keep building.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_version_vector_parts(&self) -> Result<Vec<Canonical>, Refusal> {
        Err(Refusal::VvTooLarge { entries: 0 })
    }

    /// What a peer lacks, given its encoded version vector: a kind-2 vector, or one kind-4
    /// part covering the whole ID space. The vector frame is decoded under this host's
    /// `Limits::vv_part_limit` (over it: `MPCE-E984`), its entries bounded by its bytes only.
    /// Costs O(entries + this document's agents + runs sent) per request: the walk is a merge of
    /// the peer's entries with every agent of this document's life (O(A_own)); that is inherent
    /// to a whole-space vector. Over `frame_bytes`: `MPCE-E982`.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff(&self, remote: Untrusted<'_>) -> Result<Canonical, Refusal>;

    /// The events past `since` (a version this replica has held), as one update.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_since(&self, since: &Version) -> Result<Canonical, Refusal>;

    /// [`Engine::encode_state`], reading the changes from the host's store
    /// (`records`, which must hold exactly the records this document took) rather than from
    /// memory. The forms without `_from` work only while the history is resident and refuse
    /// with `MPCE-E263` once it isn't (after a load, or after the host evicted it); they never
    /// encode a partial state. Hosts use these forms.
    fn encode_state_from(&self, records: &dyn RecordSource) -> Result<Canonical, Refusal>;

    /// [`Engine::encode_diff`] reading the changes from `records`. Over
    /// `frame_bytes`: `MPCE-E982` (use [`Engine::encode_diff_parts_from`]).
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff_from(
        &self,
        remote: Untrusted<'_>,
        records: &dyn RecordSource,
    ) -> Result<Canonical, Refusal>;

    /// [`Engine::encode_since`] reading the changes from `records`.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_since_from(
        &self,
        since: &Version,
        records: &dyn RecordSource,
    ) -> Result<Canonical, Refusal>;

    /// [`Engine::encode_state_from`] as consecutive updates, each
    /// within the decoder's bounds, for a state that doesn't fit one update (a document past
    /// `Limits::events_per_update` changes, or past `Limits::frame_bytes`).
    ///
    /// - **Order:** part k's parents are in parts before it or in what the receiver holds
    ///   (record order is a causal order), so the receiver checks each part
    ///   (with `unstable-multi-writer`, `Admission::relay()`) and applies the parts in order. A part that fails leaves the
    ///   receiver at the valid prefix the earlier parts gave, never a partial change.
    /// - When everything fits one update the result is exactly one part, the single form's
    ///   bytes (an empty document: one empty update).
    /// - Refusals as the single form's (`MPCE-E262` before a cut, `E563` for a store that
    ///   isn't the document's, `E561`), plus a decoder refusal if a single change can't fit
    ///   an update under these limits (only after the limits shrank: each change was encoded
    ///   under them when it was made). The single form stays and keeps refusing what doesn't
    ///   fit one update.
    ///
    /// The default body is the single form as one part, so other implementors keep building.
    fn encode_state_parts_from(
        &self,
        records: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.encode_state_from(records).map(|c| vec![c])
    }

    /// [`Engine::encode_diff_from`] as consecutive updates, each
    /// within the decoder's bounds: what a peer at `remote` lacks, cut as
    /// [`Engine::encode_state_parts_from`] cuts the state (same order, same rules). `remote` is
    /// a kind-2 vector (the parts cut under this host's limits) or one kind-4 part covering the
    /// whole space (cut under its hint, as [`Engine::encode_diff_parts_from_vv`]).
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff_parts_from(
        &self,
        remote: Untrusted<'_>,
        records: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.encode_diff_from(remote, records).map(|c| vec![c])
    }

    /// What a peer lacks, given its version vector as
    /// the kind-4 parts of [`Engine::encode_version_vector_parts`] (all of them, in order), cut
    /// as [`Engine::encode_diff_parts_from`] cuts, under the peer's limits hint: field by field
    /// (`frame_bytes`, `events_per_update`, `agents_per_relay`) the smaller of this host's and
    /// the hint's, the hint first raised to `Limits::FLOOR`. So every part decodes at the peer,
    /// and an untrusted hint can make the cut no finer than a cut at the floor.
    ///
    /// - Each part is decoded under this host's `Limits::vv_part_limit`, its entries bounded by
    ///   its bytes only; a part over it, or a hint over its fixed three varints, is `MPCE-E984`
    ///   (`VvRefused`, naming the part). Parts that don't cover the ID space from agent 1 in
    ///   order, or whose hints differ, are `MPCE-E163`.
    /// - Cost: per part, O(its entries + this document's agents in its range) (a range query
    ///   and a merge); O(entries + A_own) for the whole cover, plus the runs sent.
    /// - Refusals otherwise as [`Engine::encode_diff_parts_from`]'s.
    ///
    /// The default body takes a single part as [`Engine::encode_diff_parts_from`] and refuses
    /// more (`MPCE-E984`), so other implementors keep building.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff_parts_from_vv(
        &self,
        vv_parts: &[Untrusted<'_>],
        records: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        match vv_parts {
            [one] => self.encode_diff_parts_from(*one, records),
            _ => Err(Refusal::VvRefused { part: 1 }),
        }
    }

    /// Record 0, the store header, as this document has it: what the host
    /// writes first for a NEW store only, and again after a restamp (`Config::with_epoch`).
    /// Pair [`Engine::checkpoint`] and [`Engine::checkpoint_parts`] with
    /// [`Engine::checkpoint_header`] instead, which is right in every state. `header_record()`
    /// pairs with `checkpoint()` only for a fork that has written nothing past its checkpoint
    /// (there the two headers are the same bytes); otherwise it is refused at record 1
    /// (`MPCE-E1039`). A host that builds a store from a checkpoint writes
    /// [`Engine::checkpoint_header`] as its record 0 (or takes the whole store from
    /// [`Engine::checkpoint_cut`] or [`Engine::cut`]).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive a wrong pairing is `MPCE-E563` after a",
        doc = "change, not `MPCE-E1039`: the code a damaged store gives. Nothing is damaged there,",
        doc = "so don't quarantine the store: throw away the pair you made, and take a new",
        doc = "generation from the archiving cut ([`Engine::cut`])."
    )]
    fn header_record(&self) -> Result<Canonical, Refusal>;

    /// Record 0 of a store built from this document's checkpoint,
    /// the header [`Engine::checkpoint`] and
    /// [`Engine::checkpoint_parts`] are sealed over: this store's header with the cut generation's
    /// tag (store header extension 1) for the checkpoint's position. Write it, then the
    /// checkpoint's records: pair them with it, which is right in every state.
    /// [`Engine::header_record`] pairs with `checkpoint()` only for a fork that has written nothing
    /// past its checkpoint (there the two headers are the same bytes); otherwise it is refused at
    /// record 1 (`MPCE-E1039`). A record this store sealed never verifies in that store (its chain
    /// starts from another record 0), so no old record can be replayed into it. `MPCE-E566` with no
    /// store secret. Required, with no default: the tag is keyed by the store's MAC key.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive a wrong pairing is `MPCE-E563` after a",
        doc = "change, not `MPCE-E1039`: the code a damaged store gives. Nothing is damaged there,",
        doc = "so don't quarantine the store: throw away the pair you made, and take a new",
        doc = "generation from the archiving cut ([`Engine::cut`])."
    )]
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "The header makes a store generation, so (with the unstable history archive",
        doc = "option) on a store that keeps a history archive, or a document with",
        doc = "`Config::with_history_archive(true)` (a twin's too: it shares both), it is",
        doc = "refused before anything is made (`MPCE-E1049`): on a store that keeps a history",
        doc = "archive, a new generation comes only from the archiving cut ([`Engine::cut`],",
        doc = "[`Engine::adopt_cut`], then the archive's writer). A fork at an earlier version",
        doc = "starts with the option off and no bit 6, so its own record 0 is made as above."
    )]
    fn checkpoint_header(&self) -> Result<Canonical, Refusal>;

    /// The document's whole record sequence, re-encoded: for a format upgrade, a restamp
    /// (`Config::with_epoch` on a restore), or when the host chooses to compact (when, and where
    /// to cut, are the host's: O1).
    ///
    /// `records` is the host's store. The engine keeps an index of its
    /// records, never their content, so it reads each back through `records` (the record it
    /// took, or `MPCE-E561`/`E563`) and re-encodes it; record 0 is its own header.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive this can also refuse with `MPCE-E1010`: a",
        doc = "checkpoint it seals again (after a restamp, or with a purge in progress) has no",
        doc = "room for its later purges under `Limits::record_bytes`. Nothing changed. Open the",
        doc = "document again with the limit raised to at least the size named, keep it raised,",
        doc = "and call this again."
    )]
    fn encode_records(&self, records: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal>;

    /// Not a store generation: the record this returns is record 1 alone, without the store's S record, so a store built from `[checkpoint_header(), checkpoint]` reloads with S at the checkpoint's own tops, not the host's S. To persist or ship a store, use `Engine::cut` or `Engine::checkpoint_cut`.
    ///
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "With the unstable history archive option: answered, since it makes no",
        doc = "generation; on a store that keeps a history archive, a new generation comes only",
        doc = "from the archiving cut (its `checkpoint_header()` is `MPCE-E1049`). One state is",
        doc = "held to a cut's limit: right after that cut, with nothing written past record 1",
        doc = "(no change, no S record), what this returns is the store's own record 1, and with",
        doc = "[`Engine::header_record`] it opens as a store that keeps the archive. So there it",
        doc = "needs the room its later purges may take, as a cut does: `MPCE-E1010` names the",
        doc = "size with it. That cut had the room, so only a lower `Limits::record_bytes`, or a",
        doc = "later epoch whose number takes a byte more, brings the refusal.",
        doc = ""
    )]
    /// Sealed over [`Engine::checkpoint_header`]: pair it with that record 0, which is right in
    /// every state. [`Engine::header_record`] pairs with `checkpoint()` only for a fork that has
    /// written nothing past its checkpoint (there the two headers are the same bytes); otherwise
    /// it is refused at record 1 (`MPCE-E1039`).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive a wrong pairing is `MPCE-E563` after a",
        doc = "change, not `MPCE-E1039`: the code a damaged store gives. Nothing is damaged there,",
        doc = "so don't quarantine the store: throw away the pair you made, and take a new",
        doc = "generation from the archiving cut ([`Engine::cut`])."
    )]
    /// A checkpoint record, neutral content plus the reference part, sealed
    /// with its store's MAC. `MPCE-E566` with no store secret configured
    /// (`Config::with_store_secret`).
    ///
    /// Every change listed carries its keyed content digest (or none once
    /// purged), so the owed ones are computed here from `records`, checked, refused and metered as
    /// `check_update` (with `unstable-multi-writer`) does it. A host that called `settle_digests` since its last write pays nothing
    /// extra here.
    ///
    /// A refused call changes no document or store state; the upkeep meter still counts the work it did before refusing.
    fn checkpoint(&self, records: &dyn RecordSource) -> Result<Canonical, Refusal>;

    /// Compute and keep every owed content digest from `records` (the early
    /// settle). Optional: `checkpoint` (and with `unstable-multi-writer`, `check_update`) settles what it needs
    /// itself, but that work is transient and repeats. A host calls this in its write-back, after it
    /// has stored the change's record, in small amounts, so that no large settle is ever owed, or after `MPCE-E570`. Returns the changes settled and the work units spent,
    /// metered as new changes on `Meter::maintenance_units`, the replica's upkeep. Errors
    /// as `check_update`'s (with `unstable-multi-writer`); on an error nothing is kept.
    ///
    /// **The host's duty:** a record stays readable through `records` until `settle_digests` returned
    /// `Ok` after that record was stored, or an adopted cut covers it. The engine can't see a record
    /// go. A host that skips this gets `MPCE-E561` or `MPCE-E563` from a later call that needs the
    /// digest, the same codes as a damaged store, and settling can't clear it: this call needs the
    /// lost record too. The host puts the record back, or loads the document from a store that holds
    /// it. Record 0, the header, stays readable until nothing is owed, since every recompute reads it
    /// for the key check; a later change owes again, so a host that goes on writing keeps it.
    fn settle_digests(&mut self, records: &dyn RecordSource) -> Result<Settled, Refusal>;

    /// The log records past the last position every digest is known settled
    /// through: what a host checks before it releases a record (`settle_digests`' duty). Zero means
    /// no digest is owed, so a record may be released. Non-zero can overstate, since a digest can be
    /// settled without this moving; `settle_digests` clears it. O(log records), with no record read
    /// and no change walked, so a host calls it before a release and in a periodic meter, not per
    /// edit.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn unsettled_records(&self) -> u64;

    /// The runs in the log records `unsettled_records` counts: what a host caps its
    /// settle cadence with, since a settle's cost follows runs and a merged record holds many. O(1), from
    /// a counter, so it can be read per edit. It can overstate, as `unsettled_records` can, since a digest
    /// can be settled without this moving. Zero exactly when `unsettled_records` is zero. `settle_digests`
    /// clears it.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn unsettled_runs(&self) -> u64;

    /// Every record of the checkpoint, record 1 then its parts, cut canonically at
    /// `Limits::checkpoint_part_bytes` (the size is stored in record 1). One record when it fits
    /// one (then exactly [`Engine::checkpoint`]).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "With the unstable history archive option: refused only where [`Engine::checkpoint`]",
        doc = "is, for a store's own record 1 without the room for its purges (`MPCE-E1010`:",
        doc = "right after an archiving cut, with nothing written past record 1);",
        doc = "on a store that keeps a history archive, a new generation comes only from the",
        doc = "archiving cut (its `checkpoint_header()` is `MPCE-E1049`)."
    )]
    fn checkpoint_parts(&self, records: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal> {
        self.checkpoint(records).map(|c| vec![c])
    }

    /// The **complete new store** of a compaction cut: its header record (this
    /// store's, with required bit 5, structured roots, set when the cut holds list or map
    /// sections; a structured store has it from creation), record 1 and its parts, in order;
    /// always the engine's greedy split. In a
    /// stamped-log store whose S has moved, then its latest S record, sealed for its index there
    /// (the same records [`Engine::cut`] writes), so a reload of the new
    /// store holds S's record and setting S again writes none. The store moves to it as ONE
    /// atomic step, by the host steps of [`Engine::adopt_cut`]'s flow (steps 4 and 5: a new name,
    /// fsync the file, rename it over the store, fsync the directory, a leftover removed at
    /// startup; up to about twice the store's size on disk meanwhile). A torn
    /// new store is discarded: a prefix that ends inside a checkpoint loads as `MPCE-E565`.
    /// [`Engine::header_record`] stays this store's, independent of content. The default body is
    /// [`Engine::checkpoint_header`] then [`Engine::checkpoint_parts`].
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "The new store holds no change below its base and no segment is handed back, so",
        doc = "(with the unstable history archive option) a store that keeps a history archive,",
        doc = "or a document with `Config::with_history_archive(true)`, refuses it before",
        doc = "anything is made (`MPCE-E1049`): its history is cut by the archiving cut",
        doc = "([`Engine::cut`], [`Engine::adopt_cut`], then the archive's writer)."
    )]
    fn checkpoint_cut(&self, records: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal> {
        let mut out = vec![self.checkpoint_header()?];
        out.extend(self.checkpoint_parts(records)?);
        Ok(out)
    }

    /// This document's cut: the complete new store's first records (header,
    /// checkpoint, and in a stamped-log store whose S has moved, its latest S record, sealed for its
    /// index after the checkpoint's records), sealed, and what [`Engine::adopt_cut`] needs. `&self` and O(document): call
    /// it on a `fork(None)` on another thread, never on the edit path, before anything is written
    /// on that fork. `MPCE-E566` with no store secret.
    ///
    /// `records` is the old generation's first N, this fork's own records, held stable through the
    /// cut (the host may append after them meanwhile; they aren't read). The owed digests come from
    /// them.
    fn cut(&self, records: &dyn RecordSource) -> Result<Cut, Refusal>;

    /// The Swap's Stage A: under the document's lock, in O(1), an
    /// owned, `Send` [`CutJob`]: a copy-on-write copy of this document at its position, sharing
    /// its persistent state, and the store's record count. Typing goes on on this document; the
    /// host runs [`CutJob::build`] off the edit path with a [`crate::history::CutCancel`].
    /// Doesn't read the store.
    ///
    /// Refuses, in this order, nothing made: `MPCE-E990` (the document is unusable), `MPCE-E584`
    /// (a store switch is still open: switch it first), `MPCE-E1013` (single-replica mode, S not
    /// at the head) and `MPCE-E566` (no store secret). A multi-writer document is cut too: the
    /// build compacts its copy to the current S (the target-S compaction).
    fn prepare_cut(&self) -> Result<CutJob, Refusal>;

    /// Make this document's store the cut's: the records up to the cut's
    /// position are gone from its index and the history base moves there, with no reload: text,
    /// graph (but for the digests the fork still owed, kept from the `Cut`: O(what it owed)), S and
    /// snapshots are untouched. As after a load, the history isn't resident (a resident op log is
    /// dropped here, once: O(its changes)).
    ///
    /// **The re-seal.** Each record of a stamped-log store carries a MAC
    /// bound to its index and its store's record 0, so the records this document took since the
    /// fork can't be copied into the new generation as they are. `old_generation` is the host's
    /// store as it stands: each of those records is read back from it, its MAC verified under the
    /// OLD chain at its OLD index, and only then sealed again for its new index under the new
    /// generation's chain. They come back in [`CutAdopted::resealed`] (`#[must_use]`).
    ///
    /// **The host's flow:**
    /// 1. On the edit path: `let fork = doc.fork(None, nonce)?`.
    /// 2. Off it, on another thread: `let cut = fork.cut(&old_generation)?`. It allocates and frees O(document);
    ///    on the edit thread, an allocator's backlog from those frees can fall on the next edit.
    /// 3. On the edit path: `let adopted = doc.adopt_cut(&mut cut, &old_generation)?`.
    /// 4. Write the new generation: [`Cut::records`], then `adopted.resealed`, in order, then every
    ///    record the document takes from here on (they are the new generation's, sealed for its
    ///    indices: never append them to the old one). The store moves from the old generation to
    ///    the new one as ONE atomic step: after a crash it is one of them, whole. A host on files
    ///    MUST write the new generation under a NEW name (never over the store, never into a
    ///    leftover one) and fsync that file.
    /// 5. Only then switch generations. A host on files MUST rename the new file over the store,
    ///    then fsync the directory: the switch is durable only once that fsync returns. At startup,
    ///    before it opens the store, it MUST remove any leftover new generation (a crash before
    ///    the rename leaves one; it is never the store). A host on a transactional database may
    ///    instead write the new generation and drop the old one inside one transaction. Either
    ///    way the host needs up to about twice the store's size on disk while the new generation
    ///    is written. A crash before the rename leaves the old generation intact, and it loads to
    ///    the document as it was before step 3; a crash after it, before the directory's fsync,
    ///    leaves either generation whole: a record taken after step 3 is durable only once the
    ///    switch is. If the host can't finish step 4 (an I/O error), the document's index is
    ///    already the new generation's: drop the document and load the old generation. What a
    ///    host that skips one of these steps gets after a crash: a store that may refuse to open,
    ///    or open without records it took as durable.
    /// 6. Off the edit path, on a refusal too: drop the fork and the `Cut`. Holding the fork until
    ///    step 3 returns keeps the old index's free off the edit path, and the `Cut` holds the sealed
    ///    records, the expensive free; a fork kept longer only costs memory.
    ///
    /// It returns `CutAdopted { .., switch }`. **The window.** Records taken after `adopt_cut` and
    /// before the directory fsync of the cut's rename are lost by a crash. So from `adopt_cut`'s
    /// return until the host releases `switch` with [`Engine::generation_switched`] (after that
    /// fsync), this document refuses head-changing calls with `MPCE-E584`, a second `adopt_cut`
    /// included. A cut taken before a purge and adopted in the purge's window is `MPCE-E568`
    /// (true after the switch too).
    ///
    /// After a successful adopt the `Cut` is spent, good only for dropping: adopting it again is
    /// `MPCE-E188`. On a refusal nothing is taken from it.
    ///
    /// Whole or nothing. Refusals, with nothing changed and nothing adopted:
    /// - `MPCE-E188 wrong_replica`: `cut` wasn't built by an unchanged `fork(None)` of this
    ///   replica since its last adopted cut.
    /// - `MPCE-E568 cut_purge_pending`: a purge since `cut.at()`, or one whose rewrite isn't
    ///   finished. Next step: finish the rewrite, then cut again from a new fork.
    /// - `MPCE-E575 record_mac`: a record past the cut whose MAC doesn't verify under the old
    ///   chain at its index in `old_generation` (the host's store changed it); it names that record.
    /// - `MPCE-E577 record_kind_mismatch`: such a record of a kind the header's bits don't allow.
    /// - `MPCE-E561`: `old_generation` can't give such a record, or the door refuses it.
    /// - `MPCE-E563 load_check`: `old_generation` isn't this document's store (its length), or
    ///   such a record isn't the one this document took (its checksum or kind).
    /// - `MPCE-E581 checkpoint_drops_s_record`: such a record names an S record the cut doesn't
    ///   keep (neither the fork's latest, which the cut copies, nor one past the cut); it names that
    ///   record. An engine bug: report it.
    ///
    /// Adopt idle (nothing written since
    /// the fork) to stay off the load cost: an idle adopt installs the cut's own load, which the cut
    /// made off the edit path, in O(agents + roots).
    ///
    /// Cost: O(records since the fork): each is read, decoded, verified and sealed again (about
    /// four HMACs and a re-encoding each, plus one HMAC per record of the cut's own to start the new
    /// chain). Nothing before the cut is read. Plus freeing the old index if no fork holds it. The `Cut`'s records
    /// aren't freed here.
    ///
    /// MPCE-E580 first if `old_generation` lacks the latest S record the engine returned (nothing taken).
    ///
    /// MPCE-E1018 `store_moved` next if another document changed the host's store since this one
    /// last read or wrote it (the crate docs' "Guarantees: one process per store"): records past this
    /// document's last one, or a last record whose seal (its MAC tag and checksum) isn't the one the
    /// document holds; a store behind the document is compared by its last record's checksum only,
    /// and a last record the store can't give by the length alone: the two stated weaker checks. A
    /// last record that fails its own checksum is `MPCE-E561`, one whose MAC fails `MPCE-E575`
    /// (`MPCE-E567` for a checkpoint record): a store fault is never named E1018.
    /// A whole last record that another document wrote under higher limits, over one in force here, is
    /// `MPCE-E1083`, as a load answers: reopen with the limit named raised.
    /// Nothing is taken
    /// and the edit stays the caller's: reload, then make it again.
    fn adopt_cut(
        &mut self,
        cut: &mut Cut,
        old_generation: &dyn RecordSource,
    ) -> Result<CutAdopted, Refusal>;

    /// The Swap's Stage C, under the document's lock: installs a
    /// read-back-verified [`BuiltCut`] as this document's new generation. `old_generation` is
    /// the host's store as it stands. The old generation's records typed since the build's last
    /// catch-up ([`BuiltCut::covered_old_records`]) are re-sealed into
    /// [`CutStaged::delta_records`], which the host writes at `gen + 1` in the switch's
    /// transaction and replayed onto a copy of the build's document, which replaces the live graph
    /// and text roots (never a load of the new generation under the lock); the
    /// replaced state moves into `built`, for the host to drop off the edit path; and the switch
    /// window opens (`MPCE-E584` until [`Engine::generation_switched`]).
    ///
    /// Refuses, in this order, nothing taken from `built`: `MPCE-E990`, `MPCE-E1013`,
    /// `MPCE-E580`, `MPCE-E1018` (as [`Engine::adopt_cut`]), `MPCE-E188` (another generation's
    /// build, or one already staged), `MPCE-E568` (a purge since the build), `MPCE-E584` (a
    /// switch open), `MPCE-E563` (a catch-up record isn't the one the host's store took),
    /// `MPCE-E1085` (more than [`crate::history::SMALL_DELTA_THRESHOLD`] records since the last
    /// catch-up: run another), `MPCE-E1086` (records to apply and more than
    /// [`crate::history::SWAP_STAGE_C_MAX_ABOVE_S`] changes above S: counted on
    /// `Meter::cut_swap_deferrals`), the delta's re-seal and replay refusals (`MPCE-E1084` for a
    /// replay refusal, or for a caught-up document with S behind its head: a fault), then the
    /// re-seal's refusals as [`Engine::adopt_cut`]'s.
    fn stage_cut(
        &mut self,
        built: &mut BuiltCut,
        old_generation: &dyn RecordSource,
    ) -> Result<CutStaged, Refusal>;

    /// Purge: an attributed change
    /// by `by` that deletes what is live of `spans` and erases their content everywhere this
    /// engine keeps or sends it. The host authorises it.
    ///
    /// - **Any number of pieces:** `spans` may name any number of pieces. Runs that overlap or
    ///   continue each other are joined first; what is left is one change while one record holds it
    ///   (`Limits::record_bytes`), and several, each valid alone, only past that. All of them are
    ///   planned and checked before the first is taken.
    /// - **The one size limit:** a purge whose rewrite of the checkpoint (record 1, where all text
    ///   lives until the store format splits text into parts) would be over `record_bytes` is
    ///   refused before anything is taken, `MPCE-E980` bound `checkpoint`. With
    ///   `unstable-multi-writer` (an unstable feature, off by default), a replica near that bound
    ///   keeps the purged text in its stored checkpoint until that format: its owed rewrite
    ///   ([`Engine::rewrite_after`]) is refused `MPCE-E980` bound `checkpoint`, remedy
    ///   `Remedy::NotKnownHere`. That state is visible to its host, never silent: the refusal,
    ///   asked again, says the same.
    /// - **Several roots, one action:** each span carries its root; the purge is **one change
    ///   and one record** (see above), with a purge event (one seq) per root, and per 65,536 runs of
    ///   it (`Limits::events_per_update` at its floor), roots in byte order. It
    ///   advances the head as a write across the same roots does.
    /// - **All or nothing:** every root is checked first; any refusal refuses the whole call,
    ///   nothing written, no seq consumed, the replica unchanged.
    /// - **`records` is the host's store**, holding exactly the records this document took:
    ///   the records to rewrite are read back through it (`MPCE-E561` if it can't give one or
    ///   the door refuses it, `MPCE-E563` if it gives another record).
    /// - **Returns** a `Purged`: `changes()`, all of which the host stores and sends, in order, then
    ///   `rewrite` and `switch`. The first change's `record` is the purge's record
    ///   (index n = `records.len()`); `rewrite` is every earlier record that held erased content,
    ///   with its new bytes, in index order, then the compaction marker after the last change's
    ///   record, at n + 1 for one change (no position, no
    ///   seq, never a change); in a stamped-log store a sealed one, listing each rewritten
    ///   record's new MAC tag, and several consecutive markers when one would pass the record
    ///   limit. `switch` is the purge's switch token.
    /// - **The host stores all records of the result, or none:** a marker that is missing at the
    ///   very end cannot be told from a purge that needed one fewer.
    /// - **The new generation, then the switch.** The host writes the purge as a new generation G'
    ///   of its store, never over the old one G: [`Engine::purge_generation`] builds G' record by
    ///   record (each record G' copies is read back through the door, so a damaged record of G is
    ///   refused before anything is written). A host on files writes G' under a new name, fsyncs
    ///   that file, renames it over the store, then fsyncs the directory; at startup it removes
    ///   any leftover new store. A host on a transactional database writes the same records in one
    ///   transaction. Up to about twice the store's size is on disk meanwhile.
    /// - **The window.** From the purge's return until the host releases its token with
    ///   [`Engine::generation_switched`], this document refuses every head-changing call (edits,
    ///   `apply`, `set_stable`, `purge`, `rewrite_after`, `adopt_cut`) with `MPCE-E584` and takes
    ///   nothing, so nothing is accepted that a crash before the switch would lose. Reads,
    ///   `check_update`, forks, cuts, encodes and checkpoints stay open. Release the token only
    ///   after the switch is durable (the directory fsync, or the transaction's commit). A refusal
    ///   that stays true after the switch is given first: `adopt_cut` of a cut taken before the
    ///   purge is `MPCE-E568`, not `MPCE-E584`.
    /// - From the purge's return, calls that take the store's records expect G'. Given G, which
    ///   lacks the purge's record, they are refused `MPCE-E1018`. [`Engine::purge_generation`] is
    ///   the one call that reads G.
    /// - **If the switch fails** (the write, the rename or a fsync fails): drop this document and
    ///   load it again from the store, which is G (the purge never happened); run the purge again.
    ///   Until it is dropped, the document keeps refusing head-changing calls with `MPCE-E584`.
    ///   The person's erasure is not done until a purge's switch is.
    /// - **A host that writes a purge over its store in place** instead, outside one transaction,
    ///   is out of contract. What it gets after a crash part-way through writing a purge: the
    ///   store may load to the state after the purge, or before it (the purge undone), or load
    ///   with the content erased and no purge in its history, with no refusal; or be refused
    ///   (`MPCE-E575`, `MPCE-E561`, `MPCE-E562` at a rewrite written by truncating and rewriting,
    ///   then cut off, or `MPCE-E563` at the purge's record), with no recovery through this API:
    ///   open the copy of the store from before the purge and run the purge again.
    /// - **Refused while read snapshots of this instance, or forks of it, are live**
    ///   (`MPCE-E964`, `Refusal::SnapshotsLive { live, forks, .. }`): a snapshot or a fork would
    ///   still hold the erased content in memory. `live` counts this instance's snapshots;
    ///   `forks` its attached forks, with the snapshots and forks taken from them before they
    ///   were detached.
    ///   The host drops the snapshots, drops or detaches the forks ([`Engine::into_independent`])
    ///   and retries; snapshots are never revoked mid-read. A detached fork and other instances
    ///   don't block: they receive the purge as a relayed change. A relayed purge applied on an
    ///   instance with live snapshots or attached forks is refused the same way, with nothing
    ///   applied: the relay keeps the update and applies it again once they are released.
    /// - Also `MPCE-E660`, `E661`, `E191`, `E192`, `E179`, `E990`.
    ///
    /// The store module implements all of this (`kessel-crdt::store`, `Store::purge`); the
    /// `Engine` implementation calls it.
    ///
    /// MPCE-E580 first if `records` lacks the latest S record the engine returned (nothing taken).
    ///
    /// MPCE-E1018 `store_moved` next if another document changed the host's store since this one
    /// last read or wrote it (the crate docs' "Guarantees: one process per store"): records past this
    /// document's last one, or a last record whose seal (its MAC tag and checksum) isn't the one the
    /// document holds; a store behind the document is compared by its last record's checksum only,
    /// and a last record the store can't give by the length alone: the two stated weaker checks. A
    /// last record that fails its own checksum is `MPCE-E561`, one whose MAC fails `MPCE-E575`
    /// (`MPCE-E567` for a checkpoint record): a store fault is never named E1018.
    /// A whole last record that another document wrote under higher limits, over one in force here, is
    /// `MPCE-E1083`, as a load answers: reopen with the limit named raised.
    /// Nothing is taken
    /// and the edit stays the caller's: reload, then make it again.
    fn purge(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        records: &dyn RecordSource,
    ) -> Result<Purged, Refusal>;

    /// **Interface r1.6 (a).** After an `Engine::apply` whose change held a purge (a relayed
    /// one), `Rewritten { rewrite, switch }`: `rewrite` is the records the host must rewrite:
    /// every earlier record that held the purged content, read back through `records` (which
    /// must already hold the applied change's record) and re-encoded with that content erased,
    /// in index order, then a compaction marker naming them (an append; no position, no seq,
    /// never a change). The host writes the applied record, then the new generation
    /// [`Engine::rewrite_generation`] builds (the store with each listed record replaced, then
    /// the markers), and switches it in as [`Engine::purge`] says; then it releases `switch` with
    /// [`Engine::generation_switched`]. Until then this document refuses head-changing calls
    /// (`MPCE-E584`). An empty rewrite (nothing pending) opens no window: its token releases at
    /// once, so a host may always release.
    ///
    /// The purged content leaves memory when the change is applied; this call only rewrites the bytes. It
    /// refuses with `MPCE-E561` (a record the source can't give, or the door refuses) or
    /// `MPCE-E563` (another record at that index, or a source that doesn't hold exactly the
    /// records taken), or `MPCE-E980` bound `checkpoint` where its rewrite of this replica's
    /// checkpoint (record 1) would be over `record_bytes`, remedy `Remedy::NotKnownHere` (nothing
    /// erased, no route named: a cut can't be adopted while the rewrite is pending, `MPCE-E568`);
    /// the rewrite stays pending. Until the store format splits text into parts, a replica near
    /// that bound keeps the purged text in its stored checkpoint, and that state is visible to
    /// its host, never silent: the refusal, asked again, says the same. **On a refusal the host discards this
    /// replica and reloads it from the purged primary's records**, which load to the same
    /// state with the content absent.
    ///
    /// MPCE-E580 first if `records` lacks the latest S record the engine returned (nothing taken).
    ///
    /// MPCE-E1018 `store_moved` next if another document changed the host's store since this one
    /// last read or wrote it (the crate docs' "Guarantees: one process per store"): records past this
    /// document's last one, or a last record whose seal (its MAC tag and checksum) isn't the one the
    /// document holds; a store behind the document is compared by its last record's checksum only,
    /// and a last record the store can't give by the length alone: the two stated weaker checks. A
    /// last record that fails its own checksum is `MPCE-E561`, one whose MAC fails `MPCE-E575`
    /// (`MPCE-E567` for a checkpoint record): a store fault is never named E1018.
    /// A whole last record that another document wrote under higher limits, over one in force here, is
    /// `MPCE-E1083`, as a load answers: reopen with the limit named raised.
    /// Nothing is taken
    /// and the edit stays the caller's: reload, then make it again.
    fn rewrite_after(&mut self, records: &dyn RecordSource) -> Result<Rewritten, Refusal>;

    /// Releases the window a purge, a non-empty `rewrite_after` or an `adopt_cut` opened, once its
    /// new generation is written, durable and switched in. Takes the token by value: it can't be
    /// released twice. A token from an empty `rewrite_after` releases nothing and returns Ok.
    ///
    /// Every `adopt_cut` opens a window, whatever the store holds, so a new document's first cut
    /// opens one too: from that adopt until the host has written the cut's generation as its store
    /// and released the token here, the document refuses head-changing calls with `MPCE-E584`.
    ///
    /// Refusals, each with nothing changed, and the host's next step:
    /// - `MPCE-E585 switch_token_mismatch`: the token isn't this document's open window (another
    ///   document's, one already released, or one never drawn). The document's own window, if it
    ///   has one, stays open. The host drops the document and opens it again from its store.
    /// - `MPCE-E990`: the document is poisoned (a commit failed after the store's append). The
    ///   host drops it and opens it again from its store.
    ///
    /// The release never refuses `MPCE-E584`: it is the call that ends the window.
    ///
    /// A purge, then a cut, each written as a new store, switched in, then released.
    /// `write_new_store_and_switch` stands for the host's own step: write the records under a new
    /// name, fsync the file, rename it over the store, then fsync the directory.
    ///
    /// ```no_run
    /// # use kessel_crdt::erase::PurgeSpan;
    /// # use kessel_crdt::history::{Cut, RecordSource};
    /// # use kessel_crdt::refusal::Refusal;
    /// # use kessel_crdt::{AgentId, Canonical, Doc, Engine};
    /// # fn write_new_store_and_switch(_records: &[Canonical]) -> Result<(), Refusal> {
    /// #     Ok(())
    /// # }
    /// # fn purge(
    /// #     doc: &mut Doc,
    /// #     author: AgentId,
    /// #     spans: &[PurgeSpan],
    /// #     store: &dyn RecordSource,
    /// # ) -> Result<(), Refusal> {
    /// let purged = doc.purge(author, spans, store)?;
    /// let new_store = doc.purge_generation(&purged, store)?;
    /// write_new_store_and_switch(&new_store)?;
    /// doc.generation_switched(purged.switch)?;
    /// # Ok(())
    /// # }
    /// # fn cut(doc: &mut Doc, mut cut: Cut, store: &dyn RecordSource) -> Result<(), Refusal> {
    ///
    /// let adopted = doc.adopt_cut(&mut cut, store)?;
    /// let mut new_store = cut.records().unwrap_or_default().to_vec();
    /// new_store.extend(adopted.resealed);
    /// write_new_store_and_switch(&new_store)?;
    /// doc.generation_switched(adopted.switch)?;
    /// # Ok(())
    /// # }
    /// ```
    fn generation_switched(&mut self, switch: SwitchPending) -> Result<(), Refusal>;

    /// The purge's new generation G', record by record: each record of `old` (G) read back
    /// through the door and copied, or its rewrite; then the purge's record; then the marker(s);
    /// then the S record, if the purge wrote one. Records G' copies are byte-equal to G's. Open in
    /// the window; changes nothing: the document, its window and the purge's token stay as they
    /// were.
    ///
    /// The copy checks each record's framing and identity, not its MAC: each is read back through
    /// the door (its own checksum, and one whole record) and must be the record this document took
    /// (its checksum and kind in the index; record 0 by its kind alone, as a restamp changes its
    /// checksum). The next load of G' verifies every MAC; this call is not a full verify.
    ///
    /// Refusals, before anything is written, and the host's next step. On each, the host doesn't
    /// switch: G stays the store, and it still holds the purged content.
    /// - `MPCE-E561 store_corrupt`: `old` is shorter than G (at its first missing record), can't
    ///   give a record of G that G' copies, or the door refuses it. `MPCE-E563 load_check`: such a
    ///   record isn't the one this document took (its checksum or kind), or `old` is longer than G
    ///   (at G's length: this document took no record of G there). For either, `old` is
    ///   damaged or isn't this document's store: the host drops the document, opens the store
    ///   again (restoring it from another copy if it refuses to open) and runs the purge again.
    /// - `MPCE-E990`: the document is poisoned, or an engine invariant broke (a copied record that
    ///   doesn't re-encode to the bytes read: a bug). The host reports it, drops the document,
    ///   opens it again from its store and runs the purge again.
    fn purge_generation(
        &self,
        purged: &Purged,
        old: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal>;

    /// The same as [`Engine::purge_generation`] for a relayed purge: `old` holds the applied
    /// record; G' is `old` with each listed record replaced, then the markers.
    ///
    /// The same checks (not the MAC) and the same refusals, before anything is written and with
    /// nothing changed: `MPCE-E561` for an `old` shorter than G, `MPCE-E563` for one longer, either
    /// one for a record of `old` that G' copies, and `MPCE-E990`. On any of them the host doesn't
    /// switch; it discards this replica and reloads it from the purged primary's records, as on a
    /// refusal of [`Engine::rewrite_after`], and reports an `MPCE-E990`.
    fn rewrite_generation(
        &self,
        rewritten: &Rewritten,
        old: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal>;

    /// Advance the stability frontier S. S never moves back
    /// (`MPCE-E187`); the host's sync layer computes it from receipts.
    ///
    /// **S falls at change ends**: a version whose S would
    /// hold a part of a change is `MPCE-E573` (`stable_part_of_change`), nothing changed; a version
    /// from `prefix_version` (the tracker's positions) never does. A load refuses such an S record
    /// with the same code. A resend below S is held whatever it says (`MPCE-E176` is defined above
    /// S only), so the trim at S lands on a change boundary on every replica.
    ///
    /// **A relayed update whose base lacks part of S is `MPCE-E264` on every replica,** compacted or
    /// not, so no answer depends on S's history. The host resyncs that peer from state. So a replica
    /// takes S only from the sync layer's frames, after the entries each frame carries, and never from
    /// its own reload: with entries still in flight to it, an S of its own would refuse them. A daemon
    /// is different: what it restarts with is the sequence every frame comes from, so setting S to its
    /// frontier on restart is right.
    ///
    /// `records` is the host's store.
    /// A host writes a change's record before calling `set_stable`, or a compacting step can
    /// answer `MPCE-E563`. On `MPCE-E561` or `E563` nothing changed: S hasn't moved. So that a compacting step
    /// has little to read, a host settles in its write-back (`settle_digests`). If a compaction
    /// still meets an owed digest (`Refusal::Invariant`): `settle_digests`, then `set_stable` again.
    ///
    /// **The S record (stamped-log stores, required bit 3):** when S advances, `Ok(Some(record))`
    /// is the S record this store took as its next record. **The host writes it next, before any
    /// other record**: every record admitted after it names it, and a load floors those records
    /// at it. `Ok(None)` when S didn't move (setting S to what it is), when S is the one the
    /// store's latest S record already holds, or when the store isn't a stamped-log store. On a
    /// refusal nothing changed and there is no record. If the S record's bytes are lost before they
    /// are written, reload the document from the host's store: S returns to the latest S record it
    /// holds, and set_stable can be called again.
    #[must_use = "the host writes the S record set_stable returns before any other record"]
    ///
    /// MPCE-E580 first if `records` lacks the latest S record the engine returned (nothing taken).
    ///
    /// In single-replica mode (`Config::single_replica`) S is the engine's own: `MPCE-E1008`,
    /// nothing changed.
    ///
    /// MPCE-E1018 `store_moved` next if another document changed the host's store since this one
    /// last read or wrote it (the crate docs' "Guarantees: one process per store"): records past this
    /// document's last one, or a last record whose seal (its MAC tag and checksum) isn't the one the
    /// document holds; a store behind the document is compared by its last record's checksum only,
    /// and a last record the store can't give by the length alone: the two stated weaker checks. A
    /// last record that fails its own checksum is `MPCE-E561`, one whose MAC fails `MPCE-E575`
    /// (`MPCE-E567` for a checkpoint record): a store fault is never named E1018.
    /// A whole last record that another document wrote under higher limits, over one in force here, is
    /// `MPCE-E1083`, as a load answers: reopen with the limit named raised.
    /// Nothing is taken
    /// and the edit stays the caller's: reload, then make it again.
    ///
    /// The unit of S is a run: an edit of many places is written as several, and S may stand
    /// between two of them. An edit is kept, shown and undone whole, wherever S stands. The history
    /// and cuts go by whole records, so no entry and no undo is ever split by it.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn set_stable(
        &mut self,
        stable: &Version,
        records: &dyn RecordSource,
    ) -> Result<Option<Canonical>, Refusal>;

    /// Whether this document is in single-replica mode (`Config::single_replica`, on by default,
    /// until `Engine::leave_single_replica`, feature `unstable-multi-writer`). O(1).
    fn is_single_replica(&self) -> bool {
        false
    }

    /// Leave single-replica mode (see `Config::single_replica`): from here on S moves only by
    /// [`Engine::set_stable`], as a sync layer computes it, and the calls that exchange updates are
    /// open. S stays where it is (the head), and its S record is in `records`. `MPCE-E1040`
    /// `single_replica_store` first if the document's store was saved in single-replica form (its
    /// record 1 a checkpoint of graph section version 4: a single-replica cut's), then `MPCE-E580` if
    /// `records` lacks the latest S record (nothing changed either way: still in the mode). A document not in
    /// the mode: `Ok`, nothing changed. After `MPCE-E990`: refused, as every call. No record is
    /// written.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not
    /// for updates from parties you don't trust: its admission cost isn't bounded in this release.
    #[cfg(feature = "unstable-multi-writer")]
    fn leave_single_replica(&mut self, records: &dyn RecordSource) -> Result<(), Refusal> {
        let _ = records;
        Ok(())
    }

    /// The document's counters, in O(roots) (with debug assertions on, also a walk over the ops).
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// In a release build its work counters include the failed call's charge, which
    /// stands once, and its state counts describe the part-written
    /// state. Debug builds panic, naming this accessor: reading it then
    /// is a caller bug.
    fn meter(&self) -> Meter;

    /// Content bytes this replica holds, live and deleted, not yet erased: the
    /// UTF-8 bytes of text pieces and of list and map values in its store's records (keys, root names
    /// and IDs are structure, never counted). O(1). +bytes for every change taken (an edit, an apply,
    /// a load's replay; a resend adds nothing), −bytes when a purge's rewrite erases them; deletes,
    /// moves, drops and undels change nothing; each merge event adds a fixed structural charge,
    /// `crate::codec::merge_run_max_bytes(limits)` (283 B at the defaults).
    /// A client's update that would take it past `Limits::live_doc_bytes` is
    /// `MPCE-E961`, nothing changed; nothing else is refused for it (`Meter::doc_bytes_above_budget`).
    ///
    /// **Path-dependent by design**: doc_bytes always equals a recount of
    /// what *this* store holds; a cut re-bases it (deleted text the checkpoint doesn't keep no longer
    /// counts), so a reload after a cut can change how much room a document has, and an `MPCE-E961`
    /// verdict can differ between a cut-loaded and a replayed host. E961 is client-only, so this never
    /// splits replicas.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value before the failed call, the one such a reload
    /// reaches. Debug builds panic, naming this accessor:
    /// reading it then is a caller bug.
    fn doc_bytes(&self) -> u64;

    /// One agent's counters; `None` if it never wrote here, or if it is tiered:
    /// a departed author's counters are not tracked for a tiered author, whose line a
    /// single-replica cut keeps only as a floor. A single-replica cut tiers every author whose
    /// changes it compacts wholly, so once the cut is adopted, or its store reloaded, each such
    /// author reads `None` until it writes again; its `runs` then count only the runs since.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// In a release build its work counters include the failed call's charge, which
    /// stands once, and its state counts describe the part-written
    /// state. Debug builds panic, naming this accessor: reading it then
    /// is a caller bug.
    fn agent_meter(&self, agent: AgentId) -> Option<AgentMeter>;

    /// What the resident-state audit found since the last call.
    ///
    /// **After `MPCE-E990`** (a commit failed after the store's append; `Doc::is_poisoned`): the host
    /// reads nothing more; it drops the document and reloads it from its records.
    /// A release build returns the value it had before: no findings. Debug builds
    /// panic, naming this accessor: reading it then is a caller bug.
    fn take_audit(&mut self) -> Vec<AuditFinding>;
}

/// Reads that go to the store's records. History never reads
/// resident merge state.
///
/// Sealed through [`Engine`]: implemented only by this crate's types.
pub trait History: Engine {
    /// One past change's shape: what it did, with the content it deleted.
    ///
    /// An `id` that names no change below the kept base is refused `MPCE-E261` or `MPCE-E262`
    /// depending on the document's path (`MPCE-E262` once it was loaded from a compacted cut).
    fn change(&self, id: &ChangeId, store: &dyn RecordSource) -> Result<ChangeShape, Refusal>;

    /// The change at apply position `at` (a [`crate::change::Change`]'s `at.get()`, as a host
    /// keeps it): the same shape [`History::change`] gives for that change's identity. Reads the
    /// changes after the kept history's base from `store`: O(changes since the base).
    ///
    /// - `at` at or below what is kept (the position of the last cut, or 0): `MPCE-E262`
    ///   (`HistoryCompacted`).
    /// - `at` above [`ReadText::applied_through`]: `MPCE-E261` (`UnknownChange`): no change
    ///   holds that position yet.
    ///
    /// The default body refuses (`MPCE-E261`), so other implementors keep building.
    fn change_at(&self, at: u64, store: &dyn RecordSource) -> Result<ChangeShape, Refusal> {
        let _ = (at, store);
        Err(Refusal::UnknownChange)
    }

    /// The changes applied after `since`, in apply order, at most `max` (the host's
    /// `events_since`). `MPCE-E262` when `since` is older than what is kept.
    fn changes_since(
        &self,
        since: ApplyPos,
        max: usize,
        store: &dyn RecordSource,
    ) -> Result<Vec<ChangeShape>, Refusal>;

    /// The byte ranges of a text root's **current** text that changed since `since`
    /// (inserted, or next to a deletion), merged: what an incremental write-back or an
    /// incremental blame redoes. O(changes since × their hunks).
    fn changed_since(
        &self,
        root: &str,
        since: ApplyPos,
        store: &dyn RecordSource,
    ) -> Result<Ranges, Refusal>;

    /// A text root's text at a past version, purged spans removed.
    fn text_at(
        &self,
        root: &str,
        at: &Version,
        store: &dyn RecordSource,
    ) -> Result<String, Refusal>;
}
