//! Purge (true erasure) and the load checks a host quarantines on.

use crate::change::Change;
use crate::codec::format::RecordIndex;
use crate::refusal::Refusal;
use crate::IdRun;
use std::sync::atomic::{AtomicU64, Ordering};

/// What to purge: element runs of one root, by identity. A host turns a byte
/// range of the current text into runs with `ReadText::span_ids`; spans that are already deleted
/// (an old version's content) are named the same way, from history.
/// Overlapping and continuing runs of one agent are joined before anything is counted, whatever
/// order they come in: a word deleted one character at a time is one run.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct PurgeSpan {
    /// The root.
    pub root: String,
    /// The elements whose content is erased.
    pub runs: Vec<IdRun>,
}

impl PurgeSpan {
    /// The element runs `runs` of text root `root`.
    pub fn new(root: impl Into<String>, runs: Vec<IdRun>) -> PurgeSpan {
        PurgeSpan {
            root: root.into(),
            runs,
        }
    }

    /// With this root.
    pub fn with_root(mut self, root: impl Into<String>) -> Self {
        self.root = root.into();
        self
    }

    /// With exactly these runs.
    pub fn with_runs(mut self, runs: Vec<IdRun>) -> Self {
        self.runs = runs;
        self
    }
}

/// **Every one of [`Purged::changes`] is stored, and every one is sent**, in order. Nearly always
/// there is one. A purge whose record would be larger than `Limits::record_bytes` (at the defaults,
/// millions of separate pieces) is several, each a valid purge by itself: a replica that has only
/// some of them has erased only that much.
#[non_exhaustive]
#[must_use = "write every one of changes() and the rewrite as one new generation, release `switch`, and send every one of changes()"]
#[derive(Debug, PartialEq, Eq)]
pub struct Purged {
    /// Read through [`Purged::changes`].
    pub(crate) changes: Vec<Change>,
    /// Store records that held erased content and must be **rewritten** (not marked free),
    /// with their new canonical bytes, then the markers naming them (one, or as many as the
    /// limits need). The store takes them with the purge's records and its
    /// markers as one atomic step (a new store renamed over the old one, or one store
    /// transaction; see `Engine::purge`); backups and OS copies are the host's.
    pub rewrite: Vec<(RecordIndex, crate::Canonical)>,
    /// The store switch this purge opened: release it with `Engine::generation_switched` once its new generation is switched in.
    pub switch: SwitchPending,
    /// G's length: the records this document had taken when the purge took its own (its first
    /// record's index), the length `Engine::purge_generation` holds `old` to.
    pub(crate) old_len: u64,
}

impl Purged {
    /// The purge's changes, in order: never empty, and one unless one record can't hold it. They
    /// delete what is still live of the spans (their applied streams report those deletions) and
    /// carry the erasure to every replica they are relayed to. They hold IDs only, never content.
    ///
    /// All of them go, in order: to the store, their records before the markers
    /// (`Engine::purge_generation` does it), and to peers, each one's `Change::parts`. Leave none
    /// out: what it erases would stay readable there. To show the purge as one entry in a history,
    /// the host keeps them under one group of its own.
    ///
    /// Take what you need of them before you move `rewrite` or `switch` out of the result.
    pub fn changes(&self) -> &[Change] {
        &self.changes
    }
}

/// The ids of switch windows, one drawn per window opened; 0 is never drawn for a real window.
static NEXT_SWITCH: AtomicU64 = AtomicU64::new(1);

/// A store switch the host still owes (a purge's, a non-empty rewrite's or an adopted cut's new generation), released with `Engine::generation_switched`.
#[must_use = "release it with Engine::generation_switched once the new generation is written, durable and switched in"]
#[derive(Debug, PartialEq, Eq)]
pub struct SwitchPending {
    id: u64,
}

impl SwitchPending {
    /// No window: releasing it is a no-op.
    pub(crate) fn none() -> SwitchPending {
        SwitchPending { id: 0 }
    }

    /// A new window, with a fresh id.
    pub(crate) fn open() -> SwitchPending {
        SwitchPending {
            id: NEXT_SWITCH.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// The window's id (0: none).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}

/// What `Engine::rewrite_after` returns: the records to rewrite and the store switch they open.
#[non_exhaustive]
#[must_use = "write the rewrite with the applied record, switch it in, then release the switch with Engine::generation_switched"]
#[derive(Debug, PartialEq, Eq)]
pub struct Rewritten {
    /// The records to rewrite, with their new canonical bytes, in index order, the marker(s) last; empty when nothing was pending.
    pub rewrite: Vec<(RecordIndex, crate::Canonical)>,
    /// The store switch the rewrite opened (none when `rewrite` is empty): release it with `Engine::generation_switched`.
    pub switch: SwitchPending,
    /// G's length: the records this document had taken when the rewrite took its first marker,
    /// the length `Engine::rewrite_generation` holds `old` to.
    pub(crate) old_len: u64,
}

/// Why a document's stored records can't be served. The host
/// **quarantines** the document on any of these: it keeps the bytes aside, refuses to serve
/// or overwrite them, and reports the code. The engine never repairs silently.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadFailure {
    /// The refusal: a store code (`MPCE-E560`–`E564` and the others of that range), or the code of
    /// the rule a stored record breaks. Never a decode code (`MPCE-E162`–`E173`): a record that
    /// doesn't decode is `E560`, `E561`, `E562` or `E564`.
    pub refusal: Refusal,
    /// The first record that failed, when one did.
    pub record: Option<RecordIndex>,
    /// Records `0..valid_prefix` decode and check clean: they load to the state at
    /// their frontier. A host may offer that state read-only (a torn last record after a
    /// crash); whether to is the host's choice, never the engine's.
    pub valid_prefix: u64,
}

/// The most a host's raise of the load walk ceiling (`Config::with_load_walk_per_record`) counts for, in
/// walk units per record: a larger raise is clamped to this, so a load always has a finite ceiling
/// (never unbounded). Each record's ceiling is its append allowance,
/// `FLOOR + 16·len` walk units, or the clamped raise, whichever is more (`MPCE-E572`).
pub const LOAD_WALK_RAISE_MAX: u64 = 1 << 32;

/// The raise a load uses: `raise` clamped at [`LOAD_WALK_RAISE_MAX`]; `None`: the ceiling function alone.
pub(crate) fn load_raise_of(raise: Option<core::num::NonZeroU64>) -> Option<u64> {
    raise.map(|r| r.get().min(LOAD_WALK_RAISE_MAX))
}

/// What a load found, when it succeeded (`Engine::load`).
///
/// `#[non_exhaustive]`: made only by the engine.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadReport {
    /// Records read.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive this is fewer than the host's store holds",
        doc = "when it ends inside a purge's `0x09` parts: the host then cuts its store back to",
        doc = "this many records (`Engine::load`)."
    )]
    pub records: u64,
    /// Whether the records were an older store format, upgraded in memory; the host
    /// rewrites them with `Engine::encode_records` to finish the upgrade.
    pub upgraded: bool,
    /// Single-replica mode only (`Config::single_replica`): the S record this load took when the
    /// store's latest S record was behind its head (S moved to the head). The host writes it next,
    /// before any other record. `None` otherwise.
    pub stable_record: Option<crate::Canonical>,
}
