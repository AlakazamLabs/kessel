//! Purge (true erasure) and the load checks a host quarantines on.

use crate::change::Change;
use crate::codec::format::RecordIndex;
use crate::refusal::Refusal;
use crate::IdRun;

/// What to purge: element runs of one root, by identity. A host turns a byte
/// range of the current text into runs with `ReadText::span_ids`; spans that are already deleted
/// (an old version's content) are named the same way, from history.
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

/// The result of a purge.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Purged {
    /// The purge event itself, as a change: it deletes what is still live of the spans
    /// (its applied stream reports those deletions) and carries the erasure to every replica
    /// it is relayed to. Its update holds IDs only, never content.
    pub change: Change,
    /// Store records that held erased content and must be **rewritten** (not marked free),
    /// with their new canonical bytes. The store takes them with the purge's record and its
    /// marker as one atomic step (a new store renamed over the old one, or one store
    /// transaction; see `Engine::purge`); backups and OS copies are the host's.
    pub rewrite: Vec<(RecordIndex, crate::Canonical)>,
}

/// Why a document's stored records can't be served. The host
/// **quarantines** the document on any of these: it keeps the bytes aside, refuses to serve
/// or overwrite them, and reports the code. The engine never repairs silently.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadFailure {
    /// The refusal (`MPCE-E560`–`E564`, or a decode code `MPCE-E162`–`E173`).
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
    pub records: u64,
    /// Whether the records were an older store format, upgraded in memory; the host
    /// rewrites them with `Engine::encode_records` to finish the upgrade.
    pub upgraded: bool,
    /// Single-replica mode only (`Config::single_replica`): the S record this load took when the
    /// store's latest S record was behind its head (S moved to the head). The host writes it next,
    /// before any other record. `None` otherwise.
    pub stable_record: Option<crate::Canonical>,
}
