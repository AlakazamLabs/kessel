#![doc = include_str!("../README.md")]
// Def. 4, Def. 6, Algorithm 1 and Lemma 5 in source comments refer to Weidner & Kleppmann,
// "The Art of the Fugue" (arXiv 2305.00583v3).
//! # Terms
//!
//! - **Agent**: who writes, named by an [`AgentId`]. The host maps its participants (people,
//!   agents, devices, imports) onto agents; the engine never mints one.
//! - **Run**: elements of one agent with consecutive IDs, inserted together. The engine holds
//!   text as runs, and its resident cap counts runs ([`api::Config::resident_cap`]).
//! - **Record** and **store**: the host keeps a document as a sequence of records, its store,
//!   which the engine reads through [`history::RecordSource`]. Record 0 is the store's header;
//!   each call that changes the document returns the records the host appends next.
//! - **Seal**: each record's 16-byte MAC tag, keyed by the store's secret, and its checksum. A
//!   load checks both, so a store changed from outside is refused.
//! - **S**, the stable point (the stability frontier): the version below which history may be
//!   compacted. In single-replica mode (the default) S is at the document's head and moves with
//!   each edit; with `unstable-multi-writer` the host's sync layer sets it
//!   (`Engine::set_stable`). S never moves back.
//! - **Checkpoint**: a record (or a few parts) holding the document's state, so that a
//!   checkpoint plus the records after it loads to the same state as every record from the
//!   start ([`api::Engine::checkpoint`]).
//! - **Cut**: [`api::Engine::cut`] writes the document as a new store without its deleted text,
//!   which the host swaps in for the old one ([`api::Engine::adopt_cut`]) as one atomic step
//!   (see Limits, above).
//! - **Purge**: [`api::Engine::purge`] removes content, not only hides it: purged content
//!   leaves the store in the purge's new generation, which the host builds
//!   ([`api::Engine::purge_generation`]), switches in for the old one as for a cut, and then
//!   releases ([`api::Engine::generation_switched`]); until then the document refuses changes
//!   (`MPCE-E584`). A host that writes a purge over its store in place, outside one transaction,
//!   is out of contract: after a crash part-way through, its store may refuse to open
//!   (`MPCE-E575`, `MPCE-E561`, `MPCE-E562` or `MPCE-E563`), or may open with the content erased
//!   and no purge in its history (see Using it, above).
//! - **Door**: the one way bytes come in. Every input arrives as [`Untrusted`] and passes the
//!   codec's checks ([`codec::Door`]) before anything is applied.
//! - **Relay**: with `unstable-multi-writer`, an update the host forwards from another replica
//!   that it runs itself (`admit::Admission::Relay`): checked in full, but its ops don't pass the
//!   schema hook a second time.
//! - **`mpc-sync v2`**: the wire format of update and version-vector frames; each frame carries
//!   its version byte, [`codec::WIRE_VERSION`].
//!
//! Map of the crate:
//! - [`api`]: the traits a native document implements: [`api::ReadText`] (every read,
//!   shared by a live document and an [`api::Engine::Snapshot`]), [`api::Engine`] (writes,
//!   encoding, erasure, the stability frontier, metering) and [`api::History`]
//!   (reads that go to the store's records).
//! - [`schema`]: roots, kinds and the host's own check on each edit ([`schema::SchemaHook`]).
//! - [`text`]: hunks in UTF-8 byte offsets, relative positions, blame runs, authorship of
//!   inserted elements.
//! - [`change`]: edits, change identity, provenance stamps, the applied-change stream.
//! - [`admit`]: the document's keys; with the `unstable-multi-writer` feature, admission of
//!   untrusted updates: per-connection ownership, the checked-update token.
//! - [`history`]: change shapes, changed ranges since a version.
//! - [`erase`]: purge and the load-check outcome the host quarantines on.
//! - [`meter`]: per-document memory and work counters.
//! - [`refusal`]: every refusal, each with a stable code (`MPCE-E162` and the like).
//! - [`audit`]: what the resident-state audit found.
//!
//! The identities and the byte door come from the `codec` module and are re-exported here.
//!
//! # Single-replica by default; multi-writer is opt-in
//!
//! A document is single-replica by default (`api::Config::new`): one replica, which takes edits
//! from any number of authors through [`api::Engine::edit_as`], with S at its head. Merging
//! between replicas (`Engine::check_update`, `check_update_parts`, `apply`, `apply_without_hunks`,
//! `Engine::Checked`, `admit::Admission`, `admit::Checked`, `engine::CheckedUpdate`, and the sync
//! calls `encode_version_vector*`, `encode_diff*`, `encode_since*`, `set_stable`,
//! `leave_single_replica`, `Config::with_single_replica`) is behind the feature
//! `unstable-multi-writer`, off by default. Unstable and not covered by any compatibility promise.
//! Not for updates from parties you don't trust: its admission cost isn't bounded in this release.
//!
//! # Guarantees: one process per store
//!
//! One replica per document, and one process writing its store, is the host's duty (a lock). If two documents write one store anyway, the
//! engine never lets it become silent loss or a broken chain on disk.
//! Every call that takes a record (`edit_as`, `purge`,
//! `rewrite_after`, `adopt_cut`, and with `unstable-multi-writer` `apply` and `set_stable`) first checks that the host's store still ends where the
//! document's records do, and is refused with `MPCE-E1018 store_moved` if another document changed it:
//! nothing is written, the document is unchanged and the edit stays the caller's, to make again
//! after a reload. The store's last record is compared by its seal (its 16-byte MAC tag and its
//! checksum) with the one the document holds for its own last record. In single-replica mode the
//! store is never behind the document, so that compare applies whenever the last record can be read,
//! and a store behind it (shorter than the document's records) is refused `MPCE-E1018` too.
//! Two weaker checks are stated:
//! - outside the mode a host may write a record after the call that made it: a store BEHIND the
//!   document ends at an earlier record, which is compared by its checksum only (a foreign record
//!   with an equal CRC-32C passes it);
//! - a last record the store can't give (released or lost) is checked by the store's length alone.
//!
//! A store fault is never named `MPCE-E1018`: a last record that is read and fails its own checksum
//! is `MPCE-E561`, and one whose MAC fails at its index `MPCE-E575` (`MPCE-E567` for a checkpoint
//! record). A whole one that another document wrote under higher limits, over a limit in force here,
//! is `MPCE-E1083`, as a load of it answers.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod codec;

// under `fuzzing` (not a test build): the same destructure, nothing recorded
#[cfg(fuzzing)]
macro_rules! classified {
    ($v:expr, $S:ident { read: [$($(#[$rm:meta])* $r:ident),* $(,)?], excluded: [$($(#[$xm:meta])* $x:ident),* $(,)?] }) => {
        let $S { $($(#[$rm])* $r: _,)* $($(#[$xm])* $x: _,)* } = $v;
    };
}

/// Every build, the product build included (the Swap's Stage B calls the digest):
/// `cut_state_digest`'s field guard
/// (`engine_cut_digest.rs`). Destructures `$v` (a `&$S`) naming every field, with no `..`: a
/// new field of `$S` fails every build until it is hashed (`read`) or set aside by name
/// (`excluded`) at the digest's walk. A struct with a field behind a feature's `cfg` is
/// destructured the same way written out at its site, the field carrying the same `cfg`, so no
/// feature `cfg` sits inside this macro's tokens (`engine_cut_digest.rs`'s docs). Records nothing
/// (the destructure is the guard).
macro_rules! digest_fields {
    ($v:expr, $S:ident { read: [$($(#[$rm:meta])* $r:ident),* $(,)?], excluded: [$($(#[$xm:meta])* $x:ident),* $(,)?] }) => {
        let $S { $($(#[$rm])* $r: _,)* $($(#[$xm])* $x: _,)* } = $v;
    };
}

// outside test builds, no guard is planted off
macro_rules! plant_off {
    ($set:expr, $p:ident) => {{
        // a binding, not a bare literal (as check.rs's `mutant!`)
        let off = false;
        off
    }};
}

// evaluates the expression; nothing is measured
macro_rules! phase {
    ($p:ident, $e:expr) => {{
        $e
    }};
}

// expands to nothing; nothing is measured
macro_rules! count {
    ($p:ident, $n:expr) => {{}};
}

// expands to nothing; nothing is measured
macro_rules! span {
    ($p:ident) => {};
}

// a guard that times nothing
macro_rules! phase_guard {
    ($p:ident) => {
        $crate::NoPhaseGuard
    };
}

/// No phase timers: the guard `phase_guard!` gives, timing nothing.
pub(crate) struct NoPhaseGuard;

impl Drop for NoPhaseGuard {
    fn drop(&mut self) {}
}

// evaluates the expression; nothing is measured
macro_rules! lp {
    ($p:ident, $e:expr) => {{
        $e
    }};
}

// expands to nothing; nothing is measured
macro_rules! lp_span {
    ($p:ident) => {};
}

// expands to nothing; nothing is measured
macro_rules! lp_count {
    ($p:ident, $n:expr) => {{}};
}

// evaluates the expression; nothing is measured
macro_rules! swph {
    ($l:expr, $e:expr) => {{
        $e
    }};
}

// evaluates the expression; nothing is measured
macro_rules! swph_acc {
    ($l:expr, $e:expr) => {{
        $e
    }};
}

// expands to nothing; nothing is measured
macro_rules! swph_scope {
    ($l:expr) => {};
}

// expands to nothing; nothing is measured
macro_rules! bench_count {
    ($site:ident, $n:expr) => {};
}

// expands to nothing; nothing is measured
macro_rules! bench_tag {
    ($tag:literal) => {};
}

// outside test builds: false
macro_rules! test_build {
    () => {
        false
    };
}

/// `true` in the builds that check the update check's shortcuts (step 7's fast lamport, a reused
/// order, the d cut) against the full computation; debug builds are among them.
#[cfg(any(debug_assertions, feature = "unstable-verify-shortcuts"))]
macro_rules! shortcuts_checked {
    () => {
        true
    };
}
// elsewhere the shortcuts are taken as they are
#[cfg(not(any(debug_assertions, feature = "unstable-verify-shortcuts")))]
macro_rules! shortcuts_checked {
    () => {
        false
    };
}

#[cfg(feature = "unstable-verify-shortcuts")]
macro_rules! shortcut_disagreed {
    ($id:literal) => {
        panic!(concat!(
            "kessel-crdt unstable-verify-shortcuts: a shortcut disagreed with the slow path ",
            "(an engine bug; please report) [",
            $id,
            "]"
        ))
    };
}

pub mod admit;
pub mod api;
/// The history archive (feature `unstable-history-archive`): what each cut drops, kept on disk in
/// order, and replay to any kept version. Unstable and not covered by any compatibility promise.
#[cfg(feature = "unstable-history-archive")]
pub mod archive;
pub mod audit;
pub mod change;
pub mod engine;
// The easy path (feature `opt-easy`, off by default): one text document with one writer. Built
// in the crate's own unit tests too. Its docs are easy.rs's inner (`//!`) docs only: an outer
// doc here would make rustdoc resolve every link in them from the crate root, where they fail.
#[cfg(feature = "opt-easy")]
pub mod easy;
pub mod erase;
pub mod history;
pub mod meter;
pub mod refusal;
pub mod schema;
pub mod signal;
#[doc(hidden)]
pub mod structured;
pub mod text;

mod sealed;

// The event graph and admission (crate-private; the `Engine` impl is its public face).
// `bridge` is the one place its raw ids meet the codec's types.
mod bridge;
// Option (e): `admit::Admission`'s home. Public (re-exported by `admit`) only with the
// `unstable-multi-writer` feature; the load path checks stored records as a relay either way.
mod admission;
// The resend below S at the door, the kind-3 case: the trim at each
// agent's cut.
// Option (e): the door's alone, so only with the multi-writer admission surface.
#[cfg(feature = "unstable-multi-writer")]
mod below_s;
// the text engine's copy-on-write map and text layer (crate-private; `engine::Doc` is
// their public face).
mod cmap;
mod graph;
mod idx;
// the movable-list and map layer (crate-private; `engine::Doc` is its public face).
mod doc_bytes;
mod kmap;
mod leafruns;
mod lists;
mod rope;
mod sibs;
mod slotseq;
mod spill;
mod tour;
// The store (record sequence, load, quarantine). Crate-private: `Engine::load`
// is its public face; cargo-fuzz's `cfg(fuzzing)` exposes a load entry to the fuzz rig.
mod key_zeroize;
mod store;
/// The persistent set under P: its fuzz check, for the `pset` target.
#[cfg(fuzzing)]
#[doc(hidden)]
pub use graph::pset::fuzz_ops as fuzz_pset_ops;
#[cfg(fuzzing)]
#[doc(hidden)]
pub use store::fuzzing;

/// How this build of kessel-crdt was compiled: `(cfg(test), debug_assertions)`. A cost of record
/// (time, memory, counts) comes only from a build where the first is false: a bench binary over
/// the public API prints it as its probe. Bench support; no behaviour.
#[doc(hidden)]
pub const fn build_cfg() -> (bool, bool) {
    (test_build!(), cfg!(debug_assertions))
}

pub use crate::codec::id::{
    AgentId, ApplyPos, Epoch, EventId, IdRun, Lamport, LimitsHint, Seq, Stamp, Version,
    VersionVector, VvPart,
};
pub use crate::codec::{Canonical, Limits, Untrusted, DEFAULT_LIMITS};

/// The types most hosts start from, at the crate root: the document, its configuration, and the
/// traits its calls come from.
pub use api::{Config, Engine, History, ReadText};
pub use engine::Doc;

/// A doctest only (`cargo test --doc`), kept off the crate page; never built otherwise.
///
/// The fuzz rig's entry, and with it a load that doesn't check the store's secret, exist only under
/// cargo-fuzz's `cfg(fuzzing)`, which no normal build sets.
///
/// ```compile_fail
/// use kessel_crdt::fuzzing;
/// ```
#[cfg(doctest)]
pub struct NoFuzzingModule;

/// A doctest only (`cargo test --doc`), never built otherwise. Taking updates from other
/// replicas needs the `unstable-multi-writer` feature: without it the engine has no
/// `check_update`, so this fails to compile (no such associated item). The same snippet, without
/// the mark, compiles and runs with the feature (the item below, its twin), so a typo or a moved
/// import can't make this one pass.
///
/// ```compile_fail
/// use kessel_crdt::api::Engine;
/// use kessel_crdt::engine::Doc;
///
/// let check_update = Doc::check_update;
/// let _ = check_update;
/// ```
#[cfg(all(doctest, not(feature = "unstable-multi-writer")))]
pub struct CheckUpdateNeedsTheFeature;

/// A doctest only (`cargo test --doc`), never built otherwise: with `unstable-multi-writer`, the
/// snippet the default build refuses (the item above, its twin) compiles and runs.
///
/// ```
/// use kessel_crdt::api::Engine;
/// use kessel_crdt::engine::Doc;
///
/// let check_update = Doc::check_update;
/// let _ = check_update;
/// ```
#[cfg(all(doctest, feature = "unstable-multi-writer"))]
pub struct CheckUpdateNeedsTheFeature;

/// A doctest only (`cargo test --doc`, feature `unstable-history-archive`): a cut's pieces can't
/// be reached without `SealedCut::place`, which checks the archive first, so this fails to compile
/// (no such associated item). Its twin below appends them through `PlacedCut` and compiles.
///
/// ```compile_fail
/// let pieces = kessel_crdt::archive::SealedCut::pieces;
/// let _ = pieces;
/// ```
#[cfg(all(doctest, feature = "unstable-history-archive"))]
pub struct PiecesNeedPlace;

/// A doctest only: the twin of [`PiecesNeedPlace`], so a typo can't make that one pass.
///
/// ```
/// let place = kessel_crdt::archive::SealedCut::place;
/// let pieces = kessel_crdt::archive::PlacedCut::append_piece;
/// let _ = (place, pieces);
/// ```
#[cfg(all(doctest, feature = "unstable-history-archive"))]
pub struct PiecesThroughPlace;
