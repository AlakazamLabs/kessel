//! Every engine refusal, typed, each with a stable code (`MPCE-E162` and the like).
//!
//! **Codes are strings and are stable forever**: a code is never reused, renamed or given
//! another meaning; a retired one stays listed. They cross every boundary as their string
//! (never an enum ordinal), so a host built against an older engine can still report a code
//! it doesn't know.
//!
//! **Ranges.** The engine's codes sit in the ranges below, by area. Codes not listed here are
//! reserved.
//!
//! | Range | Area | What |
//! |---|---|---|
//! | `E162–E173` | session / sync wire | decode (`crate::codec::DecodeRefusal`) |
//! | `E174–E188` | session / sync wire | admission and integrity (graph checks, ownership) |
//! | `E189–E194` | session / sync wire | edit and schema checks, every kind |
//! | `E195` | session / sync wire | admission: an agent forking its own line |
//! | `E196` | session / sync wire | admission: a purge in a client's update |
//! | `E197–E198` | session / sync wire | reserved (new decode or admission codes) |
//! | `E260–E279` | history | versions and changes |
//! | `E280–E299` | history | positions and snapshots |
//! | `E998`, `E999`, `E1001` | — | retired, never reused; E1001 checkpoint_prefix_count (the codec's `read_prefix` already refuses that count, a load MPCE-E561) |
//! | `E560–E599` | store | records, formats, load checks |
//! | `E660–E699` | erasure | purge |
//! | `E860–E879` | structured | list and map ops |
//! | `E880–E899` | structured | reserved for other root kinds |
//! | `E960–E989` | limits | budgets, caps, purge preconditions (E961: a client's update past the size budget; E963: a client's update past the resident cap, client admission only; E965–E979: the sync block; E980: a change over a limit of this side, made here or arrived; E982: an outbound single frame over `frame_bytes` or the door's causal limits; E983–E985: the version-vector parts and the limits floor; E986: a malformed request of parts; E987: a part size below the largest checkpoint entry; E970: a structured restore's cover, declared with the structured ops) |
//! | `E1000–` | four digits | new limit and class codes, in blocks the registry records; E1000: a change naming two parents on one agent's line; E1003: a schema with a list or map root, which 0.0.1 doesn't open (not produced since) |
//! | `E990–E999` | limits | internal: an invariant broke, or a walk passed its proven bound (a bug; nothing applied); E995: a merge run that doesn't fold; E997: an update over a per-update limit counted from the update alone, K, L_T, L_E, P, `placement` or `placement_run`, the limit named |
//!
//! **One check order at every site**: an update is
//! checked by one function, the engine's step check, at the door, at a store's
//! write check (Append) and at a load's replay, so a run breaking several rules gets the same
//! code at all three. Its first refusal wins, in this order:
//!
//! 1. each run alone: `E180` (agents), an invariant (length, parents ascending), `E179`
//!    (counters), `E184` (client provenance), `E1000` (two parents on one agent's line);
//! 2. runs against each other: `E178`;
//! 3. against the graph: `E178`, `E569`, `E176` (equivocation);
//! 4. authorship: `E177`; 5. contiguity: `E174`;
//! 6. parents and the causal order: `E182`, `E264`, `E174`, `E175`;
//! 7. the agent's line and lamport: `E195`, `E995`, `E179`, `E181`;
//! 8. the resident cap: `E963`; 9. work: `E960`.
//!
//! At the door, the limits counted from the update alone (`E997`) come between 6 and 7.
//!
//! So `E1000` comes before `E176`: a forged run naming two parents on one line and equivocating
//! is `E1000` everywhere. A store reports the rules it has no typed name for as its own check
//! (`E574` at a write, `E563` at a load); `E1000` keeps its code there, as `E573` does at a load.
//! A checkpoint's changes (restored, not checked) take `E1000` first too.
//!
//! Details carry IDs, offsets and counts, **never content** (a refused update may hold a
//! secret).

use crate::codec::format::RecordIndex;
use crate::codec::DecodeRefusal;

use crate::{AgentId, EventId};

/// A stable refusal code: a prefix and three digits, as `MPCE-E162`, or four from `MPCE-E1000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Code(pub &'static str);

/// What a client does when it gets a refusal: the class of its code ([`Refusal::class`],
/// [`Code::class`], the whole table in [`codes::CLASSES`]).
///
/// **A person's work is set aside only for what is wrong with the edit itself, never for a limit,
/// a setting, a version or a server.**
///
/// In every class but [`EditSkipped`](RefusalClass::EditSkipped) and
/// [`CallRefused`](RefusalClass::CallRefused), the edits the client made and hasn't seen accepted
/// are kept until they are in or a person has decided about them.
///
/// The class is about an update that was refused. The same code met while a host opens its own
/// store is the host's matter: [`Refusal::next_step`] says what to do.
///
/// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise.
#[cfg(feature = "unstable-multi-writer")]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalClass {
    /// Wait and retry without asking anyone: keep the pending edits in order, later edits behind
    /// the refused one, and send them again unchanged under the same agent id. Nothing is lost,
    /// and nothing is wrong with the edits.
    Wait,
    /// This one edit doesn't apply: tell its author and go on with the rest. Only for an edit the
    /// host re-bases for a client (something it names was taken or removed meanwhile). Between
    /// replicas it never happens: both edits are taken.
    EditSkipped,
    /// The author's own engine refused the call before making an edit: nothing was made, so there
    /// is nothing to send, keep or undo. Fix the call. For the same code on an update another
    /// party sent, see [`RefusalClass::over_wire`].
    CallRefused,
    /// Put the two sides in step, then send the pending edits again. Nothing is lost, and nothing
    /// is wrong with the edits. Usually one side is behind or they diverged: fetch what is missing
    /// or resync first. Four cases differ:
    ///
    /// - **The update is over a limit for one update** (`MPCE-E984`, `MPCE-E997`): send it again
    ///   in smaller parts. For both, the same over-limit update (for `MPCE-E984`, a peer's
    ///   version-vector frame) twice on one connection ends it: the host closes that connection
    ///   (the update is refused every time, so the sender isn't splitting it), over
    ///   `placement_run` and over the vector's hint as well, where splitting doesn't help.
    /// - **It was damaged on the way** (`MPCE-E162`, `MPCE-E164`, `MPCE-E169`, `MPCE-E170`): send
    ///   it again from what the client holds. Only if the client's own copy gives the same error
    ///   again is it [`Quarantine`](RefusalClass::Quarantine).
    /// - **The other side runs a newer engine** (`MPCE-E165`): an update of the app is needed. The
    ///   text stays pending and shown until then.
    /// - **The two sides differ in engine version or limits** ([`Peer::Differs`]): bring them into
    ///   line first, then send it again.
    Resync,
    /// The document is full, or the right to write is gone: the text is kept, still shown and can
    /// be copied, and it goes in by itself once there is room or the right is back. Nobody types
    /// it again.
    Parked,
    /// The update is broken, forged or of a kind this document doesn't take, and sending it again
    /// won't help: set it and the edits after it aside, tell the person and report the fault. The
    /// text stays available to merge back.
    ///
    /// For an update from another party only between two with the same engine version and the same
    /// limits: [`RefusalClass::over_wire`] takes that comparison as its [`Peer`].
    Quarantine,
    /// Not about the client's edit: a matter of the store, a setting, the host's own call or the
    /// engine. An edit already made stays pending as it is. [`Refusal::next_step`] says what the
    /// host does.
    HostSide,
}

#[cfg(feature = "unstable-multi-writer")]
impl RefusalClass {
    /// The class when the refused update came over the wire from another party, `peer` saying how
    /// its engine version and its [`Limits`](crate::codec::Limits) compare with this side's:
    ///
    /// - [`Peer::Equal`]: [`CallRefused`](RefusalClass::CallRefused) becomes
    ///   [`Quarantine`](RefusalClass::Quarantine), every other class stays. The sender's own engine
    ///   would have refused such an edit before making it, so no honest engine made this update.
    /// - [`Peer::Differs`]: [`CallRefused`](RefusalClass::CallRefused) and
    ///   [`Quarantine`](RefusalClass::Quarantine) both become [`Resync`](RefusalClass::Resync),
    ///   every other class stays. An honest edit can be refused here too, so nothing is set aside:
    ///   the text stays pending and shown until one side is updated or the limits are brought into
    ///   line, and is sent again then. A forged update stays pending as well; a host may close a
    ///   connection that keeps sending one.
    pub const fn over_wire(self, peer: Peer) -> RefusalClass {
        match (self, peer) {
            (RefusalClass::CallRefused, Peer::Equal) => RefusalClass::Quarantine,
            (RefusalClass::CallRefused | RefusalClass::Quarantine, Peer::Differs) => {
                RefusalClass::Resync
            }
            (
                RefusalClass::Wait
                | RefusalClass::EditSkipped
                | RefusalClass::Resync
                | RefusalClass::Parked
                | RefusalClass::Quarantine
                | RefusalClass::HostSide,
                _,
            ) => self,
        }
    }
}

/// How the other party's engine version and [`Limits`](crate::codec::Limits) compare with this
/// side's, for [`RefusalClass::over_wire`]. Compare both when the client joins.
///
/// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise.
#[cfg(feature = "unstable-multi-writer")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Peer {
    /// Compared, and both are the same: the same engine version and the same limits.
    Equal,
    /// The engine version or a limit differs, or they were not compared.
    Differs,
}

#[cfg(feature = "unstable-multi-writer")]
impl Code {
    /// What a client does about this code: its row in [`codes::CLASSES`]. Every code of
    /// [`codes::ALL`] has a class.
    ///
    /// `None` only for a code this engine doesn't know (one from a newer engine):
    /// treat it as [`Wait`](RefusalClass::Wait), with a notice to the host that names the code, and
    /// never as [`Quarantine`](RefusalClass::Quarantine). The text stays pending and shown.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise.
    pub fn class(&self) -> Option<RefusalClass> {
        codes::CLASSES
            .iter()
            .find(|(_, row)| row.contains(self))
            .map(|(class, _)| *class)
    }
}

/// The allocated codes (append-only, as the host registry's). [`Refusal::code`] gives a
/// refusal's.
pub mod codes {
    use super::Code;
    #[cfg(feature = "unstable-multi-writer")]
    use super::RefusalClass;

    // E162–E173: the door (the codec's `DecodeRefusal::code`)
    /// `DecodeRefusal`: see its variant.
    pub const TRUNCATED: Code = Code("MPCE-E162");
    /// `DecodeRefusal`: see its variant.
    pub const NON_CANONICAL: Code = Code("MPCE-E163");
    /// `DecodeRefusal`: see its variant.
    pub const TRAILING_BYTES: Code = Code("MPCE-E164");
    /// `DecodeRefusal`: see its variant.
    pub const UNKNOWN_FIELD: Code = Code("MPCE-E165");
    /// `DecodeRefusal`: see its variant.
    pub const COUNT_OVER_BOUND: Code = Code("MPCE-E166");
    /// Reserved: this crate never raises it (`DecodeRefusal::TooDeep`).
    pub const TOO_DEEP: Code = Code("MPCE-E167");
    /// `DecodeRefusal`: see its variant.
    pub const AMPLIFICATION: Code = Code("MPCE-E168");
    /// `DecodeRefusal`: see its variant.
    pub const BAD_MAGIC: Code = Code("MPCE-E169");
    /// `DecodeRefusal`: see its variant.
    pub const CHECKSUM: Code = Code("MPCE-E170");
    /// `DecodeRefusal`: see its variant.
    pub const FRAME_TOO_LARGE: Code = Code("MPCE-E171");
    /// `DecodeRefusal`: see its variant.
    pub const BAD_UTF8: Code = Code("MPCE-E172");
    /// `DecodeRefusal`: see its variant.
    pub const INT_OVER_JS_SAFE: Code = Code("MPCE-E173");

    // E174–E188: admission and integrity
    /// A parent is neither known nor in the update.
    pub const MISSING_DEPS: Code = Code("MPCE-E174");
    /// Parents form a cycle.
    pub const CYCLE: Code = Code("MPCE-E175");
    /// A known `(agent, seq)` with different content.
    pub const EQUIVOCATION: Code = Code("MPCE-E176");
    /// New events from an agent the connection doesn't own.
    pub const FOREIGN_AGENT: Code = Code("MPCE-E177");
    /// Overlapping `(agent, seq)` ranges inside an update, or a partial overlap with known
    /// ranges.
    pub const OVERLAPPING_RANGES: Code = Code("MPCE-E178");
    /// A seq or lamport would pass 2^53 − 1, the JS-safe cap: in the update, or
    /// for a child of an event already at lamport 2^53 − 1.
    pub const COUNTER_OVERFLOW: Code = Code("MPCE-E179");
    /// Agent 0, or over 2^53 − 1.
    pub const BAD_AGENT: Code = Code("MPCE-E180");
    /// A lamport that isn't 1 + its parents' maximum.
    pub const BAD_LAMPORT: Code = Code("MPCE-E181");
    /// The update's base is too old for inline integration: re-base it.
    pub const BASE_TOO_OLD: Code = Code("MPCE-E182");
    /// Reserved: this crate never raises it (a frontier from another store epoch: resync).
    pub const OTHER_EPOCH: Code = Code("MPCE-E183");
    /// Provenance from outside the host: an update carrying provenance is refused at every
    /// admission; only the host's own edits stamp it.
    pub const CLIENT_PROVENANCE: Code = Code("MPCE-E184");
    /// Reserved: this crate never raises it (a receipt for a send that never happened, or an
    /// explicit receipt going back; [`super::Refusal::FalseReceipt`]).
    pub const FALSE_RECEIPT: Code = Code("MPCE-E185");
    /// Reserved: this crate never raises it (a drop in an update whose admission doesn't allow
    /// drops).
    pub const DROP_NOT_ALLOWED: Code = Code("MPCE-E186");
    /// A purge in a client's update; only the host purges ([`crate::api::Engine::purge`]).
    pub const PURGE_NOT_ALLOWED: Code = Code("MPCE-E196");
    /// The stability frontier was asked to move backwards.
    pub const STABLE_REGRESS: Code = Code("MPCE-E187");
    /// The stability frontier was asked to hold a part of a change: no apply-order prefix does, on
    /// any replica, so the host's S was computed wrongly (S falls at change ends, so the door's
    /// trim below S lands on a change boundary on every replica). Also a load's S record inside a
    /// change.
    pub const STABLE_PART_OF_CHANGE: Code = Code("MPCE-E573");
    /// A checked update applied to another replica than the one that checked it.
    pub const WRONG_REPLICA: Code = Code("MPCE-E188");
    /// An agent forked its own line: an event `(a, s)` whose agent's previous event
    /// `(a, s − 1)` is not in its causal past, so two events of one agent would be concurrent.
    pub const AGENT_LINE_FORK: Code = Code("MPCE-E195");
    /// A change names more than one parent on one agent's line: decided from the update alone,
    /// S-free, at the door, a store's write check and a load, step 1 of the one order; the first
    /// four-digit code.
    /// See [`super::Refusal::next_step`].
    pub const OWN_LINE_PARENTS: Code = Code("MPCE-E1000");
    /// An op naming an element (an origin, a delete or purge target) that isn't in the op's own
    /// causal past, at seq granularity.
    pub const REF_NOT_IN_PAST: Code = Code("MPCE-E199");

    // E189–E194: edit and schema checks
    /// An offset off a scalar boundary or past the end.
    pub const BAD_OFFSET: Code = Code("MPCE-E189");
    /// Hunks unsorted, overlapping or reversed.
    pub const BAD_HUNKS: Code = Code("MPCE-E190");
    /// No such root in the schema.
    pub const NO_ROOT: Code = Code("MPCE-E191");
    /// The root is another kind.
    pub const WRONG_KIND: Code = Code("MPCE-E192");
    /// The host's schema hook refused op `index`.
    pub const SCHEMA_REJECT: Code = Code("MPCE-E193");
    /// A schema with a bad, duplicate or reserved root name.
    pub const BAD_SCHEMA: Code = Code("MPCE-E194");

    // E260–E299: history, positions, snapshots
    /// A version or an event this replica doesn't hold.
    pub const UNKNOWN_VERSION: Code = Code("MPCE-E260");
    /// A change ID this replica doesn't hold.
    pub const UNKNOWN_CHANGE: Code = Code("MPCE-E261");
    /// History before this point was compacted away.
    pub const HISTORY_COMPACTED: Code = Code("MPCE-E262");
    /// A history read or encoding that needs the history in memory, asked of a
    /// document whose history is not resident (it lives in the host's store): use the `_from`
    /// form with the store's records. Never a partial answer.
    pub const HISTORY_NOT_RESIDENT: Code = Code("MPCE-E263");
    /// A relayed update whose base lacks part of S (or that needs the graph below a compacted
    /// prefix). See [`super::Refusal::BelowStable`].
    pub const BELOW_STABLE: Code = Code("MPCE-E264");
    /// A forged right child: a right child of a collapsed element (or of
    /// the root while any element is collapsed) that already has a right child below the
    /// compacted part C. A creator whose state holds C never makes one (FugueMax makes a right
    /// child only of a left origin with none), and every admitted update's base holds C: so the
    /// op is forged, and a compacted replica (which no longer has the tree below C) could place
    /// it differently from an uncompacted one. Refused on every replica, nothing applied.
    pub const FORGED_RIGHT_CHILD: Code = Code("MPCE-E265");
    /// A forged left child: a left child of a collapsed element whose left origin is
    /// not the nearest collapsed element before it with a right child below C (the root, with no
    /// collapsed element before it), or, as defence in depth, an element
    /// with a left child below C. No creator whose state holds C makes one. Refused on every
    /// replica, nothing applied.
    pub const FORGED_LEFT_CHILD: Code = Code("MPCE-E266");
    /// A relative position of another root, or malformed.
    pub const BAD_POSITION: Code = Code("MPCE-E280");

    // E560–E599: store
    /// A newer store format than this build reads.
    pub const STORE_NEWER: Code = Code("MPCE-E560");
    /// A record failed its checksum or structure: quarantine (after a host's crash part-way
    /// through writing a purge, open the copy of the store from before the purge and run the purge
    /// again).
    pub const STORE_CORRUPT: Code = Code("MPCE-E561");
    /// The last record is incomplete: the records before it are valid. After a host's crash
    /// part-way through writing a purge, open the copy of the store from before the purge and run
    /// the purge again (truncating could drop a record written before the purge); after a crash
    /// while appending that record, truncate the store there; otherwise restore it.
    pub const STORE_TORN: Code = Code("MPCE-E562");
    /// Records decode but break a load-time invariant. After a host's crash part-way through
    /// writing a purge, open the copy of the store from before the purge and run the purge again;
    /// otherwise quarantine.
    pub const LOAD_CHECK: Code = Code("MPCE-E563");
    /// A restored checkpoint change's lamport exceeds every value its parents allow: the readable
    /// parents' lamports + 1 and, for a parent compacted below its prefix's kept changes, the
    /// prefix's lamport ceiling + 1 (a four-digit code). See [`super::Refusal::next_step`].
    pub const CHECKPOINT_LAMPORT_ABOVE_CEILING: Code = Code("MPCE-E1002");
    /// A schema with a movable-list or map root, which 0.0.1 doesn't open (the engine's backstop
    /// to the host's schema check). Not produced since: such a schema opens in every build. The
    /// code and its variant stay, so a host matching it still builds. See
    /// [`super::Refusal::next_step`].
    pub const ROOT_KIND_NOT_NATIVE: Code = Code("MPCE-E1003");
    /// With `unstable-multi-writer`: a call that exchanges updates with other replicas (`check_update`, `check_update_parts`,
    /// `apply`, `apply_without_hunks`, `set_stable`, `encode_version_vector`, `encode_diff*`,
    /// `encode_since*`) on a document open in single-replica mode (`Config::single_replica`):
    /// it is the only replica, and its stable point follows its head. Nothing
    /// changed. Class: call, not retryable. See [`super::Refusal::next_step`].
    pub const SINGLE_REPLICA_MODE: Code = Code("MPCE-E1008");
    /// A cut (`cut`, `checkpoint_cut`) or an `adopt_cut` on a document in single-replica mode whose
    /// S isn't at its head: a fork at an earlier version before its first commit or a load in the
    /// mode. Nothing was cut or adopted. Class: call, not
    /// retryable as is. See [`super::Refusal::next_step`].
    pub const STABLE_NOT_AT_HEAD: Code = Code("MPCE-E1013");
    /// The engine can't write the document's checkpoint within the limits in force:
    /// its text part (always one record) is over
    /// `record_bytes`, or one run of its text (one author's text typed in order) is over
    /// `string_bytes_per_op`; the cause is typed ([`super::CheckpointLimit`]). Nothing was written
    /// or adopted; the document is unchanged. Class: store/limit, not retryable.
    pub const CHECKPOINT_OVER_LIMIT: Code = Code("MPCE-E1010");
    /// A load, or a call that takes a record (it reads the store's last one, which another document
    /// may have written under higher limits), under limits lower than the document was stored with:
    /// a record is whole (its header
    /// gives exactly the bytes the store handed over, its checksum is right) and longer than
    /// `record_bytes`, or it holds one string longer than `string_bytes_per_op` and decodes without
    /// that limit. The limit, its value and the size needed are named. Nothing was opened or changed,
    /// and nothing is damaged: a record that fails any of this is `MPCE-E561`. Class: host, not
    /// retryable as is (raise the limit named). See [`super::Refusal::next_step`].
    pub const STORE_RECORD_OVER_LIMIT: Code = Code("MPCE-E1083");
    /// The Swap: a cut's off-thread build, staged read-back or catch-up saw its `CutCancel`
    /// cancelled (a purge, for one) and exited, dropping its copy. Nothing was switched. Class:
    /// host. See [`super::Refusal::next_step`].
    pub const CUT_CANCELLED: Code = Code("MPCE-E1082");
    /// The Swap: the staged new generation, loaded back from the staged bytes, did not load, loaded
    /// with S behind its head, or did not match the pre-encode state (cut-state digest, version,
    /// applied position). Nothing was switched. Staged records that did not load may be the host's
    /// own store read failing: the host checks its store first, and once it reads cleanly retries
    /// the step or resumes the purge; otherwise a fault to report, never a retry loop. Class: host.
    /// See [`super::Refusal::next_step`].
    pub const CUT_READBACK_FAILED: Code = Code("MPCE-E1084");
    /// The Swap: too many records arrived since the last catch-up for the switch; nothing was
    /// taken from the built cut. Class: host, retryable. See [`super::Refusal::next_step`].
    pub const CUT_DELTA_TOO_LARGE: Code = Code("MPCE-E1085");
    /// The Swap: too many changes lie above S to swap within the hold bound; nothing was taken
    /// from the built cut. Class: host, retryable. See [`super::Refusal::next_step`].
    pub const CUT_SWAP_DEFERRED: Code = Code("MPCE-E1086");
    /// The Swap: no longer returned. An engine version before multi-writer target-S compaction
    /// refused `prepare_cut` on a multi-writer document (not single-replica mode) with it, up
    /// front, before any work. This version cuts a multi-writer document (its build compacts the
    /// copy to the target S). The code stays registered and is never reused. Class: host. See
    /// [`super::Refusal::next_step`].
    pub const CUT_MULTI_WRITER_UNSUPPORTED: Code = Code("MPCE-E1087");
    /// Another document changed this document's store after this one last read or wrote it:
    /// the store has records past this document's last one,
    /// or its last record isn't the one this document holds there. Asked by every call that takes
    /// a record (`edit_as`, `purge`, `rewrite_after`, `adopt_cut`, and with `unstable-multi-writer` `apply` and
    /// `set_stable`) before
    /// anything is taken: nothing was written and the document is unchanged; the edit is still the
    /// caller's. Class: store, not retryable as is
    /// (reload, then make the change again). See [`super::Refusal::next_step`].
    pub const STORE_MOVED: Code = Code("MPCE-E1018");
    /// Keys whose digest key or store secret is weak: all zeros, one byte repeated, or one of the
    /// engine's own test keys (the easy path's `Keys::from_bytes` refuses them too). The
    /// part is named ([`super::KeyPart`]), never its bytes. Nothing was made. Class: call, not
    /// retryable with the same keys. See [`super::Refusal::next_step`].
    pub const WEAK_STORE_KEY: Code = Code("MPCE-E1019");
    /// The operating system's random source failed while the easy path made a document's keys.
    /// Nothing was created. Class: environment, retryable. See
    /// [`super::Refusal::next_step`].
    pub const OS_RANDOM_UNAVAILABLE: Code = Code("MPCE-E1020");
    /// `MPCE-E1039`: a store whose record
    /// 1, a checkpoint (`checkpoint`, `checkpoint_parts`), is sealed over the checkpoint's own
    /// header (`Engine::checkpoint_header`, with the cut generation's tag) while its record 0 is a
    /// new store's `header_record()`: the host paired the two. Asked on the load's failure path
    /// only, once record 1's MAC has failed; anything else failing there stays `E567`. Not a tamper
    /// signal. Short: "a checkpoint was paired with a new store's header: write
    /// checkpoint_header() as record 0". Class: store, not retryable as is.
    pub const CHECKPOINT_PAIRED_WITH_NEW_STORE_HEADER: Code = Code("MPCE-E1039");
    /// `MPCE-E1040`: a store saved in single-replica
    /// form (record 1 a checkpoint whose graph section is version 4: no per-writer history for its
    /// floored agents) loaded with `single_replica` false (`Engine::load`), or a document on such a
    /// store asked to leave the mode (`Engine::leave_single_replica`, feature
    /// `unstable-multi-writer`). Nothing was changed. Short: "a single-replica store can't take
    /// multiple writers". Class: store, not retryable. See [`super::Refusal::next_step`].
    pub const SINGLE_REPLICA_STORE: Code = Code("MPCE-E1040");
    /// `MPCE-E1041` (feature `unstable-history-archive` only): this store keeps a history
    /// archive and none was given, or the archive holds no segment
    /// for a position below the live store's base ([`super::Refusal::ArchiveMissing`],
    /// `archive::ArchiveRefusal::Missing`). Nothing was read. Short: "this store keeps a history
    /// archive, and none was given; nothing was read".
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_MISSING: Code = Code("MPCE-E1041");
    /// `MPCE-E1042` (feature only): the history archive's
    /// bytes end inside a segment, not in the one shape an archiving crash leaves
    /// (`archive::ArchiveRefusal::Torn`). Nothing was truncated or read.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_TORN: Code = Code("MPCE-E1042");
    /// `MPCE-E1043` (feature only): the history archive, or a segment's
    /// record 0, names another store (`archive::ArchiveRefusal::OtherStore`). Nothing was read.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_OTHER_STORE: Code = Code("MPCE-E1043");
    /// `MPCE-E1044` (feature only): the history archive
    /// holds less than the store names (`archive::ArchiveRefusal::Behind`). Nothing was read.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_BEHIND: Code = Code("MPCE-E1044");
    /// `MPCE-E1045` (feature only): the history archive holds more than the store names
    /// (`archive::ArchiveRefusal::Ahead`). Nothing was truncated or read.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_AHEAD: Code = Code("MPCE-E1045");
    /// `MPCE-E1046` (feature only): a history archive segment's link doesn't
    /// verify, a security signal (`archive::ArchiveRefusal::SegmentMac`; the store's analogue is
    /// [`RECORD_MAC`]). Nothing was read past it.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_SEGMENT_MAC: Code = Code("MPCE-E1046");
    /// `MPCE-E1049` (feature only): `checkpoint_cut` on a store that
    /// keeps a history archive (required bit 6), or with `Config::with_history_archive(true)`:
    /// it drops every change below its new base and hands the host no segment, so this store's
    /// history is cut only by the archiving cut (`cut`, then `adopt_cut`)
    /// ([`super::Refusal::ArchivingCutRequired`]). Nothing was written. Short: "this store keeps
    /// a history archive; cut its history with the archiving cut, which hands the host the
    /// segment to keep".
    /// Raised also by `checkpoint_header` there (the record 0 of an uncut
    /// new generation; a twin's too), asked first; a fork at an earlier version starts unarchived.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVING_CUT_REQUIRED: Code = Code("MPCE-E1049");
    /// `MPCE-E1070` (feature only): a purge finished rewriting the history archive and the live
    /// store didn't switch (`archive::ArchiveRefusal::PurgeIncomplete`). Nothing was opened.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_PURGE_INCOMPLETE: Code = Code("MPCE-E1070");
    /// `MPCE-E1079` (feature only): the history archive moved to a sound,
    /// strictly newer state after the `archive::ArchiveRead` was opened (a cut, a merge, a branch
    /// or a purge), judged against the live store's current anchor (`archive::ArchiveRefusal::Moved`).
    /// Nothing is damaged and nothing was changed: open the history again.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_READ_MOVED: Code = Code("MPCE-E1079");
    /// `MPCE-E1080` (feature only; it replaces the retired `MPCE-E1047`): a plain `purge` or
    /// `rewrite_after` on a store that keeps a history archive (required bit 6), which would
    /// leave the content in the archive ([`super::Refusal::ArchivingPurgeRequired`]). Nothing was
    /// erased: the archive purge (`HistoryArchive::start_purge`) reaches both.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVING_PURGE_REQUIRED: Code = Code("MPCE-E1080");
    /// `MPCE-E1081` (feature only): a cut (`cut`, `adopt_cut`, `prepare_cut`, `stage_cut`) or an
    /// archive append (`SealedCut::place`, `SealedCut::append_to`, `PlacedCut::append_piece`)
    /// asked for while a purge of the history archive is in progress (a `0x09` `PurgePending` in
    /// the live store), or with a cut sealed or placed before a purge started
    /// ([`super::Refusal::ArchivePurgeInProgress`]). A reader (`HistoryArchive::read`) opens beside
    /// one and hides what it erases. Retryable;
    /// nothing was cut, archived or changed. Live edits and `set_stable` go on.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_PURGE_IN_PROGRESS: Code = Code("MPCE-E1081");
    /// `MPCE-E1088` (feature only): an archive purge (`HistoryArchive::start_purge`,
    /// `start_rewrite_after`, `prepare_pending_purge`) on a store whose record 0 has required
    /// bit 6 clear ([`super::Refusal::ArchiveNotStarted`]). Nothing was erased: a store without a
    /// history archive is purged by the plain purge.
    #[cfg(feature = "unstable-history-archive")]
    pub const ARCHIVE_NOT_STARTED: Code = Code("MPCE-E1088");
    /// `MPCE-E1089` (feature only): a purge on a store that keeps a history archive needs more than
    /// a limit in force allows, a limit lower than the one its records were written under
    /// ([`super::Refusal::PurgeNeedsLimit`]). Nothing was erased and nothing was switched. The
    /// variant says whether the purge had started, the size enough for all of it, and what a host
    /// shows. Never seen under limits that were not lowered.
    #[cfg(feature = "unstable-history-archive")]
    pub const PURGE_NEEDS_LIMIT: Code = Code("MPCE-E1089");
    /// `MPCE-E1052`: the easy path's
    /// `TextDoc::set_pacing` asked for a pause longer than `easy::MAX_PAUSE_MS`. Nothing was
    /// changed: the pacing is as it was. Class: call, not retryable as is. See
    /// [`super::Refusal::next_step`].
    pub const PAUSE_OVER_BOUND: Code = Code("MPCE-E1052");
    /// `MPCE-E1053`: an easy-path edit
    /// that would take the edits waiting to be stored past their bound (`TextDoc::set_pending_bound`)
    /// while the last store of them was refused: saves are failing, tell the person. The refusal
    /// carries that store's refusal. Nothing was taken; every earlier edit is still in the text.
    /// Class: store, retryable once a store succeeds. See [`super::Refusal::next_step`].
    pub const EASY_PENDING_FULL: Code = Code("MPCE-E1053");
    /// `MPCE-E1054`: the easy path's `TextDoc::set_pending_bound` asked
    /// for a bound over its cap (`easy::MAX_PENDING_BYTES`, `easy::MAX_PENDING_HUNKS`). Nothing was
    /// changed: the bound is as it was. Class: call, not retryable as is. See
    /// [`super::Refusal::next_step`].
    pub const PENDING_BOUND_OVER_CAP: Code = Code("MPCE-E1054");
    /// Records written by another engine (the header's engine field).
    pub const WRONG_ENGINE: Code = Code("MPCE-E564");
    /// A checkpoint over several records is cut short or out of order: fewer
    /// part records than record 1 says, a part out of order, or a part record anywhere else.
    pub const CHECKPOINT_INCOMPLETE: Code = Code("MPCE-E565");
    /// No store secret is configured, so this store can't seal a checkpoint. Next step: The host
    /// supplies the store's secret and keeps it outside the store; pass it on every open. Never
    /// make a new secret for a store that has native records. (`Config::with_store_secret`.)
    pub const STORE_SECRET_MISSING: Code = Code("MPCE-E566");
    /// A checkpoint's MAC doesn't verify under this store's key. The header's check values have
    /// already passed (a wrong secret is `E571` at record 0), so this checkpoint was changed, or
    /// written into this store from another. Next step: quarantine it and resync from a peer.
    pub const CHECKPOINT_MAC: Code = Code("MPCE-E567");
    /// The store's header says it was written under another secret, whatever its records hold, so
    /// nothing is read and nothing changes. `Refusal::next_step` says what to do.
    pub const STORE_KEYS_WRONG: Code = Code("MPCE-E571");
    /// A write's own check of the record it makes failed (the store re-checks every appended
    /// change by the load rules, as a relay's): the update passed admission but not that check, an
    /// engine bug. Nothing was written. The check includes the
    /// record's walk against its load ceiling (`FLOOR + 16·len` walk units). `Refusal::next_step` says
    /// what to do.
    pub const APPEND_FAILS_LOAD_RULES: Code = Code("MPCE-E574");
    /// `adopt_cut` with a purge since the cut's position, or one whose rewrite isn't finished:
    /// nothing changed. Next step: finish the rewrite, then cut again from a new fork.
    pub const CUT_PURGE_PENDING: Code = Code("MPCE-E568");
    /// With `unstable-multi-writer`: `apply` checked again because the state moved, and the update now resends a change whose
    /// digest is still owed, which takes the host's records: nothing changed. Next step:
    /// `check_update` again.
    pub const RECHECK_NEEDS_CHECK: Code = Code("MPCE-E569");
    /// With `unstable-multi-writer`, `check_update`: the update resends changes whose owed digests would take more of the host's
    /// records to recompute than the update's own bound allows: nothing changed. Next step:
    /// `settle_digests`, then `check_update` again, which reads no record.
    pub const RESEND_NEEDS_SETTLE: Code = Code("MPCE-E570");
    /// A record's walk at load passed its ceiling, and the load stopped there: its append allowance,
    /// `FLOOR + 16·len` walk units, or the host's raise (`Config::load_walk_per_record`, clamped at
    /// `erase::LOAD_WALK_RAISE_MAX`), whichever is more. Not corruption: the host may load again with a
    /// raise, and cut straight after.
    pub const LOAD_WALK_CEILING: Code = Code("MPCE-E572");
    /// A record's MAC in a stamped-log store (HMAC-SHA-256 truncated to 16 B over the record and
    /// its link: link_0 = HMAC(key, "kessel-crdt/record-link/v1" ‖ record 0), link_j = HMAC(key, link_{j-1} ‖ j),
    /// MAC_j = HMAC(key, record_j ‖ link_{j-1}); a purge re-seals only the records it rewrote),
    /// or a compaction marker's MAC or un-purge list, doesn't verify under the store's key, or the
    /// S record a log record names is missing: an edited, removed or reordered record inside the
    /// log, or one taken back from before a purge; or a host's crash part-way through writing a
    /// purge whose record, rewrites and marker it didn't write as one atomic step. Nothing is loaded
    /// past it. A dropped tail is undetectable without an external anchor. Next step: if the host
    /// crashed part-way through writing a purge, open the copy of the store from before the purge
    /// and run the purge again; otherwise check the store secret, quarantine the store, or resync
    /// from a peer.
    pub const RECORD_MAC: Code = Code("MPCE-E575");
    /// An S record whose frontier doesn't cover the previous S record's (S went backwards),
    /// under a valid MAC: checked at write and at load; nothing is written or loaded past it.
    pub const STABLE_RECORD_REGRESSED: Code = Code("MPCE-E576");
    /// A record kind the header's feature bits don't allow: a plain log record (`0x01`) in a
    /// stamped-log store (required bit 3), or a stamped log record (`0x06`) or S record (`0x07`)
    /// in a store without it. Nothing is loaded past it.
    pub const RECORD_KIND_MISMATCH: Code = Code("MPCE-E577");
    /// A store without required bit 3 (`FEATURE_REQUIRED_STAMPED_LOG`), refused at record 0 by a
    /// release build: no release writes such a store. Next step: recreate it or resync from a
    /// peer; never repair it.
    pub const UNSTAMPED_STORE_REFUSED: Code = Code("MPCE-E578");
    /// A stamped log record's S-record index names no valid earlier S record (including 0, "no
    /// S yet", after an S record exists). Nothing is loaded or written past it.
    pub const S_INDEX_INVALID: Code = Code("MPCE-E579");
    /// A call that takes the host's store while the store lacks the latest S record the engine
    /// returned (a change's or a purge's `stable_record`, or with `unstable-multi-writer`
    /// `Engine::set_stable`'s; the store holds no record at its index): `edit_as`, `purge`,
    /// `rewrite_after` and `adopt_cut` check it first, and with the feature `check_update`, `apply`
    /// and `set_stable` too. Nothing was admitted or taken. Next step: append that S record, then
    /// retry.
    pub const S_RECORD_MISSING: Code = Code("MPCE-E580");
    /// A cut whose adoption would drop an S record that a record it keeps still names:
    /// nothing was adopted or written. An engine bug. Next step: the checkpoint must
    /// keep every S record its kept log records name; report it.
    pub const CHECKPOINT_DROPS_S_RECORD: Code = Code("MPCE-E581");
    /// The host's nonce for a new store's record 0 (`Config::with_store_nonce` for a new document,
    /// `Engine::fork`'s for a fork) is missing, all zero, or equal to (the first 16 bytes of) a key
    /// it comes with, the digest key or the store secret, or, for a fork, equal to its parent's
    /// own nonce: nothing was created (the engine draws no randomness).
    /// Uniqueness per store is the host's duty; the engine checks only these. Next step: pass a
    /// fresh random 16-byte nonce with the store's keys.
    pub const STORE_NONCE_INVALID: Code = Code("MPCE-E582");
    /// A head-changing call while a purge's, a relayed purge's or an adopted cut's new generation
    /// isn't switched in (the token is unreleased). Nothing taken. A refusal that stays true after
    /// the switch wins (`MPCE-E568` for a cut from before the purge).
    pub const PURGE_SWITCH_PENDING: Code = Code("MPCE-E584");
    /// `Engine::generation_switched` given a token that isn't this document's open window: another
    /// document's, already released, or unknown. A host bug, not a pending window. Nothing changed;
    /// this document's own window, if any, stays open.
    pub const SWITCH_TOKEN_MISMATCH: Code = Code("MPCE-E585");

    // E660–E699: erasure
    /// A purge with no spans, or with a span that names no runs or a run of length zero.
    pub const PURGE_EMPTY: Code = Code("MPCE-E660");
    /// A purge span naming elements this replica doesn't hold.
    pub const PURGE_UNKNOWN: Code = Code("MPCE-E661");

    // E860–E879: structured ops (and E970, allocated in the limits range)
    /// An insert reuses a key in its causal past.
    pub const KEY_REUSED: Code = Code("MPCE-E860");
    /// A key never inserted (in the op's causal past).
    pub const UNKNOWN_KEY: Code = Code("MPCE-E861");
    /// An anchor whose drop is in the op's causal past.
    pub const ANCHOR_DROPPED: Code = Code("MPCE-E862");
    /// An element anchored next to itself.
    pub const SELF_ANCHOR: Code = Code("MPCE-E863");
    /// A drop or a restore of a live element; only a deleted element can be dropped or restored.
    pub const DROP_LIVE: Code = Code("MPCE-E864");
    /// A key or map key that breaks the key rules.
    pub const BAD_KEY: Code = Code("MPCE-E865");
    /// A local op on an element whose drop is in its causal past.
    pub const TARGET_DROPPED: Code = Code("MPCE-E866");
    /// a **re-based** insert (its LWW key below its lamport) reusing a key that every
    /// insert of it in the op's causal past made concurrently with the author (each such insert's
    /// lamport ≥ the op's key, so its author can't have seen it): `E860` caused by the re-base's
    /// overstated past, not by the author. A host may report it as "key reused
    /// concurrently".
    pub const KEY_REUSED_CONCURRENTLY: Code = Code("MPCE-E867");
    /// a **re-based** anchored move whose anchor's every drop in the op's causal past
    /// was made concurrently with the author (lamport ≥ the op's key): `E862` caused by the
    /// re-base, "anchor removed concurrently".
    pub const ANCHOR_DROPPED_CONCURRENTLY: Code = Code("MPCE-E868");
    /// an undel's covered set names more than [`crate::structured::MAX_UNDEL_COVER`]
    /// deletes. See [`super::Refusal::next_step`].
    pub const UNDEL_COVER_TOO_LARGE: Code = Code("MPCE-E869");
    /// a client's restore doesn't carry the set its host computes (the sync layer, from the
    /// op's exact base), or leaves out a delete of its author's own line (the engine's client
    /// admission), or names a delete of nothing a local restore may cover.
    pub const RESTORE_COVER_MISMATCH: Code = Code("MPCE-E970");

    // E960–E999: limits, internal
    /// The caller's work budget is spent.
    pub const BUDGET: Code = Code("MPCE-E960");
    /// A client's update would take `Engine::doc_bytes` past `Limits::live_doc_bytes`; nothing
    /// changed. Client admission only: a peer, a relay, a host's own edit and a load are metered
    /// (`Meter::doc_bytes_above_budget`), never refused for it.
    ///
    /// **Path-dependent by design**: doc_bytes always equals a recount of
    /// what *this* store holds; a cut re-bases it (deleted text the checkpoint doesn't keep no longer
    /// counts), so a reload after a cut can change how much room a document has, and an `MPCE-E961`
    /// verdict can differ between a cut-loaded and a replayed host. E961 is client-only, so this never
    /// splits replicas.
    ///
    /// **For a host:** when the document is full and much of it is deleted, a cut now is the way to make
    /// room, as far as the stable point allows.
    pub const DOC_TOO_LARGE: Code = Code("MPCE-E961");
    /// Too many live snapshots of one document.
    pub const SNAPSHOT_CAP: Code = Code("MPCE-E962");
    /// Resident merge state at its ceiling: back-pressure the clients. A client's
    /// update only: a peer's update, a relay, a
    /// host's own change and a load are metered (`Meter::resident_above_cap`), never refused for it.
    pub const RESIDENT_CAP: Code = Code("MPCE-E963");
    /// A purge while read snapshots are live: the host drains its snapshot
    /// jobs first. Snapshots are never revoked mid-read.
    pub const SNAPSHOTS_LIVE: Code = Code("MPCE-E964");
    /// A change over a limit of this side (`Limits::events_per_update`, `frame_bytes`,
    /// `string_bytes_per_op`, `record_bytes`, ...): one made here whose update or store record would
    /// pass it (every receiver and this store's own load would refuse it), or an update that arrived
    /// whose store record would. Refused whole, never split, nothing stored or applied. Also
    /// `Engine::checkpoint` when the checkpoint takes more than one record
    /// (`checkpoint_part_bytes`): nothing was made.
    pub const CHANGE_TOO_LARGE: Code = Code("MPCE-E980");
    /// An outbound single-frame update (`encode_state`, and with `unstable-multi-writer` `encode_diff` and
    /// `encode_since`, and their `_from` forms) over `Limits::frame_bytes`, or past the
    /// door's causal-past limits (K, L_T, L_E), refused at the sender before encoding: nothing was
    /// sent or changed. The cause is typed ([`super::OutboundCause`]). Class: limit.
    pub const OUTBOUND_FRAME_TOO_LARGE: Code = Code("MPCE-E982");
    /// The single-frame (kind-2) version vector can't hold this document's vector (over
    /// `Limits::vv_part_limit`): nothing was sent. Class: limit.
    pub const VV_TOO_LARGE: Code = Code("MPCE-E983");
    /// A received version-vector frame (a kind-4 part, or a kind-2 vector) over the receiver's
    /// `Limits::vv_part_limit` (`FLOOR.vv_part_bytes` at valid limits), or a limits hint over its
    /// fixed size: refused, nothing changed. Class: limit.
    pub const VV_REFUSED: Code = Code("MPCE-E984");
    /// A `Limits` field below `Limits::FLOOR` (outside test builds): the document
    /// isn't made or loaded. Class: call.
    pub const LIMITS_BELOW_FLOOR: Code = Code("MPCE-E985");
    /// With `unstable-multi-writer`: `check_update_parts` got an empty slice, an admission other than relay or peer for two
    /// parts or more, or parts that break the request rule: nothing changed. Class: call, not
    /// retryable.
    pub const REQUEST_MALFORMED: Code = Code("MPCE-E986");
    /// The part size a checkpoint is cut at (`checkpoint_part_bytes`, at least
    /// `min_part_bytes`, at most `record_bytes`) is below the largest single entry the limits
    /// admit (`checkpoint_entry_part_bytes`): the document isn't made or loaded. Class: call.
    pub const PART_CAP_BELOW_ENTRY: Code = Code("MPCE-E987");
    /// An internal invariant broke: a bug. Nothing was applied; the host reloads the
    /// document from its store.
    pub const INVARIANT: Code = Code("MPCE-E990");
    /// A merge run that doesn't fold: no other new run of its update names it as a parent (its
    /// parents need not be pairwise concurrent).
    pub const MERGE_NOT_A_FOLD: Code = Code("MPCE-E995");
    /// A relay's or peer's update whose causal-past check needs more than the per-update limits
    /// allow: `K` distinct external sets
    /// walked (the candidates'), `L_T` word operations of the named-target sweep (every run),
    /// `L_E` the work of building the candidates' external sets, each
    /// counted from the update alone before any walk, the same on every replica; or `P` the
    /// distinct external sets of a part's content runs (64), the encoder's
    /// count of the part, which the door reads with the replica's held events (the same sets on
    /// every part an encoder emits).
    /// Nothing changed. Class: limit, not retryable as is. See [`super::Refusal::next_step`].
    pub const CAUSAL_CHECK_OVER_LIMIT: Code = Code("MPCE-E997");

    /// Every allocated code, append-only: a new code goes at the end, and none is ever removed
    /// or reused. The test below holds this list to the constants above and to every variant's
    /// [`super::Refusal::code`], so a new code can't be forgotten.
    pub const ALL: &[Code] = &[
        TRUNCATED,
        NON_CANONICAL,
        TRAILING_BYTES,
        UNKNOWN_FIELD,
        COUNT_OVER_BOUND,
        TOO_DEEP,
        AMPLIFICATION,
        BAD_MAGIC,
        CHECKSUM,
        FRAME_TOO_LARGE,
        BAD_UTF8,
        INT_OVER_JS_SAFE,
        MISSING_DEPS,
        CYCLE,
        EQUIVOCATION,
        FOREIGN_AGENT,
        OVERLAPPING_RANGES,
        COUNTER_OVERFLOW,
        BAD_AGENT,
        BAD_LAMPORT,
        BASE_TOO_OLD,
        OTHER_EPOCH,
        CLIENT_PROVENANCE,
        FALSE_RECEIPT,
        DROP_NOT_ALLOWED,
        PURGE_NOT_ALLOWED,
        STABLE_REGRESS,
        STABLE_PART_OF_CHANGE,
        WRONG_REPLICA,
        AGENT_LINE_FORK,
        REF_NOT_IN_PAST,
        BAD_OFFSET,
        BAD_HUNKS,
        NO_ROOT,
        WRONG_KIND,
        SCHEMA_REJECT,
        BAD_SCHEMA,
        UNKNOWN_VERSION,
        UNKNOWN_CHANGE,
        HISTORY_COMPACTED,
        HISTORY_NOT_RESIDENT,
        BELOW_STABLE,
        BAD_POSITION,
        STORE_NEWER,
        STORE_CORRUPT,
        STORE_TORN,
        LOAD_CHECK,
        WRONG_ENGINE,
        CHECKPOINT_INCOMPLETE,
        STORE_SECRET_MISSING,
        STORE_KEYS_WRONG,
        APPEND_FAILS_LOAD_RULES,
        CHECKPOINT_MAC,
        CUT_PURGE_PENDING,
        RECHECK_NEEDS_CHECK,
        RESEND_NEEDS_SETTLE,
        LOAD_WALK_CEILING,
        PURGE_EMPTY,
        PURGE_UNKNOWN,
        KEY_REUSED,
        UNKNOWN_KEY,
        ANCHOR_DROPPED,
        SELF_ANCHOR,
        DROP_LIVE,
        BAD_KEY,
        TARGET_DROPPED,
        KEY_REUSED_CONCURRENTLY,
        ANCHOR_DROPPED_CONCURRENTLY,
        BUDGET,
        DOC_TOO_LARGE,
        SNAPSHOT_CAP,
        RESIDENT_CAP,
        SNAPSHOTS_LIVE,
        CHANGE_TOO_LARGE,
        INVARIANT,
        UNDEL_COVER_TOO_LARGE,
        RESTORE_COVER_MISMATCH,
        FORGED_RIGHT_CHILD,
        FORGED_LEFT_CHILD,
        RECORD_MAC,
        STABLE_RECORD_REGRESSED,
        RECORD_KIND_MISMATCH,
        UNSTAMPED_STORE_REFUSED,
        S_INDEX_INVALID,
        S_RECORD_MISSING,
        CHECKPOINT_DROPS_S_RECORD,
        STORE_NONCE_INVALID,
        PURGE_SWITCH_PENDING,
        SWITCH_TOKEN_MISMATCH,
        OUTBOUND_FRAME_TOO_LARGE,
        VV_TOO_LARGE,
        VV_REFUSED,
        LIMITS_BELOW_FLOOR,
        REQUEST_MALFORMED,
        PART_CAP_BELOW_ENTRY,
        MERGE_NOT_A_FOLD,
        CAUSAL_CHECK_OVER_LIMIT,
        OWN_LINE_PARENTS,
        CHECKPOINT_LAMPORT_ABOVE_CEILING,
        ROOT_KIND_NOT_NATIVE,
        SINGLE_REPLICA_MODE,
        STABLE_NOT_AT_HEAD,
        CHECKPOINT_OVER_LIMIT,
        STORE_MOVED,
        WEAK_STORE_KEY,
        OS_RANDOM_UNAVAILABLE,
        CHECKPOINT_PAIRED_WITH_NEW_STORE_HEADER,
        SINGLE_REPLICA_STORE,
        STORE_RECORD_OVER_LIMIT,
        CUT_CANCELLED,
        CUT_READBACK_FAILED,
        CUT_DELTA_TOO_LARGE,
        CUT_SWAP_DEFERRED,
        CUT_MULTI_WRITER_UNSUPPORTED,
        // the history archive's codes, with its feature only
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_MISSING,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_TORN,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_OTHER_STORE,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_BEHIND,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_AHEAD,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_SEGMENT_MAC,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVING_CUT_REQUIRED,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_PURGE_INCOMPLETE,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVING_PURGE_REQUIRED,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_PURGE_IN_PROGRESS,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_NOT_STARTED,
        #[cfg(feature = "unstable-history-archive")]
        PURGE_NEEDS_LIMIT,
        #[cfg(feature = "unstable-history-archive")]
        ARCHIVE_READ_MOVED,
        PAUSE_OVER_BOUND,
        EASY_PENDING_FULL,
        PENDING_BOUND_OVER_CAP,
    ];

    /// What a client does about each code: one row per class, in the order of [`RefusalClass`],
    /// every code of [`ALL`] in exactly one. This is the only place a code's class is written
    /// ([`Code::class`] reads it).
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise.
    #[cfg(feature = "unstable-multi-writer")]
    pub const CLASSES: &[(RefusalClass, &[Code])] = &[
        (
            RefusalClass::Wait,
            &[BUDGET, RESIDENT_CAP, PURGE_SWITCH_PENDING],
        ),
        (
            RefusalClass::EditSkipped,
            &[KEY_REUSED_CONCURRENTLY, ANCHOR_DROPPED_CONCURRENTLY],
        ),
        (
            RefusalClass::CallRefused,
            &[
                FRAME_TOO_LARGE,
                BAD_OFFSET,
                BAD_HUNKS,
                NO_ROOT,
                WRONG_KIND,
                SCHEMA_REJECT,
                BAD_SCHEMA,
                BAD_POSITION,
                KEY_REUSED,
                UNKNOWN_KEY,
                ANCHOR_DROPPED,
                SELF_ANCHOR,
                DROP_LIVE,
                BAD_KEY,
                TARGET_DROPPED,
                UNDEL_COVER_TOO_LARGE,
                CHANGE_TOO_LARGE,
                PAUSE_OVER_BOUND,
                EASY_PENDING_FULL,
                PENDING_BOUND_OVER_CAP,
            ],
        ),
        (
            RefusalClass::Resync,
            &[
                MISSING_DEPS,
                BASE_TOO_OLD,
                BELOW_STABLE,
                OTHER_EPOCH,
                UNKNOWN_VERSION,
                UNKNOWN_CHANGE,
                // damaged on the way
                TRUNCATED,
                TRAILING_BYTES,
                BAD_MAGIC,
                CHECKSUM,
                // a newer engine on the other side
                UNKNOWN_FIELD,
                // send again: in smaller parts, or from the state
                VV_REFUSED,
                CAUSAL_CHECK_OVER_LIMIT,
                APPEND_FAILS_LOAD_RULES,
            ],
        ),
        (RefusalClass::Parked, &[DOC_TOO_LARGE]),
        (
            RefusalClass::Quarantine,
            &[
                NON_CANONICAL,
                COUNT_OVER_BOUND,
                TOO_DEEP,
                AMPLIFICATION,
                BAD_UTF8,
                INT_OVER_JS_SAFE,
                CYCLE,
                EQUIVOCATION,
                FOREIGN_AGENT,
                OVERLAPPING_RANGES,
                COUNTER_OVERFLOW,
                BAD_AGENT,
                BAD_LAMPORT,
                CLIENT_PROVENANCE,
                DROP_NOT_ALLOWED,
                AGENT_LINE_FORK,
                PURGE_NOT_ALLOWED,
                REF_NOT_IN_PAST,
                FORGED_RIGHT_CHILD,
                FORGED_LEFT_CHILD,
                RESTORE_COVER_MISMATCH,
                MERGE_NOT_A_FOLD,
                OWN_LINE_PARENTS,
            ],
        ),
        (
            RefusalClass::HostSide,
            &[
                ROOT_KIND_NOT_NATIVE,
                // a receipt is no edit: the numbering of sends is at fault
                FALSE_RECEIPT,
                STABLE_REGRESS,
                HISTORY_COMPACTED,
                HISTORY_NOT_RESIDENT,
                STORE_NEWER,
                STORE_CORRUPT,
                STORE_TORN,
                LOAD_CHECK,
                WRONG_ENGINE,
                CHECKPOINT_INCOMPLETE,
                STORE_SECRET_MISSING,
                CHECKPOINT_MAC,
                CUT_PURGE_PENDING,
                RECHECK_NEEDS_CHECK,
                RESEND_NEEDS_SETTLE,
                STORE_KEYS_WRONG,
                LOAD_WALK_CEILING,
                STABLE_PART_OF_CHANGE,
                RECORD_MAC,
                STABLE_RECORD_REGRESSED,
                RECORD_KIND_MISMATCH,
                UNSTAMPED_STORE_REFUSED,
                S_INDEX_INVALID,
                S_RECORD_MISSING,
                CHECKPOINT_DROPS_S_RECORD,
                STORE_NONCE_INVALID,
                SWITCH_TOKEN_MISMATCH,
                PURGE_EMPTY,
                PURGE_UNKNOWN,
                SNAPSHOT_CAP,
                SNAPSHOTS_LIVE,
                INVARIANT,
                CHECKPOINT_LAMPORT_ABOVE_CEILING,
                SINGLE_REPLICA_MODE,
                STABLE_NOT_AT_HEAD,
                CHECKPOINT_PAIRED_WITH_NEW_STORE_HEADER,
                SINGLE_REPLICA_STORE,
                STORE_MOVED,
                WEAK_STORE_KEY,
                OS_RANDOM_UNAVAILABLE,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_MISSING,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_TORN,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_OTHER_STORE,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_BEHIND,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_AHEAD,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_SEGMENT_MAC,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVING_CUT_REQUIRED,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_READ_MOVED,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_PURGE_INCOMPLETE,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVING_PURGE_REQUIRED,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_PURGE_IN_PROGRESS,
                #[cfg(feature = "unstable-history-archive")]
                ARCHIVE_NOT_STARTED,
                #[cfg(feature = "unstable-history-archive")]
                PURGE_NEEDS_LIMIT,
                WRONG_REPLICA,
                OUTBOUND_FRAME_TOO_LARGE,
                VV_TOO_LARGE,
                LIMITS_BELOW_FLOOR,
                REQUEST_MALFORMED,
                PART_CAP_BELOW_ENTRY,
                CHECKPOINT_OVER_LIMIT,
                STORE_RECORD_OVER_LIMIT,
                // the Swap's five: host calls, as every cut code
                CUT_CANCELLED,
                CUT_READBACK_FAILED,
                CUT_DELTA_TOO_LARGE,
                CUT_SWAP_DEFERRED,
                CUT_MULTI_WRITER_UNSUPPORTED,
            ],
        ),
    ];
}

/// The text placements' limit asked of one run alone, as `MPCE-E997` names it
/// ([`Refusal::CausalCheckOverLimit`]): its next step is not the other limits'.
pub(crate) const PLACE_RUN_LIMIT: &str = "placement_run";

/// Why an outbound single frame is refused (`MPCE-E982`): hosts branch on it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutboundCause {
    /// Over `Limits::frame_bytes`, or over another limit on what one frame holds
    /// (`Limits::events_per_update`, `string_bytes_per_op`, the decoder's allocation budget).
    FrameBytes,
    /// Past the door's placement bound: `inserts` text
    /// insert segments at `place_seg_bound` each over the placement cap of `bytes` wire bytes,
    /// which every receiver refuses (`MPCE-E997`, limit `placement`). The parts form cuts it.
    Placement {
        /// The frame's text insert segments.
        inserts: u64,
        /// The frame's wire bytes.
        bytes: u64,
    },
    /// Past a limit of the door's causal-past check (`MPCE-E997` at a receiver), counted from the
    /// frame alone.
    Causal {
        /// Which limit.
        limit: CausalLimit,
        /// The frame's count (for `LE`, where the count stopped: past the limit).
        value: u64,
        /// The limit.
        max: u64,
    },
}

/// The remedy for a purge refused at `MPCE-E980` bound `checkpoint`
/// ([`Refusal::ChangeTooLarge`]): hosts branch on it, and its next step says the same.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Remedy {
    /// Not a purge's checkpoint refusal: every other bound.
    NotApplicable,
    /// A cut first makes room: record 1 as a cut would write it now, with this purge's erasure,
    /// is within `record_bytes`. Cut, then purge again.
    CutFirst,
    /// A cut first does not make room: this document cannot delete that text for good until the
    /// store format splits text into parts.
    NeedsNewerFormat,
    /// Not known where the refusal was made, so no route is named: only that nothing was erased
    /// and that this document's checkpoint would be too large for one record. `rewrite_after`
    /// gives it (the purge already applied, its rewrite pending: a cut can't be adopted until
    /// that rewrite finishes, `MPCE-E568`, so whether a cut first makes room isn't computed
    /// there), and `purge` where an earlier purge's rewrite is still pending or the cut it
    /// measures refuses.
    NotKnownHere,
}

/// Which key of a document's keys is weak: named, never
/// shown.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyPart {
    /// The digest key.
    DigestKey,
    /// The store secret.
    StoreSecret,
}

/// Why a checkpoint can't be written. Non-exhaustive: a store
/// format that splits the checkpoint may retire or add a cause.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointLimit {
    /// The text part (always one record) is over `Limits::record_bytes`.
    RecordBytes {
        /// The record's bytes.
        bytes: u64,
        /// `record_bytes`.
        limit: u64,
    },
    /// One run of the text (one author's text typed in order, whatever its changes) is over
    /// `Limits::string_bytes_per_op`.
    PieceBytes {
        /// The run's text, in UTF-8 bytes.
        bytes: u64,
        /// `string_bytes_per_op`.
        limit: u64,
    },
}

/// A causal-past check limit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalLimit {
    /// `K`: the distinct external sets walked (16).
    ExternalSets,
    /// `L_T`: the named-target sweep's word operations (2^24).
    TargetSweepOps,
    /// `L_E`: the work of building the candidates' external sets (2^18).
    ExternalSetWork,
    /// `P`: the distinct external sets of a part's content runs (64).
    PartExternalSets,
}

/// Why a merge run doesn't fold (`MPCE-E995`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotAFold {
    /// One of its parents is in another's past. **No longer issued**: a merge's causal past is its parents' union and its lamport their maximum
    /// \+ 1, so a parent below another changes neither. Kept so code matching it still builds.
    ParentsNotConcurrent,
    /// No other new run of its update names it as a parent: a merge that leads nowhere.
    NotFollowed,
}

/// Which walk's bound fault a [`Refusal::WalkBoundExceeded`] is.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkBoundSite {
    /// Step 9's walk at the door.
    DoorWalk,
    /// Step 9's walk at the store's write check (the append test).
    StoreWriteWalk,
    /// Step 9's walk in a load's replay.
    LoadReplayWalk,
    /// A record's raw walk past its ceiling.
    RecordCeiling,
    /// The per-content-run S walk (the door's per-run S check).
    PerRunStableWalk,
    /// A text placement whose counted work (sibling probes, descent steps, tour reads at their
    /// charge) passed its charge on this replica (M = 1). The counted work reads this replica's own
    /// representation, so ON A BUG this refusal can differ by replica; that is accepted because it
    /// fires only when the proof is wrong, like step 9's
    /// bound fault on local pops. Surfaced as E990, a bound fault: report it.
    PlacementOverCharge,
}

/// What a refused call did before it refused: the host charges both to the sender's rate limit
/// ([`Refusal::work_spent`]). **Accounting, never part of a verdict:** `local_walk_units`
/// is replica-local, so compare two replicas' refusals with [`Refusal::same_verdict`], never `==`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkSpent {
    /// The deterministic part: `units(n, d, m)`, the same on every replica holding the same state,
    /// with `d` the exact crossed count when step 9's walk or cut ran, the count of changes the walk
    /// can't jump over when step 9 refused before it, `0` when step 9 wasn't reached; plus the
    /// frame-only work charged before it ran (the NotFollowed scan, over the frame's parent references).
    pub units: u64,
    /// The raw pops of step 9's walk, in walk units: replica-local (it reads this replica's
    /// representation and S), for rate limiting only, never a verdict.
    pub local_walk_units: u64,
}

impl WorkSpent {
    /// No work.
    pub const ZERO: WorkSpent = WorkSpent {
        units: 0,
        local_walk_units: 0,
    };

    /// Everything the host charges.
    pub fn total(&self) -> u64 {
        self.units.saturating_add(self.local_walk_units)
    }
}

/// How the Swap's staged read-back failed ([`Refusal::CutReadbackFailed`], `MPCE-E1084`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutReadbackReason {
    /// The staged records did not load: the load's own refusal. A record the host's store gave no
    /// bytes for (a [`crate::history::RecordSource`] read of `None`, as a failed read of its disk
    /// gives) is one: its next step sends the host to check its store first, then retry the step or
    /// resume the purge once it reads cleanly.
    Load(Box<crate::erase::LoadFailure>),
    /// They loaded with S behind their head.
    StableBehindHead,
    /// They loaded to another state than the pre-encode copy's (cut-state digest, version or
    /// applied position).
    StateMismatch,
}

/// A refusal: what was refused and why. Nothing was applied.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The bytes failed the door (`MPCE-E162`–`E173`): input refused on decode, or, from an
    /// encoder, output its own decode-back refused (every encoder decodes what it wrote, so an
    /// encoder returns these too: a part or record over a bound under the limits in force).
    Decode(DecodeRefusal),
    /// `MPCE-E174`. The next step: send the missing changes first, or
    /// resync from state ([`Refusal::next_step`]).
    MissingDeps {
        /// The first missing parent.
        missing: EventId,
    },
    /// `MPCE-E175`.
    Cycle,
    /// `MPCE-E176`: reported to the host as well as refused.
    Equivocation {
        /// The event whose content differs.
        event: EventId,
    },
    /// `MPCE-E177`.
    ForeignAgent {
        /// The connection's agent.
        allowed: AgentId,
        /// The agent found.
        found: AgentId,
    },
    /// `MPCE-E178`.
    OverlappingRanges {
        /// Where.
        at: EventId,
    },
    /// `MPCE-E179`.
    CounterOverflow,
    /// `MPCE-E180`.
    BadAgent,
    /// `MPCE-E181`. Replicas agree on admit or refuse. When bytes have two faults, the first found may
    /// differ with compaction, so a host must not branch on E181 versus E182.
    BadLamport {
        /// The event.
        event: EventId,
    },
    /// `MPCE-E182`: the host re-bases it or sends it to the job path. Replicas agree on admit
    /// or refuse. When bytes have two faults, the first found may differ with compaction, so a host must
    /// not branch on E181 versus E182. The next step: the rebase path of
    /// `MPCE-E264` ([`Refusal::next_step`]).
    BaseTooOld {
        /// How far behind, in runs.
        runs_behind: u64,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E183` (reserved: this crate never raises it).
    OtherEpoch,
    /// `MPCE-E184`.
    ClientProvenance {
        /// The event carrying it.
        event: EventId,
    },
    /// `MPCE-E185` (reserved: this crate never raises it): a receipt naming a send-seq that was
    /// never sent to that peer, or an explicit receipt below the last one. Nothing was recorded.
    FalseReceipt {
        /// The send-seq named.
        seq: u64,
    },
    /// `MPCE-E186` (reserved: this crate never raises it).
    DropNotAllowed,
    /// `MPCE-E196`: a client's update carries a purge (a host verb). Nothing was applied.
    PurgeNotAllowed,
    /// `MPCE-E187`.
    StableRegress,
    /// `MPCE-E573`: S would hold a part of a change; S doesn't move and nothing changes.
    /// The unit of S is a run: an edit of many places is written as several, and S may stand
    /// between two of them. An edit is kept, shown and undone whole, wherever S stands. The history
    /// and cuts go by whole records, so no entry and no undo is ever split by it.
    StablePartOfChange,
    /// `MPCE-E188`.
    WrongReplica,
    /// `MPCE-E195`.
    AgentLineFork {
        /// The event whose agent's previous event is not in its past.
        event: EventId,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E1000`: a change names more than one parent on one agent's line; nothing changed.
    OwnLineParents {
        /// The change's first event.
        event: EventId,
        /// The work done before refusing ([`Refusal::work_spent`]): zero at the door (step 1 of
        /// the check order, before any door work) and at a load; the check's and apply's work at
        /// a store's write check inside apply.
        spent: WorkSpent,
    },
    /// `MPCE-E199`: an op names an element outside its own causal past.
    RefNotInPast {
        /// The element named.
        event: EventId,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E189`.
    BadOffset {
        /// The offset.
        offset: usize,
    },
    /// `MPCE-E190`.
    BadHunks,
    /// `MPCE-E191`.
    NoRoot {
        /// The root asked for.
        root: String,
    },
    /// `MPCE-E192`.
    WrongKind {
        /// The root.
        root: String,
    },
    /// `MPCE-E193`: the host's schema hook refused op `index` of the batch.
    SchemaReject {
        /// The root.
        root: String,
        /// The op's index in its edit.
        index: usize,
        /// The hook's reason (the host's words, never input bytes).
        reason: String,
    },
    /// `MPCE-E194`.
    BadSchema,
    /// `MPCE-E260`.
    UnknownVersion,
    /// `MPCE-E261`.
    UnknownChange,
    /// `MPCE-E262`.
    HistoryCompacted,
    /// `MPCE-E263`: the history isn't resident in memory. An encode's `_from` form reads the
    /// host's store instead; a fork at an earlier version has no `_from` form. A snapshot keeps
    /// no history: its history reads go to the document, with the host's store.
    HistoryNotResident,
    /// `MPCE-E264`: a relayed update whose base lacks part of the stability frontier S. Not a legal
    /// update on any replica, whether it has compacted or not, so an answer never depends on how S got
    /// here. The peer resyncs from state.
    BelowStable {
        /// One of S's events the update's base lacks, or a compacted one it needed.
        event: EventId,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E265`: a forged right child of a collapsed element.
    ForgedRightChild {
        /// The refused element.
        event: EventId,
    },
    /// `MPCE-E266`: a forged left child of a collapsed element.
    ForgedLeftChild {
        /// The refused element.
        event: EventId,
    },
    /// `MPCE-E280`.
    BadPosition,
    /// `MPCE-E560`.
    StoreNewer {
        /// The format found.
        found: u16,
    },
    /// `MPCE-E560` too: the store header sets required feature bits this
    /// build doesn't know, so the store needs a newer engine. The format number is this
    /// build's; the bits are the ones it lacks (a host's debugging aid, never input bytes).
    StoreNewerFeatures {
        /// The unknown required feature bits, as a mask.
        unknown_required: u64,
    },
    /// `MPCE-E560` too (feature `unstable-history-archive` only): a live store's record whose MAC
    /// verifies holds a version or flag bit this build doesn't know, so an authentic record from
    /// a newer engine; the field is named (a host's debugging aid, never input bytes). The same
    /// bytes with a MAC that fails are damage, [`Refusal::StoreCorrupt`]. Nothing was opened.
    #[cfg(feature = "unstable-history-archive")]
    StoreNewerField {
        /// The record.
        record: RecordIndex,
        /// The field, by its name in the format register.
        field: &'static str,
    },
    /// `MPCE-E561`: damage only. An entry that fails the door (its checksum, its structure),
    /// holds no record or more than one, or can't be read. A whole, undamaged record over a limit
    /// in force is never this: it names the limit, [`Refusal::StoreRecordOverLimit`], wherever it
    /// is met (a load, or a read back of a record the store took).
    ///
    /// A record the host's store gives no bytes for (a [`crate::history::RecordSource`] read of
    /// `None`, as a failed read of its disk gives) is this too: the host checks its own store first.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "At a step of an archive purge (`ArchivePurgeJob::finish_build`,",
        doc = "`BuiltArchivePurge::catch_up`, `HistoryArchive::stage_purge`) the purge stays hidden,",
        doc = "is never erased, and finishes when it is resumed after the read works again."
    )]
    StoreCorrupt {
        /// The record.
        record: RecordIndex,
    },
    /// `MPCE-E1083`: the document is whole, and one of its stored records is over a limit in force
    /// ([`codes::STORE_RECORD_OVER_LIMIT`]); nothing was opened or changed. Wherever a good record
    /// over a limit is met, at the load or on a read back of a record the store took, it is this
    /// and never [`Refusal::StoreCorrupt`] (`MPCE-E561`), which means damage only.
    StoreRecordOverLimit {
        /// The record.
        record: RecordIndex,
        /// The `Limits` field: `"record_bytes"` or `"string_bytes_per_op"`.
        limit: &'static str,
        /// That limit's value in force.
        value: u64,
        /// The least value this record opens under: its own length, or its longest string's.
        needed: u64,
    },
    /// `MPCE-E1082`: the Swap's build, staged read-back or catch-up saw its
    /// [`crate::history::CutCancel`] cancelled and exited, dropping its copy
    /// ([`codes::CUT_CANCELLED`]). Nothing was switched; the document is unchanged.
    CutCancelled,
    /// `MPCE-E1084`: the Swap's staged new generation, loaded back from the staged bytes, failed
    /// ([`codes::CUT_READBACK_FAILED`]): the reason says how. Nothing was switched; the document is
    /// unchanged, and a purge in progress stays hidden and is not erased. When the staged records
    /// did not load ([`CutReadbackReason::Load`]), the host checks its own store first, since a
    /// failed store read shows up here, and once it reads cleanly retries the step or resumes the
    /// purge; if the store is sound it is a fault to report. Otherwise a fault to report, never
    /// retried in a loop.
    CutReadbackFailed {
        /// How the read-back failed.
        reason: CutReadbackReason,
    },
    /// `MPCE-E1085`: more records arrived since the built cut's last catch-up than the switch
    /// takes under the lock ([`codes::CUT_DELTA_TOO_LARGE`]); nothing was taken from the built cut.
    CutDeltaTooLarge {
        /// The records not yet caught up.
        remaining: u64,
        /// The most the switch takes.
        limit: u64,
    },
    /// `MPCE-E1086`: more changes lie above S than the switch's hold bound takes
    /// ([`codes::CUT_SWAP_DEFERRED`]); nothing was taken from the built cut.
    CutSwapDeferred {
        /// The changes above S.
        changes_above_s: u64,
        /// The most the hold takes.
        limit: u64,
    },
    /// `MPCE-E1087` ([`codes::CUT_MULTI_WRITER_UNSUPPORTED`]): no longer returned. An engine
    /// version before multi-writer target-S compaction refused
    /// [`crate::api::Engine::prepare_cut`] on a multi-writer document (not single-replica mode)
    /// with it, up front, nothing made or switched. This version cuts a multi-writer document
    /// (the Swap's target-S compaction). The code stays registered and is never reused.
    CutMultiWriterUnsupported,
    /// `MPCE-E562`.
    StoreTorn {
        /// The torn record.
        record: RecordIndex,
    },
    /// `MPCE-E563`: a stored record breaks a load-time rule. One of them: a checkpoint whose graph
    /// section is version 2 or later stands under a header without required bit 4
    /// (`CHECKPOINT_FLOOR`), which that version needs.
    LoadCheck {
        /// The record whose events broke it.
        record: RecordIndex,
    },
    /// `MPCE-E1002`: a restored checkpoint change's lamport is above what its parents allow
    /// ([`codes::CHECKPOINT_LAMPORT_ABOVE_CEILING`]); nothing was loaded.
    CheckpointLamportAboveCeiling {
        /// The checkpoint record.
        record: RecordIndex,
    },
    /// `MPCE-E1003`: the schema has a movable-list or map root, which 0.0.1 doesn't open
    /// ([`codes::ROOT_KIND_NOT_NATIVE`]); nothing was made or opened. Not produced since 0.0.1.
    RootKindNotNative {
        /// The first such root, by name.
        root: String,
    },
    /// `MPCE-E1008`: a sync call on a document open in single-replica mode
    /// ([`codes::SINGLE_REPLICA_MODE`]); nothing was read, charged or changed.
    SingleReplicaMode,
    /// `MPCE-E1040`: this store was saved in single-replica form
    /// (record 1's graph section version 4), so it can't take other replicas' changes: a load with
    /// `single_replica` false, or `leave_single_replica` ([`codes::SINGLE_REPLICA_STORE`]); nothing
    /// was changed.
    SingleReplicaStore,
    /// `MPCE-E1041` (feature
    /// `unstable-history-archive` only): a history read below the base of a store that keeps a
    /// history archive, which the live document can't serve ([`codes::ARCHIVE_MISSING`]); nothing
    /// was read. Its history is read through the archive.
    #[cfg(feature = "unstable-history-archive")]
    ArchiveMissing,
    /// `MPCE-E1080` (feature `unstable-history-archive` only): a plain `purge` or `rewrite_after`
    /// on a store that keeps a history archive (required bit 6), which would leave the content in
    /// the archive ([`codes::ARCHIVING_PURGE_REQUIRED`]); nothing was erased. Purge it through
    /// `HistoryArchive::start_purge`.
    #[cfg(feature = "unstable-history-archive")]
    ArchivingPurgeRequired,
    /// `MPCE-E1081` (feature `unstable-history-archive` only): a cut, a Swap or an archive
    /// append while a purge of the history archive is in progress, or of a cut sealed or placed
    /// before a purge started
    /// ([`codes::ARCHIVE_PURGE_IN_PROGRESS`]); retryable, nothing was cut, archived or changed.
    #[cfg(feature = "unstable-history-archive")]
    ArchivePurgeInProgress,
    /// `MPCE-E1088` (feature `unstable-history-archive` only): an archive purge on a store
    /// whose record 0 has required bit 6 clear ([`codes::ARCHIVE_NOT_STARTED`]); nothing was
    /// erased. Purge it with the plain purge.
    #[cfg(feature = "unstable-history-archive")]
    ArchiveNotStarted,
    /// `MPCE-E1089` (feature `unstable-history-archive` only): a purge on a store that keeps a
    /// history archive needs a record longer than a limit in force allows, a limit lower than the
    /// one the store was written under ([`codes::PURGE_NEEDS_LIMIT`]). Nothing was erased and
    /// nothing was switched. The document opens, reads and takes edits as ever.
    ///
    /// Open the document with [`crate::codec::Limits::with_record_bytes`] at `needed` or more, which
    /// raises `archive_record_bytes` with it: one raise is enough for the whole purge.
    #[cfg(feature = "unstable-history-archive")]
    PurgeNeedsLimit {
        /// The `Limits` field to raise: always `"record_bytes"`.
        limit: &'static str,
        /// That limit's value in force.
        value: u64,
        /// The size that is enough: from the job for the whole purge, from
        /// `HistoryArchive::start_purge` for the live checkpoint, the one record it judges.
        ///
        /// Never smaller than what is needed, and it can be larger: the live store keeps one size
        /// for all its log records that need more, and once a cut dropped some of them it may be
        /// the size of one that is gone. Raising to it is enough either way.
        needed: u64,
        /// Whether the purge had started.
        ///
        /// - `true`, from `ArchivePurgeJob`: the purge is in progress and waits. Its text is hidden
        ///   on every read and still stored. A host shows it as removed from view and **not yet
        ///   erased**, and goes on with the purge once the limit is raised.
        /// - `false`, from `HistoryArchive::start_purge`: nothing happened. The text is still shown.
        ///   A host shows that the purge wasn't done.
        started: bool,
    },
    /// `MPCE-E1049` (feature `unstable-history-archive` only):
    /// `checkpoint_cut` on a store that keeps a history archive, or with
    /// `Config::with_history_archive(true)`, which would drop history below its new base with no
    /// segment for the host to keep ([`codes::ARCHIVING_CUT_REQUIRED`]); nothing was written. Cut
    /// with the archiving cut instead.
    /// Also `checkpoint_header` there: the record 0 of an uncut new
    /// generation; nothing was made.
    #[cfg(feature = "unstable-history-archive")]
    ArchivingCutRequired,
    /// `MPCE-E1013`: a cut or adopt on a single-replica document whose S
    /// isn't at its head ([`codes::STABLE_NOT_AT_HEAD`]); nothing was cut or adopted.
    StableNotAtHead,
    /// `MPCE-E1018`: another document changed this document's store
    /// ([`codes::STORE_MOVED`]); nothing was written and the document is unchanged.
    StoreMoved {
        /// The first record where the store and this document differ: this document's record
        /// count when the store has more, else the store's last record.
        record: RecordIndex,
    },
    /// `MPCE-E1010`: the document's checkpoint is over a limit in force
    /// ([`codes::CHECKPOINT_OVER_LIMIT`]); nothing was written or adopted, and the document keeps
    /// working from its log.
    CheckpointOverLimit {
        /// Which limit, and by how much.
        cause: CheckpointLimit,
    },
    /// `MPCE-E1019`: the store key is weak ([`codes::WEAK_STORE_KEY`]).
    /// The digest key or the store secret is all zeros, a single repeated byte, or a known test
    /// key, so it protects nothing; nothing was made.
    WeakStoreKey {
        /// Which key (never its bytes).
        part: KeyPart,
    },
    /// `MPCE-E1020`: the operating system's random source failed
    /// ([`codes::OS_RANDOM_UNAVAILABLE`]); nothing was created.
    OsRandomUnavailable,
    /// `MPCE-E1052`: the easy path's pause asked for is longer than
    /// its bound ([`codes::PAUSE_OVER_BOUND`]); nothing was changed, the pacing is as it was.
    PauseOverBound,
    /// `MPCE-E1053`: saves are failing, tell the
    /// person. The easy path's edits waiting to be stored have reached their bound and the last
    /// store of them was refused with `last_save` ([`codes::EASY_PENDING_FULL`]); nothing was
    /// taken, and every earlier edit is still in the text. Fix what `last_save` names, then save.
    EasyPendingFull {
        /// The refusal the last store of the waiting edits met.
        last_save: Box<Refusal>,
    },
    /// `MPCE-E1054`: the easy path's bound on edits waiting to be
    /// stored asked for is over its cap ([`codes::PENDING_BOUND_OVER_CAP`]); nothing was changed,
    /// the bound is as it was.
    PendingBoundOverCap,
    /// `MPCE-E564`.
    WrongEngine,
    /// `MPCE-E565`: a checkpoint's records are incomplete or out of order; the
    /// load's valid prefix is the header alone.
    CheckpointIncomplete {
        /// The record where the next part was due.
        record: RecordIndex,
    },
    /// `MPCE-E566`: no store secret is configured: no store is created or opened, and nothing is
    /// sealed. Set it with `Config::with_store_secret`.
    StoreSecretMissing,
    /// `MPCE-E571` `store_keys_wrong`: the store was written under another secret or digest key
    /// (its header's key check or secret check value is another key's); nothing is read and nothing
    /// changes. Check the host's keys. A store written before 0.0.1 reads this too (its records
    /// are sealed under the older domain separators). (An absent check value, all zero, is a
    /// malformed header: `MPCE-E563`.) Renamed from `StoreSecretWrong`.
    StoreKeysWrong,
    /// `MPCE-E574`: the store's check of the record a write makes refused it, at the append or, with
    /// `unstable-multi-writer`, in advance at `check_update` / `apply` (the walk against the record's ceiling); nothing was applied or written. An internal-consistency failure: the
    /// user-facing refusal for a walk past its budget is `MPCE-E960`.
    AppendFailsLoadRules {
        /// The record the write would have made (the index it would take).
        record: RecordIndex,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E567`: a checkpoint's MAC doesn't verify under this store's key, the header's check
    /// values having passed: it was changed, or came from another store.
    CheckpointMac {
        /// The checkpoint's record.
        record: RecordIndex,
    },
    /// `MPCE-E1039`: record 1's checkpoint verifies only under its own
    /// header (`Engine::checkpoint_header`), not under the store's record 0, a new store's
    /// `header_record()` ([`codes::CHECKPOINT_PAIRED_WITH_NEW_STORE_HEADER`]); nothing was opened.
    CheckpointPairedWithNewStoreHeader {
        /// The checkpoint's record (1).
        record: RecordIndex,
    },
    /// `MPCE-E568`: a step prepared earlier (`adopt_cut`) with a purge since its position, or a purge
    /// whose rewrite isn't started or finished; nothing switched. Start or finish that rewrite, then
    /// start again from a fresh prepare (a cut: from a new fork).
    CutPurgePending,
    /// `MPCE-E569` (with `unstable-multi-writer`): `apply`'s recheck met a resend of a change whose digest is owed; nothing
    /// changed. Call `check_update` again.
    RecheckNeedsCheck,
    /// `MPCE-E570` (with `unstable-multi-writer`): a resend's owed digests are past the update's recompute bound; nothing changed.
    /// Call `settle_digests`, then `check_update` again.
    ResendNeedsSettle,
    /// `MPCE-E572`: a record's walk at load passed its ceiling; the load stopped there. Not corruption.
    LoadWalkCeiling {
        /// The record being admitted when it passed.
        record: RecordIndex,
    },
    /// `MPCE-E575`: a record's linked MAC (or a compaction marker's un-purge list) doesn't verify,
    /// or a log record's S record is missing: nothing is loaded past it.
    RecordMac {
        /// The record.
        record: RecordIndex,
    },
    /// `MPCE-E576`: an S record whose frontier doesn't cover the previous one's.
    StableRecordRegressed {
        /// The S record.
        record: RecordIndex,
    },
    /// `MPCE-E577`: a record kind the header's feature bits don't allow.
    RecordKindMismatch {
        /// The record.
        record: RecordIndex,
    },
    /// `MPCE-E578`: a store without required bit 3, refused at record 0 by a release build.
    UnstampedStoreRefused,
    /// `MPCE-E579`: a stamped log record's S-record index names no valid earlier S record.
    SIndexInvalid {
        /// The stamped log record.
        record: RecordIndex,
    },
    /// `MPCE-E580`: the host's store lacks the latest S record the engine returned; nothing
    /// admitted or taken.
    SRecordMissing {
        /// The S record's index.
        record: RecordIndex,
    },
    /// `MPCE-E581`: a cut would drop an S record a record it keeps names; nothing adopted.
    CheckpointDropsSRecord {
        /// The kept record (its index in the old generation) that names the dropped S record.
        record: RecordIndex,
    },
    /// `MPCE-E582`: the host's nonce for a new store (`Config::with_store_nonce`, or a fork's) is
    /// missing, all zero, or equal to (the first 16 bytes of) the digest key or the store secret,
    /// or, for a fork, equal to its parent's own nonce; nothing created. Uniqueness per store is
    /// otherwise the host's duty.
    StoreNonceInvalid,
    /// `MPCE-E584`: a head-changing call while a purge's, a relayed purge's or an adopted cut's new
    /// generation isn't switched in (the token is unreleased). Nothing taken. A refusal that stays
    /// true after the switch wins (`MPCE-E568` for a cut from before the purge).
    PurgeSwitchPending,
    /// `MPCE-E585`: `Engine::generation_switched` given a token that isn't this document's open
    /// window: another document's, already released, or unknown. A host bug, not a pending window.
    /// Nothing changed; this document's own window, if any, stays open.
    SwitchTokenMismatch,
    /// `MPCE-E660`: no spans, a span with no runs, or a run of length zero; nothing purged.
    PurgeEmpty,
    /// `MPCE-E661`: a purge's span names elements this replica doesn't hold; nothing purged.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "From `HistoryArchive::start_purge` it has already raised the purge-start counter, with",
        doc = "one effect: a cut placed before is refused `MPCE-E1081` at its next piece and is taken",
        doc = "again. The text, the records and both stores are unchanged."
    )]
    PurgeUnknown,
    /// An op on a structured root refused (`MPCE-E860`–`E868`): the change applied nothing.
    Op {
        /// The root.
        root: String,
        /// The op's index in its edit.
        index: usize,
        /// Which rule.
        code: Code,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E960`.
    ///
    /// The host knows which admission it checked with, and that decides what comes next. Every path to
    /// this code (the metered d walk, the causal-past walk's cap, the placement walk's cap) refuses an
    /// update against this replica's history, never against a state transfer, so for an
    /// `Admission::Relay` part (with `unstable-multi-writer`) the host's next step is: "Resync from state; keep pending local changes
    /// and resend them as client ops so the host re-bases them; never relay them." A client's update
    /// stays the sender's to answer.
    ///
    /// **From the door's walk budget** (step 9, the d walk's meter): a walk pops at most
    /// 2·(n + d̂‴); d̂‴ counts every change the walk can't jump over (each at its weight, max(1, its parents of another agent), plus the agents above S).
    /// So no consistent graph reaches this refusal there: it fires only when the replica's counters
    /// and its walk disagree, and each such refusal is counted in `Meter::walk_over_budget`, so a host
    /// sees a real desync instead of a quiet `MPCE-E960`. The host's next step is the same.
    Budget {
        /// Units the update needs.
        needed: u64,
        /// The work the call did before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E961`: a client's update would take `Engine::doc_bytes` past
    /// `Limits::live_doc_bytes`; nothing changed. Client admission only.
    ///
    /// **Path-dependent by design**: doc_bytes always equals a recount of
    /// what *this* store holds; a cut re-bases it (deleted text the checkpoint doesn't keep no longer
    /// counts), so a reload after a cut can change how much room a document has, and an `MPCE-E961`
    /// verdict can differ between a cut-loaded and a replayed host. E961 is client-only, so this never
    /// splits replicas.
    DocTooLarge {
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E962`.
    SnapshotCap,
    /// `MPCE-E963`: a client's update would put more than the resident cap of changes above S;
    /// nothing changed. Client admission only.
    ResidentCap {
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E964`: purge refused while read snapshots or forks are live. Nothing was purged: a
    /// local purge took nothing, and a relayed purge (an update carrying one) was not applied, so
    /// the relay keeps it and applies it again once the holders are released. Match it with
    /// `{ live, .. }`: it may gain fields.
    #[non_exhaustive]
    SnapshotsLive {
        /// How many read snapshots of this document are live.
        live: u32,
        /// How many holders through forks are live: each attached fork of this document (not
        /// detached with `Engine::into_independent`), and each snapshot or fork taken from one
        /// before it was detached, at any depth.
        forks: u32,
    },
    /// `MPCE-E980`: a change over a limit of this side: a local change past a decoder bound, or any
    /// change, made here or arrived, whose stored record would be over `record_bytes` or too near it
    /// to be written again after an erase (bound `record_bytes`; the sum is on
    /// [`crate::codec::Limits::record_bytes`]). Nothing was stored or applied. At bound
    /// `record_bytes`, `over` holds how many bytes the record and the room kept for writing it
    /// again after an erase come to past `record_bytes`.
    ///
    /// Bound `checkpoint`: a purge whose rewrite of the checkpoint (record 1, where all text lives
    /// until the store format splits text into parts) would be over `record_bytes`, refused
    /// before anything was taken; `over` holds how many bytes the rewrite, as its writer writes
    /// it, comes to past `record_bytes`, and `remedy` what makes room for the purge
    /// ([`Remedy::CutFirst`] when record 1 as a cut would write it now, with this purge's erasure,
    /// is within `record_bytes`; [`Remedy::NeedsNewerFormat`] when it isn't;
    /// [`Remedy::NotKnownHere`] where that isn't computed, as at `rewrite_after`).
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "Bound `purge_pending_parts`: a purge on a store that keeps a history archive would need",
        doc = "more than 256 records to name what it erases. From `HistoryArchive::start_purge`, at",
        doc = "this bound and every other, and from `HistoryArchive::start_rewrite_after`, it has",
        doc = "already raised the purge-start counter, with one effect: a cut placed before is refused",
        doc = "`MPCE-E1081` at its next piece and is taken again. The text, the records and both stores",
        doc = "are unchanged."
    )]
    #[non_exhaustive]
    ChangeTooLarge {
        /// Which bound (a `Limits` field name, or `checkpoint`).
        #[cfg_attr(
            feature = "unstable-history-archive",
            doc = "Or `purge_pending_parts`."
        )]
        bound: &'static str,
        /// How many bytes the change's record (at bound `checkpoint`, the rewritten checkpoint)
        /// is over `Limits::record_bytes`; `None` at every other bound.
        over: Option<u64>,
        /// At bound `checkpoint`: what makes room for the purge. [`Remedy::NotApplicable`] at
        /// every other bound.
        remedy: Remedy,
    },
    /// `MPCE-E982`: an outbound single-frame update over `frame_bytes` or past the door's
    /// causal-past limits, refused at the sender; nothing was sent or changed. The parts forms
    /// (`encode_*_parts_from`) carry it.
    OutboundFrameTooLarge {
        /// Which: the frame's bytes, or a causal-past limit (named).
        cause: OutboundCause,
    },
    /// `MPCE-E983` (with `unstable-multi-writer`): this document's version vector doesn't fit the single kind-2 frame; nothing
    /// was sent. `Engine::encode_version_vector_parts` carries it.
    VvTooLarge {
        /// The vector's entries.
        entries: u64,
    },
    /// `MPCE-E984`: a received version-vector frame over this host's `Limits::vv_part_limit`,
    /// or a limits hint over its fixed size; nothing changed. Counted from the frame alone, so
    /// the same frame is refused every time: send the vector in parts
    /// (`Engine::encode_version_vector_parts`). Its class is `Resync`, and the same refused frame
    /// twice on one connection ends it: the host closes that connection. Over the hint's fixed
    /// size, splitting doesn't help.
    VvRefused {
        /// The refused frame's index among those given.
        part: usize,
    },
    /// `MPCE-E985`: a `Limits` field below `Limits::FLOOR`, `alloc_per_input_byte` below 64, or `record_bytes` below
    /// `3 * frame_bytes + 4096`; nothing was made or loaded.
    LimitsBelowFloor {
        /// Which field (a `Limits` field name).
        field: &'static str,
    },
    /// `MPCE-E986` (with `unstable-multi-writer`): a malformed request to `check_update_parts`; nothing changed.
    RequestMalformed,
    /// `MPCE-E987`: the checkpoint part size these limits give is below the largest single
    /// entry they admit, so some admitted document's checkpoint couldn't be laid out; nothing
    /// was made or loaded.
    PartCapBelowEntry {
        /// The part size the limits give (`checkpoint_part_bytes`, at least the engine's least
        /// part, at most `record_bytes`).
        part_bytes: u64,
        /// The least part the largest single entry needs (`checkpoint_entry_part_bytes`).
        entry_bytes: u64,
    },
    /// One part of a request (`check_update_parts`, with `unstable-multi-writer`) failed the door: the decode refusal's own
    /// code (`MPCE-E162`–`E173`), with the part's index as an additive detail.
    PartDecode {
        /// The refused part's index among those given.
        part: usize,
        /// What the door said.
        refusal: DecodeRefusal,
    },
    /// `MPCE-E990`: an internal invariant broke (the detail names it; for example, a decision on an
    /// unreadable lamport in a past that lacks S): a bug. Never input bytes in the detail.
    Invariant {
        /// The broken invariant's name.
        name: &'static str,
    },
    /// `MPCE-E990`: a walk past its proven bound (step 9's walk, the store's record ceiling, the
    /// append test, the per-content-run S walk, a text placement's counted work), on a graph whose counters
    /// disagree with it. A bug, never a cost verdict, so never a sender's fault: its work is reported for the host's
    /// accounting all the same. One variant for every walk, the walk named.
    /// E990's other variant is [`Refusal::Invariant`].
    WalkBoundExceeded {
        /// Which walk went past its bound.
        site: WalkBoundSite,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E995`: a merge run that doesn't fold.
    MergeNotAFold {
        /// The merge event.
        event: EventId,
        /// Which rule it breaks.
        why: NotAFold,
        /// The work done before refusing ([`Refusal::work_spent`]).
        spent: WorkSpent,
    },
    /// `MPCE-E997`: the update is over a per-update limit. The limit is counted from the update
    /// alone, before any walk (the same on every replica), and is named; nothing changed. The same
    /// update is refused every time: split it and send the parts. Its class is
    /// `Resync`, and the same over-limit update twice on one connection ends it: the host closes
    /// that connection.
    /// Over `placement_run` alone, splitting doesn't help: set the update aside and report it.
    ///
    /// The engine's parts forms (`Change::parts`, `encode_*_parts_from`) cut by the same counts. A
    /// single run is always within the causal-past check's limits.
    CausalCheckOverLimit {
        /// Which limit. Of the causal-past check: `K` (distinct external sets walked), `L_T` (the
        /// named-target sweep's word operations), `L_E` (the work of building the candidates'
        /// external sets) or `P` (a part's distinct content-run external sets). Of the text
        /// placements: `placement` (the update's text inserts, each at the most any replica could
        /// be charged for it, against an allowance for the update's bytes), or
        /// `placement_run` (the same of one run alone, at its fewest bytes: such a run can't be split).
        limit: &'static str,
        /// The update's count (for `L_E`, where the count stopped: past the limit).
        value: u64,
        /// The limit.
        max: u64,
        /// The work done before refusing ([`Refusal::work_spent`]): the door's (the limits run
        /// after the structural steps); zero at the encoder.
        spent: WorkSpent,
    },
}

/// A structured op's next step (`MPCE-E860`–`E868`; E869 has its own arm): from a peer, group (i);
/// from this host's own edit, fix the call; a re-based op that lost a concurrent race, tell its
/// author.
fn op_next_step(code: Code) -> &'static str {
    const PEER_OR_CALL: &str = "Nothing was applied: a structured op breaks a rule (the rule's code is named). From this host's own edit: fix the call. From a peer it is malformed or forged: set it aside and report it; the person's text is kept.";
    if code == codes::KEY_REUSED_CONCURRENTLY {
        "Nothing was applied: a re-based insert reuses a key that a concurrent insert took first. Tell the op's author the key was taken concurrently; don't resend it as is."
    } else if code == codes::ANCHOR_DROPPED_CONCURRENTLY {
        "Nothing was applied: a re-based move's anchor was removed concurrently. Tell the op's author the anchor is gone; don't resend it as is."
    } else {
        PEER_OR_CALL
    }
}

impl Refusal {
    /// `Refusal::Decode(refusal)`, for hosts: no door work spent ([`Refusal::work_spent`] is
    /// [`WorkSpent::ZERO`]). The constructor a host uses for a refusal it builds itself.
    pub fn decode(refusal: DecodeRefusal) -> Refusal {
        Refusal::Decode(refusal)
    }

    /// `Refusal::MissingDeps { missing }`, for hosts: no door work spent ([`Refusal::work_spent`] is
    /// [`WorkSpent::ZERO`]).
    pub fn missing_deps(missing: EventId) -> Refusal {
        Refusal::MissingDeps { missing }
    }

    /// `Refusal::Op { root, index, code }` with `spent` [`WorkSpent::ZERO`], for hosts: no door work
    /// spent. A host building an op refusal the engine didn't hand it (a host's own test) has no work to
    /// report.
    pub fn op(root: impl Into<String>, index: usize, code: Code) -> Refusal {
        Refusal::Op {
            root: root.into(),
            index,
            code,
            spent: WorkSpent::ZERO,
        }
    }

    /// The work this refused call did: the metered refusals and those past
    /// a walk carry it; a pure decode or structural refusal reports [`WorkSpent::ZERO`] (the host charges every
    /// refused frame by its bytes at ingest). [`crate::meter::Meter::refused_work_units`]
    /// sums [`WorkSpent::total`] of what a document's door and apply refused.
    pub fn work_spent(&self) -> WorkSpent {
        match self {
            Refusal::Budget { spent, .. }
            | Refusal::ResidentCap { spent }
            | Refusal::DocTooLarge { spent }
            | Refusal::AppendFailsLoadRules { spent, .. }
            | Refusal::BelowStable { spent, .. }
            | Refusal::BaseTooOld { spent, .. }
            | Refusal::RefNotInPast { spent, .. }
            | Refusal::AgentLineFork { spent, .. }
            | Refusal::MergeNotAFold { spent, .. }
            | Refusal::Op { spent, .. }
            | Refusal::CausalCheckOverLimit { spent, .. }
            | Refusal::OwnLineParents { spent, .. }
            | Refusal::WalkBoundExceeded { spent, .. } => *spent,
            _ => WorkSpent::ZERO,
        }
    }

    /// Whether two refusals are the same verdict: everything but the work they report. **The** comparison for
    /// two replicas' refusals: `==` also compares [`WorkSpent`], which is replica-local.
    pub fn same_verdict(&self, other: &Refusal) -> bool {
        self.clone().without_spent() == other.clone().without_spent()
    }

    /// `self` with no work reported: the verdict alone, for comparing a `Result`'s refusal (the
    /// refusal an `MPCE-E1053` carries too).
    pub(crate) fn without_spent(self) -> Self {
        match self {
            Refusal::EasyPendingFull { last_save } => Refusal::EasyPendingFull {
                last_save: Box::new((*last_save).without_spent()),
            },
            r => r.with_spent(WorkSpent::ZERO),
        }
    }

    /// `self` with its work set (a no-op on a variant that carries none).
    pub(crate) fn with_spent(mut self, s: WorkSpent) -> Self {
        match &mut self {
            Refusal::Budget { spent, .. }
            | Refusal::ResidentCap { spent }
            | Refusal::DocTooLarge { spent }
            | Refusal::AppendFailsLoadRules { spent, .. }
            | Refusal::BelowStable { spent, .. }
            | Refusal::BaseTooOld { spent, .. }
            | Refusal::RefNotInPast { spent, .. }
            | Refusal::AgentLineFork { spent, .. }
            | Refusal::MergeNotAFold { spent, .. }
            | Refusal::Op { spent, .. }
            | Refusal::CausalCheckOverLimit { spent, .. }
            | Refusal::OwnLineParents { spent, .. }
            | Refusal::WalkBoundExceeded { spent, .. } => *spent = s,
            _ => {}
        }
        self
    }

    /// What a host can tell its user to do next: every refusal has one (an exhaustive match, so a
    /// new variant without a text doesn't build).
    pub fn next_step(&self) -> Option<&'static str> {
        use DecodeRefusal as D;
        match self {
            Refusal::Op { code, .. } if *code == codes::UNDEL_COVER_TOO_LARGE => Some("Nothing was applied: the row has been restored too many times (its undel cover is past the limit). Re-create the row."),
            Refusal::BelowStable { .. } => Some("Nothing was applied: the update's base lies below this replica's stable point. Resync from state; keep pending local changes and resend them as client ops so the host re-bases them; never relay them."),
            Refusal::MissingDeps { .. } => Some("Nothing was applied: this update names a change this replica doesn't hold. Send the missing changes first, or resync from state."),
            Refusal::BaseTooOld { .. } => Some("Nothing was applied: this change's base is older than the document's stable point. Resync from state; keep pending local changes and resend them as client ops so the host re-bases them."),
            // E199: every host-facing code has a next step
            Refusal::RefNotInPast { .. } => Some("Nothing was applied: the update references an event outside its own past, so it is malformed or forged. Set it aside and report it; the person's text is kept."),
            // E1002
            Refusal::CheckpointLamportAboveCeiling { .. } => Some("Nothing was restored: a checkpoint record's lamport is above the ceiling its deep compacted parent allows. Restore the checkpoint record, or restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::StoreCorrupt { .. } => Some("Nothing was opened past this record: it fails the load's checks. If this host lowered its limits, raise them again; if it releases records, check that it settled their digests first; if the host crashed part-way through writing a purge, open the copy of the store from before the purge and run the purge again; otherwise restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            // E1083, one arm a limit
            Refusal::StoreRecordOverLimit { limit: "string_bytes_per_op", .. } => Some("Nothing was opened or changed: this document has a record larger than string_bytes_per_op allows. The document isn't damaged. Open it with that limit raised to at least the size named, and keep it raised."),
            Refusal::StoreRecordOverLimit { .. } => Some("Nothing was opened or changed: this document has a record larger than record_bytes allows. The document isn't damaged. Open it with that limit raised to at least the size named, and keep it raised."),
            Refusal::StoreSecretMissing => {
                Some("Nothing was created or opened: the store's secret is missing. Restore it from where the store came from; never create a new one for an existing store.")
            }
            Refusal::StoreKeysWrong => Some(
                "Nothing was read and nothing changed: the store was written under another secret or digest key, or by an engine before 0.0.1, whose stores this version doesn't open. Check the host's keys (restore the store's own secret and digest key from where the store came from); never create new ones for an existing store. For a store written before 0.0.1, reopen the document from the host's own copy.",
            ),
            Refusal::AppendFailsLoadRules { .. } => Some(
                "Nothing was applied or written: the update passed admission but not the store's own check of the record it makes, an internal-consistency failure (an engine bug), not the sender's budget (that is MPCE-E960, the user-facing refusal). Refuse the update, keep the store, report it; resync the sender from state.",
            ),
            Refusal::RecordMac { .. } => Some("Nothing was opened past this record: its MAC doesn't verify. If the host crashed part-way through writing a purge (a purge's record, rewrites and marker must be written as one atomic step), open the copy of the store from before the purge and run the purge again. Otherwise it is a security signal (the record was changed, or the store secret is wrong): check the store secret; otherwise keep the store aside for inspection, report it, and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format. Never rebuild or repair over it automatically."),
            Refusal::StableRecordRegressed { .. } => Some("Nothing was opened past this record: the store's S went backwards. Quarantine the store and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::RecordKindMismatch { .. } => Some("Nothing was opened past this record: the store's records don't match its header. Quarantine it and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::UnstampedStoreRefused => Some("Nothing was opened: this store was made by a test or pre-release build. Never repair it: recreate it, or restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::SIndexInvalid { .. } => Some("Nothing was opened: the store's S references are inconsistent. Quarantine it and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            // E580 names the load's S record and the host's contract
            Refusal::SRecordMissing { .. } => Some("Nothing was written: an S record the engine returned hasn't been appended yet: the one set_stable returned or, in single-replica mode, the one a load wrote (the host must write LoadReport::stable_record before any other record; it keeps every record a load writes). Append it, then retry. If the S record's bytes are lost before they are written, reload the document from the host's store: S returns to the latest S record it holds, and set_stable can be called again."),
            Refusal::CheckpointDropsSRecord { .. } => Some("Nothing was written: the checkpoint drops an S record its kept log records name. The checkpoint must keep every one; this is an engine bug, report it."),
            Refusal::StoreNonceInvalid => Some("Nothing was created or opened: the store nonce is invalid. Pass a fresh random 16-byte nonce with the store's keys."),
            // E584: the purge window's barrier (worded for the cut too)
            Refusal::PurgeSwitchPending => Some("Nothing was taken: the document is being switched to its new store. Wait and send again; the host finishes the switch."),
            // E585: a release with a token that isn't this document's pending window
            Refusal::SwitchTokenMismatch => Some("Nothing was changed: this switch token is another document's, already released, or unknown. Release the token the purge or cut returned on this same document."),
            Refusal::StablePartOfChange => Some("Nothing changed: the S passed splits a change; pass an apply-order prefix of whole changes. At load: the store holds an S record that splits a change, which no released engine version writes (only a pre-E573 development build could); nothing is lost: restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::OutboundFrameTooLarge { .. } => Some("Nothing was sent or changed: this update doesn't fit one frame under frame_bytes, the limits on what one frame holds, the door's causal limits or its placement bound. Use the parts form (encode_*_parts_from)."),
            Refusal::VvTooLarge { .. } => Some("Nothing was sent: this document's version vector doesn't fit the single kind-2 frame. Send it as vv-range parts (encode_version_vector_parts)."),
            Refusal::VvRefused { .. } => Some("Nothing changed: the part is refused. The peer must re-send in parts of at most FLOOR.vv_part_bytes."),
            Refusal::LimitsBelowFloor { field: "record_bytes" } => Some("Nothing was made or loaded: record_bytes is below 3 * frame_bytes + 4,096 (12,587,008 at the least frame_bytes, 4 MiB). Raise record_bytes to at least that; documents stored with the lower one open with it too."),
            Refusal::LimitsBelowFloor { field: "alloc_per_input_byte" } => Some("Nothing was made or loaded: alloc_per_input_byte is below 64, so a document could be made whose text can't be purged afterwards, or that doesn't open again after the purge. Raise alloc_per_input_byte to at least 64, the default; a document stored under a lower value opens as it is."),
            Refusal::LimitsBelowFloor { .. } => Some("Nothing changed: a Limits field is below Limits::FLOOR (the field is named). Raise it to at least the floor."),
            Refusal::RequestMalformed => Some("Nothing changed: the request of parts is malformed. Pass every part of one answer, in order, with relay or peer admission."),
            Refusal::DocTooLarge { .. } => Some("Nothing was added: the document is full. The text is kept and goes in by itself once there's room. Deleting makes room at the document's next cut, not at once."),
            Refusal::PartCapBelowEntry { .. } => Some("Nothing was made or loaded: a part size is below the largest single checkpoint entry these limits admit. Raise checkpoint_part_bytes (and record_bytes) to at least checkpoint_entry_part_bytes, or lower string_bytes_per_op."),
            Refusal::CausalCheckOverLimit { limit, .. } if *limit == PLACE_RUN_LIMIT => Some("Nothing was applied: one run of this update is denser than any engine makes, so it can't be split. Set it aside and report it; don't send it again. The person's text is kept."),
            Refusal::CausalCheckOverLimit { .. } => Some("Nothing was applied: the update is over a per-update limit, counted from the update alone (the limit is named). Split it and send the parts, in causal order: Change::parts for an edit, encode_*_parts_from for a catch-up. Unsplit, it is refused every time."),
            Refusal::OwnLineParents { .. } => Some("Nothing changed: a change names more than one parent on one agent's line. Name only the latest parent on each agent's line. At load: the store holds a run no released engine version writes; nothing is lost: restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format. From another party: set it aside and report it; the person's text is kept."),
            Refusal::Cycle => Some("Nothing was applied: the update's parents form a cycle, so it is malformed or forged. Set it aside and report it; the person's text is kept."),
            Refusal::Equivocation { .. } => Some("Nothing was applied: the update reuses a known (agent, seq) with different content, so its author equivocated. Set it aside and report its author; the person's text is kept."),
            Refusal::ForeignAgent { .. } => Some("Nothing was applied: the update carries events of an agent this connection doesn't own. A client sends only its own agent's changes. Set it aside and report it; the person's text is kept."),
            Refusal::OverlappingRanges { .. } => Some("Nothing was applied: the update's event ranges overlap each other or partly overlap held ones, so it is malformed or forged. Set it aside and report it; the person's text is kept."),
            Refusal::CounterOverflow => Some("Nothing was applied: a seq or lamport would pass 2^53 - 1, which no honest peer reaches. Set it aside and report it; the person's text is kept."),
            Refusal::BadAgent => Some("Nothing was applied: the update names agent 0 or an agent past 2^53 - 1, so it is malformed or forged. Set it aside and report it; the person's text is kept."),
            Refusal::BadLamport { .. } => Some("Nothing was applied: a lamport isn't one past its parents' greatest, so the update is malformed or forged (don't branch on E181 versus E182: with two faults either may be found first). Set it aside and report it; the person's text is kept."),
            Refusal::ClientProvenance { .. } => Some("Nothing was applied: a client's update carries provenance, which only the host sets. Set it aside and report it; the person's text is kept."),
            Refusal::FalseReceipt { .. } => Some("Nothing was recorded: the receipt names a send that was never made to that peer, or goes below its last one. Go on without it; if this host has restarted since, number the sends to that peer anew when it next joins. An edit that came with it isn't at fault."),
            Refusal::DropNotAllowed => Some("Nothing was applied: the update carries a drop where this admission allows none. Set it aside and report it; the person's text is kept."),
            Refusal::PurgeNotAllowed => Some("Nothing was applied: a client's or peer's update carries a purge, which only the host or its own replicas issue. Set it aside and report it; the person's text is kept."),
            Refusal::AgentLineFork { .. } => Some("Nothing was applied: an agent's event doesn't have its previous event in its past, so the agent forked its own line. Set it aside and report it; the person's text is kept."),
            Refusal::ForgedRightChild { .. } => Some("Nothing was applied: the update forges a right child of a collapsed element. Set it aside and report it; the person's text is kept."),
            Refusal::ForgedLeftChild { .. } => Some("Nothing was applied: the update forges a left child of a collapsed element. Set it aside and report it; the person's text is kept."),
            Refusal::MergeNotAFold { .. } => Some("Nothing was applied: a merge run doesn't fold (the rule it breaks is named). If this host's own encoder produced it, it is an engine bug: report it with the record. From a peer it is malformed or forged: set it aside and report it; the person's text is kept."),
            // The decode codes, E162–E173, by code (for a part of a request too). They are about
            // bytes that arrived: a load reports a record that doesn't decode with the store's own
            // codes (`store::door_refusal`: `StoreTorn`, `StoreCorrupt`, `StoreNewer`,
            // `WrongEngine`), never with one of these.
            // E162, E164, E169, E170
            Refusal::Decode(
                D::Truncated { .. } | D::TrailingBytes { .. } | D::BadMagic | D::Checksum { .. },
            )
            | Refusal::PartDecode {
                refusal:
                    D::Truncated { .. } | D::TrailingBytes { .. } | D::BadMagic | D::Checksum { .. },
                ..
            } => Some("Nothing was applied: the bytes were damaged on the way. Ask the sender to send it again from what it holds. If the same error comes back, set it aside and report it; the person's text is kept."),
            // E165
            Refusal::Decode(D::UnknownField { .. })
            | Refusal::PartDecode {
                refusal: D::UnknownField { .. },
                ..
            } => Some("Nothing was applied: this comes from a newer engine than this one. Update the older side; until then the edit stays pending and nothing is lost."),
            // E165 with the field named (a purge in progress's version or flag): E165's one text
            #[cfg(feature = "unstable-history-archive")]
            Refusal::Decode(D::UnknownValue { .. })
            | Refusal::PartDecode {
                refusal: D::UnknownValue { .. },
                ..
            } => Refusal::Decode(D::UnknownField { at: 0 }).next_step(),
            // E166, E168
            Refusal::Decode(D::CountOverBound { .. } | D::Amplification)
            | Refusal::PartDecode {
                refusal: D::CountOverBound { .. } | D::Amplification,
                ..
            } => Some("Nothing was applied: this is over a limit of this side. Compare engine version and limits with the sender: if they differ, bring them into line and send again; if they're equal, set it aside and report it; the person's text is kept."),
            // E171
            Refusal::Decode(D::FrameTooLarge)
            | Refusal::PartDecode {
                refusal: D::FrameTooLarge,
                ..
            } => Some("Nothing was applied: the edit is too large for one frame. It has to be made again in smaller edits; the person's text is kept."),
            // E163, E167, E172, E173
            Refusal::Decode(_) | Refusal::PartDecode { .. } => Some("Nothing was applied: the bytes failed the decoder (the reason is named). Set them aside and report it; the person's text is kept."),
            Refusal::OtherEpoch => Some("Nothing was applied: the frontier comes from another store epoch (the store was reseeded). Resync from the host's state."),
            Refusal::UnknownVersion => Some("Nothing was read or changed: this replica doesn't hold that version or event. Sync it first, or ask a replica that holds it."),
            Refusal::UnknownChange => Some("Nothing was read or changed: this replica doesn't hold that change. Sync it first, or ask with a change it holds."),
            Refusal::HistoryCompacted => Some("Nothing was read or sent: the history before that point was compacted away, so neither a diff nor a state transfer can be made from it. To read, ask from the cut or later. To bring another replica of your own up, give it this store's records or its checkpoint, opened under the same store secret, and a writer of its own. Two copies must never write as the same writer."),
            Refusal::HistoryNotResident => Some("Nothing was read or made: the history isn't resident in memory. An encode has a _from form: call it with the host's store. A fork at an earlier version has none: fork at the current version, or from a document whose history is still resident. A snapshot keeps no history: read it from the document, with the host's store."),
            Refusal::StableRegress => Some("Nothing changed: the stable point was asked to move backwards. Pass a version at or above the current stable point."),
            Refusal::WrongReplica => Some("Nothing changed: this check, cut or build was made from another replica, or from an earlier state of this one. Drop it and make a new one from this document."),
            Refusal::BadOffset { .. } => Some("Nothing changed: an offset is off a scalar boundary or past the end. Fix the call: pass offsets on scalar boundaries within the text."),
            Refusal::BadHunks => Some("Nothing changed: the hunks are unsorted, overlapping or reversed. Fix the call: pass sorted, disjoint hunks."),
            Refusal::NoRoot { .. } => Some("Nothing changed: the schema has no such root. Fix the call: name a root the schema declares."),
            Refusal::WrongKind { .. } => Some("Nothing changed: this root is of another kind than the call is for. Use the read or the edit for its kind."),
            Refusal::SchemaReject { .. } => Some("Nothing changed: the host's own schema hook refused an op of the batch (its index is named). Fix the edit, or the hook's rule, and retry."),
            Refusal::BadSchema => Some("Nothing was made: the schema has a bad, duplicate or reserved root name. Fix the schema."),
            Refusal::CheckpointOverLimit { .. } => Some("Nothing was written: keep the document as it is. It loads and takes edits from its log, more slowly as the log grows. If other replicas haven't caught up yet, cut again once they have: that can be enough. Otherwise open it with the limit named (record_bytes or string_bytes_per_op) raised to at least the size named, if the host can afford records that large, and keep it raised: after that cut the document opens only under a limit that large. Or cut it once the engine writes a store format that splits the checkpoint."),
            Refusal::RootKindNotNative { .. } => Some("Nothing was made or opened: this code is reserved and no longer raised, since list and map roots open from 0.0.2. A host can drop any case that matches on it."),
            Refusal::SingleReplicaMode => Some("Nothing changed: the document is open in single-replica mode. Edit it with edit_as. To sync it with other replicas, call leave_single_replica first, then hand it to the sync layer."),
            Refusal::SingleReplicaStore => Some("Nothing was changed: open it, and keep it, in single-replica mode. This store was saved in single-replica form, which keeps no per-writer history, so it can't accept changes from other replicas."),
            // E1041 (one text for the archive and the live document, word for word)
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchiveMissing => Some("Nothing was read: this store keeps its older history in a history archive, and none was given. Read older history through the history archive; if its files are missing, restore them from where the store's files are kept. The live document opens and edits without it."),
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchivingPurgeRequired => Some("Nothing was erased: this store keeps a history archive, and a purge has to reach it too. Call HistoryArchive::start_purge and finish its archive purge through HistoryArchive::prepare_pending_purge and HistoryArchive::stage_purge."),
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchivePurgeInProgress => Some("Nothing was cut or archived: an archive purge is in progress on this document, or on a copy of it. Let the purge finish its switch, then retry (discard any cut taken before the purge and take a fresh one)."),
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchiveNotStarted => Some("Nothing was erased: this store has no history archive yet. Call Engine::purge instead."),
            // E1089, one text a state (word for word)
            #[cfg(feature = "unstable-history-archive")]
            Refusal::PurgeNeedsLimit { started: true, .. } => Some("Nothing was erased yet, and nothing was switched: the limit named (record_bytes or archive_record_bytes) is lower than this purge needs. The text stays hidden, but it is still stored, so don't report it as erased. Open the document again with that limit raised to at least the size named, then prepare the purge again: it goes on from where it stopped."),
            #[cfg(feature = "unstable-history-archive")]
            Refusal::PurgeNeedsLimit { started: false, .. } => Some("Nothing was changed, and nothing was erased: the limit named (record_bytes or archive_record_bytes) is lower than this purge needs. Open the document again with that limit raised to at least the size named, then start the purge again."),
            // E1049
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchivingCutRequired => Some("Nothing was written: this store keeps a history archive, so its history can only be cut by the archiving cut, which gives you the segment to keep. Use that cut instead."),
            // E1013
            Refusal::StableNotAtHead => Some("Nothing was cut: the stable point isn't at the head yet. Load the document in single-replica mode, or make one change, then cut again."),
            // E1082, E1084, E1085, E1086: the Swap's four, each with its next step
            Refusal::CutCancelled => Some("Nothing was switched: the cut was cancelled. Sweep any staged records of the new generation and keep the old generation."),
            Refusal::CutReadbackFailed { reason: CutReadbackReason::Load(_) } => Some("Nothing switched and nothing was erased: the document is unchanged, and a purge stays hidden. Check the host's store first, since a failed store read shows up here; once it reads cleanly, retry the step or resume the purge. If the store is sound, report this as a fault and don't retry again."),
            Refusal::CutReadbackFailed { .. } => Some("Nothing switched. The document is unchanged and the staged generation was discarded. This is a fault to report; do not retry."),
            Refusal::CutDeltaTooLarge { .. } => Some("Nothing switched. Retry when the document is quieter."),
            Refusal::CutSwapDeferred { .. } => Some("Nothing switched. Retry once the stable point moves."),
            // E1087 (no longer returned: the Swap cuts multi-writer documents; registered, never
            // reused, its next step kept)
            Refusal::CutMultiWriterUnsupported => Some("Nothing switched. This engine version can't cut a document with several writers yet; it keeps working from its log."),
            Refusal::StoreMoved { .. } => Some("Nothing was written: another document changed this store. Reload the document from the store, then make the change again."),
            Refusal::WeakStoreKey { .. } => Some("Nothing was made: the store key is weak. Make new keys with TextDoc::single_writer (it draws them from the operating system's random source) and keep them beside the saved records. Never use a fixed or test key."),
            // E1020
            Refusal::OsRandomUnavailable => Some("Nothing was created: the operating system's random source failed. Retry; if it keeps failing, this platform has no secure random source and kessel-crdt's easy path cannot make keys here."),
            Refusal::PauseOverBound => Some("Nothing was changed: the pause asked for is longer than this version allows. Pacing is as it was; ask for a shorter pause."),
            Refusal::EasyPendingFull { .. } => Some("Nothing was taken: the edits waiting to be saved have reached the most a document may hold unsaved, and the last save was refused. Every earlier edit is still in the text. Fix what that save refusal names, then save; editing works again once a save succeeds."),
            Refusal::PendingBoundOverCap => Some("Nothing was changed: the limit asked for on edits waiting to be saved is higher than this version allows. The limit is as it was; ask for a lower limit."),
            Refusal::CheckpointPairedWithNewStoreHeader { .. } => Some("Nothing was opened: a checkpoint was paired with a new store's header. Write checkpoint_header() as record 0 before the checkpoint's records, then load again."),
            Refusal::BadPosition => Some("Nothing changed: the relative position is malformed or of another root. Fix the call: pass a position made for this root."),
            Refusal::CutPurgePending => Some("Nothing switched: a purge landed since this was prepared, or its rewrite isn't started or finished. Start or finish that rewrite first (a purge from another device needs it too), then start again from a fresh prepare."),
            Refusal::RecheckNeedsCheck => Some("Nothing changed: apply's recheck met a resend of a change whose digest is owed. Call check_update again, then apply."),
            Refusal::ResendNeedsSettle => Some("Nothing changed: a resend's owed digests are past the update's recompute bound. Call settle_digests, then check_update again."),
            Refusal::PurgeEmpty => Some("Nothing was purged: the purge names no spans. Pass at least one span."),
            Refusal::PurgeUnknown => Some("Nothing was purged: a span names elements this replica doesn't hold. Purge only held elements (sync first)."),
            Refusal::StoreNewer { .. } => Some("Nothing was opened: this store was written by a newer engine version. Open it with that version or newer; don't rebuild it."),
            Refusal::StoreNewerFeatures { .. } => Some("Nothing was opened: this store was written by a newer engine version (it needs feature bits this build lacks, named). Open it with that version or newer; don't rebuild it."),
            // E560 with the field named: the one text of a newer engine's store
            #[cfg(feature = "unstable-history-archive")]
            Refusal::StoreNewerField { .. } => Self::StoreNewer { found: 0 }.next_step(),
            Refusal::StoreTorn { .. } => Some("Nothing past the last record was opened: it is incomplete; the records before it are valid. If the host crashed part-way through writing a purge, open the copy of the store from before the purge and run the purge again; truncating here could drop a record written before the purge. If the host crashed while appending this record, truncate the store at that record; a replica then syncs from its host to get back what it held (a local edit that never reached the host is lost). Otherwise (damage, a rewrite in place, or you can't tell), restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::LoadCheck { .. } => Some("Nothing was opened: the records decode but break a load-time invariant. If the host crashed part-way through writing a purge, open the copy of the store from before the purge and run the purge again. Otherwise quarantine the store, report it, and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::WrongEngine => Some("Nothing was opened: another engine wrote this store. Open it with the engine that wrote it, or restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::CheckpointIncomplete { .. } => Some("Nothing past the header was opened: a checkpoint's records are incomplete or out of order. Quarantine the store and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::CheckpointMac { .. } => Some("Nothing was opened past it: a checkpoint's MAC doesn't verify under this store's key, so it was changed or copied in from another store, a security signal. Keep the store aside for inspection, report it, and restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format. Never rebuild or repair over it automatically."),
            Refusal::LoadWalkCeiling { .. } => Some("Nothing past that record was opened: its walk passed the load's ceiling (not corruption: the store was written under higher limits than those in force). Open the store with the limits it was written under, or restore it from another copy of the document: the host's state, for a replica; for the host's own store, a peer replica, a backup, or another copy the host keeps, in any format."),
            Refusal::Budget { .. } => Some("Nothing was applied yet: checking this costs more than is allowed right now. Keep it in its place and send it again unchanged once the stable point has moved."),
            Refusal::SnapshotCap => Some("Nothing was made: too many snapshots of this document are live. Release one, then retry."),
            Refusal::ResidentCap { .. } => Some("Nothing was applied yet: too many changes wait above the stable point. Keep this one in its place and send it again unchanged once it has moved."),
            Refusal::SnapshotsLive { .. } => Some("Nothing was purged: read snapshots or attached forks are live. Close the snapshots, and drop the forks or detach them (`into_independent`), then purge again. A relayed purge was not applied: keep it in its place and apply it again unchanged once they are released."),
            // E980 from `Engine::checkpoint` (its one record), a record's size, then a change. At
            // `record_bytes` with the bytes over known, `Display` says the number (a next step is
            // a fixed text)
            Refusal::ChangeTooLarge { bound: "checkpoint_part_bytes", .. } => Some("Nothing was made: the checkpoint is too large for one record. Use checkpoint_parts or cut."),
            // a purge's rewrite of record 1 past `record_bytes`: the next step that is true, by
            // the computed `remedy`; never "raise a limit", never "smaller batches" (they grow
            // record 1 the same). Where no remedy was computed, no route: only what is sure.
            Refusal::ChangeTooLarge {
                bound: "checkpoint",
                remedy: Remedy::CutFirst,
                ..
            } => Some(PURGE_CHECKPOINT_CUT_FIRST),
            Refusal::ChangeTooLarge {
                bound: "checkpoint",
                remedy: Remedy::NeedsNewerFormat,
                ..
            } => Some(PURGE_CHECKPOINT_NOT_YET),
            Refusal::ChangeTooLarge {
                bound: "checkpoint",
                ..
            } => Some(PURGE_CHECKPOINT_NOT_KNOWN),
            Refusal::ChangeTooLarge { bound: "record_bytes", .. } => Some("Nothing was stored or applied: this change would be too large to store (over record_bytes, or too close to it to be written again after a deletion). If it was made here, split it into smaller edits; to put back deleted text, put it back in several changes; for a request of several parts, send the parts as smaller requests, in order. If it arrived from somebody else, compare your versions and limits first; the person's text is kept, and it can be made again in smaller edits."),
            Refusal::ChangeTooLarge { .. } => Some("Nothing was stored or applied: this change is over a limit of this side. If it was made here, split it into smaller edits. If it arrived from somebody else, compare versions and limits first; the person's text is kept, and it can be made again in smaller edits."),
            Refusal::Invariant { .. } => Some("Nothing was applied: an engine invariant broke (its name is given), a bug, never the sender's fault. Report it with the record; don't retry it in a loop."),
            Refusal::WalkBoundExceeded { .. } => Some("Nothing was applied: the walk exceeded its bound (an internal engine check), which is an engine bug. Report it with the update or record; no retry will help."),
            // E860–E868: a structured op's rule, from a peer or from this host's own edit
            Refusal::Op { code, .. } => Some(op_next_step(*code)),
        }
    }

    /// Its stable code (`MPCE-E162` and the like): one of [`codes`], or the decode refusal's
    /// (`MPCE-E162`–`E173`), or a structured op's rule; every one is in [`codes::ALL`]. **Exhaustive inside the crate, with no
    /// wildcard arm:** a new variant doesn't compile without a code (so the host needs no variant-to-code table of its own).
    pub const fn code(&self) -> Code {
        use codes::*;
        match self {
            Refusal::Decode(d) => Code(d.code()),
            Refusal::MissingDeps { .. } => MISSING_DEPS,
            Refusal::Cycle => CYCLE,
            Refusal::Equivocation { .. } => EQUIVOCATION,
            Refusal::ForeignAgent { .. } => FOREIGN_AGENT,
            Refusal::OverlappingRanges { .. } => OVERLAPPING_RANGES,
            Refusal::CounterOverflow => COUNTER_OVERFLOW,
            Refusal::BadAgent => BAD_AGENT,
            Refusal::BadLamport { .. } => BAD_LAMPORT,
            Refusal::BaseTooOld { .. } => BASE_TOO_OLD,
            Refusal::OtherEpoch => OTHER_EPOCH,
            Refusal::ClientProvenance { .. } => CLIENT_PROVENANCE,
            Refusal::FalseReceipt { .. } => FALSE_RECEIPT,
            Refusal::DropNotAllowed => DROP_NOT_ALLOWED,
            Refusal::PurgeNotAllowed => PURGE_NOT_ALLOWED,
            Refusal::StableRegress => STABLE_REGRESS,
            Refusal::StablePartOfChange => STABLE_PART_OF_CHANGE,
            Refusal::WrongReplica => WRONG_REPLICA,
            Refusal::AgentLineFork { .. } => AGENT_LINE_FORK,
            Refusal::OwnLineParents { .. } => OWN_LINE_PARENTS,
            Refusal::RefNotInPast { .. } => REF_NOT_IN_PAST,
            Refusal::BadOffset { .. } => BAD_OFFSET,
            Refusal::BadHunks => BAD_HUNKS,
            Refusal::NoRoot { .. } => NO_ROOT,
            Refusal::WrongKind { .. } => WRONG_KIND,
            Refusal::SchemaReject { .. } => SCHEMA_REJECT,
            Refusal::BadSchema => BAD_SCHEMA,
            Refusal::RootKindNotNative { .. } => ROOT_KIND_NOT_NATIVE,
            Refusal::SingleReplicaMode => SINGLE_REPLICA_MODE,
            Refusal::SingleReplicaStore => SINGLE_REPLICA_STORE,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchiveMissing => ARCHIVE_MISSING,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchivingPurgeRequired => ARCHIVING_PURGE_REQUIRED,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchivePurgeInProgress => ARCHIVE_PURGE_IN_PROGRESS,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchiveNotStarted => ARCHIVE_NOT_STARTED,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::PurgeNeedsLimit { .. } => PURGE_NEEDS_LIMIT,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::ArchivingCutRequired => ARCHIVING_CUT_REQUIRED,
            Refusal::StableNotAtHead => STABLE_NOT_AT_HEAD,
            Refusal::StoreMoved { .. } => STORE_MOVED,
            Refusal::CheckpointPairedWithNewStoreHeader { .. } => {
                CHECKPOINT_PAIRED_WITH_NEW_STORE_HEADER
            }
            Refusal::CheckpointOverLimit { .. } => CHECKPOINT_OVER_LIMIT,
            Refusal::WeakStoreKey { .. } => WEAK_STORE_KEY,
            Refusal::OsRandomUnavailable => OS_RANDOM_UNAVAILABLE,
            Refusal::PauseOverBound => PAUSE_OVER_BOUND,
            Refusal::EasyPendingFull { .. } => EASY_PENDING_FULL,
            Refusal::PendingBoundOverCap => PENDING_BOUND_OVER_CAP,
            Refusal::UnknownVersion => UNKNOWN_VERSION,
            Refusal::UnknownChange => UNKNOWN_CHANGE,
            Refusal::HistoryCompacted => HISTORY_COMPACTED,
            Refusal::StoreSecretMissing => STORE_SECRET_MISSING,
            Refusal::StoreKeysWrong => STORE_KEYS_WRONG,
            Refusal::AppendFailsLoadRules { .. } => APPEND_FAILS_LOAD_RULES,
            Refusal::CheckpointMac { .. } => CHECKPOINT_MAC,
            Refusal::ForgedRightChild { .. } => FORGED_RIGHT_CHILD,
            Refusal::ForgedLeftChild { .. } => FORGED_LEFT_CHILD,
            Refusal::HistoryNotResident => HISTORY_NOT_RESIDENT,
            Refusal::BadPosition => BAD_POSITION,
            Refusal::StoreNewer { .. } => STORE_NEWER,
            Refusal::StoreNewerFeatures { .. } => STORE_NEWER,
            #[cfg(feature = "unstable-history-archive")]
            Refusal::StoreNewerField { .. } => STORE_NEWER,
            Refusal::BelowStable { .. } => BELOW_STABLE,
            Refusal::StoreCorrupt { .. } => STORE_CORRUPT,
            Refusal::StoreRecordOverLimit { .. } => STORE_RECORD_OVER_LIMIT,
            Refusal::CutCancelled => CUT_CANCELLED,
            Refusal::CutReadbackFailed { .. } => CUT_READBACK_FAILED,
            Refusal::CutDeltaTooLarge { .. } => CUT_DELTA_TOO_LARGE,
            Refusal::CutSwapDeferred { .. } => CUT_SWAP_DEFERRED,
            Refusal::CutMultiWriterUnsupported => CUT_MULTI_WRITER_UNSUPPORTED,
            Refusal::StoreTorn { .. } => STORE_TORN,
            Refusal::LoadCheck { .. } => LOAD_CHECK,
            Refusal::CheckpointLamportAboveCeiling { .. } => CHECKPOINT_LAMPORT_ABOVE_CEILING,
            Refusal::WrongEngine => WRONG_ENGINE,
            Refusal::CheckpointIncomplete { .. } => CHECKPOINT_INCOMPLETE,
            Refusal::CutPurgePending => CUT_PURGE_PENDING,
            Refusal::RecheckNeedsCheck => RECHECK_NEEDS_CHECK,
            Refusal::ResendNeedsSettle => RESEND_NEEDS_SETTLE,
            Refusal::LoadWalkCeiling { .. } => LOAD_WALK_CEILING,
            Refusal::RecordMac { .. } => RECORD_MAC,
            Refusal::StableRecordRegressed { .. } => STABLE_RECORD_REGRESSED,
            Refusal::RecordKindMismatch { .. } => RECORD_KIND_MISMATCH,
            Refusal::UnstampedStoreRefused => UNSTAMPED_STORE_REFUSED,
            Refusal::SIndexInvalid { .. } => S_INDEX_INVALID,
            Refusal::SRecordMissing { .. } => S_RECORD_MISSING,
            Refusal::CheckpointDropsSRecord { .. } => CHECKPOINT_DROPS_S_RECORD,
            Refusal::StoreNonceInvalid => STORE_NONCE_INVALID,
            Refusal::PurgeSwitchPending => PURGE_SWITCH_PENDING,
            Refusal::SwitchTokenMismatch => SWITCH_TOKEN_MISMATCH,
            Refusal::PurgeEmpty => PURGE_EMPTY,
            Refusal::PurgeUnknown => PURGE_UNKNOWN,
            Refusal::Op { code, .. } => *code,
            Refusal::Budget { .. } => BUDGET,
            Refusal::WalkBoundExceeded { .. } => INVARIANT,
            Refusal::DocTooLarge { .. } => DOC_TOO_LARGE,
            Refusal::SnapshotCap => SNAPSHOT_CAP,
            Refusal::ResidentCap { .. } => RESIDENT_CAP,
            Refusal::SnapshotsLive { .. } => SNAPSHOTS_LIVE,
            Refusal::ChangeTooLarge { .. } => CHANGE_TOO_LARGE,
            Refusal::OutboundFrameTooLarge { .. } => OUTBOUND_FRAME_TOO_LARGE,
            Refusal::VvTooLarge { .. } => VV_TOO_LARGE,
            Refusal::VvRefused { .. } => VV_REFUSED,
            Refusal::LimitsBelowFloor { .. } => LIMITS_BELOW_FLOOR,
            Refusal::RequestMalformed => REQUEST_MALFORMED,
            Refusal::PartCapBelowEntry { .. } => PART_CAP_BELOW_ENTRY,
            Refusal::PartDecode { refusal, .. } => Code(refusal.code()),
            Refusal::Invariant { .. } => INVARIANT,
            Refusal::MergeNotAFold { .. } => MERGE_NOT_A_FOLD,
            Refusal::CausalCheckOverLimit { .. } => CAUSAL_CHECK_OVER_LIMIT,
        }
    }

    /// What a client does about this refusal: the class of its code ([`Code::class`]).
    ///
    /// `None` only for a [`Refusal::Op`] built with a code this engine doesn't know:
    /// treat it as [`Wait`](RefusalClass::Wait), with a notice to the host that names the code, and
    /// never as [`Quarantine`](RefusalClass::Quarantine). The text stays pending and shown.
    ///
    /// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise.
    #[cfg(feature = "unstable-multi-writer")]
    pub fn class(&self) -> Option<RefusalClass> {
        self.code().class()
    }
}

/// `MPCE-E980` bound `checkpoint`'s next step when a cut first makes room for the purge
/// ([`Remedy::CutFirst`]).
pub(crate) const PURGE_CHECKPOINT_CUT_FIRST: &str =
    "Nothing was erased: erasing that text would make the document's checkpoint too large for one record. Cut first, which makes room for it, then delete it for good again.";

/// `MPCE-E980` bound `checkpoint`'s next step when a cut first doesn't make room
/// ([`Remedy::NeedsNewerFormat`]).
pub(crate) const PURGE_CHECKPOINT_NOT_YET: &str =
    "Nothing was erased: erasing that text would make the document's checkpoint too large for one record, and a cut first would not make room. This document cannot delete that text for good until the format that splits text into parts.";

/// `MPCE-E980` bound `checkpoint`'s next step where no remedy was computed
/// ([`Remedy::NotKnownHere`], e.g. at `rewrite_after`): only what is sure, no route.
pub(crate) const PURGE_CHECKPOINT_NOT_KNOWN: &str =
    "Nothing was erased: erasing that text would make this document's checkpoint too large for one record.";

/// The code and the help line ([`Refusal::code`], [`Refusal::next_step`]), e.g. `MPCE-E571:
/// Nothing was read: ...`; a decode refusal shows its reason in place of the bare code
/// (`MPCE-E162 truncated at byte 12: ...`). Details carry IDs, offsets and counts, never content.
impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Refusal::Decode(d) | Refusal::PartDecode { refusal: d, .. } => write!(f, "{d}")?,
            // the field a newer engine's record holds, named after the code
            #[cfg(feature = "unstable-history-archive")]
            Refusal::StoreNewerField { record, field } => {
                write!(f, "{} {field} at record {}", self.code().0, record.0)?;
            }
            _ => f.write_str(self.code().0)?,
        }
        // (a next step is a fixed text: the number is said here, in `record_bytes`'s one text)
        if let Refusal::ChangeTooLarge {
            bound: "checkpoint",
            over: Some(n),
            ..
        } = self
        {
            let step = self.next_step().unwrap_or_default();
            return write!(
                f,
                ": {step} (The checkpoint would be {n} bytes past one record.)"
            );
        }
        if let Refusal::ChangeTooLarge { over: Some(n), .. } = self {
            return write!(f, ": Nothing was stored or applied: this change would be too large to store ({n} bytes over record_bytes, counting the room kept for writing it again after a deletion). If it was made here, split it into smaller edits; to put back deleted text, put it back in several changes; for a request of several parts, send the parts as smaller requests, in order. If it arrived from somebody else, compare your versions and limits first; the person's text is kept, and it can be made again in smaller edits.");
        }
        match self.next_step() {
            Some(step) => write!(f, ": {step}"),
            None => Ok(()),
        }
    }
}

/// A decode refusal's source is the codec's [`DecodeRefusal`].
impl std::error::Error for Refusal {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Refusal::Decode(d) | Refusal::PartDecode { refusal: d, .. } => Some(d),
            _ => None,
        }
    }
}
