//! Every counter is maintained incrementally; reading them all costs O(roots), never a walk of
//! the history, so a host can poll every document for a pooled memory budget.

use crate::AgentId;

/// The MOST bytes a std B-tree (`BTreeMap` or `BTreeSet`) of `n` entries of `entry` bytes (the key
/// and the value; a multiple of 8, as every entry the meter counts is) can hold, whatever order its
/// entries came and went in: the budget meter's figure for each such tree, so it never under-counts
/// (an under-count is the dangerous direction). Derived from std's invariants
/// (`CAPACITY` 11 entries a node; every non-root node at least 5, `MIN_LEN`, after an insert's split
/// of 12 into 5 + 1 + 6 and after a removal's rebalance) and its node layout: a leaf is a parent
/// pointer, 11 entries and two `u16`s, padded to 8, so 16 + 11 · entry; an internal node a leaf and
/// its 12 edge pointers.
/// - 0 entries: none (a tree the code empties is replaced, or refilled at once: see its users);
/// - 1 ..= 11: one leaf (exact);
/// - more: the internal nodes hold L − 1 entries for L leaves (each node but the root is one child),
///   so the leaves hold n − L + 1 ≥ 5·L: at most L = ⌊(n + 1) / 6⌋ leaves, and above them at most
///   `bt_max_internal(L)` internal nodes (each non-root one at least 6 children).
///
/// `bt_most(64, 32)` = 10 leaves of 368 and 1 internal node of 464 = 4,144 bytes (the carried set's
/// figure, measured in a release build; unit row `bt_most_is_derived`).
pub(crate) fn bt_most(n: usize, entry: usize) -> u64 {
    let leaf = 16 + 11 * entry as u64;
    let internal = leaf + 12 * std::mem::size_of::<usize>() as u64;
    match n {
        0 => 0,
        1..=11 => leaf,
        _ => {
            let leaves = (n + 1) / 6;
            leaves as u64 * leaf + bt_max_internal(leaves) as u64 * internal
        }
    }
}

/// The most internal nodes a std B-tree can hold above `m` nodes of one level (m ≥ 2): a root
/// alone, or ⌊m / 6⌋ ≥ 2 nodes of at least 6 children each and the most above them.
fn bt_max_internal(m: usize) -> usize {
    let k = m / 6;
    if k >= 2 {
        k + bt_max_internal(k)
    } else {
        1
    }
}

/// A document's counters (`Engine::meter`). `#[non_exhaustive]` before the freeze: counters are
/// added as the engine grows, and a host reads them, never builds one.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Meter {
    /// Bytes this document holds in memory, all of it: steady state, resident merge state,
    /// caches, and bytes held **only** by live snapshots (counted once, here).
    pub heap_bytes: u64,
    /// Of which: the steady state (plain text, live registers and the run-length ID index).
    pub steady_bytes: u64,
    /// Of which: resident merge state above the stability frontier.
    pub resident_bytes: u64,
    /// Of which: bytes kept alive only by live snapshots, because the document changed
    /// since they were taken.
    pub snapshot_bytes: u64,
    /// Live snapshots.
    pub snapshots: u32,
    /// Merge-state entries.
    pub merge_entries: u64,
    /// Run-length ID index runs.
    pub index_runs: u64,
    /// Live text bytes, over all text roots.
    pub text_bytes: u64,
    /// The text roots' leaves, over all of them, deleted text's included: a diagnostic, O(1). A
    /// live document's leaves only split (a delete leaves an empty leaf in place); a load packs
    /// them again. What a whole-text read walks besides its live leaves.
    pub text_leaves: u64,
    /// Live list elements and map keys, over all structured roots.
    #[doc(hidden)]
    pub live_elems: u64,
    /// Hidden (restorable) list elements.
    #[doc(hidden)]
    pub hidden_elems: u64,
    /// Events held, over all agents.
    pub events: u64,
    /// The agents whose entries the document currently holds, which may not be every agent that
    /// ever wrote.
    pub agents: u64,
    /// Changes applied by this replica since it was loaded.
    pub changes_applied: u64,
    /// Work units spent since it was loaded. **This counts what the replica stored:**
    /// an applied update's units are taken on its record's bytes, which run longer than the update's
    /// (`graph::work`'s note), so the sum isn't that of `Change::work_units`. The replica's own upkeep
    /// is apart, on [`Meter::maintenance_units`].
    pub work_units: u64,
    /// Work units this replica spent on its own upkeep since it opened the document: recomputing a
    /// content digest it owed itself (when a resend named the run, in `Engine::settle_digests`, when
    /// `set_stable` (with `unstable-multi-writer`) settles what compacting drops, or for a checkpoint). Path-dependent (a replica
    /// that loaded a checkpoint holds those digests and spends none; one that replayed its log
    /// spends it once per run), so never in `Change::work_units`, a sender's charge or
    /// [`Meter::work_units`].
    pub maintenance_units: u64,
    /// Changes above S past the resident cap (`Config::resident_cap`), 0 at or under it. The cap
    /// refuses only a client's update (`MPCE-E963`); a host's own change, a relay, a peer's update
    /// and a load are taken past it, and this says how far past.
    pub resident_above_cap: u64,
    /// Bytes past `Limits::live_doc_bytes`: `Engine::doc_bytes` − `live_doc_bytes`, 0 at or under
    /// it. Only a client's update is refused for the budget (`MPCE-E961`); a
    /// host's own edit, a relay, a peer and a load are taken past it, and this says how far past.
    /// Under the host's one-unacknowledged-update backpressure, client updates admitted at once on
    /// several replicas end at most replicas × `Limits::frame_bytes` past it once merged; the
    /// host's own edits are outside that bound. O(1).
    pub doc_bytes_above_budget: u64,
    /// Relay updates refused with `MPCE-E264` (`BelowStable`) at the door: a base lacking S, on any
    /// replica, compacted or not (and on a compacted replica, a base lacking compacted history it
    /// needs). The host resyncs the sender from state. A refusal is counted once, by the check that gave it:
    /// `Doc::check_update`'s, or `Doc::apply`'s recheck of a token it had admitted. Zero without
    /// `unstable-multi-writer`.
    pub refused_below_stable_relay: u64,
    /// Peer updates refused with `MPCE-E264` (`BelowStable`) at the door: a base lacking S, on any
    /// replica, as for a relay.
    pub refused_below_stable_peer: u64,
    /// The same for a client, which is refused `MPCE-E182` instead (the daemon re-bases its change):
    /// on a compacted graph only.
    pub refused_compacted_client: u64,
    /// Of the three above, those the walk guard W refused (`MPCE-E264` or `MPCE-E182`): a sound second
    /// guard behind the floor, so in honest traffic 0.
    pub refused_by_walk_guard: u64,
    /// Step 9's BOUND FAULTS (the logical E960 cost): updates whose d walk,
    /// or d cut, popped past B‴ = 2·(n + min(d̂‴ + A_aboveS, W + A_aboveS))·⌈log₂(M + 2)⌉ + 64,
    /// refused typed `MPCE-E990` (`Invariant`, "step 9 walked past its proven bound"). The verdict
    /// itself is the logical cost L = 2·(d̂‴ + A_aboveS) + |b| against B‴, which no consistent graph
    /// passes, and the raw pops can't pass B‴ either by that derivation. **It
    /// stays 0 on any consistent store; a nonzero value is a defect to report** (the replica's
    /// counters and its walk disagree, or the bound itself is wrong), never a costly sender to throttle.
    /// Counted once, by the check that gave it, as the refusals above. `MPCE-E960`s from the
    /// causal-past and placement walks' caps, or a resend past its record's ceiling, aren't counted
    /// here.
    pub walk_over_budget: u64,
    /// The sum of `Refusal::work_spent().total()` over the refusals this document's door and apply
    /// gave: each counted once, by the call that refused; `Meter::work_units` stays
    /// admitted-only. Local: its `local_walk_units` term is this replica's.
    pub refused_work_units: u64,
    /// The S-lag gauge: changes not wholly in S, O(1).
    pub changes_above_s: u64,
    /// The S-lag gauge: `W`, the graph's weight above S, O(1).
    pub weight_above_s: u64,
    /// The S-lag gauge: agents with an event above S (`A_aboveS`, the σ index's length), O(1).
    pub agents_above_s: u64,
    /// Resends below S dropped as held whose content differs from what this replica holds: a run, or the part of a run, below S is held on
    /// every replica whatever it says (never `MPCE-E176`, which is defined above S only), so a
    /// hostile sender shows here in the host's per-connection accounting. **Local and
    /// representation-dependent:** counted only where this replica can tell the content differs
    /// (a held change's lamport, parents or known content digest; boundaries that aren't a held
    /// change's; a resend of an agent's whole compacted prefix against its keyed chains): in
    /// practice structure and boundary differences. **Forged content under honest structure is not
    /// counted, even on a live host**, because the held changes' content digests are owed and the
    /// drop reads no record (recomputing them would add digest work on a hostile path to feed a
    /// local meter). Nor is a part of a compacted prefix or an erased digest,
    /// so a compacted replica and a plain one may count the same update differently. Never
    /// replicated, never in a checkpoint; the host's per-frame byte charge
    /// is what makes such a sender pay.
    pub refused_resend_below_s: u64,
    /// An upper bound on the bytes of this document's checkpoint record 1 (its graph section and
    /// its text part, which is always one record in this store format), O(1): past
    /// `Limits::record_bytes` a cut is refused (`MPCE-E1010`), so a host warns
    /// as it nears that. The listed changes' entries counted exactly (each digest counted
    /// present), each compacted prefix at its largest form, and each text run at its largest form
    /// for the document's widest agent and seq, plus the live text and the fixed head.
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "**On a store that keeps a history archive this is another kind of number: never",
        doc = "compare the two**, nor one store's before and after its first archiving cut.",
        doc = "Without an archive it is worked out from the document's counters as they stand, for",
        doc = "the graph and the text a cut writes; list, map and tree roots are left out. With",
        doc = "one it is their size too, and the room that later purges may need, as a cut counts",
        doc = "it, so the same text gives several times the number; and it is the size measured at",
        doc = "the last cut or load, plus the most that the changes taken since can add. Compare",
        doc = "each with its own store's `Limits::record_bytes`, and with nothing else.",
        doc = "",
        doc = "With an archive: right after a cut it is exactly the size the cut's checkpoint",
        doc = "needs, and so it is after a load with everything settled in the checkpoint and no",
        doc = "change after it. A size measured at a load may be over the limit in force, where",
        doc = "the store was written under a higher one: it is given as it is. From then on it",
        doc = "only rises, deletes included, until the checkpoint is measured anew: by a cut or a",
        doc = "Swap, by a load, or when a purge finishes. Only those bring it down. So near",
        doc = "`Limits::record_bytes` a host cuts, and reads it again. If it is still near, the",
        doc = "document itself is: raise the limit, for good, or let S move past the recent edits",
        doc = "and cut once more, before more text is typed. List and map writes are counted by",
        doc = "the rows they add. Where the last checkpoint took several records, or a tree root",
        doc = "holds anything, the first record after it counts one whole",
        doc = "`Limits::checkpoint_part_bytes`, the most those roots can take in record 1.",
        doc = "",
        doc = "On a store that starts its archive at its next cut (`Config::with_history_archive`)",
        doc = "nothing is measured yet: every character is counted with the head and lengths it",
        doc = "would have in a run of its own, at the document's widest IDs. That is well above",
        doc = "the cut's own count for a document of several writers (up to four IDs a character",
        doc = "counted, where settled text holds one)."
    )]
    pub checkpoint_bytes_bound: u64,
    /// An upper bound on the longest run of text a checkpoint of this document holds (one author's
    /// text typed in order), in UTF-8 bytes, O(roots): the largest text
    /// root's live bytes, which every such run is inside. An upper bound: exact for one author
    /// typing in order, loose otherwise. Past `Limits::string_bytes_per_op` a cut may be refused
    /// (`MPCE-E1010`), so a host compares the two.
    pub checkpoint_piece_bound: u64,
    /// Work units single-replica mode's checkpoint compaction spent on this document since it was
    /// made or loaded: every compaction its own checkpoint calls
    /// ran (`checkpoint`, `checkpoint_parts`, `checkpoint_cut`) and every adopted cut's
    /// ([`crate::history::Cut::compaction_units`], added by `adopt_cut`). A unit is the engine's
    /// work currency, the one [`Meter::work_units`] and [`Meter::maintenance_units`] count in: the
    /// per-change charge of each change compacted. It is NOT time; to estimate time, multiply by
    /// the measured ns per unit on the reference CPU. 0
    /// outside the mode. Upkeep: a refused checkpoint call may move it, and it is no part of the
    /// document's state.
    pub checkpoint_compaction_units: u64,
    /// The Swap stages refused `MPCE-E1086` (`Refusal::CutSwapDeferred`) on this document since it
    /// was made or loaded: a stage with records to apply while more than
    /// [`crate::history::SWAP_STAGE_C_MAX_ABOVE_S`] changes lay above S. Upkeep, no part of the
    /// document's state.
    pub cut_swap_deferrals: u64,
}

/// One agent's counters: what the host's per-principal budget reads.
/// When a host reuses one agent ID for one agent identity across connections, these are
/// that identity's counters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentMeter {
    /// The agent.
    pub agent: AgentId,
    /// Work units charged for its own updates (k·n·log₂(M + 2) + c each), since this replica opened
    /// the document: a replica that loaded a checkpoint counts only what it admitted after, and
    /// nothing of this is in a checkpoint. n is the update's bytes as they arrived: a sender pays for
    /// what it sent, not for what the replica stores of it.
    pub charged: u64,
    /// Work units debited to it for concurrent runs that others' updates had to cross.
    pub debited: u64,
    /// Runs it created.
    pub runs: u64,
    /// Resident entries it holds above the stability frontier by lagging.
    pub held_entries: u64,
}

/// What loading a document would cost, estimated from its records' sizes before reading
/// them (`Engine::estimate_load`), so a host can admit the load or unload others first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LoadEstimate {
    /// Expected `Meter::heap_bytes` once loaded (an upper estimate).
    pub heap_bytes: u64,
    /// Records to read.
    pub records: u64,
    /// Bytes to read.
    pub bytes: u64,
}

/// Which way a replica's checks of the updates it applied went: every fast path with a fallback,
/// and the fallback, counted in a plain release build. A fast path that silently stops firing
/// changes no answer, so only its count shows it (the benchmarks assert these). Not part of the
/// interface, and not on [`Meter`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastPathHits {
    /// Applied plans with new runs whose d came from the d cut.
    pub d_cut: u64,
    /// Applied plans with new runs whose d came from a walk (or from no base to walk).
    pub d_walked: u64,
    /// Store checks that took the update's own step-9 result.
    pub step9_reused: u64,
    /// Step 7: runs that took the fast case (built on the previous run's last event alone).
    pub line_fast: u64,
    /// Step 7: agent-line checks settled without a walk.
    pub line_shortcut: u64,
    /// Step 7: agent-line checks that walked.
    pub line_walk: u64,
    /// The causal-past check: references settled by `Head` (the run's past holds the graph, or
    /// the whole state so far).
    pub ref_head: u64,
    /// The causal-past check: references that walked.
    pub ref_walk: u64,
    /// `apply`'s recheck refused with `MPCE-E569`.
    pub recheck_needs_check: u64,
}

impl FastPathHits {
    /// What these counted since `earlier`.
    pub fn since(&self, earlier: &FastPathHits) -> FastPathHits {
        FastPathHits {
            d_cut: self.d_cut - earlier.d_cut,
            d_walked: self.d_walked - earlier.d_walked,
            step9_reused: self.step9_reused - earlier.step9_reused,
            line_fast: self.line_fast - earlier.line_fast,
            line_shortcut: self.line_shortcut - earlier.line_shortcut,
            line_walk: self.line_walk - earlier.line_walk,
            ref_head: self.ref_head - earlier.ref_head,
            ref_walk: self.ref_walk - earlier.ref_walk,
            recheck_needs_check: self.recheck_needs_check - earlier.recheck_needs_check,
        }
    }
}
