//! **O(1), incremental.** Every counter the graph reports is a field kept as the graph changes
//! (`Graph::push_entry`, `apply_plan`, `set_stable`), never a walk:
//! - per agent: `charged` (its own updates: `k·n·log + c` each), `debited` (its runs
//!   that others' updates crossed: `k·log` per crossed run), `runs` (`Vec::len`);
//! - `heap`: the graph's heap bytes, counted by structure size as allocations happen (see
//!   [`push_bytes`]), plus its three ordered sets (frontier, S, the prefix cursor), each at
//!   [`set_bytes`] of its length (O(1) to read).
//!
//! **Who pays.** Its own bytes are the update's as sent; the document's total counts the record
//! stored (`work`'s note). The sender of a client update is charged for its own bytes only;
//! the author of each crossed run is debited, for a change that enters only: a no-op (an all-held
//! resend) debits nobody. A relay is charged to nobody here: the host
//! charges its own principal from `Change.work_units` (= the plan's `units`, the sum of both
//! parts).
//!
//! **Held entries.** `AgentMeter::held_entries` (the resident entries a lagging client holds
//! above S) needs two things the graph lacks: the resident merge state and the
//! map from a participant to its agent (the host's).
//!
//! **Before a load.** [`estimate_load`] sizes a load from the records' byte lengths alone (no
//! decode), as an upper estimate of the graph's heap once loaded ([`LOAD_HEAP_PER_BYTE`]).

use std::mem::size_of;

use super::store::{AgentLog, Entry};
use super::{Graph, RawId};
use crate::history::RecordSource;
use crate::meter::{LoadEstimate, Meter};

/// An empty graph allocates nothing (its maps and vectors are empty).
pub(crate) const EMPTY_GRAPH_BYTES: u64 = 0;

/// The meter's bytes for one of the graph's ordered sets of `RawId`s (frontier, S, the prefix
/// cursor) at `len` members: the most a std B-tree of them can hold (`meter::bt_most`), so the meter
/// never under-counts it. Each set's removals are followed at once by an insert (`causal.rs`,
/// `store.rs`, `stable.rs`), so none is left empty with its root still allocated; a set made anew
/// (`prefix_tops`) starts from no allocation.
pub(crate) fn set_bytes(len: usize) -> u64 {
    crate::meter::bt_most(len, size_of::<RawId>())
}

/// One agent's slot in the agent map (a persistent B+tree), whose log holds two radix
/// vectors (its line and its index of changes that are not pure-line): key and log at about
/// three-quarters fill, with a share of the node headers (an empty radix vector allocates nothing).
/// An estimate for [`LOAD_HEAP_PER_BYTE`]; the graph's own counter is measured
/// (`Graph::push_entry`).
pub(crate) const AGENT_SLOT: u64 =
    crate::cmap::map_slot_bytes(size_of::<u64>() + size_of::<AgentLog>()) as u64;

/// An upper estimate of the graph's heap per record byte, for [`estimate_load`]. A change
/// takes at least 5 encoded bytes in a record (agent, seq, length, lamport, parent count,
/// each at least one byte) and at most `2 · size_of::<Entry>()` (the entry vector's capacity
/// doubles) + 2 · 16 (the apply-order vector) + the cut's index share
/// (`cut::INDEX_BYTES_PER_CHANGE`) + an agent slot and an index key ([`ABOVE_S_SLOT`]) on the graph's heap; a parent
/// takes at least 2 encoded bytes and 16 heap bytes. So one encoded byte costs at most
/// `max(2·Entry + 32 + AGENT_SLOT, ...) / 5` heap bytes; the constant rounds that up.
pub(crate) const LOAD_HEAP_PER_BYTE: u64 = load_heap_per_byte_at(crate::cmap::CHUNK, true);

pub(crate) const fn load_heap_per_byte_at(chunk: usize, with_above_s: bool) -> u64 {
    let agent =
        crate::cmap::map_slot_bytes_at(size_of::<u64>() + size_of::<AgentLog>(), chunk) as u64;
    let key = if with_above_s {
        above_s_slot_at(chunk)
    } else {
        0
    };
    ((2 * size_of::<Entry>() + 32) as u64 + super::cut::INDEX_BYTES_PER_CHANGE + agent + key)
        .div_ceil(5)
        + 8
}

/// One key of the index of the agents above S (`stable.rs`'s `AboveS`), as heap bytes: at most one
/// key inserted per change loaded, so [`LOAD_HEAP_PER_BYTE`] takes one per change. DERIVED from the
/// map's node layout at the least fill its inserts leave (`cmap::map_bytes_per_key_half_full`),
/// never fitted; a release-build measurement checks it.
pub(crate) const ABOVE_S_SLOT: u64 = above_s_slot_at(crate::cmap::CHUNK);

/// [`ABOVE_S_SLOT`] at fan-out `chunk`.
pub(crate) const fn above_s_slot_at(chunk: usize) -> u64 {
    crate::cmap::map_bytes_per_key_half_full::<(u64, u64), ()>(chunk) as u64
}

/// The heap bytes of a parents vector.
pub(crate) fn parents_bytes(parents: &[RawId]) -> u64 {
    // `Vec::clone` and `collect` from an exact-size iterator allocate exactly `len`
    std::mem::size_of_val(parents) as u64
}

impl Graph {
    /// The graph's heap bytes (`Meter::heap_bytes`' graph part), O(1).
    pub(crate) fn heap_bytes(&self) -> u64 {
        let sets = set_bytes(self.frontier.len())
            + set_bytes(self.stable.len())
            + set_bytes(self.prefix.1.len());
        // the index of the agents above S keeps its own node bytes (it shrinks as S advances)
        self.heap
            .saturating_add(sets)
            .saturating_add(self.above_s.heap_bytes() as u64)
    }

    pub(crate) fn meter_into(&self, m: &mut Meter) {
        m.events = self.events;
        m.agents = self.agents.len() as u64;
        m.changes_applied = self.changes_applied;
        m.work_units = self.work_total;
        m.maintenance_units = self
            .maintenance_total
            .saturating_add(self.deferred_units.get());
        m.merge_entries = self.changes;
        m.resident_above_cap = if self.stable.is_empty() {
            0
        } else {
            self.resident_runs().saturating_sub(self.resident_cap)
        };
        m.heap_bytes = m.heap_bytes.saturating_add(self.heap_bytes());
    }
}

/// `Engine::estimate_load`'s graph part: from the records' sizes alone (no decode).
pub(crate) fn estimate_load(records: &dyn RecordSource) -> LoadEstimate {
    let bytes = records.byte_len();
    LoadEstimate {
        heap_bytes: bytes.saturating_mul(LOAD_HEAP_PER_BYTE),
        records: records.len(),
        bytes,
    }
}

/// The bytes of `n` as a varint (LEB128: 7 bits a byte, at least one).
pub(crate) const fn varint_bytes(n: u64) -> u64 {
    let bits = 64 - (n | 1).leading_zeros() as u64;
    bits.div_ceil(7)
}

pub(crate) const fn prefix_pairs(changes: u64) -> u64 {
    let most = super::compact::RECENT as u64;
    if changes < most {
        changes
    } else {
        most
    }
}

/// The bytes change `e` of `agent` takes as a checkpoint's graph-section entry (the frozen form,
/// agent, seq, len, lamport, the parents' count and IDs, the
/// apply position, then the content digest), with its digest counted present (`0x01` and 32
/// bytes; an erased one writes `0x00` alone): the gauge's exact-or-over count.
pub(crate) fn ckpt_entry_bytes(agent: u64, e: &Entry) -> u64 {
    let parents: u64 = e
        .parents
        .iter()
        .map(|p| varint_bytes(p.agent) + varint_bytes(p.seq))
        .sum();
    varint_bytes(agent)
        + varint_bytes(e.start)
        + varint_bytes(e.len)
        + varint_bytes(e.lamport)
        + varint_bytes(e.parents.len() as u64)
        + parents
        + varint_bytes(e.at.get())
        + 33
}
