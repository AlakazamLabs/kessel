//! The path digest (test builds): what two replicas holding one state agree on when they took
//! ONE path to it,
//! one apply order and the same S (a cut's load against its own store's replay, a fork fed the
//! same updates in the same order). It reads the apply position, the marks, prefixes and
//! apply positions and the resident op log, so an honest state that took another path
//! (another delivery order, another S, a state transfer to a fresh host) has another path digest.
//! For compares across paths, use `replica_digest`. `path_form` is labelled
//! canonical sections, `path_digest` the SHA-256 of them, `path_diff` the sections two documents
//! differ in. Built from the public reads and from engine internals read field by field; never
//! from checkpoint section bytes or `cut_layout` (the checkpoint is what it judges), and never
//! from a container's `Debug` (which shows its node layout).
//!
//! Agreement across
//! paths is `replica_digest`'s.
//!
//! # Sections
//!
//! Two replicas compare equal there when they compacted at the same S: a cut's load
//! restores the cut's S, so a replay is compared with it after compacting alike (the row
//! `a_cut_load_and_a_replay_compacted_alike_have_one_path_digest`).
//!
//! # Set aside, each by name (the exhaustiveness row checks every name below is here)
//! - Layout and labels: `RootText.labs`, `RootText.tour`, `RootText.kids_heap`, `Ent.len`,
//!   `Ent.leaf` (how runs and leaves are split), `SlotSeq.label`, `Slots.child_bytes`,
//!   `ListRoot.extra_bytes`, `MapRoot.extra_bytes`.
//! - The apply order within a position and the cut's index: `Graph.order`, `Graph.prefix` (a
//!   cursor), `Graph.pos_index`, `Graph.pos_from`, `Graph.cut_index_ok`.
//! - σ's index of the agents above S, a function of the lines and the marks: `Graph.above_s`.
//! - The compacted prefix's keyed chains:
//!   `Prefix.structure`, and the bytes of `Prefix.content` (read only as kept or erased). They are
//!   MACs under the replica's own digest key, so replicas under distinct keys never agree on them.
//!   Below a compaction a change's parents, and the lamport of a change older than the prefix's
//!   last `RECENT`, are told only by these chains, which this form sets aside: the door's keyed
//!   chain check (`Graph::resend_below_s_differs`, on an agent's resend of its whole compacted
//!   prefix) is their only detector. The property test's shared-key arm compares the chains directly
//!   (`pt::prefix_chains_agree`). Rows: `keys_obs_tests`.
//! - The prefix's kind: `Prefix.kind`, a floor or compacted changes.
//! - Per-replica and configuration: `Graph.replica`, `Graph.key`, `Graph.keyed` (key material),
//!   `Graph.pset_key` (the persistent sets' hashers' key, from the store secret and nonce: tree shapes only),
//!   `Store.pset_root` (`Graph.pset_key`'s root, from the store secret; in memory only),
//!   `Graph.resident_cap`, `Doc.config`, `Doc.resident`; `Graph.compaction`, the switch each
//!   `set_stable` arms from `Config::compaction` (engine.rs `set_stable`), so a replica that
//!   never took S (a cut's load) holds it off until its first.
//! - The host's storage as this replica took it: `Store.epoch`, `Store.header`, `Store.index`,
//!   `Store.full`, `Store.names`, `Store.bare_logs`, `Store.limits`, `Store.walk_raw` (test builds'
//!   count of the raw walk units the store's checks walked), `Store.load_raise` (the host's raise of a
//!   record's walk ceiling), `Store.last_non_log_stable` and `Store.index_commit` (both derived
//!   from `Store.index`: one past the last record that is neither a log nor a stable record, and a
//!   running SHA-256 over each record's position, CRC and kind),
//!   `Store.write_mutant`, `Store.pending`, `Store.credit`, `Store.ckpt_records`,
//!   `Store.ckpt_decoded`, `Store.replay_decoded`, `Store.line_checked`, `Store.own_edit`, `Store.own_body`,
//!   `Store.step9`, `Store.mac_key`,
//!   `Store.last_purge`, `Store.settled_through`, `Store.runs_taken`, `Store.runs_settled`,
//!   `Store.adopted`, `Store.forked`; `Store.ckpt_bytes` (a load's working state: a checkpoint's field and
//!   the content its records showed, set only mid-load while its parts come in, `None` after);
//!   `Store.text_note` (a load's scratch: S7's note of the text its records hold, emptied when
//!   the load's first pass ends).
//! - The stamped-log store's chain and S record: `Store.links` (record 0's MAC link
//!   chain, MAC bytes only), `Store.loaded_links` (after a restamp, the chain the host's records are
//!   still sealed under), `Store.s_record` (the latest S record's index, a record position; S is
//!   the graph's, read there), `Store.s_frontier` (a copy of the S the graph holds),
//!   `Store.s_advances` (a load's S advances, drained into texts before the load returns), and
//!   `Store.s_start` (a load's starting S marks, where the replay's frame starts; drained before
//!   the load returns).
//! - A failed commit's flag: `Doc.poisoned`, set when a commit fails
//!   after the store's append; a poisoned document refuses every call and is reloaded, so no
//!   observable digest of one is compared.
//!   The digest is
//!   total so that row can take it on a poisoned document: in test builds only, `path_form` holds
//!   [`InPathForm`] while it reads, and `Doc::assert_live` doesn't fire under it (printed when a
//!   poisoned document is read; outside `path_form` it still fires:
//!   `assert_live_still_fires_on_a_poisoned_document_outside_the_path_form`).
//! - The purge window (`MPCE-E584`): `Doc.switch`, the id of the store switch the host still owes
//!   (a purge's, a non-empty rewrite's or an adopted cut's new generation) until
//!   `Engine::generation_switched` releases it. Set aside as local host protocol state, never
//!   replicated and never stored: while it is held the head-changing calls refuse E584, and a
//!   refused call changes no state.
//! - The purge rule's fork holds (`MPCE-E964`'s `forks`): `Doc.fork_holders`, the counter each
//!   attached fork of this document (and each snapshot or fork taken from one before it was
//!   detached) holds a clone of, and `Doc.parent_holds`, the clones this fork keeps on its
//!   ancestors until `Engine::into_independent`. Set aside as local host protocol state, like
//!   `Doc.live`: which live in-memory copies hold a purge back, never replicated and never stored.
//! - The purge-start counter (archive build only; `MPCE-E1081`): `Doc.purge_gen`,
//!   one more at every archive purge's Step (a), shared for good with the document's twins and its
//!   forks at its version (detached or not), read only by `PlacedCut::append_piece`. Set aside as
//!   local host protocol state, never replicated and never stored.
//! - The last record's seal: `Store.tail`, the
//!   16-byte MAC tag and the checksum of the last record this store took, as the host's store holds
//!   it, for the stale-store check. Host storage, derived from the records: set aside, in no digest.
//! - The purges in progress (archive build only): `Store.pending_purges`, the
//!   0x09 records' targets and epochs as the host's store holds them. Host storage, derived from
//!   the records: set aside, in no digest (their targets are also held in `Store.pending`).
//!   `Store.purges_taken`, the purges its records since the checkpoint hold, each with its position:
//!   derived from the records too, and set aside with them.
//! - Record 1's ceiling (archive build only): `Store.ckpt_ceiling`, its size with the room its purges
//!   may need, measured by the load or the adoption, and `Store.ckpt_grown`, the most that what was
//!   taken since can add to it. Host storage, derived from the records: set aside,
//!   in no digest.
//!   `Store.log_over`, the last log record a load found over its limit with that room, and the
//!   largest such size: from the records too, and set aside with it.
//! - Plants and test switches: `Doc.mutant`, `Doc.smutant`, `Doc.shortcut`, `Graph.plants`,
//!   `Graph.mutant`, `Graph.dhat_undercount`, `Graph.plant_hits`, `RootText.plain_fugue`, `RootText.per_char`,
//!   `RootText.hidden_twin`, `Doc._ballast`,
//!   `RootText.no_tour`, `RootText.force_tour`, `RootText.sib_off_by_one`,
//!   `RootText.tour_plants`, `RootText.bits_seen`, `RootText.ignore_col_bit`,
//!   `RootText.clear_col_bit`, `RootText.rulec_plant`, `ListRoot.rule`, `ListRoot.show_shadowed`,
//!   `Slots.plain_fugue`, `Slots.tour_off_by_one`, `Slots.walk_oracle`, `SlotSeq.no_lazy_close`, `Elem.inc`,
//!   `MapRoot.no_agent_tiebreak`, `MapRoot.delete_no_tombstone`, `MapRoot.nested_follows_key`,
//!   `Nested.edits`.
//! - Test-only bookkeeping of the run-cap check (`#[cfg(test)]`, not document state):
//!   `RootText.cap_touched` (the leaves an operation touched since the last `cap_note`); and of
//!   the in-S counts: `RootText.importing` (a checkpoint import is under way, its counts not kept
//!   until `repack`).
//!
//! The tour's open and close tokens (`SlotEnt.tok`) are read only to keep the slot tokens.

use std::collections::BTreeSet;

use super::*;
use crate::graph::compact::Prefix;
use crate::graph::store::AgentLog;
use crate::graph::Entry;
use crate::lists::SRoot;

/// The path form of `d` (same-path compares only, module docs): `(section, text)`, in a fixed order (module docs).
pub(crate) fn path_form(d: &Doc) -> Vec<(String, String)> {
    d.observed_sections()
}

/// The SHA-256 of [`path_form`] (each section's name and text, length-prefixed).
pub(crate) fn path_digest(d: &Doc) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for (name, t) in path_form(d) {
        for part in [name.as_bytes(), t.as_bytes()] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part);
        }
    }
    h.finalize().into()
}

/// A full dump of the structured state (every register, holder and order), for the
/// engine-against-engine checks (rebuilds, reload, fork, snapshots). `resolved`: include
/// `winner_resolved` (local provenance does not survive a relay).
pub(crate) fn dump(d: &(impl ReadStructured + ReadText), resolved: bool) -> String {
    let mut out = String::new();
    for r in d.schema().roots.clone() {
        match r.kind {
            RootKind::MovableList => {
                out += &format!(
                    "{}: list {:?}\n places {:?}\n hidden {:?}\n",
                    r.name,
                    d.list(&r.name),
                    d.places(&r.name),
                    d.hidden(&r.name)
                );
                let mut ks: Vec<Key> = d.places(&r.name).unwrap_or_default();
                ks.sort();
                for k in ks {
                    out += &format!(
                        " {k}: {:?} {:?} {:?} lc {:?} cu {:?}",
                        d.elem(&r.name, &k),
                        d.elem_id(&r.name, &k),
                        d.elem_value(&r.name, &k),
                        d.left_chain(&r.name, &k),
                        d.covering_undels(&r.name, &k)
                    );
                    for f in [Facet::Value, Facet::Position, Facet::Existence] {
                        out += &format!(" {f:?}={:?}", d.winner(&r.name, k.as_str(), f));
                        if resolved {
                            out += &format!("/{:?}", d.winner_resolved(&r.name, k.as_str(), f));
                        }
                    }
                    out += "\n";
                }
            }
            RootKind::Map => {
                out += &format!(
                    "{}: map {:?}\n roots {:?}\n",
                    r.name,
                    d.map(&r.name),
                    d.map_roots(&r.name)
                );
                for (k, _) in d.map_roots(&r.name).unwrap_or_default() {
                    out += &format!(" {k} (nested): {:?}\n", d.nested_map(&r.name, &k));
                }
                for (k, _) in d.map(&r.name).unwrap_or_default() {
                    out += &format!(" {k}: {:?}", d.winner(&r.name, &k, Facet::Value));
                    if resolved {
                        out += &format!("/{:?}", d.winner_resolved(&r.name, &k, Facet::Value));
                    }
                    out += "\n";
                }
            }
            _ => out += &format!("{}: text {:?}\n", r.name, d.text(&r.name)),
        }
    }
    out += &format!("version {:?}\n", d.version());
    out
}

impl Doc {
    fn observed_sections(&self) -> Vec<(String, String)> {
        classified!(
            self,
            Doc {
                read: [schema, texts, structs, store, ops],
                excluded: [
                    config,
                    resident,
                    live,
                    fork_holders,
                    parent_holds,
                    list_walk,
                    refusals,
                    // the open purge or cut window's id: local host protocol state, never replicated
                    // and never stored
                    switch,
                    // the purge-start counter (archive build): local host protocol state, never
                    // replicated and never stored
                    #[cfg(feature = "unstable-history-archive")]
                    purge_gen,
                    // local fault state, never replicated and never stored.
                    // Kept last, with no comma: the poisoned flag's one-writer
                    // scan (line4_rows_tests::poisoned_writers) reads a line `poisoned,` as a
                    // struct literal setting the flag
                    poisoned
                ]
            }
        );
        let mut out = vec![
            (
                "section 1 version".to_owned(),
                format!(
                    "version {:?}\nvector {:?}\napplied {:?}\n",
                    self.version(),
                    self.version_vector(),
                    self.applied_through()
                ),
            ),
            ("section 1 reads".to_owned(), dump(self, true)),
        ];
        classified!(
            &self.texts,
            Texts {
                read: [names, kinds, roots],
                excluded: []
            }
        );
        for (i, name) in self.texts.names.iter().enumerate() {
            if self.texts.is_text(i) {
                if let Some(r) = self.texts.roots.get(i) {
                    out.push((format!("section 2 text {name}"), r.observe()));
                }
            }
        }
        classified!(
            &self.structs,
            Structs {
                read: [roots],
                excluded: []
            }
        );
        for (i, r) in &self.structs.roots {
            let name = self.texts.names.get(*i).map_or("?", String::as_str);
            match r {
                SRoot::List(l) => {
                    for (part, t) in l.observe() {
                        out.push((format!("section 3 list {name} {part}"), t));
                    }
                }
                SRoot::Map(m) => {
                    let mut t = String::new();
                    m.observe(&mut t, "");
                    out.push((format!("section 4 map {name}"), t));
                }
            }
        }
        let g = self.store.observe();
        out.extend(graph_form(g));
        let mut ops = String::new();
        for (id, run) in self.ops.iter() {
            if !g.compacted(*id) {
                ops += &format!("{id:?} {run:?}\n");
            }
        }
        out.push(("section 6 ops".to_owned(), ops));
        out
    }
}

/// The path form's line for a compacted prefix, key-independent: its next,
/// top lamport, change count, whether its content chain is kept (it is `None` once a compacted
/// change's content digest was erased), its last changes and positions. The chains' bytes are MACs
/// under the replica's own digest key, so they are set aside (module docs). Under a test-only bug
/// the structure chain's bytes are printed again, and replicas under distinct keys disagree.
fn prefix_line(p: &Prefix) -> String {
    let chained = p.content.is_some();
    let (next, top, changes) = (p.next, p.top_lamport, p.changes);
    let (recent, max_at, c_max) = (&p.recent, p.max_at, p.c_max);
    let mut line = format!(" prefix next {next} top_lamport {top} changes {changes}");
    if false {
        line += &format!(" structure {:?}", p.structure);
    }
    line +=
        &format!(" content chained {chained} recent {recent:?} max_at {max_at:?} c_max {c_max}\n");
    line
}

fn graph_form(g: &Graph) -> Vec<(String, String)> {
    classified!(
        g,
        Graph {
            read: [
                agents,
                frontier,
                applied,
                events,
                changes,
                stable,
                stable_changes,
                compacted,
                compacted_max_at,
                floor,
                floor_changes
            ],
            excluded: [
                above_s,
                compaction,
                weight_above,
                work_total,
                maintenance_total,
                changes_applied,
                key,
                keyed,
                replica,
                // the per-replica key of the persistent sets' hashers: shapes trees, never a state
                pset_key,
                deferred_digests,
                order,
                prefix,
                resident_cap,
                heap,
                pos_index,
                pos_from,
                cut_index_ok,
                hits,
                deferred_units,
                ckpt_compaction,
                swap_deferrals,
                // the checkpoint gauge's counters (`Meter::checkpoint_bytes_bound`): sizes, never state
                ckpt_change_bytes,
                max_agent,
                ckpt_prefix_pairs,
            ]
        }
    );
    let mut agents = String::new();
    let mut ats = BTreeSet::new();
    for (a, log) in g.agents.iter() {
        classified!(
            log,
            AgentLog {
                read: [entries, stable, ext, pfx],
                // ext_child: derived from the held changes (a reopened document may lack a mark
                // on a change straddling S; the walks read them the same either way)
                excluded: [charged, debited, ext_child]
            }
        );
        agents += &format!(
            "agent {a} stable {} ext {:?}\n",
            log.stable,
            log.ext.iter().collect::<Vec<_>>()
        );
        if let Some(p) = log.pfx.as_deref() {
            // the keyed chains' bytes are set aside (module docs)
            classified!(
                p,
                Prefix {
                    read: [next, top_lamport, changes, content, recent, max_at, c_max],
                    excluded: [structure, kind]
                }
            );
            agents += &prefix_line(p);
        }
        for e in log.entries.iter() {
            classified!(
                e,
                Entry {
                    read: [start, len, lamport, parents, content, at, covered],
                    excluded: []
                }
            );
            let content = if e.content.is_erased() {
                "erased"
            } else {
                "present"
            };
            agents += &format!(
                " {}+{} lamport {} parents {:?} {content} at {:?} covered {}\n",
                e.start, e.len, e.lamport, e.parents, e.at, e.covered
            );
            ats.insert(e.at.get());
        }
    }
    let state = format!(
        "frontier {:?}\napplied {:?}\nevents {} changes {}\nS {:?} stable_changes {} compacted {} compacted_max_at {}\n",
        g.frontier, g.applied, g.events, g.changes, g.stable, g.stable_changes, g.compacted, g.compacted_max_at
    );
    // the tiered agents' floors (none on a graph that never tiered: the form is unchanged)
    let state = if g.floor.len() == 0 {
        state
    } else {
        let f: Vec<String> = g
            .floor
            .iter()
            .map(|(a, f)| {
                format!(
                    "{a}: next {} top {} m {}",
                    f.next,
                    f.top_lamport(),
                    f.c_max()
                )
            })
            .collect();
        format!("{state}floor {f:?} floor_changes {}\n", g.floor_changes)
    };
    let mut gc = g.clone();
    let mut positions = String::new();
    for at in ats {
        positions += &format!("at {at}: {:?}\n", gc.prefix_version(at));
    }
    vec![
        ("section 5 graph agents".to_owned(), agents),
        ("section 5 graph state".to_owned(), state),
        ("section 5 graph positions".to_owned(), positions),
    ]
}

// ---------------------------------------------------------------------------------------
// rows
