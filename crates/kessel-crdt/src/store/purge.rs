//! Purge at the store level.
//!
//! **What a purge is.** One event per root (`Segment::TextPurge`, one seq; the reference
//! model's purge is one event), by the purging agent, on top of the frontier, naming element
//! runs. Wherever it is applied it (a) deletes whatever of them is still live (the text
//! layer's part) and (b) erases the content of every element in them. Its own record and
//! its update carry IDs only. IDs, parents, lamport, lengths, positions and agents are kept,
//! so merges, positions and blame keep working, and the erased elements read
//! as removed in every version: the store keeps one copy of each element's content,
//! and after a purge it is a purged piece in every record that held it.
//!
//! **What the store does** (on its resident records; `Engine::purge` will read them through
//! the host's `RecordSource`):
//! - the purge's log record is appended through the same checks as any record (among them the
//!   load's purge check: its targets are inserts of their roots in earlier records);
//! - every earlier record holding content of a target is **rewritten**: each affected content
//!   piece is split into kept text and purged runs (a length, no bytes, no hash), and the
//!   structure and meta sections are untouched. The change's content digest is
//!   erased with its content; its structure digest stays;
//! - a compaction marker naming the rewritten records is appended.
//!
//! The same rewrite runs when a purge arrives from another replica (a relayed record), so
//! purge reaches every replica that applies it. On load, the purge check refuses
//! a store
//! whose purge targets' content survives in an earlier record (`MPCE-E563`): the host failed
//! to rewrite them, and the engine never serves that content.

use std::collections::BTreeMap;

use crate::codec::format::RecordIndex;
use crate::codec::id::{AgentId, EventId, IdRun, Lamport, Seq};
use crate::codec::{
    encode, Body, Canonical, ContentPiece, EventRun, Record, RecordBody, RunMeta, Segment,
    TextPurge,
};

use super::{Mutant, Store, StoreMutant};
use crate::erase::PurgeSpan;
use crate::graph::RawId;
use crate::history::RecordSource;
use crate::refusal::Refusal;

/// What a store-level purge produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StorePurged {
    /// The purge event's update for the wire: IDs only.
    pub(crate) update: Canonical,
    /// The purge event's log record (the next record).
    pub(crate) record: Canonical,
    /// The records to replace or append, in index order: every earlier record that held
    /// erased content, with its new bytes, then the compaction marker naming them (an
    /// append, after the purge's record). Empty when no record held any of the content.
    pub(crate) rewrite: Vec<(RecordIndex, Canonical)>,
}

/// Purge targets, per root name: element runs sorted by `(agent, seq)`, disjoint and merged.
pub(crate) type Targets = BTreeMap<String, Vec<IdRun>>;

/// Sort and merge runs (overlapping or continuing ones become one).
fn normalize(mut runs: Vec<IdRun>) -> Vec<IdRun> {
    normalize_in_place(&mut runs);
    runs
}

/// [`normalize`] in place: sorted by `(agent, seq)`, then each run joined to the one before it
/// when it overlaps or continues it.
fn normalize_in_place(runs: &mut Vec<IdRun>) {
    runs.sort();
    runs.dedup_by(|r, p| {
        let p_end = p.start.seq.get().saturating_add(p.len);
        let joins = p.start.agent == r.start.agent && r.start.seq.get() <= p_end;
        if joins {
            let end = p_end.max(r.start.seq.get().saturating_add(r.len));
            p.len = end - p.start.seq.get();
        }
        joins
    });
}

/// `runs` added to one root's targets `into`, which stay sorted, disjoint and merged (as
/// [`covered`] reads them), whatever order or overlap the two have.
pub(crate) fn add_runs(into: &mut Vec<IdRun>, runs: impl IntoIterator<Item = IdRun>) {
    into.extend(runs);
    normalize_in_place(into);
}

/// The elements of `t` that aren't in `gone`, per root, normalized (the host durability
/// contract: what an uncommitted purge targets that no committed purge erased before it).
pub(crate) fn targets_minus(t: Targets, gone: Targets) -> Targets {
    let mut out = Targets::new();
    for (root, runs) in t {
        let minus = normalize(gone.get(&root).cloned().unwrap_or_default());
        let mut left = Vec::new();
        for r in normalize(runs) {
            let a = r.start.agent;
            let mut from = r.start.seq.get();
            let to = from.saturating_add(r.len);
            for m in minus.iter().filter(|m| m.start.agent == a) {
                let ms = m.start.seq.get();
                let me = ms.saturating_add(m.len);
                if me <= from || ms >= to {
                    continue;
                }
                if ms > from {
                    left.push(run_of(a, from, ms));
                }
                from = from.max(me);
            }
            if from < to {
                left.push(run_of(a, from, to));
            }
        }
        if !left.is_empty() {
            out.insert(root, left);
        }
    }
    out
}

pub(crate) fn holds_insert(rec: &Record, targets: &Targets) -> bool {
    match &rec.body {
        RecordBody::Checkpoint(_) | RecordBody::StructuredCheckpoint(_) => {
            let c = rec.body.checkpoint();
            c.is_some_and(|c| checkpoint_holds_insert(c, targets))
        }
        _ => false,
    }
}

/// Whether checkpoint `c` holds a target element: in a run of its root (live or hidden), in a
/// compacted prefix of its agent, or in a change it lists.
fn checkpoint_holds_insert(c: &crate::codec::Checkpoint, targets: &Targets) -> bool {
    c.roots.iter().any(|root| {
        let Some(runs) = targets.get(&root.name) else {
            return false;
        };
        runs.iter().any(|t| {
            let a = t.start.agent;
            let from = t.start.seq.get();
            let to = from.saturating_add(t.len);
            let overlaps = |s0: u64, n: u64| s0 < to && from < s0.saturating_add(n);
            let run = root
                .runs
                .iter()
                .any(|r| r.start.agent == a && overlaps(r.start.seq.get(), r.len));
            let prefix = c.prefixes.iter().any(|p| p.agent == a && from < p.next);
            let change = c
                .changes
                .iter()
                .any(|ch| ch.agent == a && overlaps(ch.seq.get(), ch.len));
            run || prefix || change
        })
    })
}

/// The run of `agent`'s elements `from..to`.
fn run_of(agent: AgentId, from: u64, to: u64) -> IdRun {
    IdRun {
        start: EventId {
            agent,
            seq: Seq::new(from),
        },
        len: to - from,
    }
}

/// The purge targets a body carries (its `TextPurge` segments), per root.
pub(crate) fn targets_of(body: &Body) -> Targets {
    let mut t: Targets = BTreeMap::new();
    for run in &body.runs {
        for seg in &run.segments {
            if let Segment::TextPurge(p) = seg {
                if let Some(root) = body.root_name(p.root) {
                    t.entry(root.to_owned())
                        .or_default()
                        .extend(p.targets.iter().copied());
                }
            }
        }
    }
    t.into_iter().map(|(k, v)| (k, normalize(v))).collect()
}

/// Whether element `(agent, seq)` is in `runs` (sorted, disjoint).
fn covered(runs: &[IdRun], agent: AgentId, seq: u64) -> bool {
    let i = runs.partition_point(|r| (r.start.agent, r.start.seq.get()) <= (agent, seq));
    i.checked_sub(1)
        .and_then(|i| runs.get(i))
        .is_some_and(|r| r.start.agent == agent && seq < r.start.seq.get().saturating_add(r.len))
}

/// Whether the insert `(root, agent, first, len)` holds an element of `targets`.
fn intersects(targets: &Targets, root: &str, agent: AgentId, first: u64, len: u64) -> bool {
    let Some(runs) = targets.get(root) else {
        return false;
    };
    let end = first.saturating_add(len);
    runs.iter().any(|r| {
        r.start.agent == agent
            && r.start.seq.get() < end
            && first < r.start.seq.get().saturating_add(r.len)
    })
}

/// Whether every target element is an insert of its root in the store's index or in `also`
/// (the record being taken) (S7; `E661` when a host asks for it).
pub(crate) fn all_inserted(
    store: &Store,
    also: Option<&Record>,
    targets: &Targets,
    reads: Option<&dyn RecordSource>,
) -> Result<bool, Refusal> {
    bench_tag!("purge::all_inserted");
    let also_kept = also.map(|r| super::kept_of(r, 0, &mut super::RootNames::default()));
    let mut idx: BTreeMap<(String, AgentId, u64), u64> = BTreeMap::new();
    let add = |idx: &mut BTreeMap<(String, AgentId, u64), u64>, inserts: &[super::Insert]| {
        for (root, agent, first, len) in inserts {
            idx.insert((root.to_string(), *agent, *first), *len);
        }
    };
    for (_, inserts) in store.index().all_inserts() {
        add(&mut idx, inserts);
    }
    if let Some(k) = &also_kept {
        add(&mut idx, &k.inserts);
    }
    if all_covered(&idx, targets) {
        return Ok(true);
    }
    let unindexed = store.unindexed();
    let Some(src) = reads else {
        return Ok(!unindexed.is_empty());
    };
    for j in unindexed {
        let rec = store.read(src, j)?;
        add(
            &mut idx,
            &super::kept_of(&rec, 0, &mut super::RootNames::default()).inserts,
        );
    }
    Ok(all_covered(&idx, targets))
}

/// Whether the indexed inserts `idx` cover every target element.
fn all_covered(idx: &BTreeMap<(String, AgentId, u64), u64>, targets: &Targets) -> bool {
    targets.iter().all(|(root, runs)| {
        runs.iter().all(|t| {
            // walk the run through the insert segments that cover it
            let (agent, mut seq) = (t.start.agent, t.start.seq.get());
            let end = seq.saturating_add(t.len);
            while seq < end {
                let hit = idx.range(..=(root.clone(), agent, seq)).next_back();
                match hit {
                    Some(((r, a, s), len))
                        if r == root && *a == agent && seq < s.saturating_add(*len) =>
                    {
                        seq = s.saturating_add(*len);
                    }
                    _ => return false,
                }
            }
            true
        })
    })
}

/// The first event of every change whose inserts the targets touch (their content digests
/// go with the content).
///
/// Every change overlapping a target element, not only the one at the insert's first seq: a
/// checkpoint's run can span several changes of one agent (a purge after a cut must not leave the
/// later changes' digests in memory).
///
/// From the targets themselves (an element's ID is its insert event, so the change
/// holding it is the graph's entry holding that ID), not the store index, which keeps no
/// inserts for a checkpoint or for compacted records. A target inside a compacted prefix has
/// no entry: that prefix's content chain is erased instead (`Store::take`), and finding its
/// record is the purge's records scan (`Store::unindexed`).
pub(crate) fn changes_holding(graph: &crate::graph::Graph, targets: &Targets) -> Vec<RawId> {
    let mut out = Vec::new();
    for runs in targets.values() {
        for t in runs {
            let a = t.start.agent;
            {
                let (mut from, to) = (t.start.seq.get(), t.start.seq.get().saturating_add(t.len));
                let next = graph.compacted_next(a.get());
                if from < next {
                    from = next;
                }
                while from < to {
                    let Some(e) = graph.entry_of(RawId::new(a.get(), from)) else {
                        break;
                    };
                    out.push(RawId::new(a.get(), e.start));
                    from = e.end();
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// The records of the index that hold an insert of a target: the only ones a purge reads.
pub(crate) fn candidates(store: &Store, targets: &Targets) -> Vec<usize> {
    let mut out: Vec<usize> = store
        .index()
        .all_inserts()
        .filter(|(_, ins)| {
            ins.iter()
                .any(|(root, a, f, n)| intersects(targets, root, *a, *f, *n))
        })
        .map(|(j, _)| j)
        .collect();
    out.extend(store.unindexed());
    out.sort_unstable();
    out.dedup();
    out
}

/// Erase the targets' content in one record's body; returns the first event of each run whose
/// content changed. Structure and meta are untouched.
fn erase_body(body: &mut Body, targets: &Targets) -> Vec<RawId> {
    let mut changed = Vec::new();
    let roots = body.roots.clone();
    for run in &mut body.runs {
        let mut seq = run.seq.get();
        let mut run_changed = false;
        for seg in &mut run.segments {
            let len = seg.len();
            if let Segment::TextInsert(s) = seg {
                let runs = roots.get(s.root as usize).and_then(|r| targets.get(r));
                if let Some(runs) = runs {
                    let mut out: Vec<ContentPiece> = Vec::with_capacity(s.content.len());
                    let push = |out: &mut Vec<ContentPiece>,
                                purged: bool,
                                ch: Option<char>,
                                n: u64| match (
                        out.last_mut(),
                        purged,
                    ) {
                        (Some(ContentPiece::Purged(k)), true) => *k += n,
                        (Some(ContentPiece::Text(t)), false) => {
                            if let Some(c) = ch {
                                t.push(c)
                            }
                        }
                        (_, true) => out.push(ContentPiece::Purged(n)),
                        (_, false) => {
                            out.push(ContentPiece::Text(ch.map(String::from).unwrap_or_default()))
                        }
                    };
                    let mut k = seq;
                    for piece in &s.content {
                        match piece {
                            ContentPiece::Purged(n) => {
                                push(&mut out, true, None, *n);
                                k = k.saturating_add(*n);
                            }
                            ContentPiece::Text(t) => {
                                for c in t.chars() {
                                    let gone = covered(runs, run.agent, k);
                                    run_changed |= gone;
                                    push(&mut out, gone, Some(c), 1);
                                    k = k.saturating_add(1);
                                }
                            }
                        }
                    }
                    s.content = out;
                }
            }
            seq = seq.saturating_add(len);
        }
        if run_changed {
            changed.push(RawId::new(run.agent.get(), run.seq.get()));
        }
    }
    changed
}

/// Whether any record (read back through `src`, or `also`) still holds content of a target
/// (S7 on load). Reads only the records whose inserts the targets touch.
pub(crate) fn any_unerased(
    store: &Store,
    src: &dyn RecordSource,
    also: Option<&Record>,
    targets: &Targets,
) -> Result<bool, Refusal> {
    bench_tag!("purge::any_unerased");
    if let Some(RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. }) =
        also.map(|r| &r.body)
    {
        if holds_content(body, targets) {
            return Ok(true);
        }
    }
    for j in candidates(store, targets) {
        match &store.read(src, j)?.body {
            RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. }
                if holds_content(body, targets) =>
            {
                return Ok(true)
            }
            b @ (RecordBody::Checkpoint(_) | RecordBody::StructuredCheckpoint(_))
                if b.checkpoint().is_some_and(|c| checkpoint_holds(c, targets)) =>
            {
                return Ok(true)
            }
            _ => {}
        }
    }
    Ok(false)
}

/// Whether `body` holds the content (a text piece) of any target element. Reads only.
fn holds_content(body: &Body, targets: &Targets) -> bool {
    body.runs.iter().any(|run| {
        let mut seq = run.seq.get();
        run.segments.iter().any(|seg| {
            let first = seq;
            seq = seq.saturating_add(seg.len());
            let Segment::TextInsert(s) = seg else {
                return false;
            };
            let Some(runs) = body.root_name(s.root).and_then(|r| targets.get(r)) else {
                return false;
            };
            let mut k = first;
            s.content.iter().any(|piece| match piece {
                ContentPiece::Purged(n) => {
                    k = k.saturating_add(*n);
                    false
                }
                ContentPiece::Text(t) => t.chars().any(|_| {
                    let hit = covered(runs, run.agent, k);
                    k = k.saturating_add(1);
                    hit
                }),
            })
        })
    })
}

/// Erase the targets' content in one record (the record being written); returns the first
/// event of each run whose content changed.
pub(crate) fn erase_record(rec: &mut Record, targets: &Targets) -> Vec<RawId> {
    match &mut rec.body {
        RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => {
            erase_body(body, targets)
        }
        b @ (RecordBody::Checkpoint(_) | RecordBody::StructuredCheckpoint(_)) => b
            .checkpoint_mut()
            .map_or_else(Vec::new, |c| erase_checkpoint(c, targets, false)),
        _ => Vec::new(),
    }
}

/// Erase the targets' content in a checkpoint: each live run that holds a
/// target is split, its purged part hidden (no text); **every** change that held a target
/// element loses its content digest, whether the element is live or was
/// already hidden (deleted before the cut): a digest left behind would let whoever holds the
/// store and its key confirm a guess at the erased text. Returns the first event of each
/// change whose content or digest changed.
fn erase_checkpoint(
    c: &mut crate::codec::Checkpoint,
    targets: &Targets,
    keep_hidden: bool,
) -> Vec<RawId> {
    let before = crate::doc_bytes::text_checkpoint_bytes(c);
    let changed = erase_checkpoint_content(c, targets, keep_hidden);
    let erased = before.saturating_sub(crate::doc_bytes::text_checkpoint_bytes(c));
    c.doc_bytes = c.doc_bytes.saturating_sub(erased);
    changed
}

/// [`erase_checkpoint`]'s erasure, its `doc_bytes` left as it was.
fn erase_checkpoint_content(
    c: &mut crate::codec::Checkpoint,
    targets: &Targets,
    keep_hidden: bool,
) -> Vec<RawId> {
    use crate::codec::CheckpointRun;
    let mut hit: Vec<(AgentId, u64, u64)> = Vec::new();
    let mut text_hit = false;
    for root in &mut c.roots {
        let Some(runs) = targets.get(&root.name) else {
            continue;
        };
        let mut out: Vec<CheckpointRun> = Vec::with_capacity(root.runs.len());
        for run in std::mem::take(&mut root.runs) {
            let (agent, s0) = (run.start.agent, run.start.seq.get());
            let end = s0.saturating_add(run.len);
            // the target elements this run holds, as ID ranges (hidden runs included, unless
            // planted `KeepHiddenDigests`)
            if !(keep_hidden && run.text.is_none()) {
                for t in runs.iter().filter(|t| t.start.agent == agent) {
                    let (a, b) = (
                        t.start.seq.get().max(s0),
                        t.start.seq.get().saturating_add(t.len).min(end),
                    );
                    if a < b {
                        hit.push((agent, a, b));
                    }
                }
            }
            let Some(text) = &run.text else {
                out.push(run);
                continue;
            };
            if !(0..run.len).any(|k| covered(runs, agent, s0.saturating_add(k))) {
                out.push(run);
                continue;
            }
            // pieces of equal "purged" status, in order
            let chars: Vec<char> = text.chars().collect();
            let mut k = 0u64;
            while k < run.len {
                let gone = covered(runs, agent, s0.saturating_add(k));
                let mut e = k + 1;
                while e < run.len && covered(runs, agent, s0.saturating_add(e)) == gone {
                    e += 1;
                }
                let piece_text: Option<String> = if gone {
                    None
                } else {
                    Some(
                        chars
                            .iter()
                            .skip(k as usize)
                            .take((e - k) as usize)
                            .collect(),
                    )
                };
                text_hit |= gone;
                out.push(CheckpointRun::new(
                    EventId {
                        agent,
                        seq: Seq::new(s0.saturating_add(k)),
                    },
                    e - k,
                    if k == 0 { run.place } else { None },
                    run.right,
                    run.prov.map(|p| EventId {
                        agent: p.agent,
                        seq: Seq::new(p.seq.get().saturating_add(k)),
                    }),
                    piece_text,
                    run.collapsed,
                    // r2.2: inside a collapsed run every element but the first has no left child
                    // below C (it would sit between it and the one before) and every element but
                    // the last has a right child below C (the next): a piece keeps the run's bit
                    // at the run's own end only
                    if k == 0 { run.left_child } else { false },
                    if e == run.len {
                        run.right_child
                    } else {
                        run.collapsed
                    },
                ));
                k = e;
            }
        }
        // canonical again (the form the engine writes): pieces that continue each other merge
        let mut merged: Vec<CheckpointRun> = Vec::with_capacity(out.len());
        for run in out {
            if let Some(last) = merged.last_mut() {
                let ids = last.start.agent == run.start.agent
                    && last.start.seq.get().checked_add(last.len) == Some(run.start.seq.get());
                let prov = match (last.prov, run.prov) {
                    (None, None) => true,
                    (Some(x), Some(y)) => {
                        x.agent == y.agent && x.seq.get().checked_add(last.len) == Some(y.seq.get())
                    }
                    _ => false,
                };
                // a collapsed run joins only a collapsed one, and only where the joined run's
                // inner bits hold (the first's last element has a right child below C, the
                // second's first none on its left): r2.2
                let collapsed_ok = last.collapsed == run.collapsed
                    && (!run.collapsed || (last.right_child && !run.left_child));
                if ids
                    && prov
                    && collapsed_ok
                    && run.place.is_none()
                    && run.right == last.right
                    && last.text.is_some() == run.text.is_some()
                {
                    last.len += run.len;
                    last.right_child = run.right_child;
                    if let (Some(a), Some(b)) = (&mut last.text, &run.text) {
                        a.push_str(b);
                    }
                    continue;
                }
            }
            merged.push(run);
        }
        root.runs = merged;
    }
    let mut changed = Vec::new();
    for (agent, from, to) in hit {
        // every change of `agent` overlapping [from, to): from the one holding `from` on
        let mut i = c
            .changes
            .partition_point(|ch| (ch.agent, ch.seq.get()) <= (agent, from))
            .saturating_sub(1);
        while let Some(ch) = c.changes.get_mut(i) {
            if (ch.agent, ch.seq.get()) >= (agent, to) || ch.agent > agent {
                break;
            }
            // a change holding a target: its digest goes; it changed if the digest was there or
            // live text of the record went (a change already without a digest, re-purged)
            if ch.agent == agent
                && from < ch.seq.get().saturating_add(ch.len)
                && (ch.content_digest.take().is_some() || text_hit)
            {
                changed.push(RawId::new(agent.get(), ch.seq.get()));
            }
            i += 1;
        }
        if let Some(p) = c
            .prefixes
            .iter_mut()
            .find(|p| p.agent == agent && from < p.next)
        {
            if p.content.take().is_some() || text_hit {
                changed.push(RawId::new(agent.get(), 0));
            }
        } else if text_hit
            && c.floor
                .agents
                .iter()
                .any(|f| f.agent == agent && from < f.next)
        {
            // a target of a TIERED agent (its floor, no prefix, no
            // listed change) whose live text this record held: the record changed, so it is
            // rewritten as for a prefix (else the purged text stays in the store)
            changed.push(RawId::new(agent.get(), 0));
        }
    }
    changed.sort();
    changed.dedup();
    changed
}

/// Whether a checkpoint holds the content of any target element, **or the content digest of
/// a change that held one** (the digest goes with the content; live or hidden in the
/// checkpoint alike). Reads only.
fn checkpoint_holds(c: &crate::codec::Checkpoint, targets: &Targets) -> bool {
    let text = c.roots.iter().any(|root| {
        let Some(runs) = targets.get(&root.name) else {
            return false;
        };
        root.runs.iter().any(|run| {
            run.text.is_some()
                && (0..run.len)
                    .any(|k| covered(runs, run.start.agent, run.start.seq.get().saturating_add(k)))
        })
    });
    let prefix = c.roots.iter().any(|root| {
        let Some(runs) = targets.get(&root.name) else {
            return false;
        };
        runs.iter().any(|t| {
            c.prefixes.iter().any(|p| {
                p.agent == t.start.agent && t.start.seq.get() < p.next && p.content.is_some()
            })
        })
    });
    text || prefix
        || c.roots.iter().any(|root| {
            let Some(runs) = targets.get(&root.name) else {
                return false;
            };
            runs.iter().any(|t| {
                let (agent, from, to) = (
                    t.start.agent,
                    t.start.seq.get(),
                    t.start.seq.get().saturating_add(t.len),
                );
                // the changes (sorted by agent, seq) overlapping [from, to): a target element in a
                // change the checkpoint lists is one of its inserts (S7's `all_inserted`)
                let i = c
                    .changes
                    .partition_point(|ch| (ch.agent, ch.seq.get()) <= (agent, from))
                    .saturating_sub(1);
                c.changes[i.min(c.changes.len())..]
                    .iter()
                    .take_while(|ch| (ch.agent, ch.seq.get()) < (agent, to))
                    .any(|ch| {
                        ch.agent == agent
                            && ch.content_digest.is_some()
                            && from < ch.seq.get().saturating_add(ch.len)
                    })
            })
        })
}

/// A record's content bytes (`crate::doc_bytes`): a log record's body, a checkpoint's text and
/// sections, a part's sections.
fn record_bytes(rec: &Record, limits: &crate::codec::Limits) -> u64 {
    match &rec.body {
        RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => {
            crate::doc_bytes::body_bytes(body, limits)
        }
        RecordBody::Checkpoint(c) => crate::doc_bytes::text_checkpoint_bytes(c),
        RecordBody::StructuredCheckpoint(c) => crate::doc_bytes::text_checkpoint_bytes(&c.text)
            .saturating_add(crate::doc_bytes::sections_bytes(&c.roots)),
        RecordBody::CheckpointPart(p) => crate::doc_bytes::sections_bytes(&p.roots),
        _ => 0,
    }
}

/// What [`erase_apply`] returns: for each record rewritten, its index, its new bytes and the first
/// event of each run whose content changed.
pub(crate) type Erased = Vec<(usize, Canonical, Vec<RawId>)>;

/// One rewrite [`erase_plan`] made and [`erase_apply`] takes: the record's index, its new sealed
/// bytes, the first event of each run whose content changed, and the content bytes it no longer
/// holds.
pub(crate) struct Planned {
    j: usize,
    bytes: Canonical,
    changed: Vec<RawId>,
    erased: u64,
}

/// The rewrite of the earlier records holding the targets' content, made and changing NOTHING:
/// each such record read through the host's store, its
/// targets' content erased and its new bytes sealed. Every step that can refuse is here (a read,
/// `E561`/`E563`; a seal, `E566`), so a refusal leaves the store as it was. Under
/// `KeepPurgedContent` nothing is rewritten; under `RewriteFirstOnly`, only the first record that
/// held any.
pub(crate) fn erase_plan(
    store: &Store,
    src: &dyn RecordSource,
    targets: &Targets,
    mutant: Mutant,
) -> Result<Vec<Planned>, Refusal> {
    bench_tag!("purge::erase");
    let mut out = Vec::new();
    if mutant.is(StoreMutant::KeepPurgedContent) {
        return Ok(out);
    }
    let mut read = Vec::new();
    for j in candidates(store, targets) {
        // the record and the graph section's version it is stored at (its bytes aren't kept)
        let (rec, entry) = store.read_entry(src, j)?;
        read.push((j, rec, super::found_version(&entry)?));
    }
    for (j, mut rec, found) in read {
        let held = record_bytes(&rec, &store.limits);
        let changed = match &mut rec.body {
            b @ (RecordBody::Checkpoint(_) | RecordBody::StructuredCheckpoint(_)) => {
                b.checkpoint_mut().map_or_else(Vec::new, |c| {
                    erase_checkpoint(c, targets, mutant.is(StoreMutant::KeepHiddenDigests))
                })
            }
            _ => erase_record(&mut rec, targets),
        };
        if changed.is_empty() {
            continue;
        }
        let erased = held.saturating_sub(record_bytes(&rec, &store.limits));
        let bytes = store.seal_at_version(&rec, j as u64, found)?;
        out.push(Planned {
            j,
            bytes,
            changed,
            erased,
        });
        if mutant.is(StoreMutant::RewriteFirstOnly) {
            break;
        }
    }
    Ok(out)
}

/// [`erase_plan`]'s rewrites taken into the store, which can't refuse: the store's index takes
/// each new checksum (and the tail's seal, for the last record), and its content bytes drop by
/// what each erased.
pub(crate) fn erase_apply(store: &mut Store, plan: Vec<Planned>) -> Erased {
    let mut out = Vec::with_capacity(plan.len());
    for Planned {
        j,
        bytes,
        changed,
        erased,
    } in plan
    {
        store.doc_bytes = store.doc_bytes.saturating_sub(erased);
        store.index.set_crc(j, super::crc_of(bytes.as_bytes()));
        store.reseal_tail(j as u64, bytes.as_bytes());
        out.push((j, bytes, changed));
    }
    out
}

impl Store {
    /// Purge `spans` as agent `by`: one purge event per root, on top of the
    /// frontier, appended as the next record; every earlier record holding the spans' content
    /// rewritten; a compaction marker naming them. `MPCE-E660` for no spans or an empty one,
    /// `MPCE-E661` for an element that isn't an insert of its span's root. On a refusal
    /// nothing changes.
    ///
    /// Only a
    /// marker can refuse after the purge's record is taken, and only on an engine bug: the
    /// engine then poisons the document (`MPCE-E990`), so nothing is written out of step.
    ///
    /// `spans` may name any
    /// number of roots (each `PurgeSpan` carries its root; spans of one root are merged). The
    /// purge is **one change, one record**: one purge event (one seq) per root, roots in byte
    /// order, consecutive seqs of `by`. Every root is checked before anything changes, so a
    /// refusal on any root refuses the whole call: no record, no seq consumed, no rewrite, the
    /// replica unchanged. One record also keeps it whole on the wire: a replica that applies it
    /// erases every root's copy, never some.
    ///
    /// The host writes `record`, then `rewrite` (the rewritten records
    /// and the marker), in one transaction.
    pub(crate) fn purge(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        src: &dyn RecordSource,
    ) -> Result<StorePurged, Refusal> {
        self.in_step(src)?;
        if self.write_mutant.is(StoreMutant::PartialMultiRoot) {
            return self.purge_root_by_root(by, spans, src);
        }
        self.purge_inner(by, spans, src)
    }

    fn purge_inner(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        src: &dyn RecordSource,
    ) -> Result<StorePurged, Refusal> {
        if spans.is_empty()
            || spans
                .iter()
                .any(|s| s.runs.is_empty() || s.runs.iter().any(|r| r.len == 0))
        {
            return Err(Refusal::PurgeEmpty);
        }
        let mut t: Targets = BTreeMap::new();
        for s in spans {
            t.entry(s.root.clone())
                .or_default()
                .extend(s.runs.iter().copied());
        }
        let targets: Targets = t.into_iter().map(|(k, v)| (k, normalize(v))).collect();
        if !all_inserted(self, None, &targets, Some(src))? {
            return Err(Refusal::PurgeUnknown);
        }
        let plants = crate::graph::fold::FoldPlants::default();
        let plan = self
            .graph
            .plan_fold(by.get(), self.limits.parents_per_event, plants)?;
        let (parents, lamport) = (plan.parents.clone(), plan.lamport);
        let roots: Vec<String> = targets.keys().cloned().collect();
        let segments = targets
            .values()
            .enumerate()
            .map(|(i, runs)| {
                Ok(Segment::TextPurge(TextPurge {
                    root: u32::try_from(i)
                        .map_err(|_| Refusal::Invariant { name: "root index" })?,
                    targets: runs.clone(),
                }))
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        let run = EventRun::new(
            by,
            Seq::new(plan.start),
            Lamport::new(lamport),
            parents
                .iter()
                .map(|p| crate::bridge::event_id(*p))
                .collect::<Result<_, _>>()?,
            segments,
            RunMeta::default(),
        );
        let mut runs = Vec::with_capacity(plan.merges.len() + 1);
        for (seq, lamport, parents) in &plan.merges {
            runs.push(EventRun::new(
                by,
                Seq::new(*seq),
                Lamport::new(*lamport),
                parents
                    .iter()
                    .map(|p| crate::bridge::event_id(*p))
                    .collect::<Result<_, _>>()?,
                vec![crate::codec::Segment::merge()],
                RunMeta::default(),
            ));
        }
        runs.push(run);
        // debug and test builds: a purge's runs too
        #[cfg(debug_assertions)]
        for r in &runs {
            crate::graph::check::assert_written_one_per_line(r);
        }
        let body = Body::new(roots, runs);
        // a purge past a decoder bound is `ChangeTooLarge` (MPCE-E980), as a local edit's
        let update = encode::update(&body, &self.limits).map_err(too_large)?;
        let plan = if self.write_mutant.is(StoreMutant::SkipRewriteAfter) || false {
            None
        } else {
            let mut all = self.pending.clone();
            for (root, runs) in &targets {
                add_runs(all.entry(root.clone()).or_default(), runs.iter().copied());
            }
            Some(erase_plan(self, src, &all, self.write_mutant)?)
        };
        let record = self.append_log_inner(body, src)?;
        let rewrite = match plan {
            Some(plan) => self.finish_rewrite(plan, src)?,
            None => self.rewrite_inner(src)?,
        };
        Ok(StorePurged {
            update,
            record,
            rewrite,
        })
    }
}

impl Store {
    /// The `PartialMultiRoot` planted bug: each root purged as its own call, in order, so a
    /// later root's refusal leaves the earlier ones applied.
    fn purge_root_by_root(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        src: &dyn RecordSource,
    ) -> Result<StorePurged, Refusal> {
        let mut roots: Vec<String> = spans.iter().map(|s| s.root.clone()).collect();
        roots.sort();
        roots.dedup();
        let saved = self.write_mutant;
        self.write_mutant = Mutant::NONE;
        let mut last = Err(Refusal::PurgeEmpty);
        for root in roots {
            let mine: Vec<PurgeSpan> = spans.iter().filter(|s| s.root == root).cloned().collect();
            last = self.purge_inner(by, &mine, src);
            if last.is_err() {
                break;
            }
        }
        self.write_mutant = saved;
        last
    }
}

/// A purge's encoding refused by the decoder's own bounds: `ChangeTooLarge` (`MPCE-E980`, naming
/// the bound), as `Doc::too_large` maps a local edit's; anything else stays the decoder's.
fn too_large(e: crate::codec::DecodeRefusal) -> Refusal {
    use crate::codec::DecodeRefusal as D;
    match e {
        D::CountOverBound { bound } => Refusal::ChangeTooLarge { bound },
        D::FrameTooLarge => Refusal::ChangeTooLarge {
            bound: "frame_bytes",
        },
        D::Amplification => Refusal::ChangeTooLarge {
            bound: "alloc_per_input_byte",
        },
        other => Refusal::Decode(other),
    }
}
