//! Purge at the store level.
//!
//! **What a purge is.** An event per root, or several past `events_per_update` target runs
//! (`Segment::TextPurge`, one seq; the reference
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
use crate::codec::id::{AgentId, ApplyPos, EventId, IdRun, Lamport, Seq};
use crate::codec::{
    encode, Body, Canonical, ContentPiece, EventRun, Limits, Record, RecordBody, RunMeta, Segment,
    TextPurge,
};

use super::{CarriedLink, Mutant, Store, StoreMutant};
use crate::engine::{id_len, vlen};
use crate::erase::PurgeSpan;
use crate::graph::RawId;
use crate::history::RecordSource;
use crate::refusal::Refusal;

/// What a store-level purge produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StorePurged {
    /// The purge's changes, in order: one, unless one record can't hold it.
    pub(crate) changes: Vec<PurgedChange>,
    /// The records to replace or append, in index order: every earlier record that held
    /// erased content, with its new bytes, then the compaction marker naming them (an
    /// append, after the purge's records). Empty when no record held any of the content.
    pub(crate) rewrite: Vec<(RecordIndex, Canonical)>,
}

/// One change of a purge, taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PurgedChange {
    /// What the record holds.
    pub(crate) body: Body,
    /// Its update for the wire when one update holds it: IDs only.
    pub(crate) update: Option<Canonical>,
    /// Its wire parts, in order, when one update can't.
    pub(crate) parts: Vec<Canonical>,
    /// Its log record (the next record).
    pub(crate) record: Canonical,
    /// Its position.
    pub(crate) at: ApplyPos,
    /// The work units its append took.
    pub(crate) units: u64,
}

/// How a change of several runs is cut into wire parts, before anything is taken.
pub(crate) type CutParts<'a> =
    dyn Fn(&Body, &crate::graph::pset::PSetKey) -> Result<Vec<Canonical>, Refusal> + 'a;

/// An archiving purge's own check of its targets (Step (a): its purge in progress sized,
/// `MPCE-E980` bound `"purge_pending_parts"`), asked right after the store's definite
/// `MPCE-E661` and before anything is taken: its refusal refuses the purge with nothing changed.
pub(crate) type BeforeTake<'a> = dyn FnMut(&Targets) -> Result<(), Refusal> + 'a;

/// Purge targets, per root name: element runs sorted by `(agent, seq)`, disjoint and merged. Every
/// `Targets` is made by [`targets_of`], [`add_runs`], [`targets_minus`] or `Store::purge`, which
/// normalize each root ([`normalize`]): [`covered`] and [`overlapping`] search them.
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
            for m in overlapping(&minus, a, from, to) {
                let ms = m.start.seq.get();
                let me = ms.saturating_add(m.len);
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
        let run = root.runs.iter().any(|r| {
            let first = r.start.seq.get();
            let end = first.saturating_add(r.len);
            !overlapping(runs, r.start.agent, first, end).is_empty()
        });
        run || runs
            .iter()
            .any(|t| prefix_holding(c, t).is_some() || changes_over(c, *t).next().is_some())
    })
}

/// The compacted prefix of checkpoint `c` that holds an element of `t`.
fn prefix_holding<'a>(
    c: &'a crate::codec::Checkpoint,
    t: &IdRun,
) -> Option<&'a crate::codec::CheckpointPrefix> {
    let i = entry_of(&c.prefixes, t.start.agent, |p| p.agent)?;
    c.prefixes.get(i).filter(|p| t.start.seq.get() < p.next)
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

/// One past the last element of `r`.
fn end_of(r: &IdRun) -> u64 {
    r.start.seq.get().saturating_add(r.len)
}

/// Whether every root's runs are sorted by `(agent, seq)`, disjoint and merged, as [`Targets`]
/// says.
fn in_order(targets: &Targets) -> bool {
    targets.values().all(|runs| {
        runs.iter()
            .zip(runs.iter().skip(1))
            .all(|(a, b)| (a.start.agent, end_of(a)) < (b.start.agent, b.start.seq.get()))
    })
}

/// The runs of `runs` (sorted, disjoint) that hold an element of `agent`'s `first..end`, in
/// order: searched for, so the cost is the search and the runs found.
fn overlapping(runs: &[IdRun], agent: AgentId, first: u64, end: u64) -> &[IdRun] {
    // the first run that ends past `first`: it may begin before it
    let from = runs.partition_point(|r| (r.start.agent, end_of(r)) <= (agent, first));
    let rest = &runs[from..];
    let found = rest
        .iter()
        .take_while(|r| r.start.agent == agent && r.start.seq.get() < end);
    &rest[..found.count()]
}

/// Where `agent`'s entry is in `list`: a checkpoint's prefixes or its floor's agents, strictly
/// ascending by agent (the decoder refuses any other order).
fn entry_of<T>(list: &[T], agent: AgentId, of: impl Fn(&T) -> AgentId) -> Option<usize> {
    list.binary_search_by(|e| of(e).cmp(&agent)).ok()
}

/// The changes checkpoint `c` lists (sorted by `(agent, seq)`, disjoint) that hold an element of
/// `t`.
fn changes_over(
    c: &crate::codec::Checkpoint,
    t: IdRun,
) -> impl Iterator<Item = &crate::codec::CheckpointChange> {
    let (agent, from, to) = (t.start.agent, t.start.seq.get(), end_of(&t));
    let i = c
        .changes
        .partition_point(|ch| (ch.agent, ch.seq.get()) <= (agent, from))
        .saturating_sub(1);
    c.changes[i..]
        .iter()
        .take_while(move |ch| (ch.agent, ch.seq.get()) < (agent, to))
        .filter(move |ch| ch.agent == agent && from < ch.seq.get().saturating_add(ch.len))
}

/// Whether the insert `(root, agent, first, len)` holds an element of `targets`.
fn intersects(targets: &Targets, root: &str, agent: AgentId, first: u64, len: u64) -> bool {
    targets
        .get(root)
        .is_some_and(|runs| !overlapping(runs, agent, first, first.saturating_add(len)).is_empty())
}

/// Whether every target element is an insert of its root in the store's index or in `also`
/// (the record being taken) (S7; `E661` when a host asks for it).
///
/// One sorted list of the inserts' keys, their root names borrowed (from the index, the record
/// being taken, or the records read back), not a map holding a copy of every name: the same
/// answers as the old map (test builds check every call against it, `all_inserted_old`).
pub(crate) fn all_inserted(
    store: &Store,
    also: Option<&Record>,
    targets: &Targets,
    reads: Option<&dyn RecordSource>,
) -> Result<bool, Refusal> {
    bench_tag!("purge::all_inserted");
    let also_kept = also.map(|r| super::kept_of(r, 0, &mut super::RootNames::default()));
    // the records read back (unindexed) are held here, so the keys can borrow their names
    let mut read: Vec<super::Kept> = Vec::new();
    let indexed = store.index().all_inserts().flat_map(|(_, ins)| ins.iter());
    let also_ins = also_kept.iter().flat_map(|k| k.inserts.iter());
    let mut keys: Vec<InsertKey<'_>> = indexed.chain(also_ins).map(key_of).collect();
    settle(&mut keys);
    let new = if all_covered(&keys, targets) {
        true
    } else {
        let unindexed = store.unindexed();
        match reads {
            None => !unindexed.is_empty(),
            Some(src) => {
                for j in unindexed {
                    let rec = store.read_raw(src, j)?;
                    read.push(super::kept_of(&rec, 0, &mut super::RootNames::default()));
                }
                // after the others, as the old map took them (a later equal key replaces one)
                keys.extend(read.iter().flat_map(|k| k.inserts.iter()).map(key_of));
                settle(&mut keys);
                all_covered(&keys, targets)
            }
        }
    };
    Ok(new)
}

/// One insert as [`all_inserted`] searches it: `(root, agent, first seq)` and its length, its root
/// name borrowed.
type InsertKey<'a> = ((&'a str, AgentId, u64), u64);

/// An index insert as its [`InsertKey`].
fn key_of(ins: &super::Insert) -> InsertKey<'_> {
    let (root, agent, first, len) = ins;
    ((root.as_str(), *agent, *first), *len)
}

/// `keys` sorted by key, equal keys kept once with the LAST one's length (the old map's insert
/// replaced the value: the sort is stable, so the last of equal keys is the latest taken).
fn settle(keys: &mut Vec<InsertKey<'_>>) {
    keys.sort_by_key(|k| k.0);
    keys.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 = later.1;
        }
        same
    });
}

/// Whether the inserts `keys` (sorted, keys distinct: [`settle`]) cover every target element:
/// each element's insert is the last key at or before it, as the old map's range search found it.
fn all_covered(keys: &[InsertKey<'_>], targets: &Targets) -> bool {
    targets.iter().all(|(root, runs)| {
        runs.iter().all(|t| {
            // walk the run through the insert segments that cover it
            let (agent, mut seq) = (t.start.agent, t.start.seq.get());
            let end = seq.saturating_add(t.len);
            while seq < end {
                let at = (root.as_str(), agent, seq);
                let i = keys.partition_point(|(k, _)| *k <= at);
                match i.checked_sub(1).and_then(|i| keys.get(i)) {
                    Some(((r, a, s), len))
                        if *r == root.as_str() && *a == agent && seq < s.saturating_add(*len) =>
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
    debug_assert!(in_order(targets), "targets out of order");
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

/// A load's note of the elements its log records hold as text (S7 on load): per root, the element
/// runs whose content is a text piece in a record as [`Store::take`] decoded it, from that decode
/// and nothing else (not the index, nothing written earlier), so the check rests on the bytes the
/// load read. Runs, not a flag a record: a record can hold purged targets beside live text that
/// was not purged. Made only by a load's first pass ([`TextNote::note`], every log record it
/// takes) and emptied when the pass ends ([`Store::end_text_note`]); a purge's record is then
/// checked by a search per target run, with no record read back and decoded a second time.
#[derive(Clone, Debug, Default)]
pub(crate) struct TextNote {
    roots: BTreeMap<String, NoteRuns>,
    /// An archiving purge's catch-up (`Store::purge_swap_take`): the purge record taken next is one
    /// this document's own store took already, its targets found inserted then, so the take
    /// doesn't ask it again (no record is at hand to read).
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) taken_before: bool,
}

/// One root's runs in a [`TextNote`].
#[derive(Clone, Debug, Default)]
struct NoteRuns {
    /// Element runs held as text, as noted (each joined to the one before it when it continues it).
    runs: Vec<IdRun>,
    /// Whether a run was noted out of `(agent, seq)` order since `runs` was last normalized.
    unsorted: bool,
}

impl TextNote {
    /// Note the elements `body` (a log record as the load's first pass decoded it) holds as text.
    pub(crate) fn note(&mut self, body: &Body) {
        // test builds' planted bug: the note keeps nothing (a record left unerased must then load)
        if false {
            return;
        }
        for run in &body.runs {
            let mut seq = run.seq.get();
            for seg in &run.segments {
                let first = seq;
                seq = seq.saturating_add(seg.len());
                let Segment::TextInsert(ins) = seg else {
                    continue;
                };
                let Some(root) = body.root_name(ins.root) else {
                    continue;
                };
                // walked as `holds_content` walks it: a text piece takes one seq per char
                let mut k = first;
                for piece in &ins.content {
                    match piece {
                        ContentPiece::Purged(n) => k = k.saturating_add(*n),
                        ContentPiece::Text(t) => {
                            let end = k.saturating_add(t.chars().count() as u64);
                            self.push(root, run.agent, k, end);
                            k = end;
                        }
                    }
                }
            }
        }
    }

    /// Note `agent`'s elements `first..end` of `root` as text.
    fn push(&mut self, root: &str, agent: AgentId, first: u64, end: u64) {
        if end <= first {
            return;
        }
        if !self.roots.contains_key(root) {
            self.roots.insert(root.to_owned(), NoteRuns::default());
        }
        let Some(r) = self.roots.get_mut(root) else {
            return;
        };
        if let Some(last) = r.runs.last_mut() {
            if last.start.agent == agent && end_of(last) == first {
                last.len = end - last.start.seq.get();
                return;
            }
            if (last.start.agent, end_of(last)) > (agent, first) {
                r.unsorted = true;
            }
        }
        r.runs.push(run_of(agent, first, end));
    }

    /// Whether a noted record holds the content (a text piece) of any target element.
    pub(crate) fn holds_any(&mut self, targets: &Targets) -> bool {
        targets.iter().any(|(root, want)| {
            let Some(r) = self.roots.get_mut(root) else {
                return false;
            };
            if r.unsorted {
                normalize_in_place(&mut r.runs);
                r.unsorted = false;
            }
            want.iter().any(|t| meets(&r.runs, t))
        })
    }
}

/// Whether `runs` (sorted, disjoint) hold an element of `t`.
fn meets(runs: &[IdRun], t: &IdRun) -> bool {
    let (agent, first, end) = (t.start.agent, t.start.seq.get(), end_of(t));
    let i = runs.partition_point(|r| (r.start.agent, end_of(r)) <= (agent, first));
    match runs.get(i) {
        Some(r) => first < end && r.start.agent == agent && r.start.seq.get() < end,
        None => false,
    }
}

/// Whether any record taken before the purge's record `also`, or `also` itself, still holds
/// content of a target (S7 on load). The log records taken before it: from `note`, what the load's
/// own decode of each found ([`TextNote`]); `also`: its own decode; a checkpoint (record 1): read
/// back through `src`, as before. Test builds hold every call to the old way, which reads every
/// candidate record back (`any_unerased_old`). With no target nothing is read: an archiving purge's
/// catch-up asks for none (the later purge in progress names them all), over no record at hand.
pub(crate) fn any_unerased(
    store: &Store,
    src: &dyn RecordSource,
    also: Option<&Record>,
    targets: &Targets,
    note: &mut TextNote,
) -> Result<bool, Refusal> {
    bench_tag!("purge::any_unerased");
    if targets.is_empty() {
        return Ok(false);
    }
    let new = unerased_noted(store, src, also, targets, note)?;
    Ok(new)
}

/// [`any_unerased`]'s verdict.
fn unerased_noted(
    store: &Store,
    src: &dyn RecordSource,
    also: Option<&Record>,
    targets: &Targets,
    note: &mut TextNote,
) -> Result<bool, Refusal> {
    if let Some(RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. }) =
        also.map(|r| &r.body)
    {
        if holds_content(body, targets) {
            return Ok(true);
        }
    }
    let noted = note.holds_any(targets);
    if noted {
        return Ok(true);
    }
    // the checkpoint, the one record a load's note doesn't cover: read back as before
    if store.checkpoint_at().is_some() {
        if let b @ (RecordBody::Checkpoint(_) | RecordBody::StructuredCheckpoint(_)) =
            &store.read_raw(src, 1)?.body
        {
            return Ok(b.checkpoint().is_some_and(|c| checkpoint_holds(c, targets)));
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
        // CheckpointHead is never decoded from bytes, and a CheckpointPart holds only
        // structured roots today (no text runs, no digests), so neither holds content to
        // erase. Parts join here, for the live purge and the archive rewriter together,
        // when they carry text and graph parts or structured values become purgeable.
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
    debug_assert!(in_order(targets), "targets out of order");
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
                for t in overlapping(runs, agent, s0, end) {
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
        let prefix = entry_of(&c.prefixes, agent, |p| p.agent);
        let prefix = prefix.and_then(|i| c.prefixes.get_mut(i));
        if let Some(p) = prefix.filter(|p| from < p.next) {
            if p.content.take().is_some() || text_hit {
                changed.push(RawId::new(agent.get(), 0));
            }
        } else if text_hit
            && entry_of(&c.floor.agents, agent, |f| f.agent)
                .and_then(|i| c.floor.agents.get(i))
                .is_some_and(|f| from < f.next)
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
pub(crate) fn checkpoint_holds(c: &crate::codec::Checkpoint, targets: &Targets) -> bool {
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
    text || c.roots.iter().any(|root| {
        let Some(runs) = targets.get(&root.name) else {
            return false;
        };
        runs.iter().any(|t| {
            prefix_holding(c, t).is_some_and(|p| p.content.is_some())
                || changes_over(c, *t).any(|ch| ch.content_digest.is_some())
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
    // the links of the records rewritten so far, carried on: `candidates` gives the records in
    // rising order, and a link past the next record's wouldn't be used
    let mut carried = CarriedLink::default();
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
        let link = store.link_carried(j as u64, &mut carried);
        let bytes = store
            .seal_at_version(&rec, link, found)
            .map_err(|e| checkpoint_grown(e, &rec, found, &store.limits))?;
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
    // the index summaries over the rewritten checksums (a purge since a
    // Swap's build fails it by MPCE-E568 first)
    if !out.is_empty() {
        store.recommit();
    }
    out
}

impl Store {
    /// Purge `spans` as agent `by`: its purge events, on top of the
    /// frontier, appended as the next record (or records); every earlier record holding the spans' content
    /// rewritten; a compaction marker naming them. `MPCE-E660` for no spans or an empty one,
    /// `MPCE-E661` for an element that isn't an insert of its span's root. On a refusal
    /// nothing changes.
    ///
    /// Only a
    /// marker can refuse after the purge's record is taken, and only on an engine bug (as many
    /// markers are written as the limits need, so no purge is too long for one): the
    /// engine then poisons the document (`MPCE-E990`), so nothing is written out of step.
    ///
    /// `spans` may name any
    /// number of roots (each `PurgeSpan` carries its root; spans of one root are merged). The
    /// purge is **one change, one record** while one record holds it: a purge event (one seq) per root
    /// and per `events_per_update` target runs of it, roots in byte
    /// order, consecutive seqs of `by`. Every root is checked before anything changes, so a
    /// refusal on any root refuses the whole call: no record, no seq consumed, no rewrite, the
    /// replica unchanged. One change also keeps it whole: a replica that applies it
    /// erases every root's copy, never some.
    ///
    /// The host writes `record`, then `rewrite` (the rewritten records
    /// and the marker), in one transaction.
    ///
    /// **Any number of target runs** (no purge is refused for its number of runs):
    /// [`Store::purge_bodies`] makes one change of it while one record holds it, and several only
    /// past that. Every change is checked whole, and `cut` makes its wire parts under `author`'s
    /// bounds, before the first record is taken. The one size refusal: a rewrite of the checkpoint
    /// (record 1, where all text lives until the store format splits text into parts) past
    /// `record_bytes`, `MPCE-E980` bound `checkpoint`, also before anything is taken.
    pub(crate) fn purge_with(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        author: &Limits,
        cut: &CutParts<'_>,
        src: &dyn RecordSource,
    ) -> Result<StorePurged, Refusal> {
        self.in_step(src)?;
        if self.write_mutant.is(StoreMutant::PartialMultiRoot) {
            return self.purge_root_by_root(by, spans, author, cut, src);
        }
        self.purge_inner(by, spans, author, cut, src, None)
    }

    /// Step (a) of an archiving purge (feature `unstable-history-archive`):
    /// [`Store::purge_with`]'s records taken, and NO earlier record rewritten. Their targets stay
    /// in [`Store::pending`], so every record read back is erased before its content is used,
    /// until the purge's switch writes the next generation without them. `rewrite` comes back
    /// empty. `check` is the caller's own check of the targets ([`BeforeTake`]: its purge in
    /// progress sized), asked right after this store's `MPCE-E661` and before anything is taken.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn purge_pending_with(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        author: &Limits,
        cut: &CutParts<'_>,
        src: &dyn RecordSource,
        check: &mut BeforeTake<'_>,
    ) -> Result<StorePurged, Refusal> {
        self.in_step(src)?;
        self.purge_inner(by, spans, author, cut, src, Some(check))
    }

    /// `archiving`: `None` for a plain purge; for an archiving purge's Step (a)
    /// ([`Store::purge_pending_with`]) its own check, asked right after the definite `MPCE-E661`
    /// below and before anything is taken, and then no rewrite planned or made, the targets left
    /// pending.
    fn purge_inner(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        author: &Limits,
        cut: &CutParts<'_>,
        src: &dyn RecordSource,
        archiving: Option<&mut BeforeTake<'_>>,
    ) -> Result<StorePurged, Refusal> {
        let rewrite = archiving.is_none();
        if spans.is_empty()
            || spans
                .iter()
                .any(|s| s.runs.is_empty() || s.runs.iter().any(|r| r.len == 0))
        {
            return Err(Refusal::PurgeEmpty);
        }
        let targets = targets_of_spans(spans);
        if !all_inserted(self, None, &targets, Some(src))? {
            return Err(Refusal::PurgeUnknown);
        }
        // an archiving purge's own check (its purge in progress sized, MPCE-E980): after the
        // definite MPCE-E661 above, before anything is taken
        if let Some(check) = archiving {
            check(&targets)?;
        }
        // every change of it, checked whole, and its wire parts, before anything is taken
        let planned = self
            .purge_bodies(by, &targets, author)?
            .into_iter()
            .map(|body| {
                let one = body.runs.iter().filter(|r| !is_merge(r)).count() == 1;
                // one run is one update; a purge past a decoder bound is `ChangeTooLarge`
                // (MPCE-E980), as a local edit's
                let (update, parts) = if one {
                    let u = encode::update(&body, &self.limits).map_err(too_large)?;
                    (Some(u), Vec::new())
                } else {
                    (None, cut(&body, &self.graph.pset_key)?)
                };
                Ok((body, update, parts))
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        let plan = if !rewrite || self.write_mutant.is(StoreMutant::SkipRewriteAfter) || false {
            None
        } else {
            let mut all = self.pending.clone();
            for (root, runs) in &targets {
                add_runs(all.entry(root.clone()).or_default(), runs.iter().copied());
            }
            Some(erase_plan(self, src, &all, self.write_mutant)?)
        };
        let mut changes = Vec::with_capacity(planned.len());
        for (body, update, parts) in planned {
            let units0 = self.graph.work_total;
            let record = self.append_log_inner(body.clone(), src)?;
            changes.push(PurgedChange {
                body,
                update,
                parts,
                record,
                at: self.graph.applied,
                units: self.graph.work_total.saturating_sub(units0),
            });
        }
        let rewrite = match plan {
            _ if !rewrite => Vec::new(),
            Some(plan) => self.finish_rewrite(plan, src)?,
            None => self.rewrite_inner(src)?,
        };
        Ok(StorePurged { changes, rewrite })
    }

    /// [`Store::split_purge`], and in test builds its GUARD: every change it decided fits passes
    /// the store's own check ([`super::log_record_fits`]) as its append encodes it.
    fn purge_bodies(
        &self,
        by: AgentId,
        targets: &Targets,
        author: &Limits,
    ) -> Result<Vec<Body>, Refusal> {
        let bodies = self.split_purge(by, targets, author)?;
        Ok(bodies)
    }

    /// The changes a purge of `targets` is, in order, on top of the frontier: ONE as long as one
    /// record holds it (the store's own check, [`super::log_record_fits`]: its length and its room
    /// within `Limits::record_bytes`), else as few as a greedy fill gives, each naming the one
    /// before as its parent and each valid alone.
    ///
    /// A root's target runs are cut into purge events of at most `events_per_update` runs (the
    /// most one segment may name), and the events into runs that each fit one update under
    /// `author`, so every valid peer reads them and the change's wire parts end between them. The
    /// frontier is folded first when it is wider than `parents_per_event`: the merges travel with
    /// the first run.
    ///
    /// Refused here, or not at all: a purge of several changes has every record encoded and
    /// checked before the first is taken; a change the store's check refuses is cut to fewer runs,
    /// and refused only when one run alone does not fit.
    fn split_purge(
        &self,
        by: AgentId,
        targets: &Targets,
        author: &Limits,
    ) -> Result<Vec<Body>, Refusal> {
        let plants = crate::graph::fold::FoldPlants::default();
        let plan = self
            .graph
            .plan_fold(by.get(), self.limits.parents_per_event, plants)?;
        // what a frame and a record leave for the events, and the target runs one event may name
        let room = |whole: usize| whole.saturating_sub(BODY_ROOM.min(whole / 2));
        let record = room(self.limits.record_bytes);
        let frame = room(author.frame_bytes).min(record);
        let most = usize::try_from(author.events_per_update).unwrap_or(usize::MAX);
        let merges = plan
            .merges
            .iter()
            .map(|(seq, lamport, parents)| {
                Ok(EventRun::new(
                    by,
                    Seq::new(*seq),
                    Lamport::new(*lamport),
                    parents_of(parents)?,
                    vec![Segment::merge()],
                    RunMeta::default(),
                ))
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        let merge_bytes = merges
            .iter()
            .map(|m| 64 + m.parents.iter().map(id_len).sum::<usize>())
            .sum::<usize>();
        // the runs, each with the bytes it takes: one update holds it, its root names with it
        let mut runs: Vec<(Vec<Event<'_>>, usize)> = Vec::new();
        let mut count = merges.len();
        for (root, all) in targets {
            let mut rest = all.as_slice();
            while !rest.is_empty() {
                let name = root.len() + 16;
                let mut bytes = 32usize;
                let n = rest
                    .iter()
                    .take(most)
                    .take_while(|t| {
                        let more = bytes + id_len(&t.start) + vlen(t.len);
                        let fits = more + name <= frame;
                        if fits {
                            bytes = more;
                        }
                        fits
                    })
                    .count()
                    .max(1);
                let (part, after) = rest.split_at(n);
                rest = after;
                match runs.last_mut() {
                    Some((events, held))
                        if count < most && held.saturating_add(bytes + name) <= frame =>
                    {
                        let new = events.last().is_none_or(|e| e.0 != root);
                        *held += bytes + if new { name } else { 0 };
                        events.push((root, part));
                        count += 1;
                    }
                    Some(_) => {
                        runs.push((vec![(root, part)], bytes + name));
                        count = 1;
                    }
                    None => {
                        runs.push((vec![(root, part)], merge_bytes + bytes + name));
                        count += 1;
                    }
                }
            }
        }
        let first = Next {
            seq: plan.start,
            lamport: plan.lamport,
            parents: parents_of(&plan.parents)?,
        };
        let total = runs.iter().map(|r| r.1).fold(0, usize::saturating_add);
        // the whole, unless it is surely over a record: what decides then is its exact length
        let whole = || purge_body(by, first.clone(), merges.clone(), &runs);
        if total <= record {
            return Ok(vec![whole()?.0]);
        }
        if total / 2 <= self.limits.record_bytes {
            let rec = self.log_record(self.purge_at(0)?, self.epoch, whole()?.0);
            let len = encode::record_bytes_unchecked(&rec) as u64;
            let body = log_body(rec)?;
            // the store's own check, its room counted: one change only where the append takes it
            let fits = super::log_record_fits(len, &body, &self.limits).is_ok();
            if fits {
                return Ok(vec![body]);
            }
        }
        let mut out = Vec::new();
        let mut next = first;
        let mut merges = merges;
        let mut left = runs.as_slice();
        while !left.is_empty() {
            let mut held = 0usize;
            let mut n = left
                .iter()
                .take_while(|r| {
                    held = held.saturating_add(r.1);
                    held <= record
                })
                .count()
                .max(1);
            // split first, refuse last: a change of fewer runs while the store's check refuses
            // it and it has more than one; refused here or not at all
            let (body, after) = loop {
                let (body, after) = purge_body(by, next.clone(), merges.clone(), &left[..n])?;
                // the record whole, as its append encodes it, and the store's own check
                let rec = self.log_record(self.purge_at(out.len())?, self.epoch, body.clone());
                let enc = encode::record(&rec, &self.limits)
                    .map_err(too_large)
                    .map(|c| c.as_bytes().len() as u64);
                match enc.and_then(|len| super::log_record_fits(len, &body, &self.limits)) {
                    Ok(()) => break (body, after),
                    Err(_) if n > 1 => n -= 1,
                    Err(e) => return Err(e),
                }
            };
            merges = Vec::new();
            out.push(body);
            next = after;
            left = &left[n..];
        }
        Ok(out)
    }

    /// The position the `k`th change of a purge (from 0) takes, on top of the frontier.
    fn purge_at(&self, k: usize) -> Result<ApplyPos, Refusal> {
        let mut at = self.graph.applied_through();
        for _ in 0..=k {
            at = at.checked_next().ok_or(Refusal::CounterOverflow)?;
        }
        Ok(at)
    }
}

/// A purge's log record's body.
fn log_body(rec: Record) -> Result<Body, Refusal> {
    match rec.body {
        RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => Ok(body),
        _ => Err(Refusal::Invariant {
            name: "a purge's log record",
        }),
    }
}

/// What a frame, or a record, keeps free of a purge's events: its own fields, and a run's parents.
const BODY_ROOM: usize = 8192;

/// One purge event: its root and the target runs it names.
type Event<'a> = (&'a String, &'a [IdRun]);

/// Where a purge's next run starts.
#[derive(Clone)]
struct Next {
    seq: u64,
    lamport: u64,
    parents: Vec<EventId>,
}

fn parents_of(ids: &[RawId]) -> Result<Vec<EventId>, Refusal> {
    ids.iter().map(|p| crate::bridge::event_id(*p)).collect()
}

fn is_merge(r: &EventRun) -> bool {
    r.segments.iter().all(Segment::is_merge)
}

/// One change of a purge: `merges`, then `runs` from `next` on, over the roots they name, in byte
/// order; and where the change after it starts.
fn purge_body(
    by: AgentId,
    mut next: Next,
    merges: Vec<EventRun>,
    runs: &[(Vec<Event<'_>>, usize)],
) -> Result<(Body, Next), Refusal> {
    let mut roots: Vec<String> = Vec::new();
    let mut out = merges;
    for (events, _) in runs {
        let mut segments = Vec::with_capacity(events.len());
        for (root, part) in events {
            if roots.last() != Some(*root) {
                roots.push((*root).clone());
            }
            segments.push(Segment::TextPurge(TextPurge {
                root: u32::try_from(roots.len().saturating_sub(1))
                    .map_err(|_| Refusal::Invariant { name: "root index" })?,
                targets: part.to_vec(),
            }));
        }
        let n = segments.len() as u64;
        let run = EventRun::new(
            by,
            Seq::new(next.seq),
            Lamport::new(next.lamport),
            next.parents,
            segments,
            RunMeta::default(),
        );
        let after = |v: u64| v.checked_add(n).ok_or(Refusal::CounterOverflow);
        let (seq, lamport) = (after(next.seq)?, after(next.lamport)?);
        next = Next {
            seq,
            lamport,
            parents: parents_of(&[RawId::new(by.get(), seq.saturating_sub(1))])?,
        };
        out.push(run);
    }
    // debug and test builds: a purge's runs too
    #[cfg(debug_assertions)]
    for r in &out {
        crate::graph::check::assert_written_one_per_line(r);
    }
    Ok((Body::new(roots, out), next))
}

impl Store {
    /// The `PartialMultiRoot` planted bug: each root purged as its own call, in order, so a
    /// later root's refusal leaves the earlier ones applied.
    fn purge_root_by_root(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        author: &Limits,
        cut: &CutParts<'_>,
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
            last = self.purge_inner(by, &mine, author, cut, src, None);
            if last.is_err() {
                break;
            }
        }
        self.write_mutant = saved;
        last
    }
}

/// A purge's rewrite of a checkpoint (record 1) refused by its seal for its size: `ChangeTooLarge`
/// bound `checkpoint` (`MPCE-E980`), `over` the bytes the rewrite comes to past `record_bytes`,
/// counted by the writer the seal measures ([`rewrite_len_at`], the same bytes); `remedy` is
/// `NotKnownHere`: the store doesn't compute it (the document does, in `Doc::checkpoint_remedy`,
/// for `Engine::purge` and `Engine::rewrite_after` alike), never a default here. The decision is
/// the seal's, unchanged: the same purges are refused as when this was the seal's `MPCE-E171`, and
/// any other refusal (another bound inside the record, or a record that is not a checkpoint)
/// stays as it was.
///
/// [`rewrite_len_at`]: crate::codec::engine_internal::ckpt::rewrite_len_at
pub(super) fn checkpoint_grown(
    e: Refusal,
    rec: &Record,
    found: Option<crate::codec::engine_internal::ckpt::GraphVersion>,
    limits: &Limits,
) -> Refusal {
    let sized = matches!(
        e,
        Refusal::Decode(crate::codec::DecodeRefusal::FrameTooLarge)
    );
    if !sized || rec.body.checkpoint().is_none() {
        return e;
    }
    let len = crate::codec::engine_internal::ckpt::rewrite_len_at(rec, found) as u64;
    match len.checked_sub(limits.record_bytes as u64) {
        Some(over) if over > 0 => Refusal::ChangeTooLarge {
            bound: "checkpoint",
            over: Some(over),
            remedy: crate::refusal::Remedy::NotKnownHere,
        },
        _ => e,
    }
}

/// Whether a cut first makes room for a purge of `targets` refused `MPCE-E980` bound
/// `checkpoint`: `record1`, record 1 as a cut would write it now, read back, the purge's erasure
/// applied to it as the purge's rewrite applies it ([`erase_checkpoint`]), and sized as the
/// rewrite's seal sizes it ([`checkpoint_grown`]'s count), at the version `record1` holds, is
/// within `record_bytes`. That is the record 1 "cut, then this purge" writes. `None` where
/// `record1` doesn't read back as a checkpoint: not known, never a no.
pub(crate) fn cut_makes_room(record1: &[u8], targets: &Targets, limits: &Limits) -> Option<bool> {
    let found = super::found_version(record1).ok()?;
    use crate::codec::Door;
    let read = crate::codec::Codec::decode_records(crate::codec::Untrusted(record1), limits);
    let mut rec = read.ok().and_then(|r| r.into_vec().pop())?;
    let c = rec.body.checkpoint_mut()?;
    erase_checkpoint(c, targets, false);
    let len = crate::codec::engine_internal::ckpt::rewrite_len_at(&rec, found);
    Some(len <= limits.record_bytes)
}

/// A purge's spans as its targets: spans of one root merged, each root's runs normalized.
pub(crate) fn targets_of_spans(spans: &[PurgeSpan]) -> Targets {
    let mut t: Targets = BTreeMap::new();
    for s in spans {
        t.entry(s.root.clone())
            .or_default()
            .extend(s.runs.iter().copied());
    }
    t.into_iter().map(|(k, v)| (k, normalize(v))).collect()
}

/// A purge's encoding refused by the decoder's own bounds: `ChangeTooLarge` (`MPCE-E980`, naming
/// the bound), as `Doc::too_large` maps a local edit's; anything else stays the decoder's.
fn too_large(e: crate::codec::DecodeRefusal) -> Refusal {
    use crate::codec::DecodeRefusal as D;
    match e {
        D::CountOverBound { bound } => Refusal::ChangeTooLarge {
            bound,
            over: None,
            remedy: crate::refusal::Remedy::NotApplicable,
        },
        D::FrameTooLarge => Refusal::ChangeTooLarge {
            bound: "frame_bytes",
            over: None,
            remedy: crate::refusal::Remedy::NotApplicable,
        },
        D::Amplification => Refusal::ChangeTooLarge {
            bound: "alloc_per_input_byte",
            over: None,
            remedy: crate::refusal::Remedy::NotApplicable,
        },
        other => Refusal::Decode(other),
    }
}
