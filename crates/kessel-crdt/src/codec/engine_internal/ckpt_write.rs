//! **No stability promise; not for hosts: the engine's own use across the crate boundary.**
//!
//! A COUNT
//! pass sizes every region (the graph section, each root's heads and texts); a WRITE pass then
//! fills one buffer of exactly that size (its capacity rounded up: [`record_capacity`]). The bytes are the struct writer's (`write_record` of
//! `RecordBody::Checkpoint`): MAC zero, CRC set, the open record the store's seal completes.
//!
//! The two passes share every field's encoder (one per element: a prefix, a change, a run's head,
//! a run's text), so the structure can't disagree; only the region arithmetic can, and that is
//! checked in release after the write pass: each region's end at its planned offset, each
//! region's element count as planned, the buffer full. A miss refuses ([`StreamError::SizePass`])
//! and nothing is returned.
//!
//! [`Checkpoint`]: crate::codec::Checkpoint

use crate::codec::checkpoint::{
    count_live, open_text, read_graph, read_root_head, read_run_head, read_run_text, root_count,
    text_count, RunHead,
};
use crate::codec::checkpoint::{
    C_LEFT_CHILD, C_RIGHT_CHILD, KIND_TEXT, P_TOP_IN_COMPACTED_FRONTIER, P_TOP_IN_FRONTIER,
    R_COLLAPSED, R_EXPLICIT, R_LIVE, R_PARENT_ELEM, R_PROVENANCE, R_RIGHT_ELEM, R_SIDE_LEFT,
    TEXT_VERSION,
};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::engine_internal::ckpt::read_after_text;
use crate::codec::format::{ENGINE_NAME, STORE_FORMAT, STORE_MAGIC};
use crate::codec::id::{ApplyPos, Epoch, EventId};
use crate::codec::record::{crc32c, grow_records, read_frame, sealed_checkpoint, KIND_CHECKPOINT};
use crate::codec::{
    CheckpointChange, CheckpointFloorEntry, CheckpointPrefix, CheckpointRun, DecodeRefusal, Limits,
    Placement, RightOrigin, Side, CHECKPOINT_MAC_BYTES,
};
use std::hash::{Hash, Hasher};

/// A text checkpoint's content, element by element, for the streamed writer: what a
/// [`crate::codec::Checkpoint`] holds, in its order, with nothing collected. Each walk is called once per
/// pass (twice in all) and must give the same elements both times; the write pass counts them.
pub trait CkptFeed {
    /// What the source refuses with (the engine's `Refusal`).
    type Error;
    /// The checkpoint's apply position.
    fn at(&self) -> ApplyPos;
    /// Each agent's compacted prefix, in agent order.
    fn prefixes(&self, each: &mut dyn FnMut(&CheckpointPrefix)) -> Result<(), Self::Error>;
    /// The changes the floor holds (graph section version 2). None by default.
    fn floor_changes(&self) -> u64 {
        0
    }
    /// Each tiered agent's floor entry, in agent order. None by default.
    fn floor(&self, each: &mut dyn FnMut(&CheckpointFloorEntry)) -> Result<(), Self::Error> {
        let _ = each;
        Ok(())
    }
    /// The graph section's version to write (version 2 only under a header carrying
    /// `CHECKPOINT_FLOOR`). Version 2 by default. At version 1 there is no
    /// floor block: a floor the feed gives anyway is refused ([`StreamError::SizePass`], region
    /// `"floor at version 1"`), never dropped.
    fn graph_version(&self) -> crate::codec::checkpoint::GraphVersion {
        crate::codec::checkpoint::GraphVersion::V2
    }
    /// The changes above the prefixes, in (agent, seq) order.
    fn changes(&self, each: &mut dyn FnMut(&CheckpointChange)) -> Result<(), Self::Error>;
    /// The text roots, in name order.
    fn roots(&self) -> usize;
    /// Text root `i`'s name.
    fn root_name(&self, i: usize) -> Result<&str, Self::Error>;
    /// Text root `i`'s runs, in list order (the export's maximal runs).
    fn runs(&self, i: usize, each: &mut dyn FnMut(&CheckpointRun)) -> Result<(), Self::Error>;
}

/// Why the streamed writer wrote nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamError<E> {
    /// The feed refused.
    Feed(E),
    /// The write pass didn't land where the count pass planned (a writer bug, never the
    /// document's): the region, what was planned and what was written.
    SizePass {
        /// The region (`"graph"`, `"prefixes"`, `"heads"`, ...).
        region: &'static str,
        /// The planned length or count.
        planned: u64,
        /// The written one.
        written: u64,
    },
}

/// The count pass's plan: every region's length and count, the record's total, and what the
/// engine's refusals name (the content bytes, the largest live run's text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The record's bytes, header to checksum.
    pub total: usize,
    /// The live text's bytes (`doc_bytes`, a text-only checkpoint's).
    pub doc_bytes: u64,
    /// The largest live run's text, in UTF-8 bytes (`MPCE-E1010` PieceBytes' value).
    pub largest_piece: usize,
    /// The digest of every element the write pass wrote, in `SECTIONS`' order ([`verify`]'s
    /// comparand; 0 until the write pass).
    pub digest: u64,
    version: crate::codec::checkpoint::GraphVersion,
    prefixes: u64,
    floor_changes: u64,
    floor: u64,
    changes: u64,
    graph: u64,
    roots: Vec<RootPlan>,
    body: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RootPlan {
    name: u64,
    runs: u64,
    live: u64,
    heads: u64,
    texts: u64,
    body: u64,
}

impl Plan {
    /// The changes the record lists outside the compacted prefixes.
    pub fn changes(&self) -> u64 {
        self.changes
    }
}

/// Where the write pass puts what the count pass sizes: one element encoder per field, two sinks.
trait Sink {
    fn varint(&mut self, v: u64);
    fn u8(&mut self, b: u8);
    fn bytes(&mut self, b: &[u8]);
}

/// The count pass's sink: bytes, nothing kept.
#[derive(Default)]
struct Count(u64);

impl Sink for Count {
    fn varint(&mut self, v: u64) {
        self.0 = self.0.saturating_add(vlen(v));
    }
    fn u8(&mut self, _: u8) {
        self.0 = self.0.saturating_add(1);
    }
    fn bytes(&mut self, b: &[u8]) {
        self.0 = self.0.saturating_add(b.len() as u64);
    }
}

impl Sink for Writer {
    fn varint(&mut self, v: u64) {
        Writer::varint(self, v);
    }
    fn u8(&mut self, b: u8) {
        Writer::u8(self, b);
    }
    fn bytes(&mut self, b: &[u8]) {
        Writer::bytes(self, b);
    }
}

/// A varint's bytes (minimal LEB128).
fn vlen(v: u64) -> u64 {
    let mut n = 1u64;
    let mut v = v >> 7;
    while v != 0 {
        n = n.saturating_add(1);
        v >>= 7;
    }
    n
}

/// A length prefix and its content.
fn lp_len(n: u64) -> u64 {
    vlen(n).saturating_add(n)
}

fn id<S: Sink>(s: &mut S, e: &EventId) {
    s.varint(e.agent.get());
    s.varint(e.seq.get());
}

fn opt_digest<S: Sink>(s: &mut S, d: &Option<[u8; 32]>) {
    match d {
        None => s.u8(0),
        Some(d) => {
            s.u8(1);
            s.bytes(d);
        }
    }
}

/// One prefix, as `write_checkpoint` writes it.
fn prefix<S: Sink>(s: &mut S, p: &CheckpointPrefix) {
    s.varint(p.agent.get());
    s.varint(p.next);
    s.varint(p.changes);
    s.varint(p.max_at.get());
    s.varint(p.recent.len() as u64);
    for (q, l) in &p.recent {
        s.varint(q.get());
        s.varint(l.get());
    }
    s.bytes(&p.structure);
    opt_digest(s, &p.content);
    let mut flags = 0u8;
    if p.top_in_compacted_frontier {
        flags |= P_TOP_IN_COMPACTED_FRONTIER;
    }
    if p.top_in_frontier {
        flags |= P_TOP_IN_FRONTIER;
    }
    s.u8(flags);
}

/// One floor entry, as `write_checkpoint` writes it (`flags`: version 4's flags byte after it).
fn floor_entry<S: Sink>(s: &mut S, f: &CheckpointFloorEntry, flags: bool) {
    s.varint(f.agent.get());
    s.varint(f.next);
    s.varint(f.top_lamport.get());
    if flags {
        s.u8(crate::codec::checkpoint::floor_flags(f));
    }
}

/// One change, as `write_checkpoint` writes it.
fn change<S: Sink>(s: &mut S, ch: &CheckpointChange) {
    s.varint(ch.agent.get());
    s.varint(ch.seq.get());
    s.varint(ch.len);
    s.varint(ch.lamport.get());
    s.varint(ch.parents.len() as u64);
    for p in &ch.parents {
        id(s, p);
    }
    s.varint(ch.at.get());
    opt_digest(s, &ch.content_digest);
}

/// One run's head, as `write_checkpoint` writes it (a test-only bug's site too: the provenance
/// root one up, `Plant::TextProvUp`).
fn run_head<S: Sink>(s: &mut S, run: &CheckpointRun) {
    id(s, &run.start);
    s.varint(run.len);
    let mut flags = 0u8;
    if run.text.is_some() {
        flags |= R_LIVE;
    }
    if run.collapsed {
        flags |= R_COLLAPSED;
    }
    let mut parent = None;
    if let Some(p) = run.place {
        flags |= R_EXPLICIT;
        if p.side == Side::Left {
            flags |= R_SIDE_LEFT;
        }
        if let Some(e) = p.parent {
            flags |= R_PARENT_ELEM;
            parent = Some(e);
        }
    }
    if let RightOrigin::Elem(_) = run.right {
        flags |= R_RIGHT_ELEM;
    }
    if run.prov.is_some() {
        flags |= R_PROVENANCE;
    }
    s.u8(flags);
    if run.collapsed {
        let mut cf = 0u8;
        if run.left_child {
            cf |= C_LEFT_CHILD;
        }
        if run.right_child {
            cf |= C_RIGHT_CHILD;
        }
        s.u8(cf);
    }
    if let Some(e) = parent {
        id(s, &e);
    }
    if let RightOrigin::Elem(e) = run.right {
        id(s, &e);
    }
    if let Some(e) = run.prov {
        id(s, &e);
    }
}

/// One run's text, when live.
fn run_text<S: Sink>(s: &mut S, run: &CheckpointRun) {
    if let Some(t) = &run.text {
        s.varint(t.len() as u64);
        s.bytes(t.as_bytes());
    }
}

/// The count pass: every region sized, nothing written.
pub fn plan<F: CkptFeed>(feed: &F, epoch: Epoch) -> Result<Plan, StreamError<F::Error>> {
    let (mut prefixes, mut pc) = (0u64, Count::default());
    feed.prefixes(&mut |p| {
        prefixes = prefixes.saturating_add(1);
        prefix(&mut pc, p);
    })
    .map_err(StreamError::Feed)?;
    let floor_changes = feed.floor_changes();
    let flags = feed.graph_version().has_floor_flags();
    let (mut floor, mut fc) = (0u64, Count::default());
    feed.floor(&mut |f| {
        floor = floor.saturating_add(1);
        floor_entry(&mut fc, f, flags);
    })
    .map_err(StreamError::Feed)?;
    let (mut changes, mut cc) = (0u64, Count::default());
    feed.changes(&mut |ch| {
        changes = changes.saturating_add(1);
        change(&mut cc, ch);
    })
    .map_err(StreamError::Feed)?;
    let (mut doc_bytes, mut largest_piece) = (0u64, 0usize);
    let mut roots = Vec::with_capacity(feed.roots());
    for i in 0..feed.roots() {
        let (mut runs, mut live, mut hc, mut tc) = (0u64, 0u64, Count::default(), Count::default());
        feed.runs(i, &mut |run| {
            runs = runs.saturating_add(1);
            run_head(&mut hc, run);
            if let Some(t) = &run.text {
                live = live.saturating_add(1);
                doc_bytes = doc_bytes.saturating_add(t.len() as u64);
                largest_piece = largest_piece.max(t.len());
            }
            run_text(&mut tc, run);
        })
        .map_err(StreamError::Feed)?;
        let heads = vlen(runs).saturating_add(hc.0);
        let texts = vlen(live).saturating_add(tc.0);
        let body = lp_len(heads).saturating_add(texts);
        let name = feed.root_name(i).map_err(StreamError::Feed)?.len() as u64;
        roots.push(RootPlan {
            name,
            runs,
            live,
            heads,
            texts,
            body,
        });
    }
    let version = feed.graph_version();
    // version 1 has no floor block: a floor there is refused, never dropped
    if version == crate::codec::checkpoint::GraphVersion::V1 && (floor_changes != 0 || floor != 0) {
        return Err(StreamError::SizePass {
            region: "floor at version 1",
            planned: 0,
            written: floor.max(floor_changes),
        });
    }
    let floor_block = if version.has_floor() {
        vlen(floor_changes)
            .saturating_add(vlen(floor))
            .saturating_add(fc.0)
    } else {
        0
    };
    let graph = vlen(feed.at().get())
        .saturating_add(vlen(doc_bytes))
        .saturating_add(vlen(prefixes))
        .saturating_add(pc.0)
        .saturating_add(floor_block)
        .saturating_add(vlen(changes))
        .saturating_add(cc.0);
    let mut plan = Plan {
        total: 0,
        doc_bytes,
        largest_piece,
        digest: 0,
        version,
        prefixes,
        floor_changes,
        floor,
        changes,
        graph,
        roots,
        body: 0,
    };
    // each root section: its name, kind and version, then its body
    let sections = plan.roots.iter().fold(0u64, |a, r| {
        a.saturating_add(lp_len(r.name))
            .saturating_add(1)
            .saturating_add(vlen(TEXT_VERSION))
            .saturating_add(lp_len(r.body))
    });
    plan.body = 1u64
        .saturating_add(lp_len(plan.graph))
        .saturating_add(vlen(plan.roots.len() as u64))
        .saturating_add(sections);
    let payload = plan.body.saturating_add(CHECKPOINT_MAC_BYTES as u64);
    // magic, format, engine, epoch, kind, the payload's length and the payload, the checksum
    let total = (STORE_MAGIC.len() as u64)
        .saturating_add(2)
        .saturating_add(ENGINE_NAME.len() as u64)
        .saturating_add(vlen(epoch.get()))
        .saturating_add(1)
        .saturating_add(lp_len(payload))
        .saturating_add(4);
    plan.total = usize::try_from(total).unwrap_or(usize::MAX);
    Ok(plan)
}

/// The digest's sections: the ONE list both the write pass and the
/// verify walk take, each element digested under its section's tag. A section one side digests
/// and the other doesn't fails the digest, and `the_digest_sections_are_one_list` (each side's
/// sequence of tags, on documents that reach every section).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Sec {
    /// `at`, `doc_bytes` and the prefix count.
    Graph,
    /// One prefix.
    Prefix,
    /// The floor's change count and entry count.
    Floor,
    /// One floor entry.
    FloorEntry,
    /// The change count.
    Changes,
    /// One change.
    Change,
    /// The root count.
    Roots,
    /// One root's name and run count.
    Root,
    /// One run's head.
    Head,
    /// One root's live-run count.
    Live,
    /// One live run's text.
    Text,
}

/// Every section, in the record's order.
pub(crate) const SECTIONS: [Sec; 11] = [
    Sec::Graph,
    Sec::Prefix,
    Sec::Floor,
    Sec::FloorEntry,
    Sec::Changes,
    Sec::Change,
    Sec::Roots,
    Sec::Root,
    Sec::Head,
    Sec::Live,
    Sec::Text,
];

/// The running digest (SipHash with fixed keys, as the struct writer's decode-back digest: it stands
/// against a bug in writing or reading, not an adversary). Test builds log each section's tag.
struct Digest {
    h: std::collections::hash_map::DefaultHasher,
}

impl Digest {
    fn new() -> Digest {
        Digest {
            h: std::collections::hash_map::DefaultHasher::new(),
        }
    }

    fn put<T: Hash + ?Sized>(&mut self, s: Sec, v: &T) {
        debug_assert!(SECTIONS.contains(&s), "a digest section outside SECTIONS");
        s.hash(&mut self.h);
        v.hash(&mut self.h);
    }

    fn finish(self) -> u64 {
        self.h.finish()
    }
}

/// A run's head as the digest takes it: every field but its text, and whether it is live.
type HeadKey = (
    EventId,
    u64,
    Option<Placement>,
    RightOrigin,
    Option<EventId>,
    bool,
    bool,
    bool,
    bool,
);

fn head_key(run: &CheckpointRun) -> HeadKey {
    (
        run.start,
        run.len,
        run.place,
        run.right,
        run.prov,
        run.text.is_some(),
        run.collapsed,
        run.left_child,
        run.right_child,
    )
}

fn head_key_read(h: &RunHead) -> HeadKey {
    (
        h.start,
        h.len,
        h.place,
        h.right,
        h.prov,
        h.live,
        h.collapsed,
        h.left_child,
        h.right_child,
    )
}

/// The record buffer's capacity for a record of `total` bytes:
/// `total` rounded up to a multiple of an eighth of the largest power of two at or below it, so a
/// cut of a slightly larger document asks for the size the last cut's buffer had, and the
/// allocator can reuse that block, where an exact size grows past every block a cut freed. The
/// slack is under `total / 8` (under an eighth of that power of two); none below 8 bytes. Capacity
/// only: the record's bytes are `total`, exactly.
pub fn record_capacity(total: usize) -> usize {
    let step = total
        .checked_ilog2()
        .and_then(|b| 1usize.checked_shl(b))
        .and_then(|p| p.checked_div(8))
        .map_or(1, |s| s.max(1));
    total.div_ceil(step).saturating_mul(step)
}

/// The write pass: the record, MAC zero, CRC set, every region checked against `plan`; and the
/// digest of every element it wrote (`SECTIONS`' order, as [`verify`] reads them).
pub fn write<F: CkptFeed>(
    feed: &F,
    epoch: Epoch,
    plan: &Plan,
) -> Result<(Vec<u8>, u64), StreamError<F::Error>> {
    let miss =
        |region: &'static str, planned: u64, written: u64| -> Result<(), StreamError<F::Error>> {
            if planned == written {
                Ok(())
            } else {
                Err(StreamError::SizePass {
                    region,
                    planned,
                    written,
                })
            }
        };
    let mut d = Digest::new();
    let mut w = Writer {
        out: Vec::with_capacity(record_capacity(plan.total)),
    };
    w.bytes(&STORE_MAGIC);
    w.bytes(&STORE_FORMAT.to_le_bytes());
    w.bytes(&ENGINE_NAME);
    w.varint(epoch.get());
    w.u8(KIND_CHECKPOINT);
    w.varint(plan.body.saturating_add(CHECKPOINT_MAC_BYTES as u64));
    let body0 = w.out.len() as u64;
    w.u8(plan.version.tag());
    w.varint(plan.graph);
    let g0 = w.out.len() as u64;
    w.varint(feed.at().get());
    w.varint(plan.doc_bytes);
    w.varint(plan.prefixes);
    d.put(
        Sec::Graph,
        &(
            feed.at().get(),
            plan.doc_bytes,
            plan.prefixes,
            u64::from(plan.version.tag()),
        ),
    );
    let mut n = 0u64;
    feed.prefixes(&mut |p| {
        n = n.saturating_add(1);
        d.put(Sec::Prefix, p);
        prefix(&mut w, p);
    })
    .map_err(StreamError::Feed)?;
    miss("prefixes", plan.prefixes, n)?;
    // versions 2 and 3's floor block (version 1: none, and the plan holds no floor); the digest
    // takes the floor's counts at any version, as the verify walk reads them (empty at version 1)
    let v2 = plan.version.has_floor();
    if v2 {
        w.varint(plan.floor_changes);
        w.varint(plan.floor);
    }
    d.put(Sec::Floor, &(plan.floor_changes, plan.floor));
    let mut n = 0u64;
    feed.floor(&mut |f| {
        n = n.saturating_add(1);
        d.put(Sec::FloorEntry, f);
        if v2 {
            floor_entry(&mut w, f, plan.version.has_floor_flags());
        }
    })
    .map_err(StreamError::Feed)?;
    miss("floor", plan.floor, n)?;
    w.varint(plan.changes);
    d.put(Sec::Changes, &plan.changes);
    let mut n = 0u64;
    feed.changes(&mut |ch| {
        n = n.saturating_add(1);
        d.put(Sec::Change, ch);
        change(&mut w, ch);
    })
    .map_err(StreamError::Feed)?;
    miss("changes", plan.changes, n)?;
    miss("graph", plan.graph, (w.out.len() as u64).saturating_sub(g0))?;
    w.varint(plan.roots.len() as u64);
    d.put(Sec::Roots, &(plan.roots.len() as u64));
    miss("roots", plan.roots.len() as u64, feed.roots() as u64)?;
    for (i, r) in plan.roots.iter().enumerate() {
        let name = feed.root_name(i).map_err(StreamError::Feed)?;
        miss("name", r.name, name.len() as u64)?;
        w.varint(name.len() as u64);
        w.bytes(name.as_bytes());
        w.u8(KIND_TEXT);
        w.varint(TEXT_VERSION);
        w.varint(r.body);
        let b0 = w.out.len() as u64;
        w.varint(r.heads);
        let h0 = w.out.len() as u64;
        w.varint(r.runs);
        d.put(Sec::Root, &(name, r.runs));
        let mut n = 0u64;
        feed.runs(i, &mut |run| {
            n = n.saturating_add(1);
            d.put(Sec::Head, &head_key(run));
            run_head(&mut w, run);
        })
        .map_err(StreamError::Feed)?;
        miss("runs", r.runs, n)?;
        miss("heads", r.heads, (w.out.len() as u64).saturating_sub(h0))?;
        let t0 = w.out.len() as u64;
        w.varint(r.live);
        d.put(Sec::Live, &r.live);
        let mut n = 0u64;
        feed.runs(i, &mut |run| {
            if let Some(t) = &run.text {
                n = n.saturating_add(1);
                d.put(Sec::Text, t.as_str());
            }
            run_text(&mut w, run);
        })
        .map_err(StreamError::Feed)?;
        miss("live runs", r.live, n)?;
        miss("texts", r.texts, (w.out.len() as u64).saturating_sub(t0))?;
        miss("root body", r.body, (w.out.len() as u64).saturating_sub(b0))?;
    }
    miss(
        "body",
        plan.body,
        (w.out.len() as u64).saturating_sub(body0),
    )?;
    w.bytes(&[0; CHECKPOINT_MAC_BYTES]);
    let c = crc32c(&w.out);
    w.bytes(&c.to_le_bytes());
    miss("record", plan.total as u64, w.out.len() as u64)?;
    Ok((w.out, d.finish()))
}

/// The written record once [`verify`] passes it: the open record the store's seal completes.
pub fn checked(
    bytes: Vec<u8>,
    limits: &Limits,
    epoch: Epoch,
    want: u64,
) -> Result<crate::codec::Canonical, DecodeRefusal> {
    verify(&bytes, limits, epoch, want)?;
    Ok(crate::codec::Canonical::new(bytes))
}

/// Both passes: the open record 1 and its plan (its `digest` set).
pub fn record<F: CkptFeed>(
    feed: &F,
    epoch: Epoch,
) -> Result<(Vec<u8>, Plan), StreamError<F::Error>> {
    let mut plan = plan(feed, epoch)?;
    let (bytes, digest) = write(feed, epoch, &plan)?;
    plan.digest = digest;
    Ok((bytes, plan))
}

/// The struct writer's open record for text checkpoint `c` (`write_record` of
/// `RecordBody::Checkpoint`, no decode-back): the oracle the streamed writer is held to,
/// byte for byte (the engine's cross-check on every record 1 in test builds, its rows).
pub fn struct_record(epoch: Epoch, c: crate::codec::Checkpoint) -> Vec<u8> {
    crate::codec::record::write_record(&crate::codec::Record::new(
        epoch,
        crate::codec::RecordBody::Checkpoint(c),
    ))
}

/// The STREAMING VERIFY: the
/// record the write pass wrote, read back by the full decoder's own path with nothing built
/// (`decode_records`' order, checks and budget charges, as the load's validation walk takes
/// them: the frame, the graph section, each root's heads and texts, what follows the roots, the
/// MAC), each decoded element digested in `SECTIONS`' order. A decode refusal is the full
/// decoder's, code and value; a clean walk whose digest, epoch or MAC isn't the written record's
/// is `NonCanonical { at: 0 }`, as the struct writer's decode-back reports a mismatch, and only
/// after the walk ends clean. What isn't one plain text checkpoint record (never the write
/// pass's output) is decoded by the full decoder first, so its refusal is the full decoder's.
pub fn verify(input: &[u8], limits: &Limits, epoch: Epoch, want: u64) -> Result<(), DecodeRefusal> {
    let mismatch = DecodeRefusal::NonCanonical { at: 0 };
    let full = || {
        crate::codec::record::decode_records(input, limits)
            .and(Err(DecodeRefusal::NonCanonical { at: 0 }))
    };
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = Reader::new(input, 0);
    if r.remaining() == 0 {
        return Err(mismatch);
    }
    grow_records(0, 0, input.len(), &mut budget)?;
    let mut f = read_frame(input, &mut r, 0, limits, false)?;
    if f.kind != KIND_CHECKPOINT {
        return full();
    }
    let mut sealed = sealed_checkpoint(&mut f)?;
    let (got, g, text) = digest_body(&mut sealed, limits, &mut budget)?;
    if read_after_text(&mut sealed, limits, &mut budget)?.is_some() {
        return full();
    }
    // THE CHECKPOINT CANON, at the full decoder's point (after what follows the roots, before
    // the body's end): the same function, so the two refuse alike
    verify_canon(&g, text)?;
    sealed.finish()?;
    let zero = f.body.bytes(CHECKPOINT_MAC_BYTES)?.iter().all(|b| *b == 0);
    f.body.finish()?;
    if r.remaining() != 0 {
        return full();
    }
    if f.epoch != epoch || !zero || got != want {
        return Err(mismatch);
    }
    Ok(())
}

/// The verify walk's canon: [`crate::codec::checkpoint::canon`], the decoder's own (planted, tests only:
/// its own older copy of the canon, without the version 3 listed-change rule and the content
/// bytes rule; the decode-vs-verify agreement row catches it).
fn verify_canon(g: &crate::codec::checkpoint::GraphCanon, text: u64) -> Result<(), DecodeRefusal> {
    if false {
        if g.floor_below_agents {
            return Err(DecodeRefusal::NonCanonical { at: g.floor_at });
        }
        if g.floor_nonzero_empty {
            return Err(DecodeRefusal::NonCanonical { at: g.floor_at });
        }
        if g.version == crate::codec::checkpoint::GraphVersion::V3 && g.sr_tiered {
            return Err(DecodeRefusal::NonCanonical { at: g.prefixes_at });
        }
        return Ok(());
    }
    crate::codec::checkpoint::canon(g, Some(text))
}

/// A text checkpoint's body read as the load's validation walk reads it (`validate_body`: the
/// full decoder's order, refusals and budget charges, no run built), each element digested.
/// Returns the digest, what the canon judges of its graph section, and its live run texts' bytes.
fn digest_body(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<(u64, crate::codec::checkpoint::GraphCanon, u64), DecodeRefusal> {
    let mut d = Digest::new();
    let (at, doc_bytes, prefixes, changes, floor, version, g) = read_graph(r, limits, budget)?;
    d.put(
        Sec::Graph,
        &(
            at.get(),
            doc_bytes,
            prefixes.len() as u64,
            u64::from(version.tag()),
        ),
    );
    for p in &prefixes {
        d.put(Sec::Prefix, p);
    }
    d.put(Sec::Floor, &(floor.changes, floor.agents.len() as u64));
    for f in &floor.agents {
        d.put(Sec::FloorEntry, f);
    }
    d.put(Sec::Changes, &(changes.len() as u64));
    for c in &changes {
        d.put(Sec::Change, c);
    }
    drop((prefixes, changes, floor));
    let nr = root_count(r)?;
    budget.charge_vec::<crate::codec::CheckpointRoot>(nr)?;
    d.put(Sec::Roots, &(nr as u64));
    let mut text = 0u64;
    let mut prev: Option<&str> = None;
    for _ in 0..nr {
        let (name, mut body) = read_root_head(r, prev, limits, budget)?;
        prev = Some(name);
        let (mut st, k) = open_text(&mut body)?;
        budget.charge_vec::<CheckpointRun>(k)?;
        d.put(Sec::Root, &(name, k as u64));
        let heads = st.clone();
        let mut live = 0u64;
        for _ in 0..k {
            let head = read_run_head(&mut st)?;
            live = count_live(live, &head)?;
            d.put(Sec::Head, &head_key_read(&head));
        }
        st.finish()?;
        let (nt, tat) = text_count(&mut body)?;
        if nt as u64 != live {
            return Err(DecodeRefusal::NonCanonical { at: tat });
        }
        d.put(Sec::Live, &live);
        let mut again = heads;
        for _ in 0..k {
            let head = read_run_head(&mut again)?;
            if head.live {
                let t = read_run_text(&mut body, head.len, limits, budget)?;
                text = text.saturating_add(t.len() as u64);
                d.put(Sec::Text, t);
            }
        }
        body.finish()?;
    }
    Ok((d.finish(), g, text))
}

/// THE DIFFERENTIAL: on any input, [`verify`] against the full
/// decoder (`decode_records`). Where the full decoder refuses, the verify refuses with the same
/// refusal (code, offset, value). Where it decodes one plain text checkpoint record, the verify
/// given that record's epoch and its decoded elements' digest accepts it, or refuses exactly
/// `NonCanonical { at: 0 }` when its MAC isn't zero (the verify reads only open records). Anything
/// else it decodes, the verify reports as a mismatch. `Err` names the difference. The fuzz target
/// `checkpoint_verify` and its named night job run it over the corpus.
#[doc(hidden)]
pub fn differential(input: &[u8], limits: &Limits) -> Result<&'static str, String> {
    let mismatch = Err(DecodeRefusal::NonCanonical { at: 0 });
    match crate::codec::record::decode_records(input, limits) {
        Err(e) => {
            let v = verify(input, limits, Epoch::new(0), 0);
            if v == Err(e.clone()) {
                Ok("refused alike")
            } else {
                Err(format!(
                    "the full decoder refused {e:?}, the verify gave {v:?}"
                ))
            }
        }
        Ok(mut recs) => {
            let one = if recs.len() == 1 { recs.pop() } else { None };
            let Some(rec) = one else {
                let v = verify(input, limits, Epoch::new(0), 0);
                return if v == mismatch {
                    Ok("not one record")
                } else {
                    Err(format!("{} records, the verify gave {v:?}", recs.len()))
                };
            };
            let crate::codec::RecordBody::Checkpoint(c) = &rec.body else {
                let v = verify(input, limits, rec.header.epoch, 0);
                return if v == mismatch {
                    Ok("not a text checkpoint")
                } else {
                    Err(format!("another kind, the verify gave {v:?}"))
                };
            };
            let feed = StructFeed(c);
            let digest = match plan(&feed, rec.header.epoch)
                .and_then(|p| write(&feed, rec.header.epoch, &p))
            {
                Ok((_, d)) => d,
                Err(e) => return Err(format!("the decoded checkpoint doesn't stream: {e:?}")),
            };
            let v = verify(input, limits, rec.header.epoch, digest);
            let zero = rec.mac.iter().all(|b| *b == 0);
            match (zero, &v) {
                (true, Ok(())) => Ok("accepted alike"),
                (false, Err(DecodeRefusal::NonCanonical { at: 0 })) => Ok("accepted, sealed"),
                _ => Err(format!(
                    "the full decoder accepted (MAC zero: {zero}), the verify gave {v:?}"
                )),
            }
        }
    }
}

/// A [`crate::codec::Checkpoint`] as a feed (tests, the fuzz differential): its elements as they are.
#[doc(hidden)]
pub struct StructFeed<'a>(pub &'a crate::codec::Checkpoint);

impl CkptFeed for StructFeed<'_> {
    type Error = std::convert::Infallible;
    fn at(&self) -> ApplyPos {
        self.0.at
    }
    // the record's own version: never the feed's default
    fn graph_version(&self) -> crate::codec::checkpoint::GraphVersion {
        self.0.graph_version
    }
    fn prefixes(&self, each: &mut dyn FnMut(&CheckpointPrefix)) -> Result<(), Self::Error> {
        self.0.prefixes.iter().for_each(each);
        Ok(())
    }
    fn floor_changes(&self) -> u64 {
        self.0.floor.changes
    }
    fn floor(&self, each: &mut dyn FnMut(&CheckpointFloorEntry)) -> Result<(), Self::Error> {
        self.0.floor.agents.iter().for_each(each);
        Ok(())
    }
    fn changes(&self, each: &mut dyn FnMut(&CheckpointChange)) -> Result<(), Self::Error> {
        self.0.changes.iter().for_each(each);
        Ok(())
    }
    fn roots(&self) -> usize {
        self.0.roots.len()
    }
    fn root_name(&self, i: usize) -> Result<&str, Self::Error> {
        Ok(self.0.roots.get(i).map_or("", |r| r.name.as_str()))
    }
    fn runs(&self, i: usize, each: &mut dyn FnMut(&CheckpointRun)) -> Result<(), Self::Error> {
        if let Some(r) = self.0.roots.get(i) {
            r.runs.iter().for_each(each);
        }
        Ok(())
    }
}
