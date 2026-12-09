//! The public types here are plain data. Anyone may build a [`Body`] (that is how
//! `kessel-crdt` encodes what it made); only the decoder builds an [`crate::codec::Update`] or
//! [`crate::codec::Records`] from bytes, and the encoders ([`crate::codec::encode`]) refuse a `Body` that
//! isn't canonical by decoding what they wrote.

use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::id::{AgentId, EventId, IdRun, Lamport, Seq, MAX_JS_SAFE};
use crate::codec::structured::{ListElemOp, ListInsert, ListMove, ListSet, MapWrite};
use crate::codec::{DecodeRefusal, Limits};

/// Change metadata bytes per change, at most.
pub const MAX_CHANGE_META_BYTES: usize = 256;

/// Section tags, in their fixed order.
pub(crate) const SEC_STRUCTURE: u8 = 0x01;
pub(crate) const SEC_CONTENT: u8 = 0x02;
pub(crate) const SEC_META: u8 = 0x03;

/// Segment tags. 0x10..=0x1F are reserved (structured ops: the grids freeze) and refused as
/// `unknown_field` until they are specified.
pub(crate) const SEG_TEXT_INSERT: u8 = 0x01;
pub(crate) const SEG_TEXT_DELETE: u8 = 0x02;
pub(crate) const SEG_TEXT_PURGE: u8 = 0x03;
pub(crate) const SEG_MERGE: u8 = 0x04;

/// Insert flags.
const F_LEFT_ELEM: u8 = 0x01;
const F_RIGHT_ELEM: u8 = 0x02;
const F_SIDE_LEFT: u8 = 0x04;
const F_PROVENANCE: u8 = 0x08;
const F_INSERT_ALL: u8 = 0x0f;

/// Provenance and content piece tags.
const PROV_OWN: u8 = 0x00;
const PROV_ROOT: u8 = 0x01;
const PIECE_TEXT: u8 = 0x00;
const PIECE_PURGED: u8 = 0x01;

/// Meta flags.
const M_GROUP: u8 = 0x01;
const M_META: u8 = 0x02;
const M_ALL: u8 = 0x03;

const MIN_ROOT_BYTES: usize = 2; // len 1 + 1 byte
const MIN_RUN_BYTES: usize = 9; // agent, seq, lamport, 0 parents, 1 segment + a 4-byte insert
const MIN_PARENT_BYTES: usize = 2; // agent, seq
const MIN_SEGMENT_BYTES: usize = 1; // a merge's tag alone (others: 4 or more; the vector is charged to the budget either way)
const MIN_PROV_BYTES: usize = 2; // tag, len
const MIN_PIECE_BYTES: usize = 2; // tag, len
const MIN_TARGET_BYTES: usize = 3; // agent, seq, len

/// The left origin of an insert: the start of the root or an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LeftOrigin {
    /// The start of the root.
    Start,
    /// Just after this element.
    Elem(EventId),
}

/// The right origin of an insert: an element or the end of the root. A left child's tree parent
/// is its right origin, and right siblings of one parent are ordered by their right origins, the
/// later first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RightOrigin {
    /// Just before this element.
    Elem(EventId),
    /// The end of the root.
    End,
}

/// Which child the new element becomes:
/// `Right` of its left origin, or `Left` of its right origin. With the origins it fixes the
/// tree parent, so the parent is never encoded ([`TextInsert::parent`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// A left child of the right origin (which must then be an element).
    Left,
    /// A right child of the left origin (or of the root, for `LeftOrigin::Start`).
    Right,
}

/// A piece of an insert's provenance: `len` consecutive inserted scalars
/// whose provenance root is `root.seq + k` (for `Some`), or their own (for `None`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProvPiece {
    /// The first scalar's root, or `None`: each is its own root.
    pub root: Option<EventId>,
    /// How many scalars (≥ 1).
    pub len: u64,
}

impl ProvPiece {
    /// A `ProvPiece` with every field given (each as its field says).
    pub fn new(root: Option<EventId>, len: u64) -> ProvPiece {
        ProvPiece { root, len }
    }
}

/// A piece of an insert's content: text, or a purged run that keeps only its scalar count.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ContentPiece {
    /// The scalars themselves, UTF-8 (≥ 1 scalar).
    Text(String),
    /// This many purged scalars (≥ 1).
    Purged(u64),
}

impl ContentPiece {
    /// The number of scalars it stands for.
    pub fn scalars(&self) -> u64 {
        match self {
            ContentPiece::Text(s) => s.chars().count() as u64,
            ContentPiece::Purged(n) => *n,
        }
    }
}

/// `len` scalars inserted into one text root, one seq each. The first scalar has the given
/// placement; scalar `k ≥ 1` is placed right after scalar `k − 1` (left origin scalar
/// `k − 1`, the same right origin, `Side::Right`): the run of a typed or pasted string
/// ([`TextInsert::placement_at`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextInsert {
    /// Index into the body's root table.
    pub root: u32,
    /// Scalars inserted (≥ 1).
    pub len: u64,
    /// The first scalar's left origin.
    pub left: LeftOrigin,
    /// The first scalar's right origin.
    pub right: RightOrigin,
    /// The first scalar's side.
    pub side: Side,
    /// Provenance pieces covering `len` exactly, or empty: every scalar is its own root.
    pub provenance: Vec<ProvPiece>,
    /// Content pieces covering `len` scalars exactly (content section).
    pub content: Vec<ContentPiece>,
}

impl TextInsert {
    /// A `TextInsert` with every field given (each as its field says).
    pub fn new(
        root: u32,
        len: u64,
        left: LeftOrigin,
        right: RightOrigin,
        side: Side,
        provenance: Vec<ProvPiece>,
        content: Vec<ContentPiece>,
    ) -> TextInsert {
        TextInsert {
            root,
            len,
            left,
            right,
            side,
            provenance,
            content,
        }
    }
}

impl TextInsert {
    /// The first scalar's tree parent: `None` is the tree root. Derived, never encoded:
    /// a right child's parent is its left origin, a left child's
    /// its right origin.
    pub fn parent(&self) -> Option<EventId> {
        match (self.side, self.left, self.right) {
            (Side::Right, LeftOrigin::Elem(e), _) => Some(e),
            (Side::Right, LeftOrigin::Start, _) => None,
            (Side::Left, _, RightOrigin::Elem(e)) => Some(e),
            (Side::Left, _, RightOrigin::End) => None, // not decodable (refused)
        }
    }

    /// The placement of scalar `k` of this segment, given the first scalar's ID: `None`
    /// for `k ≥ len` (or a seq past u64).
    pub fn placement_at(&self, first: EventId, k: u64) -> Option<(LeftOrigin, RightOrigin, Side)> {
        if k >= self.len {
            return None;
        }
        if k == 0 {
            return Some((self.left, self.right, self.side));
        }
        let prev = first.seq.checked_add(k.checked_sub(1)?)?;
        Some((
            LeftOrigin::Elem(EventId {
                agent: first.agent,
                seq: prev,
            }),
            self.right,
            Side::Right,
        ))
    }
}

/// `target.len` deletes of one text root's elements, one seq each: event `k` deletes
/// `target.start.seq + k` of `target.start.agent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextDelete {
    /// Index into the body's root table.
    pub root: u32,
    /// The elements deleted (len ≥ 1).
    pub target: IdRun,
}

/// A purge of text elements of one root: **one** event (one seq), whatever it
/// covers, as the reference model's purge is one event. It deletes whatever of `targets` is
/// still live and erases the content of every element in them, everywhere it is delivered.
/// It carries IDs only, never content. `targets` are strictly ascending, disjoint and
/// non-adjacent runs (two runs that continue each other are one run).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextPurge {
    /// Index into the body's root table.
    pub root: u32,
    /// The elements purged (at least one run, each of length ≥ 1).
    pub targets: Vec<IdRun>,
}

/// A merge-only event: it carries no op, only its run's
/// parents, so a replica holding more heads than `Limits::parents_per_event` can fold them in a
/// chain of such events before a local change. Canonical form: a merge is the **only** segment of
/// its run (so the run is one seq), and that run has **at least two** parents (`E163`
/// otherwise). It names no root and has no content. Admission (kessel-crdt) further requires the run
/// to be a parent of another new run of the same update (`MPCE-E995 merge_not_a_fold`); its
/// parents need not be pairwise concurrent.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Merge {}

/// The largest structure-section encoding of a merge run under `limits`: its agent, seq and
/// lamport (JS-safe varints, 8 bytes each at most), the parent count, `parents_per_event` IDs
/// (16 bytes each at most), the segment count (1) and the tag. A merge has no content and no
/// root, and an update's runs carry no meta. 283 bytes at the default limits. `doc_bytes` charges
/// each merge this fixed amount.
pub const fn merge_run_max_bytes(limits: &Limits) -> usize {
    // a JS-safe varint is ⌈53 / 7⌉ = 8 bytes at most: agent, seq and lamport 24, an event ID 16
    const HEAD_MAX_BYTES: usize = 24;
    const ID_MAX_BYTES: usize = 16;
    let ppe = limits.parents_per_event as usize;
    let mut count_bytes: usize = 1;
    let mut v = ppe >> 7;
    while v > 0 {
        count_bytes = count_bytes.saturating_add(1);
        v >>= 7;
    }
    // agent, seq, lamport; the parent count and IDs; the segment count (1) and the tag
    HEAD_MAX_BYTES
        .saturating_add(count_bytes)
        .saturating_add(ppe.saturating_mul(ID_MAX_BYTES))
        .saturating_add(2)
}

/// One op segment of an event run: text ops and the structured ops (`crate::codec::structured`'s
/// layout: one seq each).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Segment {
    /// Inserted scalars.
    TextInsert(TextInsert),
    /// Deleted scalars.
    TextDelete(TextDelete),
    /// A purge (one seq).
    TextPurge(TextPurge),
    /// A new list element (one seq). Boxed so that `Segment` stays `TextInsert`'s size: every
    /// run's clone and decode moves segments, text included.
    ListInsert(Box<ListInsert>),
    /// A list element's new slot (one seq).
    ListMove(ListMove),
    /// A list element's value write (one seq).
    ListSet(ListSet),
    /// A list element's delete, undel or drop (one seq).
    ListElem(ListElemOp),
    /// A map set or delete (one seq). Boxed for the same reason as `ListInsert`.
    Map(Box<MapWrite>),
    /// A merge-only event (one seq, no root, no op): see [`Merge`].
    Merge(Merge),
}

impl Segment {
    /// A new list element's segment.
    pub fn list_insert(x: ListInsert) -> Segment {
        Segment::ListInsert(Box::new(x))
    }

    /// A map write's segment.
    pub fn map(x: MapWrite) -> Segment {
        Segment::Map(Box::new(x))
    }

    /// A merge segment (see [`Merge`]).
    pub fn merge() -> Segment {
        Segment::Merge(Merge {})
    }

    /// Whether it is a merge (no root, no op).
    pub const fn is_merge(&self) -> bool {
        matches!(self, Segment::Merge(_))
    }

    /// The seqs it takes: one per element op.
    pub fn len(&self) -> u64 {
        match self {
            Segment::TextInsert(s) => s.len,
            Segment::TextDelete(s) => s.target.len,
            Segment::TextPurge(_) => 1,
            Segment::ListInsert(_)
            | Segment::ListMove(_)
            | Segment::ListSet(_)
            | Segment::ListElem(_)
            | Segment::Map(_)
            | Segment::Merge(_) => 1,
        }
    }

    /// Never true for a decoded segment (lengths are ≥ 1).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Index into the body's root table; `None` for a merge, which names no root.
    pub fn root(&self) -> Option<u32> {
        Some(match self {
            Segment::TextInsert(s) => s.root,
            Segment::TextDelete(s) => s.root,
            Segment::TextPurge(s) => s.root,
            Segment::ListInsert(s) => s.root,
            Segment::ListMove(s) => s.root,
            Segment::ListSet(s) => s.root,
            Segment::ListElem(s) => s.root,
            Segment::Map(s) => s.root,
            Segment::Merge(_) => return None,
        })
    }

    /// Point the segment at root index `root` of another table (a merge names none: no change).
    pub fn set_root(&mut self, root: u32) {
        match self {
            Segment::TextInsert(s) => s.root = root,
            Segment::TextDelete(s) => s.root = root,
            Segment::TextPurge(s) => s.root = root,
            Segment::ListInsert(s) => s.root = root,
            Segment::ListMove(s) => s.root = root,
            Segment::ListSet(s) => s.root = root,
            Segment::ListElem(s) => s.root = root,
            Segment::Map(s) => s.root = root,
            Segment::Merge(_) => {}
        }
    }

    /// Whether the segment is a structured op. A merge is neither text nor structured.
    pub fn is_structured(&self) -> bool {
        !matches!(
            self,
            Segment::TextInsert(_)
                | Segment::TextDelete(_)
                | Segment::TextPurge(_)
                | Segment::Merge(_)
        )
    }

    /// The write this op restores, if any (`None` for text segments).
    pub fn restores(&self) -> Option<EventId> {
        match self {
            Segment::ListInsert(s) => s.restores,
            Segment::ListMove(s) => s.restores,
            Segment::ListSet(s) => s.restores,
            Segment::ListElem(s) => s.restores,
            Segment::Map(s) => s.restores,
            _ => None,
        }
    }

    /// a register write's LWW-key delta (its key is the event's lamport minus this; 0
    /// for an inline write and for every op that carries no key: text, list delete, undel and
    /// drop).
    pub fn lww_delta(&self) -> u64 {
        match self {
            Segment::ListInsert(s) => s.lww_delta,
            Segment::ListMove(s) => s.lww_delta,
            Segment::ListSet(s) => s.lww_delta,
            Segment::Map(s) => s.lww_delta,
            _ => 0,
        }
    }

    /// Set a register write's LWW-key delta (a re-base keeps the key: delta = the new event
    /// lamport − the key). `false`, and nothing changes, for a segment that carries no key.
    pub fn set_lww_delta(&mut self, d: u64) -> bool {
        match self {
            Segment::ListInsert(s) => s.lww_delta = d,
            Segment::ListMove(s) => s.lww_delta = d,
            Segment::ListSet(s) => s.lww_delta = d,
            Segment::Map(s) => s.lww_delta = d,
            _ => return false,
        }
        true
    }

    /// Strip provenance: text inserts' pieces and structured ops' `restores_write` (the wire
    /// form, and the content digest's).
    pub fn strip_provenance(&mut self) {
        match self {
            Segment::TextInsert(s) => s.provenance.clear(),
            Segment::ListInsert(s) => s.restores = None,
            Segment::ListMove(s) => s.restores = None,
            Segment::ListSet(s) => s.restores = None,
            Segment::ListElem(s) => s.restores = None,
            Segment::Map(s) => s.restores = None,
            Segment::TextDelete(_) | Segment::TextPurge(_) | Segment::Merge(_) => {}
        }
    }
}

/// A change's metadata (meta section): the host's undo group and opaque tags.
/// Mirrors `kessel-crdt`'s `GroupId` and `ChangeMeta`. **Store records only**: a
/// wire update carries neither (grouping and host metadata are the host's), so a decoded
/// update's runs always have the default (empty) meta.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct RunMeta {
    /// The undo group token.
    pub group: Option<u64>,
    /// Opaque host tags, at most [`MAX_CHANGE_META_BYTES`]; empty for none.
    pub tags: Vec<u8>,
}

impl RunMeta {
    /// A `RunMeta` with every field given (each as its field says).
    pub fn new(group: Option<u64>, tags: Vec<u8>) -> RunMeta {
        RunMeta { group, tags }
    }
}

/// A run of events of one agent with consecutive seqs `seq .. seq + len`: one change.
/// The first event has `parents` and `lamport`; event `k ≥ 1` has the single
/// parent `(agent, seq + k − 1)` and lamport `lamport + k`, so neither is encoded
/// past the first. The segments take the run's seqs in order.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EventRun {
    /// The author.
    pub agent: AgentId,
    /// The first event's seq.
    pub seq: Seq,
    /// The first event's lamport. The codec checks only its range; `kessel-crdt` checks it
    /// against the graph (`MPCE-E181`).
    pub lamport: Lamport,
    /// The first event's parents, strictly ascending, at most `Limits::parents_per_event`.
    pub parents: Vec<EventId>,
    /// The ops, at least one; adjacent mergeable segments are merged (canonical form).
    pub segments: Vec<Segment>,
    /// The change's metadata (store records only; empty in an update).
    pub meta: RunMeta,
}

impl EventRun {
    /// A `EventRun` with every field given (each as its field says).
    pub fn new(
        agent: AgentId,
        seq: Seq,
        lamport: Lamport,
        parents: Vec<EventId>,
        segments: Vec<Segment>,
        meta: RunMeta,
    ) -> EventRun {
        EventRun {
            agent,
            seq,
            lamport,
            parents,
            segments,
            meta,
        }
    }
}

impl EventRun {
    /// The seqs the run takes (the sum of its segments' lengths), or `None` past u64.
    pub fn len(&self) -> Option<u64> {
        self.segments
            .iter()
            .try_fold(0u64, |a, s| a.checked_add(s.len()))
    }

    /// Never true for a decoded run.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// The run's IDs, or `None` past u64.
    pub fn ids(&self) -> Option<IdRun> {
        Some(IdRun {
            start: EventId {
                agent: self.agent,
                seq: self.seq,
            },
            len: self.len()?,
        })
    }
}

/// An event body: the roots it touches and its runs, in canonical order (roots strictly
/// ascending by bytes, each used; runs strictly ascending by `(lamport, agent, seq)`).
/// Overlapping seq ranges are not the codec's to refuse: admission does (`MPCE-E178`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Body {
    /// Root names (1..=`Limits::root_name_bytes` bytes of UTF-8), strictly ascending by
    /// bytes, each referenced by a segment.
    pub roots: Vec<String>,
    /// The runs.
    pub runs: Vec<EventRun>,
}

impl Body {
    /// A `Body` with every field given (each as its field says).
    pub fn new(roots: Vec<String>, runs: Vec<EventRun>) -> Body {
        Body { roots, runs }
    }
}

impl Body {
    /// The name of root `i` of the table.
    pub fn root_name(&self, i: u32) -> Option<&str> {
        self.roots.get(usize::try_from(i).ok()?).map(String::as_str)
    }
}

// ---------------------------------------------------------------------------------------
// decoding

pub(crate) fn event_id(r: &mut Reader<'_>) -> Result<EventId, DecodeRefusal> {
    let at = r.offset();
    let agent = AgentId::new(r.js_nonzero()?).ok_or(DecodeRefusal::NonCanonical { at })?;
    let seq = Seq::new(r.js()?);
    Ok(EventId { agent, seq })
}

/// `start + len − 1 ≤ 2^53 − 1`, i.e. every seq of the run is JS-safe.
pub(crate) fn js_run(start: u64, len: u64, at: usize) -> Result<(), DecodeRefusal> {
    match start.checked_add(len) {
        Some(end) if end <= MAX_JS_SAFE.saturating_add(1) => Ok(()),
        _ => Err(DecodeRefusal::IntOverJsSafe { at }),
    }
}

fn section<'a>(r: &mut Reader<'a>, tag: u8) -> Result<Reader<'a>, DecodeRefusal> {
    let at = r.offset();
    let t = r.u8()?;
    if t != tag {
        return Err(if matches!(t, SEC_STRUCTURE | SEC_CONTENT | SEC_META) {
            DecodeRefusal::NonCanonical { at }
        } else {
            DecodeRefusal::UnknownField { at }
        });
    }
    let n = r.varint()?;
    let n = usize::try_from(n).map_err(|_| DecodeRefusal::CountOverBound {
        bound: "bytes_remaining",
    })?;
    r.sub(n, false)
}

/// Two adjacent segments that canonical form merges into one.
fn mergeable(agent: AgentId, a_first: Seq, a: &Segment, b: &Segment) -> bool {
    match (a, b) {
        (Segment::TextInsert(x), Segment::TextInsert(y)) => {
            let last = a_first.checked_add(x.len.saturating_sub(1));
            x.root == y.root
                && y.side == Side::Right
                && y.right == x.right
                && last.is_some_and(|l| y.left == LeftOrigin::Elem(EventId { agent, seq: l }))
        }
        (Segment::TextDelete(x), Segment::TextDelete(y)) => {
            x.root == y.root
                && x.target.start.agent == y.target.start.agent
                && x.target.start.seq.checked_add(x.target.len) == Some(y.target.start.seq)
        }
        _ => false,
    }
}

fn prov_mergeable(a: &ProvPiece, b: &ProvPiece) -> bool {
    match (a.root, b.root) {
        (None, None) => true,
        (Some(x), Some(y)) => x.agent == y.agent && x.seq.checked_add(a.len) == Some(y.seq),
        _ => false,
    }
}

fn read_provenance(
    r: &mut Reader<'_>,
    len: u64,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Vec<ProvPiece>, DecodeRefusal> {
    let at = r.offset();
    let n = r.count(
        MIN_PROV_BYTES,
        u64::from(limits.events_per_update),
        "events_per_update",
    )?;
    if n == 0 {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    let mut out: Vec<ProvPiece> = budget.vec(n)?;
    let mut sum: u64 = 0;
    for _ in 0..n {
        let pat = r.offset();
        let tag = r.u8()?;
        let piece = match tag {
            PROV_OWN => ProvPiece {
                root: None,
                len: r.js_nonzero()?,
            },
            PROV_ROOT => {
                let root = event_id(r)?;
                let len = r.js_nonzero()?;
                js_run(root.seq.get(), len, pat)?;
                ProvPiece {
                    root: Some(root),
                    len,
                }
            }
            _ => return Err(DecodeRefusal::UnknownField { at: pat }),
        };
        if out.last().is_some_and(|p| prov_mergeable(p, &piece)) {
            return Err(DecodeRefusal::NonCanonical { at: pat });
        }
        sum = sum
            .checked_add(piece.len)
            .ok_or(DecodeRefusal::NonCanonical { at: pat })?;
        out.push(piece);
    }
    // the pieces cover the insert exactly, and "all own" is the empty list (flag off)
    if sum != len || matches!(out.as_slice(), [ProvPiece { root: None, .. }]) {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    Ok(out)
}

fn read_segment(
    r: &mut Reader<'_>,
    roots: usize,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Segment, DecodeRefusal> {
    let at = r.offset();
    let tag = r.u8()?;
    if tag == SEG_MERGE {
        return Ok(Segment::merge());
    }
    let structured = crate::codec::structured::is_struct_tag(tag);
    if tag != SEG_TEXT_INSERT && tag != SEG_TEXT_DELETE && tag != SEG_TEXT_PURGE && !structured {
        // the rest of 0x10..=0x1F stays reserved; anything else is unknown
        return Err(DecodeRefusal::UnknownField { at });
    }
    let rat = r.offset();
    let root = r.varint()?;
    let root = u32::try_from(root)
        .ok()
        .filter(|&i| usize::try_from(i).is_ok_and(|i| i < roots))
        .ok_or(DecodeRefusal::NonCanonical { at: rat })?;
    if structured {
        return crate::codec::structured::read_struct(r, tag, root, budget);
    }
    if tag == SEG_TEXT_PURGE {
        let cat = r.offset();
        let n = r.count(
            MIN_TARGET_BYTES,
            u64::from(limits.events_per_update),
            "events_per_update",
        )?;
        if n == 0 {
            return Err(DecodeRefusal::NonCanonical { at: cat });
        }
        let mut targets: Vec<IdRun> = budget.vec(n)?;
        for _ in 0..n {
            let tat = r.offset();
            let start = event_id(r)?;
            let lat = r.offset();
            let len = r.js_nonzero()?;
            js_run(start.seq.get(), len, lat)?;
            // ascending, disjoint, and not continuing the previous run (one run, one encoding)
            if let Some(p) = targets.last() {
                let ok = p.start.agent < start.agent
                    || (p.start.agent == start.agent
                        && p.start
                            .seq
                            .checked_add(p.len)
                            .is_some_and(|end| end < start.seq));
                if !ok {
                    return Err(DecodeRefusal::NonCanonical { at: tat });
                }
            }
            targets.push(IdRun { start, len });
        }
        return Ok(Segment::TextPurge(TextPurge { root, targets }));
    }
    if tag == SEG_TEXT_DELETE {
        let start = event_id(r)?;
        let lat = r.offset();
        let len = r.js_nonzero()?;
        js_run(start.seq.get(), len, lat)?;
        return Ok(Segment::TextDelete(TextDelete {
            root,
            target: IdRun { start, len },
        }));
    }
    let len = r.js_nonzero()?;
    let fat = r.offset();
    let flags = r.u8()?;
    if flags & !F_INSERT_ALL != 0 || (flags & F_SIDE_LEFT != 0 && flags & F_RIGHT_ELEM == 0) {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    let left = if flags & F_LEFT_ELEM != 0 {
        LeftOrigin::Elem(event_id(r)?)
    } else {
        LeftOrigin::Start
    };
    let right = if flags & F_RIGHT_ELEM != 0 {
        RightOrigin::Elem(event_id(r)?)
    } else {
        RightOrigin::End
    };
    let side = if flags & F_SIDE_LEFT != 0 {
        Side::Left
    } else {
        Side::Right
    };
    let provenance = if flags & F_PROVENANCE != 0 {
        read_provenance(r, len, limits, budget)?
    } else {
        Vec::new()
    };
    Ok(Segment::TextInsert(TextInsert {
        root,
        len,
        left,
        right,
        side,
        provenance,
        content: Vec::new(),
    }))
}

fn read_content(
    r: &mut Reader<'_>,
    ins: &mut TextInsert,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<(), DecodeRefusal> {
    let at = r.offset();
    let n = r.count(
        MIN_PIECE_BYTES,
        u64::from(limits.events_per_update),
        "events_per_update",
    )?;
    if n == 0 {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    let mut pieces: Vec<ContentPiece> = budget.vec(n)?;
    let mut scalars: u64 = 0;
    let mut bytes: usize = 0;
    for _ in 0..n {
        let pat = r.offset();
        let tag = r.u8()?;
        let (piece, k) = match tag {
            PIECE_TEXT => {
                let s = r.string(limits.string_bytes_per_op, "string_bytes_per_op", budget)?;
                bytes = bytes.saturating_add(s.len());
                let k = s.chars().count() as u64;
                (ContentPiece::Text(s), k)
            }
            PIECE_PURGED => {
                let k = r.js_nonzero()?;
                (ContentPiece::Purged(k), k)
            }
            _ => return Err(DecodeRefusal::UnknownField { at: pat }),
        };
        let same_kind = matches!(
            (pieces.last(), &piece),
            (Some(ContentPiece::Text(_)), ContentPiece::Text(_))
                | (Some(ContentPiece::Purged(_)), ContentPiece::Purged(_))
        );
        if same_kind {
            return Err(DecodeRefusal::NonCanonical { at: pat });
        }
        scalars = scalars
            .checked_add(k)
            .ok_or(DecodeRefusal::NonCanonical { at: pat })?;
        pieces.push(piece);
    }
    if bytes > limits.string_bytes_per_op {
        return Err(DecodeRefusal::CountOverBound {
            bound: "string_bytes_per_op",
        });
    }
    if scalars != ins.len {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    ins.content = pieces;
    Ok(())
}

fn read_meta(r: &mut Reader<'_>, budget: &mut Budget) -> Result<RunMeta, DecodeRefusal> {
    let at = r.offset();
    let flags = r.u8()?;
    if flags & !M_ALL != 0 {
        return Err(DecodeRefusal::UnknownField { at });
    }
    let group = if flags & M_GROUP != 0 {
        Some(r.varint()?)
    } else {
        None
    };
    let tags = if flags & M_META != 0 {
        let lat = r.offset();
        let n = r.varint()?;
        if n == 0 {
            return Err(DecodeRefusal::NonCanonical { at: lat });
        }
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= MAX_CHANGE_META_BYTES)
            .ok_or(DecodeRefusal::CountOverBound {
                bound: "change_meta_bytes",
            })?;
        if n > r.remaining() {
            return Err(DecodeRefusal::CountOverBound {
                bound: "bytes_remaining",
            });
        }
        let raw = r.bytes(n)?;
        budget.charge(n)?;
        raw.to_vec()
    } else {
        Vec::new()
    };
    Ok(RunMeta { group, tags })
}

/// Which body a decoder reads: a wire update has no meta section (group tokens and host tags
/// are the host's and never cross the wire); a store log record has all three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyKind {
    /// Structure and content (a wire update).
    Update,
    /// Structure, content and meta (a store log record).
    Record,
}

/// Decode a body from `r`, consuming exactly its sections. In an update, a meta section is
/// `unknown_field` at its tag.
pub(crate) fn read_body(
    r: &mut Reader<'_>,
    kind: BodyKind,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Body, DecodeRefusal> {
    let mut st = section(r, SEC_STRUCTURE)?;
    let mut ct = section(r, SEC_CONTENT)?;
    let mut mt = match kind {
        BodyKind::Record => Some(section(r, SEC_META)?),
        BodyKind::Update => {
            if r.rest().first() == Some(&SEC_META) {
                return Err(DecodeRefusal::UnknownField { at: r.offset() });
            }
            None
        }
    };
    let event_limit = u64::from(limits.events_per_update);

    // roots
    let roots_at = st.offset();
    let nroots = st.count(MIN_ROOT_BYTES, event_limit, "events_per_update")?;
    let mut roots: Vec<String> = budget.vec(nroots)?;
    for _ in 0..nroots {
        let at = st.offset();
        let name = st.string(limits.root_name_bytes, "root_name_bytes", budget)?;
        if roots.last().is_some_and(|p| p >= &name) {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        roots.push(name);
    }
    let mut used: Vec<bool> = budget.vec(nroots)?;
    used.resize(nroots, false);

    // runs
    let nruns = st.count(MIN_RUN_BYTES, event_limit, "events_per_update")?;
    // the runs and their authors grow as they are parsed (the peak bound):
    // a body that declares many runs and is refused partway holds only what it parsed. A test-only
    // bug reserves them at the declared count
    let up_front = false;
    let mut runs: Vec<EventRun> = if up_front {
        budget.vec(nruns)?
    } else {
        Vec::new()
    };
    let mut agents: Vec<AgentId> = if up_front {
        budget.vec(nruns)?
    } else {
        Vec::new()
    };
    let mut segments_total: u64 = 0;
    for _ in 0..nruns {
        let run_at = st.offset();
        let aat = st.offset();
        let agent =
            AgentId::new(st.js_nonzero()?).ok_or(DecodeRefusal::NonCanonical { at: aat })?;
        let seq = st.js()?;
        let lat = st.offset();
        let lamport = st.js()?;
        let pcat = st.offset();
        let np = st.count(
            MIN_PARENT_BYTES,
            u64::from(limits.parents_per_event),
            "parents_per_event",
        )?;
        let mut parents: Vec<EventId> = budget.vec(np)?;
        for _ in 0..np {
            let pat = st.offset();
            let p = event_id(&mut st)?;
            if parents.last().is_some_and(|q| q >= &p) {
                return Err(DecodeRefusal::NonCanonical { at: pat });
            }
            parents.push(p);
        }
        let sat = st.offset();
        let ns = st.count(MIN_SEGMENT_BYTES, event_limit, "events_per_update")?;
        if ns == 0 {
            return Err(DecodeRefusal::NonCanonical { at: sat });
        }
        segments_total = segments_total.saturating_add(ns as u64);
        if segments_total > event_limit {
            return Err(DecodeRefusal::CountOverBound {
                bound: "events_per_update",
            });
        }
        let mut segments: Vec<Segment> = budget.vec(ns)?;
        let mut next = seq;
        let mut prev_first = seq;
        for _ in 0..ns {
            let gat = st.offset();
            let seg = read_segment(&mut st, nroots, limits, budget)?;
            // an LWW key at most the event's own lamport (`lww_key_le_lam`); a delta past
            // the lamport is non-canonical
            if seg.lww_delta() > lamport.saturating_add(next.saturating_sub(seq)) {
                return Err(DecodeRefusal::NonCanonical { at: gat });
            }
            if let Some(p) = segments.last() {
                if mergeable(agent, Seq::new(prev_first), p, &seg) {
                    return Err(DecodeRefusal::NonCanonical { at: gat });
                }
            }
            if let Some(u) = seg
                .root()
                .and_then(|r| usize::try_from(r).ok())
                .and_then(|i| used.get_mut(i))
            {
                *u = true;
            }
            prev_first = next;
            next = next
                .checked_add(seg.len())
                .ok_or(DecodeRefusal::IntOverJsSafe { at: gat })?;
            segments.push(seg);
        }
        if segments.iter().any(Segment::is_merge) {
            if segments.len() != 1 {
                return Err(DecodeRefusal::NonCanonical { at: sat });
            }
            if parents.len() < 2 {
                return Err(DecodeRefusal::NonCanonical { at: pcat });
            }
        }
        let len = next.saturating_sub(seq);
        js_run(seq, len, run_at)?;
        js_run(lamport, len, lat)?;
        let run = EventRun {
            agent,
            seq: Seq::new(seq),
            lamport: Lamport::new(lamport),
            parents,
            segments,
            meta: RunMeta::default(),
        };
        if let Some(p) = runs.last() {
            if (p.lamport, p.agent, p.seq) >= (run.lamport, run.agent, run.seq) {
                return Err(DecodeRefusal::NonCanonical { at: run_at });
            }
        }
        budget.grow(&mut agents, nruns)?;
        agents.push(agent);
        budget.grow(&mut runs, nruns)?;
        runs.push(run);
    }
    st.finish()?;
    if used.iter().any(|u| !u) {
        return Err(DecodeRefusal::NonCanonical { at: roots_at });
    }
    // distinct authors ≤ the agents bound. Overlapping seq ranges (inside the update or
    // against the document) are admission's: kessel-crdt refuses them as MPCE-E178.
    agents.sort_unstable();
    agents.dedup();
    if agents.len() as u64 > u64::from(limits.agents_per_relay) {
        return Err(DecodeRefusal::CountOverBound {
            bound: "agents_per_relay",
        });
    }
    drop(agents);

    // content: one entry per insert segment and one value per structured value write, in
    // structure order
    for run in runs.iter_mut() {
        for seg in run.segments.iter_mut() {
            if let Segment::TextInsert(ins) = seg {
                read_content(&mut ct, ins, limits, budget)?;
            } else if crate::codec::structured::has_cover(seg) {
                let c = crate::codec::structured::read_cover(&mut ct, budget)?;
                if let Segment::ListElem(x) = seg {
                    x.cover = c;
                }
            } else if crate::codec::structured::has_value(seg) {
                let v = crate::codec::structured::read_value(&mut ct, limits, budget)?;
                crate::codec::structured::set_value(seg, v);
            }
        }
    }
    ct.finish()?;

    // meta (records only): one entry per run
    if let Some(mt) = mt.as_mut() {
        for run in runs.iter_mut() {
            run.meta = read_meta(mt, budget)?;
        }
        mt.finish()?;
    }

    Ok(Body { roots, runs })
}

// ---------------------------------------------------------------------------------------
// the streaming verify (K4): an update body checked against the body it was written from

/// The most runs the walk takes: their distinct authors are counted pairwise, with nothing built.
const WALK_RUNS: usize = 16;
/// The most roots the walk takes: their used flags are one `u64`.
const WALK_ROOTS: usize = 64;
/// The bounds the counts of the walk name, as [`read_body`] names them.
const EPU: &str = "events_per_update";
const PPE: &str = "parents_per_event";

// outside test builds: never (a call, so no lint folds the walk's conditions around a constant)
macro_rules! walk_planted {
    ($p:ident) => {
        walk_never()
    };
}

/// No plant outside test builds.
const fn walk_never() -> bool {
    false
}

/// The update body in `r` read in
/// [`read_body`]'s order, with [`read_body`]'s checks and its budget charges (charged, never
/// allocated), each field compared with `body`'s as it is read, and nothing built. `true` only when
/// every check passed and every field equals `body`'s, so that [`read_body`] would return `Ok` of a
/// body equal to `body`. `false` on the first mismatch, on what [`read_body`] would refuse, and on
/// a shape the walk doesn't take (provenance, a purge, a merge, a structured segment, over
/// [`WALK_ROOTS`] roots or [`WALK_RUNS`] runs): it never decides a refusal, the caller's full
/// decode does.
pub(crate) fn walk_update_body(
    r: &mut Reader<'_>,
    body: &Body,
    limits: &Limits,
    budget: &mut Budget,
) -> bool {
    walk_body(r, body, limits, budget).is_some()
}

fn walk_body(r: &mut Reader<'_>, body: &Body, limits: &Limits, b: &mut Budget) -> Option<()> {
    let mut st = section(r, SEC_STRUCTURE).ok()?;
    let mut ct = section(r, SEC_CONTENT).ok()?;
    // a test-only bug reserves the runs at the declared count (`read_body`): the full decode only
    let up_front = false;
    if up_front || r.rest().first() == Some(&SEC_META) {
        return None;
    }
    let ev = u64::from(limits.events_per_update);
    let ppe = u64::from(limits.parents_per_event);
    let rnb = limits.root_name_bytes;

    // roots
    let nroots = st.count(MIN_ROOT_BYTES, ev, EPU).ok()?;
    if nroots != body.roots.len() || nroots > WALK_ROOTS {
        return None;
    }
    b.charge_vec::<String>(nroots).ok()?;
    let mut last_root: Option<&str> = None;
    for want in &body.roots {
        let name = st.str_view(rnb, "root_name_bytes", b).ok()?;
        if name != want || last_root.is_some_and(|p| p >= name) {
            return None;
        }
        last_root = Some(name);
    }
    b.charge_vec::<bool>(nroots).ok()?;
    let mut used: u64 = 0;

    // runs
    let nruns = st.count(MIN_RUN_BYTES, ev, EPU).ok()?;
    if nruns != body.runs.len() || nruns > WALK_RUNS {
        return None;
    }
    // the runs' and their authors' capacity, as `Budget::grow` takes it (both grow alike)
    let mut cap: usize = 0;
    let mut segments_total: u64 = 0;
    let mut prev: Option<&EventRun> = None;
    for (k, run) in body.runs.iter().enumerate() {
        let agent = AgentId::new(st.js_nonzero().ok()?)?;
        let seq = st.js().ok()?;
        let lamport = st.js().ok()?;
        let lamport_ok = lamport == run.lamport.get() || walk_planted!(VerifySkipsLamport);
        if agent != run.agent || seq != run.seq.get() || !lamport_ok {
            return None;
        }
        // an update's runs decode with the default meta
        if run.meta.group.is_some() || !run.meta.tags.is_empty() {
            return None;
        }
        let np = st.count(MIN_PARENT_BYTES, ppe, PPE).ok()?;
        if np != run.parents.len() {
            return None;
        }
        b.charge_vec::<EventId>(np).ok()?;
        let mut last_parent: Option<&EventId> = None;
        for want in &run.parents {
            let p = event_id(&mut st).ok()?;
            if p != *want || last_parent.is_some_and(|q| *q >= p) {
                return None;
            }
            last_parent = Some(want);
        }
        let ns = st.count(MIN_SEGMENT_BYTES, ev, EPU).ok()?;
        if ns == 0 || ns != run.segments.len() {
            return None;
        }
        segments_total = segments_total.saturating_add(ns as u64);
        if segments_total > ev {
            return None;
        }
        b.charge_vec::<Segment>(ns).ok()?;
        let mut next = seq;
        let mut prev_first = seq;
        let mut last_seg: Option<&Segment> = None;
        for seg in &run.segments {
            let root = walk_segment(&mut st, seg, nroots)?;
            if seg.lww_delta() > lamport.saturating_add(next.saturating_sub(seq)) {
                return None;
            }
            if last_seg.is_some_and(|p| mergeable(agent, Seq::new(prev_first), p, seg)) {
                return None;
            }
            used |= 1u64.checked_shl(root)?;
            prev_first = next;
            next = next.checked_add(seg.len())?;
            last_seg = Some(seg);
        }
        let len = next.saturating_sub(seq);
        js_run(seq, len, 0).ok()?;
        js_run(lamport, len, 0).ok()?;
        if let Some(p) = prev {
            if (p.lamport, p.agent, p.seq) >= (run.lamport, run.agent, run.seq) {
                return None;
            }
        }
        if k == cap {
            let c = cap.saturating_mul(2).max(16).min(nruns);
            if c <= k {
                return None;
            }
            b.charge_vec::<AgentId>(c).ok()?;
            b.charge_vec::<EventRun>(c).ok()?;
            cap = c;
        }
        prev = Some(run);
    }
    st.finish().ok()?;
    if used.count_ones() as usize != nroots {
        return None;
    }
    // distinct authors ≤ the agents bound (at most WALK_RUNS runs: counted pairwise)
    let runs = &body.runs;
    let mut distinct: u64 = 0;
    for (i, r) in runs.iter().enumerate() {
        if runs.iter().take(i).all(|q| q.agent != r.agent) {
            distinct = distinct.saturating_add(1);
        }
    }
    if distinct > u64::from(limits.agents_per_relay) {
        return None;
    }

    // content: one entry per insert (the walk takes no segment with a cover or a value)
    for seg in body.runs.iter().flat_map(|r| &r.segments) {
        if let Segment::TextInsert(ins) = seg {
            walk_content(&mut ct, ins, limits, b)?;
        }
    }
    ct.finish().ok()
}

/// One segment of the structure section against `want` ([`read_segment`]'s checks): its root
/// index, or `None`. Text inserts without provenance and text deletes only.
fn walk_segment(st: &mut Reader<'_>, want: &Segment, roots: usize) -> Option<u32> {
    let tag = st.u8().ok()?;
    let (want_tag, want_root) = match want {
        Segment::TextInsert(x) if x.provenance.is_empty() => (SEG_TEXT_INSERT, x.root),
        Segment::TextDelete(x) => (SEG_TEXT_DELETE, x.root),
        _ => return None,
    };
    let root = st.varint().ok()?;
    let in_table = usize::try_from(want_root).is_ok_and(|i| i < roots);
    if tag != want_tag || root != u64::from(want_root) || !in_table {
        return None;
    }
    match want {
        Segment::TextInsert(x) => {
            let len = st.js_nonzero().ok()?;
            let flags = st.u8().ok()?;
            if flags & !F_INSERT_ALL != 0
                || (flags & F_SIDE_LEFT != 0 && flags & F_RIGHT_ELEM == 0)
                || flags & F_PROVENANCE != 0
            {
                return None;
            }
            let left = if flags & F_LEFT_ELEM != 0 {
                LeftOrigin::Elem(event_id(st).ok()?)
            } else {
                LeftOrigin::Start
            };
            let right = if flags & F_RIGHT_ELEM != 0 {
                RightOrigin::Elem(event_id(st).ok()?)
            } else {
                RightOrigin::End
            };
            let side = if flags & F_SIDE_LEFT != 0 {
                Side::Left
            } else {
                Side::Right
            };
            let same = len == x.len && left == x.left && right == x.right && side == x.side;
            same.then_some(want_root)
        }
        Segment::TextDelete(x) => {
            let start = event_id(st).ok()?;
            let len = st.js_nonzero().ok()?;
            js_run(start.seq.get(), len, 0).ok()?;
            (x.target == IdRun { start, len }).then_some(want_root)
        }
        _ => None,
    }
}

/// One insert's content entry against `want`'s pieces ([`read_content`]'s checks and charges).
fn walk_content(
    ct: &mut Reader<'_>,
    want: &TextInsert,
    limits: &Limits,
    b: &mut Budget,
) -> Option<()> {
    let spb = limits.string_bytes_per_op;
    let ev = u64::from(limits.events_per_update);
    let n = ct.count(MIN_PIECE_BYTES, ev, EPU).ok()?;
    if n == 0 || n != want.content.len() {
        return None;
    }
    b.charge_vec::<ContentPiece>(n).ok()?;
    let (mut scalars, mut bytes) = (0u64, 0usize);
    let mut last: Option<&ContentPiece> = None;
    for piece in &want.content {
        let tag = ct.u8().ok()?;
        let k = match (tag, piece) {
            (PIECE_TEXT, ContentPiece::Text(w)) => {
                let s = ct.str_view(spb, "string_bytes_per_op", b).ok()?;
                if s != w && !walk_planted!(VerifySkipsText) {
                    return None;
                }
                bytes = bytes.saturating_add(s.len());
                s.chars().count() as u64
            }
            (PIECE_PURGED, ContentPiece::Purged(w)) => {
                let k = ct.js_nonzero().ok()?;
                if k != *w {
                    return None;
                }
                k
            }
            _ => return None,
        };
        let kind = std::mem::discriminant(piece);
        if last.is_some_and(|p| std::mem::discriminant(p) == kind) {
            return None;
        }
        scalars = scalars.checked_add(k)?;
        last = Some(piece);
    }
    let ok = bytes <= spb && scalars == want.len;
    ok.then_some(())
}

// ---------------------------------------------------------------------------------------
// encoding (infallible: the public encoders re-decode what this writes)

pub(crate) fn write_id(w: &mut Writer, id: &EventId) {
    w.varint(id.agent.get());
    w.varint(id.seq.get());
}

fn write_structure(w: &mut Writer, b: &Body) {
    w.varint(b.roots.len() as u64);
    for r in &b.roots {
        w.lp(r.as_bytes());
    }
    w.varint(b.runs.len() as u64);
    for run in &b.runs {
        w.varint(run.agent.get());
        w.varint(run.seq.get());
        let lam = run.lamport.get();
        w.varint(lam);
        w.varint(run.parents.len() as u64);
        for p in &run.parents {
            write_id(w, p);
        }
        w.varint(run.segments.len() as u64);
        for seg in &run.segments {
            match seg {
                Segment::TextInsert(s) => {
                    w.u8(SEG_TEXT_INSERT);
                    w.varint(u64::from(s.root));
                    w.varint(s.len);
                    let mut flags = 0u8;
                    if matches!(s.left, LeftOrigin::Elem(_)) {
                        flags |= F_LEFT_ELEM;
                    }
                    if matches!(s.right, RightOrigin::Elem(_)) {
                        flags |= F_RIGHT_ELEM;
                    }
                    if s.side == Side::Left {
                        flags |= F_SIDE_LEFT;
                    }
                    if !s.provenance.is_empty() {
                        flags |= F_PROVENANCE;
                    }
                    w.u8(flags);
                    if let LeftOrigin::Elem(e) = &s.left {
                        write_id(w, e);
                    }
                    if let RightOrigin::Elem(e) = &s.right {
                        write_id(w, e);
                    }
                    if !s.provenance.is_empty() {
                        w.varint(s.provenance.len() as u64);
                        for p in &s.provenance {
                            match &p.root {
                                None => w.u8(PROV_OWN),
                                Some(e) => {
                                    w.u8(PROV_ROOT);
                                    write_id(w, e);
                                }
                            }
                            w.varint(p.len);
                        }
                    }
                }
                Segment::TextDelete(s) => {
                    w.u8(SEG_TEXT_DELETE);
                    w.varint(u64::from(s.root));
                    write_id(w, &s.target.start);
                    w.varint(s.target.len);
                }
                Segment::TextPurge(s) => {
                    w.u8(SEG_TEXT_PURGE);
                    w.varint(u64::from(s.root));
                    w.varint(s.targets.len() as u64);
                    for t in &s.targets {
                        write_id(w, &t.start);
                        w.varint(t.len);
                    }
                }
                Segment::Merge(_) => w.u8(SEG_MERGE),
                other => crate::codec::structured::write_struct(w, other),
            }
        }
    }
}

fn write_content(w: &mut Writer, b: &Body) {
    for run in &b.runs {
        for seg in &run.segments {
            if let Some(v) = crate::codec::structured::value_of(seg) {
                crate::codec::structured::write_value(w, v);
            }
            if crate::codec::structured::has_cover(seg) {
                if let Segment::ListElem(x) = seg {
                    crate::codec::structured::write_cover(w, &x.cover);
                }
            }
            if let Segment::TextInsert(s) = seg {
                w.varint(s.content.len() as u64);
                for p in &s.content {
                    match p {
                        ContentPiece::Text(t) => {
                            w.u8(PIECE_TEXT);
                            w.lp(t.as_bytes());
                        }
                        ContentPiece::Purged(n) => {
                            w.u8(PIECE_PURGED);
                            w.varint(*n);
                        }
                    }
                }
            }
        }
    }
}

/// The content section's payload length, as [`write_content`] writes it (its size pass: O(pieces),
/// nothing allocated).
fn content_len(b: &Body) -> usize {
    use crate::codec::encode::{lp_len, vlen};
    let mut n = 0usize;
    for run in &b.runs {
        for seg in &run.segments {
            if let Some(v) = crate::codec::structured::value_of(seg) {
                n = n.saturating_add(crate::codec::structured::value_len(v));
            }
            if crate::codec::structured::has_cover(seg) {
                if let Segment::ListElem(x) = seg {
                    n = n.saturating_add(crate::codec::structured::cover_len(&x.cover));
                }
            }
            if let Segment::TextInsert(s) = seg {
                n = n.saturating_add(vlen(s.content.len() as u64));
                for p in &s.content {
                    let piece = match p {
                        ContentPiece::Text(t) => lp_len(t.len()),
                        ContentPiece::Purged(k) => vlen(*k),
                    };
                    n = n.saturating_add(piece).saturating_add(1);
                }
            }
        }
    }
    n
}

/// Content sections whose size pass ([`content_len`]) disagreed with what [`write_body`] wrote,
/// in this process: each one's length prefix was rewritten to the length
/// written. Any nonzero is an engine bug (the bytes stayed canonical; a checked build fails).
static SIZE_PASS_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Outside test builds nothing is counted per thread.
fn size_pass_count_here() {}

fn size_pass_mismatched() {
    SIZE_PASS_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    size_pass_count_here();
}

fn write_meta(w: &mut Writer, b: &Body) {
    for run in &b.runs {
        let mut flags = 0u8;
        if run.meta.group.is_some() {
            flags |= M_GROUP;
        }
        if !run.meta.tags.is_empty() {
            flags |= M_META;
        }
        w.u8(flags);
        if let Some(g) = run.meta.group {
            w.varint(g);
        }
        if !run.meta.tags.is_empty() {
            w.lp(&run.meta.tags);
        }
    }
}

pub(crate) fn structure_bytes(b: &Body) -> Vec<u8> {
    let mut s = Writer::default();
    write_structure(&mut s, b);
    s.out
}

/// An update's sections, into buffers a caller keeps across calls.
pub(crate) fn write_update_sections(s: &mut Writer, c: &mut Writer, w: &mut Writer, b: &Body) {
    s.out.clear();
    c.out.clear();
    w.out.clear();
    write_structure(s, b);
    write_content(c, b);
    w.u8(SEC_STRUCTURE);
    w.lp(&s.out);
    w.u8(SEC_CONTENT);
    w.lp(&c.out);
}

/// Write a body's sections: structure and content, and for a record the meta section. An
/// update never carries meta (the runs' `meta` is not written; `encode::update` refuses a body
/// that has any).
///
/// The content is written straight into `w` after its length, which a size pass gives first
/// ([`content_len`]), so no second copy of it is made; `w` is grown once for all the sections.
pub(crate) fn write_body(w: &mut Writer, b: &Body, kind: BodyKind) {
    use crate::codec::encode::{lp_len, vlen};
    let s = structure_bytes(b);
    let c_len = content_len(b);
    let m = (kind == BodyKind::Record).then(|| {
        let mut m = Writer::default();
        write_meta(&mut m, b);
        m.out
    });
    let m_len = m.as_ref().map_or(0, |m| lp_len(m.len()).saturating_add(1));
    w.out.reserve(
        lp_len(s.len())
            .saturating_add(lp_len(c_len))
            .saturating_add(m_len)
            .saturating_add(2),
    );
    w.u8(SEC_STRUCTURE);
    w.lp(&s);
    w.u8(SEC_CONTENT);
    w.varint(c_len as u64);
    let at = w.out.len();
    write_content(w, b);
    let written = w.out.len().saturating_sub(at);
    // the size pass and the write agree, or one of them has a bug: it is counted
    // ([`size_pass_mismatches`]), checked builds fail here, and a release build writes the length
    // written, so its bytes stay the canonical ones
    if written != c_len {
        size_pass_mismatched();
    }
    debug_assert_eq!(written, c_len, "write_body: the content's size pass");
    if written != c_len {
        let mut fix = Writer::default();
        fix.varint(written as u64);
        drop(
            w.out
                .splice(at.saturating_sub(vlen(c_len as u64))..at, fix.out),
        );
    }
    if let Some(m) = m {
        w.u8(SEC_META);
        w.lp(&m);
    }
}
