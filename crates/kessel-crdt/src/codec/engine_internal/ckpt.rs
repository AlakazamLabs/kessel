//! ```text
//! root_section = name str (strictly ascending in a record) | kind u8 | kind_version varint | body_len varint | body
//! body         = struct_len varint | struct | content (the rest of the body)
//! record 1     = §5.4's body | [0x10 roots_len varint | root_section*] | [0x04 len varint | parts js+ | part_bytes js+ | start*]
//! start        = name str | entry js     (one per part 2..parts: its first section and entry)
//! part i       = index js+ (= i) | root_section*                  (record 1 + i, 1 ≤ i < parts)
//! ```
//!
//! The codec checks bounds and canonical form inside each record: every count bounded before
//! allocation (`E166`), every order strict (`E163`), every unknown kind, version, flag bit or
//! tag `E165`, a `struct_len` past its body `E162`.
//!
//! **Framing.** A checkpoint's division into records is framing; the state's
//! encoding is canonical. The writer cuts greedily ([`cut_layout`]); a loader never recomputes
//! the cut (a purge rewrites record 1 or a part in place, so the bytes no longer give the
//! writer's sizes) but checks the stored framing: [`join_cut`] joins the pieces, checks every
//! part's `start`, the order and that no piece is empty, and gives the layout; the part sizes
//! against the stored `part_bytes`, and that the joined sections re-encode from the state, are
//! `kessel-crdt`'s. There is no slack: a part is its index and whole sections, record 1 its
//! sections; nothing is padded or reserved on disk.

#[cfg(feature = "unstable-history-archive")]
use crate::codec::body::Segment;
use crate::codec::body::{event_id, js_run, write_id};
use crate::codec::checkpoint::{write_checkpoint_at, Placement};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::id::{Epoch, EventId};
#[cfg(feature = "unstable-history-archive")]
use crate::codec::structured::{cover_len, value_of, ElemOpKind};
use crate::codec::structured::{
    read_value, write_value, ContentValue, MAX_LIST_KEY_BYTES, MAX_MAP_KEY_BYTES,
};
use crate::codec::{Checkpoint, DecodeRefusal, Limits, RightOrigin, Side};

/// Section kind of a movable list (`0x12`; bit 0's `0x02` is never reused).
pub const SECTION_LIST: u8 = 0x12;
/// Section kind of a map (`0x13`; bit 0's `0x03` is never reused).
pub const SECTION_MAP: u8 = 0x13;
/// The one `kind_version` this build reads and writes.
pub const SECTION_VERSION: u64 = 1;
/// Required feature bit 0: the store's checkpoint holds movable-list or map
/// sections (kinds `0x02`, `0x03`), so an engine from before them refuses the store at record
/// 0 (`MPCE-E560`) rather than at record 1. Engine-internal: out of the
/// public API, never written by a published build, and known in `FEATURES_REQUIRED_KNOWN` in
/// every version; never reused for another meaning. A store carrying its old sections is
/// refused, typed: structured roots are bit 5's ([`crate::codec::engine_internal::STRUCTURED_ROOTS`]).
pub const CHECKPOINT_LIST_MAP: u64 = 1 << 0;
/// Required feature bit 1: reserved for other root kinds. Not known to this build, which refuses
/// a store that sets it at record 0. Engine-internal: out of the public API; the format
/// reserves it, never for another meaning.
pub const CHECKPOINT_TREE: u64 = 1 << 1;
/// Record 1's section of structured roots (`0x10`, under required bit 5,
/// [`crate::codec::engine_internal::STRUCTURED_ROOTS`]; bit 0's `0x03` is refused, `E165`).
pub(crate) const SEC_ROOTS: u8 = 0x10;
/// Record 1's section giving the part count and size.
pub(crate) const SEC_PARTS: u8 = 0x04;
/// What the writer's split first counts in record 1 for section `0x04` (its tag, a length and
/// two JS-safe varints of at most 8 bytes); it grows to the section's real size, starts
/// included, until the split is stable. Counted only: nothing is reserved on disk.
pub const PARTS_RESERVE: usize = 18;

/// Least bytes of one `start` (a 1-byte name and its length, an entry).
pub(crate) const MIN_START: usize = 3;

// slot run flags (text's, without 0x01 live and 0x20 provenance)
const R_EXPLICIT: u8 = 0x02;
const R_SIDE_LEFT: u8 = 0x04;
const R_PARENT_ELEM: u8 = 0x08;
const R_RIGHT_ELEM: u8 = 0x10;
const R_ALL: u8 = 0x1e;
// element flags
const E_POS_MOVE: u8 = 0x01;
const E_VAL_SET: u8 = 0x02;
// map keyw flags
const K_KIND: u8 = 0x03;
const K_DELETE: u8 = 0;
const K_VALUE: u8 = 1;
const K_NESTED: u8 = 2;
const K_RESTORES: u8 = 0x04;

// least encoded sizes (KN2)
pub(crate) const MIN_RUN: usize = 4;
pub(crate) const MIN_ELEM: usize = 6;
pub(crate) const MIN_HIST: usize = 5;
pub(crate) const MIN_INNER: usize = 7; // nested id 2 + a keyw
pub(crate) const MIN_ID: usize = 2;
pub(crate) const MIN_KEYW: usize = 5;
pub(crate) const MIN_NESTED: usize = 3;
pub(crate) const MIN_SECTION: usize = 8;

/// One root's section (or a piece of one, in a record).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RootSection {
    /// The root's name.
    pub name: String,
    /// Its kind's body.
    pub body: SectionBody,
}

/// A section's body by kind.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SectionBody {
    /// A movable list (kind `0x12`).
    List(ListSection),
    /// A map (kind `0x13`).
    Map(MapSection),
}

impl SectionBody {
    /// Its kind byte.
    pub fn kind(&self) -> u8 {
        match self {
            SectionBody::List(_) => SECTION_LIST,
            SectionBody::Map(_) => SECTION_MAP,
        }
    }
}

/// A movable list: its slots in list order as maximal runs, then its elements by ID, then
/// their histories, one entry per op (no entry outgrows what one op
/// makes). An element here carries no history of its own ([`ListSection::new`] moves it to
/// [`Self::hists`]; [`ListSection::folded`] gives it back).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct ListSection {
    /// The slot order (every slot ever made, tombstones included), as runs.
    pub runs: Vec<SlotRun>,
    /// Every element, strictly ascending by ID, with empty `moves`, `dels`, `undels`, `drops`
    /// and `restores`.
    pub elems: Vec<ListElem>,
    /// The elements' history ops, strictly ascending by (element, tag, op ID).
    pub hists: Vec<ElemHist>,
}

/// One op of an element's history: a `hist` entry.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ElemHist {
    /// The element (its insert's ID).
    pub elem: EventId,
    /// The op.
    pub op: HistOp,
}

/// A `hist` entry's op, by tag (registry).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum HistOp {
    /// Tag 0: a move's slot.
    Move(EventId),
    /// Tag 1: a delete and its lamport.
    Delete(ExistenceWrite),
    /// Tag 2: an undel, its lamport and its covered set.
    Undel(ExistenceWrite),
    /// Tag 3: a drop and its lamport.
    Drop(DropWrite),
    /// Tag 4: a write that carried `restores_write` and the write it restored.
    Restore(RestoreEntry),
}

/// `hist` tags.
const H_MOVE: u8 = 0;
const H_DELETE: u8 = 1;
const H_UNDEL: u8 = 2;
const H_DROP: u8 = 3;
const H_RESTORE: u8 = 4;

impl HistOp {
    fn tag(&self) -> u8 {
        match self {
            HistOp::Move(_) => H_MOVE,
            HistOp::Delete(_) => H_DELETE,
            HistOp::Undel(_) => H_UNDEL,
            HistOp::Drop(_) => H_DROP,
            HistOp::Restore(_) => H_RESTORE,
        }
    }

    fn id(&self) -> &EventId {
        match self {
            HistOp::Move(id) => id,
            HistOp::Delete(x) | HistOp::Undel(x) => &x.id,
            HistOp::Drop(x) => &x.id,
            HistOp::Restore(x) => &x.write,
        }
    }
}

impl ElemHist {
    /// The order `hists` is strictly ascending in.
    fn order(&self) -> (&EventId, u8, &EventId) {
        (&self.elem, self.op.tag(), self.op.id())
    }
}

/// `len` consecutive slots from `start`, in list order. The first has `place` (`None`: the
/// implicit right child of `start − 1`); every later one is the implicit right child of the
/// one before. Every slot of the run has right origin `right`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SlotRun {
    /// The first slot.
    pub start: EventId,
    /// Slots (≥ 1).
    pub len: u64,
    /// The first slot's explicit placement, if any.
    pub place: Option<Placement>,
    /// The right origin of every slot of the run.
    pub right: RightOrigin,
}

/// A register write kept by its ID and its LWW key (the agent is the ID's).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LwwWrite {
    /// The write.
    pub id: EventId,
    /// Its LWW key.
    pub key: u64,
}

/// A delete or an undel with its lamport; an undel also carries its covered set, from
/// which whether a delete is covered is derived on load.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExistenceWrite {
    /// The op.
    pub id: EventId,
    /// Its lamport.
    pub lamport: u64,
    /// An undel's covered set, strictly ascending; always empty for a delete.
    pub cover: Vec<EventId>,
}

/// A drop with its lamport.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DropWrite {
    /// The drop.
    pub id: EventId,
    /// Its lamport.
    pub lamport: u64,
}

/// A write that carried `restores_write` and the write it restored.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RestoreEntry {
    /// The write.
    pub write: EventId,
    /// The write it restores.
    pub restored: EventId,
}

/// One list element.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ListElem {
    /// Its insert's event (and slot).
    pub id: EventId,
    /// Its key (1..=24 bytes).
    pub key: String,
    /// Its insert's LWW key.
    pub ins_key: u64,
    /// Its moves' slots, strictly ascending.
    pub moves: Vec<EventId>,
    /// The winning position write when it is a move (else the insert's).
    pub pos: Option<LwwWrite>,
    /// The winning value write when it is a set (else the insert's).
    pub val: Option<LwwWrite>,
    /// Its deletes, strictly ascending by ID.
    pub dels: Vec<ExistenceWrite>,
    /// Its undels, strictly ascending by ID.
    pub undels: Vec<ExistenceWrite>,
    /// Its drops, strictly ascending by ID.
    pub drops: Vec<DropWrite>,
    /// Its writes that carried `restores_write`, strictly ascending by write.
    pub restores: Vec<RestoreEntry>,
    /// The winning value (content).
    pub value: ContentValue,
}

/// A map: every key's winning write, then the nested roots, then the nested roots'
/// keys, one entry per key. A nested root here carries no keys of its
/// own ([`MapSection::new`] moves them to [`Self::inner`]; [`MapSection::folded`] gives them
/// back).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct MapSection {
    /// Every written key's winning write, strictly ascending by key bytes.
    pub keys: Vec<MapKeyWrite>,
    /// Every nested root (replaced ones included), strictly ascending by the ID that made it,
    /// with empty `keys`.
    pub nested: Vec<NestedMap>,
    /// The nested roots' keys' winning writes, strictly ascending by (nested root ID, key bytes).
    pub inner: Vec<InnerKey>,
}

/// One nested root's key's winning write: an `inner` entry.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InnerKey {
    /// The nested root (the ID of the write that made it).
    pub nested: EventId,
    /// The key's winning write (never a nested root: one level).
    pub keyw: MapKeyWrite,
}

/// A map key's winning write.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MapKeyWrite {
    /// The key (1..=256 bytes).
    pub key: String,
    /// The write.
    pub id: EventId,
    /// Its LWW key.
    pub lww_key: u64,
    /// What it wrote.
    pub kind: MapKeyKind,
    /// The write it restores, if any.
    pub restores: Option<EventId>,
}

/// What a map key's winning write is.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MapKeyKind {
    /// A delete: the tombstone.
    Delete,
    /// A set, with its value (content).
    Value(ContentValue),
    /// A new nested root (named by the write's ID).
    Nested,
}

/// A nested root: the write that made it, its key, and its own keys' writes (no
/// nested roots inside: one level).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NestedMap {
    /// The write that made it.
    pub id: EventId,
    /// Its key in the parent map.
    pub key: String,
    /// Its keys' winning writes, strictly ascending by key bytes (no [`MapKeyKind::Nested`]).
    pub keys: Vec<MapKeyWrite>,
}

/// Section `0x04`: how many records the checkpoint takes, the part size it was cut at, and
/// where each part after record 1 begins.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CutParts {
    /// Records the checkpoint takes (≥ 2), record 1 included.
    pub parts: u64,
    /// The part size the writer cut at (`Limits::checkpoint_part_bytes`).
    pub part_bytes: u64,
    /// Per part 2..`parts`, in order: its first section and entry (`parts − 1` of them).
    pub starts: Vec<PartStart>,
}

/// Where a part begins: its first piece's section name and the index of its first entry in
/// that section (a list's runs then elements, a map's keys then nested roots, counted together).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartStart {
    /// The section's name.
    pub name: String,
    /// The entry's index in its section.
    pub entry: u64,
}

/// Record 1 of a checkpoint with structured state: the text checkpoint, then the
/// structured roots' sections (or the first pieces of them) and, when it takes more than one
/// record, the part count and size.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructuredCheckpoint {
    /// The graph and the text roots, byte for byte a text checkpoint's body.
    pub text: Checkpoint,
    /// Section `0x10`: root sections in name order (empty: absent).
    pub roots: Vec<RootSection>,
    /// Section `0x04` (`None`: absent, one record).
    pub parts: Option<CutParts>,
}

/// A `checkpoint_part` record (kind `0x05`): record 1 + `index` of a checkpoint.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointPart {
    /// Its index in the checkpoint (≥ 1).
    pub index: u64,
    /// Its root sections (pieces), in name order (at least one).
    pub roots: Vec<RootSection>,
}

/// One piece of a cut: the section (by index in the joined list) it belongs to and how many
/// entries it carries of the section's first list (a list's runs, a map's keys) and second
/// list (a list's elements, a map's nested roots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PieceSpan {
    /// The section's index.
    pub section: usize,
    /// Entries of its first list.
    pub first: usize,
    /// Entries of its second list.
    pub second: usize,
}

/// Where a checkpoint's sections are cut: per record (record 1 first), its pieces; and the
/// part size stored (`None`: one record).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct CutLayout {
    /// Per record, its pieces in order.
    pub records: Vec<Vec<PieceSpan>>,
    /// The stored part size (present exactly when there is more than one record).
    pub part_bytes: Option<u64>,
}

// constructors (the types are `#[non_exhaustive]`: a later field stays additive)

impl RootSection {
    /// A section (or a piece of one).
    pub fn new(name: String, body: SectionBody) -> RootSection {
        RootSection { name, body }
    }
}

impl ListSection {
    /// A list section: each element's history (its moves, deletes, undels, drops and
    /// restores, in that order of tags) moved to [`Self::hists`]. Elements in ascending ID
    /// order with ascending histories give the canonical section.
    pub fn new(runs: Vec<SlotRun>, elems: Vec<ListElem>) -> ListSection {
        let mut elems = elems;
        let mut hists = Vec::new();
        for e in &mut elems {
            let elem = e.id;
            hists.extend(std::mem::take(&mut e.moves).into_iter().map(|m| ElemHist {
                elem,
                op: HistOp::Move(m),
            }));
            hists.extend(std::mem::take(&mut e.dels).into_iter().map(|x| ElemHist {
                elem,
                op: HistOp::Delete(x),
            }));
            hists.extend(std::mem::take(&mut e.undels).into_iter().map(|x| ElemHist {
                elem,
                op: HistOp::Undel(x),
            }));
            hists.extend(std::mem::take(&mut e.drops).into_iter().map(|x| ElemHist {
                elem,
                op: HistOp::Drop(x),
            }));
            hists.extend(
                std::mem::take(&mut e.restores)
                    .into_iter()
                    .map(|x| ElemHist {
                        elem,
                        op: HistOp::Restore(x),
                    }),
            );
        }
        ListSection { runs, elems, hists }
    }

    /// The elements with their histories back in them. `None` when a `hist` names no element
    /// of this section or an element already carries a history (not a section a writer makes).
    pub fn folded(&self) -> Option<Vec<ListElem>> {
        let mut elems = self.elems.clone();
        if elems.iter().any(|e| {
            !(e.moves.is_empty()
                && e.dels.is_empty()
                && e.undels.is_empty()
                && e.drops.is_empty()
                && e.restores.is_empty())
        }) {
            return None;
        }
        for h in &self.hists {
            let i = elems.binary_search_by(|e| e.id.cmp(&h.elem)).ok()?;
            let e = elems.get_mut(i)?;
            match &h.op {
                HistOp::Move(m) => e.moves.push(*m),
                HistOp::Delete(x) => e.dels.push(x.clone()),
                HistOp::Undel(x) => e.undels.push(x.clone()),
                HistOp::Drop(x) => e.drops.push(*x),
                HistOp::Restore(x) => e.restores.push(*x),
            }
        }
        Some(elems)
    }
}

impl SlotRun {
    /// A run of `len` slots from `start`.
    pub fn new(start: EventId, len: u64, place: Option<Placement>, right: RightOrigin) -> SlotRun {
        SlotRun {
            start,
            len,
            place,
            right,
        }
    }
}

impl LwwWrite {
    /// A register write and its LWW key.
    pub fn new(id: EventId, key: u64) -> LwwWrite {
        LwwWrite { id, key }
    }
}

impl ExistenceWrite {
    /// A delete and its lamport.
    pub fn delete(id: EventId, lamport: u64) -> ExistenceWrite {
        ExistenceWrite {
            id,
            lamport,
            cover: Vec::new(),
        }
    }

    /// An undel, its lamport and its covered set.
    pub fn undel(id: EventId, lamport: u64, cover: Vec<EventId>) -> ExistenceWrite {
        ExistenceWrite { id, lamport, cover }
    }
}

impl DropWrite {
    /// A drop and its lamport.
    pub fn new(id: EventId, lamport: u64) -> DropWrite {
        DropWrite { id, lamport }
    }
}

impl RestoreEntry {
    /// A write and the write it restores.
    pub fn new(write: EventId, restored: EventId) -> RestoreEntry {
        RestoreEntry { write, restored }
    }
}

impl ListElem {
    /// An element with no moves, no winning move or set, no existence ops and no restores
    /// (set the fields after).
    pub fn new(id: EventId, key: String, ins_key: u64, value: ContentValue) -> ListElem {
        ListElem {
            id,
            key,
            ins_key,
            moves: Vec::new(),
            pos: None,
            val: None,
            dels: Vec::new(),
            undels: Vec::new(),
            drops: Vec::new(),
            restores: Vec::new(),
            value,
        }
    }

    fn new_with(
        id: EventId,
        key: String,
        ins_key: u64,
        pos: Option<LwwWrite>,
        val: Option<LwwWrite>,
    ) -> ListElem {
        ListElem {
            pos,
            val,
            ..ListElem::new(id, key, ins_key, ContentValue::Null)
        }
    }
}

impl MapSection {
    /// A map section: each nested root's keys moved to [`Self::inner`]. Nested roots in
    /// ascending ID order with keys in ascending byte order give the canonical section.
    pub fn new(keys: Vec<MapKeyWrite>, nested: Vec<NestedMap>) -> MapSection {
        let mut nested = nested;
        let mut inner = Vec::new();
        for n in &mut nested {
            let id = n.id;
            inner.extend(
                std::mem::take(&mut n.keys)
                    .into_iter()
                    .map(|keyw| InnerKey { nested: id, keyw }),
            );
        }
        MapSection {
            keys,
            nested,
            inner,
        }
    }

    /// The nested roots with their keys back in them. `None` when an `inner` entry names no
    /// nested root of this section or a nested root already carries keys.
    pub fn folded(&self) -> Option<Vec<NestedMap>> {
        let mut nested = self.nested.clone();
        if nested.iter().any(|n| !n.keys.is_empty()) {
            return None;
        }
        for k in &self.inner {
            let i = nested.binary_search_by(|n| n.id.cmp(&k.nested)).ok()?;
            nested.get_mut(i)?.keys.push(k.keyw.clone());
        }
        Some(nested)
    }
}

impl MapKeyWrite {
    /// A key's winning write.
    pub fn new(
        key: String,
        id: EventId,
        lww_key: u64,
        kind: MapKeyKind,
        restores: Option<EventId>,
    ) -> MapKeyWrite {
        MapKeyWrite {
            key,
            id,
            lww_key,
            kind,
            restores,
        }
    }
}

impl NestedMap {
    /// A nested root.
    pub fn new(id: EventId, key: String, keys: Vec<MapKeyWrite>) -> NestedMap {
        NestedMap { id, key, keys }
    }
}

impl CutParts {
    /// Section `0x04`.
    pub fn new(parts: u64, part_bytes: u64, starts: Vec<PartStart>) -> CutParts {
        CutParts {
            parts,
            part_bytes,
            starts,
        }
    }
}

impl PartStart {
    /// Where a part begins.
    pub fn new(name: String, entry: u64) -> PartStart {
        PartStart { name, entry }
    }
}

impl StructuredCheckpoint {
    /// Record 1 with structured sections.
    pub fn new(
        text: Checkpoint,
        roots: Vec<RootSection>,
        parts: Option<CutParts>,
    ) -> StructuredCheckpoint {
        StructuredCheckpoint { text, roots, parts }
    }
}

impl CheckpointPart {
    /// A part record's body.
    pub fn new(index: u64, roots: Vec<RootSection>) -> CheckpointPart {
        CheckpointPart { index, roots }
    }
}

// ---------------------------------------------------------------------------------------
// sizes (exact, as the writers below write)

const fn vlen(v: u64) -> usize {
    let mut n = 1usize;
    let mut v = v >> 7;
    while v != 0 {
        n = n.saturating_add(1);
        v >>= 7;
    }
    n
}

const fn ulen(v: usize) -> usize {
    vlen(v as u64)
}

fn id_len(e: &EventId) -> usize {
    vlen(e.agent.get()).saturating_add(vlen(e.seq.get()))
}

const fn lp_len(n: usize) -> usize {
    ulen(n).saturating_add(n)
}

fn value_len(v: &ContentValue) -> usize {
    match v {
        ContentValue::Null => 1,
        ContentValue::Str(s) => lp_len(s.len()).saturating_add(1),
    }
}

fn run_len(r: &SlotRun) -> usize {
    let mut n = id_len(&r.start)
        .saturating_add(vlen(r.len))
        .saturating_add(1);
    if let Some(Placement {
        parent: Some(p), ..
    }) = &r.place
    {
        n = n.saturating_add(id_len(p));
    }
    if let RightOrigin::Elem(e) = &r.right {
        n = n.saturating_add(id_len(e));
    }
    n
}

fn elem_len(e: &ListElem) -> usize {
    let mut n = id_len(&e.id)
        .saturating_add(1)
        .saturating_add(lp_len(e.key.len()))
        .saturating_add(vlen(e.ins_key));
    for w in [&e.pos, &e.val].into_iter().flatten() {
        n = n.saturating_add(id_len(&w.id)).saturating_add(vlen(w.key));
    }
    n
}

fn hist_len(h: &ElemHist) -> usize {
    let op = match &h.op {
        HistOp::Move(m) => id_len(m),
        HistOp::Delete(x) => id_len(&x.id).saturating_add(vlen(x.lamport)),
        HistOp::Undel(x) => {
            let mut n = id_len(&x.id)
                .saturating_add(vlen(x.lamport))
                .saturating_add(ulen(x.cover.len()));
            for c in &x.cover {
                n = n.saturating_add(id_len(c));
            }
            n
        }
        HistOp::Drop(x) => id_len(&x.id).saturating_add(vlen(x.lamport)),
        HistOp::Restore(x) => id_len(&x.write).saturating_add(id_len(&x.restored)),
    };
    id_len(&h.elem).saturating_add(1).saturating_add(op)
}

fn keyw_len(k: &MapKeyWrite) -> (usize, usize) {
    let mut n = lp_len(k.key.len())
        .saturating_add(id_len(&k.id))
        .saturating_add(vlen(k.lww_key))
        .saturating_add(1);
    if let Some(r) = &k.restores {
        n = n.saturating_add(id_len(r));
    }
    let c = match &k.kind {
        MapKeyKind::Value(v) => value_len(v),
        MapKeyKind::Delete => {
            n = n.saturating_add(1);
            0
        }
        MapKeyKind::Nested => 0,
    };
    (n, c)
}

fn nested_len(m: &NestedMap) -> (usize, usize) {
    (id_len(&m.id).saturating_add(lp_len(m.key.len())), 0)
}

fn inner_len(k: &InnerKey) -> (usize, usize) {
    let (n, c) = keyw_len(&k.keyw);
    (id_len(&k.nested).saturating_add(n), c)
}

/// At least what the list or map op `seg` adds to its root's section, whenever that is written: by
/// the sizes above, every ID of its rows at `id` bytes, a run's length at `len` and its lamport at
/// `lamport`. An op writes the rows of the one element or key it names and no other's, and S moving
/// writes none, so the sum over the ops bounds what the sections grow by.
/// - A new slot (an insert, a move): a run ([`run_len`]) and the rest of the run it parts, which
///   has no parent. Where it goes on a run instead, a byte of that run's length at most.
/// - An insert: its element's row. A move or a set: the write that row names when it wins, and a
///   set's value.
/// - A move, a delete, an undel, a drop, and a write that restores one: a `hist` row each.
/// - A map write: its key's row, a nested root's ID before it; a new nested root: its own row too.
///
/// 0 for any other op. A tree's isn't here: its rows change without an op of theirs (S moves, a
/// second writer comes), so whoever sums counts its section otherwise.
#[cfg(feature = "unstable-history-archive")]
pub(crate) fn op_adds(seg: &Segment, id: usize, len: usize, lamport: usize) -> usize {
    let sum = |terms: &[usize]| terms.iter().fold(0usize, |n, t| n.saturating_add(*t));
    let ids = |n: usize| id.saturating_mul(n);
    let slot = sum(&[ids(5), len, len, 2]);
    let hist = sum(&[ids(2), 1]);
    let wins = sum(&[id, lamport]);
    let value = value_of(seg).map_or(0, value_len);
    let (rows, restores) = match seg {
        Segment::ListInsert(x) => {
            let elem = sum(&[id, 1, lp_len(x.key.len()), lamport]);
            (sum(&[slot, elem]), x.restores)
        }
        Segment::ListMove(x) => (sum(&[slot, hist, wins]), x.restores),
        Segment::ListSet(x) => (wins, x.restores),
        Segment::ListElem(x) => {
            // a delete and a drop carry no set, and their row no count of one
            let cover = if x.kind == ElemOpKind::Undel {
                cover_len(&x.cover)
            } else {
                0
            };
            (sum(&[hist, lamport, cover]), x.restores)
        }
        Segment::Map(x) => {
            let key = lp_len(x.key.len());
            // the flags, and a delete's count
            let row = sum(&[key, id, lamport, 1, usize::from(x.value.is_none())]);
            let back = x.restores.map_or(0, |_| id);
            let nested = x.nested.map_or(0, |_| id);
            let root = if x.new_root { sum(&[id, key]) } else { 0 };
            return sum(&[row, back, nested, root, value]);
        }
        _ => return 0,
    };
    let back = restores.map_or(0, |_| sum(&[ids(3), 1]));
    sum(&[rows, value, back])
}

/// The (structure, content) bytes of entry `i` of a section's first (`second == false`) or
/// second list, and whether it is of the second list's tail (a list's `hist`, a map's
/// `inner`). The second list counts a list's elements then their `hist` entries, a map's
/// nested roots then their `inner` entries, as one list: the cut and `start` count them so.
fn entry_len(b: &SectionBody, second: bool, i: usize) -> (usize, usize, bool) {
    match (b, second) {
        (SectionBody::List(l), false) => (l.runs.get(i).map_or(0, run_len), 0, false),
        (SectionBody::List(l), true) => match l.elems.get(i) {
            Some(e) => (elem_len(e), value_len(&e.value), false),
            None => (
                l.hists
                    .get(i.saturating_sub(l.elems.len()))
                    .map_or(0, hist_len),
                0,
                true,
            ),
        },
        (SectionBody::Map(m), false) => {
            let (n, c) = m.keys.get(i).map_or((0, 0), keyw_len);
            (n, c, false)
        }
        (SectionBody::Map(m), true) => match m.nested.get(i) {
            Some(n) => (nested_len(n).0, 0, false),
            None => {
                let (n, c) = m
                    .inner
                    .get(i.saturating_sub(m.nested.len()))
                    .map_or((0, 0), inner_len);
                (n, c, true)
            }
        },
    }
}

/// A section's first list's entries and its second list's (with the tail).
fn counts(b: &SectionBody) -> (usize, usize) {
    match b {
        SectionBody::List(l) => (l.runs.len(), l.elems.len().saturating_add(l.hists.len())),
        SectionBody::Map(m) => (m.keys.len(), m.nested.len().saturating_add(m.inner.len())),
    }
}

/// A piece being filled: its entry counts and byte sums.
#[derive(Clone, Copy, Default)]
struct Fill {
    first: usize,
    first_bytes: usize,
    second: usize,
    tail: usize,
    second_bytes: usize,
    content: usize,
}

impl Fill {
    fn with(mut self, second: bool, (s, c, tail): (usize, usize, bool)) -> Fill {
        if second {
            if tail {
                self.tail = self.tail.saturating_add(1);
            } else {
                self.second = self.second.saturating_add(1);
            }
            self.second_bytes = self.second_bytes.saturating_add(s);
        } else {
            self.first = self.first.saturating_add(1);
            self.first_bytes = self.first_bytes.saturating_add(s);
        }
        self.content = self.content.saturating_add(c);
        self
    }

    /// Entries of the second list (with its tail).
    fn seconds(&self) -> usize {
        self.second.saturating_add(self.tail)
    }

    /// The piece's whole `root_section` bytes under a name of `name` bytes.
    fn bytes(&self, name: usize) -> usize {
        section_len(
            name,
            ulen(self.first)
                .saturating_add(self.first_bytes)
                .saturating_add(ulen(self.second))
                .saturating_add(ulen(self.tail))
                .saturating_add(self.second_bytes),
            self.content,
        )
    }
}

/// A `root_section`'s bytes: a name of `name` bytes, `st` bytes of structure (its counts
/// included) and `content` bytes of values.
const fn section_len(name: usize, st: usize, content: usize) -> usize {
    let body = ulen(st).saturating_add(st).saturating_add(content);
    lp_len(name)
        .saturating_add(1)
        .saturating_add(vlen(SECTION_VERSION))
        .saturating_add(lp_len(body))
}

/// A checkpoint record's total bytes (header to checksum) for a body of `body` bytes, its MAC
/// after the body.
fn record_len(epoch: Epoch, body: usize) -> usize {
    record_len_at(vlen(epoch.get()), body)
}

const fn record_len_at(epoch_len: usize, body: usize) -> usize {
    15usize.saturating_add(epoch_len).saturating_add(lp_len(
        body.saturating_add(crate::codec::CHECKPOINT_MAC_BYTES),
    ))
}

/// The most deletes an undel's covered set may name: `kessel-crdt`'s admission bound,
/// which the entry bound below counts on.
pub const MAX_UNDEL_COVER_IDS: usize = 4096;

// worst-case field sizes for the entry bound: an ID is two JS-safe varints, a JS-safe varint
// is at most 8 bytes
const ID_MAX: usize = 16;
const JS_MAX: usize = 8;

/// The largest single entry of each kind these limits admit, as `(kind, structure bytes,
/// content bytes)`: what one admitted op can make. Every field at its
/// bound: IDs and JS-safe varints at their widest, keys at their longest, a value of
/// `string_bytes_per_op` bytes, an undel's covered set of [`MAX_UNDEL_COVER_IDS`].
pub const fn entry_bounds(limits: &Limits) -> [(&'static str, usize, usize); 6] {
    let value = lp_len(limits.string_bytes_per_op).saturating_add(1);
    // a keyw: key, id, lww_key, flags, restores (a delete's `other_dels` byte: no value then)
    let keyw = lp_len(MAX_MAP_KEY_BYTES)
        .saturating_add(ID_MAX)
        .saturating_add(JS_MAX)
        .saturating_add(1)
        .saturating_add(ID_MAX);
    [
        // id, len, flags, parent, right
        (
            "slot_run",
            ID_MAX
                .saturating_add(JS_MAX)
                .saturating_add(1)
                .saturating_add(2 * ID_MAX),
            0,
        ),
        // id, flags, key, ins_key, pos, val; its value
        (
            "elem",
            ID_MAX
                .saturating_add(1)
                .saturating_add(lp_len(MAX_LIST_KEY_BYTES))
                .saturating_add(JS_MAX)
                .saturating_add(2 * (ID_MAX + JS_MAX)),
            value,
        ),
        // elem, tag, undel id, lamport, cover
        (
            "hist",
            ID_MAX
                .saturating_add(1)
                .saturating_add(ID_MAX)
                .saturating_add(JS_MAX)
                .saturating_add(ulen(MAX_UNDEL_COVER_IDS))
                .saturating_add(MAX_UNDEL_COVER_IDS * ID_MAX),
            0,
        ),
        ("keyw", keyw, value),
        (
            "nested",
            ID_MAX.saturating_add(lp_len(MAX_MAP_KEY_BYTES)),
            0,
        ),
        ("inner", ID_MAX.saturating_add(keyw), value),
    ]
}

/// The least part (header to checksum) that holds the largest single entry these limits admit
/// ([`entry_bounds`]): alone in a part, under a root name of `root_name_bytes`, at the widest
/// part index and epoch. A store whose part size is below it could admit an entry no part
/// holds; `kessel-crdt` refuses such limits at construction (`MPCE-E987`). At or above it every
/// admitted document's checkpoint lays out.
pub const fn checkpoint_entry_part_bytes(limits: &Limits) -> usize {
    let [a, b, c, d, e, f] = entry_bounds(limits);
    let n = limits.root_name_bytes;
    let most = max(
        max(
            max(piece_len(n, a), piece_len(n, b)),
            max(piece_len(n, c), piece_len(n, d)),
        ),
        max(piece_len(n, e), piece_len(n, f)),
    );
    // a part: its index (JS-safe), then the piece; the epoch at its widest varint
    record_len_at(10, JS_MAX.saturating_add(most))
}

/// One entry alone in its piece: its own list's count 1, the other two counts 0.
const fn piece_len(name: usize, (_, st, content): (&'static str, usize, usize)) -> usize {
    section_len(name, 3usize.saturating_add(st), content)
}

const fn max(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

/// The bytes of the text checkpoint body, its graph section at version `v`.
pub(crate) fn base_len(c: &Checkpoint, v: GraphVersion) -> usize {
    let mut w = Writer::default();
    write_checkpoint_at(&mut w, c, v);
    w.out.len()
}

/// The layout a writer cuts `roots` (full sections, in name order) at, after record 1's text
/// checkpoint `text`, in records of epoch `epoch`: `part_bytes = None` puts everything in
/// record 1; `Some(p)` fills each record to at most `p` bytes (record 1 reserving
/// [`PARTS_RESERVE`] for section `0x04`), greedily in section order, cutting a section that
/// doesn't fit at entry boundaries, a new piece starting a new part only when the current
/// record can't take one more entry (a nested root is one entry). A record 1 whose text part
/// alone is over `p` takes no structured entry. `E171` when one entry (or an empty section)
/// doesn't fit an empty part.
pub fn cut_layout(
    text: &Checkpoint,
    roots: &[RootSection],
    epoch: Epoch,
    part_bytes: Option<usize>,
) -> Result<CutLayout, DecodeRefusal> {
    cut_layout_at(text, roots, epoch, part_bytes, text.graph_version)
}

/// [`cut_layout`] for a record 1 whose graph section is at version `v` (its text part's bytes).
pub(crate) fn cut_layout_at(
    text: &Checkpoint,
    roots: &[RootSection],
    epoch: Epoch,
    part_bytes: Option<usize>,
    v: GraphVersion,
) -> Result<CutLayout, DecodeRefusal> {
    let base = base_len(text, v);
    // section 0x04's size depends on the cut it describes: count PARTS_RESERVE first, then its
    // real size, until it stops growing (it only grows, and record 1 can always take nothing)
    let mut reserve = PARTS_RESERVE;
    for _ in 0..64 {
        let layout = cut_with(base, roots, epoch, part_bytes, reserve)?;
        let real = parts_len(roots, &layout);
        if real <= reserve {
            return Ok(layout);
        }
        reserve = real;
    }
    Err(DecodeRefusal::FrameTooLarge)
}

/// The bytes section `0x04` takes for `layout` (0 for one record).
fn parts_len(roots: &[RootSection], layout: &CutLayout) -> usize {
    let n = layout.records.len();
    if n < 2 {
        return 0;
    }
    let mut inner = vlen(n as u64).saturating_add(vlen(layout.part_bytes.unwrap_or(0)));
    for s in starts_of(roots, layout) {
        inner = inner
            .saturating_add(lp_len(s.name.len()))
            .saturating_add(vlen(s.entry));
    }
    lp_len(inner).saturating_add(1)
}

/// Where each record after the first begins under `layout`.
fn starts_of(roots: &[RootSection], layout: &CutLayout) -> Vec<PartStart> {
    let mut taken: Vec<u64> = vec![0; roots.len()];
    let mut out = Vec::with_capacity(layout.records.len().saturating_sub(1));
    for (ri, rec) in layout.records.iter().enumerate() {
        for (k, p) in rec.iter().enumerate() {
            if ri > 0 && k == 0 {
                let name = roots
                    .get(p.section)
                    .map(|s| s.name.clone())
                    .unwrap_or_default();
                out.push(PartStart {
                    name,
                    entry: taken.get(p.section).copied().unwrap_or(0),
                });
            }
            if let Some(t) = taken.get_mut(p.section) {
                *t = t
                    .saturating_add(p.first as u64)
                    .saturating_add(p.second as u64);
            }
        }
    }
    out
}

fn cut_with(
    base: usize,
    roots: &[RootSection],
    epoch: Epoch,
    part_bytes: Option<usize>,
    reserve: usize,
) -> Result<CutLayout, DecodeRefusal> {
    let mut records: Vec<Vec<PieceSpan>> = vec![Vec::new()];
    // the closed pieces' bytes in the current record
    let mut closed = 0usize;
    let fits = |records: &Vec<Vec<PieceSpan>>, roots_bytes: usize| -> bool {
        let Some(cap) = part_bytes else { return true };
        let body = if records.len() == 1 {
            let sec = if roots_bytes > 0 {
                lp_len(roots_bytes).saturating_add(1)
            } else {
                0
            };
            base.saturating_add(sec).saturating_add(reserve)
        } else {
            vlen(records.len().saturating_sub(1) as u64).saturating_add(roots_bytes)
        };
        record_len(epoch, body) <= cap
    };
    for (si, sec) in roots.iter().enumerate() {
        let name = sec.name.len();
        let (na, nb) = counts(&sec.body);
        let mut fill = Fill::default();
        if na == 0 && nb == 0 {
            // an empty section is one entry
            if !fits(&records, closed.saturating_add(fill.bytes(name))) {
                records.push(Vec::new());
                closed = 0;
                if !fits(&records, fill.bytes(name)) {
                    return Err(DecodeRefusal::FrameTooLarge);
                }
            }
            closed = closed.saturating_add(fill.bytes(name));
            if let Some(r) = records.last_mut() {
                r.push(PieceSpan {
                    section: si,
                    first: 0,
                    second: 0,
                });
            }
            continue;
        }
        let entries = (0..na)
            .map(|i| (false, i))
            .chain((0..nb).map(|i| (true, i)));
        for (second, i) in entries {
            let next = fill.with(second, entry_len(&sec.body, second, i));
            if fits(&records, closed.saturating_add(next.bytes(name))) {
                fill = next;
                continue;
            }
            // close this piece (if it has entries) and start a new part
            if fill.first > 0 || fill.seconds() > 0 {
                if let Some(r) = records.last_mut() {
                    r.push(PieceSpan {
                        section: si,
                        first: fill.first,
                        second: fill.seconds(),
                    });
                }
            }
            records.push(Vec::new());
            closed = 0;
            fill = Fill::default().with(second, entry_len(&sec.body, second, i));
            if !fits(&records, fill.bytes(name)) {
                return Err(DecodeRefusal::FrameTooLarge);
            }
        }
        closed = closed.saturating_add(fill.bytes(name));
        if let Some(r) = records.last_mut() {
            r.push(PieceSpan {
                section: si,
                first: fill.first,
                second: fill.seconds(),
            });
        }
    }
    let part_bytes = if records.len() > 1 {
        part_bytes.map(|p| p as u64)
    } else {
        None
    };
    Ok(CutLayout {
        records,
        part_bytes,
    })
}

/// A piece of `b`: entries `[a0, a0 + a)` of its first list and `[b0, b0 + bn)` of its second
/// (with its tail: a list's elements then `hist` entries, a map's nested roots then `inner`).
fn take_piece(b: &mut SectionBody, a: usize, bn: usize) -> SectionBody {
    match b {
        SectionBody::List(l) => {
            let runs: Vec<SlotRun> = l.runs.drain(..a.min(l.runs.len())).collect();
            let ne = bn.min(l.elems.len());
            let elems: Vec<ListElem> = l.elems.drain(..ne).collect();
            let hists: Vec<ElemHist> = l
                .hists
                .drain(..bn.saturating_sub(ne).min(l.hists.len()))
                .collect();
            SectionBody::List(ListSection { runs, elems, hists })
        }
        SectionBody::Map(m) => {
            let keys: Vec<MapKeyWrite> = m.keys.drain(..a.min(m.keys.len())).collect();
            let nn = bn.min(m.nested.len());
            let nested: Vec<NestedMap> = m.nested.drain(..nn).collect();
            let inner: Vec<InnerKey> = m
                .inner
                .drain(..bn.saturating_sub(nn).min(m.inner.len()))
                .collect();
            SectionBody::Map(MapSection {
                keys,
                nested,
                inner,
            })
        }
    }
}

/// The record bodies of a cut: record 1 (a text checkpoint's body when `roots` is empty), then
/// its parts, the sections cut as `layout` says (from [`cut_layout`] on the same input).
pub fn cut_records(
    text: Checkpoint,
    roots: Vec<RootSection>,
    layout: &CutLayout,
) -> Result<Vec<crate::codec::RecordBody>, DecodeRefusal> {
    let mut roots = roots;
    let n = layout.records.len();
    let mut out: Vec<crate::codec::RecordBody> = Vec::with_capacity(n);
    let mut text = Some(text);
    for (ri, rec) in layout.records.iter().enumerate() {
        let mut secs: Vec<RootSection> = Vec::with_capacity(rec.len());
        for p in rec {
            let s = roots
                .get_mut(p.section)
                .ok_or(DecodeRefusal::NonCanonical { at: 0 })?;
            secs.push(RootSection {
                name: s.name.clone(),
                body: take_piece(&mut s.body, p.first, p.second),
            });
        }
        if ri == 0 {
            let text = text.take().ok_or(DecodeRefusal::NonCanonical { at: 0 })?;
            let parts = match layout.part_bytes {
                Some(pb) if n > 1 => Some(CutParts {
                    parts: n as u64,
                    part_bytes: pb,
                    starts: starts_of(&roots, layout),
                }),
                _ => None,
            };
            if secs.is_empty() && parts.is_none() {
                out.push(crate::codec::RecordBody::Checkpoint(text));
            } else {
                out.push(crate::codec::RecordBody::StructuredCheckpoint(
                    StructuredCheckpoint {
                        text,
                        roots: secs,
                        parts,
                    },
                ));
            }
        } else {
            out.push(crate::codec::RecordBody::CheckpointPart(CheckpointPart {
                index: ri as u64,
                roots: secs,
            }));
        }
    }
    // every entry went somewhere
    if roots.iter().any(|s| counts(&s.body) != (0, 0)) {
        return Err(DecodeRefusal::NonCanonical { at: 0 });
    }
    Ok(out)
}

fn append(into: &mut SectionBody, from: SectionBody) -> bool {
    match (into, from) {
        (SectionBody::List(a), SectionBody::List(b)) => {
            // runs come before elements, elements before `hist` entries: a piece with an earlier
            // list's entries after one with a later list's is not a cut
            if (!a.elems.is_empty() || !a.hists.is_empty()) && !b.runs.is_empty()
                || !a.hists.is_empty() && !b.elems.is_empty()
            {
                return false;
            }
            a.runs.extend(b.runs);
            a.elems.extend(b.elems);
            a.hists.extend(b.hists);
            true
        }
        (SectionBody::Map(a), SectionBody::Map(b)) => {
            if (!a.nested.is_empty() || !a.inner.is_empty()) && !b.keys.is_empty()
                || !a.inner.is_empty() && !b.nested.is_empty()
            {
                return false;
            }
            a.keys.extend(b.keys);
            a.nested.extend(b.nested);
            a.inner.extend(b.inner);
            true
        }
        _ => false,
    }
}

/// Join a checkpoint's records (record 1, then its parts in order, as decoded) into its text
/// checkpoint, its full sections (the pieces of each root concatenated, in name order) and
/// the layout they came in. `None` when they aren't one cut: a part out of order or more parts
/// than section `0x04` says, a piece continuing another root's section or another kind, a
/// list piece with runs after elements (or a map's keys after nested roots), names out of
/// order across records. Whether the layout is the writer's is the caller's check
/// ([`cut_layout`] on what it rebuilt).
pub fn join_cut(
    first: crate::codec::RecordBody,
    parts: Vec<CheckpointPart>,
) -> Option<(Checkpoint, Vec<RootSection>, CutLayout)> {
    let (text, first_roots, cut) = match first {
        crate::codec::RecordBody::Checkpoint(c) => (c, Vec::new(), None),
        crate::codec::RecordBody::StructuredCheckpoint(s) => (s.text, s.roots, s.parts),
        _ => return None,
    };
    let want = cut.as_ref().map_or(1, |c| c.parts);
    if want != (parts.len() as u64).saturating_add(1) {
        return None;
    }
    let starts = cut.as_ref().map(|c| c.starts.clone()).unwrap_or_default();
    if starts.len() != parts.len() || starts.windows(2).any(|w| matches!(w, [a, b] if a >= b)) {
        return None;
    }
    let mut out: Vec<RootSection> = Vec::new();
    // entries of each joined section so far
    let mut taken: Vec<u64> = Vec::new();
    let mut layout = CutLayout {
        records: Vec::new(),
        part_bytes: cut.as_ref().map(|c| c.part_bytes),
    };
    let records =
        std::iter::once((0u64, first_roots)).chain(parts.into_iter().map(|p| (p.index, p.roots)));
    for (want_index, (index, roots)) in records.enumerate() {
        if index != want_index as u64 {
            return None;
        }
        let mut spans = Vec::with_capacity(roots.len());
        for (k, sec) in roots.into_iter().enumerate() {
            let (a, b) = counts(&sec.body);
            let n = (a as u64).saturating_add(b as u64);
            // only a record's first piece may continue the section before it
            let continues = k == 0 && out.last().is_some_and(|l| l.name == sec.name);
            // a part's start is where it really begins
            if want_index > 0 && k == 0 {
                let at = if continues {
                    taken.last().copied().unwrap_or(0)
                } else {
                    0
                };
                let s = starts.get(want_index.saturating_sub(1))?;
                if s.name != sec.name || s.entry != at {
                    return None;
                }
            }
            // no empty piece, but a whole empty section
            if n == 0 && continues {
                return None;
            }
            if continues {
                let last = out.last_mut()?;
                if last.body.kind() != sec.body.kind() || !append(&mut last.body, sec.body) {
                    return None;
                }
            } else {
                if out.last().is_some_and(|l| l.name >= sec.name) {
                    return None;
                }
                out.push(sec);
                taken.push(0);
            }
            if let Some(t) = taken.last_mut() {
                *t = t.saturating_add(n);
            }
            spans.push(PieceSpan {
                section: out.len().saturating_sub(1),
                first: a,
                second: b,
            });
        }
        layout.records.push(spans);
    }
    // an empty piece is a whole empty section only: a section cut into pieces has entries in
    // every one, so its first piece isn't empty either
    for si in 0..out.len() {
        let pieces: Vec<&PieceSpan> = layout
            .records
            .iter()
            .flatten()
            .filter(|p| p.section == si)
            .collect();
        if pieces.len() > 1 && pieces.iter().any(|p| p.first == 0 && p.second == 0) {
            return None;
        }
    }
    Some((text, out, layout))
}

// ---------------------------------------------------------------------------------------
// decoding

fn read_run(r: &mut Reader<'_>) -> Result<SlotRun, DecodeRefusal> {
    let start = event_id(r)?;
    let lat = r.offset();
    let len = r.js_nonzero()?;
    js_run(start.seq.get(), len, lat)?;
    let fat = r.offset();
    let flags = r.u8()?;
    if flags & !R_ALL != 0 {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    let parent = if flags & R_PARENT_ELEM != 0 {
        Some(event_id(r)?)
    } else {
        None
    };
    let right = if flags & R_RIGHT_ELEM != 0 {
        RightOrigin::Elem(event_id(r)?)
    } else {
        RightOrigin::End
    };
    let side = if flags & R_SIDE_LEFT != 0 {
        Side::Left
    } else {
        Side::Right
    };
    let place = if flags & R_EXPLICIT != 0 {
        // a left child of the tree root
        if side == Side::Left && parent.is_none() {
            return Err(DecodeRefusal::NonCanonical { at: fat });
        }
        Some(Placement { parent, side })
    } else {
        if parent.is_some() || side == Side::Left || start.seq.get() == 0 {
            return Err(DecodeRefusal::NonCanonical { at: fat });
        }
        None
    };
    Ok(SlotRun {
        start,
        len,
        place,
        right,
    })
}

fn ascending(prev: Option<&EventId>, id: &EventId, at: usize) -> Result<(), DecodeRefusal> {
    if prev.is_some_and(|p| p >= id) {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    Ok(())
}

fn read_ids(r: &mut Reader<'_>, budget: &mut Budget) -> Result<Vec<EventId>, DecodeRefusal> {
    let n = r.count(MIN_ID, u64::MAX, "bytes_remaining")?;
    let mut v: Vec<EventId> = budget.vec(n)?;
    for _ in 0..n {
        let at = r.offset();
        let id = event_id(r)?;
        ascending(v.last(), &id, at)?;
        v.push(id);
    }
    Ok(v)
}

fn read_elem(r: &mut Reader<'_>, budget: &mut Budget) -> Result<ListElem, DecodeRefusal> {
    let id = event_id(r)?;
    let fat = r.offset();
    let flags = r.u8()?;
    if flags & !(E_POS_MOVE | E_VAL_SET) != 0 {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    let key = r.string(MAX_LIST_KEY_BYTES, "list_key_bytes", budget)?;
    let ins_key = r.js()?;
    let lww = |r: &mut Reader<'_>, on: bool| -> Result<Option<LwwWrite>, DecodeRefusal> {
        if !on {
            return Ok(None);
        }
        let id = event_id(r)?;
        let key = r.js()?;
        Ok(Some(LwwWrite { id, key }))
    };
    let pos = lww(r, flags & E_POS_MOVE != 0)?;
    let val = lww(r, flags & E_VAL_SET != 0)?;
    Ok(ListElem::new_with(id, key, ins_key, pos, val))
}

/// One `hist` entry: `elem id | tag u8 | op`.
fn read_hist(r: &mut Reader<'_>, budget: &mut Budget) -> Result<ElemHist, DecodeRefusal> {
    let elem = event_id(r)?;
    let tat = r.offset();
    let tag = r.u8()?;
    let op = match tag {
        H_MOVE => HistOp::Move(event_id(r)?),
        H_DELETE | H_UNDEL => {
            let id = event_id(r)?;
            let lamport = r.js()?;
            if tag == H_DELETE {
                HistOp::Delete(ExistenceWrite {
                    id,
                    lamport,
                    cover: Vec::new(),
                })
            } else {
                HistOp::Undel(ExistenceWrite {
                    id,
                    lamport,
                    cover: read_ids(r, budget)?,
                })
            }
        }
        H_DROP => {
            let id = event_id(r)?;
            let lamport = r.js()?;
            HistOp::Drop(DropWrite { id, lamport })
        }
        H_RESTORE => {
            let write = event_id(r)?;
            let restored = event_id(r)?;
            HistOp::Restore(RestoreEntry { write, restored })
        }
        _ => return Err(DecodeRefusal::UnknownField { at: tat }),
    };
    Ok(ElemHist { elem, op })
}

fn read_keyws(r: &mut Reader<'_>, budget: &mut Budget) -> Result<Vec<MapKeyWrite>, DecodeRefusal> {
    let n = r.count(MIN_KEYW, u64::MAX, "bytes_remaining")?;
    let mut v: Vec<MapKeyWrite> = budget.vec(n)?;
    for _ in 0..n {
        let kat = r.offset();
        let k = read_keyw(r, false, budget)?;
        if v.last()
            .is_some_and(|p| p.key.as_bytes() >= k.key.as_bytes())
        {
            return Err(DecodeRefusal::NonCanonical { at: kat });
        }
        v.push(k);
    }
    Ok(v)
}

/// One `keyw` (`inner`: a nested root's, where kind 2 is refused).
fn read_keyw(
    r: &mut Reader<'_>,
    inner: bool,
    budget: &mut Budget,
) -> Result<MapKeyWrite, DecodeRefusal> {
    let key = r.string_or_empty(MAX_MAP_KEY_BYTES, "map_key_bytes", budget)?;
    let id = event_id(r)?;
    let lww_key = r.js()?;
    let fat = r.offset();
    let flags = r.u8()?;
    if flags & !(K_KIND | K_RESTORES) != 0 {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    let kind = match flags & K_KIND {
        K_DELETE => MapKeyKind::Delete,
        K_VALUE => MapKeyKind::Value(ContentValue::Null),
        K_NESTED if !inner => MapKeyKind::Nested,
        _ => return Err(DecodeRefusal::UnknownField { at: fat }),
    };
    let restores = if flags & K_RESTORES != 0 {
        Some(event_id(r)?)
    } else {
        None
    };
    if matches!(kind, MapKeyKind::Delete) {
        let cat = r.offset();
        if r.varint()? != 0 {
            return Err(DecodeRefusal::UnknownField { at: cat });
        }
    }
    Ok(MapKeyWrite {
        key,
        id,
        lww_key,
        kind,
        restores,
    })
}

fn fill_values<'a>(
    keys: impl Iterator<Item = &'a mut MapKeyWrite>,
    ct: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<(), DecodeRefusal> {
    for k in keys {
        if let MapKeyKind::Value(v) = &mut k.kind {
            *v = read_value(ct, limits, budget)?;
        }
    }
    Ok(())
}

/// One `root_section` (a whole section or a piece).
fn read_section(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<RootSection, DecodeRefusal> {
    let name = r.string(limits.root_name_bytes, "root_name_bytes", budget)?;
    let kat = r.offset();
    let kind = r.u8()?;
    if kind != SECTION_LIST && kind != SECTION_MAP {
        // text in this frame, and every other kind: never skipped
        return Err(DecodeRefusal::UnknownField { at: kat });
    }
    let vat = r.offset();
    if r.varint()? != SECTION_VERSION {
        return Err(DecodeRefusal::UnknownField { at: vat });
    }
    let n = r.varint()?;
    let n = usize::try_from(n).map_err(|_| DecodeRefusal::Truncated { at: vat })?;
    let mut body = r.sub(n, true)?;
    let sat = body.offset();
    let sl = body.varint()?;
    let sl = usize::try_from(sl).map_err(|_| DecodeRefusal::Truncated { at: sat })?;
    let mut st = body.sub(sl, true)?;
    let mut ct = body;
    let out = if kind == SECTION_LIST {
        let nr = st.count(MIN_RUN, u64::MAX, "bytes_remaining")?;
        let mut runs: Vec<SlotRun> = budget.vec(nr)?;
        for _ in 0..nr {
            runs.push(read_run(&mut st)?);
        }
        let ne = st.count(MIN_ELEM, u64::MAX, "bytes_remaining")?;
        let mut elems: Vec<ListElem> = budget.vec(ne)?;
        for _ in 0..ne {
            let at = st.offset();
            let e = read_elem(&mut st, budget)?;
            ascending(elems.last().map(|x| &x.id), &e.id, at)?;
            elems.push(e);
        }
        let nh = st.count(MIN_HIST, u64::MAX, "bytes_remaining")?;
        let mut hists: Vec<ElemHist> = budget.vec(nh)?;
        for _ in 0..nh {
            let at = st.offset();
            let h = read_hist(&mut st, budget)?;
            if hists.last().is_some_and(|p| p.order() >= h.order()) {
                return Err(DecodeRefusal::NonCanonical { at });
            }
            hists.push(h);
        }
        st.finish()?;
        for e in &mut elems {
            e.value = read_value(&mut ct, limits, budget)?;
        }
        SectionBody::List(ListSection { runs, elems, hists })
    } else {
        let mut keys = read_keyws(&mut st, budget)?;
        let nn = st.count(MIN_NESTED, u64::MAX, "bytes_remaining")?;
        let mut nested: Vec<NestedMap> = budget.vec(nn)?;
        for _ in 0..nn {
            let at = st.offset();
            let id = event_id(&mut st)?;
            ascending(nested.last().map(|x| &x.id), &id, at)?;
            let key = st.string_or_empty(MAX_MAP_KEY_BYTES, "map_key_bytes", budget)?;
            nested.push(NestedMap {
                id,
                key,
                keys: Vec::new(),
            });
        }
        let ni = st.count(MIN_INNER, u64::MAX, "bytes_remaining")?;
        let mut inner: Vec<InnerKey> = budget.vec(ni)?;
        for _ in 0..ni {
            let at = st.offset();
            let id = event_id(&mut st)?;
            let keyw = read_keyw(&mut st, true, budget)?;
            if inner
                .last()
                .is_some_and(|p| (&p.nested, p.keyw.key.as_bytes()) >= (&id, keyw.key.as_bytes()))
            {
                return Err(DecodeRefusal::NonCanonical { at });
            }
            inner.push(InnerKey { nested: id, keyw });
        }
        st.finish()?;
        fill_values(keys.iter_mut(), &mut ct, limits, budget)?;
        fill_values(
            inner.iter_mut().map(|k| &mut k.keyw),
            &mut ct,
            limits,
            budget,
        )?;
        SectionBody::Map(MapSection {
            keys,
            nested,
            inner,
        })
    };
    ct.finish()?;
    Ok(RootSection { name, body: out })
}

/// Root sections until `r` is empty: at least one, names strictly ascending.
///
/// Their list doubles from four, each new capacity charged in full before it is reserved, but
/// never past one section for each `MIN_SECTION` (8) bytes of `r`, plus one. So it charges at most
/// two sections for each section it holds and one for each `MIN_SECTION` bytes of them all: the
/// floor of `alloc_per_input_byte` counts on that (`limits.rs`, `parts`: `SECTION_SHARE`).
pub(crate) fn read_sections(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Vec<RootSection>, DecodeRefusal> {
    let at = r.offset();
    if r.remaining() == 0 {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    let cap_max = r
        .remaining()
        .checked_div(MIN_SECTION)
        .unwrap_or(0)
        .saturating_add(1);
    let mut out: Vec<RootSection> = Vec::new();
    while r.remaining() > 0 {
        if out.len() == out.capacity() {
            // grow geometrically, the new capacity charged in full first
            let cap = out.capacity().saturating_mul(2).max(4).min(cap_max);
            if cap <= out.len() {
                return Err(DecodeRefusal::Amplification);
            }
            budget.charge(
                cap.checked_mul(std::mem::size_of::<RootSection>())
                    .ok_or(DecodeRefusal::Amplification)?,
            )?;
            out.reserve_exact(cap.saturating_sub(out.len()));
        }
        let nat = r.offset();
        let s = read_section(r, limits, budget)?;
        if out.last().is_some_and(|p| p.name >= s.name) {
            return Err(DecodeRefusal::NonCanonical { at: nat });
        }
        out.push(s);
    }
    Ok(out)
}

/// Record 1's optional sections after the text checkpoint's two: its root sections and its parts.
type AfterText = (Vec<RootSection>, Option<CutParts>);

/// Record 1's optional sections after the text checkpoint's two: `None` when there are none (a text
/// checkpoint).
pub(crate) fn read_after_text(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Option<AfterText>, DecodeRefusal> {
    if r.remaining() == 0 {
        return Ok(None);
    }
    let mut roots = Vec::new();
    let mut parts = None;
    // 0: either section may come; 1: section 0x04 only; 2: none (the roots' tag 0x10 comes before
    // 0x04, so the order is the state's, not the tags')
    let mut next = 0u8;
    while r.remaining() > 0 {
        let at = r.offset();
        let t = r.u8()?;
        if t == SEC_ROOTS && next == 0 {
            let n = r.varint()?;
            let n = usize::try_from(n).map_err(|_| DecodeRefusal::CountOverBound {
                bound: "bytes_remaining",
            })?;
            let mut s = r.sub(n, false)?;
            roots = read_sections(&mut s, limits, budget)?;
            next = 1;
        } else if t == SEC_PARTS && next <= 1 {
            let n = r.varint()?;
            let n = usize::try_from(n).map_err(|_| DecodeRefusal::CountOverBound {
                bound: "bytes_remaining",
            })?;
            let mut s = r.sub(n, false)?;
            let pat = s.offset();
            let p = s.js_nonzero()?;
            if p < 2 {
                // one record has no section 0x04
                return Err(DecodeRefusal::NonCanonical { at: pat });
            }
            let part_bytes = s.js_nonzero()?;
            // the starts, to the section's end: their number is the bytes', never `parts`'
            // (which only `join_cut` compares, with the order: a typed load check, E563)
            let cap_max = s
                .remaining()
                .checked_div(MIN_START)
                .unwrap_or(0)
                .saturating_add(1);
            let mut starts: Vec<PartStart> = Vec::new();
            while s.remaining() > 0 {
                if starts.len() == starts.capacity() {
                    let cap = starts.capacity().saturating_mul(2).max(4).min(cap_max);
                    if cap <= starts.len() {
                        return Err(DecodeRefusal::Amplification);
                    }
                    budget.charge(
                        cap.checked_mul(std::mem::size_of::<PartStart>())
                            .ok_or(DecodeRefusal::Amplification)?,
                    )?;
                    starts.reserve_exact(cap.saturating_sub(starts.len()));
                }
                let name = s.string(limits.root_name_bytes, "root_name_bytes", budget)?;
                let entry = s.js()?;
                starts.push(PartStart { name, entry });
            }
            parts = Some(CutParts {
                parts: p,
                part_bytes,
                starts,
            });
            next = 2;
        } else if t == SEC_ROOTS || t == SEC_PARTS || t <= 0x02 {
            // a section again or out of order, or one of a text checkpoint body's own tags
            return Err(DecodeRefusal::NonCanonical { at });
        } else {
            // any other tag, bit 0's retired 0x03 included
            return Err(DecodeRefusal::UnknownField { at });
        }
    }
    Ok(Some((roots, parts)))
}

/// A `checkpoint_part` record's body.
pub(crate) fn read_part(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<CheckpointPart, DecodeRefusal> {
    let index = r.js_nonzero()?;
    let roots = read_sections(r, limits, budget)?;
    Ok(CheckpointPart { index, roots })
}

// ---------------------------------------------------------------------------------------
// encoding

fn write_run(w: &mut Writer, r: &SlotRun) {
    write_id(w, &r.start);
    w.varint(r.len);
    let mut flags = 0u8;
    let mut parent = None;
    if let Some(p) = r.place {
        flags |= R_EXPLICIT;
        if p.side == Side::Left {
            flags |= R_SIDE_LEFT;
        }
        if let Some(e) = p.parent {
            flags |= R_PARENT_ELEM;
            parent = Some(e);
        }
    }
    if let RightOrigin::Elem(_) = r.right {
        flags |= R_RIGHT_ELEM;
    }
    w.u8(flags);
    if let Some(e) = parent {
        write_id(w, &e);
    }
    if let RightOrigin::Elem(e) = r.right {
        write_id(w, &e);
    }
}

fn write_elem(w: &mut Writer, e: &ListElem) {
    write_id(w, &e.id);
    let mut flags = 0u8;
    if e.pos.is_some() {
        flags |= E_POS_MOVE;
    }
    if e.val.is_some() {
        flags |= E_VAL_SET;
    }
    w.u8(flags);
    w.lp(e.key.as_bytes());
    w.varint(e.ins_key);
    for x in [&e.pos, &e.val].into_iter().flatten() {
        write_id(w, &x.id);
        w.varint(x.key);
    }
}

fn write_hist(w: &mut Writer, h: &ElemHist) {
    write_id(w, &h.elem);
    w.u8(h.op.tag());
    match &h.op {
        HistOp::Move(m) => write_id(w, m),
        HistOp::Delete(x) => {
            write_id(w, &x.id);
            let lamport = x.lamport;
            w.varint(lamport);
        }
        HistOp::Undel(x) => {
            write_id(w, &x.id);
            let (lamport, cover) = (x.lamport, &x.cover[..]);
            w.varint(lamport);
            w.varint(cover.len() as u64);
            for c in cover {
                write_id(w, c);
            }
        }
        HistOp::Drop(x) => {
            write_id(w, &x.id);
            w.varint(x.lamport);
        }
        HistOp::Restore(x) => {
            write_id(w, &x.write);
            write_id(w, &x.restored);
        }
    }
}

fn write_keyws(w: &mut Writer, c: &mut Writer, keys: &[MapKeyWrite]) {
    w.varint(keys.len() as u64);
    for k in keys {
        write_keyw(w, c, k);
    }
}

fn write_keyw(w: &mut Writer, c: &mut Writer, k: &MapKeyWrite) {
    w.lp(k.key.as_bytes());
    write_id(w, &k.id);
    let lww_key = k.lww_key;
    w.varint(lww_key);
    let mut flags = match &k.kind {
        MapKeyKind::Delete => K_DELETE,
        MapKeyKind::Value(v) => {
            write_value(c, v);
            K_VALUE
        }
        MapKeyKind::Nested => K_NESTED,
    };
    if k.restores.is_some() {
        flags |= K_RESTORES;
    }
    w.u8(flags);
    if let Some(r) = &k.restores {
        write_id(w, r);
    }
    if matches!(k.kind, MapKeyKind::Delete) {
        w.varint(0);
    }
}

/// One `root_section`.
fn write_section(w: &mut Writer, s: &RootSection) {
    let mut st = Writer::default();
    let mut ct = Writer::default();
    match &s.body {
        SectionBody::List(l) => {
            st.varint(l.runs.len() as u64);
            for r in &l.runs {
                write_run(&mut st, r);
            }
            st.varint(l.elems.len() as u64);
            for e in &l.elems {
                write_elem(&mut st, e);
                write_value(&mut ct, &e.value);
            }
            st.varint(l.hists.len() as u64);
            for h in &l.hists {
                write_hist(&mut st, h);
            }
        }
        SectionBody::Map(m) => {
            write_keyws(&mut st, &mut ct, &m.keys);
            st.varint(m.nested.len() as u64);
            for n in &m.nested {
                write_id(&mut st, &n.id);
                st.lp(n.key.as_bytes());
            }
            st.varint(m.inner.len() as u64);
            for k in &m.inner {
                write_id(&mut st, &k.nested);
                write_keyw(&mut st, &mut ct, &k.keyw);
            }
        }
    }
    let mut body = Writer::default();
    body.lp(&st.out);
    body.bytes(&ct.out);
    w.lp(s.name.as_bytes());
    w.u8(s.body.kind());
    w.varint(SECTION_VERSION);
    w.lp(&body.out);
}

fn write_sections(w: &mut Writer, roots: &[RootSection]) {
    for s in roots {
        write_section(w, s);
    }
}

/// Record 1's body with its structured sections, its graph section at version `v`.
pub(crate) fn write_structured_at(w: &mut Writer, c: &StructuredCheckpoint, v: GraphVersion) {
    write_checkpoint_at(w, &c.text, v);
    if !c.roots.is_empty() {
        let mut s = Writer::default();
        write_sections(&mut s, &c.roots);
        w.u8(SEC_ROOTS);
        w.lp(&s.out);
    }
    if let Some(p) = &c.parts {
        let mut s = Writer::default();
        s.varint(p.parts);
        s.varint(p.part_bytes);
        for st in &p.starts {
            s.lp(st.name.as_bytes());
            s.varint(st.entry);
        }
        w.u8(SEC_PARTS);
        w.lp(&s.out);
    }
}

/// A part record's body.
pub(crate) fn write_part(w: &mut Writer, p: &CheckpointPart) {
    w.varint(p.index);
    write_sections(w, &p.roots);
}

/// A checkpoint's records: record 1 (`text` plus the structured roots' sections
/// `roots`, full, in name order) and its parts, cut canonically at
/// `limits.checkpoint_part_bytes` (at most `limits.record_bytes`; stored in record 1 when it
/// takes more than one record), each encoded as [`crate::codec::encode::record`] does (decoded back and compared),
/// its MAC all zero for the store to seal ([`crate::codec::Record::seal_encoded`]).
/// With no sections it is the text checkpoint's one record, byte for byte. `E171` when one
/// entry doesn't fit a part, or a record is over `record_bytes`.
pub fn checkpoint_records(
    text: crate::codec::Checkpoint,
    roots: Vec<RootSection>,
    epoch: crate::codec::id::Epoch,
    limits: &Limits,
) -> Result<Vec<crate::codec::Canonical>, DecodeRefusal> {
    let v = text.graph_version;
    checkpoint_records_sized(text, roots, epoch, limits, v).map_err(|(e, _)| e)
}

/// [`checkpoint_records`], its refusal with the bytes of the record it was about (0 when the
/// refusal came before a record was written): the checkpoint writers name them.
/// Version 1 holds no floor: a non-empty floor is refused `NonCanonical` before
/// anything is written.
pub fn checkpoint_records_sized(
    mut text: crate::codec::Checkpoint,
    roots: Vec<RootSection>,
    epoch: crate::codec::id::Epoch,
    limits: &Limits,
    v: GraphVersion,
) -> Result<Vec<crate::codec::Canonical>, crate::codec::encode::SizedRefusal> {
    if v == GraphVersion::V1 && text.floor != crate::codec::CheckpointFloor::default() {
        return Err((DecodeRefusal::NonCanonical { at: 0 }, 0));
    }
    text.graph_version = v;
    let cap = (!roots.is_empty()).then_some(limits.checkpoint_part_bytes.min(limits.record_bytes));
    let layout = cut_layout_at(&text, &roots, epoch, cap, v).map_err(|e| (e, 0))?;
    let bodies = cut_records(text, roots, &layout).map_err(|e| (e, 0))?;
    let mut out = Vec::with_capacity(bodies.len());
    for b in bodies {
        let rec = crate::codec::Record::new(epoch, b);
        out.push(crate::codec::encode::checkpoint_record_sized(
            rec, limits, v,
        )?);
    }
    Ok(out)
}

/// A record's canonical bytes, as the encoder writes them (without the encoder's decode-back:
/// the caller compares them with bytes the door already decoded).
pub fn record_bytes(r: &crate::codec::Record) -> Vec<u8> {
    crate::codec::record::write_record(r)
}

/// The graph section's version. Its one decider in
/// kessel-crdt: `engine.rs` `Doc::ckpt_version` (the sealing header's `CHECKPOINT_FLOOR` bit); read
/// back from stored bytes by `store/mod.rs` `found_version`.
pub use crate::codec::checkpoint::GraphVersion;

/// The graph section's version stored record `entry` (one record's bytes) carries, read from its
/// tag: `Ok(None)` for a record with no graph section (a part, a log record) or framing that can't
/// be read; an unknown tag is `UnknownField` AT THE TAG (what the door maps to `MPCE-E560`). Its
/// one caller is the engine crate's `store/mod.rs` `found_version` (test rows aside).
pub fn graph_version_of(entry: &[u8]) -> Result<Option<GraphVersion>, DecodeRefusal> {
    crate::codec::checkpoint::graph_version_of(entry)
}

/// A record's canonical bytes with a checkpoint's graph section at version `v` (any other kind:
/// [`record_bytes`]'s). `None` at version 1 for a checkpoint whose floor isn't empty: version 1
/// can't hold it.
pub(crate) fn record_bytes_at(r: &crate::codec::Record, v: GraphVersion) -> Option<Vec<u8>> {
    let floor = r
        .body
        .checkpoint()
        .is_some_and(|c| c.floor != crate::codec::CheckpointFloor::default());
    if v == GraphVersion::V1 && floor {
        return None;
    }
    Some(crate::codec::record::write_record_at(r, v))
}

/// Whether `rec`, written back canonically AT THE GRAPH SECTION'S VERSION `entry` STORES, is
/// `entry` byte for byte (the load's write-back compare of a checkpoint's records: a record a
/// version 1 writer stored is compared with its version 1
/// encoding, never re-encoded as version 2). A record with no graph section compares with
/// [`record_bytes`]; an unknown tag is never equal. Its one caller in kessel-crdt: `engine.rs`
/// `same_bytes` (the load's write-back compare; test rows aside).
pub fn same_record_bytes(rec: &crate::codec::Record, entry: &[u8]) -> bool {
    match graph_version_of(entry) {
        Ok(Some(v)) => record_bytes_at(rec, v).is_some_and(|b| b == entry),
        Ok(None) => record_bytes(rec) == entry,
        Err(_) => false,
    }
}

/// `r` encoded as [`crate::codec::encode::record`] does (written, decoded back and compared), a
/// checkpoint's graph section at version `v`: a purge's rewrite, or a reseal's, of a record at the
/// version it found. Its one caller in kessel-crdt: `store/mod.rs`
/// `Store::seal_at_version`.
pub fn record_at(
    r: &crate::codec::Record,
    limits: &Limits,
    v: GraphVersion,
) -> Result<crate::codec::Canonical, DecodeRefusal> {
    crate::codec::encode::record_at(r, limits, v)
}

/// How many bytes [`record_at`] writes `r` as at version `v` (`None`: the record's own version,
/// as [`crate::codec::encode::record`] writes it), by the same writer, before its decode-back measures
/// them against `record_bytes`: a purge's rewrite of a checkpoint, sized without being sealed.
/// Its one caller in kessel-crdt: `store/purge.rs` (the rewrite past `record_bytes`).
pub fn rewrite_len_at(r: &crate::codec::Record, v: Option<GraphVersion>) -> usize {
    let v = v.unwrap_or_else(|| crate::codec::record::own_graph_version(&r.body));
    crate::codec::record::write_record_at(r, v).len()
}

/// The canonical bytes of one root section (the goldens; tests).
pub fn section_bytes(s: &RootSection) -> Vec<u8> {
    let mut w = Writer::default();
    write_section(&mut w, s);
    w.out
}

/// Decode exactly one root section (the goldens' unit; the same rules as inside a record,
/// under `limits`).
pub fn decode_section(
    input: crate::codec::Untrusted<'_>,
    limits: &Limits,
) -> Result<RootSection, DecodeRefusal> {
    let mut budget = Budget::for_input(input.0.len(), limits);
    let mut r = Reader::new(input.0, 0);
    let s = read_section(&mut r, limits, &mut budget)?;
    r.finish()?;
    Ok(s)
}
