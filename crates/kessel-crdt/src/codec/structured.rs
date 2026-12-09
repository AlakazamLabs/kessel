//! Structured op segments: list and movable-list ops and map
//! ops, one seq each, in the tags `0x10..=0x1F`.
//!
//! Byte layout (structure section; every op is one event, one seq):
//!
//! ```text
//! list_insert = 0x10 | root varint | flags u8 | [lww delta] | [left id] | [right id] | key str(1..=24) | [restores id]
//! list_move   = 0x11 | root varint | elem id | flags u8 | [lww delta] | [left id] | [right id] | [restores id]
//! list_set    = 0x12 | root varint | elem id | flags u8 | [lww delta] | [restores id]
//! list_delete = 0x13 | root varint | elem id | flags u8 | [restores id]
//! list_undel  = 0x14 | root varint | elem id | flags u8 | [restores id]
//! list_drop   = 0x15 | root varint | elem id | flags u8 | [restores id]
//! map_set     = 0x18 | root varint | key str(0..=256) | flags u8 | [lww delta] | [nested id] | [restores id]
//! map_delete  = 0x19 | root varint | key str(0..=256) | flags u8 | [lww delta] | [nested id] | [restores id]
//! map_root = 0x1A | root varint | key str(0..=256) | flags u8 | [lww delta] | [restores id]
//! flags       = 0x01 left is an element | 0x02 right is an element | 0x04 side Left
//!             | 0x08 restores present | 0x10 anchored (a move made "after element e": e is
//!               the left origin's element) | 0x20 nested (map_set and
//!               map_delete only: the write is inside the nested root `nested id`)
//!             | 0x40 LWW key below the event's lamport (register writes only: list insert,
//!               move, set, and every map write): `lww delta` follows
//! lww delta   = varint ≥ 1; the write's LWW key is the event's lamport − delta
//! ```
//!
//! **The LWW key.** Registers order writes by `(key, agent, seq)`. A write made inline
//! has key = its own event's lamport and sets no flag, so its bytes carry no delta.
//! A flagged delta of 0 is
//! `E163` (inline is unflagged), and so is a delta past the event's lamport (the body decoder,
//! which knows the lamport).
//!
//! Only `list_insert` and `list_move` carry placement bits (and only `list_move` the anchored
//! bit); any other bit set is `E165`, as is `Left` without a right element. The content section
//! carries one value per `list_insert`, `list_set` and `map_set`, in structure order:
//!
//! ```text
//! value = 0x00 (null) | 0x01 len varint | utf-8 bytes (0..=string_bytes_per_op; "" is a value)
//! ```
//!
//! Values live in the content section so that a later purge of structured values rewrites
//! content only and keeps the structure byte for byte. Keys
//! are identities and stay in the structure.
//! Structured segments never merge (one op each).

use crate::codec::body::{event_id, LeftOrigin, RightOrigin, Segment, Side};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::id::EventId;
use crate::codec::{DecodeRefusal, Limits};

pub(crate) const SEG_LIST_INSERT: u8 = 0x10;
pub(crate) const SEG_LIST_MOVE: u8 = 0x11;
pub(crate) const SEG_LIST_SET: u8 = 0x12;
pub(crate) const SEG_LIST_DELETE: u8 = 0x13;
pub(crate) const SEG_LIST_UNDEL: u8 = 0x14;
pub(crate) const SEG_LIST_DROP: u8 = 0x15;
pub(crate) const SEG_MAP_SET: u8 = 0x18;
pub(crate) const SEG_MAP_DELETE: u8 = 0x19;
pub(crate) const SEG_MAP_ROOT: u8 = 0x1A;

const F_LEFT_ELEM: u8 = 0x01;
const F_RIGHT_ELEM: u8 = 0x02;
const F_SIDE_LEFT: u8 = 0x04;
const F_RESTORES: u8 = 0x08;
const F_ANCHORED: u8 = 0x10;
const F_NESTED: u8 = 0x20;
const F_LWW: u8 = 0x40;

const VALUE_NULL: u8 = 0x00;
const VALUE_STR: u8 = 0x01;

/// Longest list key on the wire, in bytes (the engine checks the key alphabet: `MPCE-E865`).
pub const MAX_LIST_KEY_BYTES: usize = 24;
/// Longest map key on the wire, in bytes.
pub const MAX_MAP_KEY_BYTES: usize = 256;

/// A structured value as encoded: null or a string.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum ContentValue {
    /// No value.
    #[default]
    Null,
    /// A string, at most `Limits::string_bytes_per_op` bytes.
    Str(String),
}

/// A new list element (one seq: the element's ID is the event's). Its placement is a
/// FugueMax slot placement, as a text insert's first scalar.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ListInsert {
    /// Index into the body's root table.
    pub root: u32,
    /// The left origin (a slot).
    pub left: LeftOrigin,
    /// The right origin (a slot).
    pub right: RightOrigin,
    /// The side.
    pub side: Side,
    /// The element's key (1..=24 bytes; the engine checks the alphabet).
    pub key: String,
    /// The first value (content section).
    pub value: ContentValue,
    /// the LWW key is the event's lamport minus this (0: inline, key = lamport).
    pub lww_delta: u64,
    /// The write this op restores, if any (store records only).
    pub restores: Option<EventId>,
}

/// A move: a new slot for an element (the slot's ID is the event's).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ListMove {
    /// Index into the body's root table.
    pub root: u32,
    /// The element (its insert's ID).
    pub elem: EventId,
    /// The left origin (a slot).
    pub left: LeftOrigin,
    /// The right origin (a slot).
    pub right: RightOrigin,
    /// The side.
    pub side: Side,
    /// Made "after element e": the left origin's element is the anchor, and a
    /// move whose anchor's drop is in its causal past is refused (`MPCE-E862`).
    pub anchored: bool,
    /// the LWW key is the event's lamport minus this (0: inline, key = lamport).
    pub lww_delta: u64,
    /// The write this op restores, if any (store records only).
    pub restores: Option<EventId>,
}

/// A value write on a list element.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ListSet {
    /// Index into the body's root table.
    pub root: u32,
    /// The element.
    pub elem: EventId,
    /// The new value (content section).
    pub value: ContentValue,
    /// the LWW key is the event's lamport minus this (0: inline, key = lamport).
    pub lww_delta: u64,
    /// The write this op restores, if any (store records only).
    pub restores: Option<EventId>,
}

/// Which existence op.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemOpKind {
    /// Hide.
    Delete,
    /// Show a deleted element again.
    Undel,
    /// Hidden forever.
    Drop,
}

/// An existence op on a list element.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ListElemOp {
    /// Index into the body's root table.
    pub root: u32,
    /// Which op.
    pub kind: ElemOpKind,
    /// The element.
    pub elem: EventId,
    /// The write this op restores, if any (store records only).
    pub restores: Option<EventId>,
    /// An undel's covered set (content section): the deletes of this element it covers,
    /// strictly ascending. Covering reads this set, never the causal past, so a re-based undel
    /// covers what its author saw. Empty for a delete and a drop (and legal on an undel: a
    /// restore covering nothing).
    pub cover: Vec<EventId>,
}

/// A map write: a set (`value: Some`), a delete (`None`), or a new nested root (`new_root`,
/// the key's value becomes a nested map whose ID is this event's). With `nested`, a
/// set or delete of `key` **inside** that nested root (one level: a nested root holds plain
/// values).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MapWrite {
    /// Index into the body's root table.
    pub root: u32,
    /// The map key (0..=256 bytes; the engine checks it has no NUL).
    pub key: String,
    /// The value set (content section), or `None` for a delete or a new nested root.
    pub value: Option<ContentValue>,
    /// the LWW key is the event's lamport minus this (0: inline, key = lamport).
    pub lww_delta: u64,
    /// The write this op restores, if any (store records only).
    pub restores: Option<EventId>,
    /// A new nested root at `key` (tag `0x1A`; no value, never itself nested).
    pub new_root: bool,
    /// The nested root this write is inside (flag `0x20`): the root its author saw at its key.
    pub nested: Option<EventId>,
}

macro_rules! provenance_builders {
    ($t:ty) => {
        impl $t {
            /// With its register write's LWW delta.
            pub fn with_lww_delta(mut self, lww_delta: u64) -> Self {
                self.lww_delta = lww_delta;
                self
            }

            /// With what it restores.
            pub fn with_restores(mut self, restores: Option<EventId>) -> Self {
                self.restores = restores;
                self
            }
        }
    };
}
provenance_builders!(ListInsert);
provenance_builders!(ListMove);
provenance_builders!(ListSet);
provenance_builders!(MapWrite);

impl ListInsert {
    /// A new element, with no LWW delta and restoring nothing.
    pub fn new(
        root: u32,
        left: LeftOrigin,
        right: RightOrigin,
        side: Side,
        key: String,
        value: ContentValue,
    ) -> Self {
        ListInsert {
            root,
            left,
            right,
            side,
            key,
            value,
            lww_delta: 0,
            restores: None,
        }
    }
}

impl ListMove {
    /// A move, with no LWW delta and restoring nothing.
    pub fn new(
        root: u32,
        elem: EventId,
        left: LeftOrigin,
        right: RightOrigin,
        side: Side,
        anchored: bool,
    ) -> Self {
        ListMove {
            root,
            elem,
            left,
            right,
            side,
            anchored,
            lww_delta: 0,
            restores: None,
        }
    }
}

impl ListSet {
    /// A value write, with no LWW delta and restoring nothing.
    pub fn new(root: u32, elem: EventId, value: ContentValue) -> Self {
        ListSet {
            root,
            elem,
            value,
            lww_delta: 0,
            restores: None,
        }
    }
}

impl ListElemOp {
    /// A delete, undel or drop, restoring nothing and covering nothing.
    pub fn new(root: u32, kind: ElemOpKind, elem: EventId) -> Self {
        ListElemOp {
            root,
            kind,
            elem,
            restores: None,
            cover: Vec::new(),
        }
    }

    /// With what it restores.
    pub fn with_restores(mut self, restores: Option<EventId>) -> Self {
        self.restores = restores;
        self
    }

    /// With the deletes an undel covers.
    pub fn with_cover(mut self, cover: Vec<EventId>) -> Self {
        self.cover = cover;
        self
    }
}

impl MapWrite {
    /// A write (`None`: a delete), with no LWW delta, restoring nothing, in the map's own root.
    pub fn new(root: u32, key: String, value: Option<ContentValue>) -> Self {
        MapWrite {
            root,
            key,
            value,
            lww_delta: 0,
            restores: None,
            new_root: false,
            nested: None,
        }
    }

    /// With whether it makes a new nested root at its key.
    pub fn with_new_root(mut self, new_root: bool) -> Self {
        self.new_root = new_root;
        self
    }

    /// Inside the nested root this names.
    pub fn with_nested(mut self, nested: Option<EventId>) -> Self {
        self.nested = nested;
        self
    }
}

pub(crate) fn is_struct_tag(tag: u8) -> bool {
    matches!(
        tag,
        SEG_LIST_INSERT
            | SEG_LIST_MOVE
            | SEG_LIST_SET
            | SEG_LIST_DELETE
            | SEG_LIST_UNDEL
            | SEG_LIST_DROP
            | SEG_MAP_SET
            | SEG_MAP_DELETE
            | SEG_MAP_ROOT
    )
}

fn placement(
    r: &mut Reader<'_>,
    flags: u8,
) -> Result<(LeftOrigin, RightOrigin, Side), DecodeRefusal> {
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
    Ok((left, right, side))
}

fn flags(r: &mut Reader<'_>, allowed: u8) -> Result<u8, DecodeRefusal> {
    let at = r.offset();
    let f = r.u8()?;
    if f & !allowed != 0 || (f & F_SIDE_LEFT != 0 && f & F_RIGHT_ELEM == 0) {
        return Err(DecodeRefusal::UnknownField { at });
    }
    Ok(f)
}

fn lww_delta(r: &mut Reader<'_>, f: u8) -> Result<u64, DecodeRefusal> {
    if f & F_LWW == 0 {
        return Ok(0);
    }
    let at = r.offset();
    match r.varint()? {
        0 => Err(DecodeRefusal::NonCanonical { at }),
        d => Ok(d),
    }
}

fn write_lww(w: &mut Writer, d: u64) {
    if d > 0 {
        w.varint(d);
    }
}

fn lflag(d: u64) -> u8 {
    if d > 0 {
        F_LWW
    } else {
        0
    }
}

fn restores(r: &mut Reader<'_>, f: u8) -> Result<Option<EventId>, DecodeRefusal> {
    if f & F_RESTORES != 0 {
        Ok(Some(event_id(r)?))
    } else {
        Ok(None)
    }
}

/// Read a structured segment after its tag (`root` already range-checked by the caller).
/// The
/// plant skips it, which `tests/structured_alloc.rs`'s tight-budget check must catch.
fn charge_box<T>(budget: &mut Budget) -> Result<(), DecodeRefusal> {
    if false {
        return Ok(());
    }
    budget.charge(std::mem::size_of::<T>())
}

pub(crate) fn read_struct(
    r: &mut Reader<'_>,
    tag: u8,
    root: u32,
    budget: &mut Budget,
) -> Result<Segment, DecodeRefusal> {
    const PLACE: u8 = F_LEFT_ELEM | F_RIGHT_ELEM | F_SIDE_LEFT | F_RESTORES | F_LWW;
    match tag {
        SEG_LIST_INSERT => {
            let f = flags(r, PLACE)?;
            let lww_delta = lww_delta(r, f)?;
            let (left, right, side) = placement(r, f)?;
            let key = r.string(MAX_LIST_KEY_BYTES, "list_key_bytes", budget)?;
            let restores = restores(r, f)?;
            charge_box::<ListInsert>(budget)?;
            Ok(Segment::list_insert(ListInsert {
                root,
                left,
                right,
                side,
                key,
                value: ContentValue::Null,
                lww_delta,
                restores,
            }))
        }
        SEG_LIST_MOVE => {
            let elem = event_id(r)?;
            let f = flags(r, PLACE | F_ANCHORED)?;
            let lww_delta = lww_delta(r, f)?;
            let (left, right, side) = placement(r, f)?;
            let restores = restores(r, f)?;
            Ok(Segment::ListMove(ListMove {
                root,
                elem,
                left,
                right,
                side,
                anchored: f & F_ANCHORED != 0,
                lww_delta,
                restores,
            }))
        }
        SEG_LIST_SET => {
            let elem = event_id(r)?;
            let f = flags(r, F_RESTORES | F_LWW)?;
            let lww_delta = lww_delta(r, f)?;
            let restores = restores(r, f)?;
            Ok(Segment::ListSet(ListSet {
                root,
                elem,
                value: ContentValue::Null,
                lww_delta,
                restores,
            }))
        }
        SEG_LIST_DELETE | SEG_LIST_UNDEL | SEG_LIST_DROP => {
            let kind = match tag {
                SEG_LIST_DELETE => ElemOpKind::Delete,
                SEG_LIST_UNDEL => ElemOpKind::Undel,
                _ => ElemOpKind::Drop,
            };
            let elem = event_id(r)?;
            let f = flags(r, F_RESTORES)?;
            let restores = restores(r, f)?;
            Ok(Segment::ListElem(ListElemOp {
                root,
                kind,
                elem,
                restores,
                cover: Vec::new(),
            }))
        }
        SEG_MAP_SET | SEG_MAP_DELETE | SEG_MAP_ROOT => {
            let key = r.string_or_empty(MAX_MAP_KEY_BYTES, "map_key_bytes", budget)?;
            let new_root = tag == SEG_MAP_ROOT;
            let f = flags(
                r,
                if new_root {
                    F_RESTORES | F_LWW
                } else {
                    F_RESTORES | F_NESTED | F_LWW
                },
            )?;
            let lww_delta = lww_delta(r, f)?;
            let nested = if f & F_NESTED != 0 {
                Some(event_id(r)?)
            } else {
                None
            };
            let restores = restores(r, f)?;
            let value = if tag == SEG_MAP_SET {
                Some(ContentValue::Null)
            } else {
                None
            };
            charge_box::<MapWrite>(budget)?;
            Ok(Segment::map(MapWrite {
                root,
                key,
                value,
                lww_delta,
                restores,
                new_root,
                nested,
            }))
        }
        _ => Err(DecodeRefusal::UnknownField { at: r.offset() }),
    }
}

/// Whether the segment takes a value from the content section.
pub(crate) fn has_value(s: &Segment) -> bool {
    matches!(s, Segment::ListInsert(_) | Segment::ListSet(_))
        || matches!(s, Segment::Map(m) if m.value.is_some())
}

/// Whether the segment takes a covered set from the content section.
pub(crate) fn has_cover(s: &Segment) -> bool {
    matches!(
        s,
        Segment::ListElem(ListElemOp {
            kind: ElemOpKind::Undel,
            ..
        })
    )
}

/// Read an undel's covered set (content section): `count | id*`, strictly ascending.
pub(crate) fn read_cover(
    r: &mut Reader<'_>,
    budget: &mut Budget,
) -> Result<Vec<EventId>, DecodeRefusal> {
    let n = r.count(2, u64::MAX, "bytes_remaining")?;
    let mut v: Vec<EventId> = budget.vec(n)?;
    for _ in 0..n {
        let at = r.offset();
        let id = crate::codec::body::event_id(r)?;
        if v.last().is_some_and(|p| *p >= id) {
            return Err(DecodeRefusal::NonCanonical { at });
        }
        v.push(id);
    }
    Ok(v)
}

/// The bytes [`write_cover`] writes for `cover` (a size pass: nothing allocated).
pub(crate) fn cover_len(cover: &[EventId]) -> usize {
    use crate::codec::encode::vlen;
    let mut n = vlen(cover.len() as u64);
    for id in cover {
        n = n.saturating_add(vlen(id.agent.get()));
        n = n.saturating_add(vlen(id.seq.get()));
    }
    n
}

/// Write an undel's covered set (content section).
pub(crate) fn write_cover(w: &mut Writer, cover: &[EventId]) {
    w.varint(cover.len() as u64);
    for id in cover {
        crate::codec::body::write_id(w, id);
    }
}

/// Read one value (content section).
pub(crate) fn read_value(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<ContentValue, DecodeRefusal> {
    let at = r.offset();
    match r.u8()? {
        VALUE_NULL => Ok(ContentValue::Null),
        VALUE_STR => {
            let n = r.varint()?;
            let n = usize::try_from(n).map_err(|_| DecodeRefusal::CountOverBound {
                bound: "string_bytes_per_op",
            })?;
            if n > limits.string_bytes_per_op {
                return Err(DecodeRefusal::CountOverBound {
                    bound: "string_bytes_per_op",
                });
            }
            if n > r.remaining() {
                return Err(DecodeRefusal::CountOverBound {
                    bound: "bytes_remaining",
                });
            }
            let start = r.offset();
            let raw = r.bytes(n)?;
            let s = std::str::from_utf8(raw).map_err(|e| DecodeRefusal::BadUtf8 {
                at: start.saturating_add(e.valid_up_to()),
            })?;
            budget.charge(n)?;
            Ok(ContentValue::Str(String::from(s)))
        }
        _ => Err(DecodeRefusal::UnknownField { at }),
    }
}

/// Put a decoded value into its segment.
pub(crate) fn set_value(s: &mut Segment, v: ContentValue) {
    match s {
        Segment::ListInsert(x) => x.value = v,
        Segment::ListSet(x) => x.value = v,
        Segment::Map(x) if x.value.is_some() => x.value = Some(v),
        _ => {}
    }
}

/// The segment's value, if it has one.
pub(crate) fn value_of(s: &Segment) -> Option<&ContentValue> {
    match s {
        Segment::ListInsert(x) => Some(&x.value),
        Segment::ListSet(x) => Some(&x.value),
        Segment::Map(x) => x.value.as_ref(),
        _ => None,
    }
}

fn write_place(w: &mut Writer, left: &LeftOrigin, right: &RightOrigin) {
    if let LeftOrigin::Elem(e) = left {
        crate::codec::body::write_id(w, e);
    }
    if let RightOrigin::Elem(e) = right {
        crate::codec::body::write_id(w, e);
    }
}

fn place_flags(left: &LeftOrigin, right: &RightOrigin, side: Side) -> u8 {
    let mut f = 0u8;
    if matches!(left, LeftOrigin::Elem(_)) {
        f |= F_LEFT_ELEM;
    }
    if matches!(right, RightOrigin::Elem(_)) {
        f |= F_RIGHT_ELEM;
    }
    if side == Side::Left {
        f |= F_SIDE_LEFT;
    }
    f
}

fn write_restores(w: &mut Writer, r: &Option<EventId>) {
    if let Some(e) = r {
        crate::codec::body::write_id(w, e);
    }
}

fn rflag(r: &Option<EventId>) -> u8 {
    if r.is_some() {
        F_RESTORES
    } else {
        0
    }
}

/// Write a structured segment (tag included).
pub(crate) fn write_struct(w: &mut Writer, s: &Segment) {
    match s {
        Segment::TextInsert(_)
        | Segment::TextDelete(_)
        | Segment::TextPurge(_)
        | Segment::Merge(_) => {}
        Segment::ListInsert(x) => {
            w.u8(SEG_LIST_INSERT);
            w.varint(u64::from(x.root));
            w.u8(place_flags(&x.left, &x.right, x.side) | rflag(&x.restores) | lflag(x.lww_delta));
            write_lww(w, x.lww_delta);
            write_place(w, &x.left, &x.right);
            w.lp(x.key.as_bytes());
            write_restores(w, &x.restores);
        }
        Segment::ListMove(x) => {
            w.u8(SEG_LIST_MOVE);
            w.varint(u64::from(x.root));
            crate::codec::body::write_id(w, &x.elem);
            let anchored = if x.anchored { F_ANCHORED } else { 0 };
            w.u8(place_flags(&x.left, &x.right, x.side)
                | rflag(&x.restores)
                | anchored
                | lflag(x.lww_delta));
            write_lww(w, x.lww_delta);
            write_place(w, &x.left, &x.right);
            write_restores(w, &x.restores);
        }
        Segment::ListSet(x) => {
            w.u8(SEG_LIST_SET);
            w.varint(u64::from(x.root));
            crate::codec::body::write_id(w, &x.elem);
            w.u8(rflag(&x.restores) | lflag(x.lww_delta));
            write_lww(w, x.lww_delta);
            write_restores(w, &x.restores);
        }
        Segment::ListElem(x) => {
            w.u8(match x.kind {
                ElemOpKind::Delete => SEG_LIST_DELETE,
                ElemOpKind::Undel => SEG_LIST_UNDEL,
                ElemOpKind::Drop => SEG_LIST_DROP,
            });
            w.varint(u64::from(x.root));
            crate::codec::body::write_id(w, &x.elem);
            w.u8(rflag(&x.restores));
            write_restores(w, &x.restores);
        }
        Segment::Map(x) => {
            w.u8(if x.new_root {
                SEG_MAP_ROOT
            } else if x.value.is_some() {
                SEG_MAP_SET
            } else {
                SEG_MAP_DELETE
            });
            w.varint(u64::from(x.root));
            w.lp(x.key.as_bytes());
            let nf = if x.nested.is_some() { F_NESTED } else { 0 };
            w.u8(rflag(&x.restores) | nf | lflag(x.lww_delta));
            write_lww(w, x.lww_delta);
            if let Some(n) = &x.nested {
                crate::codec::body::write_id(w, n);
            }
            write_restores(w, &x.restores);
        }
    }
}

/// Write one value (content section).
/// The bytes [`write_value`] writes for `v` (a size pass: nothing allocated).
pub(crate) fn value_len(v: &ContentValue) -> usize {
    match v {
        ContentValue::Null => 1,
        ContentValue::Str(s) => crate::codec::encode::lp_len(s.len()).saturating_add(1),
    }
}

pub(crate) fn write_value(w: &mut Writer, v: &ContentValue) {
    match v {
        ContentValue::Null => w.u8(VALUE_NULL),
        ContentValue::Str(s) => {
            w.u8(VALUE_STR);
            w.lp(s.as_bytes());
        }
    }
}
