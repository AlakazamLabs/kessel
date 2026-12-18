//! Keyed movable lists and maps: ops, facets, write identity, existence.
//!
//! - An element is created by an insert and named by that insert's [`EventId`].
//!   Reads and local ops name
//!   elements by key; the engine lowers a key to its element ID when it makes an op, so
//!   events on the wire always name the element ID.
//! - Each element has three **facets**: position (its slot: the winning insert or move),
//!   value (the winning insert or set) and existence (live, hidden, dropped).
//! - A **write identity** is the [`EventId`] of a write. On this engine every write has one
//!   (sets, moves, deletes, undels, drops, map deletes): no write is anonymous.

use crate::EventId;

/// Longest list key, in bytes.
pub const MAX_KEY_LEN: usize = 24;

/// Longest map key, in bytes.
pub const MAX_MAP_KEY_LEN: usize = 256;

/// The most deletes an undel's covered set may name.
pub const MAX_UNDEL_COVER: usize = 4096;

/// The left chain's cap.
pub const LEFT_CHAIN_CAP: usize = 8;

/// A list element's key: 1 to [`MAX_KEY_LEN`] bytes of `[0-9a-z._-]`. Checked by the
/// step-2 constructor; a bad one is `MPCE-E865`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(String);

impl Key {
    /// A key, if `s` keeps the key rule (1 to [`MAX_KEY_LEN`] bytes of `[0-9a-z._-]`);
    /// `None` is `MPCE-E865`.
    pub fn new(s: impl Into<String>) -> Option<Key> {
        let s = s.into();
        crate::lists::list_key_ok(&s).then_some(Key(s))
    }

    /// The key's bytes.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// A key already checked (decoded and checked by the structured check).
    pub(crate) fn checked(s: String) -> Key {
        Key(s)
    }
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A register's value (a list element's value, a map key's value). A set replaces it whole.
/// No variant can hold a document; nested roots are later.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum Value {
    /// No value.
    #[default]
    Null,
    /// A string, at most `Limits::string_bytes_per_op` bytes.
    Str(String),
}

/// Where an insert or a move puts an element, by key. `After` and `Before` may name a live
/// or hidden element (a hidden element keeps its place), never a dropped one whose drop is
/// in the op's causal past.
///
/// All four lower to one placement when the op is made: `After(k)` is right after `k`'s
/// current slot; `Before(k)` is right after the slot before `k`'s (tombstones included), so
/// its right origin is `k`'s slot; `End` is after the last slot. The op carries left and
/// right origins (`kessel_crdt_order::Placement`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// The start of the list.
    Start,
    /// The end of the list.
    End,
    /// Right after this element's current place.
    After(Key),
    /// Right before this element's current place.
    Before(Key),
}

/// One op on a movable list root. Ops of one change apply in order, each against the
/// state the previous ones left; the first refused op refuses the change.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListOp {
    /// A new element. `key` must not be in the op's causal past.
    Insert {
        /// The new key.
        key: Key,
        /// Where.
        at: Place,
        /// Its first value.
        value: Value,
    },
    /// A position write: a new slot at `to`, re-pointing the position register.
    /// A move of a hidden element is legal and stays hidden.
    Move {
        /// The element.
        key: Key,
        /// Where.
        to: Place,
    },
    /// Hide the element; its value and place are kept. On a deleted element, a no-op: nothing
    /// is written (no seq, the version unmoved) and
    /// [`Change::applied`](crate::change::Change::applied) leaves it out.
    Delete {
        /// The element.
        key: Key,
    },
    /// `undel`: show the element again, the same element with the registers it converged
    /// to. A delete concurrent with an undel wins. On a live element, a no-op: nothing is
    /// written and [`Change::applied`](crate::change::Change::applied) leaves it out.
    Restore {
        /// The element.
        key: Key,
    },
    /// An undo's restore: like [`ListOp::Restore`], but covering exactly the
    /// undone group's deletes, which the host names (possibly fewer than the element has), so any
    /// other delete keeps the row hidden. [`ListOp::Restore`] covers every delete held that no
    /// undel held covers yet; a named delete already covered stays covered and isn't carried
    /// again (`MPCE-E869` counts the uncovered ones).
    RestoreCovering {
        /// The element.
        key: Key,
        /// The deletes it covers: each a delete of this element.
        covers: Vec<EventId>,
    },
    /// A value write.
    Set {
        /// The element.
        key: Key,
        /// The new value.
        value: Value,
    },
    /// Hidden forever, absorbing: no undel brings the element back. Its ID, slot and key stay,
    /// and no read of the list shows its value any more. The value isn't removed yet: it stays
    /// in memory and in every checkpoint written, until a later format removes a dropped row's
    /// value at a cut. Not erasure. Refused for a live element (`MPCE-E864`).
    Drop {
        /// The element.
        key: Key,
    },
}

/// One op on a map root.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MapOp {
    /// Set `key` (at most [`MAX_MAP_KEY_LEN`] bytes, no NUL).
    Set {
        /// The map key.
        key: String,
        /// The new value.
        value: Value,
    },
    /// Delete `key`. On this engine a delete is a write with an identity, like a set. Of an
    /// absent key, a no-op: nothing is written and [`Change::applied`](crate::change::Change::applied) leaves it out.
    Delete {
        /// The map key.
        key: String,
    },
    /// Make `key`'s value a new, empty nested map. Replacing a
    /// nested root is an LWW write of the key like any other. One level: a nested root holds
    /// plain values.
    NewRoot {
        /// The map key.
        key: String,
    },
    /// Set (`Some`) or delete (`None`) `inner` inside the nested root that is live at `key`
    /// now (`MPCE-E861` if none). The edit names that root on the wire, so an edit concurrent
    /// with the root's replacement stays with the old root and isn't shown.
    InRoot {
        /// The parent map key.
        key: String,
        /// The key inside the nested root.
        inner: String,
        /// The value, or `None` to delete it.
        value: Option<Value>,
    },
}

/// A list element's register, or a map key's value (`kessel_crdt_reg::Facet`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Facet {
    /// The value register.
    Value,
    /// The position register (the slot).
    Position,
    /// Existence: live, hidden or dropped.
    Existence,
}

/// An element's existence (`kessel_crdt_reg::Existence`): dropped if any drop is received;
/// otherwise hidden iff some delete is not causally before an undel; otherwise live.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Existence {
    /// Shown.
    Live,
    /// Deleted, restorable.
    Hidden,
    /// Dropped: hidden forever.
    Dropped,
}

/// What a reader finds for a key.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemState {
    /// Shown, at this index of the live order.
    Live(usize),
    /// Known and hidden (deleted, restorable).
    Hidden,
    /// Known and dropped (the ID and key stay; nothing can show it again).
    Dropped,
    /// Never inserted in this replica's view.
    Unknown,
}

/// An element's left neighbours **in place order** just before an op, nearest first,
/// hidden ones included, up to and including the nearest live one, at most
/// [`LEFT_CHAIN_CAP`] keys; empty when the element was first.
/// Reported for every move in the applied stream so the host records it without
/// recomputing. Choosing the anchor from it stays the host's.
pub type LeftChain = Vec<Key>;

/// What an op did to what readers see.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Effect {
    /// Visible: the element appeared, moved, vanished or changed value in the live order
    /// (or the map key changed).
    Visible,
    /// Written and winning its register, but the element isn't live, so nothing shows.
    Hidden,
    /// Nothing changed; `winner` is the facet's holder now (always known on this engine).
    None {
        /// The facet's holder.
        winner: EventId,
    },
}

/// The kind of a list op as applied.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ListOpKind {
    /// An insert.
    Insert,
    /// A move.
    Move,
    /// A delete.
    Delete,
    /// An undel.
    Restore,
    /// A value set.
    Set,
    /// A drop.
    Drop,
}

/// One list op as applied, local or merged, in apply order. Indices are
/// live-order positions just before and just after this op (`None`: not shown), so
/// replaying the ops over the old live order gives the new one.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListApplied {
    /// What it was.
    pub kind: ListOpKind,
    /// The element's key.
    pub key: Key,
    /// The element's ID (its insert).
    pub elem: EventId,
    /// The op's write identity.
    pub write: EventId,
    /// Live index before (`None`: not shown).
    pub index_before: Option<usize>,
    /// Live index after.
    pub index_after: Option<usize>,
    /// The value register before (`None` only before an insert).
    pub value_before: Option<Value>,
    /// The value register after.
    pub value_after: Option<Value>,
    /// Existence before (`None` before an insert).
    pub existence_before: Option<Existence>,
    /// Existence after.
    pub existence_after: Existence,
    /// What readers saw.
    pub effect: Effect,
    /// For a move: the element's left chain in place order just before the op.
    /// Empty for every other op.
    pub left_before: LeftChain,
    /// The write this op restores, when the host stamped one.
    pub restores_write: Option<EventId>,
    /// The facet's holder just before this op (`None` before an insert). With `effect` and
    /// the holder after, a host reports every write decided by `(lamport, agent)` with both
    /// write IDs and the winner.
    pub holder_before: Option<EventId>,
}

/// One map op as applied.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapApplied {
    /// A set (true) or a delete.
    pub set: bool,
    /// The map key.
    pub key: String,
    /// The op's write identity.
    pub write: EventId,
    /// The value before (`None`: absent).
    pub before: Option<Value>,
    /// The value after.
    pub after: Option<Value>,
    /// What readers saw.
    pub effect: Effect,
    /// The write this op restores, when the host stamped one.
    pub restores_write: Option<EventId>,
    /// The key's winning write just before this op (`None`: never written), as
    /// [`ListApplied::holder_before`].
    pub holder_before: Option<EventId>,
    /// The op made a new nested root at `key`.
    pub new_root: bool,
    /// The op was inside this nested root; `key` is then the key inside it.
    pub nested: Option<EventId>,
    /// An edit into a nested root that is no longer the one at its key (an edit concurrent
    /// with the root's replacement): kept with that root, not shown.
    pub into_replaced_root: bool,
}
