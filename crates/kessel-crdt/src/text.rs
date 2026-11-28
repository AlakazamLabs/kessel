//! Text: hunks, relative positions, blame, authorship of inserted elements.
//!
//! **Units.** Every offset is a **UTF-8 byte offset** into a root's current text, on a
//! Unicode scalar boundary; an offset that isn't one is refused. The
//! element is the Unicode scalar: one scalar = one element = one seq of its author. UTF-16
//! exists only in bindings, never here.

use std::ops::Range;

use crate::{EventId, IdRun};

/// Replace bytes `start..end` of a root's current text with `insert`. A list of hunks is sorted,
/// non-overlapping, and in the coordinates of the text before any of them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Hunk {
    /// First byte replaced.
    pub start: usize,
    /// One past the last byte replaced (`start` for a pure insertion).
    pub end: usize,
    /// The new text.
    pub insert: String,
}

/// One hunk of a change **as applied**, in the coordinates of the root's text just before
/// the change (element-identity positions, daemon apply order, never recovered by
/// diffing), with the identities of what it inserted and deleted.
///
/// These are **element-level** hunks: what the engine did, element by element. When a host
/// expands an authored edit before handing it to `Engine::edit_as` (for example,
/// foreign elements in a changed token deleted and inserted fresh), these hunks show the
/// expansion. The host's change channel and its rebase window carry the **authored,
/// pre-expansion** hunks it already holds, not these; these feed blame
/// and undo regions.
///
/// For a merged update, these are the merged events' own effects on this replica's text,
/// coalesced into canonical hunks (sorted, non-overlapping, coalesced when touching), so
/// replaying the hunks over the text before gives the text after byte for byte.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedHunk {
    /// The hunk.
    pub hunk: Hunk,
    /// The elements it inserted, in text order: `hunk.insert`'s scalars, left to right.
    /// Empty for a pure deletion.
    pub inserted: Vec<ElemRun>,
    /// The live elements it deleted, in text order, each with its provenance root (undo and
    /// revert read the deleted elements' roots). Their content is not here (it is
    /// the text before, and history holds it until a purge).
    pub deleted: Vec<ElemRun>,
}

/// A run of elements with consecutive IDs and, if they were put back by an undo, redo or
/// revert, consecutive provenance roots. Runs are split wherever either breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ElemRun {
    /// The elements.
    pub run: IdRun,
    /// The first element's provenance root; element `k` of the run has root
    /// `restores_root.seq + k`. `None`: each element is its own root.
    pub restores_root: Option<EventId>,
}

/// Which side a relative position sticks to when text is inserted exactly at it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Assoc {
    /// Stays before inserted text (sticks to the scalar before it).
    Before,
    /// Moves after inserted text (sticks to the scalar after it): `Bias::After`,
    /// `Assoc::After`.
    After,
}

/// A position that survives concurrent edits: an element and a side. `elem: None` is the start
/// (`Assoc::Before`) or the end (`Assoc::After`) of the root.
///
/// It is a value (an ID), not a handle: it can be stored, sent and resolved against any
/// replica or snapshot; one that names an element the replica doesn't have resolves to
/// `None`, never to a dangling reference. Canonical bytes: step 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RelPos {
    /// The element it is anchored to.
    pub elem: Option<EventId>,
    /// The side.
    pub assoc: Assoc,
}

/// One run of a text root's live text whose scalars have consecutive IDs of one agent.
/// The runs of a root, in order, cover its text exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlameRun {
    /// The run's length in UTF-8 bytes.
    pub bytes: usize,
    /// The first scalar's ID; scalar `k` of the run has seq `inserted.seq + k`.
    pub inserted: EventId,
    /// For text an undo, redo or revert put back: the element it restores (stamped by
    /// the host only, path-compressed). `None`: the run is its own root.
    pub restores_root: Option<EventId>,
}

/// Byte ranges of a root's current text, sorted and non-overlapping: what
/// `ReadText::inserted_by` and `History::changed_since` return.
pub type Ranges = Vec<Range<usize>>;

/// How `ReadText::inserted_by` attributes an element to a change.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Attribution {
    /// The change inserted the element itself.
    Element,
    /// The change inserted the element's **provenance root**: an element an undo,
    /// redo or revert put back counts as the change that first inserted what it restores.
    /// Undo's own-elements rule reads this one.
    Root,
}
