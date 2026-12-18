//! `doc_bytes`: what counts as a document's content bytes.
//!
//! **Content** is what a record's content section holds: the UTF-8 bytes
//! of a text insert's pieces (a purged piece holds none) and of a list insert's, a list set's and a
//! map set's value (null holds none), nested maps' sets included. Keys, root names, IDs, placements,
//! LWW keys and an undel's covered set are structure, never counted: a delete, a move or a purge
//! adds 0. The one exception: each merge event (a `Merge`
//! segment, one seq, no content) adds a fixed structural charge, [`merge_charge`] =
//! `crate::codec::merge_run_max_bytes(limits)`, a Merge run's largest structure encoding: agent, seq
//! and lamport at 8 B each, the parent count's varint, `parents_per_event` × 16 B of IDs, and 2 B
//! for the segment count and the tag; 24 + 1 + 16 × 16 + 2 = 283 B at the default limits. So a
//! client that sends only merges still meets the budget. A cut re-bases it away with the rest of
//! the history below it (a checkpoint holds content only). A checkpoint holds as content
//! the text of its live runs and the values of its list and map sections (record 1 and its parts).
//!
//! The store keeps the sum over the records it holds (`Store::doc_bytes`): each log record adds its
//! body's bytes when taken, a purge's rewrite subtracts what it erases, and a checkpoint stands for
//! exactly the content it holds (a cut re-bases the sum to it). Every function here is a plain sum
//! over what it is given, O(its size); the store calls them once per record it takes or rewrites.

use crate::codec::engine_internal::ckpt::{MapKeyKind, MapKeyWrite, RootSection, SectionBody};
use crate::codec::{
    merge_run_max_bytes, Body, Checkpoint, CheckpointRoot, ContentPiece, ContentValue, EventRun,
    Limits, Segment,
};

/// A value's content bytes: its string's, 0 for null.
pub(crate) fn value_bytes(v: &ContentValue) -> u64 {
    match v {
        ContentValue::Str(s) => s.len() as u64,
        _ => 0,
    }
}

pub(crate) fn merge_charge(limits: &Limits) -> u64 {
    merge_run_max_bytes(limits) as u64
}

/// One segment's bytes: a text insert's pieces, or a list insert's, list set's or map set's value;
/// a merge's fixed charge ([`merge_charge`]); 0 for every other op (deletes, moves, undels, drops,
/// purges, map deletes, new nested roots).
pub(crate) fn segment_bytes(s: &Segment, limits: &Limits) -> u64 {
    match s {
        Segment::TextInsert(t) => t
            .content
            .iter()
            .map(|p| match p {
                ContentPiece::Text(x) => x.len() as u64,
                ContentPiece::Purged(_) => 0,
            })
            .fold(0, u64::saturating_add),
        Segment::ListInsert(x) => value_bytes(&x.value),
        Segment::ListSet(x) => value_bytes(&x.value),
        Segment::Map(m) => m.value.as_ref().map_or(0, value_bytes),
        Segment::Merge(_) => merge_charge(limits),
        _ => 0,
    }
}

/// One run's content bytes.
pub(crate) fn run_bytes(r: &EventRun, limits: &Limits) -> u64 {
    r.segments
        .iter()
        .map(|s| segment_bytes(s, limits))
        .fold(0, u64::saturating_add)
}

/// A body's content bytes (an update's or a log record's).
pub(crate) fn body_bytes(b: &Body, limits: &Limits) -> u64 {
    b.runs
        .iter()
        .map(|r| run_bytes(r, limits))
        .fold(0, u64::saturating_add)
}

/// A checkpoint's text part's content bytes: the text of its live runs.
pub(crate) fn text_checkpoint_bytes(c: &Checkpoint) -> u64 {
    text_roots_bytes(&c.roots)
}

/// Text roots' content bytes, as a checkpoint holds them: the text of their live runs.
pub(crate) fn text_roots_bytes(roots: &[CheckpointRoot]) -> u64 {
    roots
        .iter()
        .flat_map(|r| r.runs.iter())
        .map(|run| run.text.as_ref().map_or(0, |t| t.len() as u64))
        .fold(0, u64::saturating_add)
}

fn keys_bytes(keys: &[MapKeyWrite]) -> u64 {
    keys.iter()
        .map(|k| match &k.kind {
            MapKeyKind::Value(v) => value_bytes(v),
            _ => 0,
        })
        .fold(0, u64::saturating_add)
}

/// List and map sections' content bytes (record 1's, or a part's): every list element's value and
/// every map key's winning value, nested maps' included.
pub(crate) fn sections_bytes(roots: &[RootSection]) -> u64 {
    roots
        .iter()
        .map(|s| match &s.body {
            SectionBody::List(l) => l
                .elems
                .iter()
                .map(|e| value_bytes(&e.value))
                .fold(0, u64::saturating_add),
            SectionBody::Map(m) => keys_bytes(&m.keys)
                .saturating_add(
                    m.inner
                        .iter()
                        .map(|k| keys_bytes(std::slice::from_ref(&k.keyw)))
                        .fold(0, u64::saturating_add),
                )
                .saturating_add(
                    m.nested
                        .iter()
                        .map(|n| keys_bytes(&n.keys))
                        .fold(0, u64::saturating_add),
                ),
            #[allow(unreachable_patterns)]
            _ => 0,
        })
        .fold(0, u64::saturating_add)
}

/// The longest string of `rec` that `Limits::string_bytes_per_op` bounds: one insert's text, one
/// stored run's, or one list or map value's.
pub(crate) fn longest_string(rec: &crate::codec::Record) -> u64 {
    use crate::codec::RecordBody as B;
    let of_text = |roots: &[CheckpointRoot]| {
        let runs = roots.iter().flat_map(|r| r.runs.iter());
        runs.map(|r| r.text.as_ref().map_or(0, |t| t.len() as u64))
            .max()
    };
    let of_keys = |keys: &mut dyn Iterator<Item = &MapKeyWrite>| {
        keys.map(|k| match &k.kind {
            MapKeyKind::Value(v) => value_bytes(v),
            _ => 0,
        })
        .max()
    };
    // `if let`, not a `match` with a catch-all arm: the codec's `SectionBody` is
    // `#[non_exhaustive]`, so a `match` here needs one, and that arm is unreachable wherever the
    // codec is in the same crate without tree sections. Every other kind holds no such string.
    let of_sections = |roots: &[RootSection]| {
        let each = roots.iter().map(|s| {
            if let SectionBody::List(l) = &s.body {
                l.elems.iter().map(|e| value_bytes(&e.value)).max()
            } else if let SectionBody::Map(m) = &s.body {
                let inner = m.inner.iter().map(|k| &k.keyw);
                let nested = m.nested.iter().flat_map(|n| n.keys.iter());
                of_keys(&mut m.keys.iter().chain(inner).chain(nested))
            } else {
                None
            }
        });
        each.flatten().max()
    };
    let longest = match &rec.body {
        B::Log { body, .. } | B::StampedLog { body, .. } => {
            let ops = body.runs.iter().flat_map(|r| &r.segments);
            ops.filter(|s| !s.is_merge())
                .map(|s| segment_bytes(s, &crate::codec::DEFAULT_LIMITS))
                .max()
        }
        B::Checkpoint(c) => of_text(&c.roots),
        B::StructuredCheckpoint(c) => of_text(&c.text.roots).max(of_sections(&c.roots)),
        B::CheckpointPart(p) => of_sections(&p.roots),
        _ => None,
    };
    longest.unwrap_or(0)
}
