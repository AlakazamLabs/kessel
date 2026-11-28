//! Byte layout: `count varint (≥ 1) | (agent js | seq js)*`, agents strictly ascending.

use crate::codec::body::{event_id, write_id};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::id::EventId;
use crate::codec::DecodeRefusal;

/// The least bytes one frontier event takes: an agent and a seq of one byte each.
const MIN_EVENT_BYTES: usize = 2;

/// Write `frontier` (the caller's: non-empty, strictly ascending by agent).
pub(crate) fn write(w: &mut Writer, frontier: &[EventId]) {
    w.varint(frontier.len() as u64);
    for e in frontier {
        write_id(w, e);
    }
}

/// Read a frontier: at least one event, agents strictly ascending (anything else is
/// `NonCanonical`).
pub(crate) fn read(r: &mut Reader<'_>, budget: &mut Budget) -> Result<Vec<EventId>, DecodeRefusal> {
    let at = r.offset();
    let n = r.count(MIN_EVENT_BYTES, u64::MAX, "bytes_remaining")?;
    if n == 0 {
        return Err(DecodeRefusal::NonCanonical { at });
    }
    let mut out: Vec<EventId> = budget.vec(n)?;
    for _ in 0..n {
        let eat = r.offset();
        let e = event_id(r)?;
        if out.last().is_some_and(|p| p.agent >= e.agent) {
            return Err(DecodeRefusal::NonCanonical { at: eat });
        }
        out.push(e);
    }
    Ok(out)
}
