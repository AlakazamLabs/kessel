//! **The rule.** A run that resends events below S is idempotent on every replica: its part below
//! S is held, whatever its content, and dropped; the rest of the update is judged on its own.
//! `Equivocation` (`MPCE-E176`) is defined above S only, on every representation.
//!
//! **The trim.** Per agent, the cut is S's mark on its line (`Graph::below_s_cut`), the same seq
//! on a compacted and a plain replica: neither the compacted prefix nor a run's boundaries move
//! it. A run wholly below its cut leaves the update. A run across it loses its first
//! `cut − start` events, and the remainder is judged as any run is (`MPCE-E176` included for any part
//! of it above S) as the run it reads as: its first event at the cut, whose one parent is the
//! event before it and whose lamport is the run's lamport plus the events cut. So a forged
//! below-S head can't change the verdict on the tail. Nothing of the cut part is held, recorded
//! or relayed: the record and the relayed update are encoded from the new runs alone.
//!
//! The update's size stays the bytes that arrived: the sender pays for what it
//! sent. The heads cut off are returned, for the local meter (`Meter::refused_resend_below_s`).

use crate::codec::id::{Lamport, Seq};
use crate::codec::{Body, ContentPiece, EventRun, LeftOrigin, ProvPiece, Segment, Side};

use crate::refusal::Refusal;
use crate::EventId;

/// An update after the trim: the body to judge, and the heads cut off (each a run of its own, the
/// original's first events, with the original's parents and lamport).
pub(crate) struct Trimmed {
    pub(crate) body: Body,
    pub(crate) heads: Vec<EventRun>,
}

/// A sequence split in two: the head's items, then the tail's.
type Split<T> = (Vec<T>, Vec<T>);

fn bug(name: &'static str) -> Refusal {
    Refusal::Invariant { name }
}

/// Split content pieces after `k` scalars (0 < k < their total).
fn split_content(pieces: &[ContentPiece], k: u64) -> Option<Split<ContentPiece>> {
    let (mut head, mut tail) = (Vec::new(), Vec::new());
    let mut left = k;
    for p in pieces {
        let n = p.scalars();
        if left == 0 {
            tail.push(p.clone());
        } else if n <= left {
            head.push(p.clone());
            left -= n;
        } else {
            match p {
                ContentPiece::Text(s) => {
                    let at = s.char_indices().nth(usize::try_from(left).ok()?)?.0;
                    head.push(ContentPiece::Text(s[..at].to_owned()));
                    tail.push(ContentPiece::Text(s[at..].to_owned()));
                }
                ContentPiece::Purged(_) => {
                    head.push(ContentPiece::Purged(left));
                    tail.push(ContentPiece::Purged(n - left));
                }
            }
            left = 0;
        }
    }
    Some((head, tail))
}

/// Split provenance pieces after `k` scalars (0 < k < their total); empty stays empty.
fn split_provenance(pieces: &[ProvPiece], k: u64) -> Option<Split<ProvPiece>> {
    let (mut head, mut tail) = (Vec::new(), Vec::new());
    let mut left = k;
    for p in pieces {
        if left == 0 {
            tail.push(*p);
        } else if p.len <= left {
            head.push(*p);
            left -= p.len;
        } else {
            head.push(ProvPiece {
                root: p.root,
                len: left,
            });
            let root = match p.root {
                Some(r) => Some(EventId {
                    agent: r.agent,
                    seq: r.seq.checked_add(left)?,
                }),
                None => None,
            };
            tail.push(ProvPiece {
                root,
                len: p.len - left,
            });
            left = 0;
        }
    }
    Some((head, tail))
}

/// Split a run's segments after `k` seqs (0 < k < the run's length): the first `k` seqs' ops,
/// and the rest's, the rest's first insert placed as `TextInsert::placement_at` places it.
fn split_segments(run: &EventRun, k: u64) -> Option<Split<Segment>> {
    let (mut head, mut tail) = (Vec::new(), Vec::new());
    // the seq of the segment's first event
    let mut seq = run.seq.get();
    let mut left = k;
    for g in &run.segments {
        let n = g.len();
        if left == 0 {
            tail.push(g.clone());
        } else if n <= left {
            head.push(g.clone());
            left -= n;
        } else {
            // only a text insert or delete is longer than one seq
            match g {
                Segment::TextInsert(s) => {
                    let (hc, tc) = split_content(&s.content, left)?;
                    let (hp, tp) = split_provenance(&s.provenance, left)?;
                    let mut h = s.clone();
                    h.len = left;
                    h.content = hc;
                    h.provenance = hp;
                    let mut t = s.clone();
                    t.len = n - left;
                    t.content = tc;
                    t.provenance = tp;
                    t.left = LeftOrigin::Elem(EventId {
                        agent: run.agent,
                        seq: Seq::new(seq.checked_add(left - 1)?),
                    });
                    t.side = Side::Right;
                    head.push(Segment::TextInsert(h));
                    tail.push(Segment::TextInsert(t));
                }
                Segment::TextDelete(s) => {
                    let mut h = *s;
                    h.target.len = left;
                    let mut t = *s;
                    t.target.start.seq = s.target.start.seq.checked_add(left)?;
                    t.target.len = n - left;
                    head.push(Segment::TextDelete(h));
                    tail.push(Segment::TextDelete(t));
                }
                _ => return None,
            }
            left = 0;
        }
        seq = seq.checked_add(n)?;
    }
    Some((head, tail))
}

/// Trim `body` at each agent's cut (`cut(agent)`, `Graph::below_s_cut`): see the module's note.
/// An update with no run reaching below a cut comes back as it was, with no heads.
pub(crate) fn trim(body: Body, cut: &dyn Fn(u64) -> u64) -> Result<Trimmed, Refusal> {
    let mut runs = Vec::with_capacity(body.runs.len());
    let mut heads = Vec::new();
    for run in body.runs {
        let (start, len) = (run.seq.get(), run.len().ok_or(Refusal::CounterOverflow)?);
        let c = cut(run.agent.get());
        if start >= c {
            runs.push(run);
            continue;
        }
        let end = start.checked_add(len).ok_or(Refusal::CounterOverflow)?;
        if end <= c {
            heads.push(run);
            continue;
        }
        let k = c - start;
        let (h, t) = split_segments(&run, k).ok_or(bug("a run split at the cut"))?;
        let lamport = run
            .lamport
            .get()
            .checked_add(k)
            .ok_or(Refusal::CounterOverflow)?;
        let pred = EventId {
            agent: run.agent,
            seq: Seq::new(c - 1),
        };
        runs.push(EventRun {
            agent: run.agent,
            seq: Seq::new(c),
            lamport: Lamport::new(lamport),
            parents: vec![pred],
            segments: t,
            meta: run.meta.clone(),
        });
        heads.push(EventRun { segments: h, ..run });
    }
    // the remainders' lamports moved: the canonical order again (a no-op with nothing cut)
    if !heads.is_empty() {
        runs.sort_by_key(|r| (r.lamport, r.agent, r.seq));
        heads.sort_by_key(|r| (r.agent, r.seq));
    }
    Ok(Trimmed {
        body: Body {
            roots: body.roots,
            runs,
        },
        heads,
    })
}
