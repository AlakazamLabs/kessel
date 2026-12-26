//! How long a stored record can become through purges: the one bound the history archive's writers
//! keep free, so that a purge that has started can always finish.
//!
//! A purge erases characters where they stand, so a run of text can end as many runs, each with a
//! head of its own. [`after_purges`] is the most bytes a record can take after any number of
//! purges, in any order: its **ceiling**. A purge never raises it, so a record written within a
//! limit by its ceiling stays within that limit for good.
//!
//! **Why it holds.** Take one live run (or piece) of `n` characters in `b` bytes, and any purges
//! of it. What is left is `L` live pieces with erased pieces between them. Two live pieces are kept
//! apart by at least one erased character, so at least `L - 1` characters are gone.
//! - **Heads.** Every character is charged the head it would have as the first of a piece, its seqs
//!   at their own width. The pieces use the heads of different characters, so what they use and may
//!   still use is within what was charged.
//! - **Lengths.** A length `v` of at least 1 takes at most `1 + v / 128` bytes, so a live piece of
//!   `l` characters in `c` bytes is charged `l + 1 + (l + c) / 128` for its two lengths. Over the
//!   live pieces that comes to at most `n + 1 + (n + b) / 128`, the run's own charge: the `L` ones
//!   are paid for by the `L - 1` characters gone and the 1 of the run.
//! - **Erased pieces.** One of `e` characters needs at most `e` bytes for its length, and the text
//!   it held gave back at least `e`. Erased pieces that meet become one, which gives back more.
//! - **Everything around them** (the counts, and the lengths of the sections and of the record) is
//!   taken at the ceiling's own sizes, and a varint never gets shorter as its value grows. A purge
//!   takes digests away and adds nothing else.
//!
//! The sum over the pieces is again this same bound, which is why it can only go down.

use super::ckpt::GraphVersion;
use super::ckpt_stream::{CheckpointCursor, CursorEnd, Entry, RunView};
use super::ckpt_write::CkptFeed;
use crate::codec::body::{
    Body, ContentPiece, LeftOrigin, ProvPiece, RightOrigin, Segment, TextInsert,
};
use crate::codec::checkpoint::{CheckpointRoot, CheckpointRun, Placement};
use crate::codec::encode::vlen;
use crate::codec::format::{ENGINE_NAME, STORE_MAGIC};
use crate::codec::id::{Epoch, EventId};
use crate::codec::{Checkpoint, Codec, DecodeRefusal, Door, Limits, Record, RecordBody, Untrusted};

/// A varint's length.
fn varint(v: u64) -> u64 {
    vlen(v) as u64
}

fn sum<const N: usize>(terms: [u64; N]) -> u64 {
    terms.into_iter().fold(0, u64::saturating_add)
}

/// `n` bytes behind their length.
pub fn prefixed(n: u64) -> u64 {
    varint(n).saturating_add(n)
}

/// The lengths of the varints of `count` values from `from` on, summed: one byte each, and one more
/// from every power of 128 on.
fn varints(from: u64, count: u64) -> u64 {
    let end = from.saturating_add(count);
    let mut all = count;
    let mut step = 128u64;
    loop {
        all = all.saturating_add(end.saturating_sub(from.max(step)));
        match step.checked_mul(128) {
            Some(next) if next < end => step = next,
            _ => return all,
        }
    }
}

fn id_bytes(id: &EventId) -> u64 {
    varint(id.agent.get()).saturating_add(varint(id.seq.get()))
}

/// The heads of the characters after the first of `len` from `id` on, in its ID alone.
fn later_ids(id: &EventId, len: u64) -> u64 {
    let later = len.saturating_sub(1);
    varint(id.agent.get())
        .saturating_mul(later)
        .saturating_add(varints(id.seq.get().saturating_add(1), later))
}

/// What the two lengths of a live run of `n` characters in `bytes` bytes are charged, for every
/// piece it can become.
fn length_charge(n: u64, bytes: u64) -> u64 {
    let pieces = n;
    sum([pieces, 1, n.saturating_add(bytes) / 128])
}

/// Part of a record that is written behind a length and that a purge can make longer: its bytes
/// with that length, as they are and at its ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Growing {
    /// As encoded now.
    pub now: u64,
    /// At its ceiling.
    pub most: u64,
}

/// One run of a checkpoint's text root, without its text.
#[derive(Clone, Copy, Debug)]
pub struct RunShape {
    /// The first element.
    pub start: EventId,
    /// Elements.
    pub len: u64,
    /// The first element's explicit placement.
    pub place: Option<Placement>,
    /// The right origin of every element.
    pub right: RightOrigin,
    /// The first element's provenance root.
    pub prov: Option<EventId>,
    /// Its text's bytes (`None`: a deleted run).
    pub text_bytes: Option<u64>,
    /// Whether it is collapsed.
    pub collapsed: bool,
}

impl From<&CheckpointRun> for RunShape {
    fn from(r: &CheckpointRun) -> RunShape {
        RunShape {
            start: r.start,
            len: r.len,
            place: r.place,
            right: r.right,
            prov: r.prov,
            text_bytes: r.text.as_ref().map(|t| t.len() as u64),
            collapsed: r.collapsed,
        }
    }
}

impl From<&RunView<'_>> for RunShape {
    fn from(r: &RunView<'_>) -> RunShape {
        RunShape {
            start: r.start,
            len: r.len,
            place: r.place,
            right: r.right,
            prov: r.prov,
            text_bytes: r.text.map(|t| t.len() as u64),
            collapsed: r.collapsed,
        }
    }
}

/// What bounds a checkpoint's text root when only its counters are at hand ([`RootSums::at_most`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootCounts {
    /// At least the runs a checkpoint lists.
    pub runs: u64,
    /// Its live characters, and their UTF-8 bytes.
    pub live: u64,
    /// See `live`.
    pub bytes: u64,
    /// The bytes of the widest ID, and of the longest run's length.
    pub id: u64,
    /// See `id`.
    pub len: u64,
    /// Whether a run may hold an explicit placement or a right origin (`false`: every run is
    /// collapsed).
    pub placed: bool,
    /// At least the runs that hold a provenance root.
    pub prov_runs: u64,
}

/// A checkpoint's text root, summed run by run ([`RootSums::run`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct RootSums {
    runs: u64,
    live: u64,
    /// The runs' heads and the texts behind their lengths, as encoded now.
    heads: u64,
    texts: u64,
    /// The most runs, live runs, and bytes of heads and texts together.
    most_runs: u64,
    most_live: u64,
    most: u64,
}

impl RootSums {
    /// One more run.
    pub fn run(&mut self, r: &RunShape) {
        let right = match r.right {
            RightOrigin::Elem(e) => id_bytes(&e),
            RightOrigin::End => 0,
        };
        // the flags bytes and the right origin: the same in every piece
        let same = sum([1, u64::from(r.collapsed), right]);
        let place = r.place.and_then(|p| p.parent);
        let head = sum([
            id_bytes(&r.start),
            same,
            place.as_ref().map_or(0, id_bytes),
            r.prov.as_ref().map_or(0, id_bytes),
        ]);
        let listed = head.saturating_add(varint(r.len));
        self.runs = self.runs.saturating_add(1);
        self.heads = self.heads.saturating_add(listed);
        let Some(bytes) = r.text_bytes else {
            self.most_runs = self.most_runs.saturating_add(1);
            self.most = self.most.saturating_add(listed);
            return;
        };
        self.live = self.live.saturating_add(1);
        self.texts = self.texts.saturating_add(prefixed(bytes));
        self.most_runs = self.most_runs.saturating_add(r.len);
        self.most_live = self.most_live.saturating_add(r.len.div_ceil(2));
        self.most = sum([
            self.most,
            head,
            same.saturating_mul(r.len.saturating_sub(1)),
            later_ids(&r.start, r.len),
            r.prov.as_ref().map_or(0, |p| later_ids(p, r.len)),
            length_charge(r.len, bytes),
            bytes,
        ]);
    }

    /// At least the sums of a root these counters bound, its ceiling included: every ID at the
    /// widest, every run with all it may hold, every live character charged as [`RootSums::run`]
    /// charges the ones after a run's first. O(1), from counters.
    pub fn at_most(c: &RootCounts) -> RootSums {
        let elem = if c.placed { c.id } else { 0 };
        let same = 2u64.saturating_add(elem);
        let heads = sum([c.id, same, elem, c.len])
            .saturating_mul(c.runs)
            .saturating_add(c.prov_runs.saturating_mul(c.id));
        let prov = if c.prov_runs > 0 { c.id } else { 0 };
        let later = sum([c.id, same, prov]).saturating_mul(c.live);
        let texts = c
            .runs
            .saturating_mul(varint(c.bytes))
            .saturating_add(c.bytes);
        RootSums {
            runs: c.runs,
            live: c.runs,
            heads,
            texts,
            most_runs: c.runs.saturating_add(c.live),
            most_live: c.live,
            // each run's own 1 of its lengths' charge is in `runs`
            most: sum([
                heads,
                later,
                length_charge(c.live, c.bytes),
                c.runs,
                c.bytes,
            ]),
        }
    }

    /// Its section's body behind its length: the run count and the heads behind theirs, then the
    /// text count and the texts.
    pub fn growing(&self) -> Growing {
        let heads = varint(self.runs).saturating_add(self.heads);
        // the heads' own length is taken over the texts as well, which only makes it longer
        let most = varint(self.most_runs).saturating_add(self.most);
        Growing {
            now: prefixed(sum([prefixed(heads), varint(self.live), self.texts])),
            most: prefixed(prefixed(most).saturating_add(varint(self.most_live))),
        }
    }
}

fn root_growing(root: &CheckpointRoot) -> Growing {
    let mut sums = RootSums::default();
    for r in &root.runs {
        sums.run(&RunShape::from(r));
    }
    sums.growing()
}

/// A log record's content section behind its length.
fn content_growing(body: &Body) -> Growing {
    let now = crate::codec::body::content_len(body) as u64;
    // the text inserts' share of it, as it is and at its ceiling
    let (mut held, mut most) = (0u64, 0u64);
    let inserts = body
        .runs
        .iter()
        .flat_map(|r| &r.segments)
        .filter_map(|s| match s {
            Segment::TextInsert(t) => Some(t),
            _ => None,
        });
    for t in inserts {
        let mut pieces = 0u64;
        held = held.saturating_add(varint(t.content.len() as u64));
        for p in &t.content {
            match p {
                ContentPiece::Text(s) => {
                    let (n, bytes) = (s.chars().count() as u64, s.len() as u64);
                    pieces = pieces.saturating_add(n);
                    held = sum([held, 1, prefixed(bytes)]);
                    // a tag and a length a piece; of two characters one is erased by then, and
                    // its byte pays for one of the four. A length past 127 bytes takes a byte
                    // more and stands for 32 characters or more, whose tags such a piece leaves
                    // unused
                    let tags = n.saturating_mul(2).saturating_sub(n / 2);
                    most = sum([most, tags, bytes]);
                }
                ContentPiece::Purged(n) => {
                    let piece = varint(*n).saturating_add(1);
                    pieces = pieces.saturating_add(1);
                    held = held.saturating_add(piece);
                    most = most.saturating_add(piece);
                }
            }
        }
        most = most.saturating_add(varint(pieces));
    }
    Growing {
        now: prefixed(now),
        most: prefixed(now.saturating_sub(held).saturating_add(most)),
    }
}

/// A document's widest numbers, for what a change can add ([`change_adds`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Widest {
    /// The bytes of its widest ID.
    pub id: u64,
    /// The bytes of its longest run's length: of its count of events.
    pub len: u64,
    /// Its agents.
    pub agents: u64,
}

impl Widest {
    /// The head of a deleted run, which any insert may split in two: an ID, a right origin and a
    /// provenance root, the flags bytes and a length.
    fn dead(&self) -> u64 {
        sum([self.id.saturating_mul(3), 2, self.len])
    }
}

/// What changes can add to a document's record 1 ([`change_adds`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Adds {
    /// To the ceiling of its text part: the changes in its list, and their text.
    pub text: u64,
    /// To its list and map roots' sections. 0 for changes that write none.
    pub sections: u64,
}

/// At least what the changes `body` holds, taken by a document, can add to the ceiling of its
/// checkpoint, now or once they have settled, `w` the document's numbers with them. The names,
/// counts and lengths around the roots and the sections aren't in it, nor the compacted prefixes,
/// nor what a tree's op writes (`ckpt::op_adds` says why). O(segments).
///
/// - A change: its entry in the list, its digest there.
/// - An insert: each character as [`RootSums::run`] charges it, collapsed too; its run's placement;
///   the run it may split, a live one (one more length, a placement) or a deleted one (a head);
///   and one more run for each piece of its content and provenance.
/// - A delete or a purge: its entry alone. It leaves pieces of runs charged before, as the module's
///   proof has it.
/// - A list or map op: the encoder's own sizes of the rows it writes (`ckpt::op_adds`).
///   A purge erases text alone, so a section's bytes are its ceiling.
pub fn change_adds(body: &Body, w: &Widest) -> Adds {
    let mut adds = Adds::default();
    let bytes = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
    for run in &body.runs {
        let events = run.segments.iter().map(Segment::len);
        let events = events.fold(0, u64::saturating_add);
        let last = run.seq.get().saturating_add(events);
        let own = varint(run.agent.get()).saturating_add(varint(last));
        let lamport = varint(run.lamport.get().saturating_add(events));
        let parents = run.parents.iter().map(id_bytes);
        adds.text = sum([
            adds.text,
            own,
            varint(events),
            lamport,
            // its agent's own last event may be a parent the record leaves out
            varint(run.parents.len() as u64).saturating_add(1),
            parents.fold(w.id, u64::saturating_add),
            w.len,
            33,
        ]);
        for s in &run.segments {
            if let Segment::TextInsert(t) = s {
                adds.text = adds.text.saturating_add(insert_adds(t, own, w));
            } else {
                let row = super::ckpt::op_adds(s, bytes(w.id), bytes(w.len), bytes(lamport));
                adds.sections = adds.sections.saturating_add(row as u64);
            }
        }
    }
    adds
}

/// [`change_adds`] of one text insert, `own` the widest ID of its characters.
fn insert_adds(t: &TextInsert, own: u64, w: &Widest) -> u64 {
    let right = match &t.right {
        RightOrigin::Elem(e) => id_bytes(e),
        RightOrigin::End => 0,
    };
    let left = match &t.left {
        LeftOrigin::Elem(e) => id_bytes(e),
        LeftOrigin::Start => 0,
    };
    let last_root = |p: &ProvPiece| {
        let seq = |e: EventId| e.seq.get().saturating_add(p.len);
        p.root
            .map_or(0, |e| varint(e.agent.get()).saturating_add(varint(seq(e))))
    };
    let prov = t.provenance.iter().map(last_root).max().unwrap_or(0);
    let bytes = t.content.iter().fold(0u64, |n, p| match p {
        ContentPiece::Text(s) => n.saturating_add(s.len() as u64),
        ContentPiece::Purged(_) => n,
    });
    // the run it may split, and one more boundary between two pieces
    let more = |n: usize| (n as u64).saturating_sub(1);
    let splits = sum([1, more(t.provenance.len()), more(t.content.len())]);
    let split = w.dead().saturating_add(1);
    sum([
        sum([own, 2, right, prov]).saturating_mul(t.len),
        length_charge(t.len, bytes),
        bytes,
        left.max(right),
        split.saturating_mul(splits),
    ])
}

/// The ceiling of a record of `len` bytes at `epoch` that holds the growing parts `parts`: every
/// other byte of it stays, or goes.
pub fn record_ceiling(len: u64, epoch: Epoch, parts: impl IntoIterator<Item = Growing>) -> u64 {
    // the frame but for the body's length: magic, format, engine, epoch, kind, checksum
    let frame = sum([
        STORE_MAGIC.len() as u64,
        2,
        ENGINE_NAME.len() as u64,
        varint(epoch.get()),
        1,
        4,
    ]);
    let framed = len.saturating_sub(frame);
    let body = (1..=10u64)
        .map(|k| framed.saturating_sub(k))
        .find(|b| prefixed(*b) == framed)
        .unwrap_or(framed);
    let (now, most) = parts.into_iter().fold((0u64, 0u64), |(now, most), p| {
        (now.saturating_add(p.now), most.saturating_add(p.most))
    });
    let most = body.saturating_sub(now).saturating_add(most);
    frame.saturating_add(prefixed(most))
}

/// The most bytes `rec`, `len` bytes as encoded, can take after any purges: its ceiling (see the
/// module's proof). A record with no text a purge erases stays as long as it is.
pub fn after_purges(rec: &Record, len: usize) -> u64 {
    let (len, epoch) = (len as u64, rec.header.epoch);
    match &rec.body {
        RecordBody::Log { body, .. } | RecordBody::StampedLog { body, .. } => {
            record_ceiling(len, epoch, [content_growing(body)])
        }
        body => match body.checkpoint() {
            Some(c) => record_ceiling(len, epoch, c.roots.iter().map(root_growing)),
            None => len,
        },
    }
}

/// What the text roots of checkpoint `c` hold, and may come to hold.
pub fn roots_growing(c: &Checkpoint) -> Vec<Growing> {
    c.roots.iter().map(root_growing).collect()
}

/// [`roots_growing`] of the checkpoint a writer's feed gives, with nothing written.
pub fn feed_growing<F: CkptFeed>(feed: &F) -> Result<Vec<Growing>, F::Error> {
    let mut out = Vec::with_capacity(feed.roots());
    for i in 0..feed.roots() {
        let mut sums = RootSums::default();
        feed.runs(i, &mut |r| sums.run(&RunShape::from(r)))?;
        out.push(sums.growing());
    }
    Ok(out)
}

/// The ceiling of `entry`, one record as a store holds it (or as a writer is about to seal it: its
/// MAC's room is in its length). `entry` may be longer than `limits` allow, so a refusal can name
/// what it needs; every other bound and check is the decoder's. Its checksum is not computed for
/// a plain text checkpoint, whose runs are read one at a time and never held; any other record is
/// decoded.
pub fn of_entry(entry: &[u8], limits: &Limits) -> Result<u64, DecodeRefusal> {
    let room = limits
        .with_record_bytes(limits.record_bytes.max(entry.len()))
        .with_string_bytes_per_op(limits.string_bytes_per_op.max(entry.len()));
    let len = entry.len() as u64;
    if let Some((mut cur, _)) =
        CheckpointCursor::open(Entry::after_checksum(Untrusted(entry)), &room)?
    {
        let mut parts = Vec::new();
        while cur.next_root()?.is_some() {
            let mut sums = RootSums::default();
            while let Some(r) = cur.next_run()? {
                sums.run(&RunShape::from(&r));
            }
            parts.push(sums.growing());
        }
        let epoch = cur.epoch();
        if cur.finish()? == CursorEnd::Plain {
            return Ok(record_ceiling(len, epoch, parts));
        }
    }
    let recs = Codec::decode_records(Untrusted(entry), &room)?.into_vec();
    match recs.as_slice() {
        [rec] => Ok(after_purges(rec, entry.len())),
        _ => Err(DecodeRefusal::NonCanonical { at: 0 }),
    }
}

/// [`after_purges`] of `rec` as written at graph version `v` (`None`: its own), sized without being
/// sealed ([`super::ckpt::rewrite_len_at`]).
pub fn after_purges_at(rec: &Record, v: Option<GraphVersion>) -> u64 {
    after_purges(rec, super::ckpt::rewrite_len_at(rec, v))
}
