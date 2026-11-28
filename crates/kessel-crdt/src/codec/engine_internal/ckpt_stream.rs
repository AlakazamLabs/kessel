//! The streaming checkpoint reader: a text checkpoint's record read with its runs never materialised, so a
//! load's peak doesn't grow with the run count.
//!
//! Two readers, both built from the full decoder's own parse routines (`checkpoint.rs`:
//! `read_graph`, `read_root_head`, `open_text`, `read_run_head`, `text_count`,
//! `read_run_text`), so they check what it checks with the same refusals:
//!
//! - [`validate_entry`], the **validation pass** (the store's first pass over record 1): the full
//!   decoder's exact order, refusals and budget charges, building no runs. Its result is the
//!   checkpoint's [`CheckpointHead`] (the graph section and per root its counts). Anything that
//!   isn't one plain text checkpoint record goes to the full decoder as it is, so on every input
//!   it refuses exactly as the full decoder does (same refusal, same offset).
//! - [`CheckpointCursor`], the **build's reader**: the heads and the texts in step, one
//!   [`RunView`] at a time with its text a view of the input. It trusts no earlier pass: every
//!   count, length and the budget is enforced again, per run and cumulatively, with the same
//!   refusals ([`CheckpointCursor::next_part`] groups the runs into parts of at most
//!   [`PART_RUNS`] runs or [`PART_BYTES`] encoded bytes). Where an input has two faults, a head's
//!   and a later run's text, the cursor meets the text's first (the full decoder reads every head
//!   first): the same record refused, the offset and possibly the code differ. On a record the
//!   validation pass accepted it never refuses (`kessel-crdt` asserts that in debug builds).
//!
//! The full decoder (`Codec::decode_records`) stays the oracle: [`differential`] holds both
//! readers to it (the codec's tests, the tamper set and the `checkpoint_stream` fuzz target).

use crate::codec::checkpoint::{
    count_live, open_text, read_graph, read_root_head, read_run_head, read_run_text, root_count,
    section_skip, text_count, RunHead,
};
use crate::codec::cursor::{Budget, Reader};
use crate::codec::engine_internal::ckpt::read_after_text;
use crate::codec::id::{ApplyPos, Epoch, EventId};
use crate::codec::record::{grow_records, read_frame, sealed_checkpoint, Frame, KIND_CHECKPOINT};
use crate::codec::{
    Checkpoint, CheckpointChange, CheckpointFloor, CheckpointPrefix, CheckpointRoot, CheckpointRun,
    Codec, DecodeRefusal, Door, Limits, Placement, Record, RecordBody, Records, RightOrigin,
    Untrusted, CHECKPOINT_MAC_BYTES,
};

/// Most runs in one part ([`CheckpointCursor::next_part`]).
pub const PART_RUNS: usize = 4096;
/// Most encoded bytes (heads and texts) one part reads, past which it closes after the run that
/// crossed it.
pub const PART_BYTES: usize = 64 << 10;

/// A checkpoint's graph section: what the store's pass restores the graph from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphHead {
    /// The apply position it stands for.
    pub at: ApplyPos,
    /// The content bytes it says it holds.
    pub doc_bytes: u64,
    /// The compacted prefixes, strictly ascending by agent.
    pub prefixes: Vec<CheckpointPrefix>,
    /// The changes not in a prefix, strictly ascending by `(agent, seq)`.
    pub changes: Vec<CheckpointChange>,
    /// The tiered agents (graph section version 2).
    pub floor: CheckpointFloor,
    /// The section's version, its tag ([`Checkpoint::graph_version`]).
    pub version: crate::codec::checkpoint::GraphVersion,
}

/// One text root of a validated checkpoint: its name and counts, no runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootHead {
    /// The root's name.
    pub name: String,
    /// Its runs.
    pub runs: u64,
    /// Its live runs (with text).
    pub live: u64,
    /// Its collapsed runs.
    pub collapsed: u64,
    /// Its live runs' text, UTF-8 bytes.
    pub text_bytes: u64,
}

/// A validated text checkpoint's body, with no runs: never a checkpoint to lay out (the build
/// reads the runs through a [`CheckpointCursor`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointHead {
    /// The graph section.
    pub graph: GraphHead,
    /// The text roots, strictly ascending by name.
    pub roots: Vec<RootHead>,
}

impl CheckpointHead {
    /// The head of a fully decoded checkpoint (the oracle's side of [`differential`]).
    pub fn of(c: &Checkpoint) -> CheckpointHead {
        let roots = c
            .roots
            .iter()
            .map(|r| RootHead {
                name: r.name.clone(),
                runs: r.runs.len() as u64,
                live: r.runs.iter().filter(|x| x.text.is_some()).count() as u64,
                collapsed: r.runs.iter().filter(|x| x.collapsed).count() as u64,
                text_bytes: r
                    .runs
                    .iter()
                    .map(|x| x.text.as_ref().map_or(0, |t| t.len() as u64))
                    .fold(0, u64::saturating_add),
            })
            .collect();
        CheckpointHead {
            graph: GraphHead {
                at: c.at,
                doc_bytes: c.doc_bytes,
                prefixes: c.prefixes.clone(),
                changes: c.changes.clone(),
                floor: c.floor.clone(),
                version: c.graph_version,
            },
            roots,
        }
    }

    /// A checkpoint of this graph section and these roots with no runs (what the encoder writes for
    /// a head: never this head's checkpoint, so `encode::record` refuses it).
    pub(crate) fn with_no_runs(&self) -> Checkpoint {
        let g = &self.graph;
        Checkpoint::new(
            g.at,
            g.prefixes.clone(),
            g.changes.clone(),
            self.roots
                .iter()
                .map(|r| CheckpointRoot {
                    name: r.name.clone(),
                    runs: Vec::new(),
                })
                .collect(),
            g.doc_bytes,
        )
        .with_floor(g.floor.clone())
        .with_graph_version(g.version)
    }

    /// Its live text's UTF-8 bytes, every root.
    pub fn text_bytes(&self) -> u64 {
        self.roots
            .iter()
            .map(|r| r.text_bytes)
            .fold(0, u64::saturating_add)
    }

    /// Whether any root holds a collapsed run.
    pub fn any_collapsed(&self) -> bool {
        self.roots.iter().any(|r| r.collapsed > 0)
    }
}

/// One validated text checkpoint record: its header's epoch, its MAC and its head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedCheckpoint {
    /// The record header's epoch.
    pub epoch: Epoch,
    /// The record's MAC (its payload's last bytes).
    pub mac: [u8; CHECKPOINT_MAC_BYTES],
    /// The body, no runs.
    pub head: CheckpointHead,
}

/// What [`validate_entry`] gives: one plain text checkpoint record, validated with no runs built,
/// or anything else decoded in full by the full decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Validated {
    /// One text checkpoint record (no structured sections), the whole input.
    Checkpoint(ValidatedCheckpoint),
    /// Anything else, as `Codec::decode_records` decodes it.
    Records(Records),
}

/// Whether `input` frames as one text checkpoint record with no structured sections after its
/// roots: framing and section lengths only, nothing decoded (a wrong guess costs a full decode,
/// never a different answer: [`validate_entry`] checks everything either way).
fn probe_plain(input: &[u8], limits: &Limits) -> bool {
    let probe = || -> Result<bool, DecodeRefusal> {
        let mut r = Reader::new(input, 0);
        let mut f = read_frame(input, &mut r, 0, limits, true)?;
        if f.kind != KIND_CHECKPOINT || r.remaining() != 0 {
            return Ok(false);
        }
        let mut sealed = sealed_checkpoint(&mut f)?;
        section_skip(&mut sealed)?;
        let nr = sealed.varint()?;
        for _ in 0..nr {
            let n = usize::try_from(sealed.varint()?).map_err(|_| DecodeRefusal::Amplification)?;
            sealed.bytes(n)?;
            sealed.u8()?;
            sealed.varint()?;
            let bl = usize::try_from(sealed.varint()?).map_err(|_| DecodeRefusal::Amplification)?;
            sealed.bytes(bl)?;
        }
        Ok(sealed.remaining() == 0)
    };
    probe().unwrap_or(false)
}

/// Record 1 for a load's first pass: one plain text checkpoint record checked
/// in the full decoder's exact order, refusals and budget charges with no run built
/// ([`Validated::Checkpoint`]); anything else through the full decoder ([`Validated::Records`]).
/// Refuses exactly as `Codec::decode_records` does, on every input.
pub fn validate_entry(entry: Untrusted<'_>, limits: &Limits) -> Result<Validated, DecodeRefusal> {
    let input = entry.0;
    if probe_plain(input, limits) {
        if let Some(v) = validate_plain(input, limits)? {
            return Ok(Validated::Checkpoint(v));
        }
    }
    Codec::decode_records(entry, limits).map(Validated::Records)
}

/// The full decoder's path over one checkpoint record, building no runs: `None` where the input
/// turns out not to be one plain text checkpoint (the caller decodes it in full; every check made
/// up to there is the full decoder's own, so a refusal here is its refusal).
fn validate_plain(
    input: &[u8],
    limits: &Limits,
) -> Result<Option<ValidatedCheckpoint>, DecodeRefusal> {
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = Reader::new(input, 0);
    if r.remaining() == 0 {
        return Ok(None);
    }
    grow_records(0, 0, input.len(), &mut budget)?;
    let mut f = read_frame(input, &mut r, 0, limits, false)?;
    if f.kind != KIND_CHECKPOINT {
        return Ok(None);
    }
    let mut sealed = sealed_checkpoint(&mut f)?;
    let (head, g) = validate_body(&mut sealed, limits, &mut budget)?;
    if read_after_text(&mut sealed, limits, &mut budget)?.is_some() {
        return Ok(None);
    }
    // THE CHECKPOINT CANON, at the full decoder's point
    let text = head
        .roots
        .iter()
        .map(|r| r.text_bytes)
        .fold(0, u64::saturating_add);
    crate::codec::checkpoint::canon(&g, Some(text))?;
    sealed.finish()?;
    let mac = mac_of(&mut f)?;
    f.body.finish()?;
    if r.remaining() != 0 {
        return Ok(None);
    }
    Ok(Some(ValidatedCheckpoint {
        epoch: f.epoch,
        mac,
        head,
    }))
}

fn mac_of(f: &mut Frame<'_>) -> Result<[u8; CHECKPOINT_MAC_BYTES], DecodeRefusal> {
    let at = f.body.offset();
    <[u8; CHECKPOINT_MAC_BYTES]>::try_from(f.body.bytes(CHECKPOINT_MAC_BYTES)?)
        .map_err(|_| DecodeRefusal::Truncated { at })
}

/// `read_checkpoint` with no run built: per root, every head (counting), then every live run's
/// text against its head read again (the heads aren't kept), the budget charged as the full
/// decode charges it (the run list at its size, each text at its length). With what the canon
/// judges of its graph section (the caller calls it once the record's body is read).
fn validate_body(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<(CheckpointHead, crate::codec::checkpoint::GraphCanon), DecodeRefusal> {
    let (at, doc_bytes, prefixes, changes, floor, version, g) = read_graph(r, limits, budget)?;
    let nr = root_count(r)?;
    budget.charge_vec::<CheckpointRoot>(nr)?;
    let mut roots: Vec<RootHead> = Vec::with_capacity(nr);
    for _ in 0..nr {
        let (name, mut body) =
            read_root_head(r, roots.last().map(|p| p.name.as_str()), limits, budget)?;
        let (mut st, k) = open_text(&mut body)?;
        budget.charge_vec::<CheckpointRun>(k)?;
        let heads = st.clone();
        let (mut live, mut collapsed) = (0u64, 0u64);
        for _ in 0..k {
            let h = read_run_head(&mut st)?;
            live = count_live(live, &h)?;
            collapsed = collapsed.saturating_add(u64::from(h.collapsed));
        }
        st.finish()?;
        let (nt, tat) = text_count(&mut body)?;
        if nt as u64 != live {
            return Err(DecodeRefusal::NonCanonical { at: tat });
        }
        let mut again = heads;
        let mut text_bytes = 0u64;
        for _ in 0..k {
            let h = read_run_head(&mut again)?;
            if h.live {
                text_bytes = text_bytes
                    .saturating_add(read_run_text(&mut body, h.len, limits, budget)?.len() as u64);
            }
        }
        body.finish()?;
        roots.push(RootHead {
            name: String::from(name),
            runs: k as u64,
            live,
            collapsed,
            text_bytes,
        });
    }
    Ok((
        CheckpointHead {
            graph: GraphHead {
                at,
                doc_bytes,
                prefixes,
                changes,
                floor,
                version,
            },
            roots,
        },
        g,
    ))
}

/// **Test plants only, never a load's** (the plant turning validation off): a text checkpoint record's head read with its texts and everything after its
/// heads unchecked: the framing (its checksum), the graph section, each root's name and run heads
/// (counted), the MAC's bytes. Each root's text bytes are not read: the first root is given the
/// graph section's content bytes, so the store's check on them passes and a load's build must
/// catch what validation would have. `None` where any of that doesn't read.
pub fn head_unchecked(entry: Untrusted<'_>, limits: &Limits) -> Option<ValidatedCheckpoint> {
    let input = entry.0;
    let mut budget = Budget::for_input(input.len(), limits);
    let mut r = Reader::new(input, 0);
    let mut f = read_frame(input, &mut r, 0, limits, false).ok()?;
    if f.kind != KIND_CHECKPOINT {
        return None;
    }
    let mut sealed = sealed_checkpoint(&mut f).ok()?;
    let (at, doc_bytes, prefixes, changes, floor, version, _) =
        read_graph(&mut sealed, limits, &mut budget).ok()?;
    let nr = root_count(&mut sealed).ok()?;
    let mut roots: Vec<RootHead> = Vec::new();
    for _ in 0..nr {
        let (name, mut body) = read_root_head(
            &mut sealed,
            roots.last().map(|p| p.name.as_str()),
            limits,
            &mut budget,
        )
        .ok()?;
        let (mut st, k) = open_text(&mut body).ok()?;
        let (mut live, mut collapsed) = (0u64, 0u64);
        for _ in 0..k {
            let h = read_run_head(&mut st).ok()?;
            live = live.saturating_add(u64::from(h.live));
            collapsed = collapsed.saturating_add(u64::from(h.collapsed));
        }
        let text_bytes = if roots.is_empty() { doc_bytes } else { 0 };
        roots.push(RootHead {
            name: String::from(name),
            runs: k as u64,
            live,
            collapsed,
            text_bytes,
        });
    }
    let mac = mac_of(&mut f).ok()?;
    Some(ValidatedCheckpoint {
        epoch: f.epoch,
        mac,
        head: CheckpointHead {
            graph: GraphHead {
                at,
                doc_bytes,
                prefixes,
                changes,
                floor,
                version,
            },
            roots,
        },
    })
}

/// A record's bytes for a [`CheckpointCursor`].
#[derive(Clone, Copy, Debug)]
pub struct Entry<'a> {
    bytes: &'a [u8],
    crc_known: bool,
}

impl<'a> Entry<'a> {
    /// Bytes whose checksum the cursor computes, where the full decoder does.
    pub fn new(bytes: Untrusted<'a>) -> Entry<'a> {
        Entry {
            bytes: bytes.0,
            crc_known: false,
        }
    }

    /// Bytes carrying their own trailing checksum ([`Record::checksum_ok`], computed here), so a
    /// cursor over the whole input doesn't compute it again; `None` if it is wrong.
    pub fn checked(bytes: Untrusted<'a>) -> Option<Entry<'a>> {
        Record::checksum_ok(bytes.0).then_some(Entry {
            bytes: bytes.0,
            crc_known: true,
        })
    }

    /// Bytes whose trailing checksum the caller has just checked ([`Record::checksum_ok`] on
    /// exactly these bytes: a load's replay, which reads record 1 back and checks it so before
    /// its MAC), so no cursor over them computes it again. A wrong claim
    /// skips the checksum, nothing else.
    pub fn after_checksum(bytes: Untrusted<'a>) -> Entry<'a> {
        Entry {
            bytes: bytes.0,
            crc_known: true,
        }
    }

    /// The bytes.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

/// One run of a checkpoint's text root, its text a view of the record's bytes: a
/// [`CheckpointRun`] borrowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunView<'a> {
    /// The first element.
    pub start: EventId,
    /// Elements (≥ 1).
    pub len: u64,
    /// The first element's explicit placement, if any.
    pub place: Option<Placement>,
    /// The right origin of every element.
    pub right: RightOrigin,
    /// The first element's provenance root, if any.
    pub prov: Option<EventId>,
    /// The text when live.
    pub text: Option<&'a str>,
    /// Collapsed.
    pub collapsed: bool,
    /// Collapsed-flags bit 0.
    pub left_child: bool,
    /// Collapsed-flags bit 1.
    pub right_child: bool,
}

impl RunView<'_> {
    /// The run, owned.
    pub fn to_run(&self) -> CheckpointRun {
        CheckpointRun {
            start: self.start,
            len: self.len,
            place: self.place,
            right: self.right,
            prov: self.prov,
            text: self.text.map(String::from),
            collapsed: self.collapsed,
            left_child: self.left_child,
            right_child: self.right_child,
        }
    }

    fn of(h: RunHead, text: Option<&str>) -> RunView<'_> {
        RunView {
            start: h.start,
            len: h.len,
            place: h.place,
            right: h.right,
            prov: h.prov,
            text,
            collapsed: h.collapsed,
            left_child: h.left_child,
            right_child: h.right_child,
        }
    }
}

/// How a cursor's record ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CursorEnd {
    /// One plain text checkpoint record, the whole input, every byte checked.
    Plain,
    /// Structured sections after the roots, or more input after the record: not this reader's
    /// (the caller decodes it in full).
    NotPlain,
}

/// A text root being read: its heads and its texts in step.
#[derive(Debug)]
struct RootCur<'a> {
    st: Reader<'a>,
    body: Reader<'a>,
    k: usize,
    done: usize,
    live: u64,
    nt: usize,
    tat: usize,
}

/// The build's reader over one text checkpoint record (see the module note). Pull it root by root
/// ([`CheckpointCursor::next_root`]) and run by run ([`CheckpointCursor::next_run`], or part by
/// part with [`CheckpointCursor::next_part`]), then [`CheckpointCursor::finish`]: a root not read
/// to its end is read (and checked) to it when the next one is asked for, and every root by
/// `finish`. Holds no run: its memory is a few readers and counters.
#[derive(Debug)]
pub struct CheckpointCursor<'a> {
    limits: Limits,
    budget: Budget,
    frame: Frame<'a>,
    sealed: Reader<'a>,
    after: usize,
    roots_left: usize,
    prev: Option<&'a str>,
    root: Option<RootCur<'a>>,
    /// what the canon judges of the graph section, and the live run texts' bytes read so far:
    /// [`crate::codec::checkpoint::canon`] runs in [`CheckpointCursor::finish`], at the full decoder's
    /// point
    canon: crate::codec::checkpoint::GraphCanon,
    text_bytes: u64,
}

impl<'a> CheckpointCursor<'a> {
    /// Open `entry`: its framing (the checksum unless [`Entry::checked`] found it), its graph
    /// section and its root count, charged as the full decoder charges them. `None` when it isn't
    /// a checkpoint record (nothing, or another kind).
    pub fn open(
        entry: Entry<'a>,
        limits: &Limits,
    ) -> Result<Option<(CheckpointCursor<'a>, GraphHead)>, DecodeRefusal> {
        let input = entry.bytes;
        let mut budget = Budget::for_input(input.len(), limits);
        let mut r = Reader::new(input, 0);
        if r.remaining() == 0 {
            return Ok(None);
        }
        grow_records(0, 0, input.len(), &mut budget)?;
        let mut frame = read_frame(input, &mut r, 0, limits, entry.crc_known)?;
        if frame.kind != KIND_CHECKPOINT {
            return Ok(None);
        }
        let mut sealed = sealed_checkpoint(&mut frame)?;
        let (at, doc_bytes, prefixes, changes, floor, version, canon) =
            read_graph(&mut sealed, limits, &mut budget)?;
        let nr = root_count(&mut sealed)?;
        budget.charge_vec::<CheckpointRoot>(nr)?;
        let cur = CheckpointCursor {
            limits: *limits,
            budget,
            frame,
            sealed,
            after: r.remaining(),
            roots_left: nr,
            prev: None,
            root: None,
            canon,
            text_bytes: 0,
        };
        Ok(Some((
            cur,
            GraphHead {
                at,
                doc_bytes,
                prefixes,
                changes,
                floor,
                version,
            },
        )))
    }

    /// The next text root's name and run count (the one before read to its end and checked), or
    /// `None` after the last.
    pub fn next_root(&mut self) -> Result<Option<(&'a str, u64)>, DecodeRefusal> {
        while self.next_run()?.is_some() {}
        if self.roots_left == 0 {
            return Ok(None);
        }
        self.roots_left = self.roots_left.saturating_sub(1);
        let (name, mut body) =
            read_root_head(&mut self.sealed, self.prev, &self.limits, &mut self.budget)?;
        self.prev = Some(name);
        let (st, k) = open_text(&mut body)?;
        self.budget.charge_vec::<CheckpointRun>(k)?;
        // the content part's count, read where the full decoder reads it (after the heads'
        // section) but before the heads: a value it bounds against the same bytes
        let (nt, tat) = text_count(&mut body)?;
        self.root = Some(RootCur {
            st,
            body,
            k,
            done: 0,
            live: 0,
            nt,
            tat,
        });
        Ok(Some((name, k as u64)))
    }

    /// The current root's next run, its text from the content part in step; `None` at its end,
    /// once its heads and texts are each read to their end and the counts agree.
    pub fn next_run(&mut self) -> Result<Option<RunView<'a>>, DecodeRefusal> {
        let Some(c) = self.root.as_mut() else {
            return Ok(None);
        };
        if c.done >= c.k {
            c.st.finish()?;
            if c.nt as u64 != c.live {
                return Err(DecodeRefusal::NonCanonical { at: c.tat });
            }
            c.body.finish()?;
            self.root = None;
            return Ok(None);
        }
        let h = read_run_head(&mut c.st)?;
        c.live = count_live(c.live, &h)?;
        // cumulative: a live run past the texts' count is refused at the run that crosses it
        if c.live > c.nt as u64 {
            return Err(DecodeRefusal::NonCanonical { at: c.tat });
        }
        let text = if h.live {
            let t = read_run_text(&mut c.body, h.len, &self.limits, &mut self.budget)?;
            self.text_bytes = self.text_bytes.saturating_add(t.len() as u64);
            Some(t)
        } else {
            None
        };
        c.done = c.done.saturating_add(1);
        Ok(Some(RunView::of(h, text)))
    }

    /// The current root's next part into `out` (cleared first): runs until [`PART_RUNS`] of them,
    /// or until one takes the part's encoded bytes to [`PART_BYTES`] or past, or the root's end.
    /// `false` (and `out` empty) at the root's end.
    pub fn next_part(&mut self, out: &mut Vec<RunView<'a>>) -> Result<bool, DecodeRefusal> {
        out.clear();
        let Some(c) = self.root.as_ref() else {
            return Ok(false);
        };
        let from = c.st.offset().saturating_add(c.body.offset());
        while out.len() < PART_RUNS {
            let Some(v) = self.next_run()? else { break };
            out.push(v);
            let read = self.root.as_ref().map_or(0, |c| {
                c.st.offset()
                    .saturating_add(c.body.offset())
                    .saturating_sub(from)
            });
            if read >= PART_BYTES {
                break;
            }
        }
        Ok(!out.is_empty())
    }

    /// Every root read to its end, then the rest of the record checked as the full decoder checks
    /// it: what follows the roots, the MAC's bytes, nothing after them.
    pub fn finish(mut self) -> Result<CursorEnd, DecodeRefusal> {
        while self.next_root()?.is_some() {}
        if read_after_text(&mut self.sealed, &self.limits, &mut self.budget)?.is_some() {
            return Ok(CursorEnd::NotPlain);
        }
        // THE CHECKPOINT CANON, at the full decoder's point: the graph handed out at
        // `open` is judged here, once the whole record is read
        crate::codec::checkpoint::canon(&self.canon, Some(self.text_bytes))?;
        self.sealed.finish()?;
        mac_of(&mut self.frame)?;
        self.frame.body.finish()?;
        Ok(if self.after == 0 {
            CursorEnd::Plain
        } else {
            CursorEnd::NotPlain
        })
    }
}

/// A cursor's whole read, part by part, owned: (graph, roots, end), `None` for no checkpoint.
pub type Collected = Option<(GraphHead, Vec<CheckpointRoot>, CursorEnd)>;

/// Read `entry` whole through a [`CheckpointCursor`], part by part, and own what it gives.
pub fn collect(entry: Entry<'_>, limits: &Limits) -> Result<Collected, DecodeRefusal> {
    let Some((mut cur, graph)) = CheckpointCursor::open(entry, limits)? else {
        return Ok(None);
    };
    let mut roots = Vec::new();
    let mut part = Vec::new();
    while let Some((name, _)) = cur.next_root()? {
        let mut runs = Vec::new();
        while cur.next_part(&mut part)? {
            runs.extend(part.iter().map(RunView::to_run));
        }
        roots.push(CheckpointRoot {
            name: String::from(name),
            runs,
        });
    }
    let end = cur.finish()?;
    Ok(Some((graph, roots, end)))
}

/// What [`differential`] saw on one input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiffSeen {
    /// The full decoder accepted one plain text checkpoint.
    pub plain: bool,
    /// The full decoder refused.
    pub refused: bool,
    /// Cursor reads that refused with another code than the full decoder's (two faults met in
    /// another order; see the module note).
    pub cursor_code_differs: u32,
}

/// The one plain text checkpoint `rs` is, if it is one.
fn one_plain(rs: &Records) -> Option<&Record> {
    match rs.as_slice() {
        [one] if matches!(one.body, RecordBody::Checkpoint(_)) => Some(one),
        _ => None,
    }
}

/// Both readers against the full decoder (the oracle) on `input`, a store entry:
/// - [`validate_entry`] refuses exactly as the full decoder (the same refusal, offset included),
///   and where it accepts gives the head of what the full decoder gives (epoch and MAC too);
/// - a [`CheckpointCursor`] (computing the checksum, and over [`Entry::checked`] bytes) gives,
///   part by part, exactly the full decode's runs on an accepted plain checkpoint; refuses or
///   says not-plain wherever the full decoder refuses; never refuses or says not-plain on an
///   accepted plain checkpoint, nor says plain on anything else.
///
/// `Err` names the first disagreement. Never the input's bytes.
pub fn differential(input: &[u8], limits: &Limits) -> Result<DiffSeen, String> {
    let full = Codec::decode_records(Untrusted(input), limits);
    let mut seen = DiffSeen {
        plain: full.as_ref().ok().and_then(one_plain).is_some(),
        refused: full.is_err(),
        cursor_code_differs: 0,
    };
    match (&full, validate_entry(Untrusted(input), limits)) {
        (Err(a), Err(b)) if *a == b => {}
        (Ok(rs), Ok(Validated::Records(v))) if *rs == v && one_plain(rs).is_none() => {}
        (Ok(rs), Ok(Validated::Checkpoint(v))) => {
            let Some(rec) = one_plain(rs) else {
                return Err("validation: a checkpoint where the oracle has no plain one".into());
            };
            let RecordBody::Checkpoint(c) = &rec.body else {
                return Err("validation: unreachable".into());
            };
            if v.head != CheckpointHead::of(c) || v.epoch != rec.header.epoch || v.mac != rec.mac {
                return Err("validation: its head, epoch or MAC differs from the oracle's".into());
            }
        }
        (Ok(rs), Ok(Validated::Records(_))) if one_plain(rs).is_some() => {
            return Err("validation: a plain checkpoint left to the full decoder".into())
        }
        (a, b) => {
            return Err(format!(
                "validation: oracle {:?} vs validation {:?}",
                a.as_ref().map(|_| "ok").map_err(DecodeRefusal::code),
                b.as_ref().map(|_| "ok").map_err(DecodeRefusal::code)
            ))
        }
    }
    let entries = [
        Some(Entry::new(Untrusted(input))),
        Entry::checked(Untrusted(input)),
    ];
    for entry in entries.into_iter().flatten() {
        let got = collect(entry, limits);
        match (&full, got) {
            (Ok(rs), Ok(Some((g, roots, end)))) => match (one_plain(rs).map(|r| &r.body), end) {
                (Some(RecordBody::Checkpoint(c)), CursorEnd::Plain) => {
                    if g.at != c.at
                        || g.doc_bytes != c.doc_bytes
                        || g.prefixes != c.prefixes
                        || g.changes != c.changes
                        || g.floor != c.floor
                        || roots != c.roots
                    {
                        return Err("cursor: its runs differ from the oracle's".into());
                    }
                }
                (Some(_), _) => {
                    return Err("cursor: an accepted plain checkpoint read as not plain".into())
                }
                (None, CursorEnd::Plain) => {
                    return Err("cursor: plain where the oracle has no plain checkpoint".into())
                }
                (None, CursorEnd::NotPlain) => {}
            },
            (Ok(rs), Ok(None)) => {
                if one_plain(rs).is_some() {
                    return Err("cursor: no checkpoint where the oracle has one".into());
                }
            }
            (Ok(_), Err(e)) => {
                return Err(format!(
                    "cursor: refused ({}) what the oracle accepted",
                    e.code()
                ))
            }
            (Err(_), Ok(Some((_, _, CursorEnd::Plain)))) => {
                return Err("cursor: accepted a plain checkpoint the oracle refused".into())
            }
            (Err(_), Ok(_)) => {}
            (Err(a), Err(b)) => {
                if a.code() != b.code() {
                    seen.cursor_code_differs = seen.cursor_code_differs.saturating_add(1);
                }
            }
        }
    }
    Ok(seen)
}
