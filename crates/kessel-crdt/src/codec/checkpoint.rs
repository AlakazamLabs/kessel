//! The checkpoint record (kind `0x02`): a document's state at an apply position, so that **a
//! checkpoint plus the log records after it loads to the same state as every record from the
//! start**. Its sections:
//!
//! - **One root section per root** (name, kind, kind version, length-prefixed body).
//!   An unknown kind or a newer kind version is `E165` at the section, never skipped.
//!
//! The codec checks bounds and canonical form only; `kessel-crdt` checks that the graph and the
//! trees it describes are well formed, as it does for log records.

use crate::codec::body::{event_id, js_run, write_id};
use crate::codec::cursor::{Budget, Reader, Writer};
use crate::codec::id::{AgentId, ApplyPos, EventId, Lamport, Seq};
use crate::codec::{DecodeRefusal, Limits, RightOrigin, Side};

/// Least encoded sizes (KN2).
pub(crate) const MIN_CHANGE_BYTES: usize = 7; // agent, seq, len, lamport, 0 parents, at, digest flag
pub(crate) const MIN_RUN_BYTES: usize = 4; // agent, seq, len, flags
const MIN_PARENT_BYTES: usize = 2;
const MIN_TEXT_BYTES: usize = 2;

/// Run flags.
pub(crate) const R_LIVE: u8 = 0x01;
pub(crate) const R_EXPLICIT: u8 = 0x02;
pub(crate) const R_SIDE_LEFT: u8 = 0x04;
pub(crate) const R_PARENT_ELEM: u8 = 0x08;
pub(crate) const R_RIGHT_ELEM: u8 = 0x10;
pub(crate) const R_PROVENANCE: u8 = 0x20;
pub(crate) const R_COLLAPSED: u8 = 0x40;
/// Every run flag; `0x80` is unknown (`E165`).
const R_ALL: u8 = 0x7f;
/// A collapsed run's collapsed-flags byte, after its flags. Bit 0: its
/// first element has a left child below C; bit 1: its last element has a right child below C.
/// The other bits are reserved (`E165`).
pub(crate) const C_LEFT_CHILD: u8 = 0x01;
pub(crate) const C_RIGHT_CHILD: u8 = 0x02;
const C_ALL: u8 = C_LEFT_CHILD | C_RIGHT_CHILD;

/// The graph section's tag (version 1: no floor; written only where its callers say:
/// [`write_checkpoint_at`]).
pub(crate) const SEC_GRAPH: u8 = 0x01;
/// The graph section's tag, version 2: with the floor; the one this codec writes under a
/// header carrying `CHECKPOINT_FLOOR`.
pub(crate) const SEC_GRAPH_FLOOR: u8 = 0x02;
/// The graph section's tag, version 3: version 2's layout in the
/// single-replica compacted form (every agent the single-replica writer tiers is in the floor).
pub(crate) const SEC_GRAPH_SR: u8 = 0x03;
pub(crate) const SEC_GRAPH_SR_TIERED: u8 = 0x04;
/// Root section kinds.
pub(crate) const KIND_TEXT: u8 = 0x01;
/// The text section's version this codec reads and writes.
pub(crate) const TEXT_VERSION: u64 = 1;
/// Least encoded size of a root section and of a prefix.
pub(crate) const MIN_SECTION_BYTES: usize = 5; // name (2), kind, version, body_len
pub(crate) const MIN_PREFIX_BYTES: usize = 40; // agent, next, changes, max_at, count 1 + a pair (2), 32, flag, flags
/// Least encoded size of a floor entry: agent, next, top lamport.
pub(crate) const MIN_FLOOR_BYTES: usize = 3;
/// Most `recent` pairs a prefix may hold (the engine keeps fewer: `RECENT`).
pub const MAX_RECENT: u64 = 64;
/// Prefix flags.
pub(crate) const P_TOP_IN_COMPACTED_FRONTIER: u8 = 0x01;
pub(crate) const P_TOP_IN_FRONTIER: u8 = 0x02;
/// Floor entry flags (version 4 only): ONE defined bit, its top at the head (a maximal event of the
/// compacted part, and in the frontier: a version 4 checkpoint compacts to the head, so the two are
/// one fact). The other seven bits are reserved, required zero: a set one is refused `UnknownField`
/// at the byte (a later writer's flag), as a prefix's unknown flag is.
pub(crate) const F_TOP_AT_HEAD: u8 = 0x01;

/// One change of the event graph, as a checkpoint keeps it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointChange {
    /// The author.
    pub agent: AgentId,
    /// The first seq.
    pub seq: Seq,
    /// Seqs it takes (≥ 1).
    pub len: u64,
    /// The first event's lamport.
    pub lamport: Lamport,
    /// The first event's parents, strictly ascending.
    pub parents: Vec<EventId>,
    /// The apply position of the change that brought it here.
    pub at: ApplyPos,
    /// Its keyed content digest, `None` once a purge erased it.
    pub content_digest: Option<[u8; 32]>,
}

impl CheckpointChange {
    /// A `CheckpointChange` with every field given (each as its field says).
    pub fn new(
        agent: AgentId,
        seq: Seq,
        len: u64,
        lamport: Lamport,
        parents: Vec<EventId>,
        at: ApplyPos,
        content_digest: Option<[u8; 32]>,
    ) -> CheckpointChange {
        CheckpointChange {
            agent,
            seq,
            len,
            lamport,
            parents,
            at,
            content_digest,
        }
    }
}

/// An element's explicit placement in its root's tree: a parent (`None`: the tree root) and
/// a side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    /// The parent.
    pub parent: Option<EventId>,
    /// The side.
    pub side: Side,
}

/// A run of a root's elements in list order: `len` consecutive IDs from `start`, all live or
/// all hidden. Its first element has `place` (`None`: the implicit right child of the element
/// before it, `start − 1`); every later element is the implicit right child of the one before.
/// Every element has right origin `right`; element k's provenance root is `prov + k`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointRun {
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
    /// The text, exactly `len` scalars, when the run is live; `None` when hidden (deleted, or
    /// its content purged).
    pub text: Option<String>,
    /// Collapsed (flag `0x40`, below the compacted prefix: no placement, no right origin;
    /// `place` is `None` and `right` is `End`).
    pub collapsed: bool,
    /// Collapsed-flags bit 0 (collapsed runs only): its first element has a left child in the
    /// tree below C. Defence in depth: redundant given the admission checks (`MPCE-E265`,
    /// `MPCE-E266`).
    pub left_child: bool,
    /// Collapsed-flags bit 1 (collapsed runs only): its last element has a
    /// right child in the tree below C.
    pub right_child: bool,
}

impl CheckpointRun {
    /// A `CheckpointRun` with every field given (each as its field says).
    #[allow(clippy::too_many_arguments)] // one argument per field, in declaration order
    pub fn new(
        start: EventId,
        len: u64,
        place: Option<Placement>,
        right: RightOrigin,
        prov: Option<EventId>,
        text: Option<String>,
        collapsed: bool,
        left_child: bool,
        right_child: bool,
    ) -> CheckpointRun {
        CheckpointRun {
            start,
            len,
            place,
            right,
            prov,
            text,
            collapsed,
            left_child,
            right_child,
        }
    }
}

/// An agent's compacted prefix: the changes on its line wholly below the stable point (S),
/// which the checkpoint keeps only as this summary. Its seqs `0 .. next` hold `changes`
/// changes, compacted away.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointPrefix {
    /// The agent.
    pub agent: AgentId,
    /// One past its last compacted seq (≥ 1).
    pub next: u64,
    /// Changes it holds (≥ 1).
    pub changes: u64,
    /// The highest apply position among them.
    pub max_at: ApplyPos,
    /// Its last changes' first seqs and lamports, starts strictly ascending, each below `next`
    /// (1 ..= [`MAX_RECENT`], at most `changes`).
    pub recent: Vec<(Seq, Lamport)>,
    /// The keyed chain of its changes' structure digests.
    pub structure: [u8; 32],
    /// The keyed chain of their content digests; `None` once erased.
    pub content: Option<[u8; 32]>,
    /// Its last event is a maximal event of the compacted part (of S on load).
    pub top_in_compacted_frontier: bool,
    /// Its last event is in the graph's frontier.
    pub top_in_frontier: bool,
}

impl CheckpointPrefix {
    /// A `CheckpointPrefix` with every field given (each as its field says).
    #[allow(clippy::too_many_arguments)] // one argument per field, in declaration order
    pub fn new(
        agent: AgentId,
        next: u64,
        changes: u64,
        max_at: ApplyPos,
        recent: Vec<(Seq, Lamport)>,
        structure: [u8; 32],
        content: Option<[u8; 32]>,
        top_in_compacted_frontier: bool,
        top_in_frontier: bool,
    ) -> CheckpointPrefix {
        CheckpointPrefix {
            agent,
            next,
            changes,
            max_at,
            recent,
            structure,
            content,
            top_in_compacted_frontier,
            top_in_frontier,
        }
    }
}

/// One tiered agent's entry in a checkpoint's floor.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointFloorEntry {
    /// The agent.
    pub agent: AgentId,
    /// One past its last seq (≥ 1).
    pub next: u64,
    /// The lamport of its event `next − 1` (at least `next − 1`).
    pub top_lamport: Lamport,
    /// Its top (event `next − 1`) is at the head: a maximal event of the compacted part (what a
    /// prefix's `top_in_compacted_frontier` says) and in the graph's frontier (a prefix's
    /// `top_in_frontier`). A version 4 checkpoint compacts to the head, so the two are one fact,
    /// held as one bit. Held by graph section version 4 only; `false` as read from versions 2 and
    /// 3, whose tiered agents never have it.
    pub top_at_head: bool,
}

/// The floor of a checkpoint's graph (version 2): the tiered agents and the changes they held.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CheckpointFloor {
    /// The changes the floor holds (every tiered agent's, and those a returning agent held before
    /// it was tiered).
    pub changes: u64,
    /// The tiered agents, strictly ascending, none with a prefix.
    pub agents: Vec<CheckpointFloorEntry>,
}

/// One text root's elements, in list order.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointRoot {
    /// The root's name.
    pub name: String,
    /// Its runs.
    pub runs: Vec<CheckpointRun>,
}

impl CheckpointRoot {
    /// A `CheckpointRoot` with every field given (each as its field says).
    pub fn new(name: String, runs: Vec<CheckpointRun>) -> CheckpointRoot {
        CheckpointRoot { name, runs }
    }
}

impl CheckpointFloorEntry {
    /// A floor entry with every field given (each as its field says).
    pub fn new(
        agent: AgentId,
        next: u64,
        top_lamport: Lamport,
        top_at_head: bool,
    ) -> CheckpointFloorEntry {
        CheckpointFloorEntry {
            agent,
            next,
            top_lamport,
            top_at_head,
        }
    }
}

impl CheckpointFloor {
    /// A floor with every field given (each as its field says).
    pub fn new(changes: u64, agents: Vec<CheckpointFloorEntry>) -> CheckpointFloor {
        CheckpointFloor { changes, agents }
    }
}

/// A checkpoint record's body.
///
/// `#[non_exhaustive]` (in the same format revision as `doc_bytes`): built
/// with [`Checkpoint::new`], which takes every field, so a field added later never breaks a build
/// that reads. The fields stay public to read.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Checkpoint {
    /// The apply position it stands for: the log records after it take `at + 1`, `at + 2`, ….
    pub at: ApplyPos,
    /// The content bytes the checkpoint holds (`kessel-crdt`'s `Engine::doc_bytes` once loaded): the
    /// UTF-8 bytes of its live text and of its list and map values, every record of the checkpoint
    /// counted (record 1 and its parts). The
    /// codec checks only its bound (JS-safe); `kessel-crdt` checks it against the content on load.
    pub doc_bytes: u64,
    /// The compacted prefixes, strictly ascending by agent.
    pub prefixes: Vec<CheckpointPrefix>,
    /// Every change of the event graph not in a prefix, strictly ascending by `(agent, seq)`.
    pub changes: Vec<CheckpointChange>,
    /// The text roots, strictly ascending by name.
    pub roots: Vec<CheckpointRoot>,
    /// The tiered agents (graph section version 2; empty when read from version 1).
    pub floor: CheckpointFloor,
    /// The graph section's version, its tag (the tag is part of what a checkpoint is): the
    /// decoder sets it from the tag it read, and the encoder writes exactly it.
    /// [`Checkpoint::new`] gives `V2`; [`Checkpoint::with_graph_version`] sets another.
    pub graph_version: GraphVersion,
}

impl Checkpoint {
    /// A checkpoint at `at` with these prefixes, changes and text roots, holding `doc_bytes`
    /// content bytes: the UTF-8 bytes of its live text and of its list and map values, over record
    /// 1 and every part (the store format puts it in the graph section, right after `at`).
    /// Required, never defaulted: a field that isn't the content is refused. A plain text
    /// checkpoint's is checked by the codec's checkpoint canon (`NonCanonical` at the field,
    /// `MPCE-E163`; `MPCE-E561` at record 1 at load); any other's by `kessel-crdt` on load
    /// (`MPCE-E563` at record 1).
    pub fn new(
        at: ApplyPos,
        prefixes: Vec<CheckpointPrefix>,
        changes: Vec<CheckpointChange>,
        roots: Vec<CheckpointRoot>,
        doc_bytes: u64,
    ) -> Checkpoint {
        Checkpoint {
            at,
            doc_bytes,
            prefixes,
            changes,
            roots,
            floor: CheckpointFloor::default(),
            graph_version: GraphVersion::V2,
        }
    }

    /// With this floor (the tiered agents).
    pub fn with_floor(mut self, floor: CheckpointFloor) -> Checkpoint {
        self.floor = floor;
        self
    }

    /// At this graph section version (its tag). The encoder writes it as
    /// given and decodes back: content that version can't hold (a floor at `V1`) or that breaks
    /// its canon (a prefix single-replica mode would tier, at `V3`) is refused there.
    pub fn with_graph_version(mut self, v: GraphVersion) -> Checkpoint {
        self.graph_version = v;
        self
    }
}

/// The version of a checkpoint record's graph section.
///
/// `#[non_exhaustive]`: a format version, so a later tag is added
/// without breaking a match outside this crate (such a match keeps an arm for a version it
/// doesn't know).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GraphVersion {
    /// Tag `0x01`: no floor (what every store before the tier wrote).
    V1,
    /// Tag `0x02`: the floor block after the prefixes; the per-agent prefixes a
    /// multi-writer document writes.
    V2,
    /// Tag `0x03`: version 2's layout, the single-replica compacted form: no prefix
    /// single-replica mode would tier (its canon, checked on read).
    V3,
    /// Tag `0x04` (0.0.2): version 2's layout with each floor entry's flags byte (one bit), the
    /// single-replica tiered form: every agent in the floor, no prefix, no listed change (its
    /// canon, checked on read).
    V4,
}

impl GraphVersion {
    /// Whether the section carries the floor block (versions 2, 3 and 4).
    pub fn has_floor(self) -> bool {
        self != GraphVersion::V1
    }

    /// Whether each floor entry carries its flags byte (version 4).
    pub(crate) fn has_floor_flags(self) -> bool {
        self == GraphVersion::V4
    }

    /// The version a known tag names (`None`: a tag this codec doesn't know).
    pub(crate) fn of_tag(tag: u8) -> Option<GraphVersion> {
        match tag {
            SEC_GRAPH => Some(GraphVersion::V1),
            SEC_GRAPH_FLOOR => Some(GraphVersion::V2),
            SEC_GRAPH_SR => Some(GraphVersion::V3),
            SEC_GRAPH_SR_TIERED => Some(GraphVersion::V4),
            _ => None,
        }
    }

    /// The section's tag.
    pub(crate) fn tag(self) -> u8 {
        match self {
            GraphVersion::V1 => SEC_GRAPH,
            GraphVersion::V2 => SEC_GRAPH_FLOOR,
            GraphVersion::V3 => SEC_GRAPH_SR,
            GraphVersion::V4 => SEC_GRAPH_SR_TIERED,
        }
    }
}

/// Whether the single-replica writer would tier `p` (`kessel-crdt`'s `Doc::tiers`): no listed change
/// of its agent (`listed`), and its top neither a maximal event of the compacted part nor in the
/// frontier. Under tag `0x03` such a prefix is `NonCanonical`.
pub(crate) fn sr_would_tier(p: &CheckpointPrefix, listed: bool) -> bool {
    !listed && !p.top_in_compacted_frontier && !p.top_in_frontier
}

/// A graph section tag's offset in its record and its byte.
pub(crate) type GraphTag = (usize, u8);

/// The offset and the byte of the graph section's tag in `entry`, one stored record's bytes: the
/// first byte of a checkpoint record's body (kind `0x02`; a part has no graph section). Framing
/// only (magic, format, engine, epoch, kind, length), as `split_records` reads it: nothing is
/// checked or decoded. `None` when it isn't a checkpoint record or its framing can't be read.
pub(crate) fn graph_tag_of(entry: &[u8]) -> Option<GraphTag> {
    let mut r = Reader::new(entry, 0);
    if r.bytes(crate::codec::format::STORE_MAGIC.len()).ok()? != crate::codec::format::STORE_MAGIC {
        return None;
    }
    r.u16_le().ok()?;
    r.bytes(crate::codec::format::ENGINE_NAME.len()).ok()?;
    r.varint().ok()?;
    if r.u8().ok()? != crate::codec::record::KIND_CHECKPOINT {
        return None;
    }
    r.varint().ok()?;
    let at = r.offset();
    Some((at, *entry.get(at)?))
}

/// The graph section's version stored record `entry` carries: `Ok(None)` for a record with no
/// graph section (any kind but a checkpoint's record 1) or framing that can't be read; an unknown
/// tag is `UnknownField` at it, as the decoder refuses it.
pub(crate) fn graph_version_of(entry: &[u8]) -> Result<Option<GraphVersion>, DecodeRefusal> {
    match graph_tag_of(entry) {
        None => Ok(None),
        Some((at, t)) => GraphVersion::of_tag(t)
            .map(Some)
            .ok_or(DecodeRefusal::UnknownField { at }),
    }
}

/// The graph section's reader and its version, by its tag (`SEC_GRAPH`, `SEC_GRAPH_FLOOR`,
/// `SEC_GRAPH_SR` or `SEC_GRAPH_SR_TIERED`); any other tag is unknown (`E165`), as a version this codec doesn't know.
fn section<'a>(r: &mut Reader<'a>) -> Result<(Reader<'a>, GraphVersion), DecodeRefusal> {
    let at = r.offset();
    let v = GraphVersion::of_tag(r.u8()?).ok_or(DecodeRefusal::UnknownField { at })?;
    let n = r.varint()?;
    let n = usize::try_from(n).map_err(|_| DecodeRefusal::CountOverBound {
        bound: "bytes_remaining",
    })?;
    Ok((r.sub(n, false)?, v))
}

/// The graph section skipped, its tag and length checked (the streaming reader's cheap probe).
pub(crate) fn section_skip(r: &mut Reader<'_>) -> Result<(), DecodeRefusal> {
    section(r).map(|_| ())
}

fn digest32(r: &mut Reader<'_>) -> Result<[u8; 32], DecodeRefusal> {
    let at = r.offset();
    let b = r.bytes(32)?;
    <[u8; 32]>::try_from(b).map_err(|_| DecodeRefusal::Truncated { at })
}

/// `0x00` (none) or `0x01` and 32 bytes.
fn opt_digest(r: &mut Reader<'_>) -> Result<Option<[u8; 32]>, DecodeRefusal> {
    let at = r.offset();
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(digest32(r)?)),
        _ => Err(DecodeRefusal::UnknownField { at }),
    }
}

fn read_prefix(
    st: &mut Reader<'_>,
    budget: &mut Budget,
) -> Result<CheckpointPrefix, DecodeRefusal> {
    let pat = st.offset();
    let agent = AgentId::new(st.js_nonzero()?).ok_or(DecodeRefusal::NonCanonical { at: pat })?;
    let next = st.js_nonzero()?;
    let changes = st.js_nonzero()?;
    let max_at = ApplyPos::new(st.js()?);
    let cat = st.offset();
    let n = st.count(2, MAX_RECENT, "prefix_recent")?;
    if n == 0 || n as u64 > changes || changes > next {
        return Err(DecodeRefusal::NonCanonical { at: cat });
    }
    let mut recent: Vec<(Seq, Lamport)> = budget.vec(n)?;
    for _ in 0..n {
        let rat = st.offset();
        let start = st.js()?;
        let lamport = st.js()?;
        if start >= next || recent.last().is_some_and(|(s, _)| s.get() >= start) {
            return Err(DecodeRefusal::NonCanonical { at: rat });
        }
        // the writer's canon for the lamports a load derives from these pairs:
        // an agent's lamports rise at least one per seq, so each
        // pair's lamport is at least its start (the last pair's gives the prefix's top lamport) ...
        if lamport < start {
            return Err(DecodeRefusal::NonCanonical { at: rat });
        }
        // ... and at least the pair before's plus the seqs between them
        let falls = |&(s, l): &(Seq, Lamport)| {
            start
                .checked_sub(s.get())
                .and_then(|gap| l.get().checked_add(gap))
                .is_none_or(|least| lamport < least)
        };
        if recent.last().is_some_and(falls) {
            return Err(DecodeRefusal::NonCanonical { at: rat });
        }
        recent.push((Seq::new(start), Lamport::new(lamport)));
    }
    let structure = digest32(st)?;
    let content = opt_digest(st)?;
    let fat = st.offset();
    let flags = st.u8()?;
    if flags & !(P_TOP_IN_COMPACTED_FRONTIER | P_TOP_IN_FRONTIER) != 0 {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    Ok(CheckpointPrefix {
        agent,
        next,
        changes,
        max_at,
        recent,
        structure,
        content,
        top_in_compacted_frontier: flags & P_TOP_IN_COMPACTED_FRONTIER != 0,
        top_in_frontier: flags & P_TOP_IN_FRONTIER != 0,
    })
}

fn read_change(
    st: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<CheckpointChange, DecodeRefusal> {
    let cat = st.offset();
    let agent = AgentId::new(st.js_nonzero()?).ok_or(DecodeRefusal::NonCanonical { at: cat })?;
    let seq = st.js()?;
    let lat = st.offset();
    let len = st.js_nonzero()?;
    js_run(seq, len, lat)?;
    let lamport = st.js()?;
    js_run(lamport, len, lat)?;
    let np = st.count(
        MIN_PARENT_BYTES,
        u64::from(limits.parents_per_event),
        "parents_per_event",
    )?;
    let mut parents: Vec<EventId> = budget.vec(np)?;
    for _ in 0..np {
        let pat = st.offset();
        let p = event_id(st)?;
        if parents.last().is_some_and(|q| *q >= p) {
            return Err(DecodeRefusal::NonCanonical { at: pat });
        }
        parents.push(p);
    }
    let at = ApplyPos::new(st.js()?);
    let content_digest = opt_digest(st)?;
    Ok(CheckpointChange {
        agent,
        seq: Seq::new(seq),
        len,
        lamport: Lamport::new(lamport),
        parents,
        at,
        content_digest,
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RunHead {
    pub(crate) start: EventId,
    pub(crate) len: u64,
    pub(crate) place: Option<Placement>,
    pub(crate) right: RightOrigin,
    pub(crate) prov: Option<EventId>,
    /// Flag `0x01`: its text is in the content part.
    pub(crate) live: bool,
    pub(crate) collapsed: bool,
    pub(crate) left_child: bool,
    pub(crate) right_child: bool,
    /// The offset of its flags byte (where a count of live runs past `u64` is refused).
    pub(crate) flags_at: usize,
}

/// A text section's body opened (kind `0x01`, version 1): the reader over its heads and their
/// count, bounded by the bytes they take. Nothing charged yet: the caller charges the run list
/// (`budget.vec::<CheckpointRun>(k)` or the same charge with nothing built).
pub(crate) fn open_text<'a>(body: &mut Reader<'a>) -> Result<(Reader<'a>, usize), DecodeRefusal> {
    let sl = body.varint()?;
    let sl = usize::try_from(sl).map_err(|_| DecodeRefusal::CountOverBound {
        bound: "bytes_remaining",
    })?;
    let mut st = body.sub(sl, false)?;
    let k = st.count(MIN_RUN_BYTES, u64::MAX, "bytes_remaining")?;
    Ok((st, k))
}

/// The next run head of a text section.
pub(crate) fn read_run_head(st: &mut Reader<'_>) -> Result<RunHead, DecodeRefusal> {
    let rat = st.offset();
    let start = event_id(st)?;
    let lat = st.offset();
    let len = st.js_nonzero()?;
    js_run(start.seq.get(), len, lat)?;
    let fat = st.offset();
    let flags = st.u8()?;
    // 0x80 is not a run flag (E165)
    if flags & !R_ALL != 0 {
        return Err(DecodeRefusal::UnknownField { at: fat });
    }
    let collapsed = flags & R_COLLAPSED != 0;
    // a collapsed run's collapsed-flags byte, reserved bits zero
    let (left_child, right_child) = if collapsed {
        let cat = st.offset();
        let cf = st.u8()?;
        if cf & !C_ALL != 0 {
            return Err(DecodeRefusal::UnknownField { at: cat });
        }
        (cf & C_LEFT_CHILD != 0, cf & C_RIGHT_CHILD != 0)
    } else {
        (false, false)
    };
    if collapsed && flags & (R_EXPLICIT | R_SIDE_LEFT | R_PARENT_ELEM | R_RIGHT_ELEM) != 0 {
        // below the prefix there is no tree: no placement, no right origin
        return Err(DecodeRefusal::NonCanonical { at: fat });
    }
    let explicit = flags & R_EXPLICIT != 0;
    let parent = if flags & R_PARENT_ELEM != 0 {
        Some(event_id(st)?)
    } else {
        None
    };
    let right = if flags & R_RIGHT_ELEM != 0 {
        RightOrigin::Elem(event_id(st)?)
    } else {
        RightOrigin::End
    };
    let prov = if flags & R_PROVENANCE != 0 {
        let p = event_id(st)?;
        js_run(p.seq.get(), len, rat)?;
        Some(p)
    } else {
        None
    };
    let side = if flags & R_SIDE_LEFT != 0 {
        Side::Left
    } else {
        Side::Right
    };
    let place = if explicit {
        // a left child has an element parent (Algorithm 1 lines 25-28)
        if side == Side::Left && parent.is_none() {
            return Err(DecodeRefusal::NonCanonical { at: fat });
        }
        Some(Placement { parent, side })
    } else {
        // an implicit run says nothing of its own placement
        if !collapsed && (parent.is_some() || side == Side::Left || start.seq.get() == 0) {
            return Err(DecodeRefusal::NonCanonical { at: fat });
        }
        None
    };
    Ok(RunHead {
        start,
        len,
        place,
        right,
        prov,
        live: flags & R_LIVE != 0,
        collapsed,
        left_child,
        right_child,
        flags_at: fat,
    })
}

/// One more live run counted (`live`), as the full decoder counts them.
pub(crate) fn count_live(live: u64, h: &RunHead) -> Result<u64, DecodeRefusal> {
    if h.live {
        live.checked_add(1)
            .ok_or(DecodeRefusal::NonCanonical { at: h.flags_at })
    } else {
        Ok(live)
    }
}

/// The content part's count of texts, after the heads: it must be the live runs'. Returns the
/// count and its offset (where a mismatch is refused).
pub(crate) fn text_count(body: &mut Reader<'_>) -> Result<(usize, usize), DecodeRefusal> {
    let tat = body.offset();
    let nt = body.count(MIN_TEXT_BYTES, u64::MAX, "bytes_remaining")?;
    Ok((nt, tat))
}

/// The next live run's text, a view of the input: exactly `len` scalars, charged to `budget` as
/// its copy would be.
pub(crate) fn read_run_text<'a>(
    body: &mut Reader<'a>,
    len: u64,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<&'a str, DecodeRefusal> {
    let sat = body.offset();
    let s = body.str_view(limits.string_bytes_per_op, "string_bytes_per_op", budget)?;
    if s.chars().count() as u64 != len {
        return Err(DecodeRefusal::NonCanonical { at: sat });
    }
    Ok(s)
}

impl RunHead {
    /// The run, with its text.
    pub(crate) fn with_text(self, text: Option<String>) -> CheckpointRun {
        CheckpointRun {
            start: self.start,
            len: self.len,
            place: self.place,
            right: self.right,
            prov: self.prov,
            text,
            collapsed: self.collapsed,
            left_child: self.left_child,
            right_child: self.right_child,
        }
    }
}

/// A text section's body (kind `0x01`, version 1): every head, then every live run's text. The
/// full decoder, and the oracle the streaming reader is held to.
fn read_text(
    body: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<Vec<CheckpointRun>, DecodeRefusal> {
    let (mut st, k) = open_text(body)?;
    let mut runs: Vec<CheckpointRun> = budget.vec(k)?;
    let mut live_runs: u64 = 0;
    for _ in 0..k {
        let h = read_run_head(&mut st)?;
        live_runs = count_live(live_runs, &h)?;
        // the text is read from the content part below
        runs.push(h.with_text(if h.live { Some(String::new()) } else { None }));
    }
    st.finish()?;
    let (nt, tat) = text_count(body)?;
    if nt as u64 != live_runs {
        return Err(DecodeRefusal::NonCanonical { at: tat });
    }
    for run in &mut runs {
        if let Some(t) = &mut run.text {
            *t = String::from(read_run_text(body, run.len, limits, budget)?);
        }
    }
    body.finish()?;
    Ok(runs)
}

pub(crate) type GraphParts = (
    ApplyPos,
    u64,
    Vec<CheckpointPrefix>,
    Vec<CheckpointChange>,
    CheckpointFloor,
    GraphVersion,
    GraphCanon,
);

/// What the checkpoint canon ([`canon`]) judges of a graph section, gathered as [`read_graph`]
/// reads it: each fact with the offset its refusal names. Small and `Copy`, so a reader that drops
/// the section's elements (the verify walk, the streaming readers) keeps it to the record's end.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GraphCanon {
    /// The section's version (its tag).
    pub(crate) version: GraphVersion,
    /// The content bytes the section declares, and their offset.
    pub(crate) doc_bytes: u64,
    pub(crate) doc_bytes_at: usize,
    /// The floor's offset; its change count below its tiered agents; non-zero with nothing
    /// compacted (no prefix, no floor agent).
    pub(crate) floor_at: usize,
    pub(crate) floor_below_agents: bool,
    pub(crate) floor_nonzero_empty: bool,
    /// The prefixes' offset; under version 3, a prefix the single-replica writer would tier; the
    /// prefix count (version 4 holds none).
    pub(crate) prefixes_at: usize,
    pub(crate) sr_tiered: bool,
    pub(crate) prefixes: usize,
    /// The change count's offset and the count (the changes listed above the prefixes).
    pub(crate) changes_at: usize,
    pub(crate) listed: usize,
}

/// THE CHECKPOINT CANON: ONE function, called at one point, after the whole record body is read
/// (the roots and what follows them), by the full decoder, the streaming verify and the streaming
/// readers, so they refuse alike: same code, same offset. The writer is the reference: a record is
/// canonical only if its mode's writer writes it for the decoded state. `plain`: a plain text
/// checkpoint's live run texts' bytes (`None`: a structured checkpoint or one with parts, whose
/// content bytes cover what the record doesn't hold). In order:
/// - the floor's change count: at least the floor's agents (each tiered
///   agent brought at least one change and none is taken back), and 0 while nothing is compacted
///   (no prefix, no floor agent), as the writer writes it there;
/// - version 3: no prefix the single-replica writer would tier
///   ([`sr_would_tier`]);
/// - version 3: no listed change. A load in the mode lifts S to the head, and the
///   single-replica writer at S = the head compacts every change, so it lists none;
/// - a plain text checkpoint's content bytes are its live run texts' bytes, as every writer
///   writes them (`kessel-crdt`'s `text_roots_bytes`; O1: at load, `MPCE-E561`).
pub(crate) fn canon(g: &GraphCanon, plain: Option<u64>) -> Result<(), DecodeRefusal> {
    if g.floor_below_agents {
        return Err(DecodeRefusal::NonCanonical { at: g.floor_at });
    }
    if g.floor_nonzero_empty {
        return Err(DecodeRefusal::NonCanonical { at: g.floor_at });
    }
    sr_form_canon(g)?;
    if plain.is_some_and(|b| b != g.doc_bytes) {
        return Err(DecodeRefusal::NonCanonical { at: g.doc_bytes_at });
    }
    Ok(())
}

/// [`canon`]'s single-replica form rules (versions 3 and 4).
fn sr_form_canon(g: &GraphCanon) -> Result<(), DecodeRefusal> {
    if g.version == GraphVersion::V3 && g.sr_tiered {
        return Err(DecodeRefusal::NonCanonical { at: g.prefixes_at });
    }
    if g.version == GraphVersion::V4 && g.prefixes != 0 {
        return Err(DecodeRefusal::NonCanonical { at: g.prefixes_at });
    }
    if matches!(g.version, GraphVersion::V3 | GraphVersion::V4) && g.listed != 0 {
        return Err(DecodeRefusal::NonCanonical { at: g.changes_at });
    }
    Ok(())
}

/// Text roots' live run texts' bytes (a plain text checkpoint's content bytes, [`canon`]'s
/// `plain`; `kessel-crdt`'s `text_roots_bytes` rule).
pub(crate) fn roots_text_bytes(roots: &[CheckpointRoot]) -> u64 {
    roots
        .iter()
        .flat_map(|r| r.runs.iter())
        .map(|run| run.text.as_ref().map_or(0, |t| t.len() as u64))
        .fold(0, u64::saturating_add)
}

/// The floor block of a version 2, 3 or 4 graph section (after the prefixes): its change count, then
/// its tiered agents, strictly ascending, none with a prefix, each `top_lamport ≥ next − 1`; at
/// version 4 each followed by its flags byte (M `0x01`, F `0x02`; any other bit `NonCanonical`).
fn read_floor(
    st: &mut Reader<'_>,
    prefixes: &[CheckpointPrefix],
    flags: bool,
    budget: &mut Budget,
) -> Result<CheckpointFloor, DecodeRefusal> {
    let changes = st.js()?;
    let n = st.count(MIN_FLOOR_BYTES, u64::MAX, "bytes_remaining")?;
    let mut agents: Vec<CheckpointFloorEntry> = budget.vec(n)?;
    for _ in 0..n {
        let fat = st.offset();
        let agent =
            AgentId::new(st.js_nonzero()?).ok_or(DecodeRefusal::NonCanonical { at: fat })?;
        let next = st.js_nonzero()?;
        let top_lamport = st.js()?;
        let ascending = agents.last().is_none_or(|q| q.agent < agent);
        let prefixed = prefixes.binary_search_by_key(&agent, |p| p.agent).is_ok();
        if !ascending || prefixed || top_lamport < next.saturating_sub(1) {
            return Err(DecodeRefusal::NonCanonical { at: fat });
        }
        let f = if flags {
            let bat = st.offset();
            let b = st.u8()?;
            if b & !F_TOP_AT_HEAD != 0 {
                return Err(DecodeRefusal::UnknownField { at: bat });
            }
            b
        } else {
            0
        };
        agents.push(CheckpointFloorEntry {
            agent,
            next,
            top_lamport: Lamport::new(top_lamport),
            top_at_head: f & F_TOP_AT_HEAD != 0,
        });
    }
    Ok(CheckpointFloor { changes, agents })
}

/// The graph section, decoded (shared by the full decoder and the streaming reader).
pub(crate) fn read_graph(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<GraphParts, DecodeRefusal> {
    let (mut st, version) = section(r)?;
    let at = ApplyPos::new(st.js()?);
    let doc_bytes_at = st.offset();
    let doc_bytes = st.js()?;
    // the prefixes' offset: where the version 3 canon refuses ([`canon`])
    let prefixes_at = st.offset();
    let np = st.count(MIN_PREFIX_BYTES, u64::MAX, "bytes_remaining")?;
    let mut prefixes: Vec<CheckpointPrefix> = budget.vec(np)?;
    for _ in 0..np {
        let pat = st.offset();
        let p = read_prefix(&mut st, budget)?;
        if prefixes.last().is_some_and(|q| q.agent >= p.agent) {
            return Err(DecodeRefusal::NonCanonical { at: pat });
        }
        prefixes.push(p);
    }
    let floor_at = st.offset();
    let floor = if version.has_floor() {
        read_floor(&mut st, &prefixes, version.has_floor_flags(), budget)?
    } else {
        CheckpointFloor::default()
    };
    let floor_below_agents = floor.changes < floor.agents.len() as u64;
    let floor_nonzero_empty = floor.changes != 0 && prefixes.is_empty() && floor.agents.is_empty();
    let changes_at = st.offset();
    let n = st.count(MIN_CHANGE_BYTES, u64::MAX, "bytes_remaining")?;
    let mut changes: Vec<CheckpointChange> = budget.vec(n)?;
    for _ in 0..n {
        let cat = st.offset();
        let c = read_change(&mut st, limits, budget)?;
        if changes
            .last()
            .is_some_and(|d: &CheckpointChange| (d.agent, d.seq.get()) >= (c.agent, c.seq.get()))
        {
            return Err(DecodeRefusal::NonCanonical { at: cat });
        }
        // a listed change is above its agent's prefix
        if prefixes
            .binary_search_by_key(&c.agent, |p| p.agent)
            .ok()
            .and_then(|i| prefixes.get(i))
            .is_some_and(|p| c.seq.get() < p.next)
        {
            return Err(DecodeRefusal::NonCanonical { at: cat });
        }
        // and above its agent's floor
        if floor
            .agents
            .binary_search_by_key(&c.agent, |f| f.agent)
            .ok()
            .and_then(|i| floor.agents.get(i))
            .is_some_and(|f| c.seq.get() < f.next)
        {
            return Err(DecodeRefusal::NonCanonical { at: cat });
        }
        changes.push(c);
    }
    st.finish()?;
    // version 3: a prefix the single-replica writer would tier (`changes` ascend by agent, so a
    // binary search by agent finds a listed change of it), judged by [`canon`]
    let sr_tiered = version == GraphVersion::V3
        && prefixes.iter().any(|p| {
            sr_would_tier(
                p,
                changes.binary_search_by_key(&p.agent, |c| c.agent).is_ok(),
            )
        });
    let g = GraphCanon {
        version,
        doc_bytes,
        doc_bytes_at,
        floor_at,
        floor_below_agents,
        floor_nonzero_empty,
        prefixes_at,
        sr_tiered,
        prefixes: prefixes.len(),
        changes_at,
        listed: changes.len(),
    };
    Ok((at, doc_bytes, prefixes, changes, floor, version, g))
}

/// The count of root sections after the graph section, bounded by the bytes they take.
pub(crate) fn root_count(r: &mut Reader<'_>) -> Result<usize, DecodeRefusal> {
    r.count(MIN_SECTION_BYTES, u64::MAX, "bytes_remaining")
}

/// One root section's head: its name (a view, charged as its copy; strictly after `prev`), its
/// kind and version (text, version 1, or `E165`), and a reader over its body.
pub(crate) fn read_root_head<'a>(
    r: &mut Reader<'a>,
    prev: Option<&str>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<(&'a str, Reader<'a>), DecodeRefusal> {
    let nat = r.offset();
    let name = r.str_view(limits.root_name_bytes, "root_name_bytes", budget)?;
    if prev.is_some_and(|p| p >= name) {
        return Err(DecodeRefusal::NonCanonical { at: nat });
    }
    let kat = r.offset();
    let kind = r.u8()?;
    let version = r.varint()?;
    if kind != KIND_TEXT || version != TEXT_VERSION {
        // an unknown kind or a newer version: refused, never skipped
        return Err(DecodeRefusal::UnknownField { at: kat });
    }
    let bl = r.varint()?;
    let bl = usize::try_from(bl).map_err(|_| DecodeRefusal::CountOverBound {
        bound: "bytes_remaining",
    })?;
    let body = r.sub(bl, false)?;
    Ok((name, body))
}

/// Decode a checkpoint body, and what its canon judges (the caller calls [`canon`] once the
/// record's body is read to its end).
pub(crate) fn read_checkpoint(
    r: &mut Reader<'_>,
    limits: &Limits,
    budget: &mut Budget,
) -> Result<(Checkpoint, GraphCanon), DecodeRefusal> {
    let (at, doc_bytes, prefixes, changes, floor, graph_version, g) =
        read_graph(r, limits, budget)?;
    let nr = root_count(r)?;
    let mut roots: Vec<CheckpointRoot> = budget.vec(nr)?;
    for _ in 0..nr {
        let (name, mut body) =
            read_root_head(r, roots.last().map(|p| p.name.as_str()), limits, budget)?;
        let name = String::from(name);
        let runs = read_text(&mut body, limits, budget)?;
        roots.push(CheckpointRoot { name, runs });
    }
    Ok((
        Checkpoint {
            at,
            doc_bytes,
            prefixes,
            changes,
            roots,
            floor,
            graph_version,
        },
        g,
    ))
}

/// Encode a checkpoint body with its graph section at version `v` (the encoder re-decodes what it
/// wrote: `encode::record`, which writes the checkpoint's own [`Checkpoint::graph_version`]). Version 1 (tag `0x01`) has no
/// floor block, so it holds a checkpoint with an empty floor only: a floor written at version 1 is
/// lost, which the encoder's decode-back refuses (`NonCanonical`), and [`record_bytes_at`] and
/// the record writers at a version refuse before writing.
///
/// [`record_bytes_at`]: crate::codec::engine_internal::ckpt::record_bytes_at
pub(crate) fn write_checkpoint_at(w: &mut Writer, c: &Checkpoint, v: GraphVersion) {
    let mut g = Writer::default();
    g.varint(c.at.get());
    g.varint(c.doc_bytes);
    g.varint(c.prefixes.len() as u64);
    for p in &c.prefixes {
        g.varint(p.agent.get());
        g.varint(p.next);
        g.varint(p.changes);
        g.varint(p.max_at.get());
        g.varint(p.recent.len() as u64);
        for (s, l) in &p.recent {
            g.varint(s.get());
            g.varint(l.get());
        }
        g.bytes(&p.structure);
        write_opt_digest(&mut g, &p.content);
        let mut flags = 0u8;
        if p.top_in_compacted_frontier {
            flags |= P_TOP_IN_COMPACTED_FRONTIER;
        }
        if p.top_in_frontier {
            flags |= P_TOP_IN_FRONTIER;
        }
        g.u8(flags);
    }
    // versions 2, 3 and 4: the floor, after the prefixes (version 4: each entry's flags byte;
    // flags given at an earlier version are lost, which the encoder's decode-back refuses)
    if v.has_floor() {
        g.varint(c.floor.changes);
        g.varint(c.floor.agents.len() as u64);
        for f in &c.floor.agents {
            g.varint(f.agent.get());
            g.varint(f.next);
            g.varint(f.top_lamport.get());
            if v.has_floor_flags() {
                g.u8(floor_flags(f));
            }
        }
    }
    g.varint(c.changes.len() as u64);
    for ch in &c.changes {
        g.varint(ch.agent.get());
        g.varint(ch.seq.get());
        g.varint(ch.len);
        g.varint(ch.lamport.get());
        g.varint(ch.parents.len() as u64);
        for p in &ch.parents {
            write_id(&mut g, p);
        }
        g.varint(ch.at.get());
        write_opt_digest(&mut g, &ch.content_digest);
    }
    w.u8(v.tag());
    w.lp(&g.out);
    w.varint(c.roots.len() as u64);
    for root in &c.roots {
        w.lp(root.name.as_bytes());
        w.u8(KIND_TEXT);
        w.varint(TEXT_VERSION);
        let mut s = Writer::default();
        let mut t = Writer::default();
        s.varint(root.runs.len() as u64);
        t.varint(root.runs.iter().filter(|r| r.text.is_some()).count() as u64);
        for run in &root.runs {
            write_id(&mut s, &run.start);
            s.varint(run.len);
            let mut flags = 0u8;
            if run.text.is_some() {
                flags |= R_LIVE;
            }
            if run.collapsed {
                flags |= R_COLLAPSED;
            }
            let mut parent = None;
            if let Some(p) = run.place {
                flags |= R_EXPLICIT;
                if p.side == Side::Left {
                    flags |= R_SIDE_LEFT;
                }
                if let Some(e) = p.parent {
                    flags |= R_PARENT_ELEM;
                    parent = Some(e);
                }
            }
            if let RightOrigin::Elem(_) = run.right {
                flags |= R_RIGHT_ELEM;
            }
            if run.prov.is_some() {
                flags |= R_PROVENANCE;
            }
            s.u8(flags);
            if run.collapsed {
                let mut cf = 0u8;
                if run.left_child {
                    cf |= C_LEFT_CHILD;
                }
                if run.right_child {
                    cf |= C_RIGHT_CHILD;
                }
                s.u8(cf);
            }
            if let Some(e) = parent {
                write_id(&mut s, &e);
            }
            if let RightOrigin::Elem(e) = run.right {
                write_id(&mut s, &e);
            }
            if let Some(e) = run.prov {
                write_id(&mut s, &e);
            }
            if let Some(text) = &run.text {
                t.lp(text.as_bytes());
            }
        }
        let mut body = Writer::default();
        body.lp(&s.out);
        body.bytes(&t.out);
        w.lp(&body.out);
    }
}

/// A floor entry's flags byte (version 4).
pub(crate) fn floor_flags(f: &CheckpointFloorEntry) -> u8 {
    if f.top_at_head {
        F_TOP_AT_HEAD
    } else {
        0
    }
}

fn write_opt_digest(w: &mut Writer, d: &Option<[u8; 32]>) {
    match d {
        None => w.u8(0),
        Some(d) => {
            w.u8(1);
            w.bytes(d);
        }
    }
}
