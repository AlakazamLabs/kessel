//! One text root's state: the FugueMax order of every element ever inserted, the plain
//! text of the live ones, and the run-length ID index.
//!
//! Nothing here reinvents it; it only stores it
//! run-length:
//! - every element is a tree node with a parent (or the root), a side and a right origin;
//! - an inserted run of `len` scalars (one codec `TextInsert`) has an explicit placement for
//!   its first scalar only, and scalar `k ≥ 1` is the right child of scalar `k − 1` with the
//!   run's right origin (`TextInsert::placement_at`): its **implicit** child. Explicit children
//!   are kept in `kids`, per parent and side, in sibling order;
//! - sibling order is Def. 6: left children by ascending ID; right children in reverse list
//!   order of their right origins (`End` after every element), then ascending ID. The list
//!   order is the tree's in-order walk, tombstones included, and never changes for elements
//!   already placed, so the comparison is stable.
//!
//! A new node's place in the list follows from the tree: a right child at sibling index i
//! goes just after its parent (i = 0) or just after the rightmost descendant of sibling i − 1;
//! a left child at index i goes just before the leftmost descendant of sibling i, or just
//! before its parent when it is last. That is the in-order walk of the model's tree, computed
//! locally instead of by walking the whole tree.
//!
//! **Storage.** The list is a sequence of runs (consecutive IDs of one agent, all live or all
//! hidden) in `Arc`'d leaves, each leaf holding its runs and the plain text of its live
//! runs.
//! The ID index maps
//! each run's first ID to its length, its leaf and its placement; it has exactly one entry
//! per run.
//!
//! The leaves are kept in list order in a persistent B+tree (`cmap::SumMap`) keyed by an
//! **order label** per leaf (a `u64`, increasing along the list), with each subtree's leaf
//! count, live bytes and heap. A run's ID index entry names its leaf by label, so an element
//! is found in O(log runs + leaf size) (the ID index, then the leaf), its byte offset in one
//! more walk down (the bytes of the leaves before its label), and the element at a byte offset
//! in one walk down by bytes: no operation scans the leaf list. A new leaf (a split) takes a
//! label halfway to its successor's; when there is no room, a small neighbourhood of labels is
//! spread out first (order maintenance, amortized O(log leaves) leaves relabelled per split).
//! Everything is copy-on-write per path (`cmap`), so a clone is O(1) and the first write after
//! one copies O(log n) nodes.

use std::cmp::Ordering;
use std::sync::Arc;

use crate::cmap::{ChunkMap, ChunkVec, Measure, SortedBuilder, SumMap};
use crate::graph::RawId;
use crate::idx::{CollapsedIndexBuilder, IdIndex, Slim};
use crate::leafruns::Runs;
use crate::refusal::Refusal;
use crate::sibs::Sibs;
use crate::spill::{IdPiece, Spill, SpillStats};
use crate::tour::Tour;

/// The tree root as a parent in `kids` (agent 0 is never an agent).
const ROOT: RawId = RawId::new(0, 0);
/// A placement walk's steps before it reads the tour (`tour.rs`), and the fixed charge for that
/// read: what a long chain costs on every replica, its tour built yet or not.
const WALK_STEPS: u64 = 64;
const TOUR_CHARGE: u64 = 64;
/// The fixed charge of a placement's descent to the last element of its left sibling's subtree,
/// when that sibling has right children (admission charges are replica-independent): the most
/// the walk can cost (its [`WALK_STEPS`] steps, one more, and the tour's
/// read), whatever the runs it passes look like on this replica. A sibling with no right children:
/// 1.
const DESCENT_RIGHT: u64 = WALK_STEPS + 1 + TOUR_CHARGE;
/// The same for the first element of the next sibling's subtree, when it has a left child (none:
/// 0).
const DESCENT_LEFT: u64 = WALK_STEPS + TOUR_CHARGE;

/// ⌈log₂(n + 1)⌉: the comparisons a binary search over `n` siblings makes at most.
fn search_bound(n: usize) -> u64 {
    u64::from(usize::BITS - n.leading_zeros())
}

const PLACE_C: u64 = 2;
const PLACE_K: u64 = 4;

/// The sibling part of a placement's charge over the parent's `l` children on its side: 0 with
/// none, else `PLACE_C·⌈log₂(l + 1)⌉ +
/// PLACE_K`. A formula in the logical `l` only, never the list's representation (a vector or the
/// indexed tree, its depth, its split history), so equal on every replica in one logical state; it
/// covers the indexed list's real work (the search's probes, the neighbours' reads, the path copied
/// and split when staged). Its most, at the u64 bound, is `PLACE_C·64 + PLACE_K`: a frame-only bound
/// per segment (`place_seg_bound`).
pub(crate) fn place_cost(l: usize) -> u64 {
    if l == 0 {
        0
    } else {
        PLACE_C
            .saturating_mul(search_bound(l))
            .saturating_add(PLACE_K)
    }
}

/// The most one inserted segment's placement can be charged on any replica, whatever it holds
/// (the encoder's placement cut): the sibling part at the u64 bound and the
/// larger descent (a right child: `PLACE_C·64 + PLACE_K + DESCENT_RIGHT` = 261 in release builds).
/// It is the charge itself, per insert
/// segment, up front (`Doc::apply`); the walk is metered only.
///
/// **Proof that the walk never exceeds it**, outside per-step mode (the plants and the no-tour
/// tests, [`RootText::per_step`]), for any siblings a receiver holds:
/// - one segment makes one placement that counts: `integrate_with` places once, and on a retry
///   after the tour is built it resets the steps to 0 and places again (the first attempt's steps
///   are dropped);
/// - a placement charges, on the left, `place_cost(len)` and at most one `DESCENT_LEFT`; on the
///   right, `place_cost(l)` and one `DESCENT_RIGHT` or 1 (`RootText::place`); nothing else calls
///   `step` there;
/// - the descents' own walks charge nothing (`walk_step` charges only in per-step mode, the tour's
///   read too);
/// - `place_cost(l) <= PLACE_C·64 + PLACE_K = 132` for any `usize` l, since `search_bound(l) <=
///   usize::BITS = 64`; and `DESCENT_LEFT < DESCENT_RIGHT`.
///
/// So at most `132 + 129 = 261` steps per segment on every replica.
pub(crate) const fn place_seg_bound() -> u64 {
    PLACE_C * 64 + PLACE_K + DESCENT_RIGHT
}
/// Longest live run (bounds per-op work on long pastes).
const MAX_RUN: u64 = 512;
/// Most runs per leaf.
const MAX_LEAF_RUNS: usize = 64;
/// Most text bytes per leaf before it is split (when it holds two runs or more).
const MAX_LEAF_BYTES: usize = 8 * 1024;

type R<T> = Result<T, Refusal>;

fn bug(name: &'static str) -> Refusal {
    Refusal::Invariant { name }
}

/// Which child a node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    /// A left child of its parent.
    Left,
    /// A right child of its parent.
    Right,
}

impl Side {
    fn tag(self) -> u8 {
        match self {
            Side::Left => 0,
            Side::Right => 1,
        }
    }
}

/// An explicit placement: the node's parent (`None`: the tree root) and side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) parent: Option<RawId>,
    pub(crate) side: Side,
}

/// An element as a streaming load's in-stream write-back check reads it ([`RootText::elem_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ElemAt {
    /// The element before it in the list (`None`: it is first).
    pub(crate) before: Option<RawId>,
    /// The ID index entry starting at it (`None`: it is inside a stored run).
    pub(crate) own: Option<Ent>,
    /// Whether it is live.
    pub(crate) live: bool,
}

/// The ID index entry of one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Ent {
    /// Elements in the run.
    pub(crate) len: u64,
    pub(crate) leaf: u64,
    /// The first element's explicit placement; `None`: the implicit child of the element
    /// before it (`id − 1`, right side, the same right origin).
    pub(crate) place: Option<Place>,
    /// The right origin of every element of the run (`None`: the end).
    pub(crate) ro: Option<RawId>,
    /// The first element's provenance root; element k's is `prov + k`.
    pub(crate) prov: Option<RawId>,
    /// [`COL`] when the run is collapsed (every element in the compacted part
    /// C: no placement, no right origin, no children entry of its own), with the bits
    /// [`COL_LEFT`] (its first element has a left child below C) and [`COL_RIGHT`] (its last
    /// element has a right child below C). 0 for a resident run.
    pub(crate) col: u8,
}

/// [`Ent::col`]: the run is collapsed.
pub(crate) const COL: u8 = 0x01;
/// [`Ent::col`]: its first element has a left child below C (bit 0).
pub(crate) const COL_LEFT: u8 = 0x02;
/// [`Ent::col`]: its last element has a right child below C (bit 1).
pub(crate) const COL_RIGHT: u8 = 0x04;

/// Never outside test builds: a load always takes the bulk build.
#[inline(always)]
pub(crate) const fn load_oracle() -> bool {
    false
}

/// Why a placement below C is refused: `kessel_crdt_order::collapsed::Check`'s cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Forged {
    /// `E265`: a right child of a collapsed element (or of the root while anything is
    /// collapsed) that has a right child below C.
    Right,
    /// `E266`: a left child of a collapsed element against rule C or rule A.
    Left,
}

/// One run of the list: `len` consecutive IDs from `id`, all live (`vis`, with `bytes` of
/// text in its leaf) or all hidden (zero-width); `col`: collapsed (its entry says the same).
/// A value read from or written to a leaf's table ([`Runs`]), never held there in this form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) id: RawId,
    pub(crate) len: u64,
    pub(crate) bytes: u64,
    pub(crate) vis: bool,
    pub(crate) col: bool,
}

#[derive(Clone, Debug, Default)]
struct Leaf {
    /// Its runs in compact form, with their collapsed count (`leafruns`).
    runs: Runs,
    text: String,
    /// Its leaf number (the ID index's name for it; `RootText::labs` gives its label).
    num: u64,
    /// Its elements in S (by the root's copy of S's marks; a collapsed run's all, C ⊆ S),
    /// recounted where they can change: S advancing, a leaf split, a load's pack.
    ins: u64,
}

/// What the leaf sequence keeps per subtree: leaves, live text bytes, and the leaves' own heap
/// (each `Arc`'d leaf with its runs' and its text's capacity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LeafSum {
    leaves: u64,
    bytes: u64,
    heap: u64,
    /// Collapsed runs (to find the nearest collapsed element before one in O(log n)).
    col: u64,
    /// Elements in S (to find the nearest element in S before one in O(log n)).
    ins: u64,
}

impl Measure<Arc<Leaf>> for LeafSum {
    fn of(l: &Arc<Leaf>) -> Self {
        let heap = 16 + std::mem::size_of::<Leaf>() + l.runs.heap() + l.text.capacity();
        LeafSum {
            leaves: 1,
            bytes: l.text.len() as u64,
            heap: heap as u64,
            col: l.runs.ncol(),
            ins: l.ins,
        }
    }
    fn plus(self, o: Self) -> Self {
        LeafSum {
            leaves: self.leaves + o.leaves,
            bytes: self.bytes + o.bytes,
            heap: self.heap + o.heap,
            col: self.col + o.col,
            ins: self.ins + o.ins,
        }
    }
    fn minus(self, o: Self) -> Self {
        // a part of `self`: no field goes below zero
        LeafSum {
            leaves: self.leaves.saturating_sub(o.leaves),
            bytes: self.bytes.saturating_sub(o.bytes),
            heap: self.heap.saturating_sub(o.heap),
            col: self.col.saturating_sub(o.col),
            ins: self.ins.saturating_sub(o.ins),
        }
    }
}

/// Bytes of room a leaf's text takes when it must grow.
const TEXT_STEP: usize = 32;

/// Runs per leaf when a load packs them: nearly full, so the next edits in a leaf don't split it
/// at once.
const PACK_RUNS: usize = MAX_LEAF_RUNS * 7 / 8;

/// The most room an appended leaf leaves above the leaf before it. The first leaf is labelled
/// 0 and a leaf is only ever made right after another, so labels grow upwards: text typed at
/// the end takes 2^32 leaves before any relabelling.
const LABEL_STEP: u128 = 1 << 32;

impl Leaf {
    fn byte_start(&self, ri: usize) -> usize {
        self.runs.bytes_before(ri)
    }
}

/// Where an element is: its leaf's label, run index in the leaf, offset in the run (ordered
/// as the list is).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Loc {
    lab: u64,
    ri: usize,
    off: u64,
}

/// What [`RootText::place`] found: the list position, the index among the explicit children, and
/// the node's right siblings around it (the tour's place).
struct Placed {
    at: Anchor,
    idx: usize,
    prev: Option<RawId>,
    next: Option<RawId>,
}

/// A planned insert ([`RootText::plan_insert`]): where it goes, its index among its parent's
/// explicit children, its neighbours there (for the tour) and whether it is the implicit child.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlannedInsert {
    at: Anchor,
    idx: usize,
    around: (Option<RawId>, Option<RawId>),
    implicit: bool,
}

/// Where a new run goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anchor {
    Start,
    After(RawId),
    Before(RawId),
}

/// A piece of an inserted segment: `len` scalars with content (`Some`, exactly `len` scalars)
/// or content-less (`None`: purged), and a provenance root. The content is borrowed where its
/// owner outlives the segment (an edit's own text, integrated within the edit) and owned elsewhere.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Piece<'a> {
    pub(crate) len: u64,
    pub(crate) text: Option<std::borrow::Cow<'a, str>>,
    pub(crate) prov: Option<RawId>,
}

/// One inserted segment: its first ID, its first scalar's placement, its right origin and
/// its pieces (consecutive IDs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Seg<'a> {
    pub(crate) first: RawId,
    pub(crate) parent: Option<RawId>,
    pub(crate) side: Side,
    pub(crate) ro: Option<RawId>,
    pub(crate) pieces: Vec<Piece<'a>>,
}

/// One run of a checkpoint's list ([`RootText::export_runs`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExportRun {
    pub(crate) first: RawId,
    pub(crate) len: u64,
    pub(crate) place: Option<Place>,
    pub(crate) ro: Option<RawId>,
    pub(crate) prov: Option<RawId>,
    pub(crate) text: Option<String>,
    /// [`Ent::col`]'s flags (0: resident).
    pub(crate) col: u8,
}

/// The checkpoint run [`RootText::export_scan`] has so far: its first ID, length, provenance root,
/// right origin, flags, and whether it is live.
type ScanSoFar = (RawId, u64, Option<RawId>, Option<RawId>, u8, bool);

/// One stored run as [`RootText::export_scan`] walks it: its entry, its live text in its leaf,
/// and whether it joins the checkpoint run before it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScanRun<'a> {
    pub(crate) first: RawId,
    pub(crate) len: u64,
    pub(crate) place: Option<Place>,
    pub(crate) ro: Option<RawId>,
    pub(crate) prov: Option<RawId>,
    /// [`Ent::col`]'s flags.
    pub(crate) col: u8,
    pub(crate) text: Option<&'a str>,
    pub(crate) joins: bool,
}

/// A live run a delete hid: its IDs, scalars, bytes and provenance root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Hidden {
    pub(crate) id: RawId,
    pub(crate) len: u64,
    /// The text it held (kept only for the change's hunks, then dropped).
    pub(crate) text: String,
    pub(crate) prov: Option<RawId>,
}

/// A piece of a run of IDs where it is now: `(first, len, live, start byte, bytes)`.
pub(crate) type PieceAt = (RawId, u64, bool, u64, u64);

/// A run of the element list ([`RootText::order_runs`]): `(first, len, live)`.
#[cfg(fuzzing)]
pub(crate) type OrderRun = (RawId, u64, bool);

/// One batch's walk over a text that doesn't change meanwhile ([`RootText::pieces_keyed_in`]): each
/// touched leaf and the live bytes before it. A tree map, no hashing.
#[derive(Default)]
pub(crate) struct PieceWalk<'a> {
    leaves: std::collections::BTreeMap<u64, SeenLeaf<'a>>,
}

struct SeenLeaf<'a> {
    leaf: &'a Leaf,
    before: u64,
    /// From the second visit on: each run's first byte in the leaf's text.
    starts: Vec<usize>,
    visits: u32,
}

/// An element's list-order key: its leaf's label, its run's index there, its offset in the run.
pub(crate) type OrderKey = (u64, usize, u64);

/// A live piece of the text: its IDs, its byte range in the text and its provenance root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LivePiece {
    pub(crate) id: RawId,
    pub(crate) len: u64,
    pub(crate) start: u64,
    pub(crate) bytes: u64,
    pub(crate) prov: Option<RawId>,
}

/// One text root.
#[derive(Clone, Debug, Default)]
pub(crate) struct RootText {
    /// The leaves in list order, keyed by order label, with leaves, bytes and heap per subtree.
    leaves: SumMap<u64, Arc<Leaf>, LeafSum>,
    ids: IdIndex,
    /// Each leaf number's order label (leaves are numbered as they are made, never removed).
    labs: ChunkVec<u64>,
    /// Explicit children per (side tag, parent), in sibling order.
    kids: ChunkMap<(u8, RawId), Sibs>,
    /// The heap of the `kids` vectors (their capacities), kept as they change.
    kids_heap: u64,
    /// Live text bytes.
    bytes: u64,
    /// Elements held (live and hidden).
    elems: u64,
    /// The Euler tour of the resident part (`tour.rs`), once a placement walk has needed it.
    tour: Option<Box<Tour>>,
    /// The placement walk's steps since `Doc::apply` last reset it (see `place`).
    pub(crate) walk: u64,
    /// Its cap for the update being applied (0: none, as outside `Doc::apply`).
    pub(crate) walk_cap: u64,
    col_elems: u64,
    /// Per agent, the seq up to which its elements are collapsed (C's prefix
    /// `next` at the last collapse).
    /// Sorted by agent; its capacity is in the meter's count.
    col_upto: Vec<(u64, u64)>,
    /// This root's copy of S's marks per agent (seqs below it are in S), sorted by agent,
    /// kept by [`RootText::stable_advanced`]; its capacity is in the meter's count.
    s_marks: Vec<(u64, u64)>,
    /// Per (side tag, parent), its explicit children in S (counted when each enters S, while
    /// resident; a collapsed parent's children below C are its bits).
    kids_s: ChunkMap<(u8, RawId), u32>,
    /// Single-replica mode: `kids_s` is dropped and not kept,
    /// because nothing reads it there outside a load's replay (the door and apply are refused);
    /// [`RootText::rebuild_kids_s`] restores it before the mode is left.
    kids_s_off: bool,
    /// The maximal spans of one agent's IDs whose every ID is an element of this root and hidden:
    /// span start -> its end (exclusive seq). A function of the
    /// (ID, visible) set alone, never of the leaf layout: written by [`RootText::hide`] and by
    /// [`RootText::put`] of a hidden run (the only two ways an element becomes or is made
    /// hidden), read by `hide` and [`RootText::has_run`] to skip a hidden span in one lookup.
    /// Sound only while no element becomes visible again: no write removes or shrinks a span
    /// (visibility is one-way; the pre-gate's `vis-one-way` cell checks every `vis` write).
    hidden: ChunkMap<RawId, u64>,
    /// The work [`RootText::stable_advanced`] has done (entries, runs visited, leaves
    /// recounted), for the meter.
    pub(crate) s_work: u64,
    /// Rule C's charges at check time ([`RootText::admit`]), cumulative; the check reads the
    /// difference and the token carries it into the update's walk sum.
    rulec_steps: Steps,
    /// Rule C's actual steps (runs read, descents), cumulative: metered, never charged (they
    /// depend on the leaf layout, which differs between replicas).
    rulec_work: Steps,
    /// Debug builds: every (side tag, element) whose collapsed bit was ever set, to assert the
    /// bits are monotone (never set → clear) at every collapse and purge.
    #[cfg(debug_assertions)]
    bits_seen: Option<Arc<std::collections::BTreeSet<(u8, RawId)>>>,
}

fn add(id: RawId, k: u64) -> RawId {
    RawId::new(id.agent, id.seq.saturating_add(k))
}

fn prov_at(p: Option<RawId>, k: u64) -> Option<RawId> {
    p.map(|p| add(p, k))
}

/// The byte length of the first `n` scalars of `s` (all of it if it has fewer).
fn scalar_bytes(s: &str, n: u64) -> usize {
    if n == 0 {
        return 0;
    }
    match s.char_indices().nth(n as usize) {
        Some((b, _)) => b,
        None => s.len(),
    }
}

/// A checkpoint's collapsed runs laid out on an empty root as they are read (streamed): each
/// run, in list order, cut into the pieces the per-run way cuts
/// (`RootText::push_collapsed`, kept in test builds; [`collapsed_pieces`]); the leaves filled in
/// list order exactly as [`RootText::repack`] fills them ([`PACK_RUNS`] runs, or fewer at
/// [`MAX_LEAF_BYTES`]) under evenly spaced labels, each closed into the leaf map's bottom-up build
/// as it fills; the pieces' ID index entries spilled part by part and merged by ID at the end
/// ([`Spill`]) into the index's bottom-up build ([`CollapsedIndexBuilder`]). No per-run insert, no
/// repack, no list of the pieces or of the leaves: above the root itself it holds one leaf being
/// filled, one part's sort scratch and the spill (which stands in for the index not built yet).
#[derive(Debug, Default)]
pub(crate) struct CollapsedBuild {
    leaves: SortedBuilder<u64, Arc<Leaf>, LeafSum>,
    labs: ChunkVec<u64>,
    spill: Spill,
    group: Vec<Run>,
    text: String,
    /// The agent table's scratch, kept between leaves (`Runs::from_runs_in`).
    agents: Vec<u64>,
    bytes: u64,
    elems: u64,
    /// Set when the layout's self-check finds a mismatch.
    self_check_failed: bool,
    /// The hidden runs laid out, as `(first, end)` spans, runs of one agent that continue each
    /// other joined as they come: SPILLED like the index pieces (compact sorted batches, no list of
    /// them) and merged in ID order by [`CollapsedBuild::finish`] straight into the root's
    /// hidden-span summary, so no list of the spans is held at a load's top.
    hidden: Spill,
    /// The hidden span still growing (the last one laid out), not yet spilled.
    hidden_open: Option<(RawId, u64)>,
}

impl CollapsedBuild {
    /// The leaf being filled closed: numbered next, labelled evenly, its text at exact capacity.
    fn close(&mut self) -> R<()> {
        if self.group.is_empty() {
            return Ok(());
        }
        let num = self.labs.len() as u64;
        let lab = u64::try_from(u128::from(num) * LABEL_STEP).map_err(|_| bug("leaf label"))?;
        let t = build_frees_now();
        self.labs.push(lab);
        build_frees_since(BuildSite::Labs, t);
        let t = build_frees_now();
        let runs = Runs::from_runs_in(&self.group, &mut self.agents);
        build_frees_since(BuildSite::FromRuns, t);
        let t = build_frees_now();
        // every run here is collapsed, all of it in S (C is a subset of S), as `ins_of_run` says
        let ins = self.group.iter().map(|r| r.len).sum();
        self.leaves.push(
            lab,
            Arc::new(Leaf {
                runs,
                text: String::from(self.text.as_str()),
                num,
                ins,
            }),
        );
        build_frees_since(BuildSite::Leaves, t);
        self.group.clear();
        self.text.clear();
        Ok(())
    }

    /// The next collapsed run of the list, `rt` the root being built (its debug bits noted).
    ///
    /// The self-check, in every build: each
    /// piece as stored is held to the run, derived apart from the piece split (its first ID, its
    /// flags: the run's left bit on the first piece, its right bit on the last, `COL_RIGHT`
    /// inside; its provenance `prov_at`; its text the run's next bytes; its liveness), and the
    /// pieces to the whole run (every element, every byte). O(1) per piece, no lookup. A miss
    /// sets [`CollapsedBuild::self_check_failed`]: the load refuses (an engine bug).
    pub(crate) fn push(
        &mut self,
        rt: &mut RootText,
        first: RawId,
        len: u64,
        t: Option<&str>,
        prov: Option<RawId>,
        col: u8,
    ) -> R<()> {
        let whole = t;
        let (mut k, mut off, mut ok) = (0u64, 0usize, true);
        collapsed_pieces(
            first,
            len,
            t,
            prov,
            col,
            |id, take, chunk, piece_prov, c| {
                let b = chunk.map_or(0, str::len);
                if self.group.len() >= PACK_RUNS
                    || (!self.group.is_empty() && self.text.len() + b > MAX_LEAF_BYTES)
                {
                    self.close()?;
                }
                if self.group.capacity() == 0 {
                    self.group.reserve_exact(PACK_RUNS);
                }
                if let Some(x) = chunk {
                    self.text.push_str(x);
                }
                self.group.push(Run {
                    id,
                    len: take,
                    bytes: b as u64,
                    vis: chunk.is_some(),
                    col: true,
                });
                let t = build_frees_now();
                self.spill.push(IdPiece {
                    id,
                    len: take,
                    leaf: self.labs.len() as u64,
                    col: c,
                    prov: piece_prov,
                });
                build_frees_since(BuildSite::Spill, t);
                let t = build_frees_now();
                rt.saw_bits(id, add(id, take - 1), c);
                build_frees_since(BuildSite::SawBits, t);
                self.bytes += b as u64;
                self.elems += take;
                // the self-check: the piece as stored, against the run
                let want = COL
                    | if k == 0 { col & COL_LEFT } else { 0 }
                    | if k + take == len {
                        col & COL_RIGHT
                    } else {
                        COL_RIGHT
                    };
                let text_ok = match (whole, chunk) {
                    (Some(w), Some(x)) => {
                        let same = piece_is_source_slice(w, off, x);
                        #[cfg(debug_assertions)]
                        fb1_bytes_agree(w, off, x, same);
                        // unstable-verify-shortcuts in a release build: the same byte compare, added beside it
                        #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
                        if same
                            && off.checked_add(x.len()).and_then(|end| w.get(off..end)) != Some(x)
                        {
                            shortcut_disagreed!("V12");
                        }
                        same
                    }
                    (None, None) => true,
                    _ => false,
                };
                ok &= take > 0
                    && id == add(first, k)
                    && c == want
                    && piece_prov == prov_at(prov, k)
                    && text_ok;
                k += take;
                off += b;
                Ok(())
            },
        )?;
        if !(ok && k == len && off == whole.map_or(0, str::len)) {
            self.self_check_failed = true;
        }
        // a hidden run: its IDs join the hidden spans at the finish (as `put` notes them)
        if whole.is_none() && !false {
            let end = first.seq.saturating_add(len);
            match self.hidden_open.as_mut() {
                Some((k, e)) if k.agent == first.agent && *e == first.seq => *e = end,
                _ => {
                    if let Some(done) = self.hidden_open.replace((first, end)) {
                        self.hidden.push(hidden_piece(done));
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether the self-check of [`CollapsedBuild::push`] found a piece laid out unlike its
    /// run (an engine bug: the load refuses).
    pub(crate) fn self_check_failed(&self) -> bool {
        self.self_check_failed
    }

    /// The root laid out: the last leaf closed, the pieces merged by ID into the index. `false`
    /// (and the root left empty) when two pieces overlap; with the spill's stats.
    pub(crate) fn finish(mut self, rt: &mut RootText) -> R<(bool, SpillStats)> {
        self.close()?;
        let spill = std::mem::take(&mut self.spill);
        let mut ix = CollapsedIndexBuilder::default();
        // C's per-agent `next` as far as these runs reach (the load sets the checkpoint's own after)
        let mut upto: Vec<(u64, u64)> = Vec::new();
        let mut last: Option<(RawId, u64)> = None;
        let mut overlap = false;
        let stats = spill.merge(|p| {
            if overlap {
                return Ok(());
            }
            if last.is_some_and(|(id, len)| {
                id.agent == p.id.agent && id.seq.saturating_add(len) > p.id.seq
            }) {
                overlap = true;
                return Ok(());
            }
            last = Some((p.id, p.len));
            let end = p.id.seq.saturating_add(p.len);
            match upto.last_mut() {
                Some(u) if u.0 == p.id.agent => u.1 = u.1.max(end),
                _ => upto.push((p.id.agent, end)),
            }
            ix.push(p.id, p.len, p.leaf, p.col, p.prov);
            Ok(())
        })?;
        bench_count!(LoadBulkCollapsed, stats.pieces);
        if overlap {
            return Ok((false, stats));
        }
        rt.ids = ix.finish();
        rt.leaves = self.leaves.finish();
        rt.labs = std::mem::take(&mut self.labs);
        rt.bytes += self.bytes;
        rt.elems += self.elems;
        let elems = self.elems;
        rt.col_elems += elems;
        rt.set_collapsed_upto(&upto);
        if let Some(done) = self.hidden_open.take() {
            self.hidden.push(hidden_piece(done));
        }
        let hidden = std::mem::take(&mut self.hidden);
        // the spans come out of the merge in ID order; one joined span is held at a time
        let fresh = rt.hidden.len() == 0;
        let mut summary: SortedBuilder<RawId, u64, ()> = SortedBuilder::new();
        let mut span: Option<(RawId, u64)> = None;
        let mut put = |(id, end): (RawId, u64), rt: &mut RootText| -> R<()> {
            if fresh {
                summary.push(id, end);
                Ok(())
            } else {
                rt.note_hidden(id, end);
                Ok(())
            }
        };
        hidden.merge(|p| {
            let end = p.id.seq.saturating_add(p.len);
            match span.as_mut() {
                Some((k, e)) if k.agent == p.id.agent && *e >= p.id.seq => *e = (*e).max(end),
                _ => {
                    if let Some(done) = span.replace((p.id, end)) {
                        put(done, rt)?;
                    }
                }
            }
            Ok(())
        })?;
        if let Some(done) = span {
            put(done, rt)?;
        }
        if fresh {
            rt.hidden = summary.finish();
        }
        Ok((true, stats))
    }
}

/// A hidden span `(first, end)` as a spill piece (its length; no leaf, flags or provenance).
fn hidden_piece((first, end): (RawId, u64)) -> IdPiece {
    IdPiece {
        id: first,
        len: end.saturating_sub(first.seq),
        leaf: 0,
        col: 0,
        prov: None,
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum BuildSite {
    /// A leaf's label pushed (`ChunkVec`).
    Labs = 0,
    /// A leaf's runs packed (`Runs::from_runs`).
    FromRuns = 1,
    /// A leaf (its `Arc`, its text) pushed to the leaves' builder.
    Leaves = 2,
    /// A piece pushed to the spill (its batches sorted and written).
    Spill = 3,
    /// The debug builds' bits seen noted.
    SawBits = 4,
}

#[inline(always)]
fn build_frees_now() -> u64 {
    0
}

#[inline(always)]
fn build_frees_since(_: BuildSite, _: u64) {}

/// The pieces a load lays a checkpoint's collapsed run out in, each `(first, len, text,
/// provenance root, flags)` to `f`, in list order: a live run in pieces of at most `MAX_RUN`
/// scalars, a hidden one whole; the left bit on the first piece only, the right bit on the last,
/// and every inner boundary carrying the implied right bit (the next piece is its right child
/// below C); piece k's provenance root the run's plus k. One cut for the bulk build and its
/// oracle alike.
fn collapsed_pieces<'a>(
    first: RawId,
    len: u64,
    text: Option<&'a str>,
    prov: Option<RawId>,
    col: u8,
    mut f: impl FnMut(RawId, u64, Option<&'a str>, Option<RawId>, u8) -> R<()>,
) -> R<()> {
    let mut k = 0u64;
    let mut rest = text;
    while k < len {
        let take = if text.is_some() {
            (len - k).min(MAX_RUN)
        } else {
            len - k
        };
        let (chunk, tail) = match rest {
            Some(s) => {
                let b = scalar_bytes(s, take);
                (Some(s.get(..b).ok_or(bug("piece text"))?), s.get(b..))
            }
            None => (None, None),
        };
        rest = tail;
        let mut c = COL;
        if k == 0 {
            c |= col & COL_LEFT;
        }
        c |= if k + take == len {
            col & COL_RIGHT
        } else {
            COL_RIGHT
        };
        let piece_prov = prov_at(prov, k);
        f(add(first, k), take, chunk, piece_prov, c)?;
        k += take;
    }
    Ok(())
}

/// The self-check's text term: whether `piece` IS the sub-slice of `whole` starting at byte `off`, the same
/// memory and not merely the same bytes. `whole.get` bounds the range and puts both ends on scalar
/// boundaries; the pointers then compare in O(1), where comparing the bytes reads every byte of the
/// document's text once more. A `true` here implies `whole[off..off + piece.len()] == piece`: one
/// `&str` borrow of the same bytes can't differ from itself. So this accepts only what the byte
/// compare accepts, and it refuses two things the byte compare lets through: equal bytes at another
/// offset of `whole`, and equal bytes in another buffer. With `off` advanced by each piece's length
/// and the end check of [`CollapsedBuild::push`] (`off == whole.len()`), the pieces are contiguous
/// and cover `whole`.
///
/// **This relies on every piece being a slice of `whole`.** [`collapsed_pieces`] guarantees that
/// it only ever cuts `whole` front to back. Any change that copies or re-buffers a piece
/// on its way here fails this check LOUDLY ON HONEST LOADS: every such load is refused with `MPCE-E563` and
/// `load_check_meter().build_check_failures` counts it. A failure of that kind is a code change to
/// review, not a corrupt document. Test and debug builds also run the byte compare beside this
/// check on every piece ([`fb1_bytes_agree`]); release builds run this check alone.
pub(crate) fn piece_is_source_slice(whole: &str, off: usize, piece: &str) -> bool {
    off.checked_add(piece.len())
        .and_then(|end| whole.get(off..end))
        .is_some_and(|w| std::ptr::eq(w.as_ptr(), piece.as_ptr()))
}

/// The self-check's byte compare: whether `whole` holds exactly `piece`'s bytes at byte `off`. Test and debug
/// builds only; release builds run [`piece_is_source_slice`] alone.
#[cfg(debug_assertions)]
pub(crate) fn piece_bytes_equal(whole: &str, off: usize, piece: &str) -> bool {
    off.checked_add(piece.len())
        .and_then(|end| whole.get(off..end))
        == Some(piece)
}

/// Test and debug builds, beside the self-check's pointer check on every piece: a piece the pointer check
/// accepts must also pass the byte compare. The other direction isn't asserted: the pointer check
/// also refuses equal bytes that aren't the source's own slice.
#[cfg(debug_assertions)]
fn fb1_bytes_agree(whole: &str, off: usize, piece: &str, same: bool) {
    let bytes = piece_bytes_equal(whole, off, piece);
    assert!(
        !same || bytes,
        "the pointer check accepted a piece the byte compare refuses (at byte {off}, {} bytes)",
        piece.len()
    );
}

/// Whether run `b` continues run `a` as far as the runs tell (IDs, liveness, the live-run
/// cap); [`ents_continue`] is the rest.
fn runs_continue(a: &Run, b: &Run) -> bool {
    a.id.agent == b.id.agent
        && a.id.seq.checked_add(a.len) == Some(b.id.seq)
        && a.vis == b.vis
        && a.col == b.col
        && (!a.vis || a.len + b.len <= MAX_RUN)
}

/// Whether run `b`'s entry `eb` continues run `a`'s (`a_len` elements, entry `ea`): an implicit
/// continuation with the same right origin and continuing provenance.
fn ents_continue(a_len: u64, ea: &Ent, eb: &Ent) -> bool {
    let prov_ok = match (ea.prov, eb.prov) {
        (None, None) => true,
        (Some(x), Some(y)) => x.agent == y.agent && x.seq.checked_add(a_len) == Some(y.seq),
        _ => false,
    };
    if !prov_ok || (ea.col & COL) != (eb.col & COL) {
        return false;
    }
    if ea.col & COL != 0 {
        debug_assert!(ea.col & COL_RIGHT == 0 || eb.col & COL_LEFT == 0, "a collapsed run's first element with a left child below C right after a collapsed element with a right child");
        return ea.col & COL_RIGHT != 0;
    }
    eb.place.is_none() && eb.ro == ea.ro
}

/// Join run `ri + 1` (`b`) into run `ri` of `leaf` (the runs only; the caller fixes the ID index).
fn join(leaf: &mut Leaf, ri: usize, b: &Run) {
    leaf.runs.remove(ri + 1);
    if let Some(mut x) = leaf.runs.get(ri) {
        x.len += b.len;
        x.bytes += b.bytes;
        leaf.runs.set(ri, x);
    }
}

/// Split run `ri` of `leaf` at element offset `k` (0 < k < len), with its ID index entries.
fn split_in(leaf: &mut Leaf, ids: &mut IdIndex, ri: usize, k: u64) -> R<()> {
    let r = leaf.runs.get(ri).ok_or(bug("run index"))?;
    if k == 0 || k >= r.len {
        return Err(bug("split outside the run"));
    }
    let b1 = if !r.vis {
        0
    } else if r.bytes == r.len {
        k
    } else {
        let bs = leaf.byte_start(ri);
        scalar_bytes(
            leaf.text
                .get(bs..bs + r.bytes as usize)
                .ok_or(bug("leaf text"))?,
            k,
        ) as u64
    };
    let r1 = Run {
        id: r.id,
        len: k,
        bytes: b1,
        vis: r.vis,
        col: r.col,
    };
    let r2 = Run {
        id: add(r.id, k),
        len: r.len - k,
        bytes: r.bytes - b1,
        vis: r.vis,
        col: r.col,
    };
    leaf.runs.set(ri, r1);
    leaf.runs.insert(ri + 1, r2);
    let e = ids.get_slim(r.id).ok_or(bug("run without its entry"))?;
    let prov = ids.prov_first(r.id).ok_or(bug("run without its entry"))?;
    // a collapsed run's pieces: the first keeps the left bit and its last element has
    // the next as right child below C; the second has no left child below C (it would sit
    // between) and keeps the right bit
    let (c1, col) = if e.col & COL != 0 {
        (e.col | COL_RIGHT, e.col & (COL | COL_RIGHT))
    } else {
        (e.col, 0)
    };
    ids.set_len_col(r.id, k, c1)
        .ok_or(bug("run without its entry"))?;
    let prov2 = prov_at(prov, k);
    ids.insert_piece(r2.id, r.len - k, e.leaf, prov2, col);
    Ok(())
}

/// Merge run `ri + 1` of `leaf` into run `ri` if they continue each other, with the ID index.
/// Whether it did.
fn merge_in(leaf: &mut Leaf, ids: &mut IdIndex, ri: usize) -> R<bool> {
    let (Some(a), Some(b)) = (leaf.runs.get(ri), leaf.runs.get(ri + 1)) else {
        return Ok(false);
    };
    if !runs_continue(&a, &b) {
        return Ok(false);
    }
    let sa = ids.get_slim(a.id).ok_or(bug("run without its entry"))?;
    let sb = ids.get_slim(b.id).ok_or(bug("run without its entry"))?;
    let ignore_prov = false;
    let continues = if (sa.col ^ sb.col) & COL != 0 {
        false
    } else if !ignore_prov && (sa.prov || sb.prov || (sb.res && sb.col & COL == 0)) {
        let ea = ids.get(a.id).ok_or(bug("run without its entry"))?;
        let eb = ids.get(b.id).ok_or(bug("run without its entry"))?;
        ents_continue(a.len, &ea, &eb)
    } else if sa.col & COL != 0 {
        debug_assert!(sa.col & COL_RIGHT == 0 || sb.col & COL_LEFT == 0, "a collapsed run's first element with a left child below C right after a collapsed element with a right child");
        sa.col & COL_RIGHT != 0
    } else {
        true
    };
    if !continues {
        return Ok(false);
    }
    join(leaf, ri, &b);
    ids.remove(b.id);
    let col = if sa.col & COL != 0 {
        COL | (sa.col & COL_LEFT) | (sb.col & COL_RIGHT)
    } else {
        sa.col
    };
    ids.set_len_col(a.id, sa.len + sb.len, col)
        .ok_or(bug("run without its entry"))?;
    Ok(true)
}

/// A leaf, writable: copied first if a clone shares it (counted, for the profile of what a first
/// write after a fork or a backup copies).
fn leaf_mut(l: &mut Arc<Leaf>) -> &mut Leaf {
    Arc::make_mut(l)
}

/// Whether collapsed `p` (in run `k` of `len` elements with flags `col`) has a right child
/// below C.
fn right_below_c(p: RawId, k: RawId, len: u64, col: u8) -> bool {
    p.seq.saturating_add(1) < k.seq.saturating_add(len) || col & COL_RIGHT != 0
}

/// A cumulative step count written through `&self` (rule C's check-time walk): a meter, not
/// state. Its `Debug` leaves the count out, so the state digest (`Doc::state_digest`, the Debug
/// form of the roots) is unchanged by a check, refused or not.
#[derive(Default)]
struct Steps(std::sync::atomic::AtomicU64);

impl std::fmt::Debug for Steps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Steps(meter)")
    }
}

impl Clone for Steps {
    fn clone(&self) -> Self {
        Steps(std::sync::atomic::AtomicU64::new(self.get()))
    }
}

impl Steps {
    fn get(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn add(&self, n: u64) {
        self.0.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Rule C's charge for a Side::Left placement whose R is in S. Fixed, so it is a
/// function of the op and S alone and every replica charges alike: the refusal this charge leads to
/// (E960) is the same on every replica. That holds for the placement's charge, not for the graph's
/// walks: what a walk visits can depend on the order a replica applied the changes in. 256 in a
/// release build, 136 in a test build. Any other judgment with something in S is charged 1.
const RULEC_CHARGE: u64 = 2 * MAX_LEAF_RUNS as u64 + 128;

/// An agent's mark in `marks` (sorted by agent; 0: none of its seqs in S).
fn mark_in(marks: &[(u64, u64)], a: u64) -> u64 {
    marks
        .binary_search_by_key(&a, |x| x.0)
        .ok()
        .and_then(|i| marks.get(i))
        .map_or(0, |x| x.1)
}

/// The elements of run `r` in S: a prefix of it (an agent's part of S is a prefix of its
/// line), all of a collapsed one (C ⊆ S).
fn ins_of_run(marks: &[(u64, u64)], r: &Run) -> u64 {
    if r.col {
        return r.len;
    }
    mark_in(marks, r.id.agent)
        .saturating_sub(r.id.seq)
        .min(r.len)
}

fn ins_of_runs(marks: &[(u64, u64)], runs: &Runs) -> u64 {
    runs.iter().map(|r| ins_of_run(marks, &r)).sum()
}

impl RootText {
    // ---------------------------------------------------------------------------------
    // counters

    /// Live text bytes.
    pub(crate) fn len_bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn runs(&self) -> u64 {
        self.ids.len() as u64
    }

    /// The runs holding a provenance root (the ID index's side map), O(1): a compacted checkpoint
    /// writes one more ID for each (`Meter::checkpoint_bytes_bound`).
    pub(crate) fn prov_runs(&self) -> u64 {
        self.ids.prov_len() as u64
    }

    /// At least the runs a checkpoint of this root lists (`Meter::checkpoint_bytes_bound`), O(1):
    /// its index runs, each hidden span splitting one at most into three. A checkpoint run is
    /// maximal: it joins stored runs, never splits one but at a liveness change.
    pub(crate) fn ckpt_runs_bound(&self) -> u64 {
        (self.ids.len() as u64).saturating_add(2 * self.hidden.len() as u64)
    }

    /// Leaves, deleted text's included (`Meter::text_leaves`), O(1).
    pub(crate) fn leaf_count(&self) -> u64 {
        self.leaves.len() as u64
    }

    /// Bytes held (structure sizes, for the meter), O(1): the three trees' nodes, the leaves
    /// and the sibling vectors.
    pub(crate) fn heap_bytes(&self) -> u64 {
        (self.leaves.heap_bytes()
            + self.ids.heap_bytes()
            + self.labs.heap_bytes()
            + self.kids.heap_bytes()
            + self.col_upto.capacity() * std::mem::size_of::<(u64, u64)>()
            + self.s_marks.capacity() * std::mem::size_of::<(u64, u64)>()
            + self.kids_s.heap_bytes()
            + self
                .tour
                .as_ref()
                .map_or(0, |t| std::mem::size_of::<Tour>() + t.heap_bytes())) as u64
            + self.leaves.sum().heap
            + self.kids_heap
            + self.hidden.heap_bytes() as u64
    }

    // ---------------------------------------------------------------------------------
    // the ID index

    /// The run holding `id`: its first ID and entry.
    pub(crate) fn ent_of(&self, id: RawId) -> Option<(RawId, Ent)> {
        self.ids.ent_of(id)
    }

    /// The run holding `id`: its first ID and its entry without placement, right origin or
    /// provenance (one block read).
    fn slim_of(&self, id: RawId) -> Option<(RawId, Slim)> {
        self.ids.slim_of(id)
    }

    /// Whether `id` is an element of this root.
    pub(crate) fn has(&self, id: RawId) -> bool {
        self.slim_of(id).is_some()
    }

    /// The end (exclusive seq) of the run holding `id`, if one does: the elements `id ..` that end
    /// are all of this root, read in one lookup (what [`Self::has`] reads, for a whole run).
    pub(crate) fn run_end(&self, id: RawId) -> Option<u64> {
        self.slim_of(id).map(|(k, e)| k.seq.saturating_add(e.len))
    }

    pub(crate) fn overlaps(&self, id: RawId, len: u64) -> bool {
        let end = id.seq.saturating_add(len);
        self.has(id)
            || self
                .ids
                .range_from(id)
                .next()
                .is_some_and(|(k, _)| k.agent == id.agent && k.seq < end)
    }

    /// Every run's first ID and length, ascending by first ID (a load's cross-root seen check).
    pub(crate) fn id_runs(&self) -> impl Iterator<Item = (RawId, u64)> + '_ {
        self.ids
            .range_from(RawId::new(0, 0))
            .map(|(k, s)| (k, s.len))
    }

    /// Whether every element of `id .. id + len` is an element of this root. A hidden span
    /// (`RootText::hidden`) is all elements of this root: skipped in one lookup.
    pub(crate) fn has_run(&self, id: RawId, len: u64) -> bool {
        let mut cur = id;
        let end = id.seq.saturating_add(len);
        while cur.seq < end {
            if let Some(e) = self.hidden_end(cur) {
                bench_count!(RopeHiddenSkip, e.saturating_sub(cur.seq));
                cur = RawId::new(id.agent, e);
                continue;
            }
            bench_count!(RopeHiddenWalkRun, 1u64);
            match self.slim_of(cur) {
                Some((k, e)) => cur = RawId::new(id.agent, k.seq.saturating_add(e.len)),
                None => return false,
            }
        }
        true
    }

    /// The end (exclusive seq) of the hidden span holding `id`, if one does.
    fn hidden_end(&self, id: RawId) -> Option<u64> {
        if false {
            return None;
        }
        let (k, end) = self.hidden.floor(&id)?;
        (k.agent == id.agent && id.seq < *end).then_some(*end)
    }

    /// Note `a.seq .. end` of `a.agent`, all elements of this root, as hidden: one span with
    /// every span it touches or overlaps (so the spans stay maximal).
    fn note_hidden(&mut self, a: RawId, end: u64) {
        let (mut lo, mut hi) = (a.seq, end);
        if let Some((k, e)) = self.hidden.floor(&a) {
            if k.agent == a.agent && *e >= lo {
                lo = k.seq;
            }
        }
        let mut merged = 0u64;
        loop {
            let from = RawId::new(a.agent, lo);
            let next = self.hidden.range_from(&from).next().map(|(k, e)| (*k, *e));
            match next {
                Some((k, e)) if k.agent == a.agent && k.seq <= hi => {
                    self.hidden.remove(&k);
                    hi = hi.max(e);
                    merged += 1;
                }
                _ => break,
            }
        }
        bench_count!(RopeHiddenNote, merged);
        let _ = merged;
        self.hidden.insert(RawId::new(a.agent, lo), hi);
    }

    /// The order label of leaf number `num`.
    fn lab(&self, num: u64) -> R<u64> {
        usize::try_from(num)
            .ok()
            .and_then(|i| self.labs.get(i))
            .copied()
            .ok_or(bug("leaf number"))
    }

    /// A number for a new leaf labelled `lab`.
    fn new_leaf_num(&mut self, lab: u64) -> u64 {
        self.labs.push(lab);
        self.labs.len() as u64 - 1
    }

    fn leaf(&self, lab: u64) -> R<&Leaf> {
        self.leaves.get(&lab).map(|l| &**l).ok_or(bug("leaf label"))
    }

    fn loc(&self, id: RawId) -> R<Loc> {
        self.loc_in(id).map(|(l, _)| l)
    }

    /// [`RootText::loc`], with the leaf it is in.
    fn loc_in(&self, id: RawId) -> R<(Loc, &Leaf)> {
        let (k, e) = self.slim_of(id).ok_or(bug("element not in its root"))?;
        let lab = self.lab(e.leaf)?;
        let leaf = self.leaf(lab)?;
        let ri = leaf.runs.position(k).ok_or(bug("run not in its leaf"))?;
        Ok((
            Loc {
                lab,
                ri,
                off: id.seq - k.seq,
            },
            leaf,
        ))
    }

    /// [`RootText::loc_in`], with the live bytes of the leaves before its leaf (one walk down
    /// the leaves for both).
    fn loc_at(&self, id: RawId) -> R<(Loc, &Leaf, u64)> {
        let (k, e) = self.slim_of(id).ok_or(bug("element not in its root"))?;
        let lab = self.lab(e.leaf)?;
        let (leaf, sum) = self.leaves.get_with_prefix(&lab).ok_or(bug("leaf label"))?;
        let ri = leaf.runs.position(k).ok_or(bug("run not in its leaf"))?;
        Ok((
            Loc {
                lab,
                ri,
                off: id.seq - k.seq,
            },
            &**leaf,
            sum.bytes,
        ))
    }

    fn run(&self, l: Loc) -> R<Run> {
        self.leaf(l.lab)?.runs.get(l.ri).ok_or(bug("run index"))
    }

    // ---------------------------------------------------------------------------------
    // positions

    /// Bytes of the live text before element `l` (its start, or the gap where it is hidden).
    fn byte_of(&self, l: Loc) -> R<u64> {
        let before = self.leaves.prefix(&l.lab).bytes;
        let leaf = self.leaf(l.lab)?;
        let bs = leaf.byte_start(l.ri);
        let r = leaf.runs.get(l.ri).ok_or(bug("run index"))?;
        Ok(before + (bs + Self::inner_bytes(leaf, bs, &r, l.off)?) as u64)
    }

    /// Bytes of run `r` (starting at byte `bs` of `leaf`'s text) before its element `off`.
    fn inner_bytes(leaf: &Leaf, bs: usize, r: &Run, off: u64) -> R<usize> {
        Ok(if !r.vis {
            0
        } else if r.bytes == r.len {
            off as usize
        } else {
            scalar_bytes(leaf.text.get(bs..).ok_or(bug("leaf text"))?, off)
        })
    }

    /// The bytes of live element `l`.
    fn elem_bytes(&self, l: Loc) -> R<u64> {
        let leaf = self.leaf(l.lab)?;
        let r = leaf.runs.get(l.ri).ok_or(bug("run index"))?;
        if !r.vis {
            return Ok(0);
        }
        if r.bytes == r.len {
            return Ok(1);
        }
        let bs = leaf.byte_start(l.ri)
            + scalar_bytes(
                leaf.text
                    .get(leaf.byte_start(l.ri)..)
                    .ok_or(bug("leaf text"))?,
                l.off,
            );
        let c = leaf
            .text
            .get(bs..)
            .and_then(|s| s.chars().next())
            .ok_or(bug("live element without its scalar"))?;
        Ok(c.len_utf8() as u64)
    }

    /// The live element whose bytes contain byte `b` (`None` past the end): one walk down the
    /// leaves by bytes, then the leaf's runs.
    fn live_containing(&self, b: u64) -> R<Option<Loc>> {
        let Some((lab, leaf, acc)) = self.leaves.seek(b, |s| s.bytes) else {
            return Ok(None);
        };
        let mut local = b - acc;
        let mut bs = 0usize;
        for (ri, r) in leaf.runs.iter().enumerate() {
            if r.vis {
                if local < r.bytes {
                    let off = if r.bytes == r.len {
                        local
                    } else {
                        let t = leaf
                            .text
                            .get(bs..bs + r.bytes as usize)
                            .ok_or(bug("leaf text"))?;
                        t.char_indices()
                            .take_while(|(i, _)| (*i as u64) <= local)
                            .count()
                            .saturating_sub(1) as u64
                    };
                    return Ok(Some(Loc { lab, ri, off }));
                }
                local -= r.bytes;
                bs += r.bytes as usize;
            }
        }
        Err(bug("leaf text and runs disagree"))
    }

    /// Whether `at` is a valid offset: at most the length and on a scalar boundary.
    pub(crate) fn is_boundary(&self, at: u64) -> bool {
        if at >= self.bytes {
            return at == self.bytes;
        }
        match self.leaves.seek(at, |s| s.bytes) {
            Some((_, leaf, acc)) => leaf.text.is_char_boundary((at - acc) as usize),
            None => false,
        }
    }

    /// The live element starting at byte `at` (`at` a boundary; `None` at the end).
    pub(crate) fn live_at(&self, at: u64) -> R<Option<RawId>> {
        match self.live_containing(at)? {
            Some(l) => Ok(Some(add(self.run(l)?.id, l.off))),
            None => Ok(None),
        }
    }

    /// The live element ending at byte `at` (`at` a boundary; `None` at the start).
    pub(crate) fn live_before(&self, at: u64) -> R<Option<RawId>> {
        if at == 0 {
            return Ok(None);
        }
        match self.live_containing(at - 1)? {
            Some(l) => Ok(Some(add(self.run(l)?.id, l.off))),
            None => Err(bug("offset past the text")),
        }
    }

    /// The start of the live scalar ending at byte `at` (`at` a boundary; 0 at the start):
    /// `live_before(at)`'s offset, in one walk down by bytes (a leaf holds whole scalars, and
    /// the live text is the leaves' texts in order).
    pub(crate) fn scalar_start_before(&self, at: u64) -> R<u64> {
        if at == 0 {
            return Ok(0);
        }
        let (_, leaf, acc) = self
            .leaves
            .seek(at - 1, |s| s.bytes)
            .ok_or(bug("offset past the text"))?;
        let head = leaf
            .text
            .get(..(at - acc) as usize)
            .ok_or(bug("leaf text"))?;
        let c = head
            .chars()
            .next_back()
            .ok_or(bug("live element without its scalar"))?;
        Ok(at - c.len_utf8() as u64)
    }

    /// The end of the live scalar starting at byte `at` (`at` a boundary; `at` itself at the
    /// end): `live_at(at)`'s end, in one walk down by bytes.
    pub(crate) fn scalar_end_after(&self, at: u64) -> R<u64> {
        let Some((_, leaf, acc)) = self.leaves.seek(at, |s| s.bytes) else {
            return Ok(at);
        };
        let c = leaf
            .text
            .get((at - acc) as usize..)
            .and_then(|t| t.chars().next())
            .ok_or(bug("live element without its scalar"))?;
        Ok(at + c.len_utf8() as u64)
    }

    /// Where live element `id` starts; `None` if it is hidden or not in this root.
    pub(crate) fn offset_of(&self, id: RawId) -> R<Option<u64>> {
        if !self.has(id) {
            return Ok(None);
        }
        let l = self.loc(id)?;
        if !self.run(l)?.vis {
            return Ok(None);
        }
        self.byte_of(l).map(Some)
    }

    /// The gap before (`after == false`) or after (`after == true`, live elements only)
    /// element `id`; a hidden element resolves to the gap where it is. `None`: not here.
    pub(crate) fn resolve(&self, id: RawId, after: bool) -> R<Option<u64>> {
        if !self.has(id) {
            return Ok(None);
        }
        let l = self.loc(id)?;
        let at = self.byte_of(l)?;
        Ok(Some(if after { at + self.elem_bytes(l)? } else { at }))
    }

    /// The element after `id` in list order, tombstones included (`id: None`: the first).
    pub(crate) fn next_after(&self, id: Option<RawId>) -> R<Option<RawId>> {
        let (lab, ri) = match id {
            None => (0, 0),
            Some(id) => {
                let l = self.loc(id)?;
                let r = self.run(l)?;
                if l.off + 1 < r.len {
                    return Ok(Some(add(id, 1)));
                }
                (l.lab, l.ri + 1)
            }
        };
        for (k, leaf) in self.leaves.range_from(&lab) {
            let from = if *k == lab { ri } else { 0 };
            if let Some(r) = leaf.runs.get(from) {
                return Ok(Some(r.id));
            }
        }
        Ok(None)
    }

    /// The live pieces of bytes `start..end` (boundaries), in order.
    pub(crate) fn live_pieces(&self, start: u64, end: u64) -> R<Vec<LivePiece>> {
        let mut out = Vec::new();
        if start >= end {
            return Ok(out);
        }
        let Some((first, _, mut acc)) = self.leaves.seek(start, |s| s.bytes) else {
            return Ok(out);
        };
        for (_, leaf) in self.leaves.range_from(&first) {
            let n = leaf.text.len() as u64;
            if acc + n <= start {
                acc += n;
                continue;
            }
            if acc >= end {
                break;
            }
            let mut bs = 0u64;
            for r in leaf.runs.iter() {
                if !r.vis {
                    continue;
                }
                let (a, b) = (acc + bs, acc + bs + r.bytes);
                bs += r.bytes;
                if b <= start || a >= end {
                    continue;
                }
                let (lo, hi) = (start.max(a), end.min(b));
                let text = leaf
                    .text
                    .get((a - acc) as usize..(b - acc) as usize)
                    .ok_or(bug("leaf text"))?;
                let (k0, k1) = if r.bytes == r.len {
                    (lo - a, hi - a)
                } else {
                    let k0 = text
                        .get(..(lo - a) as usize)
                        .ok_or(bug("piece boundary"))?
                        .chars()
                        .count() as u64;
                    let k1 = text
                        .get(..(hi - a) as usize)
                        .ok_or(bug("piece boundary"))?
                        .chars()
                        .count() as u64;
                    (k0, k1)
                };
                let ent = self.ids.get(r.id).ok_or(bug("run without its entry"))?;
                out.push(LivePiece {
                    id: add(r.id, k0),
                    len: k1 - k0,
                    start: lo,
                    bytes: hi - lo,
                    prov: prov_at(ent.prov, k0),
                });
            }
            acc += n;
        }
        Ok(out)
    }

    /// Every element from live element `a` to live element `b` in list order, both included,
    /// tombstones between included, as `(first, len)` runs in list order.
    pub(crate) fn elems_between(&self, a: RawId, b: RawId) -> R<Vec<(RawId, u64)>> {
        let (la, lb) = (self.loc(a)?, self.loc(b)?);
        let mut out = Vec::new();
        for (lab, leaf) in self.leaves.range_from(&la.lab) {
            let from = if *lab == la.lab { la.ri } else { 0 };
            for (ri, r) in leaf.runs.iter().enumerate().skip(from) {
                let off = if *lab == la.lab && ri == la.ri {
                    la.off
                } else {
                    0
                };
                let end = *lab == lb.lab && ri == lb.ri;
                let last = if end { lb.off } else { r.len - 1 };
                out.push((
                    add(r.id, off),
                    (last + 1)
                        .checked_sub(off)
                        .ok_or(bug("span end before its start"))?,
                ));
                if end {
                    return Ok(out);
                }
            }
        }
        Err(bug("span end before its start"))
    }

    /// Bytes `start..end` of the live text (boundaries).
    pub(crate) fn slice(&self, start: u64, end: u64) -> R<String> {
        let mut s = String::with_capacity(end.saturating_sub(start) as usize);
        let Some((first, _, mut acc)) = self.leaves.seek(start, |x| x.bytes) else {
            return Ok(s);
        };
        for (_, leaf) in self.leaves.range_from(&first) {
            let n = leaf.text.len() as u64;
            let (a, b) = (start.max(acc), end.min(acc + n));
            if a < b {
                s.push_str(
                    leaf.text
                        .get((a - acc) as usize..(b - acc) as usize)
                        .ok_or(bug("slice boundary"))?,
                );
            }
            acc += n;
            if acc >= end {
                break;
            }
        }
        Ok(s)
    }

    /// The whole live text: the leaves holding live bytes alone, found by the subtrees' byte sums
    /// ([`SumMap::walk_weighted`]), so O(live leaves x depth + live bytes), however many leaves
    /// deletes left empty (they only split until a load packs them).
    pub(crate) fn text(&self) -> String {
        let mut s = String::with_capacity(self.bytes as usize);
        let mut push = |leaf: &Arc<Leaf>| s.push_str(&leaf.text);
        let read = self.leaves.walk_weighted(|x| x.bytes, &mut push);
        let _ = read;
        // The cross-check the walk over every leaf gave for free: debug
        // builds hold the text read by the sums to the root's own byte count.
        debug_assert_eq!(
            s.len() as u64,
            self.bytes,
            "TEXT-LEN: text() read {} bytes, the root holds {} (a stale subtree sum)",
            s.len(),
            self.bytes
        );
        s
    }

    /// Every element in list order with whether it is live (tests; `fuzzing`: the replica digest).
    #[cfg(fuzzing)]
    pub(crate) fn order(&self) -> Vec<(RawId, bool)> {
        let mut out = Vec::new();
        for (_, leaf) in self.leaves.iter() {
            for r in leaf.runs.iter() {
                for k in 0..r.len {
                    out.push((add(r.id, k), r.vis));
                }
            }
        }
        out
    }

    /// [`RootText::order`] by runs, for the replica digest (`fuzzing`): each maximal run of one
    /// agent's consecutive seqs, next to each other in list order and all live or all not, as
    /// `(first, len, live)`.
    #[cfg(fuzzing)]
    pub(crate) fn order_runs(&self) -> Vec<OrderRun> {
        let mut out: Vec<OrderRun> = Vec::new();
        for (_, leaf) in self.leaves.iter() {
            for r in leaf.runs.iter() {
                match out.last_mut() {
                    Some((id, len, vis))
                        if *vis == r.vis
                            && id.agent == r.id.agent
                            && id.seq.checked_add(*len) == Some(r.id.seq) =>
                    {
                        *len += r.len;
                    }
                    _ => out.push((r.id, r.len, r.vis)),
                }
            }
        }
        out
    }

    /// Compare the list positions of two elements of this root.
    fn cmp_pos(&self, a: RawId, b: RawId) -> R<Ordering> {
        Ok(self.loc(a)?.cmp(&self.loc(b)?))
    }

    /// Compare right origins in list order, `None` (the end) after every element.
    fn cmp_ro(&self, a: Option<RawId>, b: Option<RawId>) -> R<Ordering> {
        Ok(match (a, b) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (Some(x), Some(y)) => self.cmp_pos(x, y)?,
        })
    }

    // ---------------------------------------------------------------------------------
    // the tree

    fn kids(&self, side: Side, p: Option<RawId>) -> &Sibs {
        bench_count!(RopeKidsMap, self.kids_probe(side, p));
        self.kids
            .get(&(side.tag(), p.unwrap_or(ROOT)))
            .unwrap_or(&crate::sibs::NONE)
    }

    /// The implicit right child of resident `p`: `p + 1`, if it is held here, resident, and
    /// continues `p`'s run.
    fn succ(&self, p: RawId) -> Option<RawId> {
        let n = RawId::new(p.agent, p.seq.checked_add(1)?);
        let (k, e) = self.ent_of(n)?;
        if e.col & COL != 0 {
            return None;
        }
        (k != n || (e.place.is_none() && self.ent_of(p).is_some_and(|(_, pe)| pe.col & COL == 0)))
            .then_some(n)
    }

    /// Whether `p` (or the root) has right children. The root has one
    /// whenever the list is not empty. A collapsed `p` has one when it has a resident right
    /// child, or a right child below C: it isn't its run's last element, or the run's right
    /// bit is set (bit 1).
    pub(crate) fn has_right_children(&self, p: Option<RawId>) -> bool {
        let Some(p) = p else { return self.elems > 0 };
        if !self.kids(Side::Right, Some(p)).is_empty() {
            return true;
        }
        match self.slim_of(p) {
            Some((k, e)) if e.col & COL != 0 => right_below_c(p, k, e.len, e.col),
            _ => self.succ(p).is_some(),
        }
    }

    /// Whether `id` is collapsed.
    pub(crate) fn is_collapsed(&self, id: RawId) -> bool {
        self.slim_of(id).is_some_and(|(_, e)| e.col & COL != 0)
    }

    /// Elements collapsed (below C).
    pub(crate) fn collapsed_elems(&self) -> u64 {
        self.col_elems
    }

    /// What a streaming load's in-stream write-back check reads of element `id`: the element
    /// before it in the list, the ID index entry starting
    /// at `id` (`None`: `id` is inside a stored run, not at its start), and whether `id` is live.
    /// O(log n): `id`'s place, then the run before it in its leaf or the last run of the leaf
    /// before.
    pub(crate) fn elem_at(&self, id: RawId) -> R<ElemAt> {
        let l = self.loc(id)?;
        let leaf = self.leaf(l.lab)?;
        let run = leaf.runs.get(l.ri).ok_or(bug("run index"))?;
        let before = if l.off > 0 {
            Some(RawId::new(id.agent, id.seq - 1))
        } else if let Some(x) = l.ri.checked_sub(1).and_then(|i| leaf.runs.get(i)) {
            Some(add(x.id, x.len - 1))
        } else {
            match l.lab.checked_sub(1).and_then(|k| self.leaves.floor(&k)) {
                Some((_, prev)) => {
                    let x = prev
                        .runs
                        .iter()
                        .next_back()
                        .ok_or(bug("leaf without runs"))?;
                    Some(add(x.id, x.len - 1))
                }
                None => None,
            }
        };
        let own = if l.off == 0 { self.ids.get(id) } else { None };
        Ok(ElemAt {
            before,
            own,
            live: run.vis,
        })
    }

    /// Rule C ([`RootText::admit_placement_physical`]) with its four physical reads made
    /// logical under S, the doc's current S (every admitter in this release judges an entry with S
    /// == its frame S): "collapsed" is "in S" (`in_s`, the graph's); "has a right child below C"
    /// is "has a right child in S"; "the nearest collapsed element before R" is "the nearest
    /// element before R in S"; "nothing collapsed" is "nothing in S on this root". Rule A: R has
    /// no left child in S. The verdict is then a function of the entry and S, whatever this
    /// replica has physically collapsed. Its steps (O(log n + leaf) per call: the in-S counts of
    /// the leaf sequence) are added to the check-time count the token carries into the update's
    /// walk sum.
    ///
    /// The RIGHT clause and the ROOT case read `in_p`, not `in_s`: a right child of L (or of the
    /// start) is forged iff L has a right child in `in_p`, the op's own causal past at the door
    /// (S ⊆ P, so the in-S summaries stay positive evidence). The caller passes `in_p = in_s` where
    /// it judges at S (a load's replay, with its frame S). The left clause and the charge read S.
    pub(crate) fn admit(
        &self,
        left: Option<RawId>,
        side: Side,
        right: Option<RawId>,
        in_s: &dyn Fn(RawId) -> bool,
        in_p: &dyn Fn(RawId) -> bool,
    ) -> Result<(), Forged> {
        let right_p = (side == Side::Right).then(|| self.right_child_in_p(left, in_p));
        if self.leaves.sum().ins == 0 {
            return match right_p {
                Some(true) => Err(Forged::Right),
                _ => Ok(()),
            };
        }
        let mut steps = 1u64;
        let v = match right_p {
            Some(true) => Err(Forged::Right),
            Some(false) => Ok(()),
            None => self.admit_logical(left, side, right, in_s, &mut steps),
        };
        bench_count!(RopeRulecAdmit, steps);
        // the charge is fixed per judgment (a bound on its steps), so every replica charges an op
        // alike whatever its leaf layout; the steps themselves are metered
        let bound = side == Side::Left && right.is_some_and(|r| self.has(r) && in_s(r));
        let charge = if bound { RULEC_CHARGE } else { 1 };
        self.rulec_steps.add(charge);
        self.rulec_work.add(steps);
        v
    }

    fn admit_logical(
        &self,
        left: Option<RawId>,
        side: Side,
        right: Option<RawId>,
        in_s: &dyn Fn(RawId) -> bool,
        steps: &mut u64,
    ) -> Result<(), Forged> {
        let held_in_s = |x: RawId| self.has(x) && in_s(x);
        match side {
            Side::Right => match left {
                None => Err(Forged::Right),
                Some(l) if held_in_s(l) && self.right_child_in_s(l, in_s) => Err(Forged::Right),
                Some(_) => Ok(()),
            },
            Side::Left => {
                let Some(r) = right.filter(|r| held_in_s(*r)) else {
                    return Ok(());
                };
                let prev = self.in_s_before(r, steps).map_err(|_| Forged::Left)?;
                let origin_ok = left == prev;
                let bit_ok = left.is_none_or(|l| held_in_s(l) && self.right_child_in_s(l, in_s));
                // rule A: R has no left child in S
                let a_ok = !self.left_child_in_s(r);
                if origin_ok && bit_ok && a_ok {
                    Ok(())
                } else {
                    Err(Forged::Left)
                }
            }
        }
    }

    /// Rule C's check-time steps so far (cumulative; a check reads the difference).
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn rulec_steps(&self) -> u64 {
        self.rulec_steps.get()
    }

    /// Whether `p` (held, in S) has a right child in S: an explicit one counted when it entered
    /// S, else the implicit `p + 1` (resident `p`) or, for a collapsed `p`, one below C (its run
    /// or its bit).
    fn right_child_in_s(&self, p: RawId, in_s: &dyn Fn(RawId) -> bool) -> bool {
        debug_assert!(
            !self.kids_s_off,
            "kids_s read while dropped (single-replica mode, outside a replay)"
        );
        if self
            .kids_s
            .get(&(Side::Right.tag(), p))
            .is_some_and(|n| *n > 0)
        {
            return true;
        }
        match self.slim_of(p) {
            Some((k, e)) if e.col & COL != 0 => right_below_c(p, k, e.len, e.col),
            Some(_) => self.succ(p).is_some_and(in_s),
            None => false,
        }
    }

    /// Whether `p` (or, for `None`, the start of the root) has a right child for which
    /// `in_p` holds. Positive evidence first, read from the in-S summaries (S ⊆ P): a child
    /// counted in S, one below C (a collapsed `p`'s run or bit), anything in S on the root. Then
    /// the resident children above S, each asked of `in_p`: the implicit `p + 1` and the explicit
    /// ones in sibling order, until one answers. A pending `p` (in the frame, not held) has none
    /// here; the frame's own children are the caller's (`check_text`).
    pub(crate) fn right_child_in_p(&self, p: Option<RawId>, in_p: &dyn Fn(RawId) -> bool) -> bool {
        let Some(p) = p else {
            return self.leaves.sum().ins > 0 || self.kids(Side::Right, None).iter().any(in_p);
        };
        if self
            .kids_s
            .get(&(Side::Right.tag(), p))
            .is_some_and(|n| *n > 0)
        {
            return true;
        }
        if self
            .slim_of(p)
            .is_some_and(|(k, e)| e.col & COL != 0 && right_below_c(p, k, e.len, e.col))
        {
            return true;
        }
        if self.succ(p).is_some_and(in_p) {
            return true;
        }
        let kids = self.kids(Side::Right, Some(p));
        let twice = false;
        {
            kids.iter().any(in_p) || (twice && kids.iter().any(in_p))
        }
    }

    /// Whether `r` (held, in S) has a left child in S: an explicit one counted when it entered
    /// S, or one below C (bit 0 on a collapsed run's first element).
    fn left_child_in_s(&self, r: RawId) -> bool {
        debug_assert!(
            !self.kids_s_off,
            "kids_s read while dropped (single-replica mode, outside a replay)"
        );
        self.kids_s
            .get(&(Side::Left.tag(), r))
            .is_some_and(|n| *n > 0)
            || self
                .slim_of(r)
                .is_some_and(|(k, e)| e.col & COL != 0 && k == r && e.col & COL_LEFT != 0)
    }

    /// The nearest element before `r` in the list that is in S (`None`: none): in `r`'s run
    /// (its in-S prefix), else the last in-S element of the last run before it with one, in its
    /// leaf or (by the leaf sequence's in-S counts) an earlier one: O(log n + leaf size), each
    /// run read and each descent counted in `steps`.
    fn in_s_before(&self, r: RawId, steps: &mut u64) -> R<Option<RawId>> {
        let l = self.loc(r)?;
        let leaf = self.leaf(l.lab)?;
        let marks = &self.s_marks;
        if l.off > 0 {
            let run = leaf.runs.get(l.ri).ok_or(bug("run index"))?;
            let n = ins_of_run(marks, &run).min(l.off);
            if n > 0 {
                return Ok(Some(add(run.id, n - 1)));
            }
        }
        for i in (0..l.ri).rev() {
            *steps += 1;
            let x = leaf.runs.get(i).ok_or(bug("run index"))?;
            let n = ins_of_run(marks, &x);
            if n > 0 {
                return Ok(Some(add(x.id, n - 1)));
            }
        }
        // a prefix and a seek down the leaf sequence
        *steps += 2 * u64::from(usize::BITS - self.leaves.len().leading_zeros());
        let before = self.leaves.prefix(&l.lab).ins;
        if before == 0 {
            return Ok(None);
        }
        // the leaf holding the `before`-th element in S (1-based): the last one before `r`'s leaf
        let (_, leaf, _) = self
            .leaves
            .seek(before - 1, |s| s.ins)
            .ok_or(bug("in-S count"))?;
        for x in leaf.runs.iter().rev() {
            *steps += 1;
            let n = ins_of_run(marks, &x);
            if n > 0 {
                return Ok(Some(add(x.id, n - 1)));
            }
        }
        Err(bug("in-S count"))
    }

    /// Recount the in-S elements of the leaf labelled `lab` (a leaf whose runs or marks changed).
    fn recount_ins(&mut self, lab: u64) -> R<()> {
        let marks = &self.s_marks;
        self.leaves
            .update(&lab, |l| {
                let n = ins_of_runs(marks, &l.runs);
                if l.ins != n {
                    leaf_mut(l).ins = n;
                }
            })
            .ok_or(bug("leaf label"))
    }

    /// Single-replica mode: `kids_s` dropped and no longer kept
    /// by [`RootText::stable_advanced`]: at a load's end in the mode (the replay's judge has read
    /// it), and for a new or forked document in the mode.
    pub(crate) fn drop_kids_s(&mut self) {
        self.kids_s = ChunkMap::new();
        self.kids_s_off = true;
    }

    /// `kids_s` rebuilt from the in-S runs and kept again (before single-replica mode is left):
    /// each run whose first element is in S (below its agent's mark in `s_marks`), resident, with
    /// an explicit placement counts as its parent's child in S, exactly as
    /// [`RootText::stable_advanced`] counts it when it enters S. O(runs).
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn rebuild_kids_s(&mut self) {
        let mut kids: ChunkMap<(u8, RawId), u32> = ChunkMap::new();
        for (k, e) in self.ids.range_from(RawId::new(0, 0)) {
            let mark = match self.s_marks.binary_search_by_key(&k.agent, |x| x.0) {
                Ok(i) => self.s_marks.get(i).map_or(0, |x| x.1),
                Err(_) => 0,
            };
            if k.seq >= mark || e.col & COL != 0 {
                continue;
            }
            if let Some(p) = self.ids.get(k).and_then(|x| x.place) {
                let key = (p.side.tag(), p.parent.unwrap_or(ROOT));
                match kids.get_mut(&key) {
                    Some(n) => *n += 1,
                    None => {
                        kids.insert(key, 1);
                    }
                }
            }
        }
        self.kids_s = kids;
        self.kids_s_off = false;
    }

    /// This root is a cut's compacted state
    /// about to replace `live` at an idle adopt; its live-only fields are taken from `live`. Every
    /// field is classified by an exhaustive destructure:
    /// - state and its derived structure, the compacted state's own: `leaves`, `ids`, `labs`, `kids`,
    ///   `kids_heap`, `bytes`, `elems`, `col_elems`, `col_upto`, `s_marks`, `kids_s`, `kids_s_off`,
    ///   `hidden`; the `tour`, a cache of this rope (rebuilt from it when wanted, never another's);
    /// - carried from `live`: the meters `walk`, `walk_cap`, `s_work`, `rulec_steps`, `rulec_work`;
    ///   tests and plants only: `plain_fugue`, `per_char` (a measured layout: the compacted state's),
    ///   `builds_seen`, `no_tour`, `force_tour`, `sib_off_by_one`, `tour_plants`, `hidden_skip_off`,
    ///   `ignore_col_bit`, `clear_col_bit`, `rulec_plant`, `cap_touched`, `importing`; debug builds:
    ///   `bits_seen` (the compacted state's own: a function of its collapsed bits).
    pub(crate) fn carry_live(&mut self, live: &RootText) {
        let RootText {
            leaves: _,
            ids: _,
            labs: _,
            kids: _,
            kids_heap: _,
            bytes: _,
            elems: _,
            tour: _,
            walk,
            walk_cap,
            col_elems: _,
            col_upto: _,
            s_marks: _,
            kids_s: _,
            kids_s_off: _,
            hidden: _,
            s_work,
            rulec_steps,
            rulec_work,
            #[cfg(debug_assertions)]
                bits_seen: _,
        } = live;
        self.walk = *walk;
        self.walk_cap = *walk_cap;
        self.s_work = *s_work;
        self.rulec_steps = rulec_steps.clone();
        self.rulec_work = rulec_work.clone();
    }

    /// Whether `kids_s` is dropped (single-replica mode).
    pub(crate) fn kids_s_dropped(&self) -> bool {
        self.kids_s_off
    }

    /// The body of `on_stable_advanced`: S advanced, each entry `(agent, old mark, new
    /// mark)` (ascending by agent, old < new; seqs below a mark are in S). This root's copy of
    /// the marks moves; the leaves holding the newly stable elements are recounted; each newly
    /// stable run's first element with an explicit placement counts as its parent's child in S.
    /// Each element enters S once: O(newly stable runs × (log n + leaf)) over a document's life.
    /// Returns the work (entries, runs visited, leaves recounted), also added to `s_work`.
    pub(crate) fn stable_advanced(&mut self, advanced: &[(u64, u64, u64)]) -> R<u64> {
        let mut work = 0u64;
        let mut touched: Vec<u64> = Vec::new();
        let mut kids: Vec<(u8, RawId)> = Vec::new();
        for &(a, old, new) in advanced {
            work += 1;
            match self.s_marks.binary_search_by_key(&a, |x| x.0) {
                Ok(i) => {
                    if let Some(x) = self.s_marks.get_mut(i) {
                        x.1 = x.1.max(new);
                    }
                }
                Err(i) => self.s_marks.insert(i, (a, new)),
            }
            // the runs holding seqs old..new of `a`: the one holding `old` (if any), then on
            let from = RawId::new(a, old);
            let start = self.ids.slim_of(from).map_or(from, |(k, _)| k);
            for (k, e) in self.ids.range_from(start) {
                if k.agent != a || k.seq >= new {
                    break;
                }
                work += 1;
                touched.push(e.leaf);
                if k.seq >= old && e.col & COL == 0 {
                    if let Some(p) = self.ids.get(k).and_then(|x| x.place) {
                        kids.push((p.side.tag(), p.parent.unwrap_or(ROOT)));
                    }
                }
            }
        }
        // single-replica mode: not kept
        if self.kids_s_off {
            kids.clear();
        }
        for key in kids {
            match self.kids_s.get_mut(&key) {
                Some(n) => *n += 1,
                None => {
                    self.kids_s.insert(key, 1);
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for num in touched {
            work += 1;
            let lab = self.lab(num)?;
            self.recount_ins(lab)?;
        }
        self.s_work = self.s_work.saturating_add(work);
        Ok(work)
    }

    fn ro_of(&self, id: RawId) -> R<Option<RawId>> {
        self.ent_of(id)
            .map(|(_, e)| e.ro)
            .ok_or(bug("sibling not in its root"))
    }

    /// Whether a right sibling `(ro_a, a)` comes before `(ro_b, b)` (Def. 6): a later right
    /// origin first, then the lower ID.
    fn fm_before(&self, ro_a: Option<RawId>, a: RawId, ro_b: Option<RawId>, b: RawId) -> R<bool> {
        let by_ro = self.cmp_ro(ro_a, ro_b)?;
        Ok(match by_ro {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => a < b,
        })
    }

    /// Where a right sibling `(ro, n)` goes among `sibs` (Def. 6 order, which never changes:
    /// positions never reorder): the first it comes before, by binary search, `f` seeing each
    /// comparison.
    fn sib_index(
        &self,
        sibs: &Sibs,
        ro: Option<RawId>,
        n: RawId,
        mut f: impl FnMut() -> R<()>,
    ) -> R<usize> {
        // the siblings before `n` are a prefix: the list's binary search or the tree's descent
        let lo = sibs.search(|s| {
            f()?;
            Ok(!self.fm_before(ro, n, self.ro_of(s)?, s)?)
        })?;
        Ok(lo)
    }

    /// `p`'s right children in sibling order, the implicit one included.
    fn right_sibs(&self, p: Option<RawId>) -> R<Vec<RawId>> {
        let sibs = self.kids(Side::Right, p);
        let mut out: Vec<RawId> = sibs.to_vec();
        bench_count!(RopeSibCopy, out.len());
        if let Some(n) = p.and_then(|p| self.succ(p)) {
            let at = self.sib_index(sibs, self.ro_of(n)?, n, || Ok(()))?;
            out.insert(at, n);
        }
        Ok(out)
    }

    /// `p`'s last right child (in sibling order), with no copy of the list.
    fn last_right_sib(&self, p: RawId) -> R<Option<RawId>> {
        let last = self.kids(Side::Right, Some(p)).last();
        let Some(n) = self.succ(p) else {
            return Ok(last);
        };
        match last {
            None => Ok(Some(n)),
            Some(s) => Ok(Some(
                if self.fm_before(self.ro_of(n)?, n, self.ro_of(s)?, s)? {
                    s
                } else {
                    n
                },
            )),
        }
    }

    /// The tour's answer after a walk's [`WALK_STEPS`], at the fixed charge; `None` when no tour
    /// is built yet (the caller builds it and places again, the same charge on either path).
    fn read_tour(&self, x: RawId, last: bool, steps: &mut u64, cnt: &mut u64) -> R<Option<RawId>> {
        self.walk_step(steps, TOUR_CHARGE)?;
        *cnt = cnt.saturating_add(TOUR_CHARGE);
        let Some(t) = &self.tour else { return Ok(None) };
        let got = if last {
            t.subtree_last(x)
        } else {
            t.subtree_first(x)
        };
        let got = got.ok_or(bug("a resident node with no tour tokens"))?;
        Ok(Some(got))
    }

    /// The first element of `x`'s subtree: a walk of at most [`WALK_STEPS`], then the tour.
    fn leftmost(&self, mut x: RawId, steps: &mut u64, cnt: &mut u64) -> R<Option<RawId>> {
        let mut n = 0u64;
        while let Some(k) = self.kids(Side::Left, Some(x)).first() {
            self.walk_step(steps, 1)?;
            *cnt = cnt.saturating_add(1);
            x = k;
            n += 1;
            if n >= WALK_STEPS && self.tour_allowed() {
                return self.read_tour(x, false, steps, cnt);
            }
        }
        Ok(Some(x))
    }

    /// Whether a long walk reads the tour (test builds can turn it off).
    fn tour_allowed(&self) -> bool {
        true
    }

    /// Whether the descents are charged per step as they walk: with no tour (test builds'
    /// `no_tour`, the cap's own tests) the walk is
    /// unbounded, so only its steps can charge it; and under a test-only bug that restores the
    /// representation reads. Otherwise a descent is charged up front, a
    /// fixed amount ([`DESCENT_RIGHT`], [`DESCENT_LEFT`]), and walks uncharged within it.
    pub(crate) fn per_step(&self) -> bool {
        false || !self.tour_allowed()
    }

    /// One step of a descent: charged only when descents are charged per step ([`RootText::per_step`]).
    fn walk_step(&self, steps: &mut u64, k: u64) -> R<()> {
        if self.per_step() {
            self.step(steps, k)?;
        }
        Ok(())
    }

    /// Count `k` steps of the placement walk; past the walk's cap, the update is over budget
    /// (E960), refused before the walk goes on.
    fn step(&self, steps: &mut u64, k: u64) -> R<()> {
        bench_count!(RopeWalkStep, k);
        *steps = steps.saturating_add(k);
        debug_assert_eq!(
            self.walk_cap, 0,
            "a text walk cap outside the legacy plants"
        );
        Ok(())
    }

    /// The last element of `x`'s subtree: a walk of at most [`WALK_STEPS`], then the tour; `None`:
    /// the tour isn't built yet.
    fn rightmost(&self, mut x: RawId, steps: &mut u64, cnt: &mut u64) -> R<Option<RawId>> {
        let mut n = 0u64;
        loop {
            self.walk_step(steps, 1)?;
            *cnt = cnt.saturating_add(1);
            n += 1;
            if n > WALK_STEPS && self.tour_allowed() {
                return self.read_tour(x, true, steps, cnt);
            }
            if self.kids(Side::Right, Some(x)).is_empty() {
                // only the implicit child, if any: follow the run to the first element with
                // explicit right children, or to its end
                let (k, e) = self.slim_of(x).ok_or(bug("node not in its root"))?;
                let last = add(k, e.len - 1);
                let next = self
                    .kids
                    .range_from(&(Side::Right.tag(), x))
                    .next()
                    .map(|(key, _)| *key);
                match next {
                    Some((t, y))
                        if t == Side::Right.tag() && y.agent == x.agent && y.seq <= last.seq =>
                    {
                        x = y;
                        continue;
                    }
                    _ => {}
                }
                match self.succ(last) {
                    Some(n) => x = n,
                    None => return Ok(Some(last)),
                }
            } else {
                x = self.last_right_sib(x)?.ok_or(bug("right children"))?;
            }
        }
    }

    /// Where node `n` (parent, side, right origin) goes in the list, and its index among the
    /// parent's explicit children on that side.
    /// `steps` is the placement's charge, which `Doc::apply` bounds per update (E960).
    /// Rule C refuses a right child of p when p in S has a right
    /// child in S, and S is down-closed: so no right child of a p charged here, and no node of a
    /// sibling's subtree, is ever collapsed, on any replica.
    /// `cnt` is the placement's COUNTED work in charge units (sibling probes and descent steps one
    /// each, a tour read `TOUR_CHARGE`), a local the caller keeps per segment: the placement bound
    /// fault's check compares it with the charge. Never stored in the text type.
    fn place(
        &self,
        n: RawId,
        parent: Option<RawId>,
        side: Side,
        ro: Option<RawId>,
        steps: &mut u64,
        cnt: &mut u64,
    ) -> R<Option<Placed>> {
        *cnt = 0;
        match side {
            Side::Left => {
                let p = parent.ok_or(bug("a left child of the root"))?;
                let sibs = self.kids(Side::Left, Some(p));
                let i = sibs.partition_point(|s| {
                    *cnt = cnt.saturating_add(1);
                    s < n
                });
                bench_count!(RopeSibSearch, usize::BITS - sibs.len().leading_zeros());
                // the sibling part of the charge: the indexed list's search and its path copy
                // and splits, by the formula over the left list's length (none before the change:
                // the descent charge only, so `per_step` mode keeps that)
                if !self.per_step() {
                    self.step(steps, place_cost(sibs.len()))?;
                    bench_count!(RopePlaceSibUnits, place_cost(sibs.len()));
                    bench_count!(RopeSibCharged, place_cost(sibs.len()));
                }
                let next = sibs.get(i);
                if let Some(s) = next {
                    if !self.per_step() && !self.kids(Side::Left, Some(s)).is_empty() {
                        self.step(steps, DESCENT_LEFT)?;
                    }
                }
                let at = match next {
                    Some(s) => match self.leftmost(s, steps, cnt)? {
                        Some(x) => Anchor::Before(x),
                        None => return Ok(None),
                    },
                    None => Anchor::Before(p),
                };
                Ok(Some(Placed {
                    at,
                    idx: i,
                    prev: None,
                    next,
                }))
            }
            Side::Right => {
                // a binary search of the explicit ones (one step per comparison, a function of
                // the tree), then the one implicit child, if any, among them; the shift of the
                // sibling list charged at 1/64 of a step per sibling, as the lists' is. No copy of
                // the list, however wide
                let explicit = self.kids(Side::Right, parent);
                let implicit = parent.and_then(|p| self.succ(p));
                // the parent's right children, explicit and implicit alike (a collapse moves an
                // implicit child into the explicit list; the sum doesn't move)
                let l = explicit.len() + usize::from(implicit.is_some());
                let per_step = self.per_step();
                let measured = false && !per_step;
                if per_step {
                    self.step(steps, explicit.len() as u64 / 64)?;
                } else if !measured {
                    self.step(steps, place_cost(l))?;
                    bench_count!(RopePlaceSibUnits, place_cost(l));
                }
                let mut count = 0u64;
                let e = self.sib_index(explicit, ro, n, || {
                    count += 1;
                    Ok(())
                })?;
                *cnt = cnt.saturating_add(count);
                bench_count!(RopeSibSearch, count);
                bench_count!(RopeSibCharged, charged);
                if per_step {
                    self.step(steps, count)?;
                }
                // a test-only bug: the charge reads this replica's own search (its
                // probes over its representation) instead of the formula
                if measured {
                    self.step(steps, count)?;
                }
                let mut prev = e.checked_sub(1).and_then(|j| explicit.get(j));
                let mut next = explicit.get(e);
                if let Some(m) = implicit {
                    if per_step {
                        self.step(steps, 1)?;
                    }
                    let rm = self.ro_of(m)?;
                    // whether the implicit child sits at n's index among the explicit ones: after
                    // the one before (if any) and before the one at it (if any). Two comparisons, the
                    // answer of a second search over the list
                    let after_prev = match prev {
                        Some(s) => self.fm_before(self.ro_of(s)?, s, rm, m)?,
                        None => true,
                    };
                    let before_next = match next {
                        Some(s) => self.fm_before(rm, m, self.ro_of(s)?, s)?,
                        None => true,
                    };
                    let at_e = after_prev && before_next;
                    *cnt = cnt
                        .saturating_add(u64::from(prev.is_some()) + u64::from(next.is_some()) + 1);
                    // the two comparisons are the probes
                    bench_count!(
                        RopeSibSearch,
                        u64::from(prev.is_some()) + u64::from(next.is_some())
                    );
                    if self.fm_before(ro, n, rm, m)? {
                        // n comes before the implicit child: it is next if nothing is between
                        if at_e {
                            next = Some(m);
                        }
                    } else if at_e {
                        prev = Some(m);
                    }
                }
                if let Some(s) = prev {
                    if !per_step {
                        self.step(
                            steps,
                            if self.has_right_children(Some(s)) {
                                DESCENT_RIGHT
                            } else {
                                1
                            },
                        )?;
                    }
                }
                let at = match prev {
                    Some(s) => match self.rightmost(s, steps, cnt)? {
                        Some(x) => Anchor::After(x),
                        None => return Ok(None),
                    },
                    None => match parent {
                        Some(p) => Anchor::After(p),
                        None => Anchor::Start,
                    },
                };
                Ok(Some(Placed {
                    at,
                    idx: e,
                    prev,
                    next,
                }))
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // writes

    /// Apply `f` to the leaf labelled `lab`, copying it (and its path) if shared; the leaf
    /// sequence's summaries follow.
    fn with_leaf<T>(&mut self, lab: u64, f: impl FnOnce(&mut Leaf) -> R<T>) -> R<T> {
        self.leaves
            .update(&lab, |l| f(leaf_mut(l)))
            .ok_or(bug("leaf label"))?
    }

    /// Split run `ri` of leaf `lab` at element offset `k` (0 < k < len).
    fn split(&mut self, lab: u64, ri: usize, k: u64) -> R<()> {
        let ids = &mut self.ids;
        self.leaves
            .update(&lab, |l| split_in(leaf_mut(l), ids, ri, k))
            .ok_or(bug("leaf label"))??;
        Ok(())
    }

    /// The (leaf label, run index) a new run goes to for `at`, splitting a run if needed.
    fn slot(&mut self, at: Anchor) -> R<(u64, usize)> {
        match at {
            Anchor::Start => {
                if let Some((lab, _)) = self.leaves.iter().next() {
                    return Ok((*lab, 0));
                }
                let num = self.new_leaf_num(0);
                self.leaves.insert(
                    0,
                    Arc::new(Leaf {
                        num,
                        ..Leaf::default()
                    }),
                );
                Ok((0, 0))
            }
            Anchor::After(x) => {
                let l = self.loc(x)?;
                let r = self.run(l)?;
                if l.off + 1 < r.len {
                    self.split(l.lab, l.ri, l.off + 1)?;
                }
                Ok((l.lab, l.ri + 1))
            }
            Anchor::Before(x) => {
                let l = self.loc(x)?;
                if l.off > 0 {
                    self.split(l.lab, l.ri, l.off)?;
                    Ok((l.lab, l.ri + 1))
                } else {
                    Ok((l.lab, l.ri))
                }
            }
        }
    }

    /// The label of the leaf whose first run is `first`.
    fn label_of(&self, first: RawId) -> R<u64> {
        self.lab(
            self.ids
                .get_slim(first)
                .ok_or(bug("run without its entry"))?
                .leaf,
        )
    }

    /// A label for a new leaf right after the leaf whose first run is `first`: halfway to the
    /// next leaf's label, at most [`LABEL_STEP`] above; when there is no room, the
    /// neighbourhood is relabelled first.
    fn label_after(&mut self, first: RawId) -> R<u64> {
        for _ in 0..2 {
            let lab = self.label_of(first)?;
            let next = self
                .leaves
                .range_from(&lab)
                .map(|(k, _)| *k)
                .find(|k| *k > lab);
            let (lo, hi) = (u128::from(lab), next.map_or(1u128 << 64, u128::from));
            if hi - lo >= 2 {
                return u64::try_from(lo + ((hi - lo) / 2).min(LABEL_STEP))
                    .map_err(|_| bug("leaf label"));
            }
            self.relabel(lab)?;
        }
        Err(bug("no leaf label after a relabel"))
    }

    /// Spread out the labels around `at` (order maintenance, after Bender, Cole, Demaine,
    /// Farach-Colton and Zito, 2002): the smallest aligned range of 2^k labels holding `at`
    /// that is sparse enough (at most (4/3)^k leaves with one more) is relabelled evenly, so
    /// every leaf in it has room after it; each moved leaf's runs take its new label.
    /// Amortized O(log leaves) leaves relabelled per new leaf. The order never changes.
    fn relabel(&mut self, at: u64) -> R<()> {
        span!(RopeRelabel);
        // (4/3)^k in 64.64 fixed point
        let mut limit: u128 = 1 << 64;
        for k in 1..=64u32 {
            limit = limit * 4 / 3;
            let size = 1u128 << k;
            let lo = u128::from(at) & !(size - 1);
            let hi = lo + size;
            let below = |x: u128| -> u64 {
                match u64::try_from(x) {
                    Ok(x) => self.leaves.prefix(&x).leaves,
                    Err(_) => self.leaves.sum().leaves,
                }
            };
            let need = u128::from(below(hi).saturating_sub(below(lo))) + 1;
            if size < 2 * need || (k < 64 && need > limit >> 64) {
                continue;
            }
            let step = size / need;
            let start = u64::try_from(lo).map_err(|_| bug("leaf label"))?;
            let moved: Vec<(u64, Arc<Leaf>)> = self
                .leaves
                .range_from(&start)
                .take_while(|(l, _)| u128::from(**l) < hi)
                .map(|(l, f)| (*l, Arc::clone(f)))
                .collect();
            for (l, _) in &moved {
                self.leaves.remove(l);
            }
            for (i, (_, leaf)) in moved.into_iter().enumerate() {
                let new = u64::try_from(lo + step * i as u128).map_err(|_| bug("leaf label"))?;
                // the leaf's runs name it by number: only the number's label changes
                *usize::try_from(leaf.num)
                    .ok()
                    .and_then(|n| self.labs.get_mut(n))
                    .ok_or(bug("leaf number"))? = new;
                self.leaves.insert(new, leaf);
            }
            return Ok(());
        }
        Err(bug("leaf labels exhausted"))
    }

    /// Split the leaf labelled `lab` while it holds too much. Leaves are named by their first
    /// run across the splits: a new label may relabel the neighbourhood, never move a run.
    fn rebalance(&mut self, lab: u64) -> R<()> {
        self.rebalance_with(lab, true)
    }

    fn rebalance_with(&mut self, lab: u64, recount: bool) -> R<()> {
        let leaf = self.leaf(lab)?;
        // the common case: nothing to split
        if leaf.runs.len() <= 1
            || (leaf.runs.len() <= MAX_LEAF_RUNS && leaf.text.len() <= MAX_LEAF_BYTES)
        {
            return Ok(());
        }
        let Some(first) = leaf.runs.first_id() else {
            return Ok(());
        };
        let mut todo = vec![first];
        while let Some(fid) = todo.pop() {
            let leaf = self.leaf(self.label_of(fid)?)?;
            let n = leaf.runs.len();
            if n <= 1 || (n <= MAX_LEAF_RUNS && leaf.text.len() <= MAX_LEAF_BYTES) {
                continue;
            }
            // split at the run boundary nearest the middle by bytes (or by runs)
            let cut = if leaf.text.len() > MAX_LEAF_BYTES {
                let half = leaf.text.len() / 2;
                let mut acc = 0usize;
                let mut c = n / 2;
                for (i, r) in leaf.runs.iter().enumerate() {
                    if acc >= half {
                        c = i;
                        break;
                    }
                    acc += r.bytes as usize;
                }
                c.clamp(1, n - 1)
            } else {
                n / 2
            };
            let moved_first = leaf.runs.get(cut).ok_or(bug("run index"))?.id;
            let new = self.label_after(fid)?;
            let lab = self.label_of(fid)?;
            let (moved, text) = self.with_leaf(lab, |leaf| {
                let bs = leaf.byte_start(cut);
                let out = (leaf.runs.split_off(cut), leaf.text.split_off(bs));
                // the left half gives back the capacity it no longer uses (a long paste lands in
                // one leaf and is split down from there: without this every left half kept the
                // whole paste's capacity)
                leaf.runs.shrink_to_fit();
                leaf.text.shrink_to_fit();
                Ok(out)
            })?;
            let num = self.new_leaf_num(new);
            for r in moved.iter() {
                self.ids
                    .set_leaf(r.id, num)
                    .ok_or(bug("run without its entry"))?;
            }
            // the in-S counts of both halves (an import's are set by its repack)
            let ins = if recount {
                self.recount_ins(lab)?;
                ins_of_runs(&self.s_marks, &moved)
            } else {
                0
            };
            self.leaves.insert(
                new,
                Arc::new(Leaf {
                    runs: moved,
                    text,
                    num,
                    ins,
                }),
            );
            todo.push(moved_first);
            todo.push(fid);
        }
        Ok(())
    }

    /// Put `n` into its parent's explicit children at index `i`.
    fn add_kid(&mut self, side: Side, p: Option<RawId>, i: usize, n: RawId) {
        let key = (side.tag(), p.unwrap_or(ROOT));
        bench_count!(RopeKidsMap, self.kids_probe(side, p));
        match self.kids.get_mut(&key) {
            Some(v) => {
                bench_count!(RopeAddKid, v.moved_by_insert(i) + 1);
                let before = v.heap();
                v.insert(i, n);
                self.kids_heap = self.kids_heap + v.heap() - before;
            }
            None => {
                bench_count!(RopeAddKid, 1u64);
                bench_count!(RopeKidsMap, self.kids_probe(side, p));
                self.kids.insert(key, Sibs::One(n));
            }
        }
    }

    /// Integrate an inserted segment (Algorithm 1 lines 30-38, Def. 6). The caller has checked
    /// that its parent and right origin are elements of this root and that its IDs are new.
    pub(crate) fn integrate(&mut self, seg: &Seg<'_>) -> R<()> {
        self.integrate_with(seg, None)?;
        Ok(())
    }

    /// A checkpoint's load: integrate an explicit run whose siblings may
    /// include collapsed elements (its parent is collapsed, or is the root while anything is)
    /// at its position in the checkpoint's list: right after `after` (`None`: first). Its
    /// place among its parent's explicit children is by list position.
    pub(crate) fn integrate_after(&mut self, seg: &Seg<'_>, after: Option<RawId>) -> R<()> {
        self.integrate_with(seg, Some(after))?;
        Ok(())
    }

    fn integrate_with(&mut self, seg: &Seg<'_>, fixed: Option<Option<RawId>>) -> R<()> {
        let p = match fixed {
            None => self.plan_insert(seg)?,
            Some(after) => {
                // only a load comes here, with no tour yet: if one exists it rebuilds when needed
                self.tour = None;
                let idx = match after {
                    None => 0,
                    Some(x) => {
                        let lx = self.loc(x)?;
                        let sibs = self.kids(seg.side, seg.parent);
                        if false {
                            // planted: the copy and the linear scan this replaced
                            let all = sibs.to_vec();
                            bench_count!(RopeSibCopy, all.len());
                            bench_count!(RopePlaceAfter, all.len());
                            let mut i = 0;
                            for s in &all {
                                if self.loc(*s)? <= lx {
                                    i += 1;
                                }
                            }
                            i
                        } else {
                            let i = sibs.search(|s| Ok(self.loc(s)? <= lx))?;
                            bench_count!(RopePlaceAfter, probes);
                            i
                        }
                    }
                };
                PlannedInsert {
                    at: after.map_or(Anchor::Start, Anchor::After),
                    idx,
                    around: (None, None),
                    implicit: self.implicit_of(seg),
                }
            }
        };
        self.write_insert(seg, &p)
    }

    /// Whether `seg` is its parent's implicit child (the run continuing its parent's run).
    fn implicit_of(&self, seg: &Seg<'_>) -> bool {
        let n = seg.first;
        seg.side == Side::Right
            && n.seq > 0
            && seg.parent == Some(RawId::new(n.agent, n.seq - 1))
            && self
                .ent_of(RawId::new(n.agent, n.seq - 1))
                .is_some_and(|(_, e)| e.col & COL == 0 && e.ro == seg.ro)
    }

    /// The plan of an insert: where `seg` goes, its placement walk charged to this root's
    /// walk under its cap (E960 past it, as `place` refuses). It writes no state: only the derived
    /// tour (built when the walk needs it, as an integrate would) and the walk counter. The writes
    /// are [`RootText::integrate_planned`]'s, which a hide in between doesn't invalidate (a hide moves
    /// no element and no sibling list; the anchors are element IDs, found again when written).
    pub(crate) fn plan_insert(&mut self, seg: &Seg<'_>) -> R<PlannedInsert> {
        let n = seg.first;
        let implicit = self.implicit_of(seg);
        let mut steps = 0u64;
        // the placement's counted work (the bound fault's measure; `place` sets it per attempt)
        let mut counted = 0u64;
        let p = match phase!(
            RopePlace,
            lp!(
                TxPlace,
                self.place(n, seg.parent, seg.side, seg.ro, &mut steps, &mut counted)
            )?
        ) {
            Some(p) => p,
            None => {
                phase!(TourBuild, lp!(TxTourBuild, self.build_tour())?);
                steps = 0;
                phase!(
                    RopePlace,
                    lp!(
                        TxPlace,
                        self.place(n, seg.parent, seg.side, seg.ro, &mut steps, &mut counted)
                    )?
                )
                .ok_or(bug("a tour built and still none"))?
            }
        };
        bench_count!(RopePlace, given_up.saturating_add(steps));
        // the placement bound fault, in every build: this
        // replica's counted work for the segment is within its charge (M = 1: `place_seg_bound`'s
        // proof bounds the probes by the search's bound and the descent by `WALK_STEPS` + 1 and one
        // tour read, each inside the charge). Replica-local on a bug, like step 9's bound fault; E990
        if !self.per_step() && !false && counted > steps {
            return Err(crate::refusal::Refusal::WalkBoundExceeded {
                site: crate::refusal::WalkBoundSite::PlacementOverCharge,
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        // the up-front charge's proof, checked (test and debug builds): one segment's walk is within the
        // up-front charge on this replica, whatever it holds (`place_seg_bound`)
        debug_assert!(
            self.per_step() || false || steps <= place_seg_bound(),
            "a placement walked {steps} steps, past place_seg_bound"
        );
        self.walk = self.walk.saturating_add(steps);
        Ok(PlannedInsert {
            at: p.at,
            idx: p.idx,
            around: (p.prev, p.next),
            implicit,
        })
    }

    /// The commit of a planned insert (see [`RootText::plan_insert`]): the writes alone, each a
    /// write point of the fault hook.
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn integrate_planned(&mut self, seg: &Seg<'_>, p: &PlannedInsert) -> R<()> {
        self.write_insert(seg, p)?;
        Ok(())
    }

    /// The writes of an insert placed at `p`.
    fn write_insert(&mut self, seg: &Seg<'_>, p: &PlannedInsert) -> R<()> {
        let n = seg.first;
        let PlannedInsert {
            at,
            idx,
            around,
            implicit,
        } = *p;
        if let Some(t) = &mut self.tour {
            let total: u64 = seg.pieces.iter().map(|p| p.len).sum();
            let last = n.seq.saturating_add(total.saturating_sub(1));
            t.add(n, last, seg.parent, seg.side, around, implicit)
                .ok_or(bug("the tour's add"))?;
        }
        // (inside a commit, each write below is a write point of the fault hook: `commit_point`)
        crate::engine::commit_point()?;
        if !implicit {
            phase!(RopeAddKid, self.add_kid(seg.side, seg.parent, idx, n));
            crate::engine::commit_point()?;
        }
        let (lab, first_ri) = phase!(RopeSlot, self.slot(at)?);
        crate::engine::commit_point()?;
        let mut ri = first_ri;
        let mut id = n;
        let mut first = true;
        // whether the leaf is over a bound (until a put says otherwise, as `rebalance` would check)
        let mut over = true;
        // where the next piece's text goes: found by the first put, then moved on by each piece's
        // bytes (nothing else writes the leaf between two puts)
        let mut byte_at = None;
        for p in &seg.pieces {
            // long live pieces in runs of at most MAX_RUN scalars
            let mut k = 0u64;
            let text = p.text.as_deref();
            let mut rest = text;
            while k < p.len {
                let take = if text.is_some() {
                    (p.len - k).min(MAX_RUN)
                } else {
                    p.len - k
                };
                let (chunk, tail) = match rest {
                    Some(s) => {
                        let b = scalar_bytes(s, take);
                        (Some(s.get(..b).ok_or(bug("piece text"))?), s.get(b..))
                    }
                    None => (None, None),
                };
                rest = tail;
                let place = if first && !implicit {
                    Some(Place {
                        parent: seg.parent,
                        side: seg.side,
                    })
                } else {
                    None
                };
                first = false;
                let (is_over, end) = phase!(
                    RopePut,
                    self.put(
                        (lab, ri, byte_at),
                        id,
                        take,
                        chunk,
                        Ent {
                            len: take,
                            leaf: 0,
                            place,
                            ro: seg.ro,
                            prov: prov_at(p.prov, k),
                            col: 0
                        }
                    )?
                );
                over = is_over;
                crate::engine::commit_point()?;
                byte_at = Some(end);
                ri += 1;
                id = add(id, take);
                k += take;
            }
        }
        let check = true;
        debug_assert!(
            !check || byte_at.is_none_or(|b| self.leaf(lab).is_ok_and(|l| l.byte_start(ri) == b)),
            "the byte position after an insert's last piece"
        );
        // merge the new runs with their neighbours where they continue each other (from the
        // right, so the indices still to visit don't move), in one write to the leaf
        let ids = &mut self.ids;
        phase!(
            RopeMerge,
            self.leaves
                .update(&lab, |l| -> R<()> {
                    let leaf = leaf_mut(l);
                    for j in (first_ri.saturating_sub(1)..ri).rev() {
                        merge_in(leaf, ids, j)?;
                    }
                    Ok(())
                })
                .ok_or(bug("leaf label"))??
        );
        crate::engine::commit_point()?;
        if !over {
            return Ok(());
        }
        phase!(RopeRebalance, self.rebalance(lab))?;
        crate::engine::commit_point()
    }

    /// The path digest's text part (`engine_observable.rs`): the text, then every element in list
    /// order with whether it is live, its explicit placement (`None`: the implicit child of the
    /// element before it), its right origin, its provenance root and its collapsed bits (the left
    /// bit read on a run's first element, the right bit on its last: where they mean something),
    /// then the explicit children per (side, parent) in sibling order, the counts and the
    /// collapse marks. Per element, so how the runs and leaves are split is set aside.
    #[cfg(fuzzing)]
    pub(crate) fn observe(&self) -> String {
        classified!(
            self,
            RootText {
                read: [leaves, ids, kids, bytes, elems, col_elems, col_upto],
                excluded: [
                    labs,
                    kids_heap,
                    tour,
                    walk,
                    walk_cap,
                    s_marks,
                    kids_s,
                    kids_s_off,
                    hidden,
                    s_work,
                    rulec_steps,
                    rulec_work,
                    #[cfg(debug_assertions)]
                    bits_seen,
                ]
            }
        );
        let mut out = format!("text {:?}\n", self.text());
        for (id, live) in self.order() {
            match self.ent_of(id) {
                Some((k, e)) => {
                    classified!(
                        &e,
                        Ent {
                            read: [place, ro, prov, col],
                            excluded: [len, leaf]
                        }
                    );
                    let first = k == id;
                    let last = id.seq.saturating_add(1) == k.seq.saturating_add(e.len);
                    let right = if false {
                        last && e.col & COL_RIGHT != 0
                    } else {
                        e.col & COL != 0 && right_below_c(id, k, e.len, e.col)
                    };
                    let col = (e.col & COL)
                        | if first { e.col & COL_LEFT } else { 0 }
                        | if right { COL_RIGHT } else { 0 };
                    out += &format!(
                        "{id:?} {live} place {:?} ro {:?} prov {:?} col {col}\n",
                        if first { e.place } else { None },
                        e.ro,
                        self.prov_of(id)
                    );
                }
                None => out += &format!("{id:?} {live} no entry\n"),
            }
        }
        for (k, s) in self.kids.iter() {
            out += &format!("kids {k:?} {:?}\n", s.to_vec());
        }
        out += &format!(
            "bytes {} elems {} col_elems {} col_upto {:?}\n",
            self.bytes, self.elems, self.col_elems, self.col_upto
        );
        out
    }

    /// `cut_state_digest`'s text part (every build; `engine_cut_digest.rs`): what
    /// `RootText::observe` reads, streamed into `f` with nothing collected: the text, every
    /// element in list order (live, explicit placement, right origin, provenance root, collapsed
    /// bits as every behavioural reader reads them), the explicit children per (side, parent) in
    /// sibling order, the counts and the collapse marks. Per element, so how runs and leaves are
    /// split is set aside.
    pub(crate) fn digest_into(
        &self,
        f: &mut crate::engine::cut_digest::Feed,
    ) -> Result<(), crate::refusal::Refusal> {
        // the guard written out (`engine_cut_digest.rs`'s docs): read are `leaves`, `ids`,
        // `kids`, `bytes`, `elems`, `col_elems` and `col_upto`; every other field is set aside by
        // name
        let RootText {
            leaves: _,
            ids: _,
            kids: _,
            bytes: _,
            elems: _,
            col_elems: _,
            col_upto: _,
            labs: _,
            kids_heap: _,
            tour: _,
            walk: _,
            walk_cap: _,
            s_marks: _,
            kids_s: _,
            kids_s_off: _,
            hidden: _,
            s_work: _,
            rulec_steps: _,
            rulec_work: _,
            #[cfg(debug_assertions)]
                bits_seen: _,
        } = self;
        f.tag(b"text");
        let mut streamed = 0u64;
        for (_, leaf) in self.leaves.iter() {
            f.tick()?;
            f.raw(leaf.text.as_bytes());
            streamed += leaf.text.len() as u64;
        }
        f.u64(streamed);
        f.tag(b"elements");
        for (_, leaf) in self.leaves.iter() {
            for r in leaf.runs.iter() {
                for n in 0..r.len {
                    let id = add(r.id, n);
                    f.item()?;
                    f.put(&id);
                    f.put(&r.vis);
                    let Some((k, e)) = self.ent_of(id) else {
                        f.u8(0);
                        continue;
                    };
                    digest_fields!(
                        &e,
                        Ent {
                            read: [place, ro, prov, col],
                            excluded: [len, leaf]
                        }
                    );
                    f.u8(1);
                    let first = k == id;
                    // the right bit as every behavioural reader reads it (`right_below_c`), so
                    // where runs are cut doesn't show
                    let right = e.col & COL != 0 && right_below_c(id, k, e.len, e.col);
                    let col = (e.col & COL)
                        | if first { e.col & COL_LEFT } else { 0 }
                        | if right { COL_RIGHT } else { 0 };
                    match if first { e.place } else { None } {
                        Some(p) => {
                            f.u8(1);
                            f.put(&p.parent);
                            f.u8(match p.side {
                                Side::Left => 0,
                                Side::Right => 1,
                            });
                        }
                        None => f.u8(0),
                    }
                    f.put(&e.ro);
                    f.put(&self.prov_of(id));
                    f.u8(col);
                }
            }
        }
        f.end();
        f.tag(b"explicit children");
        for (k, s) in self.kids.iter() {
            f.item()?;
            f.put(&k);
            for x in s.iter() {
                f.item()?;
                f.put(&x);
            }
            f.end();
        }
        f.end();
        f.u64(self.bytes);
        f.u64(self.elems);
        f.u64(self.col_elems);
        f.put(&self.col_upto);
        Ok(())
    }

    /// Test builds: this root as the state digest reads it. A tour is derived, and when one is
    /// built isn't state: replicas build at different moments, and a refused update may build one
    /// and keep it on the restored state (`Doc::restore`).
    #[cfg(fuzzing)]
    pub(crate) fn forget_tour(&mut self) {
        self.tour = None;
    }

    /// Whether a tour is held, as a count: a document with none holds one pointer
    /// per root and nothing else.
    #[allow(dead_code)]
    pub(crate) fn tour_builds(&self) -> u64 {
        self.tour.as_ref().map_or(0, |t| t.builds)
    }

    /// Whether the tour is built.
    pub(crate) fn tour_built(&self) -> bool {
        self.tour.is_some()
    }

    /// Build the tour from the tree as it is: every resident subtree in order, O(resident runs ×
    /// log). Once for a document's life in memory: every later change keeps it.
    pub(crate) fn build_tour(&mut self) -> R<()> {
        enum Work {
            Visit(RawId),
            Own(RawId, u64),
            Close(RawId),
        }
        let bad = || bug("the tour's build");
        let mut toks: Vec<crate::tour::BuildTok> = Vec::new();
        let mut work: Vec<Work> = Vec::new();
        // the roots: resident children of the tree root or of a collapsed element
        let roots: Vec<RawId> = self
            .kids
            .iter()
            .filter(|((_, p), _)| *p == ROOT || self.is_collapsed(*p))
            .flat_map(|(_, s)| s.iter())
            .collect();
        for r in roots.into_iter().rev() {
            work.push(Work::Visit(r));
        }
        while let Some(w) = work.pop() {
            match w {
                Work::Own(x, e) => toks.push(crate::tour::BuildTok::Own(x, e)),
                Work::Close(x) => toks.push(crate::tour::BuildTok::Close(x)),
                Work::Visit(x) => {
                    // the segment from `x`: to its run's end, or the first element with an explicit
                    // right child, or just before the first later one with a left child
                    let (k, s) = self.slim_of(x).ok_or_else(bad)?;
                    let mut end = k.seq.saturating_add(s.len - 1);
                    if let Some((_, y)) = self
                        .kids
                        .range_from(&(Side::Right.tag(), x))
                        .next()
                        .map(|(key, _)| *key)
                        .filter(|(t, y)| *t == Side::Right.tag() && y.agent == x.agent)
                    {
                        end = end.min(y.seq);
                    }
                    let after = RawId::new(x.agent, x.seq.saturating_add(1));
                    if let Some((_, y)) = self
                        .kids
                        .range_from(&(Side::Left.tag(), after))
                        .next()
                        .map(|(key, _)| *key)
                        .filter(|(t, y)| *t == Side::Left.tag() && y.agent == x.agent)
                    {
                        end = end.min(y.seq.saturating_sub(1));
                    }
                    let left = self.kids(Side::Left, Some(x)).to_vec();
                    let right = self.right_sibs(Some(RawId::new(x.agent, end)))?;
                    if !right.is_empty() {
                        work.push(Work::Close(x));
                    }
                    for c in right.iter().rev() {
                        work.push(Work::Visit(*c));
                    }
                    work.push(Work::Own(x, end));
                    for c in left.iter().rev() {
                        work.push(Work::Visit(*c));
                    }
                    if !left.is_empty() {
                        toks.push(crate::tour::BuildTok::Open(x));
                    }
                }
            }
        }
        let plants = crate::tour::TourPlants::default();
        self.tour = Some(Box::new(Tour::from_order(toks, plants).ok_or_else(bad)?));
        Ok(())
    }

    /// Insert one run at run `ri` of leaf `lab` (`ent.leaf` is set here), its text at byte `bs` of the
    /// leaf: where the run before it ends (`None`: found here, from every run before it). Whether the
    /// leaf is now over a bound ([`RootText::rebalance`]'s test), and the byte after the text put.
    fn put(
        &mut self,
        (lab, ri, bs): (u64, usize, Option<usize>),
        id: RawId,
        len: u64,
        text: Option<&str>,
        ent: Ent,
    ) -> R<(bool, usize)> {
        let bytes = text.map_or(0, str::len) as u64;
        let (over, num, end) = self.with_leaf(lab, |leaf| {
            let bs = bs.unwrap_or_else(|| leaf.byte_start(ri));
            if let Some(t) = text {
                // a small fixed step of room, not doubling: a live document's leaves stay as they
                // grow (an eighth at least, for a paste landing in one leaf before it splits)
                if leaf.text.capacity() - leaf.text.len() < t.len() {
                    leaf.text
                        .reserve_exact(t.len() + TEXT_STEP.max(leaf.text.len() / 8));
                }
                leaf.text.insert_str(bs, t);
            }
            leaf.runs.insert(
                ri,
                Run {
                    id,
                    len,
                    bytes,
                    vis: text.is_some(),
                    col: ent.col & COL != 0,
                },
            );
            Ok((
                leaf.runs.len() > 1
                    && (leaf.runs.len() > MAX_LEAF_RUNS || leaf.text.len() > MAX_LEAF_BYTES),
                leaf.num,
                bs + bytes as usize,
            ))
        })?;
        // no placement: an implicit continuation with its parent's right origin (or a collapsed
        // run), which holds no placement entry
        if ent.place.is_none() {
            self.ids.insert_piece(id, len, num, ent.prov, ent.col);
            debug_assert_eq!(
                self.ids.get(id).map(|e| e.ro),
                Some(ent.ro),
                "an implicit run's right origin"
            );
        } else {
            self.ids.insert_placed(id, Ent { leaf: num, ..ent });
        }
        self.bytes += bytes;
        self.elems += len;
        if ent.col & COL != 0 {
            self.col_elems += len;
        }
        // a hidden run (a checkpoint's hidden piece, or content that arrives purged): its IDs
        // join the hidden spans
        if text.is_none() {
            self.note_hidden(id, id.seq.saturating_add(len));
        }
        Ok((over, end))
    }

    /// Hide elements `id .. id + len` (a delete or a purge). Returns the live runs it hid,
    /// in list order of the IDs visited (by ascending ID).
    ///
    /// Run by run: split off the part before and after, hide the part, merge it with the run
    /// after it, then the run before it with it ([`split_in`], [`merge_in`]). The runs of the
    /// range that follow each other in one leaf are done in one write to that leaf.
    pub(crate) fn hide(&mut self, id: RawId, len: u64) -> R<Vec<Hidden>> {
        let mut out = Vec::new();
        self.hide_core(id, len, Some(&mut out))?;
        Ok(out)
    }

    /// [`RootText::hide`] with no `Hidden` built and no text copied (`Engine::apply_without_hunks`):
    /// the same writes and write points.
    pub(crate) fn hide_quiet(&mut self, id: RawId, len: u64) -> R<()> {
        self.hide_core(id, len, None)
    }

    /// [`RootText::hide`]'s work; with `out`, each hidden run's `Hidden` (its text copied).
    fn hide_core(&mut self, id: RawId, len: u64, mut out: Option<&mut Vec<Hidden>>) -> R<()> {
        span!(RopeHide);
        // the leaves it touched (by number: a rebalance may relabel)
        let mut touched: Vec<u64> = Vec::new();
        let end = id.seq.saturating_add(len);
        let mut cur = id;
        while cur.seq < end {
            // a hidden span: nothing to hide there, skipped in one lookup
            if let Some(e) = self.hidden_end(cur) {
                bench_count!(RopeHiddenSkip, e.min(end).saturating_sub(cur.seq));
                cur = RawId::new(cur.agent, e.min(end));
                continue;
            }
            let (k, e) = self.slim_of(cur).ok_or(bug("element not in its root"))?;
            let lab = self.lab(e.leaf)?;
            touched.push(e.leaf);
            let ids = &mut self.ids;
            let out = &mut out;
            let cur = &mut cur;
            let hid = self
                .leaves
                .update(&lab, |l| -> R<u64> {
                    let leaf = leaf_mut(l);
                    let mut ri = leaf.runs.position(k).ok_or(bug("run not in its leaf"))?;
                    let mut first = k;
                    let mut hid = 0u64;
                    loop {
                        bench_count!(RopeHiddenWalkRun, 1u64);
                        let off = cur.seq - first.seq;
                        if off > 0 {
                            split_in(leaf, ids, ri, off)?;
                            ri += 1;
                        }
                        let r = leaf.runs.get(ri).ok_or(bug("run index"))?;
                        let n = r.len.min(end - cur.seq);
                        if n < r.len {
                            split_in(leaf, ids, ri, n)?;
                        }
                        let r = leaf.runs.get(ri).ok_or(bug("run index"))?;
                        if r.vis {
                            let prov = ids.prov_first(r.id).ok_or(bug("run without its entry"))?;
                            let bs = leaf.byte_start(ri);
                            let range = bs..bs + r.bytes as usize;
                            match out.as_deref_mut() {
                                Some(v) => {
                                    let text: String = leaf.text.drain(range).collect();
                                    v.push(Hidden {
                                        id: r.id,
                                        len: r.len,
                                        text,
                                        prov,
                                    });
                                }
                                None => drop(leaf.text.drain(range)),
                            }
                            leaf.runs.set(
                                ri,
                                Run {
                                    vis: false,
                                    bytes: 0,
                                    ..r
                                },
                            );
                            hid += r.bytes;
                        }
                        *cur = add(*cur, n);
                        merge_in(leaf, ids, ri)?;
                        if ri > 0 && merge_in(leaf, ids, ri - 1)? {
                            ri -= 1;
                        }
                        if cur.seq >= end {
                            break;
                        }
                        // the run holding `cur`, when it is in this leaf: run `ri` (joined with the
                        // run after it) or the next run
                        let holds = |r: &Run| {
                            r.id.agent == cur.agent
                                && r.id.seq <= cur.seq
                                && cur.seq < r.id.seq.saturating_add(r.len)
                        };
                        match (leaf.runs.get(ri), leaf.runs.get(ri + 1)) {
                            (Some(r), _) if holds(&r) => first = r.id,
                            (_, Some(r)) if holds(&r) => {
                                ri += 1;
                                first = r.id;
                            }
                            _ => break,
                        }
                    }
                    Ok(hid)
                })
                .ok_or(bug("leaf label"))??;
            self.bytes -= hid;
            crate::engine::commit_point()?;
        }
        // every element of the range is of this root (else `slim_of` refused above) and now hidden
        self.note_hidden(id, end);
        let rebalance = true;
        if rebalance {
            touched.sort_unstable();
            touched.dedup();
            for num in touched {
                let lab = self.lab(num)?;
                self.rebalance(lab)?;
                crate::engine::commit_point()?;
            }
        }
        // a delete or purge splits and joins runs, never changes the tree: the bits hold
        self.check_bits_seen(Some((id.agent, id.seq.saturating_sub(1), end)));
        Ok(())
    }

    /// Remove `n` (right origin `ro`) from its parent's explicit children, found by the side's own
    /// order (by ID on the left, Def. 6 on the right; no scan), keeping the heap counter exact.
    /// A sibling not where its order says is a bug: test builds stop; others remove it by a scan,
    /// counted.
    fn remove_kid(&mut self, side: Side, p: Option<RawId>, n: RawId, ro: Option<RawId>) -> R<()> {
        let key = (side.tag(), p.unwrap_or(ROOT));
        let Some(sibs) = self.kids.get(&key) else {
            return Ok(());
        };
        let i = match side {
            Side::Left => sibs.partition_point(|s| s < n),
            // the first that n comes before is just past n
            Side::Right => sibs
                .search(|s| Ok(!self.fm_before(ro, n, self.ro_of(s)?, s)?))?
                .saturating_sub(1),
        };
        let found = sibs.get(i) == Some(n);
        bench_count!(
            RopeRemoveKid,
            if found {
                probes.max(search_bound(sibs.len()) as usize)
            } else {
                sibs.len()
            }
        );
        let Some(v) = self.kids.get_mut(&key) else {
            return Ok(());
        };
        let before = v.heap();
        let keep = if found {
            v.remove_at(i)
        } else {
            v.remove_scan(n)
        };
        let after = v.heap();
        if keep {
            self.kids_heap = self.kids_heap + after - before;
        } else {
            self.kids_heap -= before;
            self.kids.remove(&key);
        }
        Ok(())
    }

    /// As the reference model's `Collapsed::collapse`:
    /// collapse every resident element in the compacted part C, given per agent (ascending)
    /// its prefix's `next` (seqs `0 .. next` are in C; C is causally stable and down-closed:
    /// the graph's claim). Each collapsing run takes its bits from its children **in C** (a
    /// resident child never sets one), leaves its parent's children
    /// and drops its placement and right origin; a child collapsing sets its parent's bit on
    /// its side; a resident child left on a collapsed element becomes explicit; collapsed runs
    /// join. Bits only ever go clear → set (asserted in debug builds). O(runs collapsed ×
    /// (log n + leaf)), amortized with the graph's compaction. Returns the runs collapsed.
    /// The Swap's cancel (`cancel`, `ticks` the walk's count across its roots) is polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] runs of the plan's pass, before any run collapses
    /// (`MPCE-E1082`: the caller puts the splits back, as for any refusal here).
    pub(crate) fn collapse(
        &mut self,
        cs: &[(u64, u64)],
        cancel: Option<&crate::history::CutCancel>,
        ticks: &mut u64,
    ) -> R<u64> {
        let in_c = |id: RawId| {
            cs.binary_search_by_key(&id.agent, |x| x.0)
                .ok()
                .and_then(|i| cs.get(i))
                .is_some_and(|x| id.seq < x.1)
        };
        // the resident runs wholly in C, a run straddling an agent's `next` split there first
        let mut todo: Vec<RawId> = Vec::new();
        // the leaves those splits grew (by number: a rebalance may relabel)
        let mut grown: Vec<u64> = Vec::new();
        for &(a, next) in cs {
            let from = self.upto(a);
            if next <= from {
                continue;
            }
            let b = RawId::new(a, next);
            if let Some((k, e)) = self.ent_of(b) {
                if k != b {
                    if e.col & COL != 0 {
                        return Err(bug("a collapsed run past its agent's prefix"));
                    }
                    let l = self.loc(b)?;
                    self.split(l.lab, l.ri, l.off)?;
                    grown.push(e.leaf);
                }
            }
            // polled per run walked (one agent may hold every run: sw)
            for (k, e) in self
                .ids
                .range_from(RawId::new(a, from))
                .take_while(|(k, _)| k.agent == a && k.seq < next)
            {
                crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Compaction)?;
                if e.col & COL == 0 {
                    todo.push(k);
                }
            }
        }
        let g_write = phase_guard!(ClPlan);
        // their bits, from the tree as it is (children collapsing in this batch included)
        let mut plan: Vec<(RawId, Ent, u8)> = Vec::with_capacity(todo.len());
        for first in &todo {
            crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Compaction)?;
            let e = self.ids.get(*first).ok_or(bug("run without its entry"))?;
            let last = add(*first, e.len - 1);
            let mut col = COL;
            if self.kids(Side::Left, Some(*first)).iter().any(in_c) {
                col |= COL_LEFT;
            }
            if self.kids(Side::Right, Some(last)).iter().any(in_c)
                || self.succ(last).is_some_and(in_c)
            {
                col |= COL_RIGHT;
            }
            plan.push((*first, e, col));
        }
        drop(g_write);
        let g_write = phase_guard!(ClWrite);
        // collapse them: out of their parents' children, placement and right origin gone
        let mut parents: Vec<(RawId, Side)> = Vec::new();
        for (first, e, col) in &plan {
            crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Compaction)?;
            match e.place {
                Some(pl) => {
                    self.remove_kid(pl.side, pl.parent, *first, e.ro)?;
                    if let Some(p) = pl.parent {
                        parents.push((p, pl.side));
                    }
                }
                None => parents.push((
                    RawId::new(
                        first.agent,
                        first
                            .seq
                            .checked_sub(1)
                            .ok_or(bug("an implicit run at seq 0"))?,
                    ),
                    Side::Right,
                )),
            }
            let num = self
                .ids
                .update(*first, |x| {
                    x.place = None;
                    x.ro = None;
                    x.col = *col;
                    x.leaf
                })
                .ok_or(bug("run without its entry"))?;
            let lab = self.lab(num)?;
            self.with_leaf(lab, |leaf| {
                let i = leaf
                    .runs
                    .position(*first)
                    .ok_or(bug("run not in its leaf"))?;
                let r = leaf.runs.get(i).ok_or(bug("run index"))?;
                leaf.runs.set(i, Run { col: true, ..r });
                Ok(())
            })?;
            self.col_elems += e.len;
            self.saw_bits(*first, add(*first, e.len - 1), *col);
        }
        drop(g_write);
        // a test-only fault, not a bug: the collapse refuses midway,
        // its writes done (a refused S step must change nothing: `engine::refused_s_tests`)
        if false && !plan.is_empty() {
            return Err(bug("planted: a collapse refused midway"));
        }
        let g_write = phase_guard!(ClParents);
        // a child collapsing joins the tree below C: its parent (collapsed now or before, C
        // being down-closed) has a child on that side there
        for (p, side) in parents {
            crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Compaction)?;
            let (k, e) = self.ent_of(p).ok_or(bug("a collapsed element's parent"))?;
            if e.col & COL == 0 {
                return Err(bug("a child in C of a resident parent"));
            }
            let bit = match side {
                Side::Right if p.seq + 1 == k.seq + e.len => COL_RIGHT,
                Side::Right => 0,
                Side::Left if p == k => COL_LEFT,
                Side::Left => return Err(bug("a left child of a collapsed run's inner element")),
            };
            if bit != 0 {
                self.ids.update(k, |x| x.col |= bit);
                self.saw_bits(p, p, bit);
            }
        }
        drop(g_write);
        let g_write = phase_guard!(ClImplicit);
        // a resident implicit child of an element that collapsed becomes explicit
        for (first, e, _) in &plan {
            crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Compaction)?;
            let l = add(*first, e.len - 1);
            let n = add(l, 1);
            let Some((k, ne)) = self.ent_of(n) else {
                continue;
            };
            if k != n || ne.col & COL != 0 || ne.place.is_some() {
                continue;
            }
            let at = self.sib_index(self.kids(Side::Right, Some(l)), ne.ro, n, || Ok(()))?;
            self.add_kid(Side::Right, Some(l), at, n);
            self.ids.update(n, |x| {
                x.place = Some(Place {
                    parent: Some(l),
                    side: Side::Right,
                })
            });
        }
        drop(g_write);
        let g_write = phase_guard!(ClJoin);
        // collapsed runs join
        for (first, _, _) in &plan {
            crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Compaction)?;
            if !self.ids.contains_key(*first) {
                continue;
            }
            let l = self.loc(*first)?;
            let ids = &mut self.ids;
            self.leaves
                .update(&l.lab, |lf| -> R<()> {
                    let leaf = leaf_mut(lf);
                    merge_in(leaf, ids, l.ri)?;
                    if l.ri > 0 {
                        merge_in(leaf, ids, l.ri - 1)?;
                    }
                    Ok(())
                })
                .ok_or(bug("leaf label"))??;
        }
        drop(g_write);
        // the tour keeps what stays resident: never a rebuild for a compaction
        if let Some(t) = &mut self.tour {
            t.remove_below(cs).ok_or(bug("the tour's collapse"))?;
        }
        self.set_collapsed_upto(cs);
        let rebalance = true;
        if rebalance {
            grown.sort_unstable();
            grown.dedup();
            for num in grown {
                let lab = self.lab(num)?;
                self.rebalance(lab)?;
            }
        }
        self.check_bits_seen(None);
        Ok(plan.len() as u64)
    }

    /// Record (debug builds) that the bits in `col` were set: `COL_LEFT` for `first`,
    /// `COL_RIGHT` for `last`.
    #[cfg_attr(not(debug_assertions), allow(unused_variables))]
    fn saw_bits(&mut self, first: RawId, last: RawId, col: u8) {
        #[cfg(debug_assertions)]
        {
            let seen = Arc::make_mut(self.bits_seen.get_or_insert_with(Default::default));
            if col & COL_LEFT != 0 {
                seen.insert((Side::Left.tag(), first));
            }
            if col & COL_RIGHT != 0 {
                seen.insert((Side::Right.tag(), last));
            }
        }
    }

    /// Debug builds: every bit ever set is still set (both bits monotone, never set →
    /// clear), for the elements of agent `range.0` in `range.1 ..=
    /// range.2` (`None`: all).
    #[cfg_attr(not(debug_assertions), allow(unused_variables))]
    fn check_bits_seen(&self, range: Option<(u64, u64, u64)>) {
        #[cfg(debug_assertions)]
        for (side, e) in self.bits_seen.iter().flat_map(|s| s.iter()) {
            if let Some((a, lo, hi)) = range {
                if e.agent != a || e.seq < lo || e.seq > hi {
                    continue;
                }
            }
            let ok = match self.slim_of(*e) {
                Some((k, en)) if en.col & COL != 0 => {
                    if *side == Side::Right.tag() {
                        right_below_c(*e, k, en.len, en.col)
                    } else {
                        k == *e && en.col & COL_LEFT != 0
                    }
                }
                _ => false,
            };
            debug_assert!(
                ok,
                "collapsed bit monotonicity: {e:?}'s {} bit went from set to clear",
                if *side == Side::Right.tag() {
                    "right"
                } else {
                    "left"
                }
            );
        }
    }

    /// A checkpoint's collapsed runs laid out on this empty root in one pass: each
    /// `(first, len, text, provenance root, flags)`,
    /// in list order, through a [`CollapsedBuild`]. Two pieces overlapping (which the load's seen
    /// check refuses first) is an invariant failure here.
    pub(crate) fn bulk_collapsed<'a>(
        &mut self,
        runs: impl Iterator<Item = (RawId, u64, Option<&'a str>, Option<RawId>, u8)>,
    ) -> R<()> {
        let mut b = self.collapsed_build()?;
        for (first, len, t, prov, col) in runs {
            b.push(self, first, len, t, prov, col)?;
        }
        if !b.finish(self)?.0 {
            return Err(bug("collapsed pieces overlap"));
        }
        Ok(())
    }

    /// A [`CollapsedBuild`] on this root, which must be empty.
    pub(crate) fn collapsed_build(&self) -> R<CollapsedBuild> {
        if self.elems != 0 || self.leaves.len() != 0 || self.ids.len() != 0 {
            return Err(bug("a bulk build on a root that isn't empty"));
        }
        Ok(CollapsedBuild::default())
    }

    /// After a load that integrated resident runs, which leaves leaves half full (it fills them in
    /// list order, splitting each in two) and the ID index's blocks too (in list order, not ID
    /// order): the leaves rebuilt [`PACK_RUNS`] runs each, exact, under fresh numbers and evenly
    /// spaced labels, and the index's blocks rebuilt full. O(runs). The list is unchanged. A root
    /// holding collapsed runs alone needs none: [`RootText::bulk_collapsed`] lays it out packed.
    pub(crate) fn repack(&mut self) -> R<()> {
        bench_count!(LoadRepack, self.ids.len());
        let mut leaves: SumMap<u64, Arc<Leaf>, LeafSum> = SumMap::new();
        let mut labs: ChunkVec<u64> = ChunkVec::default();
        let (mut runs, mut text): (Vec<Run>, String) = (Vec::new(), String::new());
        let mut ids = std::mem::take(&mut self.ids);
        let marks = &self.s_marks;
        // outside test builds, the count as summed
        macro_rules! planted_ins {
            ($ins:expr) => {
                $ins
            };
        }
        // each leaf's in-S count, summed as its runs go in (no second pass over them)
        let mut ins_acc = 0u64;
        let mut flush = |runs: &mut Vec<Run>, text: &mut String, ins_acc: &mut u64| -> R<()> {
            if runs.is_empty() {
                return Ok(());
            }
            let num = labs.len() as u64;
            let lab = u64::try_from(u128::from(num) * LABEL_STEP).map_err(|_| bug("leaf label"))?;
            labs.push(lab);
            for r in runs.iter() {
                ids.set_leaf(r.id, num)
                    .ok_or(bug("run without its entry"))?;
            }
            let mut t = std::mem::take(text);
            t.shrink_to_fit();
            let runs_c = Runs::from_runs(runs);
            let ins = planted_ins!(std::mem::take(ins_acc));
            leaves.insert(
                lab,
                Arc::new(Leaf {
                    runs: runs_c,
                    text: t,
                    num,
                    ins,
                }),
            );
            runs.clear();
            Ok(())
        };
        for (_, leaf) in self.leaves.iter() {
            let mut bs = 0usize;
            for r in leaf.runs.iter() {
                let b = r.bytes as usize;
                let pack = PACK_RUNS;
                if runs.len() >= pack || (!runs.is_empty() && text.len() + b > MAX_LEAF_BYTES) {
                    flush(&mut runs, &mut text, &mut ins_acc)?;
                }
                text.push_str(leaf.text.get(bs..bs + b).ok_or(bug("leaf text"))?);
                ins_acc += ins_of_run(marks, &r);
                runs.push(r);
                bs += b;
            }
        }
        flush(&mut runs, &mut text, &mut ins_acc)?;
        self.ids = ids;
        self.leaves = leaves;
        self.labs = labs;
        self.ids.repack();
        Ok(())
    }

    /// After a load: C's per-agent `next` (every collapsed element is below it).
    pub(crate) fn set_collapsed_upto(&mut self, cs: &[(u64, u64)]) {
        for &(a, next) in cs {
            match self.col_upto.binary_search_by_key(&a, |x| x.0) {
                Ok(i) => {
                    if let Some(x) = self.col_upto.get_mut(i) {
                        x.1 = x.1.max(next);
                    }
                }
                Err(i) => self.col_upto.insert(i, (a, next)),
            }
        }
    }

    /// The seq up to which agent `a`'s elements are collapsed.
    fn upto(&self, a: u64) -> u64 {
        self.col_upto
            .binary_search_by_key(&a, |x| x.0)
            .ok()
            .and_then(|i| self.col_upto.get(i))
            .map_or(0, |x| x.1)
    }

    /// The pieces of `id .. id + len`, each `(first, len, live, start byte, bytes)`, in ID order.
    pub(crate) fn pieces_of(&self, id: RawId, len: u64) -> R<Vec<PieceAt>> {
        Ok(self
            .pieces_keyed(id, len)?
            .into_iter()
            .map(|(p, _)| p)
            .collect())
    }

    /// [`RootText::pieces_of`], each with its first element's list-order key
    /// ([`RootText::order_key`]) from the same lookup.
    pub(crate) fn pieces_keyed(&self, id: RawId, len: u64) -> R<Vec<(PieceAt, OrderKey)>> {
        self.pieces_keyed_in(&mut PieceWalk::default(), id, len)
    }

    /// [`RootText::pieces_keyed`] within a batch over an unchanging text: one walk down the
    /// leaves per **touched leaf**, not per run, and
    /// a leaf visited again takes its runs' byte offsets from a table. What a hunk needs is the
    /// offset after the whole update, which integrating can't know: a later run in the update
    /// can land before an earlier one.
    pub(crate) fn pieces_keyed_in<'a>(
        &'a self,
        w: &mut PieceWalk<'a>,
        id: RawId,
        len: u64,
    ) -> R<Vec<(PieceAt, OrderKey)>> {
        let mut out = Vec::new();
        let end = id.seq.saturating_add(len);
        let mut cur = id;
        while cur.seq < end {
            let (first, e) = self.slim_of(cur).ok_or(bug("element not in its root"))?;
            let lab = self.lab(e.leaf)?;
            let seen = match w.leaves.entry(lab) {
                std::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
                std::collections::btree_map::Entry::Vacant(v) => {
                    let (leaf, sum) = self.leaves.get_with_prefix(&lab).ok_or(bug("leaf label"))?;
                    v.insert(SeenLeaf {
                        leaf,
                        before: sum.bytes,
                        starts: Vec::new(),
                        visits: 0,
                    })
                }
            };
            let leaf = seen.leaf;
            let before = seen.before;
            let ri = leaf
                .runs
                .position(first)
                .ok_or(bug("run not in its leaf"))?;
            let l = Loc {
                lab,
                ri,
                off: cur.seq - first.seq,
            };
            // the first visit reads the sum for its run; a second builds the leaf's table
            seen.visits += 1;
            if seen.visits == 2 {
                let mut acc = 0usize;
                seen.starts = leaf
                    .runs
                    .iter()
                    .map(|r| {
                        let s = acc;
                        acc += r.bytes as usize;
                        s
                    })
                    .collect();
            }
            let bs = if seen.visits >= 2 {
                *seen.starts.get(ri).ok_or(bug("run index"))?
            } else {
                leaf.byte_start(ri)
            };
            let r = leaf.runs.get(l.ri).ok_or(bug("run index"))?;
            let k = (r.len - l.off).min(end - cur.seq);
            let run_start = before + bs as u64;
            let start = run_start + Self::inner_bytes(leaf, bs, &r, l.off)? as u64;
            let bytes = if r.vis {
                if l.off + k == r.len {
                    run_start + r.bytes - start
                } else {
                    run_start + Self::inner_bytes(leaf, bs, &r, l.off + k)? as u64 - start
                }
            } else {
                0
            };
            #[cfg(debug_assertions)]
            {
                let s0 = self.byte_of(l)?;
                let b0 = if !r.vis {
                    0
                } else if l.off + k == r.len {
                    self.byte_of(Loc { off: 0, ..l })? + r.bytes - s0
                } else {
                    self.byte_of(Loc {
                        off: l.off + k,
                        ..l
                    })? - s0
                };
                debug_assert_eq!((start, bytes), (s0, b0), "pieces_of: one walk down");
            }
            debug_assert_eq!(
                self.order_key(cur)?,
                (l.lab, l.ri, l.off),
                "pieces_keyed: the order key"
            );
            out.push(((cur, k, r.vis, start, bytes), (l.lab, l.ri, l.off)));
            cur = add(cur, k);
        }
        Ok(out)
    }

    /// For each piece of `id .. id + len` ([`RootText::pieces_of`]): the live scalars on each
    /// side of it, as `(lo, hi)`: from the start of the live scalar ending where the piece
    /// starts to the end of the live scalar starting where it ends (the piece's own bytes
    /// between, if it is live). `changed_since`'s rule for a deletion. A hidden piece whose
    /// neighbours are in its own leaf takes no walk down beyond its own lookup.
    pub(crate) fn around_pieces(&self, id: RawId, len: u64) -> R<Vec<(u64, u64)>> {
        let mut out = Vec::new();
        let end = id.seq.saturating_add(len);
        let mut cur = id;
        while cur.seq < end {
            let (l, leaf, before) = self.loc_at(cur)?;
            let r = leaf.runs.get(l.ri).ok_or(bug("run index"))?;
            let k = (r.len - l.off).min(end - cur.seq);
            if r.vis {
                for (_, _, _, start, bytes) in self.pieces_of(cur, k)? {
                    out.push((
                        self.scalar_start_before(start)?,
                        self.scalar_end_after(start + bytes)?,
                    ));
                }
            } else {
                let bs = leaf.byte_start(l.ri);
                let at = before + bs as u64;
                let lo = match leaf.text.get(..bs).and_then(|t| t.chars().next_back()) {
                    Some(c) => at - c.len_utf8() as u64,
                    None => self.scalar_start_before(at)?,
                };
                let hi = match leaf.text.get(bs..).and_then(|t| t.chars().next()) {
                    Some(c) => at + c.len_utf8() as u64,
                    None => self.scalar_end_after(at)?,
                };
                out.push((lo, hi));
            }
            cur = add(cur, k);
        }
        Ok(out)
    }

    /// The list-order key of an element (to sort elements by position).
    pub(crate) fn order_key(&self, id: RawId) -> R<OrderKey> {
        let l = self.loc(id)?;
        Ok((l.lab, l.ri, l.off))
    }

    /// The provenance root of element `id` (`None`: its own).
    pub(crate) fn prov_of(&self, id: RawId) -> Option<RawId> {
        self.ent_of(id)
            .and_then(|(k, e)| prov_at(e.prov, id.seq - k.seq))
    }

    /// Each of the runs a checkpoint holds (maximal, in list order), one at a time: no second copy
    /// of the list, whose size is what a cut's and a load's peak follows. Built on
    /// [`RootText::export_scan`]: its join rule, each joined run's text appended to the run's.
    pub(crate) fn export_each(&self, mut each: impl FnMut(ExportRun) -> R<()>) -> R<()> {
        let mut pending: Option<ExportRun> = None;
        self.export_scan(|s| {
            if let (true, Some(last)) = (s.joins, pending.as_mut()) {
                last.len += s.len;
                if let (Some(a), Some(b)) = (&mut last.text, s.text) {
                    a.push_str(b);
                }
                if s.col & COL != 0 {
                    last.col = COL | (last.col & COL_LEFT) | (s.col & COL_RIGHT);
                }
                return Ok(());
            }
            if let Some(done) = pending.replace(ExportRun {
                first: s.first,
                len: s.len,
                place: s.place,
                ro: s.ro,
                prov: s.prov,
                text: s.text.map(str::to_owned),
                col: s.col,
            }) {
                each(done)?;
            }
            Ok(())
        })?;
        pending.map_or(Ok(()), each)
    }

    pub(crate) fn export_scan<'a>(&'a self, mut each: impl FnMut(ScanRun<'a>) -> R<()>) -> R<()> {
        let mut last: Option<ScanSoFar> = None;
        for (_, leaf) in self.leaves.iter() {
            let mut bs = 0usize;
            for r in leaf.runs.iter() {
                let e = self.ids.get(r.id).ok_or(bug("run without its entry"))?;
                let text = if r.vis {
                    Some(
                        leaf.text
                            .get(bs..bs + r.bytes as usize)
                            .ok_or(bug("leaf text"))?,
                    )
                } else {
                    None
                };
                bs += r.bytes as usize;
                let joins = match last.as_mut() {
                    Some((first, len, prov, ro, col, live)) => {
                        let ids_go_on = first.agent == r.id.agent
                            && first.seq.checked_add(*len) == Some(r.id.seq);
                        let prov_goes_on = match (*prov, e.prov) {
                            (None, None) => true,
                            (Some(x), Some(y)) => {
                                x.agent == y.agent && x.seq.checked_add(*len) == Some(y.seq)
                            }
                            _ => false,
                        };
                        let rule = if e.col & COL != 0 {
                            *col & COL != 0 && *col & COL_RIGHT != 0
                        } else {
                            *col & COL == 0 && e.place.is_none() && e.ro == *ro
                        };
                        let j = ids_go_on && prov_goes_on && rule && *live == text.is_some();
                        if j {
                            *len += r.len;
                            if e.col & COL != 0 {
                                *col = COL | (*col & COL_LEFT) | (e.col & COL_RIGHT);
                            }
                        }
                        j
                    }
                    None => false,
                };
                if !joins {
                    last = Some((r.id, r.len, e.prov, e.ro, e.col, text.is_some()));
                }
                each(ScanRun {
                    first: r.id,
                    len: r.len,
                    place: e.place,
                    ro: e.ro,
                    prov: e.prov,
                    col: e.col,
                    text,
                    joins,
                })?;
            }
        }
        Ok(())
    }
}
