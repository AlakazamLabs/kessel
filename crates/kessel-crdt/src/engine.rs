//! The native document: [`Doc`] implements [`Engine`], [`ReadText`] and
//! [`ReadStructured`] for **text roots**, over the core pieces: the event graph
//! (`graph`), the strict decoder (the `codec` module), the store (`store`) and the text layer
//! (`rope`).
//!
//! **One door, one path.** A local edit becomes a codec body and is appended through the
//! store, whose admission is the graph's (the same checks as a relayed update); a remote
//! update goes `Untrusted` → `Codec::decode_update` → the graph's check → the text check →
//! a `Checked` token → `Engine::apply` (the multi-writer admission surface: feature
//! `unstable-multi-writer`). A loaded record goes through the same door and the same text
//! check. There is no trusted path.
//!
//! **Order.** The text layer is the reference model's Fugue tree (`rope`), with right siblings
//! ordered by their right origins, the later first, then by the lower ID; so FugueMax is exactly
//! the model's.
//!
//! **Atomicity.** Every check runs before anything changes; a local edit is made
//! on the text layer's copy-on-write state and rolled back if the store refuses its record.
//!
//! **Hunks.** `Change.applied` is computed from the elements the change itself
//! inserted and hid, at their positions in the text: never by diffing texts. Replaying the
//! hunks over the text before gives the text after; inserted and deleted runs carry their
//! element IDs and provenance roots.
//!
//! **Structured roots**. Movable-list and map roots
//! run on the same core (`lists`, `engine_struct`): their ops are structured segments of the same
//! runs, admitted
//! through the same door with the structured check, integrated in the same apply, and reported
//! in the same `Change.applied`.
//! Not yet: `fork` at an older version
//! for a document whose structured roots hold anything (`MPCE-E192`), purge of structured
//! values. The op log the encoders need (`encode_state`, `encode_diff`,
//! `encode_since`) is resident.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

use crate::codec::engine_internal::ckpt::GraphVersion;
use crate::codec::engine_internal::ckpt_stream::{
    CheckpointCursor, CheckpointHead, CursorEnd, Entry as StreamEntry, RunView,
};
use crate::codec::format::{RecordIndex, StoreHeader};
use crate::codec::id::{Lamport, Seq};
use crate::codec::{
    encode, Body, Checkpoint, CheckpointChange, CheckpointFloor, CheckpointFloorEntry,
    CheckpointPrefix, CheckpointRoot, CheckpointRun, ContentPiece, DecodeRefusal, EventRun,
    LeftOrigin, Placement, ProvPiece, Record, RecordBody, RightOrigin, RunMeta, Segment,
    Side as CSide, TextDelete, TextInsert,
};
#[cfg(feature = "unstable-multi-writer")]
use crate::codec::{Codec, Door};

use crate::admit::StoreNonce;
#[cfg(feature = "unstable-multi-writer")]
use crate::admit::{Admission, Checked};
use crate::api::{Config, Engine, History, ReadStructured, ReadText};
use crate::audit::AuditFinding;
use crate::bridge::{event_id, raw, run_payload};
use crate::change::{Applied, Change, ChangeId, Edit, EditOptions, Restores};
use crate::cmap::ChunkMap;
use crate::erase::{LoadFailure, LoadReport, PurgeSpan, Purged, Rewritten, SwitchPending};
use crate::graph::causal::{View, Walk};
use crate::graph::{valid_agent, ContentDigest, Graph, RawId, SettledDigests, COUNTER_MAX};
use crate::history::{
    BuiltCut, ChangeShape, Cut, CutAdopted, CutJob, CutStaged, RecordSource, Settled,
};
use crate::lists::{Ops, Structs};
use crate::meter::{AgentMeter, FastPathHits, LoadEstimate, Meter};
use crate::refusal::Refusal;
use crate::rope::{Forged, Hidden, Piece, RootText, Seg, Side, COL, COL_LEFT, COL_RIGHT};
use crate::schema::{CausalPast, OpOrigin, OpView, RootKind, Schema};
use crate::store::{self, OwnStore, Store};
use crate::structured::{
    ElemState, Existence, Facet, Key, LeftChain, ListApplied, MapApplied, Value,
};
use crate::text::{AppliedHunk, Assoc, Attribution, BlameRun, ElemRun, Hunk, Ranges, RelPos};
use crate::{
    AgentId, ApplyPos, Canonical, EventId, IdRun, Limits, Untrusted, Version, VersionVector,
};

// what only the multi-writer admission surface uses
#[cfg(feature = "unstable-multi-writer")]
use crate::bridge::{body_runs_for, BodyFrom};
#[cfg(feature = "unstable-multi-writer")]
use crate::graph::{DecodedUpdate, Plan};
#[cfg(feature = "unstable-multi-writer")]
use crate::rope::PlannedInsert;
#[cfg(feature = "unstable-multi-writer")]
use crate::{LimitsHint, VvPart};

/// Steps (b) and (c) of an archiving purge, the live half: the purged generation, its read-back,
/// catch-up and install (`HistoryArchive::stage_purge`).
#[cfg(feature = "unstable-history-archive")]
#[path = "engine_archive_finish.rs"]
pub(crate) mod archive_finish;
/// Step (a) of an archiving purge: `HistoryArchive::start_purge` and `start_rewrite_after`.
#[cfg(feature = "unstable-history-archive")]
#[path = "engine_archive_start.rs"]
pub(crate) mod archive_start;

#[path = "engine_causal_plan.rs"]
pub(crate) mod causal_plan;

/// `cut_state_digest` (every build: the Swap's Stage B, `CutJob::build`, is its product caller):
/// the Swap's read-back fingerprint of a document's state
/// (`engine_cut_digest.rs`).
#[path = "engine_cut_digest.rs"]
pub(crate) mod cut_digest;
/// The observable digest (test builds, and `fuzzing` for the twin fuzzers): what two replicas
/// holding one state agree on, whatever path each took to it.
#[cfg(fuzzing)]
#[path = "engine_observable.rs"]
pub(crate) mod observable;

/// Not a test build: never (`Doc::assert_live` always fires on a poisoned document).
#[inline(always)]
const fn in_path_form() -> bool {
    false
}

#[path = "engine_struct.rs"]
mod structs;

/// For the twin fuzzers only (their reload check; `cfg(fuzzing)`, which no normal build
/// has): `d`'s observable digest (`engine_observable.rs`), what two replicas holding one state
/// agree on whatever path each took to it.
#[cfg(fuzzing)]
pub fn observable_digest(d: &Doc) -> [u8; 32] {
    observable::path_digest(d)
}
/// The replica digest (test builds, and `fuzzing` with `unstable-multi-writer` for the fuzz rig):
/// what two replicas holding one state agree on whatever path each took to it (delivery order, S,
/// load, replay, state transfer). Its fuzz caller, the twins' reload check, needs the feature, and
/// the digest reads the version vector, which only the feature encodes.
#[cfg(all(fuzzing, feature = "unstable-multi-writer"))]
#[path = "engine_replica.rs"]
pub(crate) mod replica;

/// For the twin fuzzers only (`cfg(fuzzing)`, which no normal build sets): `d`'s whole-state
/// digest ([`Doc::state_digest`], every field of the engine state but the test-only ones), for
/// "a refused host call changes nothing". Compare it on one replica,
/// before and after; never across replicas (it reads the replica number and the store's counters).
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn state_digest(d: &Doc) -> [u8; 32] {
    d.state_digest()
}

/// For the fuzz rig only (`cfg(fuzzing)`, which no normal build sets): `d`'s replica digest
/// (`engine_replica.rs`), what two replicas holding one state agree on whatever path each took.
#[cfg(all(fuzzing, feature = "unstable-multi-writer"))]
#[doc(hidden)]
pub fn replica_digest(d: &Doc) -> [u8; 32] {
    replica::replica_digest(d)
}

/// For the fuzz rig only (`cfg(fuzzing)`): the names of the replica digest's sections `a` and
/// `b` differ in (names only: a crash report carries no document content).
#[cfg(all(fuzzing, feature = "unstable-multi-writer"))]
#[doc(hidden)]
pub fn replica_sections_differ(a: &Doc, b: &Doc) -> Vec<String> {
    replica::replica_sections_differ(a, b)
}

type R<T> = Result<T, Refusal>;

/// A cut's records as a record source (the live document's load of them): each read copies one
/// record.
struct CutRecords<'a>(&'a [Canonical]);

impl RecordSource for CutRecords<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn byte_len(&self) -> u64 {
        self.0.iter().map(|r| r.as_bytes().len() as u64).sum()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        let i = usize::try_from(at.0).ok()?;
        self.0.get(i).map(|r| r.as_bytes().to_vec())
    }

    /// The cut's records lent: the own load builds from record 1 with no
    /// copy of it beside the `Cut`'s.
    fn read_cow(&self, at: RecordIndex) -> Option<std::borrow::Cow<'_, [u8]>> {
        let i = usize::try_from(at.0).ok()?;
        self.0
            .get(i)
            .map(|r| std::borrow::Cow::Borrowed(r.as_bytes()))
    }
}

struct GenRecords<'a>(&'a [Canonical], &'a [Canonical]);

impl GenRecords<'_> {
    fn get(&self, at: RecordIndex) -> Option<&Canonical> {
        let i = usize::try_from(at.0).ok()?;
        match i.checked_sub(self.0.len()) {
            None => self.0.get(i),
            Some(j) => self.1.get(j),
        }
    }
}

impl RecordSource for GenRecords<'_> {
    fn len(&self) -> u64 {
        (self.0.len() + self.1.len()) as u64
    }

    fn byte_len(&self) -> u64 {
        self.0
            .iter()
            .chain(self.1)
            .map(|r| r.as_bytes().len() as u64)
            .sum()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty() && self.1.is_empty()
    }

    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        self.get(at).map(|r| r.as_bytes().to_vec())
    }

    fn read_cow(&self, at: RecordIndex) -> Option<std::borrow::Cow<'_, [u8]>> {
        self.get(at)
            .map(|r| std::borrow::Cow::Borrowed(r.as_bytes()))
    }
}

pub(crate) struct Retained {
    graph: crate::graph::Graph,
    texts: Texts,
    /// The Swap's: the structured roots it replaced (an idle adopt keeps the live ones: none).
    structs: Option<Structs>,
}

impl std::fmt::Debug for Retained {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Retained")
            .field("changes", &self.graph.changes)
            .field(
                "structured_roots",
                &self.structs.as_ref().map(|s| s.roots.len()),
            )
            .finish_non_exhaustive()
    }
}

/// A compacted working copy of a document and the work units its compaction spent
/// (`Doc::sr_compacted`).
type Scratch = (Doc, u64);

/// The causal plan the graph check's update-only limits built, kept for the
/// text and structured checks: `None` until they ran.
#[cfg(feature = "unstable-multi-writer")]
type PlanSlot = std::cell::RefCell<Option<Option<causal_plan::Plans>>>;

/// The append test's ceiling for a record of `record_len` bytes (`Doc::append_walk_test` and the
/// check's test of an empty record): the store's, [`store::record_walk_ceiling`], the one budget.
/// Under a test-only plant the size-only one
/// ([`store::load_walk_ceiling`]) instead, the store's own ceiling unchanged: the check refuses what
/// the store would take, which only the consistency test's own assert can catch.
#[cfg(feature = "unstable-multi-writer")]
fn append_test_ceiling(record_len: u64, d_hat: u64, m: u64) -> u64 {
    if false {
        return store::load_walk_ceiling(record_len);
    }
    store::record_walk_ceiling(record_len, d_hat, m)
}

fn bug(name: &'static str) -> Refusal {
    Refusal::Invariant { name }
}

fn add(id: RawId, k: u64) -> RawId {
    RawId::new(id.agent, id.seq.saturating_add(k))
}

/// An update's runs (in a causal order) as pending changes on the graph: every causal view of the
/// update, the door's (`check_struct`) and integration's, is built from this one list by
/// [`pending_view`], so a write's causal past counts the update's earlier runs at each (the graph
/// takes the runs only after the integration, which applies an update atomically).
fn pending_runs(runs: &[&EventRun]) -> Vec<crate::graph::DecodedRun> {
    runs.iter()
        .map(|r| crate::graph::DecodedRun {
            agent: r.agent.get(),
            start: r.seq.get(),
            len: r.len().unwrap_or(0),
            lamport: r.lamport.get(),
            parents: r.parents.iter().map(|p| raw(*p)).collect(),
            payload: None,
            inserts: false,
            provenance: false,
            purged: false,
            merge: false,
        })
        .collect()
}

/// The graph with `pending` (from [`pending_runs`]) on top: the one view of an update's causal past.
fn pending_view<'a>(g: &'a Graph, pending: &'a [crate::graph::DecodedRun]) -> View<'a> {
    let mut view = View::of(g);
    for d in pending {
        view.pending.insert((d.agent, d.start), d);
    }
    view
}

/// The most changes the causal-past check's walk visits for one reference before the update is
/// refused as over budget (E960). With S set and the base holding it, honest references are
/// settled by the cheap cases (own line, a parent on the element's agent, S, and
/// `graph::causal::Head`'s runs built at the head or on top of the graph, which a catch-up's
/// runs are, however many) without walking.
const CAUSAL_WALK_CAP: u64 = 4096;

/// What a causal-past query ([`Doc::ref_in_past`]) is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefQuery {
    /// A reference the update names (E199's): the update's plan may answer it.
    Named,
    /// A query the update doesn't name (a hook's key, the structured rules): never the plan;
    /// the capped walk (`MPCE-E960` past [`CAUSAL_WALK_CAP`]).
    Unnamed,
    /// Rule C's right-clause test at P.
    /// Never the plan; the walk is EXACT, so its answer is the same on every replica
    /// (an event the view can't name is a typed invariant, never a cost), and metered
    /// (`CountRulecWalk`, work_spent's walk pops). Multi-writer admission is unstable; see the
    /// unstable-multi-writer feature.
    RuleC,
}

pub(crate) const PLACE_WALK_FLOOR: u64 = 65_536;

// The product's split start fits by the floor alone:
// 64 x place_seg_bound <= PLACE_WALK_FLOOR (16,704 <= 65,536), so `split_for_placement`'s first
// piece of 64 segments is within its cap at any size. Not in the lib's test build: that build
// runs at the test cap terms (floor 4,096, segment bound 199: 64 x 199 = 12,736 > 4,096), where the
// relation doesn't hold, and that is what `split_start` covers (it starts at the floor's own
// count there). Every non-test build of the lib (check, clippy's plain lib target, the release
// rows) evaluates it.
const _: () = assert!(64 * crate::rope::place_seg_bound() <= PLACE_WALK_FLOOR);

/// Where `split_for_placement`'s search for a piece starts: the most segments the placement
/// cap's floor alone pays for (`place_walk_cap(0)`, the terms in force), at most 64 and at least 1.
/// At the product's terms it is 64, since
/// `64 x place_seg_bound <= PLACE_WALK_FLOOR` (16,704 <= 65,536; asserted at compile time).
pub(crate) fn split_start() -> usize {
    let by_floor = place_walk_cap(0) / crate::rope::place_seg_bound();
    usize::try_from(by_floor.clamp(1, 64)).unwrap_or(64)
}

/// "Held" for the door's P keys of one part, FRAME-ONLY:
/// outside this part, whatever this replica holds. A test-only plant counts
/// every parent held.
#[cfg(feature = "unstable-multi-writer")]
fn door_p_held(group: &[&EventRun]) -> impl Fn(RawId) -> bool {
    let span = |r: &&EventRun| {
        let s = r.seq.get();
        ((r.agent.get(), s), s.saturating_add(r.len().unwrap_or(0)))
    };
    let part: BTreeMap<(u64, u64), u64> = group.iter().map(span).collect();
    move |p: RawId| {
        false
            || !part
                .range(..=(p.agent, p.seq))
                .next_back()
                .is_some_and(|((a, _), e)| *a == p.agent && p.seq < *e)
    }
}

/// The premise that an applied body is, whole, the one its update decoded to (with its own
/// root table, `store::AsDecoded::if_unchanged`): every run new and none trimmed.
#[cfg(feature = "unstable-multi-writer")]
fn as_decoded_premise(trimmed: bool, new_runs: usize, update_runs: usize) -> bool {
    !trimmed && new_runs == update_runs
}

fn place_walk_cap(wire_bytes: u64) -> u64 {
    PLACE_WALK_FLOOR.saturating_add(wire_bytes.saturating_mul(16))
}

/// A request part's placement cap (`place_walk_cap` of its own bytes), with the test builds' cap
/// override as the frame's cap takes it.
#[cfg(feature = "unstable-multi-writer")]
fn part_walk_cap(bytes: u64) -> u64 {
    place_walk_cap(bytes)
}

/// A write point of a commit (see [`commit_fault`]): `Ok` in a shipped build; under the fault
/// hook, the armed point's `MPCE-E990`.
#[inline(always)]
pub(crate) fn commit_point() -> R<()> {
    Ok(())
}

// ---------------------------------------------------------------------------------------
// the text roots

#[derive(Clone, Debug, Default)]
struct Texts {
    names: Arc<Vec<String>>,
    kinds: Arc<Vec<RootKind>>,
    roots: Vec<RootText>,
}

/// The per-agent changes of one S advance: `(agent, old_mark, new_mark)`, ascending by agent, each
/// with `old_mark < new_mark` (seqs `0 .. mark` are in S; an agent new to S has `old_mark` 0). The
/// S step reads what moved from its own marks; this diff is the debug builds' cross-check
/// (and, in a release build, `unstable-verify-shortcuts`' check of the same step).
#[cfg(any(debug_assertions, feature = "unstable-verify-shortcuts"))]
pub(crate) fn stable_advance_of(
    before: &[(u64, u64)],
    after: &[(u64, u64)],
) -> Vec<(u64, u64, u64)> {
    after
        .iter()
        .filter_map(|&(a, new)| {
            let old = before
                .binary_search_by_key(&a, |x| x.0)
                .ok()
                .and_then(|i| before.get(i))
                .map_or(0, |x| x.1);
            (new > old).then_some((a, old, new))
        })
        .collect()
}

/// A load's replay frame moved by one S record's advance (`Doc::replay`: a load is floored at each
/// record's stamped frame S). Each
/// `(agent, old_mark, new_mark)` sets that agent's mark to `new_mark` in place (an agent new to S
/// inserted in order), and the frame's S record becomes `s`. O(advance · log agents), never a copy.
fn frame_advance(frame: &mut Vec<(u64, u64)>, at: &mut u64, s: u64, advanced: &[(u64, u64, u64)]) {
    for &(a, _, new) in advanced {
        match frame.binary_search_by_key(&a, |x| x.0) {
            Ok(i) => {
                if let Some(x) = frame.get_mut(i) {
                    x.1 = new;
                }
            }
            Err(i) => frame.insert(i, (a, new)),
        }
    }
    // `frame_in_s` binary-searches by agent: the frame stays sorted by agent, each agent once
    debug_assert!(
        frame.windows(2).all(|w| w[0].0 < w[1].0),
        "the load frame is not strictly ascending by agent after S record {s}: {frame:?}"
    );
    *at = s;
    // counted in test builds: one S record applied to the frame; elements, the agents it moved
    bench_count!(LoadFrameAdvances, advanced.len());
}

/// Whether `id` is in a replay frame's S: `seq < mark`, as [`Graph::in_stable`] reads the graph's.
fn frame_in_s(frame: &[(u64, u64)], id: RawId) -> bool {
    frame
        .binary_search_by_key(&id.agent, |x| x.0)
        .is_ok_and(|i| frame.get(i).is_some_and(|x| id.seq < x.1))
}

impl Texts {
    fn index(&self, root: &str) -> Option<usize> {
        self.names.binary_search_by(|n| n.as_str().cmp(root)).ok()
    }

    fn is_text(&self, i: usize) -> bool {
        self.kinds.get(i) == Some(&RootKind::Text)
    }

    fn get(&self, root: &str) -> R<&RootText> {
        let i = self.index(root).ok_or_else(|| Refusal::NoRoot {
            root: root.to_owned(),
        })?;
        if !self.is_text(i) {
            return Err(Refusal::WrongKind {
                root: root.to_owned(),
            });
        }
        self.roots.get(i).ok_or_else(|| Refusal::NoRoot {
            root: root.to_owned(),
        })
    }

    fn name(&self, i: usize) -> R<&str> {
        self.names
            .get(i)
            .map(String::as_str)
            .ok_or(bug("root index"))
    }
}

// the hook's body (its call sites: live `set_stable`, and per S record at a load's replay)
impl Texts {
    /// The text layer's hook after S advanced (live: `Engine::set_stable`; at load: per record,
    /// once the replay has set the record's S): `advanced` is [`stable_advance_of`]'s list, each
    /// entry `(agent, old mark, new mark)`, ascending by agent, old < new (seqs below a mark are
    /// in S). The call sites are the store's; in the body every text root's
    /// in-S summaries follow ([`RootText::stable_advanced`]); the work is metered on each root
    /// (`s_work`). Its walk counts against the load budget at a load's call site.
    fn on_stable_advanced(&mut self, advanced: &[(u64, u64, u64)]) {
        for rt in &mut self.roots {
            let r = rt.stable_advanced(advanced);
            debug_assert!(r.is_ok(), "the in-S summaries: {r:?}");
        }
    }
}

// ---------------------------------------------------------------------------------------
// reads (shared by the document and its snapshots)

struct Reads<'a> {
    schema: &'a Schema,
    texts: &'a Texts,
    structs: &'a Structs,
    graph: &'a Graph,
}

fn check_offset(rt: &RootText, at: usize) -> R<u64> {
    let at64 = at as u64;
    if !rt.is_boundary(at64) {
        return Err(Refusal::BadOffset { offset: at });
    }
    Ok(at64)
}

fn check_range(rt: &RootText, range: &Range<usize>) -> R<(u64, u64)> {
    let a = check_offset(rt, range.start)?;
    let b = check_offset(rt, range.end)?;
    if a > b {
        return Err(Refusal::BadHunks);
    }
    Ok((a, b))
}

/// `ReadText::text_slice` on one root: both ends checked ([`check_range`]), then the bytes
/// between ([`RootText::slice`]).
fn text_slice_of(rt: &RootText, range: &Range<usize>) -> R<String> {
    let (a, b) = check_range(rt, range)?;
    rt.slice(a, b)
}

fn eid(id: RawId) -> R<EventId> {
    event_id(id)
}

/// Merge consecutive ID runs.
fn push_run(out: &mut Vec<IdRun>, id: EventId, len: u64) {
    if let Some(last) = out.last_mut() {
        if last.start.agent == id.agent && last.start.seq.checked_add(last.len) == Some(id.seq) {
            last.len += len;
            return;
        }
    }
    out.push(IdRun { start: id, len });
}

/// Whether elements `id ..` with provenance root `prov` go on `last` (the same run).
fn elem_run_goes_on(last: &ElemRun, id: EventId, prov: Option<EventId>) -> bool {
    let ids_go_on = last.run.start.agent == id.agent
        && last.run.start.seq.checked_add(last.run.len) == Some(id.seq);
    let prov_goes_on = match (last.restores_root, prov) {
        (None, None) => true,
        (Some(a), Some(b)) => a.agent == b.agent && a.seq.checked_add(last.run.len) == Some(b.seq),
        _ => false,
    };
    ids_go_on && prov_goes_on
}

fn push_elem_run(out: &mut Vec<ElemRun>, id: EventId, len: u64, prov: Option<EventId>) {
    if let Some(last) = out.last_mut() {
        if elem_run_goes_on(last, id, prov) {
            last.run.len += len;
            return;
        }
    }
    out.push(ElemRun {
        run: IdRun { start: id, len },
        restores_root: prov,
    });
}

fn prov_id(p: Option<RawId>) -> R<Option<EventId>> {
    p.map(eid).transpose()
}

impl Reads<'_> {
    fn version(&self) -> Version {
        self.graph.version().unwrap_or_default()
    }

    fn stable(&self) -> Version {
        let ids: Vec<EventId> = self
            .graph
            .stable_frontier()
            .into_iter()
            .filter_map(|r| eid(r).ok())
            .collect();
        Version::from_sorted(ids).unwrap_or_default()
    }

    fn rel_pos(&self, root: &str, at: usize, assoc: Assoc) -> R<RelPos> {
        let rt = self.texts.get(root)?;
        let at = check_offset(rt, at)?;
        let elem = match assoc {
            Assoc::After => rt.live_at(at)?,
            Assoc::Before => rt.live_before(at)?,
        };
        Ok(RelPos {
            elem: elem.map(eid).transpose()?,
            assoc,
        })
    }

    fn resolve(&self, root: &str, pos: &RelPos) -> R<Option<usize>> {
        let rt = self.texts.get(root)?;
        match pos.elem {
            None => Ok(Some(match pos.assoc {
                Assoc::Before => 0,
                Assoc::After => rt.len_bytes() as usize,
            })),
            Some(e) => Ok(rt
                .resolve(raw(e), pos.assoc == Assoc::Before)?
                .map(|x| x as usize)),
        }
    }

    fn span_ids(&self, root: &str, range: Range<usize>) -> R<Vec<IdRun>> {
        let rt = self.texts.get(root)?;
        let (a, b) = check_range(rt, &range)?;
        let mut out = Vec::new();
        if a == b {
            return Ok(out);
        }
        let first = rt
            .live_at(a)?
            .ok_or(bug("a live element at a span's start"))?;
        let last = rt
            .live_before(b)?
            .ok_or(bug("a live element at a span's end"))?;
        for (id, len) in rt.elems_between(first, last)? {
            push_run(&mut out, eid(id)?, len);
        }
        Ok(out)
    }

    fn blame_in(&self, root: &str, range: Range<usize>) -> R<Vec<BlameRun>> {
        let rt = self.texts.get(root)?;
        let (a, b) = check_range(rt, &range)?;
        let mut out: Vec<BlameRun> = Vec::new();
        let mut last_len = 0u64;
        for p in rt.live_pieces(a, b)? {
            let id = eid(p.id)?;
            let prov = prov_id(p.prov)?;
            if let Some(l) = out.last_mut() {
                let ids_go_on = l.inserted.agent == id.agent
                    && l.inserted.seq.checked_add(last_len) == Some(id.seq);
                let prov_goes_on = match (l.restores_root, prov) {
                    (None, None) => true,
                    (Some(x), Some(y)) => {
                        x.agent == y.agent && x.seq.checked_add(last_len) == Some(y.seq)
                    }
                    _ => false,
                };
                if ids_go_on && prov_goes_on {
                    l.bytes += p.bytes as usize;
                    last_len += p.len;
                    continue;
                }
            }
            out.push(BlameRun {
                bytes: p.bytes as usize,
                inserted: id,
                restores_root: prov,
            });
            last_len = p.len;
        }
        Ok(out)
    }

    fn inserted_by(
        &self,
        root: &str,
        range: Range<usize>,
        change: &ChangeId,
        by: Attribution,
    ) -> R<Ranges> {
        let rt = self.texts.get(root)?;
        let (a, b) = check_range(rt, &range)?;
        let (ca, cs, cl) = (
            change.run.start.agent.get(),
            change.run.start.seq.get(),
            change.run.len,
        );
        let mut out: Ranges = Vec::new();
        for p in rt.live_pieces(a, b)? {
            // the attributed ID of scalar k of the piece is base + k
            let base = match by {
                Attribution::Element => p.id,
                Attribution::Root => p.prov.unwrap_or(p.id),
            };
            if base.agent != ca {
                continue;
            }
            let lo = cs.max(base.seq);
            let hi = cs.saturating_add(cl).min(base.seq.saturating_add(p.len));
            if lo >= hi {
                continue;
            }
            let (k0, k1) = (lo - base.seq, hi - base.seq);
            let text = rt.slice(p.start, p.start + p.bytes)?;
            let b0 = text
                .char_indices()
                .nth(k0 as usize)
                .map_or(text.len(), |(i, _)| i);
            let b1 = text
                .char_indices()
                .nth(k1 as usize)
                .map_or(text.len(), |(i, _)| i);
            let r = (p.start as usize + b0)..(p.start as usize + b1);
            match out.last_mut() {
                Some(l) if l.end == r.start => l.end = r.end,
                _ => out.push(r),
            }
        }
        Ok(out)
    }
}

/// Test-only bug: `version()` reads the store's frontier. Outside the macro below, so its body
/// holds no cfg.
pub(crate) const PLANTED_POISONED_VERSION_READS_STORE: bool = false;

/// The read traits, implemented alike for [`Doc`] and its views.
macro_rules! read_impls {
    ($t:ty) => {
        impl crate::sealed::Sealed for $t {}

        impl ReadText for $t {
            fn schema(&self) -> &Schema {
                self.assert_live("schema");
                self.reads().schema
            }
            fn version(&self) -> Version {
                self.assert_live("version");
                // a poisoned document names the version before the failed call, the one a
                // reload of the host's records reaches
                let planted = crate::engine::PLANTED_POISONED_VERSION_READS_STORE;
                if let Some(u) = self.pre_fault().filter(|_| !planted) {
                    let before = u.frontier_before(&self.reads().graph.frontier);
                    return crate::bridge::version_of(&before).unwrap_or_default();
                }
                self.reads().version()
            }
            fn version_vector(&self) -> VersionVector {
                self.assert_live("version_vector");
                let g = self.reads().graph;
                if let Some(u) = self.pre_fault() {
                    let before = u.vector_before(g.version_vector());
                    return crate::bridge::vector_of(before).unwrap_or_default();
                }
                g.version_vector_public().unwrap_or_default()
            }
            fn applied_through(&self) -> ApplyPos {
                self.assert_live("applied_through");
                if let Some(u) = self.pre_fault() {
                    return u.applied_before();
                }
                self.reads().graph.applied_through()
            }
            fn stable(&self) -> Version {
                self.assert_live("stable");
                self.reads().stable()
            }
            fn next_seq(&self, agent: AgentId) -> Seq {
                self.assert_live("next_seq");
                let post = self.reads().graph.next_seq_of(agent);
                match self.pre_fault() {
                    Some(u) => Seq::new(u.next_seq_before(agent.get(), post.get())),
                    None => post,
                }
            }
            fn text(&self, root: &str) -> Result<String, Refusal> {
                self.read_gate()?;
                Ok(self.reads().texts.get(root)?.text())
            }
            fn text_len(&self, root: &str) -> Result<usize, Refusal> {
                self.read_gate()?;
                Ok(self.reads().texts.get(root)?.len_bytes() as usize)
            }
            fn text_slice(&self, root: &str, range: Range<usize>) -> Result<String, Refusal> {
                self.read_gate()?;
                let rt = self.reads().texts.get(root)?;
                text_slice_of(rt, &range)
            }
            fn rel_pos(&self, root: &str, at: usize, assoc: Assoc) -> Result<RelPos, Refusal> {
                self.read_gate()?;
                self.reads().rel_pos(root, at, assoc)
            }
            fn resolve(&self, root: &str, pos: &RelPos) -> Result<Option<usize>, Refusal> {
                self.read_gate()?;
                self.reads().resolve(root, pos)
            }
            fn elem_at(&self, root: &str, at: usize) -> Result<Option<EventId>, Refusal> {
                self.read_gate()?;
                let rt = self.reads().texts.get(root)?;
                let at = check_offset(rt, at)?;
                rt.live_at(at)?.map(eid).transpose()
            }
            fn offset_of(&self, root: &str, elem: EventId) -> Result<Option<usize>, Refusal> {
                self.read_gate()?;
                Ok(self
                    .reads()
                    .texts
                    .get(root)?
                    .offset_of(raw(elem))?
                    .map(|x| x as usize))
            }
            fn span_ids(&self, root: &str, range: Range<usize>) -> Result<Vec<IdRun>, Refusal> {
                self.read_gate()?;
                self.reads().span_ids(root, range)
            }
            fn blame_runs(&self, root: &str) -> Result<Vec<BlameRun>, Refusal> {
                self.read_gate()?;
                let n = self.reads().texts.get(root)?.len_bytes() as usize;
                self.reads().blame_in(root, 0..n)
            }
            fn blame_runs_in(
                &self,
                root: &str,
                range: Range<usize>,
            ) -> Result<Vec<BlameRun>, Refusal> {
                self.read_gate()?;
                self.reads().blame_in(root, range)
            }
            fn inserted_by(
                &self,
                root: &str,
                range: Range<usize>,
                change: &ChangeId,
                by: Attribution,
            ) -> Result<Ranges, Refusal> {
                self.read_gate()?;
                self.reads().inserted_by(root, range, change, by)
            }
            fn happened_before(&self, a: EventId, b: EventId) -> Result<bool, Refusal> {
                self.read_gate()?;
                self.reads().graph.happened_before(a, b)
            }
            fn in_past(&self, e: EventId, of: &Version) -> Result<bool, Refusal> {
                self.read_gate()?;
                self.reads().graph.in_past(e, of)
            }
        }

        impl ReadStructured for $t {
            fn list(&self, root: &str) -> Result<Vec<(Key, Value)>, Refusal> {
                self.read_gate()?;
                self.reads().s_list(root)
            }
            fn elem(&self, root: &str, key: &Key) -> Result<ElemState, Refusal> {
                self.read_gate()?;
                self.reads().s_elem(root, key)
            }
            fn elem_id(&self, root: &str, key: &Key) -> Result<Option<EventId>, Refusal> {
                self.read_gate()?;
                self.reads().s_elem_id(root, key)
            }
            fn elem_value(&self, root: &str, key: &Key) -> Result<Option<Value>, Refusal> {
                self.read_gate()?;
                self.reads().s_elem_value(root, key)
            }
            fn hidden(&self, root: &str) -> Result<Vec<(Key, Value)>, Refusal> {
                self.read_gate()?;
                self.reads().s_hidden(root)
            }
            fn places(&self, root: &str) -> Result<Vec<Key>, Refusal> {
                self.read_gate()?;
                self.reads().s_places(root)
            }
            fn left_chain(&self, root: &str, key: &Key) -> Result<LeftChain, Refusal> {
                self.read_gate()?;
                self.reads().s_left_chain(root, key)
            }
            fn map(&self, root: &str) -> Result<Vec<(String, Value)>, Refusal> {
                self.read_gate()?;
                self.reads().s_map(root)
            }
            fn shadowed(&self, root: &str) -> Result<Vec<(Key, EventId)>, Refusal> {
                self.read_gate()?;
                self.reads().s_shadowed(root)
            }
            fn map_get(&self, root: &str, key: &str) -> Result<Option<Value>, Refusal> {
                self.read_gate()?;
                self.reads().s_map_get(root, key)
            }
            fn map_roots(&self, root: &str) -> Result<Vec<(String, EventId)>, Refusal> {
                self.read_gate()?;
                self.reads().s_map_roots(root)
            }
            fn nested_map(
                &self,
                root: &str,
                key: &str,
            ) -> Result<Option<Vec<(String, Value)>>, Refusal> {
                self.read_gate()?;
                self.reads().s_nested_map(root, key)
            }
            fn winner(
                &self,
                root: &str,
                key: &str,
                facet: Facet,
            ) -> Result<Option<EventId>, Refusal> {
                self.read_gate()?;
                self.reads().s_winner(root, key, facet, false)
            }
            fn winner_resolved(
                &self,
                root: &str,
                key: &str,
                facet: Facet,
            ) -> Result<Option<EventId>, Refusal> {
                self.read_gate()?;
                self.reads().s_winner(root, key, facet, true)
            }
            fn covering_undels(&self, root: &str, key: &Key) -> Result<Vec<EventId>, Refusal> {
                self.read_gate()?;
                self.reads().s_covering_undels(root, key)
            }
            fn deletes_of(&self, root: &str, key: &Key) -> Result<Vec<EventId>, Refusal> {
                self.read_gate()?;
                self.reads().s_deletes_of(root, key)
            }
        }
    };
}

// ---------------------------------------------------------------------------------------
// the document

/// A native document. See the module docs.
pub struct Doc {
    schema: Schema,
    config: Config,
    texts: Texts,
    /// The structured roots: list and map state, by root index.
    structs: Structs,
    store: Store,
    /// Every change's ops in wire form (no provenance, no host metadata), by its first ID;
    /// root indices are into `texts.names`. What the encoders send (resident; see the module
    /// docs). Purged content is erased here too. Its ops' heap is kept exact as it
    /// changes ([`OpLog`]), so `Engine::meter` reads it in O(1).
    ops: OpLog,
    resident: bool,
    /// One clone per live snapshot (`Meter::snapshots`, the purge rule E964).
    live: Arc<()>,
    /// One clone per holder through a fork (the purge rule E964's `forks`): each live fork of
    /// this document not yet detached (`Engine::into_independent`), and each snapshot or fork
    /// taken from such a fork before it was detached, at any depth. A `twin()` alone takes none
    /// (`prepare_cut`'s job, a Swap's scratch copy).
    fork_holders: Arc<()>,
    /// The `fork_holders` this fork holds: its parent's, then each one the parent held, until
    /// `Engine::into_independent` clears them. Empty on a document that is no attached fork.
    parent_holds: Vec<Arc<()>>,
    /// The list placement walk of the update being applied (its steps and cap; see
    /// `lists::PlaceWalk`): reset by `apply`, uncapped elsewhere.
    list_walk: crate::lists::PlaceWalk,
    /// The document's refusals on compacted history at the door, by kind, and W's
    /// (`Meter::refused_below_stable_*`, `Meter::refused_compacted_client`, `Meter::refused_by_walk_guard`). Counters, not state: on the
    /// document beside its meter, outside the store and graph, so no state digest
    /// (`Doc::state_digest`, `Doc::state_digest_of_state`) and no twin comparison reads them.
    refusals: crate::graph::CompactedRefusals,
    /// Set when a commit failed after the store's append (`Doc::committed`, MPCE-E990): the state in
    /// memory is part-written, so every call but drop refuses E990 from then on, reads included
    /// ([`Doc::alive`]).
    poisoned: Option<&'static str>,
    /// The purge window (`MPCE-E584`): the id of the store switch the host still owes (a purge's, a
    /// non-empty rewrite's or an adopted cut's new generation) until `Engine::generation_switched`
    /// releases it. Not state: no digest, twin or meter reads it.
    switch: Option<u64>,
    /// The purge-start counter (feature `unstable-history-archive`): one more at every archive
    /// purge's Step (a) (`HistoryArchive::start_purge`, `HistoryArchive::start_rewrite_after`),
    /// shared for good with every copy that shares this document's store: its twins and its forks
    /// at its version (`Arc::clone`), attached or detached (`Engine::into_independent` keeps it).
    /// A cut placed through one sees a purge started on another: they are one store and one
    /// archive to a host that goes on with a detached copy. A fresh one at a new document, a load
    /// and a fork at an earlier version (a store of its own). `PlacedCut::append_piece` holds it
    /// against the value `SealedCut::place` read (`MPCE-E1081`). Not state: no digest, twin or
    /// store reads it.
    #[cfg(feature = "unstable-history-archive")]
    purge_gen: Arc<std::sync::atomic::AtomicU64>,
}

// A host shares a document across threads (a session lock, snapshot jobs off it):
// `Doc` and `Snapshot` are `Send + Sync`, checked at compile time.
// Nothing in the engine uses `Rc`, `Cell` or `RefCell`; shared parts are `Arc`, and the schema
// hook is `SchemaHook: Send + Sync`.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Doc>();
    send_sync::<Snapshot>();
    #[cfg(feature = "unstable-multi-writer")]
    send_sync::<CheckedUpdate>();
    send_sync::<Cut>();
};

impl std::fmt::Debug for Doc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Doc")
            .field("roots", &self.texts.names)
            .field("applied", &self.store.graph.applied)
            .finish_non_exhaustive()
    }
}

/// A frozen read view of a [`Doc`]. Cheap to clone; never revoked.
#[derive(Clone)]
pub struct Snapshot {
    inner: Arc<SnapState>,
}

struct SnapState {
    schema: Schema,
    texts: Texts,
    structs: Structs,
    graph: Graph,
    _live: Arc<()>,
    /// The document's own `parent_holds`: a snapshot of an attached fork holds its ancestors too
    /// (E964), and keeps holding them after the fork is dropped or detached.
    _parent_holds: Vec<Arc<()>>,
}

impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snapshot")
            .field("roots", &self.inner.texts.names)
            .finish_non_exhaustive()
    }
}

impl Snapshot {
    /// A snapshot's reads are never refused for poison: it holds the state from before any commit
    /// that failed.
    #[allow(clippy::unnecessary_wraps)]
    fn read_gate(&self) -> Result<(), Refusal> {
        Ok(())
    }

    /// A snapshot is never poisoned (see `Doc::assert_live`).
    #[inline(always)]
    fn assert_live(&self, _accessor: &'static str) {}

    /// A snapshot is never poisoned (see `Doc::pre_fault`).
    #[inline(always)]
    fn pre_fault(&self) -> Option<&crate::graph::undo::FrontierUndo> {
        None
    }

    fn reads(&self) -> Reads<'_> {
        Reads {
            schema: &self.inner.schema,
            texts: &self.inner.texts,
            structs: &self.inner.structs,
            graph: &self.inner.graph,
        }
    }
}

impl Doc {
    /// Every call but drop refuses MPCE-E990 once a commit failed after the store's append (see
    /// `Doc::is_poisoned`).
    fn alive(&self) -> R<()> {
        match self.poisoned {
            Some(name) => Err(Refusal::Invariant { name }),
            None => Ok(()),
        }
    }

    fn read_gate(&self) -> R<()> {
        self.alive()
    }

    /// `MPCE-E584` while a purge's or an adopted cut's new store isn't switched in yet (the purge
    /// window): the head-changing calls ask it after the checks that stay true after the switch,
    /// before anything is taken. A test-only plant turns this check off.
    fn switch_held(&self) -> R<()> {
        if self.switch.is_some() && !false {
            return Err(Refusal::PurgeSwitchPending);
        }
        Ok(())
    }

    /// A new purge window: its token, the host's to release with `Engine::generation_switched`.
    fn open_switch(&mut self) -> SwitchPending {
        let switch = SwitchPending::open();
        self.switch = Some(switch.id());
        switch
    }

    /// The new generation a purge's or a relayed purge's rewrite makes of `old`: each of
    /// `old`'s records read back through the door, or its rewrite; then the records of `changes` (a purge's own, from
    /// `old.len()` on); then the rewrites past that (the marker(s)), in index order; then their S record.
    /// No seal or index entry of a copied record changes
    /// for the new generation: a purge rewrites in place what it must (its rewrite list).
    fn generation_of(
        &self,
        old: &dyn RecordSource,
        old_len: u64,
        rewrite: &[(RecordIndex, Canonical)],
        changes: &[Change],
    ) -> R<Vec<Canonical>> {
        self.alive()?;
        let n = old.len();
        // before any copy, `old` must be G, as long as the store this document took the purge's
        // record (or the rewrite's first marker) against: a shorter one lacks G's record at its
        // end (a missing record), a longer one holds a record at G's end that this document
        // didn't take as G's
        if n < old_len {
            return Err(Refusal::StoreCorrupt {
                record: RecordIndex(n),
            });
        }
        if n > old_len {
            return Err(Refusal::LoadCheck {
                record: RecordIndex(old_len),
            });
        }
        let by_index: BTreeMap<u64, &Canonical> = rewrite.iter().map(|(i, c)| (i.0, c)).collect();
        let mut out = Vec::new();
        for j in 0..n {
            if let Some(c) = by_index.get(&j) {
                out.push((*c).clone());
                continue;
            }
            let (rec, entry) = self.store.read_entry(old, j as usize)?;
            let again = encode::record(&rec, &self.config.limits)
                .map_err(|_| bug("a record read back re-encodes"))?;
            if again.as_bytes() != entry.as_slice() {
                return Err(bug("a copied record re-encodes to the bytes read"));
            }
            out.push(again);
        }
        out.extend(changes.iter().filter_map(|c| c.record.clone()));
        for (&i, c) in by_index.range(n..) {
            if i != out.len() as u64 {
                return Err(bug("a rewrite past the new generation's end"));
            }
            out.push((*c).clone());
        }
        out.extend(changes.iter().filter_map(|c| c.stable_record.clone()));
        Ok(out)
    }

    /// An infallible accessor on a poisoned document: the host reads nothing after MPCE-E990 (it
    /// drops the document and reloads it), so debug builds fail loudly, naming the accessor (a caller
    /// bug, not hostile input: no cost in a release build, where the history reads name the state
    /// before the failed call; `Doc::pre_fault`).
    /// In test builds only, it doesn't fire while the path digest reads (`observable::InPathForm`).
    #[inline(always)]
    fn assert_live(&self, accessor: &'static str) {
        debug_assert!(self.poisoned.is_none() || in_path_form(), "{accessor} read on a poisoned document: read nothing after MPCE-E990; drop the document and reload it");
        let _ = accessor;
    }

    /// On a poisoned document, the undo log of the
    /// append whose commit failed, from which the history reads name the state before the call;
    /// `None` on a live one (one test of the flag).
    #[inline(always)]
    fn pre_fault(&self) -> Option<&crate::graph::undo::FrontierUndo> {
        match self.poisoned {
            Some(_) => Some(&self.store.undo),
            None => None,
        }
    }

    fn reads(&self) -> Reads<'_> {
        Reads {
            schema: &self.schema,
            texts: &self.texts,
            structs: &self.structs,
            graph: &self.store.graph,
        }
    }

    fn live_snapshots(&self) -> u32 {
        u32::try_from(Arc::strong_count(&self.live).saturating_sub(1)).unwrap_or(u32::MAX)
    }

    /// The holders through forks (E964's `forks`; `Doc::fork_holders`). Never part of the
    /// snapshot cap or `Meter::snapshots`, which read `Doc::live_snapshots` alone.
    fn attached_forks(&self) -> u32 {
        // planted (tests only, never shipped): the fork half of E964 is not counted, so a purge
        // runs beside an attached fork, as before forks held
        if false {
            return 0;
        }
        u32::try_from(Arc::strong_count(&self.fork_holders).saturating_sub(1)).unwrap_or(u32::MAX)
    }

    /// The purge rule `MPCE-E964`: refused while a read snapshot of this document or a holder
    /// through an attached fork is live. Nothing is changed.
    fn holders_released(&self) -> R<()> {
        let (live, forks) = (self.live_snapshots(), self.attached_forks());
        if live.saturating_add(forks) > 0 {
            return Err(Refusal::SnapshotsLive { live, forks });
        }
        Ok(())
    }

    /// A new fork of `parent` (`Engine::fork`, both paths): it holds `parent` and every ancestor
    /// `parent` still holds (E964) until it is dropped or detached.
    fn held_by(mut self, parent: &Doc) -> Doc {
        self.parent_holds = parent
            .parent_holds
            .iter()
            .cloned()
            .chain(std::iter::once(parent.fork_holders.clone()))
            .collect();
        self
    }
}

read_impls!(Doc);
read_impls!(Snapshot);

macro_rules! planted {
    ($doc:expr, $m:ident) => {
        false
    };
}

macro_rules! planted_s {
    ($doc:expr, $m:ident) => {
        false
    };
}
use planted_s;

#[cfg(feature = "unstable-verify-shortcuts")]
macro_rules! verify_skipped {
    ($doc:expr, $m:ident) => {
        false
    };
}

#[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
macro_rules! verify_ran {
    ($n:expr) => {};
}

/// Validate a schema: names 1–64 bytes, unique, no NUL or `/`; text, movable-list and map
/// roots. The names sorted by bytes (the codec's table order), with their kinds.
fn text_roots(schema: &Schema) -> R<(Vec<String>, Vec<RootKind>)> {
    let mut roots: Vec<(String, RootKind)> = Vec::new();
    for r in &schema.roots {
        let n = &r.name;
        let kind_ok = matches!(
            r.kind,
            RootKind::Text | RootKind::MovableList | RootKind::Map
        );
        if n.is_empty() || n.len() > 64 || n.contains('\0') || n.contains('/') || !kind_ok {
            return Err(Refusal::BadSchema);
        }
        roots.push((n.clone(), r.kind));
    }
    roots.sort_by(|a, b| a.0.cmp(&b.0));
    if roots.windows(2).any(|w| matches!(w, [a, b] if a.0 == b.0)) {
        return Err(Refusal::BadSchema);
    }
    Ok(roots.into_iter().unzip())
}

// ---------------------------------------------------------------------------------------
// canonical segments

/// Merge provenance pieces (`[]` = all own) of two adjacent inserts of lengths `la`, `lb`.
fn merge_prov(a: &[ProvPiece], la: u64, b: &[ProvPiece], lb: u64) -> Vec<ProvPiece> {
    if a.is_empty() && b.is_empty() {
        return Vec::new();
    }
    let own = |l| vec![ProvPiece::new(None, l)];
    let mut out: Vec<ProvPiece> = Vec::new();
    let a = if a.is_empty() { own(la) } else { a.to_vec() };
    let b = if b.is_empty() { own(lb) } else { b.to_vec() };
    for p in a.into_iter().chain(b) {
        if let Some(l) = out.last_mut() {
            let goes_on = match (l.root, p.root) {
                (None, None) => true,
                (Some(x), Some(y)) => x.agent == y.agent && x.seq.checked_add(l.len) == Some(y.seq),
                _ => false,
            };
            if goes_on {
                l.len += p.len;
                continue;
            }
        }
        out.push(p);
    }
    if matches!(out.as_slice(), [ProvPiece { root: None, .. }]) {
        out.clear();
    }
    out
}

fn push_piece(out: &mut Vec<ContentPiece>, p: ContentPiece) {
    match (out.last_mut(), p) {
        (Some(ContentPiece::Text(a)), ContentPiece::Text(b)) => a.push_str(&b),
        (Some(ContentPiece::Purged(a)), ContentPiece::Purged(b)) => *a += b,
        (_, p) => out.push(p),
    }
}

/// Append segment `s` (taking seqs from `seq`) to a run's segments, merging it into the
/// previous one where canonical form requires (the codec's merge rule).
fn push_seg(segs: &mut Vec<(u64, Segment)>, agent: AgentId, seq: u64, s: Segment) {
    if let Some((first, last)) = segs.last_mut() {
        match (&mut *last, &s) {
            (Segment::TextInsert(x), Segment::TextInsert(y)) => {
                let end = first.saturating_add(x.len).saturating_sub(1);
                if x.root == y.root
                    && y.side == CSide::Right
                    && y.right == x.right
                    && y.left
                        == LeftOrigin::Elem(EventId {
                            agent,
                            seq: Seq::new(end),
                        })
                {
                    x.provenance = merge_prov(&x.provenance, x.len, &y.provenance, y.len);
                    x.len += y.len;
                    for p in y.content.clone() {
                        push_piece(&mut x.content, p);
                    }
                    return;
                }
            }
            (Segment::TextDelete(x), Segment::TextDelete(y))
                if x.root == y.root
                    && x.target.start.agent == y.target.start.agent
                    && x.target.start.seq.checked_add(x.target.len) == Some(y.target.start.seq) =>
            {
                x.target.len += y.target.len;
                return;
            }
            _ => {}
        }
    }
    segs.push((seq, s));
}

/// The text insert `x` an edit made (its first scalar at `seq`), cut into consecutive inserts of at
/// most `cap` scalars, each with its first seq. Each part after the first is placed as typing on
/// places it ([`TextInsert::placement_at`]): right of the element before it, with the same right
/// origin. Content and provenance are cut at the same scalar, never inside one.
fn cut_insert(agent: AgentId, seq: u64, x: TextInsert, cap: u64) -> R<Vec<(u64, Segment)>> {
    let [ContentPiece::Text(text)] = x.content.as_slice() else {
        return Err(bug("an edit's insert is one text piece"));
    };
    let first = EventId {
        agent,
        seq: Seq::new(seq),
    };
    let own = x.provenance.is_empty();
    // the provenance still to give out, the next piece last
    let mut prov: Vec<ProvPiece> = x.provenance.iter().rev().copied().collect();
    let mut rest = text.as_str();
    let mut out = Vec::new();
    let mut at = 0u64;
    while at < x.len {
        let n = (x.len - at).min(cap);
        let end = usize::try_from(n)
            .ok()
            .and_then(|n| rest.char_indices().nth(n))
            .map_or(rest.len(), |(i, _)| i);
        let (head, tail) = rest.split_at(end);
        rest = tail;
        let mut provenance = Vec::new();
        let mut need = if own { 0 } else { n };
        while need > 0 {
            let p = prov.pop().ok_or(bug("provenance covers its insert"))?;
            let k = p.len.min(need);
            provenance.push(ProvPiece::new(p.root, k));
            if k < p.len {
                let root = match p.root {
                    Some(r) => Some(EventId {
                        agent: r.agent,
                        seq: r.seq.checked_add(k).ok_or(Refusal::CounterOverflow)?,
                    }),
                    None => None,
                };
                prov.push(ProvPiece::new(root, p.len - k));
            }
            need -= k;
        }
        // a part that restores nothing says so as any insert does: no provenance
        if provenance.iter().all(|p| p.root.is_none()) {
            provenance.clear();
        }
        let (left, right, side) = x.placement_at(first, at).ok_or(Refusal::CounterOverflow)?;
        out.push((
            seq.saturating_add(at),
            Segment::TextInsert(TextInsert::new(
                x.root,
                n,
                left,
                right,
                side,
                provenance,
                vec![ContentPiece::Text(head.to_owned())],
            )),
        ));
        at += n;
    }
    Ok(out)
}

/// A body of `runs` (segment roots are indices into `names`) with a root table of only the
/// roots they use, runs in canonical order.
fn body_of(names: &[String], runs: Vec<EventRun>) -> R<Body> {
    let mut used: BTreeMap<u32, u32> = BTreeMap::new();
    for r in &runs {
        // (a merge names no root)
        for s in r.segments.iter().filter(|s| !s.is_merge()) {
            used.insert(seg_root(s)?, 0);
        }
    }
    let mut roots = Vec::with_capacity(used.len());
    for (i, (old, new)) in used.iter_mut().enumerate() {
        *new = u32::try_from(i).map_err(|_| bug("root index"))?;
        roots.push(names.get(*old as usize).ok_or(bug("root index"))?.clone());
    }
    let mut out = Vec::with_capacity(runs.len());
    for mut r in runs {
        for s in r.segments.iter_mut().filter(|s| !s.is_merge()) {
            let new = *used.get(&seg_root(s)?).ok_or(bug("root map"))?;
            set_root(s, new);
        }
        out.push(r);
    }
    out.sort_by_key(|r| (r.lamport, r.agent, r.seq));
    Ok(Body::new(roots, out))
}

fn seg_root(s: &Segment) -> R<u32> {
    s.root().ok_or(bug("a merge names no root"))
}

fn set_root(s: &mut Segment, root: u32) {
    s.set_root(root)
}

fn merge_runs(
    plan: &crate::graph::fold::FoldPlan,
    agent: AgentId,
    meta: &RunMeta,
) -> R<Vec<EventRun>> {
    plan.merges
        .iter()
        .map(|(seq, lamport, parents)| {
            Ok(EventRun::new(
                agent,
                Seq::new(*seq),
                Lamport::new(*lamport),
                parents.iter().map(|p| eid(*p)).collect::<R<Vec<_>>>()?,
                vec![Segment::merge()],
                meta.clone(),
            ))
        })
        .collect()
}

/// The bytes of `v` as a minimal LEB128 varint (the codec's `Writer::varint`).
pub(crate) fn vlen(v: u64) -> usize {
    let bits = 64 - (v | 1).leading_zeros() as usize;
    bits.div_ceil(7)
}

pub(crate) fn id_len(e: &crate::codec::id::EventId) -> usize {
    vlen(e.agent.get()) + vlen(e.seq.get())
}

/// A run's bytes in an update's structure and content sections, with each
/// segment's root index taking `root_ix` bytes. With `root_ix` the varint length of the
/// largest index the part can use, this is exact for a document of at most 128 roots and an
/// upper bound otherwise.
fn run_bytes(r: &EventRun, root_ix: usize) -> (usize, usize) {
    let mut s = vlen(r.agent.get())
        + vlen(r.seq.get())
        + vlen(r.lamport.get())
        + vlen(r.parents.len() as u64);
    s += r.parents.iter().map(id_len).sum::<usize>();
    s += vlen(r.segments.len() as u64);
    let segs = segs_bytes(&r.segments, root_ix);
    (s + segs.0, segs.1)
}

/// The bytes one segment takes of an update, rounded up (its wire form: no provenance): what
/// [`Doc::action_runs`] counts against `frame_bytes`.
fn wire_bytes(seg: &Segment) -> usize {
    let value = |v: &crate::codec::ContentValue| match v {
        crate::codec::ContentValue::Str(t) => 16 + t.len(),
        _ => 16,
    };
    let more = match seg {
        Segment::ListInsert(x) => 64 + x.key.len() + value(&x.value),
        Segment::ListSet(x) => 64 + value(&x.value),
        Segment::Map(x) => 64 + x.key.len() + x.value.as_ref().map_or(0, value),
        Segment::TextInsert(_) | Segment::TextDelete(_) | Segment::TextPurge(_) => 0,
        _ => 64,
    };
    let (s, c) = segs_bytes(std::slice::from_ref(seg), 5);
    let prov = match seg {
        Segment::TextInsert(x) => prov_bytes(&x.provenance),
        _ => 0,
    };
    more + (s + c).saturating_sub(prov)
}

/// A text insert's provenance in an update's structure section.
fn prov_bytes(prov: &[ProvPiece]) -> usize {
    if prov.is_empty() {
        return 0;
    }
    let pieces = prov
        .iter()
        .map(|p| 1 + p.root.as_ref().map_or(0, id_len) + vlen(p.len));
    vlen(prov.len() as u64) + pieces.sum::<usize>()
}

/// [`run_bytes`]' part for the segments alone.
fn segs_bytes(segs: &[Segment], root_ix: usize) -> (usize, usize) {
    let (mut s, mut c) = (0usize, 0usize);
    for seg in segs {
        s += 1 + root_ix;
        match seg {
            Segment::TextInsert(x) => {
                s += vlen(x.len) + 1;
                if let LeftOrigin::Elem(e) = &x.left {
                    s += id_len(e);
                }
                if let RightOrigin::Elem(e) = &x.right {
                    s += id_len(e);
                }
                s += prov_bytes(&x.provenance);
                c += vlen(x.content.len() as u64);
                for p in &x.content {
                    c += 1 + match p {
                        ContentPiece::Text(t) => vlen(t.len() as u64) + t.len(),
                        ContentPiece::Purged(n) => vlen(*n),
                    };
                }
            }
            Segment::TextDelete(x) => s += id_len(&x.target.start) + vlen(x.target.len),
            Segment::TextPurge(x) => {
                s += vlen(x.targets.len() as u64);
                s += x
                    .targets
                    .iter()
                    .map(|t| id_len(&t.start) + vlen(t.len))
                    .sum::<usize>();
            }
            _ => s += 64,
        }
    }
    (s, c)
}

/// One part being filled: what the decoder counts (body.rs `read_body`: the root table, the
/// runs, and the segments in total, each at most `events_per_update`; distinct authors at
/// most `agents_per_relay`) and its encoded size.
struct PartFill {
    roots: BTreeSet<u32>,
    names_bytes: usize,
    runs: u64,
    segments: u64,
    agents: BTreeSet<u64>,
    structure: usize,
    content: usize,
    causal: causal_plan::PartCounter,
    /// Text insert segments: a part holds no more than its
    /// placement cap allows at the frame-only worst case per segment, on any receiver.
    inserts: u64,
}

/// What an edit's cut leaves of `frame_bytes` for a run's own fields, its parents and the names
/// of the roots it writes.
const RUN_ROOM: usize = 8192;

/// A merge run's bytes in an update, rounded up.
fn merge_bytes(m: &EventRun) -> usize {
    let (s, c) = run_bytes(m, 5);
    s + c + 64
}

/// The text insert segments in `segs` (each placed once, at most `rope::place_seg_bound` steps).
fn insert_segments(segs: &[Segment]) -> u64 {
    segs.iter()
        .filter(|s| matches!(s, Segment::TextInsert(_)))
        .count() as u64
}

/// The text placements' limit, as `MPCE-E997` names it (`Refusal::CausalCheckOverLimit`).
#[cfg(feature = "unstable-multi-writer")]
const PLACE_LIMIT: &str = "placement";

/// The same limit, asked of one run alone (`Doc::run_over_place`): such a run can't be split.
#[cfg(feature = "unstable-multi-writer")]
const PLACE_RUN_LIMIT: &str = crate::refusal::PLACE_RUN_LIMIT;

/// The charge of `runs`' text inserts: each at `place_seg_bound`, the most any replica could be
/// charged for it.
#[cfg(feature = "unstable-multi-writer")]
fn place_charge<'a>(runs: impl Iterator<Item = &'a EventRun>) -> u64 {
    runs.map(|r| insert_segments(&r.segments))
        .fold(0u64, u64::saturating_add)
        .saturating_mul(crate::rope::place_seg_bound())
}

/// Whether an update's text placements are judged part by part: a request of several parts.
#[cfg(feature = "unstable-multi-writer")]
fn placed_by_part(part_bytes: &[u64]) -> bool {
    part_bytes.len() > 1 && !false
}

/// Whether a part of `inserts` text insert segments and `bytes` wire bytes is within its placement
/// cap at the frame-only worst case: `inserts · place_seg_bound ≤
/// place_walk_cap(bytes)`. So a part the encoder makes never reaches the door's placement cap on any
/// receiver, whatever it holds; the door counts nothing new.
fn place_fits(inserts: u64, bytes: u64) -> bool {
    // test-only bug: one segment's charge past the cap passes
    let slack = if false {
        crate::rope::place_seg_bound()
    } else {
        0
    };
    false
        || inserts.saturating_mul(crate::rope::place_seg_bound())
            <= place_walk_cap(bytes).saturating_add(slack)
}

impl PartFill {
    /// The whole frame's bytes (frame header, sections, root table, run count, runs) with
    /// these counts.
    fn frame_bytes(
        roots: usize,
        names_bytes: usize,
        runs: u64,
        structure: usize,
        content: usize,
    ) -> usize {
        let st = vlen(roots as u64) + names_bytes + vlen(runs) + structure;
        let payload = 1 + vlen(st as u64) + st + 1 + vlen(content as u64) + content;
        4 + 1 + 1 + vlen(payload as u64) + payload
    }

    /// Add `r` (encoded size `cost`) if the part still fits `limits` with it; `false`, and
    /// nothing changed, if it doesn't.
    fn add(
        &mut self,
        names: &[String],
        r: &EventRun,
        cost: (usize, usize),
        limits: &Limits,
    ) -> R<bool> {
        let e = u64::from(limits.events_per_update);
        let mut new_roots: Vec<u32> = Vec::new();
        let mut names_bytes = self.names_bytes;
        for s in r.segments.iter().filter(|s| !s.is_merge()) {
            let ix = seg_root(s)?;
            if !self.roots.contains(&ix) && !new_roots.contains(&ix) {
                let n = names.get(ix as usize).ok_or(bug("root index"))?.len();
                names_bytes += vlen(n as u64) + n;
                new_roots.push(ix);
            }
        }
        let roots = self.roots.len() + new_roots.len();
        let agents = self.agents.len() + usize::from(!self.agents.contains(&r.agent.get()));
        let (runs, segments) = (self.runs + 1, self.segments + r.segments.len() as u64);
        let (structure, content) = (self.structure + cost.0, self.content + cost.1);
        let inserts = self.inserts + insert_segments(&r.segments);
        let bytes = PartFill::frame_bytes(roots, names_bytes, runs, structure, content);
        let fits = roots as u64 <= e
            && runs <= e
            && runs <= crate::history::PART_RUNS
            && segments <= e
            && agents as u64 <= u64::from(limits.agents_per_relay)
            && bytes <= limits.frame_bytes
            && place_fits(inserts, bytes as u64);
        // test-only bug: parts cut by the decoder's bounds alone, without the causal limits
        let fits = fits && (false || self.causal.add(r));
        if fits {
            self.roots.extend(new_roots);
            self.agents.insert(r.agent.get());
            (
                self.names_bytes,
                self.runs,
                self.segments,
                self.structure,
                self.content,
            ) = (names_bytes, runs, segments, structure, content);
            self.inserts = inserts;
        }
        Ok(fits)
    }
}

impl PartFill {
    /// An empty part, its P sets keyed by `key` (the replica's set key, from its store secret).
    fn new(key: &crate::graph::pset::PSetKey) -> PartFill {
        PartFill {
            roots: BTreeSet::new(),
            names_bytes: 0,
            runs: 0,
            segments: 0,
            agents: BTreeSet::new(),
            structure: 0,
            content: 0,
            causal: causal_plan::PartCounter::new(key),
            inserts: 0,
        }
    }
}

/// Wire frame kind 4, a version-vector part ("vv range"), at its frame's kind byte.
#[cfg(feature = "unstable-multi-writer")]
const VV_RANGE_KIND: u8 = 0x04;

/// The floor a document's limits and a requester's hint are held to: `Limits::FLOOR` in every
/// shipped build.
const fn floor() -> Option<Limits> {
    if false {
        None
    } else {
        Some(Limits::FLOOR)
    }
}

/// `MPCE-E985` for limits below the floor, or a `record_bytes` below what `frame_bytes` needs
/// ([`Limits::check`]). The limits in force are asked, never those a store was written under.
fn check_floor(limits: &Limits) -> R<()> {
    if floor().is_none() {
        return Ok(());
    }
    let verdict = limits.check();
    verdict.map_err(|field| Refusal::LimitsBelowFloor { field })
}

/// `MPCE-E987`: the part size a checkpoint is cut at
/// under `limits` (as [`Doc::checkpoint_records_of`] takes it: `checkpoint_part_bytes`, at
/// least [`min_part_bytes`], at most `record_bytes`) must hold the largest single entry they
/// admit (`checkpoint_entry_part_bytes`), so every admitted document's checkpoint lays out.
/// Checked where the floor is (every shipped build), and not while a test lowers the
/// least part itself (`TEST_MIN_PART_BYTES`: tests that model parts below what limits admit).
fn check_part_cap(limits: &Limits) -> R<()> {
    if floor().is_none() {
        return Ok(());
    }
    let part = part_bytes(limits);
    let entry = crate::codec::engine_internal::ckpt::checkpoint_entry_part_bytes(limits);
    if part < entry {
        return Err(Refusal::PartCapBelowEntry {
            part_bytes: part as u64,
            entry_bytes: entry as u64,
        });
    }
    Ok(())
}

/// The door's causal-past limits at the SENDER of a single frame: a frame every receiver would
/// refuse with `MPCE-E997` is refused
/// here, typed and before encoding (`OutboundCause::Causal`, the limit named), so nothing is sent
/// or changed; the parts forms (`encode_*_parts_from`) cut it instead. The same count as the door
/// ([`causal_plan::CausalPlan::build`]). A frame of one run always fits every limit, so it isn't
/// counted.
///
/// Every single frame is counted, a full state's included: the door has no notion of a state
/// frame, and `check_decoded` builds the causal plan for every update it checks (the
/// `self.causal_plan(&body.runs, &parts)` call), so a state's
/// in-update named targets count toward L_T there as here.
fn sender_causal_check(body: &Body, key: &crate::graph::pset::PSetKey) -> R<()> {
    if body.runs.len() <= 1 || false {
        return Ok(());
    }
    let over = causal_plan::CausalPlan::build(&body.runs)
        .err()
        .or_else(|| causal_plan::part_p(&body.runs, key).err());
    match over {
        None => Ok(()),
        Some(o) => Err(Refusal::OutboundFrameTooLarge {
            cause: crate::refusal::OutboundCause::Causal {
                limit: o.kind(),
                value: o.value,
                max: o.max,
            },
        }),
    }
}

fn sender_place_check(body: &Body, frame: &Canonical) -> R<()> {
    let inserts = body
        .runs
        .iter()
        .map(|r| insert_segments(&r.segments))
        .fold(0u64, u64::saturating_add);
    let bytes = frame.as_bytes().len() as u64;
    if place_fits(inserts, bytes) {
        return Ok(());
    }
    Err(Refusal::OutboundFrameTooLarge {
        cause: crate::refusal::OutboundCause::Placement { inserts, bytes },
    })
}

/// Whether `frame`, the encoding of `body`, is one every receiver's door takes whole: the counts
/// [`cut_parts_keyed`] cuts at, over the whole (the decoder's bounds were the encoder's).
fn one_frame(body: &Body, frame: &Canonical, key: &crate::graph::pset::PSetKey) -> bool {
    body.runs.len() as u64 <= crate::history::PART_RUNS
        && sender_causal_check(body, key).is_ok()
        && sender_place_check(body, frame).is_ok()
}

/// An outbound single-frame update the decode-back refused: over a size bound (`over_a_bound`) is
/// `MPCE-E982` (use the parts form); anything else stays the decoder's refusal.
fn outbound(e: crate::codec::DecodeRefusal) -> Refusal {
    match e {
        e if over_a_bound(&e) => Refusal::OutboundFrameTooLarge {
            cause: crate::refusal::OutboundCause::FrameBytes,
        },
        e => Refusal::Decode(e),
    }
}

/// A received version-vector frame (index `part`) refused for its size (over
/// `Limits::vv_part_limit`) or for a hint over its fixed three varints is `MPCE-E984`; a
/// malformed one (a count over the bytes left among them) stays the decoder's refusal.
#[cfg(feature = "unstable-multi-writer")]
fn vv_refusal(e: crate::codec::DecodeRefusal, part: usize) -> Refusal {
    match e {
        crate::codec::DecodeRefusal::FrameTooLarge
        | crate::codec::DecodeRefusal::CountOverBound { bound: "vv_hint" } => {
            Refusal::VvRefused { part }
        }
        e => Refusal::Decode(e),
    }
}

/// A size bound the decoder enforces: a part refused for one of these is cut in two.
fn over_a_bound(e: &crate::codec::DecodeRefusal) -> bool {
    matches!(
        e,
        crate::codec::DecodeRefusal::FrameTooLarge
            | crate::codec::DecodeRefusal::CountOverBound { .. }
            | crate::codec::DecodeRefusal::Amplification
    )
}

/// One run of a request's part: `(agent, start, end)`.
#[cfg(feature = "unstable-multi-writer")]
type PartRange = (u64, u64, u64);

/// A request's parts, each its runs (empty: one update).
#[cfg(feature = "unstable-multi-writer")]
type PartRanges = Vec<Vec<PartRange>>;

/// A request's parts, in order, as its check takes them (empty: one update).
#[cfg(feature = "unstable-multi-writer")]
#[derive(Default)]
struct RequestParts {
    /// Each part's runs.
    ranges: PartRanges,
    /// Each part's own wire length.
    bytes: Vec<u64>,
}

/// `runs` grouped by the part of a request holding each one's first event, in the parts' order
/// (`parts` empty or one: one group of every run). A run no part holds goes with the last.
#[cfg(feature = "unstable-multi-writer")]
fn causal_groups<'a>(runs: &'a [EventRun], parts: &[Vec<PartRange>]) -> Vec<Vec<&'a EventRun>> {
    if parts.len() <= 1 {
        return vec![runs.iter().collect()];
    }
    let at: BTreeMap<(u64, u64), (u64, usize)> = parts
        .iter()
        .enumerate()
        .flat_map(|(i, p)| p.iter().map(move |&(a, s, e)| ((a, s), (e, i))))
        .collect();
    let mut groups: Vec<Vec<&EventRun>> = vec![Vec::new(); parts.len()];
    for r in runs {
        let (a, s) = (r.agent.get(), r.seq.get());
        let i = at
            .range(..=(a, s))
            .next_back()
            .filter(|((b, _), (e, _))| *b == a && s < *e)
            .map_or(parts.len() - 1, |(_, (_, i))| *i);
        if let Some(g) = groups.get_mut(i) {
            g.push(r);
        }
    }
    groups
}

/// [`cut_parts`]: `key` is the replica's (its set key, from its store secret), for the parts' P counts.
pub(crate) fn cut_parts_keyed(
    names: &[String],
    runs: Vec<EventRun>,
    limits: &Limits,
    key: &crate::graph::pset::PSetKey,
) -> R<Vec<Canonical>> {
    let ok = cut_ok(&runs);
    let ranges = cut_ranges_with(names, &runs, &ok, limits, key)?;
    // encode each, in order; a part the decoder refuses for a bound is halved, at the place
    // nearest its middle where a part may end
    let mut out = Vec::with_capacity(ranges.len());
    let mut todo: Vec<std::ops::Range<usize>> = ranges.into_iter().rev().collect();
    while let Some(rg) = todo.pop() {
        let part = runs.get(rg.clone()).ok_or(bug("a part's range"))?;
        // the causal-past check's limits, exactly as the door counts them (the greedy cut's
        // running counts assume a causal order; this has the last word): a part over one is halved
        let over = if false {
            None
        } else {
            // P, as the door counts it on this part
            causal_plan::CausalPlan::build(part)
                .err()
                .or_else(|| causal_plan::part_p(part, key).err())
        };
        let r = match over {
            None => {
                encode::update(&body_of(names, part.to_vec())?, limits).map_err(Refusal::Decode)
            }
            Some(o) => Err(Refusal::CausalCheckOverLimit {
                limit: o.limit,
                value: o.value,
                max: o.max,
                spent: crate::refusal::WorkSpent::ZERO,
            }),
        };
        // the placement cut on the encoded part's exact bytes (a part's suffix the halving made may
        // hold denser inserts than the greedy prefix it came from): over it, it is halved too
        let placed = part
            .iter()
            .map(|x| insert_segments(&x.segments))
            .sum::<u64>();
        let place_over = matches!(&r, Ok(c) if !place_fits(placed, c.len() as u64));
        match r {
            Ok(_) if place_over && part.len() > 1 => {
                let mid = rg.start + part.len() / 2;
                let at = (rg.start + 1..rg.end)
                    .filter(|&k| ok.get(k - 1).copied().unwrap_or(false))
                    .min_by_key(|&k| k.abs_diff(mid));
                let Some(at) = at else {
                    return Err(bug("a part over its placement bound with no place to cut"));
                };
                todo.push(at..rg.end);
                todo.push(rg.start..at);
            }
            Ok(c) => out.push(c),
            Err(e)
                if part.len() > 1
                    && (over.is_some() || matches!(&e, Refusal::Decode(d) if over_a_bound(d))) =>
            {
                let mid = rg.start + part.len() / 2;
                let at = (rg.start + 1..rg.end)
                    .filter(|&k| ok.get(k - 1).copied().unwrap_or(false))
                    .min_by_key(|&k| k.abs_diff(mid));
                let Some(at) = at else { return Err(e) };
                todo.push(at..rg.end);
                todo.push(rg.start..at);
            }
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

fn cut_ok(runs: &[EventRun]) -> Vec<bool> {
    let mut waiting: BTreeSet<(u64, u64)> = BTreeSet::new();
    runs.iter()
        .map(|r| {
            for p in &r.parents {
                waiting.remove(&(p.agent.get(), p.seq.get()));
            }
            if !r.segments.is_empty() && r.segments.iter().all(Segment::is_merge) {
                waiting.insert((r.agent.get(), r.seq.get()));
            }
            waiting.is_empty()
        })
        .collect()
}

/// The greedy cut of `runs` into consecutive ranges, each as long as the decoder's counts and
/// `frame_bytes` allow; a change alone over a bound is a range of its own (its encoding is
/// then refused). Never empty: no runs is one empty range (one empty update). A part ends only where `ok` allows
/// ([`cut_ok`]).
fn cut_ranges_with(
    names: &[String],
    runs: &[EventRun],
    ok: &[bool],
    limits: &Limits,
    key: &crate::graph::pset::PSetKey,
) -> R<Vec<std::ops::Range<usize>>> {
    let root_ix = vlen(names.len().saturating_sub(1) as u64);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut fill = PartFill::new(key);
    let mut start = 0usize;
    for (i, r) in runs.iter().enumerate() {
        let cost = run_bytes(r, root_ix);
        if fill.add(names, r, cost, limits)? {
            continue;
        }
        let may_end = |k: usize| ok.get(k).copied().unwrap_or(true);
        if i > start && !may_end(i - 1) {
            continue;
        }
        if i > start {
            ranges.push(start..i);
            start = i;
            fill = PartFill::new(key);
            if fill.add(names, r, cost, limits)? {
                continue;
            }
        }
        if !may_end(i) {
            // a merge alone over a bound: it stays with the run that names it
            continue;
        }
        // a change alone over a bound: a part of its own, for the encoder to refuse
        ranges.push(i..i + 1);
        start = i + 1;
        fill = PartFill::new(key);
    }
    if start < runs.len() || ranges.is_empty() {
        // the last part (an empty document: one empty update, as the single form gives)
        ranges.push(start..runs.len());
    }
    Ok(ranges)
}

/// Whether an edit's `merges` then `runs` are each their own wire form ([`wire_form`] changes
/// nothing: no provenance, no restores, default meta) and come in the order `body_of` sorts them:
/// then the body's runs are the wire runs. An edit with a group,
/// tags or provenance, or an undo's or a revert's restores, is not.
fn own_wire_forms(merges: &[EventRun], runs: &[EventRun]) -> bool {
    let plain = |r: &EventRun| {
        r.meta == RunMeta::default()
            && r.segments.iter().all(|s| match s {
                Segment::TextInsert(s) => s.provenance.is_empty(),
                Segment::ListInsert(s) => s.restores.is_none(),
                Segment::ListMove(s) => s.restores.is_none(),
                Segment::ListSet(s) => s.restores.is_none(),
                Segment::ListElem(s) => s.restores.is_none(),
                Segment::Map(s) => s.restores.is_none(),
                _ => true,
            })
    };
    let key = |r: &EventRun| (r.lamport, r.agent, r.seq);
    let all = || merges.iter().chain(runs);
    if !(all().all(plain) && all().zip(all().skip(1)).all(|(a, b)| key(a) < key(b))) {
        return false;
    }
    true
}

/// Whether `wire_form` would change segment `s` (the arms of `Segment::strip_provenance`).
fn has_provenance(s: &Segment) -> bool {
    match s {
        Segment::TextInsert(x) => !x.provenance.is_empty(),
        Segment::ListInsert(x) => x.restores.is_some(),
        Segment::ListMove(x) => x.restores.is_some(),
        Segment::ListSet(x) => x.restores.is_some(),
        Segment::ListElem(x) => x.restores.is_some(),
        Segment::Map(x) => x.restores.is_some(),
        _ => false,
    }
}

/// A run's segments with provenance stripped (the wire form).
fn wire_form(mut r: EventRun) -> EventRun {
    for s in &mut r.segments {
        s.strip_provenance();
    }
    r.meta = RunMeta::default();
    r
}

/// Seq ranges sorted by start, those that overlap or touch joined: sorted and apart.
fn merge_ranges(sorted: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
    for (s, e) in sorted {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Content pieces with the scalars of every range of `ranges` (relative to the segment; sorted
/// and apart, as [`merge_ranges`] gives them) purged, in one pass: what `erase_pieces` gives
/// for each range in turn.
fn erase_ranges(content: &[ContentPiece], ranges: &[(u64, u64)]) -> Vec<ContentPiece> {
    // grown as `erase_pieces` grows it, so the op log's meter reads the same heap
    let mut out = Vec::new();
    let (mut at, mut i) = (0u64, 0usize);
    for p in content {
        let n = p.scalars();
        let end = at.saturating_add(n);
        while ranges.get(i).is_some_and(|r| r.1 <= at) {
            i += 1;
        }
        match p {
            ContentPiece::Text(s) if !s.is_empty() && ranges.get(i).is_some_and(|r| r.0 < end) => {
                // a cursor over `s`: its chars before it, and their bytes
                let (mut chars, mut byte) = (0u64, 0usize);
                let to = |want: u64, chars: &mut u64, byte: &mut usize| {
                    while *chars < want {
                        let Some(c) = s.get(*byte..).and_then(|r| r.chars().next()) else {
                            break;
                        };
                        *byte += c.len_utf8();
                        *chars += 1;
                    }
                };
                let mut kept = 0usize;
                for r in ranges[i..].iter().take_while(|r| r.0 < end) {
                    let (a, b) = (r.0.max(at) - at, r.1.min(end) - at);
                    to(a, &mut chars, &mut byte);
                    if byte > kept {
                        let t = s.get(kept..byte).unwrap_or_default().to_owned();
                        push_piece(&mut out, ContentPiece::Text(t));
                    }
                    to(b, &mut chars, &mut byte);
                    kept = byte;
                    if b > a {
                        push_piece(&mut out, ContentPiece::Purged(b - a));
                    }
                }
                if kept < s.len() {
                    let rest = s.get(kept..).unwrap_or_default().to_owned();
                    push_piece(&mut out, ContentPiece::Text(rest));
                }
            }
            _ => push_piece(&mut out, p.clone()),
        }
        at = end;
    }
    out
}

// ---------------------------------------------------------------------------------------
// what one change touched, and its hunks

/// One root's elements a change inserted and hid (the hid ones live before it).
#[derive(Clone, Default)]
struct Touch {
    ins: Vec<(RawId, u64)>,
    del: Vec<Hidden>,
}

/// The roots a change touched, in first-touch order.
#[derive(Default)]
struct Touched {
    order: Vec<usize>,
    by_root: BTreeMap<usize, Touch>,
    /// The structured ops applied, in apply order, as runs of consecutive ops on one root, each
    /// with how many text roots were first touched before it.
    sgroups: Vec<(usize, usize, Ops)>,
    /// Every element the change inserted, per agent: start → len (disjoint: IDs are unique).
    new: BTreeMap<u64, BTreeMap<u64, u64>>,
    /// A load's sink ([`Touched::quiet`]): no hunk bookkeeping (`order`, `by_root`, `sgroups`) and
    /// no hidden text copied; `new` is kept, so `split_new` partitions every hide as it does on an
    /// apply and the rope gets the same writes.
    quiet: bool,
}

/// A change's one insert written so far, for the quiet hide's partition.
type OwnInsert = Option<(RawId, u64)>;

/// The end of the part of a hide starting at `cur` (`end`: the hide's end), the partition
/// `Touched::split_new` gives around a change's one insert `own` (of the hide's agent): a part
/// inside the insert stops at its end, a part before it at its start. See [`Doc::hide_quiet`].
fn quiet_cut(cur: u64, end: u64, own: OwnInsert) -> u64 {
    let Some((o, n)) = own else { return end };
    let (s, e) = (o.seq, o.seq.saturating_add(n));
    if s <= cur && cur < e {
        e.min(end)
    } else if cur < s {
        s.min(end)
    } else {
        end
    }
}

fn edit_encodes_once(opts: &EditOptions) -> bool {
    *opts == EditOptions::default()
}

impl Touched {
    fn quiet() -> Touched {
        Touched {
            quiet: true,
            ..Touched::default()
        }
    }

    fn root(&mut self, r: usize) -> &mut Touch {
        if !self.by_root.contains_key(&r) {
            self.order.push(r);
        }
        self.by_root.entry(r).or_default()
    }

    fn note_new(&mut self, id: RawId, len: u64) {
        self.new.entry(id.agent).or_default().insert(id.seq, len);
    }

    /// Split `id .. id + len` into the parts this change inserted (`true`) and the others: two
    /// range lookups per part (a change of many runs deletes in its own inserts often).
    fn split_new(&self, id: RawId, len: u64) -> Vec<(RawId, u64, bool)> {
        let mut out = Vec::new();
        let mut cur = id.seq;
        let end = id.seq.saturating_add(len);
        let Some(spans) = self.new.get(&id.agent) else {
            return if len == 0 {
                out
            } else {
                vec![(id, len, false)]
            };
        };
        while cur < end {
            let inside = spans
                .range(..=cur)
                .next_back()
                .filter(|(s, l)| cur < s.saturating_add(**l));
            let next = match inside {
                Some((s, l)) => s.saturating_add(*l).min(end),
                None => spans
                    .range(cur + 1..)
                    .next()
                    .map_or(end, |(s, _)| *s)
                    .min(end),
            };
            out.push((RawId::new(id.agent, cur), next - cur, inside.is_some()));
            cur = next;
        }
        out
    }
}

enum Item {
    Ins {
        id: RawId,
        len: u64,
        new_off: u64,
        bytes: u64,
    },
    Del {
        id: RawId,
        len: u64,
        new_off: u64,
        text: String,
        prov: Option<RawId>,
    },
}

/// The canonical hunks of what a change did to one root, from its touched elements in list
/// order (see the module docs): positions come from the elements, never from a diff.
///
/// Any other is sorted
/// ([`hunks_by_sort`]). The threshold is the same in every build, tests included. Test builds
/// hold the two ways to each other on every change either way: above it the streamed result
/// (shipped) to the sort's; at or below it the sort's (shipped) to the streamed one's whenever
/// the streamed way gives one; and every streamed result to exact sizes.
fn hunks_of(rt: &RootText, t: Touch) -> R<(Vec<AppliedHunk>, Vec<String>)> {
    if t.ins.len() + t.del.len() > STREAM_FROM {
        let streamed = hunks_streamed(rt, &t);
        if let Some(out) = streamed? {
            return Ok(out);
        }
        return hunks_by_sort(rt, t);
    }
    let out = hunks_by_sort(rt, t)?;
    Ok(out)
}

/// The runs (inserted and hidden) above which [`hunks_of`] streams: a small change's pieces are
/// few, and one sorted pass over them is cheaper than two walks.
const STREAM_FROM: usize = 64;

/// A touched piece, as [`hunks_streamed`] reads it: inserted (live), or hidden with its text.
enum TouchedPiece<'t> {
    Ins {
        id: RawId,
        len: u64,
        new_off: u64,
        bytes: u64,
    },
    Del {
        id: RawId,
        len: u64,
        new_off: u64,
        text: &'t str,
        prov: Option<RawId>,
    },
}

/// One side of a [`Touch`] read piece by piece in the order given, each run's pieces fetched
/// when it is reached; `unsorted` once a piece comes before the one read last (list order).
struct PieceStream<'t> {
    ins: &'t [(RawId, u64)],
    del: &'t [Hidden],
    /// The next run (of `ins` or `del`, whichever this stream reads).
    k: usize,
    cur: std::vec::IntoIter<(crate::rope::PieceAt, crate::rope::OrderKey)>,
    /// The current hidden run: its text not yet given out, its first ID and provenance.
    text: &'t str,
    hid: Option<(RawId, Option<RawId>)>,
    last: Option<crate::rope::OrderKey>,
    unsorted: bool,
}

impl<'t> PieceStream<'t> {
    fn new(ins: &'t [(RawId, u64)], del: &'t [Hidden]) -> Self {
        PieceStream {
            ins,
            del,
            k: 0,
            cur: Vec::new().into_iter(),
            text: "",
            hid: None,
            last: None,
            unsorted: false,
        }
    }

    /// The next piece, `None` at the end or once out of order (`unsorted` then says so).
    fn next<'a>(
        &mut self,
        rt: &'a RootText,
        w: &mut crate::rope::PieceWalk<'a>,
    ) -> R<Option<(crate::rope::OrderKey, TouchedPiece<'t>)>> {
        loop {
            if self.unsorted {
                return Ok(None);
            }
            let Some(((cur, k, live, start, bytes), key)) = self.cur.next() else {
                // the next run's pieces
                if let Some(&(id, len)) = self.ins.get(self.k) {
                    self.cur = rt.pieces_keyed_in(w, id, len)?.into_iter();
                } else if let Some(h) = self.del.get(self.k) {
                    self.cur = rt.pieces_keyed_in(w, h.id, h.len)?.into_iter();
                    self.text = &h.text;
                    self.hid = Some((h.id, h.prov));
                } else {
                    return Ok(None);
                }
                self.k += 1;
                continue;
            };
            let piece = match self.hid {
                None if !live => continue,
                None => TouchedPiece::Ins {
                    id: cur,
                    len: k,
                    new_off: start,
                    bytes,
                },
                Some(_) if live => return Err(bug("a hidden element is live")),
                Some((first, prov)) => {
                    let b = self
                        .text
                        .char_indices()
                        .nth(k as usize)
                        .map_or(self.text.len(), |(i, _)| i);
                    let (this, rest) = self.text.split_at(b);
                    self.text = rest;
                    TouchedPiece::Del {
                        id: cur,
                        len: k,
                        new_off: start,
                        text: this,
                        prov: prov.map(|p| add(p, cur.seq - first.seq)),
                    }
                }
            };
            if self.last.is_some_and(|l| key <= l) {
                self.unsorted = true;
                return Ok(None);
            }
            self.last = Some(key);
            return Ok(Some((key, piece)));
        }
    }
}

/// Both sides of `t` merged in list order (on equal keys the inserted first, as a stable sort of
/// the inserted then the hidden gives), each piece handed to `f`; `false` if either side is out of
/// order (nothing is promised about the pieces handed so far).
fn merge_pieces<'a, 't>(
    rt: &'a RootText,
    w: &mut crate::rope::PieceWalk<'a>,
    t: &'t Touch,
    mut f: impl FnMut(TouchedPiece<'t>) -> R<()>,
) -> R<bool> {
    let mut ins = PieceStream::new(&t.ins, &[]);
    let mut del = PieceStream::new(&[], &t.del);
    let mut a = ins.next(rt, w)?;
    let mut b = del.next(rt, w)?;
    loop {
        let take_a = match (&a, &b) {
            (Some((ka, _)), Some((kb, _))) => ka <= kb,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_a {
            let Some((_, p)) = a else { break };
            f(p)?;
            a = ins.next(rt, w)?;
        } else {
            let Some((_, p)) = b else { break };
            f(p)?;
            b = del.next(rt, w)?;
        }
    }
    Ok(!ins.unsorted && !del.unsorted)
}

/// One hunk's sizes: where it starts in the new text, inserted bytes and runs, deleted bytes,
/// units and runs.
#[derive(Default)]
struct HunkSize {
    new_off: u64,
    ins_bytes: u64,
    ins_runs: usize,
    del_bytes: u64,
    del_units: u64,
    del_runs: usize,
}

/// [`hunks_of`] for a change whose two sides each come in list order: one walk over the pieces
/// sizes every hunk; then each is built at its size without walking the hidden pieces again
/// (a side in list order is its runs in order, so a hunk's hidden pieces are the next units of
/// `t.del`, and its inserted text the new text from its offset); only the inserted pieces are
/// walked again, for their runs. `None` if a side is out of order. The pieces are never held.
fn hunks_streamed(rt: &RootText, t: &Touch) -> R<Option<(Vec<AppliedHunk>, Vec<String>)>> {
    let mut walk = crate::rope::PieceWalk::default();
    // the walk: the hunks' sizes, the runs counted as `push_elem_run` joins them
    let mut sizes: Vec<HunkSize> = Vec::new();
    let mut new_end: Option<u64> = None;
    let (mut li, mut ld): (Option<ElemRun>, Option<ElemRun>) = (None, None);
    let count = |last: &mut Option<ElemRun>,
                 n: &mut usize,
                 id: EventId,
                 len: u64,
                 prov: Option<EventId>| {
        match last {
            Some(l) if elem_run_goes_on(l, id, prov) => l.run.len += len,
            _ => {
                *n += 1;
                *last = Some(ElemRun {
                    run: IdRun { start: id, len },
                    restores_root: prov,
                });
            }
        }
    };
    let sorted = phase!(
        AoIns,
        merge_pieces(rt, &mut walk, t, |p| {
            let at = match &p {
                TouchedPiece::Ins { new_off, .. } | TouchedPiece::Del { new_off, .. } => *new_off,
            };
            if new_end != Some(at) {
                sizes.push(HunkSize {
                    new_off: at,
                    ..HunkSize::default()
                });
                new_end = Some(at);
                (li, ld) = (None, None);
            }
            let s = sizes.last_mut().ok_or(bug("hunk"))?;
            match p {
                TouchedPiece::Ins { id, len, bytes, .. } => {
                    s.ins_bytes += bytes;
                    count(
                        &mut li,
                        &mut s.ins_runs,
                        eid(id)?,
                        len,
                        prov_id(rt.prov_of(id))?,
                    );
                    new_end = Some(at + bytes);
                }
                TouchedPiece::Del {
                    id,
                    len,
                    text,
                    prov,
                    ..
                } => {
                    s.del_bytes += text.len() as u64;
                    s.del_units += len;
                    count(&mut ld, &mut s.del_runs, eid(id)?, len, prov_id(prov)?);
                }
            }
            Ok(())
        })
    )?;
    if !sorted {
        return Ok(None);
    }
    // then each hunk built at its size, in the same order, from what the walk counted: its hidden
    // pieces are the next `del_units` units of `t.del`'s runs (the hidden side came in list order,
    // so in its runs' order, each run whole and its text given out in turn), its inserted text
    // the new text from its offset (an inserted piece only ever extends the hunk's new end)
    span!(AoBuild);
    let bytes = |n: u64| usize::try_from(n).map_err(|_| bug("hunk bytes"));
    let mut out: Vec<AppliedHunk> = Vec::with_capacity(sizes.len());
    let mut deleted: Vec<String> = Vec::with_capacity(sizes.len());
    let (mut ins_acc, mut del_acc) = (0u64, 0u64);
    // the hidden runs as read so far: the run, its units and text bytes given out
    let (mut k, mut ku, mut kb) = (0usize, 0u64, 0usize);
    for s in &sizes {
        let old_off = (s.new_off + del_acc)
            .checked_sub(ins_acc)
            .ok_or(bug("hunk offsets"))?;
        // `slice` is exactly its bytes long
        let insert = if s.ins_bytes > 0 {
            rt.slice(s.new_off, s.new_off + s.ins_bytes)?
        } else {
            String::new()
        };
        let mut dt = String::with_capacity(bytes(s.del_bytes)?);
        let mut runs = Vec::with_capacity(s.del_runs);
        let mut left = s.del_units;
        while left > 0 {
            let h = t.del.get(k).ok_or(bug("hidden runs"))?;
            let take = h.len.saturating_sub(ku).min(left);
            let rest = h.text.get(kb..).ok_or(bug("hidden text"))?;
            let b = rest
                .char_indices()
                .nth(take as usize)
                .map_or(rest.len(), |(i, _)| i);
            dt.push_str(rest.split_at(b).0);
            let prov = h.prov.map(|p| add(p, ku));
            push_elem_run(&mut runs, eid(add(h.id, ku))?, take, prov_id(prov)?);
            (ku, kb, left) = (ku + take, kb + b, left - take);
            if ku >= h.len {
                (k, ku, kb) = (k + 1, 0, 0);
            }
        }
        ins_acc += s.ins_bytes;
        del_acc += dt.len() as u64;
        out.push(AppliedHunk {
            hunk: Hunk {
                start: old_off as usize,
                end: old_off as usize + dt.len(),
                insert,
            },
            inserted: Vec::with_capacity(s.ins_runs),
            deleted: runs,
        });
        deleted.push(dt);
    }
    // the inserted pieces walked again for their runs, each to the hunk whose new text holds it
    if sizes.iter().any(|s| s.ins_runs > 0) {
        let mut ins = PieceStream::new(&t.ins, &[]);
        let mut at = 0usize;
        while let Some((_, p)) = ins.next(rt, &mut walk)? {
            let (id, len, new_off) = match p {
                TouchedPiece::Ins {
                    id, len, new_off, ..
                } => (id, len, new_off),
                TouchedPiece::Del { .. } => return Err(bug("an inserted piece")),
            };
            while sizes
                .get(at)
                .is_some_and(|s| new_off >= s.new_off + s.ins_bytes)
            {
                at += 1;
            }
            let s = sizes.get(at).ok_or(bug("an inserted piece's hunk"))?;
            let h = out.get_mut(at).ok_or(bug("an inserted piece's hunk"))?;
            if new_off < s.new_off {
                return Err(bug("an inserted piece between hunks"));
            }
            push_elem_run(&mut h.inserted, eid(id)?, len, prov_id(rt.prov_of(id))?);
        }
        if ins.unsorted {
            return Err(bug("inserted pieces out of order"));
        }
    }
    Ok(Some((out, deleted)))
}

fn hunks_by_sort(rt: &RootText, t: Touch) -> R<(Vec<AppliedHunk>, Vec<String>)> {
    let mut items: Vec<((u64, usize, u64), Item)> = Vec::new();
    let mut walk = crate::rope::PieceWalk::default();
    let ins_phase = phase_guard!(AoIns);
    for (id, len) in t.ins {
        for ((cur, k, live, start, bytes), key) in rt.pieces_keyed_in(&mut walk, id, len)? {
            if live {
                items.push((
                    key,
                    Item::Ins {
                        id: cur,
                        len: k,
                        new_off: start,
                        bytes,
                    },
                ));
            }
        }
    }
    drop(ins_phase);
    let del_phase = phase_guard!(AoDel);
    for h in t.del {
        let mut text: &str = &h.text;
        for ((cur, k, live, start, _), key) in rt.pieces_keyed_in(&mut walk, h.id, h.len)? {
            if live {
                return Err(bug("a hidden element is live"));
            }
            let b = text
                .char_indices()
                .nth(k as usize)
                .map_or(text.len(), |(i, _)| i);
            let (this, rest) = text.split_at(b);
            text = rest;
            let prov = h.prov.map(|p| add(p, cur.seq - h.id.seq));
            items.push((
                key,
                Item::Del {
                    id: cur,
                    len: k,
                    new_off: start,
                    text: this.to_owned(),
                    prov,
                },
            ));
        }
    }
    drop(del_phase);
    count!(CountAoItems, items.len() as u64);
    phase!(AoSort, items.sort_by_key(|(k, _)| *k));
    span!(AoBuild);
    // each hunk's inserted bytes first (the same grouping as below), so its text is one allocation
    // of exactly its size, not grown by doubling
    let mut sizes: Vec<u64> = Vec::new();
    let mut end: Option<u64> = None;
    for (_, it) in &items {
        let (at, ins) = match it {
            Item::Ins { new_off, bytes, .. } => (*new_off, Some(*bytes)),
            Item::Del { new_off, .. } => (*new_off, None),
        };
        if end != Some(at) {
            sizes.push(0);
            end = Some(at);
        }
        if let (Some(b), Some(n)) = (ins, sizes.last_mut()) {
            *n += b;
            end = Some(at + b);
        }
    }
    let mut sizes = sizes.into_iter();
    let mut out: Vec<AppliedHunk> = Vec::with_capacity(sizes.len());
    let mut deleted: Vec<String> = Vec::new();
    let (mut ins_acc, mut del_acc) = (0u64, 0u64);
    let mut new_end: Option<u64> = None; // the current hunk's end, in the text after
    for (_, it) in items {
        let new_off = match &it {
            Item::Ins { new_off, .. } | Item::Del { new_off, .. } => *new_off,
        };
        let old_off = (new_off + del_acc)
            .checked_sub(ins_acc)
            .ok_or(bug("hunk offsets"))?;
        if new_end != Some(new_off) {
            let size = sizes.next().unwrap_or(0) as usize;
            out.push(AppliedHunk {
                hunk: Hunk {
                    start: old_off as usize,
                    end: old_off as usize,
                    insert: String::with_capacity(size),
                },
                inserted: Vec::new(),
                deleted: Vec::new(),
            });
            deleted.push(String::new());
            new_end = Some(new_off);
        }
        let h = out.last_mut().ok_or(bug("hunk"))?;
        let dt = deleted.last_mut().ok_or(bug("hunk"))?;
        match it {
            Item::Ins {
                id,
                len,
                new_off,
                bytes,
            } => {
                h.hunk.insert.push_str(&rt.slice(new_off, new_off + bytes)?);
                push_elem_run(&mut h.inserted, eid(id)?, len, prov_id(rt.prov_of(id))?);
                ins_acc += bytes;
                new_end = Some(new_off + bytes);
            }
            Item::Del {
                id,
                len,
                text,
                prov,
                ..
            } => {
                h.hunk.end += text.len();
                dt.push_str(&text);
                push_elem_run(&mut h.deleted, eid(id)?, len, prov_id(prov)?);
                del_acc += text.len() as u64;
            }
        }
    }
    Ok((out, deleted))
}

/// What the update being checked inserts, per root, ahead of the document.
#[derive(Default)]
struct Pending {
    ins: BTreeMap<(usize, RawId), u64>,
    rkids: BTreeMap<(usize, Option<RawId>), Vec<RawId>>,
}

impl Pending {
    fn right_children(&self, root: usize, p: Option<RawId>) -> impl Iterator<Item = RawId> + '_ {
        let next = p.and_then(|p| {
            self.ins
                .range(..=(root, p))
                .next_back()
                .filter(|((r, k), len)| {
                    *r == root
                        && k.agent == p.agent
                        && p.seq.saturating_add(1) < k.seq.saturating_add(**len)
                })
                .map(|_| RawId::new(p.agent, p.seq.saturating_add(1)))
        });
        self.rkids
            .get(&(root, p))
            .into_iter()
            .flatten()
            .copied()
            .chain(next)
    }

    fn has(&self, root: usize, id: RawId) -> bool {
        self.run_end(root, id).is_some()
    }

    /// The end (exclusive seq) of the update's insert holding `id`, if one does.
    fn run_end(&self, root: usize, id: RawId) -> Option<u64> {
        let ((r, k), len) = self.ins.range(..=(root, id)).next_back()?;
        let end = k.seq.saturating_add(*len);
        (*r == root && k.agent == id.agent && id.seq < end).then_some(end)
    }
}

/// The first element of `t .. t + len` that neither the root `rt` nor the update's inserts hold, or
/// `None` if they hold all of it: the per-element check `has` reads, walked by run (a root run or
/// one of the update's inserts, each skipped in one lookup), never by element, so its cost is the
/// runs it meets, not `len` (a purged insert holds any number of elements in a few bytes).
fn first_missing(
    rt: Option<&RootText>,
    pending: &Pending,
    root: usize,
    t: RawId,
    len: u64,
) -> Option<RawId> {
    let end = t.seq.saturating_add(len);
    let mut cur = t;
    while cur.seq < end {
        let next = rt
            .and_then(|rt| rt.run_end(cur))
            .or_else(|| pending.run_end(root, cur));
        match next {
            Some(e) if e > cur.seq => cur = RawId::new(t.agent, e),
            _ => return Some(cur),
        }
    }
    None
}

struct Past {
    author: AgentId,
    event: EventId,
    origin: OpOrigin,
}

impl crate::sealed::Sealed for Past {}

impl CausalPast for Past {
    fn author(&self) -> AgentId {
        self.author
    }
    fn event(&self) -> EventId {
        self.event
    }
    fn origin(&self) -> OpOrigin {
        self.origin
    }
}

/// The hook's origin for an admitted update.
#[cfg(feature = "unstable-multi-writer")]
fn origin_of(a: Admission) -> OpOrigin {
    match a {
        Admission::Client { .. } => OpOrigin::Client,
        Admission::Peer => OpOrigin::Peer,
        _ => OpOrigin::Relay,
    }
}

/// Everything an edit or an apply writes before its commit, held as one value: copy on
/// write, so staging is O(1) per field and a restore puts back exactly what was there.
/// **The one list**: a new kind of root adds its state here and
/// nowhere else, and both `edit_as` and `apply` stage and restore through it.
struct Staged {
    texts: Texts,
    ops: OpLog,
    structs: Structs,
}

impl Doc {
    /// Stage the state an edit or an apply may write (see [`Staged`]).
    fn stage(&self) -> Staged {
        Staged {
            texts: self.texts.clone(),
            ops: self.ops.clone(),
            structs: self.structs.clone(),
        }
    }

    /// Put back a staged state whole (a refusal before the commit).
    /// A refused write's state restored: nothing it staged stays, the tour included. A root whose
    /// staged state needed a tour gets one on the restored state, so a hostile update refused
    /// after a long walk can't make a replica build it again next time (once per document).
    fn restore(&mut self, s: Staged) {
        let wanted: Vec<bool> = self.texts.roots.iter().map(RootText::tour_built).collect();
        let Staged {
            texts,
            ops,
            structs,
        } = s;
        self.texts = texts;
        self.ops = ops;
        if !planted_s!(self, StagingSkipsStructs) {
            self.structs = structs;
        }
        for (rt, w) in self.texts.roots.iter_mut().zip(wanted) {
            if w && !rt.tour_built() && rt.build_tour().is_err() {
                continue;
            }
        }
    }

    /// Test builds (and `fuzzing`, for `state_digest`): the text layer as the state digests read
    /// it, without a derived tour.
    #[cfg(fuzzing)]
    fn texts_digest_form(&self) -> String {
        let mut texts = self.texts.clone();
        for r in &mut texts.roots {
            r.forget_tour();
        }
        format!("{texts:?}")
    }

    /// Test builds: a digest of the WHOLE engine state (every field `stage` holds, the graph
    /// and store, the version, the version vector and the apply position), so "a refusal
    /// changes nothing" is checked by one comparison, not a list of fields that a new root
    /// type could be missing from. (Also under `fuzzing`: the twin fuzzers' "a refused host call
    /// changes nothing", `engine::state_digest`; there the test-only fields are not in it.)
    #[cfg(fuzzing)]
    pub(crate) fn state_digest(&self) -> [u8; 32] {
        self.state_digest_store_as(|form| form)
    }

    #[cfg(fuzzing)]
    pub(crate) fn state_digest_store_as(&self, store: impl FnOnce(String) -> String) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(self.texts_digest_form().as_bytes());
        h.update(format!("{:?}", self.structs).as_bytes());
        h.update(format!("{:?}", self.ops).as_bytes());
        h.update(store(self.store.state_form()).as_bytes());
        h.update(format!("{:?}", self.reads().version()).as_bytes());
        h.update(
            format!(
                "{:?}",
                self.store.graph.version_vector_public().unwrap_or_default()
            )
            .as_bytes(),
        );
        h.update(format!("{:?}", self.store.graph.applied_through()).as_bytes());
        h.finalize().into()
    }

    /// The refusal for an op naming `id`, which isn't an element of its root: a missing
    /// dependency if this replica doesn't hold the event at all, else a bad position.
    fn not_in_root(&self, id: RawId, view: &View<'_>) -> Refusal {
        let in_update = view
            .pending
            .range(..=(id.agent, id.seq))
            .next_back()
            .is_some_and(|(_, d)| d.agent == id.agent && id.seq >= d.start && id.seq < d.end());
        if self.store.graph.has(id) || in_update {
            Refusal::BadPosition
        } else {
            match eid(id) {
                Ok(e) => Refusal::MissingDeps { missing: e },
                Err(e) => e,
            }
        }
    }

    /// Check the text ops of `runs` (in a causal order) against this document plus what the
    /// runs before them insert. Nothing changes.
    /// Returns how the causal-past check went (`ref_head`, `ref_walk`).
    ///
    /// `in_s` is the S the rule-C judge judges under, read as [`Graph::in_stable`] reads the
    /// graph's marks (`seq < mark`). The live callers (`check_decoded`, apply's recheck) pass the
    /// graph's current S, which is the entry's frame S at a live check.
    /// The judge reads S only
    /// through `in_s` and the root's in-S summaries (`s_marks`, `kids_s`, moved by the same
    /// advances); the causal queries read it too (a load's text check asks none: `causal` is
    /// false). Any other S read is a test-build plant.
    ///
    /// `causal`: true only from the multi-writer admission
    /// surface (`check_decoded_inner`, `apply_inner`; feature `unstable-multi-writer`).
    fn check_text(
        &self,
        names: &[String],
        runs: &[&EventRun],
        origin: OpOrigin,
        causal: bool,
        in_s: &dyn Fn(RawId) -> bool,
        plan: Option<&causal_plan::Plans>,
    ) -> R<FastPathHits> {
        bench_count!(CheckText, runs.len());
        let hook = self
            .config
            .hook
            .as_ref()
            .filter(|_| !matches!(origin, OpOrigin::Store | OpOrigin::Relay));
        let setup = phase_guard!(CtSetup);
        let mut hits = FastPathHits::default();
        let mut pending = Pending::default();
        let causal = causal && !planted!(self, NoCausalPastCheck);
        // the update's runs as pending changes on top of the graph, for the causal-past check
        let decoded: Vec<crate::graph::DecodedRun> = runs
            .iter()
            .map(|r| crate::graph::DecodedRun {
                agent: r.agent.get(),
                start: r.seq.get(),
                len: r.len().unwrap_or(0),
                lamport: r.lamport.get(),
                parents: r.parents.iter().map(|p| raw(*p)).collect(),
                payload: None,
                inserts: false,
                provenance: false,
                purged: false,
                merge: false,
            })
            .collect();
        let mut view = crate::graph::causal::View::of(&self.store.graph);
        for d in &decoded {
            view.pending.insert((d.agent, d.start), d);
        }
        let mut head = if causal {
            crate::graph::causal::Head::new(&self.store.graph)
        } else {
            crate::graph::causal::Head::default()
        };
        let has = |root: usize, id: RawId, pending: &Pending| {
            span!(CtHas);
            self.texts.roots.get(root).is_some_and(|rt| rt.has(id)) || pending.has(root, id)
        };
        drop(setup);
        // the runs' causal past, for a hook asking about structured keys
        // a hook's past query that failed (the capped walk past its cap: over budget; a planned
        // walk's bound fault): refused after the op
        let over: std::cell::Cell<Option<Refusal>> = std::cell::Cell::new(None);
        for (run, d) in runs.iter().zip(&decoded) {
            let run_past = if causal {
                phase!(
                    CtHeadTake,
                    head.take(&self.store.graph, d.agent, d.start, d.end(), &d.parents)
                )
            } else {
                Default::default()
            };
            // whether this run's past holds S, once checked (an unreadable lamport's decision)
            let holds: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
            let mut seq = run.seq.get();
            for (i, seg) in run.segments.iter().enumerate() {
                if seg.is_structured() || seg.is_merge() {
                    // the structured check's (engine_struct.rs); a merge has no op (its run's
                    // parents are the graph's, and E995 is admission's: graph/check.rs)
                    seq = seq.saturating_add(seg.len());
                    continue;
                }
                let names_phase = phase_guard!(CtNames);
                let name = names
                    .get(seg_root(seg)? as usize)
                    .ok_or(bug("segment root outside the table"))?;
                let root = self
                    .texts
                    .index(name)
                    .ok_or_else(|| Refusal::NoRoot { root: name.clone() })?;
                if !self.texts.is_text(root) {
                    return Err(Refusal::WrongKind { root: name.clone() });
                }
                drop(names_phase);
                let event = EventId {
                    agent: run.agent,
                    seq: Seq::new(seq),
                };
                let past = Past {
                    author: run.agent,
                    event,
                    origin,
                };
                // E199: every element an op names (origins, delete and purge targets) must be in
                // the op's own causal past, at seq granularity: a reference outside it is refused,
                // so every replica integrates the op against elements it has already placed
                let lamport_here = run.lamport.get().saturating_add(seq - run.seq.get());
                let mut in_past = |t: RawId| -> R<()> {
                    if !causal {
                        return Ok(());
                    }
                    match self.ref_in_past(
                        &view,
                        &head,
                        run_past,
                        run,
                        &d.parents,
                        seq,
                        lamport_here,
                        t,
                        &mut hits,
                        plan,
                        RefQuery::Named,
                        causal,
                        &holds,
                        in_s,
                    )? {
                        true => Ok(()),
                        false => Err(Refusal::RefNotInPast {
                            event: eid(t).unwrap_or(event),
                            spent: crate::refusal::WorkSpent::ZERO,
                        }),
                    }
                };
                match seg {
                    Segment::TextInsert(x) => {
                        let left = if let LeftOrigin::Elem(e) = x.left {
                            Some(raw(e))
                        } else {
                            None
                        };
                        let right = if let RightOrigin::Elem(e) = x.right {
                            Some(raw(e))
                        } else {
                            None
                        };
                        for r in [left, right].into_iter().flatten() {
                            if !has(root, r, &pending) {
                                return Err(self.not_in_root(r, &view));
                            }
                            in_past(r)?;
                        }
                        let side = if x.side == CSide::Left {
                            Side::Left
                        } else {
                            Side::Right
                        };
                        // Single-replica mode keeps no kids_s, and rule C
                        // can't be judged without it: a root whose kids_s is dropped refuses here, in
                        // every build, rather than admit a placement unjudged.
                        // Only a sync path left open in the mode reaches it (E1008 shuts them
                        // all); a load's replay never does (the load drops kids_s after its replay).
                        if !false
                            && !planted!(self, RuleCBeforeKidsGuard)
                            && self
                                .texts
                                .roots
                                .get(root)
                                .is_some_and(|rt| rt.kids_s_dropped())
                        {
                            return Err(bug(
                                "rule C judged with kids_s dropped (single-replica mode, outside a replay)",
                            ));
                        }
                        // The right clause and the root case are judged at P, the op's own causal past,
                        // outside a load; at a load (`causal` false) they read the replay's frame S.
                        let rulec_p = |t: RawId| -> bool {
                            if !causal || planted!(self, RuleCJudgesAtS) {
                                return in_s(t);
                            }
                            match self.ref_in_past(
                                &view,
                                &head,
                                run_past,
                                run,
                                &d.parents,
                                seq,
                                lamport_here,
                                t,
                                &mut FastPathHits::default(),
                                None,
                                RefQuery::RuleC,
                                causal,
                                &holds,
                                in_s,
                            ) {
                                Ok(b) => b,
                                Err(e) => {
                                    let first = over.take();
                                    over.set(first.or(Some(e)));
                                    false
                                }
                            }
                        };
                        // The frame's own earlier inserts as evidence: a right child of
                        // L (or of the start) the update made before this op, in its past
                        let in_frame = side == Side::Right
                            && causal
                            && !planted!(self, RuleCIgnoresPending)
                            && pending.right_children(root, left).any(&rulec_p);
                        // the left clause and the charge judged by logical collapse under
                        // `in_s` (every admitter judges with S == the entry's frame S:
                        // live, the doc's S; at a load, the replay's frame), whatever is collapsed
                        // here
                        let admit = if in_frame {
                            Some(Err(Forged::Right))
                        } else {
                            self.texts
                                .roots
                                .get(root)
                                .map(|rt| rt.admit(left, side, right, in_s, &rulec_p))
                        };
                        match admit {
                            Some(Err(Forged::Right))
                                if !planted!(self, NoForgedRight) && !planted!(self, SkipRuleC) =>
                            {
                                return Err(Refusal::ForgedRightChild { event })
                            }
                            Some(Err(Forged::Left))
                                if !planted!(self, NoForgedLeft) && !planted!(self, SkipRuleC) =>
                            {
                                return Err(Refusal::ForgedLeftChild { event })
                            }
                            _ => {}
                        }
                        if let Some(h) = hook {
                            let text: String = x
                                .content
                                .iter()
                                .filter_map(|p| {
                                    if let ContentPiece::Text(s) = p {
                                        Some(s.as_str())
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            h.check(
                                i,
                                OpView::TextInsert {
                                    root: name,
                                    text: &text,
                                },
                                &past,
                            )?;
                        }
                        phase!(
                            CtPendingIns,
                            pending
                                .ins
                                .insert((root, RawId::new(run.agent.get(), seq)), x.len)
                        );
                        if side == Side::Right {
                            pending
                                .rkids
                                .entry((root, left))
                                .or_default()
                                .push(RawId::new(run.agent.get(), seq));
                        }
                    }
                    Segment::TextDelete(x) => {
                        let t = raw(x.target.start);
                        let ok = phase!(
                            CtHas,
                            self.texts
                                .roots
                                .get(root)
                                .is_some_and(|rt| rt.has_run(t, x.target.len))
                        );
                        let missing = if ok {
                            None
                        } else {
                            let rt = self.texts.roots.get(root);
                            first_missing(rt, &pending, root, t, x.target.len)
                        };
                        if let Some(missing) = missing {
                            return Err(self.not_in_root(missing, &view));
                        }
                        // a run of one agent's events is in the past iff its last one is
                        in_past(add(t, x.target.len.saturating_sub(1)))?;
                        if let Some(h) = hook {
                            h.check(i, OpView::Other { root: name }, &past)?;
                        }
                    }
                    Segment::TextPurge(x) => {
                        for t in &x.targets {
                            let s = raw(t.start);
                            let rt = self.texts.roots.get(root);
                            let ok = rt.is_some_and(|rt| rt.has_run(s, t.len))
                                || first_missing(rt, &pending, root, s, t.len).is_none();
                            if !ok {
                                return Err(Refusal::PurgeUnknown);
                            }
                            in_past(add(s, t.len.saturating_sub(1)))?;
                        }
                        if let Some(h) = hook {
                            h.check(i, OpView::Other { root: name }, &past)?;
                        }
                    }
                    _ => {
                        return Err(Refusal::Decode(crate::codec::DecodeRefusal::UnknownField {
                            at: 0,
                        }))
                    }
                }
                if let Some(e) = over.take() {
                    return Err(e);
                }
                seq = seq.saturating_add(seg.len());
            }
        }
        Ok(hits)
    }

    /// Whether element `t` is in the causal past of event `seq` of `run` (lamport
    /// `lamport_here`). Cheap cases first: an earlier event of the same agent (its line is causal),
    /// a parent on `t`'s agent at or after it (these two read the update alone: the plan counts what
    /// they leave), a lamport at or above the op's (never in its past), an element in `in_s` (every
    /// admitted base holds S), an element this replica holds when the run's past holds the whole
    /// graph, or any element held or in an earlier run when the run was built at the head of all
    /// that (`run_past`, from [`Head`](crate::graph::causal::Head)). Then the update's plan
    /// ([`causal_plan`]): the named-target sweep for a target inside the update, one floored walk
    /// per external set for one outside it. A query the plan doesn't answer (none given, or one the
    /// update doesn't name) takes the walk, capped at the door (`MPCE-E960` past its cap) and exact
    /// at a load, which asks only about the document's own records. A target the view
    /// can't name is not in the past (`MPCE-E199`), never a cost.
    /// The check's questions about one external set share one walk
    /// ([`View::reaches_by_set`](crate::graph::causal::View::reaches_by_set)).
    ///
    /// **An unreadable lamport** (`t` compacted below its prefix's kept changes): `t` is in S, and
    /// it is decided in the past ONLY when the
    /// run's own past holds S. At the door (`door`) that is the per-content-run S check's
    /// precondition (this runs after the graph's check admitted the update; test builds check it,
    /// once per run, `holds`); at a load (the structured rules) `in_s` must hold `t`. Else typed
    /// ([`crate::graph::check::UNREAD_LAMPORT_OUTSIDE_S`]); never a stand-in 0.
    #[allow(clippy::too_many_arguments)]
    fn ref_in_past(
        &self,
        view: &crate::graph::causal::View<'_>,
        head: &crate::graph::causal::Head,
        run_past: crate::graph::causal::RunPast,
        run: &EventRun,
        parents: &[RawId],
        seq: u64,
        lamport_here: u64,
        t: RawId,
        hits: &mut FastPathHits,
        plan: Option<&causal_plan::Plans>,
        query: RefQuery,
        door: bool,
        holds: &std::cell::Cell<Option<bool>>,
        in_s: &dyn Fn(RawId) -> bool,
    ) -> R<bool> {
        span!(CuRefInPast);
        bench_count!(CausalWalkRefInPast, 1u64);
        if t.agent == run.agent.get() {
            count!(CountRefSameAgent, 1);
            return Ok(t.seq < seq);
        }
        if parents.iter().any(|p| p.agent == t.agent && p.seq >= t.seq) {
            count!(CountRefParentAgent, 1);
            return Ok(true);
        }
        // (one lookup for its lamport and whether the graph holds it)
        let Some((lt, held)) = phase!(RfLamport, view.lamport_held(t)) else {
            return Ok(false);
        };
        let Some(lt) = lt else {
            // (test-only check removed)
            if !door {
                // a load: `t` is in the cut the log starts from, and the S of every record after
                // a cut holds that cut. A record whose S doesn't is refused, never judged by
                // the document's final S
                let known = Some(in_s(t));
                let at = "a load's causal-past check";
                self.store.graph.unread_lamport_outside_s(known, at)?;
                return Ok(true);
            }
            return self.unread_ref_in_past(view, parents, lamport_here, holds);
        };
        if lt >= lamport_here {
            count!(CountRefLamport, 1);
            return Ok(false);
        }
        if in_s(t) {
            count!(CountRefStable, 1);
            return Ok(true);
        }
        let known_phase = phase_guard!(RfKnown);
        let held_covered = run_past.covers_graph && held;
        let settled =
            held_covered || (run_past.at_head && (held || head.known(&self.store.graph, t)));
        drop(known_phase);
        if settled {
            hits.ref_head += 1;
            if held_covered {
                count!(CountRefHead, 1);
            } else {
                count!(CountRefAtHead, 1);
            }
            // the shortcut answers as the walk would (test builds: every time it fires, with a
            // smaller cap so long tests stay quick; past it,
            // the walk has no answer to compare)
            #[cfg(feature = "unstable-verify-shortcuts")]
            // the published crate drops the #[cfg(test)] counter; the nested if keeps the counter's meaning
            #[allow(clippy::collapsible_if)]
            {
                let skip = verify_skipped!(self, HeadIgnoresFrontier);
                if !skip {
                    // (test-only check removed)
                    if Self::walk_to(view, None, parents, t, lt, 512) == Some(false) {
                        shortcut_disagreed!("V07");
                    }
                }
            }
            return Ok(true);
        }
        span!(CuRefWalk);
        hits.ref_walk += 1;
        count!(CountRefWalk, 1);
        // work_spent: this reference's walks count their raw pops from here
        view.take_pops();
        // a query the update doesn't name (a key query, the
        // conflicts and drops filters, a hook's) never takes the plan, so it never reads a set or
        // floors a cached walk: the capped walk answers it
        let plan = plan.filter(|_| query == RefQuery::Named);
        let planned = match plan.map(|p| (p, p.route(run.agent.get(), run.seq.get(), t, held))) {
            Some((_, (_, causal_plan::Route::Known(b)))) => Some(b),
            Some((p, (part, causal_plan::Route::Walk(k)))) => match p.reaches(
                (part, k),
                t,
                lt,
                view,
                Some(head),
                self.store.graph.weight_above,
            ) {
                Ok(a) => a,
                Err(causal_plan::WalkStop::Hole { pops, bound }) => {
                    return Err(self.causal_bound_fault(pops, bound))
                }
                Err(causal_plan::WalkStop::OffView) => {
                    return Err(Refusal::Invariant {
                        name: "a causal-past walk left the view",
                    })
                }
            },
            Some((_, (_, causal_plan::Route::NoRun))) => return Err(self.plan_no_run()),
            Some((_, (_, causal_plan::Route::Fallback))) | None => None,
        };
        if let Some(a) = planned {
            // work_spent: the planned walk's raw pops count as the capped walk's do
            self.refusals.add_walk_pops(view.take_pops());
            // the plan answers as the unsplit walk would (test builds:
            // every planned answer, against the walk without the plan where it answers within its
            // smaller cap)
            #[cfg(feature = "unstable-verify-shortcuts")]
            // the published crate drops the #[cfg(test)] counter; the nested if keeps the counter's meaning; also guards an edition bump, where clippy collapses if-let chains
            #[allow(clippy::collapsible_if)]
            {
                let skip = verify_skipped!(self, LineJumpSkipsExternal);
                if !skip {
                    if let Some(b) = Self::walk_to(view, None, parents, t, lt, 512) {
                        // (test-only check removed)
                        if a != b {
                            shortcut_disagreed!("V08");
                        }
                    }
                }
            }
            return Ok(a);
        }
        if query == RefQuery::RuleC {
            count!(CountRulecWalk, 1);
            let of = (run.agent.get(), run.seq.get());
            let r = view.reaches_by_set(of, parents, t, Some(head), in_s);
            let pops = view.take_pops();
            count!(CountRefWalkPops, pops);
            count!(CountRulecWalkPops, pops);
            bench_count!(RulecPWalk, pops);
            self.refusals.add_walk_pops(pops);
            return r.ok_or(Refusal::Invariant {
                name: "rule C's exact walk left the view",
            });
        }
        // the door's walk is capped. A load of the document's own records walks as far as it must:
        // it asks again what the door answered with no walk when the op was made at the head. Its
        // questions about one run share one walk
        let of = (run.agent.get(), run.seq.get());
        let r = if door {
            Self::walk_to(view, Some(head), parents, t, lt, CAUSAL_WALK_CAP)
        } else {
            view.reaches_once(of, parents, t, Some(head), in_s)
        };
        let pops = view.take_pops();
        self.refusals.add_walk_pops(pops);
        // the agent-line jump changes the walk's length, never its answer (test builds: every
        // walk, against the walk without it where that one
        // answers within its smaller cap)
        #[cfg(feature = "unstable-verify-shortcuts")]
        // the published crate drops the #[cfg(test)] counter; the nested if keeps the counter's meaning; also guards an edition bump, where clippy collapses if-let chains
        #[allow(clippy::collapsible_if)]
        {
            let skip = verify_skipped!(self, LineJumpSkipsExternal);
            if !skip {
                if let (Some(a), Some(b)) = (r, Self::walk_to(view, None, parents, t, lt, 512)) {
                    // (test-only check removed)
                    if a != b {
                        shortcut_disagreed!("V09");
                    }
                }
            }
        }
        r.ok_or(Refusal::Budget {
            needed: CAUSAL_WALK_CAP,
            spent: crate::refusal::WorkSpent::ZERO,
        })
    }

    fn plan_no_run(&self) -> Refusal {
        self.refusals.walk_over_budget();
        Refusal::Invariant {
            name: causal_plan::PLAN_NO_RUN,
        }
    }

    /// A planned causal-past walk past `|E| + 2W` pops (`bound`): a bound fault (or a
    /// desync between W and the graph), never the sender's cost: typed, counted
    /// (`Meter::walk_over_budget`), and in test builds a panic.
    fn causal_bound_fault(&self, pops: u64, bound: u64) -> Refusal {
        self.refusals.walk_over_budget();
        let _ = (pops, bound);
        Refusal::Invariant {
            name: causal_plan::CAUSAL_BOUND_FAULT,
        }
    }

    /// The placement cap of an update of `wire_bytes`; 0: none (a test-only bug).
    #[cfg(feature = "unstable-multi-writer")]
    fn place_cap(&self, wire_bytes: u64) -> u64 {
        // (test-only check removed)
        if planted!(self, NoPlaceWalkCap) {
            0
        } else {
            place_walk_cap(wire_bytes)
        }
    }

    /// Whether the placement walk is charged as it runs, not up front: test-only variants that read
    /// the replica's own representation.
    #[cfg(feature = "unstable-multi-writer")]
    fn place_charged_as_walked(&self) -> bool {
        false || self.texts.roots.iter().any(|r| r.per_step())
    }

    /// `run` alone in an update, against the text placements' limit: its charge and the cap, where
    /// the charge is over it (equal is within). The one measure of a run: `split_for_placement` cuts
    /// by it and the check judges by it, so a run the encoder makes is never over it.
    ///
    /// The bytes are the run's PURGED encoding: every text insert's content one
    /// `ContentPiece::Purged` of its length, the fewest bytes any later purge can leave it (a purge
    /// erases text insert content only, structure and meta untouched: store/purge.rs `erase_body`;
    /// one Purged piece encodes in no more bytes than any mix of Text and Purged pieces).
    ///
    /// A run whose inserts fit at zero bytes is not encoded. `limits`: the writer's own, under which
    /// the encoding must read back (`MPCE-E980`); none: the bytes alone (the same ones).
    #[cfg(feature = "unstable-multi-writer")]
    fn run_over_place(
        &self,
        names: &[String],
        run: &EventRun,
        limits: Option<&Limits>,
    ) -> R<Option<(u64, u64)>> {
        let inserts = insert_segments(&run.segments);
        if place_fits(inserts, 0) {
            return Ok(None);
        }
        let mut least = wire_form(run.clone());
        if !false {
            for seg in &mut least.segments {
                let len = seg.len();
                if let Segment::TextInsert(x) = seg {
                    x.content = vec![ContentPiece::Purged(len)];
                }
            }
        }
        let body = body_of(names, vec![least])?;
        let bytes = match limits {
            Some(l) => encode::update(&body, l)
                .map_err(|e| self.too_large(e))?
                .as_bytes()
                .len(),
            None => encode::update_unchecked(&body).len(),
        };
        Ok(self.place_measure(inserts, bytes))
    }

    /// THE measure of a run against the text placements' limit, from its purged encoding's
    /// length `encoded`: `None` where its `inserts` fit (equal is within), else its charge and
    /// the cap. Every measure of a run goes through here: `Doc::run_over_place` (the check, and
    /// the old split, the oracle) and [`Doc::fits_in_place`] / [`Doc::fits_cloned`] (the split
    /// the writer ships), so a plant on the measure reaches each of them.
    fn place_measure(&self, inserts: u64, encoded: usize) -> Option<(u64, u64)> {
        let bytes =
            (encoded as u64).saturating_sub(u64::from(planted!(self, RunMeasuredOneByteShort)));
        (!place_fits(inserts, bytes)).then(|| {
            (
                inserts.saturating_mul(crate::rope::place_seg_bound()),
                place_walk_cap(bytes),
            )
        })
    }

    /// Each of `runs` (its roots in `names`) alone within the text placements' limit
    /// ([`Doc::run_over_place`]), or `MPCE-E997` with limit [`PLACE_RUN_LIMIT`] at the first that
    /// isn't: the parts an update is split into hold whole runs, so no split helps it.
    #[cfg(feature = "unstable-multi-writer")]
    fn place_run_limit<'a>(
        &self,
        names: &[String],
        runs: impl Iterator<Item = &'a EventRun>,
    ) -> R<()> {
        if planted!(self, NoPlaceWalkCap) || self.place_charged_as_walked() || false {
            return Ok(());
        }
        for r in runs {
            if let Some((value, max)) = self.run_over_place(names, r, None)? {
                return Err(Refusal::CausalCheckOverLimit {
                    limit: PLACE_RUN_LIMIT,
                    value,
                    max,
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
        }
        Ok(())
    }

    /// The text placements' limit (`MPCE-E997`, [`PLACE_LIMIT`]): the text inserts of `runs` at
    /// `place_seg_bound` each, the most any receiver could charge them, against the placement cap
    /// of the update's `wire_bytes`. A function of the update alone, so the same on every replica.
    /// The check asks it of the whole frame, before its first walk; `apply` asks it of the new runs.
    /// The encoder cuts by the same count (`place_fits`), so no frame it makes is refused.
    ///
    /// A request of several parts (`check_update_parts`: `parts`, each `part_bytes` long) is judged
    /// PART BY PART, as its parts are judged delivered one at a time: each part's charge against the
    /// cap of that part's own bytes, refused at the first part over. Never on the merged frame: the
    /// cap's floor would count once for every part, so the encoder's own parts (each within
    /// `place_fits`) would be refused together. Not the parts' caps summed either: a dense part
    /// could draw on a sparse one's, which no delivery one at a time allows.
    #[cfg(feature = "unstable-multi-writer")]
    fn place_limit(
        &self,
        runs: &[EventRun],
        parts: &[Vec<PartRange>],
        part_bytes: &[u64],
        wire_bytes: u64,
    ) -> R<()> {
        // a test-only plant (never shipped) skips this cap check, so a frame over its
        // frame-only bound is admitted (place_wide_release's refused-alike row must go red at
        // its refused assert alone)
        let cap = self.place_cap(wire_bytes);
        if cap == 0 || self.place_charged_as_walked() || false {
            return Ok(());
        }
        let over = if placed_by_part(part_bytes) {
            causal_groups(runs, parts)
                .iter()
                .zip(part_bytes)
                .map(|(g, &b)| (place_charge(g.iter().copied()), part_walk_cap(b)))
                .find(|(value, max)| value > max)
        } else {
            Some((place_charge(runs.iter()), cap)).filter(|(value, max)| value > max)
        };
        let Some((value, max)) = over else {
            return Ok(());
        };
        Err(Refusal::CausalCheckOverLimit {
            limit: PLACE_LIMIT,
            value,
            max,
            spent: crate::refusal::WorkSpent::ZERO,
        })
    }

    /// The causal-past check's plans for an update carrying `runs` (every run of it, held here or
    /// not), part by part when it came as a request of several (`parts`, each part's runs as
    /// `(agent, start, end)`; empty: one part): `None` when a test turns the check off. Past a limit:
    /// `MPCE-E997`, the same on every replica (the counts read the update alone).
    #[cfg(feature = "unstable-multi-writer")]
    fn causal_plan(
        &self,
        runs: &[EventRun],
        parts: &[Vec<PartRange>],
    ) -> R<Option<causal_plan::Plans>> {
        // test-only bug: the walk and its cap
        // (`MPCE-E960` past 4,096 pops per reference), no plan and no limits
        if planted!(self, NoCausalPastCheck) || false {
            return Ok(None);
        }
        let groups = causal_groups(runs, parts);
        let plans = match causal_plan::Plans::build(&groups) {
            Ok(p) => p,
            Err(o) => {
                return Err(Refusal::CausalCheckOverLimit {
                    limit: o.limit,
                    value: o.value,
                    max: o.max,
                    spent: crate::refusal::WorkSpent::ZERO,
                })
            }
        };
        self.door_p(&groups)?;
        Ok(Some(plans))
    }

    /// The plans of a TRIMMED body, for routing its references only: built with no limit, since the
    /// limits counted the whole frame before the trim. A trimmed body can
    /// count more than its frame (dropping an in-update ancestor can split a set), so a limit read
    /// from it would make the verdict depend on this replica's cut.
    #[cfg(feature = "unstable-multi-writer")]
    fn causal_plan_routing(
        &self,
        runs: &[EventRun],
        parts: &[Vec<PartRange>],
    ) -> R<Option<causal_plan::Plans>> {
        if planted!(self, NoCausalPastCheck) || false {
            return Ok(None);
        }
        let groups = causal_groups(runs, parts);
        // unlimited: a limit never refuses here, so an `Err` is a bug, typed. A test-only
        // bug: the routing plan applies the limits again
        let unlimited = !false;
        causal_plan::Plans::build_with(&groups, unlimited)
            .map(Some)
            .map_err(|_| Refusal::Invariant {
                name: "a routing plan refused a limit",
            })
    }

    /// P at the door: per part, the distinct external sets of its content
    /// runs by the one set-key function, "held" meaning outside the part, frame-only:
    /// the encoder's count of that part, which it cut on (the equality row), at
    /// every receiver. Past `P_MAX`: `MPCE-E997` naming `P`. A test-only plant
    /// counts every parent held, so the door's keys drift from the encoder's.
    #[cfg(feature = "unstable-multi-writer")]
    fn door_p(&self, groups: &[Vec<&EventRun>]) -> R<()> {
        let lifted = false;
        for group in groups {
            let p = self.door_p_count(group);
            if p > causal_plan::P_MAX && !lifted {
                return Err(Refusal::CausalCheckOverLimit {
                    limit: "P",
                    value: p,
                    max: causal_plan::P_MAX,
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
        }
        Ok(())
    }

    /// P of one part at the door: the distinct sets of `door_p_keys`' content runs, by
    /// [`causal_plan::p_count`] (linear along a fold). Test builds: checked
    /// against the materialized keys (the oracle) on every part of at most `P_ORACLE_RUNS` runs,
    /// the count of checks kept (`P_ORACLE_CHECKED`); a difference panics.
    #[cfg(feature = "unstable-multi-writer")]
    fn door_p_count(&self, group: &[&EventRun]) -> u64 {
        let held = door_p_held(group);
        causal_plan::p_count(group.iter().copied(), &held, &self.store.graph.pset_key)
    }

    /// [`Doc::ref_in_past`] at the door, for a target whose lamport can't be read (compacted below
    /// its prefix's kept changes, so in S): in the past, since the run's own past holds S. That is
    /// the door's precondition; test builds check it, once per run (`holds`).
    fn unread_ref_in_past(
        &self,
        view: &crate::graph::causal::View<'_>,
        parents: &[RawId],
        lamport_here: u64,
        holds: &std::cell::Cell<Option<bool>>,
    ) -> R<bool> {
        bench_count!(CausalWalkUnreadRefInPast, 1u64);
        if false {
            return Ok(lamport_here > 0);
        }
        let g = &self.store.graph;
        let known = if !test_build!() {
            Some(true)
        } else {
            match holds.get() {
                Some(h) => Some(h),
                None => {
                    let h = view.past_holds_s(parents);
                    if let Some(x) = h {
                        holds.set(Some(x));
                    }
                    h
                }
            }
        };
        g.unread_lamport_outside_s(known, "the door's causal-past check")?;
        Ok(true)
    }

    /// Whether `t` (lamport `lt`) is in the causal closure of `parents`: the walk, as
    /// `View::reaches`, visiting at most `cap` changes (`None` past it, or off the view). With
    /// `head`, a pure-line change of another agent than `t`'s hands the walk to its agent's
    /// nearest change below that isn't pure-line (`Head::line_jump`): a long line of one
    /// agent's consecutive changes costs O(log), not a step per change.
    fn walk_to(
        view: &crate::graph::causal::View<'_>,
        head: Option<&crate::graph::causal::Head>,
        parents: &[RawId],
        t: RawId,
        lt: u64,
        cap: u64,
    ) -> Option<bool> {
        let mut seen: BTreeSet<(u64, u64)> = BTreeSet::new();
        let mut stack = parents.to_vec();
        let mut pops = 0u64;
        while let Some(x) = stack.pop() {
            pops += 1;
            view.add_pop();
            count!(CountRefWalkPops, 1);
            if pops > cap {
                return None;
            }
            if x.agent == t.agent {
                if x.seq >= t.seq {
                    return Some(true);
                }
                continue;
            }
            let c = view.change_of(x)?;
            // an unreadable lamport is compacted deep: a leaf that can't reach `t` (whose lamport
            // was read, so it isn't deep; the compacted part is causally closed)
            if c.lamport_at(x.seq).is_none_or(|l| l <= lt) {
                continue;
            }
            if seen.insert((c.agent, c.start)) {
                match head.and_then(|h| h.line_jump(view.graph, &c)) {
                    Some(j) => stack.push(j),
                    None => stack.extend_from_slice(c.parents),
                }
            }
        }
        Some(false)
    }

    /// Integrate `run` (checked) into the text layer and the op log. `names` is its body's
    /// root table.
    fn integrate_run(&mut self, names: &[String], run: &EventRun, t: &mut Touched) -> R<()> {
        let agent = run.agent.get();
        let mut seq = run.seq.get();
        let mut wire = if self.resident {
            Some(phase!(IntOpLog, wire_form(run.clone())))
        } else {
            None
        };
        for (i, seg) in run.segments.iter().enumerate() {
            // a merge has no op: nothing to integrate (its run's parents are the graph's)
            if seg.is_merge() {
                // test-only bug: a merge that hides the first text root's first scalar
                if planted!(self, MergeTouchesState) && self.texts.is_text(0) {
                    let first = self
                        .texts
                        .roots
                        .first()
                        .and_then(|rt| rt.live_pieces(0, 1).ok())
                        .and_then(|ps| ps.into_iter().next());
                    if let Some(p) = first {
                        self.hide(0, p.id, p.len, t)?;
                    }
                }
                seq = seq.saturating_add(seg.len());
                continue;
            }
            let name = names
                .get(seg_root(seg)? as usize)
                .ok_or(bug("segment root outside the table"))?;
            let root = self.texts.index(name).ok_or(bug("a checked root"))?;
            let root32 = u32::try_from(root).map_err(|_| bug("root index"))?;
            if let Some(wseg) = wire.as_mut().and_then(|w| w.segments.get_mut(i)) {
                set_root(wseg, root32);
            }
            match seg {
                Segment::TextInsert(x) => {
                    let first = RawId::new(agent, seq);
                    let (parent, side) = match (x.side, x.left, x.right) {
                        (CSide::Right, LeftOrigin::Elem(e), _) => (Some(raw(e)), Side::Right),
                        (CSide::Right, LeftOrigin::Start, _) => (None, Side::Right),
                        (CSide::Left, _, RightOrigin::Elem(e)) => (Some(raw(e)), Side::Left),
                        (CSide::Left, _, RightOrigin::End) => {
                            return Err(bug("a left child of the end"))
                        }
                    };
                    let ro = match x.right {
                        RightOrigin::Elem(e) => Some(raw(e)),
                        RightOrigin::End => None,
                    };
                    let seg = Seg {
                        first,
                        parent,
                        side,
                        ro,
                        pieces: pieces_of(x)?,
                    };
                    self.texts
                        .roots
                        .get_mut(root)
                        .ok_or(bug("root index"))?
                        .integrate(&seg)?;
                    if !t.quiet {
                        t.root(root).ins.push((first, x.len));
                    }
                    t.note_new(first, x.len);
                }
                Segment::TextDelete(x) => {
                    self.hide(root, raw(x.target.start), x.target.len, t)?;
                }
                Segment::TextPurge(x) => {
                    for tg in &x.targets {
                        self.hide(root, raw(tg.start), tg.len, t)?;
                    }
                    if self.resident && !planted!(self, PurgeKeepsText) {
                        self.erase_ops(root, &x.targets)?;
                    }
                }
                s if s.is_structured() => {
                    let lamport = run
                        .lamport
                        .get()
                        .saturating_add(seq.saturating_sub(run.seq.get()));
                    self.integrate_struct(root, RawId::new(agent, seq), lamport, s, t)?;
                }
                _ => return Err(bug("a segment kind this engine doesn't know")),
            }
            seq = seq.saturating_add(seg.len());
        }
        if let Some(wire) = wire {
            phase!(
                IntOpLog,
                self.ops
                    .insert(RawId::new(agent, run.seq.get()), Arc::new(wire))
            );
        }
        Ok(())
    }

    /// Hide `id .. id + len` of root `root`, noting what was live before the change.
    fn hide(&mut self, root: usize, id: RawId, len: u64, t: &mut Touched) -> R<()> {
        span!(IntHide);
        for (s, n, new) in t.split_new(id, len) {
            let rt = self.texts.roots.get_mut(root).ok_or(bug("root index"))?;
            // a load's quiet sink: the same hide, no `Hidden` built and no text copied
            if t.quiet {
                rt.hide_quiet(s, n)?;
                continue;
            }
            let hid = rt.hide(s, n)?;
            if !new {
                t.root(root).del.extend(hid);
            } else {
                t.root(root);
            }
        }
        Ok(())
    }

    /// Erase the content of `targets` of root `root` in the op log.
    fn erase_ops(&mut self, root: usize, targets: &[IdRun]) -> R<()> {
        let root32 = u32::try_from(root).map_err(|_| bug("root index"))?;
        // every op run a target reaches, with the targets' seq ranges in it: each run is rewritten
        // once, for all of them (a target per piece of one long run would copy it per piece)
        let mut hits: BTreeMap<RawId, Vec<(u64, u64)>> = BTreeMap::new();
        for tg in targets {
            let (a, s) = (tg.start.agent.get(), tg.start.seq.get());
            let end = s.saturating_add(tg.len);
            let from = match self.ops.floor(&RawId::new(a, s)) {
                Some((k, _)) if k.agent == a => k,
                _ => RawId::new(a, s),
            };
            for (k, _) in self
                .ops
                .range_from(&from)
                .take_while(|(k, _)| k.agent == a && k.seq < end)
            {
                hits.entry(*k).or_default().push((s, end));
            }
        }
        for (k, mut ranges) in hits {
            ranges.sort_unstable();
            let ranges = merge_ranges(ranges);
            self.ops.update(&k, |run| {
                let run = Arc::make_mut(run);
                let mut seq = run.seq.get();
                // the ranges are sorted and apart, the segments in seq order: one pass
                let mut i = 0;
                for seg in &mut run.segments {
                    let n = seg.len();
                    let seg_end = seq.saturating_add(n);
                    while ranges.get(i).is_some_and(|r| r.1 <= seq) {
                        i += 1;
                    }
                    if let Segment::TextInsert(x) = seg {
                        if x.root == root32 {
                            let local: Vec<(u64, u64)> = ranges[i..]
                                .iter()
                                .take_while(|r| r.0 < seg_end)
                                .map(|r| (r.0.max(seq) - seq, r.1.min(seg_end) - seq))
                                .collect();
                            if !local.is_empty() {
                                x.content = erase_ranges(&x.content, &local);
                            }
                        }
                    }
                    seq = seg_end;
                }
            });
        }
        Ok(())
    }

    /// The hunks of a change from what it touched, root by root.
    fn applied_of(
        &self,
        t: Touched,
        before: &BTreeMap<usize, (String, Vec<RawId>)>,
    ) -> R<Vec<Applied>> {
        Ok(self.applied_with_deleted(t, before)?.0)
    }

    /// [`Doc::applied_of`], with the text each text hunk deleted, in hunk order.
    fn applied_with_deleted(
        &self,
        t: Touched,
        before: &BTreeMap<usize, (String, Vec<RawId>)>,
    ) -> R<(Vec<Applied>, Vec<String>)> {
        let _ = before;
        let mut out = Vec::new();
        let mut deleted = Vec::new();
        let Touched {
            order,
            mut by_root,
            sgroups,
            ..
        } = t;
        let mut groups = sgroups.into_iter().peekable();
        let n = order.len();
        for (i, r) in order
            .into_iter()
            .map(Some)
            .chain(std::iter::once(None))
            .enumerate()
        {
            // the structured runs made before text root i was first touched
            while let Some((sr, _, ops)) = groups.next_if(|g| g.1 <= i || i >= n) {
                let root = self.texts.name(sr)?.to_owned();
                out.push(match ops {
                    Ops::List(ops) => Applied::List { root, ops },
                    Ops::Map(ops) => Applied::Map { root, ops },
                });
            }
            let Some(r) = r else { break };
            if !self.texts.is_text(r) {
                continue;
            }
            let touch = by_root.remove(&r).unwrap_or_default();
            let rt = self.texts.roots.get(r).ok_or(bug("root index"))?;
            let (hunks, del) = hunks_of(rt, touch)?;
            if !hunks.is_empty() {
                out.push(Applied::Text {
                    root: self.texts.name(r)?.to_owned(),
                    hunks,
                });
                deleted.extend(del);
            }
        }
        Ok((out, deleted))
    }

    /// Texts before a change, for the test-only `HunksByDiff` bug only (empty otherwise).
    fn texts_before(&self) -> BTreeMap<usize, (String, Vec<RawId>)> {
        BTreeMap::new()
    }

    /// The runs of the changes starting at `keys`, as one update, from the resident op log
    /// (`MPCE-E263` when it isn't resident: never a partial state).
    fn encode_runs(&self, keys: impl Iterator<Item = RawId>) -> R<Canonical> {
        if !self.resident && !planted!(self, PartialEncode) {
            return Err(Refusal::HistoryNotResident);
        }
        let mut runs = Vec::new();
        for k in keys {
            match self.ops.get(&k) {
                Some(r) => runs.push((**r).clone()),
                None if planted!(self, PartialEncode) => {}
                None => return Err(bug("a change without its ops")),
            }
        }
        let body = body_of(&self.texts.names, runs)?;
        sender_causal_check(&body, &self.store.graph.pset_key)?;
        let frame = encode::update(&body, &self.config.limits).map_err(outbound)?;
        sender_place_check(&body, &frame)?;
        Ok(frame)
    }

    fn records_runs(
        &self,
        src: &dyn RecordSource,
        keys: Option<&BTreeSet<RawId>>,
    ) -> R<Vec<EventRun>> {
        bench_tag!("Doc::records_runs");
        if src.len() != self.store.index().len() as u64 {
            return Err(Refusal::LoadCheck {
                record: RecordIndex(src.len().min(self.store.index().len() as u64)),
            });
        }
        // which records hold the changes asked for (none before a checkpoint: that history is
        // compacted away, never encoded in part)
        let base = self.history_base();
        if base > ApplyPos::ZERO {
            let compacted = match keys {
                None => true,
                Some(ks) => ks
                    .iter()
                    .any(|k| self.store.graph.entry_of(*k).is_none_or(|e| e.at <= base)),
            };
            if compacted {
                return Err(Refusal::HistoryCompacted);
            }
        }
        if keys.is_some_and(|ks| ks.iter().any(|k| self.store.graph.compacted(*k))) {
            return Err(Refusal::HistoryCompacted);
        }
        // the records to read: every log record, or only those holding the changes asked for
        // (found by position, a binary search each: no pass over the whole index)
        let records: Vec<RecordIndex> = match keys {
            None => self
                .store
                .changes_after(ApplyPos::ZERO)
                .map(|(j, _)| j)
                .collect(),
            Some(ks) => {
                let want: BTreeSet<ApplyPos> = ks
                    .iter()
                    .map(|k| {
                        self.store
                            .graph
                            .entry_of(*k)
                            .map(|e| e.at)
                            .ok_or(bug("a change without its entry"))
                    })
                    .collect::<R<_>>()?;
                want.into_iter()
                    .filter_map(|at| self.store.record_at(at))
                    .collect()
            }
        };
        let pending = self.store.pending().clone();
        let mut out = Vec::new();
        for j in records {
            let mut rec = self.store.read(src, j.0 as usize)?;
            if !pending.is_empty() && !planted!(self, IgnorePendingPurge) {
                crate::store::purge::erase_record(&mut rec, &pending);
            }
            let Some(body) = store::log_body(rec.body) else {
                return Err(bug("a change position without its log record"));
            };
            for run in body.runs {
                if keys.is_some_and(|ks| !ks.contains(&RawId::new(run.agent.get(), run.seq.get())))
                {
                    continue;
                }
                let mut w = wire_form(run);
                for s in w.segments.iter_mut().filter(|s| !s.is_merge()) {
                    let name = body
                        .roots
                        .get(seg_root(s)? as usize)
                        .ok_or(bug("segment root outside the table"))?;
                    set_root(
                        s,
                        u32::try_from(self.texts.index(name).ok_or(bug("a loaded root"))?)
                            .map_err(|_| bug("root"))?,
                    );
                }
                out.push(w);
            }
        }
        Ok(out)
    }

    /// The runs read from the store as one canonical update.
    fn encode_from(&self, src: &dyn RecordSource, keys: Option<&BTreeSet<RawId>>) -> R<Canonical> {
        let runs = self.records_runs(src, keys)?;
        let body = body_of(&self.texts.names, runs)?;
        sender_causal_check(&body, &self.store.graph.pset_key)?;
        let frame = encode::update(&body, &self.config.limits).map_err(outbound)?;
        sender_place_check(&body, &frame)?;
        Ok(frame)
    }

    fn encode_parts_from(
        &self,
        src: &dyn RecordSource,
        keys: Option<&BTreeSet<RawId>>,
        limits: &Limits,
    ) -> R<Vec<Canonical>> {
        let runs = self.records_runs(src, keys)?;
        cut_parts_keyed(&self.texts.names, runs, limits, &self.store.graph.pset_key)
    }

    /// Which way this replica's checks of the updates it applied went: each fast path's count and
    /// its fallback's, read by the benchmarks; not part of the interface.
    #[doc(hidden)]
    pub fn fast_path_hits(&self) -> FastPathHits {
        self.store.graph.hits
    }

    /// Whether the history is resident.
    pub fn is_history_resident(&self) -> bool {
        self.resident
    }

    /// Whether a commit failed after the store's append (MPCE-E990): every call but drop refuses
    /// E990 from then on. The host reads nothing more: it drops the document and reloads it from
    /// the records it holds. In a release build the history reads
    /// (`version`, `version_vector`, `next_seq`, `applied_through`, `doc_bytes`,
    /// `unsettled_records`, `unsettled_runs`) name the state before the failed call, what such a
    /// reload reaches; debug builds panic on any of them.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.is_some()
    }

    /// A digest of the replicated state a reload must restore: every text
    /// root's text, the version (the graph's frontier) and S. RESIDENT-FREE: never the op log or
    /// any other residency, so a live document and its reload digest equal; a structured root's
    /// content is not in it. (Test builds' `state_digest_of_state` is residency-sensitive.) The
    /// hidden-span summary (`RootText.hidden`) is not in it either: a derived index, a cache over
    /// the text layer like the op log's residency, full on a live document and possibly partial
    /// after a load; its own guard is the SOUND check (every kept span inside a recounted span).
    ///
    /// After `MPCE-E990` (`Doc::is_poisoned`) the digest matches no document's, live or reloaded, of
    /// any shape: a poisoned document hashes
    /// `DIGEST_DOMAIN_POISONED` before anything else. That tag is domain-separated: it starts with
    /// byte 0xFF, which no UTF-8 text holds, and everything else this digest hashes is UTF-8 text,
    /// so no document's input can begin with it. The host reads nothing more; it drops the document
    /// and reloads it.
    pub fn state_digest_resident_free(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        let marked = self.poisoned.is_some();
        if marked {
            h.update(DIGEST_DOMAIN_POISONED);
        }
        for r in &self.schema.roots {
            if r.kind == crate::schema::RootKind::Text {
                h.update(format!("{}={:?};", r.name, ReadText::text(self, &r.name)).as_bytes());
            }
        }
        h.update(format!("{:?}", self.reads().version()).as_bytes());
        h.update(format!("{:?}", self.store.graph.stable_frontier()).as_bytes());
        h.finalize().into()
    }

    /// Drop the resident history: the op log goes, and only the steady state
    /// stays. The encoders without `_from` then refuse with `MPCE-E263`; the
    /// `_from` forms read the host's store. A loaded document starts this way.
    pub fn evict_history(&mut self) {
        self.ops = OpLog::default();
        self.resident = false;
    }

    /// The change starts of `agent` from the change holding `seq` on (from the graph).
    #[cfg(feature = "unstable-multi-writer")]
    fn changes_from(&self, agent: u64, seq: u64) -> Vec<RawId> {
        let Some(log) = self.store.graph.agents.get(&agent) else {
            return Vec::new();
        };
        let i = log.entries.partition_point(|e| e.end() <= seq);
        log.entries
            .iter_from(i)
            .map(|e| RawId::new(agent, e.start))
            .collect()
    }

    /// The changes a peer at version vector `remote` lacks (its first IDs), and its limits
    /// hint: `remote` is a kind-2 vector (no hint) or one kind-4 part covering the whole ID
    /// space.
    #[cfg(feature = "unstable-multi-writer")]
    fn diff_keys(&self, remote: Untrusted<'_>) -> R<(BTreeSet<RawId>, Option<LimitsHint>)> {
        if remote.0.get(5) == Some(&VV_RANGE_KIND) {
            return self.diff_keys_parts(&[remote]);
        }
        let vv = Codec::decode_version_vector(remote, &self.config.limits)
            .map_err(|e| vv_refusal(e, 0))?;
        let part = VvPart::new(AgentId::new(1).ok_or(bug("agent 1"))?, None, vv, None)
            .ok_or(bug("a vector is the whole space's part"))?;
        let mut keys = BTreeSet::new();
        self.diff_part(&part, &mut keys)?;
        Ok((keys, None))
    }

    /// [`Doc::diff_keys`] for a peer's vector in kind-4 parts: decoded each under this host's
    /// `Limits::vv_part_limit` (over it, or a hint over its fixed size: `MPCE-E984`), in order,
    /// covering the ID space from agent 1 exactly (else `NonCanonical`), every part with the same
    /// hint (else `NonCanonical`). The walk per part is a merge of its entries with this
    /// document's agents in its range: O(entries + own agents in range) per part, O(own agents)
    /// for the whole cover.
    #[cfg(feature = "unstable-multi-writer")]
    fn diff_keys_parts(&self, parts: &[Untrusted<'_>]) -> R<(BTreeSet<RawId>, Option<LimitsHint>)> {
        let cover = || Refusal::Decode(crate::codec::DecodeRefusal::NonCanonical { at: 0 });
        let mut keys = BTreeSet::new();
        let mut next_lo = Some(1u64);
        let mut hint = None;
        for (k, p) in parts.iter().enumerate() {
            let part =
                Codec::decode_vv_part(*p, &self.config.limits).map_err(|e| vv_refusal(e, k))?;
            if next_lo != Some(part.lo().get()) || (k > 0 && hint != part.hint()) {
                return Err(cover());
            }
            hint = part.hint();
            next_lo = part.hi().map(AgentId::get);
            self.diff_part(&part, &mut keys)?;
        }
        if next_lo.is_some() {
            return Err(cover());
        }
        Ok((keys, hint))
    }

    /// Add to `keys` the changes a peer lacks in `part`'s range: a merge of the part's sorted
    /// entries with this document's agents from `lo` (a range query) up to `hi`.
    #[cfg(feature = "unstable-multi-writer")]
    fn diff_part(&self, part: &VvPart, keys: &mut BTreeSet<RawId>) -> R<()> {
        let theirs = part.entries().as_slice();
        let mut j = 0usize;
        let hi = part.hi().map(AgentId::get);
        for (a, log) in self.store.graph.agents.range_from(&part.lo().get()) {
            if hi.is_some_and(|h| *a >= h) {
                break;
            }
            while theirs.get(j).is_some_and(|(b, _)| b.get() < *a) {
                j += 1;
            }
            let have = match theirs.get(j) {
                Some((b, s)) if b.get() == *a => s.get(),
                _ => 0,
            };
            if log.next_seq() > have && self.store.graph.compacted(RawId::new(*a, have)) {
                return Err(Refusal::HistoryCompacted);
            }
            if log.next_seq() > have {
                keys.extend(self.changes_from(*a, have));
            }
        }
        // a tiered agent's events are all compacted: a peer lacking any is resynced from state
        for (a, f) in self.store.graph.floor.range_from(&part.lo().get()) {
            if hi.is_some_and(|h| *a >= h) {
                break;
            }
            let have = theirs
                .binary_search_by_key(a, |(b, _)| b.get())
                .ok()
                .and_then(|i| theirs.get(i))
                .map_or(0, |(_, s)| s.get());
            if f.next > have {
                return Err(Refusal::HistoryCompacted);
            }
        }
        Ok(())
    }

    /// The limits a diff is cut under: this host's own, or, for a requester that sent a hint,
    /// field by field (`frame_bytes`, `events_per_update`, `agents_per_relay`) the smaller of
    /// its own and the hint's, the hint first raised to `Limits::FLOOR`. So an untrusted hint can
    /// make the cut no finer than a FLOOR cut, and
    /// never coarser than this host's own.
    #[cfg(feature = "unstable-multi-writer")]
    fn cut_limits(&self, hint: Option<LimitsHint>) -> Limits {
        let own = self.config.limits;
        let Some(h) = hint else { return own };
        let f = floor().unwrap_or(
            Limits::FLOOR
                .with_frame_bytes(1)
                .with_events_per_update(1)
                .with_agents_per_relay(1),
        );
        let frame = usize::try_from(h.frame_bytes)
            .unwrap_or(usize::MAX)
            .max(f.frame_bytes)
            .min(own.frame_bytes);
        let events = h
            .events_per_update
            .max(f.events_per_update)
            .min(own.events_per_update);
        let agents = h
            .agents_per_relay
            .max(f.agents_per_relay)
            .min(own.agents_per_relay);
        own.with_frame_bytes(frame)
            .with_events_per_update(events)
            .with_agents_per_relay(agents)
    }

    fn author_limits(&self) -> Limits {
        let own = self.config.limits;
        match floor() {
            None => own,
            Some(f) => own
                .with_frame_bytes(own.frame_bytes.min(f.frame_bytes))
                .with_events_per_update(own.events_per_update.min(f.events_per_update)),
        }
    }

    /// The changes past `since` (their first IDs).
    #[cfg(feature = "unstable-multi-writer")]
    fn since_keys(&self, since: &Version) -> R<BTreeSet<RawId>> {
        let ids: Vec<RawId> = since.as_slice().iter().map(|e| raw(*e)).collect();
        if !ids.iter().all(|i| self.store.graph.has(*i)) {
            return Err(Refusal::UnknownVersion);
        }
        let g = &self.store.graph;
        if !g.stable.is_empty() {
            match View::of(g).only_in_above(&g.frontier(), &ids) {
                Some(Walk::Done { crossed, .. }) => {
                    return Ok(crossed.into_iter().map(|(a, s)| RawId::new(a, s)).collect())
                }
                Some(Walk::BaseLacksStable { .. }) if g.is_compacted() && !false => {
                    return Err(Refusal::HistoryCompacted)
                }
                Some(_) => {}
                None => return Err(bug("since walk")),
            }
        }
        match View::of(g).only_in(&g.frontier(), &ids, &|_, _| false) {
            Some(Walk::Done { crossed, .. }) => {
                Ok(crossed.into_iter().map(|(a, s)| RawId::new(a, s)).collect())
            }
            _ => Err(bug("since walk")),
        }
    }

    /// Apply checked runs (from a wire update or a record) to the text layer, in `order`.
    fn integrate_all(&mut self, names: &[String], runs: &[&EventRun]) -> R<Touched> {
        self.integrate_into(names, runs, Touched::default())
    }

    /// [`Doc::integrate_all`] for a load's replay, which drops the hunks: the quiet sink
    /// ([`Touched::quiet`]), the same writes.
    fn integrate_quiet(&mut self, names: &[String], runs: &[&EventRun]) -> R<()> {
        self.integrate_into(names, runs, Touched::quiet()).map(drop)
    }

    /// [`Doc::integrate_all`]'s body, into the sink `t`.
    fn integrate_into(
        &mut self,
        names: &[String],
        runs: &[&EventRun],
        mut t: Touched,
    ) -> R<Touched> {
        for run in runs {
            self.integrate_run(names, run, &mut t)?;
        }
        Ok(t)
    }

    /// Rebuild the text layer and the op log from the store's records (load). `verified` is
    /// record 1 as the store's pass verified it: its bytes and proof, taken as they are,
    /// with no second read of record 1 and no second MAC.
    fn replay<'a>(
        &mut self,
        src: &'a dyn RecordSource,
        verified: Option<store::Verified<'a>>,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<(), LoadFailure> {
        bench_tag!("Doc::replay");
        let fail = |j: RecordIndex| LoadFailure {
            refusal: Refusal::LoadCheck { record: j },
            record: Some(j),
            valid_prefix: j.0,
        };
        if self.store.checkpoint_at().is_some() {
            let j = RecordIndex(1);
            // a structured checkpoint's records come decoded from the store's first pass (once,
            // not twice); each is still compared with its stored bytes below
            let mut decoded = self.store.take_ckpt_decoded().into_iter();
            let unverified = || Refusal::Invariant {
                name: "a checkpoint load without record 1 as its pass verified it",
            };
            if decoded.len() == 0 {
                // a text checkpoint, as the store's pass verified it under this store's key: its
                // bytes and the proof (no second read, no second MAC)
                frees_since(0, 0);
                let t_read = frees_now();
                let read = swph_acc!(
                    "ld.ckpt_read",
                    lp!(
                        RpCkptRead,
                        match verified {
                            Some(v) => self.store.read_checkpoint_kept(v),
                            None => Err(unverified()),
                        }
                    )
                );
                let (kept, own) = read.map_err(|refusal| LoadFailure {
                    refusal,
                    record: Some(j),
                    valid_prefix: 1,
                })?;
                frees_since(1, t_read);
                match kept {
                    store::KeptCheckpoint::Full(c) => {
                        let c = without_changes(c);
                        let texts = swph_acc!(
                            "ld.text",
                            lp!(
                                RpText,
                                self.texts_from_checkpoint_s(&c, own.as_ref(), cancel)
                            )
                        )
                        .map_err(|r| {
                            // the Swap's cancel (MPCE-E1082): the cancel, not a load fault
                            if r == Refusal::CutCancelled {
                                LoadFailure {
                                    refusal: r,
                                    record: Some(j),
                                    valid_prefix: 0,
                                }
                            } else if r == Refusal::StoreSecretMissing {
                                LoadFailure {
                                    refusal: r,
                                    record: Some(j),
                                    valid_prefix: 1,
                                }
                            } else {
                                fail(j)
                            }
                        })?;
                        self.texts = texts;
                        lp!(RpCkptDrop, drop(c));
                    }
                    store::KeptCheckpoint::Head(head, entry) => {
                        let texts = swph_acc!("ld.text", lp!(RpText, self.texts_from_stream(&head, &entry, own.as_ref(), src.len(), cancel))).map_err(|f| match f {
                            // the Swap's cancel, seen in the stream (MPCE-E1082): the cancel, not a load fault
                            StreamFail::Check(Refusal::CutCancelled) => LoadFailure { refusal: Refusal::CutCancelled, record: Some(j), valid_prefix: 0 },
                            StreamFail::Check(Refusal::StoreSecretMissing) => LoadFailure { refusal: Refusal::StoreSecretMissing, record: Some(j), valid_prefix: 1 },
                            StreamFail::Check(_) => fail(j),
                            // the record's decode refusal, as the store's pass would have given it: never
                            // after a passing validation (only a test-only validation-off reaches it)
                            StreamFail::Decode(e) => {
                                debug_assert!(store::validation_off(), "the streaming build's cursor refused record 1, which validation passed: {e:?}");
                                LoadFailure { refusal: store::door_refusal(&e, 1, src.len() == 2, &entry, &self.config.limits), record: Some(j), valid_prefix: 1 }
                            }
                        })?;
                        self.texts = texts;
                        lp!(RpCkptDrop, drop(entry));
                    }
                }
            } else {
                let at1 = |refusal: Refusal| LoadFailure {
                    refusal,
                    record: Some(j),
                    valid_prefix: 1,
                };
                // record 1 as the store's pass decoded it (the closure below takes the parts)
                let rec1 = decoded.next().ok_or_else(|| at1(unverified()))?;
                let mut entry_of =
                    |k: u64| -> Result<(Record, Vec<u8>), LoadFailure> {
                        let at = RecordIndex(k);
                        match decoded.next() {
                            Some(rec) => {
                                let entry = src.read(at).ok_or(LoadFailure {
                                    refusal: Refusal::StoreCorrupt { record: at },
                                    record: Some(at),
                                    valid_prefix: 1,
                                })?;
                                Ok((rec, entry))
                            }
                            None => self.store.read_entry(src, k as usize).map_err(|refusal| {
                                LoadFailure {
                                    refusal,
                                    record: Some(at),
                                    valid_prefix: 1,
                                }
                            }),
                        }
                    };
                // Record 1 (with its sections 0x03 and 0x04), and below each part, is its
                // own canonical encoding byte for byte (`same_bytes`, its MAC included, which the
                // store's first pass verified on the record decoded here); the state's canonical
                // form is the re-encode check in `structs_from_checkpoint`. Record 1's bytes
                // and proof are taken as the pass verified them, with no second read and no second MAC
                let rec = rec1;
                let own = match verified {
                    Some(v) => {
                        if !same_bytes(&rec, v.bytes()) {
                            return Err(fail(j));
                        }
                        v.into_proof()
                    }
                    None => return Err(at1(unverified())),
                };
                if own.is_none()
                    && rec
                        .body
                        .checkpoint()
                        .is_some_and(|c| !c.prefixes.is_empty() || !c.floor.agents.is_empty())
                {
                    return Err(LoadFailure {
                        refusal: Refusal::StoreSecretMissing,
                        record: Some(j),
                        valid_prefix: 1,
                    });
                }
                let epoch = rec.header.epoch;
                // record 1 and its parts
                let mut parts = Vec::new();
                for k in 2..=self.store.checkpoint_records() {
                    let (p, e) = entry_of(k)?;
                    if !same_bytes(&p, &e) {
                        return Err(fail(j));
                    }
                    parts.push((p.body, e.len(), p.header.epoch));
                }
                let (text, structs) = lp!(
                    RpStructs,
                    self.structs_from_checkpoint(rec.body, epoch, parts)
                )
                .map_err(|_| fail(j))?;
                let texts = lp!(
                    RpText,
                    self.texts_from_checkpoint_s(&text, own.as_ref(), cancel)
                )
                .map_err(|r| {
                    // the Swap's cancel (MPCE-E1082): the cancel, not a load fault
                    if r == Refusal::CutCancelled {
                        LoadFailure {
                            refusal: r,
                            record: Some(j),
                            valid_prefix: 0,
                        }
                    } else if r == Refusal::StoreSecretMissing {
                        LoadFailure {
                            refusal: r,
                            record: Some(j),
                            valid_prefix: 1,
                        }
                    } else {
                        fail(j)
                    }
                })?;
                self.texts = texts;
                self.structs = structs;
            }
        }
        // The floored load: the text layer's hook per S record, in record order (the
        // store's pass moved the graph's S at each one), before the log records after it.
        // The FRAME: S's marks, `(agent, mark)` ascending, and the index of
        // the latest S record applied to them (0: none). It starts from the S the store's pass began
        // its records with (`take_s_start`: empty for a whole store; a checkpoint's C for a cut, whose
        // kept S record then moves it like any other) and moves in place by each S record's advance,
        // exactly where the texts' hook moves. So log record j is judged (`check_text`'s `in_s`)
        // under the S of the S record j names, the S the live judge used when j was written, never
        // the graph's S (already the final one). A local: dropped when the replay returns, never a
        // field of the loaded doc. Checked in every build, fail closed (`LoadCheck`):
        // - at each log record, the frame's S record is the one the record names (E579's tie, which
        //   the store's pass checked against its own latest S record);
        // - after the last S record, the frame's marks are the graph's (the S the pass ended with).
        let mut frame: Vec<(u64, u64)> = self.store.take_s_start();
        let mut frame_at = 0u64;
        let t_tail = frees_now();
        let mut advances = self.store.take_s_advances().into_iter().peekable();
        // test-only bug: the frame skips one S record's advance, the latest
        // one before the first log record that follows an S record (the texts still move by it)
        let mut skip_once = false;
        for (j, _) in self.store.change_positions() {
            while let Some((s, advanced)) = advances.next_if(|(s, _)| *s < j.0) {
                let last = advances.peek().is_none_or(|(n, _)| *n >= j.0);
                if skip_once && last {
                    skip_once = false;
                } else {
                    frame_advance(&mut frame, &mut frame_at, s, &advanced);
                }
                self.texts.on_stable_advanced(&advanced);
            }
            lp_span!(RpTail);
            let rec =
                lp!(RpTailRead, self.store.read_kept(src, j.0 as usize)).map_err(|refusal| {
                    LoadFailure {
                        refusal,
                        record: Some(j),
                        valid_prefix: j.0,
                    }
                })?;
            // the per-record check: the S record this record names (E579's tie) is the frame's. A
            // plain log record (a test-only unstamped store) names none, 0: such a store has no S
            // record (`MPCE-E577`), so its frame stays at 0 and every record's 0 matches it
            let named = match &rec.body {
                RecordBody::StampedLog { stable, .. } => stable.0,
                _ => 0,
            };
            if named != frame_at {
                return Err(fail(j));
            }
            let Some(body) = store::log_body(rec.body) else {
                return Err(fail(j));
            };
            let runs: Vec<&EventRun> = body.runs.iter().collect();
            lp_count!(CTailRecords, 1);
            lp_count!(CTailRuns, runs.len());
            lp_count!(
                CTailSegments,
                runs.iter().map(|r| r.segments.len()).sum::<usize>()
            );
            // counted in test builds: the second pass, one record read back and replayed
            bench_count!(
                ReplayRecord,
                runs.iter().map(|r| r.segments.len()).sum::<usize>()
            );
            // (load: the store's own records, checked when written; no causal walk per record)
            // the judge's S: the frame (a test-only bug passes the graph's final S instead)
            let in_frame = |id: RawId| frame_in_s(&frame, id);
            let final_s = |id: RawId| self.store.graph.in_stable(id);
            let in_s: &dyn Fn(RawId) -> bool = if false { &final_s } else { &in_frame };
            // planted (tests only, never shipped): the replay asks the causal-past walk whether each
            // run's agent line holds, as step 7 does when its shortcut misses, and drops the answer
            // (the single-writer walk row must fail on it)
            if false {
                let view = crate::graph::causal::View::of(&self.store.graph);
                for r in &runs {
                    if let Some(pred) = r.seq.get().checked_sub(1) {
                        let parents: Vec<RawId> = r.parents.iter().map(|p| raw(*p)).collect();
                        let _ = view.reaches(RawId::new(r.agent.get(), pred), &parents);
                    }
                }
            }
            // under a test-only plant the replay judges causally, as the admission surface does
            // (the causal reach row must fail on it)
            let causal = false;
            let judged = lp!(
                RpTailCheckText,
                self.check_text(&body.roots, &runs, OpOrigin::Store, causal, in_s, None)
            );
            judged.map_err(|_| fail(j))?;
            lp!(
                RpTailCheckStruct,
                self.check_struct(&body.roots, &runs, OpOrigin::Store, false, None, in_s)
            )
            .map_err(|_| fail(j))?;
            lp!(RpTailIntegrate, self.integrate_quiet(&body.roots, &runs)).map_err(
                |e| match e {
                    Refusal::WalkBoundExceeded { .. } => LoadFailure {
                        refusal: e,
                        record: Some(j),
                        valid_prefix: j.0,
                    },
                    _ => fail(j),
                },
            )?;
        }
        for (s, advanced) in advances {
            frame_advance(&mut frame, &mut frame_at, s, &advanced);
            self.texts.on_stable_advanced(&advanced);
        }
        frees_since(7, t_tail);
        // counted in test builds: the frame's length at its largest (it only grows: no mark leaves it),
        // 16 B per entry
        bench_count!(LoadFrameMarks, frame.len());
        // the end-of-load check: the frame is the S the store's pass ended with
        let marks = self.store.graph.stable_marks();
        if frame != marks {
            let at = RecordIndex(self.store.s_record());
            return Err(fail(at));
        }
        Ok(())
    }

    /// S to the closure of `ids`, the graph's part of `Engine::set_stable` (one
    /// definition for the live call and a load's end): the owed digests settled, S moved, the graph
    /// compacted below it (with the index's insert lists and the text collapsed). Returns what moved
    /// (`stable_advance_of`), for the text layer's hook, which the caller calls; no record.
    fn advance_stable(
        &mut self,
        ids: &[RawId],
        records: &dyn RecordSource,
    ) -> Result<Vec<(u64, u64, u64)>, Refusal> {
        self.advance_stable_from(ids, records, None)
    }

    fn advance_stable_from(
        &mut self,
        ids: &[RawId],
        records: &dyn RecordSource,
        stash: Option<&mut crate::history::ReplayedDigests>,
    ) -> R<crate::graph::stable::Moved> {
        bench_tag!("Doc::advance_stable");
        let compaction = self.config.compaction
            && (!self.config.single_replica || false)
            && !planted!(self, NoCompaction);
        self.advance_stable_with(ids, records, stash, compaction, true, None)
    }

    /// [`Doc::advance_stable`]'s body, with the compaction switch given (`compaction`) and the
    /// index's insert lists trimmed after a compaction only when `trim_index` (a working copy's
    /// index is never read: [`Doc::sr_compacted`]).
    fn advance_stable_with(
        &mut self,
        ids: &[RawId],
        records: &dyn RecordSource,
        mut stash: Option<&mut crate::history::ReplayedDigests>,
        compaction: bool,
        trim_index: bool,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<crate::graph::stable::Moved> {
        // test-only bug: the switch written before anything can refuse, so a refused step moves it
        if false {
            self.store.graph.compaction = compaction;
        }
        let plan = swph_acc!(
            "s.plan_stable",
            phase!(SsGraph, self.store.graph.plan_stable(ids, compaction)?)
        );
        #[cfg(debug_assertions)]
        let marks_before = self.store.graph.stable_marks();
        // unstable-verify-shortcuts in a release build: the same check, added beside it
        #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
        let marks_before_v = self.store.graph.stable_marks();
        let mut moved = crate::graph::stable::Moved::new();
        let cs = plan.compacts.clone();
        let collapses = cs.is_some();
        // compaction chains the digests of the changes it drops: exactly those are settled, and a
        // step that doesn't compact reads nothing; then `plan_settled` refuses one still owed.
        let mut settle = |d: &mut Doc, plan: &crate::graph::stable::StablePlan| -> R<()> {
            if !planted!(d, SkipSettleBeforeCompact) && !plan.owed.is_empty() {
                match stash.as_deref_mut() {
                    Some(st) => phase!(SsSettle, d.store.settle_stashed(st, &plan.owed)?),
                    None => phase!(SsSettle, d.store.settle_named(records, &plan.owed)?),
                }
            }
            d.store.graph.plan_settled(plan)
        };
        // test-only bug: settled, the graph moved, then the text collapses, so a refused collapse
        // leaves the graph moved
        let mut plan = Some(plan);
        if false {
            if let Some(p) = plan.take() {
                settle(self, &p)?;
                moved = self.store.graph.commit_stable(p);
            }
        }
        let staged = cs.as_ref().map(|_| self.stage());
        if let Some(cs) = &cs {
            // the Swap's cancel (its pre-encode copy only), polled every CANCEL_POLL_STRIDE runs
            // of the collapse, one count across the roots (MPCE-E1082: put back as any refusal)
            let mut ticks = 0u64;
            let collapsed = self.texts.roots.iter_mut().try_for_each(|rt| {
                swph_acc!(
                    "s.collapse",
                    phase!(SsCollapse, rt.collapse(cs, cancel, &mut ticks))
                )
                .map(|_| ())
            });
            if let Err(r) = collapsed {
                if let Some(st) = staged {
                    self.restore(st);
                }
                return Err(r);
            }
        }
        if let Some(p) = plan {
            if let Err(r) = swph_acc!("s.settle", settle(self, &p)) {
                if let Some(st) = staged {
                    self.restore(st);
                }
                return Err(r);
            }
            moved = match cancel {
                // the Swap's throw-away pre-encode copy only: polled; a
                // cancel leaves the copy's graph part moved and the caller drops the copy
                Some(_) => swph_acc!(
                    "s.commit_stable",
                    phase!(SsGraph, self.store.graph.commit_stable_polled(p, cancel))
                )?,
                // every live step: the unpolled form, which never refuses
                None => swph_acc!(
                    "s.commit_stable",
                    phase!(SsGraph, self.store.graph.commit_stable(p))
                ),
            };
        }
        if collapses && trim_index {
            let g = &self.store.graph;
            let lowest_kept = g
                .agents
                .iter()
                .flat_map(|(_, l)| l.entries.iter().map(|e| e.at))
                .min();
            phase!(SsIndex, self.store.compact_index(lowest_kept));
        }
        #[cfg(debug_assertions)]
        {
            let diffed = stable_advance_of(&marks_before, &self.store.graph.stable_marks());
            assert_eq!(
                moved, diffed,
                "STABLE-MARKS: the step's moved marks differ from the marks' diff"
            );
        }
        #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
        {
            verify_ran!(10);
            if moved != stable_advance_of(&marks_before_v, &self.store.graph.stable_marks()) {
                shortcut_disagreed!("V10");
            }
        }
        Ok(moved)
    }

    /// S to the closure of `ids` and the S record it takes (`Engine::set_stable`'s body after its
    /// checks, and single-replica mode's step): the graph's S, the text layer's hook, then the S
    /// record. `None` when S didn't move, when the latest S record already holds it, or when the
    /// store isn't a stamped-log store.
    fn stable_step(&mut self, ids: &[RawId], records: &dyn RecordSource) -> R<Option<Canonical>> {
        let advanced = self.advance_stable(ids, records)?;
        if advanced.is_empty() {
            return Ok(None);
        }
        self.texts.on_stable_advanced(&advanced);
        // the S record (a stamped-log store): one per S advance, S's
        // frontier as the graph now holds it, for the host to write next. None for the S the latest
        // S record already holds (S set again after a load). S has moved: a store that can't take it
        // is a bug, never the host's input
        if !self.store.stamped() {
            return Ok(None);
        }
        let frontier = self.store.graph.stable_version()?.as_slice().to_vec();
        if frontier.as_slice() == self.store.s_frontier() {
            return Ok(None);
        }
        self.store
            .append_stable(frontier, records)
            .map(Some)
            .map_err(|_| bug("the S record is taken once S moved"))
    }

    /// `Meter::checkpoint_bytes_bound`: on a store that keeps a history archive, the ceiling of
    /// record 1 measured at the last cut or load and the most that what was taken since can add
    /// (`store::purge_room::Grown`): it falls only where the ceiling is measured anew, so the
    /// counters, which a delete lowers, have no say. Elsewhere the bound from the counters.
    fn checkpoint_bound(&self) -> u64 {
        #[cfg(feature = "unstable-history-archive")]
        if let Some(b) = self.ceiling_bound() {
            return b;
        }
        self.counted_bound()
    }

    /// [`Doc::checkpoint_bound`] from the last measured ceiling, `None` where none is.
    #[cfg(feature = "unstable-history-archive")]
    fn ceiling_bound(&self) -> Option<u64> {
        let roots = self.texts.roots.len() as u64;
        let named = |(&i, _): (&usize, &crate::lists::SRoot)| self.texts.names.get(i);
        let names = self.structs.roots.iter().filter_map(named);
        let part = part_bytes(&self.config.limits) as u64;
        let s = store::purge_room::Sections::named(names.map(String::as_str), part);
        self.store.ceiling_bound(CKPT_PREFIX_MAX, roots, s)
    }

    /// The checkpoint's bound from the document's counters, O(roots): an upper
    /// bound on record 1's bytes, from counters kept as the document changes. Each term is the
    /// largest its part can encode to:
    /// - the record's frame ([`CKPT_RECORD_FRAME`]), and the head: the section tags and lengths,
    ///   `at`, `doc_bytes` and the counts ([`CKPT_HEAD`]);
    /// - the listed changes, exactly (`Graph::ckpt_change_bytes`, each digest counted present);
    /// - each compacted prefix at its largest (an agent with one: at most every agent);
    /// - per root: its name and section head, then each run at its largest: four IDs (its first,
    ///   placement, right origin, provenance) at the widest agent and seq, its length, two flag
    ///   bytes and its text's length prefix; then the live text's bytes.
    ///
    /// On a store that keeps a history archive, or starts one at its next cut, each root is counted at
    /// its ceiling, the most purges can ever make of it, by the code every writer of record 1 asks
    /// (`store::purge_room`), since that is what `MPCE-E1010` holds against the limit there.
    ///
    /// In single-replica mode with every change in S the writers compact (see
    /// [`Doc::sr_compacted`]), so the bound is the compacted form's: no listed change, every
    /// agent's prefix at the varint widths the counters allow (`Graph::ckpt_prefix_pairs`), one ID
    /// per run and one more per run holding a provenance root, and at most the ID index's runs (no
    /// hidden span adds one there).
    fn counted_bound(&self) -> u64 {
        let g = &self.store.graph;
        let vb = crate::graph::metering::varint_bytes;
        // every seq is below its agent's event count, so below `events`
        let id = vb(g.max_agent) + vb(g.events);
        let text = self
            .texts
            .roots
            .iter()
            .map(RootText::len_bytes)
            .sum::<u64>();
        let compacted =
            self.config.single_replica && g.changes > 0 && g.stable_changes == g.changes && !false;
        let ids_per_run = if compacted { 1 } else { 4 };
        let per_run = ids_per_run * id + vb(g.events) + 2 + vb(text);
        let runs = |rt: &RootText| {
            if compacted {
                rt.runs()
            } else {
                rt.ckpt_runs_bound()
            }
        };
        let roots: u64 = self
            .texts
            .roots
            .iter()
            .zip(self.texts.names.iter())
            .map(|(rt, name)| {
                // the compacted form's provenance roots: one ID each, on the runs holding one
                let prov = if compacted {
                    rt.prov_runs().saturating_mul(id)
                } else {
                    0
                };
                CKPT_ROOT_HEAD + name.len() as u64 + runs(rt).saturating_mul(per_run) + prov
            })
            .sum();
        // a store that keeps a history archive, or starts one at its next cut: the roots at their
        // ceilings, their texts in them (`store::purge_room`)
        #[cfg(feature = "unstable-history-archive")]
        let (roots, text) = if self.needs_purge_room(true) {
            let most = |(rt, name): (&RootText, &String)| {
                let runs = runs(rt);
                let most = store::purge_room::root_at_most(&store::purge_room::RootCounts {
                    runs,
                    // no live character count is kept: a character is a byte or more
                    live: rt.len_bytes(),
                    bytes: rt.len_bytes(),
                    id,
                    len: vb(g.events),
                    placed: !compacted,
                    prov_runs: if compacted { rt.prov_runs() } else { runs },
                });
                CKPT_ROOT_HEAD
                    .saturating_add(name.len() as u64)
                    .saturating_add(most)
            };
            let names = self.texts.names.iter();
            let roots = self.texts.roots.iter().zip(names).map(most);
            (roots.fold(0, u64::saturating_add), 0)
        } else {
            (roots, text)
        };
        // test-only bug: the compacted form's prefixes and runs left out, so the
        // bound reads under record 1 (the debug rows' upper-bound assert catches it)
        let under = compacted && false;
        let roots = if under { 0 } else { roots };
        // the floor (graph section version 2): its change and entry counts, and per tiered
        // agent its ID, next and top lamport (each below the event count). An agent the
        // writer tiers now is counted as a prefix below, which is larger: an upper bound still
        let floor = (g.floor.len() as u64)
            .saturating_mul(vb(g.max_agent) + 2 * vb(g.events))
            .saturating_add(2 * vb(g.events));
        let (listed, prefixes) = if under {
            (0, 0)
        } else if compacted {
            let fixed = vb(g.max_agent) + 2 * vb(g.events) + vb(g.applied.get()) + 1 + 32 + 33 + 1;
            let agents = g.agents.len() as u64;
            let pairs = g.ckpt_prefix_pairs.saturating_mul(2 * vb(g.events));
            (0, agents.saturating_mul(fixed).saturating_add(pairs))
        } else if g.is_compacted() {
            let all = (g.agents.len() as u64).saturating_mul(CKPT_PREFIX_MAX);
            (g.ckpt_change_bytes, all)
        } else {
            (g.ckpt_change_bytes, 0)
        };
        let prefixes = if under {
            prefixes
        } else {
            prefixes.saturating_add(floor)
        };
        CKPT_RECORD_FRAME
            .saturating_add(CKPT_HEAD)
            .saturating_add(listed)
            .saturating_add(prefixes)
            .saturating_add(roots)
            .saturating_add(text)
    }

    /// `MPCE-E1013`: in single-replica mode a cut or an adopt needs S at
    /// the head; only a fork at an earlier version before its first commit or a load in the mode
    /// has it elsewhere. O(the frontier).
    fn sr_s_at_head(&self) -> R<()> {
        if !self.config.single_replica || false {
            return Ok(());
        }
        let head: Vec<RawId> = self.store.graph.frontier.iter().copied().collect();
        if self.store.graph.stable_frontier() != head {
            return Err(Refusal::StableNotAtHead);
        }
        Ok(())
    }

    /// Single-replica mode: the text layer's explicit children in S (`RootText::kids_s`) dropped and
    /// no longer kept: nothing reads them in the mode outside a load's
    /// replay (their only reader is rule C's judge, at the door and apply, refused in the mode, and
    /// at a replay). Outside the mode, nothing.
    fn sr_drop_kids_s(&mut self) {
        if !self.config.single_replica {
            return;
        }
        for rt in &mut self.texts.roots {
            rt.drop_kids_s();
        }
    }

    /// Single-replica mode's at-rest invariant (the reason
    /// `RootText.kids_s_off` is set aside from the path digest): outside a load's replay, every
    /// text root's `kids_s` is dropped exactly when the mode is on, so the flag is a function of
    /// `Doc.config`. O(roots). Checked (debug builds) where it can change: `Engine::new`, a
    /// load's end, `Engine::fork` and `Engine::leave_single_replica`; a row drives each.
    fn sr_kids_at_rest(&self) -> bool {
        let mode = self.config.single_replica;
        self.texts
            .roots
            .iter()
            .all(|rt| rt.kids_s_dropped() == mode)
    }

    /// Debug builds: `Doc::sr_kids_at_rest` holds after `at`.
    fn sr_check_kids_at_rest(&self, at: &str) {
        debug_assert!(
            self.sr_kids_at_rest(),
            "SR-KIDS-AT-REST: kids_s_off differs from config.single_replica after {at}"
        );
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn not_single_replica(&self) -> R<()> {
        if self.config.single_replica {
            return Err(Refusal::SingleReplicaMode);
        }
        Ok(())
    }

    /// Single-replica mode's S step: at the end of a commit, inside it, S to
    /// the head and the S record it takes, which the host writes right after the change's record.
    /// `None` outside the mode. With compaction off (the mode's) the step reads no record and can't
    /// refuse honestly: a refusal is an engine bug, and the commit poisons (`MPCE-E990`). Its
    /// one write point comes before S moves.
    fn sr_step(&mut self, records: &dyn RecordSource) -> R<Option<Canonical>> {
        if !self.config.single_replica {
            return Ok(None);
        }
        commit_point()?;
        let head: Vec<RawId> = self.store.graph.frontier.iter().copied().collect();
        self.stable_step(&head, records)
    }

    fn sr_lift(&mut self, records: &dyn RecordSource) -> R<Option<Canonical>> {
        if !self.config.single_replica {
            return Ok(None);
        }
        let head: Vec<RawId> = self.store.graph.frontier.iter().copied().collect();
        // test-only bug: S moves, but no S record is taken
        if false {
            let advanced = self.advance_stable(&head, records)?;
            self.texts.on_stable_advanced(&advanced);
            return Ok(None);
        }
        self.stable_step(&head, records)
    }

    fn fresh(
        schema: Schema,
        config: Config,
        names: (Vec<String>, Vec<RootKind>),
        store: Store,
    ) -> R<Doc> {
        let (names, kinds) = names;
        let roots = names.iter().map(|_| RootText::default()).collect();
        // single-replica mode keeps no op log: undo and history replay
        // from the records, and the store-free `encode_state` answers `MPCE-E263` from birth, as
        // after a load or a cut (`encode_state_from` is the call)
        let resident = !config.single_replica;
        let doc = Doc {
            schema,
            config,
            structs: Structs::new(&kinds),
            texts: Texts {
                names: Arc::new(names),
                kinds: Arc::new(kinds),
                roots,
            },
            store,
            ops: OpLog::default(),
            resident,
            live: Arc::new(()),
            fork_holders: Arc::new(()),
            parent_holds: Vec::new(),
            list_walk: crate::lists::PlaceWalk::default(),
            refusals: crate::graph::CompactedRefusals::default(),
            poisoned: None,
            switch: None,
            #[cfg(feature = "unstable-history-archive")]
            purge_gen: Arc::default(),
        };
        Ok(doc)
    }
}

/// unstable-verify-shortcuts in a release build: the element reads `RootText::around_pieces`
/// stands for, as `changed_since`'s debug builds walk them.
#[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
fn around_walked(rt: &RootText, id: RawId, len: u64) -> R<Vec<(u64, u64)>> {
    let mut want = Vec::new();
    for (_, _, live, start, bytes) in rt.pieces_of(id, len)? {
        let (a, b) = if live {
            (start, start + bytes)
        } else {
            (start, start)
        };
        let lo = match rt.live_before(a)? {
            Some(e) => rt.offset_of(e)?.unwrap_or(a),
            None => a,
        };
        let hi = match rt.live_at(b)? {
            Some(e) => b + rt.resolve(e, true)?.map_or(0, |end| end - b),
            None => b,
        };
        want.push((lo, hi));
    }
    Ok(want)
}

/// The text layer's pieces of an insert: split where content or provenance pieces change.
fn pieces_of(x: &TextInsert) -> R<Vec<Piece<'static>>> {
    let mut prov: Vec<(Option<RawId>, u64)> = x
        .provenance
        .iter()
        .map(|p| (p.root.map(raw), p.len))
        .collect();
    if prov.is_empty() {
        prov.push((None, x.len));
    }
    let mut out = Vec::new();
    let mut pi = 0usize;
    let mut p_used = 0u64;
    for c in &x.content {
        let mut text: Option<&str> = match c {
            ContentPiece::Text(s) => Some(s.as_str()),
            ContentPiece::Purged(_) => None,
        };
        let mut left = c.scalars();
        while left > 0 {
            let (root, plen) = *prov.get(pi).ok_or(bug("provenance shorter than content"))?;
            let take = left.min(plen - p_used);
            let piece_text = match text {
                Some(s) => {
                    let b = s
                        .char_indices()
                        .nth(take as usize)
                        .map_or(s.len(), |(i, _)| i);
                    let (a, rest) = s.split_at(b);
                    text = Some(rest);
                    Some(a.to_owned())
                }
                None => None,
            };
            out.push(Piece {
                len: take,
                text: piece_text.map(std::borrow::Cow::Owned),
                prov: root.map(|r| add(r, p_used)),
            });
            left -= take;
            p_used += take;
            if p_used == plen {
                pi += 1;
                p_used = 0;
            }
        }
    }
    Ok(out)
}

/// An admitted update (`Engine::check_update`), bound to its replica and apply position.
///
/// Feature `unstable-multi-writer`: Unstable and not covered by any compatibility promise. Not for
/// updates from parties you don't trust: its admission cost isn't bounded in this release.
#[derive(Debug)]
#[cfg(feature = "unstable-multi-writer")]
pub struct CheckedUpdate {
    replica: u64,
    at: ApplyPos,
    admission: Admission,
    /// The limits the update was checked under: the document's own, or, for a request of
    /// several parts (`check_update_parts`), the request limits (the cut bounds lifted).
    limits: Limits,
    body: Body,
    update: DecodedUpdate,
    /// The owed digests its resends were compared with.
    settled: SettledDigests,
    plan: Plan,
    authors: Vec<AgentId>,
    new_runs: Vec<IdRun>,
    /// The content bytes its new runs add: exact, since a client's or a
    /// peer's update carries no new purge. `apply` checks a client's against the budget again.
    added_bytes: u64,
    /// Rule C's check-time steps, counted in the update's placement walk sum at apply.
    rulec_walk: u64,
    /// Whether the door cut a part below S off a run (`below_s`): the update's bytes then carry
    /// held events no record holds, as a resend's do (the append test's E960).
    trimmed: bool,
    /// A request's parts, each its runs as `(agent, start, end)` (empty: one update), for the
    /// causal-past check's per-part plans at a recheck.
    parts: PartRanges,
    /// A request's parts' own wire lengths, in order (empty: one update): the placement charge is
    /// judged part by part, each against its own bytes' cap.
    part_bytes: Vec<u64>,
    /// The frame's runs as received, before the below-S trim, when the trim cut (`None`: the body
    /// is the whole frame): what the update-only limits count at a recheck.
    frame_runs: Option<Vec<EventRun>>,
    /// The peer-misbehaviour signals the check raised, handed to the change.
    peer_signals: Vec<crate::signal::PeerSignal>,
    /// Whether `apply` builds the hunks: `false` under `Engine::apply_without_hunks` (hunks on
    /// request). On the token so `apply`'s one body serves both.
    hunks: bool,
}

#[cfg(feature = "unstable-multi-writer")]
impl crate::sealed::Sealed for CheckedUpdate {}

#[cfg(feature = "unstable-multi-writer")]
impl Checked for CheckedUpdate {
    fn authors(&self) -> &[AgentId] {
        &self.authors
    }
    fn new_runs(&self) -> &[IdRun] {
        &self.new_runs
    }
    fn delete_only(&self) -> bool {
        self.plan
            .order
            .iter()
            .filter_map(|&i| self.update.runs.get(i))
            .all(|r| !r.inserts)
    }
    fn work_units(&self) -> u64 {
        self.plan.units
    }
    fn checked_at(&self) -> ApplyPos {
        self.at
    }
}

#[cfg(feature = "unstable-multi-writer")]
impl CheckedUpdate {
    /// The peer-misbehaviour signals this check raised ([`crate::signal`]):
    /// what this replica could tell about the sender beyond the verdict, for the host's own policy on
    /// the connection the update came from. Not a verdict, never state: `apply` hands them on in
    /// [`Change::peer_signals`].
    pub fn peer_signals(&self) -> &[crate::signal::PeerSignal] {
        &self.peer_signals
    }

    fn new_body_runs(&self) -> Vec<&EventRun> {
        self.plan
            .order
            .iter()
            .filter_map(|&i| self.body.runs.get(i))
            .collect()
    }
}

impl Doc {
    #[cfg(feature = "unstable-multi-writer")]
    fn request_limits(&self) -> Limits {
        self.config.limits.record_limits()
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn check_request(
        &self,
        parts: &[Untrusted<'_>],
        admission: Admission,
        records: &dyn RecordSource,
    ) -> Result<CheckedUpdate, Refusal> {
        let mut bodies = Vec::with_capacity(parts.len());
        let mut names: BTreeSet<String> = BTreeSet::new();
        for (part, p) in parts.iter().enumerate() {
            let body = Codec::decode_update(*p, &self.config.limits)
                .map_err(|refusal| Refusal::PartDecode { part, refusal })?
                .into_body();
            names.extend(body.roots.iter().cloned());
            bodies.push(body);
        }
        let names: Vec<String> = names.into_iter().collect();
        let mut runs = Vec::new();
        // each part's runs, for the causal-past check's per-part plans
        let mut ranges: PartRanges = Vec::with_capacity(bodies.len());
        for body in bodies {
            ranges.push(
                body.runs
                    .iter()
                    .map(|r| {
                        (
                            r.agent.get(),
                            r.seq.get(),
                            r.seq.get().saturating_add(r.len().unwrap_or(0)),
                        )
                    })
                    .collect(),
            );
            for mut r in body.runs {
                for s in r.segments.iter_mut().filter(|s| !s.is_merge()) {
                    let name = body
                        .roots
                        .get(seg_root(s)? as usize)
                        .ok_or(bug("a decoded root"))?;
                    let ix = names
                        .binary_search(name)
                        .map_err(|_| bug("a merged root"))?;
                    set_root(s, u32::try_from(ix).map_err(|_| bug("root"))?);
                }
                runs.push(r);
            }
        }
        let parts_in = RequestParts {
            ranges,
            bytes: parts.iter().map(|p| p.0.len() as u64).collect(),
        };
        let merged = body_of(&names, runs)?;
        let lim = self.request_limits();
        let bytes = encode::update(&merged, &lim).map_err(Refusal::Decode)?;
        self.check_decoded(
            merged,
            bytes.len() as u64,
            admission,
            &lim,
            records,
            parts_in,
        )
    }

    /// [`Doc::record_body`] taking the update's body (its new runs moved into the record, not
    /// cloned), `in_order` the new runs' indices sorted ascending.
    ///
    /// Also returns whether the root table came out as it went in.
    #[cfg(feature = "unstable-multi-writer")]
    fn record_body_moved(&self, body: Body, in_order: &[usize]) -> Result<(Body, bool), Refusal> {
        let Body {
            roots, runs: all, ..
        } = body;
        let mut runs: Vec<EventRun> = Vec::with_capacity(in_order.len());
        let mut want = in_order.iter().copied().peekable();
        for (i, r) in all.into_iter().enumerate() {
            if want.next_if_eq(&i).is_some() {
                runs.push(r);
            }
        }
        let names = Body::new(roots, Vec::new());
        for r in &mut runs {
            for s in r.segments.iter_mut().filter(|s| !s.is_merge()) {
                let name = names.root_name(seg_root(s)?).ok_or(bug("segment root"))?;
                set_root(
                    s,
                    u32::try_from(self.texts.index(name).ok_or(bug("a checked root"))?)
                        .map_err(|_| bug("root"))?,
                );
            }
        }
        let out = body_of(&self.texts.names, runs)?;
        let same = out.roots == names.roots;
        Ok((out, same))
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn record_body(&self, body: &Body, order: &[usize]) -> Result<Body, Refusal> {
        let mut in_order: Vec<usize> = order.to_vec();
        in_order.sort_unstable();
        let mut runs: Vec<EventRun> = in_order
            .iter()
            .filter_map(|&i| body.runs.get(i).cloned())
            .collect();
        for r in &mut runs {
            for s in r.segments.iter_mut().filter(|s| !s.is_merge()) {
                let name = body.root_name(seg_root(s)?).ok_or(bug("segment root"))?;
                set_root(
                    s,
                    u32::try_from(self.texts.index(name).ok_or(bug("a checked root"))?)
                        .map_err(|_| bug("root"))?,
                );
            }
        }
        body_of(&self.texts.names, runs)
    }

    /// The append test: the walk the check counted, against the
    /// ceiling of the record of `record_len` bytes the update makes ([`store::record_walk_ceiling`],
    /// the store's own, n from the record: the new runs only), on this graph state. Past it, nothing
    /// applied:
    /// - when the update resent a run this replica holds: `MPCE-E960`, the sender's budget. The
    ///   door metered the walk against B(n_wire), and resent runs make n_wire larger than the
    ///   record's n, but earn no walk (step 3 sets them aside, step 9's base is the new runs' parents
    ///   only: graph/check.rs). Honest units, d·log, are below 2·(n_new + d̂)·log + c for any n_new,
    ///   so no honest update fails here however many runs it resends;
    /// - else `MPCE-E574` naming the index the record would take: with every run new the record
    ///   is at least the update, so the door's meter refuses first (`MPCE-E960`), and this fires only
    ///   if the two bounds disagree (the consistency check).
    ///
    /// `trimmed`: the door cut a below-S part off a run (`below_s`), which counts as a resend.
    #[cfg(feature = "unstable-multi-writer")]
    fn append_walk_test(
        &self,
        plan: &crate::graph::Plan,
        update: &DecodedUpdate,
        record_len: u64,
        trimmed: bool,
    ) -> Result<(), Refusal> {
        let m = self.store.graph.charge_m();
        let units = crate::graph::work::walk_units(plan.step9.walk_logical, m);
        let ceiling = append_test_ceiling(record_len, plan.step9.d_hat_b3, m);
        if units > ceiling {
            // test-only bug: a padded update's refusal is the consistency code
            let resent = (trimmed || plan.order.len() < update.runs.len()) && !false;
            if resent {
                return Err(Refusal::Budget {
                    needed: units,
                    spent: crate::refusal::WorkSpent::ZERO,
                });
            }
            return Err(Refusal::AppendFailsLoadRules {
                record: RecordIndex(self.store.index().len() as u64),
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        if crate::graph::work::walk_units(plan.walk, m) > ceiling {
            self.refusals.walk_over_budget();
            return Err(self.store.graph.record_walk_bound_fault(
                plan.walk,
                ceiling,
                "the append test",
            ));
        }
        Ok(())
    }

    /// The budget: a client's update adding `added` content bytes that would
    /// take `doc_bytes` past `Limits::live_doc_bytes` is `MPCE-E961`. One adding nothing (a resend,
    /// a delete) is never refused for it, nor is a peer's, a relay or the host's own edit: those are
    /// metered (`Meter::doc_bytes_above_budget`), so no replica's state depends on its budget.
    #[cfg(feature = "unstable-multi-writer")]
    fn check_budget(&self, admission: Admission, added: u64) -> R<()> {
        let client = matches!(admission, Admission::Client { .. });
        if client
            && added > 0
            && self.store.doc_bytes().saturating_add(added)
                > self.config.limits.live_doc_bytes as u64
        {
            return Err(Refusal::DocTooLarge {
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        Ok(())
    }

    /// The rest of `check_update` after the decode: `body` (decoded under `limits`, `wire_bytes`
    /// long) checked against this document as one update.
    ///
    /// The order of its refusals: structure first, then cost, then budget. A
    /// malformed update is named malformed, not over budget: the structural checks (the graph's
    /// steps, the fold check `MPCE-E995`) come before the cost of storing it (the append test,
    /// `MPCE-E960` / `MPCE-E574`), and the document budget (`MPCE-E961`) is last. A later check
    /// slots in by the same rule.
    #[cfg(feature = "unstable-multi-writer")]
    fn check_decoded(
        &self,
        body: Body,
        wire_bytes: u64,
        admission: Admission,
        limits: &Limits,
        records: &dyn RecordSource,
        parts: RequestParts,
    ) -> Result<CheckedUpdate, Refusal> {
        self.refusals.spend_reset();
        self.check_decoded_inner(body, wire_bytes, admission, limits, records, parts)
            .map_err(|e| match e {
                e @ Refusal::OwnLineParents { .. } => e,
                e => self.charge_refused(e, wire_bytes),
            })
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn apply_inner(
        &mut self,
        token: CheckedUpdate,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        self.store.s_record_held(records)?;
        // MPCE-E1018: another writer changed the host's store (nothing taken)
        self.store.head_held(records)?;
        self.sr_store_current(records)?;
        // MPCE-E584: the purge window (nothing taken)
        self.switch_held()?;
        span!(ApTotal);
        if token.replica != self.store.graph.replica {
            return Err(Refusal::WrongReplica);
        }
        let mut token = token;
        // (hunks on request: `Engine::apply_without_hunks`)
        let hunks = token.hunks;
        // the limits the update was checked under (a request's are its request limits)
        let tlimits = token.limits;
        // S moving needs no new change to make the check stale: the token's base may now lack S, which is
        // `E264` or `E182` here and not a record its store refuses
        let g = &self.store.graph;
        let s_moved = !token
            .plan
            .step9
            .stable
            .iter()
            .copied()
            .eq(g.stable.iter().copied())
            && !planted!(self, ApplySkipsStableRecheck);
        if token.at != g.applied || s_moved {
            span!(ApRecheck);
            // a run new at the check may be held now: compared, so it needs its payload
            for (r, b) in token.update.runs.iter_mut().zip(&token.body.runs) {
                if r.payload.is_none() && self.store.graph.has(RawId::new(r.agent, r.start)) {
                    r.payload = Some(run_payload(&token.body, b, &tlimits)?);
                }
            }
            // the door's order at the recheck too: the limits between the
            // structural steps and the S-dependent ones
            let recheck_slot: PlanSlot = std::cell::RefCell::new(None);
            let recheck_limits = || -> R<()> {
                // the whole frame's counts, as at the check
                let frame: &[EventRun] = token.frame_runs.as_deref().unwrap_or(&token.body.runs);
                let c = self.causal_plan(frame, &token.parts)?;
                if token.frame_runs.is_none() {
                    *recheck_slot.borrow_mut() = Some(c);
                }
                Ok(())
            };
            token.plan = match self.store.graph.check_settled_limited(
                &token.update,
                token.admission,
                &token.settled,
                &self.refusals,
                &recheck_limits,
            ) {
                Ok(p) => p,
                Err(e) => {
                    if e == Refusal::RecheckNeedsCheck {
                        self.store.graph.hits.recheck_needs_check += 1;
                    }
                    return Err(e);
                }
            };
            let rulec_from = self
                .texts
                .roots
                .iter()
                .map(RootText::rulec_steps)
                .fold(0, u64::wrapping_add);
            let causal = match recheck_slot.into_inner() {
                Some(c) => c,
                None if token.frame_runs.is_some() => {
                    self.causal_plan_routing(&token.body.runs, &token.parts)?
                }
                None => self.causal_plan(&token.body.runs, &token.parts)?,
            };
            let refs = self.check_text(
                &token.body.roots,
                &token.new_body_runs(),
                origin_of(token.admission),
                true,
                &|id| self.store.graph.in_stable(id),
                causal.as_ref(),
            )?;
            token.rulec_walk = self
                .texts
                .roots
                .iter()
                .map(RootText::rulec_steps)
                .fold(0, u64::wrapping_add)
                .wrapping_sub(rulec_from);
            (token.plan.hits.ref_head, token.plan.hits.ref_walk) = (refs.ref_head, refs.ref_walk);
            let now = self.check_struct(
                &token.body.roots,
                &token.new_body_runs(),
                origin_of(token.admission),
                true,
                causal.as_ref(),
                &|id| self.store.graph.in_stable(id),
            )?;
            // the fresh plan takes this recheck's own steps
            now.charge(&mut token.plan, self.store.graph.charge_m());
            // what its runs add now (a run new at the check may be held now)
            let added = token
                .new_body_runs()
                .iter()
                .map(|r| crate::doc_bytes::run_bytes(r, self.store.limits()))
                .fold(0, u64::saturating_add);
            token.added_bytes = added;
        }
        // the budget again (O(1)): the document may have grown since the check (`MPCE-E961`, a
        // client's update only); nothing has changed yet
        self.check_budget(token.admission, token.added_bytes)?;
        // (over the new runs in place, no list built)
        let purges = token
            .plan
            .order
            .iter()
            .filter_map(|&i| token.body.runs.get(i))
            .any(|r| {
                r.segments
                    .iter()
                    .any(|s| matches!(s, Segment::TextPurge(_)))
            });
        if purges {
            self.holders_released()?;
            // a cut placed before now appends no piece from here on (MPCE-E1081): it would hold what
            // this purge erases
            #[cfg(feature = "unstable-history-archive")]
            if self.keeps_archive() {
                self.purge_started();
            };
        }
        if token.plan.is_noop() {
            self.store.graph.apply_plan(&token.update, &token.plan)?;
            // what the check computed stays, so a repeat of this resend reads nothing. It only fills
            // an owed digest: one erased since the check stays erased
            if !planted!(self, NoopDropsDigests) {
                for ((a, s), d) in std::mem::take(&mut token.settled) {
                    self.store.graph.settle_digest(RawId::new(a, s), d);
                }
            }
            return Ok(Change {
                ids: Vec::new(),
                at: self.store.graph.applied,
                update: None,
                record: None,
                stable_record: None,
                applied: Vec::new(),
                group: None,
                work_units: token.plan.units,
                merges: Vec::new(),
                peer_signals: token.peer_signals,
                split_parts: Vec::new(),
                solo: self.config.single_replica,
            });
        }
        // the new runs in the body's canonical order (by lamport: a causal order), the order
        // the record keeps, so a replay of the record reports the same stream
        let build = phase_guard!(ApBuild);
        // the new runs' indices sorted once (the record's order and the change's), and the
        // change's IDs and merges read from the token before its body moves into the record (the
        // runs moved, not cloned)
        let mut in_order: Vec<usize> = token.plan.order.clone();
        in_order.sort_unstable();
        let mut ids = Vec::with_capacity(in_order.len());
        let mut merges = Vec::new();
        for &i in &in_order {
            let Some(r) = token.update.runs.get(i) else {
                continue;
            };
            let start = eid(r.first())?;
            let id = ChangeId {
                agent: start.agent,
                run: IdRun { start, len: r.len },
            };
            if token
                .body
                .runs
                .get(i)
                .is_some_and(|b| b.segments.iter().all(Segment::is_merge))
            {
                merges.push(id);
            }
            ids.push(id);
        }
        let trimmed = token.trimmed;
        let every_run_new = as_decoded_premise(trimmed, in_order.len(), token.update.runs.len());
        let (body, roots_unchanged) =
            self.record_body_moved(std::mem::take(&mut token.body), &in_order)?;
        let as_decoded =
            store::AsDecoded::if_unchanged(every_run_new, roots_unchanged, token.update.wire_bytes);
        drop(build);
        // the relay update and the store record in one pass (their sections are shared; the
        // record is decoded back), for the position and epoch the store's next record takes
        let (rat, repoch) = self.store.next_record().ok_or(Refusal::CounterOverflow)?;
        let (update, rec_bytes) = phase!(
            ApEncodeUpdate,
            self.store
                .encode_change(&body, rat, repoch, &tlimits, as_decoded)
                .map_err(|e| self.record_too_large(e))?
        );
        // the relay
        // is the NEW runs re-encoded (a run already held, or trimmed below S, is not in it), so its
        // bytes, and its placement cap, can be smaller than those of the frame that passed the
        // door.
        // A relay over the placement bound is cut into parts, each within it (`cut_parts_keyed`, as
        // the encoder's), on that path only, before anything is staged: `Change::parts` keeps its
        // promise.
        let relay_inserts = body
            .runs
            .iter()
            .map(|r| insert_segments(&r.segments))
            .fold(0u64, u64::saturating_add);
        // A request of several parts may also hold more than one update does (`tlimits`): over this
        // document's own limits its relay is cut as well, or no peer would take it.
        let own = &self.config.limits;
        let segments = body.runs.iter().map(|r| r.segments.len()).sum::<usize>();
        let authors = || body.runs.iter().map(|r| r.agent).collect::<BTreeSet<_>>();
        let over = segments.max(body.roots.len()) as u64 > u64::from(own.events_per_update)
            || update.as_bytes().len() > own.frame_bytes
            || (body.runs.len() as u64 > u64::from(own.agents_per_relay)
                && authors().len() as u64 > u64::from(own.agents_per_relay));
        let split_parts =
            if false || (!over && place_fits(relay_inserts, update.as_bytes().len() as u64)) {
                Vec::new()
            } else {
                cut_parts_keyed(
                    &body.roots,
                    body.runs.clone(),
                    &self.config.limits,
                    &self.store.graph.pset_key,
                )?
            };
        if !false {
            let len = rec_bytes.as_bytes().len() as u64;
            debug_assert!(
                token.trimmed
                    || token.plan.order.len() != token.update.runs.len()
                    || len >= token.update.wire_bytes,
                "a record of {len} B for an update of {} B, every run new",
                token.update.wire_bytes
            );
            self.append_walk_test(&token.plan, &token.update, len, token.trimmed)?;
        }
        // the cap, for the walks below (0: none), and the text placements' limit: judged in the
        // check too, on the whole frame, so nothing but a test-only bug is refused here. The
        // walk itself is metered (each root's `walk`), never refused, and is at most the charge on
        // every replica (rope.rs `place_seg_bound`'s proof). The legacy path (the walk capped as
        // it runs) stays for test-only variants that read the replica's own representation.
        let cap = self.place_cap(token.update.wire_bytes);
        let legacy = self.place_charged_as_walked();
        // what the placements add to the walks' sum below, and whether they were judged by part
        let upfront = if legacy {
            0
        } else {
            place_charge(body.runs.iter())
        };
        let per_part = !legacy && placed_by_part(&token.part_bytes);
        self.place_limit(
            &body.runs,
            &token.parts,
            &token.part_bytes,
            token.update.wire_bytes,
        )?;
        let before = self.texts_before();
        let stage = phase_guard!(ApStageRuns);
        // atomic: every refusal comes before the store's append. A single-run apply
        // (`Doc::applies_in_place`) plans in place and writes the text layer in the commit, after
        // the append; any other is staged first, on copy-on-write state, written before the append
        // and restored on any refusal. Either way a refused apply leaves the state unchanged
        let in_place = self.applies_in_place(&body);
        let backup = if in_place { None } else { Some(self.stage()) };
        let walks: Vec<u64> = if in_place {
            self.texts.roots.iter().map(|r| r.walk).collect()
        } else {
            Vec::new()
        };
        // rule C's check-time steps count in the same sum
        let rulec_walk = token.rulec_walk;
        for rt in self.texts.roots.iter_mut() {
            rt.walk = 0;
            rt.walk_cap = if legacy { cap } else { 0 };
        }
        let lcap = cap;
        self.list_walk = crate::lists::PlaceWalk {
            steps: 0,
            cap: lcap,
        };
        // the test-only old order integrates after the commit, which takes the body
        let late = if planted!(self, CommitBeforeIntegrate) {
            Some((body.roots.clone(), body.runs.clone()))
        } else {
            None
        };
        drop(stage);
        let staged = if let Some((roots, runs)) = late {
            Ok(Applying::Late(roots, runs))
        } else if in_place {
            match body.runs.as_slice() {
                [run] => {
                    phase!(ApIntegrate, self.plan_in_place(&body.roots, run)).map(Applying::InPlace)
                }
                _ => Err(bug("an in-place apply of other than one run")),
            }
        } else {
            let refs: Vec<&EventRun> = body.runs.iter().collect();
            phase!(ApIntegrate, self.integrate_all(&body.roots, &refs))
                .and_then(|t| {
                    if hunks {
                        phase!(ApApplied, self.applied_of(t, &before))
                    } else {
                        Ok(Vec::new())
                    }
                })
                .map(Applying::Staged)
        };
        let staged = match staged {
            Ok(s) => s,
            Err(e) => {
                let injected = false;
                // (a test-only missing causal-past check lets such runs through, on purpose)
                // (the placement walk's cap is a budget refusal, not a disagreement)
                debug_assert!(
                    injected
                        || planted!(self, NoCausalPastCheck)
                        || matches!(e, Refusal::Budget { .. })
                        // the placement bound fault only: an invariant
                        // refusal raised on purpose, not a check/integrate disagreement; any
                        // other bound fault here still trips this assert
                        || matches!(
                            e,
                            Refusal::WalkBoundExceeded {
                                site: crate::refusal::WalkBoundSite::PlacementOverCharge,
                                ..
                            }
                        ),
                    "check_update accepted what the text layer refuses: {e:?}"
                );
                self.unstage(backup, &walks);
                return Err(e);
            }
        };
        // the placement walk (siblings compared, descendants followed: O(chain) per op beside a
        // long explicit chain or a wide sibling list) is charged to the update and bounded by its
        // own size, so a hostile update can't buy O(n) work per op: the walk stops at
        // the bound (each root's walk is capped while it runs; the sum is checked here) and the
        // update is refused whole (E960) with the staged state restored
        let list_steps = if self.list_walk.cap == 0 {
            0
        } else {
            self.list_walk.steps
        };
        self.list_walk = crate::lists::PlaceWalk::default();
        // the text placement's part: its up-front charge, or the walk as it ran
        // (the test-only legacy path); the walk is metered either way (`Change::work_units` below)
        let text_walk: u64 = if legacy {
            self.texts
                .roots
                .iter()
                .map(|r| r.walk)
                .fold(0, u64::saturating_add)
        } else {
            upfront
        };
        let walk: u64 = text_walk
            .saturating_add(list_steps)
            .saturating_add(rulec_walk);
        // (a request judged part by part above: its text charge is judged there, not again here
        // against the merged frame's cap)
        // test-only bug: the merged frame's cap judges the text charge here again
        let judged = if per_part && !false {
            walk.saturating_sub(text_walk)
        } else {
            walk
        };
        // what the call spent (`Change::work_units`): the walk as it ran (metered), never the
        // up-front charge, which only judges
        let metered: u64 = self
            .texts
            .roots
            .iter()
            .map(|r| r.walk)
            .fold(0u64, u64::saturating_add)
            .saturating_add(list_steps)
            .saturating_add(rulec_walk);
        let draws = false;
        let allowance = if draws {
            cap
        } else {
            cap.saturating_add(rulec_walk)
        };
        if cap != 0 && judged > allowance {
            self.unstage(backup, &walks);
            return Err(Refusal::Budget {
                needed: judged,
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        for rt in self.texts.roots.iter_mut() {
            rt.walk_cap = 0;
        }
        // the record holds exactly the runs the token checked against this graph state (at its
        // position, or checked again above), so the store's check of it skips their lamport and
        // agent-line step (`Store::append_checked_change`)
        // (moved, not cloned: nothing reads the token's step-9 result after the append)
        let (units, charged_to, charge, hits) = (
            token.plan.units,
            token.plan.charged_to,
            token.plan.charge,
            token.plan.hits,
        );
        let step9 = token.plan.step9;
        let rec_bytes = Some(rec_bytes);
        // the append's undo log, for a commit fault's poisoned reads (`graph::undo`)
        self.store.arm_undo();
        let record = match phase!(
            ApAppend,
            self.store.append_checked_change(
                body,
                units,
                step9,
                rec_bytes.map(|b| (rat, repoch, b))
            )
        ) {
            Ok(r) => r,
            Err(e) => {
                self.store.disarm_undo();
                // a reused step-9 result the walk contradicts is a bug (only the test-only one may)
                debug_assert!(
                    e != crate::graph::check::STEP9_STALE || planted!(self, Step9ReusesStale),
                    "apply passed a stale step-9 result"
                );
                let rank_planted = false;
                debug_assert!(
                    e != crate::graph::check::STEP6_STALE || rank_planted,
                    "the store's reused step-6 order disagrees with the sort"
                );
                self.unstage(backup, &walks);
                return Err(e);
            }
        };
        // the commit: the store has taken the change, so nothing below refuses (only an invariant
        // failure, MPCE-E990, can: see `Doc::committed`)
        let applied = self.committed(|d| -> R<Vec<Applied>> {
            commit_point()?;
            // the client's charge (the record is admitted as the host's own relay)
            if let Some(a) = charged_to {
                if let Some(log) = d.store.graph.agents.get_mut(&a) {
                    log.charged = log.charged.saturating_add(charge);
                }
            }
            commit_point()?;
            let applied = match staged {
                Applying::Staged(a) => a,
                // in place: the text layer written now, as planned
                Applying::InPlace(p) if hunks => d.write_in_place(p, &before)?,
                Applying::InPlace(p) => {
                    d.write_in_place_quiet(p)?;
                    Vec::new()
                }
                // the test-only old order: the store committed, then the text layer
                Applying::Late(roots, runs) => {
                    let t = d.integrate_all(&roots, &runs.iter().collect::<Vec<_>>())?;
                    if hunks {
                        d.applied_of(t, &before)?
                    } else {
                        Vec::new()
                    }
                }
            };
            // the update's own check: step 7 and the causal-past check, which the store's doesn't repeat
            let seen = &mut d.store.graph.hits;
            seen.line_fast += hits.line_fast;
            seen.line_shortcut += hits.line_shortcut;
            seen.line_walk += hits.line_walk;
            seen.ref_head += hits.ref_head;
            seen.ref_walk += hits.ref_walk;
            commit_point()?;
            Ok(applied)
        })?;
        // committed, so the undo log goes (a commit fault returned above and keeps it)
        self.store.disarm_undo();
        Ok(Change {
            ids,
            at: self.store.graph.applied,
            split_parts,
            solo: self.config.single_replica,
            update: Some(update),
            record: Some(record),
            stable_record: None,
            applied,
            group: None,
            work_units: units.saturating_add(metered),
            merges,
            peer_signals: token.peer_signals,
        })
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn charge_refused(&self, e: Refusal, wire_bytes: u64) -> Refusal {
        let (reached, d, pops) = self.refusals.read_spend();
        let m = self.store.graph.charge_m();
        // the frame-only charges taken before their work (the NotFollowed scan's P_frame)
        let charged = crate::graph::work::walk_units(self.refusals.read_charged_pops(), m);
        let spent = crate::refusal::WorkSpent {
            units: crate::graph::work::units(wire_bytes, if reached { d } else { 0 }, m)
                .saturating_add(charged)
                .saturating_add(u64::from(planted!(self, RefusedSpendOffByOne))),
            local_walk_units: crate::graph::work::walk_units(pops, m),
        };
        let e = e.with_spent(spent);
        let skew = 0;
        self.refusals
            .add_refused_work(e.work_spent().total().saturating_add(skew));
        e
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn check_decoded_inner(
        &self,
        body: Body,
        wire_bytes: u64,
        admission: Admission,
        limits: &Limits,
        records: &dyn RecordSource,
        parts: RequestParts,
    ) -> Result<CheckedUpdate, Refusal> {
        // the host's store holds the S record set_stable returned before anything is admitted under
        // it (MPCE-E580): O(1). Here, on the path a single update and a
        // request of several parts both take
        self.store.s_record_held(records)?;
        // a payload only for a run this replica holds: a resend, whose digest is compared. A new
        // run's digest is owed, from the record it becomes
        let graph = &self.store.graph;
        // the resend below S: each run's part below its agent's cut
        // is held whatever it says and leaves the update (`below_s`); the rest is judged on its own.
        // The heads cut off are compared only for the local meter.
        // The update-only limits count the WHOLE frame as received: the trim
        // below is this replica's (its S), and the frame's counts are the encoder's at every
        // receiver; so the pre-trim runs are kept for the limits, only when the trim will cut
        let frame_runs: Option<Vec<EventRun>> = body
            .runs
            .iter()
            .any(|r| r.seq.get() < graph.below_s_cut(r.agent.get()))
            .then(|| body.runs.clone());
        let cut = crate::below_s::trim(body, &|a| graph.below_s_cut(a))?;
        let (body, trimmed) = (cut.body, !cut.heads.is_empty());
        let mut peer_signals: Vec<crate::signal::PeerSignal> = Vec::new();
        let below_heads: Option<Vec<crate::graph::DecodedRun>> = if trimmed {
            let heads = Body::new(body.roots.clone(), cut.heads);
            Some(
                body_runs_for(&heads, BodyFrom::Wire, limits, &|_, _| true)?
                    .into_iter()
                    .map(|r| r.run)
                    .collect(),
            )
        } else {
            None
        };
        let runs = phase!(
            CuBodyRuns,
            body_runs_for(&body, BodyFrom::Wire, limits, &|a, s| graph
                .has(RawId::new(a, s)))?
        );
        let u = DecodedUpdate {
            runs: runs.into_iter().map(|r| r.run).collect(),
            wire_bytes,
        };
        let wanted: Vec<(u64, u64)> = u
            .runs
            .iter()
            .filter(|r| {
                !r.purged
                    && graph
                        .agents
                        .get(&r.agent)
                        .and_then(|l| l.entry_at(r.start))
                        .is_some_and(|e| {
                            e.start == r.start && e.len == r.len && e.content == ContentDigest::Owed
                        })
            })
            .map(|r| (r.agent, r.start))
            .collect();
        let owed = self.store.owed_digests(records, &wanted, u.wire_bytes);
        // the below-S compare: where this replica can
        // tell, the meter and a signal per run. A held change whose digest is owed is read from its
        // record under what the update's own recompute left of the bound; it NEVER refuses: a read
        // error or the bound passed is "cannot tell" (no signal, no meter). Its bytes are the
        // replica's upkeep (`read`, the maintenance units), never the update's units
        let mut below_read = 0u64;
        let mut below_settled = SettledDigests::new();
        if let Some(hr) = &below_heads {
            let left = match &owed {
                Ok((_, n, _)) => store::recompute_bound(u.wire_bytes).saturating_sub(*n),
                Err(_) => 0,
            };
            let want = graph.below_s_owed(hr);
            if let Ok((d, n, _)) = self.store.owed_digests_within(records, &want, left) {
                (below_settled, below_read) = (d, n);
            }
            let differs = graph.resend_below_s_differs(hr, &below_settled);
            if !differs.is_empty() {
                self.refusals.resend_below_s(differs.len() as u64);
            }
            for (a, s, len) in differs {
                let start = eid(RawId::new(a, s))?;
                peer_signals.push(crate::signal::PeerSignal::ResendDiffersBelowS {
                    run: IdRun { start, len },
                });
            }
        }
        let (mut settled, read, read_bodies) = owed?;
        let read = read.saturating_add(below_read);
        // the update-only limits run inside the graph check, after its structural steps and before
        // its first S-dependent one; the plan they build is kept for below
        let causal_slot: PlanSlot = std::cell::RefCell::new(None);
        let limit_runs: &[EventRun] = frame_runs.as_deref().unwrap_or(&body.runs);
        let update_limits = || -> R<()> {
            // its own phase: the plan and P, the fold's cost
            let c = phase!(CuLimits, {
                // the text placements' limit first: one count of the frame's inserts
                if !planted!(self, CheckSkipsPlaceLimit) {
                    // each run alone first: an update with a run over the limit is over it however
                    // it is split
                    self.place_run_limit(&body.roots, limit_runs.iter())?;
                    // and what the trim left of a run across its agent's cut, as a run of its own.
                    // This verdict reads this replica's S, and that is right here: a receiver can
                    // only have S at the end of a run's first part if it took that part as a change
                    // of its own, so its line already differs from everybody who holds the run
                    // whole, and above S the two would meet E178 anyway. No pair of honest replicas
                    // that agreed before disagrees because of this rule. (A run the encoder makes
                    // may hold a last part that is over the limit alone; S is never inside it.)
                    if frame_runs.is_some() {
                        let cut = |r: &&EventRun| r.seq.get() == graph.below_s_cut(r.agent.get());
                        self.place_run_limit(&body.roots, body.runs.iter().filter(cut))?;
                    }
                    self.place_limit(limit_runs, &parts.ranges, &parts.bytes, wire_bytes)?;
                }
                self.causal_plan(limit_runs, &parts.ranges)
            })?;
            // the text check routes the trimmed runs by their own starts: when the trim cut, its plan
            // is built from the trimmed body below (as before), after the frame's counts passed here
            if frame_runs.is_none() {
                *causal_slot.borrow_mut() = Some(c);
            }
            Ok(())
        };
        let mut plan = phase!(
            CuCheck,
            self.store.graph.check_settled_limited(
                &u,
                admission,
                &settled,
                &self.refusals,
                &update_limits
            )?
        );
        // a genuine no-op: the whole of each record it read, for `apply` to keep
        if plan.is_noop() && !planted!(self, NoopKeepsOnlyWanted) {
            self.store.owed_rest(read_bodies, &mut settled)?;
        }
        // the below-S digests read, for `apply` to settle on a no-op as the update's own: the cache
        // only (Owed to Known), after every check that reads `settled`
        for (k, d) in below_settled {
            settled.entry(k).or_insert(d);
        }
        // a recompute goes on the token as the replica's own upkeep, a new change of the record's size:
        // metered if this check reaches `apply`, a refused check meters nothing.
        if read > 0 {
            plan.maintenance = crate::graph::work::units(read, 0, self.store.graph.charge_m());
            if planted!(self, MaintenanceCharged) {
                plan.units = plan.units.saturating_add(plan.maintenance);
                plan.charge = plan
                    .charge
                    .saturating_add(crate::graph::work::sender_charge(
                        read,
                        self.store.graph.charge_m(),
                    ));
            }
        }
        let new: Vec<&EventRun> = plan
            .order
            .iter()
            .filter_map(|&i| body.runs.get(i))
            .collect();
        // purge is a host verb (`Engine::purge`, or a relay between the host's replicas): a
        // client's update carrying a new purge is refused outright.
        // A byte-identical resend of a held purge is a no-op, not a new purge.
        // Only a
        // local purge, the host's own replicas (Relay) and a load (Store) carry purges.
        if matches!(admission, Admission::Client { .. } | Admission::Peer)
            && !planted!(self, ClientPurgeAllowed)
            && new.iter().any(|r| {
                r.segments
                    .iter()
                    .any(|s| matches!(s, Segment::TextPurge(_)))
            })
        {
            return Err(Refusal::PurgeNotAllowed);
        }
        let rulec_from = self
            .texts
            .roots
            .iter()
            .map(RootText::rulec_steps)
            .fold(0, u64::wrapping_add);
        // the causal-past check's limits (MPCE-E997), read from the update alone before any walk: the
        // plan the graph check's limits built, or (a check that never reached them) built here
        let causal = match causal_slot.into_inner() {
            Some(c) => c,
            // the trim cut: the trimmed body's plan, for routing, with no limit (they ran on the frame)
            None if frame_runs.is_some() => self.causal_plan_routing(&body.runs, &parts.ranges)?,
            None => self.causal_plan(&body.runs, &parts.ranges)?,
        };
        let refs = phase!(
            CuCheckText,
            self.check_text(
                &body.roots,
                &new,
                origin_of(admission),
                true,
                &|id| self.store.graph.in_stable(id),
                causal.as_ref()
            )?
        );
        let rulec_walk = self
            .texts
            .roots
            .iter()
            .map(RootText::rulec_steps)
            .fold(0, u64::wrapping_add)
            .wrapping_sub(rulec_from);
        (plan.hits.ref_head, plan.hits.ref_walk) = (refs.ref_head, refs.ref_walk);
        let steps = phase!(
            CuCheckStruct,
            self.check_struct(
                &body.roots,
                &new,
                origin_of(admission),
                true,
                causal.as_ref(),
                &|id| self.store.graph.in_stable(id),
            )?
        );
        steps.charge(&mut plan, self.store.graph.charge_m());
        // the NotFollowed scan's charge joins the update's units
        let scan = self.check_merges(&new)?;
        plan.units = plan.units.saturating_add(scan);
        // the append test with nothing applied: the walk
        // against the ceiling of the record this update makes, so an update the store would refuse
        // is refused here, typed (`MPCE-E960` if it resent a held run, else `MPCE-E574`, the index the
        // record would take: `Doc::append_walk_test`). The ceiling never
        // falls as the record grows, so the record is encoded only when the walk passes the ceiling
        // of an empty one: honestly never, as the walk is inside walk_bound(n, d̂, m) already
        if !plan.is_noop() && !false {
            let m = self.store.graph.charge_m();
            if crate::graph::work::walk_units(plan.step9.walk_logical, m)
                > append_test_ceiling(0, plan.step9.d_hat_b3, m)
            {
                let rbody = self.record_body(&body, &plan.order)?;
                let (rat, repoch) = self.store.next_record().ok_or(Refusal::CounterOverflow)?;
                let (_, rec) = self
                    .store
                    .encode_change(&rbody, rat, repoch, limits, None)
                    .map_err(|e| self.record_too_large(e))?;
                self.append_walk_test(&plan, &u, rec.as_bytes().len() as u64, trimmed)?;
            }
        }
        let added_bytes = new
            .iter()
            .map(|r| crate::doc_bytes::run_bytes(r, self.store.limits()))
            .fold(0, u64::saturating_add);
        self.check_budget(admission, added_bytes)?;
        span!(CuToken);
        let mut authors = Vec::new();
        for a in &plan.authors {
            authors.push(AgentId::new(*a).ok_or(bug("author"))?);
        }
        let mut new_runs = Vec::new();
        for r in plan.order.iter().filter_map(|&i| u.runs.get(i)) {
            new_runs.push(IdRun {
                start: eid(r.first())?,
                len: r.len,
            });
        }
        new_runs.sort();
        Ok(CheckedUpdate {
            replica: self.store.graph.replica,
            at: self.store.graph.applied,
            admission,
            limits: *limits,
            body,
            update: u,
            settled,
            plan,
            authors,
            new_runs,
            added_bytes,
            rulec_walk,
            trimmed,
            parts: parts.ranges,
            part_bytes: parts.bytes,
            frame_runs,
            peer_signals,
            hunks: true,
        })
    }
}

/// Digest domain separator: a poisoned document's state digest (frozen format bytes).
pub(crate) const DIGEST_DOMAIN_POISONED: &[u8] =
    b"\xFFmpce state_digest_resident_free: poisoned (MPCE-E990)";

/// The refusal of every call on a poisoned document (`Doc::is_poisoned`).
const POISONED: &str = "poisoned: a commit failed after the store's append; drop the document and reload it from the host's records";

/// A single-run apply planned in place, with no staged backup. Every
/// refusal is the plan's ([`Doc::plan_in_place`]: the root names, the pieces, each insert's
/// placement and its walk under the update's cap); the writes come after the store's append, in
/// the commit ([`Doc::write_in_place`]), and can't refuse (MPCE-E990 only, poisoning the document).
#[cfg(feature = "unstable-multi-writer")]
struct InPlace {
    /// The op log's key and entry for the run.
    key: RawId,
    wire: EventRun,
    /// The run's writes, in segment order.
    writes: Vec<InPlaceWrite>,
}

/// One write of an [`InPlace`] apply.
#[cfg(feature = "unstable-multi-writer")]
enum InPlaceWrite {
    Hide {
        root: usize,
        id: RawId,
        len: u64,
    },
    Insert {
        root: usize,
        seg: Seg<'static>,
        len: u64,
        at: PlannedInsert,
    },
}

/// What an apply integrates: staged (written before the append, on a backup), in place (written
/// in the commit), or the test-only old order (written in the commit, after the store).
#[cfg(feature = "unstable-multi-writer")]
enum Applying {
    Staged(Vec<Applied>),
    InPlace(InPlace),
    Late(Vec<String>, Vec<EventRun>),
}

struct EditWrites<'a> {
    hides: Vec<(usize, RawId, u64)>,
    inserts: Vec<(usize, Seg<'a>, RawId, u64)>,
    wires: Option<EditWires>,
    agent: u64,
}

/// An edit's op-log runs ([`EditWrites`]): the merge runs, then the action's runs.
type EditWires = (Vec<EventRun>, Placed);

/// An action's runs after the placement split ([`Doc::split_for_placement`]): one run, held
/// without a `Vec`, or several.
#[derive(Clone, Debug)]
enum Placed {
    One(EventRun),
    Many(Vec<EventRun>),
}

/// [`Placed`]'s runs, by value, in order.
type PlacedIter = std::iter::Chain<std::option::IntoIter<EventRun>, std::vec::IntoIter<EventRun>>;

impl Placed {
    /// The runs, in order.
    fn as_slice(&self) -> &[EventRun] {
        match self {
            Placed::One(r) => std::slice::from_ref(r),
            Placed::Many(v) => v,
        }
    }

    /// The runs' wire forms, in the same shape.
    fn wire_forms(&self) -> Placed {
        match self {
            Placed::One(r) => Placed::One(wire_form(r.clone())),
            Placed::Many(v) => Placed::Many(v.iter().cloned().map(wire_form).collect()),
        }
    }
}

impl IntoIterator for Placed {
    type Item = EventRun;
    type IntoIter = PlacedIter;

    fn into_iter(self) -> PlacedIter {
        match self {
            Placed::One(r) => Some(r).into_iter().chain(Vec::new()),
            Placed::Many(v) => None.into_iter().chain(v),
        }
    }
}

impl Doc {
    fn sr_store_current(&self, records: &dyn RecordSource) -> R<()> {
        if self.config.single_replica {
            self.store.head_not_behind(records)
        } else {
            Ok(())
        }
    }

    /// A commit: what `edit_as` or `apply` writes after the store's append took the change. Nothing
    /// in it refuses; an error is an invariant broken (MPCE-E990), with the fault hook's write
    /// points ([`commit_point`]) counted while it runs. `purge` also passes a store refusal after
    /// its take through here (an engine bug), so the flag keeps one writer.
    ///
    /// The poisoned document's history reads name the
    /// state before the call from the append's undo log, which the caller disarms only after a
    /// commit that succeeded (`graph::undo`).
    fn committed<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        let r = f(self);
        if r.is_err() {
            self.poisoned = Some(POISONED);
        }
        r
    }

    /// **The in-place predicate**: whether an apply of `body`'s new runs
    /// runs in place, with no copy-on-write staging. Exactly one new run, whose segments are text
    /// deletes, merges and at most one text insert: a hide moves no element and no placement, so
    /// the one insert's placement read before the run's hides are written is the one it gets after
    /// them. Every other shape (several runs, a second insert, a purge, a structured op) is staged
    /// as before: a later op's placement can read what an earlier one wrote.
    #[cfg(feature = "unstable-multi-writer")]
    fn applies_in_place(&self, body: &Body) -> bool {
        if planted!(self, CommitBeforeIntegrate) || planted!(self, MergeTouchesState) {
            return false;
        }
        let [run] = body.runs.as_slice() else {
            return false;
        };
        let mut inserts = 0usize;
        for s in &run.segments {
            match s {
                Segment::TextInsert(_) => inserts += 1,
                Segment::TextDelete(_) => {}
                s if s.is_merge() => {}
                _ => return false,
            }
        }
        inserts <= 1
    }

    /// The plan of an in-place apply (see [`InPlace`]): what `integrate_run` would write, decided
    /// with no document write (the derived tour and the walk counters aside).
    #[cfg(feature = "unstable-multi-writer")]
    fn plan_in_place(&mut self, names: &[String], run: &EventRun) -> R<InPlace> {
        let agent = run.agent.get();
        let mut seq = run.seq.get();
        let mut wire = phase!(IntOpLog, wire_form(run.clone()));
        let mut writes = Vec::new();
        for (seg, wseg) in run.segments.iter().zip(wire.segments.iter_mut()) {
            if seg.is_merge() {
                seq = seq.saturating_add(seg.len());
                continue;
            }
            let name = names
                .get(seg_root(seg)? as usize)
                .ok_or(bug("segment root outside the table"))?;
            let root = self.texts.index(name).ok_or(bug("a checked root"))?;
            set_root(wseg, u32::try_from(root).map_err(|_| bug("root index"))?);
            match seg {
                Segment::TextInsert(x) => {
                    let first = RawId::new(agent, seq);
                    let (parent, side) = match (x.side, x.left, x.right) {
                        (CSide::Right, LeftOrigin::Elem(e), _) => (Some(raw(e)), Side::Right),
                        (CSide::Right, LeftOrigin::Start, _) => (None, Side::Right),
                        (CSide::Left, _, RightOrigin::Elem(e)) => (Some(raw(e)), Side::Left),
                        (CSide::Left, _, RightOrigin::End) => {
                            return Err(bug("a left child of the end"))
                        }
                    };
                    let ro = match x.right {
                        RightOrigin::Elem(e) => Some(raw(e)),
                        RightOrigin::End => None,
                    };
                    let seg = Seg {
                        first,
                        parent,
                        side,
                        ro,
                        pieces: pieces_of(x)?,
                    };
                    let at = self
                        .texts
                        .roots
                        .get_mut(root)
                        .ok_or(bug("root index"))?
                        .plan_insert(&seg)?;
                    writes.push(InPlaceWrite::Insert {
                        root,
                        seg,
                        len: x.len,
                        at,
                    });
                }
                Segment::TextDelete(x) => writes.push(InPlaceWrite::Hide {
                    root,
                    id: raw(x.target.start),
                    len: x.target.len,
                }),
                _ => {
                    return Err(bug(
                        "an in-place apply holds a segment its predicate excludes",
                    ))
                }
            }
            seq = seq.saturating_add(seg.len());
        }
        Ok(InPlace {
            key: RawId::new(agent, run.seq.get()),
            wire,
            writes,
        })
    }

    /// The commit of an in-place apply: its writes in segment order (as `integrate_run` makes
    /// them), each a write point, then the op log, then the hunks.
    #[cfg(feature = "unstable-multi-writer")]
    fn write_in_place(
        &mut self,
        p: InPlace,
        before: &BTreeMap<usize, (String, Vec<RawId>)>,
    ) -> R<Vec<Applied>> {
        let mut t = Touched::default();
        for w in p.writes {
            match w {
                InPlaceWrite::Hide { root, id, len } => self.hide(root, id, len, &mut t)?,
                InPlaceWrite::Insert { root, seg, len, at } => {
                    self.texts
                        .roots
                        .get_mut(root)
                        .ok_or(bug("root index"))?
                        .integrate_planned(&seg, &at)?;
                    t.root(root).ins.push((seg.first, len));
                    t.note_new(seg.first, len);
                }
            }
            commit_point()?;
        }
        if self.resident {
            phase!(IntOpLog, self.ops.insert(p.key, Arc::new(p.wire)));
            commit_point()?;
        }
        phase!(ApApplied, self.applied_of(t, before))
    }

    /// [`Doc::write_in_place`] with no hunks (`Engine::apply_without_hunks`): the same
    /// writes and write points in the same order, with no `Touched` built. The hide takes the same
    /// partition as `Doc::hide` ([`Doc::hide_quiet`]), so the write sequence, and hence the state, is
    /// the hunks-on path's by construction (the twin row, `hunks_off_and_hunks_on_twins_agree`).
    #[cfg(feature = "unstable-multi-writer")]
    fn write_in_place_quiet(&mut self, p: InPlace) -> R<()> {
        // the insert written so far (an in-place apply has at most one, segment order as `note_new`)
        let mut own: OwnInsert = None;
        for w in p.writes {
            match w {
                InPlaceWrite::Hide { root, id, len } => self.hide_quiet(root, id, len, own)?,
                InPlaceWrite::Insert { root, seg, len, at } => {
                    self.texts
                        .roots
                        .get_mut(root)
                        .ok_or(bug("root index"))?
                        .integrate_planned(&seg, &at)?;
                    own = Some((seg.first, len));
                }
            }
            commit_point()?;
        }
        if self.resident {
            phase!(IntOpLog, self.ops.insert(p.key, Arc::new(p.wire)));
            commit_point()?;
        }
        Ok(())
    }

    /// [`Doc::hide`]'s partition, for a change with at most the one insert `own` (so no
    /// `Touched::split_new` map): the parts of `id .. id + len` inside and outside `own`, in ID
    /// order, each hidden on its own, as `split_new` splits them.
    fn hide_quiet(&mut self, root: usize, id: RawId, len: u64, own: OwnInsert) -> R<()> {
        span!(IntHide);
        let own = own.filter(|(o, _)| o.agent == id.agent);
        let end = id.seq.saturating_add(len);
        let mut cur = id.seq;
        while cur < end {
            let cut = quiet_cut(cur, end, own);
            self.texts
                .roots
                .get_mut(root)
                .ok_or(bug("root index"))?
                .hide_quiet(RawId::new(id.agent, cur), cut - cur)?;
            cur = cut;
        }
        Ok(())
    }

    /// Put back what an apply wrote before its commit: the staged state, or, in place, the walk
    /// counters it moved (its plan wrote nothing else; a tour it built stays, as `restore` keeps one).
    #[cfg(feature = "unstable-multi-writer")]
    fn unstage(&mut self, backup: Option<Staged>, walks: &[u64]) {
        match backup {
            Some(b) => self.restore(b),
            None => {
                for (rt, w) in self.texts.roots.iter_mut().zip(walks) {
                    rt.walk = *w;
                    rt.walk_cap = 0;
                }
                self.list_walk = crate::lists::PlaceWalk::default();
            }
        }
    }

    /// [`Doc::edit_writes`] with no hunks (`Engine::edit_without_hunks`): the same writes and write
    /// points; no `applied_of`, no `Touched`. On the deferred path a hide runs before the inserts, so
    /// the hide is one part ([`Doc::hide_quiet`] with no own insert), `Doc::hide`'s partition there.
    fn edit_writes_quiet(&mut self, w: EditWrites<'_>) -> R<Vec<Applied>> {
        commit_point()?;
        for (root, id, n) in w.hides {
            phase!(EditDelete, self.hide_quiet(root, id, n, None)?);
            commit_point()?;
        }
        for (root, seg, _, _) in w.inserts {
            phase!(
                EditIntegrate,
                self.texts
                    .roots
                    .get_mut(root)
                    .ok_or(bug("root index"))?
                    .integrate(&seg)?
            );
            commit_point()?;
        }
        if let Some((merge_wires, run_wires)) = w.wires {
            for mw in merge_wires.into_iter().chain(run_wires) {
                phase!(
                    EditOpsInsert,
                    self.ops
                        .insert(RawId::new(w.agent, mw.seq.get()), Arc::new(mw))
                );
                commit_point()?;
            }
        }
        Ok(Vec::new())
    }

    /// An edit's commit (see [`EditWrites`]): each write a point of its own.
    fn edit_writes(
        &mut self,
        w: EditWrites<'_>,
        mut t: Touched,
        before: &BTreeMap<usize, (String, Vec<RawId>)>,
    ) -> R<Vec<Applied>> {
        commit_point()?;
        for (root, id, n) in w.hides {
            phase!(EditDelete, self.hide(root, id, n, &mut t)?);
            commit_point()?;
        }
        for (root, seg, first_id, n) in w.inserts {
            phase!(
                EditIntegrate,
                self.texts
                    .roots
                    .get_mut(root)
                    .ok_or(bug("root index"))?
                    .integrate(&seg)?
            );
            t.root(root).ins.push((first_id, n));
            t.note_new(first_id, n);
            commit_point()?;
        }
        if let Some((merge_wires, run_wires)) = w.wires {
            for mw in merge_wires.into_iter().chain(run_wires) {
                phase!(
                    EditOpsInsert,
                    self.ops
                        .insert(RawId::new(w.agent, mw.seq.get()), Arc::new(mw))
                );
                commit_point()?;
            }
        }
        phase!(EditApplied, self.applied_of(t, before))
    }
}

impl Engine for Doc {
    type Snapshot = Snapshot;
    #[cfg(feature = "unstable-multi-writer")]
    type Checked = CheckedUpdate;

    fn new(schema: Schema, config: Config) -> Result<Self, Refusal> {
        // a store's header holds its secret's check value, so none can be made without a secret
        if config.store_secret.is_none() {
            return Err(Refusal::StoreSecretMissing);
        }
        let nonce = store::checked_nonce(
            config.store_nonce.as_ref(),
            &config.digest_key,
            config.store_secret.as_ref(),
        )?;
        check_floor(&config.limits)?;
        check_part_cap(&config.limits)?;
        let names = text_roots(&schema)?;
        let epoch = config.epoch.unwrap_or(crate::codec::id::Epoch::new(0));
        // a native store: required bit 3 and the host's nonce; bit 5 (structured roots) from
        // creation when the schema has a list or map root
        let structured = names.1.iter().any(|k| !matches!(k, RootKind::Text));
        let header = store::new_native_header(nonce, structured);
        let mut store = Store::new(config.digest_key.clone(), config.limits, epoch, header)
            .with_secret(&config.digest_key, config.store_secret.as_ref());
        store.graph.resident_cap = config.resident_cap;
        let mut doc = Doc::fresh(schema, config, names, store)?;
        doc.sr_drop_kids_s();
        doc.sr_check_kids_at_rest("new");
        Ok(doc)
    }

    fn load(
        schema: Schema,
        config: Config,
        records: &dyn RecordSource,
    ) -> Result<(Self, LoadReport), LoadFailure> {
        let (mut doc, report) = Doc::load_keeping_kids_s(schema, config, records, None)?;
        // the replay's judge has read kids_s; the mode keeps it no longer
        doc.sr_drop_kids_s();
        doc.sr_check_kids_at_rest("load");
        Ok((doc, report))
    }

    fn estimate_load(records: &dyn RecordSource) -> LoadEstimate {
        crate::graph::metering::estimate_load(records)
    }

    fn units_of(text: &str) -> u64 {
        text.chars().count() as u64
    }

    fn snapshot(&self) -> Result<Snapshot, Refusal> {
        self.alive()?;
        if self.live_snapshots() >= self.config.max_snapshots {
            return Err(Refusal::SnapshotCap);
        }
        Ok(Snapshot {
            inner: Arc::new(SnapState {
                schema: self.schema.clone(),
                texts: self.texts.clone(),
                structs: self.structs.clone(),
                graph: self.store.graph.fork(),
                _live: self.live.clone(),
                _parent_holds: self.parent_holds.clone(),
            }),
        })
    }

    fn fork(&self, at: Option<&Version>, nonce: StoreNonce) -> Result<Self, Refusal> {
        self.alive()?;
        // the host's nonce for the store the fork may become, checked first whichever it becomes:
        // all zero or key-equal is `MPCE-E582`, nothing forked
        let nonce = store::checked_nonce(
            Some(&nonce),
            &self.config.digest_key,
            self.config.store_secret.as_ref(),
        )?;
        // and one equal to this document's own (its record 0's) is refused too: the engine holds
        // it, so the check is free
        if nonce == self.store.header().nonce {
            return Err(Refusal::StoreNonceInvalid);
        }
        let here = self.store.graph.version()?;
        let f = match at {
            None => self.twin(),
            Some(v) if *v == here => self.twin(),
            Some(v) => {
                // a fork at an earlier version in the mode keeps no kids_s either
                let mut f = self.fork_at(v, nonce)?;
                f.sr_drop_kids_s();
                f
            }
        };
        f.sr_check_kids_at_rest("fork");
        // the purge rule E964: a fork holds this document and every ancestor it still holds, until
        // it is dropped or detached (`Engine::into_independent`). Attached here, on both paths,
        // never in `twin()`: an in-flight `CutJob` holds nothing
        Ok(f.held_by(self))
    }

    fn into_independent(mut self) -> Self {
        self.parent_holds.clear();
        self
    }

    fn edit_as(
        &mut self,
        agent: AgentId,
        edits: &[Edit],
        opts: &EditOptions,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        self.edit_any(agent, edits, opts, records, true)
    }

    fn edit_without_hunks(
        &mut self,
        agent: AgentId,
        edits: &[Edit],
        opts: &EditOptions,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        self.edit_any(agent, edits, opts, records, false)
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn check_update(
        &self,
        update: Untrusted<'_>,
        admission: Admission,
        records: &dyn RecordSource,
    ) -> Result<CheckedUpdate, Refusal> {
        self.alive()?;
        // single-replica mode: no update from another replica (MPCE-E1008, nothing changed)
        if !false {
            self.not_single_replica()?;
        }
        span!(CuTotal);
        let decoded = phase!(
            CuDecode,
            Codec::decode_update(update, &self.config.limits).map_err(Refusal::Decode)?
        );
        self.check_decoded(
            decoded.into_body(),
            update.0.len() as u64,
            admission,
            &self.config.limits,
            records,
            RequestParts::default(),
        )
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn check_update_parts(
        &self,
        parts: &[Untrusted<'_>],
        admission: Admission,
        records: &dyn RecordSource,
    ) -> Result<CheckedUpdate, Refusal> {
        self.alive()?;
        // single-replica mode: no update from another replica (MPCE-E1008, nothing changed)
        if !false {
            self.not_single_replica()?;
        }
        match (parts, admission) {
            ([], _) => Err(Refusal::RequestMalformed),
            // one part: exactly `check_update`, under the document's own limits
            ([one], _) => self.check_update(*one, admission, records),
            // the request limits are a relay's or a peer's only: a client can't split its way
            // past frame_bytes
            (_, Admission::Client { .. }) => Err(Refusal::RequestMalformed),
            _ => self.check_request(parts, admission, records),
        }
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn apply(
        &mut self,
        token: CheckedUpdate,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        // a poisoned document refuses before any work is charged
        self.alive()?;
        // single-replica mode: no update from another replica (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        // the work a refused apply did is the check's and apply's own: step 9's d and pops as the check left them
        // (a recheck inside apply replaces them), counted on refused_work_units once, here
        self.refusals.spend_reset();
        self.refusals
            .spend_at(token.plan.step9.d, token.plan.step9.walk);
        let wire_bytes = token.update.wire_bytes;
        self.apply_inner(token, records).map_err(|e| {
            // a commit fault after the store's append (MPCE-E990, the document poisoned) is not
            // refused work: the store took the change, and what the admitted path charged for it
            // stands
            if self.poisoned.is_some() {
                e
            } else {
                self.charge_refused(e, wire_bytes)
            }
        })
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn apply_without_hunks(
        &mut self,
        update: CheckedUpdate,
        records: &dyn RecordSource,
    ) -> Result<Change, Refusal> {
        let mut update = update;
        update.hunks = false;
        self.apply(update, records)
    }

    fn encode_state(&self) -> Result<Canonical, Refusal> {
        self.alive()?;
        if self.store.graph.is_compacted() {
            let keys: Vec<RawId> = self.ops.keys().collect();
            return self.encode_runs(keys.into_iter());
        }
        let keys: Vec<RawId> = self
            .store
            .graph
            .agents
            .iter()
            .flat_map(|(a, l)| l.entries.iter().map(move |e| RawId::new(*a, e.start)))
            .collect();
        self.encode_runs(keys.into_iter())
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_version_vector(&self) -> Result<Canonical, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let vv = self.store.graph.version_vector_public()?;
        encode::version_vector(&vv, &self.config.limits).map_err(|e| match e {
            crate::codec::DecodeRefusal::FrameTooLarge => Refusal::VvTooLarge {
                entries: vv.as_slice().len() as u64,
            },
            e => Refusal::Decode(e),
        })
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_version_vector_parts(&self) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let vv = self.store.graph.version_vector_public()?;
        encode::vv_parts(
            &vv,
            Some(LimitsHint::of(&self.config.limits)),
            &self.config.limits,
        )
        .map_err(Refusal::Decode)
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff(&self, remote: Untrusted<'_>) -> Result<Canonical, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let (keys, _) = self.diff_keys(remote)?;
        self.encode_runs(keys.into_iter())
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_since(&self, since: &Version) -> Result<Canonical, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let keys = self.since_keys(since)?;
        self.encode_runs(keys.into_iter())
    }

    fn encode_records(&self, records: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        self.store.encode_records(records)
    }

    fn encode_state_from(&self, records: &dyn RecordSource) -> Result<Canonical, Refusal> {
        self.alive()?;
        self.encode_from(records, None)
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff_from(
        &self,
        remote: Untrusted<'_>,
        records: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let (keys, _) = self.diff_keys(remote)?;
        self.encode_from(records, Some(&keys))
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_since_from(
        &self,
        since: &Version,
        records: &dyn RecordSource,
    ) -> Result<Canonical, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let keys = self.since_keys(since)?;
        self.encode_from(records, Some(&keys))
    }

    fn encode_state_parts_from(
        &self,
        records: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        self.encode_parts_from(records, None, &self.config.limits)
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff_parts_from(
        &self,
        remote: Untrusted<'_>,
        records: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let (keys, hint) = self.diff_keys(remote)?;
        self.encode_parts_from(records, Some(&keys), &self.cut_limits(hint))
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn encode_diff_parts_from_vv(
        &self,
        vv_parts: &[Untrusted<'_>],
        records: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        // single-replica mode: no peer is answered (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        let (keys, hint) = self.diff_keys_parts(vv_parts)?;
        self.encode_parts_from(records, Some(&keys), &self.cut_limits(hint))
    }

    fn header_record(&self) -> Result<Canonical, Refusal> {
        self.alive()?;
        self.store.header_record()
    }

    fn checkpoint_header(&self) -> Result<Canonical, Refusal> {
        self.alive()?;
        // the history archive (feature only): this header is record 0 of a
        // store built from this document's checkpoint, a new generation of its store; on a store
        // that keeps an archive, or with the option on (before the first cut too), a generation
        // comes only from the archiving cut, so it is MPCE-E1049, asked first, before anything is
        // made. A twin (`fork(None)`) shares the store and the config: refused too
        #[cfg(feature = "unstable-history-archive")]
        if self.keeps_archive() || self.config.history_archive {
            return Err(Refusal::ArchivingCutRequired);
        }
        // the tag needs the store's MAC key: MPCE-E566 with no store secret, as `checkpoint`
        if !self.store.has_mac_key() {
            return Err(Refusal::StoreSecretMissing);
        }
        let h = self.ckpt_header(false);
        encode::record(
            &Record::new(self.store.epoch(), RecordBody::Header(h)),
            &self.config.limits,
        )
        .map_err(Refusal::Decode)
    }

    fn checkpoint(&self, records: &dyn RecordSource) -> Result<Canonical, Refusal> {
        self.alive()?;
        let mut recs = self.checkpoint_records(records, false)?;
        match (recs.pop(), recs.is_empty()) {
            (Some(one), true) => Ok(one),
            _ => Err(Refusal::ChangeTooLarge {
                bound: "checkpoint_part_bytes",
                over: None,
                remedy: crate::refusal::Remedy::NotApplicable,
            }),
        }
    }

    fn settle_digests(&mut self, records: &dyn RecordSource) -> Result<Settled, Refusal> {
        self.alive()?;
        self.store.settle_digests(records)
    }

    fn unsettled_records(&self) -> u64 {
        self.assert_live("unsettled_records");
        // a poisoned document's count before the failed call
        if self.pre_fault().is_some() {
            return self.store.unsettled_records_before();
        }
        self.store.unsettled_records()
    }

    fn unsettled_runs(&self) -> u64 {
        self.assert_live("unsettled_runs");
        if self.pre_fault().is_some() {
            return self.store.unsettled_runs_before();
        }
        self.store.unsettled_runs()
    }

    fn checkpoint_parts(&self, records: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        self.checkpoint_records(records, false)
    }

    fn checkpoint_cut(&self, records: &dyn RecordSource) -> Result<Vec<Canonical>, Refusal> {
        self.alive()?;
        // the history archive (feature only): this cut's new store
        // holds no change below its base and it hands the host no `Cut`, so no segment to keep;
        // on a store that keeps an archive, or with the option on (before the first cut too), it
        // is MPCE-E1049, asked first, before anything is made: nothing written
        #[cfg(feature = "unstable-history-archive")]
        if self.keeps_archive() || self.config.history_archive {
            return Err(Refusal::ArchivingCutRequired);
        }
        // single-replica mode: S at the head first (MPCE-E1013, as `cut`)
        self.sr_s_at_head()?;
        let recs = self.checkpoint_records(records, true)?;
        let header = encode::record(
            &Record::new(self.store.epoch(), RecordBody::Header(self.cut_header())),
            &self.config.limits,
        )
        .map_err(Refusal::Decode)?;
        // the S record a cut keeps, as `cut` writes it (one source: `Store::cut_s_record`), right
        // after the checkpoint's records
        let s = self
            .store
            .cut_s_record(header.as_bytes(), recs.len() as u64 + 1)?;
        let mut out = Vec::with_capacity(recs.len() + 2);
        out.push(header);
        out.extend(recs);
        out.extend(s.map(|(_, r)| r));
        Ok(out)
    }

    fn cut(&self, records: &dyn RecordSource) -> Result<Cut, Refusal> {
        self.alive()?;
        // MPCE-E1081: a purge in progress (record kind 0x09) holds cuts until its switch
        #[cfg(feature = "unstable-history-archive")]
        self.purge_not_in_progress()?;
        self.sr_s_at_head()?;
        // the history archive: what this cut drops is sealed first, since the new record 0 names
        // it and every record of the cut is sealed over that record 0
        #[cfg(feature = "unstable-history-archive")]
        let archive_segment = self.seal_archive_segment(records)?;
        let units0 = self.store.graph.ckpt_compaction.get();
        let made = self.cut_checkpoint(records);
        // MPCE-E1010 names the larger of the two checkpoints an archiving cut asks room for
        #[cfg(feature = "unstable-history-archive")]
        let made = made.map_err(|e| self.archived_too(e, archive_segment.as_ref()));
        let (text, sealed, owed) = made?;
        let h = self.cut_header();
        let header = encode::record(
            &Record::new(self.store.epoch(), RecordBody::Header(h.clone())),
            &self.config.limits,
        )
        .map_err(Refusal::Decode)?;
        let mut cut = self.store.make_cut(text, h, header, sealed, owed)?;
        #[cfg(feature = "unstable-history-archive")]
        self.keep_archived(&mut cut, archive_segment)?;
        cut.compaction_units = self
            .store
            .graph
            .ckpt_compaction
            .get()
            .saturating_sub(units0);
        if self.config.single_replica {
            cut.compacted = Some(Box::new(self.fplus_load(&cut)?));
        }
        Ok(cut)
    }

    fn prepare_cut(&self) -> Result<CutJob, Refusal> {
        // the spec's order: usable, no switch open, S at the head (single-replica mode), a store
        // secret to seal with; no record is read. A multi-writer document is cut too: its build
        // compacts the copy to the current S (`Doc::swap_pre_encode_mw`, the target-S
        // compaction), so MPCE-E1087 is no longer returned
        self.alive()?;
        // MPCE-E1081: a purge in progress (record kind 0x09) holds cuts until its switch
        #[cfg(feature = "unstable-history-archive")]
        self.purge_not_in_progress()?;
        self.switch_held()?;
        self.sr_s_at_head()?;
        if !self.store.has_mac_key() {
            return Err(Refusal::StoreSecretMissing);
        }
        Ok(CutJob {
            at: self.store.graph.applied,
            records: self.store.record_count(),
            commit: self.store.index_commit(),
            doc: self.twin(),
        })
    }

    fn adopt_cut(
        &mut self,
        cut: &mut Cut,
        old_generation: &dyn RecordSource,
    ) -> Result<CutAdopted, Refusal> {
        self.alive()?;
        // MPCE-E1081: a purge in progress (record kind 0x09) holds cuts until its switch
        #[cfg(feature = "unstable-history-archive")]
        self.purge_not_in_progress()?;
        self.sr_s_at_head()?;
        // the old generation is the host's store as it stands: MPCE-E580 if it lacks the S record
        // set_stable returned, before the store's length check (nothing taken)
        self.store.s_record_held(old_generation)?;
        // MPCE-E1018: another writer changed the host's store (nothing taken)
        self.store.head_held(old_generation)?;
        self.sr_store_current(old_generation)?;
        if self.switch.is_some() {
            // E188 and E568 stay true after the switch, so they win over E584
            self.store.adopt_cut_checks(cut)?;
            self.switch_held()?;
        }
        span!(AdoptTotal);
        let mut adopted = self.store.adopt_cut(cut, old_generation)?;
        let units = cut.compaction_units + u64::from(false);
        self.store.graph.ckpt_compaction.add(units);
        // as after a load: the history is the host's store's, from the new base
        self.evict_history();
        // at an idle adopt the cut's compacted state replaces the live one
        self.fplus_swap(cut, &adopted);
        // the new generation's window: open until the host releases it
        adopted.switch = self.open_switch();
        Ok(adopted)
    }

    fn stage_cut(
        &mut self,
        built: &mut BuiltCut,
        old_generation: &dyn RecordSource,
    ) -> Result<CutStaged, Refusal> {
        use crate::history::{SMALL_DELTA_THRESHOLD, SWAP_STAGE_C_MAX_ABOVE_S};
        // adopt_cut's order, nothing taken from `built` on any refusal
        swph_scope!("stage_cut");
        self.alive()?;
        // MPCE-E1081: a purge in progress (record kind 0x09) holds cuts until its switch
        #[cfg(feature = "unstable-history-archive")]
        self.purge_not_in_progress()?;
        swph!("sr_s_at_head", self.sr_s_at_head()?);
        swph!("s_record_held", self.store.s_record_held(old_generation)?);
        swph!("head_held", self.store.head_held(old_generation)?);
        swph!("sr_store_current", self.sr_store_current(old_generation)?);
        // a spent build is another generation's: E188, as a reused cut
        if built.spent {
            return Err(Refusal::WrongReplica);
        }
        // E188 and E568 stay true after the switch, so they win over E584
        swph!("adopt_cut_checks", self.store.adopt_cut_checks(&built.cut)?);
        self.switch_held()?;
        // the catch-up records are the ones the host's store took (MPCE-E563), in memory: the
        // build's index commit stepped over the live index's delta entries against the live
        // commit, O(delta); only when they differ is each caught-up record scanned, to name it
        let remaining = self.store.record_count().saturating_sub(built.covered);
        swph!(
            "batch_held_caught",
            self.store.swap_caught_held(
                &built.commit,
                built.covered,
                &built.caught,
                remaining <= SMALL_DELTA_THRESHOLD
            )?
        );
        if remaining > SMALL_DELTA_THRESHOLD {
            return Err(Refusal::CutDeltaTooLarge {
                remaining,
                limit: SMALL_DELTA_THRESHOLD,
            });
        }
        // a stage with records to apply holds the lock in proportion to the changes above S;
        // an idle one (none) swaps whatever lies above S
        let above = swph!("above_s", self.swap_above_s());
        if remaining > 0 && above > SWAP_STAGE_C_MAX_ABOVE_S {
            self.store.graph.swap_deferrals.add(1);
            return Err(Refusal::CutSwapDeferred {
                changes_above_s: above,
                limit: SWAP_STAGE_C_MAX_ABOVE_S,
            });
        }
        let base = built.cut.kept.len() as u64;
        let caught = built.resealed.len();
        // the loaded document holds exactly the base and catch-up records: its chain, stepped
        // over them, is the new generation's
        match built.doc.as_deref() {
            Some(d) if d.store.record_count() == base + caught as u64 => {}
            _ => return Err(bug("a Swap build whose loaded document isn't its records")),
        }
        let (delta_start, delta_records, delta_caught, _, _) = swph!(
            "reseal_delta",
            Doc::swap_reseal_from(built, old_generation, None)?
        );
        swph!(
            "batch_held_delta",
            self.store.swap_batch_held(&delta_caught)?
        );
        let scratch = if delta_records.is_empty() {
            None
        } else {
            // built.resealed holds the delta from here; a refused adopt takes it back out
            Some(Doc::swap_replay_scratch(
                built,
                delta_start.0,
                &delta_records,
                None,
            )?)
        };
        // the document the stage installs: the scratch (with the delta), else the caught-up one.
        // Every record the live store holds was replayed onto it, and the
        // live S is at its head (`sr_s_at_head` above), so either test failing is a fault
        let (at_head, fits, new_len) = {
            let d = match &scratch {
                Some((d, ..)) => Some(&**d),
                None => built.doc.as_deref(),
            }
            .ok_or(bug("a Swap build without its loaded document"))?;
            (
                !d.swap_s_behind(),
                d.applied_through() == self.store.graph.applied,
                d.store.record_count(),
            )
        };
        if !at_head || !fits {
            built.resealed.truncate(caught);
            return Err(if at_head {
                bug("a Swap's caught-up document isn't at the live head")
            } else {
                Refusal::CutReadbackFailed {
                    reason: crate::refusal::CutReadbackReason::StableBehindHead,
                }
            });
        }
        // the re-seal is done: the caught-up document's store holds the
        // new generation whole (the base records, every catch-up and delta record re-sealed and
        // taken, their checksums its index's entries). The adopt's checks, writing nothing; then
        // that store is installed in place of the live one with only the O(1) live fields
        // carried: nothing of the old store is settled or rewritten under the lock (no
        // AdoptSettle, no index replace_prefix), its graph and index go whole to the build
        let (dropped_records, kept_records) = match swph!(
            "swap_adopt",
            self.store
                .swap_stage_checks(&built.cut, old_generation, built.resealed.len(), new_len)
        ) {
            Ok(a) => a,
            Err(e) => {
                built.resealed.truncate(caught);
                return Err(e);
            }
        };
        self.store
            .graph
            .ckpt_compaction
            .add(built.cut.compaction_units);
        // as after a load: the history is the host's store's, from the new base
        swph!("evict_history", self.evict_history());
        // the caught-up document (the scratch, with the delta) is installed (at the head, with S
        // at its head: checked above). The pre-delta document stays in the build, dropped with it
        // off the edit path
        let doc = match scratch {
            Some((d, frame, frame_at, stash)) => {
                built.frame = frame;
                built.frame_at = frame_at;
                built.replayed_digests = stash;
                d
            }
            None => built
                .doc
                .take()
                .ok_or(bug("a Swap build without its loaded document"))?,
        };
        let (retired, retired_index) =
            swph!("swap_install", self.swap_install_store(*doc, &built.cut));
        // the replay's judge has read the build's kids_s; the mode keeps them no longer
        swph!("sr_drop_kids_s", self.sr_drop_kids_s());
        swph!(
            "check_kids_at_rest",
            self.sr_check_kids_at_rest("stage_cut")
        );
        // the replaced state and index: the host drops them with the build, off the edit path
        built.retired = Some(Box::new(retired));
        built.retired_index = Some(retired_index);
        built.spent = true;
        Ok(CutStaged {
            delta_start_index: delta_start,
            delta_records,
            dropped_records,
            kept_records,
            switch: swph!("open_switch", self.open_switch()),
        })
    }

    fn purge(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        records: &dyn RecordSource,
    ) -> Result<Purged, Refusal> {
        self.alive()?;
        // the history archive (feature only): purging the live store alone would leave the
        // content in the archive, so on a store that keeps one the plain purge is MPCE-E1080
        // (`HistoryArchive::start_purge` reaches both), asked first, before the take: nothing
        // erased, nothing written
        #[cfg(feature = "unstable-history-archive")]
        if self.keeps_archive() {
            return Err(Refusal::ArchivingPurgeRequired);
        }
        // MPCE-E580 before the store's in-step check: the host's store lacks the S record (nothing taken)
        self.store.s_record_held(records)?;
        // MPCE-E1018: another writer changed the host's store (nothing taken)
        self.store.head_held(records)?;
        self.sr_store_current(records)?;
        // MPCE-E584: the purge window (nothing taken)
        self.switch_held()?;
        // MPCE-E964: read snapshots, or holders through attached forks, are live (nothing taken)
        self.holders_released()?;
        for s in spans {
            self.texts.get(&s.root)?;
        }
        let taken0 = self.store.index().len();
        let (changes, rewrite) = self.purge_take(by, spans, records, None)?;
        Ok(Purged {
            changes,
            rewrite,
            switch: self.open_switch(),
            old_len: taken0 as u64,
        })
    }

    fn rewrite_after(&mut self, records: &dyn RecordSource) -> Result<Rewritten, Refusal> {
        self.alive()?;
        // the history archive (feature only): a relayed purge's rewrite of the live store alone
        // would leave the content in the archive, so on a store that keeps one it is MPCE-E1080,
        // as the plain purge (`HistoryArchive::start_rewrite_after` reaches both): nothing taken
        #[cfg(feature = "unstable-history-archive")]
        if self.keeps_archive() {
            return Err(Refusal::ArchivingPurgeRequired);
        }
        // MPCE-E580 before the store's in-step check: the host's store lacks the S record (nothing taken)
        self.store.s_record_held(records)?;
        // MPCE-E1018: another writer changed the host's store (nothing taken)
        self.store.head_held(records)?;
        self.sr_store_current(records)?;
        // MPCE-E584: the purge window (nothing taken)
        self.switch_held()?;
        let old_len = self.store.index().len() as u64;
        // its rewrite of record 1 past `record_bytes` (nothing taken, the targets still pending):
        // the remedy from the function `purge` asks ([`Doc::checkpoint_remedy`])
        let rewrite = match self.store.rewrite_after(records) {
            Ok(rewrite) => rewrite,
            Err(e) => return Err(self.with_remedy(e, records, self.store.pending())),
        };
        // an empty rewrite opens no window: its token's release is a no-op
        let switch = if rewrite.is_empty() {
            SwitchPending::none()
        } else {
            self.open_switch()
        };
        Ok(Rewritten {
            rewrite,
            switch,
            old_len,
        })
    }

    fn generation_switched(&mut self, switch: SwitchPending) -> Result<(), Refusal> {
        self.alive()?;
        let id = switch.id();
        if id == 0 {
            return Ok(());
        }
        if self.switch == Some(id) {
            self.switch = None;
            return Ok(());
        }
        // another document's token, one already released, or one never drawn: nothing changed,
        // this document's own window (if any) stays
        Err(Refusal::SwitchTokenMismatch)
    }

    fn purge_generation(
        &self,
        purged: &Purged,
        old: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.generation_of(old, purged.old_len, &purged.rewrite, &purged.changes)
    }

    fn rewrite_generation(
        &self,
        rewritten: &Rewritten,
        old: &dyn RecordSource,
    ) -> Result<Vec<Canonical>, Refusal> {
        self.generation_of(old, rewritten.old_len, &rewritten.rewrite, &[])
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn set_stable(
        &mut self,
        stable: &Version,
        records: &dyn RecordSource,
    ) -> Result<Option<Canonical>, Refusal> {
        self.alive()?;
        // single-replica mode: S is the engine's own (MPCE-E1008, nothing changed)
        self.not_single_replica()?;
        // S again while the last S record is unwritten: MPCE-E580, S unmoved
        self.store.s_record_held(records)?;
        // MPCE-E1018: another writer changed the host's store (nothing taken)
        self.store.head_held(records)?;
        // MPCE-E584: the purge window (nothing taken)
        self.switch_held()?;
        span!(SsTotal);
        let ids: Vec<RawId> = stable.as_slice().iter().map(|e| raw(*e)).collect();
        self.stable_step(&ids, records)
    }

    fn is_single_replica(&self) -> bool {
        self.config.single_replica
    }

    #[cfg(feature = "unstable-multi-writer")]
    fn leave_single_replica(&mut self, records: &dyn RecordSource) -> Result<(), Refusal> {
        self.alive()?;
        if !self.config.single_replica {
            return Ok(());
        }
        // MPCE-E1040: a document on a store saved in single-replica
        // form (record 1's graph section version 4) stays in the mode; nothing changed
        if self.store.checkpoint_at().is_some() {
            let one = RecordIndex(1);
            let entry = records
                .read_cow(one)
                .ok_or(Refusal::StoreCorrupt { record: one })?;
            // a version this engine doesn't know is a newer store (MPCE-E560), as a load says it
            let found = crate::store::found_version(&entry).map_err(|e| match e {
                Refusal::Decode(d) => {
                    crate::store::door_refusal(&d, one.0, false, &entry, &self.config.limits)
                }
                e => e,
            })?;
            if found == Some(GraphVersion::V4) {
                return Err(Refusal::SingleReplicaStore);
            }
        }
        // the S record the sync layer starts from is durable first (MPCE-E580: still in the mode)
        self.store.s_record_held(records)?;
        // test-only bug: the flag stays set
        if !false {
            self.config.single_replica = false;
        }
        // the text layer's explicit children in S, dropped in the mode, rebuilt before the door
        // and apply (their readers) open, once the mode is off. Test-only bugs empty them again
        // after the rebuild, or drop them again after it.
        if !self.config.single_replica {
            for rt in &mut self.texts.roots {
                if rt.kids_s_dropped() {
                    rt.rebuild_kids_s();
                }
                if false {
                    rt.drop_kids_s();
                }
            }
        }
        self.sr_check_kids_at_rest("leave_single_replica");
        Ok(())
    }

    fn meter(&self) -> Meter {
        self.assert_live("meter");
        let mut m = Meter::default();
        self.store.graph.meter_into(&mut m);
        // each root's own heap, and the roots' vector (a `RootText` is itself allocated: its size
        // follows the layout, and the meter stays exact when it changes)
        let root_structs = (self.texts.roots.capacity() * std::mem::size_of::<RootText>()) as u64;
        // the document's own allocations beside its roots (`Doc::own_parts`) and the store's own
        // fields beside its index (`Store::fields_heap_bytes`)
        let own =
            self.own_parts().iter().map(|(_, b)| b).sum::<u64>() + self.store.fields_heap_bytes();
        let steady: u64 = self
            .texts
            .roots
            .iter()
            .map(RootText::heap_bytes)
            .sum::<u64>()
            + root_structs
            + self.structs.heap_bytes()
            + own;
        let ops = if self.resident {
            self.ops.heap_bytes()
        } else {
            0
        };
        #[cfg(debug_assertions)]
        if self.resident {
            let walked = self.ops.map.heap_bytes() as u64
                + self.ops.iter().map(|(_, r)| op_heap_bytes(r)).sum::<u64>();
            assert_eq!(
                ops, walked,
                "the op log's kept heap differs from a walk of its ops"
            );
        }
        // unstable-verify-shortcuts in a release build: the same walk, added beside it
        #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
        if self.resident {
            let walked = self.ops.map.heap_bytes() as u64
                + self.ops.iter().map(|(_, r)| op_heap_bytes(r)).sum::<u64>();
            if ops != walked {
                shortcut_disagreed!("V13");
            }
        }
        let graph = m.heap_bytes;
        // the store's record index (one entry per record, the log positions, the inserts)
        let index = self.store.index_heap_bytes();
        m.steady_bytes = steady;
        m.resident_bytes = ops + graph + index;
        m.heap_bytes = steady + ops + graph + index;
        m.snapshots = self.live_snapshots();
        m.index_runs = self.texts.roots.iter().map(RootText::runs).sum();
        m.text_bytes = self.texts.roots.iter().map(RootText::len_bytes).sum();
        m.text_leaves = self.texts.roots.iter().map(RootText::leaf_count).sum();
        let (live, hidden) = self.structs.counts();
        m.live_elems = live;
        m.hidden_elems = hidden;
        (
            m.refused_below_stable_relay,
            m.refused_below_stable_peer,
            m.refused_compacted_client,
            m.refused_by_walk_guard,
        ) = self.refusals.read();
        m.walk_over_budget = self.refusals.read_walk_over();
        m.refused_work_units = self.refusals.read_refused_work();
        m.refused_resend_below_s = self.refusals.read_resend_below_s();
        m.changes_above_s = self.store.graph.resident_runs();
        m.weight_above_s = self.store.graph.weight_above;
        m.agents_above_s = self.store.graph.above_s.len() as u64;
        m.doc_bytes_above_budget = self
            .store
            .doc_bytes()
            .saturating_sub(self.config.limits.live_doc_bytes as u64);
        m.checkpoint_bytes_bound = self.checkpoint_bound();
        m.checkpoint_compaction_units = self.store.graph.ckpt_compaction.get();
        m.cut_swap_deferrals = self.store.graph.swap_deferrals.get();
        // the largest text root's live bytes: every piece is inside one
        m.checkpoint_piece_bound = self
            .texts
            .roots
            .iter()
            .map(RootText::len_bytes)
            .max()
            .unwrap_or(0);
        m
    }

    fn doc_bytes(&self) -> u64 {
        self.assert_live("doc_bytes");
        // a poisoned document's content bytes before the failed call
        if let Some(u) = self.pre_fault() {
            return u.store_before().doc_bytes;
        }
        self.store.doc_bytes()
    }

    fn agent_meter(&self, agent: AgentId) -> Option<AgentMeter> {
        self.assert_live("agent_meter");
        self.store.graph.agent_meter(agent)
    }

    fn take_audit(&mut self) -> Vec<AuditFinding> {
        self.assert_live("take_audit");
        Vec::new()
    }
}

impl Doc {
    /// The document's own allocations beside its roots and its store, by part, each exact (the meter
    /// split): the text roots' names and kinds (each a shared `Arc`: its two
    /// counts and the vector; the vector's capacity; each name's string by capacity), the schema
    /// (`Schema::heap_bytes`), the snapshot and fork-holder counters (each an `Arc<()>`: its two
    /// counts), the holds this fork keeps on its ancestors (the vector's capacity) and, in the
    /// archive build, the purge-start counter (an `Arc<AtomicU64>`: its two counts and the
    /// counter; 0 in other builds). Part of `Meter::steady_bytes`.
    pub(crate) fn own_parts(&self) -> [(&'static str, u64); 7] {
        let arc = (2 * std::mem::size_of::<usize>()) as u64;
        let names = arc
            + (std::mem::size_of::<Vec<String>>()
                + self.texts.names.capacity() * std::mem::size_of::<String>()
                + self.texts.names.iter().map(String::capacity).sum::<usize>())
                as u64;
        let kinds = arc
            + (std::mem::size_of::<Vec<RootKind>>()
                + self.texts.kinds.capacity() * std::mem::size_of::<RootKind>())
                as u64;
        #[cfg(feature = "unstable-history-archive")]
        let purge_gen = arc + std::mem::size_of::<std::sync::atomic::AtomicU64>() as u64;
        #[cfg(not(feature = "unstable-history-archive"))]
        let purge_gen = 0;
        [
            ("texts.names", names),
            ("texts.kinds", kinds),
            ("schema", self.schema.heap_bytes()),
            ("live", arc),
            ("fork_holders", arc),
            (
                "parent_holds",
                (self.parent_holds.capacity() * std::mem::size_of::<Arc<()>>()) as u64,
            ),
            ("purge_gen", purge_gen),
        ]
    }
}

/// The gauge's record frame around the checkpoint body: its kind, epoch and length varints, the
/// checksum and the record MAC (a stamped-log store's), each at its widest.
const CKPT_RECORD_FRAME: u64 = 1 + 10 + 10 + 4 + 32 + 8;

/// The checkpoint gauge's fixed head (`Doc::checkpoint_bound`): the graph section's tag and length,
/// `at`, `doc_bytes`, the prefix and change counts, and the root count, each varint at its widest.
const CKPT_HEAD: u64 = 1 + 10 + 10 + 10 + 10 + 10 + 10;

/// The gauge's per-root head: the name's length prefix, kind, kind version, body length, the run
/// and live-run counts, each varint at its widest (the name's bytes are added apart).
const CKPT_ROOT_HEAD: u64 = 10 + 1 + 10 + 10 + 10 + 10 + 10;

/// The gauge's largest compacted prefix: agent, next, changes, `max_at`, the recent count, 16
/// recent (start, lamport) pairs, two 32-byte chains with their flag, and the flags byte.
const CKPT_PREFIX_MAX: u64 = 10 + 10 + 10 + 10 + 1 + 16 * 20 + 32 + 33 + 1;

/// The resident op log (`Doc::ops`), with its ops' own heap ([`op_heap_bytes`]) kept exact as it
/// changes, so a meter read never walks the ops. Reads go through `Deref` to the map; every write
/// is one of the methods
/// below, each keeping `heap`. Its `Debug` is the map's, so the state digest's form is unchanged.
#[derive(Clone, Default)]
struct OpLog {
    map: ChunkMap<RawId, Arc<EventRun>>,
    /// The sum of `op_heap_bytes` over the map's ops.
    heap: u64,
}

impl std::fmt::Debug for OpLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.map.fmt(f)
    }
}

impl std::ops::Deref for OpLog {
    type Target = ChunkMap<RawId, Arc<EventRun>>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl OpLog {
    /// The op `v` at `k` (one already there replaced).
    fn insert(&mut self, k: RawId, v: Arc<EventRun>) {
        let add = op_heap_bytes(&v);
        if let Some(old) = self.map.insert(k, v) {
            self.heap = self.heap.saturating_sub(op_heap_bytes(&old));
        }
        self.heap = self.heap.saturating_add(add);
    }

    /// `f` on the op at `k` (none there: nothing), the heap kept.
    fn update(&mut self, k: &RawId, f: impl FnOnce(&mut Arc<EventRun>)) {
        let Some(run) = self.map.get_mut(k) else {
            return;
        };
        let before = op_heap_bytes(run);
        f(run);
        let after = op_heap_bytes(run);
        self.heap = self.heap.saturating_sub(before).saturating_add(after);
    }

    /// Its heap: the map's nodes and its ops' own, O(1).
    fn heap_bytes(&self) -> u64 {
        (self.map.heap_bytes() as u64).saturating_add(self.heap)
    }
}

/// A vector's heap bytes: its capacity, as allocated.
fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

fn op_heap_bytes(r: &EventRun) -> u64 {
    let mut b = 16
        + std::mem::size_of::<EventRun>()
        + vec_bytes(&r.parents)
        + vec_bytes(&r.segments)
        + vec_bytes(&r.meta.tags);
    for s in &r.segments {
        match s {
            Segment::TextInsert(x) => {
                b += vec_bytes(&x.provenance) + vec_bytes(&x.content);
                b += x
                    .content
                    .iter()
                    .map(|p| {
                        if let ContentPiece::Text(t) = p {
                            t.capacity()
                        } else {
                            0
                        }
                    })
                    .sum::<usize>();
            }
            Segment::TextPurge(x) => b += vec_bytes(&x.targets),
            // the structured segments' own heap
            Segment::ListInsert(x) => {
                b += std::mem::size_of_val(&**x) + x.key.capacity() + content_heap(&x.value)
            }
            Segment::ListSet(x) => b += content_heap(&x.value),
            Segment::ListElem(x) => b += vec_bytes(&x.cover),
            Segment::Map(x) => {
                b += std::mem::size_of_val(&**x)
                    + x.key.capacity()
                    + x.value.as_ref().map_or(0, content_heap)
            }
            _ => {}
        }
    }
    b as u64
}

/// A structured value's heap in a held op.
fn content_heap(v: &crate::codec::ContentValue) -> usize {
    if let crate::codec::ContentValue::Str(s) = v {
        s.capacity()
    } else {
        0
    }
}

/// The counter guard of a local change (counters cap at 2^53 − 1, seqs and lamports
/// alike): a change starting at seq `start` with lamport `lamport` takes `n` more seqs from
/// `seq`; the new next seq, or `None` if any of those events' seq or lamport (`lamport + (its
/// seq − start)`) would pass `COUNTER_MAX`. `n = 0` takes nothing and never fails. A pure
/// function, so the guard is checked at the boundary directly (no history reaches a seq near
/// 2^53) and proved by Kani (`kani_proofs::take_seqs_exact`).
pub(crate) fn take_seqs(seq: u64, n: u64, start: u64, lamport: u64) -> Option<u64> {
    if n == 0 {
        return Some(seq);
    }
    let last = seq.checked_add(n - 1)?;
    let last_lamport = lamport.checked_add(last.checked_sub(start)?)?;
    // lazily: `then_some(last + 1)` would add before the test (Kani found the overflow at u64::MAX)
    (last <= COUNTER_MAX && last_lamport <= COUNTER_MAX).then(|| last + 1)
}

/// `take_seqs` is exactly the cap rule, for every input (`cargo kani -p kessel-crdt`).
#[cfg(kani)]
mod kani_proofs {
    use super::{take_seqs, COUNTER_MAX};

    #[kani::proof]
    fn take_seqs_exact() {
        let (seq, n, start, lamport): (u64, u64, u64, u64) =
            (kani::any(), kani::any(), kani::any(), kani::any());
        kani::assume(start <= seq);
        let got = take_seqs(seq, n, start, lamport);
        // the rule, in u128 (no overflow possible)
        let ok = n == 0 || {
            let last = seq as u128 + n as u128 - 1;
            last <= COUNTER_MAX as u128
                && lamport as u128 + (last - start as u128) <= COUNTER_MAX as u128
        };
        assert_eq!(got.is_some(), ok);
        if let Some(next) = got {
            assert_eq!(next as u128, seq as u128 + n as u128);
        }
    }
}

impl Doc {
    /// **The merge rule (`MPCE-E995`).** Every new merge run of an update (`new`, in causal order)
    /// is named as a parent by another new run of it (`NotFollowed` otherwise). Its parents need not
    /// be pairwise
    /// concurrent: a merge's causal past is the union of its parents' and its lamport their maximum
    /// \+ 1 (the tail-derived rule), so a parent below another changes neither, on any replica at
    /// any S (ParentsNotConcurrent is not a door verdict). The scan is charged
    /// before it runs: `walk_units(P_frame, m)`, P_frame the frame's parent refs, read from the
    /// frame alone, so the charge is replica-alike; a refusal reports it, and an admitted update's
    /// units carry it (the returned units, at the charge's m).
    #[cfg(feature = "unstable-multi-writer")]
    fn check_merges(&self, new: &[&EventRun]) -> R<u64> {
        let is_merge =
            |r: &EventRun| !r.segments.is_empty() && r.segments.iter().all(Segment::is_merge);
        if planted!(self, MergeAcceptsNonFold) || !new.iter().any(|r| is_merge(r)) {
            return Ok(0);
        }
        let p_frame: u64 = new
            .iter()
            .map(|r| r.parents.len() as u64)
            .fold(0, u64::saturating_add);
        self.refusals.add_charged_pops(p_frame);
        if let Some(event) = Self::first_unfollowed_merge(new) {
            return Err(Refusal::MergeNotAFold {
                event,
                why: crate::refusal::NotAFold::NotFollowed,
                spent: crate::refusal::WorkSpent::ZERO,
            });
        }
        self.old_door_merge_check(new)?;
        let m = self.store.graph.charge_m();
        Ok(crate::graph::work::walk_units(p_frame, m))
    }

    /// The door judges no concurrency of a merge's parents.
    #[cfg(feature = "unstable-multi-writer")]
    fn old_door_merge_check(&self, _new: &[&EventRun]) -> R<()> {
        Ok(())
    }

    /// The door's NotFollowed (`MPCE-E995`): the first merge run of `new`, in `new`'s order, that
    /// no OTHER run of `new` names by its first event's id.
    /// The differential row
    /// (`e995_v_tests::the_not_followed_scan_agrees_with_its_reference`) holds it to the old scan.
    /// A test-only plant drops the "another run" test.
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn first_unfollowed_merge(new: &[&EventRun]) -> Option<EventId> {
        let is_merge =
            |r: &EventRun| !r.segments.is_empty() && r.segments.iter().all(Segment::is_merge);
        let mut namers: BTreeMap<RawId, (usize, bool)> = BTreeMap::new();
        for (i, r) in new.iter().enumerate() {
            for p in &r.parents {
                namers
                    .entry(raw(*p))
                    .and_modify(|e| e.1 |= e.0 != i)
                    .or_insert((i, false));
            }
        }
        let counts_self = false;
        new.iter().enumerate().find_map(|(i, r)| {
            let me = RawId::new(r.agent.get(), r.seq.get());
            let followed = namers
                .get(&me)
                .is_some_and(|(j, two)| *j != i || *two || counts_self);
            (is_merge(r) && !followed).then_some(EventId {
                agent: r.agent,
                seq: r.seq,
            })
        })
    }

    fn fold_plan(&self, agent: u64) -> R<crate::graph::fold::FoldPlan> {
        let plant = crate::graph::fold::FoldPlants {
            over_bound: planted!(self, MergeOverBound),
            skips_head: planted!(self, MergeSkipsHead),
            skips_own_line: planted!(self, MergeSkipsOwnLine),
            own_line_twice: planted!(self, FoldNamesOwnLineTwice),
        };
        self.store
            .graph
            .plan_fold(agent, self.author_limits().parents_per_event, plant)
    }

    /// The fold of this document's frontier for a run by `agent`: the
    /// merge runs (none while the frontier holds at most `Limits::parents_per_event` heads), and
    /// the parents and lamport of the run that follows them. Read-only; `edit_as` and `purge`
    /// take the same plan. A daemon re-basing a client's run plans with its own agent and sends
    /// the merges and the re-based run as one update. `MPCE-E980` (`parents_per_event`) only
    /// for limits below two parents; `CounterOverflow` past the counters.
    pub fn plan_fold(&self, agent: AgentId) -> Result<crate::change::Fold, Refusal> {
        let plan = self.fold_plan(agent.get())?;
        let merges = merge_runs(&plan, agent, &RunMeta::default())?;
        Ok(crate::change::Fold {
            merges,
            parents: plan
                .parents
                .iter()
                .map(|p| eid(*p))
                .collect::<R<Vec<_>>>()?,
            lamport: Lamport::new(plan.lamport),
            planned_at: plan
                .planned_at
                .iter()
                .map(|p| eid(*p))
                .collect::<R<Vec<_>>>()?,
        })
    }

    /// The action's runs, and whether one update holds them all with `merges` (else the change is
    /// sent in parts only). The one place an edit is cut, all of it in the same change and record,
    /// under the author's limits, so every valid peer reads each run:
    ///
    /// - every text insert of more than `events_per_update` scalars is cut into consecutive
    ///   inserts of at most that many ([`cut_insert`]), each part after the first starting a run
    ///   of its own: a purge can leave an insert in as many pieces as it has scalars, and one
    ///   insert of more pieces than `events_per_update` can't be sent;
    /// - an action over `events_per_update` segments or `frame_bytes` starts a run wherever the
    ///   next segment would pass either, so each run fits one update (the first with `merges`,
    ///   which travel with it). A segment too large alone is refused `MPCE-E980`;
    /// - then each run goes through the placement split ([`Doc::split_for_placement`]).
    ///
    /// Cut here, after [`push_seg`], which joins neighbouring inserts of one edit again, and
    /// before the placement split, which returns an ordinary edit as it is.
    #[allow(clippy::too_many_arguments)]
    fn action_runs(
        &self,
        agent: AgentId,
        start: u64,
        lamport: u64,
        parents: Vec<EventId>,
        segs: Vec<(u64, Segment)>,
        meta: RunMeta,
        merges: &[EventRun],
    ) -> R<(Placed, bool)> {
        let limits = self.author_limits();
        let whole = self.one_update_holds(agent, &parents, &segs, merges, &limits)?;
        let cap = u64::from(limits.events_per_update).max(1);
        let long = |s: &Segment| matches!(s, Segment::TextInsert(x) if x.len > cap);
        if whole && !segs.iter().any(|s| long(&s.1)) {
            let one = self.split_for_placement(agent, start, lamport, parents, segs, meta)?;
            return Ok((one, true));
        }
        let events = usize::try_from(limits.events_per_update).unwrap_or(usize::MAX);
        let room = limits.frame_bytes.saturating_sub(RUN_ROOM);
        // the first run's update holds the merges too
        let count0 = merges.len();
        let bytes0 = merges.iter().map(merge_bytes).sum::<usize>();
        // With no long insert each segment is one part, so every run's length is known before
        // its list is built: counted first by the same rule as the loop below, each list is then
        // made at exactly that length instead of doubling as it fills (row C's 32,769
        // replacements: 65,538 segments, a first run of 65,536). A long insert's parts are only
        // known once cut: its runs grow as before.
        let sizes: Option<Vec<usize>> = (!segs.iter().any(|s| long(&s.1))).then(|| {
            let mut sizes = vec![0usize];
            let (mut count, mut bytes) = (count0, bytes0);
            for (_, s) in &segs {
                let b = wire_bytes(s);
                let full = !whole && (count >= events || bytes.saturating_add(b) > room);
                match sizes.last_mut() {
                    Some(k) if *k == 0 || !full => {
                        *k += 1;
                        count += 1;
                        bytes = bytes.saturating_add(b);
                    }
                    _ => {
                        sizes.push(1);
                        (count, bytes) = (1, b);
                    }
                }
            }
            sizes
        });
        let sized = |k: usize| {
            Vec::with_capacity(sizes.as_ref().and_then(|z| z.get(k)).copied().unwrap_or(0))
        };
        let mut runs: Vec<Vec<(u64, Segment)>> =
            Vec::with_capacity(sizes.as_ref().map_or(1, Vec::len));
        runs.push(sized(0));
        let mut count = count0;
        let mut bytes = bytes0;
        for (seq, s) in segs {
            let parts = if long(&s) {
                let Segment::TextInsert(x) = s else {
                    return Err(bug("a long insert that isn't an insert"));
                };
                cut_insert(agent, seq, x, cap)?
            } else {
                vec![(seq, s)]
            };
            for (k, part) in parts.into_iter().enumerate() {
                let b = wire_bytes(&part.1);
                let full = !whole && (count >= events || bytes.saturating_add(b) > room);
                match runs.last_mut() {
                    Some(run) if run.is_empty() || (k == 0 && !full) => {
                        run.push(part);
                        count += 1;
                        bytes = bytes.saturating_add(b);
                    }
                    _ => {
                        let mut run = sized(runs.len());
                        run.push(part);
                        runs.push(run);
                        (count, bytes) = (1, b);
                    }
                }
            }
        }
        // one segment over a frame by itself: the update's own encoding refuses it (E980)
        let whole = whole || runs.len() == 1;
        let mut out = Vec::with_capacity(runs.len());
        for (k, segs) in runs.into_iter().enumerate() {
            let first = segs.first().map_or(start, |s| s.0);
            let ps = if k == 0 {
                parents.clone()
            } else {
                vec![eid(RawId::new(agent.get(), first.saturating_sub(1)))?]
            };
            let lam = lamport.saturating_add(first.saturating_sub(start));
            out.extend(self.split_for_placement(agent, first, lam, ps, segs, meta.clone())?);
        }
        Ok((Placed::Many(out), whole))
    }

    /// Whether `segs` and `merges` fit one update under `limits`: by count, then by their bytes
    /// rounded up, and only when those are over `frame_bytes` by encoding them.
    fn one_update_holds(
        &self,
        agent: AgentId,
        parents: &[EventId],
        segs: &[(u64, Segment)],
        merges: &[EventRun],
        limits: &Limits,
    ) -> R<bool> {
        // a long insert counts as the pieces it is cut into
        let cap = u64::from(limits.events_per_update).max(1);
        let pieces = |s: &Segment| match s {
            Segment::TextInsert(x) => x.len.div_ceil(cap).max(1),
            _ => 1,
        };
        let places = segs
            .iter()
            .map(|s| pieces(&s.1))
            .fold(0, u64::saturating_add);
        let count = places.saturating_add(merges.len() as u64);
        if count > u64::from(limits.events_per_update) {
            return Ok(false);
        }
        let bytes = segs.iter().map(|s| wire_bytes(&s.1)).sum::<usize>()
            + merges.iter().map(merge_bytes).sum::<usize>();
        if bytes <= limits.frame_bytes.saturating_sub(RUN_ROOM) {
            return Ok(true);
        }
        let one = EventRun::new(
            agent,
            Seq::new(segs.first().map_or(1, |s| s.0)),
            Lamport::new(u64::MAX >> 1),
            parents.to_vec(),
            segs.iter().map(|s| s.1.clone()).collect(),
            RunMeta::default(),
        );
        let runs = merges.iter().cloned().chain([one]).map(wire_form);
        let body = body_of(&self.texts.names, runs.collect())?;
        Ok(encode::update_unchecked(&body).len() <= limits.frame_bytes)
    }

    /// Nothing unless `run` alone is over one update's `frame_bytes`: then `MPCE-E980`, before
    /// anything is written. (The other bounds are the record's own check.)
    fn run_fits_a_frame(&self, run: &EventRun, limits: &Limits) -> R<()> {
        self.run_fits_a_frame_in(&self.texts.names, run, limits)
    }

    /// [`Doc::run_fits_a_frame`] for a run whose segments index `names` (a body's own roots).
    fn run_fits_a_frame_in(&self, names: &[String], run: &EventRun, limits: &Limits) -> R<()> {
        let bytes = run.segments.iter().map(wire_bytes).sum::<usize>();
        if bytes <= limits.frame_bytes.saturating_sub(RUN_ROOM) {
            return Ok(());
        }
        let body = body_of(names, vec![wire_form(run.clone())])?;
        if encode::update_unchecked(&body).len() <= limits.frame_bytes {
            return Ok(());
        }
        Err(self.too_large(crate::codec::DecodeRefusal::FrameTooLarge))
    }

    /// The action's run, or several runs cut so each is within the door's placement bound
    /// (`place_fits` on its own encoding): the same agent, seqs contiguous, each run's lamport
    /// following on, and each run after the first naming only its predecessor's last event (a
    /// pure-line change). The segments are not re-planned: every origin a later run names is in
    /// the base or an earlier run, both in its causal past.
    ///
    /// Test builds: the old way (the run cloned, the
    /// trial on a clone, [`Doc::split_for_placement_cloned`]) runs first as the oracle, and its
    /// output must be the same.
    #[allow(clippy::too_many_arguments)]
    fn split_for_placement(
        &self,
        agent: AgentId,
        start: u64,
        lamport: u64,
        parents: Vec<EventId>,
        segs: Vec<(u64, Segment)>,
        meta: RunMeta,
    ) -> R<Placed> {
        self.split_for_placement_moved(agent, start, lamport, parents, segs, meta)
    }

    /// [`Doc::split_for_placement`]'s way: the whole run's segments moved out of `segs` (one
    /// list of n, exactly sized; `segs` freed as they move), its trial in place
    /// ([`Doc::fits_in_place`]); only when the whole does not fit are parts copied out of it.
    #[allow(clippy::too_many_arguments)]
    fn split_for_placement_moved(
        &self,
        agent: AgentId,
        start: u64,
        lamport: u64,
        parents: Vec<EventId>,
        segs: Vec<(u64, Segment)>,
        meta: RunMeta,
    ) -> R<Placed> {
        let n = segs.len();
        // as the oracle: a run whose inserts fit the placement cap at ZERO bytes is one run
        let probe = if false { u64::MAX } else { 0 };
        let inserts = segs
            .iter()
            .filter(|s| matches!(s.1, Segment::TextInsert(_)))
            .count() as u64;
        if n <= 1 || place_fits(inserts, probe) {
            return Ok(Placed::One(EventRun::new(
                agent,
                Seq::new(segs.first().map_or(start, |s| s.0)),
                Lamport::new(lamport),
                parents,
                segs.into_iter().map(|(_, s)| s).collect(),
                meta,
            )));
        }
        let limits = self.author_limits();
        // each segment's first seq (8 bytes a segment), for the parts if the whole doesn't fit
        let seqs: Vec<u64> = segs.iter().map(|s| s.0).collect();
        let first = seqs.first().copied().unwrap_or(start);
        let mut all = Vec::with_capacity(n);
        all.extend(segs.into_iter().map(|(_, s)| s));
        let whole = EventRun::new(
            agent,
            Seq::new(first),
            Lamport::new(lamport.saturating_add(first - start)),
            parents.clone(),
            all,
            meta.clone(),
        );
        let (ok, whole) = self.fits_in_place(whole, &limits)?;
        if ok {
            return Ok(Placed::One(whole));
        }
        // the run of segments `i .. j` (their seqs, its lamport and parents), copied out of the
        // whole run (as the oracle's `make`)
        let make = |i: usize, j: usize| -> R<EventRun> {
            let first = seqs.get(i).copied().unwrap_or(start);
            let ps = if i == 0 {
                parents.clone()
            } else {
                vec![eid(RawId::new(agent.get(), first.saturating_sub(1)))?]
            };
            Ok(EventRun::new(
                agent,
                Seq::new(first),
                Lamport::new(lamport.saturating_add(first - start)),
                ps,
                whole.segments.get(i..j).unwrap_or_default().to_vec(),
                meta.clone(),
            ))
        };
        let fits = |r: EventRun| -> R<bool> { Ok(self.fits_in_place(r, &limits)?.0) };
        let step = if false { 64 } else { split_start() };
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < n {
            let mut k = (n - i).min(step);
            while i + k < n {
                let next = (k * 2).min(n - i);
                if !fits(make(i, i + next)?)? {
                    break;
                }
                k = next;
            }
            let (mut lo, mut hi) = (k, (k * 2).min(n - i));
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if fits(make(i, i + mid)?)? {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            out.push(make(i, i + lo)?);
            i += lo;
        }
        Ok(Placed::Many(out))
    }

    /// Whether `r` fits one frame within the placement bound on its PURGED encoding (the
    /// oracle's `fits`, the reasons there), and `r` back unchanged. The trial blanks each text
    /// insert's content to `ContentPiece::Purged` of its length IN PLACE (the text kept aside,
    /// one piece a segment, no copy of the run), takes the meta off, encodes (the update's
    /// encode decodes it back under the author's limits: the E980 rule, kept), and puts the
    /// text, the meta and the roots `body_of` renumbered back. A run with provenance or restores
    /// (an edit with options) is tried on a clone's wire form, as the oracle.
    fn fits_in_place(&self, mut r: EventRun, limits: &Limits) -> R<(bool, EventRun)> {
        let inserts = insert_segments(&r.segments);
        if r.segments.iter().any(has_provenance) {
            let ok = self.fits_cloned(&r, limits)?;
            return Ok((ok, r));
        }
        /// What a blanked insert held.
        enum Kept {
            One(ContentPiece),
            All(Vec<ContentPiece>),
        }
        let meta = std::mem::take(&mut r.meta);
        let blank = !false;
        let mut kept: Vec<Kept> = Vec::new();
        if blank {
            kept.reserve_exact(usize::try_from(inserts).unwrap_or(0));
            for seg in &mut r.segments {
                let len = seg.len();
                if let Segment::TextInsert(x) = seg {
                    kept.push(match x.content.as_mut_slice() {
                        [one] => Kept::One(std::mem::replace(one, ContentPiece::Purged(len))),
                        _ => Kept::All(std::mem::replace(
                            &mut x.content,
                            vec![ContentPiece::Purged(len)],
                        )),
                    });
                }
            }
        }
        let olds: Vec<u32> = r
            .segments
            .iter()
            .filter(|s| !s.is_merge())
            .map(seg_root)
            .collect::<R<BTreeSet<u32>>>()?
            .into_iter()
            .collect();
        let mut body = body_of(&self.texts.names, vec![r])?;
        let u = encode::update(&body, limits).map_err(|e| self.too_large(e));
        let mut r = body.runs.pop().ok_or(bug("the trial's run"))?;
        for s in r.segments.iter_mut().filter(|s| !s.is_merge()) {
            let new = seg_root(s)?;
            set_root(s, *olds.get(new as usize).ok_or(bug("root map"))?);
        }
        if blank {
            let mut kept = kept.into_iter();
            for seg in &mut r.segments {
                if let Segment::TextInsert(x) = seg {
                    match kept.next().ok_or(bug("a blanked insert's text"))? {
                        Kept::One(p) => {
                            if let Some(one) = x.content.first_mut() {
                                *one = p;
                            }
                        }
                        Kept::All(v) => x.content = v,
                    }
                }
            }
        }
        r.meta = meta;
        let u = u?;
        Ok((self.place_measure(inserts, u.as_bytes().len()).is_none(), r))
    }

    /// The oracle's trial ([`Doc::split_for_placement_cloned`]'s `fits`): on a clone's wire
    /// form, the text blanked there.
    fn fits_cloned(&self, r: &EventRun, limits: &Limits) -> R<bool> {
        let inserts = insert_segments(&r.segments);
        let mut least = wire_form(r.clone());
        if !false {
            for seg in &mut least.segments {
                let len = seg.len();
                if let Segment::TextInsert(x) = seg {
                    x.content = vec![ContentPiece::Purged(len)];
                }
            }
        }
        let u = encode::update(&body_of(&self.texts.names, vec![least])?, limits)
            .map_err(|e| self.too_large(e))?;
        Ok(self.place_measure(inserts, u.as_bytes().len()).is_none())
    }

    /// A change's store record, refused by this engine's own encoder (an edit made here, an update that
    /// arrived): over `record_bytes` it is `ChangeTooLarge` (E980) naming that limit, since the change
    /// fits a frame; the rest as [`Doc::too_large`]. The bytes over aren't counted on this road (the
    /// encoder refused the record whole): `over` is `None`; the store's own check counts them.
    fn record_too_large(&self, e: Refusal) -> Refusal {
        use crate::codec::DecodeRefusal as D;
        match e {
            Refusal::Decode(D::FrameTooLarge) => match self.too_large(D::FrameTooLarge) {
                Refusal::ChangeTooLarge { .. } => Refusal::ChangeTooLarge {
                    bound: "record_bytes",
                    over: None,
                    remedy: crate::refusal::Remedy::NotApplicable,
                },
                e => e,
            },
            Refusal::Decode(e) => self.too_large(e),
            e => e,
        }
    }

    /// A local change's encoding refused by the decoder's own bounds is `ChangeTooLarge`
    /// (E980, naming the bound); anything else stays the decoder's refusal (a bug).
    fn too_large(&self, e: crate::codec::DecodeRefusal) -> Refusal {
        use crate::codec::DecodeRefusal as D;
        if planted!(self, NoSizeCheck) {
            return Refusal::Decode(e);
        }
        match e {
            D::CountOverBound { bound } => Refusal::ChangeTooLarge {
                bound,
                over: None,
                remedy: crate::refusal::Remedy::NotApplicable,
            },
            D::FrameTooLarge => Refusal::ChangeTooLarge {
                bound: "frame_bytes",
                over: None,
                remedy: crate::refusal::Remedy::NotApplicable,
            },
            D::Amplification => Refusal::ChangeTooLarge {
                bound: "alloc_per_input_byte",
                over: None,
                remedy: crate::refusal::Remedy::NotApplicable,
            },
            other => Refusal::Decode(other),
        }
    }
}

impl Doc {
    /// `Engine::edit_as` (`hunks`) and `Engine::edit_without_hunks`: one body, one change.
    fn edit_any(
        &mut self,
        agent: AgentId,
        edits: &[Edit],
        opts: &EditOptions,
        records: &dyn RecordSource,
        hunks: bool,
    ) -> Result<Change, Refusal> {
        self.alive()?;
        self.store.s_record_held(records)?;
        // MPCE-E1018: another writer changed the host's store (nothing taken)
        self.store.head_held(records)?;
        // MPCE-E1018: in single-replica mode, a store behind the document (nothing taken)
        self.sr_store_current(records)?;
        // MPCE-E584: the purge window (nothing taken)
        self.switch_held()?;
        if !valid_agent(agent.get()) || agent.get() > COUNTER_MAX {
            return Err(Refusal::BadAgent);
        }
        // provenance stamps: per (edit, hunk), roots covering the hunk's scalars
        let mut stamps: BTreeMap<(usize, usize), Vec<IdRun>> = BTreeMap::new();
        let mut wstamps: BTreeMap<(usize, usize), EventId> = BTreeMap::new();
        for r in &opts.restores {
            match r {
                Restores::Write { edit, op, write } => {
                    let n = match edits.get(*edit) {
                        Some(Edit::List { ops, .. }) => ops.len(),
                        Some(Edit::Map { ops, .. }) => ops.len(),
                        _ => return Err(Refusal::BadHunks),
                    };
                    if *op >= n || wstamps.contains_key(&(*edit, *op)) {
                        return Err(Refusal::BadHunks);
                    }
                    if !self.store.graph.has(raw(*write)) {
                        return Err(Refusal::UnknownVersion);
                    }
                    wstamps.insert((*edit, *op), *write);
                }
                Restores::TextRoots { edit, hunk, roots } => {
                    let Some(Edit::Text { hunks, .. }) = edits.get(*edit) else {
                        return Err(Refusal::BadHunks);
                    };
                    let Some(h) = hunks.get(*hunk) else {
                        return Err(Refusal::BadHunks);
                    };
                    let n: u64 = roots.iter().map(|r| r.len).sum();
                    if n != h.insert.chars().count() as u64
                        || roots.iter().any(|r| r.len == 0)
                        || stamps.contains_key(&(*edit, *hunk))
                    {
                        return Err(Refusal::BadHunks);
                    }
                    stamps.insert((*edit, *hunk), roots.clone());
                }
            }
        }
        span!(EditTotal);
        let before = phase!(EditBefore, self.texts_before());
        // One hunk (the common edit: typing, a paste, a cut): its ops are planned
        // from the text as it is (a hunk's own deletes only hide, and hiding moves no element
        // and no placement its insert reads), the change is encoded and appended (every
        // refusal), and only then written to the text layer: nothing to roll back. Several
        // hunks or edits (structured ones included): each one's placement can read what the
        // ones before it wrote, so they are written as they go, on a copy-on-write backup
        // (texts, the event index, the structured roots) restored if anything refuses.
        let defer = matches!(edits, [Edit::Text { hunks, .. }] if hunks.len() == 1)
            && !planted!(self, RightOriginSkipsTombstones);
        if defer {
            return self.edit_inner(
                agent, edits, opts, &stamps, &wstamps, before, true, hunks, records,
            );
        }
        let backup = phase!(EditBackup, self.stage());
        let result = self.edit_inner(
            agent, edits, opts, &stamps, &wstamps, before, false, hunks, records,
        );
        if result.is_err() && !planted!(self, NoRollback) {
            self.restore(backup);
        } else {
            phase!(EditDropBackup, drop(backup));
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn edit_inner(
        &mut self,
        agent: AgentId,
        edits: &[Edit],
        opts: &EditOptions,
        stamps: &BTreeMap<(usize, usize), Vec<IdRun>>,
        wstamps: &BTreeMap<(usize, usize), EventId>,
        before: BTreeMap<usize, (String, Vec<RawId>)>,
        defer: bool,
        hunks: bool,
        records: &dyn RecordSource,
    ) -> R<Change> {
        let a = agent.get();
        let plan = self.fold_plan(a)?;
        let start = plan.start;
        let lamport = plan.lamport;
        let parents = plan.parents.clone();
        let mut seq = start;
        // The list is sized up front, not doubled as it fills, counted first by one rule: a text
        // hunk makes one delete segment when it deletes and one insert segment when it inserts
        // (row C's n one-scalar replacements: 2n segments, its list exactly its length). An edit
        // whose deletes cross several pieces, or with structured edits, grows it as before; one
        // whose segments `push_seg` joins holds the difference until the run is built.
        let want_segs: usize = edits
            .iter()
            .map(|e| match e {
                Edit::Text { hunks, .. } => hunks
                    .iter()
                    .map(|h| usize::from(h.end > h.start) + usize::from(!h.insert.is_empty()))
                    .sum(),
                _ => 0,
            })
            .sum();
        let mut segs: Vec<(u64, Segment)> = Vec::with_capacity(want_segs);
        let mut t = Touched::default();
        // `defer`: the text-layer writes, made once the store has taken the change
        let mut hides: Vec<(usize, RawId, u64)> = Vec::new();
        let mut inserts: Vec<(usize, Seg<'_>, RawId, u64)> = Vec::new();
        let take = |seq: &mut u64, n: u64| -> R<u64> {
            let s = *seq;
            *seq = take_seqs(s, n, start, lamport).ok_or(Refusal::CounterOverflow)?;
            Ok(s)
        };
        let lamport_at = |s: u64| lamport.saturating_add(s.saturating_sub(start));
        for (ei, e) in edits.iter().enumerate() {
            let (root_name, hunks) = match e {
                Edit::Text { root, hunks } => (root, hunks),
                Edit::List { root, ops } => {
                    phase!(
                        EditStructList,
                        self.edit_list(
                            agent,
                            ei,
                            root,
                            ops,
                            wstamps,
                            &mut seq,
                            &lamport_at,
                            &take,
                            &mut segs,
                            &mut t
                        )?
                    );
                    continue;
                }
                Edit::Map { root, ops } => {
                    phase!(
                        EditStructMap,
                        self.edit_map(
                            agent,
                            ei,
                            root,
                            ops,
                            wstamps,
                            &mut seq,
                            &lamport_at,
                            &take,
                            &mut segs,
                            &mut t
                        )?
                    );
                    continue;
                }
            };
            let root = self.texts.index(root_name).ok_or_else(|| Refusal::NoRoot {
                root: root_name.clone(),
            })?;
            if !self.texts.is_text(root) {
                return Err(Refusal::WrongKind {
                    root: root_name.clone(),
                });
            }
            let root32 = u32::try_from(root).map_err(|_| bug("root index"))?;
            {
                span!(EditValidate);
                let rt = self.texts.roots.get(root).ok_or(bug("root index"))?;
                for (i, h) in hunks.iter().enumerate() {
                    if h.start > h.end {
                        return Err(Refusal::BadHunks);
                    }
                    for off in [h.start, h.end] {
                        check_offset(rt, off)?;
                    }
                    if let Some(n) = hunks.get(i + 1) {
                        let same_spot = h.start == h.end && n.start == n.end && n.start == h.start;
                        // (`n.start < h.start` implies `n.start < h.end`, as `h.start <= h.end`)
                        if n.start < h.end || same_spot {
                            return Err(Refusal::BadHunks);
                        }
                    }
                }
                if let Some(hook) = &self.config.hook {
                    for (i, h) in hunks.iter().enumerate() {
                        let past = Past {
                            author: agent,
                            event: EventId {
                                agent,
                                seq: Seq::new(seq),
                            },
                            origin: OpOrigin::Local,
                        };
                        if h.end > h.start {
                            hook.check(i, OpView::Other { root: root_name }, &past)?;
                        }
                        if !h.insert.is_empty() {
                            hook.check(
                                i,
                                OpView::TextInsert {
                                    root: root_name,
                                    text: &h.insert,
                                },
                                &past,
                            )?;
                        }
                    }
                }
            }
            let mut shift: i64 = 0;
            for (hi, h) in hunks.iter().enumerate() {
                let cur = (h.start as i64 + shift) as u64;
                let del_bytes = (h.end - h.start) as u64;
                // deletes: the live scalars of the range, left to right, one seq each
                let del = phase_guard!(EditDelete);
                let pieces = self
                    .texts
                    .roots
                    .get(root)
                    .ok_or(bug("root index"))?
                    .live_pieces(cur, cur + del_bytes)?;
                for p in pieces {
                    let s = take(&mut seq, p.len)?;
                    push_seg(
                        &mut segs,
                        agent,
                        s,
                        Segment::TextDelete(TextDelete {
                            root: root32,
                            target: IdRun {
                                start: eid(p.id)?,
                                len: p.len,
                            },
                        }),
                    );
                    if defer {
                        hides.push((root, p.id, p.len));
                    } else {
                        self.hide(root, p.id, p.len, &mut t)?;
                    }
                }
                drop(del);
                // inserts (Algorithm 1 lines 23-28)
                let n = h.insert.chars().count() as u64;
                if n > 0 {
                    let place = phase_guard!(EditPlace);
                    let rt = self.texts.roots.get(root).ok_or(bug("root index"))?;
                    let left = rt.live_before(cur)?;
                    let ro = if planted!(self, RightOriginSkipsTombstones) {
                        rt.live_at(cur)?
                    } else {
                        rt.next_after(left)?
                    };
                    let planted_aside = false;
                    let (parent, side) = if rt.has_right_children(left) && !planted_aside {
                        (
                            Some(ro.ok_or(bug("a left child of the end (Thm 1)"))?),
                            Side::Left,
                        )
                    } else {
                        (left, Side::Right)
                    };
                    let first = take(&mut seq, n)?;
                    let first_id = RawId::new(a, first);
                    let roots = stamps.get(&(ei, hi));
                    let mut pieces = Vec::new();
                    let mut prov_pieces = Vec::new();
                    match roots {
                        // the edit's own text, borrowed: it outlives the segment, integrated
                        // within this call (deferred or not)
                        None => pieces.push(Piece {
                            len: n,
                            text: Some(std::borrow::Cow::Borrowed(h.insert.as_str())),
                            prov: None,
                        }),
                        Some(rs) => {
                            let mut rest: &str = &h.insert;
                            for r in rs {
                                let b = rest
                                    .char_indices()
                                    .nth(r.len as usize)
                                    .map_or(rest.len(), |(i, _)| i);
                                let (x, y) = rest.split_at(b);
                                rest = y;
                                pieces.push(Piece {
                                    len: r.len,
                                    text: Some(std::borrow::Cow::Borrowed(x)),
                                    prov: Some(raw(r.start)),
                                });
                                match prov_pieces.last_mut() {
                                    Some(ProvPiece {
                                        root: Some(x), len, ..
                                    }) if x.agent == r.start.agent
                                        && x.seq.checked_add(*len) == Some(r.start.seq) =>
                                    {
                                        *len += r.len
                                    }
                                    _ => prov_pieces.push(ProvPiece::new(Some(r.start), r.len)),
                                }
                            }
                        }
                    }
                    let seg = Seg {
                        first: first_id,
                        parent,
                        side,
                        ro,
                        pieces,
                    };
                    drop(place);
                    if defer {
                        inserts.push((root, seg, first_id, n));
                    } else {
                        phase!(
                            EditIntegrate,
                            self.texts
                                .roots
                                .get_mut(root)
                                .ok_or(bug("root index"))?
                                .integrate(&seg)?
                        );
                        t.root(root).ins.push((first_id, n));
                        t.note_new(first_id, n);
                    }
                    let to_e = |x: Option<RawId>| x.map(eid).transpose();
                    let ins = TextInsert::new(
                        root32,
                        n,
                        match to_e(left)? {
                            Some(e) => LeftOrigin::Elem(e),
                            None => LeftOrigin::Start,
                        },
                        match to_e(ro)? {
                            Some(e) => RightOrigin::Elem(e),
                            None => RightOrigin::End,
                        },
                        if side == Side::Left {
                            CSide::Left
                        } else {
                            CSide::Right
                        },
                        prov_pieces,
                        vec![ContentPiece::Text(h.insert.clone())],
                    );
                    push_seg(&mut segs, agent, first, Segment::TextInsert(ins));
                }
                shift += h.insert.len() as i64 - del_bytes as i64;
            }
        }
        let len = seq - start;
        if len == 0 {
            return Ok(Change {
                ids: Vec::new(),
                at: self.store.graph.applied,
                update: None,
                record: None,
                stable_record: None,
                applied: Vec::new(),
                group: opts.group,
                work_units: 0,
                merges: Vec::new(),
                peer_signals: Vec::new(),
                split_parts: Vec::new(),
                solo: self.config.single_replica,
            });
        }
        let build = phase_guard!(EditBuildRun);
        let meta = RunMeta::new(opts.group.map(|g| g.0), opts.meta.0.clone());
        // the merges carry the change's group and tags: one change, one group (they have no op,
        // so an undo of the group inverts nothing of theirs)
        let merges = merge_runs(&plan, agent, &meta)?;
        let first_parents = parents.iter().map(|p| eid(*p)).collect::<R<Vec<_>>>()?;
        let wrong_lamport = false;
        let lamport = if wrong_lamport && agent.get() == 3 {
            lamport.saturating_add(1)
        } else {
            lamport
        };
        // An action too large for one frame under the door's placement bound is written as
        // several changes, each within it (`place_fits`), so every peer admits each one; one
        // change otherwise. `whole`: one update holds them all.
        let (runs, whole) =
            self.action_runs(agent, start, lamport, first_parents, segs, meta, &merges)?;
        // debug and test builds: every run written here names at
        // most one parent on each agent's line (`MPCE-E1000`)
        #[cfg(debug_assertions)]
        for r in merges.iter().chain(runs.as_slice()) {
            crate::graph::check::assert_written_one_per_line(r);
        }
        // single-replica mode: nobody to send the change to, so no update is encoded and no part is
        // cut, here or below. Each run still has to fit a frame: the document may leave the mode, and
        // a peer is then sent the runs as written
        let solo = self.config.single_replica;
        if solo {
            for r in runs.as_slice() {
                self.run_fits_a_frame(r, &self.author_limits())?;
            }
        }
        // the runs' wire forms: what the op log holds (when resident) and what a peer is sent.
        // An edit whose every run is its own wire form, written in the body's order (default
        // options: no provenance, no restores, no group or tags), makes no copy of them: the
        // update, the parts and the op log read the body's runs, the op log after the append.
        // Anything else is copied, as before.
        let many = matches!(runs, Placed::Many(_));
        let wanted = !(solo && !self.resident);
        let own_wire = wanted && own_wire_forms(&merges, runs.as_slice());
        let (run_wires, merge_wires) = if !wanted || own_wire {
            (Placed::Many(Vec::new()), Vec::new())
        } else {
            let merge_wires: Vec<EventRun> = merges.iter().cloned().map(wire_form).collect();
            (runs.wire_forms(), merge_wires)
        };
        drop(build);
        // the local size check (E980): the update and its record are encoded under the decoders'
        // own `Limits` before anything is written (the deferred writes below come after); the
        // update is the WHOLE action as one frame (the host's log), the relay parts are `updates`
        let units0 = self.store.graph.work_total;
        let merge_ids: Vec<ChangeId> = merges
            .iter()
            .map(|m| ChangeId {
                agent,
                run: IdRun {
                    start: EventId { agent, seq: m.seq },
                    len: 1,
                },
            })
            .collect();
        // each run's events: up to the next run's first seq, the last to the action's end (a
        // one-run action's id takes no `Vec` of firsts)
        let (one_first, firsts): (Option<u64>, Vec<u64>) = match &runs {
            Placed::One(r) => (Some(r.seq.get()), Vec::new()),
            Placed::Many(v) => (None, v.iter().map(|r| r.seq.get()).collect()),
        };
        let run_id = |f: u64, next: u64| ChangeId {
            agent,
            run: IdRun {
                start: EventId {
                    agent,
                    seq: Seq::new(f),
                },
                len: next - f,
            },
        };
        let rb = phase!(
            EditBodyOf,
            body_of(&self.texts.names, merges.into_iter().chain(runs).collect())?
        );
        // the whole action's wire runs, the update's body (the merges, then the runs): made only
        // where they are read (the two encoders, the test builds' paired check, the cut), each
        // with the root names its segments index (the body's own, for the body's runs)
        let all_wires = || -> Vec<EventRun> {
            if own_wire {
                return rb.runs.clone();
            }
            merge_wires
                .iter()
                .cloned()
                .chain(run_wires.as_slice().iter().cloned())
                .collect()
        };
        let wire_names: &[String] = if own_wire {
            rb.roots.as_slice()
        } else {
            self.texts.names.as_slice()
        };
        // the body's root `i` is the document's `back[i]`, for the op log's runs after the append
        let back: Vec<u32> = if own_wire && self.resident {
            rb.roots
                .iter()
                .map(|n| {
                    let i = self.texts.names.iter().position(|m| m == n);
                    i.and_then(|i| u32::try_from(i).ok()).ok_or(bug("root map"))
                })
                .collect::<R<_>>()?
        } else {
            Vec::new()
        };
        let limits = self.author_limits();
        // encode once: an edit with default options has no group, tags or
        // provenance, so its record body is the update's body and one pass makes both, as `apply`'s
        // does. Anything else, and anything the paired encoder refuses, takes the two encoders
        // below: the same bytes, and the refusal for what's too large (E980).
        // An action one update can't hold has none: its record holds the whole change (decoded
        // under `Limits::record_limits`), and a peer gets the parts below
        let tried_once = !solo && whole && edit_encodes_once(opts);
        let once = if tried_once {
            self.store
                .next_record()
                .ok_or(Refusal::CounterOverflow)
                .and_then(|(at, epoch)| {
                    phase!(
                        EditEncodeUpdate,
                        self.store.encode_change(&rb, at, epoch, &limits, None)
                    )
                    .map(|(u, r)| (u, (at, epoch, r)))
                })
                .ok()
        } else {
            None
        };
        // nobody to send to: the record alone, in one pass; what that pass doesn't take, the append
        // below encodes in full
        let alone = if solo && whole && edit_encodes_once(opts) {
            self.store.next_record().and_then(|(at, epoch)| {
                let record = self.store.encode_record_alone(&rb, at, epoch, &limits);
                record.ok().map(|r| (at, epoch, r))
            })
        } else {
            None
        };
        let (update, encoded) = match once {
            Some((u, e)) => (Some(u), Some(e)),
            None if solo || !whole => (None, alone),
            None => {
                let u = phase!(
                    EditEncodeUpdate,
                    encode::update(&body_of(wire_names, all_wires())?, &limits)
                );
                match u {
                    Ok(u) => (Some(u), None),
                    // the runs' own bytes pass a frame that their segments alone fit
                    Err(DecodeRefusal::FrameTooLarge) if many => (None, None),
                    Err(e) => return Err(self.too_large(e)),
                }
            }
        };
        if !solo && update.is_none() {
            if own_wire {
                // the action's runs among the body's (its merges each fit)
                for r in rb
                    .runs
                    .iter()
                    .filter(|r| !r.segments.iter().any(Segment::is_merge))
                {
                    self.run_fits_a_frame_in(wire_names, r, &limits)?;
                }
            } else {
                for r in run_wires.as_slice() {
                    self.run_fits_a_frame(r, &limits)?;
                }
            }
        }
        let paired = encoded.is_some();
        let cut = || {
            cut_parts_keyed(wire_names, all_wires(), &limits, &self.store.graph.pset_key).map_err(
                |e| match e {
                    Refusal::Decode(d) => self.too_large(d),
                    e => e,
                },
            )
        };
        let split_parts = match &update {
            _ if solo => Vec::new(),
            _ if !many => Vec::new(),
            // several runs that are still one frame at every receiver (a long paste's): the part is
            // `update` itself too. Test builds: the parts' own cut says the same.
            Some(u) if one_frame(&rb, u, &self.store.graph.pset_key) => Vec::new(),
            _ => cut()?,
        };
        // the append's undo log, for a commit fault's poisoned reads (`graph::undo`)
        self.store.arm_undo();
        let appended = phase!(EditAppend, self.store.append_change_encoded(rb, encoded));
        if appended.is_err() {
            self.store.disarm_undo();
        }
        let (record, given) = match appended {
            Err(e @ Refusal::Decode(_)) => return Err(self.record_too_large(e)),
            other => other?,
        };
        // (the two encoders accepted what the paired one refused: a bug, in every debug build)
        debug_assert!(
            paired || !tried_once || update.is_none(),
            "the paired encoder refused an edit the two encoders took"
        );
        // the commit: the store has taken the change, so nothing below refuses (only an invariant
        // failure, MPCE-E990, can: see `Doc::committed`). The op log's runs: the body the store
        // gave back, its roots the document's again, or the copy
        let (wires, lost) = match (self.resident, own_wire, given) {
            (false, _, _) => (None, false),
            (true, false, _) => (Some((merge_wires, run_wires)), false),
            (true, true, Some(body)) => {
                let mut runs = body.runs;
                for r in &mut runs {
                    for s in r.segments.iter_mut().filter(|s| !s.is_merge()) {
                        if let Some(&root) = s.root().and_then(|i| back.get(i as usize)) {
                            set_root(s, root);
                        }
                    }
                }
                (Some((Vec::new(), Placed::Many(runs))), false)
            }
            (true, true, None) => (None, true),
        };
        let deferred = EditWrites {
            hides,
            inserts,
            wires,
            agent: a,
        };
        let (applied, stable_record) = self.committed(|d| {
            if lost {
                return Err(bug("an own edit's body not given back"));
            }
            let applied = if hunks {
                d.edit_writes(deferred, t, &before)
            } else {
                d.edit_writes_quiet(deferred)
            }?;
            Ok((applied, d.sr_step(records)?))
        })?;
        // committed, so the undo log goes (a commit fault returned above and keeps it)
        if !false {
            self.store.disarm_undo();
        }
        let mut ids = merge_ids.clone();
        match one_first {
            Some(f) => ids.push(run_id(f, start + len)),
            None => ids.extend(
                firsts
                    .iter()
                    .enumerate()
                    .map(|(k, f)| run_id(*f, firsts.get(k + 1).copied().unwrap_or(start + len))),
            ),
        }
        Ok(Change {
            ids,
            at: self.store.graph.applied,
            split_parts,
            solo,
            update,
            record: Some(record),
            stable_record,
            applied,
            group: opts.group,
            work_units: self.store.graph.work_total.saturating_sub(units0),
            merges: merge_ids,
            peer_signals: Vec::new(),
        })
    }
}

/// One log record as a history read sees it.
struct Logged {
    at: ApplyPos,
    roots: Vec<String>,
    runs: Vec<EventRun>,
}

/// Keep the first `k` seqs of `run` (a version can end inside a change).
fn truncate_run(run: &EventRun, k: u64) -> EventRun {
    let mut out = run.clone();
    out.segments.clear();
    let mut left = k;
    for s in &run.segments {
        if left == 0 {
            break;
        }
        let n = s.len();
        if n <= left {
            out.segments.push(s.clone());
            left -= n;
            continue;
        }
        match s {
            Segment::TextInsert(x) => {
                let mut x = x.clone();
                x.len = left;
                let mut content = Vec::new();
                let mut need = left;
                for p in &x.content {
                    if need == 0 {
                        break;
                    }
                    let m = p.scalars().min(need);
                    content.push(match p {
                        ContentPiece::Text(t) => {
                            ContentPiece::Text(t.chars().take(m as usize).collect())
                        }
                        ContentPiece::Purged(_) => ContentPiece::Purged(m),
                    });
                    need -= m;
                }
                x.content = content;
                let mut prov = Vec::new();
                let mut need = left;
                for p in &x.provenance {
                    if need == 0 {
                        break;
                    }
                    let m = p.len.min(need);
                    prov.push(ProvPiece::new(p.root, m));
                    need -= m;
                }
                x.provenance = prov;
                out.segments.push(Segment::TextInsert(x));
            }
            Segment::TextDelete(x) => {
                let mut x = *x;
                x.target.len = left;
                out.segments.push(Segment::TextDelete(x));
            }
            other => out.segments.push(other.clone()),
        }
        left = 0;
    }
    out
}

impl Doc {
    /// The log records, in order, read back through the host's store (the records this
    /// document took: `MPCE-E563` otherwise), with any purge not yet rewritten erased.
    fn logged(&self, src: &dyn RecordSource) -> R<Vec<Logged>> {
        self.logged_after(src, ApplyPos::ZERO)
    }

    /// [`Doc::logged`] for the log records after position `since` only: the first found by
    /// binary search, none before it read.
    fn logged_after(&self, src: &dyn RecordSource, since: ApplyPos) -> R<Vec<Logged>> {
        bench_tag!("Doc::logged_after");
        if src.len() != self.store.index().len() as u64 {
            return Err(Refusal::LoadCheck {
                record: RecordIndex(src.len().min(self.store.index().len() as u64)),
            });
        }
        let pending = self.store.pending().clone();
        let mut out = Vec::new();
        for (j, at) in self.store.changes_after(since) {
            let mut rec = phase!(CsRead, self.store.read(src, j.0 as usize)?);
            if !pending.is_empty() && !planted!(self, IgnorePendingPurge) {
                phase!(
                    CsErase,
                    crate::store::purge::erase_record(&mut rec, &pending)
                );
            }
            let Some(body) = store::log_body(rec.body) else {
                return Err(bug("a change position without its log record"));
            };
            out.push(Logged {
                at,
                roots: body.roots,
                runs: body.runs,
            });
        }
        Ok(out)
    }

    /// The position history starts from: the checkpoint's, if the store starts with one.
    fn history_base(&self) -> ApplyPos {
        self.store.checkpoint_at().unwrap_or(ApplyPos::ZERO)
    }

    /// [`Engine::purge`]'s take, after its checks: the store takes the purge's records, then the
    /// document integrates them (its commit). `archiving`: `None` for `Engine::purge`; for Step
    /// (a) of an archiving purge (`HistoryArchive::start_purge`) its own check of the targets
    /// (its purge in progress sized, `MPCE-E980`), which the store asks right after its one
    /// definite `MPCE-E661` and before anything changes; the store then rewrites no earlier
    /// record, and the targets stay pending (`Store::purge_pending_with`), so the rewrite comes
    /// back empty. The changes, and the records to rewrite.
    fn purge_take(
        &mut self,
        by: AgentId,
        spans: &[PurgeSpan],
        records: &dyn RecordSource,
        archiving: Option<&mut store::purge::BeforeTake<'_>>,
    ) -> R<(Vec<Change>, store::Rewrites)> {
        let before = self.texts_before();
        let units0 = self.store.graph.work_total;
        let taken0 = self.store.index().len();
        let own = self.config.limits;
        let sr = self.config.single_replica;
        // single-replica mode: nobody to send parts to
        let cut = |b: &Body, key: &crate::graph::pset::PSetKey| {
            if sr {
                return Ok(Vec::new());
            }
            cut_parts_keyed(&b.roots, b.runs.clone(), &own, key)
        };
        let author = self.author_limits();
        #[cfg(feature = "unstable-history-archive")]
        let taken = if let Some(check) = archiving {
            self.store
                .purge_pending_with(by, spans, &author, &cut, records, check)
        } else {
            self.store.purge_with(by, spans, &author, &cut, records)
        };
        #[cfg(not(feature = "unstable-history-archive"))]
        let taken = {
            let _ = archiving;
            self.store.purge_with(by, spans, &author, &cut, records)
        };
        let st = match taken {
            Ok(st) => st,
            Err(e) => {
                // a refusal after the take is a commit failure: it goes through `Doc::committed`,
                // the flag's one writer (not under a test-only plant)
                let taken = self.store.index().len() != taken0;
                if taken && !false {
                    return self.committed(|_| Err(e));
                }
                // its rewrite of record 1 past `record_bytes` (nothing taken): the next step says
                // a cut first only if a cut makes room (the one function `rewrite_after` asks too)
                let targets = store::purge::targets_of_spans(spans);
                return Err(self.with_remedy(e, records, &targets));
            }
        };
        // the commit: the store has taken the purge, so nothing below refuses (only an invariant
        // failure, MPCE-E990, can: see `Doc::committed`)
        let changes = self.committed(|d| {
            let mut before = before;
            let mut changes = Vec::with_capacity(st.changes.len());
            for c in st.changes {
                let body = c.body;
                if body.runs.is_empty() {
                    return Err(bug("a purge's run"));
                }
                let runs: Vec<&EventRun> = body.runs.iter().collect();
                let t = d.integrate_all(&body.roots, &runs)?;
                let applied = d.applied_of(t, &before)?;
                before = d.texts_before();
                let mut ids = Vec::new();
                let mut merges = Vec::new();
                for run in &body.runs {
                    let len = run.len().ok_or(bug("purge run length"))?;
                    let start = EventId {
                        agent: run.agent,
                        seq: run.seq,
                    };
                    let id = ChangeId {
                        agent: run.agent,
                        run: IdRun { start, len },
                    };
                    if run.segments.iter().all(Segment::is_merge) {
                        merges.push(id);
                    }
                    ids.push(id);
                }
                changes.push(Change {
                    ids,
                    at: c.at,
                    split_parts: c.parts,
                    solo: d.config.single_replica,
                    update: c.update,
                    record: Some(c.record),
                    stable_record: None,
                    applied,
                    group: None,
                    work_units: c.units,
                    merges,
                    peer_signals: Vec::new(),
                });
            }
            let stable = d.sr_step(records)?;
            let last = changes.last_mut().ok_or(bug("a purge's change"))?;
            last.stable_record = stable;
            Ok(changes)
        })?;
        // what the appends didn't take (the integration, S's step) is the last change's
        let spent = self.store.graph.work_total.saturating_sub(units0);
        let mut changes = changes;
        let counted = changes
            .iter()
            .map(|c| c.work_units)
            .fold(0, u64::saturating_add);
        if let Some(last) = changes.last_mut() {
            last.work_units += spent.saturating_sub(counted);
        }
        Ok((changes, st.rewrite))
    }

    /// Whether this document's store keeps a history archive: required bit 6 in its header
    /// (feature `unstable-history-archive` only).
    #[cfg(feature = "unstable-history-archive")]
    fn keeps_archive(&self) -> bool {
        self.store.header().required & crate::codec::format::FEATURE_REQUIRED_HISTORY_ARCHIVE != 0
    }

    /// `MPCE-E1081 archive_purge_in_progress`: a cut, a Swap (`cut`, `prepare_cut`, `adopt_cut`,
    /// `stage_cut`) or an archive append while a purge in progress (record kind `0x09`) is
    /// active. Retryable; asked before anything is made, so nothing is cut or archived.
    /// `MPCE-E568` first, while a relayed purge is applied and nothing names it yet: the same content
    /// would be cut or archived.
    #[cfg(feature = "unstable-history-archive")]
    fn purge_not_in_progress(&self) -> R<()> {
        self.unnamed_purge_held()?;
        if self.store.pending_purges().is_empty() {
            Ok(())
        } else {
            Err(Refusal::ArchivePurgeInProgress)
        }
    }

    /// `MPCE-E568` while this archiving store holds an applied purge that no purge in progress
    /// names (`HistoryArchive::start_rewrite_after` names it).
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn unnamed_purge_held(&self) -> R<()> {
        if self.keeps_archive() {
            self.store.purges_named()?;
        }
        Ok(())
    }

    /// Whether this store keeps a history archive: its record 0 sets required bit 6
    /// (`FEATURE_REQUIRED_HISTORY_ARCHIVE`; feature `unstable-history-archive`). When `false`, a
    /// purge is `Engine::purge`; when `true`, it is `HistoryArchive::start_purge` (the plain purge
    /// is `MPCE-E1080`).
    #[cfg(feature = "unstable-history-archive")]
    #[must_use]
    pub fn has_archive(&self) -> bool {
        self.keeps_archive()
    }

    /// The purges in progress (record kind `0x09`, `PurgePending`) in ascending
    /// `target_purge_epoch`: each from its Step (a) (`HistoryArchive::start_purge`), or restored
    /// by `Doc::load`, until its switch. Ids only (feature `unstable-history-archive`).
    #[cfg(feature = "unstable-history-archive")]
    #[must_use]
    pub fn pending_purges(&self) -> &[crate::archive::PendingPurge] {
        self.store.pending_purges()
    }

    /// Whether a purge is in progress (`!self.pending_purges().is_empty()`). While `true`, a cut,
    /// a Swap and an archive append are `MPCE-E1081`, and a host must not copy the store's raw
    /// records for a backup: earlier records still hold the purged content.
    ///
    /// It is `false` too while a relayed purge that `Engine::apply` took hasn't been named by
    /// `HistoryArchive::start_rewrite_after`, with its content still in the stored records. So
    /// `false` alone doesn't mean the raw records are safe to copy, or that a purge is finished:
    /// `HistoryArchive::prepare_pending_purge` tells the two apart (`MPCE-E568` in that state,
    /// `None` with nothing left). Feature `unstable-history-archive`.
    #[cfg(feature = "unstable-history-archive")]
    #[must_use]
    pub fn has_pending_purge(&self) -> bool {
        !self.store.pending_purges().is_empty()
    }

    /// The archive's `purge_epoch` the live record 0 names (header extension tag 2): how many
    /// archive purges this store has finished; 0 with no anchor. What `SealedCut::place` holds a
    /// cut's own anchor against (`MPCE-E1081`). Feature `unstable-history-archive`.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn archive_purge_epoch(&self) -> u64 {
        crate::archive::live_anchor(self.store.header())
            .ok()
            .flatten()
            .map_or(0, |a| a.purge_epoch)
    }

    /// The live record 0 and the host's config, as `SealedCut::place` reads them (the store's
    /// lineage, its MAC key and limits). Feature `unstable-history-archive`.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn archive_place_parts(&self) -> (&crate::codec::format::StoreHeader, &Config) {
        (self.store.header(), &self.config)
    }

    /// The purge-start counter (`Doc.purge_gen`), shared with this document's twins and forks at
    /// its version, detached or not: `SealedCut::place` keeps it for `PlacedCut::append_piece`.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn purge_gen(&self) -> &Arc<std::sync::atomic::AtomicU64> {
        &self.purge_gen
    }

    /// One more purge started (Step (a)): every cut placed before now is refused at its next
    /// piece (`PlacedCut::append_piece`, `MPCE-E1081`). Asked before anything changes, so a
    /// refusal past it costs a placed cut a retry, never a write.
    #[cfg(feature = "unstable-history-archive")]
    pub(crate) fn purge_started(&self) {
        self.purge_gen
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    /// A cut's dropped records sealed for the history archive, and their anchor kept for the
    /// cut's record 0 ([`Doc::ckpt_header`]): on a store that keeps an archive, and on one that
    /// starts here ([`Config::with_history_archive`]). Reads no archive: the place and the chain
    /// come from this store's own record 0.
    #[cfg(feature = "unstable-history-archive")]
    fn seal_archive_segment(
        &self,
        records: &dyn RecordSource,
    ) -> Result<Option<crate::archive::SealedCut>, Refusal> {
        let sealed = if self.config.history_archive || self.keeps_archive() {
            let dropped = self.store.own_records(records)?;
            let at = self.store.graph.applied;
            let cut = crate::archive::seal_dropped(&self.config, dropped, at)?;
            crate::archive::may_follow(self.store.header(), &cut.anchor())?;
            Some(cut)
        } else {
            None
        };
        *self
            .store
            .cut_anchor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            sealed.as_ref().map(crate::archive::SealedCut::anchor);
        Ok(sealed)
    }

    /// A history read below the history's base (`change_at`, `changes_since` and `replay_shapes`
    /// only; the sync diff sites keep `MPCE-E262`, their remedy a state transfer): on a store that
    /// keeps a history archive, `MPCE-E1041`, since its older history is read through the archive;
    /// otherwise `Ok`, and the caller answers `MPCE-E262`.
    #[cfg(feature = "unstable-history-archive")]
    fn below_archived_base(&self) -> R<()> {
        if self.keeps_archive() {
            return Err(Refusal::ArchiveMissing);
        }
        Ok(())
    }

    /// A document at the history's base (the checkpoint's state, its text and structured roots,
    /// or empty), for a replay.
    fn base_scratch(&self, src: &dyn RecordSource) -> R<Doc> {
        let mut d = self.scratch()?;
        if let Some(b) = self.base_checkpoint(src)? {
            d.texts = self.texts_from_checkpoint(&b.text, b.own.as_ref())?;
            d.structs = b.structs;
        }
        Ok(d)
    }

    /// An empty text layer on this schema, for a replay.
    fn scratch(&self) -> R<Doc> {
        let store = Store::new(
            self.config.digest_key.clone(),
            self.config.limits,
            self.store.epoch(),
            StoreHeader::new(),
        )
        .with_secret(&self.config.digest_key, self.config.store_secret.as_ref());
        let mut d = Doc::fresh(
            self.schema.clone(),
            self.config.clone(),
            (self.texts.names.to_vec(), self.texts.kinds.to_vec()),
            store,
        )?;
        d.resident = false;
        // a replay's structured integration asks happened-before of the graph: the copy
        // asks this document's (which holds every event the replay meets)
        d.store.graph = self.store.graph.fork();
        Ok(d)
    }

    /// Replay the records in order, calling `f` with each record's shape once its position
    /// passes `since`; `f` returns false to stop.
    fn replay_shapes(
        &self,
        src: &dyn RecordSource,
        since: ApplyPos,
        f: &mut dyn FnMut(ChangeShape) -> bool,
    ) -> R<()> {
        if since < self.history_base() {
            #[cfg(feature = "unstable-history-archive")]
            self.below_archived_base()?;
            return Err(Refusal::HistoryCompacted);
        }
        let mut d = self.base_scratch(src)?;
        for l in self.logged(src)? {
            let refs: Vec<&EventRun> = l.runs.iter().collect();
            let t = d.integrate_all(&l.roots, &refs)?;
            if l.at <= since {
                continue;
            }
            let (applied, deleted) = d.applied_with_deleted(t, &BTreeMap::new())?;
            let mut ids = Vec::new();
            for r in &l.runs {
                let start = EventId {
                    agent: r.agent,
                    seq: r.seq,
                };
                ids.push(ChangeId {
                    agent: r.agent,
                    run: IdRun {
                        start,
                        len: r.len().ok_or(bug("run length"))?,
                    },
                });
            }
            let meta = l.runs.first().map(|r| r.meta.clone()).unwrap_or_default();
            let shape = ChangeShape {
                ids,
                at: l.at,
                applied,
                deleted_text: deleted.into_iter().map(Some).collect(),
                meta: crate::change::ChangeMeta(meta.tags),
                group: meta.group.map(crate::change::GroupId),
            };
            if !f(shape) {
                break;
            }
        }
        Ok(())
    }
}

impl History for Doc {
    fn change(&self, id: &ChangeId, store: &dyn RecordSource) -> Result<ChangeShape, Refusal> {
        self.alive()?;
        let start = raw(id.run.start);
        if self.store.graph.compacted(start) {
            let mut found = None;
            let mut other = false;
            self.replay_shapes(store, self.history_base(), &mut |s| {
                if s.ids.contains(id) {
                    found = Some(s);
                    return false;
                }
                other |= s.ids.iter().any(|c| {
                    c.agent == id.agent
                        && c.run.start.seq.get() < start.seq.saturating_add(id.run.len)
                        && start.seq < c.run.start.seq.get().saturating_add(c.run.len)
                });
                true
            })?;
            return match (found, other) {
                (Some(s), _) => Ok(s),
                (None, true) => Err(Refusal::UnknownChange),
                (None, false) => Err(Refusal::HistoryCompacted),
            };
        }
        let e = self
            .store
            .graph
            .entry_of(start)
            .filter(|e| {
                e.start == start.seq && e.len == id.run.len && id.agent == id.run.start.agent
            })
            .ok_or(Refusal::UnknownChange)?;
        let at = e.at;
        if at <= self.history_base() {
            return Err(Refusal::HistoryCompacted);
        }
        let before = self.history_base();
        let mut found = None;
        self.replay_shapes(store, before, &mut |s| {
            if s.at == at {
                found = Some(s);
                false
            } else {
                true
            }
        })?;
        found.ok_or(bug("a held change's record"))
    }

    fn change_at(&self, at: u64, store: &dyn RecordSource) -> Result<ChangeShape, Refusal> {
        self.alive()?;
        let base = self.history_base();
        if at <= base.get() {
            #[cfg(feature = "unstable-history-archive")]
            self.below_archived_base()?;
            return Err(Refusal::HistoryCompacted);
        }
        if at > self.store.graph.applied.get() {
            return Err(Refusal::UnknownChange);
        }
        let mut found = None;
        self.replay_shapes(store, base, &mut |s| {
            if s.at.get() == at {
                found = Some(s);
                false
            } else {
                true
            }
        })?;
        found.ok_or(Refusal::UnknownChange)
    }

    fn changes_since(
        &self,
        since: ApplyPos,
        max: usize,
        store: &dyn RecordSource,
    ) -> Result<Vec<ChangeShape>, Refusal> {
        self.alive()?;
        if since > self.store.graph.applied {
            return Err(Refusal::UnknownVersion);
        }
        // from before the cut, refused whatever `max` asks (an empty answer would claim nothing
        // changed)
        if since < self.history_base() {
            #[cfg(feature = "unstable-history-archive")]
            self.below_archived_base()?;
            return Err(Refusal::HistoryCompacted);
        }
        let mut out = Vec::new();
        if max == 0 {
            return Ok(out);
        }
        self.replay_shapes(store, since, &mut |s| {
            out.push(s);
            out.len() < max
        })?;
        Ok(out)
    }

    fn changed_since(
        &self,
        root: &str,
        since: ApplyPos,
        store: &dyn RecordSource,
    ) -> Result<Ranges, Refusal> {
        self.alive()?;
        span!(CsTotal);
        let ri = self.texts.index(root).ok_or_else(|| Refusal::NoRoot {
            root: root.to_owned(),
        })?;
        self.texts.get(root)?;
        let rt = self.texts.roots.get(ri).ok_or(bug("root index"))?;
        if since > self.store.graph.applied {
            return Err(Refusal::UnknownVersion);
        }
        // what changed between `since` and the cut is gone with it: never a partial answer
        if since < self.history_base() && !planted!(self, ChangedSinceIgnoresCut) {
            return Err(Refusal::HistoryCompacted);
        }
        let mut ranges: Vec<Range<u64>> = Vec::new();
        for l in self.logged_after(store, since)? {
            for run in &l.runs {
                let mut seq = run.seq.get();
                for s in &run.segments {
                    let here = s
                        .root()
                        .and_then(|r| l.roots.get(r as usize))
                        .is_some_and(|n| n == root);
                    if here {
                        let mut gone: Vec<(RawId, u64)> = Vec::new();
                        let ins = phase_guard!(CsInsert);
                        match s {
                            Segment::TextInsert(x) => {
                                for (_, _, live, start, bytes) in
                                    rt.pieces_of(RawId::new(run.agent.get(), seq), x.len)?
                                {
                                    if live {
                                        ranges.push(start..start + bytes);
                                    }
                                }
                            }
                            Segment::TextDelete(x) => {
                                gone.push((raw(x.target.start), x.target.len))
                            }
                            Segment::TextPurge(x) => {
                                gone.extend(x.targets.iter().map(|t| (raw(t.start), t.len)))
                            }
                            _ => {}
                        }
                        drop(ins);
                        let _del = phase_guard!(CsDelete);
                        // a deletion: the live scalars on each side of where it is now
                        for (id, len) in gone {
                            let around = rt.around_pieces(id, len)?;
                            #[cfg(debug_assertions)]
                            {
                                let mut want = Vec::new();
                                for (_, _, live, start, bytes) in rt.pieces_of(id, len)? {
                                    let (a, b) = if live {
                                        (start, start + bytes)
                                    } else {
                                        (start, start)
                                    };
                                    let lo = match rt.live_before(a)? {
                                        Some(e) => rt.offset_of(e)?.unwrap_or(a),
                                        None => a,
                                    };
                                    let hi = match rt.live_at(b)? {
                                        Some(e) => {
                                            b + rt.resolve(e, true)?.map_or(0, |end| end - b)
                                        }
                                        None => b,
                                    };
                                    want.push((lo, hi));
                                }
                                debug_assert_eq!(
                                    around, want,
                                    "changed_since: the scalars around a deletion"
                                );
                            }
                            // unstable-verify-shortcuts in a release build: the same reads (`around_walked`), added beside it;
                            // a refusal of the walk is a disagreement
                            #[cfg(all(
                                feature = "unstable-verify-shortcuts",
                                not(debug_assertions)
                            ))]
                            {
                                verify_ran!(14);
                                if !matches!(around_walked(rt, id, len), Ok(ref want) if *want == around)
                                {
                                    shortcut_disagreed!("V14");
                                }
                            }
                            for (lo, hi) in around {
                                if lo < hi {
                                    ranges.push(lo..hi);
                                }
                            }
                        }
                    }
                    seq += s.len();
                }
            }
        }
        span!(CsMerge);
        ranges.sort_by_key(|r| (r.start, r.end));
        let mut out: Ranges = Vec::new();
        for r in ranges {
            let r = (r.start as usize)..(r.end as usize);
            match out.last_mut() {
                Some(l) if r.start <= l.end => l.end = l.end.max(r.end),
                _ => out.push(r),
            }
        }
        Ok(out)
    }

    fn text_at(
        &self,
        root: &str,
        at: &Version,
        store: &dyn RecordSource,
    ) -> Result<String, Refusal> {
        self.doc_at(root, at, store)?.text(root)
    }
}

impl Doc {
    /// [`History::text_at`]'s route: a scratch document holding exactly the closure of `at`, read
    /// from the history (the base checkpoint and the logged changes, purged spans removed), never
    /// from resident state.
    fn doc_at(&self, root: &str, at: &Version, store: &dyn RecordSource) -> R<Doc> {
        self.alive()?;
        self.texts.get(root)?;
        let ids: Vec<RawId> = at.as_slice().iter().map(|e| raw(*e)).collect();
        if !ids.iter().all(|i| self.store.graph.has(*i)) {
            return Err(Refusal::UnknownVersion);
        }
        // the version's closure read from the history (history never reads
        // resident state), not the graph, which may hold only a prefix below S. An agent's
        // events are causally ordered, so a closure is a per-agent prefix: `hi[a]` is one past
        // its highest event, raised by the parents of every logged run below it until nothing
        // moves (each run's parents taken once)
        let logged = self.logged(store)?;
        let cp = self.base_checkpoint(store)?;
        // every change with its parents: the logged ones, and the checkpoint's listed ones
        let mut by_agent: BTreeMap<u64, Vec<(u64, &[EventId])>> = BTreeMap::new();
        for l in &logged {
            for r in &l.runs {
                by_agent
                    .entry(r.agent.get())
                    .or_default()
                    .push((r.seq.get(), &r.parents));
            }
        }
        for ch in cp.iter().flat_map(|b| b.text.changes.iter()) {
            by_agent
                .entry(ch.agent.get())
                .or_default()
                .push((ch.seq.get(), &ch.parents));
        }
        for v in by_agent.values_mut() {
            v.sort_by_key(|(s, _)| *s);
        }
        let mut hi: BTreeMap<u64, u64> = BTreeMap::new();
        let mut taken: BTreeMap<u64, usize> = BTreeMap::new();
        let mut work: Vec<RawId> = ids.clone();
        // a cut's compacted prefixes keep no parents: once the closure holds every maximal event
        // of their part C (the tops marked so), it holds all of C (C is the closure of those)
        let mut tops: Vec<(RawId, bool)> = cp
            .iter()
            .flat_map(|b| b.text.prefixes.iter())
            .map(|p| {
                (
                    RawId::new(p.agent.get(), p.next - 1),
                    p.top_in_compacted_frontier,
                )
            })
            .collect();
        // a tiered agent's top: one of C's maximal events when it is at the head (graph section
        // version 4's flag; versions 2 and 3 read it false, their tiered tops never are).
        let planted = false;
        tops.extend(cp.iter().flat_map(|b| b.text.floor.agents.iter()).map(|f| {
            (
                RawId::new(f.agent.get(), f.next - 1),
                f.top_at_head && !planted,
            )
        }));
        let mut c_done = tops.is_empty();
        loop {
            while let Some(x) = work.pop() {
                let h = hi.entry(x.agent).or_insert(0);
                if x.seq < *h {
                    continue;
                }
                *h = x.seq + 1;
                let h = *h;
                let runs = by_agent.get(&x.agent).map(Vec::as_slice).unwrap_or(&[]);
                let t = taken.entry(x.agent).or_insert(0);
                while let Some((s, ps)) = runs.get(*t) {
                    if *s >= h {
                        break;
                    }
                    work.extend(ps.iter().map(|p| raw(*p)));
                    *t += 1;
                }
            }
            if c_done
                || !tops
                    .iter()
                    .filter(|(_, m)| *m)
                    .all(|(t, _)| hi.get(&t.agent).is_some_and(|h| t.seq < *h))
            {
                break;
            }
            c_done = true;
            work.extend(tops.iter().map(|(t, _)| *t));
        }
        let in_past = |e: EventId| hi.get(&e.agent.get()).is_some_and(|h| e.seq.get() < *h);
        // a version from before the cut, or one that lacks part of it, is gone with it: it must
        // hold every event the checkpoint holds (its prefixes and changes)
        if let Some(HistoryBase { text: c, .. }) = &cp {
            let lacks = c.prefixes.iter().any(|p| {
                !in_past(EventId {
                    agent: p.agent,
                    seq: Seq::new(p.next - 1),
                })
            }) || c.floor.agents.iter().any(|f| {
                !in_past(EventId {
                    agent: f.agent,
                    seq: Seq::new(f.next - 1),
                })
            }) || c.changes.iter().any(|ch| {
                !in_past(EventId {
                    agent: ch.agent,
                    seq: Seq::new(ch.seq.get() + ch.len - 1),
                })
            });
            if lacks {
                return Err(Refusal::HistoryCompacted);
            }
        }
        let mut d = self.base_scratch(store)?;
        for l in logged {
            let mut keep = Vec::new();
            for r in &l.runs {
                if !in_past(EventId {
                    agent: r.agent,
                    seq: r.seq,
                }) {
                    continue;
                }
                let len = r.len().ok_or(bug("run length"))?;
                let k = hi
                    .get(&r.agent.get())
                    .map_or(0, |h| h.saturating_sub(r.seq.get()))
                    .min(len);
                // the version ends inside this change (its own line is causal): its prefix
                keep.push(if k == len {
                    r.clone()
                } else {
                    truncate_run(r, k)
                });
            }
            let refs: Vec<&EventRun> = keep.iter().collect();
            d.integrate_all(&l.roots, &refs)?;
        }
        Ok(d)
    }
}

/// Whether the single-replica writer is planted to leave the default version: never, outside
/// tests.
const fn sr_leaves_default() -> bool {
    false
}

/// Whether the single-replica writer writes the OLD tier split under version 3 (tests only:
/// [`SR_TIER_OLD_SPLIT`]); otherwise it tiers every agent
/// with no listed change under version 4.
fn sr_tier_old_split() -> bool {
    false
}

fn sr_graph_version() -> GraphVersion {
    if sr_tier_old_split() {
        GraphVersion::V3
    } else {
        GraphVersion::V4
    }
}

/// A Swap catch-up polls its cancel flag once per this many records (each one read, one decode,
/// one MAC check and one seal: well under 50 ms for 64 records at the record size limits).
const SWAP_POLL_RECORDS: u64 = 64;

/// A Swap re-seal's run ([`Doc::swap_reseal_from`]): the new generation's index of its first
/// record, the re-sealed records, each one's old index, checksum and kind, and the old chain's
/// link the walk carried to (kept only when the round succeeds), and the
/// build's index commit stepped over each record's old (index, checksum, kind) (kept likewise).
type SwapResealedRun = (
    RecordIndex,
    Vec<Canonical>,
    Vec<crate::history::CaughtEntry>,
    store::CarriedLink,
    [u8; 32],
);

/// A Swap replay's scratch ([`Doc::swap_replay_scratch`]): the document, its frame and the
/// replayed changes' stashed digests.
type SwapScratch = (
    Box<Doc>,
    Vec<(u64, u64)>,
    u64,
    crate::history::ReplayedDigests,
);

struct ReplayFrame<'a> {
    frame: &'a mut Vec<(u64, u64)>,
    frame_at: &'a mut u64,
    stash: &'a mut crate::history::ReplayedDigests,
}

impl Doc {
    /// [`Engine::load`] without its single-replica end: the text layer's `kids_s` are kept (a
    /// Swap build's loaded document, whose catch-up and delta records are judged by rule C as
    /// a load's replay judges them; `Doc::stage_cut` drops them after the install).
    pub(crate) fn load_keeping_kids_s(
        schema: Schema,
        config: Config,
        records: &dyn RecordSource,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<(Self, LoadReport), LoadFailure> {
        lp_span!(Load);
        span!(LoadTotal);
        bench_tag!("Doc::load");
        check_floor(&config.limits).map_err(|refusal| LoadFailure {
            refusal,
            record: None,
            valid_prefix: 0,
        })?;
        check_part_cap(&config.limits).map_err(|refusal| LoadFailure {
            refusal,
            record: None,
            valid_prefix: 0,
        })?;
        let names = text_roots(&schema).map_err(|refusal| LoadFailure {
            refusal,
            record: None,
            valid_prefix: 0,
        })?;
        let bounds = store::LoadBounds {
            raise: crate::erase::load_raise_of(config.load_walk_per_record),
            resident_cap: config.resident_cap,
            cancel,
        };
        // an empty source is a new native store: required bit 3 and the host's
        // nonce, as `new` makes (`MPCE-E566` with no secret, `MPCE-E582` without a valid nonce); the host
        // writes its `header_record()` as record 0 before anything else
        if records.is_empty() {
            let doc = Doc::new(schema, config).map_err(|refusal| LoadFailure {
                refusal,
                record: Some(RecordIndex(0)),
                valid_prefix: 0,
            })?;
            return Ok((
                doc,
                LoadReport {
                    records: 0,
                    upgraded: false,
                    stable_record: None,
                },
            ));
        }
        // record 1 comes back as the store's pass verified it, for the replay
        let (mut store, report, verified) = swph_acc!(
            "ld.store_pass",
            lp!(
                StorePass,
                store::load_keyed(
                    config.digest_key.clone(),
                    config.store_secret.as_ref(),
                    &config.limits,
                    config.epoch,
                    records,
                    bounds
                )
            )
        )?;
        // MPCE-E1040: a store saved in single-replica form (record
        // 1's graph section version 4, as the pass verified it) keeps no per-writer chain for its
        // floored agents, so it opens only in the mode; nothing was opened. Planted (tests only,
        // never shipped): the multi-writer load is let through.
        if !config.single_replica && !false {
            if let Some(v) = &verified {
                if matches!(
                    crate::store::found_version(v.bytes()),
                    Ok(Some(GraphVersion::V4))
                ) {
                    return Err(LoadFailure {
                        refusal: Refusal::SingleReplicaStore,
                        record: Some(RecordIndex(1)),
                        valid_prefix: 1,
                    });
                }
            }
        }
        store.graph.resident_cap = config.resident_cap;
        let mut doc = swph_acc!(
            "ld.fresh",
            lp!(Fresh, Doc::fresh(schema, config, names, store))
        )
        .map_err(|refusal| LoadFailure {
            refusal,
            record: None,
            valid_prefix: 0,
        })?;
        doc.resident = false;
        swph_acc!(
            "ld.replay",
            lp!(Replay, doc.replay(records, verified, cancel))
        )?;
        doc.store.end_replay();
        // a store with an S record loads with its S (the latest S record's, which
        // the store's pass set), compacted below it as `set_stable` compacts: one definition, run once
        // here (the pass took the records with S's floor, without compacting)
        if doc.store.s_record() != 0 {
            let ids = doc.store.graph.stable_frontier();
            let j = RecordIndex(doc.store.s_record());
            lp!(AdvanceStable, doc.advance_stable(&ids, records)).map_err(|refusal| {
                LoadFailure {
                    refusal,
                    record: Some(j),
                    valid_prefix: j.0,
                }
            })?;
        }
        let mut report = report;
        report.stable_record = doc.sr_lift(records).map_err(|refusal| LoadFailure {
            refusal,
            record: None,
            valid_prefix: records.len(),
        })?;
        Ok((doc, report))
    }

    fn checkpoint_body_at(
        &self,
        records: &dyn RecordSource,
        exact: bool,
        v: GraphVersion,
    ) -> R<(Checkpoint, SettledDigests)> {
        let (owed, read) = self.store.all_owed(records, exact)?;
        let g = &self.store.graph;
        if read > 0 {
            g.deferred_units
                .add(crate::graph::work::units(read, 0, g.charge_m()));
        }
        let body = match self.sr_compacted(records, &owed, None)? {
            Some((w, units)) => {
                g.ckpt_compaction.add(units);
                w.checkpoint_body_of(&owed, v)?
            }
            None => self.checkpoint_body_of(&owed, v)?,
        };
        Ok((body, owed))
    }

    /// Single-replica mode's checkpoint form: the one the plain path with compaction on writes at
    /// the same S. The live document stays
    /// C-off per commit, so every checkpoint writer (`cut`, `checkpoint_cut`,
    /// `checkpoint_parts`, `checkpoint`, through [`Doc::checkpoint_body`]) compacts a working copy:
    /// a twin (copy-on-write, O(agents + roots)) on which the plain path's own S step runs with
    /// compaction on, at the head's frontier (at S = the head nothing stays above it, so the plain
    /// rule fires: `Graph::compaction_fires`).
    /// `None` outside the mode, and when every change is compacted. A refusal refuses the
    /// writer; this document is unchanged.
    ///
    /// The digests the compaction chains are `owed` ([`Doc::checkpoint_body`]'s, read once from
    /// `records`), put into the copy before the step, so the step reads no record: a fork's cut
    /// reads a source its parent may have written past (`exact` false), which a settle from the
    /// records would refuse.
    /// Returns the copy and the work units its step spent (the compaction's per-change charge).
    /// The Swap's build (only: `cancel` `Some`) polls its cancel inside the copy's text collapse,
    /// every [`crate::history::CANCEL_POLL_STRIDE`] runs (`CancelWalk::Compaction`, `MPCE-E1082`;
    /// the copy dropped, this document unchanged); every other writer passes `None`.
    fn sr_compacted(
        &self,
        records: &dyn RecordSource,
        owed: &SettledDigests,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<Option<Scratch>> {
        let g = &self.store.graph;
        let skip = false;
        if !self.config.single_replica || skip || g.changes <= g.compacted {
            return Ok(None);
        }
        let head: Vec<RawId> = g.frontier.iter().copied().collect();
        let s_at_head = g.stable_frontier() == head;
        let mut w = swph_acc!("pre.twin", self.twin());
        // (an owed one only: `Graph::settle_digest` leaves every other digest as it is; the
        // Swap's cancel polled every CANCEL_POLL_STRIDE digests, a cancel dropping the copy)
        swph_acc!(
            "pre.settle_owed",
            Doc::settle_owed_on(&mut w, owed, cancel)?
        );
        let units0 = w.store.graph.work_total;
        let moved = swph_acc!(
            "pre.advance_stable",
            w.advance_stable_with(&head, records, None, true, false, cancel)?
        );
        if s_at_head && !moved.is_empty() {
            return Err(bug("a checkpoint's compaction moved S"));
        }
        // S moved on the copy only: its text follows, as the lift's step has it (`Doc::stable_step`)
        if !moved.is_empty() {
            swph_acc!("pre.on_stable_advanced", w.texts.on_stable_advanced(&moved));
        }
        let units = w.store.graph.work_total.saturating_sub(units0);
        Ok(Some((w, units)))
    }

    /// `cut`'s own records loaded in single-replica mode, in memory: the state an
    /// idle adopt installs. It is also the cut's OWN LOAD CHECK,
    /// in release, before any adoption: a cut whose records don't load, or load with
    /// S behind the head, is an engine bug (the records were just made), refused typed
    /// (`Refusal::Invariant`, named), nothing kept.
    fn fplus_load(&self, cut: &Cut) -> R<Retained> {
        let recs = cut.records().unwrap_or_default();
        let loaded = if false {
            let mut v: Vec<Vec<u8>> = recs.iter().map(|c| c.as_bytes().to_vec()).collect();
            if let Some(b) = v.get_mut(1).and_then(|r| r.get_mut(20)) {
                *b ^= 0x01;
            }
            Doc::load(
                self.schema.clone(),
                self.config.clone(),
                &store::MemSource(v),
            )
        } else {
            Doc::load(self.schema.clone(), self.config.clone(), &CutRecords(recs))
        };
        let (doc, rep) = loaded.map_err(|_| bug("a cut's own records don't load"))?;
        if rep.stable_record.is_some() {
            return Err(bug("a cut's own records load with S behind the head"));
        }
        Ok(Retained {
            graph: doc.store.graph,
            texts: doc.texts,
            structs: None,
        })
    }

    /// After
    /// the store adopted `cut`, its compacted state replaces this document's graph and text roots
    /// when the adopt is IDLE: nothing was taken since the fork (`done.kept_records == 0`), the
    /// document is still in single-replica mode, and it stands where the fork did. The live-only
    /// fields are carried over (`Graph::carry_live`, `RootText::carry_live`); the replaced state goes
    /// into the `Cut`, for the host to drop off the edit path. Otherwise (a forced adopt) nothing
    /// moves. O(agents + roots). Never refuses: every condition is read before anything moves.
    fn fplus_swap(&mut self, cut: &mut Cut, done: &CutAdopted) {
        let Some(held) = cut.compacted.as_ref() else {
            return;
        };
        let busy_plant = false;
        let idle = done.kept_records == 0 || busy_plant;
        let at_fork = cut.at == self.store.graph.applied || busy_plant;
        let mode = self.config.single_replica || false;
        let roots = held.texts.roots.len() == self.texts.roots.len();
        if !(idle && mode && roots && at_fork) {
            if mode && !(idle && at_fork) {
                self.fplus_forced_load(cut, done);
            }
            return;
        }
        let Some(st) = cut.compacted.take() else {
            return;
        };
        let Retained {
            mut graph,
            mut texts,
            structs: _,
        } = *st;
        // the live-only fields, the compaction meter included (the cut's units already added)
        graph.carry_live(&self.store.graph);
        for (rt, live) in texts.roots.iter_mut().zip(&self.texts.roots) {
            rt.carry_live(live);
        }
        let graph = std::mem::replace(&mut self.store.graph, graph);
        // test-only bug: the live text roots kept beside the compacted graph
        let texts = if false {
            texts
        } else {
            std::mem::replace(&mut self.texts, texts)
        };
        cut.retired = Some(Box::new(Retained {
            graph,
            texts,
            structs: None,
        }));
        self.sr_check_kids_at_rest("the idle adopt's swap");
    }

    fn fplus_forced_load(&mut self, cut: &mut Cut, done: &CutAdopted) {
        let recs = cut.records().unwrap_or_default();
        let loaded = Doc::load(
            self.schema.clone(),
            self.config.clone(),
            &GenRecords(recs, &done.resealed),
        );
        let doc = match loaded {
            Ok((doc, rep)) if rep.stable_record.is_none() => doc,
            other => {
                debug_assert!(
                    false,
                    "FORCED-ADOPT: a forced adopt's new generation doesn't load, or lifts S: {:?}",
                    other.err()
                );
                return;
            }
        };
        let r = self.swap_install(doc);
        self.sr_check_kids_at_rest("the forced adopt's load");
        cut.retired = Some(Box::new(r));
    }

    /// Whether the checkpoint writer TIERS agent `a`:
    /// writes its floor instead of its prefix, so a load (and the idle adopt's swap,
    /// which is one) keeps only that.
    /// (Tests
    /// only, the old split under version 3, [`sr_tier_old_split`]: only an agent whose top is
    /// neither a maximal event of C nor in the frontier.) Every sync entry point is `MPCE-E1008`.
    /// Also a returning agent's floor with no compacted change of its own since (`Prefix::is_floor`),
    /// in any mode: its floor again, its listed changes after it.
    /// At the graph section's version 1 (a header without `CHECKPOINT_FLOOR`) there is no floor:
    /// no agent is tiered, every prefix is written as a prefix.
    fn tiers(&self, a: u64, log: &crate::graph::store::AgentLog, v: GraphVersion) -> bool {
        if v == GraphVersion::V1 {
            return false;
        }
        let Some(p) = log.pfx.as_deref() else {
            return false;
        };
        if p.is_floor() {
            return true;
        }
        if !self.config.single_replica || !log.entries.is_empty() {
            return false;
        }
        if v == GraphVersion::V4 {
            return true;
        }
        let g = &self.store.graph;
        !p.c_max
            && !g
                .frontier
                .contains(&RawId::new(a, p.next.saturating_sub(1)))
    }

    /// Every digest of `owed` settled on the working copy `w` (an owed one only:
    /// `Graph::settle_digest` leaves every other digest as it is). The Swap's build (only:
    /// `cancel` `Some`) polls its cancel every [`crate::history::CANCEL_POLL_STRIDE`] digests
    /// (`CancelWalk::SettleOwed`, `MPCE-E1082`; the caller drops the copy).
    fn settle_owed_on(
        w: &mut Doc,
        owed: &SettledDigests,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<()> {
        use crate::history::{stride_tick, CancelWalk};
        let mut ticks = 0u64;
        for (&(a, seq), d) in owed {
            stride_tick(cancel, &mut ticks, CancelWalk::SettleOwed)?;
            w.store.graph.settle_digest(RawId::new(a, seq), *d);
        }
        Ok(())
    }

    /// The Swap's pre-encode copy: `Doc::sr_compacted`'s working copy, its tiered agents in the
    /// form `Doc::load` of the cut gives them ([`Doc::apply_cut_tiering`] at the cut's version),
    /// and the work units the compaction spent. `None` where `sr_compacted` gives none (the
    /// document itself is what the cut encodes). Every build: the Swap's Stage B
    /// (`CutJob::build`) is its product caller. `cancel` is polled inside the compaction
    /// (`Doc::sr_compacted`; `None` in the parity rows).
    pub(crate) fn swap_pre_encode(
        &self,
        records: &dyn RecordSource,
        owed: &SettledDigests,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<Option<Scratch>> {
        let Some((mut w, units)) = self.sr_compacted(records, owed, cancel)? else {
            return Ok(None);
        };
        let v = w.ckpt_version(true);
        swph_acc!("pre.tiering", w.apply_cut_tiering(v));
        Ok(Some((w, units)))
    }

    /// The Swap's multi-writer pre-encode copy (the target-S compaction):
    /// a twin with every digest of `owed` settled on its graph first (so
    /// its cut-state digest equals the staged load's, where every checkpoint change loads Known or
    /// Erased), then every change wholly in the current S compacted, S unmoved, whatever the
    /// compaction switch (a settle window moved S with it off) and the amortized rule say: the
    /// text below the new C collapses first (`cancel` polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] runs, `CancelWalk::Compaction`, as in
    /// [`Doc::sr_compacted`]), then the graph compacts. Its tiered agents are then in the form
    /// `Doc::load` of the cut gives them ([`Doc::apply_cut_tiering`]). Returns the copy and the
    /// work units the compaction spent. A refusal drops the copy; this document is unchanged.
    pub(crate) fn swap_pre_encode_mw(
        &self,
        owed: &SettledDigests,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<Scratch> {
        let mut w = swph_acc!("pre.twin", self.twin());
        swph_acc!(
            "pre.settle_owed",
            Doc::settle_owed_on(&mut w, owed, cancel)?
        );
        let units0 = w.store.graph.work_total;
        if let Some(plan) = swph_acc!("pre.plan_compact_to_s", w.store.graph.plan_compact_to_s()) {
            if let Some(cs) = &plan.compacts {
                // one count across the roots, as an S step's collapse
                let mut ticks = 0u64;
                for rt in &mut w.texts.roots {
                    swph_acc!("pre.collapse", rt.collapse(cs, cancel, &mut ticks)?);
                }
            }
            // every owed digest was settled above: one the compaction drops still owed is a fault
            swph_acc!("pre.plan_settled", w.store.graph.plan_settled(&plan)?);
            swph_acc!(
                "pre.commit_compact_to_s",
                w.store.graph.commit_compact_to_s(plan, cancel)?
            );
        }
        let units = w.store.graph.work_total.saturating_sub(units0);
        let v = w.ckpt_version(true);
        swph_acc!("pre.tiering", w.apply_cut_tiering(v));
        Ok((w, units))
    }

    /// The Swap's Stage B ([`CutJob::build`]), off the edit path: on the job's copy `d`, the
    /// owed digests (and, archiving, the dropped records' sealed pieces) are read from `old`,
    /// which is dropped before the compaction and the encoding; then the pre-encode copy
    /// ([`Doc::swap_pre_encode`]), the base records encoded from it as `Engine::cut` encodes
    /// them, its cut-state digest, version and applied position, and the copy dropped. `cancel`
    /// is polled between the steps (`MPCE-E1082`, nothing kept).
    ///
    /// A multi-writer document's copy is compacted to its current S
    /// ([`Doc::swap_pre_encode_mw`], the target-S compaction); single-replica mode's
    /// is `Doc::sr_compacted`'s.
    pub(crate) fn swap_build<S: RecordSource>(
        job: CutJob,
        old: S,
        cancel: &crate::history::CutCancel,
    ) -> R<crate::history::EncodedCut> {
        let CutJob {
            doc: d,
            records,
            commit,
            ..
        } = job;
        swph_scope!("build");
        cancel.poll()?;
        // what the cut owes from the old generation, read once; then the source goes, before any
        // compaction or encoding (a host read snapshot closes here)
        #[cfg(feature = "unstable-history-archive")]
        let archive_segment = d.seal_archive_segment(&old)?;
        // the read polls the cancel; a cancel drops `old` on the way out
        let (owed, _) = swph!(
            "all_owed",
            d.store.all_owed_polled(&old, false, Some(cancel))?
        );
        swph!("drop_old", drop(old));
        cancel.poll()?;
        // the owed digests are settled on the copy before its S step, so the step reads no
        // record: an empty source (a read would refuse, never pass). Multi-writer: the copy is
        // always made, so the owed digests are settled on what the cut-state digest reads
        let pre = if d.config.single_replica {
            swph!(
                "pre_encode_sw",
                d.swap_pre_encode(&store::MemSource(Vec::new()), &owed, Some(cancel))?
            )
        } else {
            Some(swph!(
                "pre_encode_mw",
                d.swap_pre_encode_mw(&owed, Some(cancel))?
            ))
        };
        cancel.poll()?;
        let (w, units) = match pre {
            Some((w, units)) => (Some(w), units),
            None => (None, 0),
        };
        let src = w.as_ref().unwrap_or(&d);
        let encoded = swph!("encode", d.swap_encode(src, owed, cancel));
        #[cfg(feature = "unstable-history-archive")]
        let encoded = encoded.map_err(|e| d.archived_too(e, archive_segment.as_ref()));
        let mut cut = encoded?;
        cut.compaction_units = units;
        #[cfg(feature = "unstable-history-archive")]
        d.keep_archived(&mut cut, archive_segment)?;
        cancel.poll()?;
        let pre_cut_digest = swph!(
            "cut_state_digest",
            src.cut_state_digest_cancellable(cancel)?
        );
        let (pre_version, pre_applied) = (src.version(), src.applied_through());
        let (old_chain, schema, config) =
            (d.store.swap_chain(), d.schema.clone(), d.config.clone());
        // the pre-encode copy and the job's copy go before the cut is handed back
        swph!("drop_pre_encode_copy", drop(w));
        swph!("drop_job_copy", drop(d));
        cancel.poll()?;
        Ok(crate::history::EncodedCut {
            cut,
            records,
            commit,
            pre_cut_digest,
            pre_version,
            pre_applied,
            old_chain,
            schema,
            config,
        })
    }

    /// [`crate::history::EncodedCut::verify_staged`]: the staged generation loaded from the
    /// host's bytes, and its state checked against the pre-encode copy's.
    pub(crate) fn swap_verify<S: RecordSource>(
        e: crate::history::EncodedCut,
        staged: S,
        cancel: &crate::history::CutCancel,
    ) -> R<crate::history::BuiltCut> {
        use crate::refusal::CutReadbackReason as Why;
        swph_scope!("verify");
        cancel.poll()?;
        let crate::history::EncodedCut {
            mut cut,
            records,
            commit,
            pre_cut_digest,
            pre_version,
            pre_applied,
            old_chain,
            schema,
            config,
        } = e;
        let failed = |reason: Why| Refusal::CutReadbackFailed { reason };
        let loaded = swph!(
            "load_staged",
            Doc::load_keeping_kids_s(schema, config, &staged, Some(cancel))
        );
        // the staged bytes go at once: the loaded document is what goes on
        drop(staged);
        let (doc, rep) = loaded.map_err(|f| {
            // a cancel seen inside the load's walks is the cancel, not a read-back fault
            if f.refusal == Refusal::CutCancelled {
                Refusal::CutCancelled
            } else {
                failed(Why::Load(Box::new(f)))
            }
        })?;
        debug_assert_eq!(
            doc.store.owed_change_count(),
            0,
            "the staged load holds owed changes"
        );
        cut.records = Vec::new();
        // the cut's settled digests go with them: the stage installs the
        // loaded document's store, which holds them, and settles nothing on the old store
        cut.settled = Default::default();
        if rep.stable_record.is_some() {
            return Err(failed(Why::StableBehindHead));
        }
        cancel.poll()?;
        if swph!(
            "cut_state_digest",
            doc.cut_state_digest_cancellable(cancel)?
        ) != pre_cut_digest
            || doc.version() != pre_version
            || doc.applied_through() != pre_applied
        {
            return Err(failed(Why::StateMismatch));
        }
        cancel.poll()?;
        let frame = doc.store.graph.stable_marks();
        let frame_at = doc.store.s_record();
        // the old chain's link at the build's last covered record, stepped once; each
        // catch-up carries it on
        let old_link = doc.store.swap_old_link(&old_chain, records);
        Ok(crate::history::BuiltCut {
            cut,
            frame,
            frame_at,
            doc: Some(Box::new(doc)),
            covered: records,
            rounds: 0,
            resealed: Vec::new(),
            caught: Vec::new(),
            commit,
            old_chain,
            old_link,
            spent: false,
            retired: None,
            retired_index: None,
            replayed_digests: crate::history::ReplayedDigests::new(),
        })
    }

    /// [`crate::history::BuiltCut::catch_up`]: the old generation's records from the build's
    /// covered count on, re-sealed for the new generation on the loaded document's chain
    /// ([`Doc::swap_reseal_from`]), then replayed onto a scratch copy of the loaded document
    /// ([`Doc::swap_replay_scratch`]) off the edit path. Whole or nothing: the build takes the
    /// round only when every record re-sealed and applied.
    pub(crate) fn swap_catch_up(
        built: &mut crate::history::BuiltCut,
        old: &dyn RecordSource,
        cancel: &crate::history::CutCancel,
    ) -> R<crate::history::CutDeltaBatch> {
        swph_scope!("catch_up");
        cancel.poll()?;
        if built.spent {
            return Err(Refusal::WrongReplica);
        }
        let len = old.len();
        let (start_index, records, caught, old_link, commit) = swph!(
            "reseal_from",
            Doc::swap_reseal_from(built, old, Some(cancel))?
        );
        cancel.poll()?;
        if !records.is_empty() {
            let (d, frame, frame_at, stash) = swph!(
                "replay_scratch",
                Doc::swap_replay_scratch(built, start_index.0, &records, Some(cancel))?
            );
            swph!("drop_prev_doc", built.doc = Some(d));
            built.frame = frame;
            built.frame_at = frame_at;
            built.replayed_digests = stash;
            // the old chain's link, carried forward only now the round succeeded (a
            // refused or cancelled round leaves it where it was)
            built.old_link = old_link;
            built.caught.extend(caught);
            built.commit = commit;
            built.covered = len;
        }
        built.rounds += 1;
        Ok(crate::history::CutDeltaBatch {
            start_index,
            records,
            covered_old_records: built.covered,
        })
    }

    /// The Swap's re-seal (a catch-up round's, or Stage C's delta): the old generation's records
    /// from the build's covered count to `old`'s end, read, verified under the old chain and
    /// re-sealed for the new generation on the loaded document's chain (`Store::swap_reseal`),
    /// with each one's old index, checksum and kind. Takes nothing. The new generation's index
    /// of the first record comes back with them. A cancel, if any, is polled every
    /// [`SWAP_POLL_RECORDS`] records.
    fn swap_reseal_from(
        built: &crate::history::BuiltCut,
        old: &dyn RecordSource,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<SwapResealedRun> {
        let doc = built
            .doc
            .as_deref()
            .ok_or(bug("a Swap build without its loaded document"))?;
        let cut = &built.cut;
        let n = cut
            .proof
            .map(|p| p.records())
            .ok_or(Refusal::WrongReplica)?;
        let from = built.covered;
        if from < n {
            return Err(bug("a Swap build covers fewer records than its cut"));
        }
        // the new generation's index of a kept record, and of the S record a kept stamped log
        // record names: `Store::adopt_cut`'s map
        let base = cut.kept.len() as u64;
        let (s_from, s_cut) = (cut.s_from, cut.s_record);
        let s_map = |s: u64| -> Option<u64> {
            if s >= n {
                Some(s - n + base)
            } else if s == 0 {
                (s_cut == 0).then_some(0)
            } else {
                (s == s_from && s_cut != 0).then_some(s_cut)
            }
        };
        let len = old.len();
        let mut links = doc.store.swap_links();
        let mut records = Vec::new();
        let mut caught = Vec::new();
        // a copy of the old chain's carried link: the build's own moves on only with the round
        let mut old_link = built.old_link.clone();
        // the build's index commit, stepped here off the lock, likewise kept only with the round
        let mut commit = built.commit;
        for j in from..len {
            // a poll per SWAP_POLL_RECORDS records: each is one read, one decode, one MAC check
            // and one seal, so the polls stay well inside 50 ms apart
            if let Some(c) = cancel.filter(|_| (j - from).is_multiple_of(SWAP_POLL_RECORDS)) {
                c.poll()?;
            }
            let at = base + (j - n);
            let (r, crc, kind) = doc.store.swap_reseal(
                old,
                (&built.old_chain, &mut old_link),
                j,
                links.as_mut(),
                at,
                &s_map,
            )?;
            records.push(r);
            commit = crate::store::index_commit_step(&commit, j, crc, kind);
            caught.push((j, crc, kind));
        }
        Ok((
            RecordIndex(base + (from - n)),
            records,
            caught,
            old_link,
            commit,
        ))
    }

    /// The Swap's replay, whole or nothing: `records` (new-generation indices from `start`, the
    /// ones [`Doc::swap_reseal_from`] made) applied one by one as the load would have
    /// (`Doc::replay_one_record`), never a reload, onto a scratch copy of the build's document
    /// and frame (`Doc::clone_same_identity`, copy on write), a cancel (if any) polled before
    /// every record. The scratch document and frame come back only when every record applied,
    /// and `built.resealed` then holds `records` after its own; on a refusal (a fault: the
    /// records are the ones this build re-sealed, `MPCE-E1084`) or a cancel (`MPCE-E1082`) the
    /// scratch is dropped and the build is as it was.
    fn swap_replay_scratch(
        built: &mut crate::history::BuiltCut,
        start: u64,
        records: &[Canonical],
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<SwapScratch> {
        let mut d = swph!(
            "clone_same_identity",
            Box::new(
                built
                    .doc
                    .as_deref()
                    .ok_or(bug("a Swap build without its loaded document"))?
                    .clone_same_identity(),
            )
        );
        let (mut frame, mut frame_at) = swph!("clone_frame", (built.frame.clone(), built.frame_at));
        let mut stash = swph!("clone_stash", built.replayed_digests.clone());
        let k0 = built.resealed.len();
        swph!(
            "resealed_extend",
            built.resealed.extend(records.iter().cloned())
        );
        let src = store::MemSource(Vec::new());
        let replayed = swph!(
            "replay_loop",
            d.replay_swap_records(
                start,
                records,
                &src,
                &mut ReplayFrame {
                    frame: &mut frame,
                    frame_at: &mut frame_at,
                    stash: &mut stash,
                },
                cancel,
            )
        );
        match replayed {
            Ok(()) => Ok((d, frame, frame_at, stash)),
            Err(refusal) => {
                built.resealed.truncate(k0);
                if refusal == Refusal::CutCancelled {
                    return Err(refusal);
                }
                Err(Refusal::CutReadbackFailed {
                    reason: crate::refusal::CutReadbackReason::Load(Box::new(LoadFailure {
                        refusal,
                        record: None,
                        valid_prefix: 0,
                    })),
                })
            }
        }
    }

    fn swap_s_behind(&self) -> bool {
        if !self.config.single_replica {
            return false;
        }
        let head: Vec<RawId> = self.store.graph.frontier.iter().copied().collect();
        self.store.graph.stable_frontier() != head
    }

    /// Changes above S, as Stage C's precondition reads them (`Meter::changes_above_s`). Test
    /// builds may set it ([`STAGE_ABOVE_S`]): single-replica mode holds none at a stage (S at
    /// the head); a multi-writer document holds whatever lies above its S.
    fn swap_above_s(&self) -> u64 {
        self.store.graph.resident_runs()
    }

    /// The loaded document `doc` (the new generation's state) installed in place of this
    /// document's graph, text roots and structured roots, the live-only fields carried over
    /// (`Graph::carry_live`, `RootText::carry_live`, `Structs::carry_live`). The replaced state,
    /// for the host to drop off the edit path. O(agents + roots).
    fn swap_install(&mut self, doc: Doc) -> Retained {
        let mut graph = doc.store.graph;
        graph.carry_live(&self.store.graph);
        let graph = std::mem::replace(&mut self.store.graph, graph);
        let (texts, structs) = self.swap_install_roots(doc.texts, doc.structs);
        Retained {
            graph,
            texts,
            structs: Some(structs),
        }
    }

    /// Stage C's install: the caught-up document `doc` installed whole,
    /// its store in place of this document's (`Store::swap_stage_install`: only the O(1) live
    /// fields carried, nothing of the old store settled or rewritten) and its text and
    /// structured roots as [`Doc::swap_install`] installs them. The replaced state and the
    /// replaced index, for the host to drop off the edit path. O(agents + roots).
    fn swap_install_store(
        &mut self,
        doc: Doc,
        cut: &crate::history::Cut,
    ) -> (Retained, store::RetiredIndex) {
        let (graph, index) = self.store.swap_stage_install(doc.store, cut);
        let (texts, structs) = self.swap_install_roots(doc.texts, doc.structs);
        (
            Retained {
                graph,
                texts,
                structs: Some(structs),
            },
            index,
        )
    }

    /// `texts` and `structs` (a loaded document's) installed in place of this document's, the
    /// live-only fields carried over (`RootText::carry_live`, `Structs::carry_live`). The
    /// replaced ones.
    fn swap_install_roots(&mut self, mut texts: Texts, mut structs: Structs) -> (Texts, Structs) {
        for (i, rt) in texts.roots.iter_mut().enumerate() {
            let live = texts.names.get(i).and_then(|n| self.texts.index(n));
            if let Some(live) = live.and_then(|j| self.texts.roots.get(j)) {
                rt.carry_live(live);
            }
        }
        structs.carry_live(&self.structs);
        let texts = std::mem::replace(&mut self.texts, texts);
        let structs = std::mem::replace(&mut self.structs, structs);
        (texts, structs)
    }

    /// The Swap's incremental replay: one new-generation record `sealed` at
    /// index `at` (re-sealed by this document's chain) applied to this loaded document as
    /// `Doc::load` would have applied it, in O(record): the store takes it as a load's pass does;
    /// an S record moves the replay's frame (`frame`, `frame_at`: S's marks and record, carried
    /// between calls) and the text layer, then settles as a load's end does; a change record is
    /// judged under the frame (`check_text`, `check_struct`) and integrated (`integrate_quiet`).
    /// `src` is read for nothing ([`Doc::swap_replay_scratch`] gives none). `MPCE-E568` on a
    /// record that is no change or S record; another refusal leaves the document part-applied
    /// (the caller drops it).
    fn replay_one_record(
        &mut self,
        at: u64,
        sealed: &Canonical,
        src: &dyn RecordSource,
        rf: &mut ReplayFrame<'_>,
    ) -> R<()> {
        // the store takes the record with the graph's compaction switch off, as a load's pass
        // takes it (the switch is off until `Doc::load`'s end): an S record only moves S there,
        // and the compacting step is the S step below, which settles the owed digests from the
        // stash first. Left on (a loaded document's switch is the config's), the take's own S
        // move would compact with those digests still owed and refuse (multi-writer)
        let on = std::mem::replace(&mut self.store.graph.compaction, false);
        let taken = swph_acc!("replay.take", self.store.swap_take(at, sealed, src));
        self.store.graph.compaction = on;
        let rec = taken?;
        self.replay_taken_record(at, rec, src, rf)
    }

    /// [`Doc::replay_one_record`]'s second half: `rec`, which this document's store has just taken
    /// as record `at`, applied to the document.
    fn replay_taken_record(
        &mut self,
        at: u64,
        rec: Record,
        src: &dyn RecordSource,
        rf: &mut ReplayFrame<'_>,
    ) -> R<()> {
        let named = match &rec.body {
            RecordBody::Stable { .. } => {
                for (s, advanced) in self.store.take_s_advances() {
                    frame_advance(rf.frame, rf.frame_at, s, &advanced);
                    swph_acc!(
                        "replay.stable.on_advanced",
                        self.texts.on_stable_advanced(&advanced)
                    );
                }
                let ids = self.store.graph.stable_frontier();
                swph_acc!(
                    "replay.stable.advance",
                    self.advance_stable_from(&ids, src, Some(&mut *rf.stash))?
                );
                return Ok(());
            }
            RecordBody::StampedLog { stable, .. } => stable.0,
            _ => 0,
        };
        if named != *rf.frame_at {
            return Err(Refusal::LoadCheck {
                record: RecordIndex(at),
            });
        }
        let body = store::log_body(rec.body).ok_or(Refusal::LoadCheck {
            record: RecordIndex(at),
        })?;
        let runs: Vec<&EventRun> = body.runs.iter().collect();
        let frame: &[(u64, u64)] = rf.frame;
        let in_s = |id: RawId| frame_in_s(frame, id);
        swph_acc!(
            "replay.check_text",
            self.check_text(&body.roots, &runs, OpOrigin::Store, false, &in_s, None)?
        );
        swph_acc!(
            "replay.check_struct",
            self.check_struct(&body.roots, &runs, OpOrigin::Store, false, None, &in_s)?
        );
        swph_acc!(
            "replay.integrate",
            self.integrate_quiet(&body.roots, &runs)?
        );
        if self.config.compaction && !self.config.single_replica {
            swph_acc!("replay.stash", self.store.stash_replayed(body, rf.stash)?);
        }
        Ok(())
    }
    /// [`Doc::replay_one_record`] over `records` (new-generation indices from `start`), with the
    /// build's frame and stash: the catch-up's and Stage C's one path.
    fn replay_swap_records(
        &mut self,
        start: u64,
        records: &[Canonical],
        src: &dyn RecordSource,
        rf: &mut ReplayFrame<'_>,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<()> {
        for (k, r) in records.iter().enumerate() {
            if let Some(c) = cancel {
                c.poll()?;
            }
            self.replay_one_record(start + k as u64, r, src, rf)?;
        }
        Ok(())
    }

    /// The Swap's base records: what `Engine::cut` encodes on this document (`self`, the job's
    /// copy: its sections, seal and header), its graph and text from `w` (the pre-encode copy,
    /// or this document where there is none) with the owed digests `owed`.
    /// `cancel` is polled every [`crate::history::CANCEL_POLL_STRIDE`] runs written
    /// (`CancelWalk::Encode`, `MPCE-E1082`, nothing kept).
    fn swap_encode(
        &self,
        w: &Doc,
        owed: SettledDigests,
        cancel: &crate::history::CutCancel,
    ) -> R<Cut> {
        let v = self.ckpt_version(true);
        let (text, sealed) = if self.structs.is_empty() {
            // a text-only document: the streamed writer, as `cut` takes there
            let streamed = w.stream_open(&owed, v, Some(cancel));
            let (open, text) = streamed.map_err(|e| self.with_purge_room(e, w, &owed, v, true))?;
            (text, self.seal_open(vec![open], true)?)
        } else {
            let c = w.checkpoint_body_of_c(&owed, v, Some(cancel))?;
            let (c, roots) = self.with_sections(c)?;
            let text = store::CutText {
                at: c.at,
                root_names: c.roots.iter().map(|r| r.name.clone()).collect(),
                changes: c.changes.len() as u64,
                doc_bytes: c.doc_bytes,
            };
            (text, self.checkpoint_records_with(c, roots, true)?)
        };
        let h = self.cut_header();
        let header = encode::record(
            &Record::new(self.store.epoch(), RecordBody::Header(h.clone())),
            &self.config.limits,
        )
        .map_err(Refusal::Decode)?;
        self.store.make_cut(text, h, header, sealed, owed)
    }

    /// Each agent the checkpoint writer tiers at version `v` ([`Doc::tiers`], the one rule) put
    /// in the form `Doc::load` gives it from the written checkpoint: a wholly compacted agent (no
    /// listed change) leaves the agents for the floor (its prefix's next and top lamport, M as the
    /// version writes it), its compacted changes counted in the floor's; a returning agent's
    /// floor with listed changes stays as it is (the load revives it so: `Graph::push_entry`).
    /// Then C's latest position is recounted over the prefixes left, as the load's restore counts
    /// it, and the positions' cursor and the heap as the load sets them. The checkpoint written
    /// from it is the same bytes (the writer reads a tiered agent from either place).
    fn apply_cut_tiering(&mut self, v: GraphVersion) {
        let tiered: Vec<u64> = self
            .store
            .graph
            .agents
            .iter()
            .filter(|(a, l)| self.tiers(**a, l, v) && l.entries.is_empty())
            .map(|(a, _)| *a)
            .collect();
        let flags = v == GraphVersion::V4;
        let g = &mut self.store.graph;
        for a in tiered {
            let Some(p) = g.agents.remove(&a).and_then(|l| l.pfx) else {
                continue;
            };
            let f = crate::graph::compact::Floor::new(p.next, p.top_lamport, flags && p.c_max);
            g.floor.insert(a, f);
            g.floor_changes = g.floor_changes.saturating_add(p.changes);
        }
        let cmax = g
            .agents
            .iter()
            .map(|(_, l)| l.prefix().max_at.get())
            .max()
            .unwrap_or(0);
        g.compacted_max_at = cmax;
        g.prefix = (0, g.prefix_tops());
        g.heap = g.recount_heap();
    }

    fn ckpt_floor(&self, v: GraphVersion, each: &mut dyn FnMut(CheckpointFloorEntry)) -> R<()> {
        let g = &self.store.graph;
        let in_f = |a: u64, next: u64| g.frontier.contains(&RawId::new(a, next.saturating_sub(1)));
        let now = g
            .agents
            .iter()
            .filter(|(a, l)| self.tiers(**a, l, v))
            .filter_map(|(a, l)| {
                let p = l.pfx.as_deref()?;
                Some((*a, p.next, p.top_lamport, p.c_max))
            });
        let held = g
            .floor
            .iter()
            .map(|(a, f)| (*a, f.next, f.top_lamport(), f.c_max()));
        // two ascending lists of disjoint agents, merged
        let mut all: Vec<(u64, u64, u64, bool)> = now.chain(held).collect();
        all.sort_unstable_by_key(|x| x.0);
        let flags = v == GraphVersion::V4;
        for (a, next, top_lamport, m) in all {
            if flags && m != in_f(a, next) {
                return Err(bug("a floor's M is not its F at the head"));
            }
            // By construction, no multi-writer document holds a floor top marked M. Only a
            // version 4 restore marks one, and `MPCE-E1040` keeps a version 4 store in the mode
            // (its load and `leave_single_replica`); the flagless writers would drop the mark, so a
            // bug, never a written checkpoint.
            if m && !self.config.single_replica {
                return Err(bug("a multi-writer document's floor top is marked M"));
            }
            each(CheckpointFloorEntry::new(
                AgentId::new(a).ok_or(bug("agent"))?,
                next,
                Lamport::new(top_lamport),
                flags && m,
            ));
        }
        if let Some(a) = self.phantom_floor_agent(v) {
            each(CheckpointFloorEntry::new(
                AgentId::new(a).ok_or(bug("agent"))?,
                1,
                Lamport::new(0),
                false,
            ));
        }
        Ok(())
    }

    /// No agent beyond the graph's in the checkpoint's floor: `None`.
    fn phantom_floor_agent(&self, _: GraphVersion) -> Option<u64> {
        None
    }

    /// The changes the checkpoint's floor holds: the graph's floor's and those of the agents
    /// the writer tiers now.
    fn ckpt_floor_changes(&self, v: GraphVersion) -> u64 {
        let g = &self.store.graph;
        let now: u64 = g
            .agents
            .iter()
            .filter(|(a, l)| self.tiers(**a, l, v))
            .map(|(_, l)| l.prefix().changes)
            .sum();
        let phantom = u64::from(self.phantom_floor_agent(v).is_some());
        g.floor_changes.saturating_add(now).saturating_add(phantom)
    }

    /// Each agent's compacted prefix as a checkpoint holds it, in agent order: the one builder of
    /// [`Doc::checkpoint_body_of`]'s prefixes and the streamed writer's ([`BodyFeed`]). An agent
    /// the writer tiers ([`Doc::tiers`]) is in the floor instead ([`Doc::ckpt_floor`]).
    fn ckpt_prefixes(&self, v: GraphVersion, each: &mut dyn FnMut(CheckpointPrefix)) -> R<()> {
        let g = &self.store.graph;
        for (a, log) in g.agents.iter() {
            let Some(p) = log.pfx.as_deref() else {
                continue;
            };
            if self.tiers(*a, log, v) {
                continue;
            }
            let top = RawId::new(*a, p.next.saturating_sub(1));
            if false && g.stable.contains(&top) {
                continue;
            }
            each(CheckpointPrefix::new(
                AgentId::new(*a).ok_or(bug("agent"))?,
                p.next,
                if false {
                    if p.changes < p.next {
                        p.changes + 1
                    } else {
                        p.changes
                            .saturating_sub(1)
                            .max(p.recent.len() as u64)
                            .max(1)
                    }
                } else {
                    p.changes
                },
                p.max_at,
                p.recent
                    .iter()
                    .map(|(s, l)| (Seq::new(*s), Lamport::new(*l)))
                    .collect(),
                p.structure,
                p.content,
                p.c_max,
                g.frontier.contains(&top),
            ));
        }
        Ok(())
    }

    /// The changes above the prefixes as a checkpoint holds them, in (agent, seq) order, each owed
    /// content digest from `owed`: the one builder of [`Doc::checkpoint_body_of`]'s changes and the
    /// streamed writer's ([`BodyFeed`]).
    fn ckpt_changes(&self, owed: &SettledDigests, each: &mut dyn FnMut(CheckpointChange)) -> R<()> {
        let g = &self.store.graph;
        let digest = |a: u64, e: &crate::graph::Entry| -> R<Option<[u8; 32]>> {
            match e.content {
                ContentDigest::Known(d) => Ok(Some(d)),
                ContentDigest::Erased => Ok(None),
                ContentDigest::Owed => owed
                    .get(&(a, e.start))
                    .copied()
                    .ok_or(bug("an owed digest no record gave")),
            }
        };
        for (a, log) in g.agents.iter() {
            let agent = AgentId::new(*a).ok_or(bug("agent"))?;
            for e in log.entries.iter() {
                each(CheckpointChange::new(
                    agent,
                    Seq::new(e.start),
                    e.len,
                    Lamport::new(e.lamport),
                    e.parents.iter().map(|p| eid(*p)).collect::<R<Vec<_>>>()?,
                    e.at,
                    digest(*a, e)?,
                ));
            }
        }
        Ok(())
    }

    /// The checkpoint body of this document's graph and text roots as they stand, each owed
    /// content digest taken from `owed` ([`Doc::checkpoint_body`]'s).
    fn checkpoint_body_of(&self, owed: &SettledDigests, v: GraphVersion) -> R<Checkpoint> {
        self.checkpoint_body_of_c(owed, v, None)
    }

    /// [`Doc::checkpoint_body_of`] with the Swap's cancel (its build's encoding only) polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] runs exported (`CancelWalk::Encode`, `MPCE-E1082`).
    fn checkpoint_body_of_c(
        &self,
        owed: &SettledDigests,
        v: GraphVersion,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<Checkpoint> {
        self.ckpt_holds_its_version(v)?;
        let g = &self.store.graph;
        let mut prefixes = Vec::new();
        self.ckpt_prefixes(v, &mut |p| prefixes.push(p))?;
        let mut changes = Vec::new();
        self.ckpt_changes(owed, &mut |c| changes.push(c))?;
        let mut roots = Vec::new();
        let mut ticks = 0u64;
        for (i, rt) in self.texts.roots.iter().enumerate() {
            if self.texts.is_text(i) {
                roots.push(CheckpointRoot::new(
                    self.texts.name(i)?.to_owned(),
                    export_root_c(rt, cancel, &mut ticks)?,
                ));
            }
        }
        // its text's content bytes; the writer adds its sections' (`with_sections`)
        let bytes = crate::doc_bytes::text_roots_bytes(&roots);
        let mut agents = Vec::new();
        self.ckpt_floor(v, &mut |f| agents.push(f))?;
        let floor = CheckpointFloor::new(self.ckpt_floor_changes(v), agents);
        // the version is set here, explicitly: never `Checkpoint::new`'s
        // default, so a single-replica body holds version 3 as `ckpt_version` picked it
        Ok(Checkpoint::new(g.applied, prefixes, changes, roots, bytes)
            .with_floor(floor)
            .with_graph_version(v))
    }

    /// A checkpoint at the graph section's version 1 holds no floor: a document whose graph holds
    /// one (a tiered agent, or a returning agent's
    /// floor) under a header without `CHECKPOINT_FLOOR` is an engine bug, refused typed. A floor is
    /// only ever loaded from, or cut into, a store whose header carries the bit (a cut's header has
    /// it, and an adopt installs that header with the cut's graph).
    fn ckpt_holds_its_version(&self, v: GraphVersion) -> R<()> {
        let g = &self.store.graph;
        let floor = g.floor.len() > 0
            || g.agents
                .iter()
                .any(|(_, l)| l.pfx.as_deref().is_some_and(|p| p.is_floor()));
        if v == GraphVersion::V1 && floor {
            return Err(bug("a floor under a header without CHECKPOINT_FLOOR"));
        }
        Ok(())
    }

    /// The graph section's version of a checkpoint sealed over [`Doc::ckpt_header`]`(cut)` (THE
    /// RULE): version 2 (a multi-writer document's per-agent form) or 4 (the single-replica
    /// tiered form, 0.0.2; tests only, 3 under the old split: [`sr_graph_version`]) only under a header carrying `CHECKPOINT_FLOOR` (every cut's; every store
    /// this build created), version 1 under one without it: a standalone checkpoint (`checkpoint`,
    /// `checkpoint_parts`) of an older store until its first cut (version 1, not `MPCE-E567`),
    /// which tiers no author ([`Doc::tiers`]). (Planted, tests only: version 2 whatever the header
    /// says; the writer's assert, `store::assert_graph_version_rule`, catches it.)
    fn ckpt_version(&self, cut: bool) -> GraphVersion {
        if false {
            return GraphVersion::V2;
        }
        if self.ckpt_header(cut).required & crate::codec::format::CHECKPOINT_FLOOR != 0 {
            // single-replica mode writes its tiered form under tag 0x04 (version 4), a
            // multi-writer document the per-agent form under 0x02 (tests only:
            // [`SR_LEAVES_DEFAULT`] plants the writer that leaves version 2, the default, in
            // single-replica mode; its row catches it)
            if self.config.single_replica && !sr_leaves_default() {
                sr_graph_version()
            } else {
                GraphVersion::V2
            }
        } else {
            GraphVersion::V1
        }
    }

    /// THE ONE DECISION whether a checkpoint's record 1 is written with room for every later purge
    /// (`store::purge_room`): where it becomes record 1 of a store that keeps a history archive.
    /// - A cut's (`cut`): on such a store, and at the cut that starts the archive
    ///   ([`Config::with_history_archive`]).
    /// - Any other (`checkpoint`, `checkpoint_parts`): on such a store, and only while it is that
    ///   store's own record 1 ([`Store::ckpt_is_own_record1`]: right after a cut, nothing written
    ///   past it). In every other state it is sealed over a header no store gets
    ///   (`checkpoint_header` is `MPCE-E1049`), so no archiving store opens with it and it isn't
    ///   asked.
    #[cfg(feature = "unstable-history-archive")]
    fn needs_purge_room(&self, cut: bool) -> bool {
        if cut {
            return self.keeps_archive() || self.config.history_archive;
        }
        self.keeps_archive() && self.store.ckpt_is_own_record1()
    }

    /// The streamed writer's refusal `e` for the checkpoint of `w` (this document or its working
    /// copy): `MPCE-E1010` for `record_bytes` names the size with the room for purges, where the
    /// store needs it ([`Doc::needs_purge_room`]). Any other, and every one elsewhere, as it was.
    fn with_purge_room(
        &self,
        e: Refusal,
        w: &Doc,
        owed: &SettledDigests,
        v: GraphVersion,
        cut: bool,
    ) -> Refusal {
        #[cfg(feature = "unstable-history-archive")]
        if self.needs_purge_room(cut) {
            let feed = BodyFeed::new(w, owed, v);
            return store::purge_room::sized_feed(
                e,
                self.store.epoch(),
                &feed,
                &self.config.limits,
            );
        }
        let _ = (w, owed, v, cut);
        e
    }

    /// An archiving cut's `MPCE-E1010`, naming the checkpoint `archived` holds when that one needs
    /// more: a host that raises the limit to the size named isn't refused again for the other.
    #[cfg(feature = "unstable-history-archive")]
    fn archived_too(&self, e: Refusal, archived: Option<&crate::archive::SealedCut>) -> Refusal {
        let old = archived.and_then(crate::archive::SealedCut::checkpoint_ceiling);
        store::purge_room::at_least(e, old, &self.config.limits)
    }

    /// `cut` takes the pieces it archives, the one way an archiving cut gets them (`cut` and the
    /// Swap's build): its new record 1 and the checkpoint the pieces hold must each have room for
    /// every later purge, else `MPCE-E1010` with nothing written and this store as it was (one that
    /// keeps no archive yet still keeps none).
    #[cfg(feature = "unstable-history-archive")]
    fn keep_archived(&self, cut: &mut Cut, archived: Option<crate::archive::SealedCut>) -> R<()> {
        if let Some(a) = &archived {
            let record1 = cut.records.get(1).ok_or(Refusal::Invariant {
                name: "a cut has a checkpoint",
            })?;
            cut.ckpt_ceiling = Some(store::purge_room::of_cut(
                record1.as_bytes(),
                a.checkpoint_ceiling(),
                &self.config.limits,
            )?);
        }
        // single-replica mode cuts with every change in S, so its checkpoint lists none
        let part = part_bytes(&self.config.limits) as u64;
        cut.ckpt_grown = self.store.grown_at_cut(self.config.single_replica, part);
        cut.archive_segment = archived;
        Ok(())
    }

    /// A cut's record 1 and its parts, sealed, with what its index needs of them and the digests it
    /// owed: the one source of `Engine::cut`'s checkpoint bytes.
    fn cut_checkpoint(
        &self,
        records: &dyn RecordSource,
    ) -> R<(store::CutText, Vec<Canonical>, SettledDigests)> {
        if self.structs.is_empty() {
            // a text-only document: the streamed writer, no body built (the streaming cut)
            let v = self.ckpt_version(true);
            let (open, text, owed) = self.checkpoint_streamed(records, false, v, true)?;
            Ok((text, self.seal_open(vec![open], true)?, owed))
        } else {
            let (c, owed) = self.checkpoint_body_at(records, false, self.ckpt_version(true))?;
            let (c, roots) = self.with_sections(c)?;
            // what the index needs of the text part, so the body isn't held a second time
            let text = store::CutText {
                at: c.at,
                root_names: c.roots.iter().map(|r| r.name.clone()).collect(),
                changes: c.changes.len() as u64,
                doc_bytes: c.doc_bytes,
            };
            Ok((text, self.checkpoint_records_with(c, roots, true)?, owed))
        }
    }

    /// Record 1 of a text-only document's checkpoint (no structured roots), by the STREAMED writer
    /// and its verify (the streaming cut): the owed
    /// digests read from `records` as [`Doc::checkpoint_body`] reads them, single-replica mode's
    /// working-copy compaction the same, then [`Doc::stream_open`] on the document the body would have
    /// come from. The open record, what the cut's index needs, and the owed digests.
    fn checkpoint_streamed(
        &self,
        records: &dyn RecordSource,
        exact: bool,
        v: GraphVersion,
        cut: bool,
    ) -> R<(Canonical, store::CutText, SettledDigests)> {
        let (owed, read) = self.store.all_owed(records, exact)?;
        let g = &self.store.graph;
        if read > 0 {
            g.deferred_units
                .add(crate::graph::work::units(read, 0, g.charge_m()));
        }
        let (open, text) = match self.sr_compacted(records, &owed, None)? {
            Some((w, units)) => {
                g.ckpt_compaction.add(units);
                w.stream_open(&owed, v, None)
                    .map_err(|e| self.with_purge_room(e, &w, &owed, v, cut))?
            }
            None => self
                .stream_open(&owed, v, None)
                .map_err(|e| self.with_purge_room(e, self, &owed, v, cut))?,
        };
        Ok((open, text, owed))
    }

    /// This document's record 1, streamed from its graph and text roots (each owed digest from
    /// `owed`) and verified by the full decoder's own walk: a decode refusal is the struct writer's
    /// decode-back's, typed as it types them (`MPCE-E1010` with the written bytes and the largest
    /// piece; the rest as `Refusal::Decode`); a count pass the write pass doesn't land on is an
    /// invariant. Test builds hold every call to the struct writer: the same bytes, or the same
    /// refusal ([`STREAM_CHECKS`]).
    fn stream_open(
        &self,
        owed: &SettledDigests,
        v: GraphVersion,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<(Canonical, store::CutText)> {
        self.stream_open_verified(owed, v, cancel)
    }

    /// [`Doc::stream_open`]'s record, streamed and verified by the full decoder's own walk.
    fn stream_open_verified(
        &self,
        owed: &SettledDigests,
        v: GraphVersion,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<(Canonical, store::CutText)> {
        use crate::codec::engine_internal::ckpt_write::{checked, record, StreamError};
        self.ckpt_holds_its_version(v)?;
        let l = self.config.limits;
        let part = part_bytes(&l);
        let lp = ckpt_write_limits(&l, part);
        let epoch = self.store.epoch();
        let feed = BodyFeed::new(self, owed, v).cancelled_by(cancel);
        let streamed = record(&feed, epoch).map_err(|e| match e {
            StreamError::Feed(r) => r,
            StreamError::SizePass { .. } => bug("the streamed checkpoint's size pass"),
        });
        streamed.and_then(|(bytes, plan)| {
            let n = bytes.len();
            let text = store::CutText {
                at: self.store.graph.applied,
                root_names: feed.root_names()?,
                changes: plan.changes(),
                doc_bytes: plan.doc_bytes,
            };
            let open = checked(bytes, &lp, epoch, plan.digest)
                .map_err(|e| checkpoint_over_limit(e, n, plan.largest_piece, &l))?;
            Ok((open, text))
        })
    }

    /// Record 1 and its parts sealed under this store's key (`MPCE-E566` with no store secret),
    /// in a stamped-log store over its link in the chain of the store the records open: the cut's
    /// header is its record 0.
    fn seal_open(&self, open: Vec<Canonical>, cut: bool) -> R<Vec<Canonical>> {
        let l = self.config.limits;
        let header = encode::record(
            &Record::new(
                self.store.epoch(),
                RecordBody::Header(self.ckpt_header(cut)),
            ),
            &l,
        )
        .map_err(Refusal::Decode)?;
        #[cfg(debug_assertions)]
        for o in &open {
            store::assert_graph_version_rule(self.ckpt_header(cut).required, o.as_bytes());
        }
        self.store.seal_records(open, header.as_bytes())
    }

    /// The structured roots' checkpoint sections, every list and map root in name order,
    /// or none when every one is empty (a text checkpoint keeps its bytes). `E192` while
    /// structured checkpoints are off ([`structured_checkpoints`]).
    fn struct_sections(&self) -> R<Vec<crate::codec::engine_internal::ckpt::RootSection>> {
        if self.structs.is_empty() {
            return Ok(Vec::new());
        }
        if !structured_checkpoints() {
            return self.no_structured_state().map(|_| Vec::new());
        }
        sections_of(&self.structs, &self.texts)
    }

    /// A cut's header: this store's, with the required bit exactly when the cut holds list or map
    /// sections, and always `CHECKPOINT_FLOOR` (its checkpoint is the graph
    /// section's version 2, which a reader of version 1 alone refuses at record 0, `MPCE-E560`).
    fn cut_header(&self) -> StoreHeader {
        self.ckpt_header(true)
    }

    /// The header a checkpoint's records are sealed over (their MAC covers its link): a cut's
    /// ([`Doc::cut_header`], `cut`: with `CHECKPOINT_FLOOR`), or for `checkpoint` and
    /// `checkpoint_parts` the store's own header, the one
    /// [`Engine::checkpoint_header`] writes: for a store this build created it has the bit
    /// already, so `checkpoint_parts` is the cut without its header; an older store's lacks it
    /// until its first cut (a version 1 reader then refuses record 1 at its section tag). Either
    /// carries the cut generation's tag (END THE REUSE), except uncut in the exempt state
    /// ([`Store::ckpt_is_own_record1`]), where it is this store's record 0 as it is.
    fn ckpt_header(&self, cut: bool) -> StoreHeader {
        // a checkpoint with structured sections carries required bit 5 (a store this build
        // created has it from creation); bit 0 is never written
        let bit = crate::codec::engine_internal::STRUCTURED_ROOTS;
        let h = self.store.header().clone();
        let required = if self.structs.is_empty() {
            h.required
        } else {
            h.required | bit
        };
        // every cut's checkpoint is the graph section's version 2
        let floor = if cut {
            crate::codec::format::CHECKPOINT_FLOOR
        } else {
            0
        };
        let h = h.with_required(required | floor);
        // the history archive: a cut's new record 0 names the archive with what the cut drops in
        // it (required bit 6 and tag 2, together from the store's first archive record on); an
        // uncut checkpoint names what this store's own record 0 does
        #[cfg(feature = "unstable-history-archive")]
        let h = match *self
            .store
            .cut_anchor
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(a) if cut => crate::archive::naming(h, &a),
            _ => h,
        };
        if !cut && self.store.ckpt_is_own_record1() {
            return h;
        }
        // END THE REUSE: the cut generation's tag over this
        // store's record 0 and the checkpoint's position, cut or not, so no record this store
        // sealed verifies in the store the checkpoint opens
        self.store.with_gen_tag(h, self.store.graph.applied.get())
    }

    /// The checkpoint's records (record 1, then its parts): a text-only document's records come
    /// from the streamed writer, otherwise from [`Doc::checkpoint_records_with`], cut greedily at the
    /// configured part size, within [`min_part_bytes`] and `record_bytes`.
    fn checkpoint_records(&self, records: &dyn RecordSource, cut: bool) -> R<Vec<Canonical>> {
        // a text-only document: the streamed writer (the streaming cut); structured roots take
        // the struct writer whole (its scope)
        let v = self.ckpt_version(cut);
        let recs = if self.structs.is_empty() {
            let (open, _, _) = self.checkpoint_streamed(records, true, v, cut)?;
            self.seal_open(vec![open], cut)?
        } else {
            let (text, roots) = self.with_sections(self.checkpoint_body_at(records, true, v)?.0)?;
            self.checkpoint_records_with(text, roots, cut)?
        };
        // a store that keeps an archive opens on it only with its room for purges (MPCE-E1010)
        #[cfg(feature = "unstable-history-archive")]
        self.record1_has_room(&recs, cut)?;
        Ok(recs)
    }

    /// Record 1, the first of a checkpoint's records `recs`, has room for every later purge where
    /// the store they open needs it ([`Doc::needs_purge_room`]): `MPCE-E1010` otherwise.
    #[cfg(feature = "unstable-history-archive")]
    fn record1_has_room(&self, recs: &[Canonical], cut: bool) -> R<()> {
        if self.needs_purge_room(cut) {
            for r in recs.iter().take(1) {
                store::purge_room::has_room(r.as_bytes(), &self.config.limits)?;
            }
        }
        Ok(())
    }

    /// `e` with its remedy when it is a purge's `MPCE-E980` bound `checkpoint` (nothing taken): the
    /// remedy [`Doc::checkpoint_remedy`] gives for `targets`. Any other refusal as it was.
    fn with_remedy(
        &self,
        e: Refusal,
        records: &dyn RecordSource,
        targets: &store::purge::Targets,
    ) -> Refusal {
        match e {
            Refusal::ChangeTooLarge {
                bound: "checkpoint",
                over,
                ..
            } => Refusal::ChangeTooLarge {
                bound: "checkpoint",
                over,
                remedy: self.checkpoint_remedy(records, targets),
            },
            e => e,
        }
    }

    /// The remedy for an erasure of `targets` refused `MPCE-E980` bound `checkpoint`, nothing
    /// taken: the one function `Engine::purge` and `Engine::rewrite_after` ask.
    /// [`Remedy::CutFirst`] where record 1 as a cut writes it now, with the erasure applied, is
    /// within `record_bytes` ([`store::purge::cut_makes_room`]); [`Remedy::NeedsNewerFormat`]
    /// where it isn't. [`Remedy::NotKnownHere`] where that isn't computed, since its premise, a cut
    /// adopted before the erasure, isn't there: a purge's rewrite is pending (`rewrite_after`'s
    /// case, always: the purge was applied, its erasure of the earlier records is owed, and
    /// `adopt_cut` refuses `MPCE-E568` until that rewrite finishes; `purge`'s when an earlier
    /// rewrite is still owed), the cut itself refuses, or its record 1 doesn't read back.
    ///
    /// [`Remedy::CutFirst`]: crate::refusal::Remedy::CutFirst
    /// [`Remedy::NeedsNewerFormat`]: crate::refusal::Remedy::NeedsNewerFormat
    /// [`Remedy::NotKnownHere`]: crate::refusal::Remedy::NotKnownHere
    fn checkpoint_remedy(
        &self,
        records: &dyn RecordSource,
        targets: &store::purge::Targets,
    ) -> crate::refusal::Remedy {
        use crate::refusal::Remedy;
        if !self.store.pending().is_empty() {
            return Remedy::NotKnownHere;
        }
        let Some(r1) = self.cut_record1(records) else {
            return Remedy::NotKnownHere;
        };
        match store::purge::cut_makes_room(r1.as_bytes(), targets, &self.config.limits) {
            Some(true) => Remedy::CutFirst,
            Some(false) => Remedy::NeedsNewerFormat,
            None => Remedy::NotKnownHere,
        }
    }

    /// Record 1 as [`Doc::cut`] writes it now, by its writers (the streamed one for a text-only
    /// document), sealed, nothing written or changed; `None` where they refuse.
    fn cut_record1(&self, records: &dyn RecordSource) -> Option<Canonical> {
        let v = self.ckpt_version(true);
        let sealed = if self.structs.is_empty() {
            let (open, _, _) = self.checkpoint_streamed(records, false, v, true).ok()?;
            self.seal_open(vec![open], true).ok()?
        } else {
            let (c, _) = self.checkpoint_body_at(records, false, v).ok()?;
            let (c, roots) = self.with_sections(c).ok()?;
            self.checkpoint_records_with(c, roots, true).ok()?
        };
        #[cfg(feature = "unstable-history-archive")]
        self.record1_has_room(&sealed, true).ok()?;
        sealed.into_iter().next()
    }

    fn with_sections(
        &self,
        mut text: Checkpoint,
    ) -> R<(
        Checkpoint,
        Vec<crate::codec::engine_internal::ckpt::RootSection>,
    )> {
        let roots = self.struct_sections()?;
        text.doc_bytes = crate::doc_bytes::text_checkpoint_bytes(&text)
            .saturating_add(crate::doc_bytes::sections_bytes(&roots));
        Ok((text, roots))
    }

    /// Record 1 and its parts for text part `text` (its `doc_bytes` set) and sections `roots`.
    fn checkpoint_records_with(
        &self,
        text: Checkpoint,
        roots: Vec<crate::codec::engine_internal::ckpt::RootSection>,
        cut: bool,
    ) -> R<Vec<Canonical>> {
        let l = self.config.limits;
        let part = part_bytes(&l);
        // what purges can make of its text roots, for the size a refusal names (the body is moved)
        #[cfg(feature = "unstable-history-archive")]
        let may_hold = self
            .needs_purge_room(cut)
            .then(|| store::purge_room::may_hold(&text));
        // over a limit in force, typed
        let piece = largest_piece(&text);
        let lp = ckpt_write_limits(&l, part);
        let epoch = self.store.epoch();
        use crate::codec::engine_internal::ckpt::checkpoint_records_sized;
        let open = checkpoint_records_sized(text, roots, epoch, &lp, self.ckpt_version(cut));
        let open = open.map_err(|(e, bytes)| checkpoint_over_limit(e, bytes, piece, &l));
        #[cfg(feature = "unstable-history-archive")]
        let open = open.map_err(|e| store::purge_room::sized(e, epoch, may_hold, &l));
        // sealed, one MAC per record, under this store's key
        self.seal_open(open?, cut)
    }

    /// The structured roots a checkpoint's records describe (record 1 `first` with its epoch,
    /// then its parts with their byte lengths and epochs), and its text part:
    /// the framing checked, never recomputed ([`check_framing`]); every section imported
    /// and checked against the graph; the imported state, written back, must be the joined
    /// sections exactly.
    fn structs_from_checkpoint(
        &self,
        first: RecordBody,
        epoch: crate::codec::id::Epoch,
        parts: Vec<(RecordBody, usize, crate::codec::id::Epoch)>,
    ) -> R<(Checkpoint, Structs)> {
        let bad = || Refusal::LoadCheck {
            record: RecordIndex(1),
        };
        let (text, sections) = check_framing(first, epoch, parts, &self.config.limits)?;
        if !sections.is_empty() && !structured_checkpoints() {
            return Err(bad());
        }
        let g = &self.store.graph;
        let mut structs = Structs::new(&self.texts.kinds);
        for sec in &sections {
            let i = self.texts.index(&sec.name).ok_or_else(bad)?;
            let r = match (&sec.body, self.texts.kinds.get(i)) {
                (
                    crate::codec::engine_internal::ckpt::SectionBody::List(l),
                    Some(RootKind::MovableList),
                ) => {
                    let root = crate::lists::ListRoot::import(l, g)?;
                    crate::lists::SRoot::List(Arc::new(root))
                }
                (crate::codec::engine_internal::ckpt::SectionBody::Map(m), Some(RootKind::Map)) => {
                    crate::lists::SRoot::Map(Arc::new(crate::lists::MapRoot::import(m, g)?))
                }
                // each root kind's section imports here, one arm per kind: the load and every
                // history base (`Doc::base_checkpoint`) share this import. A section of another
                // kind than its root's: E192 at the section, E563 here
                _ => return Err(bad()),
            };
            structs.roots.insert(i, r);
        }
        // written back, it must be the checkpoint's sections exactly: every root
        // there, none twice, in the canonical form this engine writes (none when all are empty)
        let back = if structs.is_empty() {
            Vec::new()
        } else {
            sections_of(&structs, &self.texts)?
        };
        if back != sections {
            return Err(bad());
        }
        Ok((text, structs))
    }

    /// `fork` at an older version of a document whose structured roots hold anything is still
    /// `MPCE-E192` (its closure replay of structured state isn't built), never a fork that
    /// loses them; checkpoints have their own switch ([`structured_checkpoints`]).
    fn no_structured_state(&self) -> R<()> {
        if self.structs.is_empty() {
            return Ok(());
        }
        let i = self.structs.roots.keys().next().copied().unwrap_or(0);
        Err(Refusal::WrongKind {
            root: self.texts.name(i)?.to_owned(),
        })
    }
}

/// The structured roots' sections, every list and map root in name order.
fn sections_of(
    structs: &Structs,
    texts: &Texts,
) -> R<Vec<crate::codec::engine_internal::ckpt::RootSection>> {
    let mut out = Vec::with_capacity(structs.roots.len());
    for (i, r) in &structs.roots {
        let body = match r {
            crate::lists::SRoot::List(l) => {
                crate::codec::engine_internal::ckpt::SectionBody::List(l.export()?)
            }
            crate::lists::SRoot::Map(m) => {
                crate::codec::engine_internal::ckpt::SectionBody::Map(m.export()?)
            }
        };
        out.push(crate::codec::engine_internal::ckpt::RootSection::new(
            texts.name(*i)?.to_owned(),
            body,
        ));
    }
    Ok(out)
}

/// Whether checkpoints carry list and map roots: on; `E192` is lifted for lists and maps. Other
/// root kinds keep `E192`: this build reads list and map sections only, and knows no required
/// feature bit for another kind.
pub(crate) fn structured_checkpoints() -> bool {
    true
}

pub(crate) fn min_part_bytes() -> usize {
    1 << 20
}

/// The part size a checkpoint is cut at under `limits`: `checkpoint_part_bytes`, at least
/// [`min_part_bytes`], at most `record_bytes`.
pub(crate) fn part_bytes(limits: &Limits) -> usize {
    let part = limits.checkpoint_part_bytes.max(min_part_bytes());
    part.min(limits.record_bytes)
}

/// A checkpoint's division into records is framing, checked and never
/// recomputed. Every failure is `E563` at record 1:
/// - section `0x04`'s part count and starts match the parts exactly (`join_cut`: the number,
///   the order, strictly increasing starts each where its part really begins, no empty piece);
/// - the stored part size is within [[`min_part_bytes`], `record_bytes`], and every part
///   after record 1 is at most it (record 1 holds the text part, which a purge rewrites);
/// - every part was written in record 1's epoch.
///
/// Returns the text part and the joined sections; the caller checks they re-encode from the
/// state they build.
fn check_framing(
    first: RecordBody,
    epoch: crate::codec::id::Epoch,
    parts: Vec<(RecordBody, usize, crate::codec::id::Epoch)>,
    limits: &crate::codec::Limits,
) -> R<(
    Checkpoint,
    Vec<crate::codec::engine_internal::ckpt::RootSection>,
)> {
    let bad = || Refusal::LoadCheck {
        record: RecordIndex(1),
    };
    if let RecordBody::StructuredCheckpoint(c) = &first {
        if let Some(p) = &c.parts {
            let pb = usize::try_from(p.part_bytes).map_err(|_| bad())?;
            if pb < min_part_bytes() || pb > limits.record_bytes {
                return Err(bad());
            }
            if parts.iter().any(|(_, n, e)| *n > pb || *e != epoch) {
                return Err(bad());
            }
        }
    }
    let mut ps = Vec::with_capacity(parts.len());
    for (b, _, _) in parts {
        match b {
            RecordBody::CheckpointPart(p) => ps.push(p),
            _ => return Err(bad()),
        }
    }
    let (text, sections, _layout) =
        crate::codec::engine_internal::ckpt::join_cut(first, ps).ok_or_else(bad)?;
    Ok((text, sections))
}

fn same_bytes(rec: &Record, entry: &[u8]) -> bool {
    crate::codec::engine_internal::ckpt::same_record_bytes(rec, entry)
}

/// An order of a root's checkpoint runs in which each comes after the runs holding the
/// elements it names (its parent, or for an implicit run the element before it, and its right
/// origin): Kahn's algorithm, smallest first ID first. `None` on a cycle (a broken checkpoint).
/// A name outside the root is left to the integration's own check.
fn tree_order(runs: &[&CheckpointRun]) -> Option<Vec<usize>> {
    let by_first: BTreeMap<RawId, (u64, usize)> = runs
        .iter()
        .enumerate()
        .map(|(i, r)| (raw(r.start), (r.len, i)))
        .collect();
    let holder = |e: RawId| -> Option<usize> {
        let (k, (len, i)) = by_first.range(..=e).next_back()?;
        (k.agent == e.agent && e.seq < k.seq.saturating_add(*len)).then_some(*i)
    };
    let mut deps: Vec<Vec<usize>> = vec![Vec::new(); runs.len()];
    let mut left: Vec<usize> = vec![0; runs.len()];
    for (i, r) in runs.iter().enumerate() {
        let first = raw(r.start);
        let mut names: Vec<RawId> = Vec::new();
        match r.place {
            Some(p) => names.extend(p.parent.map(raw)),
            None => names.extend(first.seq.checked_sub(1).map(|s| RawId::new(first.agent, s))),
        }
        if let RightOrigin::Elem(e) = r.right {
            names.push(raw(e));
        }
        let mut ds: Vec<usize> = names
            .into_iter()
            .filter_map(&holder)
            .filter(|&j| j != i)
            .collect();
        ds.sort_unstable();
        ds.dedup();
        *left.get_mut(i)? = ds.len();
        for j in ds {
            deps.get_mut(j)?.push(i);
        }
    }
    let key = |i: usize| {
        runs.get(i)
            .map(|r| (r.start.agent.get(), r.start.seq.get(), i))
    };
    let mut ready: BTreeSet<(u64, u64, usize)> = (0..runs.len())
        .filter(|&i| left.get(i) == Some(&0))
        .filter_map(key)
        .collect();
    let mut out = Vec::with_capacity(runs.len());
    while let Some((_, _, i)) = ready.pop_first() {
        out.push(i);
        for &k in deps.get(i)? {
            let n = left.get_mut(k)?;
            *n -= 1;
            if *n == 0 {
                ready.insert(key(k)?);
            }
        }
    }
    (out.len() == runs.len()).then_some(out)
}

/// The limits a checkpoint writer checks its record under: the stored part size `part`, and the
/// record measured against `record_bytes`, never `frame_bytes`: records, not frames.
/// Under a test-only plant (never shipped)
/// the record is measured against `frame_bytes` instead, the look-alike bug, and
/// `parts_tests::record_bytes_bounds_records_not_frames` reads red at its checkpoint line.
pub(crate) fn ckpt_write_limits(l: &Limits, part: usize) -> Limits {
    let record = if false { l.frame_bytes } else { l.record_bytes };
    l.with_checkpoint_part_bytes(part).with_record_bytes(record)
}

/// A root's list as a checkpoint's runs.
/// `MPCE-E1010`: a checkpoint writer's refusal, typed when it is over a
/// limit in force: one run's text over `string_bytes_per_op` (`piece`, the largest live run's UTF-8
/// bytes), or the record over `record_bytes` (`bytes`, as written). Any other is the decode refusal
/// as it is.
pub(crate) fn checkpoint_over_limit(
    e: crate::codec::DecodeRefusal,
    bytes: usize,
    piece: usize,
    l: &Limits,
) -> Refusal {
    use crate::refusal::CheckpointLimit;
    let (spo, rb) = (l.string_bytes_per_op, l.record_bytes);
    let cause = match e {
        crate::codec::DecodeRefusal::CountOverBound {
            bound: "string_bytes_per_op",
        } if piece > spo => CheckpointLimit::PieceBytes {
            bytes: piece as u64,
            limit: spo as u64,
        },
        crate::codec::DecodeRefusal::FrameTooLarge if bytes > rb => CheckpointLimit::RecordBytes {
            bytes: bytes as u64,
            limit: rb as u64,
        },
        e => return Refusal::Decode(e),
    };
    Refusal::CheckpointOverLimit { cause }
}

/// The largest live run's text of checkpoint `c`, in UTF-8 bytes.
pub(crate) fn largest_piece(c: &Checkpoint) -> usize {
    let runs = c.roots.iter().flat_map(|r| &r.runs);
    let texts = runs.filter_map(|r| r.text.as_ref());
    texts.map(String::len).max().unwrap_or(0)
}

fn export_root(rt: &RootText) -> R<Vec<CheckpointRun>> {
    export_root_c(rt, None, &mut 0)
}

/// [`export_root`] with the Swap's cancel polled every [`crate::history::CANCEL_POLL_STRIDE`]
/// runs exported (`ticks` the walk's count across the roots; `CancelWalk::Encode`, `MPCE-E1082`).
fn export_root_c(
    rt: &RootText,
    cancel: Option<&crate::history::CutCancel>,
    ticks: &mut u64,
) -> R<Vec<CheckpointRun>> {
    let mut runs = Vec::with_capacity(usize::try_from(rt.runs()).map_err(|_| bug("run count"))?);
    rt.export_each(|r| {
        crate::history::stride_tick(cancel, ticks, crate::history::CancelWalk::Encode)?;
        runs.push(export_run(r)?);
        Ok(())
    })?;
    Ok(runs)
}

pub(crate) struct BodyFeed<'a> {
    doc: &'a Doc,
    owed: &'a SettledDigests,
    /// The graph section's version it writes (THE RULE: [`Doc::ckpt_version`]).
    v: GraphVersion,
    /// The text roots' indexes, in name order (the struct body's `roots`).
    roots: Vec<usize>,
    /// The Swap's cancel (its build's encoding only), polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] runs fed (`CancelWalk::Encode`, `MPCE-E1082`).
    cancel: Option<&'a crate::history::CutCancel>,
    /// The runs fed so far, every pass (the stride poll's count).
    ticks: std::cell::Cell<u64>,
}

impl<'a> BodyFeed<'a> {
    pub(crate) fn new(doc: &'a Doc, owed: &'a SettledDigests, v: GraphVersion) -> BodyFeed<'a> {
        let roots = (0..doc.texts.roots.len())
            .filter(|&i| doc.texts.is_text(i))
            .collect();
        BodyFeed {
            doc,
            owed,
            v,
            roots,
            cancel: None,
            ticks: std::cell::Cell::new(0),
        }
    }

    /// The feed with the Swap's cancel polled in its runs (`None`: never polled).
    fn cancelled_by(mut self, cancel: Option<&'a crate::history::CutCancel>) -> BodyFeed<'a> {
        self.cancel = cancel;
        self
    }

    /// The text roots' names, in the record's order (what a cut's index needs: `store::CutText`).
    fn root_names(&self) -> R<Vec<String>> {
        self.roots
            .iter()
            .map(|&k| self.doc.texts.name(k).map(str::to_owned))
            .collect()
    }
}

impl crate::codec::engine_internal::ckpt_write::CkptFeed for BodyFeed<'_> {
    type Error = Refusal;

    fn at(&self) -> ApplyPos {
        self.doc.store.graph.applied
    }

    fn prefixes(&self, each: &mut dyn FnMut(&CheckpointPrefix)) -> R<()> {
        self.doc.ckpt_prefixes(self.v, &mut |p| each(&p))
    }

    fn floor_changes(&self) -> u64 {
        self.doc.ckpt_floor_changes(self.v)
    }

    fn floor(&self, each: &mut dyn FnMut(&CheckpointFloorEntry)) -> R<()> {
        self.doc.ckpt_floor(self.v, &mut |f| each(&f))
    }

    fn graph_version(&self) -> GraphVersion {
        self.v
    }

    fn changes(&self, each: &mut dyn FnMut(&CheckpointChange)) -> R<()> {
        self.doc.ckpt_changes(self.owed, &mut |c| each(&c))
    }

    fn roots(&self) -> usize {
        self.roots.len()
    }

    fn root_name(&self, i: usize) -> R<&str> {
        self.doc
            .texts
            .name(*self.roots.get(i).ok_or(bug("a feed's root"))?)
    }

    fn runs(&self, i: usize, each: &mut dyn FnMut(&CheckpointRun)) -> R<()> {
        let k = *self.roots.get(i).ok_or(bug("a feed's root"))?;
        let rt = self.doc.texts.roots.get(k).ok_or(bug("a feed's root"))?;
        let mut ticks = self.ticks.get();
        let fed = rt.export_each(|r| {
            crate::history::stride_tick(
                self.cancel,
                &mut ticks,
                crate::history::CancelWalk::Encode,
            )?;
            each(&export_run(r)?);
            Ok(())
        });
        self.ticks.set(ticks);
        fed
    }
}

/// One run as a checkpoint holds it.
fn export_run(r: crate::rope::ExportRun) -> R<CheckpointRun> {
    Ok(CheckpointRun::new(
        eid(r.first)?,
        r.len,
        export_place(r.place)?,
        export_right(r.ro)?,
        export_prov(r.prov, r.col)?,
        r.text,
        r.col & COL != 0,
        r.col & COL_LEFT != 0,
        r.col & COL_RIGHT != 0,
    ))
}

/// A run's explicit placement as a checkpoint holds it.
fn export_place(p: Option<crate::rope::Place>) -> R<Option<Placement>> {
    match p {
        Some(p) => Ok(Some(Placement {
            parent: p.parent.map(eid).transpose()?,
            side: if p.side == Side::Left {
                CSide::Left
            } else {
                CSide::Right
            },
        })),
        None => Ok(None),
    }
}

/// A run's right origin as a checkpoint holds it.
fn export_right(ro: Option<RawId>) -> R<RightOrigin> {
    match ro {
        Some(e) => Ok(RightOrigin::Elem(eid(e)?)),
        None => Ok(RightOrigin::End),
    }
}

/// A run's provenance root (`col`: its flags) as a checkpoint holds it.
fn export_prov(prov: Option<RawId>, col: u8) -> R<Option<EventId>> {
    let _ = col;
    prov.map(eid).transpose()
}

/// The checkpoint run [`writes_back_with`] is matching: the run, its length and flags so far, the
/// bytes of its text matched so far.
type WbUnderWay<'r> = (RunView<'r>, u64, u8, usize);

/// A resident run of a streaming build: its place in the list, the run, and the collapsed run
/// before it in the list (its index and last element).
type Resident = (usize, CheckpointRun, Option<(usize, RawId)>);

/// Whether root `rt`, rebuilt by a load, writes back exactly as `runs`, the checkpoint's list:
/// the runs [`RootText::export_each`] would write, compared as
/// [`RootText::export_scan`] walks the stored runs, with nothing built. A stored run starting a
/// checkpoint run is held to the next of `runs` on every field `export_run` writes from its first
/// piece (start, placement, right origin, provenance, collapsed and left bits, liveness); its text,
/// and each joined run's, to that run's text from where the last piece ended; at the run's end,
/// the length and the right bit of the run so far and the whole text consumed; and at the end, the
/// count. `Err` only where `export_run` would refuse a field.
fn writes_back(rt: &RootText, runs: &[CheckpointRun]) -> R<bool> {
    let mut it = runs.iter().map(view_of);
    writes_back_with(rt, || Ok(it.next()))
}

/// A checkpoint run viewed as the streaming reader gives one.
fn view_of(x: &CheckpointRun) -> RunView<'_> {
    RunView {
        start: x.start,
        len: x.len,
        place: x.place,
        right: x.right,
        prov: x.prov,
        text: x.text.as_deref(),
        collapsed: x.collapsed,
        left_child: x.left_child,
        right_child: x.right_child,
    }
}

fn writes_back_with<'r>(
    rt: &RootText,
    mut pull: impl FnMut() -> R<Option<RunView<'r>>>,
) -> R<bool> {
    // the run being matched, its length and flags so far, the bytes of its text matched so far
    let mut cur: Option<WbUnderWay<'r>> = None;
    let ends = |c: &Option<WbUnderWay<'r>>| -> bool {
        c.as_ref().is_none_or(|(x, len, col, off)| {
            x.len == *len
                && x.right_child == (col & COL_RIGHT != 0)
                && x.text.map_or(0, str::len) == *off
        })
    };
    let mut ok = true;
    rt.export_scan(|s| {
        if !ok {
            return Ok(());
        }
        let mut joined = false;
        if s.joins {
            if let Some((_, len, col, _)) = cur.as_mut() {
                *len += s.len;
                if s.col & COL != 0 {
                    *col = COL | (*col & COL_LEFT) | (s.col & COL_RIGHT);
                }
                joined = true;
            }
        }
        if !joined {
            if !ends(&cur) {
                ok = false;
                return Ok(());
            }
            let Some(x) = pull()? else {
                ok = false;
                return Ok(());
            };
            let (start, place, right, prov) = (
                eid(s.first)?,
                export_place(s.place)?,
                export_right(s.ro)?,
                export_prov(s.prov, s.col)?,
            );
            let left = s.col & COL_LEFT != 0;
            if x.start != start
                || x.place != place
                || x.right != right
                || x.prov != prov
                || x.collapsed != (s.col & COL != 0)
                || x.left_child != left
                || x.text.is_some() != s.text.is_some()
            {
                ok = false;
                return Ok(());
            }
            cur = Some((x, s.len, s.col, 0));
        }
        if let (Some(t), Some((x, _, _, off))) = (s.text, cur.as_mut()) {
            match x.text.and_then(|y| y.get(*off..)) {
                Some(rest) if rest.starts_with(t) => *off += t.len(),
                _ => ok = false,
            }
        }
        Ok(())
    })?;
    Ok(ok && ends(&cur) && pull()?.is_none())
}

/// Whether the debug builds' cross-check is skipped ([`set_o3_alone`]); never outside test builds.
fn o3_alone() -> bool {
    {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum O3Pass {
    /// J: no two consecutive runs of a root are ones the export would join (the runs are
    /// maximal), held in the build's own parse.
    Join,
    /// P: each resident run's first element follows, in the list, the last element of the run
    /// before it in the checkpoint.
    Pred,
    /// F: each resident run starts its own stored run, whose entry and liveness are the run's.
    Head,
}

/// Whether `pass` is skipped (test builds: a test-only bug; otherwise never).
fn o3_skipped(pass: O3Pass) -> bool {
    {
        let _ = pass;
        false
    }
}

/// No test-only bug is on outside a test build: the cross-check's message names none.
fn o3_plants_named() -> String {
    String::new()
}

/// Whether any test-only bug a load can meet is on (test builds: the in-stream passes', the bulk build's,
/// provenance's, the full write-back check's; otherwise never).
fn test_plant_on() -> bool {
    {
        false
    }
}

/// Whether the in-stream check decides this load (test builds with the full write-back check set as the
/// oracle: the full write-back check decides instead, alone).
fn o3_decides() -> bool {
    {
        true
    }
}

static WRITEBACK_SAMPLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WRITEBACK_DISAGREEMENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BUILD_CHECK_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The load checks' meter of this process ([`load_check_meter`]). Any
/// nonzero `writeback_disagreements` or `build_check_failures` is an engine bug: the load
/// refused (fail closed), and the host reports it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadCheckMeter {
    /// Streaming text loads that ran the full write-back check beside the in-stream one
    /// ([`crate::api::Config::writeback_sample`]). Release builds only: debug builds (debug
    /// assertions on) cross-check every load, which short-circuits the sample, so this stays at
    /// 0 there whatever the rate (a zero in a debug build does not mean sampling is off).
    pub writeback_samples: u64,
    /// Of those (and, in debug builds, of every streaming load's cross-check), the loads where
    /// the two disagreed (each refused `MPCE-E563`).
    pub writeback_disagreements: u64,
    /// Streaming text loads refused (`MPCE-E563`) because the bulk build's self-check found a
    /// collapsed run laid out unlike the checkpoint's run (an engine bug, never the data's).
    pub build_check_failures: u64,
}

/// The load checks' meter of this process (see [`LoadCheckMeter`]).
pub fn load_check_meter() -> LoadCheckMeter {
    use std::sync::atomic::Ordering::Relaxed;
    LoadCheckMeter {
        writeback_samples: WRITEBACK_SAMPLES.load(Relaxed),
        writeback_disagreements: WRITEBACK_DISAGREEMENTS.load(Relaxed),
        build_check_failures: BUILD_CHECK_FAILURES.load(Relaxed),
    }
}

/// Whether this streaming text load is one the sample runs the full write-back check on (`every`:
/// [`crate::api::Config::writeback_sample`], `0` off). The choice is keyed by the store, never by
/// the process: the nonce's first 8 bytes (little-endian) plus the
/// store's record count, mod `every`. So one store at one length is sampled on every load or on
/// none, and of one store's loads at `every` consecutive lengths exactly one is. The sample is a
/// check on the engine (the in-stream check against the old one), not a defence against a
/// hostile store.
fn writeback_sampled(every: u32, nonce: &[u8; 16], records: u64) -> bool {
    if every == 0 {
        return false;
    }
    let mut low = [0u8; 8];
    low.copy_from_slice(&nonce[..8]);
    let n = u64::from_le_bytes(low).wrapping_add(records);
    if n.is_multiple_of(u64::from(every)) {
        writeback_sample_counted();
        return true;
    }
    false
}

/// A sampled disagreement noted (fail closed follows).
fn writeback_disagreed() {
    WRITEBACK_DISAGREEMENTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A write-back sample counted (the process's meter; test builds, this thread's too).
fn writeback_sample_counted() {
    WRITEBACK_SAMPLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the forced disagreement is armed (test builds; otherwise never).
fn writeback_disagree_armed() -> bool {
    {
        false
    }
}

/// The forced disagreement taken, disarmed (one-shot): whether it was armed.
fn take_writeback_disagree() -> bool {
    {
        false
    }
}

/// With the forced disagreement armed, this load samples the full write-back check (counted as a sample, as
/// [`writeback_sampled`] counts one), whatever the rate: reached only when neither the debug
/// builds' cross-check nor the rate already runs it.
fn writeback_disagree_samples() -> bool {
    if writeback_disagree_armed() {
        writeback_sample_counted();
        return true;
    }
    false
}

/// A bulk build's self-check failure noted (the load refuses).
pub(crate) fn build_check_failed() {
    BUILD_CHECK_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The run before, as pass J holds it: what export's join rule reads of the run so far.
#[derive(Clone, Copy, Debug)]
struct JoinPrev {
    first: RawId,
    len: u64,
    prov: Option<RawId>,
    right: RightOrigin,
    collapsed: bool,
    right_child: bool,
    live: bool,
}

impl JoinPrev {
    fn of(run: &RunView<'_>) -> JoinPrev {
        JoinPrev {
            first: raw(run.start),
            len: run.len,
            prov: run.prov.map(raw),
            right: run.right,
            collapsed: run.collapsed,
            right_child: run.right_child,
            live: run.text.is_some(),
        }
    }

    /// Whether export would join run `y` to this one ([`RootText::export_scan`]'s rule on the
    /// checkpoint's fields): consecutive IDs, continuing provenance, the same liveness, and a
    /// collapsed run after a collapsed one ending in a right child below C, or a resident
    /// implicit continuation after a resident run with the same right origin.
    fn joins(&self, y: &RunView<'_>) -> bool {
        let first = raw(y.start);
        let ids_go_on = self.first.agent == first.agent
            && self.first.seq.checked_add(self.len) == Some(first.seq);
        let prov_goes_on = match (self.prov, y.prov.map(raw)) {
            (None, None) => true,
            (Some(x), Some(z)) => x.agent == z.agent && x.seq.checked_add(self.len) == Some(z.seq),
            _ => false,
        };
        let rule = if y.collapsed {
            self.collapsed && self.right_child
        } else {
            !self.collapsed && y.place.is_none() && y.right == self.right
        };
        ids_go_on && prov_goes_on && rule && self.live == y.text.is_some()
    }
}

/// The write-back check of one root: [`writes_back`], or in test builds with the oracle set, the
/// old way.
fn root_writes_back(rt: &RootText, runs: &[CheckpointRun]) -> R<bool> {
    writes_back(rt, runs)
}

/// Notes root `name`'s in-stream check verdict: the load's first failing pass kept; test builds recording
/// (the lemma's row) keep each root's.
fn note_o3_root(name: &str, fail: Option<O3Pass>, first: &mut Option<O3Pass>) {
    if first.is_none() {
        *first = fail;
    }
    let _ = name;
}

/// The in-stream check's passes P and F over a root's resident runs (ascending by list index, each with the
/// collapsed run before it), the root laid out: each one's first element follows the last
/// element of the run before it in the checkpoint (P), and starts its own stored run whose
/// entry and liveness are the run's (F). The first pass failing, if any. O(resident × log n).
fn o3_residents(rt: &RootText, residents: &[Resident]) -> R<Option<O3Pass>> {
    let mut fail: Option<O3Pass> = None;
    for (k, (i, run, before)) in residents.iter().enumerate() {
        let first = raw(run.start);
        // the last element of the run before it in the checkpoint (`None`: it is first)
        let want = if *i == 0 {
            None
        } else if let Some(p) = k
            .checked_sub(1)
            .and_then(|j| residents.get(j))
            .filter(|p| p.0 + 1 == *i)
        {
            Some(RawId::new(
                raw(p.1.start).agent,
                raw(p.1.start).seq + p.1.len - 1,
            ))
        } else {
            match before {
                Some((c, cl)) if c + 1 == *i => Some(*cl),
                _ => return Ok(Some(O3Pass::Pred)),
            }
        };
        let at = rt.elem_at(first)?;
        if at.before != want && !o3_skipped(O3Pass::Pred) {
            fail = fail.or(Some(O3Pass::Pred));
        }
        let place = run.place.map(|p| crate::rope::Place {
            parent: p.parent.map(raw),
            side: if p.side == CSide::Left {
                Side::Left
            } else {
                Side::Right
            },
        });
        let ro = match run.right {
            RightOrigin::Elem(e) => Some(raw(e)),
            RightOrigin::End => None,
        };
        let head = at.live == run.text.is_some()
            && at.own.is_some_and(|e| {
                e.col & COL == 0 && e.place == place && e.ro == ro && e.prov == run.prov.map(raw)
            });
        if !head && !o3_skipped(O3Pass::Head) {
            fail = fail.or(Some(O3Pass::Head));
        }
    }
    Ok(fail)
}

/// The full write-back check of a streaming load:
/// every root's runs pulled again from `entry` and matched against the root as built
/// ([`writes_back_with`]; test builds with the oracle set: every run built and compared,
/// [`writes_back_oracle`]). `Ok(false)`: a root doesn't write back.
fn old_writes_back(
    texts: &Texts,
    entry: &[u8],
    limits: &Limits,
    head: &CheckpointHead,
) -> Result<bool, StreamFail> {
    let bad = || {
        StreamFail::Check(Refusal::LoadCheck {
            record: RecordIndex(1),
        })
    };
    let mut cur = open_stream(entry, limits, head)?;
    while let Some((name, _)) = cur.next_root().map_err(StreamFail::Decode)? {
        let ri = texts.index(name).ok_or_else(bad)?;
        let rt = texts.roots.get(ri).ok_or_else(bad)?;
        let mut refused: Option<DecodeRefusal> = None;
        let ok = writes_back_with(rt, || match cur.next_run() {
            Ok(v) => Ok(v),
            Err(e) => {
                refused = Some(e);
                Err(bug("the write-back's parse refused"))
            }
        });
        if let Some(e) = refused {
            return Err(StreamFail::Decode(e));
        }
        if !ok.map_err(StreamFail::Check)? {
            return Ok(false);
        }
    }
    Ok(cur.finish().map_err(StreamFail::Decode)? == CursorEnd::Plain)
}

/// What a streaming text build refused with: a check of the build (as
/// [`Doc::texts_from_checkpoint`]'s), or the cursor's decode refusal of record 1.
#[derive(Debug)]
enum StreamFail {
    /// A check: `LoadCheck` at record 1, `E566`, or an invariant.
    Check(Refusal),
    /// The cursor refused the record's bytes.
    Decode(DecodeRefusal),
}

/// A cursor over record 1's `entry` (its checksum checked by the replay's read), its graph section
/// the validated head's (one parse of the streaming build: counted).
fn open_stream<'a>(
    entry: &'a [u8],
    limits: &Limits,
    head: &CheckpointHead,
) -> Result<CheckpointCursor<'a>, StreamFail> {
    bench_count!(LoadCkptParse, 1u64);
    match CheckpointCursor::open(StreamEntry::after_checksum(Untrusted(entry)), limits) {
        Ok(Some((cur, graph))) if graph == head.graph => Ok(cur),
        Ok(_) => Err(StreamFail::Check(Refusal::LoadCheck {
            record: RecordIndex(1),
        })),
        Err(e) => Err(StreamFail::Decode(e)),
    }
}

/// Whether no element is in two roots (a load's duplicate check across roots): a merge over
/// the roots' indexes, each ascending by first ID, every run's end against
/// the next one's start. O(runs × roots), no extra buffer.
fn roots_disjoint(roots: &[RootText]) -> bool {
    let mut its: Vec<_> = roots.iter().map(|r| r.id_runs().peekable()).collect();
    if its.len() < 2 {
        return true;
    }
    let mut last: Option<(RawId, u64)> = None;
    loop {
        let mut best: Option<(usize, RawId)> = None;
        for (k, it) in its.iter_mut().enumerate() {
            if let Some((id, _)) = it
                .peek()
                .filter(|(id, _)| best.is_none_or(|(_, b)| *id < b))
            {
                best = Some((k, *id));
            }
        }
        let Some((k, _)) = best else { return true };
        let Some((id, len)) = its.get_mut(k).and_then(Iterator::next) else {
            return true;
        };
        if last.is_some_and(|(l, n)| l.agent == id.agent && l.seq.saturating_add(n) > id.seq) {
            return false;
        }
        last = Some((id, len));
    }
}

fn note_spill(_: crate::spill::SpillStats) {}

#[inline(always)]
fn frees_now() -> u64 {
    0
}

#[inline(always)]
fn frees_since(_: usize, _: u64) {}

impl Doc {
    /// The text roots a checkpoint describes, rebuilt by integrating its runs in a causal
    /// order (by their first element's lamport) and then checked against the checkpoint's own
    /// list: so a checkpoint whose list isn't the FugueMax order of its tree is refused, and a
    /// well-formed one gives exactly the tree it was taken from. Every element must be an
    /// event of the restored graph, in one root once; every reference an element of its root.
    /// With a store secret configured, a checkpoint from elsewhere never gets here. A checkpoint
    /// with no collapsed run is rebuilt and checked whole, so it takes these checks alone with no
    /// proof (`None`).
    fn texts_from_checkpoint(&self, c: &Checkpoint, own: Option<&OwnStore>) -> R<Texts> {
        self.texts_from_checkpoint_s(c, own, None)
    }

    /// [`Doc::texts_from_checkpoint`] with the Swap's cancel (its staged load only) polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] runs classified (`CancelWalk::LoadCheckpoint`,
    /// `MPCE-E1082`, nothing built kept).
    fn texts_from_checkpoint_s(
        &self,
        c: &Checkpoint,
        own: Option<&OwnStore>,
        cancel: Option<&crate::history::CutCancel>,
    ) -> R<Texts> {
        let mut ticks = 0u64;
        if own.is_none() && c.roots.iter().any(|r| r.runs.iter().any(|x| x.collapsed)) {
            return Err(Refusal::StoreSecretMissing);
        }
        let mut texts = Texts {
            names: self.texts.names.clone(),
            kinds: self.texts.kinds.clone(),
            roots: self
                .texts
                .names
                .iter()
                .map(|_| RootText::default())
                .collect(),
        };
        let bad = || Refusal::LoadCheck {
            record: RecordIndex(1),
        };
        let text_names: Vec<&String> = texts
            .names
            .iter()
            .enumerate()
            .filter(|(i, _)| texts.is_text(*i))
            .map(|(_, n)| n)
            .collect();
        if c.roots.len() != text_names.len()
            || c.roots
                .iter()
                .zip(text_names.iter())
                .any(|(r, n)| r.name != **n)
        {
            return Err(bad());
        }
        let g = &self.store.graph;
        // the checkpoint's own compacted part C (a history replay reads an older checkpoint
        // than the graph's current C)
        let mut cs: Vec<(u64, u64)> = c.prefixes.iter().map(|p| (p.agent.get(), p.next)).collect();
        // and its floor (the tiered agents' lines are wholly in C)
        cs.extend(c.floor.agents.iter().map(|f| (f.agent.get(), f.next)));
        cs.sort_unstable();
        let in_c = |id: RawId| {
            cs.binary_search_by_key(&id.agent, |x| x.0)
                .ok()
                .and_then(|i| cs.get(i))
                .is_some_and(|x| id.seq < x.1)
        };
        // no element twice, in any root: sorted, every run's end against the next one's start (a run
        // of this list a word or three, against a map's node per run: a load's peak follows runs)
        {
            lp_span!(TxSeen);
            let mut seen: Vec<(u64, u64, u64)> =
                Vec::with_capacity(c.roots.iter().map(|r| r.runs.len()).sum());
            for run in c.roots.iter().flat_map(|r| &r.runs) {
                let first = raw(run.start);
                seen.push((
                    first.agent,
                    first.seq,
                    first.seq.checked_add(run.len).ok_or_else(bad)?,
                ));
            }
            seen.sort_unstable();
            if seen
                .windows(2)
                .any(|w| matches!(w, [x, y] if x.0 == y.0 && x.2 > y.1))
            {
                return Err(bad());
            }
            drop(seen);
        }
        for root in &c.roots {
            let ri = texts.index(&root.name).ok_or_else(bad)?;
            if !texts.is_text(ri) {
                return Err(bad());
            }
            let mut runs: Vec<&CheckpointRun> = Vec::new();
            let mut collapsed: Vec<&CheckpointRun> = Vec::new();
            {
                lp_span!(TxClassify);
                for run in &root.runs {
                    crate::history::stride_tick(
                        cancel,
                        &mut ticks,
                        crate::history::CancelWalk::LoadCheckpoint,
                    )?;
                    let first = raw(run.start);
                    let last = RawId::new(
                        first.agent,
                        first.seq.saturating_add(run.len.saturating_sub(1)),
                    );
                    if run.collapsed != in_c(last) || in_c(first) != in_c(last) {
                        return Err(bad());
                    }
                    let end = first.seq.checked_add(run.len).ok_or_else(bad)?;
                    if end > g.next_seq(first.agent) {
                        return Err(bad());
                    }
                    if run.collapsed {
                        collapsed.push(run);
                    } else {
                        runs.push(run);
                    }
                }
            }
            lp_count!(CCkptRuns, root.runs.len());
            lp_count!(CCkptRunsCollapsed, collapsed.len());
            lp_count!(CCkptRunsResident, runs.len());
            // integrated in an order where every run comes after the runs holding what
            // it names (its parent, explicit or implicit, and its right origin): a causal order
            // of the tree, which the lamports gave before but a compacted prefix no longer keeps.
            // The tree doesn't depend on which such order (FugueMax), and the write-back below
            // checks the result is the checkpoint.
            let order = lp!(TxTreeOrder, tree_order(&runs)).ok_or_else(bad)?;
            let rt = texts.roots.get_mut(ri).ok_or_else(bad)?;
            // the collapsed runs first, in list
            // order as they are (nothing to rebuild below C); then the resident runs are
            // integrated in a causal order and the list checked against the checkpoint's. A run
            // whose parent is collapsed (or the root while anything is) may have collapsed
            // siblings from before C grew past them, which are gone: it goes at its position in
            // the checkpoint's list. Every other resident run is placed by FugueMax among its
            // (resident) siblings, so those subtrees keep the tree check.
            // Laid out in one pass, the
            // leaves packed and the ID index built once (`bulk_collapsed`); test builds can take the
            // old way instead, one run at a time and a repack, as its oracle (`rope::set_load_oracle`)
            if !collapsed.is_empty() {
                lp_span!(TxCollapsed);
                let pieces = collapsed.iter().map(|run| {
                    (
                        raw(run.start),
                        run.len,
                        run.text.as_deref(),
                        run.prov.map(raw),
                        COL | if run.left_child { COL_LEFT } else { 0 }
                            | if run.right_child { COL_RIGHT } else { 0 },
                    )
                });
                {
                    rt.bulk_collapsed(pieces)?;
                }
            }
            drop(collapsed);
            // where each resident run sits in the checkpoint's list, and what's been placed before
            // it: the collapsed runs, ascending, and the resident ones so far
            let (index, collapsed_at) = lp!(TxIndex, {
                let index: BTreeMap<RawId, usize> = root
                    .runs
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| !r.collapsed)
                    .map(|(i, r)| (raw(r.start), i))
                    .collect();
                let collapsed_at: Vec<usize> = if runs.is_empty() {
                    Vec::new()
                } else {
                    root.runs
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| r.collapsed)
                        .map(|(i, _)| i)
                        .collect()
                };
                (index, collapsed_at)
            });
            let mut present: BTreeSet<usize> = BTreeSet::new();
            rt.set_collapsed_upto(&cs);
            {
                lp_span!(TxResident);
                for run in order.into_iter().filter_map(|i| runs.get(i).copied()) {
                    let first = raw(run.start);
                    let (parent, side) = match run.place {
                        Some(p) => (
                            p.parent.map(raw),
                            if p.side == CSide::Left {
                                Side::Left
                            } else {
                                Side::Right
                            },
                        ),
                        None => (
                            Some(RawId::new(
                                first.agent,
                                first.seq.checked_sub(1).ok_or_else(bad)?,
                            )),
                            Side::Right,
                        ),
                    };
                    let ro = match run.right {
                        RightOrigin::Elem(e) => Some(raw(e)),
                        RightOrigin::End => None,
                    };
                    if parent.is_some_and(|p| !rt.has(p))
                        || ro.is_some_and(|r| !rt.has(r))
                        || (side == Side::Left && parent.is_none())
                    {
                        return Err(bad());
                    }
                    let seg = Seg {
                        first,
                        parent,
                        side,
                        ro,
                        pieces: vec![Piece {
                            len: run.len,
                            text: run.text.clone().map(std::borrow::Cow::Owned),
                            prov: run.prov.map(raw),
                        }],
                    };
                    let touches_c = run.place.is_some()
                        && rt.collapsed_elems() > 0
                        && parent.is_none_or(|p| rt.is_collapsed(p));
                    let i = *index.get(&first).ok_or_else(bad)?;
                    if touches_c {
                        let after = present
                            .range(..i)
                            .next_back()
                            .copied()
                            .max(
                                collapsed_at
                                    .partition_point(|x| *x < i)
                                    .checked_sub(1)
                                    .and_then(|k| collapsed_at.get(k).copied()),
                            )
                            .and_then(|j| root.runs.get(j))
                            .map(|r| RawId::new(raw(r.start).agent, raw(r.start).seq + r.len - 1));
                        lp_count!(CIntegrateAfter, 1);
                        lp!(TxIntegrateAfter, rt.integrate_after(&seg, after))?;
                    } else {
                        lp_count!(CIntegrate, 1);
                        phase!(LoadPartialCheck, lp!(TxIntegrate, rt.integrate(&seg))?);
                    }
                    present.insert(i);
                    // an implicit run must be the implicit child it claims to be
                    if run.place.is_none()
                        && rt
                            .ent_of(first)
                            .is_some_and(|(k, e)| k == first && e.place.is_some())
                    {
                        return Err(bad());
                    }
                }
            }
            if crate::rope::load_oracle() || !runs.is_empty() {
                lp!(TxRepack, rt.repack())?;
            }
        }
        // the rebuilt tree, written back, must be the checkpoint as given (its list order, its
        // runs and placements: the canonical form this engine writes)
        lp_span!(TxWriteback);
        let write_back = || -> R<()> {
            for root in &c.roots {
                let ri = texts.index(&root.name).ok_or_else(bad)?;
                // run by run, with nothing built (`writes_back`)
                if !root_writes_back(texts.roots.get(ri).ok_or_else(bad)?, &root.runs)? {
                    return Err(bad());
                }
            }
            Ok(())
        };
        write_back()?;
        Ok(texts)
    }

    /// [`Doc::texts_from_checkpoint`] streamed: record 1 validated by the store's pass with no run
    /// built (`head`), its
    /// runs read here from `entry` through a [`CheckpointCursor`] and never materialised. Two
    /// parses of `entry` (the store's validation was the first):
    ///
    /// - **the build**: each run classified as there; a collapsed run laid out at once (its text
    ///   copied into its leaf, nothing else kept: [`crate::rope::CollapsedBuild`]); a resident run
    ///   owned (O(resident)), with where it sits in the list and the collapsed run before it;
    /// - **the write-back check**: in-stream, with no third parse and
    ///   no walk of the stored runs ([`O3Pass`]): J held run by run in the build's parse, P and
    ///   F per resident run once the root is laid out (O(resident × log n)). The full write-back check
    ///   ([`writes_back_with`] pulling the runs again) runs only as the test builds' oracle, the
    ///   debug builds' cross-check and `Config::writeback_sample`'s sample.
    ///
    /// The duplicate-element check runs after the build, as merges over sorted IDs: a root's
    /// collapsed pieces in its index's merge, its resident runs against each other and against the
    /// pieces before they are integrated, and the roots against each other at the end. Every
    /// failure is `LoadCheck` at record 1; `E566` stays first. The cursor re-enforces every
    /// bound (it trusts no earlier pass): its refusal is the record's decode refusal
    /// ([`StreamFail::Decode`]), which never happens after a passing validation (a debug assertion
    /// in the replay). Structured checkpoints materialise their runs; the peak bound covers
    /// text only.
    fn texts_from_stream(
        &self,
        head: &CheckpointHead,
        entry: &[u8],
        own: Option<&OwnStore>,
        records: u64,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<Texts, StreamFail> {
        // the Swap's cancel, polled every CANCEL_POLL_STRIDE runs streamed (MPCE-E1082)
        let mut ticks = 0u64;
        let bad = || {
            StreamFail::Check(Refusal::LoadCheck {
                record: RecordIndex(1),
            })
        };
        // fail closed before anything (texts_from_checkpoint's first check), from validation's counts;
        // each collapsed run is held to it again below
        if own.is_none() && head.any_collapsed() {
            return Err(StreamFail::Check(Refusal::StoreSecretMissing));
        }
        let mut texts = Texts {
            names: self.texts.names.clone(),
            kinds: self.texts.kinds.clone(),
            roots: self
                .texts
                .names
                .iter()
                .map(|_| RootText::default())
                .collect(),
        };
        // the canonical root set (texts_from_checkpoint's roots rule), from the head
        let text_names: Vec<String> = texts
            .names
            .iter()
            .enumerate()
            .filter(|(i, _)| texts.is_text(*i))
            .map(|(_, n)| n.clone())
            .collect();
        if head.roots.len() != text_names.len()
            || head
                .roots
                .iter()
                .zip(text_names.iter())
                .any(|(r, n)| r.name != *n)
        {
            return Err(bad());
        }
        let g = &self.store.graph;
        let mut cs: Vec<(u64, u64)> = head
            .graph
            .prefixes
            .iter()
            .map(|p| (p.agent.get(), p.next))
            .collect();
        // and its floor (the tiered agents' lines are wholly in C)
        cs.extend(
            head.graph
                .floor
                .agents
                .iter()
                .map(|f| (f.agent.get(), f.next)),
        );
        cs.sort_unstable();
        let in_c = |id: RawId| {
            cs.binary_search_by_key(&id.agent, |x| x.0)
                .ok()
                .and_then(|i| cs.get(i))
                .is_some_and(|x| id.seq < x.1)
        };
        let limits = *self.store.limits();
        // parse 2: the build
        let mut cur = open_stream(entry, &limits, head)?;
        let mut text_bytes = 0u64;
        let mut roots_read = 0usize;
        let mut spilled = crate::spill::SpillStats::default();
        // the in-stream write-back check's first failing pass, if any
        // (refused at the end, where the full write-back check refuses, so every other refusal stays first)
        let mut o3_fail: Option<O3Pass> = None;
        while let Some((name, _)) = cur.next_root().map_err(StreamFail::Decode)? {
            if text_names.get(roots_read).is_none_or(|n| n != name) {
                return Err(bad());
            }
            roots_read += 1;
            let ri = texts.index(name).ok_or_else(bad)?;
            if !texts.is_text(ri) {
                return Err(bad());
            }
            let rt = texts.roots.get_mut(ri).ok_or_else(bad)?;
            let mut build = rt.collapsed_build().map_err(StreamFail::Check)?;
            // each resident run: its place in the list, the run, and the collapsed run before it
            // in the list (its index and last element)
            let mut residents: Vec<Resident> = Vec::new();
            let mut prev_collapsed: Option<(usize, RawId)> = None;
            let (mut i, mut ncol) = (0usize, 0usize);
            // The in-stream check's pass J: the run before, as export's join rule reads it; this root's first failing pass
            let mut prev: Option<JoinPrev> = None;
            let mut root_fail: Option<O3Pass> = None;
            let t_build = frees_now();
            {
                lp_span!(TxCollapsed);
                while let Some(run) = cur.next_run().map_err(StreamFail::Decode)? {
                    crate::history::stride_tick(
                        cancel,
                        &mut ticks,
                        crate::history::CancelWalk::LoadCheckpoint,
                    )
                    .map_err(StreamFail::Check)?;
                    let first = raw(run.start);
                    let last = RawId::new(
                        first.agent,
                        first.seq.saturating_add(run.len.saturating_sub(1)),
                    );
                    if run.collapsed != in_c(last) || in_c(first) != in_c(last) {
                        return Err(bad());
                    }
                    let end = first.seq.checked_add(run.len).ok_or_else(bad)?;
                    if end > g.next_seq(first.agent) {
                        return Err(bad());
                    }
                    text_bytes = text_bytes.saturating_add(run.text.map_or(0, |t| t.len() as u64));
                    // The in-stream check's pass J: the runs are maximal (export would join none of them)
                    if o3_decides() {
                        if root_fail.is_none()
                            && prev.is_some_and(|p| p.joins(&run))
                            && !o3_skipped(O3Pass::Join)
                        {
                            root_fail = Some(O3Pass::Join);
                        }
                        prev = Some(JoinPrev::of(&run));
                    }
                    if run.collapsed {
                        if own.is_none() {
                            return Err(StreamFail::Check(Refusal::StoreSecretMissing));
                        }
                        let col = COL
                            | if run.left_child { COL_LEFT } else { 0 }
                            | if run.right_child { COL_RIGHT } else { 0 };
                        build
                            .push(rt, first, run.len, run.text, run.prov.map(raw), col)
                            .map_err(StreamFail::Check)?;
                        // the build's self-check: a piece laid out unlike its run is
                        // an engine bug; refused at once and counted
                        if build.self_check_failed() {
                            build_check_failed();
                            return Err(bad());
                        }
                        prev_collapsed = Some((i, last));
                        ncol += 1;
                    } else {
                        residents.push((i, run.to_run(), prev_collapsed));
                    }
                    i += 1;
                }
            }
            frees_since(2, t_build);
            lp_count!(CCkptRuns, i);
            lp_count!(CCkptRunsCollapsed, ncol);
            lp_count!(CCkptRunsResident, residents.len());
            let t_merge = frees_now();
            if ncol > 0 && !crate::rope::load_oracle() {
                lp_span!(TxIndex);
                let (ok, st) = build.finish(rt).map_err(StreamFail::Check)?;
                spilled = spilled.plus(st);
                // the duplicate check, collapsed pieces: adjacent in the index's merge
                if !ok {
                    return Err(bad());
                }
            }
            frees_since(3, t_merge);
            let t_res = frees_now();
            rt.set_collapsed_upto(&cs);
            if residents.is_empty() {
                if crate::rope::load_oracle() {
                    lp!(TxRepack, rt.repack()).map_err(StreamFail::Check)?;
                }
                note_o3_root(name, root_fail, &mut o3_fail);
                continue;
            }
            // the duplicate check, resident runs: none twice among them (sorted, O(resident)), none
            // on an element laid out already
            {
                lp_span!(TxSeen);
                let mut ranges: Vec<(RawId, u64)> = residents
                    .iter()
                    .map(|(_, r, _)| (raw(r.start), r.len))
                    .collect();
                ranges.sort_unstable();
                if ranges.windows(2).any(|w| matches!(w, [x, y] if x.0.agent == y.0.agent && x.0.seq.saturating_add(x.1) > y.0.seq)) {
                    return Err(bad());
                }
                if ranges.iter().any(|(id, len)| rt.overlaps(*id, *len)) {
                    return Err(bad());
                }
            }
            let runs: Vec<&CheckpointRun> = residents.iter().map(|(_, r, _)| r).collect();
            let order = lp!(TxTreeOrder, tree_order(&runs)).ok_or_else(bad)?;
            // a resident run's list index → its place in `residents` (ascending by list index)
            let last_of = |j: usize| -> Option<RawId> {
                let k = residents.binary_search_by_key(&j, |x| x.0).ok()?;
                let r = &residents.get(k)?.1;
                Some(RawId::new(raw(r.start).agent, raw(r.start).seq + r.len - 1))
            };
            let mut present: BTreeSet<usize> = BTreeSet::new();
            {
                lp_span!(TxResident);
                for k in order {
                    let Some((i, run, before)) = residents.get(k) else {
                        return Err(bad());
                    };
                    let (i, before) = (*i, *before);
                    let first = raw(run.start);
                    let (parent, side) = match run.place {
                        Some(p) => (
                            p.parent.map(raw),
                            if p.side == CSide::Left {
                                Side::Left
                            } else {
                                Side::Right
                            },
                        ),
                        None => (
                            Some(RawId::new(
                                first.agent,
                                first.seq.checked_sub(1).ok_or_else(bad)?,
                            )),
                            Side::Right,
                        ),
                    };
                    let ro = match run.right {
                        RightOrigin::Elem(e) => Some(raw(e)),
                        RightOrigin::End => None,
                    };
                    if parent.is_some_and(|p| !rt.has(p))
                        || ro.is_some_and(|r| !rt.has(r))
                        || (side == Side::Left && parent.is_none())
                    {
                        return Err(bad());
                    }
                    let seg = Seg {
                        first,
                        parent,
                        side,
                        ro,
                        pieces: vec![Piece {
                            len: run.len,
                            text: run.text.clone().map(std::borrow::Cow::Owned),
                            prov: run.prov.map(raw),
                        }],
                    };
                    let touches_c = run.place.is_some()
                        && rt.collapsed_elems() > 0
                        && parent.is_none_or(|p| rt.is_collapsed(p));
                    if touches_c {
                        // what's been placed before it in the list: the resident runs so far and the
                        // collapsed run before it, whichever is later
                        let r = present.range(..i).next_back().copied();
                        let after = match (r, before) {
                            (Some(j), Some((c, cl))) => {
                                if j > c {
                                    last_of(j)
                                } else {
                                    Some(cl)
                                }
                            }
                            (Some(j), None) => last_of(j),
                            (None, Some((_, cl))) => Some(cl),
                            (None, None) => None,
                        };
                        lp_count!(CIntegrateAfter, 1);
                        lp!(TxIntegrateAfter, rt.integrate_after(&seg, after))
                            .map_err(StreamFail::Check)?;
                    } else {
                        lp_count!(CIntegrate, 1);
                        phase!(
                            LoadPartialCheck,
                            lp!(TxIntegrate, rt.integrate(&seg)).map_err(StreamFail::Check)?
                        );
                    }
                    present.insert(i);
                    if run.place.is_none()
                        && rt
                            .ent_of(first)
                            .is_some_and(|(k, e)| k == first && e.place.is_some())
                    {
                        return Err(bad());
                    }
                }
            }
            lp!(TxRepack, rt.repack()).map_err(StreamFail::Check)?;
            // The in-stream check's passes P and F over the resident runs, the root laid out
            if o3_decides() && root_fail.is_none() {
                lp_span!(TxWriteback);
                let r = o3_residents(rt, &residents);
                root_fail = r.map_err(StreamFail::Check)?;
            }
            note_o3_root(name, root_fail, &mut o3_fail);
            frees_since(4, t_res);
        }
        let t_checks = frees_now();
        if cur.finish().map_err(StreamFail::Decode)? != CursorEnd::Plain
            || roots_read != text_names.len()
        {
            return Err(bad());
        }
        // the content bytes, held to the graph section again (validation's check, re-enforced)
        if text_bytes != head.graph.doc_bytes {
            return Err(bad());
        }
        // the duplicate check across roots: a merge over the roots' sorted indexes
        {
            lp_span!(TxSeen);
            if !roots_disjoint(&texts.roots) {
                return Err(bad());
            }
        }
        note_spill(spilled);
        frees_since(5, t_checks);
        let t_wb = frees_now();
        // the in-stream check decided each root (passes J, P, F). The full write-back check (parse 3: every
        // root's runs pulled again and walked) runs only as the test builds' oracle (deciding
        // alone), as the debug builds' cross-check, and as `Config::writeback_sample`'s sample;
        // the last two must agree with the in-stream check (a disagreement fails closed)
        let o3_ok = o3_fail.is_none();
        // unstable-verify-shortcuts in a release build: whether the full write-back check ran below
        #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
        let mut wb_ran = false;
        if !o3_decides()
            || (cfg!(debug_assertions) && !o3_alone())
            || writeback_sampled(
                self.config.writeback_sample,
                &self.store.header().nonce,
                records,
            )
            || writeback_disagree_samples()
        {
            #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
            {
                wb_ran = true;
            }
            lp_span!(TxWriteback);
            let old_ok = old_writes_back(&texts, entry, &limits, head)?;
            // test-only: the verdict forced, the full write-back check's taken as the
            // opposite of the in-stream check's (one-shot), so the comparison below disagrees
            let forced = o3_decides() && take_writeback_disagree();
            let old_ok = if forced { !o3_ok } else { old_ok };
            if !o3_decides() {
                if !old_ok {
                    return Err(bad());
                }
            } else if old_ok != o3_ok {
                writeback_disagreed();
                // debug builds panic on a real disagreement; with a test-only bug on (test builds)
                // or the verdict forced it fails closed, as a release
                // build would
                if cfg!(debug_assertions) && !test_plant_on() && !forced {
                    panic!("the in-stream write-back check disagrees with the full write-back check: in-stream {o3_fail:?}, full check accepts: {old_ok}; plants [{}]", o3_plants_named());
                }
                return Err(bad());
            }
        }
        // unstable-verify-shortcuts in a release build: the full write-back check, run when the gate
        // above didn't; it must agree with the in-stream check (its own refusal is a disagreement)
        #[cfg(all(feature = "unstable-verify-shortcuts", not(debug_assertions)))]
        if !wb_ran {
            let skip = false;
            if !skip {
                match old_writes_back(&texts, entry, &limits, head) {
                    Ok(old_ok) if old_ok == o3_ok => {}
                    _ => shortcut_disagreed!("V11"),
                }
            }
        }
        if !o3_ok {
            return Err(bad());
        }
        frees_since(6, t_wb);
        Ok(texts)
    }

    /// The checkpoint this document's store starts from, read back (`None`: none): record 1 and
    /// its parts through the load's import ([`Doc::structs_from_checkpoint`]), one path for every
    /// root kind; a text checkpoint is one with no sections.
    fn base_checkpoint(&self, src: &dyn RecordSource) -> R<Option<HistoryBase>> {
        if self.store.checkpoint_at().is_none() {
            return Ok(None);
        }
        // record 1, its MAC verified under this store's key first (the proof, if a secret is
        // set); then its parts, each read as every history read takes a record
        let (first, own) = self.store.read_checkpoint(src, 1)?;
        let mut parts = Vec::new();
        for k in 2..=self.store.checkpoint_records() {
            let at = usize::try_from(k).map_err(|_| bug("a checkpoint part's index"))?;
            let (p, n) = self.store.read_sized(src, at)?;
            parts.push((p.body, n, p.header.epoch));
        }
        let (mut text, structs) =
            self.structs_from_checkpoint(first.body, first.header.epoch, parts)?;
        let structs = if false {
            Structs::new(&self.texts.kinds)
        } else {
            structs
        };
        // sections below a compacted prefix are read on trust in part, as collapsed text is:
        // fail closed with no proof, as the load does (`Doc::replay`)
        if own.is_none()
            && !structs.is_empty()
            && (!text.prefixes.is_empty() || !text.floor.agents.is_empty())
        {
            return Err(Refusal::StoreSecretMissing);
        }
        // as every read, no purged content: every purge this store knows of is erased from the
        // text part in memory (a purge erases text only)
        let pending = self.store.pending();
        if !pending.is_empty() && !planted!(self, IgnorePendingPurge) {
            let mut rec = Record::new(self.store.epoch(), RecordBody::Checkpoint(text));
            crate::store::purge::erase_record(&mut rec, pending);
            text = match rec.body {
                RecordBody::Checkpoint(c) => c,
                _ => return Err(bug("record 1 is the checkpoint")),
            };
        }
        Ok(Some(HistoryBase { text, structs, own }))
    }
}

/// The state a history replay starts from: the store's checkpoint, read back
/// ([`Doc::base_checkpoint`]).
struct HistoryBase {
    /// The text part, every purge this store knows of erased from it.
    text: Checkpoint,
    /// The structured roots, each section imported as a load imports it.
    structs: Structs,
    /// Record 1's proof under this store's key (`None`: no store secret).
    own: Option<OwnStore>,
}

impl Doc {
    /// An owed digest from the resident op log, with no store at hand: the same bytes as its
    /// record (a payload doesn't depend on the body or the provenance). `None`: its content is
    /// purged there.
    fn digest_from_op(&self, agent: u64, e: &crate::graph::Entry) -> R<Option<[u8; 32]>> {
        let op = self
            .ops
            .get(&RawId::new(agent, e.start))
            .ok_or(bug("a resident change"))?;
        let body = body_of(&self.texts.names, vec![(**op).clone()])?;
        let run = body.runs.first().ok_or(bug("a change's run"))?;
        let purged = run.segments.iter().any(|s| matches!(s, Segment::TextInsert(x) if x.content.iter().any(|p| matches!(p, ContentPiece::Purged(_)))));
        if purged {
            return Ok(None);
        }
        let payload = run_payload(&body, run, &self.config.limits)?;
        let decoded = crate::graph::DecodedRun {
            agent,
            start: e.start,
            len: e.len,
            lamport: e.lamport,
            parents: e.parents.clone(),
            payload: Some(payload),
            inserts: false,
            provenance: false,
            purged: false,
            merge: false,
        };
        Ok(Some(crate::graph::digest::content_digest_keyed(
            &self.store.graph.keyed,
            &decoded,
        )))
    }

    /// The engine's twin (under `fork(None)`, `prepare_cut`, the Swap): fresh `live` and
    /// `fork_holders`, no `parent_holds`, so a twin alone holds no purge back (E964;
    /// `Engine::fork` attaches the hold). A writable twin at this document's state, **sharing its
    /// store** (the same records index and graph, copy on write; no store of its own, so no nonce).
    fn twin(&self) -> Doc {
        Doc {
            schema: self.schema.clone(),
            config: self.config.clone(),
            texts: self.texts.clone(),
            structs: self.structs.clone(),
            store: self.store.fork(),
            ops: self.ops.clone(),
            resident: self.resident,
            live: Arc::new(()),
            fork_holders: Arc::new(()),
            parent_holds: Vec::new(),
            list_walk: crate::lists::PlaceWalk::default(),
            refusals: self.refusals.clone(),
            poisoned: None,
            switch: None,
            // a twin (and a fork at this version, detached or not) shares the purge-start counter
            #[cfg(feature = "unstable-history-archive")]
            purge_gen: Arc::clone(&self.purge_gen),
        }
    }

    /// The Swap's scratch copy: this document as it stands, the SAME identity
    /// (`Store::clone_same_identity`: no new replica number, fork proof unchanged), copy on
    /// write. A catch-up round and a stage's delta replay onto it, and it replaces the build's
    /// document only when the whole replay succeeded.
    fn clone_same_identity(&self) -> Doc {
        debug_assert!(
            self.poisoned.is_none(),
            "SWAP-SCRATCH: a poisoned document copied"
        );
        Doc {
            schema: self.schema.clone(),
            config: self.config.clone(),
            texts: self.texts.clone(),
            structs: self.structs.clone(),
            store: self.store.clone_same_identity(),
            ops: self.ops.clone(),
            resident: self.resident,
            live: Arc::new(()),
            fork_holders: Arc::new(()),
            parent_holds: Vec::new(),
            list_walk: crate::lists::PlaceWalk::default(),
            refusals: self.refusals.clone(),
            // a Swap build's document commits nothing (`Doc::committed`), so is never poisoned
            poisoned: None,
            switch: self.switch,
            // the same document: the same purge-start counter
            #[cfg(feature = "unstable-history-archive")]
            purge_gen: Arc::clone(&self.purge_gen),
        }
    }

    /// A fork at the earlier version `v` (`Engine::fork`): a replica holding
    /// exactly the closure of `v`, **continuing this document's apply positions** (its
    /// next change takes `applied_through() + 1` here). Its store starts with a checkpoint of
    /// that state at this document's position; the host writes `header_record()` and
    /// `checkpoint()` of the fork as its records 0 and 1. The closure's text needs the
    /// history (deleted content), so this is `MPCE-E263` once the history isn't resident.
    /// A version that ends inside a change is `MPCE-E260` (a branch keeps whole changes).
    /// In single-replica mode its S is unset until its first commit or a load in the mode:
    /// the checkpoint has no compacted prefix (compaction off), so no S.
    fn fork_at(&self, v: &Version, nonce: [u8; 16]) -> R<Doc> {
        // No MPCE-E580 check: a fork at `v` writes its own new store (header
        // and checkpoint), so it reads no host store and takes nothing into this one.
        if !self.resident {
            return Err(Refusal::HistoryNotResident);
        }
        if self.store.graph.is_compacted() && !false {
            return Err(Refusal::HistoryCompacted);
        }
        self.no_structured_state()?;
        let ids: Vec<RawId> = v.as_slice().iter().map(|e| raw(*e)).collect();
        if !ids.iter().all(|i| self.store.graph.has(*i)) {
            return Err(Refusal::UnknownVersion);
        }
        let crossed = match View::of(&self.store.graph).only_in(&ids, &[], &|_, _| false) {
            Some(Walk::Done { crossed, .. }) => crossed,
            _ => return Err(bug("closure walk")),
        };
        // whole changes only
        for id in &ids {
            let e = self
                .store
                .graph
                .entry_of(*id)
                .ok_or(bug("a held event's change"))?;
            if id.seq + 1 != e.end() {
                return Err(Refusal::UnknownVersion);
            }
        }
        let keys: BTreeSet<RawId> = crossed.into_iter().map(|(a, s)| RawId::new(a, s)).collect();
        // the closure's text: its runs replayed in a causal order (lamport, then ID)
        let mut d = self.scratch()?;
        let mut runs: Vec<EventRun> = Vec::new();
        for k in &keys {
            runs.push((**self.ops.get(k).ok_or(bug("a resident change"))?).clone());
        }
        runs.sort_by_key(|r| (r.lamport, r.agent, r.seq));
        let names = self.texts.names.to_vec();
        let refs: Vec<&EventRun> = runs.iter().collect();
        d.integrate_all(&names, &refs)?;
        // the closure's graph, at this document's position
        let g = &self.store.graph;
        let mut changes = Vec::new();
        for (a, log) in g.agents.iter() {
            let agent = AgentId::new(*a).ok_or(bug("agent"))?;
            for e in log
                .entries
                .iter()
                .filter(|e| keys.contains(&RawId::new(*a, e.start)))
            {
                changes.push(CheckpointChange::new(
                    agent,
                    Seq::new(e.start),
                    e.len,
                    Lamport::new(e.lamport),
                    e.parents.iter().map(|p| eid(*p)).collect::<R<Vec<_>>>()?,
                    e.at,
                    match e.content {
                        ContentDigest::Known(d) => Some(d),
                        ContentDigest::Erased => None,
                        // resident (checked above): the op log holds what its record holds
                        ContentDigest::Owed => self.digest_from_op(*a, e)?,
                    },
                ));
            }
        }
        let mut roots = Vec::new();
        for (i, rt) in d.texts.roots.iter().enumerate() {
            if d.texts.is_text(i) {
                roots.push(CheckpointRoot::new(
                    d.texts.name(i)?.to_owned(),
                    export_root(rt)?,
                ));
            }
        }
        // a fork at an older version holds text only (structured state there is E192)
        let bytes = crate::doc_bytes::text_roots_bytes(&roots);
        // single-replica mode writes version 4 (its tiered form), a multi-writer document version 2
        // (its header carries `CHECKPOINT_FLOOR`, below), set explicitly, never `Checkpoint::new`'s
        // default
        let v = if self.config.single_replica {
            sr_graph_version()
        } else {
            GraphVersion::V2
        };
        let cp =
            Checkpoint::new(g.applied, Vec::new(), changes, roots, bytes).with_graph_version(v);
        let header = self.store.header().clone();
        let required = header.required | crate::codec::format::CHECKPOINT_FLOOR;
        // the history archive (feature only, the fork row): a fork at an
        // earlier version is a new lineage whose history starts at its checkpoint, so its record 0
        // drops required bit 6 and the anchor
        #[cfg(feature = "unstable-history-archive")]
        let required = required & !crate::codec::format::FEATURE_REQUIRED_HISTORY_ARCHIVE;
        let header = header.with_required(required);
        #[cfg(feature = "unstable-history-archive")]
        let header = {
            let ext = crate::archive::without_anchor(&header);
            header.with_ext(ext)
        };
        let header = if header.required & crate::codec::format::FEATURE_REQUIRED_STAMPED_LOG != 0 {
            header.with_nonce(nonce)
        } else {
            header
        };
        let new_store = || {
            Store::new(
                self.config.digest_key.clone(),
                self.config.limits,
                self.store.epoch(),
                header.clone(),
            )
            .with_secret(&self.config.digest_key, self.config.store_secret.as_ref())
        };
        let mut store = new_store();
        // single-replica mode: the fork's LIVE graph is built from `cp` (every change listed, S
        // unset), and only its STORED record 1 is the S = head form its `checkpoint` writes (a load
        // in the mode lifts S and re-takes that form; a listed change isn't canonical under 0x03).
        // The form comes from this fork's own writer, on a scratch store holding `cp`'s graph
        // (never sealed); record 1 is then taken from `cp` with that form's sealed bytes
        let live = if self.config.single_replica {
            store.restore_unsealed(&cp)?;
            Some(cp)
        } else {
            store.take_checkpoint(cp)?;
            None
        };
        // single-replica mode keeps no op log (as `Doc::fresh`)
        let resident = !self.config.single_replica;
        let ops = if resident {
            let mut ops = OpLog::default();
            runs.into_iter().for_each(|r| {
                ops.insert(RawId::new(r.agent.get(), r.seq.get()), Arc::new(r));
            });
            ops
        } else {
            OpLog::default()
        };
        let mut f = Doc {
            schema: self.schema.clone(),
            config: self.config.clone(),
            texts: d.texts,
            structs: d.structs,
            store,
            ops,
            resident,
            live: Arc::new(()),
            fork_holders: Arc::new(()),
            parent_holds: Vec::new(),
            list_walk: crate::lists::PlaceWalk::default(),
            refusals: self.refusals.clone(),
            poisoned: None,
            switch: None,
            // a store of its own: a counter of its own
            #[cfg(feature = "unstable-history-archive")]
            purge_gen: Arc::default(),
        };
        // the history archive (feature only): a fork at an earlier version
        // is a store of its own, so it starts unarchived by config too (its record 0 drops bit 6,
        // above); a fork wanting an archive turns the option on itself and starts at its own next cut
        #[cfg(feature = "unstable-history-archive")]
        {
            f.config.history_archive = false;
        }
        if let Some(cp) = live {
            let (stored, _) = f.checkpoint_body_at(&store::MemSource(Vec::new()), false, v)?;
            let mut store = new_store();
            let rec1 = store.take_checkpoint_stored(cp, stored)?;
            f.store = store;
            drop(rec1);
        }
        Ok(f)
    }
}

/// `c` without its change list: the load's text rebuild reads
/// only the roots and the prefixes (the store's restore took the changes), so the changes and
/// their parents vectors are freed before it, not held through it.
fn without_changes(mut c: Checkpoint) -> Checkpoint {
    c.changes = Vec::new();
    c
}
