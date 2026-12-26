//! The decoder bounds.

use crate::codec::engine_internal::least_record_bytes;
use crate::codec::format::{ENGINE_NAME, STORE_MAGIC, WIRE_MAGIC};
use crate::codec::record::{Record, FIRST_RECORDS, RECORD_MAC_BYTES};
use std::mem::size_of;

/// The least [`Limits::alloc_per_input_byte`] a document takes ([`Limits::check`]).
///
/// Why 64: a stored record has to decode within `alloc_per_input_byte` times its length plus
/// `alloc_slack`, as it was first written and again after a purge has shortened it. Two checks hold
/// the floor, both in every build:
/// - As first written: the record holds its update's sections byte for byte, and the update was
///   taken within the same bound. Around them the record is at least [`RECORD_OVER_UPDATE`] bytes
///   longer, and these pay for the one thing more its reading charges: room for its first
///   [`FIRST_RECORDS`] records at most. 32 is enough for that.
/// - After a purge the text that paid for the rest is gone. So each kind of part a record is made
///   of has to pay for itself with the fewest bytes it can have ([`parts`]). That needs 64: below
///   it, a document can be made whose text can't be purged, or that doesn't open after the purge.
const LEAST_ALLOC_PER_INPUT_BYTE: usize = 64;

/// How much longer than its update a change's record is, at least (`encode::paired`,
/// `frame::write_frame_header`), with each varint at its shortest. A plain log record (kind `0x01`)
/// has neither S nor a MAC; it isn't counted, since a release build writes none.
const RECORD_OVER_UPDATE: usize = {
    let header = STORE_MAGIC.len() + size_of::<u16>() + ENGINE_NAME.len();
    let epoch_kind_length = 1 + 1 + 1;
    let position_and_s = 1 + 1;
    // the meta section: its tag, its length, one flag for each run
    let meta = 1 + 1 + 1;
    let checksum = size_of::<u32>();
    let record = header + epoch_kind_length + position_and_s + meta + RECORD_MAC_BYTES + checksum;
    // the update's own: magic, version, kind; its length is no longer than the record's
    let update = WIRE_MAGIC.len() + 1 + 1 + 1;
    record - update
};

const _: () = assert!(
    LEAST_ALLOC_PER_INPUT_BYTE * RECORD_OVER_UPDATE >= FIRST_RECORDS * size_of::<Record>(),
    "a record has grown: raise the floor of alloc_per_input_byte or shrink it"
);

/// What each kind of part of a record costs its reader at most, against the fewest bytes it has in
/// the record, purged or not. A record is nothing but such parts, so when each is within the floor,
/// every record is, whatever the slack.
///
/// A string's charge is one for each of its own bytes, so only its shortest form is counted.
// All of it is evaluated as the crate compiles: an overflow there is a build error, not a wrap.
#[allow(clippy::arithmetic_side_effects, clippy::int_plus_one)]
mod parts {
    use super::{size_of, FIRST_RECORDS, LEAST_ALLOC_PER_INPUT_BYTE};
    use crate::codec::body::{MIN_PARENT_BYTES, MIN_PIECE_BYTES, MIN_PROV_BYTES, MIN_ROOT_BYTES};
    use crate::codec::checkpoint::{
        MIN_CHANGE_BYTES, MIN_FLOOR_BYTES, MIN_PREFIX_BYTES, MIN_RUN_BYTES, MIN_SECTION_BYTES,
    };
    use crate::codec::engine_internal::ckpt::*;
    use crate::codec::format::{HeaderExt, RecordIndex};
    use crate::codec::id::{AgentId, EventId, IdRun, Lamport, Seq};
    use crate::codec::record::{Record, MIN_EXT_BYTES, MIN_RECORD_BYTES, RECORD_MAC_BYTES};
    use crate::codec::{
        CheckpointChange, CheckpointFloorEntry, CheckpointPrefix, CheckpointRoot, CheckpointRun,
        ContentPiece, EventRun, ListInsert, MapWrite, ProvPiece, Segment,
    };

    // The fields of a part, each at its shortest.
    const TAG: usize = 1;
    const ROOT: usize = 1;
    const FLAGS: usize = 1;
    /// A varint: a length, a count, a seq, a lamport.
    const NUM: usize = 1;
    /// An event ID: its agent and its seq (`body::write_id`).
    const ID: usize = 2;
    /// A value's tag, in the content section (`structured::write_value`).
    const VALUE: usize = 1;
    /// A run's agent, seq, lamport, parent count and segment count in the structure section, and
    /// its flag in the meta section (`body.rs`).
    const RUN: usize = 5 * NUM + FLAGS;

    /// `Budget::grow` charges 16 + 32 + … + n for n items: under three times n.
    const GROWN: usize = 3;
    const RUN_AND_AUTHOR: usize = GROWN * (size_of::<EventRun>() + size_of::<AgentId>());
    /// A list that doubles from four (`record::grow_records`, the part starts) charges 4 + 8 + … :
    /// four for each item at most.
    const DOUBLED: usize = FIRST_RECORDS;
    /// The root sections double from four too, but no further than one for each [`MIN_SECTION`]
    /// bytes of them all. So they charge two for each section, and this much for each of their
    /// bytes, whatever part it belongs to.
    const SECTION_SHARE: usize = size_of::<RootSection>().div_ceil(MIN_SECTION);
    /// A root section before its first entry: a name of one character and its length, kind,
    /// version, two lengths, three counts (`ckpt.rs`; a tree's has more).
    const SECTION: usize = (NUM + 1) + TAG + NUM + 2 * NUM + 3 * NUM;

    // The parts are listed once, in `record_parts!` (and the tree's in `tree_parts!`), each
    // handed a macro to expand them with: `assert_parts!` for the build's checks, `list_parts!`
    // for the test's table.
    macro_rules! assert_parts {
        ($($part:literal: $charge:expr, $bytes:expr;)*) => {
            $(const _: () = assert!(
                $charge <= LEAST_ALLOC_PER_INPUT_BYTE * ($bytes),
                concat!(
                    $part,
                    " charges more than 64 for each of its bytes: ",
                    "raise the floor of alloc_per_input_byte or shrink it"
                )
            );)*
        };
    }
    /// A part inside a root section: its own charge and its bytes' share of the sections' list.
    macro_rules! inside {
        ($charge:expr, $bytes:expr) => {
            $charge + SECTION_SHARE * ($bytes)
        };
    }

    macro_rules! record_parts {
        ($cb:ident) => {
            $cb! {
        // The record itself: all but its body (`MIN_RECORD_BYTES` counts 2 for that).
        "a record": DOUBLED * size_of::<Record>(), MIN_RECORD_BYTES - 2;

        // A change's record: its structure, content and meta sections (`body.rs`).
        "a root's name": size_of::<String>() + size_of::<bool>() + 1, MIN_ROOT_BYTES;
        "a run with its author": RUN_AND_AUTHOR, RUN;
        "a parent": size_of::<EventId>(), MIN_PARENT_BYTES;
        // A merge is its tag alone, but its run's only segment, and that run has two parents.
        "a merge with its run and two parents":
            RUN_AND_AUTHOR + size_of::<Segment>() + 2 * size_of::<EventId>(),
            RUN + TAG + 2 * MIN_PARENT_BYTES;
        // Tag, root, length, flags; in the content section, the count of its pieces.
        "a text insert": size_of::<Segment>(), TAG + ROOT + NUM + FLAGS + NUM;
        "a purged piece": size_of::<ContentPiece>(), MIN_PIECE_BYTES;
        "a kept piece": size_of::<ContentPiece>() + 1, MIN_PIECE_BYTES + 1;
        "a piece of provenance": size_of::<ProvPiece>(), MIN_PROV_BYTES;
        "a text delete": size_of::<Segment>(), TAG + ROOT + ID + NUM;
        "a purge": size_of::<Segment>(), TAG + ROOT + NUM;
        "a purge target": size_of::<IdRun>(), ID + NUM;

        // List, map and tree ops (`structured::write_struct`): the segment and its box together.
        // A list insert's key has at least one character.
        "a list insert": size_of::<Segment>() + size_of::<ListInsert>() + 1,
            TAG + ROOT + FLAGS + (NUM + 1) + VALUE;
        "a list move": size_of::<Segment>(), TAG + ROOT + ID + FLAGS;
        "a list set": size_of::<Segment>(), TAG + ROOT + ID + FLAGS + VALUE;
        "a list delete": size_of::<Segment>(), TAG + ROOT + ID + FLAGS;
        "a write an undelete covers": size_of::<EventId>(), ID;
        // A map's key may be empty: its length alone.
        "a map write": size_of::<Segment>() + size_of::<MapWrite>(),
            TAG + ROOT + NUM + FLAGS + VALUE;
        "a map delete": size_of::<Segment>() + size_of::<MapWrite>(), TAG + ROOT + NUM + FLAGS;

        // A checkpoint's graph and its text roots (`checkpoint.rs`).
        "a checkpoint's prefix": size_of::<CheckpointPrefix>(), MIN_PREFIX_BYTES - 2 * NUM;
        "a prefix's recent change": size_of::<(Seq, Lamport)>(), 2 * NUM;
        "a checkpoint's floor entry": size_of::<CheckpointFloorEntry>(), MIN_FLOOR_BYTES;
        "a checkpoint's change": size_of::<CheckpointChange>(), MIN_CHANGE_BYTES;
        "a checkpoint's text root": size_of::<CheckpointRoot>() + 1, MIN_SECTION_BYTES;
        "a checkpoint's text run": size_of::<CheckpointRun>(), MIN_RUN_BYTES;

        // A checkpoint's list, map and tree roots (`ckpt.rs`).
        "a root section": inside!(2 * size_of::<RootSection>() + 1, SECTION), SECTION;
        "a run of list slots": inside!(size_of::<SlotRun>(), MIN_RUN), MIN_RUN;
        "a list element": inside!(size_of::<ListElem>() + 1, MIN_ELEM + VALUE), MIN_ELEM + VALUE;
        "a list element's history": inside!(size_of::<ElemHist>(), MIN_HIST), MIN_HIST;
        "an ID in a section": inside!(size_of::<EventId>(), MIN_ID), MIN_ID;
        "a map key": inside!(size_of::<MapKeyWrite>(), MIN_KEYW), MIN_KEYW;
        "a nested map": inside!(size_of::<NestedMap>(), MIN_NESTED), MIN_NESTED;
        "a nested map's key": inside!(size_of::<InnerKey>(), MIN_INNER), MIN_INNER;
        "a checkpoint part's start": DOUBLED * size_of::<PartStart>() + 1, MIN_START;

        // The other records (`record.rs`, `stable_record.rs`, `archive_record.rs`).
        "a header's extension": size_of::<HeaderExt>() + 1, MIN_EXT_BYTES;
        "an agent of S": size_of::<EventId>(), ID;
        "a rewritten record's number": size_of::<RecordIndex>(), NUM;
        "a rewritten record's MAC": size_of::<[u8; RECORD_MAC_BYTES]>(), RECORD_MAC_BYTES;
        "a record in an archive": size_of::<Vec<u8>>() + MIN_RECORD_BYTES, NUM + MIN_RECORD_BYTES;
        "a purge seal's rewritten record": size_of::<u64>(), NUM;

        // A purge in progress (`purge_pending.rs`; its types are the archive feature's, so their
        // shapes here): a target before its runs (its root's name, one character and its length,
        // and its run count), each run, each branch.
        "a purge in progress's target": size_of::<(String, Vec<IdRun>)>() + 1, (NUM + 1) + NUM;
        "a purge in progress's run": size_of::<IdRun>(), ID + NUM;
        "a purge in progress's branch": size_of::<[u8; 16]>(), 16;
            }
        };
    }

    record_parts!(assert_parts);
}

/// Bounds the decoder enforces on every input, before allocating. The host
/// chooses the values; [`DEFAULT_LIMITS`] (= `Limits::default()`) holds the initial ones.
///
/// `#[non_exhaustive]`: a host builds one from the default and the `with_*` setters, e.g.
/// `Limits::default().with_frame_bytes(1 << 20)`, so a bound added later never breaks its
/// build. The fields stay public to read.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest wire frame (an update, a version), in bytes. **Set by the host** (there is
    /// no engine default), at least [`Limits::FLOOR`]'s. Store records have
    /// their own bound, [`Self::record_bytes`]; version vectors have [`Self::vv_part_bytes`].
    /// A host that raises it may have to raise [`Self::record_bytes`] too, which is at least
    /// 3 times this and 4,096: at the default `record_bytes` (64 MiB) anything above 22,368,256
    /// is refused.
    pub frame_bytes: usize,
    /// The decoder's count per update: 65,536. Despite the name it counts an update's roots, its
    /// runs, its segments in total and each of its tables, not the scalars inside a segment (a
    /// 4,096-scalar insert loads at 16). A segment's size is bounded by
    /// [`Self::string_bytes_per_op`] and [`Self::record_bytes`].
    pub events_per_update: u32,
    /// Not enforced in this release.
    #[deprecated(
        note = "not enforced: a client update may carry only the client's own agent; the engine refuses a new run of any other agent (E177)"
    )]
    pub agents_per_client_update: u32,
    /// Distinct authors per update in a host's re-encoded relay (a relay batch's authors), at
    /// least [`Limits::FLOOR`]'s. It bounds nothing else: a version vector's entries and a
    /// version's IDs are bounded by their bytes alone.
    pub agents_per_relay: u32,
    /// Parents per event: 16.
    pub parents_per_event: u32,
    /// String bytes per op: 4 MiB. A document that holds a longer string opens only under a limit that
    /// large (`MPCE-E1083` names the size).
    pub string_bytes_per_op: usize,
    /// Bytes of a root name: 256.
    pub root_name_bytes: usize,
    /// Not enforced in this release.
    pub nesting_depth: u32,
    /// The document's size budget B, in content bytes, per pack (Markdown: 4 MiB): the bound on
    /// `kessel-crdt`'s `Engine::doc_bytes` (the UTF-8 bytes of text and of list and map values its
    /// store holds, live and deleted, not yet erased). A **client's** update that would take it past
    /// this is refused `MPCE-E961`, nothing changed; a peer's update, a relay, the host's own edits
    /// and a load are metered (`Meter::doc_bytes_above_budget`), never refused, so a replica's
    /// state never depends on its budget. Client updates admitted at once on several replicas end
    /// at most replicas × [`Self::frame_bytes`] past it once merged, under the host's
    /// one-unacknowledged-update backpressure; the host's own edits are outside that bound.
    pub live_doc_bytes: usize,
    /// Allocation per input byte (64) … At least 64, else a document is neither
    /// made nor opened (`MPCE-E985`): below that a document can be made whose text can't be purged, or
    /// that doesn't open again after the purge.
    pub alloc_per_input_byte: usize,
    /// … plus this constant (4 KiB).
    pub alloc_slack: usize,
    /// Base age for inline integration, in runs: 10^4.
    pub base_age_runs: u64,
    /// Base age for inline integration, in seconds: 24 h.
    pub base_age_secs: u64,
    /// Largest store record (a log record, a checkpoint, a compaction marker, the header),
    /// header to checksum, in bytes: 64 MiB. It bounds records on
    /// decode and so on encode (every encoder decodes what it wrote), for a store's load and
    /// for `checkpoint()`; over it is `MPCE-E171 frame_too_large`. Wire frames keep
    /// [`Self::frame_bytes`].
    ///
    /// At least `3 * frame_bytes + 4096`, else a document is neither made nor opened
    /// (`MPCE-E985`): 12,587,008 at the least `frame_bytes`, and a host that raises `frame_bytes`
    /// raises this with it. Erasing text for good rewrites the records that hold it, and a record
    /// can grow to 2.5 times its size when scattered characters are erased; with this room the
    /// record of one update still fits, so the erase is not refused for that record's size.
    ///
    /// Every log record is also asked when it is written, whatever makes it (an edit, a restore, an
    /// applied update, a request of several parts, a purge): its length, 1.5 bytes for each
    /// character of its text and 64 are at most `record_bytes`, else the change is refused with
    /// nothing taken (`MPCE-E980`, bound `record_bytes`). So a log record can be written again after
    /// any erase of its text. One update always passes, since it fits a frame, and so does an edit
    /// that one update holds; three kinds of change can be over it: an edit larger than one update
    /// (of many places, or of more than `frame_bytes`), which is made as smaller edits; one that
    /// restores a great many separate pieces of deleted text (its record also holds where each came
    /// from), which is made in several changes; and a request of several parts, which is sent as
    /// smaller ones. The refusal's `over` says by how many bytes, this room counted.
    ///
    /// **A request of several parts whose lengths come to at most `2 * record_bytes / 5 - 128`
    /// always passes this check** (26,843,417 bytes at the default): a host cuts an answer by that
    /// number without trying. Past it the text decides: a part's framing and deletes need no room.
    ///
    /// Not covered: a checkpoint, which holds the whole document, so an erase or a cut can still be
    /// refused for its size.
    ///
    /// The limits in force count, never those a store was written under: to open a store
    /// written under a lower `record_bytes`, raise it here; nothing in the store changes.
    ///
    /// A cut refused for this limit (`MPCE-E1010`) is taken once the document is opened with it
    /// raised to at least the size named. **Keep it raised from then on:** the checkpoint written is
    /// that large, so the document opens only under a limit that large; under the old one its load is
    /// refused (`MPCE-E1083`, naming the size needed), with nothing in the store changed. So is the load
    /// of any document with a record longer than this limit. The same holds for
    /// [`Self::string_bytes_per_op`].
    #[cfg_attr(
        feature = "unstable-history-archive",
        doc = "",
        doc = "On a store that keeps a history archive the size `MPCE-E1010` names holds room for",
        doc = "later purges too, so the checkpoint written is smaller than it, and the document",
        doc = "opens under any limit that holds its records as they are. Keep the limit raised",
        doc = "there too: a purge that needs more than the limit in force is refused, or waits",
        doc = "with its text hidden and still stored (`MPCE-E1089`, naming the size it needs),",
        doc = "until the document is opened with the limit raised to that size."
    )]
    pub record_bytes: usize,
    /// The most bytes one history archive record may take, header to checksum: 64 MiB and 4 KiB.
    /// At least [`Self::record_bytes`] and [`ARCHIVE_SEGMENT_FRAME_OVERHEAD`], so any record a store
    /// holds fits in a segment of its own ([`Self::archive_record_bytes_ok`]).
    #[cfg(feature = "unstable-history-archive")]
    pub archive_record_bytes: usize,
    /// The part size a checkpoint is cut at when it takes several records: each
    /// record, header to checksum, at most this, and at most [`Self::record_bytes`]: 16 MiB.
    /// The engine stores it in the cut, and a load re-splits with the stored value, never this
    /// one, so a changed value affects only new cuts.
    pub checkpoint_part_bytes: usize,
    /// The largest version-vector frame (a kind-2 single form, or a kind-4 "vv range" part),
    /// in bytes: 64 KiB. Requesters cut their vector's parts at, and receivers decode vector
    /// frames under, [`Limits::vv_part_limit`]: the smallest of this, `FLOOR.vv_part_bytes` and
    /// [`Self::frame_bytes`], so at a host whose limits are at least [`Limits::FLOOR`] it is
    /// exactly `FLOOR.vv_part_bytes`, and every such host takes every part any other sends.
    /// The entries in a frame are bounded by its bytes only (2 B each at least).
    pub vv_part_bytes: usize,
}

/// What [`Limits::archive_record_bytes`] holds past [`Limits::record_bytes`], at least: a history
/// archive record's own frame and fields around one store record.
#[cfg(feature = "unstable-history-archive")]
pub const ARCHIVE_SEGMENT_FRAME_OVERHEAD: usize = 4096;

/// The initial bounds. `frame_bytes` and `live_doc_bytes` are placeholders the
/// host must set; the host's own limits are the ones in force.
// the crate itself must still construct the deprecated `agents_per_client_update`
#[allow(deprecated)]
pub const DEFAULT_LIMITS: Limits = Limits {
    frame_bytes: 4_194_304,
    events_per_update: 65_536,
    agents_per_client_update: 1,
    agents_per_relay: 65_536,
    parents_per_event: 16,
    string_bytes_per_op: 4_194_304,
    root_name_bytes: 256,
    nesting_depth: 32,
    live_doc_bytes: 4_194_304,
    alloc_per_input_byte: 64,
    alloc_slack: 4_096,
    base_age_runs: 10_000,
    base_age_secs: 86_400,
    record_bytes: 67_108_864,
    #[cfg(feature = "unstable-history-archive")]
    archive_record_bytes: 67_112_960,
    checkpoint_part_bytes: 16_777_216,
    vv_part_bytes: 65_536,
};

impl Default for Limits {
    /// [`DEFAULT_LIMITS`].
    fn default() -> Self {
        DEFAULT_LIMITS
    }
}

impl Limits {
    /// The interop floor: the least limits every valid
    /// host accepts. A host's limits are valid iff each floored field is at least this one's
    /// ([`Limits::check`]); a document refuses below-floor limits (`MPCE-E985`). The floored
    /// fields:
    /// `frame_bytes` 4 MiB, `events_per_update` 65,536, `agents_per_relay` 64 (a relay batch's
    /// authors) and `vv_part_bytes` 64 KiB. The other fields are [`DEFAULT_LIMITS`]' and are
    /// not a floor; [`Limits::check`] also holds `record_bytes` to `3 * frame_bytes + 4096`.
    pub const FLOOR: Limits = Limits {
        frame_bytes: 4_194_304,
        events_per_update: 65_536,
        agents_per_relay: 64,
        vv_part_bytes: 65_536,
        ..DEFAULT_LIMITS
    };

    /// `Ok` if every floored field is at least [`Limits::FLOOR`]'s and [`Self::record_bytes`] is at
    /// least `3 * frame_bytes + 4096` and [`Self::alloc_per_input_byte`] at least 64, else the first
    /// field below its bound, by name.
    pub const fn check(&self) -> Result<(), &'static str> {
        let f = Limits::FLOOR;
        if self.frame_bytes < f.frame_bytes {
            Err("frame_bytes")
        } else if self.events_per_update < f.events_per_update {
            Err("events_per_update")
        } else if self.agents_per_relay < f.agents_per_relay {
            Err("agents_per_relay")
        } else if self.vv_part_bytes < f.vv_part_bytes {
            Err("vv_part_bytes")
        } else if self.alloc_per_input_byte < LEAST_ALLOC_PER_INPUT_BYTE {
            Err("alloc_per_input_byte")
        } else if self.record_bytes < least_record_bytes(self.frame_bytes) {
            Err("record_bytes")
        } else {
            Ok(())
        }
    }

    /// The version-vector frame size these limits cut at and decode under: the smallest of
    /// [`Self::vv_part_bytes`], `FLOOR.vv_part_bytes` and [`Self::frame_bytes`]
    /// (`FLOOR.vv_part_bytes` exactly at valid limits).
    pub const fn vv_part_limit(&self) -> usize {
        let mut v = self.vv_part_bytes;
        if Limits::FLOOR.vv_part_bytes < v {
            v = Limits::FLOOR.vv_part_bytes;
        }
        if self.frame_bytes < v {
            v = self.frame_bytes;
        }
        v
    }

    /// The bounds a store's log record body decodes under, and a request of several parts is
    /// checked under: these, with only the cut bounds
    /// ([`Self::frame_bytes`], [`Self::events_per_update`], [`Self::agents_per_relay`]) lifted to
    /// the record's bound (the larger of [`Self::record_bytes`] and `frame_bytes`). One request is
    /// one record, so a log record may hold what one update can't. The allocation budget per input
    /// byte, `record_bytes` itself and every other bound are unchanged.
    pub const fn record_limits(&self) -> Limits {
        let bound = if self.record_bytes > self.frame_bytes {
            self.record_bytes
        } else {
            self.frame_bytes
        };
        let count = if bound > u32::MAX as usize {
            u32::MAX
        } else {
            bound as u32
        };
        self.with_frame_bytes(bound)
            .with_events_per_update(count)
            .with_agents_per_relay(count)
    }

    /// This bound with [`Self::vv_part_bytes`] set to `v`.
    pub const fn with_vv_part_bytes(mut self, v: usize) -> Self {
        self.vv_part_bytes = v;
        self
    }

    /// This bound with [`Self::frame_bytes`] set to `v`.
    pub const fn with_frame_bytes(mut self, v: usize) -> Self {
        self.frame_bytes = v;
        self
    }

    /// This bound with [`Self::events_per_update`] set to `v`.
    pub const fn with_events_per_update(mut self, v: u32) -> Self {
        self.events_per_update = v;
        self
    }

    /// This bound with [`Self::agents_per_client_update`] set to `v`. **Deprecated**, as that
    /// field: not enforced in this release.
    #[deprecated(
        note = "not enforced: a client update may carry only the client's own agent; the engine refuses a new run of any other agent (E177)"
    )]
    // the setter writes the deprecated field
    #[allow(deprecated)]
    pub const fn with_agents_per_client_update(mut self, v: u32) -> Self {
        self.agents_per_client_update = v;
        self
    }

    /// This bound with [`Self::agents_per_relay`] set to `v`.
    pub const fn with_agents_per_relay(mut self, v: u32) -> Self {
        self.agents_per_relay = v;
        self
    }

    /// This bound with [`Self::parents_per_event`] set to `v`.
    pub const fn with_parents_per_event(mut self, v: u32) -> Self {
        self.parents_per_event = v;
        self
    }

    /// This bound with [`Self::string_bytes_per_op`] set to `v`.
    pub const fn with_string_bytes_per_op(mut self, v: usize) -> Self {
        self.string_bytes_per_op = v;
        self
    }

    /// This bound with [`Self::root_name_bytes`] set to `v`.
    pub const fn with_root_name_bytes(mut self, v: usize) -> Self {
        self.root_name_bytes = v;
        self
    }

    /// This bound with [`Self::nesting_depth`] set to `v`.
    pub const fn with_nesting_depth(mut self, v: u32) -> Self {
        self.nesting_depth = v;
        self
    }

    /// This bound with [`Self::live_doc_bytes`] set to `v`.
    pub const fn with_live_doc_bytes(mut self, v: usize) -> Self {
        self.live_doc_bytes = v;
        self
    }

    /// This bound with [`Self::alloc_per_input_byte`] set to `v`.
    pub const fn with_alloc_per_input_byte(mut self, v: usize) -> Self {
        self.alloc_per_input_byte = v;
        self
    }

    /// This bound with [`Self::alloc_slack`] set to `v`.
    pub const fn with_alloc_slack(mut self, v: usize) -> Self {
        self.alloc_slack = v;
        self
    }

    /// This bound with [`Self::base_age_runs`] set to `v`.
    pub const fn with_base_age_runs(mut self, v: u64) -> Self {
        self.base_age_runs = v;
        self
    }

    /// This bound with [`Self::base_age_secs`] set to `v`.
    pub const fn with_base_age_secs(mut self, v: u64) -> Self {
        self.base_age_secs = v;
        self
    }

    /// This bound with [`Self::record_bytes`] set to `v`.
    pub const fn with_record_bytes(mut self, v: usize) -> Self {
        self.record_bytes = v;
        // the archive reader takes any record this store can hold
        #[cfg(feature = "unstable-history-archive")]
        if !self.archive_record_bytes_ok() {
            self.archive_record_bytes = v.saturating_add(ARCHIVE_SEGMENT_FRAME_OVERHEAD);
        }
        self
    }

    /// This bound with [`Self::archive_record_bytes`] set to `v`; `None` below
    /// [`Self::record_bytes`] and [`ARCHIVE_SEGMENT_FRAME_OVERHEAD`].
    #[cfg(feature = "unstable-history-archive")]
    pub const fn with_archive_record_bytes(mut self, v: usize) -> Option<Self> {
        self.archive_record_bytes = v;
        if self.archive_record_bytes_ok() {
            Some(self)
        } else {
            None
        }
    }

    /// Whether a record at [`Self::record_bytes`] fits in an archive record of its own.
    #[cfg(feature = "unstable-history-archive")]
    pub const fn archive_record_bytes_ok(&self) -> bool {
        self.archive_record_bytes
            >= self
                .record_bytes
                .saturating_add(ARCHIVE_SEGMENT_FRAME_OVERHEAD)
    }

    /// This bound with [`Self::checkpoint_part_bytes`] set to `v`.
    pub const fn with_checkpoint_part_bytes(mut self, v: usize) -> Self {
        self.checkpoint_part_bytes = v;
        self
    }
}
