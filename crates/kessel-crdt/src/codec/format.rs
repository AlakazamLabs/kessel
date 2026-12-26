//! The store record format and the wire frame magic.
//!
//! A document's store bytes are a **sequence of records**.
//! **The host owns records**: it chooses when
//! to compact, where to cut a checkpoint and how records group into its transactions.
//!
//! - Every record starts with a [`RecordHeader`] and ends with a checksum, so a torn or
//!   corrupt record is refused, never mis-parsed, and any prefix of a valid sequence loads to
//!   the state at that prefix's frontier.
//! - **Structure and content are separate sections**: event structure (IDs,
//!   parents, lamport, lengths, positions, agent) in [`SectionKind::Structure`], inserted
//!   text and values in [`SectionKind::Content`]. A purge drops content without re-encoding
//!   structure, and a purged run has its own canonical encoding (a length and a `purged`
//!   flag; no content, no content hash), so `encode(decode(b)) == b` holds for purged stores.
//! - The log is append-only except for purge compaction.

/// Store record magic.
pub const STORE_MAGIC: [u8; 4] = *b"MPCE";

/// Wire frame magic: the sync protocol's frames (frozen format bytes).
pub const WIRE_MAGIC: [u8; 4] = *b"MPCS";

/// Engine name stamped in every record header and reported to the host for its
/// per-document engine stamp.
pub const ENGINE_NAME: [u8; 4] = *b"mpce";

/// The store format this build writes, and the only one it reads: a record of any other format
/// is refused (`MPCE-E560`). Every later 0.0.x release keeps a reader for store format 1 and wire
/// version 2.
pub const STORE_FORMAT: u16 = 1;

/// The header every record starts with: the magic bytes [`STORE_MAGIC`], the format
/// (u16), the engine name bytes [`ENGINE_NAME`] and the epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordHeader {
    /// [`STORE_MAGIC`].
    pub magic: [u8; 4],
    /// [`STORE_FORMAT`] when written by this build.
    pub format: u16,
    /// [`ENGINE_NAME`].
    pub engine: [u8; 4],
    /// The store's incarnation epoch.
    pub epoch: crate::codec::id::Epoch,
}

/// What a record holds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordKind {
    /// Run-length-encoded events, appended as changes are applied.
    Log,
    /// A checkpoint of the document's state.
    Checkpoint,
    /// A purge's compaction marker: which earlier records were rewritten.
    Compaction,
    /// The store header: record 0 of every record sequence, and
    /// nowhere else. Its record header's epoch is the store's current incarnation; its body
    /// is a [`StoreHeader`].
    Header,
    /// A checkpoint's part record (kind `0x05`): record 1 + i of a checkpoint
    /// that takes several records.
    CheckpointPart,
    /// A stamped log record (kind `0x06`, stores with [`FEATURE_REQUIRED_STAMPED_LOG`]).
    StampedLog,
    /// An S record (kind `0x07`, stores with [`FEATURE_REQUIRED_STAMPED_LOG`]).
    Stable,
    /// A history archive record (kind `0x08`), valid only in an archive.
    #[cfg(feature = "unstable-history-archive")]
    Archive,
    /// A purge in progress (kind `0x09`), valid only in a live store whose history archive has
    /// started.
    #[cfg(feature = "unstable-history-archive")]
    PurgePending,
}

/// A record's sections.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionKind {
    /// IDs, parents, lamport, lengths, positions, agents, provenance.
    Structure,
    /// Inserted text and values. A purged run keeps its length and a `purged` flag here.
    Content,
    /// Opaque host metadata per change, kept beside the change.
    ChangeMeta,
}

/// Where a record sits in a document's record sequence: its index from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordIndex(pub u64);

/// Feature bits a reader must know to read the store: a set bit this build doesn't know means
/// the records may use a layout it can't read, so the store is refused as newer
/// (`MPCE-E560`) before any later record is decoded. This build knows bit 0 (an engine-internal
/// bit, never written by a published build), [`FEATURE_REQUIRED_STAMPED_LOG`],
/// [`CHECKPOINT_FLOOR`] and bit 5 (structured roots, an engine-internal bit); bit 1 is reserved,
/// not known. The set only ever grows: bit 0 stays in it in every later
/// version.
#[cfg(not(feature = "unstable-history-archive"))]
pub const FEATURES_REQUIRED_KNOWN: u64 = crate::codec::engine_internal::ckpt::CHECKPOINT_LIST_MAP
    | FEATURE_REQUIRED_STAMPED_LOG
    | CHECKPOINT_FLOOR
    | crate::codec::engine_internal::STRUCTURED_ROOTS;
#[cfg(feature = "unstable-history-archive")]
const ARCHIVE_TREE_ROOTS: u64 = 0;
/// As above, with bit 6 ([`FEATURE_REQUIRED_HISTORY_ARCHIVE`]): the history archive's build, with
/// bit 1 too when the tree's feature is on. A build without it refuses a store holding bit 6 at
/// record 0 (`MPCE-E560`).
#[cfg(feature = "unstable-history-archive")]
pub const FEATURES_REQUIRED_KNOWN: u64 = crate::codec::engine_internal::ckpt::CHECKPOINT_LIST_MAP
    | FEATURE_REQUIRED_STAMPED_LOG
    | CHECKPOINT_FLOOR
    | crate::codec::engine_internal::STRUCTURED_ROOTS
    | ARCHIVE_TREE_ROOTS
    | FEATURE_REQUIRED_HISTORY_ARCHIVE;

/// Required feature bit 2, **reserved** for the origin mark of a store created from a state
/// transfer. Reserved means
/// it isn't in [`FEATURES_REQUIRED_KNOWN`], so this build sets it nowhere and refuses a store
/// holding it (`MPCE-E560`). State transfer puts it to use.
pub const FEATURE_REQUIRED_FRAME_BORN: u64 = 1 << 2;

/// Required feature bit 3: a stamped-log
/// store. Its log records are stamped log records (kind `0x06`, each naming its S record and
/// carrying a chained MAC) and its S records (kind `0x07`) hold every S the admitter set; a plain
/// log record (`0x01`) in it is refused (`MPCE-E577`), as is a `0x06` or `0x07` record in a store
/// without it. Every store this build creates sets it.
pub const FEATURE_REQUIRED_STAMPED_LOG: u64 = 1 << 3;

/// Required feature bit 4: the store's checkpoint is written in the graph section's version 2
/// (the floor of tiered agents), so an engine that reads only version 1 refuses the store at
/// record 0 (`MPCE-E560`) rather than at record 1. Every store this build creates carries it
/// from creation, and every cut's header sets it; this build reads both versions.
pub const CHECKPOINT_FLOOR: u64 = 1 << 4;

/// Header extension tag 2: the archive anchor ([`crate::codec::AnchorExt`]), there when bit 6 is set.
#[cfg(feature = "unstable-history-archive")]
pub const HEADER_EXT_ARCHIVE_ANCHOR: u64 = 2;

/// Required feature bit 6 (feature `unstable-history-archive` only): the store keeps its older
/// history in a history archive. A cut's new record 0 sets it when the host turns archiving on
/// (`kessel-crdt`'s `Config::with_history_archive`), and every later cut of the store keeps it; a
/// fork at an earlier version (a new lineage) drops it. A build without the feature doesn't know
/// it, so it refuses such a store at record 0 (`MPCE-E560`). The anchor that goes with it (header
/// extension 2: the segment count, end and MAC) is the archive's next piece.
#[cfg(feature = "unstable-history-archive")]
pub const FEATURE_REQUIRED_HISTORY_ARCHIVE: u64 = 1 << 6;

/// Feature bits a reader may ignore: a set bit this build doesn't know is kept as it is and
/// written back unchanged (the store preserves what it doesn't understand). Format 1 defines
/// none.
pub const FEATURES_OPTIONAL_KNOWN: u64 = 0;

/// At most this many [`HeaderExt`] entries in a store header.
pub const MAX_HEADER_EXTS: usize = 16;

/// At most this many bytes in one [`HeaderExt`] value.
pub const MAX_HEADER_EXT_BYTES: usize = 256;

/// The store header's body: what record 0 carries beyond its [`RecordHeader`] (magic,
/// format, engine and the store's incarnation epoch).
///
/// Byte layout:
/// `required varint | optional varint | key_check bytes[32] | secret_check bytes[32] | [nonce bytes[16]] | ext_count count (≤ 16) | (tag js | value str-of-bytes)*`,
/// tags strictly ascending, each value 1..=[`MAX_HEADER_EXT_BYTES`] bytes. The nonce is there
/// only when `required` has [`FEATURE_REQUIRED_STAMPED_LOG`] (a reader reads it only then).
///
/// - **`required`**: feature bits a reader must know ([`FEATURES_REQUIRED_KNOWN`]). An unknown
///   one is the store being newer than the reader (`MPCE-E560`): a later engine sets one when
///   it writes something an older one would misread (a new section, a new record kind).
/// - **`optional`**: feature bits a reader may ignore ([`FEATURES_OPTIONAL_KNOWN`]); unknown
///   ones are preserved.
/// - **`key_check`**: the store's keyed check value: a keyed hash, under the
///   document's digest key, of a fixed label, so a load under another key is refused
///   (`MPCE-E571`) from the first record; an all-zero value is a malformed header
///   (`MPCE-E563`). `kessel-crdt` computes and checks it; to the codec it is 32 opaque bytes. It
///   holds no content.
/// - **`secret_check`**: the store's secret's check value, derived from
///   the document's digest key and the store's secret, so a load under another secret is refused
///   (`MPCE-E571`) from the first record, on a log-only store too. `kessel-crdt` computes and checks
///   it; to the codec it is 32 opaque bytes. It reveals nothing about the secret.
/// - **`nonce`** (stamped-log stores only, [`FEATURE_REQUIRED_STAMPED_LOG`]): 16 bytes the host mints when
///   the store is created, so two stores under the same key and secret
///   have different record 0s and so different link chains: a record of one never verifies in the
///   other. `kessel-crdt` takes it from its caller and refuses an all-zero or key-equal one (it draws
///   no randomness); to the codec it is 16 opaque bytes. Not encoded (and all zero)
///   in a header without that bit.
/// - **`ext`**: opaque, bounded entries a later engine may add to the header. This build
///   defines tag 1, the cut generation (16 bytes `kessel-crdt` writes in a checkpoint's record 0,
///   so no record of an earlier generation verifies in the store it opens): written, never
///   required to be read. It keeps every entry byte for byte and writes it back unchanged (the
///   store preserves unknown fields), and interprets none. A later field that must not be
///   ignored comes with a `required` bit instead.
///
/// `#[non_exhaustive]`: build it with [`StoreHeader::new`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct StoreHeader {
    /// Feature bits a reader must know.
    pub required: u64,
    /// Feature bits a reader may ignore (kept as they are).
    pub optional: u64,
    /// The keyed check value of the document's digest key (computed by `kessel-crdt`).
    pub key_check: [u8; 32],
    /// The store's secret's check value (all zero: none, refused at a load).
    pub secret_check: [u8; 32],
    /// The store's nonce (stamped-log stores; encoded only with [`FEATURE_REQUIRED_STAMPED_LOG`]).
    pub nonce: [u8; 16],
    /// Opaque header extensions, strictly ascending by tag (kept as they are).
    pub ext: Vec<HeaderExt>,
}

impl StoreHeader {
    /// A header with no feature bits, no extensions, an all-zero nonce and an all-zero check
    /// value (which `kessel-crdt` replaces with the document key's).
    pub const fn new() -> StoreHeader {
        StoreHeader {
            required: 0,
            optional: 0,
            key_check: [0; 32],
            secret_check: [0; 32],
            nonce: [0; 16],
            ext: Vec::new(),
        }
    }

    /// With this key check value.
    pub fn with_key_check(mut self, check: [u8; 32]) -> Self {
        self.key_check = check;
        self
    }

    /// With this secret check value.
    pub fn with_secret_check(mut self, check: [u8; 32]) -> Self {
        self.secret_check = check;
        self
    }

    /// With this nonce (encoded only when the required bits hold [`FEATURE_REQUIRED_STAMPED_LOG`]).
    pub fn with_nonce(mut self, nonce: [u8; 16]) -> Self {
        self.nonce = nonce;
        self
    }

    /// With these required feature bits.
    pub fn with_required(mut self, bits: u64) -> Self {
        self.required = bits;
        self
    }

    /// With these optional feature bits.
    pub fn with_optional(mut self, bits: u64) -> Self {
        self.optional = bits;
        self
    }

    /// With these extensions (strictly ascending by tag; the encoder refuses others).
    pub fn with_ext(mut self, ext: Vec<HeaderExt>) -> Self {
        self.ext = ext;
        self
    }

    /// The required feature bits this build doesn't know (non-zero: the store is newer).
    pub const fn unknown_required(&self) -> u64 {
        self.required & !FEATURES_REQUIRED_KNOWN
    }
}

/// One opaque store-header extension: a tag and 1..=[`MAX_HEADER_EXT_BYTES`] bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HeaderExt {
    /// Its tag (JS-safe; strictly ascending within a header).
    pub tag: u64,
    /// Its bytes, never interpreted by this build.
    pub value: Vec<u8>,
}
