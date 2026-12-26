//! The host's side of the history archive: [`ArchiveStore`], where a document's sealed `0x08`
//! records are kept. The engine does no file or database I/O; it reads through this trait as it
//! reads a live store through `history::RecordSource`.

use crate::Canonical;

/// The dense index, from 0, of a sealed `0x08` record in a document's [`ArchiveStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchiveIndex(pub u64);

/// What [`ArchiveStore::list_segments`] says of one record. Its content and subtype are never
/// trusted until the engine has decoded it and verified its MAC.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveEntryMeta {
    /// The record's index.
    pub index: ArchiveIndex,
    /// The record's length in bytes.
    pub byte_len: u64,
}

impl ArchiveEntryMeta {
    /// An entry, from a host's own index and length.
    pub const fn new(index: ArchiveIndex, byte_len: u64) -> Self {
        Self { index, byte_len }
    }
}

/// The host's own storage failed. It has no refusal code: it says nothing about the document.
///
/// - It never carries document content: put no text, value, key or secret in it.
/// - After a WRITE that failed (an append, a replace, a truncation, a delete) the host doesn't go on
///   with what it has in memory: it drops the document and the archive and opens them again from
///   its storage, as after a crash.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchiveStoreError {
    /// The persistence under it failed (a transaction, an I/O error, a full disk).
    Io(String),
    /// A write named another index than the archive's: past its end, or a gap; or a purge was made
    /// for an archive of another length.
    IndexMismatch {
        /// The index the store would have taken.
        expected: ArchiveIndex,
        /// The index it was given.
        got: ArchiveIndex,
    },
}

impl ArchiveStoreError {
    /// [`ArchiveStoreError::Io`] with the host's message.
    pub fn io(msg: impl Into<String>) -> Self {
        Self::Io(msg.into())
    }

    /// [`ArchiveStoreError::IndexMismatch`].
    pub const fn index_mismatch(expected: ArchiveIndex, got: ArchiveIndex) -> Self {
        Self::IndexMismatch { expected, got }
    }
}

impl std::fmt::Display for ArchiveStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(m) => write!(f, "the archive store failed: {m}"),
            Self::IndexMismatch { expected, got } => write!(
                f,
                "the archive store takes index {} next, not {}",
                expected.0, got.0
            ),
        }
    }
}

impl std::error::Error for ArchiveStoreError {}

/// Where a host keeps one document's sealed `0x08` archive records.
///
/// As with `RecordSource`, a method added later has a default body, so a host's implementation
/// keeps compiling.
///
/// **One writer at a time.** A record's index is inside its MAC, so a record sealed for index `i`
/// is valid nowhere else. A cut may write its pieces ahead of the switch that makes them count;
/// while it does, they hold the indexes from the live store's anchor on. Any other archive write
/// (another cut, a merge, a conflict branch, a purge) must wait for that cut to switch, or cancel
/// it and take its pieces back with [`ArchiveStore::truncate_tail`] first. A host that stores
/// records written meanwhile has an archive that is refused.
pub trait ArchiveStore {
    /// How many sealed records are stored (`0..len()`).
    fn len(&self) -> u64;

    /// The bytes of all stored records, O(1), reading none of them.
    fn byte_len(&self) -> u64;

    /// Whether no record is stored.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Every stored record's index and length, in strictly ascending index order.
    fn list_segments(&self) -> Result<Vec<ArchiveEntryMeta>, ArchiveStoreError>;

    /// The record's bytes as stored, or `None` past the end.
    fn read_segment(&self, index: ArchiveIndex) -> Result<Option<Vec<u8>>, ArchiveStoreError>;

    /// [`ArchiveStore::read_segment`] without the copy, for a host that holds the bytes. The same
    /// bytes exactly.
    fn read_segment_cow(
        &self,
        index: ArchiveIndex,
    ) -> Result<Option<std::borrow::Cow<'_, [u8]>>, ArchiveStoreError> {
        self.read_segment(index)
            .map(|opt| opt.map(std::borrow::Cow::Owned))
    }

    /// Append one sealed record at index `self.len()`, verbatim, and return that index. A gap or
    /// an overwrite is [`ArchiveStoreError::IndexMismatch`].
    fn append_sealed(&mut self, record: &Canonical) -> Result<ArchiveIndex, ArchiveStoreError>;

    /// Replace the record at `index < self.len()`, during a purge of the archive.
    ///
    /// A record's MAC names no other record, so a purge rewrites only the records that held purged
    /// content, one at a time. Every replacement of a purge, the purge seal appended after them
    /// and the live store's purged generation must become durable together, or none of them.
    fn replace_sealed(
        &mut self,
        index: ArchiveIndex,
        record: &Canonical,
    ) -> Result<(), ArchiveStoreError>;

    /// The records a purge rewrote, in strictly ascending index order, then the purge seal
    /// ([`ArchiveStore::append_sealed`]).
    ///
    /// `expected_len` is how many records the archive held when the purge was made. It is checked
    /// first: an archive of any other length is [`ArchiveStoreError::IndexMismatch`] (the archive's
    /// end, and `expected_len`), with nothing written. A cut that appended meanwhile is caught
    /// here.
    ///
    /// Then each replacement is an [`ArchiveStore::replace_sealed`] of the record at its index: a
    /// purge never adds a record but its seal. An index at the archive's end or past it is
    /// [`ArchiveStoreError::IndexMismatch`] (the archive's end, and the index given), with the
    /// replacements before it already written (a failed write: the host reopens).
    ///
    /// **One lock.** The host takes the write lock (or transaction) it takes for
    /// [`ArchiveStore::append_sealed`] and holds it across the whole call, from the length check to
    /// the seal, so no append lands between them. An implementation of its own makes the same check
    /// first, under that lock.
    fn purge_segments(
        &mut self,
        expected_len: ArchiveIndex,
        dirty_replacements: &[(ArchiveIndex, Canonical)],
        purge_seal: &Canonical,
    ) -> Result<(), ArchiveStoreError> {
        if self.len() != expected_len.0 {
            let end = ArchiveIndex(self.len());
            return Err(ArchiveStoreError::index_mismatch(end, expected_len));
        }
        for (idx, rec) in dirty_replacements {
            let end = self.len();
            if idx.0 >= end {
                return Err(ArchiveStoreError::index_mismatch(ArchiveIndex(end), *idx));
            }
            self.replace_sealed(*idx, rec)?;
        }
        let _ = self.append_sealed(purge_seal)?;
        Ok(())
    }

    /// Cut the archive back to its first `keep_len` records (`keep_len <= self.len()`) and drop any
    /// torn bytes after them.
    ///
    /// Called only for what ONE unfinished cut left past the live store's anchor: the first extra
    /// record is a segment that starts with the live store's record 0, every one after it
    /// continues it, the last may be torn, and every whole store record in them equals the live
    /// store's record at the same place. Any other leftover is refused (`MPCE-E1045`) and the
    /// archive keeps its bytes. The one other call is [`super::HistoryArchive::drop_unreadable_tail`],
    /// which the host makes itself. A host never trims on a wider rule of its own: leftovers may be a
    /// newer archive beside an old live backup, and hold changes nothing else has.
    fn truncate_tail(&mut self, keep_len: u64) -> Result<(), ArchiveStoreError>;

    /// Delete every record of this document. Called only when the document itself is deleted or
    /// its whole space wiped.
    fn delete_all(&mut self) -> Result<(), ArchiveStoreError>;
}
