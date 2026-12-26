//! What the archive scan of a purge hands to the build of the purged live generation.

use crate::codec::AnchorExt;
use crate::Canonical;

/// The archive after a purge's scan: its purge seal, and what the new record 0 names.
pub(crate) struct ScannedArchive {
    /// The purge seal, for the index after the archive's last record.
    pub(crate) seal: Canonical,
    /// The anchor of the purged archive, the seal counted.
    pub(crate) anchor: AnchorExt,
    /// The archived records the purge rewrote.
    pub(crate) rewritten: u64,
}
