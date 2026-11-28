//! What the resident-state audit found.
//!
//! The audit replays a deterministic sample of documents from the store, off the apply path,
//! on a snapshot, and compares the resident merge state, the visible projection and
//! `winner()` for each touched element. On a mismatch the store wins: the resident state is
//! rebuilt and a finding is queued for the host. A finding holds IDs only, never content.

use crate::{EventId, Version};

/// One mismatch the audit found and repaired.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditFinding {
    /// The frontier compared.
    pub frontier: Version,
    /// What differed.
    pub what: AuditKind,
    /// The first differing element or event, by ID.
    pub first: Option<EventId>,
}

/// Which part of the state differed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AuditKind {
    /// The resident set above S.
    Resident,
    /// The visible projection (text, live order, values).
    Visible,
    /// A `winner()` answer.
    Winner,
    /// The run-length ID index (positions, anchors, blame).
    Index,
}
