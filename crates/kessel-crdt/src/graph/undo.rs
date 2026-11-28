//! A commit fault (`MPCE-E990`) poisons a document after the store's append took the change, and
//! the host's records never get it. A poisoned document's history reads (`version`,
//! `version_vector`, `next_seq`, `applied_through`, `doc_bytes`, `unsettled_*`) name the state
//! before the call, the one a reload of the host's records reaches. Nothing is rolled back: the
//! store keeps what the append wrote, and the reads undo it in a copy.
//!
//! - The store arms the log just before an edit's or an apply's append ([`FrontierUndo::arm`]):
//!   the apply position and the store's counters then, all `Copy`.
//! - While armed, `Graph::push_run` notes each frontier change it makes, exactly as made: a parent
//!   it removed (`BTreeSet::remove` said it was there) and the tip it inserted, with the run's start
//!   (its agent's next seq before it). No second model of the frontier rule.
//! - Every success and every refusal disarms it ([`FrontierUndo::disarm`]): empty, the spill freed.
//!   A commit fault does nothing to it, so a poisoned document keeps the log of its last append.
//!
//! Cost: O(1) per frontier change the append already makes; no allocation for an append of at most
//! [`INLINE`] changes, else one spill allocation, freed at the commit's end. Local fault bookkeeping:
//! never replicated, never stored, in no digest (its `Debug` prints nothing of it).

use super::RawId;
use crate::codec::id::ApplyPos;
use std::collections::BTreeSet;

/// The frontier changes kept inline; more spill to a vector.
pub(crate) const INLINE: usize = 8;

/// One frontier change an append made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrontierOp {
    /// A parent the run named, removed from the frontier (it was there).
    Removed(RawId),
    /// A run's last event, inserted; `start`: the run's first seq, its agent's next seq before it.
    Inserted { tip: RawId, start: u64 },
}

const EMPTY: FrontierOp = FrontierOp::Removed(RawId::new(0, 0));

/// Per agent that wrote, its next seq, sorted by agent (`Graph::version_vector`).
pub(crate) type NextSeqs = Vec<(u64, u64)>;

/// The store's counters before the append.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StorePre {
    pub(crate) doc_bytes: u64,
    pub(crate) log_count: u64,
    pub(crate) settled_through: u64,
    pub(crate) runs_taken: u64,
    pub(crate) runs_settled: u64,
}

/// The log (module docs).
#[derive(Clone)]
pub(crate) struct FrontierUndo {
    armed: bool,
    applied: ApplyPos,
    store: StorePre,
    len: usize,
    inline: [FrontierOp; INLINE],
    spill: Vec<FrontierOp>,
}

impl Default for FrontierUndo {
    fn default() -> Self {
        FrontierUndo {
            armed: false,
            applied: ApplyPos::ZERO,
            store: StorePre::default(),
            len: 0,
            inline: [EMPTY; INLINE],
            spill: Vec::new(),
        }
    }
}

/// Local fault bookkeeping: nothing of it in a `Debug` a digest might read.
impl std::fmt::Debug for FrontierUndo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FrontierUndo")
    }
}

impl FrontierUndo {
    /// Arm for one append: the apply position and the store's counters before it. Debug builds check
    /// that the last commit left the log clear (every success and refusal disarms it).
    pub(crate) fn arm(&mut self, applied: ApplyPos, store: StorePre) {
        debug_assert!(
            self.is_clear(),
            "UNDO-LOG-LEFT-ARMED: an append's undo log was left armed or holding changes (every \
             success and refusal disarms it)"
        );
        self.armed = true;
        self.applied = applied;
        self.store = store;
        self.len = 0;
    }

    /// Empty and unarmed, the spill freed: after every success and every refusal.
    pub(crate) fn disarm(&mut self) {
        self.armed = false;
        self.len = 0;
        if self.spill.capacity() > 0 {
            self.spill = Vec::new();
        }
    }

    /// Whether the log is unarmed, empty and holds no spill.
    pub(crate) fn is_clear(&self) -> bool {
        !self.armed && self.len == 0 && self.spill.capacity() == 0
    }

    /// Note a frontier change (only while armed).
    #[inline]
    pub(crate) fn note(&mut self, op: FrontierOp) {
        if !self.armed {
            return;
        }
        match self.inline.get_mut(self.len) {
            Some(slot) => *slot = op,
            None => {
                // the first spill takes room for two inline logs at once (one allocation for an
                // append of up to 3 x INLINE changes: a fold of 17 heads makes about 20)
                if self.spill.capacity() == 0 {
                    self.spill.reserve(2 * INLINE);
                }
                self.spill.push(op);
            }
        }
        self.len += 1;
    }

    /// The changes noted, in order.
    fn ops(&self) -> impl DoubleEndedIterator<Item = &FrontierOp> {
        let n = self.len.min(INLINE);
        self.inline
            .get(..n)
            .unwrap_or(&[])
            .iter()
            .chain(self.spill.iter())
    }

    /// The frontier before the append: `post` with the noted changes undone, last first.
    pub(crate) fn frontier_before(&self, post: &BTreeSet<RawId>) -> BTreeSet<RawId> {
        let mut f = post.clone();
        for op in self.ops().rev() {
            match *op {
                FrontierOp::Removed(p) => {
                    f.insert(p);
                }
                FrontierOp::Inserted { tip, .. } => {
                    f.remove(&tip);
                }
            }
        }
        f
    }

    /// `agent`'s next seq before the append: the start of its first run the append took, else
    /// `post` (it took none of its runs).
    pub(crate) fn next_seq_before(&self, agent: u64, post: u64) -> u64 {
        self.ops()
            .find_map(|op| match *op {
                FrontierOp::Inserted { tip, start } if tip.agent == agent => Some(start),
                _ => None,
            })
            .unwrap_or(post)
    }

    /// The version vector before the append, from `post` (per agent that wrote, its next seq): each
    /// agent's next seq set back, and an agent whose first run the append took dropped.
    pub(crate) fn vector_before(&self, post: NextSeqs) -> NextSeqs {
        post.into_iter()
            .map(|(a, n)| (a, self.next_seq_before(a, n)))
            .filter(|&(_, n)| n > 0)
            .collect()
    }

    /// The apply position before the append.
    pub(crate) fn applied_before(&self) -> ApplyPos {
        self.applied
    }

    /// The store's counters before the append.
    pub(crate) fn store_before(&self) -> StorePre {
        self.store
    }
}
