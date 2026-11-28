//! Peer-misbehaviour signals: what a replica can tell about a sender beyond
//! the verdict. A signal is not a verdict: the update's verdict and the document's state never depend
//! on it, and two replicas holding the same state may raise different signals for the same bytes
//! (one may hold what the other compacted). The host may rate-limit or disconnect the connection the
//! update came from by its own policy. Signals come back from the call that checked the update
//! (`engine::CheckedUpdate::peer_signals`, [`crate::change::Change::peer_signals`]), so the
//! connection is the host's own; the engine keeps no queue and no state for them.

use crate::IdRun;

/// One peer-misbehaviour signal (raised only with `unstable-multi-writer`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PeerSignal {
    /// A resend below S whose run differs from the run this replica holds (content, structure or
    /// boundaries, whichever it can compare): "content differs from the held run". Below S the run is
    /// held whatever the update says of it, and never refused;
    /// `Meter::refused_resend_below_s` counts the same runs. `run` is the agent and the run as the
    /// update sent them (for a whole compacted prefix compared against its digest chain, the prefix).
    ResendDiffersBelowS {
        /// The run, as sent.
        run: IdRun,
    },
}
