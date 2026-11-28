//! Who may author what an update carries: [`Admission`], the argument of the multi-writer
//! admission surface. Public (as `admit::Admission`) only with the `unstable-multi-writer`
//! feature; without it the crate keeps it for its own load path (a stored record is checked as a
//! relay) and its own tests.

use crate::AgentId;

/// Who may author what an update carries.
///
/// Hosts build it through [`Admission::client`] and [`Admission::relay`], and match it with a
/// wildcard arm: the enum is `#[non_exhaustive]`, so a later variant never breaks a host build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Admission {
    /// From one client connection that owns `agent`: every **new** event must be `agent`'s;
    /// events of other agents are accepted only when this replica already holds
    /// them byte for byte: a resend is a no-op, and a resent purged event is dropped as known.
    /// A known ID above S with different content is
    /// equivocation; below S it is held whatever it says.
    /// One agent per client update: the graph's
    /// authorship check (graph/check.rs:396-401, step 4) refuses a **new** run of any other agent,
    /// `MPCE-E177 foreign_agent`; whether the other runs are known resends is the graph's decision.
    /// The decoder doesn't count authors for a client: no code reads
    /// `Limits::agents_per_client_update` (row `a2_client_update_authors_bound`).
    Client {
        /// The agent the connection owns.
        agent: AgentId,
    },
    /// From another replica **the host itself runs** (its own replicas, a merge from its own
    /// branch replica): events already admitted once, at this host, under its hook. Any agents,
    /// up to `Limits::agents_per_relay`.
    /// **Only the host may choose it**: an `Admission` is an argument the host
    /// passes to `check_update`, never a field of the update's bytes, so no client update or
    /// other host's update can claim it. Anything from outside the host is
    /// [`Admission::Client`] (or [`Admission::Peer`], refused until rule C has an answer).
    Relay,
    /// From a replica **outside** the host (a peer host, a federated server): any agents, up
    /// to `Limits::agents_per_relay`, checked exactly as a relay is **and by the schema hook**
    /// (`OpOrigin::Peer`).
    ///
    /// **Refused outside the crate until rule C has an answer**: a peer
    /// can hold a different S than the host. Outside this crate the variant can't
    /// be constructed (`#[non_exhaustive]`) and `Admission::peer` isn't public; a test-only
    /// Cargo feature (never in a release build) opens both for the crate's own probes.
    ///
    /// The doc tests are the row (with the `unstable-multi-writer` feature, which makes this type
    /// public): the public path compiles for a relay, and neither form of a peer does, from
    /// outside the crate.
    #[cfg_attr(
        feature = "unstable-multi-writer",
        doc = "```\nlet _relay = kessel_crdt::admit::Admission::relay();\n```\n\n```compile_fail\nlet _peer = kessel_crdt::admit::Admission::peer();\n```\n\n```compile_fail\nlet _peer = kessel_crdt::admit::Admission::Peer;\n```"
    )]
    #[non_exhaustive]
    Peer,
}

impl Admission {
    /// An update from one client connection that owns `agent`.
    #[cfg(feature = "unstable-multi-writer")]
    pub const fn client(agent: AgentId) -> Self {
        Admission::Client { agent }
    }

    /// An update from a replica the host itself runs (fully checked; the schema hook is not
    /// asked again: see [`Admission::Relay`]). Host-only.
    #[cfg(feature = "unstable-multi-writer")]
    pub const fn relay() -> Self {
        Admission::Relay
    }

    /// [`Admission::peer`], crate-only.
    #[allow(dead_code)]
    pub(crate) const fn peer() -> Self {
        Admission::Peer
    }
}
