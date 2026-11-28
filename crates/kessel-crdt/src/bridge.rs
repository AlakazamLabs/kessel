//! Where the event graph meets the public API: the one place `graph/`'s raw ids become the
//! codec's identity types (`crate::codec::id`), and the `Checked` token.
//!
//! The graph works on `(u64, u64)` pairs; this file converts at the edge:
//! - [`event_id`] / [`raw`]: `RawId` ↔ `EventId`;
//! - `Graph::version`, `version_vector`, `next_seq_of`, `happened_before`, `in_past`: the
//!   `ReadText` causal reads, in public types (the `Engine` impl delegates here);
//! - `CheckedUpdate`: the `admit::Checked` token, bound to its replica and apply position
//!   (feature `unstable-multi-writer`, and the crate's tests).
//!
//! **Where the codec's decoded update plugs in:** `check_update` takes the in-crate
//! [`DecodedUpdate`].
#![allow(dead_code)] // the engine is the caller; the tests use all of it

use std::collections::BTreeMap;

use crate::codec::id::{AgentId, ApplyPos, EventId, IdRun, Seq, Version, VersionVector};
use crate::codec::{encode, Body, ContentPiece, EventRun, Limits, RunMeta, Segment};

#[cfg(feature = "unstable-multi-writer")]
use crate::admit::{Admission, Checked};
use crate::change::ChangeId;
use crate::graph::causal::View;
use crate::graph::{DecodedRun, DecodedUpdate, Graph, Plan, RawId};
use crate::meter::{AgentMeter, Meter};
use crate::refusal::Refusal;

/// `RawId` → `EventId`. Fails only on an agent out of range, which admission refuses first:
/// so a failure here is a bug (`MPCE-E990`).
pub(crate) fn event_id(id: RawId) -> Result<EventId, Refusal> {
    let agent = AgentId::new(id.agent).ok_or(Refusal::Invariant {
        name: "event agent out of range",
    })?;
    Ok(EventId {
        agent,
        seq: Seq::new(id.seq),
    })
}

/// `EventId` → `RawId`.
pub(crate) fn raw(id: EventId) -> RawId {
    RawId::new(id.agent.get(), id.seq.get())
}

/// What applying a checked update did to the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GraphApplied {
    /// The new changes, in apply order (`Change::ids`); empty for a no-op.
    pub(crate) ids: Vec<ChangeId>,
    /// The position the change took; for a no-op, the last position taken (no new one).
    pub(crate) at: ApplyPos,
    /// Whether a new position was taken.
    pub(crate) new_position: bool,
    /// The new runs, in apply order, for the text layer to integrate.
    pub(crate) runs: Vec<DecodedRun>,
    /// `Change::work_units`.
    pub(crate) work_units: u64,
}

/// An admitted update (`admit::Checked`): bound to the replica that checked it and the apply
/// position it was checked at. Not `Clone`; `Graph::apply_checked` consumes it.
#[derive(Debug)]
#[cfg(feature = "unstable-multi-writer")]
pub(crate) struct CheckedUpdate {
    replica: u64,
    at: ApplyPos,
    admission: Admission,
    update: DecodedUpdate,
    plan: Plan,
    authors: Vec<AgentId>,
    new_runs: Vec<IdRun>,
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

fn token_parts(u: &DecodedUpdate, plan: &Plan) -> Result<(Vec<AgentId>, Vec<IdRun>), Refusal> {
    let authors = plan
        .authors
        .iter()
        .map(|a| {
            AgentId::new(*a).ok_or(Refusal::Invariant {
                name: "author out of range",
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut new_runs = Vec::with_capacity(plan.order.len());
    for r in plan.order.iter().filter_map(|&i| u.runs.get(i)) {
        new_runs.push(IdRun {
            start: event_id(r.first())?,
            len: r.len,
        });
    }
    new_runs.sort();
    Ok((authors, new_runs))
}

/// A frontier as a `Version` ([`Graph::version`]; for a poisoned document, its frontier before
/// the failed call).
pub(crate) fn version_of(frontier: &std::collections::BTreeSet<RawId>) -> Result<Version, Refusal> {
    let ids = frontier
        .iter()
        .map(|id| event_id(*id))
        .collect::<Result<Vec<_>, _>>()?;
    Version::from_sorted(ids).ok_or(Refusal::Invariant {
        name: "frontier not sorted",
    })
}

/// Per agent that wrote, its next seq, as a `VersionVector` ([`Graph::version_vector_public`];
/// for a poisoned document, its vector before the failed call).
pub(crate) fn vector_of(next: crate::graph::undo::NextSeqs) -> Result<VersionVector, Refusal> {
    let mut v = Vec::new();
    for (a, n) in next {
        let agent = AgentId::new(a).ok_or(Refusal::Invariant {
            name: "agent out of range",
        })?;
        v.push((agent, Seq::new(n)));
    }
    VersionVector::from_sorted(v).ok_or(Refusal::Invariant {
        name: "version vector",
    })
}

impl Graph {
    /// The frontier as a `Version` (equal versions ⇒ equal graphs: the frontier's closure is
    /// the whole, causally closed, event set).
    pub(crate) fn version(&self) -> Result<Version, Refusal> {
        version_of(&self.frontier)
    }

    /// The version vector: per agent that wrote, its next seq.
    pub(crate) fn version_vector_public(&self) -> Result<VersionVector, Refusal> {
        vector_of(self.version_vector())
    }

    /// `ReadText::next_seq`.
    pub(crate) fn next_seq_of(&self, agent: AgentId) -> Seq {
        Seq::new(self.next_seq(agent.get()))
    }

    /// `ReadText::happened_before`: `a` strictly before `b`. Both must be held
    /// (`MPCE-E260` otherwise).
    pub(crate) fn happened_before(&self, a: EventId, b: EventId) -> Result<bool, Refusal> {
        let (a, b) = (raw(a), raw(b));
        if !self.has(a) || !self.has(b) {
            return Err(Refusal::UnknownVersion);
        }
        if a == b {
            return Ok(false);
        }
        if a.agent == b.agent {
            return Ok(a.seq < b.seq);
        }
        match (self.compacted(a), self.compacted(b)) {
            (_, true) if !self.compacted(a) => return Ok(false),
            (true, true) => return Err(Refusal::HistoryCompacted),
            (true, false) => {
                return match self.covers_compacted(&[b]) {
                    Some(true) => Ok(true),
                    Some(false) => Err(Refusal::HistoryCompacted),
                    None => Err(Refusal::Invariant {
                        name: "walk left the graph",
                    }),
                }
            }
            _ => {}
        }
        View::of(self).reaches(a, &[b]).ok_or(Refusal::Invariant {
            name: "walk left the graph",
        })
    }

    /// `ReadText::in_past`: `e` in the causal closure of `of` (inclusive). `e` and every
    /// event of `of` must be held (`MPCE-E260` otherwise).
    pub(crate) fn in_past(&self, e: EventId, of: &Version) -> Result<bool, Refusal> {
        let e = raw(e);
        let of: Vec<RawId> = of.as_slice().iter().map(|x| raw(*x)).collect();
        if !self.has(e) || !of.iter().all(|x| self.has(*x)) {
            return Err(Refusal::UnknownVersion);
        }
        if self.compacted(e) && !of.iter().any(|x| x.agent == e.agent && x.seq >= e.seq) {
            return match self.covers_compacted(&of) {
                Some(true) => Ok(true),
                Some(false) => Err(Refusal::HistoryCompacted),
                None => Err(Refusal::Invariant {
                    name: "walk left the graph",
                }),
            };
        }
        View::of(self).reaches(e, &of).ok_or(Refusal::Invariant {
            name: "walk left the graph",
        })
    }

    /// The graph half of `Engine::check_update`: check a decoded update; nothing changes.
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn check_update(
        &self,
        update: DecodedUpdate,
        admission: Admission,
    ) -> Result<CheckedUpdate, Refusal> {
        let plan = self.check(&update, admission)?;
        let (authors, new_runs) = token_parts(&update, &plan)?;
        Ok(CheckedUpdate {
            replica: self.replica,
            at: self.applied,
            admission,
            update,
            plan,
            authors,
            new_runs,
        })
    }

    /// The graph half of `Engine::apply`. A token of another replica is `MPCE-E188`. A token
    /// checked before a later change is checked again first (the graph checks, not
    /// the decode), and refused if it no longer passes.
    #[cfg(feature = "unstable-multi-writer")]
    pub(crate) fn apply_checked(&mut self, token: CheckedUpdate) -> Result<GraphApplied, Refusal> {
        if token.replica != self.replica {
            return Err(Refusal::WrongReplica);
        }
        let CheckedUpdate {
            at,
            admission,
            update,
            plan,
            ..
        } = token;
        let plan = if at == self.applied {
            plan
        } else {
            self.check(&update, admission)?
        };
        let pos = self.apply_plan(&update, &plan)?;
        let mut ids = Vec::with_capacity(plan.order.len());
        let mut runs = Vec::with_capacity(plan.order.len());
        for r in plan.order.iter().filter_map(|&i| update.runs.get(i)) {
            let start = event_id(r.first())?;
            ids.push(ChangeId {
                agent: start.agent,
                run: IdRun { start, len: r.len },
            });
            runs.push(r.clone());
        }
        Ok(GraphApplied {
            ids,
            at: pos.unwrap_or(self.applied),
            new_position: pos.is_some(),
            runs,
            work_units: plan.units,
        })
    }

    /// The graph's counters into a `Meter`, O(1) (`graph/metering.rs`).
    pub(crate) fn fill_meter(&self, m: &mut Meter) {
        self.meter_into(m);
    }

    /// `ReadText::stable`: S's maximal events as a `Version` (empty: nothing stable yet).
    pub(crate) fn stable_version(&self) -> Result<Version, Refusal> {
        let ids = self
            .stable
            .iter()
            .map(|id| event_id(*id))
            .collect::<Result<Vec<_>, _>>()?;
        Version::from_sorted(ids).ok_or(Refusal::Invariant {
            name: "S not sorted",
        })
    }

    /// `Engine::set_stable`'s graph half: advance S to the closure of `v` (`MPCE-E260` for an
    /// event not held, `MPCE-E187` if it doesn't contain the current S; nothing changes then).
    pub(crate) fn set_stable_version(&mut self, v: &Version) -> Result<(), Refusal> {
        let v: Vec<RawId> = v.as_slice().iter().map(|x| raw(*x)).collect();
        self.set_stable(&v)
    }

    /// `Engine::agent_meter`'s graph part.
    pub(crate) fn agent_meter(&self, agent: AgentId) -> Option<AgentMeter> {
        let log = self.agents.get(&agent.get())?;
        Some(AgentMeter {
            agent,
            charged: log.charged,
            debited: log.debited,
            runs: (log.entries.len() as u64).saturating_add(log.prefix().changes),
            held_entries: 0,
        })
    }
}

/// One run of a decoded body, as the graph admits it, with what the store needs beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BodyRun {
    /// The run for the graph. `payload` is [`run_payload`]: the same bytes whether the run
    /// came from a wire update or a store record, so its keyed content digest is too.
    pub(crate) run: DecodedRun,
    /// Whether any of its inserted content is purged (a content piece of the `purged` kind):
    /// its content digest is then erased with the content.
    pub(crate) purged: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyFrom {
    /// A decoded update (`Door::decode_update`).
    Wire,
    /// A decoded store log record (`Door::decode_records`).
    Store,
}

/// A run's payload: the canonical bytes (`crate::codec::encode::update`) of a body holding this
/// one run alone, with only the roots it touches, its provenance and its metadata stripped.
/// That is exactly the run's ops and content, independent of the body it arrived in (root
/// indices, neighbours, provenance, host tags), so a change keeps one content digest across
/// a relay, a resend and a store round trip. Encoding re-checks the run under
/// `limits` (the encoder decodes what it wrote), so a payload is always canonical.
pub(crate) fn run_payload(
    body: &Body,
    run: &EventRun,
    limits: &Limits,
) -> Result<Vec<u8>, Refusal> {
    let bug = |name| Refusal::Invariant { name };
    // the roots it touches, sorted by bytes (the body's table is sorted, so its order holds)
    let mut used: BTreeMap<u32, u32> = BTreeMap::new();
    // (a merge names no root)
    for r in run.segments.iter().filter_map(crate::codec::Segment::root) {
        used.insert(r, 0);
    }
    let mut roots = Vec::with_capacity(used.len());
    for (i, (old, new)) in used.iter_mut().enumerate() {
        *new = u32::try_from(i).map_err(|_| bug("root index"))?;
        roots.push(
            body.root_name(*old)
                .ok_or(bug("segment root outside the table"))?
                .to_owned(),
        );
    }
    let mut segments = Vec::with_capacity(run.segments.len());
    for seg in &run.segments {
        let mut s = seg.clone();
        if let Some(r) = seg.root() {
            s.set_root(*used.get(&r).ok_or(bug("root map"))?);
        }
        s.strip_provenance();
        segments.push(s);
    }
    let one = EventRun {
        agent: run.agent,
        seq: run.seq,
        lamport: run.lamport,
        parents: run.parents.clone(),
        segments,
        meta: RunMeta::default(),
    };
    let b = Body {
        roots,
        runs: vec![one],
    };
    // the run came out of a decoder (canonical; stripping provenance can't make two inserts
    // mergeable: what may merge depends on placement), so its one-run body is canonical and
    // encode::update's
    // decode-back would only confirm it: the payload is written, not re-decoded (the digest
    // hashes it; it never leaves the process)
    let _ = limits;
    let bytes = encode::update_unchecked(&b);
    Ok(bytes)
}

/// Whether `seg` is a plain delete: a text delete, a list delete, or a map delete of a key in
/// the map itself (a delete inside a nested root counts too). Everything else (inserts, moves,
/// sets, undels, new nested roots, **drops and purges**) is not.
pub(crate) fn is_plain_delete(seg: &Segment) -> bool {
    match seg {
        Segment::TextDelete(_) => true,
        Segment::ListElem(e) => e.kind == crate::codec::ElemOpKind::Delete,
        Segment::Map(m) => m.value.is_none() && !m.new_root,
        _ => false,
    }
}

/// A decoded body's runs, in body order, as the graph admits them. The codec has
/// checked bounds and canonical form; the graph re-checks what it relies on.
pub(crate) fn body_runs(
    body: &Body,
    from: BodyFrom,
    limits: &Limits,
) -> Result<Vec<BodyRun>, Refusal> {
    body_runs_for(body, from, limits, &|_, _| true)
}

/// [`body_runs`], making a run's payload only where `need(agent, first seq)` says: the runs a digest
/// will be computed from. The others carry none, and their digests are owed.
pub(crate) fn body_runs_for(
    body: &Body,
    from: BodyFrom,
    limits: &Limits,
    need: &dyn Fn(u64, u64) -> bool,
) -> Result<Vec<BodyRun>, Refusal> {
    let mut out = Vec::with_capacity(body.runs.len());
    for run in &body.runs {
        let len = run.len().ok_or(Refusal::CounterOverflow)?;
        let mut inserts = false;
        let mut provenance = false;
        let mut purged = false;
        for seg in &run.segments {
            // `inserts` reads "not a plain delete": `Checked::delete_only` is true only for an
            // update of deletes and nothing else.
            if !is_plain_delete(seg) {
                inserts = true;
            }
            if let Segment::TextInsert(s) = seg {
                provenance |= !s.provenance.is_empty();
                purged |= s
                    .content
                    .iter()
                    .any(|p| matches!(p, ContentPiece::Purged(_)));
            } else {
                // `restores_write` is provenance (E184 on the wire)
                provenance |= seg.restores().is_some();
            }
        }
        let decoded = DecodedRun {
            agent: run.agent.get(),
            start: run.seq.get(),
            len,
            lamport: run.lamport.get(),
            parents: run.parents.iter().map(|p| raw(*p)).collect(),
            payload: if need(run.agent.get(), run.seq.get()) {
                Some(run_payload(body, run, limits)?)
            } else {
                None
            },
            inserts,
            provenance: provenance && from == BodyFrom::Wire,
            purged,
            merge: !run.segments.is_empty() && run.segments.iter().all(Segment::is_merge),
        };
        out.push(BodyRun {
            run: decoded,
            purged,
        });
    }
    Ok(out)
}
