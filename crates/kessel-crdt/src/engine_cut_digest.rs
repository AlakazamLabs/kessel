//! `cut_state_digest` (every build; the Swap's Stage B calls it): the Swap's read-back
//! fingerprint of a document's state. A streaming binary SHA-256 under
//! the tag `kessel-crdt/cut-state-digest/v1`, fed as it walks the in-memory state: no `String`,
//! no `format!`, no `Debug`, never the checkpoint encoder's bytes (the checkpoint is what it
//! judges).
//!
//! # What it reads (the path digest's sections, `engine_observable.rs`, are its specification)
//! - **Tree roots** (in the builds that hold them): every node's core parent and placing write,
//!   the resident log above S (a restore reads it), each parent's FugueMax slot list, the stable
//!   writes, the cut and the from rows.
//!
//! # The guard
//! Every struct read is destructured by `digest_fields!` (lib.rs), naming each field as read or
//! set aside, in every build that holds the digest: a new field fails the build until it is
//! classified. A struct with a field behind a feature's `cfg` (`Doc`, `Graph`, `RootText`,
//! `Store`) is destructured the same way written out (every field named, no `..`, the same `cfg`
//! on each such field), so no feature `cfg` sits inside a macro's tokens. Root kinds are matched
//! with no wildcard on `RootKind` and on `SRoot`: a new kind fails the build until it is digested.
//!
//! # In-process only
//! The digest is compared only inside one process: the pre-encode copy's digest against its
//! staged load's, by the same binary. Values go in through their derived [`Hash`], which is not
//! a stable encoding:
//! - integers are written in the host's byte order (native-endian);
//! - slice and string lengths are `usize`, 32 bits on wasm and 64 bits on the fleet;
//! - the standard library's `Hash` impls may change from one compiler version to the next.
//!
//! So a digest is never stored in a record, sent on the wire, or compared between two builds or
//! two machines (a server and a client, an N-1 check). Any such use must first switch the feed to
//! an explicit byte encoding: fixed-width little-endian integers and explicit lengths. A row
//! (`cut_state_digest_not_in_records`) fails if a digest is ever written to a cut's record.

use std::hash::{Hash, Hasher};

use sha2::{Digest, Sha256};

use super::*;
use crate::graph::compact::Prefix;
use crate::graph::store::AgentLog;
use crate::graph::Entry;
use crate::lists::SRoot;

/// The digest's domain tag, hashed first.
pub(crate) const CUT_STATE_DIGEST_TAG: &[u8] = b"kessel-crdt/cut-state-digest/v1";

/// The streaming hasher: SHA-256 behind [`Hasher`], so a value's derived [`Hash`] streams its
/// fields straight in (binary, in field order; one process's widths and discriminants, which is
/// all a read-back compare needs).
pub(crate) struct Feed(Sha256, Option<crate::history::CutCancel>, u64);

impl Feed {
    fn new(cancel: Option<&crate::history::CutCancel>) -> Feed {
        let mut f = Feed(Sha256::new(), cancel.cloned(), 0);
        f.tag(CUT_STATE_DIGEST_TAG);
        f
    }

    /// A section or part name, length-prefixed.
    pub(crate) fn tag(&mut self, t: &[u8]) {
        self.open("tag");
        self.up(&(t.len() as u64).to_le_bytes());
        self.up(t);
        self.close();
    }

    pub(crate) fn u8(&mut self, v: u8) {
        self.open("u8");
        self.up(&[v]);
        self.close();
    }

    pub(crate) fn u64(&mut self, v: u64) {
        self.open("u64");
        self.up(&v.to_le_bytes());
        self.close();
    }

    /// Raw bytes, not prefixed (the caller closes them with a count).
    pub(crate) fn raw(&mut self, b: &[u8]) {
        self.open("raw");
        self.up(b);
        self.close();
    }

    /// One value by its derived [`Hash`].
    pub(crate) fn put<T: Hash + ?Sized>(&mut self, v: &T) {
        self.open(std::any::type_name::<T>());
        v.hash(self);
        self.close();
    }

    /// One more item of a sequence (closed by [`Feed::end`]): one iteration of the walk, its
    /// cancel polled every [`crate::history::CANCEL_POLL_STRIDE`] (`MPCE-E1082`).
    pub(crate) fn item(&mut self) -> Result<(), Refusal> {
        self.tick()?;
        self.u8(1);
        Ok(())
    }

    /// One iteration of the walk that feeds no item (its cancel's stride poll).
    pub(crate) fn tick(&mut self) -> Result<(), Refusal> {
        crate::history::stride_tick(
            self.1.as_ref(),
            &mut self.2,
            crate::history::CancelWalk::Digest,
        )
    }

    /// A sequence's end.
    pub(crate) fn end(&mut self) {
        self.u8(0);
    }

    /// Bytes into the hash (and, test builds, into the open trace item).
    fn up(&mut self, b: &[u8]) {
        self.0.update(b);
    }

    /// One traced item opens (test builds; the outermost call names it).
    #[inline]
    fn open(&mut self, _kind: &str) {}

    #[inline]
    fn close(&mut self) {}

    fn finish32(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

impl Hasher for Feed {
    fn write(&mut self, bytes: &[u8]) {
        self.open("write");
        self.up(bytes);
        self.close();
    }

    /// Unused: the digest is [`Feed::finish32`].
    fn finish(&self) -> u64 {
        0
    }
}

impl Doc {
    /// The cut-state digest (module docs) polling `cancel` every
    /// [`crate::history::CANCEL_POLL_STRIDE`] items of its walk (`MPCE-E1082`): the Swap's build
    /// and staged read-back.
    pub(crate) fn cut_state_digest_cancellable(
        &self,
        cancel: &crate::history::CutCancel,
    ) -> Result<[u8; 32], Refusal> {
        self.cut_state_digest_inner(Some(cancel))
    }

    /// The digest's one walk (module docs), its cancel (if any) polled every
    /// [`crate::history::CANCEL_POLL_STRIDE`] items.
    fn cut_state_digest_inner(
        &self,
        cancel: Option<&crate::history::CutCancel>,
    ) -> Result<[u8; 32], Refusal> {
        // the guard written out (module docs): read are `schema`, `texts`, `structs` and `store`;
        // every other field is set aside by name
        let Doc {
            schema: _,
            texts: _,
            structs: _,
            store: _,
            ops: _,
            config: _,
            resident: _,
            live: _,
            // the purge rule E964's holders: local host protocol state
            fork_holders: _,
            parent_holds: _,
            list_walk: _,
            refusals: _,
            // the open purge or cut window's id: local host protocol state
            switch: _,
            // the purge-start counter (archive build): local host protocol state, shared by copies
            #[cfg(feature = "unstable-history-archive")]
                purge_gen: _,
            // local fault state, never replicated and never stored. Both its states are named,
            // not `_` (the poisoned flag's one-writer scan reads a line `poisoned: _` as a
            // struct literal setting the flag)
            poisoned: None | Some(_),
        } = self;
        let mut f = Feed::new(cancel);
        f.tag(b"version");
        f.put(&self.version());
        f.put(self.version_vector().as_slice());
        f.put(&self.applied_through());
        digest_fields!(
            &self.texts,
            Texts {
                read: [names, kinds, roots],
                excluded: []
            }
        );
        f.tag(b"roots");
        for (i, kind) in self.texts.kinds.iter().enumerate() {
            f.item()?;
            f.put(&i);
            f.put(self.texts.names.get(i).map_or("", String::as_str));
            let s = self.structs.roots.get(&i);
            match kind {
                RootKind::Text => {
                    f.tag(b"text root");
                    match self.texts.roots.get(i) {
                        Some(r) => {
                            f.u8(1);
                            r.digest_into(&mut f)?;
                        }
                        None => f.u8(0),
                    }
                    // a text root holds no structured root
                    f.put(&s.is_some());
                }
                RootKind::MovableList => {
                    f.tag(b"list root");
                    struct_root(s, &mut f)?;
                }
                RootKind::Map => {
                    f.tag(b"map root");
                    struct_root(s, &mut f)?;
                }
            }
        }
        f.end();
        digest_fields!(
            &self.structs,
            Structs {
                read: [roots],
                excluded: []
            }
        );
        f.u64(self.structs.roots.len() as u64);
        graph(self.store.digest_graph(), &mut f)?;
        Ok(f.finish32())
    }
}

/// One structured root, by its kind (no wildcard: a new kind fails the build until digested).
fn struct_root(s: Option<&SRoot>, f: &mut Feed) -> Result<(), Refusal> {
    match s {
        None => {
            f.u8(0);
            Ok(())
        }
        Some(SRoot::List(l)) => {
            f.u8(1);
            l.digest_into(f)
        }
        Some(SRoot::Map(m)) => {
            f.u8(2);
            m.digest_into(f)
        }
    }
}

fn graph(g: &Graph, f: &mut Feed) -> Result<(), Refusal> {
    // the guard written out (module docs): read are `agents`, `frontier`, `applied`, `events`,
    // `changes`, `stable`, `stable_changes`, `compacted`, `compacted_max_at`, `floor`,
    // `floor_changes` and `order`; every other field is set aside by name
    let Graph {
        agents: _,
        frontier: _,
        applied: _,
        events: _,
        changes: _,
        stable: _,
        stable_changes: _,
        compacted: _,
        compacted_max_at: _,
        floor: _,
        floor_changes: _,
        order: _,
        above_s: _,
        compaction: _,
        weight_above: _,
        work_total: _,
        maintenance_total: _,
        changes_applied: _,
        key: _,
        keyed: _,
        replica: _,
        // the per-replica key of the persistent sets' hashers: shapes trees, never a state
        pset_key: _,
        deferred_digests: _,
        prefix: _,
        resident_cap: _,
        heap: _,
        pos_index: _,
        pos_from: _,
        cut_index_ok: _,
        hits: _,
        deferred_units: _,
        ckpt_compaction: _,
        swap_deferrals: _,
        // the checkpoint gauge's counters: sizes, never state
        ckpt_change_bytes: _,
        max_agent: _,
        ckpt_prefix_pairs: _,
    } = g;
    f.tag(b"graph agents");
    for (a, log) in g.agents.iter() {
        digest_fields!(
            log,
            AgentLog {
                read: [entries, stable, ext, pfx],
                // ext_child: derived from the held changes
                excluded: [charged, debited, ext_child]
            }
        );
        f.item()?;
        f.put(&a);
        f.u64(log.stable);
        for x in log.ext.iter() {
            f.item()?;
            f.put(&x);
        }
        f.end();
        match log.pfx.as_deref() {
            Some(p) => {
                // the keyed chains' bytes are MACs under the replica's own key: set aside
                digest_fields!(
                    p,
                    Prefix {
                        read: [next, top_lamport, changes, content, recent, max_at, c_max],
                        excluded: [structure, kind]
                    }
                );
                f.u8(1);
                f.u64(p.next);
                f.u64(p.top_lamport);
                f.u64(p.changes);
                f.put(&p.content.is_some());
                f.put(&p.recent);
                f.put(&p.max_at);
                f.put(&p.c_max);
            }
            None => f.u8(0),
        }
        for e in log.entries.iter() {
            digest_fields!(
                e,
                Entry {
                    read: [start, len, lamport, parents, content, at, covered],
                    excluded: []
                }
            );
            f.item()?;
            f.u64(e.start);
            f.u64(e.len);
            f.u64(e.lamport);
            f.put(&e.parents);
            // a known and an owed digest are one state: present or erased
            f.put(&e.content.is_erased());
            f.put(&e.at);
            f.u64(e.covered);
        }
        f.end();
    }
    f.end();
    f.tag(b"graph state");
    f.put(&g.frontier);
    f.put(&g.applied);
    f.u64(g.events);
    f.u64(g.changes);
    f.put(&g.stable);
    f.u64(g.stable_changes);
    f.u64(g.compacted);
    f.u64(g.compacted_max_at);
    for (a, fl) in g.floor.iter() {
        f.item()?;
        f.put(&a);
        f.u64(fl.next);
        f.u64(fl.top_lamport());
        f.put(&fl.c_max());
    }
    f.end();
    f.u64(g.floor_changes);
    positions(g, f)
}

fn positions(g: &Graph, f: &mut Feed) -> Result<(), Refusal> {
    f.tag(b"graph positions");
    let mut front = g.prefix_tops();
    let mut last: Option<u64> = None;
    for &(a, s) in g.order.iter() {
        f.tick()?;
        let Some(e) = g.agents.get(&a).and_then(|l| l.entry_at(s)) else {
            // an apply-order row with no entry
            f.u8(2);
            f.u64(a);
            f.u64(s);
            continue;
        };
        let at = e.at.get();
        if let Some(l) = last.filter(|l| *l != at) {
            f.item()?;
            f.u64(l);
            f.put(&front);
        }
        for p in &e.parents {
            front.remove(p);
        }
        front.insert(RawId::new(a, e.end() - 1));
        last = Some(at);
    }
    if let Some(l) = last {
        f.item()?;
        f.u64(l);
        f.put(&front);
    }
    f.end();
    Ok(())
}
