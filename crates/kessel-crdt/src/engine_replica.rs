//! The replica digest (test builds): what two replicas holding one state agree on WHATEVER PATH
//! each took to it:
//! another delivery order, compaction at another S, a log replay, a cut's load, a state transfer
//! to a fresh host. For two replicas that took one path, `observable::path_digest` reads more.
//! `replica_form` is labelled sections, `replica_digest` the SHA-256 of them, `replica_diff` the
//! sections two documents differ in. It is the ONE path-free definition: admission_diff's local
//! digest is folded into it.
//!
//! **Coverage split**: the replica digest is for CROSS-PATH AGREEMENT.
//!
//! # Families ([`REPLICA`], one list: adding one is one entry)
//! - **version:** the version and the version vector's bytes.
//! - **reads, per root in name order:** a text root's text and its elements in list order with
//!   whether each is live (tombstones included), as maximal runs; a list root's listings (`list`, `places`,
//!   `hidden`, `shadowed`) and per placed key its state, ID, value, left chain, covering undels,
//!   deletes and the winner of each facet; a map root's entries, nested roots and the winner per
//!   key; and, apart (`nested reads`), every live nested root's entries.
//! - **No text internal:** a text root's explicit placement, right origin and explicit children
//!   change with S, and its provenance roots are local provenance (`RootText::replicated`; each
//!   [`EXCLUDED`] with its reason). The reads keep its text and element order.
//! - **list order / tree / registers / key index, per list root:** the slot order with
//!   tombstones (label-free); the FugueMax tree per slot; every element's registers with their
//!   stamps and write IDs, deletes, undels and drops; the key index (`ListRoot::observe_parts`).
//!   The restored writes are [`EXCLUDED`] (local provenance).
//! - **map writes, per map root:** per key its winning write (stamp, ID, value, nested-root flag);
//!   every nested root by its making write, replaced ones included, with its keys
//!   (`MapRoot::observe_split`). The restored writes are [`EXCLUDED`] (local provenance).
//!
//! Every root kind is read by a family here or by one in [`EXCLUDED`]: the guard row
//! (`rows::every_root_kind_is_read_by_a_family_or_excluded`) holds it, over every kind each under
//! its own feature, so a new kind with no family reds it.
//!
//! Inclusion is the information row's (`replica_families_across_paths`), not judgement: a family
//! is in only while it reads equal on honest histories across delivery orders, compaction at
//! different S, and load vs replay vs state transfer, compacted and plain.
//!
//! # Excluded, each with its reason
//! - [`EXCLUDED`]'s families, each with its reason and its evidence there (the information row
//!   still reads them, so a change shows).
//! - Apply positions (`Graph.applied`, `Entry.at`, `Graph.order`, `Graph::prefix_version`,
//!   `Prefix.max_at`, `applied_through`): local to the order a replica took its changes in.
//! - S and compaction state (S, the marks, the prefixes and their counts; a text root's collapsed
//!   bits, `col_elems`, `col_upto` and its in-S summaries): another S changes them on one history.
//! - Residency (the op log, `Doc.resident`): what a replica keeps in memory, not what it holds.
//! - `winner_resolved`: resolved through local provenance, which a relay doesn't carry
//!   (`struct_pt::dump`). The plain winner is read.
//! - Layout, labels, meters, caches, the store and its nonce, plants: as `path_digest` sets them
//!   aside, none is read here.
//!
//! # Test-only bugs (each as a cut's load ends: `Doc::load` with a checkpoint)
//! One drops a head from the frontier, one changes one live character, one every list value, one
//! every top-level map value, one every nested map value: the row
//! `a_cut_load_has_the_writers_replica_digest` turns red naming that section.

use sha2::{Digest, Sha256};

use super::*;
use crate::lists::SRoot;
use crate::schema::Root;

/// One labelled section: (name, text).
pub(crate) type Section = (String, String);

/// A family of sections: its name and how it reads a document.
type Family = (&'static str, fn(&Doc) -> Vec<Section>);

/// The replica digest's families, in order (module docs). Moving a family between this list and
/// [`EXCLUDED`] is the one change that puts it in or takes it out.
pub(crate) const REPLICA: [Family; REPLICA_N] = [
    ("version", version),
    ("reads", reads),
    ("list order", list_order),
    ("list tree", list_tree),
    ("list registers", list_registers),
    ("list key index", list_key_index),
    ("map writes", map_writes),
];

const REPLICA_N: usize = 7;

/// The replica form of `d`: every family's sections, in [`REPLICA`]'s order.
pub(crate) fn replica_form(d: &Doc) -> Vec<Section> {
    REPLICA.iter().flat_map(|(_, f)| f(d)).collect()
}

/// The SHA-256 of `form` (each section's name and text, length-prefixed).
pub(crate) fn digest_of(form: &[Section]) -> [u8; 32] {
    let mut h = Sha256::new();
    for (name, t) in form {
        for part in [name.as_bytes(), t.as_bytes()] {
            h.update((part.len() as u64).to_le_bytes());
            h.update(part);
        }
    }
    h.finalize().into()
}

/// The names of the sections `a` and `b` differ in, nothing of their text (the fuzz rig's
/// form: a crash report carries no document content).
#[cfg(fuzzing)]
pub(crate) fn replica_sections_differ(a: &Doc, b: &Doc) -> Vec<String> {
    sections_differ(&replica_form(a), &replica_form(b))
}

/// The SHA-256 of [`replica_form`].
pub(crate) fn replica_digest(d: &Doc) -> [u8; 32] {
    digest_of(&replica_form(d))
}

/// The sections `x` and `y` differ in (by name; a section on one side only counts).
pub(crate) fn sections_differ(x: &[Section], y: &[Section]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (n, t) in x {
        if !y.iter().any(|(m, u)| m == n && u == t) {
            out.push(n.clone());
        }
    }
    for (n, _) in y {
        if !x.iter().any(|(m, _)| m == n) && !out.contains(n) {
            out.push(n.clone());
        }
    }
    out
}

/// The schema's roots, in name order.
fn roots(d: &Doc) -> Vec<Root> {
    let mut r = d.schema.roots.clone();
    r.sort_by(|a, b| a.name.cmp(&b.name));
    r
}

fn text_root<'a>(d: &'a Doc, name: &str) -> Option<&'a RootText> {
    d.texts.index(name).and_then(|i| d.texts.roots.get(i))
}

fn struct_root<'a>(d: &'a Doc, name: &str) -> Option<&'a SRoot> {
    d.texts.index(name).and_then(|i| d.structs.roots.get(&i))
}

fn version(d: &Doc) -> Vec<Section> {
    let v: Vec<(u64, u64)> = d
        .version()
        .as_slice()
        .iter()
        .map(|e| (e.agent.get(), e.seq.get()))
        .collect();
    let vv = d
        .encode_version_vector()
        .map(Canonical::into_vec)
        .map_err(|e| e.code().0);
    vec![(
        "version".to_owned(),
        format!("version {v:?}\nvector {vv:?}\n"),
    )]
}

fn reads(d: &Doc) -> Vec<Section> {
    let mut out = Vec::new();
    for r in roots(d) {
        let n = r.name.as_str();
        match r.kind {
            RootKind::MovableList => {
                let mut t = format!(
                    "list {:?}\nplaces {:?}\nhidden {:?}\nshadowed {:?}\n",
                    d.list(n),
                    d.places(n),
                    d.hidden(n),
                    d.shadowed(n)
                );
                let mut ks = d.places(n).unwrap_or_default();
                ks.sort();
                for k in ks {
                    t += &format!(
                        "{k}: {:?} {:?} {:?} lc {:?} cu {:?} dels {:?}",
                        d.elem(n, &k),
                        d.elem_id(n, &k),
                        d.elem_value(n, &k),
                        d.left_chain(n, &k),
                        d.covering_undels(n, &k),
                        d.deletes_of(n, &k)
                    );
                    for f in [Facet::Value, Facet::Position, Facet::Existence] {
                        t += &format!(" {f:?}={:?}", d.winner(n, k.as_str(), f));
                    }
                    t += "\n";
                }
                out.push((format!("reads {n}"), t));
            }
            RootKind::Map => {
                let mut t = format!("map {:?}\nroots {:?}\n", d.map(n), d.map_roots(n));
                for (k, _) in d.map(n).unwrap_or_default() {
                    t += &format!("{k}: {:?}\n", d.winner(n, &k, Facet::Value));
                }
                out.push((format!("reads {n}"), t));
                let mut nested = String::new();
                for (k, _) in d.map_roots(n).unwrap_or_default() {
                    nested += &format!("{k}: {:?}\n", d.nested_map(n, &k));
                }
                out.push((format!("nested reads {n}"), nested));
            }
            RootKind::Text => {
                // by runs: one line per maximal run, never per element
                let order = text_root(d, n)
                    .map(RootText::order_runs)
                    .unwrap_or_default();
                let mut t = format!("text {:?}\n", d.text(n));
                for (id, len, live) in order {
                    t += &format!("{}.{}+{len} {live}\n", id.agent, id.seq);
                }
                out.push((format!("reads {n}"), t));
            }
        }
    }
    out
}

/// `ListRoot::observe`'s part `i` (order, tree, registers, key index) of every list root.
fn list_part(d: &Doc, i: usize) -> Vec<Section> {
    let mut out = Vec::new();
    for r in roots(d) {
        if let Some(SRoot::List(l)) = struct_root(d, &r.name) {
            let (part, t) = l.observe_parts()[i].clone();
            let part = match part {
                "keys" => "key index",
                p => p,
            };
            out.push((format!("list {part} {}", r.name), t));
        }
    }
    out
}

fn list_order(d: &Doc) -> Vec<Section> {
    list_part(d, 0)
}

fn list_tree(d: &Doc) -> Vec<Section> {
    list_part(d, 1)
}

fn list_registers(d: &Doc) -> Vec<Section> {
    list_part(d, 4)
}

fn list_key_index(d: &Doc) -> Vec<Section> {
    list_part(d, 3)
}

/// Every map root's writes (`restored` false) or restored writes (true), from
/// `MapRoot::observe_split`.
fn map_part(d: &Doc, restored: bool) -> Vec<Section> {
    let mut out = Vec::new();
    for r in roots(d) {
        if let Some(SRoot::Map(m)) = struct_root(d, &r.name) {
            let (mut writes, mut restores) = (String::new(), String::new());
            m.observe_split(&mut writes, &mut restores, "");
            out.push(match restored {
                false => (format!("map writes {}", r.name), writes),
                true => (format!("map restored writes {}", r.name), restores),
            });
        }
    }
    out
}

fn map_writes(d: &Doc) -> Vec<Section> {
    map_part(d, false)
}

impl Doc {}
