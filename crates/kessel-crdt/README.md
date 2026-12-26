# kessel-crdt

A CRDT engine for shared text, built for input you don't control.

It is for hosts where agents, tools and people edit the same document: the host takes their edits
and their bytes, and the engine decides what goes in.

kessel-crdt is a standalone library. It isn't part of the Kessel terminal crates and doesn't depend
on them.

- Every input comes in through one door: it arrives as `Untrusted`, and only the codec's `Door`
  decodes it.
- Stored history is checked when it loads: a store opened under the wrong secret is refused, with
  the code `MPCE-E571`.
- Stores written by an earlier version stay readable: see
  [Stores across versions](#stores-across-versions).

In this release each document has one replica; you bring storage and transport.

## Quick start

Open a document, edit it, save the edit's records and read it. The host owns the store: here, a
`Vec` of records.

```rust
use kessel_crdt::admit::{DigestKey, StoreNonce, StoreSecret};
use kessel_crdt::change::{Edit, EditOptions};
use kessel_crdt::codec::format::RecordIndex;
use kessel_crdt::history::RecordSource;
use kessel_crdt::schema::{Root, RootKind, Schema};
use kessel_crdt::text::Hunk;
use kessel_crdt::{AgentId, Config, Doc, Engine, ReadText};

// Your store: the document's records, in order.
struct Records(Vec<Vec<u8>>);
impl RecordSource for Records {
    fn len(&self) -> u64 { self.0.len() as u64 }
    fn byte_len(&self) -> u64 { self.0.iter().map(|r| r.len() as u64).sum() }
    fn is_empty(&self) -> bool { self.0.is_empty() }
    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> { self.0.get(at.0 as usize).cloned() }
}

// Open: one text root. The keys and the nonce are the host's; fixed here.
let schema = Schema::default().with_root(Root::new("t", RootKind::Text));
let config = Config::new(DigestKey::from_bytes([7; 32]))
    .with_store_secret(StoreSecret::from_bytes([3; 32]))
    .with_store_nonce(StoreNonce::from_bytes([0x4E; 16]));
let mut doc = Doc::new(schema, config).expect("a new document");
let mut store = Records(vec![doc.header_record().expect("the header").into_vec()]);

// Edit: author 2 inserts "hello" at byte 0. Save the change's record, then its S record (the
// stable point), as Save and load below does.
let hunks = vec![Hunk { start: 0, end: 0, insert: "hello".into() }];
let edit = [Edit::Text { root: "t".into(), hunks }];
let change = doc
    .edit_as(AgentId::new(2).expect("an author"), &edit, &EditOptions::default(), &store)
    .expect("the edit");
store.0.push(change.record.expect("a record").into_vec());
if let Some(s) = change.stable_record {
    store.0.push(s.into_vec());
}

// Read.
assert_eq!(doc.text("t").expect("the text"), "hello");
```

## What it does

- **Documents.** `Doc` implements the `Engine`, `ReadText` and `History` traits: local edits from
  any number of authors, reads at any version back to the most recent checkpoint, the history
  listing over the same span, and blame. Admission of updates from other replicas is behind the
  `unstable-multi-writer` feature (see Features).
- **One door for bytes.** Every input arrives as `Untrusted` and passes the codec's checks
  before anything is applied; every output is the engine's own canonical encoding.
  The frames a change sends to peers (`Change::parts`) carry no checksum: whatever carries them to
  another party has to make sure they arrive undamaged. In single-replica mode (the default) there
  is nobody to send to, and `Change::parts` is always `MPCE-E1008`.
- **Bounded work.** Decoding is bounded by `Limits` that the host chooses, and
  an update that would exceed them is refused whole. Two of its fields are not enforced, and a
  document's own edits can take it past its content budget (see Limits).
- **Stable refusals.** Every refusal carries a stable code (for example `MPCE-E571`: one prefix
  on every code, then its number) and a help text. A `Refusal` displays as its code and help
  text, and `Refusal::code()` gives the code alone. A failed load returns a `LoadFailure`, whose
  `refusal` field holds the refusal (the example under Save and load shows both). `LoadFailure`
  and `Code` have no `Display` in this release.
- **Erasure.** A purge removes content, not only hides it. Purged content leaves the store in the
  purge's new generation, which the host switches in whole (see Using it). Copies already sent to
  peers or exported aren't recalled.

The refusal codes are part of the API.

## Limits

- Merging between replicas is behind `unstable-multi-writer`: unstable, opt-in, and its admission
  cost isn't bounded, so it isn't for updates from parties you don't trust (see Features).
  - concurrent-sibling placement cost grows faster than linearly with the number of writers
    inserting at one position (under investigation); under the unstable multi-writer feature
  - if you use this feature on an earlier version, upgrade to 0.0.6: a document with a list could
    refuse to open again (`MPCE-E563`). 0.0.6 opens it.
- `Limits::agents_per_client_update` and `Limits::nesting_depth` are not enforced.
- The host's own edits can take a document past `Limits::live_doc_bytes`, which refuses only client
  updates. A cut drops deleted text from that count.
- Between cuts (`Engine::cut`, then `Engine::adopt_cut`) a document's memory rises above the
  budget set in `Limits`. A cut writes the document as a new store without its deleted text, which
  the host swaps in for the old one.
- A cut's new store must replace the old one as one atomic step: after a crash the store is the
  old one or the new one, whole. A host on files writes the new store under a new name, fsyncs
  that file, renames it over the old store, then fsyncs the directory, and at startup removes any
  leftover new store before it opens the store. Records the document takes after
  `Engine::adopt_cut` are durable only once that directory fsync returns. Until the host, after
  that fsync, releases the switch token `adopt_cut` returned (`Engine::generation_switched`), the
  document refuses changes (`MPCE-E584`). A host on a transactional database may write the new
  store in one transaction instead. While the new store is written, the host needs up to about
  twice the store's size on disk.
- In single-replica mode a checkpoint, or a reload of an uncut store, doesn't lower a document's
  memory.
- In single-replica mode a checkpoint keeps no per-change history: reads at an earlier version,
  and the history listing, reach back to the most recent checkpoint. Blame is kept.
- A store is only as trusted as whoever holds its keys (see Keys).
- Since 0.0.1, a store written with `unstable-multi-writer` on opens in the default build, in
  single-replica mode, and may load slower. The other way round is refused: a store whose
  checkpoint is in the single-replica form 0.0.2 introduced can't be opened with single-replica
  mode off (`MPCE-E1040`).

## Save and load

Open a document, edit it, read its text, save its records and load it again.

```rust
use kessel_crdt::admit::{DigestKey, StoreNonce, StoreSecret};
use kessel_crdt::api::{Config, Engine, ReadText};
use kessel_crdt::change::{Edit, EditOptions};
use kessel_crdt::codec::format::RecordIndex;
use kessel_crdt::engine::Doc;
use kessel_crdt::history::RecordSource;
use kessel_crdt::schema::{Root, RootKind, Schema};
use kessel_crdt::text::Hunk;
use kessel_crdt::AgentId;

/// The host's store: the document's records, in order. A real host keeps them on disk and
/// writes the records of each call in one transaction.
#[derive(Default)]
struct Records(Vec<Vec<u8>>);

impl RecordSource for Records {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn byte_len(&self) -> u64 {
        self.0.iter().map(|r| r.len() as u64).sum()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn read(&self, at: RecordIndex) -> Option<Vec<u8>> {
        self.0.get(at.0 as usize).cloned()
    }
}

// One text root. The keys and the store's nonce come from the host; fixed here.
let schema = Schema::default().with_root(Root::new("t", RootKind::Text));
let config = || {
    Config::new(DigestKey::from_bytes([7; 32]))
        .with_store_secret(StoreSecret::from_bytes([3; 32]))
        .with_store_nonce(StoreNonce::from_bytes([0x4E; 16]))
};

// Open a new document: its header is the store's first record.
let mut doc = Doc::new(schema.clone(), config()).expect("a new document");
let mut store = Records(vec![doc.header_record().expect("the header").into_vec()]);

// One author inserts text. Save the change's record, then its S record (the stable point).
// Agent IDs are the host's, 1 to 2^53 - 1 (`AgentId::new` gives `None` outside that range);
// 1 is `AgentId::IMPORT`, so this example's authors start at 2. Hunk offsets are UTF-8 byte
// offsets, and `start..end` is half-open: it replaces bytes `start` up to, not including, `end`.
let author = AgentId::new(2).expect("an author");
let edit = [Edit::Text {
    root: "t".into(),
    hunks: vec![Hunk { start: 0, end: 0, insert: "hello".into() }],
}];
let change = doc.edit_as(author, &edit, &EditOptions::default(), &store).expect("the edit");
store.0.push(change.record.expect("a record").into_vec());
if let Some(s) = change.stable_record {
    store.0.push(s.into_vec());
}
assert_eq!(doc.text("t").expect("the text"), "hello");

// A load under the wrong store secret is refused at record 0: its code, and its code with help.
let wrong = Config::new(DigestKey::from_bytes([7; 32]))
    .with_store_secret(StoreSecret::from_bytes([4; 32]));
let e = Doc::load(schema.clone(), wrong, &store).err().expect("the wrong secret is refused");
assert_eq!(e.refusal.code().0, "MPCE-E571");
println!("{} (at record {:?})", e.refusal, e.record);

// Load the document from its records.
let (loaded, _report) = Doc::load(schema, config(), &store).expect("the store loads");
assert_eq!(loaded.text("t").expect("the text"), "hello");
```

## Keys

The host gives every `Doc::new` and `Doc::load` three values. The engine draws no randomness of
its own.

- `DigestKey` (32 bytes, secret), one per document: it keys the digests the engine keeps of each
  change, and with the store secret it keys the store's seals. Pass the same key on every new and
  load of the document.
- `StoreSecret` (32 bytes, secret), one per store, kept outside the store: a store, or a
  checkpoint, written under another secret is refused. Never configure a digest key or a store
  secret received from another party.
- `StoreNonce` (16 bytes, not secret), one per store and never reused: a fresh random value for
  each new store, in `Config::with_store_nonce`, and for each fork, in `Engine::fork`. Record 0
  carries it. The engine refuses only a nonce that is missing, all zero, equal to the first 16
  bytes of either key, or a fork's parent's own (`MPCE-E582`).

In the default build the host makes all three: 32, 32 and 16 bytes from the operating system's
random source (for example through the `getrandom` crate); with `opt-easy`, `easy::Keys` makes them.

If either key is lost or changed, the store no longer opens: a load under another digest key or
another secret is refused at record 0 (`MPCE-E571`), and with no secret nothing opens
(`MPCE-E566`). Keep both keys with the store's metadata. If two stores share a nonce and both keys,
a record of one put at the same place in the other loads as if it were the other's own; with two
nonces it is refused (`MPCE-E575`).

## Using it

- **Authors.** An `AgentId` names each author; the host maps its people, agents and tools onto
  agents and edits as one with `Engine::edit_as`.
- **Limits.** `Config::with_limits` sets the `Limits` a decode may take: sizes of frames,
  records, strings and the document's content.
- **Checkpoint.** `Engine::checkpoint` writes the document's state as a record, so a load starts
  there instead of at record 0.
- **Cut.** `Engine::cut` writes the document as a new store without its deleted text, which the
  host swaps in with `Engine::adopt_cut`, as one atomic step (see Limits).
- **Purge.** `Engine::purge` removes content from the store, not only from view. The host writes
  the purge as a new generation of its store, never over the old one: `Engine::purge_generation`
  builds it, and the host switches it in as for a cut's new store (see Limits), or writes its
  records in one transaction on a transactional database. Once the switch is durable, the host
  releases the purge's switch token with `Engine::generation_switched`; until then the document
  refuses changes (`MPCE-E584`), so a crash before the switch loses nothing it took. A crash
  part-way through writing the new generation leaves the store from before the purge or after it,
  whole. A host that writes a purge over its store in place, outside one transaction, is out of
  contract: after a crash part-way through, its store may refuse to open (`MPCE-E575`,
  `MPCE-E561`, `MPCE-E562` or `MPCE-E563`), or may open with the content erased and no purge in
  its history; a copy of the store from before the purge opens, and the purge can be run again
  on it.

## Trust

- The default build takes no updates from other replicas. The `unstable-multi-writer` feature
  adds them; its admission cost isn't bounded, so it isn't for updates from parties you don't
  trust (see Features).
- A store is trusted to whoever holds its keys. The seal detects outside tampering, but a store
  built by a key holder can carry values the checks only sample.
- Update and export frames carry no checksum; a transport or store must provide integrity. Their
  wire format, `mpc-sync v2`, is version 2 of the frame layout: every frame carries that version
  in its version byte (`codec::WIRE_VERSION`).

## Dependencies

kessel-crdt has three runtime dependencies: `hmac` 0.12.1, `sha2` 0.10 and `zeroize` 1.9.1. One more is optional: `getrandom` 0.4.3, only with the feature `opt-easy` (off by default).

## Features

The published crate has four features, `opt-easy`, `unstable-multi-writer`,
`unstable-history-archive` and `unstable-verify-shortcuts`, all off by default. docs.rs shows the
default build plus `opt-easy`.
The fuzz hooks compile only under cargo-fuzz's `cfg(fuzzing)`; they are not part of the API.

`opt-easy` (off by default) adds the easy path, `easy`: one text document with one writer, its keys
and a file format for its records. Use it when one process edits one text document and you want
the library to make the keys and lay out the records for you; use the default path for anything
else. It is covered by the same 0.0.x rules as the default build: any break is listed in the
CHANGELOG with how to migrate. The library gives each save's records and a file format for them
(`easy::write_records`, `easy::read_records`); the host writes the file and makes it durable.
Opt-easy holds every change since the last save in memory, so its memory grows with the number of
edits since the last save. Between saves it can use much more memory than the default path, which
compacts as it goes. When you save, the library frees that memory; the process hands it back to the
OS when the allocator releases it. It is the only feature that adds a dependency (`getrandom`, for
the keys); without it the crate doesn't depend on it.

`unstable-multi-writer` (off by default) opens merging between replicas: `Engine::check_update`,
`Engine::check_update_parts`, `Engine::apply`, `Engine::apply_without_hunks`, `admit::Admission`,
`admit::Checked`, `Engine::Checked` and `engine::CheckedUpdate`, and the sync calls
`Engine::encode_version_vector`, `Engine::encode_version_vector_parts`, `Engine::encode_diff`,
`Engine::encode_diff_from`, `Engine::encode_diff_parts_from`, `Engine::encode_diff_parts_from_vv`,
`Engine::encode_since`, `Engine::encode_since_from`, `Engine::set_stable`,
`Engine::leave_single_replica` and `Config::with_single_replica`. Unstable and not covered by any
compatibility promise; stores written with it on carry no format promise. Its admission cost isn't
bounded, so it isn't for updates from parties you don't trust. Merging between replicas isn't
finished.

`unstable-history-archive` (off by default) keeps the records a cut drops in a separate archive, so
a host can read a document as it was at an earlier position, and erase text for good from both
stores. Unstable: its API and its formats may change in any release. Once a document's store keeps an
archive, a build without the feature refuses to open it (`MPCE-E560`).

`unstable-verify-shortcuts` (off by default): For testing only: checks the engine's internal
shortcuts against the slow path, and is much slower. Unstable; no API or format promise.
Some of these checks run only with unstable-multi-writer. The feature costs memory and time.

## Status

Pre-release: any 0.0.x may still break the API, and every break is listed in the CHANGELOG with
how to migrate.

- **Stable in 0.0.x (the default build):** text documents through `Doc` and the `Engine`,
  `ReadText` and `History` traits; `Untrusted`, `Limits` and the codec's `Door`; the refusal
  codes; keys, checkpoints and cuts.
- **Behind `unstable-multi-writer`, off by default:** merging between replicas. Unstable, not
  covered by any compatibility promise, and it may change in any release.

Not yet: the default build doesn't merge edits between replicas. Each document has one replica,
and merging between replicas is unfinished.

List and map roots open in the default build (`RootKind::MovableList`, `RootKind::Map`), but the
calls that edit and read them are hidden from the docs and aren't part of the stable API yet: the
`Edit::List` and `Edit::Map` edits, the `api::ReadStructured` reads (`list`, `map`, `map_get` and
the rest) and the `structured` module's `Key` and `Value`.

Items hidden from the docs are not part of the stable API.

## Stores across versions

Stores written by 0.0.1 stay readable by every later 0.0.x. Any change to that is listed under
Breaking, with how to migrate.

New in 0.0.2: movable-list and map roots. A schema can have them beside its text roots, and they
open in the default build; 0.0.1 opened text documents only, and refused a schema with a list or
map root (MPCE-E1003, no longer raised). They follow the same `Limits` and the same single-replica
rules as text. Map keys are 0 to 256 bytes, with no NUL byte. Merging lists and maps between
replicas is part of the unfinished `unstable-multi-writer` feature. The list and map edit API is
not yet stable (see Status).

Stores written by 0.0.1 open unchanged. A store that holds a list or map root has a newer form
that 0.0.1 can't read: 0.0.1 refuses it as soon as it opens it (MPCE-E560). Open such a store
with 0.0.2 or later only.

Downgrading from 0.0.2 to 0.0.1 can't open a store after its first checkpoint.

## Rust version and platforms

Rust 1.94 or later (`rust-version`). Tested on Linux x86_64.

## Tests

`cargo test` runs the documentation's examples.

We fuzz the default build with nine targets, eight of them the decoder, store load and checkpoint
paths, and the multi-writer paths with the feature (five more); the fuzz harness isn't published
with this release.

## Security

Please report vulnerabilities privately, never in a public issue: see
[SECURITY.md](https://github.com/AlakazamLabs/kessel/blob/main/SECURITY.md).

## Issues

Bugs and questions go to the
[issue tracker](https://github.com/AlakazamLabs/kessel/issues/new?labels=kessel-crdt&template=kessel-crdt.yml).

## Licence

Licensed under either of the Apache License, Version 2.0 (`LICENSE-APACHE`) or the MIT licence
(`LICENSE-MIT`), at your option.

Changes in each release: see the CHANGELOG.
