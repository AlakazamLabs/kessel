# kessel-crdt

A CRDT engine for shared text documents that any number of authors, people and programs, edit
through one replica.

kessel-crdt is a standalone library. It isn't part of the Kessel terminal crates and doesn't depend
on them.

Built for untrusted input: agents and tools you don't control send text through your host, and
the engine checks every byte it decodes, within `Limits` you choose, before anything is applied.
In this release a document has one replica, and one process writes its store: any number of
authors edit through it. Merging updates between replicas is the unfinished
`unstable-multi-writer` feature, off by default.

What that covers, and what it doesn't:

- The host's own edits can take a document past `Limits::live_doc_bytes`, which refuses only client
  updates. A cut drops deleted text from that count.
- `Limits::agents_per_client_update` and `Limits::nesting_depth` are not enforced.
- A store is only as trusted as whoever holds its keys (see Keys).

## What it does

- **Documents.** `Doc` implements the `Engine`, `ReadText` and `History` traits: local edits from
  any number of authors, reads at any version back to the most recent checkpoint, the history
  listing over the same span, and blame. Admission of updates from other replicas is behind the
  `unstable-multi-writer` feature (see Features).
- **One door for bytes.** Every input arrives as `Untrusted` and passes the codec's checks
  before anything is applied; every output is the engine's own canonical encoding.
- **Bounded work.** Decoding is bounded by `Limits` that the host chooses, and
  an update that would exceed them is refused whole. Two of its fields are not enforced, and a
  document's own edits can take it past its content budget (see Limits).
- **Stable refusals.** Every refusal carries a stable code (for example `MPCE-E1003`: one prefix
  on every code, then its number) and a help text. A `Refusal` displays as its code and help
  text, and `Refusal::code()` gives the code alone. A failed load returns a `LoadFailure`, whose
  `refusal` field holds the refusal (the example shows both). `LoadFailure` and `Code` have no
  `Display` in this release.
- **Erasure.** A purge removes content, not only hides it. Purged content leaves the store in the
  same write as the purge. Copies already sent to peers or exported aren't recalled.

The refusal codes are part of the API.

## Example

Open a document, edit it, read its text, save its records and load it again. The host owns the
store: here it is a `Vec` of records behind the `RecordSource` trait.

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
  host swaps in with `Engine::adopt_cut`.
- **Purge.** `Engine::purge` removes content from the store in the same write, not only from
  view.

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

kessel-crdt has three runtime dependencies: `hmac` 0.12.1, `sha2` 0.10 and `zeroize` 1.9.1.

## Features

The published crate has one feature, `unstable-multi-writer`, off by default. docs.rs shows the
default build only. The fuzz hooks compile only under cargo-fuzz's `cfg(fuzzing)`; they are not
part of the API.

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

## Status

Pre-release. Every 0.0.x may still break the API (see the CHANGELOG).

Stores written by 0.0.1 stay readable by every later 0.0.x. Any change to that is listed under
Breaking, with how to migrate.

This release opens text documents only; a schema with a list or map root is refused (MPCE-E1003).
Items hidden from the docs are not part of the stable API.

## Rust version and platforms

Rust 1.94 or later (`rust-version`). Tested on Linux x86_64.

## Tests

From a clone of the repository, `cargo test` runs the fast set. The slow set is ignored by default;
run it in a release build with debug assertions and overflow checks on:

```sh
CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true \
  cargo test --release -- --ignored
```

`cargo test --features unstable-multi-writer` adds the multi-writer tests. We fuzz the decoder,
store load and checkpoint paths against the default build (eight targets), and the multi-writer
paths with the feature (four more); the fuzz harness isn't published with this release.

## Limits

- **Multi-writer admission is unstable and opt-in** (see Features).
- `Limits::agents_per_client_update` and `Limits::nesting_depth` are not enforced.
- Between cuts (`Engine::cut`, then `Engine::adopt_cut`) a document's memory rises above the
  budget set in `Limits`. A cut writes the document as a new store without its deleted text, which
  the host swaps in for the old one.
- In single-replica mode a checkpoint, or a reload of an uncut store, doesn't lower a document's
  memory.
- In single-replica mode a checkpoint keeps no per-change history: reads at an earlier version,
  and the history listing, reach back to the most recent checkpoint. Blame is kept.
- In 0.0.1 a store written with the feature on opens in the default build, in single-replica mode,
  and may load slower.

## Security

Please report vulnerabilities privately, never in a public issue: see
[SECURITY.md](https://github.com/AlakazamLabs/kessel/blob/main/SECURITY.md).

## Issues

Bugs and questions go to the
[issue tracker](https://github.com/AlakazamLabs/kessel/issues/new?labels=kessel-crdt&template=kessel-crdt.yml).

## Licence

Licensed under either of the Apache License, Version 2.0 (`LICENSE-APACHE`) or the MIT licence
(`LICENSE-MIT`), at your option.
