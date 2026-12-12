# Changelog

Every 0.0.x may still break the API; each one lists its API and refusal-code changes under 'Breaking'.
Stores written by 0.0.1 stay readable by every later 0.0.x. Any change to that is listed under
Breaking, with how to migrate.

## 0.0.6

### Fixed

- **With `unstable-multi-writer`, a document with a list could refuse to open again**
  (`MPCE-E563`). It happened when two writers changed the list without having seen each other's
  change: for example, both added a row with the same key, or one moved a row next to a row the
  other had removed for good. These stores are valid and nothing in them is lost: 0.0.6 opens
  them, with nothing to migrate. They are not the stores 0.0.5's notes describe under Breaking.
  Documents with only text and map roots, and documents that don't use the feature, were not
  affected.

No API, refusal-code or store-format changes. 0.0.5 still refuses the documents above, so upgrade
every host that opens them.

## 0.0.5

Purge and cut are now crash-safe: they write a new generation that the host switches in and then
releases, so a crash part-way leaves the previous store openable. This release also adds an
optional single-writer text path (feature `opt-easy`, off by default).

### Breaking

- **Some stores written by 0.0.1 to 0.0.4 no longer open.** A store whose checkpoint contradicts
  itself (it says changes were folded into it, but names no version of the document they lead to)
  is now refused when it is opened, with `MPCE-E563` at record 1. Such a store was never valid:
  0.0.1 to 0.0.4 opened it, but the next edit could then panic in a debug build. It is a form of
  self-contradiction the check added in 0.0.3 didn't catch. Only a host that holds the store's
  secret can seal a store like this; no version writes one for a document it created itself, but
  0.0.1 to 0.0.4 could write one back after opening one.
  To migrate: open the store with the version that wrote it (0.0.1 to 0.0.4 open it, and reading
  its text works), read each text root with `ReadText::text`, then create a new document with this
  release and write that text into it as one edit. The new store holds the text, not the old
  history: earlier versions, the history listing and blame start again from that edit. Keep the old
  store until the new one is saved.
- **Four hidden checkpoint test helpers are no longer exported.** They were hidden from the docs
  and existed only for the engine's own tests and fuzz targets: the checkpoint writer's and the
  checkpoint reader's reference comparisons, the input type the writer's comparison reads, and the
  result type the reader's comparison returns. Nothing replaces them. To migrate: remove any use of
  them.
- `Engine::rewrite_after` returns `Rewritten { rewrite, switch }` (was the rewrite list).
  To migrate: build the new store with `Engine::rewrite_generation`, switch it in, then release
  `switch` with `Engine::generation_switched` (as in the example below).
- `Purged` gains `switch: SwitchPending` and is no longer `Clone`; `CutAdopted` gains
  `switch: SwitchPending` and is no longer `Clone`. The switch is a one-use token, so the value
  that holds it can't be copied. To migrate: keep the one value, pass it by reference where a call
  takes it (`Engine::purge_generation` takes `&Purged`), and clone the fields you need on their own
  (`Purged::change` is a `Change`, which is `Clone`).
- **The purge contract (moved here from Changed).** A host now writes a purge as a new generation
  of its store and switches it in whole, as for a cut, then releases the token; a host that writes
  a purge over its store in place, outside one transaction, is out of contract. The README's known
  limit "a purge's rewrites must be applied atomically by the host" is dropped; the README (Using
  it), the crate docs and `Engine::purge` state the contract instead. To migrate: build the new
  generation with `Engine::purge_generation` and write it under a new name, fsync it, rename it over
  the store, then fsync the directory (or write the same records in one transaction on a
  transactional database), then release the token.
- **Behaviour: changes wait for the switch.** After `purge`, a non-empty `rewrite_after` or
  `adopt_cut`, head-changing calls (edits, `apply`, `set_stable`, `purge`, `rewrite_after`,
  `adopt_cut`) are refused (`MPCE-E584`) until the host releases the returned token with
  `Engine::generation_switched`. A host that never releases stays refused. If a call would also be
  refused for another reason that still holds after the switch, that refusal is returned instead:
  for example, `adopt_cut` of a cut taken before the purge returns `MPCE-E568`.
  To migrate: release each token once its new store is durable, as below (the same example, with
  the host's write step as a stub, compiles in the docs of `Engine::generation_switched`).

  ```rust,no_run
  let purged = doc.purge(author, spans, store)?;
  let new_store = doc.purge_generation(&purged, store)?;
  write_new_store_and_switch(&new_store)?;
  doc.generation_switched(purged.switch)?;

  let adopted = doc.adopt_cut(&mut cut, store)?;
  let mut new_store = cut.records().unwrap_or_default().to_vec();
  new_store.extend(adopted.resealed);
  write_new_store_and_switch(&new_store)?;
  doc.generation_switched(adopted.switch)?;
  ```

  `write_new_store_and_switch` is the host's own step: write the records under a new name, fsync
  the file, rename it over the store, then fsync the directory. Across a restart before the
  release: the token lives only in memory, so there is nothing to release after a restart. At
  startup the host removes any leftover new store and opens its store. If the rename and the
  directory fsync completed, that is the new generation; otherwise it is the old one, as before the
  purge or the cut: run the purge again (the content isn't erased until a purge's switch is), or
  cut again. Either way the document opens ready for edits.

### Added

- **The easy path** (`easy`, feature `opt-easy`, off by default): `TextDoc::single_writer` makes a
  single-writer text document and its new `Keys`, drawn from the operating system's random source;
  `open_single_writer` reopens it. New refusals `MPCE-E1019 weak_store_key` (`Keys::from_bytes`
  refuses a weak digest key or store secret, naming the part) and
  `MPCE-E1020 os_random_unavailable`.
- **Pacing on the easy path** (`easy::Pacing`): `PerKeystroke` stores every call as its own
  change; `Batched { pause_ms }` (the default, with `pause_ms: 0`) keeps the calls as one pending
  change, stored at the next store point (`save`, `save_at`, `end_action`, a call past the pending
  bound, `set_pacing`, `into_parts`). In plain words: the calls wait in memory as one change, and
  `pause_ms` is the shortest time, in the host's milliseconds, between two stores by `save_at` (0,
  the default, is no wait). Text the calls didn't touch keeps its ids; a paste over the bound is
  stored alone. Guarantee: with `Batched` pacing, the crate never holds an accepted edit back from
  the next store point for longer than the pause (at most `easy::MAX_PAUSE_MS`), except while a
  cut's switch is held (see below); when it reaches disk is the host's save. In plain words: once a
  store point comes, the edits are stored within the pause, unless a cut's switch is waiting for
  the host; they are on disk only once the host writes the save. New:
  `TextDoc::pacing`, `set_pacing`, `set_pending_bound`, `end_action`, `has_pending`, `save_at`;
  `save` and `into_parts` now return `Result` (they store the pending change first; a refused
  store at `into_parts` hands the document back with the refusal, its pending change kept). New
  refusals `MPCE-E1052 pause_over_bound`, `MPCE-E1053 easy_pending_full` (saves are failing; it
  carries the refusal from the save that failed) and `MPCE-E1054 pending_bound_over_cap`.
- **The easy path cuts only inside a save, and the cut's switch goes to the host.** An edit never
  cuts; `save` and `save_at` run a due cut and hand out the new generation as a `Save::Replace`
  whose new field `switch: Option<SwitchPending>` carries the cut's switch. The host writes it,
  makes it durable (the file, its rename and the directory), then releases it with the new
  `TextDoc::generation_switched`; until then storing a change, `save`, `save_at` and `into_parts`
  are refused `MPCE-E584` (a batched edit stays pending), and nothing accepted is lost. Between
  saves it can use much more memory than the default path, which compacts as it goes. When you
  save, the library frees that memory; the process hands it back to the OS when the allocator
  releases it.
- New optional dependency: `getrandom` 0.4.3 (MIT OR Apache-2.0, no default features), only with
  feature `opt-easy`, read at one site only. The default build's dependencies are unchanged.
- `Engine::generation_switched`, `Engine::purge_generation`, `Engine::rewrite_generation`;
  `SwitchPending`; `Rewritten`.
- `MPCE-E584 purge_switch_pending`, `MPCE-E585 switch_token_mismatch`
  (`Refusal::PurgeSwitchPending`, `Refusal::SwitchTokenMismatch`).

### Fixed

- A change accepted after a purge or an adopted cut, before the host's switch to the new store was
  durable, could be lost by a crash; such calls are now refused until the switch is released. A
  purge also no longer needs the host to apply its rewrites atomically: it writes a new
  generation, so a crash part-way through leaves the previous store openable.
- A store whose checkpoint contradicts itself (it says changes were folded into it, but names no
  version of the document they lead to) is now refused when it is opened, with `MPCE-E563` at
  record 1. Versions 0.0.1 to 0.0.4 opened such a store, and the next edit could then panic in a
  debug build. Only a host that holds the store's secret can seal a store like this. No version
  writes one for a document it created itself; versions 0.0.1 to 0.0.4 could write one back after
  opening one.

### Changed

- The 0.0.4 README and crate-docs line (a store that refuses to open, or opens with the content
  erased and no purge in its history) now describes what a host that writes a purge over its store
  in place, outside one transaction, may get, not a limit of the engine.
- `MPCE-E561`'s, `MPCE-E562`'s, `MPCE-E563`'s and `MPCE-E575`'s crash-mid-purge next steps stay,
  for stores written before this release and for a host that writes a purge over its store in
  place, outside one transaction.

## 0.0.4

Documentation and refusal text only: no API, format or behaviour change.

### Changed

- **Known limit: a purge must be written as one atomic step.** A purge's rewrites must be applied
  atomically by the host: the store moves from its state before the purge to its state after it
  (the purge's record, the earlier records it rewrites and its marker) as one atomic step. A host on
  files does it as for a cut, below; a host on a transactional database may write them in place, in
  one transaction. A crash part-way through a non-atomic purge can leave a store that refuses to
  open (`MPCE-E575`, `MPCE-E561`, `MPCE-E562` or `MPCE-E563`), or may open with the content erased
  and no purge in its history. Keep the copy from before the purge until it completes: that copy
  opens, and the purge can be run again on it. The README's Limits, the crate docs and
  `Engine::purge` now say so, and no longer describe an ordered, non-atomic way to write a purge.
- **A cut's host steps are required.** The store moves to a cut's new store as one atomic step. A
  host on files writes it under a new name, fsyncs that file, renames it over the old store, then
  fsyncs the directory: records taken after `Engine::adopt_cut` are durable only once that returns.
  At startup it removes any leftover new store. A host on a transactional database may do it in one
  transaction. While the new store is written the host needs up to about twice the store's size on
  disk. `Engine::adopt_cut`, `Engine::checkpoint_cut` and the README's Limits now say so.
- `MPCE-E575`'s next step no longer reads a MAC that doesn't verify only as a security signal: if the
  host crashed part-way through writing a purge, open the copy of the store from before the purge and
  run the purge again. `MPCE-E561`'s and `MPCE-E563`'s next steps gain the same step.
  `MPCE-E562`'s next step is reworded: it no longer assumes the last record was cut off
  mid-write, and it advises truncating only when the host crashed while appending that record,
  never after a crash during a purge. Only the text changed.

## 0.0.3

### Fixed

- **History reads after a compaction cut no longer refuse a store that has list or map roots.**
  Before, once a document whose schema has a movable-list or map root was cut, every history
  read on it (the change listing, one change by its ID or position, text and blame at a
  version) was refused as `MPCE-E563` `load_check` at record 1, on its text roots too. Each now
  answers as the same document never cut would. No public API changed.
- Load now refuses a self-contradicting checkpoint (`MPCE-E563`) where it used to load it and then
  refuse every cut.

### Changed

- `MPCE-E263`'s next step fits both places that raise it: an encode has a `_from` form to call
  with the host's store; a fork at an earlier version has none, so fork at the current version
  or from a document whose history is still resident. It also says that a snapshot keeps no
  history: read it from the document, with the host's store. Only the text changed.
- Docs: the README's Limits say that a store written with `unstable-multi-writer` on has opened
  in the default build since 0.0.1, and that the other way round is refused (`MPCE-E1040`).
- Docs: the README's Tests section counts nine fuzz targets on the default build, eight of them
  the decoder, store load and checkpoint paths.
- Docs: 0.0.2's list of the stores 0.0.1 refuses also names a plain store that 0.0.2 created in
  single-replica mode, once it holds its first checkpoint.
- Docs: ten source comments that carried internal labels say what they meant in plain words.

## 0.0.2

### Breaking

- Single-replica stores written by 0.0.2 use a new checkpoint format after their first
  checkpoint. 0.0.1 can't open them and refuses with `MPCE-E560`. Stores written by 0.0.1 open
  unchanged in 0.0.2.
- `MPCE-E1003` is no longer raised (list and map roots are now available); the code is reserved.
- An empty map key is now accepted (it was refused with `MPCE-E865`).
- Deleting a map key that is absent is now accepted and changes nothing (it was refused with
  `MPCE-E861`).
- Restoring a list element that is live is now accepted and changes nothing (it was refused with
  `MPCE-E864`). Dropping a live element is still refused with `MPCE-E864`.
- New refusal `MPCE-E1040`: a store saved in single-replica mode can't be opened in multi-writer
  mode (only with the `unstable-multi-writer` feature). Nothing is changed by the refusal: open the
  store, and keep it, in single-replica mode.
- These public types are now `#[non_exhaustive]`: `CheckpointFloorEntry`, `CheckpointFloor`,
  `CheckpointPrefix`, `CheckpointChange`, `CheckpointRun`, `CheckpointRoot`, `TextInsert`,
  `EventRun`, `RunMeta`, `Body` and `ProvPiece`. Code that builds them with struct literals or
  matches them exhaustively needs a wildcard arm or the constructor.
- Stores written by 0.0.2 that 0.0.1 refuses, each typed as `MPCE-E560`: a store cut in
  single-replica mode, and a plain store (text roots only) that 0.0.2 created in single-replica
  mode, once it holds its first checkpoint, even if it was never cut (both at record 1, the
  checkpoint); and a store with a list or map root, in one record or in parts (at record 0).
  Downgrading either single-replica store isn't possible: once 0.0.2 has cut a single-replica
  store, or written a checkpoint of one it created, only 0.0.2 or later opens it.

### Changed

- An edit that changes nothing is no longer written and takes no sequence number.
- Restoring a list element that was deleted and restored many times is no longer refused.
- After a cut in single-replica mode, `agent_meter` no longer reports any agent as untiered.
- Docs: `ReadText::happened_before` and `ReadText::in_past` now say what happens after
  compaction: either call can return `HistoryCompacted` (`MPCE-E262`) instead of an answer.
  `happened_before` returns it for two compacted events from different authors, and for a
  compacted `a` and an uncompacted `b` from another author when `b`'s history doesn't include all
  of S. `in_past` returns it for a compacted `e` when `of` holds no event of `e`'s author at or
  after `e` and `of`'s history doesn't include all of S. The 0.0.1 docs didn't say this; the
  behaviour hasn't changed.
- Docs: `Config::compaction` now says that the default single-replica mode doesn't read it and
  always writes checkpoints and cuts compacted. The behaviour hasn't changed.
- Docs: `Engine::fork` now says correctly what a fork's checkpoint holds. In single-replica mode, a
  fork at an earlier version starts with no compacted prefix, but its `checkpoint()` is written in
  the compacted form, with S at its head; the 0.0.1 docs said the opposite. A fork at an earlier
  version of a document holding compacted events is refused with `MPCE-E262`, which the 0.0.1 docs
  didn't say. The behaviour hasn't changed.

### Added

- **Movable-list and map roots.** A schema can have list and map roots beside its text roots, and
  they open in the default build. They follow the same `Limits` and the same single-replica rules
  as text. Map keys are 0 to 256 bytes, with no NUL byte. Merging lists and maps between replicas
  is part of the unfinished `unstable-multi-writer` feature.
- A store that holds a list or map root has a newer form that 0.0.1 can't read: 0.0.1 refuses it
  as soon as it opens it (`MPCE-E560`). Open such a store with 0.0.2 or later only.
- `unstable-verify-shortcuts`, a testing-only feature, off by default: checks the engine's internal
  shortcuts against the slow path, and is much slower. Unstable; no API or format promise. Some of
  these checks run only with unstable-multi-writer. The feature costs memory and time.

## 0.0.1

The first release.

### The API

Pair `checkpoint()` with `checkpoint_header()`; a checkpoint paired with a store's plain header is refused at record 1 (`MPCE-E1039`), except for a fork that has written nothing past its checkpoint.

- **Text documents.** `Doc` implements the `Engine`, `ReadText` and `History` traits: local edits
  from any number of authors through one replica (`Engine::edit_as`), reads at any version back to
  the most recent checkpoint, the history listing over the same span, and blame. `Config::new`
  opens a document in single-replica mode.
- **One door for bytes.** Every input arrives as `Untrusted` and passes the codec's checks before
  anything is applied, within `Limits` the host chooses.
- **Stores.** The host keeps a document's records and gives them back through `RecordSource`; each
  record is sealed, and a load checks every seal. Checkpoints, cuts (`Engine::cut`, then
  `Engine::adopt_cut`) and purges write records too.
- **Refusal codes.** Every refusal carries a stable code (for example `MPCE-E1003`) and a help text;
  the codes are part of the API.
- **Formats.** Stores written by 0.0.1 stay readable by every later 0.0.x.
- **Text only.** A schema with a list or map root is refused (`MPCE-E1003`).
- **`unstable-multi-writer`**, off by default: merging between replicas (`Engine::check_update`,
  `check_update_parts`, `apply`, `apply_without_hunks`, `Admission`, `Checked`, `CheckedUpdate`)
  and the sync calls (`encode_version_vector*`, `encode_diff*`, `encode_since*`, `set_stable`,
  `leave_single_replica`, `Config::with_single_replica`). Unstable, unfinished and outside any
  compatibility promise.

Items hidden from the docs are not part of the API.

### Security

- `DigestKey`, `StoreSecret` and the store's checkpoint MAC key zero their bytes when dropped,
  clones included, as do the key derivation's intermediate keys.
- The HMAC states are not wiped; see Known limits.
- The README lists every runtime dependency.

### Known limits

- Two documents with the same content may checkpoint to different bytes depending on their
  history. Every read gives the same answer for both, through later edits, cuts and reloads. To
  tell whether two documents hold the same content, compare their reads, not their checkpoint
  bytes.
- `Limits::agents_per_client_update` and `Limits::nesting_depth` are not enforced.
- In single-replica mode a checkpoint, or a reload of an uncut store, doesn't lower a document's
  memory.
- The keyed digests' HMAC states are not wiped: a document keeps one pre-keyed state for its
  lifetime and each digest computes from a copy; they live only in memory and are never stored or
  sent.
- `LoadFailure` and `Code` have no `Display`: print a load failure's `refusal` (its code and help
  text) or `refusal.code().0` (its code).
