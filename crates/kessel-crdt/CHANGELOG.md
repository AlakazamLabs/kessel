# Changelog

Every 0.0.x may still break the API; each one lists its API and refusal-code changes under 'Breaking'.
Stores written by 0.0.1 stay readable by every later 0.0.x. Any change to that is listed under
Breaking, with how to migrate.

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
