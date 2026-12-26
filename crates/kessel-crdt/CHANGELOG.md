# Changelog

Every 0.0.x may still break the API; each one lists its API and refusal-code changes under 'Breaking'.
Stores written by 0.0.1 stay readable by every later 0.0.x. Any change to that is listed under
Breaking, with how to migrate.

## 0.0.8

### Breaking

- **SnapshotsLive gains forks and is non_exhaustive; match it with { live, .. }.** The refusal is
  `Refusal::SnapshotsLive` (`MPCE-E964`: a purge while something still holds the text). `live`
  counts the document's read snapshots, as before; `forks: u32` counts its attached forks, and the
  snapshots and forks taken from them (see the next entry). To migrate: where you match
  `SnapshotsLive { live }`, match `SnapshotsLive { live, .. }`. Code outside the crate can no longer
  build the variant.
- **A purge is refused while a fork of the document is live** (`MPCE-E964`, `forks` above 0), as it
  already was while a read snapshot is. A fork keeps the text the purge erases, and until now a
  forgotten one kept it with no sign. `Engine::fork` attaches the fork, at the current version or
  an earlier one, to the document it was made from and to every document that one is still attached
  to. A snapshot or a fork taken from an attached fork holds the same documents, also after that
  fork is gone. A refused purge changes nothing. A cut in progress (`Engine::prepare_cut`) holds no
  purge back, and forks don't count toward `Config::max_snapshots` or `Meter::snapshots`. With
  `unstable-multi-writer`, `apply` of an update that holds a purge is refused the same way, with
  nothing applied: keep the update and apply it again once the forks are released.
  To migrate: before a purge, drop each fork you no longer need, and pass each one you keep through
  `Engine::into_independent` (see Added). A host that keeps no fork across a purge is not affected.
- **`Engine` has a new required method, `into_independent` (see Added),** with no default body. Only
  code that implements `Engine` for a type of its own must change: add the method. Code that calls
  the engine doesn't.

### Added

- **`unstable-history-archive`, a feature that is off by default: a document can keep its old
  history in a separate archive.** Without it, a cut drops the records it no longer needs. With it,
  a host can keep them and read them later; each is checked with the document's store secret when it
  is read. They are not encrypted. Unstable: its
  API and its formats may change in any release. What a host can do with it:
  - **Start an archive.** Turn on `Config::with_history_archive`, and the document's next cut starts
    one. `archive_segment()` on the cut gives the records to keep. The host stores them, through its
    own `archive::ArchiveStore`, before it switches to the new store.
  - **Open and read it.** `HistoryArchive::open_store` checks the archive against the live store and
    clears what an unfinished cut left. `HistoryArchive::read` then gives the document as it was at
    any kept position (`ArchiveRead::replay_to`) and the changes in order
    (`ArchiveRead::changes_since`). `archive::NamedVersion` is a 16-byte pointer to one position.
  - **Erase text for good, from both.** A plain `purge` can't reach the archive, so on such a
    document it is refused (`MPCE-E1080`). `HistoryArchive::start_purge` hides the text from every
    read at once; it is still stored. (With `unstable-multi-writer`, a purge that came from another
    device is started with `HistoryArchive::start_rewrite_after`.)
    `HistoryArchive::prepare_pending_purge` starts the job that rewrites both stores, and
    `HistoryArchive::stage_purge` gives the switch to the new live store. A purge that was
    interrupted stays hidden, and goes on when it is prepared again.

    Report the text as erased only when all of this is done:
    - the switch, and the archive's rewritten records and seal with it
      (`ArchiveStore::purge_segments`), are durable;
    - after `Engine::generation_switched`, the old live store and every record you staged for the
      purge are deleted;
    - the deleted bytes are really gone from your storage. Many databases leave deleted rows in
      their files until the space is cleared or the file is rewritten;
    - your own copies are gone too: exports, old versions, backups.

    While a purge is in progress, don't copy the store's files: the copy still holds the text.

  Before you turn it on:
  - It can't be turned off for a document. Once a document's store keeps an archive, 0.0.7 and
    earlier refuse to open it (`MPCE-E560`), and so does a build without the feature.
  - No promise across versions yet. A store that starts an archive in 0.0.8 may not open in a later
    release if the archive's format changes.
  - One writer for both. The lock that keeps a second writer off the live store must cover its
    archive too: never let two processes write to one archive.
  - Such a document needs room for later purges, so it reaches `Limits::record_bytes` with less
    text: a cut without that room is refused (`MPCE-E1010`), and `Meter::checkpoint_bytes_bound`
    counts the room. `Config::with_history_archive` gives the sizes. If you raise the limit, keep it
    raised: under a lower one the document still opens and takes edits, but a purge may have to wait
    until the limit is raised again (`MPCE-E1089`).
  - The feature has refusal codes of its own. The default build never gives them, and
    `Refusal::next_step` and `ArchiveRefusal::next_step` say what to do for each.
- **`Engine::into_independent(self) -> Self`, also on `engine::Doc`: detaches a fork from the
  documents it was made from,** so it no longer holds their purges back. From then on it is a
  document of its own: a purge of the first document doesn't reach it, and the text stays in it
  until it is purged there too. A snapshot or a fork taken from it before the call keeps holding
  those documents until it is dropped or, for a fork, detached itself.

### Changed

- `MPCE-E563` `load_check` now also refuses a checkpoint whose graph section version needs required
  bit 4 under a header without it: when a store is opened, and when a record is read back from the
  host's store later, as a purge or a reseal does. No released version writes such a store.
- With `opt-easy` and `unstable-history-archive` together, `easy::TextDoc::open_single_writer` cuts
  its records back to the ones the load took (`LoadReport::records`). A store that ends inside the
  records of an unfinished purge start opens, takes writes and saves without them: the first save is
  a `Save::Replace` of the whole store.
- With the same two features, a save never cuts a store that keeps a history archive, so the archive
  stays whole and the store grows until a host cuts it through the full API;
  `easy::TextDoc::cut_held_for_archive` says when a cut is due and held back.
- The texts of `Refusal::next_step` changed for these codes. The codes, and when they are given, are
  as before except where Breaking says so. The texts are for people: no code may match on them,
  match on `Refusal::code`.
  - `MPCE-E188`: the check, cut or build was made from another replica or from an earlier state of
    this one. Drop it and make a new one from this document.
  - `MPCE-E568`: a purge landed since the cut was prepared, or its rewrite isn't started or done.
    Do that rewrite first, also for a purge that came from another device, then prepare again.
  - `MPCE-E964`: it names the forks too, and says what to do with a purge that came from another
    device.
  - `MPCE-E1010`: if other replicas haven't caught up yet, cut again once they have, since that can
    be enough. Otherwise raise the limit named, as before.
  - `MPCE-E1084`, when the staged records did not load (`CutReadbackReason::Load`): it no longer
    says never to retry, because a failed read of the host's own store shows up here too. Check your
    store first, and retry once it reads cleanly. If the store is sound, report it as a fault and
    don't retry again. The other two reasons keep their text.
- `Meter::steady_bytes` counts what tracks a document's forks: 16 bytes more for each document on a
  64-bit machine, and 8 more on a fork for each document it holds.

In the default build there is no store-format change and no new refusal code. Stores written by
earlier versions open as before.

## 0.0.7

### Breaking

- **A purge whose rewrite of the checkpoint (record 1) would be over `record_bytes` is refused
  with another code:** `MPCE-E980` (`Refusal::ChangeTooLarge`, bound `checkpoint`, `over` the bytes
  past `record_bytes`), was `MPCE-E171` (`Refusal::Decode`). Nothing is taken, as before, and the
  same purges are refused. `ChangeTooLarge` gains `remedy` (`refusal::Remedy`, non-exhaustive):
  `CutFirst` at bound `checkpoint` where a cut first makes room for the purge, `NeedsNewerFormat`
  where it doesn't, `NotKnownHere` where that isn't computed (`rewrite_after`, whose purge is
  already applied with its rewrite pending, so a cut can't be adopted first; or a `purge` with an
  earlier rewrite still pending), `NotApplicable` at every other bound; the next step says to cut
  first only in the first case, that the document cannot delete that text for good until the
  store format splits text into parts only in the second, and in the third names no route (only
  that nothing was erased and the checkpoint would be too large for one record).
  `rewrite_after` gives the same `MPCE-E980` bound `checkpoint` where its rewrite of record 1
  would be over `record_bytes` (was `MPCE-E171`).
  To migrate: where you matched `MPCE-E171` on a purge, match `MPCE-E980` with bound `checkpoint`.

- **`leave_single_replica` refuses a store from a newer engine with another code:** `MPCE-E560`
  (`Refusal::StoreNewer`), was `MPCE-E165` (`Refusal::Decode`). It applies when the store's
  checkpoint is at a version this engine doesn't know, and is the code a load gives for a newer
  store. Nothing changes in the document, as before. To migrate: where you match `MPCE-E165` from
  this call, match `MPCE-E560`.
- **With `unstable-multi-writer`, an update whose store record is over `Limits::record_bytes` is
  refused with another code:** `MPCE-E980` (`Refusal::ChangeTooLarge`, bound `record_bytes`), was
  `MPCE-E163` (`Refusal::Decode`), from `apply` and `apply_unanswered`, and from `check_update` and
  `check_update_parts` where they encode that record. It is the code a local edit over the same
  limit gives. Nothing is applied, as before. To migrate: where you match `MPCE-E163` from these
  calls for an update over the limit, match `MPCE-E980`.

- **`encode_state` and `encode_state_from` refuse a history over a count or the allocation budget of
  one frame with another code:** `MPCE-E982` (`Refusal::OutboundFrameTooLarge`, cause `FrameBytes`),
  was `MPCE-E166` or `MPCE-E168` (`Refusal::Decode`). With `unstable-multi-writer`, `encode_diff`,
  `encode_since` and their `_from` forms too. Nothing is sent, as before. To migrate: where you match
  `MPCE-E166` or `MPCE-E168` from these calls, match `MPCE-E982`, and use the parts form.
- **`checkpoint` refuses a checkpoint that takes more than one record with another code:**
  `MPCE-E980` (`Refusal::ChangeTooLarge`, bound `checkpoint_part_bytes`), was `MPCE-E171`
  (`Refusal::Decode`). Nothing is made, as before. To migrate: where you match `MPCE-E171` from this
  call, match `MPCE-E980`, and use `checkpoint_parts` or `cut`.

- **A document whose `record_bytes` leaves no room for an erase is no longer made or opened.**
  `Limits::record_bytes` below `3 * frame_bytes + 4096` is now refused by `Engine::new` and
  `Engine::load` with `MPCE-E985`, field `record_bytes`; `Limits::check` names the same field. The
  default limits are not affected. Two kinds of host are:
  - one that lowered `record_bytes` below 12,587,008, the least at the least `frame_bytes`
    (4 MiB);
  - one that raised `frame_bytes` above 22,368,256 and left `record_bytes` at its default
    (64 MiB).

  Raise `record_bytes` to at least `3 * frame_bytes + 4096`. Documents stored under the lower one
  then open as they are: the limits in force count, not those a store was written under. Why:
  erasing text for good can make a stored record 2.5 times as large, and without this room the
  erase was refused. The rule does not cover a checkpoint: an erase in one can still be refused for
  its size.
- **A change whose stored record leaves no room for an erase is refused when it is made.** Every log
  record, whatever makes it, has to be at most `record_bytes` together with 1.5 bytes for each
  character of its text and 64, else `MPCE-E980` with the bound `record_bytes` and nothing taken.
  At the limits a document takes, one update always fits, and so does an edit that one update
  holds. Three kinds of change can be over it: an edit larger than one update (of many places, or
  of more than `frame_bytes`; make it as smaller edits), one that restores a great many separate
  pieces of deleted text (restore it in several changes), and a request of several parts (send them
  as smaller requests). `Refusal::next_step` says so; the refusal's `over` says by how many bytes,
  the room counted. Records stored before this are read as they were.
  A request whose parts come to at most `2 * record_bytes / 5 - 128` bytes always fits.
- **A healthy document over a lowered limit has a refusal of its own: `MPCE-E1083
  store_record_over_limit`, where the load answered `MPCE-E561 store_corrupt`.** So did every call
  that takes a record, when another document under higher limits had written the store's last record
  (a cut, say): it answers as the load does now. A host that
  matches on `MPCE-E561` (say, to restore a backup) sees the new code when a stored record is whole
  and longer than `record_bytes`, or holds a string longer than `string_bytes_per_op`.
  `Refusal::StoreRecordOverLimit` names the record, the limit, its value and the size needed. Nothing
  is damaged and nothing was changed: open the document with that limit raised to at least that size,
  and keep it raised. A record whose length is wrong, or that fails its checksum, is `MPCE-E561` as
  before.
- **`Limits::alloc_per_input_byte` below 64 is no longer taken.** `Engine::new` and `Engine::load`
  refuse it with `MPCE-E985`, field `alloc_per_input_byte`, and `Limits::check` names the same field.
  Below 64, the default, a document could be made whose text can't be purged afterwards, or that
  doesn't open again after the purge; at the lowest values, one that doesn't open after an edit. From
  64 up none of these can happen. If you set a lower value, raise it to at least 64: a document
  stored under the lower one opens as it is.
- **With `unstable-multi-writer`, an update with too many text inserts for its size is now refused
  with `MPCE-E997`, no longer `MPCE-E960`.** The refusal is
  `CausalCheckOverLimit` with `limit: "placement"`; its `value` is what `Budget`'s `needed` was, and
  `max` is the limit. `check_update` and `check_update_parts` return it as well as `apply`. The limit
  itself is the same as in every release since
  0.0.1. What to do: split the update and send the parts, never the same update again. `E960` stays
  for an update over the work budget. Who can meet it: only builds with
  `unstable-multi-writer`, since a default build doesn't have the calls that take updates. Updates
  made by `Change::parts`, `encode_state_from`, `encode_diff_from` and the `encode_*_parts_from`
  calls are within the limit. How to migrate: where you match `MPCE-E960` to split an update, match
  `MPCE-E997` too.
- **With `unstable-multi-writer`, an update with one run over the same limit on its own is refused
  too, with `MPCE-E997` and `limit: "placement_run"`.** `check_update` and `check_update_parts` now
  judge each run of an update alone, at its fewest bytes, by the measure the engine cuts its own
  changes by. No release since 0.0.1 makes such a run. What to do: such an update can't be split; set
  it aside and report it, and don't send it again. A store that holds such a run opens as before. How
  to migrate: where you split an update on `MPCE-E997`, look at `limit` first.

- **`Purged::change` is gone; `Purged::changes()` gives every change of the purge, in order,** and
  `Purged` is `#[must_use]`. A purge is no longer refused for its number of pieces: one of more
  than 65,536 separate pieces was `MPCE-E980`. It is one change up to `Limits::record_bytes`, and
  several, each valid alone, only past that. The one size refusal left: a purge whose rewrite of
  the checkpoint (record 1) would be over `record_bytes` is `MPCE-E980` bound `checkpoint`, before
  anything is taken, until the store format splits text into parts. With `unstable-multi-writer`
  (behind its flag), a replica near that bound keeps the purged text in its
  stored checkpoint until that format: its owed rewrite (`rewrite_after`) is refused `MPCE-E980`
  bound `checkpoint`, remedy `NotKnownHere`. That state is visible to its host, never silent: the
  refusal, asked again, says the same.
  To migrate: where you stored or sent `purged.change`, do it for every one of `purged.changes()`,
  in order; leave none out, or what it erases stays readable there. `Engine::purge_generation`
  already writes all their records. Send each one's `Change::parts` (with `unstable-multi-writer`; see
  the next entry). Take what you need of them before you move `purged.rewrite` or `purged.switch`. To show
  the purge as one entry in a history, keep its changes under one group of your own.
- **A single-replica document keeps no op log in memory, from birth**.
  A document made by `Doc::new`, or by `fork` at an earlier version, in single-replica mode kept
  every change's runs in memory until its first cut, growing with every edit; a loaded one already
  did not. Undo and history never read them (they replay from the records).
  `is_history_resident()` is `false` from birth, and every store-free call that read the op log
  now answers `MPCE-E263` on such a document from birth, as it already did after a load or a cut.
  They are, each with its migration (the `_from` form, given the host's records):
  - `encode_state()`: use `encode_state_from(&records)`, or `encode_state_parts_from(&records)`
    for a state too large for one frame.
  - `encode_diff(remote)` (`unstable-multi-writer`; in the mode it is `MPCE-E1008`, so this is a
    document born single-replica after `leave_single_replica`): use
    `encode_diff_from(remote, &records)`, or `encode_diff_parts_from(remote, &records)` /
    `encode_diff_parts_from_vv(&vv_parts, &records)` for a diff too large for one frame.
  - `encode_since(&since)` (`unstable-multi-writer`, the same case as `encode_diff`): use
    `encode_since_from(&since, &records)`.
  - `fork(Some(earlier), nonce)` (it rebuilt that version from the op log); a fork at the current
    version, `fork(None, nonce)`, is unchanged. See below.

  In place of `fork(Some(earlier), nonce)`: read the earlier version from the records with
  `History::text_at(root, &earlier, &records)` (and `change_at` / `changes_since` for what
  changed), and branch with `fork(None, nonce)`, a twin at the current version. A writable
  document at an earlier version has no single-replica replacement, as it had none after a load
  or a cut; with the `unstable-multi-writer` feature, a document made with
  `Config::with_single_replica(false)` keeps its op log and still forks at an earlier version.
  A host that forks only at the current version (`fork(None, ..)`) is unaffected.

- **`Change::update` is private: a host sends `Change::parts`.** One change may now be more than one
  update holds (see the next entries), and a host that read `update` would have stored such an edit
  and sent nothing of it, without an error. `Change::parts` returns
  `Result<&[Canonical], Refusal>` and is `#[must_use]`. With `unstable-multi-writer`, outside
  single-replica mode, it is `Ok`: every frame of the change, in order. Send all of them as one
  request, or none. The list is empty only for a change that wrote nothing. In single-replica
  mode (the default) it is always `MPCE-E1008`: there is nobody to send to.
  To migrate: in single-replica mode, drop any read of `update`; `record` and `stable_record` are
  what you store. With `unstable-multi-writer`, replace `change.update` with `change.parts()?`, and
  hand the receiver all of them in one `Engine::check_update_parts`, not one by one.
- **`Refusal::ChangeTooLarge` (`MPCE-E980`) has a new field, `over: Option<u64>`,** and the variant is
  `#[non_exhaustive]`, so a later field breaks nobody. It holds how many bytes an edit's record is
  over `Limits::record_bytes` (bound `record_bytes`), or a purge's rewritten checkpoint is past it
  (bound `checkpoint`), and `None` at every other bound. To migrate, match it with
  `ChangeTooLarge { bound, .. }`. The refusal's `Display` says the number in words.
- **An edit of many places, or of more than 4 MiB, is no longer refused.** An edit of more than
  65,536 places (a replace-all, or a select-all and delete over many pieces) or of more bytes than
  `Limits::frame_bytes` was `MPCE-E980`. It is now one change: one `record` and one history entry,
  up to `Limits::record_bytes`. No single update holds it: with
  `unstable-multi-writer`, `Change::parts` gives the frames to send: all of them, in order, as one
  request. `Change::ids` holds one id for each run. One value too large for a frame by itself is
  still refused. Every other edit is written byte for byte as before.
- **A paste of more than 65,536 characters can be purged and still be sent.** Purging many
  separate places of one long insert cut it into pieces, and over 65,536 pieces it could no longer
  be sent to another device (`MPCE-E166`). One insert of more than 65,536 characters is now
  written as several, each of at most 65,536. It is still one edit: one `Change`,
  one `record`, one entry in the history.
  What a host may see now: `Change::ids`, `Change::edit_ids` and a history entry's `ids`
  (`ChangeShape::ids`) hold one id for each 65,536 characters where they held one for the whole
  insert. The ids follow each other without a gap. A host that reads only the first must read them
  all.
  To migrate: where you take `ids[0]` or `edit_ids()[0]` for the edit, take the whole list. The runs
  follow each other, so the first one's start and all their lengths added up give the old answer.
  Each further part takes about 30 bytes of the update. Documents written before keep their long
  inserts as they are. No API or format changes: 0.0.1 to 0.0.6 read these updates.

### Added

- **A cut built off the document's lock and switched in with a short hold.** Under the lock,
  `Engine::prepare_cut` makes a `history::CutJob` in constant time: a copy-on-write copy of the
  document at its position, and the store's record count then. It reads no record, and typing goes
  on on the document. It refuses, with nothing made, `MPCE-E990` (the document is unusable),
  `MPCE-E584` (a store switch is open), `MPCE-E1013` (single-replica mode, S not at the head) and
  `MPCE-E566` (no store secret). Off the edit path, with no lock held:
  1. `CutJob::build` reads what the cut owes from the old generation, compacts the copy to its S,
     and encodes and seals the new generation's base records (`history::EncodedCut`). The host
     writes them as the new generation.
  2. `EncodedCut::verify_staged` loads the new generation back from the host's store and checks
     that it loads to the state the copy had (`history::BuiltCut`).
  3. `BuiltCut::catch_up`, as often as needed, reads the records the document took since,
     verifies each under the old generation's chain, seals it again for the new one and replays
     it (`history::CutDeltaBatch`: the records for the host to write after the base).
  Back under the lock, `Engine::stage_cut` seals and replays the records taken since the last
  catch-up, at most `history::SMALL_DELTA_THRESHOLD` (16), and installs the caught-up document as
  the live one, with no load. It returns `history::CutStaged`: those records, to write in the
  switch's transaction, the old generation's records dropped and kept, and the store switch
  (`erase::SwitchPending`), open until the host releases it with `Engine::generation_switched`.
  The state it replaced moves into the `BuiltCut`, for the host to drop off the edit path; the
  `BuiltCut` is then spent (`MPCE-E188` if staged again). A refused stage takes nothing from it,
  so the host can run another catch-up and stage again. The same calls are on `engine::Doc`.
- **A document with several writers is cut too** (not only in single-replica mode): the build
  compacts its copy to the document's current S before it encodes.
- `history::CutCancel`: a shared flag. The build, the read-back and a catch-up check it between
  their steps; once the host cancels it (before a purge, for one) they stop with `MPCE-E1082`
  and keep nothing. A stage after a purge since the build is refused `MPCE-E568`.
- `history::MAX_CATCHUP_ROUNDS` (3): the catch-up rounds a host runs before it paces or abandons
  a cut. `history::SWAP_STAGE_C_MAX_ABOVE_S` (15,000): the most changes above S a stage with
  records to apply accepts; a stage with none swaps whatever lies above S.
  `Meter::cut_swap_deferrals` counts the stages refused for it (`MPCE-E1086`).
- `CutJob::at`, `CutJob::snapshot_record_count`; `EncodedCut::at`, `base_records`,
  `compaction_units`, `next_record_index`, `pre_cut_digest` (compare it only within one process:
  it is no stable encoding), `snapshot_record_count`; `BuiltCut::applied_through`,
  `catch_up_rounds`, `covered_old_records`, `next_record_index`.
- `history::RecordSource` is implemented for `&T` wherever `T` implements it, so a host keeping
  its store passes `&store`.
- New refusals, each with nothing switched and the old generation kept:
  - `MPCE-E1082 cut_cancelled` (`Refusal::CutCancelled`): the build, the read-back or a catch-up
    saw its `CutCancel` cancelled. The host sweeps any staged records of the new generation.
  - `MPCE-E1084 cut_readback_failed` (`Refusal::CutReadbackFailed`, its `reason` a
    `refusal::CutReadbackReason`: `Load`, `StableBehindHead` or `StateMismatch`): the staged new
    generation did not load, loaded with S behind its head, or loaded to another state than the
    copy's; from `stage_cut` too, when the replay is refused or leaves S behind the head. A fault
    to report, never retried; the host discards the staged generation.
  - `MPCE-E1085 cut_delta_too_large` (`Refusal::CutDeltaTooLarge { remaining, limit }`): more
    records since the last catch-up than a stage takes. Run another catch-up, or retry when the
    document is quieter.
  - `MPCE-E1086 cut_swap_deferred` (`Refusal::CutSwapDeferred { changes_above_s, limit }`): a
    stage with records to apply while more changes lie above S than it takes. Retry once S moves.
  - `MPCE-E1087 cut_multi_writer_unsupported` (`Refusal::CutMultiWriterUnsupported`): registered
    and never returned, since a document with several writers is cut; never reused.
  Each has its `refusal::codes` constant: `CUT_CANCELLED`, `CUT_READBACK_FAILED`,
  `CUT_DELTA_TOO_LARGE`, `CUT_SWAP_DEFERRED`, `CUT_MULTI_WRITER_UNSUPPORTED`.

### Changed

- The texts of `Refusal::next_step` changed for these codes: `MPCE-E162`–`E173`, `E175`–`E181`,
  `E184`–`E186`, `E192`, `E195`, `E196`, `E199`, `E262`, `E265`, `E266`, `E584`, `E860`–`E866`, `E960`,
  `E961`, `E963`, `E970`, `E980`, `E982`, `E995`, `E1000` and `E1003`. The texts are for people: no
  code may match on them, match on `Refusal::code`.

- The next step of `MPCE-E1010` (a checkpoint over a limit, `Refusal::next_step`) says what helps
  today: open the document with the limit named raised to at least the size named, if the host can
  afford it, and keep it raised. After that cut the document opens only under a limit that large;
  set back to the old one, its load is refused (`MPCE-E1083`) and nothing in the store changes. No
  API changed.

- Writing an insert of many pieces now takes time in step with their number.

- **A door check with S set may now charge more work units than before, never fewer, and the same
  on every replica.** The check that each run's own past holds S charged the steps its walk
  took, and those followed how the replica held the document (whether it was cut, the order it
  took the changes in), so one update could be charged different units on two replicas holding
  the same document. It now charges the cost of the questions it asks, worked out from the
  document's state at S, the same on every replica, and never less than the steps its walk
  takes. Which updates are refused, and with which codes, is unchanged. The earlier change
  that made these questions share one walk said it changed no budget; that did not hold for work
  units.

- A purge of a document that was never cut takes time in step with its records.
- A purge's time grows in step with the pieces purged and the document's runs.
- A purge of many pieces of one long typed run no longer rebuilds the run for each piece.
- In single-replica mode an edit no longer encodes an update nobody is sent.

### Fixed

- `MPCE-E980` for a local edit whose store record is over `Limits::record_bytes` names that limit
  (`bound: "record_bytes"`). It named `frame_bytes`, which such an edit fits.

- **With `Limits::alloc_per_input_byte` at 0 or 1, a purge could be refused after it was taken**
  (`MPCE-E168`), so the document had to be opened again. It took a purge that rewrites many records:
  over a hundred at the default `alloc_slack`. Nothing was lost: the store was as before the purge,
  and the text to be erased was still in it. Such a purge now goes through. The default, 64, and
  every other value from 2 up were not affected. In 0.0.1 to 0.0.6.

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
