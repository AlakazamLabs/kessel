# Changelog

Every 0.0.x may still break the API; each one lists its API and refusal-code changes under 'Breaking'.
Stores written by 0.0.1 stay readable by every later 0.0.x. Any change to that is listed under
Breaking, with how to migrate.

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
